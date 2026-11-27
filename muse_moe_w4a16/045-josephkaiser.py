# okc: problem=muse_moe_w4a16
"""push27_lean: corrected cl20h with measured MoE scheduling and cleanup changes.

Dispatch: k4 for M 1-8; k5 for M 9-256; existing Marlin fallback above 256.
The k0/k2 uncompressed-scale fallbacks remain available. Weight compression
is lossless and independently decoded/checked in prepare. All reader-side
cross-proxy fences from cl20h remain.

k5 changes:
- compile-time late successor claims at M <= 32;
- one-token combine: remove unreachable second-token accumulation;
- 16-warp RMS sum via a 16-lane FP32 butterfly;
- 16 activation metadata slots, matching the byte ring's capacity.

No weight or activation format change. The butterfly changes FP32 summation
order. See research/moe_w4a16/push27 and the problem NOTES.md for receipts.
"""

import types
from typing import TypedDict

import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    prepare_moe_nvfp4_layer_for_marlin,
)
from torch.utils.cpp_extension import load_inline

FUSED_MAX_BS = 256  # tokens; above this the Marlin path
STREAM_LAYOUT = (
    "pair_major"  # weight stream: [group][K-chunk][half][m-tile][k-group 4][576]
)
MAX_PAIRS = FUSED_MAX_BS * 8
KERNEL_LIMITS = (
    8,
    256,
)  # range i serves batch sizes up to KERNEL_LIMITS[i]: bs 1-8, bs 9-256
KERNEL_RUN = (
    "run0",
    "run2",
)  # per range: the kernel on the uncompressed stream (fallback)
KERNEL_RUN_COMP = (
    "run4",
    "run5",
)  # per range: the kernel on compressed scales (k4 SCOMP, k5 SCOMP-K)
KERNEL_PAIRS = (64, 2048)  # scratch rows per range (its MAXM x 8)
KERNEL_STREAMS = (
    "pair",
    "pair",
)  # weight stream layout per range: pair-major [group][K-chunk][half][m-tile][kg 4][576]
KERNEL_INTER = (
    (64 + 16, 4096),
    (2 * 16 * (2048 + 512), 256),
)  # inter scratch shape per range
KERNEL_YBUF = ((64, 512), (2048, 12288))  # y scratch shape per range (fp32)
KERNEL_KPERM = (True, True)  # the range's kernels read the K-permuted stream
SCOMP_ENABLE = True  # False forces the uncompressed kernels (tests of the fallback)
KERNEL_SPACK = (True, True)  # the range's kernels read packed scales (_spack)
INTER_SHAPE = (
    MAX_PAIRS + 16,
    4096,
)  # bf16: [MAXP rows: M > 1][2 regions x 8 rows: M == 1 zero-sentinel rows]
YBUF_SHAPE = (
    MAX_PAIRS,
    512,
)  # fp32 view of [pair][256 tagged u64 sum-of-squares slots: G2 group x m-tile]; zeros = no tag
MARLIN_BLOCK_M: dict[int, int] = {128: 16, 256: 16}


class Weights(TypedDict):
    w13: (
        torch.Tensor
    )  # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor  # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor  # float32 [256]
    w2: torch.Tensor  # uint8 [256, H, I/2]
    w2_sf: torch.Tensor  # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor  # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H]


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
    topk_ids: torch.Tensor  # int32 [M, 8]
    topk_weights: torch.Tensor  # float32 [M, 8]
    config: Config


N_EXPERTS = 256
TOP_K = 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8
H = 4096
I_DIM = 4096
KSTEPS = 256
WARPS = 8
MT = 2
LOCAL = 32
# Lossless nibble layout of one 32-bit fragment word: register j, half h -> bit positions of the
# code's (m, e0, e1, sign) bits. Layout L8 (agent_l8.md): cl15dx's layout with every bit b moved to P[b]; decoded
# with 2 rotates + 1 IMAD + 5 LOP3 (decode8 below), proven over all 2^32 words (research/moe_w4a16/l8/prove_l8.c).
LAYOUT = {
    0: ((25, 26, 27, 2), (9, 10, 11, 18)),
    1: ((28, 29, 30, 5), (12, 13, 14, 21)),
    2: ((6, 7, 8, 15), (22, 23, 24, 31)),
    3: ((4, 0, 1, 3), (20, 16, 17, 19)),
}

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ float fb_round(float x) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(0.f, x);
  return __uint_as_float(*reinterpret_cast<const uint32_t*>(&v));
}

namespace k0 {


namespace {
constexpr int NWARPS = 22, CWARPS = 16, MT = 1, KG = 8;   // 16-17: finishers (m-tile 0 / 1), 18-19: weight producers, 20: G2 fills, 21: publisher                   // 16 warps (4 per SM sub-partition, <= 128 registers): each owns one 16-row m-tile
constexpr int CHUNK = 576;                                                  // (k-group, m-tile): 512 B codes + 64 B scales
constexpr int STAGE = KG * MT * CHUNK;                                      // 4608 B: one warp's 16 rows x one 512-wide K-chunk (m-tile-major stream)
constexpr int SPLIT_KG = 2, STAGE_A = SPLIT_KG * MT * CHUNK;                // first copy: k-groups 0-1
constexpr int G1_GROUPS = 256;
constexpr long long EXPERT_BYTES = 384LL * 8 * 9216;                        // [group 0..383][K-chunk 0..7][9216]
constexpr int H = 4096, IDIM = 4096, TOPK = 8, NLOCAL = 32;
#ifndef NCF
#define NCF 1
#endif
// one compute instantiation per kernel: a kernel with several (NC = 1, 2, 4) refetches its code from HBM after
// every L2 flush (first iteration 8 us instead of 1.8); experts with more than 8 * NCF tokens become virtual experts
constexpr int MAXM = 8, MAXP = MAXM * TOPK, NT = NWARPS * 32;              // bs <= 8: <= 8 tokens per expert (one 8-column MMA chunk)
constexpr int RROW = 8192 + 16;                                             // B row stride: full K + 16 B (conflict-free ldmatrix)
constexpr int NRB = 2, MAXS2 = 4;                                          // K-reduction buffers (tasks in flight), G2 activation slots
// shared memory map (bytes)
constexpr int OFF_TMASK = 1024;                                             // mbarriers below: wfull[8][D], wempty[8][D], bfx, bfull2[4], rfree[2], rdone[2][2]
constexpr int HSTAGE = STAGE / 2, PSTAGE = 2 * HSTAGE, PRING = 4 * PSTAGE;   // warp half-stage, pair half-stage, pair ring
constexpr int OFF_MISC = 1152, OFF_TP = 1280, OFF_RED = 1408, OFF_RBUF = 1920;
constexpr int OFF_ROWTAB = 768;   // [32 expert slots][8] u8 G1 B rows: after the mbarriers (<= 96 x 8 B), before tmask   // OFF_MISC: [32] expert slot table
constexpr int OFF_B = OFF_RBUF + NRB * CWARPS * 128 * 4;                   // 18304: B rows (x, G2 activation slots)
template <int D, int BROWS> struct Lay {                                    // D half-stages per pair ring, BROWS B rows
  static constexpr int OFF_RING = (OFF_B + BROWS * RROW + 127) / 128 * 128;
  static constexpr int OFF_YSM = OFF_RING + 8 * D * PSTAGE;                 // [MAXP pairs][32 rows] y of this CTA's G2 group (own region:
                                                                           // x row 0 may still be read by the other m-tile's last G1 task)
  static constexpr int OFF_SRED = OFF_RBUF;                                 // [MAXP pairs][8] sum-of-squares partials: K-partial buffers
  static constexpr int SMEM = OFF_YSM + MAXP * 32 * 4;
};
static_assert(Lay<2, 16>::SMEM <= 232448 && MAXP * 8 * 4 <= NRB * CWARPS * 512, "shared memory");
// counters: two parity sets of CSET ints: [slot] G1 m-tiles done per expert slot, [C_G2] G2 m-tiles done; then the call counter
constexpr int C_G2 = 32, CSET = 40, C_START = 2 * CSET;
constexpr int G2_GROUPS = 128, SSLOTS = 256;
constexpr int C_START1 = C_START + 1, C_NP1 = C_START + 2;   // M == 1 call counter; pairs used per M == 1 region [2]                               // G2 32-row groups per expert; tagged ss slots per pair (group x m-tile)
constexpr int G1_TASKS = 512;                                               // G1 m-tiles per expert (256 groups x 2): count unit

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ unsigned long long ld_relaxed64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
// tagged sum-of-squares slot: {call tag (hi), fp32 value (lo)} as one strong 64-bit store / load (single-copy atomic)
__device__ __forceinline__ void st_tag(unsigned long long* p, uint32_t tag, float v) {
  st_relaxed64(p, ((unsigned long long)tag << 32) | __float_as_uint(v));
}
__device__ __forceinline__ void st_relaxed32(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 ld_relaxed_v4(const uint32_t* p) {   // four strong 32-bit loads (each validated on its own)
  uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ bool nz4(uint4 v) { return v.x != 0u && v.y != 0u && v.z != 0u && v.w != 0u; }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t bmul2b(uint32_t a, __nv_bfloat162 s) { __nv_bfloat162 r = __hmul2(u2b(a), s); return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t mad_hi(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// value * 2^-126 as bf16, exact (subnormal 0.5 included). Layout L8 (agent_l8.md): 8 instructions for 8 values,
// a[1] / a[0] one rotate + mask each, a[3] one IMAD = three disjoint left shifts (2, 7, 12: no carries) + 2 masks
__device__ __forceinline__ void decode8(uint32_t w, uint32_t* a) {
  a[2] = w & 0x81C081C0u;
  a[1] = __funnelshift_l(w, w, 10) & 0x81C081C0u;
  a[0] = __funnelshift_l(w, w, 13) & 0x81C081C0u;
  a[3] = ((w & 0x001B001Bu) * 4228u) & 0x81C081C0u;
}
// bf16x2 (s_g, s_g8) * 2^118 for k-step q of a scale word [s_g(2p), s_g(2p+1), s_g8(2p), s_g8(2p+1)]

// ---- packed scales (SPACK): [256 B: lane-major 8 bytes][k-group 4][512 B codes] per (m-tile, half) block ----
__device__ __forceinline__ __nv_bfloat162 spk_q0(uint32_t w) {   // bytes 0, 2 -> bf16x2 (s_g, s_g8) * 2^118: LOP3 + LEA
  return u2b((w & 0x007F007Fu) * 16u + 0x77007700u);
}
__device__ __forceinline__ __nv_bfloat162 spk_q1(uint32_t w) {   // bytes 1, 3: LOP3 + LEA.HI
  return u2b(mad_hi(w & 0x7F007F00u, 1u << 28, 0x77007700u));
}
template <int K4> __device__ __forceinline__ __nv_bfloat162 spk(uint2 sv) {
  const uint32_t w = K4 < 2 ? sv.x : sv.y;
  return (K4 & 1) ? spk_q1(w) : spk_q0(w);
}
#define SPK(k4, sv) ((k4) == 0 ? spk<0>(sv) : (k4) == 1 ? spk<1>(sv) : (k4) == 2 ? spk<2>(sv) : spk<3>(sv))
template <int Q> __device__ __forceinline__ __nv_bfloat162 scale_pair(uint32_t word) {
  if (Q == 0) return u2b((word & 0x007F007Fu) * 16u + 0x77007700u);
  return u2b(mad_hi(word & 0x7F007F00u, 1u << 28, 0x77007700u));
}

struct Params {
  const uint8_t* wstream; const float* gs13; const float* gs2;
  const __nv_bfloat16* x; const int* ids; const float* wts; const __nv_bfloat16* nw;
  __nv_bfloat16* inter; float* ybuf; float* ss; int* ctr; __nv_bfloat16* out;
  int M, local_start, max_pairs;
  long long* tstamp;
};
#define TSTAMP(k) do {} while (0)
#define TCYC_BEGIN
#define TCYC_END(k) do {} while (0)
// agent_smallbatch probe stamps: %globaltimer ns into p.tstamp[bid * 1024 + k] (layout in agent_smallbatch_probe.py)
#ifdef OKC_TIMING
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) :: "memory"); return t; }
#define SB(k) do { if (lane == 0 && p.tstamp) p.tstamp[(long long)bid * 1024 + (k)] = gtime(); } while (0)
#define SBL(k) do { if (p.tstamp) p.tstamp[(long long)bid * 1024 + (k)] = gtime(); } while (0)
#define SBV(k, v) do { if (p.tstamp) p.tstamp[(long long)bid * 1024 + (k)] = (v); } while (0)
#else
#define SB(k) do {} while (0)
#define SBL(k) do {} while (0)
#define SBV(k, v) do {} while (0)
#endif

template <int N> struct IC { static constexpr int value = N; };
__device__ __forceinline__ int nc_of(int n) { return n <= 8 ? 1 : n <= 16 ? 2 : n <= 32 ? 4 : 8; }
// cost of one iteration in quarters of a memory-bound one (hot iterations are tensor-bound)
__device__ __forceinline__ int cost_of(int nc) { return nc == 1 ? 19 : nc == 2 ? 21 : nc == 4 ? 28 : 58; }   // ~0.1 us units, measured

// half of one K-chunk (k-groups 4H .. 4H+3) of this warp's 32 rows against NC token chunks of 8: decode once, NC MMAs per
// k-step. B fragments for two k-steps at a time (ldmatrix.x4), one pair ahead of the decode.
template <int NC, int H>
__device__ __forceinline__ void chunk_half(const uint8_t* st, const uint32_t (&bb)[NC], float (&acc)[MT][NC][4], float (&acc2)[MT][NC][4],
                                           uint64_t* barB, int lane, bool split) {
  const int g = lane >> 2;
  uint32_t bp0[NC][4], bp1[NC][4];
#pragma unroll
  for (int c = 0; c < NC; ++c) ldsm_x4(bb[c], bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    const int kg = 4 * H + k4;
    if (split && kg == SPLIT_KG) mbar_wait(barB, 0);
    uint4 w4[MT];
    uint2 sc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint8_t* ch = st + (kg * MT + mt) * CHUNK;
      w4[mt] = reinterpret_cast<const uint4*>(ch)[lane];
      sc[mt] = reinterpret_cast<const uint2*>(ch + 512)[g];
    }
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;   // pair index within the half (0..7)
      if (pi + 1 < 8) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          const uint32_t ad = bb[c] + ((pi + 1) >> 1) * 128 + ((pi + 1) & 1) * 64;
          if (pi & 1) ldsm_x4(ad, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
          else ldsm_x4(ad, bp1[c][0], bp1[c][1], bp1[c][2], bp1[c][3]);
        }
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t w = e4 == 0 ? w4[mt].x : e4 == 1 ? w4[mt].y : e4 == 2 ? w4[mt].z : w4[mt].w;
          uint32_t a[4];
          decode8(w, a);
          const uint32_t word = e4 < 2 ? sc[mt].x : sc[mt].y;
          const __nv_bfloat162 sp = (e4 & 1) ? scale_pair<1>(word) : scale_pair<0>(word);
          a[0] = bmul2b(a[0], __low2bfloat162(sp)); a[2] = bmul2b(a[2], __low2bfloat162(sp));
          a[1] = bmul2b(a[1], __high2bfloat162(sp)); a[3] = bmul2b(a[3], __high2bfloat162(sp));
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            float* ac = e2 ? acc2[mt][c] : acc[mt][c];   // two independent chains
            if (pi & 1) mma16816(ac, a, bp1[c][e2 * 2], bp1[c][e2 * 2 + 1]);
            else mma16816(ac, a, bp0[c][e2 * 2], bp0[c][e2 * 2 + 1]);
          }
        }
      }
    }
  }
}

// RMSNorm, routing weights and sum over local experts: (token, half of H) units, 512 threads x 4 columns. Not inlined
// (one copy of its code), dry-run after routing (dry: no loads, no stores) so its instructions are cached at the end.
__device__ __noinline__ void combine_units(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                           const int16_t* tokpair, const float* ss, int M, int nblk, int bid, int tid, bool dry) {
  for (int u = bid; u < M * 2; u += nblk) {
    const int tok = u >> 1, h = (u & 1) * 2048 + tid * 4;
    int pp[TOPK];
    float sv[TOPK], wk[TOPK];
    float4 yv[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      pp[k] = dry ? -1 : (int)tokpair[tok * TOPK + k];
      const bool v = pp[k] >= 0;
      sv[k] = v ? __ldcg(ss + pp[k]) : 0.f;
      wk[k] = v ? __ldg(wts + tok * TOPK + k) : 0.f;
      yv[k] = v ? __ldcg(reinterpret_cast<const float4*>(ybuf + (long long)pp[k] * H + h)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const uint2 nwr = dry ? make_uint2(0u, 0u) : *reinterpret_cast<const uint2*>(nw + h);
    const __nv_bfloat162 nw01 = u2b(nwr.x), nw23 = u2b(nwr.y);
    const float wv[4] = {__low2float(nw01), __high2float(nw01), __low2float(nw23), __high2float(nw23)};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const float r = pp[k] >= 0 ? rsqrtf(sv[k] * (1.f / H) + 1e-8f) * wk[k] : 0.f;
      acc[0] += r * yv[k].x; acc[1] += r * yv[k].y; acc[2] += r * yv[k].z; acc[3] += r * yv[k].w;
    }
    __nv_bfloat162 o01 = __floats2bfloat162_rn(acc[0] * wv[0], acc[1] * wv[1]), o23 = __floats2bfloat162_rn(acc[2] * wv[2], acc[3] * wv[3]);
    uint2 ov;
    ov.x = *reinterpret_cast<uint32_t*>(&o01); ov.y = *reinterpret_cast<uint32_t*>(&o23);
    if (!dry) *reinterpret_cast<uint2*>(out + (long long)tok * H + h) = ov;
  }
}

// chunk_half with the half-stage's codes and scales loaded into registers first; `release` is called (whole warp)
// once they are in registers, before any decode, so the slot can be refilled while this warp computes.
template <int H, typename Rel>
__device__ __forceinline__ void chunk_half_r(const uint8_t* st, const uint32_t (&bb)[1], float (&acc)[MT][1][4], float (&acc2)[MT][1][4],
                                             int lane, Rel release) {
  const int g = lane >> 2, t4 = lane & 3;
  const uint8_t* hb = st + 4 * H * CHUNK;   // packed half block: scales (8 B per lane), then 4 x 512 B codes
  const uint2 sv = reinterpret_cast<const uint2*>(hb)[lane];
  uint4 w4[4];
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) w4[k4] = reinterpret_cast<const uint4*>(hb + 256 + k4 * 512)[lane];
  uint32_t bp0[4], bp1[4];
  ldsm_x4(bb[0], bp0[0], bp0[1], bp0[2], bp0[3]);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the half-stage's LDS reads before its TMA refill
  release();
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    const __nv_bfloat162 sp = SPK(k4, sv);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;
      if (pi + 1 < 8) {
        const uint32_t ad = bb[0] + ((pi + 1) >> 1) * 128 + ((pi + 1) & 1) * 64;
        if (pi & 1) ldsm_x4(ad, bp0[0], bp0[1], bp0[2], bp0[3]);
        else ldsm_x4(ad, bp1[0], bp1[1], bp1[2], bp1[3]);
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
        const uint32_t w = e4 == 0 ? w4[k4].x : e4 == 1 ? w4[k4].y : e4 == 2 ? w4[k4].z : w4[k4].w;
        uint32_t a[4];
        decode8(w, a);
        a[0] = bmul2b(a[0], __low2bfloat162(sp)); a[2] = bmul2b(a[2], __low2bfloat162(sp));
        a[1] = bmul2b(a[1], __high2bfloat162(sp)); a[3] = bmul2b(a[3], __high2bfloat162(sp));
        float* ac = e2 ? acc2[0][0] : acc[0][0];
        if (pi & 1) mma16816(ac, a, bp1[e2 * 2], bp1[e2 * 2 + 1]);
        else mma16816(ac, a, bp0[e2 * 2], bp0[e2 * 2 + 1]);
      }
    }
  }
}

// RMSNorm, routing weights and sum over local experts, one token per CTA iteration: 512 threads x 8 columns; each
// route's sum of squares of y * (1 + w) in one block reduction for all 8 routes (red: [16 warps][8] floats of smem).
__device__ __noinline__ void combine_tokens(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                            const int16_t* tokpair, float* red, int M, int nblk, int bid, int tid) {
  const int lane = tid & 31, warp = tid >> 5, h = tid * 8;
  float wv[8];
  {
    const uint4 q = *reinterpret_cast<const uint4*>(nw + h);
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) { const __nv_bfloat162 b2 = u2b(qq[j]); wv[2 * j] = __low2float(b2); wv[2 * j + 1] = __high2float(b2); }
  }
  for (int tok = bid; tok < M; tok += nblk) {
    float y[TOPK][8], ps[TOPK];
    int pp[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      pp[k] = tokpair[tok * TOPK + k];
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
      if (pp[k] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(ybuf + (long long)pp[k] * H + h);
        a = __ldcg(src); b = __ldcg(src + 1);
      }
      y[k][0] = a.x; y[k][1] = a.y; y[k][2] = a.z; y[k][3] = a.w; y[k][4] = b.x; y[k][5] = b.y; y[k][6] = b.z; y[k][7] = b.w;
      float sq = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const float v = y[k][j] * wv[j]; sq += v * v; }
      ps[k] = sq;
    }
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
#pragma unroll
      for (int d = 16; d; d >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], d);
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < TOPK; ++k) red[warp * TOPK + k] = ps[k];
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (pp[k] < 0) continue;
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[w * TOPK + k];
      const float r = rsqrtf(tot * (1.f / H) + 1e-8f) * __ldg(wts + tok * TOPK + k);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += r * y[k][j];
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");   // red is reused by the next token
    uint4 ov;
    uint32_t* o32 = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * j] * wv[2 * j], acc[2 * j + 1] * wv[2 * j + 1]);
      o32[j] = *reinterpret_cast<uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * H + h) = ov;
  }
}

__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// position of the k-th (0-based) set bit of m, -1 if m has <= k set bits
__device__ __forceinline__ int nth_bit(unsigned m, int k) {
  if (k >= __popc(m)) return -1;
  int pos = 0;
#pragma unroll
  for (int w = 16; w; w >>= 1) {
    const unsigned lo = m & ((1u << w) - 1u);
    const int c = __popc(lo);
    if (k >= c) { k -= c; m >>= w; pos += w; } else { m = lo; }
  }
  return pos;
}

template <int D, int BROWS>
__global__ void __launch_bounds__(NWARPS * 32, 1) fused_moe(Params p) {
  constexpr int OFF_RING = Lay<D, BROWS>::OFF_RING;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t4 = lane % 4;
  const int bid = blockIdx.x, nblk = gridDim.x;
  if (warp == 0) SB(5);
  else if (warp == CWARPS + 2) SB(0);
  else if (warp == CWARPS + 3) SB(11);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint64_t* wfull = bars;                                  // [8 pairs][D] weight half-stages landed
  uint64_t* wempty = bars + 8 * D;                         // [8 pairs][D] both warps of the pair done with it
  uint64_t* bfx = bars + 16 * D;                           // resident x
  uint64_t* bfull2 = bfx + 1;                              // [MAXS2] G2 activation slots
  uint64_t* rfree = bfull2 + MAXS2;                        // [NRB] K-partial buffer released (by the finisher)
  uint64_t* rdone = rfree + NRB;                           // [NRB][2] the 8 warps of an m-tile stored their partials
  uint64_t* sfree = rdone + 2 * NRB;                       // [MAXS2] G2 activation slot read by every warp (each compute warp arrives)
  uint64_t* xfreeb = sfree + MAXS2;                        // x no longer read (finisher arrives after the last G1 task)
  volatile int* parflag = reinterpret_cast<volatile int*>(smem + OFF_RED);   // [0] call parity + 1, set by the fill warp; [1] tasks published
  uint64_t* stored = xfreeb + 1;                           // [16] both finishers stored task j's results (j % 16)
  unsigned* tmask = reinterpret_cast<unsigned*>(smem + OFF_TMASK);   // [32] token bits per local expert
  int* eslot = reinterpret_cast<int*>(smem + OFF_MISC);    // [32] expert slot -> local expert (same values from every warp)
  int16_t* tokpair = reinterpret_cast<int16_t*>(smem + OFF_TP);
  float* rbuf = reinterpret_cast<float*>(smem + OFF_RBUF); // [NRB][16 warps][4][32] K partials
  uint8_t* bsm = smem + OFF_B;
  uint8_t* ringb = smem + OFF_RING;

  const int M = p.M, NE = M * TOPK;
  const bool producer = warp == CWARPS + 2 || warp == CWARPS + 3;
  if (producer) {
    // ---- weight producers first (warp 18 pairs 0-3, warp 19 pairs 4-7; lane = pair): routes, own ring barriers, copies ----
    const int pr0 = lane < NE ? __ldg(p.ids + lane) - p.local_start : -1;
    const int pr1 = lane + 32 < NE ? __ldg(p.ids + lane + 32) - p.local_start : -1;
    const int pp = (warp - CWARPS - 2) * 4 + lane;
    if (lane < 4) {
#pragma unroll
      for (int s = 0; s < D; ++s) { mbar_init(&wfull[pp * D + s], 1); mbar_init(&wempty[pp * D + s], 2); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
    asm volatile("bar.arrive 5, %0;" :: "r"(NWARPS * 32) : "memory");   // ring barriers initialised (the others bar.sync 5)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if (warp == CWARPS + 2) SB(1);
    unsigned em = ((unsigned)pr0 < (unsigned)NLOCAL ? 1u << pr0 : 0u) | ((unsigned)pr1 < (unsigned)NLOCAL ? 1u << pr1 : 0u);
    em = __reduce_or_sync(0xffffffffu, em);
    if (warp == CWARPS + 2 && em != 0x7fffffffu) SB(2);
    const int E = __popc(em), T1 = 256 * E;
    const int nG1 = (T1 - bid + nblk - 1) / nblk, nT = nG1 + (bid < G2_GROUPS ? E : 0);   // G1 round-robin, then G2(e, bid) for every e
    const int el = nth_bit(em, lane);                       // slot `lane`'s local expert
    for (int i = 0; i < 2 * nT; ++i) {
      const int j = i >> 1, hh = i & 1, sl = i % D, use = i / D;
      const int t = bid + nblk * j, g2 = j >= nG1;
      const int ei = g2 ? j - nG1 : t >> 8, grp = g2 ? bid : t & 255;
      const int ex = __shfl_sync(0xffffffffu, el, ei);
      if (lane < 4) {
        if (use > 0) mbar_wait(&wempty[pp * D + sl], (use - 1) & 1);
        const uint8_t* src = p.wstream + (long long)ex * EXPERT_BYTES + ((long long)(((g2 ? G1_GROUPS : 0) + grp) * 8 + pp) * 2 + hh) * PSTAGE;
        mbar_expect(&wfull[pp * D + sl], PSTAGE);
        bulk_g2s(ringb + (pp * D + sl) * PSTAGE, src, PSTAGE, &wfull[pp * D + sl], pol);
        if (i < 16) SBL(176 + (pp * 16 + i) * 3 + 2);   // E5: issue time of half-stage i (pair pp)
      }
      __syncwarp();
      if (i == 0 && warp == CWARPS + 2) SB(3);
      if (i == 1 && warp == CWARPS + 2) SB(4);
      if (i == 0 && warp == CWARPS + 3) SB(12);
    }
    return;
  }
  uint4 xv[MAXM];   // compute threads: x rows (uint4 tid of each row) loaded at entry, permuted into shared memory after routing
  if (tid < CWARPS * 32) {
#pragma unroll
    for (int r = 0; r < MAXM; ++r) if (r < M) xv[r] = __ldg(reinterpret_cast<const uint4*>(p.x + (long long)r * H) + tid);
  }
  // routes, loaded at entry: route threads (shared routing) and the producer warps (their own copy of the expert list)
  const int rid = tid < NE ? __ldg(p.ids + tid) - p.local_start : -1;
  uint64_t pol_act;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_act));
  if (warp == 0) {   // one mbarrier per lane: bfx, bfull2[4], rfree[2], rdone[4], sfree[4], xfreeb, stored[16] (contiguous)
    static_assert(1 + MAXS2 + NRB + 2 * NRB + MAXS2 + 1 + 16 == 32, "one barrier per lane");
    tmask[lane] = 0u;
    const int cnt = lane == 0 ? 1 : lane <= MAXS2 ? (M == 1 ? 2 : 1) : (lane > MAXS2 + NRB && lane <= MAXS2 + 3 * NRB) ? 8   // rdone: 8 warps
                  : (lane > MAXS2 + 3 * NRB && lane <= 2 * MAXS2 + 3 * NRB) ? CWARPS : 2;                                    // sfree: 16 warps
    mbar_init(bfx + lane, cnt);   // M == 1: two polling fill warps arrive on bfull2
    if (lane == 0) { parflag[0] = 0; parflag[1] = 0; }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    SB(13);
  }
  if (bid < G2_GROUPS && tid >= 64 && tid < 64 + M) {   // this CTA's output columns: warm L2 with the norm weights and topk weights
    if (tid == 64) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.nw + bid * 32));
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.wts + (tid - 64) * TOPK));
  }
  asm volatile("bar.sync 5, %0;" :: "r"(NWARPS * 32) : "memory");   // barriers initialised, masks zeroed (the producers only arrive)

  {
    // ---- routing (compute warps + finisher), per warp in registers: expert slot `lane` (local experts in id order) ----
    if ((unsigned)rid < (unsigned)NLOCAL) atomicOr(&tmask[rid], 1u << (tid / TOPK));
    asm volatile("bar.sync 1, %0;" :: "r"((CWARPS + 4) * 32) : "memory");   // routing masks complete (compute, finishers, fills, publisher)
    if (warp == 0) SB(6);
    const unsigned emask = __ballot_sync(0xffffffffu, tmask[lane] != 0u);
    const int E = __popc(emask);
    {
      const unsigned mine = tmask[lane];
      if (mine) eslot[__popc(emask & ((1u << lane) - 1u))] = lane;
    }
    __syncwarp();
    const int el = lane < E ? eslot[lane] : 0;
    const unsigned tml = lane < E ? tmask[el] : 0u;          // its tokens
    const int nl = __popc(tml);
    int bl = nl;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) { const int v = __shfl_up_sync(0xffffffffu, bl, d); if (lane >= d) bl += v; }
    bl -= nl;                                                // its first pair
    int nmax = nl;
#pragma unroll
    for (int d = 16; d; d >>= 1) nmax = max(nmax, __shfl_xor_sync(0xffffffffu, nmax, d));
    nmax = max(nmax, 1);
    // G2 activation slots: beside x if they fit (filled while G1 runs), else over x (filled once this CTA's G1 is done)
    // G2 activation slots: NS2e beside x (filled during G1), then NS2x inside the x rows (filled once x is released)
    const int NS2e = min(MAXS2, (BROWS - M) / nmax);
    const bool early = NS2e >= 1;   // always true with 16 rows and M <= 8
    const int NS2x = min(MAXS2 - NS2e, M / nmax);
    const int NS2 = NS2e + NS2x, srow0 = M;
    auto slotrow = [&](int sl) { return sl < NS2e ? srow0 + sl * nmax : (sl - NS2e) * nmax; };   // first B row of slot sl
    const int T1 = 256 * E;
    const int nG1 = (T1 - bid + nblk - 1) / nblk;            // G1 tasks t = bid + nblk j (round-robin over the grid)
    const int nG2 = bid < G2_GROUPS ? E : 0;                 // then G2(e, grp = bid) for every expert slot e
    const int nT = nG1 + nG2;
    const int kc = warp >> 1, mtw = warp & 1;                // this warp: K-chunk kc of m-tile mtw of every task
    auto task = [&](int j, int& g2, int& ei, int& grp) {     // local task j -> phase, expert slot, 32-row group
      const int t = bid + nblk * j;
      g2 = j >= nG1;
      ei = g2 ? j - nG1 : t >> 8;
      grp = g2 ? bid : t & 255;
    };
    {   // route -> pair for the combine (pairs: experts in id order, tokens ascending): the expert slot's first pair by shuffle
      const bool lr = (unsigned)rid < (unsigned)NLOCAL;
      const int b0 = __shfl_sync(0xffffffffu, bl, lr ? __popc(emask & ((1u << rid) - 1u)) : 0);
      if (tid < NE) tokpair[tid] = (int16_t)(lr ? b0 + __popc(tmask[rid] & ((1u << (tid / TOPK)) - 1u)) : -1);
    }

    if (warp < CWARPS) {
      if (tid < 256) {   // [expert slot][token column] -> x row of the G1 B operand (columns past ne re-read row of token 0)
        const int es = tid >> 3, c = tid & 7;
        const unsigned tm = __shfl_sync(0xffffffffu, tml, es);
        smem[OFF_ROWTAB + tid] = (uint8_t)(es < E ? nth_bit(tm, c < __popc(tm) ? c : 0) : 0);
      }
      {   // x, K-permuted per 64-wide group (32-bit words), resident for the CTA's G1 tasks
#pragma unroll
        for (int r = 0; r < MAXM; ++r) {
          if (r < M) {
            const uint32_t vv[4] = {xv[r].x, xv[r].y, xv[r].z, xv[r].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int ow = tid * 4 + c, w = ow & 31;
              const int pw = ((w >> 1) & 3) * 8 + (w >> 3) + (w & 1) * 4;
              *reinterpret_cast<uint32_t*>(bsm + r * RROW + ((ow & ~31) + pw) * 4) = vv[c];
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // x rows: generic stores, later overwritten by TMA (slots in x)
        asm volatile("bar.sync 4, %0;" :: "r"(CWARPS * 32) : "memory");
      }
      if (warp == 0) SB(7);
      if (warp == 0) SBV(14, nT);
      if (warp == 0) SBV(15, nG1);
      const uint32_t bsm_u = smem_u32(bsm);
      const uint32_t laneoff = (lane >> 4) * 32 + ((lane >> 3) & 1) * 16;   // ldmatrix.x4: matrix m = lane / 8 -> (k-step +m/2, k-half m%2)
      const int nn = lane & 7;                                                // this lane's B row (token column) for ldmatrix
      const int pr = warp >> 1;                                               // pair = K-chunk
      uint8_t* pring = ringb + pr * D * PSTAGE;
      int s2 = 0, ph2 = 0;   // G2 activation slot of the next G2 task and its phase (loop-carried, no runtime % / by NS2)
      for (int j = 0; j < nT; ++j) {
        int g2, ei, grp;
        task(j, g2, ei, grp);
        uint32_t rowoff;
        if (warp == 0 && j < 32) SB(16 + 4 * j);
        {
          if (!g2) {   // the nn-th token of the expert in resident x, from the row table
            rowoff = (uint32_t)smem[OFF_ROWTAB + ei * 8 + nn] * (uint32_t)RROW;
          } else {
            const int ne = __shfl_sync(0xffffffffu, nl, ei);
            rowoff = (uint32_t)((slotrow(s2) + (nn < ne ? nn : 0)) * RROW);
            mbar_wait(&bfull2[s2], ph2);
            if (warp == 0 && j < 32) SB(144 + j);
          }
        }
        float acc[MT][1][4], acc2[MT][1][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { acc[0][0][k] = 0.f; acc2[0][0][k] = 0.f; }
        uint32_t bb[1];
        bb[0] = bsm_u + kc * 1024 + rowoff + laneoff;
        {
          const int i = 2 * j, s0 = i % D, s1 = (i + 1) % D;
          mbar_wait(&wfull[pr * D + s0], (i / D) & 1);
          if (warp == 0 && j < 32) SB(17 + 4 * j);
          if (warp == 0 && j == 0) SB(8);
          chunk_half_r<0>(pring + s0 * PSTAGE + mtw * HSTAGE, bb, acc, acc2, lane,
                          [&] { __syncwarp(); if (lane == 0) { mbar_arrive1(&wempty[pr * D + s0]); if (i < 16) SBL(176 + (pr * 16 + i) * 3 + mtw); } });
          mbar_wait(&wfull[pr * D + s1], ((i + 1) / D) & 1);
          if (warp == 0 && j < 20) SB(740 + j);
          bb[0] += 512;
          chunk_half_r<1>(pring + s1 * PSTAGE + mtw * HSTAGE - HSTAGE, bb, acc, acc2, lane,   // reads k-groups 4-7 at +4 * CHUNK
                          [&] { __syncwarp(); if (lane == 0) { mbar_arrive1(&wempty[pr * D + s1]); if (i + 1 < 16) SBL(176 + (pr * 16 + i + 1) * 3 + mtw); } });
          if (g2) {   // this warp's last B read of the slot is done; advance the slot counter
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // its LDSM reads before the slot's TMA refill
            __syncwarp();
            if (lane == 0) mbar_arrive1(&sfree[s2]);
            if (++s2 == NS2) { s2 = 0; ph2 ^= 1; }
          }
        }
        if (warp == 0 && j < 32) SB(18 + 4 * j);
        if (j == 2) SB(700 + warp);
        if (j == nT - 1) SB(720 + warp);
        const int rb = j % NRB;
        if (j >= NRB) mbar_wait(&rfree[rb], ((j / NRB) - 1) & 1);
        reinterpret_cast<float4*>(rbuf)[(rb * CWARPS + warp) * 32 + lane] =   // this warp's slot, [lane][4]
            make_float4(acc[0][0][0] + acc2[0][0][0], acc[0][0][1] + acc2[0][0][1], acc[0][0][2] + acc2[0][0][2], acc[0][0][3] + acc2[0][0][3]);
        if (j == nG1 - 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // x's last LDSM reads: the finisher's xfreeb lets TMA refill x
        __syncwarp();
        if (lane == 0) mbar_arrive1(&rdone[rb * 2 + mtw]);   // release: the finisher reads the partials after 8 arrivals
      }
    } else if (warp <= CWARPS + 1) {
      // ---- finisher warps (m = warp - 16): per task, this m-tile's sums -> SwiGLU / y (+ sums of squares), publish ----
      const int m = warp - CWARPS;
      const float g13v = __ldg(p.gs13 + lane) * 256.f, g2v = __ldg(p.gs2 + lane) * 256.f;   // lane = local expert
      while (parflag[0] == 0) {}
      __threadfence_block();
      if (m == 0) SB(10);
      const uint32_t tag = (uint32_t)parflag[3];             // this call's slot tag (set before parflag[0])
      int* ctr = p.ctr + (parflag[0] - 1) * CSET;
      uint32_t* irow1 = reinterpret_cast<uint32_t*>(p.inter) + (MAXP + parflag[2] * 8) * (IDIM / 2);   // M == 1 region (b32 words)
      float* ysm = reinterpret_cast<float*>(smem + Lay<D, BROWS>::OFF_YSM);
      unsigned long long* slots = reinterpret_cast<unsigned long long*>(p.ybuf);
      for (int j = 0; j < nT; ++j) {
        int g2, ei, grp;
        task(j, g2, ei, grp);
        const int ex = __shfl_sync(0xffffffffu, el, ei), ne = __shfl_sync(0xffffffffu, nl, ei), base = __shfl_sync(0xffffffffu, bl, ei);
        const float gsv = __shfl_sync(0xffffffffu, g2 ? g2v : g13v, ex);
        const int rb = j % NRB, ph = (j / NRB) & 1;
        mbar_wait(&rdone[rb * 2 + m], ph);
        float sv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kc2 = 0; kc2 < 8; ++kc2) {
          const float4 a = reinterpret_cast<const float4*>(rbuf)[(rb * CWARPS + 2 * kc2 + m) * 32 + lane];
          sv[0] += a.x; sv[1] += a.y; sv[2] += a.z; sv[3] += a.w;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive1(&rfree[rb]);   // compute warps may store into this buffer again
        if (lane == 0) {   // every warp is done reading this task's activations
          if (!g2 && j == nG1 - 1) mbar_arrive1(xfreeb);
        }
        if (!g2) {
          const int col = (2 * grp + m) * 8 + g;   // rows g = gate col, g + 8 = up col
          const int cw = (col & 63) >> 1, pcol = (col & ~63) + (((cw >> 1) & 3) * 8 + (cw >> 3) + (cw & 1) * 4) * 2 + (col & 1);   // K-permuted
          if (M == 1) {   // token 0 (lanes t4 == 0): columns g, g + 1 (pcol, pcol + 1) as one strong b32 word, +0.0 -> -0.0
            const float gate = fb_round(sv[0] * gsv), up = fb_round(sv[2] * gsv);
            const __nv_bfloat16 hb = __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
            uint32_t hv = (uint32_t)*reinterpret_cast<const unsigned short*>(&hb);
            hv = hv ? hv : 0x8000u;
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hv, 4);   // column g + 1 (lane 4 (g + 1))
            if (t4 == 0 && (g & 1) == 0) st_relaxed32(irow1 + base * (IDIM / 2) + (pcol >> 1), hv | (hn << 16));
            __syncwarp();
            if (lane == 0) atomicAdd(ctr + ei, 1);   // relaxed hint for the fill warps (no fence: they validate every word)
          } else {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const int n = 2 * t4 + kk;
              if (n < ne) {
                const float gate = fb_round(sv[kk] * gsv), up = fb_round(sv[2 + kk] * gsv);
                p.inter[(long long)(base + n) * IDIM + pcol] = __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
              }
            }
            __syncwarp();
          }
        } else {
          float sq[2] = {0.f, 0.f};   // tokens 2 t4, 2 t4 + 1: sum over this m-tile's 16 rows of (y * (1 + w))^2
          {
            const int r0 = m * 16 + g, h = grp * 32 + r0;   // row of the CTA's 32-row G2 group (grp == bid)
            const float w0 = __bfloat162float(p.nw[h]), w1 = __bfloat162float(p.nw[h + 8]);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const float y0 = fb_round(sv[kk] * gsv), y1 = fb_round(sv[2 + kk] * gsv);
              sq[kk] += (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 4);
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 8);
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 16);
              const int n = 2 * t4 + kk;
              if (g == 0 && n < ne) st_tag(slots + (base + n) * SSLOTS + grp * 2 + m, tag, sq[kk]);   // no fence: tag-validated
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {   // then the y rows into shared memory (only this CTA's combine reads them)
              const int n = 2 * t4 + kk;
              if (n < ne) { ysm[(base + n) * 32 + r0] = fb_round(sv[kk] * gsv); ysm[(base + n) * 32 + r0 + 8] = fb_round(sv[2 + kk] * gsv); }
            }
          }
          __syncwarp();
        }
        if (m == 0 && j < 32) SB(19 + 4 * j);
        if (j == nT - 1) SB(560 + m);
        if (lane == 0 && M > 1) {   // results stored: hand task j to the publisher (at most 16 tasks ahead of it); M == 1: no publisher
          if (j >= 16) while (parflag[1] <= j - 16) __nanosleep(32);
          mbar_arrive1(&stored[j % 16]);
        }
      }
      // y of this CTA's G2 group (every pair) is in ysm: hand it to the combining compute warps
      if (bid < G2_GROUPS) asm volatile("bar.arrive 3, %0;" :: "r"((CWARPS + 2) * 32) : "memory");
    } else if (warp == CWARPS + 5 && M > 1) {
      // ---- publisher (lane 0): G1 counts per run of same-expert tasks, all G2 m-tiles at the end ----
      while (parflag[0] == 0) {}
      __threadfence_block();
      int* ctr = p.ctr + (parflag[0] - 1) * CSET;
      if (lane == 0) {
        int run = 0;
        int nrun = 0;
        for (int j = 0; j < nT; ++j) {
          mbar_wait(&stored[j % 16], (j / 16) & 1);
          int g2, ei, grp;
          task(j, g2, ei, grp);
          if (!g2) {
            run += 2;   // m-tiles
            int nxt = -1, ng = 0, ngrp = 0;
            if (j + 1 < nG1) task(j + 1, ng, nxt, ngrp);
            if (nxt != ei) {
              if (nrun < 16) SBL(600 + 2 * nrun);
              fence_acqrel(); atomicAdd(ctr + ei, run); run = 0;
              if (nrun < 16) SBL(601 + 2 * nrun);
              if (nrun < 16) SBV(632 + nrun, ei);
              ++nrun;
            }
          }
          parflag[1] = j + 1;
        }
        SBL(562);   // no G2 publish: the combine validates every sum-of-squares slot's tag
      }
    } else {
      // ---- fill warp: call parity, then each G2 task's activation rows once its slot is free and its expert's G1 done ----
      const int hf = warp - (CWARPS + 4);                   // M == 1: fill half (warp 20: 0, warp 21: 1)
      if (hf == 0) {
        unsigned cidx = 0, c1 = 0;
        if (lane == 0) {
          cidx = atomicAdd(reinterpret_cast<unsigned*>(p.ctr + C_START), 1u) / nblk;   // call index
          if (M == 1) c1 = atomicAdd(reinterpret_cast<unsigned*>(p.ctr + C_START1), 1u) / nblk;   // M == 1 call index
        }
        cidx = __shfl_sync(0xffffffffu, cidx, 0);
        c1 = __shfl_sync(0xffffffffu, c1, 0);
        SB(9);
        if (lane == 0) { parflag[3] = (int)(cidx + 1u); parflag[2] = (int)(c1 & 1u); __threadfence_block(); parflag[0] = (int)(cidx & 1u) + 1; }
        if (bid == 0) {   // zero the other parity's counters: the next call uses them
          int* oc = p.ctr + ((cidx & 1u) ^ 1u) * CSET;
          for (int i = lane; i < CSET; i += 32) oc[i] = 0;
        }
        if (M == 1) {   // zero this CTA's share of the rows the previous M == 1 call used (other region); record ours
          const int rp = (int)((c1 & 1u) ^ 1u), npp = min(p.ctr[C_NP1 + rp], 8);
          uint4* z = reinterpret_cast<uint4*>(p.inter + (long long)(MAXP + rp * 8) * IDIM);
          const int nz = npp * (IDIM * 2 / 16), per = (nz + nblk - 1) / nblk;   // uint4 units
          for (int i = bid * per + lane; i < min(nz, (bid + 1) * per); i += 32) z[i] = make_uint4(0u, 0u, 0u, 0u);
          const int npc = __reduce_add_sync(0xffffffffu, nl);   // pairs this call writes into its region
          if (bid == 0 && lane == 0) p.ctr[C_NP1 + (int)(c1 & 1u)] = npc;
        }
      }
      while (parflag[0] == 0) {}
      __threadfence_block();
      const int par = parflag[0] - 1;
      int* ctr = p.ctr + par * CSET;
      unsigned g1seen = 0u;
      if (M == 1) {
        // ---- M == 1: the fill warp and the publisher warp each poll half of every G2 task's inter row (zero-sentinel b32 words) ----
        const uint32_t* irow1 = reinterpret_cast<const uint32_t*>(p.inter) + (MAXP + parflag[2] * 8) * (IDIM / 2);
        for (int q = 0; q < nG2; ++q) {
          const int sl = q % NS2;
          if (q >= NS2) mbar_wait(&sfree[sl], ((q / NS2) - 1) & 1);
          int g2q, eq, gq;
          task(nG1 + q, g2q, eq, gq);
          const int base = __shfl_sync(0xffffffffu, bl, eq);
          if (!((g1seen >> eq) & 1u)) {   // hint: every G1 m-tile of the expert finished (relaxed counter, no ordering)
            if (lane == 0) while (ld_relaxed(ctr + eq) < G1_TASKS * 3 / 4) __nanosleep(32);   // then poll the row itself
            __syncwarp();
            if (hf == 0 && q < 8) SBL(660 + q);
            g1seen |= 1u << eq;
          }
          const uint32_t* src = irow1 + base * (IDIM / 2) + hf * 1024 + lane * 4;   // this half: 1024 words, 8 x 512 B per warp
          uint4 v[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = ld_relaxed_v4(src + i * 128);
          for (;;) {
            bool ok = true;
#pragma unroll
            for (int i = 0; i < 8; ++i) ok = ok && nz4(v[i]);
            if (__all_sync(0xffffffffu, ok)) break;
            __nanosleep(16);
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!nz4(v[i])) v[i] = ld_relaxed_v4(src + i * 128);
          }
          uint4* dst = reinterpret_cast<uint4*>(bsm + slotrow(sl) * RROW + hf * 4096 + lane * 16);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i * 32] = v[i];
          __syncwarp();
          if (lane == 0) mbar_arrive1(&bfull2[sl]);   // release: the compute warps acquire through the slot's mbarrier
          if (hf == 0 && q < 8) SBL(668 + q);
        }
      } else if (hf == 0) {
      for (int q = 0; q < nG2; ++q) {
        const int sl = q % NS2;
        if (q >= NS2) mbar_wait(&sfree[sl], ((q / NS2) - 1) & 1);
        else if (sl >= NS2e) mbar_wait(xfreeb, 0);   // first use of a slot inside the x rows: every G1 read of x is done
        int g2q, eq, gq;
        task(nG1 + q, g2q, eq, gq);
        const int ne = __shfl_sync(0xffffffffu, nl, eq), base = __shfl_sync(0xffffffffu, bl, eq);
        if (lane == 0) {
          if (q < 8) SBL(660 + q);   // fill q: slot free
          if (!((g1seen >> eq) & 1u)) {
            while (ld_acquire(ctr + eq) < G1_TASKS) __nanosleep(32);
            asm volatile("fence.proxy.async.global;" ::: "memory");   // inter written by the generic proxy, read by the TMA
            g1seen |= 1u << eq;
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the slot's generic (ldmatrix) reads before the TMA rewrite
          mbar_expect(&bfull2[sl], ne * 8192);
          if (q < 8) SBL(668 + q);   // fill q: G1 of its expert seen, copy issued
        }
        __syncwarp();
        if (lane < ne) bulk_g2s(bsm + (slotrow(sl) + lane) * RROW, p.inter + (long long)(base + lane) * IDIM, 8192, &bfull2[sl], pol_act);
      }
      }
    }
    // ---- RMSNorm, routing weights and sum over local experts for this CTA's 32 columns (G2 group bid), every token ----
    if (warp < CWARPS && bid < G2_GROUPS) {
      const int tok = tid >> 5, col = bid * 32 + lane;   // combine thread (tid < 32 M): warp tok, lane = column of the group
      float wk[TOPK], nwv = 0.f;                          // its routing weights and norm weight, loaded before any wait
#pragma unroll
      for (int k = 0; k < TOPK; ++k) wk[k] = tid < 32 * M ? __ldg(p.wts + tok * TOPK + k) : 0.f;
      if (tid < 32 * M) nwv = __bfloat162float(p.nw[col]);
      asm volatile("bar.sync 3, %0;" :: "r"((CWARPS + 2) * 32) : "memory");   // the finishers stored every pair's y in ysm
      if (warp == 0) SB(565);
      const uint32_t tag = (uint32_t)parflag[3];
      const int NP = __reduce_add_sync(0xffffffffu, nl);    // local pairs (lanes >= E hold 0)
      const unsigned long long* slots = reinterpret_cast<const unsigned long long*>(p.ybuf);
      float* sred = reinterpret_cast<float*>(smem + Lay<D, BROWS>::OFF_SRED);   // [pair][8 groups of 32 slots]
      // slot s = tid + 512 k: pair 2k + (tid >= 256), group (warp & 7) of 32 consecutive slots; one coalesced 256-B load per warp
      for (int k0 = 0; 2 * k0 < NP; k0 += 8) {
        unsigned long long w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int s = tid + 512 * (k0 + u);
          w[u] = s < NP * SSLOTS ? ld_relaxed64(slots + s) : ((unsigned long long)tag << 32);
        }
        for (;;) {   // warp-uniform: reload every invalid word of the batch at once
          bool ok = true;
#pragma unroll
          for (int u = 0; u < 8; ++u) ok = ok && (uint32_t)(w[u] >> 32) == tag;
          if (__all_sync(0xffffffffu, ok)) break;
#pragma unroll
          for (int u = 0; u < 8; ++u) if ((uint32_t)(w[u] >> 32) != tag) w[u] = ld_relaxed64(slots + tid + 512 * (k0 + u));
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int s = tid + 512 * (k0 + u);
          float v = __uint_as_float((uint32_t)w[u]);
#pragma unroll
          for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
          if (lane == 0 && s < NP * SSLOTS) sred[(s >> 8) * 8 + (warp & 7)] = v;
        }
      }
      if (warp == 0) SB(564);
      asm volatile("bar.sync 4, %0;" :: "r"(CWARPS * 32) : "memory");   // every pair's partials in sred
      if (tid < 32 * M) {
        const float* ysm = reinterpret_cast<const float*>(smem + Lay<D, BROWS>::OFF_YSM);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          const int pr = tokpair[tok * TOPK + k];
          if (pr >= 0) {
            float tot = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) tot += sred[pr * 8 + q];
            acc += rsqrtf(tot * (1.f / H) + 1e-8f) * wk[k] * ysm[pr * 32 + lane];
          }
        }
        p.out[(long long)tok * H + col] = __float2bfloat16(acc * nwv);
      }
      if (warp == 0) SB(566);
    }
  }
  if (tid == 0) SBL(567);
  if (tid == 0) SBV(801, D);
}
}  // namespace

#ifdef OKC_TIMING
long long* g_tstamp = nullptr;
void set_tstamp(torch::Tensor t) { g_tstamp = reinterpret_cast<long long*>(t.data_ptr<int64_t>()); }
#endif

void run(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
         torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out,
         int64_t M, int64_t local_start, int64_t grid) {
  Params p;
  p.wstream = wstream.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()); p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.ctr = ctr.data_ptr<int>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.M = (int)M; p.local_start = (int)local_start; p.max_pairs = (int)(ss.numel() / 2); p.tstamp = nullptr;
#ifdef OKC_TIMING
  p.tstamp = g_tstamp;
#endif
  TORCH_CHECK(M <= MAXM && ctr.numel() >= C_START + 1 && grid >= G2_GROUPS && ybuf.numel() >= (long long)MAXP * SSLOTS * 2, "fused v2l_b: M / ctr / grid / slots out of range");
  TORCH_CHECK(inter.numel() >= (long long)(MAXP + 16) * IDIM && ctr.numel() >= C_NP1 + 2, "fused v2l_b: inter / ctr scratch too small");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fused_moe<2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<2, 16>::SMEM);
    attr = true;
  }
  fused_moe<2, 16><<<(int)grid, NWARPS * 32, Lay<2, 16>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

}  // namespace k0
#undef NCF
#undef SB
#undef SBL
#undef SBV
#undef SPK
#undef TCYC_BEGIN
#undef TCYC_END
#undef TSTAMP

#undef NCF
#undef SPK
#undef TCYC_BEGIN
#undef TCYC_END
#undef TSTAMP

namespace k2 {


namespace {
#define STARTUP_MODE 0   // 0: weights after the grid count, 1: after this CTA's count release
#define PREFILL 0   // consumers write this CTA's first two G1 B entries straight into the ring
#define STAGGER 0   // first use of weight slots 2/3 waits for slots 0/1 to land
// 12 warps: 0-7 consumers (two warpgroups, 32 rows each), 8 weight producer, 9 activation producer, 10 publisher,
// 11 tile claimer. setmaxnreg moves registers from the producer warpgroup to the consumers.
constexpr int CWARPS = 16, NWARPS = 20, NT = NWARPS * 32;
constexpr int MT = 1, KG = 8, CHUNK = 576;
constexpr int GSTAGE = 9216;                                                // a 32-row group's K-chunk in the stream (2 m-tiles)
constexpr int STAGE = KG * MT * CHUNK;                                      // 9216: a warp's 32 rows x one 512-wide K-chunk
constexpr int HSTAGE = STAGE / 2;                                           // 4608: half a K-chunk (k-groups 0-3 | 4-7)
constexpr int NSW = 4;                                                      // half-stages per consumer warp pair
constexpr int NSK = NSW / 2, KSTAGE = 2 * 2 * HSTAGE;                       // v16zxs: K-chunk slots per pair (9216 B, same ring)
static_assert(!PREFILL && !STAGGER, "v16zxs: K-chunk slots and entries assume neither");
constexpr int G1_GROUPS = 256;
constexpr long long EXPERT_BYTES = 384LL * 8 * GSTAGE;                       // [group 0..383][K-chunk 0..7][9216]
constexpr int H = 4096, IDIM = 4096, TOPK = 8, NLOCAL = 32;
constexpr int MAXM = 256, MW = MAXM / 32, MAXP = MAXM * TOPK, MAXV = 64, VTOK = 64;   // virtual experts: <= 64 tokens
constexpr int NPPAD = MAXP + 8 * MAXV;                                      // padded activation rows per half-chunk (virtual experts rounded to 8)
constexpr int NMETA = 32, NTL = 16, NTD = 8;                                // activation entry slots, tile-list slots, tile-done barriers
// shared memory map
constexpr int OFF_ROUTE = 2048;   // ints: cnt off vexp vbase vcnt vcost vorder misc meta mend tseq tval
constexpr int OFF_MASK = 4608, OFF_WPRE = 5632, OFF_PTOK = 6144, OFF_TP = OFF_PTOK + MAXP * 2;
constexpr int NPAIR = CWARPS / 2, PSTAGE = 2 * HSTAGE;                     // warp pairs share a ring of 4608-B half-stages
constexpr int OFF_RING = OFF_TP + MAXP * 2, OFF_B = OFF_RING + NPAIR * NSW * PSTAGE;
constexpr int SMEM = 232448, BREG = SMEM - OFF_B;                           // activation byte ring
static_assert((2 * CWARPS * NSW + 2 * NMETA + NTD) * 8 <= OFF_ROUTE && OFF_ROUTE + 609 * 4 + 64 <= OFF_MASK && OFF_B % 1024 == 0 && BREG % 1024 == 0, "smem map");
// counters: two parity sets of CSET ints ([v] G1 tile-warps done per virtual expert, [C_G2] G2 tile-warps done), then the call counter
// [C_CQ] combine slots taken; G2 items published per virtual expert v: ((int*)ss)[v * G2E_STRIDE], one 128-B line each
constexpr int C_G2 = MAXV, C_Q = MAXV + 1, C_GATH = MAXV + 2, C_CQ = MAXV + 3, CSET = MAXV + 8, C_START = 2 * CSET;
constexpr int G2E_STRIDE = 32;
constexpr int G2_DONE = 32;                                                // G2 items per virtual expert (16 tiles x 2 halves)
#define SHARE_MODE 1   // 1: the first CTA to finish publishes the combine order, later ones copy it; 0: each computes it
__device__ int g_share_order = SHARE_MODE;   // read with a volatile load: the mode is data, not code
constexpr int OSH = 160, OSTRIDE = 140;      // ctr ints: per call parity [ready][writer][order: 128 ints = 256 int16]
constexpr int G1_DONE = 32 * CWARPS;                                       // 32 tiles x 8 warps per virtual expert

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wg_rs24(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs32(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs40(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\nwgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs48(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs56(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\nwgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs64(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int N> __device__ __forceinline__ void wg_rs(float* c, const uint32_t* a, uint64_t d) {
  if constexpr (N == 24) wg_rs24(c, a, d); else if constexpr (N == 32) wg_rs32(c, a, d); else if constexpr (N == 40) wg_rs40(c, a, d); else if constexpr (N == 48) wg_rs48(c, a, d); else if constexpr (N == 56) wg_rs56(c, a, d); else if constexpr (N == 64) wg_rs64(c, a, d);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t desc_of(uint32_t a) {   // K-major, 128B swizzle, SBO 1024 B (8 rows x 128 B)
  return (uint64_t)((a & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// byte offset of element (row n, permuted 32-bit word pw) inside an atom of a v block: 128B swizzle on 16-B chunks
__device__ __forceinline__ int swz(int n, int pw) { return n * 128 + ((((pw >> 2) ^ (n & 7))) << 4) + (pw & 3) * 4; }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory"); }
__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, uint32_t n) {   // n arrivals at once (null entries)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t phase) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return r != 0;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void red_add(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t bmul2b(uint32_t a, __nv_bfloat162 s) { __nv_bfloat162 r = __hmul2(u2b(a), s); return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t mad_hi(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// value * 2^-126 as bf16, exact (subnormal 0.5 included). Layout L8 (agent_l8.md): 8 instructions for 8 values,
// a[1] / a[0] one rotate + mask each, a[3] one IMAD = three disjoint left shifts (2, 7, 12: no carries) + 2 masks
__device__ __forceinline__ void decode8(uint32_t w, uint32_t* a) {
  a[2] = w & 0x81C081C0u;
  a[1] = __funnelshift_l(w, w, 10) & 0x81C081C0u;
  a[0] = __funnelshift_l(w, w, 13) & 0x81C081C0u;
  a[3] = ((w & 0x001B001Bu) * 4228u) & 0x81C081C0u;
}
// bf16x2 (s_g, s_g8) * 2^118 for k-step q of a scale word [s_g(2p), s_g(2p+1), s_g8(2p), s_g8(2p+1)]

// ---- packed scales (SPACK): [256 B: lane-major 8 bytes][k-group 4][512 B codes] per (m-tile, half) block ----
__device__ __forceinline__ __nv_bfloat162 spk_q0(uint32_t w) {   // bytes 0, 2 -> bf16x2 (s_g, s_g8) * 2^118: LOP3 + LEA
  return u2b((w & 0x007F007Fu) * 16u + 0x77007700u);
}
__device__ __forceinline__ __nv_bfloat162 spk_q1(uint32_t w) {   // bytes 1, 3: LOP3 + LEA.HI
  return u2b(mad_hi(w & 0x7F007F00u, 1u << 28, 0x77007700u));
}
template <int K4> __device__ __forceinline__ __nv_bfloat162 spk(uint2 sv) {
  const uint32_t w = K4 < 2 ? sv.x : sv.y;
  return (K4 & 1) ? spk_q1(w) : spk_q0(w);
}
#define SPK(k4, sv) ((k4) == 0 ? spk<0>(sv) : (k4) == 1 ? spk<1>(sv) : (k4) == 2 ? spk<2>(sv) : spk<3>(sv))
template <int Q> __device__ __forceinline__ __nv_bfloat162 scale_pair(uint32_t word) {
  if (Q == 0) return u2b((word & 0x007F007Fu) * 16u + 0x77007700u);
  return u2b(mad_hi(word & 0x7F007F00u, 1u << 28, 0x77007700u));
}

struct Params {
  const uint8_t* wstream; const float* gs13; const float* gs2;
  const __nv_bfloat16* x; const int* ids; const float* wts; const __nv_bfloat16* nw;
  __nv_bfloat16* inter; float* ybuf; float* ss; int* ctr; __nv_bfloat16* out;
  int M, local_start, max_pairs;
  long long* tstamp;
};
#ifdef OKC_TIMING
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long gtime_dep(int r) { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) : "r"(r)); return t; }
// tail stamps: per CTA 256 slots after the probe's tile logs (probe_tail.py reads them)
#define TLP(pp) ((pp).tstamp ? (pp).tstamp + (long long)gridDim.x * 120 + 512 + (long long)blockIdx.x * 256 : (long long*)nullptr)
#define TLS(pp, k) do { long long* _t = TLP(pp); if (_t) _t[k] = gtime(); } while (0)
#define TLV(pp, k, v) do { long long* _t = TLP(pp); if (_t) _t[k] = (v); } while (0)
#define TSTAMP(k) do { if (lane == 0) ts[k] = gtime(); } while (0)
#define TCYC_BEGIN long long _c0 = clock64();
#define TCYC_END(k) do { if (lane == 0) ts[k] += clock64() - _c0; } while (0)
#else
#define TLS(pp, k) do {} while (0)
#define TLV(pp, k, v) do {} while (0)
#define TSTAMP(k) do {} while (0)
#define TCYC_BEGIN
#define TCYC_END(k) do {} while (0)
#endif
#ifdef OKC_TAILLITE   // probe-only tail stamps at [cta * 256 + 200 + k] of the timing region
#ifndef OKC_TIMING
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long gtime_dep(int r) { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) : "r"(r)); return t; }
#endif
#define LITEP(pp) ((pp).tstamp ? (pp).tstamp + (long long)gridDim.x * 120 + 512 + (long long)blockIdx.x * 256 + 200 : (long long*)nullptr)
#define LITE(pp, k) do { long long* _l = LITEP(pp); if (_l) _l[k] = gtime(); } while (0)
#else
#define LITE(pp, k) do {} while (0)
#endif

template <int N> struct IC { static constexpr int value = N; };
__device__ __forceinline__ int nc_of(int n) { return (n + 7) / 8; }
__device__ __forceinline__ int cost_of(int nc) { return 19 + (39 * (nc - 1)) / 7; }   // NC1 1.9 us .. NC8 5.8 us per iteration

// half of one K-chunk (k-groups 4H .. 4H+3) of this warp's 32 rows against NC token chunks of 8. st + (kg * MT + mt) * CHUNK
// addresses k-group kg's data (the caller offsets st for half-stages).
template <int NC, int H>
__device__ __forceinline__ void chunk_half(const uint8_t* st, const uint32_t (&bb)[NC], uint32_t xo, float (&acc)[MT][NC][4], int lane) {
  constexpr bool DB = NC <= 4;   // B fragments for the next pair prefetched (registers permitting)
  constexpr uint32_t AS = NC * 1024;   // atom stride: NC * 8 rows x 128 B
  const int g = lane >> 2, t4 = lane & 3;
  uint32_t bp0[NC][4], bp1[DB ? NC : 1][4];
  if constexpr (DB) {
#pragma unroll
    for (int c = 0; c < NC; ++c) ldsm_x4(bb[c] + xo, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
  }
  static_assert(MT == 1, "SPACK half blocks assume one m-tile per warp");
  const uint8_t* hb = st + 4 * H * CHUNK;   // packed half block: scales (8 B per lane), then 4 x 512 B codes
  const uint2 sv = reinterpret_cast<const uint2*>(hb)[lane];
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    uint4 w4[MT];
    __nv_bfloat162 sp[MT];   // permuted K: this thread's 16 values per row in the k-group are NVFP4 group 4 kg + t4
    w4[0] = reinterpret_cast<const uint4*>(hb + 256 + k4 * 512)[lane];
    sp[0] = SPK(k4, sv);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;
      if constexpr (DB) {
        if (pi + 1 < 8) {
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const uint32_t ad = bb[c] + ((pi + 1) >> 1) * AS + (xo ^ (((pi + 1) & 1) << 6));
            if (pi & 1) ldsm_x4(ad, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
            else ldsm_x4(ad, bp1[c][0], bp1[c][1], bp1[c][2], bp1[c][3]);
          }
        }
      } else {
#pragma unroll
        for (int c = 0; c < NC; ++c) ldsm_x4(bb[c] + (pi >> 1) * AS + (xo ^ ((pi & 1) << 6)), bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t w = e4 == 0 ? w4[mt].x : e4 == 1 ? w4[mt].y : e4 == 2 ? w4[mt].z : w4[mt].w;
          uint32_t a[4];
          decode8(w, a);
          a[0] = bmul2b(a[0], __low2bfloat162(sp[mt])); a[2] = bmul2b(a[2], __low2bfloat162(sp[mt]));
          a[1] = bmul2b(a[1], __high2bfloat162(sp[mt])); a[3] = bmul2b(a[3], __high2bfloat162(sp[mt]));
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            if (DB && (pi & 1)) mma16816(acc[mt][c], a, bp1[DB ? c : 0][e2 * 2], bp1[DB ? c : 0][e2 * 2 + 1]);
            else mma16816(acc[mt][c], a, bp0[c][e2 * 2], bp0[c][e2 * 2 + 1]);
          }
        }
      }
    }
  }
}

// half of one K-chunk with register-A WGMMA: this warp decodes its 16 rows, its warpgroup multiplies 64 rows x N tokens.
// bent: shared address of the half's activation entry (4 atoms of N rows x 128 B, 1024-B aligned).
template <int NC, int H>
__device__ __forceinline__ void chunk_half_wg(const uint8_t* st, uint32_t bent, float (&acc)[MT][NC][4], int lane) {
  constexpr int N = NC * 8;
  const uint8_t* hb = st + 4 * H * CHUNK;
  const uint2 sv = reinterpret_cast<const uint2*>(hb)[lane];
  float* ac = &acc[0][0][0];
  uint32_t A[4][4];
  auto decg = [&](auto k4c) {
    constexpr int k4 = decltype(k4c)::value;
    const uint4 w4 = reinterpret_cast<const uint4*>(hb + 256 + k4 * 512)[lane];
    const __nv_bfloat162 sp = SPK(k4, sv);
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      const uint32_t w = e4 == 0 ? w4.x : e4 == 1 ? w4.y : e4 == 2 ? w4.z : w4.w;
      decode8(w, A[e4]);
      A[e4][0] = bmul2b(A[e4][0], __low2bfloat162(sp)); A[e4][2] = bmul2b(A[e4][2], __low2bfloat162(sp));
      A[e4][1] = bmul2b(A[e4][1], __high2bfloat162(sp)); A[e4][3] = bmul2b(A[e4][3], __high2bfloat162(sp));
    }
  };
  const uint64_t d0 = desc_of(bent);
  decg(IC<0>{});
#define WG_KG(K4)                                                                              \
  wg_fence();                                                                                  \
  _Pragma("unroll") for (int j = 0; j < 4; ++j) wg_rs<N>(ac, A[j], d0 + (uint64_t)((((K4) * N * 128) + j * 32) >> 4)); \
  wg_commit();                                                                                 \
  wg_wait<1>();
  WG_KG(0) decg(IC<1>{});
  WG_KG(1) decg(IC<2>{});
  WG_KG(2) decg(IC<3>{});
  WG_KG(3)
#undef WG_KG
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NC * 4; ++i) asm volatile("" : "+f"(ac[i]) :: "memory");
}

// Combine order, computed by the 512 consumer threads once this CTA's work loop ends (about 1 us of idle time): tokens by
// the G2 position of their last-finishing virtual expert (no local route: first), stable in token order.
__device__ __forceinline__ void combine_order(int16_t* corder, int16_t* cnt, int* base, int* posv, const int* vorder, const int* vbase,
                                              const int16_t* tokpair, int V, int M, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < V; i += 512) posv[vorder[i]] = i;
  for (int i = tid; i < 8 * 65; i += 512) cnt[i] = 0;
  asm volatile("bar.sync 2, 512;" ::: "memory");
  int kk = 65;   // bucket: 0 no local route, 1 + G2 position of the token's last virtual expert; 65 past M
  unsigned m = 0;
  if (warp < 8) {   // token tid
    if (tid < M) {
      kk = 0;
      for (int k = 0; k < TOPK; ++k) {
        const int pp = tokpair[tid * TOPK + k];
        if (pp >= 0) {
          int lo = 0, hi = V - 1;
          while (lo < hi) { const int md = (lo + hi + 1) >> 1; if (vbase[md] <= pp) lo = md; else hi = md - 1; }
          kk = max(kk, 1 + posv[lo]);
        }
      }
    }
    m = __match_any_sync(0xffffffffu, kk);
    if (kk < 65 && lane == __ffs(m) - 1) cnt[warp * 65 + kk] = (int16_t)__popc(m);   // [warp][bucket] counts
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp == 0) {   // bucket starts
    int a = 0, b = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { a += cnt[w * 65 + lane]; b += cnt[w * 65 + lane + 32]; }
    int ia = a, ib = b;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int xa = __shfl_up_sync(0xffffffffu, ia, d), xb = __shfl_up_sync(0xffffffffu, ib, d);
      if (lane >= d) { ia += xa; ib += xb; }
    }
    const int ta = __shfl_sync(0xffffffffu, ia, 31), tb = __shfl_sync(0xffffffffu, ib, 31);
    base[lane] = ia - a; base[lane + 32] = ta + ib - b;
    if (lane == 0) base[64] = ta + tb;
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp < 8 && kk < 65) {
    int pos = base[kk] + __popc(m & ((1u << lane) - 1u));
    for (int w = 0; w < warp; ++w) pos += cnt[w * 65 + kk];
    corder[pos] = (int16_t)tid;
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
}

// RMSNorm, routing weights and sum over local experts, two tokens per slot: 512 threads x 8 columns. The slot's routes go
// in chunks of 4: their y rows are loaded into registers, their sums of squares of y * (1 + w) reduced in one block
// reduction (smem double-buffered across chunks), and the normalized, weighted rows accumulated; y is read once.
// Slots follow corder (readiness order) and are taken from a grid-wide queue; one lane per distinct virtual expert of the
// slot waits (acquire) until all of its G2_DONE items are published, so a slot is combined as soon as its tokens are final.
__device__ __noinline__ void combine_slots(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                           const int16_t* tokpair, const int* vorder, const int* vbase, int* posv, int V, int* ctr,
                                           const int* g2e, uint8_t* smem, int M, int share, int* osh, int tid
#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
                                           , long long* tl
#endif
                                           ) {
  const int lane = tid & 31, warp = tid >> 5, h = tid * 8;
  float* red = reinterpret_cast<float*>(smem + OFF_PTOK);   // [2 buffers][16 warps][4 routes] sums of squares, then the entry list
  int16_t* corder = reinterpret_cast<int16_t*>(smem + OFF_MASK);
  int* lp = reinterpret_cast<int*>(red + 256);
  int* lt = lp + 16;
  float* lw = reinterpret_cast<float*>(lt + 16);
  int* ln = reinterpret_cast<int*>(lw + 16);   // [0] entries (-1: no slot left), [1] [2] the slot's tokens (-1: none)
  float wv[8];
  {
    const uint4 q = *reinterpret_cast<const uint4*>(nw + h);
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) { const __nv_bfloat162 b2 = u2b(qq[j]); wv[2 * j] = __low2float(b2); wv[2 * j + 1] = __high2float(b2); }
  }
  const int nslots = M;   // one token per slot
#ifdef OKC_TIMING
  int nsl = 0;
#endif
  int snext = 0;   // warp 0 lane 0: the next slot, taken while the current one finishes (its round trip is hidden)
  if (tid == 0) snext = atomicAdd(ctr + C_CQ, 1);
  // the combine order: copy it when a CTA that finished earlier published it, else compute it (and publish it if first)
  if (tid == 0) ln[3] = share ? ld_acquire(osh) : 0;
  asm volatile("bar.sync 2, 512;" ::: "memory");
  const int copied = ln[3];
  if (copied) {
    for (int i = tid; i < (M + 1) >> 1; i += 512) reinterpret_cast<int*>(corder)[i] = __ldcg(osh + 2 + i);
    asm volatile("bar.sync 2, 512;" ::: "memory");
  } else {
    combine_order(corder, reinterpret_cast<int16_t*>(smem + OFF_PTOK + 2048), reinterpret_cast<int*>(smem + OFF_WPRE), posv, vorder,
                  vbase, tokpair, V, M, tid);
    if (share && warp == 0) {
      int w = 0;
      if (lane == 0) w = atomicCAS(osh + 1, 0, 1);
      w = __shfl_sync(0xffffffffu, w, 0);
      if (w == 0) {   // first here: publish it (this CTA is idle; the fence is off every critical path)
        for (int i = lane; i < (M + 1) >> 1; i += 32) osh[2 + i] = reinterpret_cast<const int*>(corder)[i];
        __syncwarp();
        if (lane == 0) { fence_acqrel(); atomicExch(osh, 1); }
      }
    }
  }
#ifdef OKC_TAILLITE
  int nlite = 0;
  if (tl && tid == 0) { tl[6] = gtime(); tl[12] = copied; }   // combine order done (copied or computed)
#endif
  for (;;) {
    if (warp == 0) {
      const int s = __shfl_sync(0xffffffffu, snext, 0);
#ifdef OKC_TIMING
      const long long tpop = gtime_dep(s);
#endif
      if (s >= nslots) {
        if (lane == 0) ln[0] = -1;
#ifdef OKC_TAILLITE
        if (tl && lane == 0) tl[11] = nlite;
#endif
#ifdef OKC_TIMING
        if (tl && lane == 0) { tl[16] = tpop; tl[10] = nsl; }
#endif
      } else {
        const int t = 0, k = lane & 7;
        const int tok = lane < 8 ? (int)corder[s] : -1;   // lanes 0-7: the token's 8 routes
        const int pp = tok >= 0 ? (int)tokpair[tok * TOPK + k] : -1;
        const unsigned bal = __ballot_sync(0xffffffffu, pp >= 0);
        float wg = 0.f;
        int vv = -1;
        if (pp >= 0) {
          wg = __ldg(wts + tok * TOPK + k);
          int lo = 0, hi = V - 1;   // virtual expert of pair pp: last v with vbase[v] <= pp
          while (lo < hi) { const int md = (lo + hi + 1) >> 1; if (vbase[md] <= pp) lo = md; else hi = md - 1; }
          vv = lo;
        }
        const unsigned vm = __match_any_sync(0xffffffffu, vv);
        if (pp >= 0 && lane == __ffs(vm) - 1)   // one poller per distinct virtual expert: all of its G2 items published
          while (ld_acquire(g2e + vv * G2E_STRIDE) < G2_DONE) __nanosleep(128);
        if (pp >= 0) {
          const int e = __popc(bal & ((1u << lane) - 1u));
          lp[e] = pp; lt[e] = t; lw[e] = wg;
        }
        if (lane == 0) {
          ln[0] = __popc(bal);
          ln[1] = (int)corder[s];
          ln[2] = -1;
        }
        __syncwarp();
#ifdef OKC_TAILLITE
        if (tl && lane == 0 && nlite++ == 0) tl[7] = gtime_dep(s);   // first slot ready
#endif
#ifdef OKC_TIMING
        if (tl && lane == 0) { if (nsl == 0) { tl[8] = tpop; tl[9] = s; } tl[11] = s; tl[12] = tpop; tl[13] = gtime(); tl[17] = __popc(bal); }
        ++nsl;
#endif
      }
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");
    const int n = ln[0];
    if (n < 0) break;
    const int tok0 = ln[1], tok1 = ln[2];
    if (n == 0 && tid == 0) snext = atomicAdd(ctr + C_CQ, 1);   // no local route: zeros, take the next slot now
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < n; c0 += 4) {
      float y[4][8], s4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = c0 + i;
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
        if (e < n) {   // the two half-K partials (fp32) of the pair's y row
          const float* yb = ybuf + (long long)lp[e] * 2 * H + h;
          const float4 a = __ldcg(reinterpret_cast<const float4*>(yb)), b = __ldcg(reinterpret_cast<const float4*>(yb) + 1);
          const float4 c2 = __ldcg(reinterpret_cast<const float4*>(yb + H)), d2 = __ldcg(reinterpret_cast<const float4*>(yb + H) + 1);
          y[i][0] = a.x + c2.x; y[i][1] = a.y + c2.y; y[i][2] = a.z + c2.z; y[i][3] = a.w + c2.w;
          y[i][4] = b.x + d2.x; y[i][5] = b.y + d2.y; y[i][6] = b.z + d2.z; y[i][7] = b.w + d2.w;
        }
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { y[i][j] = fb_round(y[i][j]); const float v = y[i][j] * wv[j]; sq += v * v; }
        s4[i] = sq;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 16; d; d >>= 1) s4[i] += __shfl_xor_sync(0xffffffffu, s4[i], d);
      float* rc = red + ((c0 >> 2) & 1) * 64;   // this chunk's buffer: [16 warps][4]
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) rc[warp * 4 + i] = s4[i];
      }
      asm volatile("bar.sync 2, 512;" ::: "memory");
      if (c0 == 0 && tid == 0) snext = atomicAdd(ctr + C_CQ, 1);   // this slot is final: take the next while it is combined
#ifdef OKC_TIMING
      if (c0 == 0 && tl && tid == 0) tl[14] = gtime();
#endif
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = c0 + i;
        if (e < n) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 16; ++w) tot += rc[w * 4 + i];
          const float r = rsqrtf(tot * (1.f / H) + 1e-8f) * lw[e];
          if (lt[e]) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc1[j] += r * y[i][j];
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc0[j] += r * y[i][j];
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int tok = t ? tok1 : tok0;
      if (tok >= 0) {
        uint4 ov;
        uint32_t* o32 = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x0 = (t ? acc1[2 * j] : acc0[2 * j]) * wv[2 * j], x1 = (t ? acc1[2 * j + 1] : acc0[2 * j + 1]) * wv[2 * j + 1];
          __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
          o32[j] = *reinterpret_cast<uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(out + (long long)tok * H + h) = ov;
      }
    }
#ifdef OKC_TIMING
    if (tl && tid == 0) tl[15] = gtime();
#endif
#ifdef OKC_TAILLITE
    if (tl && tid == 0) tl[8] = gtime();   // last slot stored
#endif
    asm volatile("bar.sync 2, 512;" ::: "memory");   // the list (and red) are rewritten for the next slot
  }
}

struct TileId { int ph, v, tt, h0, nh; };   // h0, nh: first half-chunk and half-chunks of this item

__global__ void __launch_bounds__(NT, 1) fused_moe(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t4 = lane % 4;
  const int bid = blockIdx.x, nblk = gridDim.x;
  const int M = p.M, NE = M * TOPK;
  const int share_in = *reinterpret_cast<const volatile int*>(&g_share_order);   // issued at entry, kept in misc[24] after routing
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 0);
#endif
#ifdef OKC_TIMING
  long long* sst = p.tstamp ? p.tstamp + gridDim.x * 120 + 512 + blockIdx.x * 256 : nullptr;
#define SST(k) do { if (sst) { long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); sst[k] = _t; } } while (0)
  if (tid == 0) SST(0);
#else
#define SST(k) do {} while (0)
#endif
  constexpr int RPT = (MAXP + NT - 1) / NT;
  int rid[RPT];   // this thread's routes (local expert or -1): every load in flight at entry
#pragma unroll
  for (int j = 0; j < RPT; ++j) { const int idx = tid + j * NT; rid[j] = idx < NE ? __ldg(p.ids + idx) - p.local_start : -1; }
#ifdef OKC_TIMING
  long long ts[16] = {0};
#endif
  TSTAMP(0);
  uint64_t* wfull = reinterpret_cast<uint64_t*>(smem);   // [NPAIR][NSW]
  uint64_t* wempty = wfull + NPAIR * NSW;
  uint64_t* bfull = wempty + NPAIR * NSW;                // [NMETA]
  uint64_t* bempty = bfull + NMETA;
  uint64_t* tdone = bempty + NMETA;                       // [NTD]
  int* cnt = reinterpret_cast<int*>(smem + OFF_ROUTE);   // [32] pairs per local expert
  int* off = cnt + 32;                                    // [33] first pair of each local expert
  int* vexp = off + 33;                                   // [64] virtual expert (<= 64 tokens) -> local expert
  int* vbase = vexp + MAXV;                               // its first pair
  int* vcnt = vbase + MAXV;                               // its tokens
  int* vcost = vcnt + MAXV;                               // cost per iteration
  int* vorder = vcost + MAXV;                             // virtual experts by cost, descending
  int* misc = vorder + MAXV;                              // [0] V [1] G2 target [3] parity [14] activation producer's tile
  int* meta = misc + 64;                                  // [NMETA] activation entry offset in the byte ring
  int* mend = meta + NMETA;                               // [NMETA] byte count after the entry (ring head)
  int* tseq = mend + NMETA;                               // [NTL] this CTA's k-th tile id
  int* tval = tseq + NTL;                                 // [NTL] k that tseq[k % NTL] holds
  int* vbase8 = tval + NTL;                               // [64] first padded activation row of each virtual expert
  int8_t* vorder1 = reinterpret_cast<int8_t*>(vbase8 + 64);   // [64] G1 tile order (vorder: G2 item order)
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + OFF_MASK);   // [32][MW] token bits per local expert
  int16_t* wpre = reinterpret_cast<int16_t*>(smem + OFF_WPRE);     // [32][MW] tokens before each mask word
  int16_t* ptok = reinterpret_cast<int16_t*>(smem + OFF_PTOK);     // [pair] token
  int16_t* tokpair = reinterpret_cast<int16_t*>(smem + OFF_TP);    // [route] pair or -1
  uint8_t* ring = smem + OFF_RING;
  uint8_t* bsm = smem + OFF_B;

  uint64_t pol, pol_act;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_act));
  if (tid == 0) {
    for (int i = 0; i < NPAIR * NSK; ++i) { mbar_init(&wfull[i], 1); mbar_init(&wempty[i], 2); }
    for (int i = 0; i < NMETA; ++i) { mbar_init(&bfull[i], 1); mbar_init(&bempty[i], CWARPS); }
    for (int i = 0; i < NTD; ++i) mbar_init(&tdone[i], CWARPS);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if (tid == 32) {
    const unsigned v = atomicAdd(reinterpret_cast<unsigned*>(p.ctr + C_START), 1u);
    misc[3] = (v / nblk) & 1;
  }
  {   // warm L2: activations (gathered below), routing weights and the norm weight (the combine reads them)
    const char* xb = reinterpret_cast<const char*>(p.x);
    const int lines = (M * H * 2) / 128;
    for (int l = bid * NT + tid; l < lines; l += nblk * NT) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(xb + (long long)l * 128));
    const int wl = (NE * 4 + 127) / 128;
    if (bid == nblk - 1 && tid < wl) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(reinterpret_cast<const char*>(p.wts) + tid * 128));
    if (bid == nblk - 2 && tid < 64) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(reinterpret_cast<const char*>(p.nw) + tid * 128));
  }

  // ---- routing, redundantly in every CTA ----
  for (int k = tid; k < NLOCAL * MW; k += NT) mask[k] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int idx = tid + j * NT, e = rid[j];
    if ((unsigned)e < (unsigned)NLOCAL) { const int tok = idx / TOPK; atomicOr(&mask[e * MW + tok / 32], 1u << (tok % 32)); }
  }
  __syncthreads();
  if (tid == 0) SST(2);
  if (warp == 0) {
    const int e = lane;
    int c = 0;
    for (int w = 0; w < MW; ++w) { wpre[e * MW + w] = (int16_t)c; c += __popc(mask[e * MW + w]); }
    cnt[e] = c;
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    off[e] = incl - c;
    if (lane == 31) off[32] = incl;
    const int nb = (c + VTOK - 1) / VTOK;
    int vin = nb;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) { const int v = __shfl_up_sync(0xffffffffu, vin, d); if (lane >= d) vin += v; }
    const int v0 = vin - nb;
    misc[32 + e] = v0;   // first virtual expert of local expert e (the pass below derives each pair's xs row)
    for (int b2 = 0; b2 < nb && v0 + b2 < MAXV; ++b2) {
      const int n = min(VTOK, c - b2 * VTOK);
      vexp[v0 + b2] = e; vbase[v0 + b2] = off[e] + b2 * VTOK; vcnt[v0 + b2] = n; vcost[v0 + b2] = cost_of(nc_of(n));
    }
    const int V = min(MAXV, __shfl_sync(0xffffffffu, vin, 31));
    if (lane == 0) { misc[0] = V; misc[1] = 32 * CWARPS * V; }   // G2 items x warps
    __syncwarp();
    {   // padded row bases: each virtual expert's rows rounded up to 8 (atoms stay 1024-B aligned)
      const int na = lane < V ? (vcnt[lane] + 7) & ~7 : 0, nb2 = lane + 32 < V ? (vcnt[lane + 32] + 7) & ~7 : 0;
      int ia = na, ib = nb2;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int xa = __shfl_up_sync(0xffffffffu, ia, d), xb = __shfl_up_sync(0xffffffffu, ib, d);
        if (lane >= d) { ia += xa; ib += xb; }
      }
      const int tota = __shfl_sync(0xffffffffu, ia, 31);
      vbase8[lane] = ia - na; vbase8[lane + 32] = tota + ib - nb2;
    }
    __syncwarp();
    for (int v = lane; v < 64; v += 32) {
      if (v < V) {
        int r = 0;
        for (int u = 0; u < V; ++u) r += vcost[u] > vcost[v] || (vcost[u] == vcost[v] && u < v);
        int zm;   // queue order mode as an opaque immediate: every mode compiles to the same code (layout-neutral A/B)
        asm volatile("mov.u32 %0, %1;" : "=r"(zm) : "n"(1));
        const int h1 = (V + 1) >> 1;   // G1 tiles: zm >= 1 alternates hottest / coldest virtual experts
        vorder1[zm >= 1 ? (r < h1 ? 2 * r : 2 * (V - 1 - r) + 1) : r] = (int8_t)v;
        const int kt = min(5, V >> 1), vz = V - kt, hz = (vz + 1) >> 1;   // G2 items: zm >= 2 alternates all but the kt coldest, which go last
        vorder[(zm >= 2 && r < vz) ? (r < hz ? 2 * r : 2 * (vz - 1 - r) + 1) : r] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0) SST(3);
  uint16_t* grow = reinterpret_cast<uint16_t*>(bsm + BREG - MAXP * 2);   // [pair] virtual expert | row << 6 (B-ring tail: unused until the first B copy)
  static_assert(VTOK == 64 && MAXV <= 64 && BREG - MAXP * 2 >= 2 * 64 * 512, "pair row table (after two prefilled NC8 entries)");
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int idx = tid + j * NT, e = rid[j];
    if (idx >= NE) break;
    if ((unsigned)e < (unsigned)NLOCAL) {
      const int tok = idx / TOPK, w = tok / 32;
      const int rank = wpre[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (tok % 32)) - 1u)), pi = off[e] + rank;
      ptok[pi] = (int16_t)tok;
      tokpair[idx] = (int16_t)pi;
      grow[pi] = (uint16_t)((misc[32 + e] + (rank >> 6)) | ((rank & 63) << 6));
    } else {
      tokpair[idx] = -1;
    }
  }
  const int V = misc[0], par = misc[3];
  int* ctr = p.ctr + par * CSET;
  float* ss = p.ss + par * p.max_pairs;
  int* g2e = reinterpret_cast<int*>(ss);   // per virtual expert G2 counters (zeroed by the previous call's CTA 0, as ss was)
  if (bid == 0) {   // zero the other parity's counters and sums of squares: the next call uses them
    int* oc = p.ctr + (par ^ 1) * CSET;
#pragma unroll 1
    for (int i = tid; i < CSET; i += NT) oc[i] = 0;
    float* os = p.ss + (par ^ 1) * p.max_pairs;
#pragma unroll 1
    for (int i = tid; i < MAXP; i += NT) os[i] = 0.f;
    if (tid < 2) p.ctr[OSH + (par ^ 1) * OSTRIDE + tid] = 0;   // its combine-order ready / writer flags
  }
  const int Q1 = 32 * V, Q = 64 * V;   // G1 tiles, then two half-K items per G2 tile
  if (tid == 0) {
    tseq[0] = bid < Q ? bid : Q; tval[0] = 0;
    for (int i = 1; i < NTL; ++i) tval[i] = -1;
    misc[14] = -1; misc[15] = -1; misc[16] = 0; misc[17] = 0; misc[24] = share_in;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // review2 R3: grow writes before later TMA overwrites
  __syncthreads();   // ptok, tokpair, vorder and the tile list are visible to every warp
  if (tid == 0) SST(4);

  auto decode = [&](int t) -> TileId {
    TileId d;
    if (t < Q1) { d.ph = 0; d.v = vorder1[t >> 5]; d.tt = t & 31; d.h0 = 0; d.nh = 16; }
    else { const int u = t - Q1; d.ph = 1; d.v = vorder[u >> 5]; d.tt = (u >> 1) & 15; d.h0 = (u & 1) * 8; d.nh = 8; }
    return d;
  };
  auto tile_of = [&](int k) -> int {   // this CTA's k-th tile (spins until the claimer wrote it)
    while (*reinterpret_cast<volatile int*>(tval + (k % NTL)) != k) {}
    __threadfence_block();
    return *reinterpret_cast<volatile int*>(tseq + (k % NTL));
  };
  auto tile_of_s = [&](int k) -> int {   // producer side: sleep between checks (leave issue slots to the consumers)
    while (*reinterpret_cast<volatile int*>(tval + (k % NTL)) != k) __nanosleep(128);
    __threadfence_block();
    return *reinterpret_cast<volatile int*>(tseq + (k % NTL));
  };

  if (warp >= CWARPS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");   // warps 16-19 release 128 x 40 >= the consumers' 512 x 8
    if (warp == 16 || warp == 19) {
      while (*reinterpret_cast<volatile int*>(misc + 16) == 0) __nanosleep(64);   // every CTA's gather counted
      if (warp == 16 && lane == 0) SST(40);
      // ---- weight producer: lane w < 8 feeds consumer warp w's ring of NSW half-stages, blocking on its empty slot ----
      int i = 0;   // half-stages issued so far (items have 16 or 8)
      for (int k = 0;; ++k) {
        const int t = tile_of_s(k);
        if (t >= Q) break;
        const TileId d = decode(t);
        const int pr = (warp == 16 ? 0 : NPAIR / 2) + lane;   // this lane's warp pair
        if (lane < NPAIR / 2) {
          const uint8_t* src = p.wstream + (long long)vexp[d.v] * EXPERT_BYTES + (long long)((d.ph ? G1_GROUPS : 0) + d.tt * 8 + pr) * 8 * GSTAGE;
          for (int j = d.h0; j < d.h0 + d.nh; j += 2, i += 2) {   // one copy per K-chunk: both halves (contiguous in the stream)
            const int kc = i >> 1, s = kc % NSK, use = kc / NSK;
            if (use > 0) mbar_wait(&wempty[pr * NSK + s], (use - 1) & 1);
            mbar_expect(&wfull[pr * NSK + s], KSTAGE);
            bulk_g2s(ring + (pr * NSK + s) * KSTAGE, src + (j >> 1) * GSTAGE, KSTAGE, &wfull[pr * NSK + s], pol);
#ifdef OKC_TIMING
            if (i < 4 && warp == 16 && lane == 0) SST(96 + i);
#endif
          }
        } else {
          i += d.nh;
        }
        __syncwarp();
      }
      return;
    }
    if (warp == 17) {
      // ---- activation producer (lane 0): 16 half entries per tile through a byte ring, exactly sized ----
      asm volatile("barrier.sync 1, 544;" ::: "memory");   // the 16 consumer warps stored this CTA's xs share (they only arrive)
#if PREFILL
      const bool pf = bid < 32 * misc[0];   // the consumers prefilled B entries 0 and 1 (first tile's half-chunks 0, 1)
#else
      const bool pf = false;
#endif
      int pfsize = 0;
      if (pf && lane == 0) {
        pfsize = ((vcnt[vorder1[bid >> 5]] + 7) & ~7) * 512;
        meta[0] = 0; meta[1] = pfsize; mend[0] = pfsize; mend[1] = 2 * pfsize;
        mbar_arrive(&bfull[0]); mbar_arrive(&bfull[1]);   // complete their phase 0 (no bytes in flight)
        SST(42);
      }
      if (lane == 0) {
        SST(30);
        fence_acqrel();
        SST(31);
        atomicAdd(ctr + C_GATH, 1);   // this CTA's gather is complete
        {   // every CTA's gather counted (CTAs whose first tile is a G2 item or past the queue count too)
          while (ld_relaxed(ctr + C_GATH) < nblk) __nanosleep(32);
          SST(35);
          fence_acqrel();
          asm volatile("fence.proxy.async.global;" ::: "memory");
          SST(36);
        }
        bool wrel = false;   // weight producers released (misc[16]) once the first B copies are queued
        int head = 0, tail = 0, kf = 0, e = 0;
        if (pf) { head = 2 * pfsize; e = 2; }   // entries 0 and 1 are the prefill
        bool gseen = true;   // the count wait + fence just above already covers every CTA's gather (a second fence here ran under the weight stream: ~4.5 us)
        unsigned long long g1seen = 0ull;
        long long spin = 0;
        for (int k = 0;; ++k) {
          const int t = tile_of_s(k);
          *reinterpret_cast<volatile int*>(misc + 14) = k;
          if (t >= Q) { if (!wrel) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; } break; }
          const TileId d = decode(t);
          const int size = ((vcnt[d.v] + 7) & ~7) * 512;   // 4 atoms x NV8 rows x 128 B (a multiple of 4 KB)
          if (!wrel && d.ph == 1) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; }   // never hold weights behind a G2 wait
          if (d.ph == 0 && !gseen) {
            const long long c0 = clock64();
            while (ld_relaxed(ctr + C_GATH) < nblk) __nanosleep(32);
            fence_acqrel();
            asm volatile("fence.proxy.async.global;" ::: "memory");
            gseen = true;
            spin += clock64() - c0;
          }
          if (d.ph == 1 && !((g1seen >> d.v) & 1ull)) {
            const long long c0 = clock64();
            while (ld_relaxed(ctr + d.v) < G1_DONE) __nanosleep(64);
            fence_acqrel();
            asm volatile("fence.proxy.async.global;" ::: "memory");
            g1seen |= 1ull << d.v;
            spin += clock64() - c0;
          }
          const uint8_t* src0 = reinterpret_cast<const uint8_t*>(p.inter) + ((long long)(d.ph ? 16 : 0) * NPPAD + vbase8[d.v]) * 512;
          // v16zxs: NC <= 4 tiles get one entry per K-chunk, its two half-chunks contiguous (two copies, one barrier), at
          // entry index e; index e + 1 is its null entry (no data; both of its phases are completed here), so entry
          // indices stay half indices and the consumers need one counter. An entry of at most BREG / 2 bytes always fits
          // once the ring drains (2 x 4 x 4096 and 8 x 4096 <= BREG / 2): the allocator cannot deadlock.
          const bool pb = size <= 4 * 4096;
          const int esz = pb ? 2 * size : size, jst = pb ? 2 : 1;
          for (int j = d.h0 + (pf && k == 0 ? 2 : 0); j < d.h0 + d.nh; j += jst, e += jst) {
            int o = head % BREG;
            const int pad = o + esz > BREG ? BREG - o : 0;
            while (e + jst - 1 - kf >= NMETA || head + pad + esz - tail > BREG) {   // free the oldest entry
              mbar_wait(&bempty[kf % NMETA], (kf / NMETA) & 1);
              tail = mend[kf % NMETA];
              ++kf;
            }
            if (pad) { head += pad; o = 0; }
            head += esz;
            meta[e % NMETA] = o;
            mend[e % NMETA] = head;
            if (pb) {   // the null entry e + 1: its bfull phase completed and waited here, its bempty phase completed here
              const int e1 = (e + 1) % NMETA;
              meta[e1] = o + size;
              mend[e1] = head;
              mbar_arrive(&bfull[e1]);
              mbar_wait(&bfull[e1], ((e + 1) / NMETA) & 1);
              mbar_arrive_n(&bempty[e1], CWARPS);
            }
            mbar_expect(&bfull[e % NMETA], esz);
            bulk_g2s(bsm + o, src0 + (long long)j * NPPAD * 512, size, &bfull[e % NMETA], pol_act);
            if (pb) bulk_g2s(bsm + o + size, src0 + (long long)(j + 1) * NPPAD * 512, size, &bfull[e % NMETA], pol_act);
            if (e == 0) SST(42);
            if (!wrel && (e >= 1 || pb)) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; }   // two B copies queued
          }
        }
#ifdef OKC_TIMING
        if (p.tstamp) p.tstamp[bid * 16 + 11] = spin;
#endif
      }
      return;
    }
    if (warp == 18) {
      // ---- claimer + publisher (lane 0), one polling loop: claim tile k once the consumers started tile k - 1;
      //      publish a finished tile (G1: its virtual expert's G1 count, G2: its G2 item count) once all consumers
      //      arrived on its tile-done barrier, but only after the claim that the next tile's start makes due ----
      int kc = 1, kp = 0;
      bool claim_done = !(tseq[0] < Q), pub_done = false;
#ifdef OKC_TIMING
      long long* tlq = TLP(p);
#endif
      if (lane == 0) {
        while (!(claim_done && pub_done)) {
          bool progress = false;
          if (!claim_done && *reinterpret_cast<volatile int*>(misc + 15) >= kc - 1) {
            const int t = nblk + atomicAdd(ctr + C_Q, 1);
            tseq[kc % NTL] = t < Q ? t : Q;
            __threadfence_block();
            *reinterpret_cast<volatile int*>(tval + (kc % NTL)) = kc;
            claim_done = t >= Q;
#ifdef OKC_TIMING
            if (claim_done) TLV(p, 1, gtime_dep(t));
#endif
            ++kc;
            progress = true;
          }
          if (!pub_done && *reinterpret_cast<volatile int*>(tval + (kp % NTL)) == kp) {
            __threadfence_block();
            const int t = *reinterpret_cast<volatile int*>(tseq + (kp % NTL));
            if (t >= Q) {
              pub_done = true;
            } else if (mbar_test(&tdone[kp % NTD], (kp / NTD) & 1)) {
#ifdef OKC_TIMING
              if (tlq) tlq[21] = gtime();   // last observation of a finished tile (any phase)
#endif
              {
                const TileId d = decode(t);
                if (d.ph == 0) { fence_acqrel(); atomicAdd(ctr + d.v, CWARPS); }
                else {
#ifdef OKC_TIMING
                  TLS(p, 5);
                  fence_acqrel();
                  TLS(p, 6);
                  { const int r = atomicAdd(g2e + d.v * G2E_STRIDE, 1); TLV(p, 7, gtime_dep(r)); }
#else
                  fence_acqrel();
                  red_add(g2e + d.v * G2E_STRIDE, 1);
#ifdef OKC_TAILLITE
                  LITE(p, 10);   // this CTA's last G2 publish (fence done, red issued)
#endif
#endif
                }
                ++kp;
                progress = true;
              }
            }
          }
          if (!progress) __nanosleep(128);
        }
      }
      return;
    }
    return;
  }

  // ======================= consumers: warps 0-7 =======================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
#if PREFILL
  if (bid < 32 * misc[0]) {   // this CTA's first tile (bid) is a G1 tile: its half-chunks 0 and 1 straight into B entries 0 and 1
    const int v0 = vorder1[bid >> 5], ne0 = vcnt[v0], nv80 = (ne0 + 7) & ~7, vb0 = vbase[v0], npu = 2 * ne0;
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int pu = warp + j * CWARPS, jh = pu >= ne0, n = pu - jh * ne0;
      if (pu < npu) v[j] = __ldg(reinterpret_cast<const uint4*>(p.x + (long long)ptok[vb0 + n] * H + jh * 256) + lane);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int pu = warp + j * CWARPS, jh = pu >= ne0, n = pu - jh * ne0;
      if (pu < npu) {
        uint8_t* blk = bsm + jh * nv80 * 512 + (lane >> 3) * nv80 * 128;
        const uint32_t vv[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int w = (lane * 4 + c) & 31;
          *reinterpret_cast<uint32_t*>(blk + swz(n, ((w >> 1) & 3) * 8 + (w >> 3) + (w & 1) * 4)) = vv[c];
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes, read by WGMMA (async proxy)
  }
#endif
  {   // gather this CTA's share of xs: consumer warps only (unit u = pair * 16 + half-chunk), rows from the routing table
    const int nu = off[32] * 16, stride = nblk * CWARPS;
    uint8_t* xsb = reinterpret_cast<uint8_t*>(p.inter);
    for (int u0 = bid * CWARPS + warp; u0 < nu; u0 += 8 * stride) {
      uint4 v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int u = u0 + j * stride; if (u < nu) v[j] = __ldg(reinterpret_cast<const uint4*>(p.x + (long long)ptok[u >> 4] * H + (u & 15) * 256) + lane); }
#pragma unroll
      for (int j = 0; j < 8; ++j) {   // K-permuted within each 64-wide group. swz(n, pw) of this lane's word c (l = lane & 7):
        // 16-B chunk (4 (l & 1) + c) ^ (n & 7), word l >> 1 of it. So the 4 words fill one 64-B group of row n, its chunk i
        // holding word i ^ (n & 3): 4 stores at immediate offsets after 8 selects (same bytes as fused_v16zh's swz stores)
        const int u = u0 + j * stride;
        if (u < nu) {
          const int q = grow[u >> 4], vq = q & 63, n = q >> 6, nv8 = (vcnt[vq] + 7) & ~7;
          const uint32_t o = (uint32_t)(((u & 15) * NPPAD + vbase8[vq]) * 512 + ((lane >> 3) * nv8 + n) * 128)
                             + (uint32_t)((((lane & 1) ^ ((n >> 2) & 1)) << 6) + ((lane & 7) >> 1) * 4);
          const bool s1 = n & 1, s2 = n & 2;
          const uint32_t t0 = s1 ? v[j].y : v[j].x, t1 = s1 ? v[j].x : v[j].y, t2 = s1 ? v[j].w : v[j].z, t3 = s1 ? v[j].z : v[j].w;
          uint32_t* dst = reinterpret_cast<uint32_t*>(xsb + o);
          dst[0] = s2 ? t2 : t0; dst[4] = s2 ? t3 : t1; dst[8] = s2 ? t0 : t2; dst[12] = s2 ? t1 : t3;
        }
      }
    }
    if (lane == 0) SST(12 + warp);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // review2 R3: the pair table (B-ring tail) is later TMA-overwritten
    asm volatile("barrier.arrive 1, 544;" ::: "memory");   // only the activation producer waits for the gather
  }
  TSTAMP(1);
  const uint32_t bsm_u = smem_u32(bsm);
  const uint32_t xo = (uint32_t)(((((lane >> 4) * 2 + ((lane >> 3) & 1))) ^ (lane & 7)) << 4);   // ldmatrix.x4 matrix -> swizzled 16-B chunk
  uint8_t* wring = ring + (warp >> 1) * NSW * PSTAGE + (warp & 1) * HSTAGE;   // this warp's m-tile within its pair's slots
#ifdef OKC_TIMING
  long long ncst[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool first = true;
#endif
  int nparts = 0;

  int ebase = 0;   // activation entries / weight half-stages consumed so far
  auto run_tile = [&](auto nct, int k, const TileId& d) {
    constexpr int NC = decltype(nct)::value;
    const int ph = d.ph, ei = d.v, tt = d.tt;
    const int e = vexp[ei], ne = vcnt[ei], base = vbase[ei];
    const float gsv = __ldg((ph ? p.gs2 : p.gs13) + e) * 256.f;
    float acc[MT][NC][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int c = 0; c < NC; ++c) acc[mt][c][0] = acc[mt][c][1] = acc[mt][c][2] = acc[mt][c][3] = 0.f;
    uint32_t rowoff[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) rowoff[c] = (uint32_t)((c * 8 + (lane & 7)) * 128);   // padded rows past ne are never stored
    constexpr bool PB = NC <= 4;   // v16zxs: one activation entry per K-chunk (see the activation producer)
    for (int j = 0; j < d.nh; j += 2) {
      const int ea = ebase + j, kc = ea >> 1, sw = kc % NSK;   // v16zxs: the pair's weight slot holds the whole K-chunk
      uint32_t boff = 0;
#pragma unroll (NC >= 3 ? 1 : 2)
      for (int hh = 0; hh < 2; ++hh) {
        const int en = PB ? ea : ea + hh, sb = en % NMETA;   // activation entry (a K-chunk entry sits at the even index)
        if (!PB || hh == 0) {
          {
            TCYC_BEGIN
            mbar_wait(&bfull[sb], (en / NMETA) & 1);
            TCYC_END(10);
          }
#ifdef OKC_TIMING
          if (first && tid == 0) SST(43);
#endif
          boff = (uint32_t)meta[sb];
        } else {
          boff += (uint32_t)(NC * 4096);   // the K-chunk entry's second half-chunk
        }
        if (hh == 0) {
          TCYC_BEGIN
          mbar_wait(&wfull[(warp >> 1) * NSK + sw], (kc / NSK) & 1);
          TCYC_END(12);
        }
#ifdef OKC_TIMING
        const bool first0 = first;
        if (first && tid == 0) SST(44);
        if (first && lane == 0) SST(64 + warp);   // this warp's first weight half-stage landed
        if (first) { TSTAMP(2); first = false; }
        const long long cmp0 = clock64();
#endif
        if constexpr (NC >= 3) {
          chunk_half_wg<NC, 0>(wring + sw * KSTAGE + hh * PSTAGE, bsm_u + boff, acc, lane);   // same half block either way
        } else {
          uint32_t bb[NC];
#pragma unroll
          for (int c = 0; c < NC; ++c) bb[c] = bsm_u + boff + rowoff[c];
          if (hh == 0) chunk_half<NC, 0>(wring + sw * KSTAGE, bb, xo, acc, lane);
          else chunk_half<NC, 1>(wring + sw * KSTAGE + PSTAGE - 4 * MT * CHUNK, bb, xo, acc, lane);
        }
#ifdef OKC_TIMING
        if (lane == 0) {
          const int nci = NC <= 1 ? 0 : NC <= 2 ? 1 : NC <= 4 ? 2 : 3;
          ncst[2 * nci] += clock64() - cmp0; ncst[2 * nci + 1] += hh;
        }
        if (first0 && tid == 0) SST(45);
        if (first0 && lane == 0) SST(80 + warp);   // this warp's first half computed
#endif
        if (hh == 1 || !PB) {   // v16zxs: the weight slot once per K-chunk, the activation entry once per entry
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // this lane's LDS / LDSM reads of both before their TMA refill
          __syncwarp();
          if (lane == 0) { if (hh == 1) mbar_arrive(&wempty[(warp >> 1) * NSK + sw]); mbar_arrive(&bempty[sb]); }
        }
      }
    }
    // ---- epilogue: G1 -> SwiGLU into inter (half-chunk-major), G2 -> y rows and sums of squares ----
    const int mtile = tt * 16 + warp;   // this warp's 16 rows
    if (ph == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int col = mtile * 8 + g;   // rows g = gate col, g + 8 = up col
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int n = c * 8 + 2 * t4 + kk;
            if (n < ne) {
              const float gate = fb_round(acc[mt][c][kk] * gsv), up = fb_round(acc[mt][c][2 + kk] * gsv);
              const int cw = (col & 63) >> 1, pw = ((cw >> 1) & 3) * 8 + (cw >> 3) + (cw & 1) * 4;   // K-permuted word in its atom
              uint8_t* blk = reinterpret_cast<uint8_t*>(p.inter) + ((long long)(16 + (col >> 8)) * NPPAD + vbase8[ei]) * 512 + ((col & 255) >> 6) * NC * 1024;
              *reinterpret_cast<__nv_bfloat16*>(blk + swz(n, pw) + (col & 1) * 2) = __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
            }
          }
      }
    } else {   // half-K partial of y (fp32) into its half of the pair's y row ([pair][2][H]); the combine adds them
      float* yhalf = p.ybuf + (long long)(d.h0 >> 3) * H;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int h = mtile * 16 + g;
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int n = c * 8 + 2 * t4 + kk;
            if (n < ne) {
              float* yr = yhalf + (long long)(base + n) * 2 * H;
              yr[h] = acc[mt][c][kk] * gsv;
              yr[h + 8] = acc[mt][c][2 + kk] * gsv;
            }
          }
      }
    }
    ebase += d.nh;
  };

  for (int k = 0;; ++k) {
    const int t = tile_of(k);
    if (t >= Q) break;
    const TileId d = decode(t);
    if (warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(misc + 15) = k;   // the claimer may take tile k + 1
#ifdef OKC_TAILLITE
    if (warp == 0 && lane == 0 && LITEP(p)) { LITEP(p)[1] = gtime(); LITEP(p)[2] = t; LITEP(p)[3] = vcnt[d.v] | (d.ph << 16); }
#endif
#ifdef OKC_TIMING
    if (warp == 0 && lane == 0) { TLS(p, 2); TLV(p, 3, t); TLV(p, 4, vcnt[d.v] | (d.ph << 16)); }
#endif
#ifdef OKC_TIMING
    long long* tl = p.tstamp ? p.tstamp + gridDim.x * 56 + 512 + bid * 64 : nullptr;   // per-CTA tile log (16 tiles x 4)
    if (tl && warp == 0 && lane == 0 && k < 16) { tl[k * 4] = t; tl[k * 4 + 1] = gtime(); tl[k * 4 + 3] = vcnt[d.v] | (d.ph << 16); }
#endif
    const int ne = vcnt[d.v];
    // exact token chunks NC = (ne + 7) / 8. The compiler lays this switch's cases out in the order 3, 1, 2, 5, 4, 7, default, 6;
    // each NC gets the slot that puts the NCs taking the most time first (NC1 3, NC2 1, NC3 2, NC8 5, NC4 4, NC5 7, NC6 default,
    // NC7 6), so more of the hot code sits in the first 64 KB of the kernel (research/moe_w4a16/agent_layout.md)
    switch ((int)((0x56874213u >> (4 * ((ne + 7) / 8 - 1))) & 15u)) {
      case 3: run_tile(IC<1>{}, k, d); break;
      case 1: run_tile(IC<2>{}, k, d); break;
      case 2: run_tile(IC<3>{}, k, d); break;
      case 5: run_tile(IC<8>{}, k, d); break;
      case 4: run_tile(IC<4>{}, k, d); break;
      case 7: run_tile(IC<5>{}, k, d); break;
      case 6: run_tile(IC<7>{}, k, d); break;
      default: run_tile(IC<6>{}, k, d); break;
    }
    ++nparts;
    __syncwarp();
    if (lane == 0) mbar_arrive(&tdone[k % NTD]);   // stores above are ordered before the arrive (release, CTA scope)
#ifdef OKC_TIMING
    if (lane == 0 && TLP(p)) atomicMax(reinterpret_cast<unsigned long long*>(TLP(p) + 20), (unsigned long long)gtime());   // last warp's arrival
    if (warp == 0 && lane == 0) TLS(p, 19);
    if (tl && warp == 0 && lane == 0 && k < 16) tl[k * 4 + 2] = gtime();
    if (d.ph == 0) TSTAMP(7);
#endif
  }
  TSTAMP(3);
  if (tid == 0) SST(46);
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 4);   // warp 0's work loop ended
  if (lane == 0 && LITEP(p)) atomicMax(reinterpret_cast<unsigned long long*>(LITEP(p) + 5), (unsigned long long)gtime());   // last warp's
#endif
#ifdef OKC_TIMING
  if (tid == 0) TLS(p, 0);
#endif

  // ---- RMSNorm, routing weights and sum over local experts: ready slots, overlapped with the other CTAs' last items ----
  TSTAMP(5);
  combine_slots(p.nw, p.wts, p.ybuf, p.out, tokpair, vorder, vbase, vcost, V, ctr, g2e, smem, M, misc[24], p.ctr + OSH + par * OSTRIDE, tid
#ifdef OKC_TIMING
                , TLP(p)
#elif defined(OKC_TAILLITE)
                , LITEP(p)
#endif
                );
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 9);   // exit
#endif
  TSTAMP(6);
  if (tid == 0) SST(47);
#ifdef OKC_TIMING
  if (lane == 0 && p.tstamp) {
    if (warp == 0) {
      for (int k = 0; k < 11; ++k) p.tstamp[bid * 16 + k] = ts[k];
      p.tstamp[bid * 16 + 12] = ts[12]; p.tstamp[bid * 16 + 13] = 0; p.tstamp[bid * 16 + 14] = 16 * nparts; p.tstamp[bid * 16 + 15] = nparts;
      for (int k = 0; k < 8; ++k) p.tstamp[gridDim.x * 48 + 512 + bid * 8 + k] = ncst[k];
    }
    if (warp < 8) for (int k = 0; k < 4; ++k) p.tstamp[gridDim.x * 16 + (bid * 8 + warp) * 4 + k] = ts[10 + k];
  }
#endif
}
}  // namespace

#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
long long* g_tstamp = nullptr;
void set_tstamp(torch::Tensor t) { g_tstamp = reinterpret_cast<long long*>(t.data_ptr<int64_t>()); }
#endif

void run(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
         torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out,
         int64_t M, int64_t local_start, int64_t grid) {
  Params p;
  p.wstream = wstream.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()); p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.ctr = ctr.data_ptr<int>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.M = (int)M; p.local_start = (int)local_start; p.max_pairs = (int)(ss.numel() / 2); p.tstamp = nullptr;
#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
  p.tstamp = g_tstamp;
#endif
  TORCH_CHECK(M <= MAXM && ctr.numel() >= C_START + 1 && ctr.numel() >= OSH + 2 * OSTRIDE && inter.numel() >= 2LL * 16 * NPPAD * 256 && ss.numel() >= 2LL * MAXV * G2E_STRIDE
              && ss.numel() / 2 >= MAXP, "fused vt1c: M / ctr / inter / ss out of range");
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(fused_moe, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  fused_moe<<<(int)grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

}  // namespace k2
#undef LITE
#undef LITEP
#undef PREFILL
#undef SHARE_MODE
#undef SPK
#undef SST
#undef STAGGER
#undef STARTUP_MODE
#undef TCYC_BEGIN
#undef TCYC_END
#undef TLP
#undef TLS
#undef TLV
#undef TSTAMP
#undef WG_KG

#undef NCF
#undef QG
#undef QS
#undef QV
#undef SCK
#undef SC_C1
#undef SC_C2
#undef SC_C2G2
#undef SC_DEDUP
#undef SC_DEFER_CTR
#undef SC_DIET
#undef SC_OWN_RANGES
#undef SC_PAD
#undef SC_RING
#undef SC_SLIM
#undef TCYC_BEGIN
#undef TCYC_END
#undef TSTAMP
#undef TX

namespace k4 {

#define K4_MODE 8   // k4g: compile-time mode bits (research/moe_w4a16/k4g/mk_k4g.py)
namespace {
#ifdef OKC_TIMING
constexpr int NWARPS = 23, CWARPS = 16, MT = 1, KG = 8;   // bs1f timing build: warp 22 observes ring landings
#else
constexpr int NWARPS = 22, CWARPS = 16, MT = 1, KG = 8;   // 16-17: finishers (m-tile 0 / 1), 18-19: weight producers, 20: G2 fills, 21: publisher                   // 16 warps (4 per SM sub-partition, <= 128 registers): each owns one 16-row m-tile
#endif
constexpr int CHUNK = 576;                                                  // (k-group, m-tile): 512 B codes + 64 B scales
constexpr int STAGE = KG * MT * CHUNK;                                      // 4608 B: one warp's 16 rows x one 512-wide K-chunk (m-tile-major stream)
constexpr int SPLIT_KG = 2, STAGE_A = SPLIT_KG * MT * CHUNK;                // first copy: k-groups 0-1
constexpr int G1_GROUPS = 256;
constexpr int SC_HDR = 16, SC_A = 128, SC_B = 32, SC_HALF = SC_A + SC_B + 4 * 512;   // SCOMP: 2208 B per half block
constexpr int SC_DATA = SC_HDR + 2 * SC_HALF, SC_PITCH = SC_DATA + 48;               // 4432 B of data, pitch 4480 = 35 x 128 B
static_assert(SC_PITCH % 128 == 0 && (SC_HDR + SC_A + SC_B) % 16 == 0 && SC_HALF % 16 == 0, "SCOMP alignment");
constexpr long long EXPERT_BYTES = 384LL * 8 * 2 * SC_PITCH;                // [group 0..383][K-chunk 0..7][half 0..1][SC_PITCH]
constexpr int H = 4096, IDIM = 4096, TOPK = 8, NLOCAL = 32;
#ifndef NCF
#define NCF 1
#endif
// one compute instantiation per kernel: a kernel with several (NC = 1, 2, 4) refetches its code from HBM after
// every L2 flush (first iteration 8 us instead of 1.8); experts with more than 8 * NCF tokens become virtual experts
constexpr int MAXM = 8, MAXP = MAXM * TOPK, NT = NWARPS * 32;              // bs <= 8: <= 8 tokens per expert (one 8-column MMA chunk)
constexpr int RROW = 8192 + 16;                                             // B row stride: full K + 16 B (conflict-free ldmatrix)
constexpr int NRB = 2, MAXS2 = 4;                                          // K-reduction buffers (tasks in flight), G2 activation slots
// shared memory map (bytes)
constexpr int OFF_TMASK = 1024;                                             // mbarriers below: wfull[8][D], wempty[8][D], bfx, bfull2[4], rfree[2], rdone[2][2]
constexpr int HSTAGE = STAGE / 2, PSTAGE = SC_PITCH, PRING = 4 * PSTAGE;   // PSTAGE: SCOMP pair half-stage (copy, stream and ring pitch)   // warp half-stage, pair half-stage, pair ring
constexpr int OFF_MISC = 1152, OFF_TP = 1280, OFF_RED = 1408, OFF_RBUF = 1920;
constexpr int OFF_ROWTAB = 768;   // [32 expert slots][8] u8 G1 B rows: after the mbarriers (<= 96 x 8 B), before tmask   // OFF_MISC: [32] expert slot table
constexpr int OFF_B = OFF_RBUF + NRB * CWARPS * 128 * 4;                   // 18304: B rows (x, G2 activation slots)
template <int D, int BROWS> struct Lay {                                    // D half-stages per pair ring, BROWS B rows
  static constexpr int OFF_RING = (OFF_B + BROWS * RROW + 127) / 128 * 128;
  static constexpr int OFF_YSM = OFF_RING + 8 * D * PSTAGE;                 // [MAXP pairs][32 rows] y of this CTA's G2 group (own region:
                                                                           // x row 0 may still be read by the other m-tile's last G1 task)
  static constexpr int OFF_SRED = OFF_RBUF;                                 // [MAXP pairs][8] sum-of-squares partials: K-partial buffers
  static constexpr int SMEM = OFF_YSM + MAXP * 32 * 4;
};
static_assert(Lay<2, 16>::SMEM <= 232448 && MAXP * 8 * 4 <= NRB * CWARPS * 512, "shared memory");
// counters: two parity sets of CSET ints: [slot] G1 m-tiles done per expert slot, [C_G2] G2 m-tiles done; then the call counter
constexpr int C_G2 = 32, CSET = 40, C_START = 2 * CSET;
constexpr int G2_GROUPS = 128, SSLOTS = 256;
constexpr int C_START1 = C_START + 1, C_NP1 = C_START + 2;   // M == 1 call counter; pairs used per M == 1 region [2]                               // G2 32-row groups per expert; tagged ss slots per pair (group x m-tile)
constexpr int G1_TASKS = 512;                                               // G1 m-tiles per expert (256 groups x 2): count unit

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ unsigned long long ld_relaxed64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_relaxed64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
// tagged sum-of-squares slot: {call tag (hi), fp32 value (lo)} as one strong 64-bit store / load (single-copy atomic)
__device__ __forceinline__ void st_tag(unsigned long long* p, uint32_t tag, float v) {
  st_relaxed64(p, ((unsigned long long)tag << 32) | __float_as_uint(v));
}
__device__ __forceinline__ void st_relaxed32(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 ld_relaxed_v4(const uint32_t* p) {   // four strong 32-bit loads (each validated on its own)
  uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ bool nz4(uint4 v) { return v.x != 0u && v.y != 0u && v.z != 0u && v.w != 0u; }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t bmul2b(uint32_t a, __nv_bfloat162 s) { __nv_bfloat162 r = __hmul2(u2b(a), s); return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t mad_hi(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// value * 2^-126 as bf16, exact (subnormal 0.5 included). Layout L8 (agent_l8.md): 8 instructions for 8 values,
// a[1] / a[0] one rotate + mask each, a[3] one IMAD = three disjoint left shifts (2, 7, 12: no carries) + 2 masks
__device__ __forceinline__ void decode8(uint32_t w, uint32_t* a) {
  a[2] = w & 0x81C081C0u;
  a[1] = __funnelshift_l(w, w, 10) & 0x81C081C0u;
  a[0] = __funnelshift_l(w, w, 13) & 0x81C081C0u;
  a[3] = ((w & 0x001B001Bu) * 4228u) & 0x81C081C0u;
}
// bf16x2 (s_g, s_g8) * 2^118 for k-step q of a scale word [s_g(2p), s_g(2p+1), s_g8(2p), s_g8(2p+1)]

// ---- packed scales (SPACK): [256 B: lane-major 8 bytes][k-group 4][512 B codes] per (m-tile, half) block ----
__device__ __forceinline__ __nv_bfloat162 spk_q0(uint32_t w) {   // bytes 0, 2 -> bf16x2 (s_g, s_g8) * 2^118: LOP3 + LEA
  return u2b((w & 0x007F007Fu) * 16u + 0x77007700u);
}
__device__ __forceinline__ __nv_bfloat162 spk_q1(uint32_t w) {   // bytes 1, 3: LOP3 + LEA.HI
  return u2b(mad_hi(w & 0x7F007F00u, 1u << 28, 0x77007700u));
}
template <int K4> __device__ __forceinline__ __nv_bfloat162 spk(uint2 sv) {
  const uint32_t w = K4 < 2 ? sv.x : sv.y;
  return (K4 & 1) ? spk_q1(w) : spk_q0(w);
}
#define SPK(k4, sv) ((k4) == 0 ? spk<0>(sv) : (k4) == 1 ? spk<1>(sv) : (k4) == 2 ? spk<2>(sv) : spk<3>(sv))
template <int Q> __device__ __forceinline__ __nv_bfloat162 scale_pair(uint32_t word) {
  if (Q == 0) return u2b((word & 0x007F007Fu) * 16u + 0x77007700u);
  return u2b(mad_hi(word & 0x7F007F00u, 1u << 28, 0x77007700u));
}

// ---- compressed scales (SCOMP, see STAGE): bf16x2 (s_g, s_g8) * 2^118 of k-group K4 of a half from its A word, B byte
//      and K2. k-group 0: LOP3 + LEA; 1, 2: LOP3 + LEA.HI; 3: IMAD + LOP3 + LOP3 + LEA.HI ----
template <int K4> __device__ __forceinline__ __nv_bfloat162 sck(uint32_t a, uint32_t b, uint32_t k2) {
  if (K4 == 0) return u2b((a & 0x001F001Fu) * 16u + k2);                    // f at bits 0-4 / 16-20: << 4
  if (K4 == 1) return u2b(mad_hi(a & 0x03E003E0u, 1u << 31, k2));            // bits 5-9 / 21-25: >> 1
  if (K4 == 2) return u2b(mad_hi(a & 0x7C007C00u, 1u << 26, k2));            // bits 10-14 / 26-30: >> 6
  // B's nibbles to bits 11-14 (row g) and 27-30 (row g+8; B * (2^11 + 2^23) has no carries: B < 256), bit 4 from A's
  // bits 15 / 31: f at bits 11-15 / 27-31, >> 7
  return u2b(mad_hi(((b * 0x00800800u) & 0x78007800u) | (a & 0x80008000u), 1u << 25, k2));
}
#define SCK(k4, a, b, k2) ((k4) == 0 ? sck<0>(a, b, k2) : (k4) == 1 ? sck<1>(a, b, k2) : (k4) == 2 ? sck<2>(a, b, k2) : sck<3>(a, b, k2))

struct Params {
  const uint8_t* wstream; const float* gs13; const float* gs2;
  const __nv_bfloat16* x; const int* ids; const float* wts; const __nv_bfloat16* nw;
  __nv_bfloat16* inter; float* ybuf; float* ss; int* ctr; __nv_bfloat16* out;
  int M, local_start, max_pairs;
  long long* tstamp;
};
#define TSTAMP(k) do {} while (0)
#define TCYC_BEGIN
#define TCYC_END(k) do {} while (0)
// agent_smallbatch probe stamps: %globaltimer ns into p.tstamp[bid * 16384 + k] (layout in agent_smallbatch_probe.py)
#ifdef OKC_TIMING
// bs1f: stamps record %clock64 (per-SM cycles); the end-of-CTA calibration maps them to %globaltimer ns
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) :: "memory"); return t; }
#define SB(k) do { if (lane == 0 && p.tstamp) p.tstamp[(long long)bid * 16384 + (k)] = gtime(); } while (0)
#define SBL(k) do { if (p.tstamp) p.tstamp[(long long)bid * 16384 + (k)] = gtime(); } while (0)
#define SBV(k, v) do { if (p.tstamp) p.tstamp[(long long)bid * 16384 + (k)] = (v); } while (0)
#else
#define SB(k) do {} while (0)
#define SBL(k) do {} while (0)
#define SBV(k, v) do {} while (0)
#endif

template <int N> struct IC { static constexpr int value = N; };
__device__ __forceinline__ int nc_of(int n) { return n <= 8 ? 1 : n <= 16 ? 2 : n <= 32 ? 4 : 8; }
// cost of one iteration in quarters of a memory-bound one (hot iterations are tensor-bound)
__device__ __forceinline__ int cost_of(int nc) { return nc == 1 ? 19 : nc == 2 ? 21 : nc == 4 ? 28 : 58; }   // ~0.1 us units, measured

// half of one K-chunk (k-groups 4H .. 4H+3) of this warp's 32 rows against NC token chunks of 8: decode once, NC MMAs per
// k-step. B fragments for two k-steps at a time (ldmatrix.x4), one pair ahead of the decode.
template <int NC, int H>
__device__ __forceinline__ void chunk_half(const uint8_t* st, const uint32_t (&bb)[NC], float (&acc)[MT][NC][4], float (&acc2)[MT][NC][4],
                                           uint64_t* barB, int lane, bool split) {
  const int g = lane >> 2;
  uint32_t bp0[NC][4], bp1[NC][4];
#pragma unroll
  for (int c = 0; c < NC; ++c) ldsm_x4(bb[c], bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    const int kg = 4 * H + k4;
    if (split && kg == SPLIT_KG) mbar_wait(barB, 0);
    uint4 w4[MT];
    uint2 sc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint8_t* ch = st + (kg * MT + mt) * CHUNK;
      w4[mt] = reinterpret_cast<const uint4*>(ch)[lane];
      sc[mt] = reinterpret_cast<const uint2*>(ch + 512)[g];
    }
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;   // pair index within the half (0..7)
      if (pi + 1 < 8) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          const uint32_t ad = bb[c] + ((pi + 1) >> 1) * 128 + ((pi + 1) & 1) * 64;
          if (pi & 1) ldsm_x4(ad, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
          else ldsm_x4(ad, bp1[c][0], bp1[c][1], bp1[c][2], bp1[c][3]);
        }
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t w = e4 == 0 ? w4[mt].x : e4 == 1 ? w4[mt].y : e4 == 2 ? w4[mt].z : w4[mt].w;
          uint32_t a[4];
          decode8(w, a);
          const uint32_t word = e4 < 2 ? sc[mt].x : sc[mt].y;
          const __nv_bfloat162 sp = (e4 & 1) ? scale_pair<1>(word) : scale_pair<0>(word);
          a[0] = bmul2b(a[0], __low2bfloat162(sp)); a[2] = bmul2b(a[2], __low2bfloat162(sp));
          a[1] = bmul2b(a[1], __high2bfloat162(sp)); a[3] = bmul2b(a[3], __high2bfloat162(sp));
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            float* ac = e2 ? acc2[mt][c] : acc[mt][c];   // two independent chains
            if (pi & 1) mma16816(ac, a, bp1[c][e2 * 2], bp1[c][e2 * 2 + 1]);
            else mma16816(ac, a, bp0[c][e2 * 2], bp0[c][e2 * 2 + 1]);
          }
        }
      }
    }
  }
}

// RMSNorm, routing weights and sum over local experts: (token, half of H) units, 512 threads x 4 columns. Not inlined
// (one copy of its code), dry-run after routing (dry: no loads, no stores) so its instructions are cached at the end.
__device__ __noinline__ void combine_units(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                           const int16_t* tokpair, const float* ss, int M, int nblk, int bid, int tid, bool dry) {
  for (int u = bid; u < M * 2; u += nblk) {
    const int tok = u >> 1, h = (u & 1) * 2048 + tid * 4;
    int pp[TOPK];
    float sv[TOPK], wk[TOPK];
    float4 yv[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      pp[k] = dry ? -1 : (int)tokpair[tok * TOPK + k];
      const bool v = pp[k] >= 0;
      sv[k] = v ? __ldcg(ss + pp[k]) : 0.f;
      wk[k] = v ? __ldg(wts + tok * TOPK + k) : 0.f;
      yv[k] = v ? __ldcg(reinterpret_cast<const float4*>(ybuf + (long long)pp[k] * H + h)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const uint2 nwr = dry ? make_uint2(0u, 0u) : *reinterpret_cast<const uint2*>(nw + h);
    const __nv_bfloat162 nw01 = u2b(nwr.x), nw23 = u2b(nwr.y);
    const float wv[4] = {__low2float(nw01), __high2float(nw01), __low2float(nw23), __high2float(nw23)};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const float r = pp[k] >= 0 ? rsqrtf(sv[k] * (1.f / H) + 1e-8f) * wk[k] : 0.f;
      acc[0] += r * yv[k].x; acc[1] += r * yv[k].y; acc[2] += r * yv[k].z; acc[3] += r * yv[k].w;
    }
    __nv_bfloat162 o01 = __floats2bfloat162_rn(acc[0] * wv[0], acc[1] * wv[1]), o23 = __floats2bfloat162_rn(acc[2] * wv[2], acc[3] * wv[3]);
    uint2 ov;
    ov.x = *reinterpret_cast<uint32_t*>(&o01); ov.y = *reinterpret_cast<uint32_t*>(&o23);
    if (!dry) *reinterpret_cast<uint2*>(out + (long long)tok * H + h) = ov;
  }
}

// chunk_half with the half-stage's codes and scales loaded into registers first; `release` is called (whole warp)
// once they are in registers, before any decode, so the slot can be refilled while this warp computes.
template <int H, typename Rel>
__device__ __forceinline__ void chunk_half_r(const uint8_t* st, int mt, const uint32_t (&bb)[1], float (&acc)[MT][1][4], float (&acc2)[MT][1][4],
                                             int lane, Rel release, bool skip) {
  const int g = lane >> 2, t4 = lane & 3;
  const uint8_t* hb = st + SC_HDR + mt * SC_HALF;   // SCOMP half block of m-tile mt: A (u32 per lane), B (u8 per lane), 4 x 512 B codes
  const uint32_t sa = reinterpret_cast<const uint32_t*>(hb)[lane];
  const uint32_t sb = hb[SC_A + lane];
  const uint32_t k2 = reinterpret_cast<const uint32_t*>(st)[mt];
  uint4 w4[4];
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) w4[k4] = reinterpret_cast<const uint4*>(hb + SC_A + SC_B + k4 * 512)[lane];
  uint32_t bp0[4], bp1[4];
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the half-stage's LDS reads before its TMA refill
  release();
  ldsm_x4(bb[0], bp0[0], bp0[1], bp0[2], bp0[3]);   // the B buffer, not the slot: issued after the release, so
                                                   // the fence's MEMBAR.ALL.CTA does not wait for it
  if (skip) return;   // k4g mode 4: compute ceiling (registers loaded, slot released, no decode / MMA)
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    const __nv_bfloat162 sp = SCK(k4, sa, sb, k2);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;
      if (pi + 1 < 8) {
        const uint32_t ad = bb[0] + ((pi + 1) >> 1) * 128 + ((pi + 1) & 1) * 64;
        if (pi & 1) ldsm_x4(ad, bp0[0], bp0[1], bp0[2], bp0[3]);
        else ldsm_x4(ad, bp1[0], bp1[1], bp1[2], bp1[3]);
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
        const uint32_t w = e4 == 0 ? w4[k4].x : e4 == 1 ? w4[k4].y : e4 == 2 ? w4[k4].z : w4[k4].w;
        uint32_t a[4];
        decode8(w, a);
        a[0] = bmul2b(a[0], __low2bfloat162(sp)); a[2] = bmul2b(a[2], __low2bfloat162(sp));
        a[1] = bmul2b(a[1], __high2bfloat162(sp)); a[3] = bmul2b(a[3], __high2bfloat162(sp));
        float* ac = e2 ? acc2[0][0] : acc[0][0];
        if (pi & 1) mma16816(ac, a, bp1[e2 * 2], bp1[e2 * 2 + 1]);
        else mma16816(ac, a, bp0[e2 * 2], bp0[e2 * 2 + 1]);
      }
    }
  }
}

// RMSNorm, routing weights and sum over local experts, one token per CTA iteration: 512 threads x 8 columns; each
// route's sum of squares of y * (1 + w) in one block reduction for all 8 routes (red: [16 warps][8] floats of smem).
__device__ __noinline__ void combine_tokens(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                            const int16_t* tokpair, float* red, int M, int nblk, int bid, int tid) {
  const int lane = tid & 31, warp = tid >> 5, h = tid * 8;
  float wv[8];
  {
    const uint4 q = *reinterpret_cast<const uint4*>(nw + h);
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) { const __nv_bfloat162 b2 = u2b(qq[j]); wv[2 * j] = __low2float(b2); wv[2 * j + 1] = __high2float(b2); }
  }
  for (int tok = bid; tok < M; tok += nblk) {
    float y[TOPK][8], ps[TOPK];
    int pp[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      pp[k] = tokpair[tok * TOPK + k];
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
      if (pp[k] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(ybuf + (long long)pp[k] * H + h);
        a = __ldcg(src); b = __ldcg(src + 1);
      }
      y[k][0] = a.x; y[k][1] = a.y; y[k][2] = a.z; y[k][3] = a.w; y[k][4] = b.x; y[k][5] = b.y; y[k][6] = b.z; y[k][7] = b.w;
      float sq = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const float v = y[k][j] * wv[j]; sq += v * v; }
      ps[k] = sq;
    }
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
#pragma unroll
      for (int d = 16; d; d >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], d);
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < TOPK; ++k) red[warp * TOPK + k] = ps[k];
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (pp[k] < 0) continue;
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[w * TOPK + k];
      const float r = rsqrtf(tot * (1.f / H) + 1e-8f) * __ldg(wts + tok * TOPK + k);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += r * y[k][j];
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");   // red is reused by the next token
    uint4 ov;
    uint32_t* o32 = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * j] * wv[2 * j], acc[2 * j + 1] * wv[2 * j + 1]);
      o32[j] = *reinterpret_cast<uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (long long)tok * H + h) = ov;
  }
}

__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
// position of the k-th (0-based) set bit of m, -1 if m has <= k set bits
__device__ __forceinline__ int nth_bit(unsigned m, int k) {
  if (k >= __popc(m)) return -1;
  int pos = 0;
#pragma unroll
  for (int w = 16; w; w >>= 1) {
    const unsigned lo = m & ((1u << w) - 1u);
    const int c = __popc(lo);
    if (k >= c) { k -= c; m >>= w; pos += w; } else { m = lo; }
  }
  return pos;
}

template <int D, int BROWS, int MC>   // MC > 0: M == MC known at compile time (bs1 instance), 0: run time
__global__ void __launch_bounds__(NWARPS * 32, 1) fused_moe(Params p) {
  constexpr int OFF_RING = Lay<D, BROWS>::OFF_RING;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t4 = lane % 4;
  const int bid = blockIdx.x, nblk = gridDim.x;
  const int route_ne = (MC > 0 ? MC : p.M) * TOPK;
  const bool route_producer = warp == CWARPS + 2 || warp == CWARPS + 3;
  int early_pr0, early_pr1;
  asm volatile("{ .reg .pred active; .reg .b32 value; setp.ne.u32 active, %2, 0; mov.b32 value, -1; @active ld.global.nc.b32 value, [%1]; mov.b32 %0, value; }"
               : "=r"(early_pr0) : "l"(p.ids + lane), "r"((int)(route_producer && lane < route_ne)));
  if constexpr (MC != 1) {
    asm volatile("{ .reg .pred active; .reg .b32 value; setp.ne.u32 active, %2, 0; mov.b32 value, -1; @active ld.global.nc.b32 value, [%1]; mov.b32 %0, value; }"
                 : "=r"(early_pr1) : "l"(p.ids + lane + 32), "r"((int)(route_producer && lane + 32 < route_ne)));
  } else early_pr1 = -1;
  if (warp == 0) SB(5);
  else if (warp == CWARPS + 2) SB(0);
  else if (warp == CWARPS + 3) SB(11);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint64_t* wfull = bars;                                  // [8 pairs][D] weight half-stages landed
  uint64_t* wempty = bars + 8 * D;                         // [8 pairs][D] both warps of the pair done with it
  uint64_t* bfx = bars + 16 * D;                           // resident x
  uint64_t* bfull2 = bfx + 1;                              // [MAXS2] G2 activation slots
  uint64_t* rfree = bfull2 + MAXS2;                        // [NRB] K-partial buffer released (by the finisher)
  uint64_t* rdone = rfree + NRB;                           // [NRB][2] the 8 warps of an m-tile stored their partials
  uint64_t* sfree = rdone + 2 * NRB;                       // [MAXS2] G2 activation slot read by every warp (each compute warp arrives)
  uint64_t* xfreeb = sfree + MAXS2;                        // x no longer read (finisher arrives after the last G1 task)
  volatile int* parflag = reinterpret_cast<volatile int*>(smem + OFF_RED);   // [0] call parity + 1, set by the fill warp; [1] tasks published
  uint64_t* stored = xfreeb + 1;                           // [16] both finishers stored task j's results (j % 16)
  unsigned* tmask = reinterpret_cast<unsigned*>(smem + OFF_TMASK);   // [32] token bits per local expert
  int* eslot = reinterpret_cast<int*>(smem + OFF_MISC);    // [32] expert slot -> local expert (same values from every warp)
  int16_t* tokpair = reinterpret_cast<int16_t*>(smem + OFF_TP);
  float* rbuf = reinterpret_cast<float*>(smem + OFF_RBUF); // [NRB][16 warps][4][32] K partials
  uint8_t* bsm = smem + OFF_B;
  uint8_t* ringb = smem + OFF_RING;

  const int M = MC > 0 ? MC : p.M, NE = M * TOPK;
  const bool producer = warp == CWARPS + 2 || warp == CWARPS + 3;
  if (producer) {
    // ---- weight producers first (warp 18 pairs 0-3, warp 19 pairs 4-7; lane = pair): routes, own ring barriers, copies ----
    const int pr0 = lane < NE ? early_pr0 - p.local_start : -1;
    const int pr1 = lane + 32 < NE ? early_pr1 - p.local_start : -1;
    const int pp = (warp - CWARPS - 2) * 4 + lane;
    if (lane < 4) {
#pragma unroll
      for (int s = 0; s < D; ++s) { mbar_init(&wfull[pp * D + s], 1); mbar_init(&wempty[pp * D + s], 2); }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
    asm volatile("bar.arrive 5, %0;" :: "r"(NWARPS * 32) : "memory");   // ring barriers initialised (the others bar.sync 5)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if (warp == CWARPS + 2) SB(1);
    unsigned em = ((unsigned)pr0 < (unsigned)NLOCAL ? 1u << pr0 : 0u) | ((unsigned)pr1 < (unsigned)NLOCAL ? 1u << pr1 : 0u);
    em = __reduce_or_sync(0xffffffffu, em);
    if (warp == CWARPS + 2 && em != 0x7fffffffu) SB(2);
    // bs1f (MC == 1): task 0 is G1(expert slot 0 = lowest local expert, group bid) whenever E >= 1 (t = bid < 256 = T1):
    // issue its two half-stages now, before nG1 / nth_bit / the loop's bookkeeping
    const bool fast = (MC == 1 || (K4_MODE & 1)) && em != 0u;
    if (fast) {
      const int ex0 = __ffs(em) - 1;
      if (lane < 4) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const uint8_t* src = p.wstream + (long long)ex0 * EXPERT_BYTES + ((long long)(bid * 8 + pp) * 2 + hh) * PSTAGE;
          mbar_expect(&wfull[pp * D + hh], PSTAGE);
          bulk_g2s(ringb + (pp * D + hh) * PSTAGE, src, PSTAGE, &wfull[pp * D + hh], pol);
          SBL(176 + (pp * 16 + hh) * 3 + 2);
          SBL(11264 + pp * 128 + hh);
        }
      }
      __syncwarp();
      if (warp == CWARPS + 2) { SB(3); SB(4); }
      if (warp == CWARPS + 3) SB(12);
    }
    const int E = __popc(em), T1 = 256 * E;
    const int nG1 = (K4_MODE & 32) ? T1 / nblk : (T1 - bid + nblk - 1) / nblk, nT = nG1 + (bid < G2_GROUPS ? E : 0);   // G1 round-robin, then G2(e, bid) for every e
    if (warp == CWARPS + 2) SBV(16002, nT);
    const int el = nth_bit(em, lane);                       // slot `lane`'s local expert
    for (int i = fast ? 2 : 0; i < 2 * nT; ++i) {
      const int j = i >> 1, hh = i & 1, sl = i % D, use = i / D;
      const int t = bid + nblk * j, g2 = j >= nG1;
      const int ei = g2 ? j - nG1 : t >> 8, grp = g2 ? bid : t & 255;
      const int ex = __shfl_sync(0xffffffffu, el, ei);
      if (lane < 4) {
        if (use > 0) mbar_wait(&wempty[pp * D + sl], (use - 1) & 1);
        const uint8_t* src = p.wstream + (long long)ex * EXPERT_BYTES + ((long long)(((g2 ? G1_GROUPS : 0) + grp) * 8 + pp) * 2 + hh) * PSTAGE;
        mbar_expect(&wfull[pp * D + sl], PSTAGE);
        bulk_g2s(ringb + (pp * D + sl) * PSTAGE, src, PSTAGE, &wfull[pp * D + sl], pol);
        if (i < 16) SBL(176 + (pp * 16 + i) * 3 + 2);   // E5: issue time of half-stage i (pair pp)
        if (i == 2 * nT - 1) SBL(780 + pp);   // bs1f: last copy issued
        if (i < 128) SBL(11264 + pp * 128 + i);   // k4g: every copy issued
      }
      __syncwarp();
      if (i == 0 && warp == CWARPS + 2) SB(3);
      if (i == 1 && warp == CWARPS + 2) SB(4);
      if (i == 0 && warp == CWARPS + 3) SB(12);
    }
    return;
  }
  uint4 xv[MAXM];   // compute threads: x rows (uint4 tid of each row) loaded at entry, permuted into shared memory after routing
  if (tid < CWARPS * 32) {
#pragma unroll
    for (int r = 0; r < MAXM; ++r) if (r < M) {
      if (r == 0 || !(K4_MODE & 64)) xv[r] = __ldg(reinterpret_cast<const uint4*>(p.x + (long long)r * H) + tid);
      else xv[r] = make_uint4(0u, 0u, 0u, 0u);   // k4g mode 64: x ceiling
    }
  }
  // routes, loaded at entry: route threads (shared routing) and the producer warps (their own copy of the expert list)
  // bs1f: at MC == 1 every routing warp loads the routes itself (lanes < 8); the barrier-init warp only after its fence
  int rid = (MC == 1 ? (warp != CWARPS && lane < NE) : tid < NE) ? __ldg(p.ids + (MC == 1 ? lane : tid)) - p.local_start : -1;
  uint64_t pol_act;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_act));
  if (warp == ((MC == 1 || (K4_MODE & 8)) ? CWARPS : 0)) {   // bs1f: at MC == 1 warp 16 (no loads in flight) inits; one mbarrier per lane: bfx, bfull2[4], rfree[2], rdone[4], sfree[4], xfreeb, stored[16] (contiguous)
    static_assert(1 + MAXS2 + NRB + 2 * NRB + MAXS2 + 1 + 16 == 32, "one barrier per lane");
    tmask[lane] = 0u;
    const int cnt = lane == 0 ? 1 : lane <= MAXS2 ? (MC == 1 ? 2 : 1) : (lane > MAXS2 + NRB && lane <= MAXS2 + 3 * NRB) ? 8   // rdone: 8 warps
                  : (lane > MAXS2 + 3 * NRB && lane <= 2 * MAXS2 + 3 * NRB) ? CWARPS : 2;                                    // sfree: 16 warps
    mbar_init(bfx + lane, cnt);   // M == 1: two polling fill warps arrive on bfull2
    if (lane == 0) { parflag[0] = 0; parflag[1] = 0; }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    SB(13);
  }
  if (MC == 1 && warp == CWARPS && lane < NE) rid = __ldg(p.ids + lane) - p.local_start;   // bs1f: after the fence
  if (bid < G2_GROUPS && tid >= 64 && tid < 64 + M) {   // this CTA's output columns: warm L2 with the norm weights and topk weights
    if (tid == 64) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.nw + bid * 32));
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p.wts + (tid - 64) * TOPK));
  }
  asm volatile("bar.sync 5, %0;" :: "r"(NWARPS * 32) : "memory");   // barriers initialised, masks zeroed (the producers only arrive)
  SB(4720 + warp);   // bs1f: bar.sync 5 passed
#ifdef OKC_TIMING
  if (warp == NWARPS - 1) {   // bs1f observer: landing time of every use of every ring slot (test_wait, one lane per slot)
    const int r0 = lane < NE ? __ldg(p.ids + lane) - p.local_start : -1;
    const int r1 = lane + 32 < NE ? __ldg(p.ids + lane + 32) - p.local_start : -1;
    unsigned emo = ((unsigned)r0 < (unsigned)NLOCAL ? 1u << r0 : 0u) | ((unsigned)r1 < (unsigned)NLOCAL ? 1u << r1 : 0u);
    emo = __reduce_or_sync(0xffffffffu, emo);
    const int Eo = __popc(emo), nG1o = (K4_MODE & 32) ? 256 * Eo / nblk : (256 * Eo - bid + nblk - 1) / nblk, nTo = nG1o + (bid < G2_GROUPS ? Eo : 0);
    if (lane < 8 * D) {
      const int sl_ = lane % D, uses = (2 * nTo - sl_ + D - 1) / D;   // copies i = u D + sl < 2 nT
      const uint32_t a_ = smem_u32(&wfull[lane]);   // wfull[pair * D + slot]
      const long long t_end = clock64() + 400000;
      for (int u = 0; u < uses;) {
        if (clock64() > t_end) { SBV(1004, 1); break; }
        uint32_t ok;
        asm volatile("{\n .reg .pred q;\n mbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}" : "=r"(ok) : "r"(a_), "r"((uint32_t)(u & 1)) : "memory");
        if (ok) { if (u < 64) SBL(5000 + lane * 64 + u); ++u; } else __nanosleep(16);
      }
    }
    return;
  }
#endif

  {
    // ---- routing (compute warps + finisher), per warp in registers: expert slot `lane` (local experts in id order) ----
    unsigned emask, tml;
    int E, el, nl, bl, nmax;
    if (MC == 1) {
      // bs1f: M == 1 routing in registers, per warp, from this warp's own route loads (lanes < 8): no shared tables and no
      // bar.sync 1. One token, so expert slot s (local experts in id order) holds exactly pair s.
      emask = __reduce_or_sync(0xffffffffu, (unsigned)rid < (unsigned)NLOCAL ? 1u << rid : 0u);
      E = __popc(emask);
      el = lane < E ? nth_bit(emask, lane) : 0;
      tml = lane < E ? 1u : 0u;
      nl = lane < E ? 1 : 0;
      bl = lane < E ? lane : E;
      nmax = 1;
      if (warp == 0) SB(6);
    } else {
      if ((unsigned)rid < (unsigned)NLOCAL) atomicOr(&tmask[rid], 1u << (tid / TOPK));
      asm volatile("bar.sync 1, %0;" :: "r"((CWARPS + 4) * 32) : "memory");   // routing masks complete (compute, finishers, fills, publisher)
      if (warp == 0) SB(6);
      emask = __ballot_sync(0xffffffffu, tmask[lane] != 0u);
      E = __popc(emask);
      {
        const unsigned mine = tmask[lane];
        if (mine) eslot[__popc(emask & ((1u << lane) - 1u))] = lane;
      }
      __syncwarp();
      el = lane < E ? eslot[lane] : 0;
      tml = lane < E ? tmask[el] : 0u;          // its tokens
      nl = __popc(tml);
      bl = nl;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) { const int v = __shfl_up_sync(0xffffffffu, bl, d); if (lane >= d) bl += v; }
      bl -= nl;                                                // its first pair
      nmax = nl;
#pragma unroll
      for (int d = 16; d; d >>= 1) nmax = max(nmax, __shfl_xor_sync(0xffffffffu, nmax, d));
      nmax = max(nmax, 1);
    }
    // G2 activation slots: beside x if they fit (filled while G1 runs), else over x (filled once this CTA's G1 is done)
    // G2 activation slots: NS2e beside x (filled during G1), then NS2x inside the x rows (filled once x is released)
    const int NS2e = min(MAXS2, (BROWS - M) / nmax);
    const bool early = NS2e >= 1;   // always true with 16 rows and M <= 8
    const int NS2x = min(MAXS2 - NS2e, M / nmax);
    const int NS2 = NS2e + NS2x, srow0 = M;
    auto slotrow = [&](int sl) { return sl < NS2e ? srow0 + sl * nmax : (sl - NS2e) * nmax; };   // first B row of slot sl
    const int T1 = 256 * E;
    const int nG1 = (K4_MODE & 32) ? T1 / nblk : (T1 - bid + nblk - 1) / nblk;            // G1 tasks t = bid + nblk j (round-robin over the grid)
    const int nG2 = bid < G2_GROUPS ? E : 0;                 // then G2(e, grp = bid) for every expert slot e
    const int nT = nG1 + nG2;
    const int kc = warp >> 1, mtw = warp & 1;                // this warp: K-chunk kc of m-tile mtw of every task
    auto task = [&](int j, int& g2, int& ei, int& grp) {     // local task j -> phase, expert slot, 32-row group
      const int t = bid + nblk * j;
      g2 = j >= nG1;
      ei = g2 ? j - nG1 : t >> 8;
      grp = g2 ? bid : t & 255;
    };
    {   // route -> pair for the combine (pairs: experts in id order, tokens ascending): the expert slot's first pair by shuffle
      const bool lr = (unsigned)rid < (unsigned)NLOCAL;
      const int b0 = __shfl_sync(0xffffffffu, bl, lr ? __popc(emask & ((1u << rid) - 1u)) : 0);
      if (tid < NE) tokpair[tid] = (int16_t)(lr ? b0 + (MC == 1 ? 0 : __popc(tmask[rid] & ((1u << (tid / TOPK)) - 1u))) : -1);
    }

    if (warp < CWARPS) {
      if (MC != 1 && tid < 256) {   // (MC == 1: every G1 B row is row 0) [expert slot][token column] -> x row of the G1 B operand (columns past ne re-read row of token 0)
        const int es = tid >> 3, c = tid & 7;
        const unsigned tm = __shfl_sync(0xffffffffu, tml, es);
        smem[OFF_ROWTAB + tid] = (uint8_t)(es < E ? nth_bit(tm, c < __popc(tm) ? c : 0) : 0);
      }
      SB(4775 + warp);   // k4g: routing + row table done
      {   // x, K-permuted per 64-wide group (32-bit words), resident for the CTA's G1 tasks
#pragma unroll
        for (int r = 0; r < MAXM; ++r) {
          if (r < M) {
            const uint32_t vv[4] = {xv[r].x, xv[r].y, xv[r].z, xv[r].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int ow = tid * 4 + c, w = ow & 31;
              const int pw = ((w >> 1) & 3) * 8 + (w >> 3) + (w & 1) * 4;
              *reinterpret_cast<uint32_t*>(bsm + r * RROW + ((ow & ~31) + pw) * 4) = vv[c];
            }
          }
        }
        SB(4700 + warp);   // bs1f: this warp's x arrived and is permuted
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // x rows: generic stores, later overwritten by TMA (slots in x)
        SB(4800 + warp);   // bs1f: proxy fence done
        asm volatile("bar.sync 4, %0;" :: "r"(CWARPS * 32) : "memory");
        SB(4820 + warp);   // bs1f: bar.sync 4 passed (loop start)
      }
      if (warp == 0) SB(7);
      if (warp == 0) SBV(14, nT);
      if (warp == 0) SBV(15, nG1);
      if (warp == 0) SBV(16000, E);
      if (warp == 0) SBV(16001, K4_MODE);
      const uint32_t bsm_u = smem_u32(bsm);
      const uint32_t laneoff = (lane >> 4) * 32 + ((lane >> 3) & 1) * 16;   // ldmatrix.x4: matrix m = lane / 8 -> (k-step +m/2, k-half m%2)
      const int nn = lane & 7;                                                // this lane's B row (token column) for ldmatrix
      const int pr = warp >> 1;                                               // pair = K-chunk
      uint8_t* pring = ringb + pr * D * PSTAGE;
      int s2 = 0, ph2 = 0;   // G2 activation slot of the next G2 task and its phase (loop-carried, no runtime % / by NS2)
      const bool nocomp = (K4_MODE & 4) != 0;
      for (int j = 0; j < nT; ++j) {
        int g2, ei, grp;
        task(j, g2, ei, grp);
        uint32_t rowoff;
        if (warp == 0 && j < 32) SB(16 + 4 * j);
        if (warp == 0 && j < 64) SB(15936 + j);   // k4g: task start
        {
          if (!g2) {   // the nn-th token of the expert in resident x, from the row table
            rowoff = MC == 1 ? 0u : (uint32_t)smem[OFF_ROWTAB + ei * 8 + nn] * (uint32_t)RROW;
          } else {
            const int ne = __shfl_sync(0xffffffffu, nl, ei);
            rowoff = (uint32_t)((slotrow(s2) + (nn < ne ? nn : 0)) * RROW);
            mbar_wait(&bfull2[s2], ph2);
            if (warp == 0 && j < 64) SB(14592 + j);   // k4g: G2 B ready
          }
        }
        float acc[MT][1][4], acc2[MT][1][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { acc[0][0][k] = 0.f; acc2[0][0][k] = 0.f; }
        uint32_t bb[1];
        bb[0] = bsm_u + kc * 1024 + rowoff + laneoff;
        {
          const int i = 2 * j, s0 = i % D, s1 = (i + 1) % D;
          mbar_wait(&wfull[pr * D + s0], (i / D) & 1);
          if (warp == 0 && j < 32) SB(17 + 4 * j);
          if (j == 0) SB(820 + warp);   // bs1f: task 0 half 0 landed (this warp)
          if (j < 64) SB(8192 + (j * 16 + warp) * 2);   // k4g: every warp's half-0 wait returned
          if (warp == 0 && j == 0) SB(8);
          chunk_half_r<0>(pring + s0 * PSTAGE, mtw, bb, acc, acc2, lane,
                          [&] { __syncwarp(); if (lane == 0) { mbar_arrive1(&wempty[pr * D + s0]); if (i < 128) SBL(12288 + (pr * 128 + i) * 2 + mtw); if (i < 16) SBL(176 + (pr * 16 + i) * 3 + mtw); } }, nocomp);
          mbar_wait(&wfull[pr * D + s1], ((i + 1) / D) & 1);
          if (warp == 0 && j < 20) SB(740 + j);
          if (j == 0) SB(840 + warp);   // bs1f: task 0 half 1 landed
          if (j == nT - 1) SB(760 + warp);   // bs1f: last task's half 1 landed
          if (j < 64) SB(8192 + (j * 16 + warp) * 2 + 1);   // k4g: every warp's half-1 wait returned
          bb[0] += 512;
          chunk_half_r<1>(pring + s1 * PSTAGE, mtw, bb, acc, acc2, lane,   // reads k-groups 4-7 at +4 * CHUNK
                          [&] { __syncwarp(); if (lane == 0) { mbar_arrive1(&wempty[pr * D + s1]); if (i + 1 < 128) SBL(12288 + (pr * 128 + i + 1) * 2 + mtw); if (i + 1 < 16) SBL(176 + (pr * 16 + i + 1) * 3 + mtw); } }, nocomp);
          if (g2) {   // this warp's last B read of the slot is done; advance the slot counter
            if constexpr (MC != 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // its LDSM reads before the slot's TMA refill
            __syncwarp();
            if (lane == 0) mbar_arrive1(&sfree[s2]);
            if (++s2 == NS2) { s2 = 0; ph2 ^= 1; }
          }
        }
        if (warp == 0 && j < 32) SB(18 + 4 * j);
        if (j == 2) SB(700 + warp);
        if (j == nT - 1) SB(720 + warp);
        if (j < 64) SB(10240 + j * 16 + warp);   // k4g: every warp's compute done
        const int rb = j % NRB;
        if (j >= NRB) mbar_wait(&rfree[rb], ((j / NRB) - 1) & 1);
        reinterpret_cast<float4*>(rbuf)[(rb * CWARPS + warp) * 32 + lane] =   // this warp's slot, [lane][4]
            make_float4(acc[0][0][0] + acc2[0][0][0], acc[0][0][1] + acc2[0][0][1], acc[0][0][2] + acc2[0][0][2], acc[0][0][3] + acc2[0][0][3]);
        if (MC != 1 && j == nG1 - 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // x's last LDSM reads: the finisher's xfreeb lets TMA refill x
        __syncwarp();
        if (lane == 0) mbar_arrive1(&rdone[rb * 2 + mtw]);   // release: the finisher reads the partials after 8 arrivals
        if (j < 64) SB(14784 + j * 16 + warp);   // k4g: partials stored
      }
    } else if (warp <= CWARPS + 1) {
      // ---- finisher warps (m = warp - 16): per task, this m-tile's sums -> SwiGLU / y (+ sums of squares), publish ----
      const int m = warp - CWARPS;
      const float g13v = __ldg(p.gs13 + lane) * 256.f, g2v = __ldg(p.gs2 + lane) * 256.f;   // lane = local expert
      const int hfin = bid * 32 + m * 16 + (lane >> 2);   // every G2 task of this CTA is group bid: its norm-weight rows are fixed
      const float w0f = bid < G2_GROUPS ? __bfloat162float(p.nw[hfin]) : 0.f;
      const float w1f = bid < G2_GROUPS ? __bfloat162float(p.nw[hfin + 8]) : 0.f;
      while (parflag[0] == 0) {}
      __threadfence_block();
      if (m == 0) SB(10);
      const uint32_t tag = (uint32_t)parflag[3];             // this call's slot tag (set before parflag[0])
      int* ctr = p.ctr + (parflag[0] - 1) * CSET;
      uint32_t* irow1 = reinterpret_cast<uint32_t*>(p.inter) + (MAXP + parflag[2] * 8) * (IDIM / 2);   // M == 1 region (b32 words)
      float* ysm = reinterpret_cast<float*>(smem + Lay<D, BROWS>::OFF_YSM);
      unsigned long long* slots = reinterpret_cast<unsigned long long*>(p.ybuf);
      for (int j = 0; j < nT; ++j) {
        int g2, ei, grp;
        task(j, g2, ei, grp);
        const int ex = __shfl_sync(0xffffffffu, el, ei), ne = __shfl_sync(0xffffffffu, nl, ei), base = __shfl_sync(0xffffffffu, bl, ei);
        const float gsv = __shfl_sync(0xffffffffu, g2 ? g2v : g13v, ex);
        const int rb = j % NRB, ph = (j / NRB) & 1;
        mbar_wait(&rdone[rb * 2 + m], ph);
        if (j == nT - 1) SB(4840 + m);   // bs1f: finisher's last rdone wait returned
        if (j < 64) SB(14464 + j * 2 + m);   // k4g: finisher m's rdone wait returned
        float sv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kc2 = 0; kc2 < 8; ++kc2) {
          const float4 a = reinterpret_cast<const float4*>(rbuf)[(rb * CWARPS + 2 * kc2 + m) * 32 + lane];
          sv[0] += a.x; sv[1] += a.y; sv[2] += a.z; sv[3] += a.w;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive1(&rfree[rb]);   // compute warps may store into this buffer again
        if (lane == 0) {   // every warp is done reading this task's activations
          if (!g2 && j == nG1 - 1) mbar_arrive1(xfreeb);
        }
        if (!g2) {
          const int col = (2 * grp + m) * 8 + g;   // rows g = gate col, g + 8 = up col
          const int cw = (col & 63) >> 1, pcol = (col & ~63) + (((cw >> 1) & 3) * 8 + (cw >> 3) + (cw & 1) * 4) * 2 + (col & 1);   // K-permuted
          if (MC == 1) {   // (k4g: MC == 0 runs M >= 2 only) token 0 (lanes t4 == 0): columns g, g + 1 (pcol, pcol + 1) as one strong b32 word, +0.0 -> -0.0
            const float gate = fb_round(sv[0] * gsv), up = fb_round(sv[2] * gsv);
            const __nv_bfloat16 hb = __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
            uint32_t hv = (uint32_t)*reinterpret_cast<const unsigned short*>(&hb);
            hv = hv ? hv : 0x8000u;
            const uint32_t hn = __shfl_down_sync(0xffffffffu, hv, 4);   // column g + 1 (lane 4 (g + 1))
            if (t4 == 0 && (g & 1) == 0) st_relaxed32(irow1 + base * (IDIM / 2) + (pcol >> 1), hv | (hn << 16));
            __syncwarp();
            if (lane == 0) atomicAdd(ctr + ei, 1);   // relaxed hint for the fill warps (no fence: they validate every word)
          } else {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const int n = 2 * t4 + kk;
              if (n < ne) {
                const float gate = fb_round(sv[kk] * gsv), up = fb_round(sv[2 + kk] * gsv);
                p.inter[(long long)(base + n) * IDIM + pcol] = __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
              }
            }
            __syncwarp();
          }
        } else {
          float sq[2] = {0.f, 0.f};   // tokens 2 t4, 2 t4 + 1: sum over this m-tile's 16 rows of (y * (1 + w))^2
          {
            const int r0 = m * 16 + g;   // row of the CTA's 32-row G2 group (grp == bid)
            const float w0 = w0f, w1 = w1f;   // nw rows grp * 32 + r0 (+ 8), loaded once before the task loop
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              const float y0 = fb_round(sv[kk] * gsv), y1 = fb_round(sv[2 + kk] * gsv);
              sq[kk] += (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 4);
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 8);
              sq[kk] += __shfl_xor_sync(0xffffffffu, sq[kk], 16);
              const int n = 2 * t4 + kk;
              if (g == 0 && n < ne) st_tag(slots + (base + n) * SSLOTS + grp * 2 + m, tag, sq[kk]);   // no fence: tag-validated
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {   // then the y rows into shared memory (only this CTA's combine reads them)
              const int n = 2 * t4 + kk;
              if (n < ne) { ysm[(base + n) * 32 + r0] = fb_round(sv[kk] * gsv); ysm[(base + n) * 32 + r0 + 8] = fb_round(sv[2 + kk] * gsv); }
            }
          }
          __syncwarp();
        }
        if (m == 0 && j < 32) SB(19 + 4 * j);
        if (j < 64) SB(14336 + j * 2 + m);   // k4g: finisher m stored task j
        if (j == nT - 1) SB(560 + m);
        if (lane == 0 && MC != 1) {   // results stored: hand task j to the publisher (at most 16 tasks ahead of it); M == 1: no publisher
          if (j >= 16) while (parflag[1] <= j - 16) __nanosleep(32);
          mbar_arrive1(&stored[j % 16]);
        }
      }
      // y of this CTA's G2 group (every pair) is in ysm: hand it to the combining compute warps
      if (bid < G2_GROUPS) asm volatile("bar.arrive 3, %0;" :: "r"((CWARPS + 2) * 32) : "memory");
    } else if (warp == CWARPS + 5 && MC != 1) {
      // ---- publisher (lane 0): G1 counts per run of same-expert tasks, all G2 m-tiles at the end ----
      while (parflag[0] == 0) {}
      __threadfence_block();
      int* ctr = p.ctr + (parflag[0] - 1) * CSET;
      if (lane == 0) {
        int run = 0;
        int nrun = 0;
        for (int j = 0; j < nT; ++j) {
          mbar_wait(&stored[j % 16], (j / 16) & 1);
          int g2, ei, grp;
          task(j, g2, ei, grp);
          if (!g2) {
            run += 2;   // m-tiles
            int nxt = -1, ng = 0, ngrp = 0;
            if (j + 1 < nG1) task(j + 1, ng, nxt, ngrp);
            if (nxt != ei) {
              if (nrun < 16) SBL(600 + 2 * nrun);
              fence_acqrel(); atomicAdd(ctr + ei, run); run = 0;
              if (nrun < 16) SBL(601 + 2 * nrun);
              if (nrun < 16) SBV(632 + nrun, ei);
              if (nrun < 64) { SBL(15808 + nrun); SBV(15872 + nrun, ei); }   // k4g
              ++nrun;
            }
          }
          parflag[1] = j + 1;
        }
        SBL(562);   // no G2 publish: the combine validates every sum-of-squares slot's tag
      }
    } else {
      // ---- fill warp: call parity, then each G2 task's activation rows once its slot is free and its expert's G1 done ----
      const int hf = warp - (CWARPS + 4);                   // M == 1: fill half (warp 20: 0, warp 21: 1)
      if (hf == 0) {
        unsigned cidx = 0, c1 = 0;
        if (lane == 0) {
          cidx = atomicAdd(reinterpret_cast<unsigned*>(p.ctr + C_START), 1u) / nblk;   // call index
          if (MC == 1) c1 = atomicAdd(reinterpret_cast<unsigned*>(p.ctr + C_START1), 1u) / nblk;   // M == 1 call index
        }
        cidx = __shfl_sync(0xffffffffu, cidx, 0);
        c1 = __shfl_sync(0xffffffffu, c1, 0);
        SB(9);
        if (lane == 0) { parflag[3] = (int)(cidx + 1u); parflag[2] = (int)(c1 & 1u); __threadfence_block(); parflag[0] = (int)(cidx & 1u) + 1; }
        if (bid == 0) {   // zero the other parity's counters: the next call uses them
          int* oc = p.ctr + ((cidx & 1u) ^ 1u) * CSET;
          for (int i = lane; i < CSET; i += 32) oc[i] = 0;
        }
        if (MC == 1) {   // zero this CTA's share of the rows the previous M == 1 call used (other region); record ours
          const int rp = (int)((c1 & 1u) ^ 1u), npp = min(p.ctr[C_NP1 + rp], 8);
          uint4* z = reinterpret_cast<uint4*>(p.inter + (long long)(MAXP + rp * 8) * IDIM);
          const int nz = npp * (IDIM * 2 / 16), per = (nz + nblk - 1) / nblk;   // uint4 units
          for (int i = bid * per + lane; i < min(nz, (bid + 1) * per); i += 32) z[i] = make_uint4(0u, 0u, 0u, 0u);
          const int npc = __reduce_add_sync(0xffffffffu, nl);   // pairs this call writes into its region
          if (bid == 0 && lane == 0) p.ctr[C_NP1 + (int)(c1 & 1u)] = npc;
        }
      }
      while (parflag[0] == 0) {}
      __threadfence_block();
      const int par = parflag[0] - 1;
      int* ctr = p.ctr + par * CSET;
      unsigned g1seen = 0u;
      if (MC == 1) {
        // ---- M == 1: the fill warp and the publisher warp each poll half of every G2 task's inter row (zero-sentinel b32 words) ----
        const uint32_t* irow1 = reinterpret_cast<const uint32_t*>(p.inter) + (MAXP + parflag[2] * 8) * (IDIM / 2);
        for (int q = 0; q < nG2; ++q) {
          const int sl = q % NS2;
          if (q >= NS2) mbar_wait(&sfree[sl], ((q / NS2) - 1) & 1);
          int g2q, eq, gq;
          task(nG1 + q, g2q, eq, gq);
          const int base = __shfl_sync(0xffffffffu, bl, eq);
          if (!((g1seen >> eq) & 1u)) {   // hint: every G1 m-tile of the expert finished (relaxed counter, no ordering)
            if (lane == 0) while (!(K4_MODE & 48) && ld_relaxed(ctr + eq) < ((K4_MODE & 128) ? G1_TASKS : G1_TASKS * 3 / 4)) __nanosleep(32);   // then poll the row itself
            __syncwarp();
            if (hf == 0 && q < 64) SBL(14656 + q);
            g1seen |= 1u << eq;
          }
          const uint32_t* src = irow1 + base * (IDIM / 2) + hf * 1024 + lane * 4;   // this half: 1024 words, 8 x 512 B per warp
          uint4 v[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = ld_relaxed_v4(src + i * 128);
          for (;;) {
            bool ok = true;
#pragma unroll
            for (int i = 0; i < 8; ++i) ok = ok && nz4(v[i]);
            if (__all_sync(0xffffffffu, ok) || (K4_MODE & 48)) break;   // k4g modes 16 / 32: hand-off ceiling
            __nanosleep((K4_MODE & 512) ? 256 : 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!nz4(v[i])) v[i] = ld_relaxed_v4(src + i * 128);
          }
          uint4* dst = reinterpret_cast<uint4*>(bsm + slotrow(sl) * RROW + hf * 4096 + lane * 16);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i * 32] = v[i];
          __syncwarp();
          if (lane == 0) mbar_arrive1(&bfull2[sl]);   // release: the compute warps acquire through the slot's mbarrier
          if (hf == 0 && q < 64) SBL(14720 + q);
        }
      } else if (hf == 0) {
      for (int q = 0; q < nG2; ++q) {
        const int sl = q % NS2;
        if (q >= NS2) mbar_wait(&sfree[sl], ((q / NS2) - 1) & 1);
        else if (sl >= NS2e) mbar_wait(xfreeb, 0);   // first use of a slot inside the x rows: every G1 read of x is done
        int g2q, eq, gq;
        task(nG1 + q, g2q, eq, gq);
        const int ne = __shfl_sync(0xffffffffu, nl, eq), base = __shfl_sync(0xffffffffu, bl, eq);
        if (lane == 0) {
          if (q < 64) SBL(14656 + q);   // fill q: slot free
          if (!((g1seen >> eq) & 1u)) {
            while (!(K4_MODE & 48) && ld_acquire(ctr + eq) < G1_TASKS) __nanosleep(32);   // k4g modes 16 / 32
            asm volatile("fence.proxy.async.global;" ::: "memory");   // inter written by the generic proxy, read by the TMA
            g1seen |= 1u << eq;
          }
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the slot's generic (ldmatrix) reads before the TMA rewrite
          mbar_expect(&bfull2[sl], ne * 8192);
          if (q < 64) SBL(14720 + q);   // fill q: G1 of its expert seen, copy issued
        }
        __syncwarp();
        if (lane < ne) bulk_g2s(bsm + (slotrow(sl) + lane) * RROW, p.inter + (long long)(base + lane) * IDIM, 8192, &bfull2[sl], pol_act);
      }
      }
    }
    // ---- RMSNorm, routing weights and sum over local experts for this CTA's 32 columns (G2 group bid), every token ----
    if (warp < CWARPS && bid < G2_GROUPS) {
      const int tok = tid >> 5, col = bid * 32 + lane;   // combine thread (tid < 32 M): warp tok, lane = column of the group
      float wk[TOPK], nwv = 0.f;                          // its routing weights and norm weight, loaded before any wait
#pragma unroll
      for (int k = 0; k < TOPK; ++k) wk[k] = tid < 32 * M ? __ldg(p.wts + tok * TOPK + k) : 0.f;
      if (tid < 32 * M) nwv = __bfloat162float(p.nw[col]);
      asm volatile("bar.sync 3, %0;" :: "r"((CWARPS + 2) * 32) : "memory");   // the finishers stored every pair's y in ysm
      SB(16120 + warp);   // k4g: bar.sync 3 passed
      int npoll = 0;
      if (warp == 0) SB(565);
      const uint32_t tag = (uint32_t)parflag[3];
      const int NP = __reduce_add_sync(0xffffffffu, nl);    // local pairs (lanes >= E hold 0)
      const unsigned long long* slots = reinterpret_cast<const unsigned long long*>(p.ybuf);
      float* sred = reinterpret_cast<float*>(smem + Lay<D, BROWS>::OFF_SRED);   // [pair][8 groups of 32 slots]
      // slot s = tid + 512 k: pair 2k + (tid >= 256), group (warp & 7) of 32 consecutive slots; one coalesced 256-B load per warp
      constexpr int NV = MC == 1 ? 4 : 8;   // M1 has at most TOPK=8 local pairs
      for (int k0 = 0; 2 * k0 < NP; k0 += NV) {
        unsigned long long w[NV];
#pragma unroll
        for (int u = 0; u < NV; ++u) {
          const int s = tid + 512 * (k0 + u);
          w[u] = s < NP * SSLOTS ? ld_relaxed64(slots + s) : ((unsigned long long)tag << 32);
        }
        for (;;) {   // warp-uniform: reload every invalid word of the batch at once
          bool ok = true;
#pragma unroll
          for (int u = 0; u < NV; ++u) ok = ok && (uint32_t)(w[u] >> 32) == tag;
          if (__all_sync(0xffffffffu, ok) || (K4_MODE & 2)) break;   // k4g mode 2: tail ceiling
          ++npoll;
#pragma unroll
          for (int u = 0; u < NV; ++u) if ((uint32_t)(w[u] >> 32) != tag) w[u] = ld_relaxed64(slots + tid + 512 * (k0 + u));
        }
        float vals[NV];
#pragma unroll
        for (int u = 0; u < NV; ++u) {
          vals[u] = __uint_as_float((uint32_t)w[u]);
#pragma unroll
          for (int d = 16; d >= 4; d >>= 1) vals[u] += __shfl_xor_sync(0xffffffffu, vals[u], d);
        }
        // Eight four-lane groups finish one reduction each. Selection is
        // explicit so no register array becomes dynamically indexed local memory.
        const int u = lane >> 2;
        float v;
        if constexpr (MC == 1) {
          v = lane < 16 ? (lane < 8 ? (lane < 4 ? vals[0] : vals[1]) : (lane < 12 ? vals[2] : vals[3])) : 0.f;
        } else {
          v = lane < 16
                    ? (lane < 8 ? (lane < 4 ? vals[0] : vals[1]) : (lane < 12 ? vals[2] : vals[3]))
                    : (lane < 24 ? (lane < 20 ? vals[4] : vals[5]) : (lane < 28 ? vals[6] : vals[7]));
        }
#pragma unroll
        for (int d = 2; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d, 4);
        const int pair = 2 * (k0 + u) + (warp >> 3);
        if ((lane & 3) == 0 && u < NV && pair < NP) sred[pair * 8 + (warp & 7)] = v;
      }
      if (warp == 0) SB(564);
      SB(4600 + warp);   // bs1f: this warp's slots all valid
      if (lane == 0) SBV(16100 + warp, npoll);
      asm volatile("bar.sync 4, %0;" :: "r"(CWARPS * 32) : "memory");   // every pair's partials in sred
      if (warp == 0) SB(4850);   // bs1f: combine's bar.sync 4 passed
      if (tid < 32 * M) {
        const float* ysm = reinterpret_cast<const float*>(smem + Lay<D, BROWS>::OFF_YSM);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          const int pr = tokpair[tok * TOPK + k];
          if (pr >= 0) {
            float tot = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) tot += sred[pr * 8 + q];
            acc += rsqrtf(tot * (1.f / H) + 1e-8f) * wk[k] * ysm[pr * 32 + lane];
          }
        }
        p.out[(long long)tok * H + col] = __float2bfloat16(acc * nwv);
      }
      SB(16160 + warp);   // k4g: output stored
      if (warp == 0) SB(566);
    }
  }
  if (tid == 0) SBL(567);
  if (tid == 0) SBV(801, D);
#ifdef OKC_TIMING
  if (tid == 0 && p.tstamp) {   // bs1f calibration: (globaltimer, clock64) at the 1st and the 129th globaltimer change
    long long g0 = gtimer(), g1 = 0, c1 = 0, g = 0, c = 0;
    int n = 0;
    while (n < 129) {
      c = gtime(); g = gtimer();
      if (g != g0) { if (n == 0) { g1 = g; c1 = c; } ++n; g0 = g; }
    }
    long long* s_ = p.tstamp + (long long)bid * 16384;
    s_[1000] = g1; s_[1001] = c1; s_[1002] = g; s_[1003] = c;
  }
#endif
}
}  // namespace

#ifdef OKC_TIMING
long long* g_tstamp = nullptr;
void set_tstamp(torch::Tensor t) { g_tstamp = reinterpret_cast<long long*>(t.data_ptr<int64_t>()); }
#endif

void run(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
         torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out,
         int64_t M, int64_t local_start, int64_t grid) {
  Params p;
  p.wstream = wstream.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()); p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.ctr = ctr.data_ptr<int>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.M = (int)M; p.local_start = (int)local_start; p.max_pairs = (int)(ss.numel() / 2); p.tstamp = nullptr;
#ifdef OKC_TIMING
  p.tstamp = g_tstamp;
#endif
  TORCH_CHECK(M <= MAXM && ctr.numel() >= C_START + 1 && grid >= G2_GROUPS && ybuf.numel() >= (long long)MAXP * SSLOTS * 2, "fused v2l_b: M / ctr / grid / slots out of range");
  TORCH_CHECK(inter.numel() >= (long long)(MAXP + 16) * IDIM && ctr.numel() >= C_NP1 + 2, "fused v2l_b: inter / ctr scratch too small");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fused_moe<2, 16, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<2, 16>::SMEM);
    cudaFuncSetAttribute(fused_moe<2, 16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<2, 16>::SMEM);
    attr = true;
  }
  if (M == 1) fused_moe<2, 16, 1><<<(int)grid, NWARPS * 32, Lay<2, 16>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);   // bs1 instance
  else fused_moe<2, 16, 0><<<(int)grid, NWARPS * 32, Lay<2, 16>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

}  // namespace k4
#undef K4_MODE
#undef NCF
#undef SB
#undef SBL
#undef SBV
#undef SCK
#undef SPK
#undef TCYC_BEGIN
#undef TCYC_END
#undef TSTAMP

namespace k5 {


namespace {
#define STARTUP_MODE 0   // 0: weights after the grid count, 1: after this CTA's count release
#define PREFILL 0   // consumers write this CTA's first two G1 B entries straight into the ring
#define STAGGER 0   // first use of weight slots 2/3 waits for slots 0/1 to land
// 12 warps: 0-7 consumers (two warpgroups, 32 rows each), 8 weight producer, 9 activation producer, 10 publisher,
// 11 tile claimer. setmaxnreg moves registers from the producer warpgroup to the consumers.
constexpr int CWARPS = 16, NWARPS = 20, NT = NWARPS * 32;
constexpr int MT = 1, KG = 8, CHUNK = 576;
#ifndef SK_PAD
#define SK_PAD 0
#endif
#ifndef SC_BREG
#define SC_BREG 70656
#endif
// SCOMP-K m-tile K-chunk block: [P 32 x {W0, W2} u64][Q 32 x W1 u32][codes half 0: 4 x 512 B][codes half 1][SK_PAD zero bytes]
constexpr int SK_P = 0, SK_Q = 256, SK_C = 384, SK_MT = SK_C + 2 * 2048 + SK_PAD;   // 4480 = 35 x 128 B
static_assert(SK_MT % 128 == 0, "SCOMP-K alignment");
constexpr int GSTAGE = 2 * SK_MT;                                           // a 32-row group's K-chunk: [m-tile 0 block][m-tile 1 block]
constexpr int STAGE = KG * MT * CHUNK;                                      // 9216: a warp's 32 rows x one 512-wide K-chunk
constexpr int HSTAGE = STAGE / 2;                                           // 4608: half a K-chunk (k-groups 0-3 | 4-7)
constexpr int NSW = 4;                                                      // half-stages per consumer warp pair
constexpr int NSK = NSW / 2, KSTAGE = GSTAGE;                               // K-chunk slots per pair (2 x SK_MT = 8960 B)
static_assert(!PREFILL && !STAGGER, "v16zxs: K-chunk slots and entries assume neither");
constexpr int G1_GROUPS = 256;
constexpr long long EXPERT_BYTES = 384LL * 8 * GSTAGE;                       // [group 0..383][K-chunk 0..7][m-tile 0..1][SK_MT]
constexpr int H = 4096, IDIM = 4096, TOPK = 8, NLOCAL = 32;
constexpr int MAXM = 256, MW = MAXM / 32, MAXP = MAXM * TOPK, MAXV = 64, VTOK = 64;   // virtual experts: <= 64 tokens
constexpr int NPPAD = MAXP + 8 * MAXV;                                      // padded activation rows per half-chunk (virtual experts rounded to 8)
constexpr int NMETA = 16, NTL = 16, NTD = 8;                                // activation entry slots, tile-list slots, tile-done barriers
// shared memory map
constexpr int OFF_ROUTE = 2048;   // ints: cnt off vexp vbase vcnt vcost vorder misc meta mend tseq tval
constexpr int OFF_MASK = 4608, OFF_WPRE = 5632, OFF_PTOK = 6144, OFF_TP = OFF_PTOK + MAXP * 2;
constexpr int NPAIR = CWARPS / 2, PSTAGE = 2 * HSTAGE;                     // warp pairs share a ring of 4608-B half-stages
constexpr int OFF_RING = OFF_TP + MAXP * 2, OFF_B = OFF_RING + NPAIR * NSK * KSTAGE;   // SCOMP-K: 2 K-chunk slots per pair
constexpr int BREG = SC_BREG, SMEM = OFF_B + BREG;                          // activation byte ring (SC_BREG: the base's 70656 B)
static_assert(SMEM <= 232448, "SCOMP-K: shared memory");
static_assert((2 * CWARPS * NSW + 2 * NMETA + NTD) * 8 <= OFF_ROUTE && OFF_ROUTE + 609 * 4 + 64 <= OFF_MASK && OFF_B % 1024 == 0 && BREG % 1024 == 0, "smem map");
// counters: two parity sets of CSET ints ([v] G1 tile-warps done per virtual expert, [C_G2] G2 tile-warps done), then the call counter
// [C_CQ] combine slots taken; G2 items published per virtual expert v: ((int*)ss)[v * G2E_STRIDE], one 128-B line each
constexpr int C_G2 = MAXV, C_Q = MAXV + 1, C_GATH = MAXV + 2, C_CQ = MAXV + 3, CSET = MAXV + 8, C_START = 2 * CSET;
constexpr int G2E_STRIDE = 32;
constexpr int C_PRIVATE = 512;
constexpr int K2A_WGU = 4;   // k2a W: wgmma tiles with NC <= this run unrolled halves
constexpr int WG_MIN = 2;   // window WG: classes NC >= WG_MIN run register-A wgmma (the base: 3), below mma.sync
constexpr int G2_DONE = 32;                                                // G2 items per virtual expert (16 tiles x 2 halves)
constexpr int FK_MIN = 96;   // k2b F256: M >= FK_MIN runs fused_moe<true> (G2 tiles as 16 full-K items per virtual expert)
#define SHARE_MODE 1   // 1: the first CTA to finish publishes the combine order, later ones copy it; 0: each computes it
constexpr int OSH = 160, OSTRIDE = 140;      // ctr ints: per call parity [ready][writer][order: 128 ints = 256 int16]
constexpr int G1_DONE = 32 * CWARPS;                                       // 32 tiles x 8 warps per virtual expert

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wg_rs24(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs32(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs40(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\nwgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs48(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs56(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\nwgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs64(float* c, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_rs16(float* c, const uint32_t* a, uint64_t db) {   // window WG
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int N> __device__ __forceinline__ void wg_rs(float* c, const uint32_t* a, uint64_t d) {
  if constexpr (N == 16) wg_rs16(c, a, d); else if constexpr (N == 24) wg_rs24(c, a, d); else if constexpr (N == 32) wg_rs32(c, a, d); else if constexpr (N == 40) wg_rs40(c, a, d); else if constexpr (N == 48) wg_rs48(c, a, d); else if constexpr (N == 56) wg_rs56(c, a, d); else if constexpr (N == 64) wg_rs64(c, a, d);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t desc_of(uint32_t a) {   // K-major, 128B swizzle, SBO 1024 B (8 rows x 128 B)
  return (uint64_t)((a & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// byte offset of element (row n, permuted 32-bit word pw) inside an atom of a v block: 128B swizzle on 16-B chunks
__device__ __forceinline__ int swz(int n, int pw) { return n * 128 + ((((pw >> 2) ^ (n & 7))) << 4) + (pw & 3) * 4; }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory"); }
__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, uint32_t n) {   // n arrivals at once (null entries)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t phase) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return r != 0;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ int ld_relaxed(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void red_add(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t bmul2b(uint32_t a, __nv_bfloat162 s) { __nv_bfloat162 r = __hmul2(u2b(a), s); return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ float ex2_ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }   // k2a E
__device__ __forceinline__ uint32_t mad_hi(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// value * 2^-126 as bf16, exact (subnormal 0.5 included). Layout L8 (agent_l8.md): 8 instructions for 8 values,
// a[1] / a[0] one rotate + mask each, a[3] one IMAD = three disjoint left shifts (2, 7, 12: no carries) + 2 masks
__device__ __forceinline__ void decode8(uint32_t w, uint32_t* a) {
  a[2] = w & 0x81C081C0u;
  a[1] = __funnelshift_l(w, w, 10) & 0x81C081C0u;
  a[0] = __funnelshift_l(w, w, 13) & 0x81C081C0u;
  a[3] = ((w & 0x001B001Bu) * 4228u) & 0x81C081C0u;
}
// bf16x2 (s_g, s_g8) * 2^118 for k-step q of a scale word [s_g(2p), s_g(2p+1), s_g8(2p), s_g8(2p+1)]

// ---- packed scales (SPACK): [256 B: lane-major 8 bytes][k-group 4][512 B codes] per (m-tile, half) block ----
__device__ __forceinline__ __nv_bfloat162 spk_q0(uint32_t w) {   // bytes 0, 2 -> bf16x2 (s_g, s_g8) * 2^118: LOP3 + LEA
  return u2b((w & 0x007F007Fu) * 16u + 0x77007700u);
}
__device__ __forceinline__ __nv_bfloat162 spk_q1(uint32_t w) {   // bytes 1, 3: LOP3 + LEA.HI
  return u2b(mad_hi(w & 0x7F007F00u, 1u << 28, 0x77007700u));
}
template <int K4> __device__ __forceinline__ __nv_bfloat162 spk(uint2 sv) {
  const uint32_t w = K4 < 2 ? sv.x : sv.y;
  return (K4 & 1) ? spk_q1(w) : spk_q0(w);
}
#define SPK(k4, sv) ((k4) == 0 ? spk<0>(sv) : (k4) == 1 ? spk<1>(sv) : (k4) == 2 ? spk<2>(sv) : spk<3>(sv))
template <int Q> __device__ __forceinline__ __nv_bfloat162 scale_pair(uint32_t word) {
  if (Q == 0) return u2b((word & 0x007F007Fu) * 16u + 0x77007700u);
  return u2b(mad_hi(word & 0x7F007F00u, 1u << 28, 0x77007700u));
}

// ---- SCOMP-K decode: K2 once per K-chunk from W2's base field; a k-group's (row g, row g + 8) pair in slot S of a word
__device__ __forceinline__ uint32_t skk2(uint32_t w2) { return mad_hi(w2 & 0xFC00FC00u, 1u << 26, 0x7B007B00u); }
template <int S> __device__ __forceinline__ __nv_bfloat162 skf(uint32_t w, uint32_t k2) {
  if (S == 0) return u2b((w & 0x001F001Fu) * 16u + k2);              // bits 0-4 / 16-20: << 4
  if (S == 1) return u2b(mad_hi(w & 0x03E003E0u, 1u << 31, k2));      // bits 5-9 / 21-25: >> 1
  return u2b(mad_hi(w & 0x7C007C00u, 1u << 26, k2));                  // bits 10-14 / 26-30: >> 6
}
// k-group k4 of half H: k-groups 0-2 of the half from wh (W0 or W1), k-group 3 from slot H of w2
#define SKD(k4, wh, w2, H, k2) ((k4) == 0 ? skf<0>(wh, k2) : (k4) == 1 ? skf<1>(wh, k2) : (k4) == 2 ? skf<2>(wh, k2) : skf<(H)>(w2, k2))

#ifndef K5X_EV
#define K5X_EV(i) do {} while (0)
#define K5X_EVL(i) do {} while (0)
#define K5X_CNT do {} while (0)
#define K5X_GLAND
#endif
struct Params {
  const uint8_t* wstream; const float* gs13; const float* gs2;
  const __nv_bfloat16* x; const int* ids; const float* wts; const __nv_bfloat16* nw;
  __nv_bfloat16* inter; float* ybuf; float* ss; int* ctr; __nv_bfloat16* out;
  int M, local_start, max_pairs;
  long long* tstamp;
};
#ifdef OKC_TIMING
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long gtime_dep(int r) { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) : "r"(r)); return t; }
// tail stamps: per CTA 256 slots after the probe's tile logs (probe_tail.py reads them)
#define TLP(pp) ((pp).tstamp ? (pp).tstamp + (long long)gridDim.x * 120 + 512 + (long long)blockIdx.x * 256 : (long long*)nullptr)
#define TLS(pp, k) do { long long* _t = TLP(pp); if (_t) _t[k] = gtime(); } while (0)
#define TLV(pp, k, v) do { long long* _t = TLP(pp); if (_t) _t[k] = (v); } while (0)
#define TSTAMP(k) do { if (lane == 0) ts[k] = gtime(); } while (0)
#define TCYC_BEGIN long long _c0 = clock64();
#define TCYC_END(k) do { if (lane == 0) ts[k] += clock64() - _c0; } while (0)
#else
#define TLS(pp, k) do {} while (0)
#define TLV(pp, k, v) do {} while (0)
#define TSTAMP(k) do {} while (0)
#define TCYC_BEGIN
#define TCYC_END(k) do {} while (0)
#endif
#ifdef OKC_TAILLITE   // probe-only tail stamps at [cta * 256 + 200 + k] of the timing region
#ifndef OKC_TIMING
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long gtime_dep(int r) { long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t) : "r"(r)); return t; }
#endif
#define LITEP(pp) ((pp).tstamp ? (pp).tstamp + (long long)gridDim.x * 120 + 512 + (long long)blockIdx.x * 256 + 200 : (long long*)nullptr)
#define LITE(pp, k) do { long long* _l = LITEP(pp); if (_l) _l[k] = gtime(); } while (0)
#else
#define LITE(pp, k) do {} while (0)
#endif

template <int N> struct IC { static constexpr int value = N; };
__device__ __forceinline__ int nc_of(int n) { return (n + 7) / 8; }
__device__ __forceinline__ int cost_of(int nc) { return 19 + (39 * (nc - 1)) / 7; }   // NC1 1.9 us .. NC8 5.8 us per iteration

// half of one K-chunk (k-groups 4H .. 4H+3) of this warp's 32 rows against NC token chunks of 8. st + (kg * MT + mt) * CHUNK
// addresses k-group kg's data (the caller offsets st for half-stages).
template <int NC, int H>
__device__ __forceinline__ void chunk_half(const uint8_t* st, uint32_t wh, uint32_t w2, uint32_t k2, const uint32_t (&bb)[NC], uint32_t xo,
                                           float (&acc)[MT][NC][4], int lane, float (&accb)[3][MT][NC][4]) {   // k5lat ACC4: NC1's chains 1-3
  constexpr bool DB = NC <= 4;   // B fragments for the next pair prefetched (registers permitting)
  constexpr uint32_t AS = NC * 1024;   // atom stride: NC * 8 rows x 128 B
  const int g = lane >> 2, t4 = lane & 3;
  uint32_t bp0[NC][4], bp1[DB ? NC : 1][4];
  if constexpr (DB) {
#pragma unroll
    for (int c = 0; c < NC; ++c) ldsm_x4(bb[c] + xo, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
  }
  static_assert(MT == 1, "SCOMP-K blocks assume one m-tile per warp");
  const uint8_t* hb = st + SK_C + H * 2048;   // this half's codes (4 x 512 B); scales: wh, w2, k2 (loaded once per K-chunk)
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4) {
    uint4 w4[MT];
    __nv_bfloat162 sp[MT];   // permuted K: this thread's 16 values per row in the k-group are NVFP4 group 4 kg + t4
    w4[0] = reinterpret_cast<const uint4*>(hb + k4 * 512)[lane];
    sp[0] = SKD(k4, wh, w2, H, k2);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const int pi = k4 * 2 + pr;
      if constexpr (DB) {
        if (pi + 1 < 8) {
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const uint32_t ad = bb[c] + ((pi + 1) >> 1) * AS + (xo ^ (((pi + 1) & 1) << 6));
            if (pi & 1) ldsm_x4(ad, bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
            else ldsm_x4(ad, bp1[c][0], bp1[c][1], bp1[c][2], bp1[c][3]);
          }
        }
      } else {
#pragma unroll
        for (int c = 0; c < NC; ++c) ldsm_x4(bb[c] + (pi >> 1) * AS + (xo ^ ((pi & 1) << 6)), bp0[c][0], bp0[c][1], bp0[c][2], bp0[c][3]);
      }
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int e4 = pr * 2 + e2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t w = e4 == 0 ? w4[mt].x : e4 == 1 ? w4[mt].y : e4 == 2 ? w4[mt].z : w4[mt].w;
          uint32_t a[4];
          decode8(w, a);
          a[0] = bmul2b(a[0], __low2bfloat162(sp[mt])); a[2] = bmul2b(a[2], __low2bfloat162(sp[mt]));
          a[1] = bmul2b(a[1], __high2bfloat162(sp[mt])); a[3] = bmul2b(a[3], __high2bfloat162(sp[mt]));
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const int ch = pr * 2 + e2;   // k5lat ACC4
            float* cc = (NC == 1 && ch > 0) ? accb[ch - 1][mt][c] : acc[mt][c];
            if (DB && (pi & 1)) mma16816(cc, a, bp1[DB ? c : 0][e2 * 2], bp1[DB ? c : 0][e2 * 2 + 1]);
            else mma16816(cc, a, bp0[c][e2 * 2], bp0[c][e2 * 2 + 1]);
          }
        }
      }
    }
  }
}

// half of one K-chunk with register-A WGMMA: this warp decodes its 16 rows, its warpgroup multiplies 64 rows x N tokens.
// bent: shared address of the half's activation entry (4 atoms of N rows x 128 B, 1024-B aligned).
template <int NC, int H, bool DRAIN = true>   // k2a W: H = this half's k-group-3/7 slot of W2; !DRAIN: the last group drains in the next half
__device__ __forceinline__ void chunk_half_wg(const uint8_t* st, uint32_t wh, uint32_t w2, uint32_t k2, uint32_t bent, float (&acc)[MT][NC][4],
                                              int lane) {
  constexpr int N = NC * 8;
  const uint8_t* hb = st + SK_C;
  float* ac = &acc[0][0][0];
  uint32_t A[4][4];
  auto decg = [&](auto k4c, const uint4 w4) {
    constexpr int k4 = decltype(k4c)::value;
    const __nv_bfloat162 sp = SKD(k4, wh, w2, H, k2);
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      const uint32_t w = e4 == 0 ? w4.x : e4 == 1 ? w4.y : e4 == 2 ? w4.z : w4.w;
      decode8(w, A[e4]);
      A[e4][0] = bmul2b(A[e4][0], __low2bfloat162(sp)); A[e4][2] = bmul2b(A[e4][2], __low2bfloat162(sp));
      A[e4][1] = bmul2b(A[e4][1], __high2bfloat162(sp)); A[e4][3] = bmul2b(A[e4][3], __high2bfloat162(sp));
    }
  };
  // k5lat PF: k-group k + 1's code words are loaded before k-group k's wgmma fence (the fence / wait asm carry memory
  // clobbers: a load placed after the wait waits a full LDS latency before its decode can start)
  const uint4* hq = reinterpret_cast<const uint4*>(hb) + lane;
  const uint64_t d0 = desc_of(bent);
  uint4 q0 = hq[0], q1 = hq[32];
  decg(IC<0>{}, q0);
#define WG_KG(K4)                                                                              \
  wg_fence();                                                                                  \
  _Pragma("unroll") for (int j = 0; j < 4; ++j) wg_rs<N>(ac, A[j], d0 + (uint64_t)((((K4) * N * 128) + j * 32) >> 4)); \
  wg_commit();                                                                                 \
  wg_wait<1>();
  q0 = hq[64];
  WG_KG(0) decg(IC<1>{}, q1);
  q1 = hq[96];
  WG_KG(1) decg(IC<2>{}, q0);
  WG_KG(2) decg(IC<3>{}, q1);
  WG_KG(3)
#undef WG_KG
  if constexpr (DRAIN) {
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NC * 4; ++i) asm volatile("" : "+f"(ac[i]) :: "memory");
  }
}

// Combine order, computed by the 512 consumer threads once this CTA's work loop ends (about 1 us of idle time): tokens by
// the G2 position of their last-finishing virtual expert (no local route: first), stable in token order.
__device__ __forceinline__ void combine_order(int16_t* corder, int16_t* cnt, int* base, int* posv, const int* vorder, const int* vbase,
                                              const int16_t* tokpair, int V, int M, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < V; i += 512) posv[vorder[i]] = i;
  for (int i = tid; i < 8 * 65; i += 512) cnt[i] = 0;
  asm volatile("bar.sync 2, 512;" ::: "memory");
  int kk = 65;   // bucket: 0 no local route, 1 + G2 position of the token's last virtual expert; 65 past M
  unsigned m = 0;
  if (warp < 8) {   // token tid
    if (tid < M) {
      kk = 0;
      for (int k = 0; k < TOPK; ++k) {
        const int pp = tokpair[tid * TOPK + k];
        if (pp >= 0) {
          int lo = 0, hi = V - 1;
          while (lo < hi) { const int md = (lo + hi + 1) >> 1; if (vbase[md] <= pp) lo = md; else hi = md - 1; }
          kk = max(kk, 1 + posv[lo]);
        }
      }
    }
    m = __match_any_sync(0xffffffffu, kk);
    if (kk < 65 && lane == __ffs(m) - 1) cnt[warp * 65 + kk] = (int16_t)__popc(m);   // [warp][bucket] counts
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp == 0) {   // bucket starts
    int a = 0, b = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { a += cnt[w * 65 + lane]; b += cnt[w * 65 + lane + 32]; }
    int ia = a, ib = b;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int xa = __shfl_up_sync(0xffffffffu, ia, d), xb = __shfl_up_sync(0xffffffffu, ib, d);
      if (lane >= d) { ia += xa; ib += xb; }
    }
    const int ta = __shfl_sync(0xffffffffu, ia, 31), tb = __shfl_sync(0xffffffffu, ib, 31);
    base[lane] = ia - a; base[lane + 32] = ta + ib - b;
    if (lane == 0) base[64] = ta + tb;
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp < 8 && kk < 65) {
    int pos = base[kk] + __popc(m & ((1u << lane) - 1u));
    for (int w = 0; w < warp; ++w) pos += cnt[w * 65 + kk];
    corder[pos] = (int16_t)tid;
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
}


// One aligned 64-bit strong operation carries both payload and its generation.
// Readers never infer visibility of another address from this word's tag.
__device__ __forceinline__ void epoch_store(unsigned long long* p, float a, float b, unsigned epoch) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
  const unsigned bits = *reinterpret_cast<const unsigned*>(&pair);
  const unsigned long long word = ((unsigned long long)epoch << 32) | bits;
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(word) : "memory");
}
__device__ __forceinline__ void epoch_read(const unsigned long long* p, float* y, unsigned epoch) {
  unsigned long long a, b, c, d;
  bool pending;
  do {
    asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];"
                 : "=l"(a), "=l"(b) : "l"(p) : "memory");
    asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];"
                 : "=l"(c), "=l"(d) : "l"(p + 2) : "memory");
    pending = (unsigned)(a >> 32) != epoch || (unsigned)(b >> 32) != epoch
           || (unsigned)(c >> 32) != epoch || (unsigned)(d >> 32) != epoch;
  } while (__any_sync(0xffffffffu, pending));
  const unsigned words[4] = {(unsigned)a, (unsigned)b, (unsigned)c, (unsigned)d};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __nv_bfloat162 v = u2b(words[j]);
    y[j] = __low2float(v); y[j+4] = __high2float(v);
  }
}

// RMSNorm, routing weights and sum over local experts, two tokens per slot: 512 threads x 8 columns. The slot's routes go
// in chunks of 4: their y rows are loaded into registers, their sums of squares of y * (1 + w) reduced in one block
// reduction (smem double-buffered across chunks), and the normalized, weighted rows accumulated; y is read once.
// Slots follow corder (readiness order) and are taken from a grid-wide queue; one lane per distinct virtual expert of the
// slot waits (acquire) until all of its G2_DONE items are published, so a slot is combined as soon as its tokens are final.
template <bool fk>
__device__ __noinline__ void combine_slots(const __nv_bfloat16* nw, const float* wts, const float* ybuf, __nv_bfloat16* out,
                                           const int16_t* tokpair, const int* vorder, const int* vbase, int* posv, int V, int* ctr,
                                           const int* g2e, uint8_t* smem, int M, int* osh, int tid, unsigned epoch
#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
                                           , long long* tl
#endif
                                           ) {
  const int lane = tid & 31, warp = tid >> 5, h = fk ? (tid >> 1) * 16 + (tid & 1) * 4 : tid * 8;
  float* red = reinterpret_cast<float*>(smem + OFF_PTOK);   // [2 buffers][16 warps][4 routes] sums of squares, then the entry list
  int16_t* corder = reinterpret_cast<int16_t*>(smem + OFF_MASK);
  int* lp = reinterpret_cast<int*>(red + 256);
  int* lt = lp + 16;
  float* lw = reinterpret_cast<float*>(lt + 16);
  int* ln = reinterpret_cast<int*>(lw + 16);   // [0] entries (-1: no slot left), [1] [2] the slot's tokens (-1: none)
  int* lv = ln + 8;   // k5start CT: [route] its virtual expert
  float wv[8];
  {
    uint4 q;
    if (fk) {
      const uint2 a = *reinterpret_cast<const uint2*>(nw + h), b = *reinterpret_cast<const uint2*>(nw + h + 8);
      q = make_uint4(a.x, a.y, b.x, b.y);
    } else q = *reinterpret_cast<const uint4*>(nw + h);
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) { const __nv_bfloat162 b2 = u2b(qq[j]); wv[2 * j] = __low2float(b2); wv[2 * j + 1] = __high2float(b2); }
  }
  const int nslots = M;   // one token per slot
#ifdef OKC_TIMING
  int nsl = 0;
#endif
  int snext = 0;   // warp 0 lane 0: the next slot, taken while the current one finishes (its round trip is hidden)
  if (tid == 0) snext = atomicAdd(ctr + C_CQ, 1);
  // the combine order: copy it when a CTA that finished earlier published it, else compute it (and publish it if first)
  if (tid == 0) ln[3] = ld_acquire(osh);
  asm volatile("bar.sync 2, 512;" ::: "memory");
  const int copied = ln[3];
  if (copied) {
    for (int i = tid; i < (M + 1) >> 1; i += 512) reinterpret_cast<int*>(corder)[i] = __ldcg(osh + 2 + i);
    asm volatile("bar.sync 2, 512;" ::: "memory");
  } else {
    combine_order(corder, reinterpret_cast<int16_t*>(smem + OFF_PTOK + 2048), reinterpret_cast<int*>(smem + OFF_WPRE), posv, vorder,
                  vbase, tokpair, V, M, tid);
    if (warp == 0) {
      int w = 0;
      if (lane == 0) w = atomicCAS(osh + 1, 0, 1);
      w = __shfl_sync(0xffffffffu, w, 0);
      if (w == 0) {   // first here: publish it (this CTA is idle; the fence is off every critical path)
        for (int i = lane; i < (M + 1) >> 1; i += 32) osh[2 + i] = reinterpret_cast<const int*>(corder)[i];
        __syncwarp();
        if (lane == 0) { fence_acqrel(); atomicExch(osh, 1); }
      }
    }
  }
#ifdef OKC_TAILLITE
  int nlite = 0;
  if (tl && tid == 0) { tl[6] = gtime(); tl[12] = copied; }   // combine order done (copied or computed)
#endif
  for (;;) {
    if (warp == 0) {
      const int s = __shfl_sync(0xffffffffu, snext, 0);
#ifdef OKC_TIMING
      const long long tpop = gtime_dep(s);
#endif
      if (s >= nslots) {
        if (lane == 0) ln[0] = -1;
#ifdef OKC_TAILLITE
        if (tl && lane == 0) tl[11] = nlite;
#endif
#ifdef OKC_TIMING
        if (tl && lane == 0) { tl[16] = tpop; tl[10] = nsl; }
#endif
      } else {
        const int t = 0, k = lane & 7;
        const int tok = lane < 8 ? (int)corder[s] : -1;   // lanes 0-7: the token's 8 routes
        const int pp = tok >= 0 ? (int)tokpair[tok * TOPK + k] : -1;
        const unsigned bal = __ballot_sync(0xffffffffu, pp >= 0);
        float wg = 0.f;
        int vv = -1;
        if (pp >= 0) {
          wg = __ldg(wts + tok * TOPK + k);
          int lo = 0, hi = V - 1;   // virtual expert of pair pp: last v with vbase[v] <= pp
          while (lo < hi) { const int md = (lo + hi + 1) >> 1; if (vbase[md] <= pp) lo = md; else hi = md - 1; }
          vv = lo;
        }
        if (pp >= 0) {   // k5start CT: no wait here (each warp waits below for its own G2 tile of each route's expert)
          const int e = __popc(bal & ((1u << lane) - 1u));
          lp[e] = pp; lt[e] = t; lw[e] = wg; lv[e] = vv;
        }
        if (lane == 0) {
          ln[0] = __popc(bal);
          ln[1] = (int)corder[s];
          ln[2] = -1;
        }
        __syncwarp();
#ifdef OKC_TAILLITE
        if (tl && lane == 0 && nlite++ == 0) tl[7] = gtime_dep(s);   // first slot ready
#endif
#ifdef OKC_TIMING
        if (tl && lane == 0) { if (nsl == 0) { tl[8] = tpop; tl[9] = s; } tl[11] = s; tl[12] = tpop; tl[13] = gtime(); tl[17] = __popc(bal); }
        ++nsl;
#endif
      }
    }
    asm volatile("bar.sync 2, 512;" ::: "memory");
    const int n = ln[0];
    if (n < 0) break;
    const int tok0 = ln[1];
    if (!fk && lane < n) {   // k5start CT: this warp's 256 columns are G2 tile `warp` of route lane's expert: its items published
      const int* c = g2e + lv[lane] * G2E_STRIDE + warp;
      while (ld_acquire(c) < (fk ? 1 : 2)) __nanosleep(64);   // full-K (F256): one item per tile, else two half-K items
    }
    __syncwarp();
    if (n == 0 && tid == 0) snext = atomicAdd(ctr + C_CQ, 1);   // no local route: zeros, take the next slot now
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < n; c0 += 4) {
      float y[4][8], s4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = c0 + i;
#pragma unroll
        for (int j = 0; j < 8; ++j) y[i][j] = 0.f;
        if (e < n && fk) {   // k2b F256: the pair's full-K y row (fp32, half 0 of [pair][2][H])
          const auto* yb = reinterpret_cast<const unsigned long long*>(ybuf) + (long long)lp[e] * (H / 2) + tid * 4;
          epoch_read(yb, y[i], epoch);
        } else if (e < n) {   // the two half-K partials (fp32) of the pair's y row
          const float* yb = ybuf + (long long)lp[e] * 2 * H + h;
          const float4 a = __ldcg(reinterpret_cast<const float4*>(yb)), b = __ldcg(reinterpret_cast<const float4*>(yb) + 1);
          const float4 c2 = __ldcg(reinterpret_cast<const float4*>(yb + H)), d2 = __ldcg(reinterpret_cast<const float4*>(yb + H) + 1);
          y[i][0] = a.x + c2.x; y[i][1] = a.y + c2.y; y[i][2] = a.z + c2.z; y[i][3] = a.w + c2.w;
          y[i][4] = b.x + d2.x; y[i][5] = b.y + d2.y; y[i][6] = b.z + d2.z; y[i][7] = b.w + d2.w;
        }
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { if (!fk) y[i][j] = fb_round(y[i][j]); const float v = y[i][j] * wv[j]; sq += v * v; }
        s4[i] = sq;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 16; d >= 8; d >>= 1) s4[i] += __shfl_xor_sync(0xffffffffu, s4[i], d);
      // After xor16/xor8, lanes differing only in bits 3/4 hold the same
      // positive sum. Each eight-lane group finishes one route's xor4/2/1.
      // All register-array indices remain static.
      const int route = lane >> 3;
      float one = lane < 16 ? (lane < 8 ? s4[0] : s4[1]) : (lane < 24 ? s4[2] : s4[3]);
#pragma unroll
      for (int d = 4; d; d >>= 1) one += __shfl_xor_sync(0xffffffffu, one, d, 8);
      float* rc = red + ((c0 >> 2) & 1) * 64;
      if ((lane & 7) == 0) rc[warp * 4 + route] = one;
      asm volatile("bar.sync 2, 512;" ::: "memory");
      if (c0 == 0 && tid == 0) snext = atomicAdd(ctr + C_CQ, 1);   // this slot is final: take the next while it is combined
#ifdef OKC_TIMING
      if (c0 == 0 && tl && tid == 0) tl[14] = gtime();
#endif
      // Four eight-lane groups reduce four routes concurrently. The first
      // add pairs warp r with r+8, exactly the old xor8 stage. The remaining
      // xor4/2/1 stages keep the same addition tree; no extra CTA barrier.
      const int rr = lane >> 3, row = lane & 7, re = c0 + rr;
      float total = rc[row * 4 + rr] + rc[(row + 8) * 4 + rr];
#pragma unroll
      for (int d = 4; d; d >>= 1) total += __shfl_xor_sync(0xffffffffu, total, d, 8);
      const float route_scale = re < n ? rsqrtf(total * (1.f / H) + 1e-8f) * lw[re] : 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float r = __shfl_sync(0xffffffffu, route_scale, i * 8);
        const int e = c0 + i;
        if (e < n) {
#pragma unroll
          for (int j = 0; j < 8; ++j) acc0[j] += r * y[i][j];
        }
      }
    }
    {
      const int tok = tok0;
      if (tok >= 0) {
        uint4 ov;
        uint32_t* o32 = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x0 = acc0[2 * j] * wv[2 * j], x1 = acc0[2 * j + 1] * wv[2 * j + 1];
          __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
          o32[j] = *reinterpret_cast<uint32_t*>(&b2);
        }
        if (fk) {
          *reinterpret_cast<uint2*>(out + (long long)tok * H + h) = make_uint2(ov.x, ov.y);
          *reinterpret_cast<uint2*>(out + (long long)tok * H + h + 8) = make_uint2(ov.z, ov.w);
        } else *reinterpret_cast<uint4*>(out + (long long)tok * H + h) = ov;
      }
    }
#ifdef OKC_TIMING
    if (tl && tid == 0) tl[15] = gtime();
#endif
#ifdef OKC_TAILLITE
    if (tl && tid == 0) tl[8] = gtime();   // last slot stored
#endif
    asm volatile("bar.sync 2, 512;" ::: "memory");   // the list (and red) are rewritten for the next slot
  }
}

struct TileId { int ph, v, tt, h0, nh; };   // h0, nh: first half-chunk and half-chunks of this item

template <bool FK, bool LATE>   // k2b F256: G2 tiles as full-K items (one item per tile, 16 per virtual expert); critpath LATE (M <= 32): claim at the weight producer's last issue of the current tile
__global__ void __launch_bounds__(NT, 1) fused_moe(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0), lane = tid % 32, g = lane / 4, t4 = lane % 4;   // k5fast UF
  const int bid = blockIdx.x, nblk = gridDim.x;
  if constexpr (FK) p.ybuf += 2LL * MAXP * H;
  const int M = p.M, NE = M * TOPK;
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 0);
#endif
#ifdef OKC_TIMING
  long long* sst = p.tstamp ? p.tstamp + gridDim.x * 120 + 512 + blockIdx.x * 256 : nullptr;
#define SST(k) do { if (sst) { long long _t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); sst[k] = _t; } } while (0)
  if (tid == 0) SST(0);
#else
#define SST(k) do {} while (0)
#endif
  // k5fast EG3: the 16 consumer warps hold the routes (512 threads, RPT each); warp 18 issues the call counter at entry
  constexpr int NR = CWARPS * 32, RPT = LATE ? 1 : (MAXP + NR - 1) / NR;
  constexpr int MW = LATE ? 1 : 8;
  static_assert(RPT == (LATE ? 1 : 4) && NMETA == 16 && NPAIR * NSK == 16 && NTD <= 32 && MW == (LATE ? 1 : 8), "k5fast EG3: lane maps");
  unsigned callv = 0;
  if (tid == 18 * 32) {
    // Fixed grid, serialized invocations: each CTA toggles its own parity once.
    // 512..643 is disjoint from parity resets, combine order and epoch words.
    callv = (unsigned)ld_relaxed(p.ctr + C_PRIVATE + bid);
    const unsigned next = callv ^ 1u;
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.ctr + C_PRIVATE + bid), "r"(next) : "memory");
  }   // consumed by warp 18
  int rid[RPT];   // this thread's routes (local expert or -1): every load in flight at entry
#pragma unroll
  for (int j = 0; j < RPT; ++j) { const int idx = tid + j * NR; rid[j] = tid < NR && idx < NE ? __ldg(p.ids + idx) - p.local_start : -1; }
  int gid = -1;   // k5fast EG3: this CTA's gather routes r = bid + nblk * lane (every consumer warp loads the same ids)
  if (warp < CWARPS) { const int r = bid + nblk * lane; if (r < NE) gid = __ldg(p.ids + r) - p.local_start; }
#ifdef OKC_TIMING
  long long ts[16] = {0};
#endif
  TSTAMP(0);
  uint64_t* wfull = reinterpret_cast<uint64_t*>(smem);   // [NPAIR][NSW]
  uint64_t* wempty = wfull + NPAIR * NSW;
  uint64_t* bfull = wempty + NPAIR * NSW;                // [NMETA]
  uint64_t* bempty = bfull + NMETA;
  uint64_t* tdone = bempty + NMETA;                       // [NTD]
  uint64_t* wrelb = wfull + NPAIR * NSK;                  // k2b: weights released (wfull slots past NPAIR * NSK are unused)
  uint64_t* fnb = wrelb + 1;                              // k5start EWF: this CTA's gather fenced
  static_assert(NPAIR * NSK < NPAIR * NSW, "k2b: a free wfull slot for the release barrier");
  int* cnt = reinterpret_cast<int*>(smem + OFF_ROUTE);   // [32] pairs per local expert
  int* off = cnt + 32;                                    // [33] first pair of each local expert
  int* vexp = off + 33;                                   // [64] virtual expert (<= 64 tokens) -> local expert
  int* vbase = vexp + MAXV;                               // its first pair
  int* vcnt = vbase + MAXV;                               // its tokens
  int* vcost = vcnt + MAXV;                               // cost per iteration
  int* vorder = vcost + MAXV;                             // virtual experts by cost, descending
  int* misc = vorder + MAXV;                              // [0] V [1] G2 target [3] parity [14] activation producer's tile
  int* meta = misc + 64;                                  // [NMETA] activation entry offset in the byte ring
  int* mend = meta + NMETA;                               // [NMETA] byte count after the entry (ring head)
  int* tseq = mend + NMETA;                               // [NTL] this CTA's k-th tile id
  int* tval = tseq + NTL;                                 // [NTL] k that tseq[k % NTL] holds
  int* vbase8 = tval + NTL;                               // [64] first padded activation row of each virtual expert
  int8_t* vorder1 = reinterpret_cast<int8_t*>(vbase8 + 64);   // [64] G1 tile order (vorder: G2 item order)
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + OFF_MASK);   // [32][MW] token bits per local expert
  int16_t* wpre = reinterpret_cast<int16_t*>(smem + OFF_WPRE);     // [32][MW] tokens before each mask word
  int16_t* ptok = reinterpret_cast<int16_t*>(smem + OFF_PTOK);     // [pair] token
  int16_t* tokpair = reinterpret_cast<int16_t*>(smem + OFF_TP);    // [route] pair or -1
  uint8_t* ring = smem + OFF_RING;
  uint8_t* bsm = smem + OFF_B;

  uint64_t pol, pol_act;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_act));
  if (tid == 19 * 32) {   // k2b: warp 19's lane 0, while the consumers route; rolled (k5fast EG4: all 106, at entry, as the base)
    K5X_EV(1270);
#pragma unroll 1
    for (int i = 0; i < NPAIR * NSK; ++i) { mbar_init(&wfull[i], 1); mbar_init(&wempty[i], 2); }
#pragma unroll 1
    for (int i = 0; i < NMETA; ++i) { mbar_init(&bfull[i], 1); mbar_init(&bempty[i], CWARPS); }
#pragma unroll 1
    for (int i = 0; i < NTD; ++i) mbar_init(&tdone[i], CWARPS);
    mbar_init(wrelb, 1);   // k2b: the activation producer arrives once
    mbar_init(fnb, 1);   // k5start EWF
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    LITE(p, 16);   // k2b stamps: mbarrier inits issued
  }
  {   // warm L2: activations (gathered below), routing weights and the norm weight (the combine reads them)
    const char* xb = reinterpret_cast<const char*>(p.x);
    const int lines = (M * H * 2) / 128;
    for (int l = bid * NT + tid; l < lines; l += nblk * NT) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(xb + (long long)l * 128));
    const int wl = (NE * 4 + 127) / 128;
    if (bid == nblk - 1 && tid < wl) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(reinterpret_cast<const char*>(p.wts) + tid * 128));
    if (bid == nblk - 2 && tid < 64) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(reinterpret_cast<const char*>(p.nw) + tid * 128));
  }

  // ---- k5fast EG4: routing by the consumer warps (redundantly in every CTA); the tables (warp 0); the gather (after the __syncthreads) ----
  if (warp < CWARPS) {
    for (int k = tid; k < NLOCAL * MW; k += NR) mask[k] = 0;
    asm volatile("bar.sync 4, 512;" ::: "memory");   // A: mask zeroed
    if (tid == 0) LITE(p, 17);
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int idx = tid + j * NR, e = rid[j];
      if ((unsigned)e < (unsigned)NLOCAL) { const int tok = idx / TOPK; atomicOr(&mask[e * MW + tok / 32], 1u << (tok % 32)); }
    }
    asm volatile("bar.sync 6, 512;" ::: "memory");   // B: mask built
    if (tid == 0) SST(2);
    if (warp == 0) {   // the tables, lane = local expert
      const uint4* m4 = reinterpret_cast<const uint4*>(mask) + lane * 2;
      const uint4 ma = LATE ? make_uint4(mask[lane], 0, 0, 0) : m4[0];
      const uint4 mb = LATE ? make_uint4(0, 0, 0, 0) : m4[1];
      const int q0 = __popc(ma.x), q1 = q0 + __popc(ma.y), q2 = q1 + __popc(ma.z), q3 = q2 + __popc(ma.w);
      const int q4 = q3 + __popc(mb.x), q5 = q4 + __popc(mb.y), q6 = q5 + __popc(mb.z), c = q6 + __popc(mb.w);
      if constexpr (LATE) wpre[lane] = 0;
      else reinterpret_cast<uint4*>(wpre)[lane] = make_uint4((uint32_t)q0 << 16, (uint32_t)q1 | ((uint32_t)q2 << 16),
                                                        (uint32_t)q3 | ((uint32_t)q4 << 16), (uint32_t)q5 | ((uint32_t)q6 << 16));
      const int nb = LATE ? (c > 0) : (c + VTOK - 1) / VTOK, L = LATE ? (c + 7) >> 3 : (c - VTOK * (nb - 1) + 7) >> 3;   // e's virtual experts; NC of its last (c > 0)
      const int n8 = LATE ? 0 : (nb > 0 ? nb - 1 + (L == 8) : 0);                              // e's NC8 virtual experts
      const int pa = c | (((c + 7) & ~7) << 12) | (nb << 24);                      // field totals <= 2048, 2272, 64: no carries
      int sa = pa, sb = n8;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int xa = __shfl_up_sync(0xffffffffu, sa, d), xb = __shfl_up_sync(0xffffffffu, sb, d);
        if (lane >= d) { sa += xa; sb += xb; }
      }
      const int ta = __shfl_sync(0xffffffffu, sa, 31), t8 = __shfl_sync(0xffffffffu, sb, 31);
      const int ex = sa - pa, offe = ex & 4095, xb8 = (ex >> 12) & 4095, v0 = ex >> 24, pre8 = sb - n8;
      const int V = ta >> 24;   // <= MAXV: sum over experts of ceil(c / 64) <= 32 + 2048 / 64
      // ranks by NC descending, ties by virtual expert index (k2b's counting sort): NC8 ones by the scan, the last ones of
      // lower classes by one ballot per class
      int above = t8;
      unsigned mine = 0u;
#pragma unroll
      for (int cc = LATE ? 4 : 7; cc >= 1; --cc) {
        const unsigned b = __ballot_sync(0xffffffffu, nb > 0 && L == cc);
        if (cc > L) above += __popc(b);
        if (cc == L) mine = b;
      }
      const int rl = L == 8 ? pre8 + nb - 1 : above + __popc(mine & ((1u << lane) - 1u));   // rank of e's last virtual expert
      const int h1 = (V + 1) >> 1;
#pragma unroll 1
      for (int b2 = 0; b2 < nb; ++b2) {
        const int v = v0 + b2, r = b2 < nb - 1 ? pre8 + b2 : rl;
        vexp[v] = lane; vbase[v] = offe + b2 * VTOK; vcnt[v] = b2 < nb - 1 ? VTOK : c - b2 * VTOK; vbase8[v] = xb8 + b2 * VTOK;
        vorder1[r < h1 ? 2 * r : 2 * (V - 1 - r) + 1] = (int8_t)v;   // G1 tiles: hottest / coldest alternate (zm 1)
        vorder[r] = v;                                              // G2 items: by rank (zm 1)
      }
      off[lane] = offe;
      if (lane == 0) {
        misc[0] = V; misc[1] = 32 * CWARPS * V;   // G2 items x warps
        const int q = (FK ? 48 : 64) * V;   // Q
        tseq[0] = bid < q ? bid : q; tval[0] = 0;
        for (int i = 1; i < NTL; ++i) tval[i] = -1;
        misc[14] = -1; misc[15] = -1; misc[16] = 0; misc[17] = 0;
        if constexpr (LATE) misc[18] = -1;   // critpath LATE
      }
      if (lane == 0) SST(3);   // k5fast: tables written
      K5X_EVL(1265);
    }
    asm volatile("bar.sync 5, 512;" ::: "memory");   // the tables
#pragma unroll
    for (int j = 0; j < RPT; ++j) {   // k5fast: the combine's route -> pair table (the routes held since entry)
      const int idx = tid + j * NR, e = rid[j];
      if (idx < NE) {
        int pp = -1;
        if ((unsigned)e < (unsigned)NLOCAL) {
          const int tok = idx / TOPK, w = tok / 32;
          pp = off[e] + wpre[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (tok % 32)) - 1u));
        }
        tokpair[idx] = (int16_t)pp;
      }
    }
    K5X_EV(1266);
  } else if (warp == 18) {   // the call parity (its atomic was issued at entry); CTA 0 zeroes the other parity's counters
    const unsigned v = __shfl_sync(0xffffffffu, callv, 0);
    const int pr = (int)(v & 1u);
    if (lane == 0) misc[3] = pr;
    K5X_EVL(1264);
    if (bid == 0) {   // zero the other parity's counters and sums of squares: the next call uses them
      int* oc = p.ctr + (pr ^ 1) * CSET;
#pragma unroll 1
      for (int i = lane; i < CSET; i += 32) oc[i] = 0;
      float4* os = reinterpret_cast<float4*>(p.ss + (pr ^ 1) * p.max_pairs);
#pragma unroll 1
      for (int i = lane; i < MAXP / 4; i += 32) os[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lane < 2) p.ctr[OSH + (pr ^ 1) * OSTRIDE + lane] = 0;   // its combine-order ready / writer flags
    }
  }
  if constexpr (FK) {
    if (tid == 0) {
      unsigned old;
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(old) : "l"(p.ctr + 1024 + bid) : "memory");
      const unsigned next = old == 0xffffffffu ? 1u : old + 1u;
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.ctr + 1024 + bid), "r"(next) : "memory");
      misc[19] = (int)next; misc[20] = old == 0xffffffffu;
    }
  }
  __syncthreads();   // the tables, the parity, the mbarriers (and with EG4 red=pre this CTA's count) are visible to every warp
  const unsigned epoch = FK ? (unsigned)misc[19] : 0u;
  if constexpr (FK) {
    if (misc[20]) {
      // On generation wrap, clear every word before this CTA's gather publication.
      // G1 needs all gather publications before reading x. G2 waits for G1.
      auto* words = reinterpret_cast<unsigned long long*>(p.ybuf);
      for (long long q = (long long)bid * NT + tid; q < (long long)MAXP * H / 2; q += (long long)nblk * NT)
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(words + q), "l"(0ull) : "memory");
      __syncthreads();
    }
  }
  if (tid == 0) SST(4);
  if (tid == 0) LITE(p, 20);
  const int V = misc[0], par = misc[3];
  int* ctr = p.ctr + par * CSET;
  float* ss = p.ss + par * p.max_pairs;
  int* g2e = reinterpret_cast<int*>(ss);   // per virtual expert G2 counters (zeroed by the previous call's CTA 0, as ss was)
  const int Q1 = 32 * V, Q = (FK ? 48 : 64) * V;   // G1 tiles, then two half-K items per G2 tile (FK: one full-K item)

  auto decode = [&](int t) -> TileId {
    TileId d;
    if (t < Q1) { d.ph = 0; d.v = vorder1[t >> 5]; d.tt = t & 31; d.h0 = 0; d.nh = 16; }
    else if constexpr (FK) { const int u = t - Q1; d.ph = 1; d.v = vorder[u >> 4]; d.tt = u & 15; d.h0 = 0; d.nh = 16; }
    else { const int u = t - Q1; d.ph = 1; d.v = vorder[u >> 5]; d.tt = (u >> 1) & 15; d.h0 = (u & 1) * 8; d.nh = 8; }
    return d;
  };
  auto tile_of = [&](int k) -> int {   // this CTA's k-th tile (spins until the claimer wrote it)
    while (!__all_sync(0xffffffffu, *reinterpret_cast<volatile int*>(tval + (k % NTL)) == k)) {}   // k5fast UF: a vote
    __threadfence_block();
    return __shfl_sync(0xffffffffu, *reinterpret_cast<volatile int*>(tseq + (k % NTL)), 0);
  };
  auto tile_of_s = [&](int k) -> int {   // producer side: sleep between checks (leave issue slots to the consumers)
    while (*reinterpret_cast<volatile int*>(tval + (k % NTL)) != k) __nanosleep(128);
    __threadfence_block();
    return *reinterpret_cast<volatile int*>(tseq + (k % NTL));
  };

  if (warp < CWARPS) goto k5_consumers;   // k5fast PF: the producer roles fall through (emitted first)
  {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");   // warps 16-19 release 128 x 40 >= the consumers' 512 x 8
    if (warp == 16 || warp == 19) {
      if (warp == 16 && lane == 0) SST(40);
      // ---- weight producer: lane w < 8 feeds consumer warp w's ring of NSW half-stages, blocking on its empty slot ----
      int i = 0;   // half-stages issued so far (items have 16 or 8)
      for (int k = 0;; ++k) {
        const int t = tile_of_s(k);
        if (t >= Q) { if (i == 0) { mbar_wait(fnb, 0); mbar_wait(wrelb, 0); } break; }   // k2b: the release phase always gets a waiter
        const TileId d = decode(t);
        const int pr = (warp == 16 ? 0 : NPAIR / 2) + lane;   // this lane's warp pair
        if (lane < NPAIR / 2) {
          const uint8_t* src = p.wstream + (long long)vexp[d.v] * EXPERT_BYTES + (long long)((d.ph ? G1_GROUPS : 0) + d.tt * 8 + pr) * 8 * GSTAGE;
          for (int j = d.h0; j < d.h0 + d.nh; j += 2, i += 2) {   // one copy per K-chunk: both halves (contiguous in the stream)
            const int kc = i >> 1, s = kc % NSK, use = kc / NSK;
            if (use > 0) mbar_wait(&wempty[pr * NSK + s], (use - 1) & 1);
            if (i == 0) mbar_wait(fnb, 0);   // k5start EWF: slot 0 once this CTA's gather is fenced
            if (i == 2) {   // k5fix EW1: the first K-chunk slot goes out at once; the second waits for the release
              mbar_wait(wrelb, 0);
              if (warp == 16 && lane == 0) LITE(p, 29);   // k2b stamps: weight producer released
            }
            mbar_expect(&wfull[pr * NSK + s], KSTAGE);
            bulk_g2s(ring + (pr * NSK + s) * KSTAGE, src + (j >> 1) * GSTAGE, KSTAGE, &wfull[pr * NSK + s], pol);
            if (i == 0 && warp == 16 && lane == 0) LITE(p, 28);
#ifdef OKC_TIMING
            if (i < 4 && warp == 16 && lane == 0) SST(96 + i);
#endif
          }
        } else {
          i += d.nh;
        }
        __syncwarp();
        if constexpr (LATE) {   // critpath LATE: tile k issued, claim k + 1
          if (warp == 16 && lane == 0) *reinterpret_cast<volatile int*>(misc + 18) = k;
        }
      }
      return;
    }
    if (warp == 17) {
      // ---- activation producer (lane 0): 16 half entries per tile through a byte ring, exactly sized ----
      asm volatile("barrier.sync 1, 544;" ::: "memory");   // the 16 consumer warps stored this CTA's xs share (they only arrive)
      if (lane == 0) LITE(p, 21);
#if PREFILL
      const bool pf = bid < 32 * misc[0];   // the consumers prefilled B entries 0 and 1 (first tile's half-chunks 0, 1)
#else
      const bool pf = false;
#endif
      int pfsize = 0;
      if (pf && lane == 0) {
        pfsize = ((vcnt[vorder1[bid >> 5]] + 7) & ~7) * 512;
        meta[0] = 0; meta[1] = pfsize; mend[0] = pfsize; mend[1] = 2 * pfsize;
        mbar_arrive(&bfull[0]); mbar_arrive(&bfull[1]);   // complete their phase 0 (no bytes in flight)
        SST(42);
      }
      if (lane == 0) {
        SST(30);
        fence_acqrel();
        SST(31);
        atomicAdd(ctr + C_GATH, 1);   // this CTA's gather is complete (every CTA's count is polled before the first xs copy)
        mbar_arrive(fnb);   // k5start EWF(R): the first weight slot may go, after the count's RED is issued
        bool wrel = false;   // weight producers released (misc[16]) once the first B copies are queued
        int head = 0, tail = 0, kf = 0, e = 0;
        if (pf) { head = 2 * pfsize; e = 2; }   // entries 0 and 1 are the prefill
        bool gseen = false;   // k2b: every CTA's gather counted: polled just before the first copy that reads xs
        unsigned long long g1seen = 0ull;
        for (int k = 0;; ++k) {
          const int t = tile_of_s(k);
          *reinterpret_cast<volatile int*>(misc + 14) = k;
          if (t >= Q) { if (!wrel) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; mbar_arrive(wrelb); } break; }
          const TileId d = decode(t);
          const int size = ((vcnt[d.v] + 7) & ~7) * 512;   // 4 atoms x NV8 rows x 128 B (a multiple of 4 KB)
          if (!wrel && d.ph == 1) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; mbar_arrive(wrelb); }   // never hold weights behind a G2 wait
          if (d.ph == 1 && !((g1seen >> d.v) & 1ull)) {
            while (ld_acquire(ctr + d.v) < G1_DONE) __nanosleep(64);   // k5start EWA: acquire load, no MEMBAR
            asm volatile("fence.proxy.async.global;" ::: "memory");
            g1seen |= 1ull << d.v;
          }
          const uint8_t* src0 = reinterpret_cast<const uint8_t*>(p.inter) + ((long long)(d.ph ? 16 : 0) * NPPAD + vbase8[d.v]) * 512;
          // v16zxs: NC <= 4 tiles get one entry per K-chunk, its two half-chunks contiguous (two copies, one barrier), at
          // entry index e; index e + 1 is its null entry (no data; both of its phases are completed here), so entry
          // indices stay half indices and the consumers need one counter. An entry of at most BREG / 2 bytes always fits
          // once the ring drains (2 x 4 x 4096 and 8 x 4096 <= BREG / 2): the allocator cannot deadlock.
          const bool pb = size <= 4 * 4096;
          const int esz = pb ? 2 * size : size, jst = pb ? 2 : 1;
          for (int j = d.h0 + (pf && k == 0 ? 2 : 0); j < d.h0 + d.nh; j += jst, e += jst) {
            int o = head % BREG;
            const int pad = o + esz > BREG ? BREG - o : 0;
            while (e + jst - 1 - kf >= NMETA || head + pad + esz - tail > BREG) {   // free the oldest entry
              mbar_wait(&bempty[kf % NMETA], (kf / NMETA) & 1);
              tail = mend[kf % NMETA];
              ++kf;
            }
            if (pad) { head += pad; o = 0; }
            head += esz;
            meta[e % NMETA] = o;
            mend[e % NMETA] = head;
            if (pb) {   // the null entry e + 1: its bfull phase completed and waited here, its bempty phase completed here
              const int e1 = (e + 1) % NMETA;
              meta[e1] = o + size;
              mend[e1] = head;
              mbar_arrive(&bfull[e1]);
              mbar_wait(&bfull[e1], ((e + 1) / NMETA) & 1);
              mbar_arrive_n(&bempty[e1], CWARPS);
            }
            mbar_expect(&bfull[e % NMETA], esz);
            if (d.ph == 0 && !gseen) {   // k2b P6 first-copy count poll: every CTA's gather counted (CTAs whose tiles are all G2 items never read xs)
              while (ld_acquire(ctr + C_GATH) < nblk) __nanosleep(32);   // k5start EWA: acquire load, no MEMBAR
              asm volatile("fence.proxy.async.global;" ::: "memory");
              gseen = true;
              LITE(p, 22);
            }
            bulk_g2s(bsm + o, src0 + (long long)j * NPPAD * 512, size, &bfull[e % NMETA], pol_act);
            if (pb) bulk_g2s(bsm + o + size, src0 + (long long)(j + 1) * NPPAD * 512, size, &bfull[e % NMETA], pol_act);
            if (e == 0) { SST(42); LITE(p, 30); }
            if (!wrel && (e >= 1 || pb)) { *reinterpret_cast<volatile int*>(misc + 16) = 1; wrel = true; mbar_arrive(wrelb); LITE(p, 23); }   // two B copies queued
          }
        }
      }
      return;
    }
    if (warp == 18) {
      // ---- claimer + publisher (lane 0), one polling loop: claim tile k once the consumers started tile k - 1;
      //      publish a finished tile (G1: its virtual expert's G1 count, G2: its G2 item count) once all consumers
      //      arrived on its tile-done barrier, but only after the claim that the next tile's start makes due ----
      if (M <= 64 && 32 * V >= nblk) {   // k5fix G2O18: G2 order = NC descending, ties in G1 (vorder1) order
        const int va = lane < V ? (int)vorder1[lane] : -1, vb = lane + 32 < V ? (int)vorder1[lane + 32] : -1;
        const int ca = va >= 0 ? (vcnt[va] + 7) >> 3 : 0, cb = vb >= 0 ? (vcnt[vb] + 7) >> 3 : 0;
        const unsigned lt2 = (1u << lane) - 1u;
        int above2 = 0;
#pragma unroll 1
        for (int cc = LATE ? 4 : (VTOK + 7) / 8; cc >= 1; --cc) {
          const unsigned b0 = __ballot_sync(0xffffffffu, ca == cc), b1 = __ballot_sync(0xffffffffu, cb == cc);
          if (ca == cc) vorder[above2 + __popc(b0 & lt2)] = va;
          if (cb == cc) vorder[above2 + __popc(b0) + __popc(b1 & lt2)] = vb;
          above2 += __popc(b0) + __popc(b1);
        }
        __syncwarp();   // every lane's vorder writes precede lane 0's claims (program order + the claim's fence)
      }
      int kc = 1, kp = 0;
      bool claim_done = !(tseq[0] < Q), pub_done = false;
#ifdef OKC_TIMING
      long long* tlq = TLP(p);
#endif
      if (lane == 0) {
        while (!(claim_done && pub_done)) {
          bool progress = false;
          if (!claim_done && *reinterpret_cast<volatile int*>(misc + (LATE ? 18 : 15)) >= kc - 1) {   // critpath LATE
            const int t = nblk + atomicAdd(ctr + C_Q, 1);
            tseq[kc % NTL] = t < Q ? t : Q;
            __threadfence_block();
            *reinterpret_cast<volatile int*>(tval + (kc % NTL)) = kc;
            claim_done = t >= Q;
#ifdef OKC_TIMING
            if (claim_done) TLV(p, 1, gtime_dep(t));
#endif
            ++kc;
            progress = true;
          }
          if (!pub_done && *reinterpret_cast<volatile int*>(tval + (kp % NTL)) == kp) {
            __threadfence_block();
            const int t = *reinterpret_cast<volatile int*>(tseq + (kp % NTL));
            if (t >= Q) {
              pub_done = true;
            } else if (mbar_test(&tdone[kp % NTD], (kp / NTD) & 1)) {
#ifdef OKC_TIMING
              if (tlq) tlq[21] = gtime();   // last observation of a finished tile (any phase)
#endif
              {
                const TileId d = decode(t);
                if (d.ph == 0) { fence_acqrel(); atomicAdd(ctr + d.v, CWARPS); }
                else if constexpr (!FK) {
#ifdef OKC_TIMING
                  TLS(p, 5);
                  fence_acqrel();
                  TLS(p, 6);
                  { const int r = atomicAdd(g2e + d.v * G2E_STRIDE + d.tt, 1); TLV(p, 7, gtime_dep(r)); }   // k5start CT
#else
                  fence_acqrel();
                  red_add(g2e + d.v * G2E_STRIDE + d.tt, 1);   // k5start CT: this item's G2 tile of its virtual expert
#ifdef OKC_TAILLITE
                  LITE(p, 10);   // this CTA's last G2 publish (fence done, red issued)
#endif
#endif
                }
                ++kp;
                progress = true;
              }
            }
          }
          if (!progress) __nanosleep(128);
        }
      }
      return;
    }
    return;
  }
k5_consumers:
  // ======================= consumers: warps 0-15 (k5fast EG4) =======================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  {   // k5fast EG4 gat=post: the gather here (after the __syncthreads), loads issued once the row is known
    const unsigned glm = __ballot_sync(0xffffffffu, (unsigned)gid < (unsigned)NLOCAL);
    const unsigned gb = __fns(glm, 0, (warp & 7) + 1);   // lane of this warp's route (> 31: none)
    const int hc0 = (warp >> 3) * 8;
    {   // the route's xs row: pair (e, rank) is row rank & 63 of virtual expert (e, rank >> 6), xs row xb8[e] + rank, where
        // xb8[e] = sum of round8(count) over lower experts (= the vbase8 of e's first virtual expert)
      const uint4* m4 = reinterpret_cast<const uint4*>(mask) + lane * 2;
      const uint4 ma = LATE ? make_uint4(mask[lane], 0, 0, 0) : m4[0];
      const uint4 mb = LATE ? make_uint4(0, 0, 0, 0) : m4[1];
      const int c = __popc(ma.x) + __popc(ma.y) + __popc(ma.z) + __popc(ma.w) + __popc(mb.x) + __popc(mb.y) + __popc(mb.z) + __popc(mb.w);
      const int c8 = (c + 7) & ~7;
      int xi = c8;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) { const int v = __shfl_up_sync(0xffffffffu, xi, d); if (lane >= d) xi += v; }
      const int xb8 = xi - c8;
      uint8_t* xsb = reinterpret_cast<uint8_t*>(p.inter);
      auto row = [&](const int l, int& n) -> uint8_t* {   // route l's store base (this lane's 16 B of half-chunk 0 of the warp)
        const int e = __shfl_sync(0xffffffffu, gid, l), tok = (bid + nblk * l) / TOPK, tw = tok >> 5;
        const unsigned mw = lane < MW ? mask[e * MW + lane] : 0u;
        const int rank = __reduce_add_sync(0xffffffffu, __popc(lane < tw ? mw : lane == tw ? mw & ((1u << (tok & 31)) - 1u) : 0u));
        const int ce = __shfl_sync(0xffffffffu, c, e), xe = __shfl_sync(0xffffffffu, xb8, e);
        const int b2 = rank >> 6, nv8 = b2 < ((ce - 1) >> 6) ? 64 : ((ce - 64 * b2 + 7) & ~7);
        n = rank & 63;
        return xsb + (uint32_t)((xe + 64 * b2) * 512 + ((lane >> 3) * nv8 + n) * 128)
               + (uint32_t)((((lane & 1) ^ ((n >> 2) & 1)) << 6) + ((lane & 7) >> 1) * 4);
      };
      auto put = [&](uint8_t* b, const int n, const uint4 v) {   // K-permuted within each 64-wide group (the gather's store map)
        const bool s1 = n & 1, s2 = n & 2;
        const uint32_t t0 = s1 ? v.y : v.x, t1 = s1 ? v.x : v.y, t2 = s1 ? v.w : v.z, t3 = s1 ? v.z : v.w;
        uint32_t* dst = reinterpret_cast<uint32_t*>(b);
        dst[0] = s2 ? t2 : t0; dst[4] = s2 ? t3 : t1; dst[8] = s2 ? t0 : t2; dst[12] = s2 ? t1 : t3;
      };
      constexpr long long HS = (long long)NPPAD * 512;   // half-chunk region stride
      if (gb < 32) {   // k5fast EG4 gat=post: the loads after the __syncthreads
        int n;
        uint8_t* b = row((int)gb, n) + hc0 * HS;
        const uint4* xr = reinterpret_cast<const uint4*>(p.x + (long long)((bid + nblk * (int)gb) / TOPK) * H + hc0 * 256) + lane;
        uint4 gv[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) gv[h] = __ldg(xr + h * 32);
#pragma unroll
        for (int h = 0; h < 8; ++h) put(b + h * HS, n, gv[h]);
      }
      // more than 8 local routes in this CTA's share (adversarial routings): the rest one load at a time
      unsigned m = glm;
#pragma unroll 1
      for (int i = 0; i < 8 && m; ++i) m &= m - 1;
#pragma unroll 1
      for (int i = 0; m; ++i, m &= m - 1) {
        if ((i & 7) != (warp & 7)) continue;
        const int l = __ffs(m) - 1;
        int n;
        uint8_t* b = row(l, n) + hc0 * HS;
        const uint4* xr = reinterpret_cast<const uint4*>(p.x + (long long)((bid + nblk * l) / TOPK) * H + hc0 * 256) + lane;
#pragma unroll 1
        for (int h = 0; h < 8; ++h) put(b + h * HS, n, __ldg(xr + h * 32));
      }
    }
    if (lane == 0) SST(12 + warp);
    asm volatile("barrier.arrive 1, 544;" ::: "memory");   // only the activation producer waits for the gather
  }
  TSTAMP(1);
  const uint32_t bsm_u = smem_u32(bsm);
  const uint32_t xo = (uint32_t)(((((lane >> 4) * 2 + ((lane >> 3) & 1))) ^ (lane & 7)) << 4);   // ldmatrix.x4 matrix -> swizzled 16-B chunk
  const uint8_t* wring = ring + (warp >> 1) * NSK * KSTAGE + (warp & 1) * SK_MT;   // this warp's m-tile block in its pair's K-chunk slots
#ifdef OKC_TIMING
  long long ncst[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool first = true;
#endif
  int nparts = 0;

  int ebase = 0;   // activation entries / weight half-stages consumed so far
  auto run_tile = [&](auto nct, int k, const TileId& d) {
    constexpr int NC = decltype(nct)::value;
    const int ph = d.ph, ei = d.v, tt = d.tt;
    const int e = __shfl_sync(0xffffffffu, vexp[ei], 0), ne = __shfl_sync(0xffffffffu, vcnt[ei], 0), base = __shfl_sync(0xffffffffu, vbase[ei], 0);   // k5fast UF
    float gsr;   // k2a G: raw global scale, loaded here (volatile: not sunk), x 256 in the epilogue after the K loop
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr) : "l"((ph ? p.gs2 : p.gs13) + e));
    float acc[MT][NC][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int c = 0; c < NC; ++c) acc[mt][c][0] = acc[mt][c][1] = acc[mt][c][2] = acc[mt][c][3] = 0.f;
    float accb[3][MT][NC][4];   // k5lat ACC4 (NC1 only)
#pragma unroll
    for (int x = 0; x < 3; ++x)
#pragma unroll
      for (int c = 0; c < NC; ++c) accb[x][0][c][0] = accb[x][0][c][1] = accb[x][0][c][2] = accb[x][0][c][3] = 0.f;
    uint32_t rowoff[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) rowoff[c] = (uint32_t)((c * 8 + (lane & 7)) * 128);   // padded rows past ne are never stored
    constexpr bool PB = NC <= 4;   // v16zxs: one activation entry per K-chunk (see the activation producer)
    for (int j = 0; j < d.nh; j += 2) {
      const int ea = ebase + j, kc = ea >> 1, sw = kc % NSK;   // v16zxs: the pair's weight slot holds the whole K-chunk
      uint32_t boff = 0;
      uint32_t skw = 0, skw2 = 0, skq = 0, skk = 0;   // SCOMP-K scale words of this K-chunk: loaded once, after the weight wait
#pragma unroll (NC <= K2A_WGU ? 2 : 1)   // k2a W: NC <= K2A_WGU (and NC1-2) unrolled halves
      for (int hh = 0; hh < 2; ++hh) {
        const int en = PB ? ea : ea + hh, sb = en % NMETA;   // activation entry (a K-chunk entry sits at the even index)
        if (!PB || hh == 0) {
          {
            TCYC_BEGIN
            mbar_wait(&bfull[sb], (en / NMETA) & 1);
            TCYC_END(10);
          }
#ifdef OKC_TIMING
          if (first && tid == 0) SST(43);
#endif
          boff = (uint32_t)__shfl_sync(0xffffffffu, meta[sb], 0);   // k5fast UF: the descriptor base, provably uniform
        } else {
          boff += (uint32_t)(NC * 4096);   // the K-chunk entry's second half-chunk
        }
        if (hh == 0) {
          TCYC_BEGIN
          mbar_wait(&wfull[(warp >> 1) * NSK + sw], (kc / NSK) & 1);
          TCYC_END(12);
          const uint8_t* sk0 = wring + sw * KSTAGE;
          const uint2 pw = reinterpret_cast<const uint2*>(sk0 + SK_P)[lane];
          skw = pw.x; skw2 = pw.y; skk = skk2(pw.y);
          skq = reinterpret_cast<const uint32_t*>(sk0 + SK_Q)[lane];
        }
#ifdef OKC_TIMING
        const bool first0 = first;
        if (first && tid == 0) SST(44);
        if (first && lane == 0) SST(64 + warp);   // this warp's first weight half-stage landed
        if (first) { TSTAMP(2); first = false; }
        const long long cmp0 = clock64();
#endif
        if constexpr (NC >= WG_MIN && NC <= K2A_WGU) {   // k2a W: unrolled halves, the half's scale words used in place (window WG: from WG_MIN)
          if (hh == 0) chunk_half_wg<NC, 0, !PB>(wring + sw * KSTAGE, skw, skw2, skk, bsm_u + boff, acc, lane);   // PB: drains in half 1
          else chunk_half_wg<NC, 1, true>(wring + sw * KSTAGE + 2048, skq, skw2, skk, bsm_u + boff, acc, lane);
        } else if constexpr (NC >= 3) {
          chunk_half_wg<NC, 0>(wring + sw * KSTAGE + hh * 2048, skw, skw2, skk, bsm_u + boff, acc, lane);   // same code for either half
          skw = skq; skw2 >>= 5;   // half 1: k-groups 4-6 from W1, k-group 7 into slot 0
        } else {
          uint32_t bb[NC];
#pragma unroll
          for (int c = 0; c < NC; ++c) bb[c] = bsm_u + boff + rowoff[c];
          if (hh == 0) chunk_half<NC, 0>(wring + sw * KSTAGE, skw, skw2, skk, bb, xo, acc, lane, accb);
          else chunk_half<NC, 1>(wring + sw * KSTAGE, skq, skw2, skk, bb, xo, acc, lane, accb);
        }
#ifdef OKC_TIMING
        if (lane == 0) {
          const int nci = NC <= 1 ? 0 : NC <= 2 ? 1 : NC <= 4 ? 2 : 3;
          ncst[2 * nci] += clock64() - cmp0; ncst[2 * nci + 1] += hh;
        }
        if (first0 && tid == 0) SST(45);
        if (first0 && lane == 0) SST(80 + warp);   // this warp's first half computed
#endif
        if (hh == 1 || !PB) {   // v16zxs: the weight slot once per K-chunk, the activation entry once per entry
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // this lane's LDS / LDSM reads of both before their TMA refill
          __syncwarp();
          if (lane == 0) { if (hh == 1) mbar_arrive(&wempty[(warp >> 1) * NSK + sw]); mbar_arrive(&bempty[sb]); }
        }
      }
    }
    if constexpr (NC == 1) {   // k5lat ACC2: the two chains
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[0][0][i] = (acc[0][0][i] + accb[1][0][0][i]) + (accb[0][0][0][i] + accb[2][0][0][i]);   // k5lat ACC4
    }
    // ---- epilogue: G1 -> SwiGLU into inter (half-chunk-major), G2 -> y rows and sums of squares ----
    const int mtile = tt * 16 + warp;   // this warp's 16 rows
    const float gsv = gsr * 256.f;   // k2a G: exact (x 2^8)
    static_assert(MT == 1, "k2a E: one m-tile per warp");
    // k2a E: chunk c's token n = c * 8 + 2 t4 + kk has n & 7 = 2 t4 + kk, so its swizzled address is one base per kk plus
    // c * 1024 (G1) / c * 8 rows (G2): stores at immediate offsets. NC = ceil(ne / 8): only the last chunk tests n < ne.
    if (ph == 0) {
      const int col = mtile * 8 + g;   // rows g = gate col, g + 8 = up col
      const int cw = (col & 63) >> 1, pw = ((cw >> 1) & 3) * 8 + (cw >> 3) + (cw & 1) * 4;   // K-permuted word in its atom
      uint8_t* blk = reinterpret_cast<uint8_t*>(p.inter) + ((long long)(16 + (col >> 8)) * NPPAD + vbase8[ei]) * 512
                     + ((col & 255) >> 6) * NC * 1024 + (pw & 3) * 4 + (col & 1) * 2;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int r = 2 * t4 + kk;   // swz(c * 8 + r, pw) = c * 1024 + r * 128 + (((pw >> 2) ^ r) << 4) + (pw & 3) * 4
        __nv_bfloat16* q = reinterpret_cast<__nv_bfloat16*>(blk + r * 128 + (((pw >> 2) ^ r) << 4));
#pragma unroll
        for (int c = 0; c < NC; ++c)
          if (c < NC - 1 || c * 8 + r < ne) {
            const float gate = fb_round(acc[0][c][kk] * gsv), up = fb_round(acc[0][c][2 + kk] * gsv);
            q[c * 512] = __float2bfloat16(__fdividef(gate, 1.f + ex2_ftz(gate * -1.4426950408889634f)) * up);   // = __expf(-gate)
          }
      }
    } else {   // half-K partial of y (fp32) into its half of the pair's y row ([pair][2][H]); the combine adds them
      if constexpr (FK) {
        auto* yr = reinterpret_cast<unsigned long long*>(p.ybuf) + (long long)(base + 2 * t4) * (H / 2) + mtile * 8 + g;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const float a = acc[0][c][kk] * gsv, b = acc[0][c][2 + kk] * gsv;
            if (c < NC - 1 || c * 8 + 2 * t4 + kk < ne)
              epoch_store(yr + (c * 8 + kk) * (H / 2), a, b, epoch);
          }
      } else {
      float* yr = p.ybuf + (long long)(d.h0 >> 3) * H + (long long)(base + 2 * t4) * 2 * H + mtile * 16 + g;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int c = 0; c < NC; ++c)
          if (c < NC - 1 || c * 8 + 2 * t4 + kk < ne) {
            yr[(c * 8 + kk) * 2 * H] = acc[0][c][kk] * gsv;
            yr[(c * 8 + kk) * 2 * H + 8] = acc[0][c][2 + kk] * gsv;
          }
      }
    }
    ebase += d.nh;
  };

  for (int k = 0;; ++k) {
    const int t = tile_of(k);
    if (t >= Q) break;
    TileId d = decode(t);
    d.ph = __shfl_sync(0xffffffffu, d.ph, 0); d.v = __shfl_sync(0xffffffffu, d.v, 0); d.tt = __shfl_sync(0xffffffffu, d.tt, 0);   // k5fast UF
    d.h0 = __shfl_sync(0xffffffffu, d.h0, 0); d.nh = __shfl_sync(0xffffffffu, d.nh, 0);
    if (warp == 0) *reinterpret_cast<volatile int*>(misc + 15) = k;   // the claimer may take tile k + 1 (k5fast UF: no lane predicate)
    if (k == 0 && warp == 0 && lane == 0) LITE(p, 24);
#ifdef OKC_TAILLITE
    if (warp == 0 && lane == 0 && LITEP(p)) { LITEP(p)[1] = gtime(); LITEP(p)[2] = t; LITEP(p)[3] = vcnt[d.v] | (d.ph << 16); }
#endif
#ifdef OKC_TIMING
    if (warp == 0 && lane == 0) { TLS(p, 2); TLV(p, 3, t); TLV(p, 4, vcnt[d.v] | (d.ph << 16)); }
#endif
#ifdef OKC_TIMING
    long long* tl = p.tstamp ? p.tstamp + gridDim.x * 56 + 512 + bid * 64 : nullptr;   // per-CTA tile log (16 tiles x 4)
    if (tl && warp == 0 && lane == 0 && k < 16) { tl[k * 4] = t; tl[k * 4 + 1] = gtime(); tl[k * 4 + 3] = vcnt[d.v] | (d.ph << 16); }
#endif
    const int ne = __shfl_sync(0xffffffffu, vcnt[d.v], 0);   // k5fast UF
    // exact token chunks NC = (ne + 7) / 8. The compiler lays this switch's cases out in the order 3, 1, 2, 5, 4, 7, default, 6;
    // each NC gets the slot that puts the NCs taking the most time first (NC1 3, NC2 1, NC3 2, NC8 5, NC4 4, NC5 7, NC6 default,
    // NC7 6), so more of the hot code sits in the first 64 KB of the kernel (research/moe_w4a16/agent_layout.md)
    switch ((int)((0x26874513u >> (4 * ((ne + 7) / 8 - 1))) & 15u)) {   // k2a R: NC8 laid out before NC3
      case 3: run_tile(IC<1>{}, k, d); break;
      case 1: run_tile(IC<2>{}, k, d); break;
      case 2: run_tile(IC<8>{}, k, d); break;
      case 5: run_tile(IC<3>{}, k, d); break;
      case 4: run_tile(IC<4>{}, k, d); break;
      case 7: run_tile(IC<5>{}, k, d); break;
      case 6: run_tile(IC<7>{}, k, d); break;
      default: run_tile(IC<6>{}, k, d); break;
    }
    ++nparts;
    __syncwarp();
    if (lane == 0) mbar_arrive(&tdone[k % NTD]);   // stores above are ordered before the arrive (release, CTA scope)
    if (k == 0 && warp == 0 && lane == 0) LITE(p, 25);
#ifdef OKC_TIMING
    if (lane == 0 && TLP(p)) atomicMax(reinterpret_cast<unsigned long long*>(TLP(p) + 20), (unsigned long long)gtime());   // last warp's arrival
    if (warp == 0 && lane == 0) TLS(p, 19);
    if (tl && warp == 0 && lane == 0 && k < 16) tl[k * 4 + 2] = gtime();
    if (d.ph == 0) TSTAMP(7);
#endif
  }
  TSTAMP(3);
  if (tid == 0) SST(46);
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 4);   // warp 0's work loop ended
  if (lane == 0 && LITEP(p)) atomicMax(reinterpret_cast<unsigned long long*>(LITEP(p) + 5), (unsigned long long)gtime());   // last warp's
#endif
#ifdef OKC_TIMING
  if (tid == 0) TLS(p, 0);
#endif

  // ---- RMSNorm, routing weights and sum over local experts: ready slots, overlapped with the other CTAs' last items ----
  TSTAMP(5);
  combine_slots<FK>(p.nw, p.wts, p.ybuf, p.out, tokpair, vorder, vbase, vcost, V, ctr, g2e, smem, M, p.ctr + OSH + par * OSTRIDE, tid, epoch
#ifdef OKC_TIMING
                , TLP(p)
#elif defined(OKC_TAILLITE)
                , LITEP(p)
#endif
                );
#ifdef OKC_TAILLITE
  if (tid == 0) LITE(p, 9);   // exit
#endif
  TSTAMP(6);
  if (tid == 0) SST(47);
#ifdef OKC_TIMING
  if (lane == 0 && p.tstamp) {
    if (warp == 0) {
      for (int k = 0; k < 11; ++k) p.tstamp[bid * 16 + k] = ts[k];
      p.tstamp[bid * 16 + 12] = ts[12]; p.tstamp[bid * 16 + 13] = 0; p.tstamp[bid * 16 + 14] = 16 * nparts; p.tstamp[bid * 16 + 15] = nparts;
      for (int k = 0; k < 8; ++k) p.tstamp[gridDim.x * 48 + 512 + bid * 8 + k] = ncst[k];
    }
    if (warp < 8) for (int k = 0; k < 4; ++k) p.tstamp[gridDim.x * 16 + (bid * 8 + warp) * 4 + k] = ts[10 + k];
  }
#endif
}
}  // namespace

#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
long long* g_tstamp = nullptr;
void set_tstamp(torch::Tensor t) { g_tstamp = reinterpret_cast<long long*>(t.data_ptr<int64_t>()); }
#endif

void run(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts,
         torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out,
         int64_t M, int64_t local_start, int64_t grid) {
  Params p;
  p.wstream = wstream.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()); p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.ctr = ctr.data_ptr<int>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  p.M = (int)M; p.local_start = (int)local_start; p.max_pairs = (int)(ss.numel() / 2); p.tstamp = nullptr;
#if defined(OKC_TIMING) || defined(OKC_TAILLITE)
  p.tstamp = g_tstamp;
#endif
  TORCH_CHECK(M <= MAXM && ctr.numel() >= C_START + 1 && ctr.numel() >= OSH + 2 * OSTRIDE && inter.numel() >= 2LL * 16 * NPPAD * 256 && ss.numel() >= 2LL * MAXV * G2E_STRIDE
              && ss.numel() / 2 >= MAXP && (ss.numel() / 2) % 4 == 0 && (reinterpret_cast<uintptr_t>(ss.data_ptr()) & 15) == 0,
              "fused vt1c: M / ctr / inter / ss out of range");
  TORCH_CHECK(grid > 0 && C_PRIVATE + grid <= 1024, "private CTA parity range");
  TORCH_CHECK(wstream.numel() == (long long)NLOCAL * EXPERT_BYTES, "fused vtgs_sk: the weight stream is not the SCOMP-K stream of this kernel");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fused_moe<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(fused_moe<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(fused_moe<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr = true;
  }
  if (M >= FK_MIN) fused_moe<true, false><<<(int)grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);   // k2b F256 (a shape branch)
  else if (M <= 32) fused_moe<false, true><<<(int)grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);   // critpath LATE
  else fused_moe<false, false><<<(int)grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

}  // namespace k5
#undef K5X_CNT
#undef K5X_EV
#undef K5X_EVL
#undef K5X_GLAND
#undef LITE
#undef LITEP
#undef PREFILL
#undef SC_BREG
#undef SHARE_MODE
#undef SKD
#undef SK_PAD
#undef SPK
#undef SST
#undef STAGGER
#undef STARTUP_MODE
#undef TCYC_BEGIN
#undef TCYC_END
#undef TLP
#undef TLS
#undef TLV
#undef TSTAMP
#undef WG_KG

void run0(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid) { k0::run(wstream, gs13, gs2, x, ids, wts, nw, inter, ybuf, ss, ctr, out, M, local_start, grid); }
void run2(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid) { k2::run(wstream, gs13, gs2, x, ids, wts, nw, inter, ybuf, ss, ctr, out, M, local_start, grid); }
void run4(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid) { k4::run(wstream, gs13, gs2, x, ids, wts, nw, inter, ybuf, ss, ctr, out, M, local_start, grid); }
void run5(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid) { k5::run(wstream, gs13, gs2, x, ids, wts, nw, inter, ybuf, ss, ctr, out, M, local_start, grid); }
"""

CPP_SRC = "void run0(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid); void run2(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid); void run4(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid); void run5(torch::Tensor wstream, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor ctr, torch::Tensor out, int64_t M, int64_t local_start, int64_t grid);"


def _build(name, src):
    return load_inline(
        name,
        CPP_SRC,
        cuda_sources=src,
        functions=[*KERNEL_RUN, *KERNEL_RUN_COMP],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    )


def _scratch(pairs, inter_shape, ybuf_shape, device):
    return {
        "inter": torch.zeros(
            inter_shape, dtype=torch.bfloat16, device=device
        ),  # zeros: tagged layouts must not start valid
        "ybuf": torch.zeros(ybuf_shape, dtype=torch.float32, device=device),
        "ss": torch.zeros((2, pairs), dtype=torch.float32, device=device),
        "ctr": torch.zeros((2048,), dtype=torch.int32, device=device),
    }


# ============================== repack (prepare only) ==============================


def _unpack_codes(packed):
    """uint8 [rows, K/2] (low nibble first) -> uint8 [rows, K] codes 0-15."""
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _repack(codes, sf):
    """Lossless reorder of NVFP4 rows into the fused kernel's stream:
    [group of 2 tiles][warp][k-group][tile][codes (lane, 4 words) | scales (g, 2 words)]."""
    ks_w = KSTEPS // WARPS
    rows = codes.shape[0]
    tiles = rows // 16
    c = codes.view(tiles, 16, KSTEPS, 16).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=codes.device)
    g, t = lane // 4, lane % 4
    rr, cc = [g, g + 8, g, g + 8], [2 * t, 2 * t, 2 * t + 8, 2 * t + 8]
    word = torch.zeros(tiles, KSTEPS, 32, dtype=torch.int64, device=codes.device)
    for j in range(4):
        for h in range(2):
            code = c[:, :, rr[j], cc[j] + h].long()
            for bit, pos in enumerate(LAYOUT[j][h]):
                word |= ((code >> bit) & 1) << pos
    word = word.view(tiles, WARPS, ks_w // 4, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    codes_b = word.view(torch.uint8).view(tiles, WARPS, ks_w // 4, 512)
    sc = (
        sf.contiguous().view(torch.uint8).view(tiles, 2, 8, WARPS, ks_w // 4, 2, 2)
    )  # tile, h, g, warp, kg, p, q
    sc = (
        sc.permute(0, 3, 4, 2, 5, 1, 6).contiguous().view(tiles, WARPS, ks_w // 4, 64)
    )  # tile, warp, kg, (g, p, h, q)
    per = torch.cat([codes_b, sc], dim=3)  # [tile][warp][kg][576]
    groups = tiles // MT
    # m-tile-major: [group][K-chunk][m-tile][k-group][576] (each 16-row m-tile's K-chunk contiguous: one warp's stage)
    return (
        per.view(groups, MT, WARPS, ks_w // 4, 576)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(-1)
    )


def _spack(stream):
    """Lossless SPACK reorder of every 2304-B (m-tile, half K-chunk) block: [k-group 4][512 codes | 64 scales] ->
    [256 B scales, lane-major 8 bytes: (kg0 g, kg1 g, kg0 g+8, kg1 g+8, kg2 g, kg3 g, kg2 g+8, kg3 g+8) of NVFP4 group t4]
    [k-group 4][512 codes]."""
    dev = stream.device
    i = torch.arange(256, device=dev)
    lane, b = i // 8, i % 8
    g, t4 = lane // 4, lane % 4
    kg, hi = 2 * (b // 4) + (b % 2), (b // 2) % 2
    src_s = kg * 576 + 512 + g * 8 + (t4 // 2) * 4 + hi * 2 + (t4 % 2)
    j = torch.arange(2048, device=dev)
    src_c = (j // 512) * 576 + j % 512
    perm = torch.cat([src_s, src_c])
    return stream.view(-1, 2304)[:, perm].contiguous().view(-1)


def _kperm(k, device):
    """K order of KPERM kernels: position p = 64 kg + 16 j + o holds original column 64 kg + 16 t4(o) + 4 j + idx(o)."""
    p = torch.arange(k, device=device)
    kg, r = p // 64, p % 64
    j, o = r // 16, r % 16
    t4, idx = (o & 7) >> 1, (o & 1) + 2 * (o >> 3)
    return 64 * kg + 16 * t4 + 4 * j + idx


SC_STAGE = 4432  # data bytes per compressed warp stage (CUDA_SRC: SC_DATA)
SC_PAD = (
    48  # zero bytes after each stage: stream pitch 4480 = 35 x 128 B (CUDA_SRC: SC_PAD)
)
SC_SLOT = {
    (kg, hi): 4 * (kg // 2) + 2 * hi + (kg % 2) for kg in range(4) for hi in range(2)
}  # SPACK byte of (k-group, row g / g+8)


def _scomp(stream, pad=SC_PAD):
    """Lossless SCOMP compression of an m-tile-major SPACK stream: per warp stage (two 2304-B half blocks of
    [256 B SPACK scales | 2048 B codes]) -> [K2_0, K2_1, 8 B zero | per half: A (32 x u32), B (32 x u8), codes]
    (CUDA_SRC: STAGE), then `pad` zero bytes. Returns None when a half block does not fit: a scale with its sign bit
    set or a code span above 31. Codes are copied unchanged."""
    st = stream.view(-1, 2, 2304)
    n = st.shape[0]
    out = torch.zeros((n, SC_STAGE + pad), dtype=torch.uint8, device=stream.device)
    step = 1 << 15
    for s0 in range(0, n, step):
        blk = st[s0 : s0 + step]
        sc = (
            blk[:, :, :256].view(-1, 2, 32, 8).long()
        )  # [stage][half][lane][SPACK byte]
        if bool((sc > 0x7F).any()):
            return None
        base = sc.amin(dim=(2, 3))  # [stage][half]
        f = sc - base[:, :, None, None]
        if bool((f > 31).any()):
            return None

        def fo(kg, hi, f=f):
            return f[..., SC_SLOT[(kg, hi)]]  # [stage][half][lane]

        a = (
            fo(0, 0)
            | fo(0, 1) << 16
            | fo(1, 0) << 5
            | fo(1, 1) << 21
            | fo(2, 0) << 10
            | fo(2, 1) << 26
            | (fo(3, 0) >> 4) << 15
            | (fo(3, 1) >> 4) << 31
        )
        a = torch.where(a >= 2**31, a - 2**32, a).to(torch.int32)
        b = ((fo(3, 0) & 15) | (fo(3, 1) & 15) << 4).to(torch.uint8)
        k2 = (((base << 4) + 0x7700) * 0x10001).to(
            torch.int32
        )  # <= 0x7EF07EF0: no wrap
        o = out[s0 : s0 + step]
        o[:, 0:8] = k2.contiguous().view(torch.uint8).view(-1, 8)
        for h in range(2):
            q = 16 + h * 2208
            o[:, q : q + 128] = a[:, h].contiguous().view(torch.uint8).view(-1, 128)
            o[:, q + 128 : q + 160] = b[:, h]
            o[:, q + 160 : q + 2208] = blk[:, h, 256:]
    return out.view(-1)


def _sdecomp(comp, pad=SC_PAD):
    """Inverse of _scomp (written independently of it, for prepare's round-trip proof): the SPACK stream back."""
    c = comp.view(-1, SC_STAGE + pad)
    n = c.shape[0]
    out = torch.empty((n, 2, 2304), dtype=torch.uint8, device=comp.device)
    k2 = c[:, 0:8].contiguous().view(torch.int32).view(-1, 2).long() & 0xFFFFFFFF
    lo, hi = k2 & 0xFFFF, k2 >> 16
    base = (lo - 0x7700) >> 4  # [stage][half]
    for h in range(2):
        q = 16 + h * 2208
        a = (
            c[:, q : q + 128].contiguous().view(torch.int32).long() & 0xFFFFFFFF
        )  # [stage][lane]
        b = c[:, q + 128 : q + 160].long()
        f = {
            (0, 0): a & 31,
            (0, 1): (a >> 16) & 31,
            (1, 0): (a >> 5) & 31,
            (1, 1): (a >> 21) & 31,
            (2, 0): (a >> 10) & 31,
            (2, 1): (a >> 26) & 31,
            (3, 0): (b & 15) | ((a >> 15) & 1) << 4,
            (3, 1): (b >> 4) | ((a >> 31) & 1) << 4,
        }
        sc = torch.empty((n, 32, 8), dtype=torch.long, device=comp.device)
        for key, v in f.items():
            sc[:, :, SC_SLOT[key]] = v + base[:, h : h + 1]
        out[:, h, :256] = sc.view(n, 256).to(torch.uint8)
        out[:, h, 256:] = c[:, q + 160 : q + 2208]
    bad = (
        (hi != lo) | (lo < 0x7700) | ((lo & 15) != 0) | (lo > 0x7EF0)
    )  # K2 must be a well-formed base
    return out.view(-1), not bool(bad.any()) and not bool(
        c[:, 8:16].any()
    ) and not bool(c[:, SC_STAGE:].any())


def _scomp_checked(stream, pad=SC_PAD):
    """The SCOMP stream of `stream` if every block fits and it decodes back to exactly `stream`, else None."""
    comp = _scomp(stream, pad)
    if comp is None:
        return None
    back, ok = _sdecomp(comp, pad)
    if not ok or not torch.equal(back, stream):
        return None
    return comp


SK_DATA = 4480  # bytes per m-tile K-chunk block (CUDA_SRC: SK_MT without SK_PAD)
SK_PADB = 0  # zero bytes after each block (CUDA_SRC: SK_PAD)
SC_SLOT = {
    (kg, hi): 4 * (kg // 2) + 2 * hi + (kg % 2) for kg in range(4) for hi in range(2)
}  # SPACK byte of (k-group, row g / g+8)


def _skcomp(stream, pad=SK_PADB):
    """Lossless SCOMP-K compression of a pair-major SPACK stream ([..][K-chunk][half][m-tile][2304 B]) into
    [..][K-chunk][m-tile][P {W0, W2} x 32 | Q W1 x 32 | codes half 0 | codes half 1 | pad] (CUDA_SRC: SCOMP-K block).
    None when a block (m-tile x K-chunk, 512 scales) has a sign bit, a base below 0x40 or a span above 31."""
    st = stream.view(-1, 2, 2, 2304)  # [K-chunk][half][m-tile][2304]
    n = st.shape[0]
    out = torch.zeros((n, 2, SK_DATA + pad), dtype=torch.uint8, device=stream.device)
    step = 1 << 14
    for s0 in range(0, n, step):
        blk = st[s0 : s0 + step]
        sc = (
            blk[:, :, :, :256].reshape(-1, 2, 2, 32, 8).long()
        )  # [n][half][mt][lane][SPACK byte]
        if bool((sc > 0x7F).any()):
            return None
        base = sc.amin(dim=(1, 3, 4))  # [n][mt]
        if bool((base < 0x40).any()):
            return None
        f = sc - base[:, None, :, None, None]
        if bool((f > 31).any()):
            return None

        def fo(h, k4, hi, f=f):
            return f[:, h, :, :, SC_SLOT[(k4, hi)]]  # [n][mt][lane]

        def word(h):
            return (
                fo(h, 0, 0)
                | fo(h, 0, 1) << 16
                | fo(h, 1, 0) << 5
                | fo(h, 1, 1) << 21
                | fo(h, 2, 0) << 10
                | fo(h, 2, 1) << 26
            )

        b6 = (base - 0x40)[:, :, None]
        w0, w1 = word(0), word(1)
        w2 = (
            fo(0, 3, 0)
            | fo(0, 3, 1) << 16
            | fo(1, 3, 0) << 5
            | fo(1, 3, 1) << 21
            | b6 << 10
            | b6 << 26
        )

        def i32(t):
            return torch.where(t >= 2**31, t - 2**32, t).to(torch.int32)

        p = torch.stack([i32(w0), i32(w2)], dim=-1)  # [n][mt][lane][2]
        o = out[s0 : s0 + step]
        o[:, :, 0:256] = p.contiguous().view(torch.uint8).view(-1, 2, 256)
        o[:, :, 256:384] = i32(w1).contiguous().view(torch.uint8).view(-1, 2, 128)
        o[:, :, 384:2432] = blk[:, 0, :, 256:]
        o[:, :, 2432:4480] = blk[:, 1, :, 256:]
    return out.view(-1)


def _skdecomp(comp, pad=SK_PADB):
    """Inverse of _skcomp (written independently of it, for prepare's round-trip proof): the SPACK stream back, and
    whether the encoding is well formed (zero pad and spare bits, the base field replicated in both rows)."""
    c = comp.view(-1, 2, SK_DATA + pad)
    n = c.shape[0]
    out = torch.empty((n, 2, 2, 2304), dtype=torch.uint8, device=comp.device)
    pw = (
        c[:, :, 0:256].contiguous().view(torch.int32).view(n, 2, 32, 2).long()
        & 0xFFFFFFFF
    )
    w0, w2 = pw[..., 0], pw[..., 1]
    w1 = (
        c[:, :, 256:384].contiguous().view(torch.int32).view(n, 2, 32).long()
        & 0xFFFFFFFF
    )
    blo, bhi = (w2 >> 10) & 63, (w2 >> 26) & 63
    base = blo + 0x40  # [n][mt][lane]
    for h, w in ((0, w0), (1, w1)):
        sc = torch.empty((n, 2, 32, 8), dtype=torch.long, device=comp.device)
        for k4 in range(3):
            sc[..., SC_SLOT[(k4, 0)]] = ((w >> (5 * k4)) & 31) + base
            sc[..., SC_SLOT[(k4, 1)]] = ((w >> (16 + 5 * k4)) & 31) + base
        sc[..., SC_SLOT[(3, 0)]] = ((w2 >> (5 * h)) & 31) + base
        sc[..., SC_SLOT[(3, 1)]] = ((w2 >> (16 + 5 * h)) & 31) + base
        out[:, h, :, :256] = sc.view(n, 2, 256).to(torch.uint8)
        out[:, h, :, 256:] = c[:, :, 384 + 2048 * h : 2432 + 2048 * h]
    spare = ((w0 | w1) & 0x80008000) != 0
    same_base = (blo == bhi) & (
        blo == blo[:, :, :1]
    )  # both rows, every lane: one base per block
    ok = (
        not bool(spare.any())
        and bool(same_base.all())
        and not bool(c[:, :, SK_DATA:].any())
    )
    return out.view(-1), ok


def _skcomp_checked(stream, pad=SK_PADB):
    """The SCOMP-K stream of `stream` if every block fits and it decodes back to exactly `stream`, else None."""
    comp = _skcomp(stream, pad)
    if comp is None:
        return None
    back, ok = _skdecomp(comp, pad)
    if not ok or not torch.equal(back, stream):
        return None
    return comp


def _fused_bank(weights, start, count, kperm=False):
    """[count experts][W13: 256 groups | W2: 128 groups] in the standard stream layout; kperm: K permuted per k-group."""
    dev = weights["w13"].device
    j = torch.arange(I_DIM // 8, device=dev)
    k8 = torch.arange(8, device=dev)
    order = torch.cat(
        [(8 * j[:, None] + k8[None, :]), (I_DIM + 8 * j[:, None] + k8[None, :])], dim=1
    ).reshape(-1)
    kp = _kperm(4096, dev) if kperm else None
    parts = []
    for e in range(start, start + count):
        c13 = _unpack_codes(weights["w13"][e][order])
        c2 = _unpack_codes(weights["w2"][e])
        if kp is not None:
            c13, c2 = c13[:, kp], c2[:, kp]
        parts.append(
            torch.cat(
                [
                    _repack(c13, weights["w13_sf"][e][order]),
                    _repack(c2, weights["w2_sf"][e]),
                ]
            )
        )
    return torch.cat(parts)


# ============================== Marlin path (fallback) ==============================


@triton.jit
def _norm_sum_kernel(
    y_ptr,
    ids_ptr,
    wts_ptr,
    nw_ptr,
    out_ptr,
    local_start,
    local_count,
    eps,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(nw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        eid = tl.load(ids_ptr + t * TOPK + k)
        live = (eid >= local_start) & (eid < local_start + local_count)
        if live:
            x = tl.load(y_ptr + (t * TOPK + k) * H + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            v = x * w
            var = tl.sum(v * v, axis=0) / H
            v = v * tl.rsqrt(var + eps)
            s = tl.load(wts_ptr + t * TOPK + k).to(tl.float32)
            acc += v * s
    tl.store(out_ptr + t * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _norm_sum(y, topk_ids, topk_weights, post_norm_w, cfg):
    num_tokens, _, hidden = y.shape
    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=y.device)
    block_h = triton.next_power_of_2(hidden)
    _norm_sum_kernel[(num_tokens,)](
        y,
        topk_ids,
        topk_weights,
        post_norm_w,
        out,
        cfg["local_start"],
        cfg["local_count"],
        POST_NORM_EPS,
        H=hidden,
        TOPK=TOP_K,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
    )
    return out


def _marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _marlin_block_size(num_tokens, count):
    if num_tokens in MARLIN_BLOCK_M:
        return MARLIN_BLOCK_M[num_tokens]
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / count / block_size_m < 0.9:
            break
    return block_size_m


def _marlin_experts(data, state, cfg):
    bank = state["marlin"]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    block_size_m = _marlin_block_size(num_tokens, bank["count"])
    sorted_ids, block_experts, n_padded = moe_align_block_size(
        local_ids, block_size_m, N_EXPERTS
    )
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty(
        (num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype
    )
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(
        moe_block_size=block_size_m,
        mul_topk_weights=False,
        is_ep=True,
        b_q_type=scalar_types.float4_e2m1f,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x,
        cache1,
        bank["w13"],
        None,
        bank["w13_s"],
        bank["w13_gs"],
        None,
        None,
        None,
        ws,
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        top_k=TOP_K,
        size_m=num_tokens,
        size_n=gemm1_n,
        size_k=size_k,
        **common,
    )
    silu_and_mul(
        cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1
    )
    y = moe_wna16_marlin_gemm(
        cache2,
        cache3,
        bank["w2"],
        None,
        bank["w2_s"],
        bank["w2_gs"],
        None,
        None,
        None,
        ws,
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        top_k=1,
        size_m=num_tokens * TOP_K,
        size_n=size_k,
        size_k=size_n,
        **common,
    )
    return y.view(num_tokens, TOP_K, size_k)


# ============================== entry points ==============================


def prepare(weights):
    device = weights["w13"].device
    start, count = 0, LOCAL
    layer = _marlin_layer(weights, start, count)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[start : start + count] = torch.arange(
        count, dtype=torch.int32, device=device
    )
    state = {
        "marlin": {
            "w13": layer.w13_weight.data,
            "w13_s": layer.w13_weight_scale.data,
            "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data,
            "w2_s": layer.w2_weight_scale.data,
            "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map,
            "count": count,
            "size_n": layer.intermediate_size_per_partition,
        },
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "post_norm_w": (weights["post_norm_w"].float() + 1.0)
        .to(torch.bfloat16)
        .contiguous(),
        "local_start": start,
        "local_count": count,
        "gs13": weights["w13_gs"][start : start + count].float().contiguous(),
        "gs2": weights["w2_gs"][start : start + count].float().contiguous(),
        "scratch": [
            _scratch(n, sh, yb, device)
            for n, sh, yb in zip(KERNEL_PAIRS, KERNEL_INTER, KERNEL_YBUF, strict=True)
        ],
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
        "mod": _build("okc_moe_push38_fourroute", CUDA_SRC),
    }
    # warm the fused path and the fallback's norm kernel. Not the Marlin GEMMs: their first call
    # JIT-compiles for minutes, which must not land in prepare's 300 s budget (the baseline's
    # prepare doesn't run them either).
    ids = torch.arange(TOP_K, dtype=torch.int32, device=device).view(1, TOP_K)
    wts = torch.full((1, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
    assert all(KERNEL_KPERM), "every kernel reads the K-permuted bank"
    bases = {True: _fused_bank(weights, start, count, kperm=True)}
    conv = {}
    for lay, kp, sp in sorted(
        set(zip(KERNEL_STREAMS, KERNEL_KPERM, KERNEL_SPACK, strict=True))
    ):
        src = bases[kp]
        if (
            lay == "pair"
        ):  # [group][K-chunk][half][m-tile][k-group 4][576] from [..][k-group 8][m-tile][576]
            c = src.view(-1, 2, 4, 2, 576).permute(0, 1, 3, 2, 4).contiguous().view(-1)
        else:
            assert not sp, "SPACK needs an m-tile-major or pair-major stream"
            c = src
        conv[(lay, kp, sp)] = _spack(c) if sp else c
    state["streams"] = [
        conv[k] for k in zip(KERNEL_STREAMS, KERNEL_KPERM, KERNEL_SPACK, strict=True)
    ]
    del bases, conv
    # Compressed block scales, each copy proven to decode back to exactly the original bytes; a range whose copy
    # fails keeps its uncompressed kernel. bs 1-8: SCOMP (5-bit offsets); bs 9-256: SCOMP-K (per m-tile K-chunk base).
    pair = state["streams"][0]
    state["comp"] = [
        _scomp_checked(pair) if SCOMP_ENABLE else None,
        _skcomp_checked(pair) if SCOMP_ENABLE else None,
    ]
    if all(c is not None for c in state["comp"]):
        state["streams"] = [
            None,
            None,
        ]  # only the fallbacks read the uncompressed stream
    del pair
    for (lo, hi), c in zip(
        ((1, KERNEL_LIMITS[0]), (KERNEL_LIMITS[0] + 1, KERNEL_LIMITS[1])),
        state["comp"],
        strict=True,
    ):
        print(
            f"[prepare] bs {lo}-{hi}: {'compressed block scales' if c is not None else 'uncompressed kernel'}",
            flush=True,
        )
    lo = 1
    for lim in (
        KERNEL_LIMITS
    ):  # warm each range's kernel once (prepare compiles and loads each)
        nb = lo
        ids_b = (
            torch.arange(nb * TOP_K, dtype=torch.int32, device=device) % count
        ).view(nb, TOP_K)
        wts_b = torch.full((nb, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=device)
        kernel_fn(
            {
                "hidden_states": torch.zeros(
                    (nb, H), dtype=torch.bfloat16, device=device
                ),
                "topk_ids": ids_b,
                "topk_weights": wts_b,
                "config": {"local_start": start, "local_count": count},
            },
            state,
        )
        lo = lim + 1
    _norm_sum(
        torch.zeros((1, TOP_K, H), dtype=torch.bfloat16, device=device),
        ids,
        wts,
        state["post_norm_w"],
        {"local_start": start, "local_count": count},
    )
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    num_tokens = x.shape[0]
    if (
        num_tokens <= FUSED_MAX_BS
        and cfg["local_start"] == state["local_start"]
        and cfg["local_count"] == state["local_count"]
        and x.shape[1] == H
    ):
        out = torch.empty((num_tokens, H), dtype=torch.bfloat16, device=x.device)
        ki = next(i for i, lim in enumerate(KERNEL_LIMITS) if num_tokens <= lim)
        sc, comp = state["scratch"][ki], state["comp"][ki]
        stream = comp if comp is not None else state["streams"][ki]
        run = getattr(
            state["mod"], KERNEL_RUN_COMP[ki] if comp is not None else KERNEL_RUN[ki]
        )
        run(
            stream,
            state["gs13"],
            state["gs2"],
            x,
            data["topk_ids"].contiguous(),
            data["topk_weights"].contiguous(),
            state["post_norm_w"],
            sc["inter"],
            sc["ybuf"],
            sc["ss"],
            sc["ctr"],
            out,
            num_tokens,
            cfg["local_start"],
            128 if ki == 0 else state["grid"],
        )
        return out
    y = _marlin_experts(data, state, cfg)
    return _norm_sum(
        y,
        data["topk_ids"].contiguous(),
        data["topk_weights"].contiguous(),
        state["post_norm_w"],
        cfg,
    )
