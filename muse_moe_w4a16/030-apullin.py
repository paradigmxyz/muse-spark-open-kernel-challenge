# okc: problem=muse_moe_w4a16
"""MoE board moe_pkg (Council brief 20261029-board-moe-pkg, claude seat): decode_layer K23b's MoE on the MoE board.

K23b = muse_decode_layer/candidates/r181/dl_k23b.py (sha256 6389f21e): dl_v123 (K22) + r179 kqb2. Its MOE_CUDA_SRC and
MOE_CPP_SRC are copied here line for line, as are its MoE host helpers (_codes .. _moe_large) and its extension flags;
the board-only code is _moe_prepare's three edits (the board passes all 256 experts, so the scale check and the global
scales take the 32 local ones; the post-expert norm's weight is post_norm_w), the extension names, the large path's
route call in kernel_fn, and our row's SGLang fallback for anything but ep8 at <= 384 tokens (never a scored shape or
test). tools/make_pkg.py builds this file from those sources and asserts every edit.

Against our row (moe_v96a, judged 2.2970 on Oct 27; dl_v96a's MoE), the kernels add:
- Fused path (1-32 tokens): r111 b (the consumers' control flow made warp-uniform to ptxas and their stage loop run by
  unrolled ring revolutions; bit-identical); r106 S (the split producer at decode 32 and the DYN verify-1 template);
  r116 / r140 v140f (FA2: phase 2's activation rows in one bulk copy per stage at decode 16 / 32, inter stored
  stage-major; FX1: x gathered by pair by each CTA's epilogue warp; the consumers' cross-proxy fence before each empty
  arrive at decode 16 / 32); bit-identical inter / y.
- Large path (33-384 tokens): R151 K2 (the hot consumer's late claim at c_end - 8; bit-identical), r127 vB (the hot
  consumer's 2-step wgmma batches at G 2-8; bit-identical), r179 kqb2 (chord phase 2's last units split into K-halves
  at a quarter wave, R179_KH = 0x102: each half stores its FP32 sums, the second arriver adds its partner's and runs
  the epilogue; a ticket, no float atomics; the state in a persistent workspace, kh_buf), r109 V2 / r168 R (the
  single-read lg_finish at <= 128 tokens; bit-identical), and r175's purge of code no build compiles (SASS-identical).
  lg_route runs right before moe_large on the same stream through moe_large_route, as decode_layer launches it on its
  side stream: its inline launch inside moe_large passes kh = 0 (no K-halves).
moe_pkg v2 (self-mark): the fused kernel computes its call's routing mark from the call counter (MOE_SELF_MARK,
the board's builds only), the value mark_routing_ready stored, so kernel_fn launches one kernel at 1-32 tokens instead of
two (decode_layer fuses that mark into its routing kernels or runs it on its side stream). Same protocol values, same
outputs.
Weights: NVFP4 codes and E4M3 scales repacked losslessly (byte permutations and r89's GF(2) bijections on code words,
scale bytes untouched), dequantized in registers; BF16 activations and the BF16 SiLU intermediate as SGLang keeps them;
FP32 accumulation; nothing derived from an input is kept across calls.
"""

import hashlib

import torch
from torch.utils.cpp_extension import load_inline

TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
I = D_EXPERT
H = D_EXPERT
N_EXPERTS = 256
NCTA = 128
MOE_FUSED_MAX = 32  # tokens; the fused MoE kernel up to here (17-32 as virtual-expert slots of <= 16 pairs, MoE v27)
MOE_LARGE_MAX = 384  # the large path's token blocks: at most 4 x 96 tokens per expert
R179_KH = 0x102  # r179: chord phase-2 K-halves (lg_route's kh: S in eighths of a wave | gate << 8)
R68_BANKS = 2  # r68: the fused MoE's conflict-free shared-memory placement (BANKS in its source); see _r68_block_perm
R89_DEC = (1, 2, 1, 1)  # r89: decode per consumer (hot, chord, chord scale pairs, fused): 1 pair-15, 2 XOR-8; see _moe_prepare

MOE_CUDA_SRC = r"""// r74 v74b: dl_v72d + A + B + C1 + F + H + E1m (council brief 20261027-moe-fused-diet-r74).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cuda.h>
#include <stdexcept>
#include <string>
#include <algorithm>

// One build can A/B the dedicated warp against v23b's original consumer epilogue,
// the dynamic scheduler against v24's static split, and the parallel finish similarly.
#ifndef EPI_WARP
#define EPI_WARP 1
#endif
#ifndef DYN
#define DYN 1
#endif
#ifndef PFIN
#define PFIN 1
#endif
#ifndef SEPI2
#define SEPI2 0
#endif
#ifndef MAX_FUSED_TOKENS
#define MAX_FUSED_TOKENS 32
#endif
#ifndef FUSED32_GMAX
#define FUSED32_GMAX 2
#endif
#ifndef FUSED_CPS
#define FUSED_CPS 2  // v37: fused CTAs per SM (each its own producer, ring and epilogue); 1 = v28
#endif
// r46: ring depths per fused configuration (M == 1 / 2-8 / 9-32) and where each CTA signals its PDL dependents:
// 0 = when its consumers finish phase 2 (as v55b did after barrier B), 1 = at the CTA's start, 2 = at its exit.
#ifndef FST0
#define FST0 5
#endif
#ifndef FST1
#define FST1 5
#endif
#ifndef FST2
#define FST2 3
#endif
#ifndef PDL_TRIG
#define PDL_TRIG 0
#endif
#ifndef MOE_SELF_MARK
#define MOE_SELF_MARK 0  // moe_pkg (MoE board): the fused kernel computes its call's mark (no mark_routing_ready launch)
#endif
#ifndef KROT
#define KROT 1  // r46: each unit walks its K super-stages from a unit-dependent start (see the producer)
#endif
#ifndef EREL
#define EREL 1  // r46: epilogues release their staging buffer before any global store: 0 never, 1 at one token (SS 2), 2 always
#endif

// r140 (Council r140, claude seat): r116's activation-copy packaging (c) on the split producer (r106 S) and the consumer
// diet (r111 b): each stage's activation rows arrive with one bulk copy instead of one per row.
// - R140_FA2_ON, decode 16 / 32 (GMAX 2): inter is stored stage-major with padded rows: element (pos, col) at
//   ((col / KS) * MAXP + pos) * RP + col % KS, KS = XB2 / 2 columns per phase-2 stage, RP = XROW2 / 2 (the slot's row
//   pitch), so a phase-2 stage's m_e rows are one run of m_e * XROW2 bytes, copied straight into the slot's padded rows
//   (decode 16: by the producer; decode 32: by S's activation warp P1).
#define R140_FA2_ON (GMAX == 2)
// - R140_FX1_ON, decode 32 (GMAX 2, virtual slots, DYN): x gathered by pair position into the same layout (xg, after
//   inter's stage-major region), by each CTA's epilogue warp at the start (it is idle until its first phase-1 unit).
//   Nobody waits for the gather: S's activation warp P1 checks at each phase-1 unit's start whether it is complete and
//   then copies each of that unit's stages with one bulk copy from xg; until then it issues the per-row copies.
#define R140_FX1_ON (GMAX == 2 && DYN && VIRTUAL)
// The bytes that land in shared memory, and where, are the per-row copies'; products, sums and outputs are unchanged.
// R140_WFENCE: the consumers read a ring slot with ld.shared (the generic proxy) and the next round's bulk copy refills it
// through the async proxy. The release (every lane's mbarrier.arrive on empty) is issued while the stage's last shared
// loads are still in flight (no scoreboard wait), and PTX orders generic-proxy accesses before async-proxy ones only
// across fence.proxy.async: without it a refill that lands fast (FA2 / FX1: one bulk copy for the stage's m_e rows)
// can overwrite rows an in-flight load has not read yet (seen on Thor and the H200: about 1 in 1,000 single-hot
// decode-32 calls, one row of one tile in phase 2). Each consumer lane fences before its arrive at GMAX 2.
#ifndef HF
#define HF 0  // r46 option: heaviest-first slot order (see build_routing); measured neutral, off
#endif
// r68: consume_stage's shared-memory placement, matching the stage blocks prepare() lays out (R68_BANKS passes it):
// 0 = dl_v66n (2-way bank-conflicted); 1 = each warp's weight words as two 512-B planes (bit-identical); 2 = also each
// lane's activations at K blocks t and 4 + t of the chunk (FP32 sums regrouped). Offsets only: no added instruction.
#ifndef BANKS
#define BANKS 0
#endif
static_assert(BANKS >= 0 && BANKS <= 2, "BANKS is 0, 1 or 2");
static_assert(MAX_FUSED_TOKENS == 16 || MAX_FUSED_TOKENS == 32, "fused threshold must be 16 or 32");
static_assert(FUSED32_GMAX == 1 || FUSED32_GMAX == 2, "decode-32 slot group count must be 1 or 2");

namespace {

constexpr int TOPK = 8;
constexpr int NLOCAL = 32;
constexpr int NCTA = 128;
constexpr int FCTA = NCTA * FUSED_CPS;  // the fused kernel's most persistent CTAs (barrier B grows by this per call)
constexpr int FSS = FUSED_CPS == 1 ? 2 : 1;  // its super-stage size: 18.4 KB slots at one CTA per SM, 9.2 KB at two
constexpr int NCONS = 8;                    // consumer warps
constexpr int NTHREADS = (NCONS + 1) * 32;  // + one producer warp
constexpr int GROUPS = 128;                 // work units per expert, both GEMM kernels
constexpr int QD = 16;                      // dynamic unit-queue depth (shared); producer stays <2 ahead via the ring
constexpr int MAXP = 32 * TOPK;             // both PFIN buffers must clear all pairs, even in smaller calls
// r46: per-parity global counters (ints), each on its own 128-byte line so that pollers and the epilogues' increments
// never share one: phase-1 completions of slot k at SLOTS * k, completed phase-2 units of token t at TOKC + TOKS * t.
constexpr int SLOTS = 32, TOKC = 64 * SLOTS, TOKS = 32, ECNT_PARITY = TOKC + TOKS * 32;
// r140 (FX1): the gather's claim and completed-chunk counts live in the call parity's ecount block, at slot
// counters 62 and 63: decode 32 touches at most (256 + 15 x 32) / 16 = 46 virtual slots and every other
// configuration at most 32, so neither is ever a slot's, and block 0 already clears the other parity's 64 slot
// counters at the start of every call, whatever its configuration (no new clearing code: the kernels of the
// other configurations stay the row's).
constexpr int R140_GCLAIM = 62, R140_GDONE = 63;
static_assert((MAXP + 15 * NLOCAL) / 16 < R140_GCLAIM && R140_GDONE < 64,
              "r140: the gather's counters must never be a slot's phase-1 counter");
constexpr int WBLOCK = 9216;                // a unit's stage: 8 x 1 KB of weights, then 8 x 128 B of scales

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t b = smem_u32(bar);
  uint32_t ok = 0;
  while (!ok) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  }
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// a * {lo(p), lo(p)} and a * {hi(p), hi(p)}: the same products as bf16x2_mul with a broadcast pair.
__device__ __forceinline__ uint32_t bf16x2_mul_lo(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bf16x2_mul_hi(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
// E4M3 block scale times 2^63, as a bf16 pair (exact: 4 significant bits).
__device__ __forceinline__ uint32_t scale_pair(uint8_t code) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
  float f = __half2float(*reinterpret_cast<__half*>(&hr)) * 9.223372036854775808e18f;  // 2^63
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b)) * 0x10001u;
}
// A 32-bit weight word's four mma A-fragment registers, each a BF16 pair (value * 2^-126): sign at bit 15/31,
// the 3 magnitude bits at 8:6 / 24:22. The word layout (see _tiles) puts three pairs at shifted copies of that
// pattern and the fourth mostly in place: 9 integer ops per 8 codes.
__device__ __forceinline__ void dequant_word(uint32_t q, uint32_t (&b)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  b[0] = (q << 6) & P;
  b[1] = (q << 2) & P;
  b[2] = __funnelshift_r(q, q, 4) & P;
  b[3] = (q & 0x81808180u) | ((q >> 8) & 0x00400040u);
}

// r89 (brief 20261027-nvfp4-decode-r89): cheaper exact decodes for consumers whose code words prepare() repacks (one
// lossless GF(2) bijection per bank, _r89_repack; R89_DEC in the Python file drives these flags and the repack):
// 0 = today's dequant_word, 1 = pair-15 (two words of a pair in 15 integer ops), 2 = XOR-8 (a word in 8). Both give
// dequant_word's registers of the original words, bit for bit, so products, MMA order and outputs are unchanged.
#ifndef R111_REV
#define R111_REV 1  // r111: consume_unit_rev for the FAST SS == 1 configurations (0: the control's consume_unit)
#endif
#ifndef R89_HOT
#define R89_HOT 0       // lg_gemm_hot (lg_wg_unpack): tiles j and j + 4 of each natural-bank chunk, j in 0-3 and 8-11
#endif
#ifndef R89_CHORD
#define R89_CHORD 0     // lg_gemm_chord (cc_consume): tiles 2w and 2w + 1 of each chord-bank chunk
#endif
#ifndef R89_CHORD_PR
#define R89_CHORD_PR 0  // lg_gemm_chord, FAST builds: the scales as two PRMT pairs per tile (r74 A's form)
#endif
#ifndef R89_FUSED
#define R89_FUSED 0     // moe_fused (consume_stage): words 2m and 2m + 1 of every stage block
#endif
static_assert(R89_HOT >= 0 && R89_HOT <= 2 && R89_CHORD >= 0 && R89_CHORD <= 2 && R89_FUSED >= 0 && R89_FUSED <= 2 &&
              (R89_CHORD_PR == 0 || R89_CHORD_PR == 1), "r89: decode modes are 0, 1 or 2; R89_CHORD_PR is 0 or 1");

// r89 pair-15: words q0, q1 repacked in prepare -> dequant_word's registers of the original pair (a: the first word, b:
// the second). One PRMT serves both words: 15 integer ops for two words, against 18.
__device__ __forceinline__ void dequant_pair(uint32_t q0, uint32_t q1, uint32_t (&a)[4], uint32_t (&b)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  uint32_t t;
  asm("prmt.b32 %0, %1, %2, 0x6341;" : "=r"(t) : "r"(q0), "r"(q1));
  a[0] = (q0 << 6) & P;  a[1] = __funnelshift_r(q0, q0, 4) & P;  a[2] = (q0 << 2) & P;  a[3] = t & P;
  b[0] = __funnelshift_r(q1, q1, 2) & P;  b[1] = (q1 << 4) & P;  b[2] = __funnelshift_r(q1, q1, 6) & P;
  b[3] = (q0 ^ q1) & P;  // one LOP3 straight from the loaded words
}
// r89 XOR-8: a word repacked in prepare -> dequant_word's registers of the original word; b[3] in one LOP3.
__device__ __forceinline__ void dequant_word_x8(uint32_t q, uint32_t (&b)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  b[0] = (q << 6) & P;
  b[1] = (q << 2) & P;
  b[2] = __funnelshift_r(q, q, 4) & P;
  b[3] = (q ^ (q >> 8)) & P;
}
// r89: the two words of a pair under decode mode DEC (0: dequant_word each).
template <int DEC>
__device__ __forceinline__ void r89_dequant2(uint32_t q0, uint32_t q1, uint32_t (&a)[4], uint32_t (&b)[4]) {
  if constexpr (DEC == 1) {
    dequant_pair(q0, q1, a, b);
  } else if constexpr (DEC == 2) {
    dequant_word_x8(q0, a);
    dequant_word_x8(q1, b);
  } else {
    dequant_word(q0, a);
    dequant_word(q1, b);
  }
}

// ---------------------------------------------------------------- the fused kernel
// One persistent kernel, FCTA CTAs x (8 consumer warps + 1 producer warp), one CTA per SM:
//   0. every CTA builds the routing in shared memory (pair lists in a stable order) and its unit ranges
//   1. gate/up units -> inter (BF16); each slot publishes GROUPS completions
//   2. down units -> y (BF16) and per-CTA sums of squares; barrier B
//   3. finish: out[t] = sum over t's local pairs of weight * y * rsqrt(mean(y^2) + eps)
// One TMA ring runs through phases 1 and 2. The producer streams phase 2's weights as soon as ring slots
// free up (they don't depend on phase 1); only the inter copies wait for that slot's completions. The barrier
// counter is never reset: every call adds exactly FCTA arrivals; its base is floor(C / FCTA) * FCTA.
//
// Weights are the mma A operand (16 rows), tokens the B operand (8 per group); a unit's tiles split K by
// chunk residue across warps (phase 1: 4 tiles x 2 residues, stage = chunks 2c, 2c+1; phase 2: 2 tiles x
// 4 residues, stage = chunks 4c..4c+3), see the v4 layout notes in _tiles().

template <int NSLOT>
struct Shared {
  int counts[NLOCAL], running[NLOCAL], cost_prefix[2][NSLOT + 1];
  int n_touched, lo1, hi1, lo2, hi2;
  int expert[NSLOT], off[NSLOT + 1];
};

template <int GMAX, int NT, int NSLOT, bool VIRTUAL>
__device__ void build_routing(const int* __restrict__ topk_ids, int n_pairs, int local_start, Shared<NSLOT>& sh,
                              int16_t* flatpos, int16_t* pair_tok, int8_t* ids_s) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < NLOCAL) sh.counts[tid] = 0;
  __syncthreads();
  for (int p = tid; p < n_pairs; p += NT) {  // one global read of the routing; the walk reads ids_s
    int e = __ldcg(topk_ids + p) - local_start;  // dl_v79a: coherent (.cg), written by the side-stream route before route_ready
    if (e < 0 || e >= NLOCAL) e = -1;
    ids_s[p] = static_cast<int8_t>(e);
    if (e >= 0) atomicAdd(&sh.counts[e], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int c = sh.counts[lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int total_pairs = __shfl_sync(0xffffffffu, incl, 31);
#if HF
#else
    sh.running[lane] = incl - c;
    if constexpr (VIRTUAL) {
      constexpr int CAP = GMAX * 8, PER_EXPERT = 32 / CAP;
      const int nsl = (c + CAP - 1) / CAP;
      int sincl = nsl;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, sincl, d);
        if (lane >= d) sincl += v;
      }
      const int sbase = sincl - nsl;
#pragma unroll
      for (int j = 0; j < PER_EXPERT; ++j) {
        if (j < nsl) {
          sh.expert[sbase + j] = lane;
          sh.off[sbase + j] = incl - c + j * CAP;
        }
      }
      if (lane == 31) {
        sh.n_touched = sincl;
        sh.off[sincl] = incl;
      }
    } else {
      const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
      const int idx = __popc(touched & lanemask_lt());
      if (c > 0) {
        sh.expert[idx] = lane;
        sh.off[idx] = incl - c;
      }
      if (lane == 31) {
        const int n = __popc(touched);
        sh.n_touched = n;
        sh.off[n] = incl;
      }
    }
    (void)total_pairs;
#endif
    __syncwarp();
    for (int base = 0; base < n_pairs; base += 32) {  // stable positions, 32 pairs at a time
      const int p = base + lane;
      const int e = p < n_pairs ? ids_s[p] : -1;
      const uint32_t same = __match_any_sync(0xffffffffu, e);
      const int rank = __popc(same & lanemask_lt());
      const int pos = e >= 0 ? sh.running[e] + rank : -1;
      __syncwarp();
      if (e >= 0 && rank == 0) sh.running[e] += __popc(same);
      __syncwarp();
      if (p < n_pairs) {
        flatpos[p] = static_cast<int16_t>(pos);
        if (pos >= 0) pair_tok[pos] = static_cast<int16_t>(p / TOPK);
      }
    }
    __syncwarp();
  }
  __syncthreads();
}

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// OKC_TIMELINE: consumer thread 0 stamps the global timer (ns, comparable across SMs) at phase boundaries.
#ifdef OKC_TIMELINE
#define STAMP(i) do { if (threadIdx.x == 0) tl[blockIdx.x * 8 + (i)] = globaltimer(); } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

__device__ __forceinline__ unsigned long long ld_acquire(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire_s32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// A super-stage is SS consecutive stage blocks of the weight layout (each WBLOCK = one 8-warp stage),
// fetched with one bulk copy and consumed by 8 * SS consumer warps: warp w works in sub-block w / 8 exactly
// as an 8-warp kernel would, so the layout is the same for every SS.
template <int GMAX, int SS>
struct Cfg {
  static constexpr int NC = 8 * SS;                                   // consumer warps
  static constexpr int NTHREADS = (NC + 1) * 32;                      // + the producer warp
  static constexpr int MMAX = GMAX * 8;
  static constexpr int XB1 = SS * 512, XB2 = SS * 1024;               // activation bytes per row per super-stage
  static constexpr int XROW1 = XB1 + 16, XROW2 = XB2 + 16;            // padded against bank conflicts
  static constexpr int WB = SS * WBLOCK;
  static constexpr int STAGE = (WB + MMAX * XROW2 + 127) / 128 * 128;  // sized for phase 2
  static constexpr int NACC = GMAX >= 4 ? 1 : 4 / GMAX;
  static constexpr int PARTS1 = 2 * SS, PARTS2 = 4 * SS;            // warps sharing a tile's K, per phase
  static constexpr int RED_FLOATS = ((PARTS1 - 1) * 4 > (PARTS2 - 1) * 2 ? (PARTS1 - 1) * 4 : (PARTS2 - 1) * 2) * 32 * GMAX * 4;
  static constexpr int EPI_FLOATS = 2 * NC * GMAX * 32 * 4;
};

// r73: makes the consumers' per-lane offsets opaque, so ptxas keeps them in registers through a unit's
// stages instead of re-deriving them from threadIdx in every stage (~20 instructions per stage at
// T 1-8 and in G = 2 units). It emits no instruction and the values are unchanged.
__device__ __forceinline__ void pin_offsets(int& a, int& b, int& c) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c));
}

template <int NC>
__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NC * 32)); }

// r74 (B): the consumer's shared loads on 32-bit shared-window addresses. asm volatile keeps them behind the stage's
// full-barrier wait (itself an asm volatile with a memory clobber), as the C++ loads were.
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}

// r111: a warp's read of the unit queue with warp-uniform control flow: every lane spins on lane 0's view of qhead and
// takes lane 0's entry (the values lane 0 alone read, fenced and broadcast before). With lane 0 polling alone, ptxas
// treated the consumers' stage loops as divergent and wrapped every stage's barrier wait in convergence code.
__device__ __forceinline__ int r111_poll(volatile int* qhead, const int* uq, int tail) {
  while (__shfl_sync(0xffffffffu, *qhead, 0) <= tail) {}
  __threadfence_block();
  return __shfl_sync(0xffffffffu, uq[tail % QD], 0);
}

// One K chunk's worth of a consumer warp's MMA work, shared by both phases: the warp's 1 KB of weights
// (rows g, g+8; 8 k16 steps) at w, its 4 scale bytes at scp, times G token groups (compile-time: the MMAs and
// loads are unconditional, so no predication or WARPSYNC), whose activation rows start at xs with stride xrow.
// r74 (B): w, scp and xs are shared-window addresses.
// r74 (A): PRMT selectors picking scale bytes (0, 2) and (1, 3) into the low bytes of each half; nibble 4 takes
// byte 0 of the second operand, which is zero.
#define R74_PRMT_SEL(h) ((h) == 0 ? 0x4240u : 0x4341u)

// r89: consume_stage with words k and k + 1 (k even) of the warp's eight decoded together (DEC 1: pair-15; DEC 2: XOR-8
// per word): the fused banks' word pairs (2m, 2m + 1) of every stage block are repacked in prepare after the r68
// placement. The loads, scales, products and the MMAs (k order for every group) are consume_stage's.
template <int GMAX, int G, bool FASTSCALE, int NACC, int DEC>
__device__ __forceinline__ void consume_stage_r89(uint32_t w, uint32_t scp, uint32_t xs, int xrow,
                                                  float (&acc)[GMAX][NACC][4]) {
  const uint4 wa = lds128(w), wb = lds128(w + (BANKS ? 512 : 16));  // r68: BANKS >= 1: words 4..7 in a plane 512 B on
  const uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  const uint32_t scb = lds32(scp);
  uint32_t sc[4];
  // r74 (A): the FAST path's scales as two pairs, (byte 0 | byte 2 << 16) and (byte 1 | byte 3 << 16), by one PRMT
  // each; one multiply-add then makes both BF16 scales of a pair (code * 16 + 0x5B80 per half, as code * 0x100010 +
  // 0x5B805B80 did per duplicated pair: 255 * 16 + 0x5B80 < 0x10000, so no carry crosses the halves). The low half is
  // row g's scale, the high half row g + 8's, for K steps 0-3 (pair 0) and 4-7 (pair 1).
  uint32_t sp2[2];
  if constexpr (FASTSCALE) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t c;
      asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(scb), "r"(0u), "r"(R74_PRMT_SEL(h)));
      sp2[h] = c * 0x10u + 0x5B805B80u;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t code = (scb >> (8 * j)) & 0xFFu;
      sc[j] = scale_pair(static_cast<uint8_t>(code));
    }
  }
  uint32_t xw[G][16];
#pragma unroll
  for (int gi = 0; gi < G; ++gi) {
    // Rows past the expert's tokens hold stale bytes; they only feed C columns never written.
    const uint32_t xp = xs + gi * 8 * xrow;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 u = lds128(xp + 16 * (BANKS >= 2 ? (v & 1) + 8 * (v >> 1) : v));  // r68: BANKS 2 reads K 16t..16t+15, 64+16t..64+16t+15
      xw[gi][4 * v] = u.x; xw[gi][4 * v + 1] = u.y; xw[gi][4 * v + 2] = u.z; xw[gi][4 * v + 3] = u.w;
    }
  }
#pragma unroll
  for (int k2 = 0; k2 < 8; k2 += 2) {
    uint32_t ap[2][4];
    r89_dequant2<DEC>(words[k2], words[k2 + 1], ap[0], ap[1]);
#pragma unroll
    for (int k = k2; k < k2 + 2; ++k) {
      uint32_t (&a)[4] = ap[k - k2];
      if constexpr (FASTSCALE) {  // r74 (A): rows g (a[0], a[2]) by the low half, rows g + 8 (a[1], a[3]) by the high
        const uint32_t p = sp2[k < 4 ? 0 : 1];
        a[0] = bf16x2_mul_lo(a[0], p);
        a[2] = bf16x2_mul_lo(a[2], p);
        a[1] = bf16x2_mul_hi(a[1], p);
        a[3] = bf16x2_mul_hi(a[3], p);
      } else {
        const uint32_t sa = sc[k < 4 ? 0 : 1], sb = sc[k < 4 ? 2 : 3];
        a[0] = bf16x2_mul(a[0], sa);
        a[2] = bf16x2_mul(a[2], sa);
        a[1] = bf16x2_mul(a[1], sb);
        a[3] = bf16x2_mul(a[3], sb);
      }
#pragma unroll
      for (int gi = 0; gi < G; ++gi) mma_bf16(acc[gi][k % NACC], a[0], a[1], a[2], a[3], xw[gi][2 * k], xw[gi][2 * k + 1]);
    }
  }
}

// A unit's NS super-stages for one consumer warp with G token groups. The ring slot and parity advance
// incrementally; woff / soff / xoff are the warp's (lane's) addresses in ring slot 0 (r74 (B): absolute, in the
// shared window).
template <int GMAX, int G, bool FASTSCALE, int NACC, int NS, int STAGES, int STAGE>
__device__ __forceinline__ void consume_unit(uint64_t* full, uint64_t* empty, int& slot,
                                             uint32_t& parity, int woff, int soff, int xoff, int xrow, int lane,
                                             float (&acc)[GMAX][NACC][4]) {
#pragma unroll 1
  for (int c = 0; c < NS; ++c) {
    mbar_wait(&full[slot], parity);
    const uint32_t so = static_cast<uint32_t>(slot * STAGE);
#if R89_FUSED
    consume_stage_r89<GMAX, G, FASTSCALE, NACC, R89_FUSED>(so + woff, so + soff, so + xoff, xrow, acc);
#endif
    if constexpr (GMAX == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // r140: see R140_WFENCE
    if constexpr (FASTSCALE) {
      // r74 (C1): every lane arrives (empty counts NC * 32 in FAST builds). Each lane's arrive.release covers its own
      // reads of the slot, and every lane runs every stage. FAST=0 keeps the elected arrival: there the all-lane form
      // costs registers (63 -> 72 at T 2-8, 87 -> 89 at T 1).
      mbar_arrive(&empty[slot]);
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
    }
    if (++slot == STAGES) {
      slot = 0;
      parity ^= 1u;
    }
  }
}

// r111 (brief 20261027-dl-fused-diet-r111): the full-barrier wait of consume_unit_rev as one warp-uniform loop: every
// lane tests the phase, vote.all makes the outcome uniform, and the branch back is bra.uni. ptxas then wraps no
// convergence barrier (BSSY / BSYNC) around the wait and puts no WARPSYNC before the stage's mma.sync. Same barrier,
// parity and acquire as mbar_wait.
__device__ __forceinline__ void mbar_wait_uni(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n R111_WAIT:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " vote.sync.all.pred p, p, 0xffffffff;\n"
      " @!p bra.uni R111_WAIT;\n}\n"
      :
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
}

// r111: one ring stage of a consumer warp (FAST builds): wait for slot s, consume it, release it (every lane arrives,
// as r74 C1). consume_unit's loop body.
template <int GMAX, int G, int NACC, int STAGE>
__device__ __forceinline__ void consume_slot(uint64_t* full, uint64_t* empty, int s, uint32_t parity, int woff, int soff,
                                             int xoff, int xrow, float (&acc)[GMAX][NACC][4]) {
  mbar_wait_uni(&full[s], parity);
  const uint32_t so = static_cast<uint32_t>(s * STAGE);
#if R89_FUSED
  consume_stage_r89<GMAX, G, true, NACC, R89_FUSED>(so + woff, so + soff, so + xoff, xrow, acc);
#endif
  if constexpr (GMAX == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // r140: see R140_WFENCE
  mbar_arrive(&empty[s]);
}

// r111: consume_unit by ring revolutions (FAST builds). A whole revolution from slot 0 is unrolled: its slots are
// compile-time, so the stages' shared addresses and barriers are constant offsets (no per-stage address or ring
// arithmetic) under one parity. A partial revolution (the unit starts or ends inside one) loops with the slot as its
// induction variable, so each of its stages pays one increment, compare and branch; the wrap is handled once per
// revolution. The stages, slots, parities, loads, products, MMA order and arrivals are consume_unit's.
template <int GMAX, int G, int NACC, int NS, int STAGES, int STAGE>
__device__ __forceinline__ void consume_unit_rev(uint64_t* full, uint64_t* empty, int& slot, uint32_t& parity,
                                                 int woff, int soff, int xoff, int xrow, float (&acc)[GMAX][NACC][4]) {
  int rem = NS;  // stages of this unit still to consume
#pragma unroll 1
  while (true) {
    if (slot == 0) {
#pragma unroll 1
      while (rem >= STAGES) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s)
          consume_slot<GMAX, G, NACC, STAGE>(full, empty, s, parity, woff, soff, xoff, xrow, acc);
        parity ^= 1u;
        rem -= STAGES;
      }
      if (rem == 0) break;
    }
    const int end = min(STAGES, slot + rem);  // > slot: rem > 0 and slot < STAGES here
    rem -= end - slot;
#pragma unroll 1
    do {
      consume_slot<GMAX, G, NACC, STAGE>(full, empty, slot, parity, woff, soff, xoff, xrow, acc);
    } while (++slot < end);
    if (slot == STAGES) {
      slot = 0;
      parity ^= 1u;
    }
    if (rem == 0) break;
  }
}

// consume_unit for the unit's run-time group count (1..GMAX), each count its own unconditional loop.
// r111: REV (FAST builds only) runs consume_unit_rev instead.
template <int GMAX, bool FASTSCALE, int NACC, int NS, int STAGES, int STAGE, bool REV = false>
__device__ __forceinline__ void consume_unit_g(int groups, uint64_t* full, uint64_t* empty,
                                               int& slot, uint32_t& parity, int woff, int soff, int xoff, int xrow,
                                               int lane, float (&acc)[GMAX][NACC][4]) {
  static_assert(!REV || FASTSCALE, "r111: consume_unit_rev is the FAST path");
  if constexpr (GMAX > 1) groups = __reduce_max_sync(0xffffffffu, groups);  // r111: warp-uniform, and ptxas sees it
#define OKC_UNIT(GG) do { \
    if constexpr (REV) consume_unit_rev<GMAX, GG, NACC, NS, STAGES, STAGE>(full, empty, slot, parity, woff, soff, xoff, \
                                                                           xrow, acc); \
    else consume_unit<GMAX, GG, FASTSCALE, NACC, NS, STAGES, STAGE>(full, empty, slot, parity, woff, soff, xoff, xrow, \
                                                                    lane, acc); \
  } while (0)
  if (GMAX == 1 || groups <= 1) OKC_UNIT(1);
  else if (GMAX == 2 || groups == 2) OKC_UNIT(GMAX >= 2 ? 2 : 1);
  else if (GMAX == 3 || groups == 3) OKC_UNIT(GMAX >= 3 ? 3 : 1);
  else OKC_UNIT(GMAX >= 4 ? 4 : 1);
#undef OKC_UNIT
}

// Staging is [buffer][part * tiles + tile == consumer warp][group][lane][float4].
// Keeping lane next to float4 makes each shared vector access contiguous within an eight-lane wavefront.
template <int GMAX, int NC>
__device__ __forceinline__ void publish_unit(float* stg, uint64_t* epi_full, uint64_t* epi_empty, int& unit,
                                             int warp, int lane, const float (&tot)[GMAX][4]) {
  const int b = unit & 1;
  mbar_wait(&epi_empty[b], ((unit >> 1) & 1) ^ 1u);
  float4* dst = reinterpret_cast<float4*>(stg) + (b * NC + warp) * GMAX * 32 + lane;
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi)
    dst[gi * 32] = make_float4(tot[gi][0], tot[gi][1], tot[gi][2], tot[gi][3]);
  // All lanes' stores precede the elected lane's release arrival.
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_full[b]);
  ++unit;
}

template <int PHASE, int GMAX, int SS, bool FASTSCALE, int NSLOT>
__device__ __forceinline__ void epilogue_unit(const float* stg, uint64_t* epi_full, uint64_t* epi_empty, int unit,
                                              int q, const Shared<NSLOT>& sh, int lane, const float* gs1, const float* gs2,
                                              const float* normw, __nv_bfloat16* inter, __nv_bfloat16* ybuf,
                                              int* ecount, float* ss, const int16_t* pair_tok,
                                              const float* tok_scale) {
  using C = Cfg<GMAX, SS>;
  constexpr int NT = PHASE == 1 ? 4 : 2, NP = PHASE == 1 ? C::PARTS1 : C::PARTS2;
  const int b = unit & 1, slot = q >> 7, grp = q & 127;
  const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
  const int g = lane >> 2, t = lane & 3;
  // r74 (E1m): this unit's global scale and, at GMAX 1 in phase 2, its four norm-weight rows (2 tiles x rows g, g + 8)
  // depend only on q: load them before the wait, so their round trips overlap the consumers' last stages. Not at
  // FAST=0 with one token (SS 2), where it would cost registers (87 -> 89), as r73's pin would have.
  constexpr bool E1 = FASTSCALE || SS == 1, NWPF = E1 && PHASE == 2 && GMAX == 1;
  float gsraw = 0.f;
  if constexpr (E1) gsraw = PHASE == 1 ? __ldg(gs1 + e) : __ldg(gs2 + e);
  const float nw00 = NWPF ? __ldg(normw + grp * 32 + g) : 0.f, nw01 = NWPF ? __ldg(normw + grp * 32 + g + 8) : 0.f;
  const float nw10 = NWPF ? __ldg(normw + grp * 32 + 16 + g) : 0.f, nw11 = NWPF ? __ldg(normw + grp * 32 + 24 + g) : 0.f;
  mbar_wait(&epi_full[b], (unit >> 1) & 1u);
  const float4* src = reinterpret_cast<const float4*>(stg) + b * C::NC * GMAX * 32 + lane;
  if constexpr (!E1) gsraw = PHASE == 1 ? gs1[e] : gs2[e];
  const float gs = gsraw * 9.223372036854775808e18f;
  if constexpr (EREL == 2 || (EREL == 1 && SS == 2)) {
    // r46: reduce the K parts into registers first and release the staging buffer before any global store, so that
    // the consumers' next publish never waits on this unit's stores, sums or fence.
    float4 vv[NT][GMAX];
#pragma unroll
    for (int tile = 0; tile < NT; ++tile)
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
        // Start with part zero, then add parts 1, 2, ... exactly as in the consumer epilogue.
        float4 v = src[(tile * GMAX + gi) * 32];
#pragma unroll
        for (int r = 1; r < NP; ++r) {
          const float4 p = src[((r * NT + tile) * GMAX + gi) * 32];
          v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        vv[tile][gi] = v;
      }
    __syncwarp();
    if (lane == 0) mbar_arrive(&epi_empty[b]);
    float ssq[GMAX][2];
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) { ssq[gi][0] = 0.f; ssq[gi][1] = 0.f; }
#pragma unroll
    for (int tile = 0; tile < NT; ++tile) {
      const int r0 = grp * 32 + tile * (PHASE == 1 ? 8 : 16) + g, r1 = r0 + 8;
      float n0 = 0.f, n1 = 0.f;
      if constexpr (PHASE == 2) { if constexpr (NWPF) { n0 = (tile ? nw10 : nw00) * gs; n1 = (tile ? nw11 : nw01) * gs; } else { n0 = normw[r0] * gs; n1 = normw[r1] * gs; } }
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
        const float val[4] = {vv[tile][gi].x, vv[tile][gi].y, vv[tile][gi].z, vv[tile][gi].w};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < m_e) {
            const long long row = static_cast<long long>(pos0 + i) * 4096;
            if constexpr (PHASE == 1) {
              const float s = tok_scale[pair_tok[pos0 + i]];  // v41: pre-expert s_t (1.0 unfused)
              const float gate = val[j] * gs * s, up = val[2 + j] * gs * s;
              if constexpr (R140_FA2_ON)  // r140 (FA2): stage-major, padded rows
                inter[(static_cast<long long>(r0 / (C::XB2 / 2)) * MAXP + pos0 + i) * (C::XROW2 / 2) + r0 % (C::XB2 / 2)] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
              else
                inter[row + r0] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
            } else {
              const __nv_bfloat16 b0 = __float2bfloat16_rn(val[j] * n0);
              const __nv_bfloat16 b1 = __float2bfloat16_rn(val[2 + j] * n1);
              ybuf[row + r0] = b0;
              ybuf[row + r1] = b1;
              const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
              ssq[gi][j] += f0 * f0 + f1 * f1;
            }
          }
        }
      }
    }
    if constexpr (PHASE == 2) {
      // Each pair's 32 columns are written by 8 lanes (same t, g = 0..7): sum the 8 partials (4 values
      // each: 2 tiles x r0/r1) with 3 xors (xor masks preserve lane&3) and atomically add once per pair.
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          float v = i < m_e ? ssq[gi][j] : 0.f;
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          v += __shfl_xor_sync(0xffffffffu, v, 16);
          if (i < m_e && g == 0) atomicAdd(ss + pos0 + i, v);
        }
      }
    }
    // Fence every writing lane, then publish this unit: phase 1 once for the producer's inter copies (it acquires
    // GROUPS of them); phase 2 to each of the slot's tokens (a token has at most one pair per slot), which is ready for
    // the finish once it has GROUPS units from each slot holding one of its pairs.
    __threadfence();
    __syncwarp();
    if constexpr (PHASE == 1) {
      if (lane == 0) atomicAdd(ecount + SLOTS * slot, 1);
    } else {
      if (lane < m_e) atomicAdd(ecount + TOKC + TOKS * pair_tok[pos0 + lane], 1);
    }
    return;
  }
#if PFIN
  float ssp[GMAX][2];
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi) { ssp[gi][0] = 0.f; ssp[gi][1] = 0.f; }
#endif
#pragma unroll 1
  for (int tile = 0; tile < NT; ++tile) {
    const int r0 = grp * 32 + tile * (PHASE == 1 ? 8 : 16) + g, r1 = r0 + 8;
    float n0 = 0.f, n1 = 0.f;
    if constexpr (PHASE == 2) { if constexpr (NWPF) { n0 = (tile ? nw10 : nw00) * gs; n1 = (tile ? nw11 : nw01) * gs; } else { n0 = normw[r0] * gs; n1 = normw[r1] * gs; } }
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) {
      // Start with part zero, then add parts 1, 2, ... exactly as in the consumer epilogue.
      float4 v = src[(tile * GMAX + gi) * 32];
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        const float4 p = src[((r * NT + tile) * GMAX + gi) * 32];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      const float val[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = gi * 8 + 2 * t + j;
        if (i < m_e) {
          const long long row = static_cast<long long>(pos0 + i) * 4096;
          if constexpr (PHASE == 1) {
            const float s = tok_scale[pair_tok[pos0 + i]];  // v41: pre-expert s_t (1.0 unfused)
            const float gate = val[j] * gs * s, up = val[2 + j] * gs * s;
            if constexpr (R140_FA2_ON)  // r140 (FA2): stage-major, padded rows
              inter[(static_cast<long long>(r0 / (C::XB2 / 2)) * MAXP + pos0 + i) * (C::XROW2 / 2) + r0 % (C::XB2 / 2)] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
            else
              inter[row + r0] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          } else {
#if PFIN
            const __nv_bfloat16 b0 = __float2bfloat16_rn(val[j] * n0);
            const __nv_bfloat16 b1 = __float2bfloat16_rn(val[2 + j] * n1);
            ybuf[row + r0] = b0;
            ybuf[row + r1] = b1;
            const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
            ssp[gi][j] += f0 * f0 + f1 * f1;
#endif
          }
        }
      }
    }
  }
#if PFIN
  if constexpr (PHASE == 2) {
    // Each pair's 32 columns are written by 8 lanes (same t, g = 0..7): sum the 8 partials (4 values
    // each: 2 tiles x r0/r1) with 3 xors (xor masks preserve lane&3) and atomically add once per pair.
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = gi * 8 + 2 * t + j;
        float v = i < m_e ? ssp[gi][j] : 0.f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (i < m_e && g == 0) atomicAdd(ss + pos0 + i, v);
      }
    }
  }
#endif
  // No staging reads remain. Release the buffer before the global fence to overlap the next unit.
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_empty[b]);
  // Fence every writing lane, then publish one completion for this unit: phase 1's for the producer's inter copies
  // (it acquires GROUPS of them), phase 2's (r46) towards the finish of the slot's tokens.
  __threadfence();
  __syncwarp();
  if constexpr (PHASE == 1) {
    if (lane == 0) atomicAdd(ecount + SLOTS * slot, 1);
  } else {
    // Each of the slot's tokens (a token has at most one pair per slot) counts this unit: a token is ready for the
    // finish once it has GROUPS units from each slot holding one of its pairs.
    if (lane < m_e) atomicAdd(ecount + TOKC + TOKS * pair_tok[pos0 + lane], 1);
  }
}

template<int STAGES>
__device__ __forceinline__ void advance_ring(int& slot, int& empty_parity) {
  if (++slot == STAGES) { slot = 0; empty_parity ^= 1; }
}

// r106: S is confined to d32 and the DYN v1 template; d1/d16 retain one producer.
template <int GMAX, int SS, bool VIRTUAL>
constexpr bool r106_split() {
  return SS == 1 && ((GMAX == 2 && VIRTUAL) || (DYN && GMAX == 1 && !VIRTUAL));
}

template <int GMAX, int SS, int STAGES, bool FASTSCALE, bool VIRTUAL = false, bool EPI = (EPI_WARP != 0)>
__global__ void __launch_bounds__((Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI) + int(EPI && SEPI2)) * 32, SS == 1 ? FUSED_CPS : 1)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
          const uint8_t* __restrict__ w1, const float* __restrict__ gs1, const uint8_t* __restrict__ w2,
          const float* __restrict__ gs2, const float* __restrict__ normw, __nv_bfloat16* __restrict__ inter,
          __nv_bfloat16* __restrict__ ybuf, int* __restrict__ ecount, __nv_bfloat16* __restrict__ out,
          unsigned long long* __restrict__ counter, int* __restrict__ dyn, float* __restrict__ norm_ss,
          int fuse_norm, float* __restrict__ ss0,
          float* __restrict__ ss1, int M, const int* __restrict__ local_start_ptr, unsigned long long* __restrict__ prof, const unsigned long long* __restrict__ route_ready) {
  static_assert(PFIN, "r46: the per-token finish reads the phase-2 epilogue's per-pair sums of squares");
  const int local_start = *local_start_ptr;
  using C = Cfg<GMAX, SS>;
  constexpr int NC = C::NC, MMAX = C::MMAX, STAGE = C::STAGE, NACC = C::NACC;
  constexpr bool SPLIT = r106_split<GMAX, SS, VIRTUAL>();
  constexpr int P1W = NC + 1 + int(EPI) + int(EPI && SEPI2);
  constexpr int THREADS = (NC + 1 + int(SPLIT) + int(EPI) + int(EPI && SEPI2)) * 32;
  constexpr int CTAS = SS == 1 ? FCTA : NCTA;  // this layout's CTAs (v38)
  constexpr bool EPI2 = EPI && SEPI2;  // r34 dual epilogue
  constexpr unsigned long long ARRIVE = FCTA / CTAS;  // exit arrivals per CTA: every call adds FCTA
  constexpr int NSLOT = VIRTUAL ? NLOCAL * (32 / (GMAX * 8)) : NLOCAL;
  static_assert(NSLOT <= 64, "r46: phase-2 slot counters live at ecount[64..127] of each parity");
  constexpr int NS1 = 16 / SS, NS2 = 8 / SS;  // super-stages per unit, per phase
  // r73: every build pins its offsets per unit (pin_offsets) except FAST=0 at one token (SS 2), where
  // ptxas would go from 87 to 89 registers, past an allocation step.
  constexpr bool PIN_OFFS = FASTSCALE || SS == 1;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  Shared<NSLOT>& sh = *reinterpret_cast<Shared<NSLOT>*>(empty + STAGES);
  uint64_t* epi_full = reinterpret_cast<uint64_t*>(&sh + 1);
  uint64_t* epi_empty = epi_full + 2;
  float* stg = reinterpret_cast<float*>(epi_full + (EPI ? 4 : 0));
  float* red = stg;  // legacy reduction buffer only in EPI=0; no separate red allocation in EPI=1
  float* fin = stg + (EPI ? C::EPI_FLOATS : C::RED_FLOATS);  // per-warp scratch [NC] (unused by the r46 finish)
  int16_t* flatpos = reinterpret_cast<int16_t*>(fin + NC);
  int16_t* pair_tok = flatpos + M * TOPK;
  int8_t* ids_s = reinterpret_cast<int8_t*>(pair_tok + M * TOPK);
  int* uq = reinterpret_cast<int*>(ids_s + M * TOPK);  // DYN unit queue [QD], then qhead, then psel
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + (DYN ? QD : 0));
  int* psel = reinterpret_cast<int*>(const_cast<int*>(qhead) + (DYN ? 1 : 0));
  float* tok_scale = reinterpret_cast<float*>(psel + (PFIN ? 1 : 0));  // v41: per-token s_t [32]
  // r111: the warp index through a shuffle, so that ptxas sees the role branches (warp == NC, ...) as warp-uniform;
  // with tid >> 5 it treats the consumer warps as possibly partial (convergence code around every stage's wait).
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int n_pairs = M * TOPK;
  unsigned long long* tl = prof + 2 * FCTA * 9 * 2;  // OKC_TIMELINE stamps [FCTA][8], after the v7 cycle counters
  // r46 prologue in one round trip per thread: once this call's routing is marked, route_ready = base + FCTA, where
  // base is the call counter at this call's start (every call adds exactly FCTA). The counter stays below that until
  // this CTA arrives (at most FCTA - ARRIVE of this call's arrivals precede it), while the previous call's mark equals
  // base, at or below it. base's parity selects this call's counters and sums; the other parity's, last used by the
  // previous call, are cleared for the next one.
  unsigned long long rr;
#if MOE_SELF_MARK
  // moe_pkg (MoE board): the routing is this call's input, written before the kernel in stream order, so there is no
  // mark to wait for: rr is the value mark_routing_ready would store, the call counter rounded down to FCTA plus FCTA.
  // This CTA reads the counter before its own arrival, so at most FCTA - ARRIVE of this call's arrivals precede the
  // read and the rounding gives the call's base in every CTA, as in the original wait.
  rr = ld_acquire(counter) / FCTA * FCTA + FCTA;
#else
  {
    unsigned long long c;
    do {
      c = ld_relaxed(counter);
      rr = ld_acquire(route_ready);
    } while (rr <= c);
  }
#endif
  const unsigned long long base = rr - FCTA;
  const int par = static_cast<int>((base / FCTA) & 1ULL);
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1 + int(SPLIT));
      mbar_init(&empty[s], FASTSCALE ? NC * 32 : NC);  // r74 (C1): every consumer lane arrives in FAST builds
    }
    if constexpr (EPI) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        mbar_init(&epi_full[b], NC);
        mbar_init(&epi_empty[b], 1);
      }
    }
#if DYN
    *qhead = 0;
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // Phase-1 completions per slot (the producer's phase-2 dependency) and, r46, completed phase-2 units per token (the
  // finish's readiness); see SLOTS / TOKC.
  int* const ecnt = ecount + par * ECNT_PARITY;
  int* const dynp = dyn + par * 2;       // DYN unit claims, per phase
  STAMP(0);
  build_routing<GMAX, THREADS, NSLOT, VIRTUAL>(topk_ids, n_pairs, local_start, sh, flatpos, pair_tok, ids_s);
  STAMP(1);
  // Routing is a completed side-stream predecessor. Only the pooler's
  // activation and norm sums have a programmatic dependency on this launch.
  int pdl_q0 = -1;
  if (fuse_norm) {
    if (warp == NC) {
      const int total = sh.n_touched * GROUPS;
#if DYN
      if (lane == 0) { pdl_q0 = atomicAdd(dynp, 1); uq[0] = pdl_q0 < total ? pdl_q0 : -1; __threadfence_block(); *qhead = 1; }
#else
      // Strided-static CTA b starts with unit b. There is no DYN queue in
      // this build's shared layout; leave the global claim counters at zero.
      pdl_q0 = static_cast<int>(blockIdx.x);
#endif
      __syncwarp();
      pdl_q0 = __shfl_sync(0xffffffffu, pdl_q0, 0);
      if (pdl_q0 < total) {
        const int slot = pdl_q0 >> 7, grp = pdl_q0 & 127;
        const int e = sh.expert[slot], m_e = sh.off[slot + 1] - sh.off[slot];
        const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
        const int rot = KROT ? (grp & (NS1 - 1)) : 0;
        for (int c = 0; c < STAGES; ++c) {
          mbar_wait(&empty[c], 1);
          if (lane == 0) { mbar_expect_tx(&full[c], C::WB + (SPLIT ? 0 : m_e * C::XB1)); bulk_g2s(smem + c * STAGE, src + static_cast<long long>((c + rot) & (NS1 - 1)) * C::WB, C::WB, &full[c]); }
        }
      }
    }
    // The wait carries the producer's write visibility. No X or norm_ss read
    // occurs above it. The async-proxy fence precedes all activation TMA.
    cudaGridDependencySynchronize();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    // r74 (H): the first unit's pre-issued stages take their activation rows now, each lane issuing its row after its
    // own wait and fence, instead of after warp 0's norm_ss read and the __syncthreads below (the producer never reads
    // tok_scale). Same copies, slots and barriers as the producer loop's, which skips them; their expect_tx is armed.
    if constexpr (!SPLIT)
    if (warp == NC && pdl_q0 < sh.n_touched * GROUPS) {
      const int slot = pdl_q0 >> 7, grp = pdl_q0 & 127;
      const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;
      __syncwarp();  // lane 0's expect_tx above precede the copies, as in the producer loop
      if (lane < m_e) {
        const long long my_row = pair_tok[pos0 + lane];
        for (int c = 0; c < STAGES; ++c)
          bulk_g2s(smem + c * STAGE + C::WB + lane * C::XROW1, x + my_row * 4096 + ((c + rot) & (NS1 - 1)) * (C::XB1 / 2),
                   C::XB1, &full[c]);
      }
    }
  }
  // v41: per-token pre-expert scales from the pooler's sums; 1.0 when unfused.
  if (tid < 32) {
    float s = 1.0f;
    if (fuse_norm && tid < M) s = rsqrtf(norm_ss[tid] * (1.f / 4096.f) + 1e-5f);
    tok_scale[tid] = s;
  }
  __syncthreads();
  if (tid == 0) {
    // r46: this CTA's arrival on the call counter, as soon as it has read the pooler's sums (tok_scale): the call's
    // last arrival clears them for the next call. Nobody waits on this counter within a call.
    const unsigned long long old = atomicAdd(counter, ARRIVE);
    if (old + ARRIVE == base + FCTA)
      for (int i = 0; i < 32; ++i) norm_ss[i] = 0.f;
  }
  float* ss = (par ? ss1 : ss0);  // this call's per-pair y^2 accumulator; the other buffer is for the next call
  if (blockIdx.x == 0) {  // the previous call's parity is untouched by this call and stream-ordered before the next
    float* other = (par ? ss0 : ss1);
    int* other_cnt = ecount + (par ^ 1) * ECNT_PARITY;
    for (int i = tid; i < MAXP; i += THREADS) other[i] = 0.f;
    if (tid < 64) other_cnt[SLOTS * tid] = 0;
    if (tid < 32) other_cnt[TOKC + TOKS * tid] = 0;
    if (tid < 2) dyn[(par ^ 1) * 2 + tid] = 0;
  }

  if constexpr (SPLIT) {
    // P1 reads the same publication queue as the consumers; it never claims.
    if (warp == P1W) {
      int it = 0, ring_slot = 0, ring_empty_parity = 1;
#if DYN
      int tail = 0;
#endif
      const int total = sh.n_touched * GROUPS;
      int ready = -1;
      const __nv_bfloat16* xg = inter + 260 * 4096;  // r140 (FX1): x gathered by pair position
      const int* const gdone = ecnt + SLOTS * R140_GDONE;
      const int nch = sh.off[sh.n_touched] * NS1;
      bool xg_ready = false;  // the gather is known complete (then every later phase-1 unit copies from xg)
      (void)gdone; (void)nch;
      {
        constexpr int phase = 1;
#if !DYN
        for (int q = blockIdx.x; q < total; q += CTAS) {
#else
        while (true) {
          int q = 0;
          if (lane == 0) {
            while (*qhead <= tail) {}
            __threadfence_block();
            q = uq[tail % QD];
          }
          __syncwarp();
          q = __shfl_sync(0xffffffffu, q, 0);
          ++tail;
          if (q == (phase == 1 ? -1 : -2)) break;
#endif
          const int slot = q >> 7, grp = q & 127;
          const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
          const int ns = phase == 1 ? NS1 : NS2;
          const int rot = KROT ? (grp & (ns - 1)) : 0;
          const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
          bool xgu = false;  // r140 (FX1e): this unit's phase-1 rows come from xg
          if constexpr (phase == 1 && R140_FX1_ON) {
            if (!xg_ready) {  // one probe per unit, never a wait: lane 0 acquires the count, the proxy fence follows
              int done = 0;
              if (lane == 0) done = ld_acquire_s32(gdone);
              if (__shfl_sync(0xffffffffu, done, 0) >= nch) {
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
                xg_ready = true;
              }
            }
            xgu = xg_ready;
          }
          (void)xgu;
          for (int c = 0; c < ns; ++c, ++it,
               advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
            const int s = ring_slot, kc = (c + rot) & (ns - 1);
            mbar_wait(&empty[s], ring_empty_parity);
            uint8_t* stage = smem + s * STAGE;
            if (lane == 0) {
              mbar_expect_tx(&full[s], m_e * (phase == 1 ? (xgu ? C::XROW1 : C::XB1) : (R140_FA2_ON ? C::XROW2 : C::XB2)));  // r140
            }
            if (phase == 2 && ready != slot) {
              if (lane == 0) {
                while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
              }
              __syncwarp();
              ld_acquire_s32(ecnt + SLOTS * slot);
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              ready = slot;
            }
            __syncwarp();
            if (phase == 1 ? xgu : R140_FA2_ON) {  // r140 (FX1e: xgu, this unit's switch)
              if (lane == 0) {  // r140: the stage's m_e rows in one bulk copy (phase 1 from xg, FX1) (phase 2 from the stage-major inter, FA2)
                if (phase == 1)
                  bulk_g2s(stage + C::WB, xg + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW1 / 2), m_e * C::XROW1, &full[s]);
                else
                  bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
              }
            } else if (lane < m_e) {
              if (phase == 1)
                bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &full[s]);
              else
                bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2), C::XB2, &full[s]);
            }
          }
        }
      }
      {
        constexpr int phase = 2;
#if !DYN
        for (int q = blockIdx.x; q < total; q += CTAS) {
#else
        while (true) {
          int q = 0;
          if (lane == 0) {
            while (*qhead <= tail) {}
            __threadfence_block();
            q = uq[tail % QD];
          }
          __syncwarp();
          q = __shfl_sync(0xffffffffu, q, 0);
          ++tail;
          if (q == (phase == 1 ? -1 : -2)) break;
#endif
          const int slot = q >> 7, grp = q & 127;
          const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
          const int ns = phase == 1 ? NS1 : NS2;
          const int rot = KROT ? (grp & (ns - 1)) : 0;
          const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
          bool xgu = false;  // r140 (FX1e): this unit's phase-1 rows come from xg
          if constexpr (phase == 1 && R140_FX1_ON) {
            if (!xg_ready) {  // one probe per unit, never a wait: lane 0 acquires the count, the proxy fence follows
              int done = 0;
              if (lane == 0) done = ld_acquire_s32(gdone);
              if (__shfl_sync(0xffffffffu, done, 0) >= nch) {
                asm volatile("fence.proxy.async.global;\n" ::: "memory");
                xg_ready = true;
              }
            }
            xgu = xg_ready;
          }
          (void)xgu;
          for (int c = 0; c < ns; ++c, ++it,
               advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
            const int s = ring_slot, kc = (c + rot) & (ns - 1);
            mbar_wait(&empty[s], ring_empty_parity);
            uint8_t* stage = smem + s * STAGE;
            if (lane == 0) {
              mbar_expect_tx(&full[s], m_e * (phase == 1 ? (xgu ? C::XROW1 : C::XB1) : (R140_FA2_ON ? C::XROW2 : C::XB2)));  // r140
            }
            if (phase == 2 && ready != slot) {
              if (lane == 0) {
                while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
              }
              __syncwarp();
              ld_acquire_s32(ecnt + SLOTS * slot);
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
              ready = slot;
            }
            __syncwarp();
            if (phase == 1 ? xgu : R140_FA2_ON) {  // r140 (FX1e: xgu, this unit's switch)
              if (lane == 0) {  // r140: the stage's m_e rows in one bulk copy (phase 1 from xg, FX1) (phase 2 from the stage-major inter, FA2)
                if (phase == 1)
                  bulk_g2s(stage + C::WB, xg + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW1 / 2), m_e * C::XROW1, &full[s]);
                else
                  bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
              }
            } else if (lane < m_e) {
              if (phase == 1)
                bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &full[s]);
              else
                bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2), C::XB2, &full[s]);
            }
          }
        }
      }
      return;
    }
  }

  if (warp == NC) {
    // ---- producer: one super-stage per ring slot
    int it = 0;
    int ring_slot = 0, ring_empty_parity = 1;  // r78 C: continuous across both phases
#if DYN
    const int total = sh.n_touched * GROUPS;
    int head = fuse_norm ? 1 : 0;
    int nxt1 = pdl_q0;
    if (!fuse_norm && lane == 0) {
      nxt1 = atomicAdd(dynp, 1);
      uq[head % QD] = nxt1 < total ? nxt1 : -1;
      __threadfence_block();
      *qhead = head + 1;
      ++head;
    }
    __syncwarp();
    while (true) {
      int q = __shfl_sync(0xffffffffu, nxt1, 0);
      if (q >= total) break;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
      const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
      // r46: K super-stage c of this unit is (c + rot) mod NS1. The units of a slot then read different activation
      // lines at any moment instead of all the same ones; the FP32 sum runs in the rotated order.
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;
      {  // first super-stage, then claim one ahead so the atomic hides under the stream
        const int s = ring_slot;
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(rot) * C::WB, C::WB, &full[s]);
        }
        __syncwarp();
        if constexpr (!SPLIT)
        if (lane < m_e && !(fuse_norm && it < STAGES))  // r74 (H): the prologue issued the pre-issued stages' rows
          bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + rot * (C::XB1 / 2), C::XB1, &full[s]);
        // r78 A: no cross-lane data is consumed here.
        ++it;
        advance_ring<STAGES>(ring_slot, ring_empty_parity);
      }
      if (lane == 0) {
        nxt1 = atomicAdd(dynp, 1);
        uq[head % QD] = nxt1 < total ? nxt1 : -1;
        __threadfence_block();
        *qhead = head + 1;
        ++head;
      }
      // r78 A: lane 0 publishes the queue; the next unit uses shfl_sync.
      for (int c = 1; c < NS1; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS1 - 1);
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s]);
        }
        __syncwarp();
        if constexpr (!SPLIT)
        if (lane < m_e && !(fuse_norm && it < STAGES))  // r74 (H): the prologue issued the pre-issued stages' rows
          bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &full[s]);
      }
    }
    int ready = -1;  // the touched slot whose phase-1 units are known complete
    int nxt2 = 0;
    if (lane == 0) {
      nxt2 = atomicAdd(dynp + 1, 1);
      uq[head % QD] = nxt2 < total ? nxt2 : -2;
      __threadfence_block();
      *qhead = head + 1;
      ++head;
    }
    __syncwarp();
    while (true) {
      int q = __shfl_sync(0xffffffffu, nxt2, 0);
      if (q >= total) break;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w2 + (static_cast<long long>(e) * GROUPS + grp) * 8 * WBLOCK;
      const int rot = KROT ? (grp & (NS2 - 1)) : 0;  // r46: as in phase 1
      {  // first super-stage (weights have no phase-1 dependency; inter waits for ecount below)
        const int s = ring_slot;
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(rot) * C::WB, C::WB, &full[s]);
        }
        if constexpr (!SPLIT)
        if (ready != slot) {
          if (lane == 0) {
            while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
          }
          __syncwarp();
          ld_acquire_s32(ecnt + SLOTS * slot);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          ready = slot;
        }
        __syncwarp();
        if constexpr (!SPLIT && R140_FA2_ON) {
          if (lane == 0)  // r140 (FA2): the stage's m_e rows in one bulk copy
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(rot) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + rot * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
        // r78 A: no cross-lane data is consumed here.
        ++it;
        advance_ring<STAGES>(ring_slot, ring_empty_parity);
      }
      if (lane == 0) {
        nxt2 = atomicAdd(dynp + 1, 1);
        uq[head % QD] = nxt2 < total ? nxt2 : -2;
        __threadfence_block();
        *qhead = head + 1;
        ++head;
      }
      // r78 A: lane 0 publishes the queue; the next unit uses shfl_sync.
      for (int c = 1; c < NS2; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS2 - 1);
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s]);
        }
        __syncwarp();
        if constexpr (!SPLIT && R140_FA2_ON) {
          if (lane == 0)  // r140 (FA2): the stage's m_e rows in one bulk copy
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
      }
    }
    return;
#else
    const int total = sh.n_touched * GROUPS;  // r34 strided static
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w1 + (static_cast<long long>(e) * GROUPS + grp) * 16 * WBLOCK;
      const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
      const int rot = KROT ? (grp & (NS1 - 1)) : 0;  // r46: rotated K order, as in the DYN producer
      for (int c = 0; c < NS1; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS1 - 1);
        if (!(fuse_norm && it < STAGES)) mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0 && !(fuse_norm && it < STAGES)) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * C::XB1));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s]);
        }
        __syncwarp();
        if constexpr (!SPLIT)
        if (lane < m_e && !(fuse_norm && it < STAGES))  // r74 (H): the prologue issued the pre-issued stages' rows
          bulk_g2s(stage + C::WB + lane * C::XROW1, x + my_row * 4096 + kc * (C::XB1 / 2), C::XB1, &full[s]);
      }
    }
    int ready = -1;  // the touched slot whose phase-1 units are known complete
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const uint8_t* src = w2 + (static_cast<long long>(e) * GROUPS + grp) * 8 * WBLOCK;
      const int rot = KROT ? (grp & (NS2 - 1)) : 0;  // r46: rotated K order
      for (int c = 0; c < NS2; ++c, ++it, advance_ring<STAGES>(ring_slot, ring_empty_parity)) {
        const int s = ring_slot, kc = (c + rot) & (NS2 - 1);
        mbar_wait(&empty[s], ring_empty_parity);
        uint8_t* stage = smem + s * STAGE;
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB + (SPLIT ? 0 : m_e * (R140_FA2_ON ? C::XROW2 : C::XB2)));
          bulk_g2s(stage, src + static_cast<long long>(kc) * C::WB, C::WB, &full[s]);  // no dependency on phase 1
        }
        if constexpr (!SPLIT)
        if (ready != slot) {
          // All GROUPS phase-1 units of this slot are done, so its inter rows are written. Each lane that
          // issues copies acquires that, and a proxy fence makes it visible to the copies (the async proxy).
          if (lane == 0) {
            while (ld_acquire_s32(ecnt + SLOTS * slot) < GROUPS) __nanosleep(64);
          }
          __syncwarp();
          ld_acquire_s32(ecnt + SLOTS * slot);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          ready = slot;
        }
        __syncwarp();
        if constexpr (!SPLIT && R140_FA2_ON) {
          if (lane == 0)  // r140 (FA2): the stage's m_e rows in one bulk copy
            bulk_g2s(stage + C::WB, inter + (static_cast<long long>(kc) * MAXP + pos0) * (C::XROW2 / 2), m_e * C::XROW2, &full[s]);
        } else if constexpr (!SPLIT) {
          if (lane < m_e)
            bulk_g2s(stage + C::WB + lane * C::XROW2, inter + static_cast<long long>(pos0 + lane) * 4096 + kc * (C::XB2 / 2),
                     C::XB2, &full[s]);
        }
      }
    }
    return;
#endif
  }

  if constexpr (EPI) {
    if (warp == NC + 1) {
      int unit = 0;  // continuous through both phases, including a possibly odd phase-1 range length
      if constexpr (R140_FX1_ON) {
        // r140 (FX1, epilogue-warp gather): chunk (kc, pos) = the 512 B of token pair_tok[pos]'s row that phase-1 stage kc
        // reads, stored at xg + ((kc * MAXP + pos) * XROW1 / 2). Each CTA's epilogue warp claims GB chunks at a time
        // (only resident CTAs claim, so nothing waits on a CTA that is not resident), loads them, stores them, fences
        // every lane (the publication of epilogue_unit) and adds them to the done count. Nobody waits on this count:
        // P1 switches to xg at the first phase-1 unit that starts after the count reached nch.
        constexpr int GB = 4;
        const int npos = sh.off[sh.n_touched], nch = npos * NS1;
        int* const gclaim = ecnt + SLOTS * R140_GCLAIM;
        int* const gdone = ecnt + SLOTS * R140_GDONE;
        __nv_bfloat16* xgw = inter + 260 * 4096;
        while (true) {
          int base = 0;
          if (lane == 0) base = atomicAdd(gclaim, GB);
          base = __shfl_sync(0xffffffffu, base, 0);
          if (base >= nch) break;
          const int n = min(GB, nch - base);
          uint4 v[GB];
#pragma unroll
          for (int k = 0; k < GB; ++k) {
            if (k < n) {
              const int ch = base + k, kc = ch / npos, pos = ch - kc * npos;
              v[k] = reinterpret_cast<const uint4*>(x + static_cast<long long>(pair_tok[pos]) * 4096 + kc * (C::XB1 / 2))[lane];
            }
          }
#pragma unroll
          for (int k = 0; k < GB; ++k) {
            if (k < n) {
              const int ch = base + k, kc = ch / npos, pos = ch - kc * npos;
              reinterpret_cast<uint4*>(xgw + (static_cast<long long>(kc) * MAXP + pos) * (C::XROW1 / 2))[lane] = v[k];
            }
          }
          __threadfence();
          __syncwarp();
          if (lane == 0) atomicAdd(gdone, n);
        }
      }
#if DYN
      int tail = 0, qe = 0;
      qe = r111_poll(qhead, uq, tail);  // r111
      while (qe != -1) {
        ++tail;
        if (M > 1 || (unit & 1) == 0 || !EPI2)  // r34 dual epilogue: M==1 splits evens/odds
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        qe = r111_poll(qhead, uq, tail);  // r111
      }
      ++tail;  // skip -1
      qe = r111_poll(qhead, uq, tail);  // r111
      while (qe != -2) {
        ++tail;
        if (M > 1 || (unit & 1) == 0 || !EPI2)  // r34 dual epilogue: M==1 splits evens/odds
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        qe = r111_poll(qhead, uq, tail);  // r111
      }
#else
      const int total = sh.n_touched * GROUPS;  // r34 strided static
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if (M > 1 || (unit & 1) == 0 || !EPI2)  // r34 dual epilogue: M==1 splits evens/odds
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if (M > 1 || (unit & 1) == 0 || !EPI2)  // r34 dual epilogue: M==1 splits evens/odds
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
#endif
      // r46: no barrier B. Every unit's stores were fenced and published (ecount) in epilogue_unit.
      return;
    }
  }

  if constexpr (EPI2) {
    if (warp == NC + 2) {  // r34 dual epilogue: the odd units (evens go to warp NC+1)
      if (M > 1) return;  // single epilogue past decode 1 (dual overhead exceeds its saving there)
      int unit = 0;
#if DYN
      int tail = 0, qe = 0;
      if (lane == 0) {
        while (*qhead <= tail) {}
        __threadfence_block();
        qe = uq[tail % QD];
      }
      __syncwarp();
      qe = __shfl_sync(0xffffffffu, qe, 0);
      while (qe != -1) {
        ++tail;
        if ((unit & 1) == 1)
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        if (lane == 0) {
          while (*qhead <= tail) {}
          __threadfence_block();
          qe = uq[tail % QD];
        }
        __syncwarp();
        qe = __shfl_sync(0xffffffffu, qe, 0);
      }
      ++tail;  // skip -1
      if (lane == 0) {
        while (*qhead <= tail) {}
        __threadfence_block();
        qe = uq[tail % QD];
      }
      __syncwarp();
      qe = __shfl_sync(0xffffffffu, qe, 0);
      while (qe != -2) {
        ++tail;
        if ((unit & 1) == 1)
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, qe, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
        ++unit;
        if (lane == 0) {
          while (*qhead <= tail) {}
          __threadfence_block();
          qe = uq[tail % QD];
        }
        __syncwarp();
        qe = __shfl_sync(0xffffffffu, qe, 0);
      }
#else
      const int total = sh.n_touched * GROUPS;
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if ((unit & 1) == 1)
          epilogue_unit<1, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
      for (int q = blockIdx.x; q < total; q += CTAS, ++unit)
        if ((unit & 1) == 1)
          epilogue_unit<2, GMAX, SS, FASTSCALE>(stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss,
                                     pair_tok, tok_scale);
#endif
      return;
    }
  }

  // ---- consumers: warp w works in sub-block w / 8 of each super-stage
  const int g = lane >> 2, t = lane & 3;
  const int sub = warp >> 3, w8 = warp & 7;
  float acc[GMAX][NACC][4];
  int rslot = 0;  // ring slot and parity (`slot` is the unit's touched-expert index below)
  uint32_t rpar = 0;
  int epi_unit = 0;
#if DYN
  int ctail1 = 0;
#endif
  // Phase 1: a unit is 4 tiles; a tile's K is split over 2 * SS warps (part = sub * 2 + residue).
  {
    const int tile = w8 & 3, res = w8 >> 2, widx = res * 4 + tile, part = sub * 2 + res;
    const int woff = sub * WBLOCK + widx * 1024 + lane * (BANKS ? 16 : 32), soff = sub * WBLOCK + 8192 + widx * 128 + lane * 4;
    const int xoff = C::WB + part * 256 + t * (BANKS >= 2 ? 32 : 64) + g * C::XROW1;
    // r74 (B + F): this lane's shared-window addresses in ring slot 0, pinned once per phase (r73's pin)
    int fw = static_cast<int>(smem_u32(smem)) + woff, fs = static_cast<int>(smem_u32(smem)) + soff,
        fx = static_cast<int>(smem_u32(smem)) + xoff;
    if constexpr (PIN_OFFS) pin_offsets(fw, fs, fx);
#if DYN
    int q1 = 0;
    q1 = r111_poll(qhead, uq, ctail1);  // r111
    while (q1 != -1) {
      ++ctail1;
      const int q = q1;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#else
    const int total = sh.n_touched * GROUPS;  // r34 strided static
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#endif
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int a = 0; a < NACC; ++a) acc[gi][a][0] = acc[gi][a][1] = acc[gi][a][2] = acc[gi][a][3] = 0.f;
      consume_unit_g<GMAX, FASTSCALE, NACC, NS1, STAGES, STAGE, R111_REV && SS == 1 && FASTSCALE>(groups, full, empty,
                                                                rslot, rpar, fw, fs, fx, C::XROW1, lane, acc);  // r111
      float tot[GMAX][4];
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int a = 0; a < NACC; ++a) v += acc[gi][a][k];
          tot[gi][k] = v;
        }
      if constexpr (EPI) {
        publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      } else {
        if (part > 0) {
          float* buf = red + (((part - 1) * 4 + tile) * 32 + lane) * (GMAX * 4);
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
            for (int k = 0; k < 4; ++k) buf[gi * 4 + k] = tot[gi][k];
        }
        consumers_sync<NC>();
        if (part == 0) {
#pragma unroll
          for (int r = 1; r < C::PARTS1; ++r) {
            const float* buf = red + (((r - 1) * 4 + tile) * 32 + lane) * (GMAX * 4);
#pragma unroll
            for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
              for (int k = 0; k < 4; ++k) tot[gi][k] += buf[gi * 4 + k];
          }
          const float gs = gs1[e] * 9.223372036854775808e18f;  // undo the 2^-63 folded into the scales
          const int col = grp * 32 + tile * 8 + g;  // pair-row: row g is its gate, row g + 8 its up
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int i = gi * 8 + 2 * t + j;
              if (i < m_e) {
                const float s = tok_scale[pair_tok[pos0 + i]];  // v41: pre-expert s_t (1.0 unfused)
                const float gate = tot[gi][j] * gs * s, up = tot[gi][2 + j] * gs * s;
                inter[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
              }
            }
        }
        consumers_sync<NC>();
        if (tid == 0) {  // this unit's inter columns are written
          __threadfence();
          atomicAdd(ecnt + SLOTS * slot, 1);
        }
      }
#if DYN
      q1 = r111_poll(qhead, uq, ctail1);  // r111
    }
    ++ctail1;  // skip -1
#else
    }
#endif
  }
  STAMP(2);
  STAMP(3);
  // Phase 2: a unit is 2 tiles; a tile's K is split over 4 * SS warps (part = sub * 4 + residue).
  {
    const int tile = w8 & 1, res = w8 >> 1, widx = res * 2 + tile, part = sub * 4 + res;
    const int woff = sub * WBLOCK + widx * 1024 + lane * (BANKS ? 16 : 32), soff = sub * WBLOCK + 8192 + widx * 128 + lane * 4;
    const int xoff = C::WB + part * 256 + t * (BANKS >= 2 ? 32 : 64) + g * C::XROW2;
    // r74 (B + F): this lane's shared-window addresses in ring slot 0, pinned once per phase (r73's pin)
    int fw = static_cast<int>(smem_u32(smem)) + woff, fs = static_cast<int>(smem_u32(smem)) + soff,
        fx = static_cast<int>(smem_u32(smem)) + xoff;
    if constexpr (PIN_OFFS) pin_offsets(fw, fs, fx);
#if DYN
    int ctail2 = ctail1, q2 = 0;
    q2 = r111_poll(qhead, uq, ctail2);  // r111
    while (q2 != -2) {
      ++ctail2;
      const int q = q2;
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#else
    const int total = sh.n_touched * GROUPS;  // r34 strided static
    for (int q = blockIdx.x; q < total; q += CTAS) {
      const int slot = q >> 7, grp = q & 127;
      const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int groups = (m_e + 7) >> 3;
#endif
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int a = 0; a < NACC; ++a) acc[gi][a][0] = acc[gi][a][1] = acc[gi][a][2] = acc[gi][a][3] = 0.f;
      consume_unit_g<GMAX, FASTSCALE, NACC, NS2, STAGES, STAGE, R111_REV && SS == 1 && FASTSCALE>(groups, full, empty,
                                                                rslot, rpar, fw, fs, fx, C::XROW2, lane, acc);  // r111
      float tot[GMAX][4];
#pragma unroll
      for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v = 0.f;
#pragma unroll
          for (int a = 0; a < NACC; ++a) v += acc[gi][a][k];
          tot[gi][k] = v;
        }
      if constexpr (EPI) {
        publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      } else {
        if (part > 0) {
          float* buf = red + (((part - 1) * 2 + tile) * 32 + lane) * (GMAX * 4);
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
            for (int k = 0; k < 4; ++k) buf[gi * 4 + k] = tot[gi][k];
        }
        consumers_sync<NC>();
        if (part == 0) {
#pragma unroll
          for (int r = 1; r < C::PARTS2; ++r) {
            const float* buf = red + (((r - 1) * 2 + tile) * 32 + lane) * (GMAX * 4);
#pragma unroll
            for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
              for (int k = 0; k < 4; ++k) tot[gi][k] += buf[gi * 4 + k];
          }
          const float gs = gs2[e] * 9.223372036854775808e18f;
          const int r0 = grp * 32 + tile * 16 + g, r1 = r0 + 8;
          const float n0 = normw[r0] * gs, n1 = normw[r1] * gs;
          float ssp0[GMAX][2];
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi) { ssp0[gi][0] = 0.f; ssp0[gi][1] = 0.f; }
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int i = gi * 8 + 2 * t + j;
              if (i < m_e) {
                const __nv_bfloat16 b0 = __float2bfloat16_rn(tot[gi][j] * n0);
                const __nv_bfloat16 b1 = __float2bfloat16_rn(tot[gi][2 + j] * n1);
                ybuf[static_cast<long long>(pos0 + i) * 4096 + r0] = b0;
                ybuf[static_cast<long long>(pos0 + i) * 4096 + r1] = b1;
                const float f0 = __bfloat162float(b0), f1 = __bfloat162float(b1);
                ssp0[gi][j] += f0 * f0 + f1 * f1;
              }
            }
          // This warp's tile is 16 of the unit's 32 columns; the sibling part-0 warp adds the other 16.
#pragma unroll
          for (int gi = 0; gi < GMAX; ++gi) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int i = gi * 8 + 2 * t + j;
              float v = i < m_e ? ssp0[gi][j] : 0.f;
              v += __shfl_xor_sync(0xffffffffu, v, 4);
              v += __shfl_xor_sync(0xffffffffu, v, 8);
              v += __shfl_xor_sync(0xffffffffu, v, 16);
              if (i < m_e && g == 0) atomicAdd(ss + pos0 + i, v);
            }
          }
          __threadfence();
        }
        consumers_sync<NC>();
        if (tid < m_e) atomicAdd(ecnt + TOKC + TOKS * pair_tok[pos0 + tid], 1);  // r46: this unit's y and sums are written
      }
#if DYN
      q2 = r111_poll(qhead, uq, ctail2);  // r111
    }
#else
    }
#endif
  }
  STAMP(4);
#if PDL_TRIG == 0
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
  // ---- finish (r46): no grid barrier. Item (token, column block) waits only until every slot holding one of its
  // token's local pairs has completed phase 2 (the token's counter at TOKC + TOKS * token counts their units), then
  // out = sum over those pairs, in pair order, of weight * rsqrt(mean(y^2) + eps) * y: the same expression and order as
  // v55b's parallel finish. Each consumer thread takes CPT adjacent columns, two once M * 4096 columns outnumber the
  // grid's consumer threads, so that every CTA has at most one item.
  {
    const int cpt = M * 4096 > CTAS * NC * 32 ? 2 : 1;
    const int fc = NC * 32 * cpt, ncb = 4096 / fc;
    const int nitems = M * ncb;
    for (int item = blockIdx.x; item < nitems; item += CTAS) {
      const int tok = item / ncb, col = (item - tok * ncb) * fc + tid * cpt;
      int nloc = 0;
#pragma unroll
      for (int s = 0; s < TOPK; ++s) nloc += flatpos[tok * TOPK + s] >= 0;
      // One poller per CTA (with backoff), then every reading thread acquires the final count itself.
      if (nloc > 0) {
        const int* cnt = ecnt + TOKC + TOKS * tok;
        if (tid == 0) {
          while (ld_acquire_s32(cnt) < nloc * GROUPS) __nanosleep(64);
        }
        consumers_sync<NC>();
        ld_acquire_s32(cnt);
      }
      if (cpt == 1) {
        float accv = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = __ldcg(topk_w + p) * rsqrtf(__ldcg(ss + pos) * (1.f / 4096.f) + 1e-8f);
          const float yv = __bfloat162float(__ldcg(ybuf + static_cast<long long>(pos) * 4096 + col));
          accv += sc * yv;
        }
        out[static_cast<long long>(tok) * 4096 + col] = __float2bfloat16_rn(accv);
      } else {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = __ldcg(topk_w + p) * rsqrtf(__ldcg(ss + pos) * (1.f / 4096.f) + 1e-8f);
          const float2 yv = __bfloat1622float2(
              __ldcg(reinterpret_cast<const __nv_bfloat162*>(ybuf + static_cast<long long>(pos) * 4096 + col)));
          a0 += sc * yv.x;
          a1 += sc * yv.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<long long>(tok) * 4096 + col) = __floats2bfloat162_rn(a0, a1);
      }
    }
  }
  STAMP(5);
  STAMP(6);
}

template <int GMAX, int SS, int STAGES, bool VIRTUAL = false, bool EPI = (EPI_WARP != 0)>
size_t fused_smem(int M) {
  using C = Cfg<GMAX, SS>;
  constexpr int NSLOT = VIRTUAL ? NLOCAL * (32 / (GMAX * 8)) : NLOCAL;
  return STAGES * C::STAGE + (2 * STAGES + (EPI ? 4 : 0)) * sizeof(uint64_t) + sizeof(Shared<NSLOT>) +
         ((EPI ? C::EPI_FLOATS : C::RED_FLOATS) + C::NC) * sizeof(float) +
         2 * static_cast<size_t>(M) * TOPK * sizeof(int16_t) + static_cast<size_t>(M) * TOPK +
         (DYN ? QD * sizeof(int) + sizeof(int) : 0) + (PFIN ? sizeof(int) : 0) + 32 * sizeof(float);
}

template <int GMAX, int SS, int STAGES, bool FAST, bool VIRTUAL = false>
void launch_fused(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
                  const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
                  torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& ecount, torch::Tensor& out, torch::Tensor& counter,
                  torch::Tensor& dyn, torch::Tensor& norm_ss, int fuse_norm, torch::Tensor& ss0, torch::Tensor& ss1, torch::Tensor& prof, const int* local_start, const unsigned long long* route_ready) {
  const int M = x.size(0);
  auto k = moe_fused<GMAX, SS, STAGES, FAST, VIRTUAL>;
  const size_t sm = fused_smem<GMAX, SS, STAGES, VIRTUAL>(M);
  TORCH_CHECK(sm <= static_cast<size_t>((228 / (SS == 1 ? FUSED_CPS : 1) - 1) * 1024), "fused shared memory exceeds the per-CTA budget");
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  constexpr int CTAS = SS == 1 ? FCTA : NCTA;
  if constexpr (SS == 1 && FUSED_CPS > 1) {  // barrier B spins on every CTA: all CTAS of them must be resident at once
    static int checked = 0;
    if (!checked) {
      int per_sm = 0, sms = 0, dev = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, (Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI_WARP != 0) + int(EPI_WARP != 0 && SEPI2)) * 32, sm);
      TORCH_CHECK(per_sm * sms >= CTAS, "fused kernel: ", per_sm, " CTAs per SM x ", sms, " SMs < ", CTAS);
      checked = 1;
    }
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = CTAS; cfg.blockDim = (Cfg<GMAX, SS>::NC + 1 + int(r106_split<GMAX, SS, VIRTUAL>()) + int(EPI_WARP != 0) + int(EPI_WARP != 0 && SEPI2)) * 32;
  cfg.dynamicSmemBytes = sm; cfg.stream = at::cuda::getCurrentCUDAStream();
  if (fuse_norm) { cfg.attrs = &attr; cfg.numAttrs = 1; }
  auto launch_error = cudaLaunchKernelEx(&cfg, k,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), topk_w.data_ptr<float>(),
      w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), normw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()),
      ecount.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<unsigned long long*>(counter.data_ptr()), dyn.data_ptr<int>(),
      norm_ss.data_ptr<float>(), fuse_norm,
      ss0.data_ptr<float>(), ss1.data_ptr<float>(), M, local_start,
      reinterpret_cast<unsigned long long*>(prof.data_ptr()), route_ready);
  TORCH_CHECK(launch_error == cudaSuccess, cudaGetErrorString(launch_error));
}

template <bool FAST>
void dispatch(int M, const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
              const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
              torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& ecount, torch::Tensor& out, torch::Tensor& counter,
              torch::Tensor& dyn, torch::Tensor& norm_ss, int fuse_norm, torch::Tensor& ss0, torch::Tensor& ss1, torch::Tensor& prof, const int* local_start, const unsigned long long* route_ready) {
  TORCH_CHECK(M <= 32, "fused path supports at most 32 tokens");
  if (M == 1)  // one token touches 1-2 experts: too few units for 256 CTAs (v38)
    launch_fused<1, 2, FST0, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else if (M <= 8)
    launch_fused<1, FSS, FST1, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else if (M <= 16)
    // Double staging would exceed 227 KB with four ring slots; fallback keeps v23b's four slots.
    launch_fused<2, FSS, FST2, FAST>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
  else {
#if FUSED32_GMAX == 1
#else
    launch_fused<2, FSS, FST2, FAST, true>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, fuse_norm, ss0, ss1, prof, local_start, route_ready);
#endif
  }
}


__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem_dst)), "l"(gmem_src) : "memory");
}
// Arrive on the barrier once all of this thread's earlier cp.async copies have landed (the barrier's expected
// count includes these arrivals: noinc).
__device__ __forceinline__ void cp_async_arrive_noinc(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}

// ---------------------------------------------------------------- the large-batch path (M > 16)
// Four launches: lg_route (one CTA) builds the routing and both GEMMs' work splits in global memory;
// lg_gemm<1> computes inter = silu(x W_gate^T) * (x W_up^T) and lg_gemm<2> computes
// y = (inter W2^T) * (1 + post_norm_w), each over units of (token block, 256-row block); lg_finish sums each
// token's local pairs. A unit streams its 256 rows x 4096 K of NVFP4 weights once, in 32 chunks of 128 K
// (18 KB), while all of its tokens (a token block: up to 96, 12 groups of 8) sit in shared memory. Each
// consumer warp owns 32 rows (two mma A tiles) over the whole K, so a dequantized weight fragment serves every
// token group of the block and one 16-byte shared load (two k16 steps of one group) feeds 4 MMAs. No
// reduction across warps; experts with more than 96 tokens are split into balanced token blocks.
//
// The producer warp moves a chunk's weights with one bulk copy (prepare() lays each unit's chunk out as one
// contiguous 18 KB block) and its activations with 16-byte cp.async copies, two whole token rows per warp
// instruction; each lane's cp.async completion arrives on the slot's barrier (cp.async.mbarrier.arrive.noinc).
// One small bulk copy per token row cost ~40% of the run in an experiment (kernels/x_sweep.sh, v11x).
// A 9-warp CTA is allocated registers as 3 warpgroups, 168 per thread: 12 groups fit, 16 spilled.

#ifndef LG_V33
#define LG_V33 1
#endif
#ifndef LG_HOT_MODE
#define LG_HOT_MODE 1
#endif
#ifndef LG_HOT_MIN_G
#define LG_HOT_MIN_G 2
#endif
#ifndef LG_BIG_BLOCK
#define LG_BIG_BLOCK 1
#endif
#ifndef LG_HOT_RATE
#define LG_HOT_RATE 125
#endif
#ifndef LG_WG_DEPTH
#define LG_WG_DEPTH 2
#endif
#ifndef LG_WG_CHUNK_BATCH
#define LG_WG_CHUNK_BATCH 2
#endif
#ifndef LG_PRMT
#define LG_PRMT 0
#endif
#ifndef LG_DESC_INC
#define LG_DESC_INC 0
#endif
#ifndef LG_DEPTH_SMALL
#define LG_DEPTH_SMALL 0
#endif
#ifndef LG_DEPTH_SMALL_G
#define LG_DEPTH_SMALL_G 6
#endif
#ifndef LG_NODRAIN
#define LG_NODRAIN 0
#endif
#ifndef LG_H2_RELEASE
#define LG_H2_RELEASE 0
#endif
#ifndef LG_HOT_WSCALE
#define LG_HOT_WSCALE 100
#endif
#if LG_HOT_WSCALE == 100
#define LG_HOT_UNIT_COST(g) (660 + 30 * (g))
#endif
#ifndef CC_REFILL_FIRST
#define CC_REFILL_FIRST 0
#endif
#ifndef LG_INGATHER
#define LG_INGATHER 0
#endif
#ifndef LG_GATHER_FP
#define LG_GATHER_FP 0
#endif
#ifndef LG_DESC64
#define LG_DESC64 0
#endif
#if LG_INGATHER
#else
#define LG_GATHER_PARAMS
#endif
#ifndef LG_COLD_PRUNE
#define LG_COLD_PRUNE 1
#endif
#define LG_WG (LG_HOT_MODE != 0)
#ifndef LG_V33_TMA
#define LG_V33_TMA 1
#endif
#ifndef LG_V33_TMA_MIN_G
#define LG_V33_TMA_MIN_G 4
#endif
#ifndef LG_V33_T4_G
#define LG_V33_T4_G 0
#endif
#ifndef LG_DYN
#define LG_DYN 1
#endif
#ifndef LG_ROWS
#define LG_ROWS 256
#endif
#ifndef LG_SPLIT_G
#define LG_SPLIT_G 0
#endif
static_assert(LG_ROWS == 128 || LG_ROWS == 256, "large rows must be 128 or 256");
constexpr int LG_UNIT_ROWS = LG_DYN ? LG_ROWS : 256;
constexpr bool LG_SPLIT = LG_DYN && LG_ROWS == 256 && LG_SPLIT_G > 0;
constexpr bool LG_V33_ON = LG_V33 && LG_UNIT_ROWS == 256 && !LG_SPLIT;
constexpr int LG_NC = LG_UNIT_ROWS / 32, LG_THREADS = (LG_NC + 1) * 32;
constexpr int LG_GMAX = 12, LG_TOK = LG_GMAX * 8;    // tokens per block
constexpr int LG_W = LG_UNIT_ROWS * 72;             // words followed by their lossless scale bytes
constexpr int LG_XROW = 272;                         // a token row: 128 K x 2 B + 16 B of padding
constexpr int LG_SLOT = LG_W + LG_TOK * LG_XROW;     // 44544
constexpr int LG_STAGES = 5;
constexpr int LG_CHUNKS = 32;
#ifndef LG_LATE_CLAIM
#define LG_LATE_CLAIM 8 // R151 K2: late hot claim (claim at c_end-8; bit-identical)
#endif
constexpr int LG_MAXCTA = 160;
constexpr int LG_MAXBLK = 4 * NLOCAL;                // up to 4 token blocks per expert (M <= 384)
constexpr int LG_QD = 4;                            // at most three live queue entries; see lg_gemm
constexpr int LG_SMEM = LG_STAGES * LG_SLOT + 2 * LG_STAGES * sizeof(uint64_t)
                      + (LG_DYN ? (LG_QD + 1) * sizeof(int) : 0);
// Unit cost in the work split, in 8-token groups: a fixed part (the unit's weight unpacking and pipeline) plus its
// groups' MMA work. Fitted to per-CTA consumer cycles of v13 (kernels/lg_prof.py on v13t): 25-30 kcycles per unit plus
// 5-8 kcycles per group, at bs 33, 128 and 256, in both GEMMs. The old max(6, groups) charged nothing for groups 1-6
// and left the CTAs holding hot experts' units at 2x the median.
#ifndef OKC_COST_BASE
#define OKC_COST_BASE 2  // swept 1, 2, 3, 4, 6 on the H100 (kernels/base_sweep.sh): 2 is best at bs 128 and 256
#endif
constexpr int LG_COST_BASE = OKC_COST_BASE;


// r32: phase-specific allocation based on measured per-unit service costs.
// Hot RS-WGMMA has a large fixed cost, and a partial CTA wave costs a full wave.
// Cold persistent CTAs distribute heterogeneous row units dynamically.
#ifndef LG_POOL_MODEL
#define LG_POOL_MODEL 1
#endif

constexpr int LG_HOT_GMAX = LG_BIG_BLOCK ? 13 : 12;
constexpr int LG_HOT_SLOT = LG_W + LG_HOT_GMAX * 8 * 256;
constexpr int LG_HOT_SMEM = LG_STAGES * LG_HOT_SLOT + 2 * LG_STAGES * sizeof(uint64_t)
                         + (LG_QD + 1) * sizeof(int);
// r179: at most LG_KH_MAX split units per call; a half's FP32 sums: 2 tiles x 3 groups x 128 threads x float4.
#ifndef CC_CTAS
#define CC_CTAS 4
#endif
constexpr int LG_KH_MAX = 264, LG_KH_SLOT4 = 768;
struct LgTab {
  int cold_done[LG_MAXBLK];
  int hot_blocks, hot_claim[2], hot_ctas, cold_ctas;
  int phase_hot_ctas[2], phase_cold_ctas[2];
  int hot_min_g, elastic_phase2;
  int n_blocks;
  int blk_e[LG_MAXBLK], blk_pos0[LG_MAXBLK], blk_ntok[LG_MAXBLK];
  int range[2][LG_MAXCTA + 1];
  int order[LG_MAXBLK];                             // stable descending actual MMA bucket
  int claim[2];                                    // reset by the stream-ordered routing kernel
  int n_pairs, nunits[2], unit_end[2][LG_MAXBLK];
  int done[2][LG_SPLIT ? LG_MAXBLK * 32 * 8 : 1];  // one completion per original unit and consumer warp
};
// r179 v2: the K-half workspace (moe_large's `partial`, persistent): S at int 0, a ticket per split unit from int 64,
// a split unit's two halves of FP32 sums (12 KB each) from byte 4096.
constexpr int LG_KH_TICKET = 64, LG_KH_PART_BYTE = 4096;
constexpr long long LG_KH_BUF_BYTES = LG_KH_PART_BYTE + 16LL * LG_KH_MAX * 2 * LG_KH_SLOT4;

// r179: S, the chord phase-2 units that run as two K-halves (lg_gemm_chord): (kh & 255) eighths of the class's
// phase-2 workers, at most LG_KH_MAX. kh bits 8-9 pick the gate: 0 lg_route's estimate (ct * cold_bw_factor > ht at
// split h, phase-2 rows), 1 none, 2 the estimate under the pool model only; kh >> 16, when set, is S itself (tests).
__device__ __forceinline__ int lg_kh_units(int kh, bool pool, int hot, int hw, int cw, int h, int ncta, int workers,
                                           float cold_bw_factor) {
  const int gate = (kh >> 8) & 3;
  if (gate == 0 || (gate == 2 && pool)) {
    const float ht = hot && h ? __fdividef(float(((hot * 16 + h - 1) / h) * hw), float(hot)) : 0.f;
    const float ct = ncta > h ? __fdividef(float(16 * cw), float(ncta - h)) : 0.f;
    if (!(ct * cold_bw_factor > ht)) return 0;
  }
  return min((kh >> 16) ? (kh >> 16) : workers * (kh & 255) / 8, LG_KH_MAX);
}

// The queue payload is published before its head; each consumer leader acquires before reading the payload.
__device__ __forceinline__ void lg_publish_head(volatile int* p, int head) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(smem_u32(const_cast<int*>(p))), "r"(head) : "memory");
}
__device__ __forceinline__ int lg_acquire_head(volatile int* p) {
  int head;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(head) : "r"(smem_u32(const_cast<int*>(p))) : "memory");
  return head;
}

// The token groups a unit's consumers actually multiply (lg_gemm's dispatch).
__device__ __forceinline__ int lg_bucket(int groups) {
  return groups <= 4 ? groups : groups <= 6 ? 6 : groups <= 8 ? 8 : 12;
}

__device__ __forceinline__ int lg_cost(int ntok) {
  const int groups = (ntok + 7) >> 3;
  return LG_COST_BASE + lg_bucket(groups);
}

#ifndef LG_ROUTE_V2
#define LG_ROUTE_V2 1
#endif

// dl_v59r: lg_route v2. The same routing table, bit for bit in every field a downstream kernel reads, from
// parallel code: the ids are read once into registers (both passes reuse them), warp 0 builds the blocks and their
// hot/cold sums (integer sums: order-independent) in shared memory, the CTA-count search reduces with redux and a
// ballot on four warps while the rest place the pairs, rank the blocks and store the table coalesced, and the
// outputs nothing reads with LG_DYN=1 and no split (range, unit_end) are not built: the old tid-0 loops re-read
// blk_ntok[order[j]] from global memory three times over, and 2 x 133 threads ran lg_units_before's 64-bit
// loops (11 us standalone on the H200, now 3-4). The old kernel stays under LG_ROUTE_V2=0.
#if LG_ROUTE_V2
static_assert(LG_DYN && !LG_SPLIT && LG_HOT_MODE == 1 && LG_POOL_MODEL == 1 && LG_UNIT_ROWS == 256,
              "lg_route v2 implements the v39 row-unit configuration only");
#ifndef LGR_NT
#define LGR_NT 1024
#endif
constexpr int LGR_THREADS = LGR_NT;
constexpr int LGR_MAX_PAIRS = 384 * TOPK;  // MOE_LARGE_MAX tokens (LG_MAXBLK = 4 x 32 blocks); the hosts check it
constexpr int LGR_PER = (LGR_MAX_PAIRS + LGR_THREADS - 1) / LGR_THREADS;  // ids per thread, kept in registers
constexpr int LGR_PW = (LG_MAXCTA + 31) / 32;                            // warps of the CTA-count search
static_assert(LG_MAXBLK == 4 * NLOCAL && LGR_PW <= 32 && LGR_THREADS >= 256 && LGR_THREADS % 128 == 0, "lg_route v2 shape");
__global__ void __launch_bounds__(LGR_THREADS) lg_route(const int* __restrict__ topk_ids, int n_pairs, int local_start,
                                                        const int* __restrict__ local_start_ptr, int ncta,
                                                        float cold_bw_factor, LgTab* __restrict__ tab,
                                                        int* __restrict__ pair_tok, int* __restrict__ flatpos,
                                                        int kh = 0, int* __restrict__ kh_hdr = nullptr) {
  __shared__ int counts[NLOCAL], off[NLOCAL], running[NLOCAL];
  __shared__ int s_e[LG_MAXBLK], s_pos0[LG_MAXBLK], s_ntok[LG_MAXBLK];
  __shared__ __align__(16) int s_cost[LG_MAXBLK + 4];
  __shared__ int s_sum[8];  // nblk, hot_min_g, hot, hc, cc, hw, cw
  __shared__ unsigned long long best[2][LGR_PW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ls = local_start_ptr ? *local_start_ptr : local_start;
  if (tid < LG_MAXBLK) tab->cold_done[tid] = 0;
  if (kh_hdr && tid < LG_KH_MAX) kh_hdr[LG_KH_TICKET + tid] = 0;  // r179
  if (tid < NLOCAL) { counts[tid] = 0; running[tid] = 0; }
  int ev[LGR_PER];
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    ev[k] = p < n_pairs ? topk_ids[p] : 0;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    ev[k] = p < n_pairs ? ev[k] - ls : -1;
    if (ev[k] >= 0 && ev[k] < NLOCAL) atomicAdd(&counts[ev[k]], 1);
  }
  __syncthreads();
  if (warp == 0) {
    const int c = counts[lane];
    int max_g = (c + 7) / 8;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      max_g = max(max_g, __shfl_xor_sync(0xffffffffu, max_g, d));
    const int hot_min_g = max_g <= 6 ? 2 : 4;
    const int nbl = LG_HOT_MODE && LG_BIG_BLOCK && n_pairs >= 128 * TOPK ? (c + 103) / 104 : (c + LG_TOK - 1) / LG_TOK;
    int incl = c, bincl = nbl;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d), w = __shfl_up_sync(0xffffffffu, bincl, d);
      if (lane >= d) { incl += v; bincl += w; }
    }
    off[lane] = incl - c;
    const int nblk = __shfl_sync(0xffffffffu, bincl, 31);
    int hot = 0, hc = 0, cc = 0, hw = 0, cw = 0;
    const int base = nbl <= 1 ? c : nbl == 2 ? c >> 1 : nbl == 3 ? c / 3 : c >> 2, rem = c - base * nbl;  // nbl <= 4
    for (int j = 0; j < nbl; ++j) {
      const int n = base + (j < rem ? 1 : 0), first = j * base + min(j, rem);
      const int bi = bincl - nbl + j, g = (n + 7) / 8;
      s_e[bi] = lane;
      s_pos0[bi] = incl - c + first;
      s_ntok[bi] = n;
      s_cost[bi] = lg_cost(n) + (LG_HOT_MODE && n_pairs >= 128 * TOPK && g >= hot_min_g ? 1024 : 0);
      if (g >= hot_min_g) { ++hot; hc += LG_COST_BASE + g; hw += LG_HOT_UNIT_COST(g); }
      else { cc += lg_cost(n); cw += 460 + 100 * lg_bucket(g); }
    }
    if (lane < 4 && nblk + lane < LG_MAXBLK + 4) s_cost[nblk + lane] = -1;  // padding for the rank's vector loads
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      hot += __shfl_xor_sync(0xffffffffu, hot, d);
      hc += __shfl_xor_sync(0xffffffffu, hc, d);
      cc += __shfl_xor_sync(0xffffffffu, cc, d);
      hw += __shfl_xor_sync(0xffffffffu, hw, d);
      cw += __shfl_xor_sync(0xffffffffu, cw, d);
    }
    if (lane == 0) {
      s_sum[0] = nblk; s_sum[1] = hot_min_g; s_sum[2] = hot; s_sum[3] = hc; s_sum[4] = cc; s_sum[5] = hw; s_sum[6] = cw;
    }
  }
  __syncthreads();
  const int nblk = s_sum[0], hot_min_g = s_sum[1], hot = s_sum[2], hw = s_sum[5], cw = s_sum[6];
  if (warp < LGR_PW && n_pairs >= 128 * TOPK && hot_min_g == 2) {
    // LG_POOL_MODEL 1: the hot CTA count per phase, the least cost and then the least h (the old 64-bit key
    // (cost bits << 32 | h) min-reduced; costs are non-negative finite floats, invalid h all-ones).
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
      const int rows = ph == 0 ? 32 : 16;
      const int h = tid + 1;
      unsigned cb = ~0u;
      if (h <= ncta && hot && (!cw || h < ncta)) {
        const int waves = (hot * rows + h - 1) / h;
        const float ht = __fdividef(float(waves * hw), float(hot));
        const float ct = cw ? __fdividef(float(rows * cw), float(ncta - h)) : 0.f;
        cb = __float_as_uint(fmaxf(ht, ct));
      }
      const unsigned mn = __reduce_min_sync(0xffffffffu, cb);
      const unsigned bal = __ballot_sync(0xffffffffu, cb == mn);
      if (lane == 0)
        best[ph][warp] = mn == ~0u ? ~0ull
                                   : (static_cast<unsigned long long>(mn) << 32) | unsigned(warp * 32 + __ffs(bal));
    }
    asm volatile("bar.sync 1, %0;" :: "n"(LGR_PW * 32) : "memory");
    if (warp == 0 && lane < 2) {
      unsigned long long key = best[lane][0];
#pragma unroll
      for (int w = 1; w < LGR_PW; ++w) key = min(key, best[lane][w]);
      const int h = hot ? int(key & 0xffffffffull) : 0;
      tab->phase_hot_ctas[lane] = h;
      tab->phase_cold_ctas[lane] = ncta - h;
      if (lane == 1 && kh_hdr) kh_hdr[0] = lg_kh_units(kh, true, hot, hw, cw, h, ncta, CC_CTAS * (ncta - h), cold_bw_factor);
    }
  }
#pragma unroll
  for (int k = 0; k < LGR_PER; ++k) {
    const int p = tid + k * LGR_THREADS;
    if (p < n_pairs && pair_tok) {  // r136: else the table only
      const int e = ev[k];
      int pos = -1;
      if (e >= 0 && e < NLOCAL) {
        pos = off[e] + atomicAdd(&running[e], 1);
        pair_tok[pos] = p / TOPK;
      }
      flatpos[p] = pos;
    }
  }
  {  // stable descending cost rank: order[rank] = block (threads LGR_THREADS/2 ..)
    const int i = tid - LGR_THREADS / 2;
    if (i >= 0 && i < nblk) {
      const int cost = s_cost[i];
      int rank = 0;
      for (int j = 0; j < nblk; j += 4) {
        const int4 c4 = *reinterpret_cast<const int4*>(s_cost + j);
        rank += (c4.x > cost || (c4.x == cost && j < i)) + (c4.y > cost || (c4.y == cost && j + 1 < i))
              + (c4.z > cost || (c4.z == cost && j + 2 < i)) + (c4.w > cost || (c4.w == cost && j + 3 < i));
      }
      tab->order[rank] = i;
    }
  }
  if (tid >= LGR_THREADS - LG_MAXBLK) {
    const int i = tid - (LGR_THREADS - LG_MAXBLK);
    if (i < nblk) {
      tab->blk_e[i] = s_e[i];
      tab->blk_pos0[i] = s_pos0[i];
      tab->blk_ntok[i] = s_ntok[i];
    }
  } else if (tid == LGR_THREADS - LG_MAXBLK - 1) {
    const int hc = s_sum[3], cc = s_sum[4];
    tab->hot_min_g = hot_min_g;
    tab->n_blocks = nblk;
    tab->claim[0] = tab->claim[1] = 0;
    tab->nunits[0] = nblk * (8192 / LG_UNIT_ROWS);
    tab->nunits[1] = nblk * (4096 / LG_UNIT_ROWS);
    tab->n_pairs = n_pairs;
    tab->hot_blocks = hot;
    tab->hot_claim[0] = tab->hot_claim[1] = 0;
    int h = hc ? (ncta * hc * 100 + (hc * 100 + cc * LG_HOT_RATE) / 2)
                   / (hc * 100 + cc * LG_HOT_RATE) : 0;
    if (hc && cc) h = max(1, min(ncta - 1, h));
    tab->hot_ctas = h;
    tab->cold_ctas = ncta - h;
    int el = 0;
    if (hot_min_g == 4 && hot && cw && h && h < ncta) {
      const float ht = __fdividef(float(((hot * 32 + h - 1) / h) * hw), float(hot));
      const float ct = __fdividef(float(32 * cw), float(ncta - h));
      el = ct * cold_bw_factor > 1.10f * ht;
    }
    tab->elastic_phase2 = el;
    if (kh_hdr && (n_pairs < 128 * TOPK || hot_min_g != 2))
      kh_hdr[0] = lg_kh_units(kh, false, hot, hw, cw, h, ncta, el ? ncta * CC_CTAS : CC_CTAS * (ncta - h),
                                  cold_bw_factor);
  }
}
#endif

template <int PH>
__device__ __forceinline__ void lg_decode(const LgTab* tab, int u, int& blk, int& rb, int& half, int& chunks) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  if (!LG_DYN) { blk = u / RB; rb = u % RB; half = 0; chunks = LG_CHUNKS; return; }
  if (!LG_SPLIT) { blk = tab->order[u / RB]; rb = u % RB; half = 0; chunks = LG_CHUNKS; return; }
  int lo = 0, hi = tab->n_blocks;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (u >= tab->unit_end[PH - 1][mid]) lo = mid + 1;
    else hi = mid;
  }
  blk = tab->order[lo];
  const int within = u - (lo ? tab->unit_end[PH - 1][lo - 1] : 0);
  const bool split = LG_SPLIT && lg_bucket((tab->blk_ntok[blk] + 7) / 8) >= LG_SPLIT_G;
  rb = within / (split ? 2 : 1);
  half = split ? within % 2 : 0;
  chunks = split ? LG_CHUNKS / 2 : LG_CHUNKS;
}

struct __align__(64) LgMapsV33 { CUtensorMap map[7]; };

// Pure host descriptor construction during capture, using the addresses of
// this call's buffers. A 136-BF16 box includes the eight padding values and
// preserves the 272-byte row pitch without per-row TMA transactions.
inline LgMapsV33 lg_maps_v33(void* base, int nrows) {
  LgMapsV33 maps;
  const uint64_t dims[2] = {4096, static_cast<uint64_t>(nrows)};
  const uint64_t strides[1] = {8192};
  const uint32_t element_strides[2] = {1, 1};
  const int groups[7] = {1, 2, 3, 4, 6, 8, 12};
  for (int j = 0; j < 7; ++j) {
    const uint32_t box[2] = {136, static_cast<uint32_t>(groups[j] * 8)};
    const CUresult r = cuTensorMapEncodeTiled(&maps.map[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base,
      dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("v33 cuTensorMapEncodeTiled failed: " + std::to_string(int(r)));
  }
  return maps;
}

#if LG_GATHER_FP
// r63: lg_gather_v33's rows from the pair side: pair p (token p / TOPK) lands at flatpos[p] when it is local, four
// warps per pair (2 KB each: one round of loads in flight). One dependent load (flatpos) instead of the block
// search's six or seven. It also copies the cold blocks' pairs, which nothing reads; the hot rows are the same bytes
// at the same positions as lg_gather_v33's.
__global__ void __launch_bounds__(256) lg_gather_fp(const uint4* __restrict__ x, const int* __restrict__ flatpos,
                                                    int n_pairs, uint4* __restrict__ gathered) {
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), p = w >> 2, lane = threadIdx.x & 31;
  if (p >= n_pairs) return;
  const int pos = flatpos[p];
  if (pos < 0) return;
  const uint4* src = x + static_cast<long long>(p / TOPK) * 512 + (w & 3) * 128 + lane;
  uint4* dst = gathered + static_cast<long long>(pos) * 512 + (w & 3) * 128 + lane;
  uint4 v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = src[k * 32];
#pragma unroll
  for (int k = 0; k < 4; ++k) dst[k * 32] = v[k];
}
#endif

struct __align__(64) LgHotMaps { CUtensorMap wg[LG_HOT_GMAX - 1]; };
inline LgHotMaps lg_hot_maps(void* base, int nrows) {
  LgHotMaps maps;
  for (int j = 0; j < LG_HOT_GMAX - 1; ++j) {
    const uint64_t dims[3] = {64, static_cast<uint64_t>(nrows), 64};
    const uint64_t strides[2] = {8192, 128};
    const uint32_t es[3] = {1, 1, 1};
    const uint32_t box[3] = {64, static_cast<uint32_t>((j + 2) * 8), 2};
    const CUresult r = cuTensorMapEncodeTiled(&maps.wg[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) throw std::runtime_error("v42 hot map: " + std::to_string(int(r)));
  }
  return maps;
}
#if LG_WG
__device__ __forceinline__ void lg_tma_wg(void* dst,const CUtensorMap* map,int chunk,int row,uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {%2, %3, %4}], [%5];\n" :: "r"(smem_u32(dst)), "l"(map), "r"(0), "r"(row), "r"(chunk*2), "r"(smem_u32(bar)) : "memory");
}
#endif

// Row-major B, natural K. Each quarter-warp supplies the eight row
// addresses of one 8x8 matrix. A 272-byte pitch advances the 16-byte bank
// group by one per token, so the eight rows have distinct bank groups.
__device__ __forceinline__ void lg_ldmatrix_v33(const void* p, uint32_t (&b)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(smem_u32(p)));
}

template <int TILES, int G, int NACC, bool FASTSCALE>
__device__ __forceinline__ void lg_consume_v33(const uint8_t* slot, int wofs, int sofs, int lane,
                                              float (&acc)[TILES][G][NACC][4]) {
  static_assert(R89_HOT == 0 || TILES < 0, "r89: R89_HOT repacks the natural bank this consumer reads (lg_gemm_v33_tma, "
                "lg_cold_worker); port the tile pairing before enabling it");
  uint32_t prefetched[TILES][8], scales[TILES][4];
  if constexpr (TILES == 2) {
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
      const uint4* wp = reinterpret_cast<const uint4*>(slot + wofs + tile * 1024 + lane * 32);
      const uint4 wa = wp[0], wb = wp[1];
      prefetched[tile][0] = wa.x; prefetched[tile][1] = wa.y; prefetched[tile][2] = wa.z; prefetched[tile][3] = wa.w;
      prefetched[tile][4] = wb.x; prefetched[tile][5] = wb.y; prefetched[tile][6] = wb.z; prefetched[tile][7] = wb.w;
      const uint4 sf = *reinterpret_cast<const uint4*>(slot + sofs + tile * 128 + (lane >> 2) * 16);
      scales[tile][0] = sf.x; scales[tile][1] = sf.y; scales[tile][2] = sf.z; scales[tile][3] = sf.w;
    }
  }
  const uint8_t* xs = slot + LG_W + (lane & 7) * LG_XROW + (lane >> 3) * 16;
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    uint32_t a[TILES][2][4];
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
      uint2 words;
      uint32_t top, bot;
      if constexpr (TILES == 2) {
        words = make_uint2(prefetched[tile][pair * 2], prefetched[tile][pair * 2 + 1]);
        top = scales[tile][pair / 2] >> (16 * (pair % 2));
        bot = scales[tile][2 + pair / 2] >> (16 * (pair % 2));
      } else {
        words = *reinterpret_cast<const uint2*>(slot + wofs + tile * 1024 + lane * 32 + pair * 8);
        const uint8_t* sf = slot + sofs + tile * 128 + (lane >> 2) * 16 + pair * 2;
        top = *reinterpret_cast<const uint16_t*>(sf);
        bot = *reinterpret_cast<const uint16_t*>(sf + 8);
      }
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        dequant_word(st == 0 ? words.x : words.y, a[tile][st]);
        const uint32_t tc = (top >> (8 * st)) & 255u;
        const uint32_t bc = (bot >> (8 * st)) & 255u;
        const uint32_t sa = FASTSCALE ? tc * 0x100010u + 0x5B805B80u : scale_pair(static_cast<uint8_t>(tc));
        const uint32_t sb = FASTSCALE ? bc * 0x100010u + 0x5B805B80u : scale_pair(static_cast<uint8_t>(bc));
        a[tile][st][0] = bf16x2_mul(a[tile][st][0], sa);
        a[tile][st][2] = bf16x2_mul(a[tile][st][2], sa);
        a[tile][st][1] = bf16x2_mul(a[tile][st][1], sb);
        a[tile][st][3] = bf16x2_mul(a[tile][st][3], sb);
      }
    }
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      uint32_t b[4];
      lg_ldmatrix_v33(xs + gi * 8 * LG_XROW + pair * 64, b);
#pragma unroll
      for (int tile = 0; tile < TILES; ++tile) {
        mma_bf16(acc[tile][gi][0], a[tile][0][0], a[tile][0][1], a[tile][0][2], a[tile][0][3], b[0], b[1]);
        mma_bf16(acc[tile][gi][NACC - 1], a[tile][1][0], a[tile][1][1], a[tile][1][2], a[tile][1][3], b[2], b[3]);
      }
    }
  }
}

// Idle consumer warps still participate in v28's eight-arrival empty barrier.
// Four active warps cover all 256 rows when each warp owns four tiles.
__device__ __forceinline__ void lg_idle_v33(uint64_t* full, uint64_t* empty, int& it, int lane, int chunks) {
  for (int c = 0; c < chunks; ++c, ++it) {
    const int s = it % LG_STAGES;
    mbar_wait(&full[s], (it / LG_STAGES) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
}

// One 128-K chunk of a consumer warp's work: its two tiles' 8 weight words each (rows g, g+8 of each tile,
// one word per k16 step) at wofs / wofs + 1 KB, scales at sofs / sofs + 128, times G token groups. G is a
// compile-time bucket (lg_bucket), so no instruction depends on the token count; groups past the block's tokens
// multiply stale rows into C columns never written. With NACC = 2 the two k16 steps of a 16-byte activation load
// go to separate accumulators, halving the MMA dependency chains when there are few groups.
template <int G, int NACC, bool FASTSCALE>
__device__ __forceinline__ void lg_consume(const uint8_t* slot, int wofs, int sofs, int lane,
                                           float (&acc)[2][G][NACC][4]) {
  const int g = lane >> 2, t = lane & 3;
  uint32_t words[2][8], sc[2][4];
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const uint4* wp = reinterpret_cast<const uint4*>(slot + wofs + tile * 1024 + lane * 32);
    const uint4 wa = wp[0], wb = wp[1];
    words[tile][0] = wa.x; words[tile][1] = wa.y; words[tile][2] = wa.z; words[tile][3] = wa.w;
    words[tile][4] = wb.x; words[tile][5] = wb.y; words[tile][6] = wb.z; words[tile][7] = wb.w;
    const uint32_t scb = *reinterpret_cast<const uint32_t*>(slot + sofs + tile * 128 + lane * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t code = (scb >> (8 * j)) & 0xFFu;
      sc[tile][j] = FASTSCALE ? code * 0x100010u + 0x5B805B80u : scale_pair(static_cast<uint8_t>(code));
    }
  }
  // Group gi's row g, K 32t + 8sp .. +7 of the chunk: the B fragments of k16 steps 2sp and 2sp+1.
  const uint8_t* xs = slot + LG_W + g * LG_XROW + t * 64;
#pragma unroll
  for (int sp = 0; sp < 4; ++sp) {
    uint32_t a[2][2][4];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile)
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        dequant_word(words[tile][2 * sp + st], a[tile][st]);
        const uint32_t sa = sc[tile][sp < 2 ? 0 : 1], sb = sc[tile][sp < 2 ? 2 : 3];
        a[tile][st][0] = bf16x2_mul(a[tile][st][0], sa);
        a[tile][st][2] = bf16x2_mul(a[tile][st][2], sa);
        a[tile][st][1] = bf16x2_mul(a[tile][st][1], sb);
        a[tile][st][3] = bf16x2_mul(a[tile][st][3], sb);
      }
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      const uint4 v = *reinterpret_cast<const uint4*>(xs + gi * 8 * LG_XROW + sp * 16);
      mma_bf16(acc[0][gi][0], a[0][0][0], a[0][0][1], a[0][0][2], a[0][0][3], v.x, v.y);
      mma_bf16(acc[1][gi][0], a[1][0][0], a[1][0][1], a[1][0][2], a[1][0][3], v.x, v.y);
      mma_bf16(acc[0][gi][NACC - 1], a[0][1][0], a[0][1][1], a[0][1][2], a[0][1][3], v.z, v.w);
      mma_bf16(acc[1][gi][NACC - 1], a[1][1][0], a[1][1][1], a[1][1][2], a[1][1][3], v.z, v.w);
    }
  }
}

// One unit for a consumer warp: its 32 rows (two tiles) over the whole K for the block's tokens, then the
// epilogue. Runs the ring forward by LG_CHUNKS slots.
template <int PH, int G, bool FASTSCALE>
__device__ __forceinline__ void lg_unit(uint8_t* smem, uint64_t* full, uint64_t* empty, int& it, int wofs, int sofs,
                                        int lane, int warp, int e, int pos0, int ntok, int rb,
                                        const float* __restrict__ gs, const float* __restrict__ normw,
                                        __nv_bfloat16* __restrict__ outbuf, int blk, int half, int chunks,
                                        LgTab* __restrict__ tab, float* __restrict__ partial) {
  constexpr int NACC = G >= 3 ? 1 : 2;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][G][NACC][4];
#pragma unroll
  for (int tile = 0; tile < 2; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int a = 0; a < NACC; ++a) acc[tile][gi][a][0] = acc[tile][gi][a][1] = acc[tile][gi][a][2] = acc[tile][gi][a][3] = 0.f;
  for (int c = 0; c < chunks; ++c, ++it) {
    const int s = it % LG_STAGES;
    mbar_wait(&full[s], (it / LG_STAGES) & 1);
    lg_consume<G, NACC, FASTSCALE>(smem + s * LG_SLOT, wofs, sofs, lane, acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  if constexpr (NACC == 2) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[tile][gi][0][k] += acc[tile][gi][1][k];
  }
  if (LG_SPLIT && chunks < LG_CHUNKS) {
    constexpr int RD = PH == 1 ? 8192 : 4096, RB = PH == 1 ? 32 : 16;
    const long long half_offset = static_cast<long long>(half) * tab->n_pairs * RD;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = PH == 1 ? (rb * 4 + (warp >> 1)) * 32 + (2 * (warp & 1) + tile) * 8 + g
                             : (rb * 8 + warp) * 32 + tile * 16 + g;
      const int r1 = r0 + (PH == 1 ? 4096 : 8);
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const long long row = half_offset + static_cast<long long>(pos0 + i) * RD;
            partial[row + r0] = acc[tile][gi][0][j];
            partial[row + r1] = acc[tile][gi][0][2 + j];
          }
        }
    }
    // All writers fence before the warp leader publishes completion. The last warp reads both halves.
    __threadfence();
    __syncwarp();
    int* done = tab->done[PH - 1] + ((rb + RB * blk) * LG_NC + warp);
    int finished = 0;
    if (lane == 0) finished = atomicAdd(done, 1);
    finished = __shfl_sync(0xffffffffu, finished, 0);
    if (finished == 0) return;
    ld_acquire_s32(done);
    const long long second = static_cast<long long>(tab->n_pairs) * RD;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = PH == 1 ? (rb * 4 + (warp >> 1)) * 32 + (2 * (warp & 1) + tile) * 8 + g
                             : (rb * 8 + warp) * 32 + tile * 16 + g;
      const int r1 = r0 + (PH == 1 ? 4096 : 8);
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const long long row = static_cast<long long>(pos0 + i) * RD;
            acc[tile][gi][0][j] = partial[row + r0] + partial[second + row + r0];
            acc[tile][gi][0][2 + j] = partial[row + r1] + partial[second + row + r1];
          }
        }
    }
  }
  const float gsc = gs[e] * 9.223372036854775808e18f;  // undo the 2^-63 folded into the scales
  if (PH == 1) {
    const int grp = rb * (LG_NC / 2) + (warp >> 1);  // 64-row group = 32 gate/up pairs
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int col = grp * 32 + (2 * (warp & 1) + tile) * 8 + g;  // tile row g is its gate, g + 8 its up
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const float gate = acc[tile][gi][0][j] * gsc, up = acc[tile][gi][0][2 + j] * gsc;
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          }
        }
    }
  } else {
    const int grp = rb * LG_NC + warp;  // 32-row group
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = grp * 32 + tile * 16 + g, r1 = r0 + 8;
      const float n0 = normw[r0] * gsc, n1 = normw[r1] * gsc;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r0] = __float2bfloat16_rn(acc[tile][gi][0][j] * n0);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r1] = __float2bfloat16_rn(acc[tile][gi][0][2 + j] * n1);
          }
        }
    }
  }
}

#if LG_WG && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__device__ __forceinline__ void lg_wg_keep_a(uint32_t (&a)[2][4]) {
  asm volatile("" : "+r"(a[0][0]), "+r"(a[0][1]), "+r"(a[0][2]), "+r"(a[0][3]),
                    "+r"(a[1][0]), "+r"(a[1][1]), "+r"(a[1][2]), "+r"(a[1][3]) :: "memory");
}
template<int G>
__device__ __forceinline__ void lg_wg_keep_c(float (&acc)[2][G][4]) {
#pragma unroll
  for (int tile = 0; tile < 2; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(acc[tile][gi][j]) :: "memory");
}
// SW128 K-major: each token row has 64 BF16, 128 B; eight rows advance SBO=1024 B.
// Each k16 step advances the descriptor 32 B, with the same swizzle origin.
__device__ __forceinline__ uint64_t lg_wg_desc(const void* p) {
  return uint64_t(smem_u32(p) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
// r89: lg_wg_unpack with the step's two tile words (tiles j and j + 4 of the chunk, the natural bank's repacked pairs)
// decoded together (DEC 1: pair-15; DEC 2: XOR-8 per word), in both FAST branches. The scale pairs, products and
// registers are lg_wg_unpack's.
template<bool FAST, int DEC>
__device__ __forceinline__ void lg_wg_unpack_r89(const uint32_t (&words)[2][8], const uint32_t (&sc)[2][4], int step,
                                                 uint32_t (&a)[2][4]) {
  r89_dequant2<DEC>(words[0][step], words[1][step], a[0], a[1]);
#pragma unroll
  for(int tile=0;tile<2;++tile) {
#if LG_PRMT
    if constexpr (FAST) {
      const uint32_t k = step % 4;
      uint32_t c;
      asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(sc[tile][step/4]), "r"(sc[tile][2+step/4]),
          "r"(k | (8u + k) << 4 | (4u + k) << 8 | (12u + k) << 12));
      const uint32_t pair = c * 0x10u + 0x5B805B80u;
      a[tile][0]=bf16x2_mul_lo(a[tile][0],pair);a[tile][2]=bf16x2_mul_lo(a[tile][2],pair);
      a[tile][1]=bf16x2_mul_hi(a[tile][1],pair);a[tile][3]=bf16x2_mul_hi(a[tile][3],pair);
      continue;
    }
#endif
    const uint32_t tc=(sc[tile][step/4]>>(8*(step%4)))&255u;
    const uint32_t bc=(sc[tile][2+step/4]>>(8*(step%4)))&255u;
    const uint32_t sa=FAST?tc*0x100010u+0x5B805B80u:scale_pair(uint8_t(tc));
    const uint32_t sb=FAST?bc*0x100010u+0x5B805B80u:scale_pair(uint8_t(bc));
    a[tile][0]=bf16x2_mul(a[tile][0],sa);a[tile][2]=bf16x2_mul(a[tile][2],sa);
    a[tile][1]=bf16x2_mul(a[tile][1],sb);a[tile][3]=bf16x2_mul(a[tile][3],sb);
  }
}
template<int G, int D = LG_WG_DEPTH>
__device__ __forceinline__ void lg_wg_batch(float (&acc)[2][G][4], uint32_t (&a)[2][4], uint64_t b) {
  static_assert(G >= 2 && G <= 13, "hot exact N");
  if constexpr (G == 2) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, %24, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %25;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 3) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%24,%25,%26,%27}, %32, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %33;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 4) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%32,%33,%34,%35}, %40, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %40, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %41;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 5) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%40,%41,%42,%43}, %48, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%44,%45,%46,%47}, %48, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %49;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 6) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%48,%49,%50,%51}, %56, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%52,%53,%54,%55}, %56, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %57;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 7) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%56,%57,%58,%59}, %64, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%60,%61,%62,%63}, %64, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %65;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 8) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %72, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%68,%69,%70,%71}, %72, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %73;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 9) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%72,%73,%74,%75}, %80, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, {%76,%77,%78,%79}, %80, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %81;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[0][8][0]),"+f"(acc[0][8][1]),"+f"(acc[0][8][2]),"+f"(acc[0][8][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+f"(acc[1][8][0]),"+f"(acc[1][8][1]),"+f"(acc[1][8][2]),"+f"(acc[1][8][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 10) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%80,%81,%82,%83}, %88, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, {%84,%85,%86,%87}, %88, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %89;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[0][8][0]),"+f"(acc[0][8][1]),"+f"(acc[0][8][2]),"+f"(acc[0][8][3]),"+f"(acc[0][9][0]),"+f"(acc[0][9][1]),"+f"(acc[0][9][2]),"+f"(acc[0][9][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+f"(acc[1][8][0]),"+f"(acc[1][8][1]),"+f"(acc[1][8][2]),"+f"(acc[1][8][3]),"+f"(acc[1][9][0]),"+f"(acc[1][9][1]),"+f"(acc[1][9][2]),"+f"(acc[1][9][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 11) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%88,%89,%90,%91}, %96, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87}, {%92,%93,%94,%95}, %96, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %97;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[0][8][0]),"+f"(acc[0][8][1]),"+f"(acc[0][8][2]),"+f"(acc[0][8][3]),"+f"(acc[0][9][0]),"+f"(acc[0][9][1]),"+f"(acc[0][9][2]),"+f"(acc[0][9][3]),"+f"(acc[0][10][0]),"+f"(acc[0][10][1]),"+f"(acc[0][10][2]),"+f"(acc[0][10][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+f"(acc[1][8][0]),"+f"(acc[1][8][1]),"+f"(acc[1][8][2]),"+f"(acc[1][8][3]),"+f"(acc[1][9][0]),"+f"(acc[1][9][1]),"+f"(acc[1][9][2]),"+f"(acc[1][9][3]),"+f"(acc[1][10][0]),"+f"(acc[1][10][1]),"+f"(acc[1][10][2]),"+f"(acc[1][10][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 12) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%96,%97,%98,%99}, %104, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, {%100,%101,%102,%103}, %104, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %105;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[0][8][0]),"+f"(acc[0][8][1]),"+f"(acc[0][8][2]),"+f"(acc[0][8][3]),"+f"(acc[0][9][0]),"+f"(acc[0][9][1]),"+f"(acc[0][9][2]),"+f"(acc[0][9][3]),"+f"(acc[0][10][0]),"+f"(acc[0][10][1]),"+f"(acc[0][10][2]),"+f"(acc[0][10][3]),"+f"(acc[0][11][0]),"+f"(acc[0][11][1]),"+f"(acc[0][11][2]),"+f"(acc[0][11][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+f"(acc[1][8][0]),"+f"(acc[1][8][1]),"+f"(acc[1][8][2]),"+f"(acc[1][8][3]),"+f"(acc[1][9][0]),"+f"(acc[1][9][1]),"+f"(acc[1][9][2]),"+f"(acc[1][9][3]),"+f"(acc[1][10][0]),"+f"(acc[1][10][1]),"+f"(acc[1][10][2]),"+f"(acc[1][10][3]),"+f"(acc[1][11][0]),"+f"(acc[1][11][1]),"+f"(acc[1][11][2]),"+f"(acc[1][11][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
  else if constexpr (G == 13) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, {%104,%105,%106,%107}, %112, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103}, {%108,%109,%110,%111}, %112, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %113;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[0][8][0]),"+f"(acc[0][8][1]),"+f"(acc[0][8][2]),"+f"(acc[0][8][3]),"+f"(acc[0][9][0]),"+f"(acc[0][9][1]),"+f"(acc[0][9][2]),"+f"(acc[0][9][3]),"+f"(acc[0][10][0]),"+f"(acc[0][10][1]),"+f"(acc[0][10][2]),"+f"(acc[0][10][3]),"+f"(acc[0][11][0]),"+f"(acc[0][11][1]),"+f"(acc[0][11][2]),"+f"(acc[0][11][3]),"+f"(acc[0][12][0]),"+f"(acc[0][12][1]),"+f"(acc[0][12][2]),"+f"(acc[0][12][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+f"(acc[1][8][0]),"+f"(acc[1][8][1]),"+f"(acc[1][8][2]),"+f"(acc[1][8][3]),"+f"(acc[1][9][0]),"+f"(acc[1][9][1]),"+f"(acc[1][9][2]),"+f"(acc[1][9][3]),"+f"(acc[1][10][0]),"+f"(acc[1][10][1]),"+f"(acc[1][10][2]),"+f"(acc[1][10][3]),"+f"(acc[1][11][0]),"+f"(acc[1][11][1]),"+f"(acc[1][11][2]),"+f"(acc[1][11][3]),"+f"(acc[1][12][0]),"+f"(acc[1][12][1]),"+f"(acc[1][12][2]),"+f"(acc[1][12][3]),"+r"(a[0][0]),"+r"(a[0][1]),"+r"(a[0][2]),"+r"(a[0][3]),"+r"(a[1][0]),"+r"(a[1][1]),"+r"(a[1][2]),"+r"(a[1][3])
    : "l"(b), "n"(D - 1) : "memory");
}
template<int G, int D = LG_WG_DEPTH>
__device__ __forceinline__ void lg_wg_batch2(float (&acc)[2][G][4],
                                             uint32_t (&a0)[2][4], uint32_t (&a1)[2][4],
                                             uint64_t b0, uint64_t b1) {
  static_assert(G >= 2 && G <= 8, "r127: batch2 covers the issue-bound G only");
  static_assert(D == 4, "r127: two-step batches need 4 A buffers with wait-1");
  if constexpr (G == 2) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%16,%17,%18,%19}, %32, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %32, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%24,%25,%26,%27}, %33, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, {%28,%29,%30,%31}, %33, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %34;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 3) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%24,%25,%26,%27}, %40, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%28,%29,%30,%31}, %40, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%32,%33,%34,%35}, %41, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%36,%37,%38,%39}, %41, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %42;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 4) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%32,%33,%34,%35}, %48, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %48, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%40,%41,%42,%43}, %49, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %49, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %50;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 5) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%40,%41,%42,%43}, %56, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%44,%45,%46,%47}, %56, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%48,%49,%50,%51}, %57, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%52,%53,%54,%55}, %57, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %58;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 6) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%48,%49,%50,%51}, %64, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%52,%53,%54,%55}, %64, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%56,%57,%58,%59}, %65, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%60,%61,%62,%63}, %65, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %66;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 7) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%56,%57,%58,%59}, %72, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%60,%61,%62,%63}, %72, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%64,%65,%66,%67}, %73, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%68,%69,%70,%71}, %73, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %74;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
  else if constexpr (G == 8) asm volatile(
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %80, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%68,%69,%70,%71}, %80, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%72,%73,%74,%75}, %81, 1, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%76,%77,%78,%79}, %81, 1, 1, 1, 0;\n"
    "wgmma.commit_group.sync.aligned;\n"
    "wgmma.wait_group.sync.aligned %82;\n"
    : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3]),"+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3]),"+f"(acc[0][2][0]),"+f"(acc[0][2][1]),"+f"(acc[0][2][2]),"+f"(acc[0][2][3]),"+f"(acc[0][3][0]),"+f"(acc[0][3][1]),"+f"(acc[0][3][2]),"+f"(acc[0][3][3]),"+f"(acc[0][4][0]),"+f"(acc[0][4][1]),"+f"(acc[0][4][2]),"+f"(acc[0][4][3]),"+f"(acc[0][5][0]),"+f"(acc[0][5][1]),"+f"(acc[0][5][2]),"+f"(acc[0][5][3]),"+f"(acc[0][6][0]),"+f"(acc[0][6][1]),"+f"(acc[0][6][2]),"+f"(acc[0][6][3]),"+f"(acc[0][7][0]),"+f"(acc[0][7][1]),"+f"(acc[0][7][2]),"+f"(acc[0][7][3]),"+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3]),"+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3]),"+f"(acc[1][2][0]),"+f"(acc[1][2][1]),"+f"(acc[1][2][2]),"+f"(acc[1][2][3]),"+f"(acc[1][3][0]),"+f"(acc[1][3][1]),"+f"(acc[1][3][2]),"+f"(acc[1][3][3]),"+f"(acc[1][4][0]),"+f"(acc[1][4][1]),"+f"(acc[1][4][2]),"+f"(acc[1][4][3]),"+f"(acc[1][5][0]),"+f"(acc[1][5][1]),"+f"(acc[1][5][2]),"+f"(acc[1][5][3]),"+f"(acc[1][6][0]),"+f"(acc[1][6][1]),"+f"(acc[1][6][2]),"+f"(acc[1][6][3]),"+f"(acc[1][7][0]),"+f"(acc[1][7][1]),"+f"(acc[1][7][2]),"+f"(acc[1][7][3]),"+r"(a0[0][0]),"+r"(a0[0][1]),"+r"(a0[0][2]),"+r"(a0[0][3]),"+r"(a0[1][0]),"+r"(a0[1][1]),"+r"(a0[1][2]),"+r"(a0[1][3]),"+r"(a1[0][0]),"+r"(a1[0][1]),"+r"(a1[0][2]),"+r"(a1[0][3]),"+r"(a1[1][0]),"+r"(a1[1][1]),"+r"(a1[1][2]),"+r"(a1[1][3])
    : "l"(b0), "l"(b1), "n"(1) : "memory");
}

template<int PH, int G, bool FAST>
__device__ __forceinline__ void lg_unit_wg(uint8_t* smem, uint64_t* full, uint64_t* empty, int& it,
    int lane, int warp, int e, int pos0, int ntok, int rb,
    const float* __restrict__ gs, const float* __restrict__ normw, __nv_bfloat16* __restrict__ outbuf,
    int chunks, int* ready = nullptr) {
  // A4: depth D (groups in flight per warpgroup) per G; one depth per G keeps ptxas's wgmma pipeline analysis local.
  constexpr int D = (LG_DEPTH_SMALL > 0 && G <= LG_DEPTH_SMALL_G) ? LG_DEPTH_SMALL : ((G >= 2 && G <= 8) ? 4 : LG_WG_DEPTH);  // r127
  static_assert(D == 2 || D == 4 || D == 8, "WGMMA depth");
  const int wofs = (warp >> 2) * 8192 + (warp & 3) * 1024;
  const int sofs = LG_UNIT_ROWS * 64 + (warp >> 2) * 1024 + (warp & 3) * 128;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][G][4] = {};
#if !LG_NODRAIN
  uint32_t a[D][2][4] = {};
#endif
  lg_wg_keep_c<G>(acc);
#if LG_NODRAIN
#else
  for (int c = 0; c < chunks; c += LG_WG_CHUNK_BATCH) {
    constexpr int CB = LG_WG_CHUNK_BATCH;
#endif
#pragma unroll
    for (int cj = 0; cj < CB; ++cj, ++it) {
      const int s = it % LG_STAGES;
      mbar_wait(&full[s], (it / LG_STAGES) & 1);
      const uint8_t* slot = smem + s * LG_HOT_SLOT;
      uint32_t words[2][8],sc[2][4];
#pragma unroll
      for(int tile=0;tile<2;++tile) {
        const uint4* wp=reinterpret_cast<const uint4*>(slot+wofs+tile*4096+lane*32);
        const uint4 w0=wp[0],w1=wp[1];
        words[tile][0]=w0.x;words[tile][1]=w0.y;words[tile][2]=w0.z;words[tile][3]=w0.w;
        words[tile][4]=w1.x;words[tile][5]=w1.y;words[tile][6]=w1.z;words[tile][7]=w1.w;
        const uint4 sf=*reinterpret_cast<const uint4*>(slot+sofs+tile*512+(lane>>2)*16);
        sc[tile][0]=sf.x;sc[tile][1]=sf.y;sc[tile][2]=sf.z;sc[tile][3]=sf.w;
      }
#if LG_DESC_INC
      // A2: the low word (address >> 4 | 1 << 16) once per chunk; a step adds its offset >> 4, which cannot reach
      // bit 14 (shared addresses < 228 KB), so the sum equals lg_wg_desc of the offset address.
      const uint32_t dlo = uint32_t(lg_wg_desc(slot + LG_W));
#if LG_DESC64
      // r63: the whole descriptor once per chunk; a step adds its offset >> 4 as a 64-bit value. The low word is
      // < 2^17 (shared address >> 4 < 2^14, plus bit 16), so the add never carries into the high word: the same bits
      // as A2's (0x40000040 << 32) | (dlo + offset), without ptxas re-materializing the high word every step.
      const uint64_t dbase = lg_wg_desc(slot + LG_W);
#endif
#endif
      if constexpr (D == 4) {
#if LG_NODRAIN
#error "r127 batch2 needs the CB drain (NODRAIN untested with wait-1 pairs)"
#endif
#pragma unroll
        for (int step = 0; step < 8; step += 2) {
#if R89_HOT
          lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step, a[step % D]);
          lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step + 1, a[(step + 1) % D]);
#endif
#if LG_DESC_INC
#if LG_DESC64
          const uint64_t b0 = dbase + uint64_t((step / 4) * 64 * G + (step % 4) * 2);
          const uint64_t b1 = dbase + uint64_t(((step + 1) / 4) * 64 * G + ((step + 1) % 4) * 2);
#endif
#endif
          lg_wg_batch2<G, D>(acc, a[step % D], a[(step + 1) % D], b0, b1);
          lg_wg_keep_a(a[step % D]);
          lg_wg_keep_a(a[(step + 1) % D]);
        }
      } else {
#pragma unroll
      for (int step = 0; step < 8; ++step) {
#if R89_HOT
        lg_wg_unpack_r89<FAST, R89_HOT>(words, sc, step, a[step % D]);
#endif
#if LG_DESC_INC
#if LG_DESC64
        const uint64_t b = dbase + uint64_t((step / 4) * 64 * G + (step % 4) * 2);
#endif
#endif
        lg_wg_batch<G, D>(acc, a[step % D], b);
        lg_wg_keep_a(a[(step + 1) % D]);
      }
      }
#if !LG_NODRAIN
      if (cj) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[(it - 1) % LG_STAGES]);
      }
#endif
    }
#if !LG_NODRAIN
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < D; ++j) lg_wg_keep_a(a[j]);
    lg_wg_keep_c<G>(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[(it - 1) % LG_STAGES]);
#endif
  }
  const float gsc = gs[e] * 9.223372036854775808e18f;  // undo the 2^-63 folded into the scales
  if (PH == 1) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int col = rb * (LG_UNIT_ROWS / 2) + ((warp >> 2) * 8 + (warp & 3) + tile * 4) * 8 + g;  // tile row g is its gate, g + 8 its up
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const float gate = acc[tile][gi][j] * gsc, up = acc[tile][gi][2 + j] * gsc;
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          }
        }
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int r0 = rb * LG_UNIT_ROWS + ((warp >> 2) * 8 + (warp & 3) + tile * 4) * 16 + g, r1 = r0 + 8;
      const float n0 = normw[r0] * gsc, n1 = normw[r1] * gsc;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r0] = __float2bfloat16_rn(acc[tile][gi][j] * n0);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r1] = __float2bfloat16_rn(acc[tile][gi][2 + j] * n1);
          }
        }
    }
  }
#if LG_H2_RELEASE
  if constexpr (PH == 1) {
    // Publish this warp's inter stores before the block's count (the chord release pattern, per warp).
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(ready, 1);
  }
#endif
}

#endif

template <int PH, int G, int TILES, bool FASTSCALE>
__device__ __forceinline__ void lg_unit_v33(uint8_t* smem, uint64_t* full, uint64_t* empty, int& it, int wofs, int sofs,
                                        int lane, int warp, int e, int pos0, int ntok, int rb,
                                        const float* __restrict__ gs, const float* __restrict__ normw,
                                        __nv_bfloat16* __restrict__ outbuf, int blk, int half, int chunks,
                                        LgTab* __restrict__ tab, float* __restrict__ partial) {
  constexpr int NACC = G >= 3 ? 1 : 2;
  const int g = lane >> 2, t = lane & 3;
  float acc[TILES][G][NACC][4];
#pragma unroll
  for (int tile = 0; tile < TILES; ++tile)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int a = 0; a < NACC; ++a) acc[tile][gi][a][0] = acc[tile][gi][a][1] = acc[tile][gi][a][2] = acc[tile][gi][a][3] = 0.f;
  for (int c = 0; c < chunks; ++c, ++it) {
    const int s = it % LG_STAGES;
    mbar_wait(&full[s], (it / LG_STAGES) & 1);
    lg_consume_v33<TILES, G, NACC, FASTSCALE>(smem + s * LG_SLOT, wofs, sofs, lane, acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  if constexpr (NACC == 2) {
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[tile][gi][0][k] += acc[tile][gi][1][k];
  }
  const float gsc = gs[e] * 9.223372036854775808e18f;  // undo the 2^-63 folded into the scales
  if (PH == 1) {
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
      const int col = rb * (LG_UNIT_ROWS / 2) + (warp * TILES + tile) * 8 + g;  // tile row g is its gate, g + 8 its up
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            const float gate = acc[tile][gi][0][j] * gsc, up = acc[tile][gi][0][2 + j] * gsc;
            outbuf[static_cast<long long>(pos0 + i) * 4096 + col] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          }
        }
    }
  } else {
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
      const int r0 = rb * LG_UNIT_ROWS + (warp * TILES + tile) * 16 + g, r1 = r0 + 8;
      const float n0 = normw[r0] * gsc, n1 = normw[r1] * gsc;
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = gi * 8 + 2 * t + j;
          if (i < ntok) {
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r0] = __float2bfloat16_rn(acc[tile][gi][0][j] * n0);
            outbuf[static_cast<long long>(pos0 + i) * 4096 + r1] = __float2bfloat16_rn(acc[tile][gi][0][2 + j] * n1);
          }
        }
    }
  }
}

// r44: compact NVFP4 cold-expert schedule, inspired by chord's CTA residency.
// Original implementation; keeps decode_layer's exact 9-op register dequant.
#ifndef CC_WARPS
#define CC_WARPS 4
#endif
#ifndef CC_CTAS
#define CC_CTAS 4
#endif
#ifndef CC_STAGES
#define CC_STAGES 4
#endif
#ifndef CC_MIN_CTAS
#define CC_MIN_CTAS 4
#endif
#ifndef CC_INTERLEAVED
#define CC_INTERLEAVED 0
#endif
#ifndef CC_ONE_BARRIER
#define CC_ONE_BARRIER 1
#endif
#ifndef CC_ROW_TILE
#define CC_ROW_TILE 256
#endif
#ifndef CC_DIRECT
#define CC_DIRECT 0
#endif
#ifndef CC_TMA
#define CC_TMA 0
#endif
#ifndef CC_K_TILE
#define CC_K_TILE 64
#endif
#ifndef CC_WRING
#define CC_WRING 0
#endif
constexpr int CC_ROWS = CC_ROW_TILE, CC_K = CC_K_TILE, CC_W = CC_ROWS * CC_K * 9 / 16;
constexpr int CC_CHUNKS = 4096 / CC_K;
constexpr int CC_XROW = CC_K * 2 + 16, CC_GMAX = 3;
constexpr int CC_SLOT = CC_W + CC_GMAX * 8 * CC_XROW;
// r63 CC_WRING: CC_WRING weight slots, then CC_STAGES activation slots, then their barriers and the unit claim.
constexpr int CC_ASLOT = CC_GMAX * 8 * CC_XROW;
constexpr int CC_BAR_OFF = CC_WRING ? CC_WRING * CC_W + CC_STAGES * CC_ASLOT : CC_STAGES * CC_SLOT;
constexpr int CC_UNIT_OFF = CC_BAR_OFF + (CC_WRING ? CC_WRING + CC_STAGES : CC_STAGES) * 8;
constexpr int CC_SMEM = CC_UNIT_OFF + 16;
constexpr int CC_THREADS = CC_WARPS * 32, CC_TILES = CC_ROWS / 16 / CC_WARPS;
static_assert(LG_KH_SLOT4 == CC_TILES * CC_GMAX * CC_THREADS && CC_CHUNKS % 2 == 0, "r179: K-half slots");

__device__ __forceinline__ void cc_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template<int N>
__device__ __forceinline__ void cc_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cc_weights(uint8_t* dst, const uint8_t* src) {
#pragma unroll
  for (int q = threadIdx.x; q < CC_W / 16; q += CC_THREADS)
    cp_async16(dst + q * 16, src + q * 16);
}

__device__ __forceinline__ void cc_load_regs(const uint8_t* src, int c,
    uint32_t (&words)[CC_TILES][4], uint32_t (&scales)[CC_TILES][2], bool fast) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const int ti = warp * CC_TILES + tile;
    const uint8_t* wp = src + c * CC_W + ti * 512 + lane * 16;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(words[tile][0]), "=r"(words[tile][1]), "=r"(words[tile][2]), "=r"(words[tile][3])
      : "l"(wp) : "memory");
    // Leave the scale load unresolved too: converting it here would wait on
    // the very prefetch this function is issuing. Adjacent lanes share a word.
    const uint8_t* sp = src + c * CC_W + CC_ROWS * 32 + ti * 64 + (lane & ~1) * 2;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
      : "=r"(scales[tile][0]) : "l"(sp) : "memory");
  }
}

template<int G, int NACC, bool FAST>
__device__ __forceinline__ void cc_consume_regs(const uint8_t* slot, const uint8_t* act,
    const uint32_t* rows, int c, int ntok,
    uint32_t (&words)[CC_TILES][4], uint32_t (&scales)[CC_TILES][2],
    float (&acc)[CC_TILES][G][NACC][4]) {
  static_assert(R89_CHORD == 0 || G < 0, "r89: R89_CHORD repacks the chord bank this consumer reads; port it first");
  const int lane = threadIdx.x & 31;
  const uint8_t* xs = slot + CC_W + (lane >> 2) * CC_XROW + (lane & 3) * 32;
  uint32_t converted[CC_TILES][2];
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const uint32_t s = scales[tile][0] >> (16 * (lane & 1));
    const uint32_t tc = s & 255u, bc = (s >> 8) & 255u;
    converted[tile][0] = FAST ? tc * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(tc));
    converted[tile][1] = FAST ? bc * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(bc));
  }
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    uint32_t b[G][2];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      if constexpr (CC_DIRECT == 2) {
        b[gi][0] = b[gi][1] = 0;
        if (gi * 8 + (lane >> 2) < ntok) {
          const uint8_t* bp = act + rows[gi] + c * 128 + (lane & 3) * 32 + step * 8;
          asm volatile("ld.global.L1::evict_last.v2.u32 {%0,%1}, [%2];"
            : "=r"(b[gi][0]), "=r"(b[gi][1]) : "l"(bp) : "memory");
        }
      } else {
        const uint2 v = *reinterpret_cast<const uint2*>(xs + gi * 8 * CC_XROW + step * 8);
        b[gi][0] = v.x; b[gi][1] = v.y;
      }
    }
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile) {
      uint32_t a[4];
      dequant_word(words[tile][step], a);
      a[0] = bf16x2_mul(a[0], converted[tile][0]); a[2] = bf16x2_mul(a[2], converted[tile][0]);
      a[1] = bf16x2_mul(a[1], converted[tile][1]); a[3] = bf16x2_mul(a[3], converted[tile][1]);
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        mma_bf16(acc[tile][gi][step % NACC], a[0], a[1], a[2], a[3], b[gi][0], b[gi][1]);
    }
  }
}

template<int G>
__device__ __forceinline__ void cc_activations(uint8_t* dst, const uint8_t* act,
                                             int c, int ntok, const uint32_t* offsets) {
  // A 16-byte pad gives ldmatrix distinct bank groups for its eight rows.
#pragma unroll
  for (int j = 0; j < (G * 8 * CC_K / 8 + CC_THREADS - 1) / CC_THREADS; ++j) {
    const int q = threadIdx.x + j * CC_THREADS;
    const int row = q / (CC_K / 8), seg = q % (CC_K / 8);
    if (q < G * CC_K && row < ntok)
      cp_async16(dst + CC_W + row * CC_XROW + seg * 16,
                 act + offsets[j] + c * CC_K * 2 + seg * 16);
  }
}

template<int G, int NACC, bool FAST>
__device__ __forceinline__ void cc_consume(const uint8_t* slot, int warp, int lane,
                                         float (&acc)[CC_TILES][G][NACC][4]) {
  if constexpr (CC_INTERLEAVED) {
    uint32_t words[CC_TILES][CC_K / 16], scales[CC_TILES][CC_K / 32];
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile) {
      const int ti = warp * CC_TILES + tile;
      const uint4* wp = reinterpret_cast<const uint4*>(slot + ti * (8 * CC_K) + lane * (CC_K / 4));
#pragma unroll
      for (int j = 0; j < CC_K / 64; ++j) {
        const uint4 w = wp[j];
        words[tile][j * 4] = w.x; words[tile][j * 4 + 1] = w.y;
        words[tile][j * 4 + 2] = w.z; words[tile][j * 4 + 3] = w.w;
      }
      const uint8_t* sp = slot + CC_ROWS * (CC_K / 2) + ti * CC_K + lane * (CC_K / 32);
      const uint32_t packed = CC_K == 64 ? *reinterpret_cast<const uint16_t*>(sp) : *reinterpret_cast<const uint32_t*>(sp);
#pragma unroll
      for (int j = 0; j < CC_K / 32; ++j) {
        const uint32_t code = (packed >> (8 * j)) & 255u;
        scales[tile][j] = FAST ? code * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(code));
      }
    }
    const uint8_t* xs = slot + CC_W + (lane >> 2) * CC_XROW + (lane & 3) * (CC_K / 2);
#pragma unroll
    for (int step = 0; step < CC_K / 16; ++step) {
      uint32_t b[G][2];
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        const uint2 v = *reinterpret_cast<const uint2*>(xs + gi * 8 * CC_XROW + step * 8);
        b[gi][0] = v.x; b[gi][1] = v.y;
      }
#pragma unroll
      for (int tile = 0; tile < CC_TILES; ++tile) {
        uint32_t a[4];
        dequant_word(words[tile][step], a);
        a[0] = bf16x2_mul(a[0], scales[tile][step / 4]); a[2] = bf16x2_mul(a[2], scales[tile][step / 4]);
        a[1] = bf16x2_mul(a[1], scales[tile][CC_K / 64 + step / 4]); a[3] = bf16x2_mul(a[3], scales[tile][CC_K / 64 + step / 4]);
#pragma unroll
        for (int gi = 0; gi < G; ++gi)
          mma_bf16(acc[tile][gi][step % NACC], a[0], a[1], a[2], a[3], b[gi][0], b[gi][1]);
      }
    }
    return;
  }
  static_assert(CC_INTERLEAVED || (R89_CHORD == 0 && R89_CHORD_PR == 0),
                "r89: R89_CHORD / R89_CHORD_PR are ported to cc_consume's interleaved path only");
  uint32_t words[CC_TILES][4], sc[CC_TILES][2];
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const int ti = warp * CC_TILES + tile;
    const uint4 w = *reinterpret_cast<const uint4*>(slot + ti * 512 + lane * 16);
    words[tile][0] = w.x; words[tile][1] = w.y;
    words[tile][2] = w.z; words[tile][3] = w.w;
    const uint2 s = *reinterpret_cast<const uint2*>(slot + CC_ROWS * 32 + ti * 64 + (lane >> 2) * 8);
    sc[tile][0] = s.x; sc[tile][1] = s.y;
  }
  const uint8_t* xs = slot + CC_W + (lane & 7) * CC_XROW + (lane >> 3) * 16;
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    uint32_t b[G][4];
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
      lg_ldmatrix_v33(xs + gi * 8 * CC_XROW + pair * 64, b[gi]);
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile) {
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        const int step = 2 * pair + st;
        uint32_t a[4];
        dequant_word(words[tile][step], a);
        const uint32_t tc = (sc[tile][0] >> (8 * step)) & 255u;
        const uint32_t bc = (sc[tile][1] >> (8 * step)) & 255u;
        const uint32_t sa = FAST ? tc * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(tc));
        const uint32_t sb = FAST ? bc * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(bc));
        a[0] = bf16x2_mul(a[0], sa); a[2] = bf16x2_mul(a[2], sa);
        a[1] = bf16x2_mul(a[1], sb); a[3] = bf16x2_mul(a[3], sb);
#pragma unroll
        for (int gi = 0; gi < G; ++gi)
          mma_bf16(acc[tile][gi][st % NACC], a[0], a[1], a[2], a[3], b[gi][st * 2], b[gi][st * 2 + 1]);
      }
    }
  }
}

// r89: cc_consume's interleaved path with each step's two tile words (tiles 2w and 2w + 1, the chord bank's repacked
// pairs) decoded together (DEC 1: pair-15; DEC 2: XOR-8 per word; DEC 0: dequant_word each), and with PR the FAST scales
// as two PRMT pairs per tile (r74 A's form: each half equals today's duplicated pair for every code byte). The loads,
// registers, products and MMA order are cc_consume's.
template<int G, int NACC, bool FAST, int DEC, bool PR>
__device__ __forceinline__ void cc_consume_r89(const uint8_t* slot, int warp, int lane,
                                             float (&acc)[CC_TILES][G][NACC][4]) {
  static_assert(CC_INTERLEAVED && CC_TILES == 2, "r89: the chord pairs tiles 2w and 2w + 1 of the interleaved packing");
  static_assert(!PR || (FAST && CC_K == 128), "r89: the PRMT scale pairs take FAST codes and 128-K chunks");
  uint32_t words[CC_TILES][CC_K / 16], scales[CC_TILES][CC_K / 32];
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const int ti = warp * CC_TILES + tile;
    const uint4* wp = reinterpret_cast<const uint4*>(slot + ti * (8 * CC_K) + lane * (CC_K / 4));
#pragma unroll
    for (int j = 0; j < CC_K / 64; ++j) {
      const uint4 w = wp[j];
      words[tile][j * 4] = w.x; words[tile][j * 4 + 1] = w.y;
      words[tile][j * 4 + 2] = w.z; words[tile][j * 4 + 3] = w.w;
    }
    const uint8_t* sp = slot + CC_ROWS * (CC_K / 2) + ti * CC_K + lane * (CC_K / 32);
    const uint32_t packed = CC_K == 64 ? *reinterpret_cast<const uint16_t*>(sp) : *reinterpret_cast<const uint32_t*>(sp);
    if constexpr (PR) {
      // pair h = (byte h | byte 2 + h << 16) * 16 + 0x5B805B80: rows g (low half) and g + 8 (high half) at steps 4h..4h+3
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t c;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(packed), "r"(0u), "r"(R74_PRMT_SEL(h)));
        scales[tile][h] = c * 0x10u + 0x5B805B80u;
      }
    } else {
#pragma unroll
      for (int j = 0; j < CC_K / 32; ++j) {
        const uint32_t code = (packed >> (8 * j)) & 255u;
        scales[tile][j] = FAST ? code * 0x100010u + 0x5B805B80u : scale_pair(uint8_t(code));
      }
    }
  }
  const uint8_t* xs = slot + CC_W + (lane >> 2) * CC_XROW + (lane & 3) * (CC_K / 2);
#pragma unroll
  for (int step = 0; step < CC_K / 16; ++step) {
    uint32_t b[G][2];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
      const uint2 v = *reinterpret_cast<const uint2*>(xs + gi * 8 * CC_XROW + step * 8);
      b[gi][0] = v.x; b[gi][1] = v.y;
    }
    uint32_t ap[CC_TILES][4];
    r89_dequant2<DEC>(words[0][step], words[1][step], ap[0], ap[1]);
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile) {
      uint32_t (&a)[4] = ap[tile];
      if constexpr (PR) {
        const uint32_t p = scales[tile][step / 4];
        a[0] = bf16x2_mul_lo(a[0], p); a[2] = bf16x2_mul_lo(a[2], p);
        a[1] = bf16x2_mul_hi(a[1], p); a[3] = bf16x2_mul_hi(a[3], p);
      } else {
        a[0] = bf16x2_mul(a[0], scales[tile][step / 4]); a[2] = bf16x2_mul(a[2], scales[tile][step / 4]);
        a[1] = bf16x2_mul(a[1], scales[tile][CC_K / 64 + step / 4]); a[3] = bf16x2_mul(a[3], scales[tile][CC_K / 64 + step / 4]);
      }
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        mma_bf16(acc[tile][gi][step % NACC], a[0], a[1], a[2], a[3], b[gi][0], b[gi][1]);
    }
  }
}


template<int PH, int G, bool FAST, bool KH = false>
__device__ __forceinline__ void cc_unit(uint8_t* smem, const uint8_t* wsrc,
    const __nv_bfloat16* act, const int* pair_tok, int pos0, int ntok, int rb, int e,
    const float* gs, const float* normw, __nv_bfloat16* out, bool first, int* ready,
    float4* kpart = nullptr, int half = 0, int* ticket = nullptr) {
  constexpr int NACC = G >= 3 ? 1 : 2;
  constexpr int NCH = KH ? CC_CHUNKS / 2 : CC_CHUNKS;  // r179: a K-half streams 16 chunks (wsrc, act moved to 16 h)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float acc[CC_TILES][G][NACC][4] = {};
  // Only this call's routing is read; no host values or cross-call caches.
  uint32_t rows[(G * CC_K + CC_THREADS - 1) / CC_THREADS];
#pragma unroll
  for (int j = 0; j < (G * CC_K + CC_THREADS - 1) / CC_THREADS; ++j) {
    const int row = (threadIdx.x + j * CC_THREADS) / (CC_K / 8);
    rows[j] = row < ntok ? uint32_t(PH == 1 ? pair_tok[pos0 + row] : pos0 + row) * 8192u : 0;
  }

  if constexpr (CC_DIRECT) {
    static_assert(!CC_DIRECT || CC_K == 64, "register-direct uses 64-K packing");
    static_assert(!CC_DIRECT || CC_INTERLEAVED, "register path uses scale-reusing packing");
    uint32_t words[2][CC_TILES][4], scales[2][CC_TILES][2];
    cc_load_regs(wsrc, 0, words[0], scales[0], FAST);
    cc_load_regs(wsrc, 1, words[1], scales[1], FAST);
    if constexpr (PH == 2) {
      // Immutable down weights have already been issued. Acquire just
      // this expert's gate/up rows; all routing is from this invocation.
      int completed;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(completed) : "l"(ready) : "memory");
      } while (completed < 8192 / CC_ROWS);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    uint32_t brows[G];
    if constexpr (CC_DIRECT == 2) {
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        const int row = gi * 8 + (lane >> 2);
        brows[gi] = row < ntok ? uint32_t(PH == 1 ? pair_tok[pos0 + row] : pos0 + row) * 8192u : 0;
      }
    } else {
#pragma unroll
      for (int stage = 0; stage < CC_STAGES - 1; ++stage) {
        cc_activations<G>(smem + stage * CC_SLOT, reinterpret_cast<const uint8_t*>(act), stage, ntok, rows);
        cc_commit();
      }
    }
    for (int c = 0; c < 64; ++c) {
      if constexpr (CC_DIRECT != 2) {
        cc_wait<CC_STAGES - 2>();
        __syncthreads();
      }
      cc_consume_regs<G, NACC, FAST>(smem + (c % CC_STAGES) * CC_SLOT,
        reinterpret_cast<const uint8_t*>(act), brows, c, ntok, words[c % 2], scales[c % 2], acc);
      if (c + 2 < 64) cc_load_regs(wsrc, c + 2, words[c % 2], scales[c % 2], FAST);
      if constexpr (CC_DIRECT != 2) {
        const int next = c + CC_STAGES - 1;
        if (next < 64)
          cc_activations<G>(smem + (next % CC_STAGES) * CC_SLOT, reinterpret_cast<const uint8_t*>(act), next, ntok, rows);
        cc_commit();
      }
    }
    if constexpr (CC_DIRECT != 2) cc_wait<0>();
  } else {
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + CC_STAGES * CC_SLOT);
  if constexpr (CC_TMA) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (int s = 0; s < CC_STAGES; ++s) {
        if (!first) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(full + s)) : "memory");
        mbar_init(full + s, 1 + CC_THREADS);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      mbar_expect_tx(full, CC_W);
      bulk_g2s(smem, wsrc, CC_W, full);
    }
  } else cc_weights(smem, wsrc);
  if constexpr (PH == 2) {
      // Immutable down weights have already been issued. Acquire just
      // this expert's gate/up rows; all routing is from this invocation.
      int completed;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(completed) : "l"(ready) : "memory");
      } while (completed < 8192 / CC_ROWS);
      asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  cc_activations<G>(smem, reinterpret_cast<const uint8_t*>(act), 0, ntok, rows);
  if constexpr (CC_TMA) cp_async_arrive_noinc(full);
  else cc_commit();
#pragma unroll
  for (int stage = 1; stage < CC_STAGES - 1; ++stage) {
    if constexpr (CC_TMA) {
      if (threadIdx.x == 0) {
        mbar_expect_tx(full + stage, CC_W);
        bulk_g2s(smem + stage * CC_SLOT, wsrc + stage * CC_W, CC_W, full + stage);
      }
    } else cc_weights(smem + stage * CC_SLOT, wsrc + stage * CC_W);
    cc_activations<G>(smem + stage * CC_SLOT, reinterpret_cast<const uint8_t*>(act), stage, ntok, rows);
    if constexpr (CC_TMA) cp_async_arrive_noinc(full + stage);
    else cc_commit();
  }
  for (int c = 0; c < NCH; ++c) {
    if constexpr (CC_TMA) mbar_wait(full + c % CC_STAGES, (c / CC_STAGES) & 1);
    else cc_wait<CC_STAGES - 2>();
    __syncthreads();
    // Slot (c + STAGES - 1) % STAGES = (c - 1) % STAGES: every thread finished consume(c - 1) before the barrier above.
    const int next = c + CC_STAGES - 1;
    if (next < NCH) {
      uint8_t* dst = smem + (next % CC_STAGES) * CC_SLOT;
      if constexpr (CC_TMA) {
        if (threadIdx.x == 0) {
          mbar_expect_tx(full + next % CC_STAGES, CC_W);
          bulk_g2s(dst, wsrc + next * CC_W, CC_W, full + next % CC_STAGES);
        }
      } else cc_weights(dst, wsrc + next * CC_W);
      cc_activations<G>(dst, reinterpret_cast<const uint8_t*>(act), next, ntok, rows);
    }
    if constexpr (CC_TMA) { if (next < NCH) cp_async_arrive_noinc(full + next % CC_STAGES); }
    else cc_commit();
#if CC_REFILL_FIRST
#if R89_CHORD || R89_CHORD_PR
    if constexpr (R89_CHORD != 0 || (R89_CHORD_PR != 0 && FAST))
      cc_consume_r89<G, NACC, FAST, R89_CHORD, R89_CHORD_PR != 0 && FAST>(smem + (c % CC_STAGES) * CC_SLOT, warp, lane, acc);
    else
#endif
    cc_consume<G, NACC, FAST>(smem + (c % CC_STAGES) * CC_SLOT, warp, lane, acc);
#endif
  }
  if constexpr (!CC_TMA) cc_wait<0>();
  }
  if constexpr (NACC == 2) {
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[tile][gi][0][j] += acc[tile][gi][1][j];
  }
  if constexpr (KH) {
    // r179: publish this half's FP32 sums, then take the unit's ticket. The second arriver adds its partner's half
    // (FP32 addition commutes: the same sum whichever half arrives first), resets the ticket and runs the epilogue.
    static_assert(PH == 2, "r179: K-halves split phase 2 only");
    float4* mine = kpart + half * LG_KH_SLOT4 + threadIdx.x;
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        mine[(tile * G + gi) * CC_THREADS] = make_float4(acc[tile][gi][0][0], acc[tile][gi][0][1], acc[tile][gi][0][2],
                                                          acc[tile][gi][0][3]);
    __threadfence();
    __syncthreads();
    volatile int* arrived = reinterpret_cast<volatile int*>(smem + CC_UNIT_OFF) + 1;
    if (threadIdx.x == 0) {
      const int t = atomicAdd(ticket, 1);
      if (t) { *ticket = 0; __threadfence(); }
      *arrived = t;
    }
    __syncthreads();
    if (!*arrived) return;
    const float4* other = kpart + (half ^ 1) * LG_KH_SLOT4 + threadIdx.x;
#pragma unroll
    for (int tile = 0; tile < CC_TILES; ++tile)
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        float4 o;  // coherent (L2) load: the partner wrote it from another SM
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(o.x), "=f"(o.y), "=f"(o.z), "=f"(o.w)
                     : "l"(other + (tile * G + gi) * CC_THREADS) : "memory");
        acc[tile][gi][0][0] += o.x; acc[tile][gi][0][1] += o.y; acc[tile][gi][0][2] += o.z; acc[tile][gi][0][3] += o.w;
      }
  }
  const float gsc = gs[e] * 9.223372036854775808e18f;
#pragma unroll
  for (int tile = 0; tile < CC_TILES; ++tile) {
    const int ti = rb * (CC_ROWS / 16) + warp * CC_TILES + tile;
    const int r0 = PH == 1 ? ti * 8 + (lane >> 2) : ti * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    float n0 = 0, n1 = 0;
    if constexpr (PH == 2) { n0 = normw[r0] * gsc; n1 = normw[r1] * gsc; }
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = gi * 8 + 2 * (lane & 3) + j;
        if (row < ntok) {
          const long long off = static_cast<long long>(pos0 + row) * 4096;
          if constexpr (PH == 1) {
            const float gate = acc[tile][gi][0][j] * gsc;
            const float up = acc[tile][gi][0][j + 2] * gsc;
            out[off + r0] = __float2bfloat16_rn(gate / (1.f + __expf(-gate)) * up);
          } else {
            out[off + r0] = __float2bfloat16_rn(acc[tile][gi][0][j] * n0);
            out[off + r1] = __float2bfloat16_rn(acc[tile][gi][0][j + 2] * n1);
          }
        }
      }
  }
  if constexpr (PH == 1) {
    // Publish all CTA stores before the expert's completion count. Each
    // output-row tile is disjoint, so only the last arrival releases down.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(ready, 1);
  }

}

template<int PH, bool FAST, bool PARTITION = true>
__global__ void __launch_bounds__(CC_THREADS, CC_MIN_CTAS)
lg_gemm_chord(const uint8_t* __restrict__ w, const float* __restrict__ gs,
    const __nv_bfloat16* __restrict__ act, const int* __restrict__ pair_tok,
    LgTab* __restrict__ tab, const float* __restrict__ normw,
    __nv_bfloat16* __restrict__ out, float* partial, const __grid_constant__ LgMapsV33 maps) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / CC_ROWS;
  const int hi = (tab->n_blocks - tab->hot_blocks) * RB;
  // r179: the class's last kh phase-2 units run as two K-halves each (claims hi - kh .. hi + kh - 1, a unit's halves
  // adjacent): all 4 warps over chunks [16 h, 16 h + 16), merged by the second arriver (cc_unit).
  const int kh = PH == 2 && partial ? min(*reinterpret_cast<const int*>(partial), hi) : 0;
  const int cap = PH == 2 && tab->elastic_phase2 ? int(gridDim.x) :
    CC_CTAS * (LG_POOL_MODEL && tab->hot_min_g == 2 ? tab->phase_cold_ctas[PH - 1] : tab->cold_ctas);
  if (blockIdx.x >= cap) return;
  extern __shared__ __align__(128) uint8_t smem[];
  int* unit = reinterpret_cast<int*>(smem + CC_UNIT_OFF);
  if constexpr (PH == 1) { if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion(); }
  bool first = true;
  for (;;) {
    if (threadIdx.x == 0) *unit = atomicAdd(tab->claim + PH - 1, 1);
    __syncthreads();
    const int v = *unit, q = v - (hi - kh);
    if (v >= hi + kh) break;
    const int u = PH == 2 && q >= 0 ? hi - kh + (q >> 1) : v;
    const int blk = tab->order[u / RB + tab->hot_blocks], rb = u % RB;
    const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
    // The third, lossless bank is natural-K with 64-K contiguous copies.
    const uint8_t* wsrc = w + 2LL * NLOCAL * RB * CC_CHUNKS * CC_W
      + (static_cast<long long>(e) * RB + rb) * CC_CHUNKS * CC_W;
    if (PH == 2 && q >= 0) {
      const int h = q & 1;
      const uint8_t* ws = wsrc + h * (CC_CHUNKS / 2) * CC_W;
      const __nv_bfloat16* ah = act + h * (CC_CHUNKS / 2) * CC_K;
      float4* kp = reinterpret_cast<float4*>(reinterpret_cast<char*>(partial) + LG_KH_PART_BYTE) + (q >> 1) * 2 * LG_KH_SLOT4;
      int* tk = reinterpret_cast<int*>(partial) + LG_KH_TICKET + (q >> 1);
      if (ntok <= 8) cc_unit<PH, 1, FAST, PH == 2>(smem, ws, ah, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk], kp, h, tk);
      else if (ntok <= 16) cc_unit<PH, 2, FAST, PH == 2>(smem, ws, ah, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk], kp, h, tk);
      else cc_unit<PH, 3, FAST, PH == 2>(smem, ws, ah, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk], kp, h, tk);
    } else if (ntok <= 8) cc_unit<PH, 1, FAST>(smem, wsrc, act, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk]);
    else if (ntok <= 16) cc_unit<PH, 2, FAST>(smem, wsrc, act, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk]);
    else cc_unit<PH, 3, FAST>(smem, wsrc, act, pair_tok, pos0, ntok, rb, e, gs, normw, out, first, &tab->cold_done[blk]);
    first = false;
    __syncthreads();
  }
}

// PH 1: w = w1L ([expert][32 row blocks][32 chunks][18432 B]), act = x (rows by token), out = inter.
// PH 2: w = w2L ([expert][16 row blocks][32 chunks][18432 B]), act = inter (rows by pair), out = ybuf.
// A chunk block holds what the consumers read: [64-row group][tile][1 KB] words then [group][tile][128 B]
// scales (PH 1: 4 groups x 4 tiles; PH 2: 8 groups of 32 rows x 2 tiles).
template <int PH, bool FASTSCALE>
__global__ void __launch_bounds__(LG_THREADS, 1)
lg_gemm(const uint8_t* __restrict__ w, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ act,
        const int* __restrict__ pair_tok, LgTab* __restrict__ tab, const float* __restrict__ normw,
        __nv_bfloat16* __restrict__ outbuf, float* __restrict__ partial) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LG_STAGES * LG_SLOT);
  uint64_t* empty = full + LG_STAGES;
  int* uq = reinterpret_cast<int*>(empty + LG_STAGES);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + LG_QD);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lo = LG_DYN ? 0 : tab->range[PH - 1][blockIdx.x];
  const int hi = LG_DYN ? tab->nunits[PH - 1] : tab->range[PH - 1][blockIdx.x + 1];
  if (tid == 0) {
    if (LG_DYN) *qhead = 0;
    for (int s = 0; s < LG_STAGES; ++s) {
      mbar_init(&full[s], 1 + 32);  // the producer's expect_tx, then each lane's cp.async completion
      mbar_init(&empty[s], LG_NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (warp == LG_NC) {
    // ---- producer: per chunk, one 18 KB weight copy and every token's 256-byte activation slice. Lane l copies
    // bytes 16 (l % 16) of rows l / 16, l / 16 + 2, ...: a warp instruction moves two whole rows. Each lane keeps
    // its rows' offsets in registers, so the unrolled copy loop has no dependent loads.
    const int seg = lane & 15, half = lane >> 4;
    int it = 0;
    int head = 0, next = lo;
#if LG_DYN
    if (lane == 0) {
      next = atomicAdd(tab->claim + PH - 1, 1);
      uq[head % LG_QD] = next < hi ? next : -1;
      lg_publish_head(qhead, ++head);
    }
#endif
    for (int serial = lo; ; ++serial) {
      const int u = LG_DYN ? __shfl_sync(0xffffffffu, next, 0) : serial;
      if (u >= hi) break;
      int blk, rb, kh, chunks;
      lg_decode<PH>(tab, u, blk, rb, kh, chunks);
      const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
      uint32_t roff[LG_TOK / 2];  // byte offsets of this lane's rows in act (< 2^32: at most 3072 rows of 8 KB)
#pragma unroll
      for (int j = 0; j < LG_TOK / 2; ++j) {
        const int row = half + 2 * j;
        roff[j] = row < ntok ? static_cast<uint32_t>(PH == 1 ? pair_tok[pos0 + row] : pos0 + row) * 8192u : 0u;
      }
      const bool natural = false;
      const uint8_t* bank = w + (natural ? static_cast<long long>(NLOCAL) * RB * LG_CHUNKS * LG_W : 0);
      const uint8_t* wsrc = bank + (static_cast<long long>(e) * RB + rb) * LG_CHUNKS * LG_W;
      for (int c = 0; c < chunks; ++c, ++it) {
        const int s = it % LG_STAGES;
        mbar_wait(&empty[s], ((it / LG_STAGES) & 1) ^ 1);
        uint8_t* slot = smem + s * LG_SLOT;
        if (lane == 0) {
          mbar_expect_tx(&full[s], LG_W);
          bulk_g2s(slot, wsrc + static_cast<long long>(c + kh * (LG_CHUNKS / 2)) * LG_W, LG_W, &full[s]);
        }
        const uint8_t* abase = reinterpret_cast<const uint8_t*>(act) + (c + kh * (LG_CHUNKS / 2)) * 256 + seg * 16;
        uint8_t* sbase = slot + LG_W + half * LG_XROW + seg * 16;
#pragma unroll
        for (int j = 0; j < LG_TOK / 2; ++j) {
          if (2 * j >= ntok) break;
          if (half + 2 * j < ntok) cp_async16(sbase + 2 * j * LG_XROW, abase + roff[j]);
        }
        cp_async_arrive_noinc(&full[s]);
#if LG_DYN
        if (c == 0) {
          // Claim one unit ahead after the first copy is in flight; publish in this CTA's issue order.
          if (lane == 0) {
            next = atomicAdd(tab->claim + PH - 1, 1);
            uq[head % LG_QD] = next < hi ? next : -1;
            lg_publish_head(qhead, ++head);
          }
          __syncwarp();
        }
#endif
      }
    }
    return;
  }

  // ---- consumers: PH 1 warp w owns 64-row group w / 2, tiles 2(w % 2) and +1; PH 2 warp w owns 32-row group w
  const int wofs = PH == 1 ? (warp >> 1) * 4096 + (warp & 1) * 2048 : warp * 2048;
  const int sofs = LG_UNIT_ROWS * 64 + (PH == 1 ? (warp >> 1) * 512 + (warp & 1) * 256 : warp * 256);
  int it = 0;
  int tail = 0;
  for (int serial = lo; ; ++serial) {
    int u = serial;
#if LG_DYN
    if (lane == 0) {
      while (lg_acquire_head(qhead) <= tail) {}
      u = uq[tail % LG_QD];
    }
    u = __shfl_sync(0xffffffffu, u, 0);
    ++tail;
    if (u < 0) break;
#endif
    int blk, rb, kh, chunks;
    lg_decode<PH>(tab, u, blk, rb, kh, chunks);
    const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
    const int groups = (ntok + 7) >> 3;
#define LG_UNIT(GB) do { \
    if constexpr (false && GB >= 2) { \
      constexpr int TILES = GB <= LG_V33_T4_G ? 4 : 2; \
      if (warp < LG_UNIT_ROWS / (TILES * 16)) \
        lg_unit_v33<PH, GB, TILES, FASTSCALE>(smem, full, empty, it, warp*TILES*1024, LG_UNIT_ROWS*64+warp*TILES*128, lane, warp, e, pos0, ntok, rb, gs, normw, outbuf, blk, kh, chunks, tab, partial); \
      else lg_idle_v33(full, empty, it, lane, chunks); \
    } else lg_unit<PH, GB, FASTSCALE>(smem, full, empty, it, wofs, sofs, lane, warp, e, pos0, ntok, rb, gs, normw, outbuf, blk, kh, chunks, tab, partial); \
  } while (0)
    if (groups <= 1) LG_UNIT(1);
    else if (groups <= 2) LG_UNIT(2);
    else if (groups <= 3) LG_UNIT(3);
    else if (groups <= 4) LG_UNIT(4);
    else if (groups <= 6) LG_UNIT(6);
    else if (groups <= 8) LG_UNIT(8);
    else LG_UNIT(12);
#undef LG_UNIT
  }
}

#if LG_WG
template <int PH, bool FASTSCALE>
__global__ void __launch_bounds__(384, 1)
lg_gemm_hot(const uint8_t* __restrict__ w, const float* __restrict__ gs,
            LgTab* __restrict__ tab, const float* __restrict__ normw,
            __nv_bfloat16* __restrict__ outbuf, const __grid_constant__ LgHotMaps maps LG_GATHER_PARAMS) {
  constexpr int RB = (PH == 1 ? 8192 : 4096) / LG_UNIT_ROWS;
  const int cap = PH == 2 && tab->elastic_phase2 ? min(int(gridDim.x), tab->hot_blocks * RB) :
    LG_POOL_MODEL && tab->hot_min_g == 2 ? tab->phase_hot_ctas[PH - 1] : tab->hot_ctas;
  if (blockIdx.x >= cap) return;
  const int hi = tab->hot_blocks * RB;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LG_STAGES * LG_HOT_SLOT);
  uint64_t* empty = full + LG_STAGES;
  int* uq = reinterpret_cast<int*>(empty + LG_STAGES);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + LG_QD);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    *qhead = 0;
    for (int s = 0; s < LG_STAGES; ++s) {
      mbar_init(&full[s], LG_INGATHER == 2 && PH == 1 ? 1 + 32 : 1);  // r63 mode 2: + the producer lanes' cp.async
      mbar_init(&empty[s], LG_NC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr(PH == 1) { if(tid == 0) cudaTriggerProgrammaticLaunchCompletion(); }
  __syncthreads();
  if (warp >= LG_NC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
    if (warp > LG_NC) {
      return;
    }
    int it = 0, head = 0, next = 0;
    if (lane == 0) {
      next = atomicAdd(tab->hot_claim + PH - 1, 1);
      uq[head % LG_QD] = next < hi ? next : -1;
      lg_publish_head(qhead, ++head);
    }
    for (;;) {
      const int u = __shfl_sync(0xffffffffu, next, 0);
      if (u >= hi) break;
      const int blk = tab->order[u / RB], rb = u % RB;
      const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk];
#if LG_INGATHER
#else
      const int g = (tab->blk_ntok[blk] + 7) / 8;
#endif
      const uint8_t* bank = w + static_cast<long long>(NLOCAL) * RB * LG_CHUNKS * LG_W;
      const uint8_t* wsrc = bank + (static_cast<long long>(e) * RB + rb) * LG_CHUNKS * LG_W;
      const int c_end = LG_CHUNKS; // R151 K2: half-relative claim end (full 32; future halves 16)
      for (int c = 0; c < c_end; ++c, ++it) {
        const int s = it % LG_STAGES;
        mbar_wait(&empty[s], ((it / LG_STAGES) & 1) ^ 1);
        uint8_t* slot = smem + s * LG_HOT_SLOT;
        if (lane == 0) {
#if LG_INGATHER == 2
#else
          mbar_expect_tx(&full[s], LG_W + g * 8 * 256);
#endif
          bulk_g2s(slot, wsrc + static_cast<long long>(c) * LG_W, LG_W, &full[s]);
        }
        if constexpr(PH == 2) {
#if LG_H2_RELEASE
          // Stage 2: wait for this unit's block only (all its phase-1 units, every consumer warp).
          if (c == 0 && lane == 0) {
            const int* rdy = &tab->cold_done[blk];
            int done;
            do {
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(done) : "l"(rdy) : "memory");
            } while (done < (8192 / LG_UNIT_ROWS) * LG_NC);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
#endif
        }
        if (lane == 0) {
#if LG_INGATHER == 2
#else
          lg_tma_wg(slot + LG_W, &maps.wg[g - 2], c, pos0, &full[s]);
#endif
          if (c == c_end - LG_LATE_CLAIM) { // R151 K2: half-relative late claim (24 today; 8 on a future half)
            next = atomicAdd(tab->hot_claim + PH - 1, 1);
            uq[head % LG_QD] = next < hi ? next : -1;
            lg_publish_head(qhead, ++head);
          }
        }
      }
    }
#if LG_H2_RELEASE
    if constexpr (PH == 2) { if (lane == 0) cudaGridDependencySynchronize(); }
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
  int it = 0, tail = 0;
  for (;;) {
    int u = 0;
    if (lane == 0) {
      while (lg_acquire_head(qhead) <= tail) {}
      u = uq[tail % LG_QD];
    }
    u = __shfl_sync(0xffffffffu, u, 0);
    ++tail;
    if (u < 0) break;
    const int blk = tab->order[u / RB], rb = u % RB;
    const int e = tab->blk_e[blk], pos0 = tab->blk_pos0[blk], ntok = tab->blk_ntok[blk];
#define HOT_UNIT(G) lg_unit_wg<PH, G, FASTSCALE>(smem, full, empty, it, lane, warp, e, pos0, ntok, rb, gs, normw, outbuf, LG_CHUNKS, &tab->cold_done[blk])
    switch ((ntok + 7) / 8) {
      case 2: HOT_UNIT(2); break;
      case 3: HOT_UNIT(3); break;
      case 4: HOT_UNIT(4); break;
      case 5: HOT_UNIT(5); break;
      case 6: HOT_UNIT(6); break;
      case 7: HOT_UNIT(7); break;
      case 8: HOT_UNIT(8); break;
      case 9: HOT_UNIT(9); break;
      case 10: HOT_UNIT(10); break;
      case 11: HOT_UNIT(11); break;
      case 12: HOT_UNIT(12); break;
#if LG_BIG_BLOCK
      case 13: HOT_UNIT(13); break;
#endif
    }
#undef HOT_UNIT
  }
}
#endif


// out[t] = sum over t's local pairs of weight * y * rsqrt(mean(y^2) + 1e-8), y as the BF16 values written.
__global__ void __launch_bounds__(256) lg_finish(const int* __restrict__ flatpos, const float* __restrict__ topk_w,
                                                 const __nv_bfloat16* __restrict__ ybuf, __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[8][TOPK];
  int pos[TOPK];
  float ss[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    ss[s] = 0.f;
    if (pos[s] >= 0) {
      const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 u = yp[h];
        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
          ss[s] += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], d);
    if (lane == 0) red[warp][s] = ss[s];
  }
  __syncthreads();
  float accv[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += red[wi][s];
    const float scale = topk_w[tok * TOPK + s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
    const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = yp[h];
      const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
        accv[h * 8 + 2 * q] += scale * f.x;
        accv[h * 8 + 2 * q + 1] += scale * f.y;
      }
    }
  }
  uint32_t packed[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 16);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  op[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

// r109 V2: single-read lg_finish. Same values, same arithmetic, bit-identical.
// Each thread's 16 uint4 of y (2 per pair) stay in registers across the reduction;
// topk_w is read with flatpos at entry. <= 128 regs at 256 threads, no spills.
__global__ void __launch_bounds__(256) lg_finish_single(const int* __restrict__ flatpos, const float* __restrict__ topk_w,
                                                 const __nv_bfloat16* __restrict__ ybuf, __nv_bfloat16* __restrict__ out) {
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[8][TOPK];
  int pos[TOPK];
  float wgt[TOPK];
  uint4 yreg[TOPK][2];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = flatpos[tok * TOPK + s];
    wgt[s] = topk_w[tok * TOPK + s];
    if (pos[s] >= 0) {
      const uint4* yp = reinterpret_cast<const uint4*>(ybuf + static_cast<long long>(pos[s]) * 4096 + tid * 16);
      yreg[s][0] = yp[0];
      yreg[s][1] = yp[1];
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float ss = 0.f;
    if (pos[s] >= 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 u = yreg[s][h];
        const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (lane == 0) red[warp][s] = ss;
  }
  __syncthreads();
  float accv[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) accv[q] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += red[wi][s];
    const float scale = wgt[s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 u = yreg[s][h];
      const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[q]));
        accv[h * 8 + 2 * q] += scale * f.x;
        accv[h * 8 + 2 * q + 1] += scale * f.y;
      }
    }
  }
  uint32_t packed[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(accv[2 * q], accv[2 * q + 1]);
    packed[q] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint4* op = reinterpret_cast<uint4*>(out + static_cast<long long>(tok) * 4096 + tid * 16);
  op[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  op[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

template <bool FAST>
void launch_large(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& topk_w, const torch::Tensor& w1,
                  const torch::Tensor& gs1, const torch::Tensor& w2, const torch::Tensor& gs2, const torch::Tensor& normw,
                  torch::Tensor& inter, torch::Tensor& ybuf, torch::Tensor& out, torch::Tensor& tab,
                  torch::Tensor& pair_tok, torch::Tensor& flatpos, torch::Tensor& partial,
                  int local_start, const int* ls_ptr, bool routed, const torch::Tensor& pregathered) {
  const int M = x.size(0);
  const auto* gpu_props = at::cuda::getCurrentDeviceProperties();
  const int ncta = std::min(gpu_props->multiProcessorCount, LG_MAXCTA);
  // H100 SXM: 3.35 TB/s; H200: 4.8 TB/s. Static device metadata is
  // graph-safe. Normalize only the sharing guard; preserve the measured
  // short-block pool and do not read input values on the host.
  const float cold_bw_factor = gpu_props->totalGlobalMem >= (120ull << 30) ? 0.70f : 1.0f;
  auto stream = at::cuda::getCurrentCUDAStream();
  LgTab* tp = reinterpret_cast<LgTab*>(tab.data_ptr());
  TORCH_CHECK(M <= 384, "the large path takes at most MOE_LARGE_MAX tokens");
  TORCH_CHECK(!partial.numel() || partial.numel() * 4 >= LG_KH_BUF_BYTES, "r179: K-half workspace too small");
  if (!routed)  // dl_v57r: otherwise lg_route already ran on the side stream (moe_large_route)
    lg_route<<<1, LGR_THREADS, 0, stream>>>(ids.data_ptr<int>(), M * TOPK, local_start, ls_ptr, ncta, cold_bw_factor, tp,
                                     pair_tok.data_ptr<int>(), flatpos.data_ptr<int>(), 0,
                                     partial.numel() ? reinterpret_cast<int*>(partial.data_ptr()) : nullptr);
  if constexpr (LG_V33_ON && LG_V33_TMA) {
    if (M >= 128) {
      // r109 V1: the fused Triton kernel already wrote the gathered rows; skip lg_gather_fp.
      const bool have_preg = pregathered.defined() && pregathered.numel() > 0;
      auto gathered = have_preg ? pregathered : torch::empty_like(inter);
      auto* xp = reinterpret_cast<__nv_bfloat16*>(gathered.data_ptr());
      const auto maps1 = lg_maps_v33(xp, M * TOPK);
      const auto maps2 = lg_maps_v33(inter.data_ptr(), M * TOPK);
#if LG_INGATHER
#else
#define LG_GATHER_ARGS1
#define LG_GATHER_ARGS2
#if LG_GATHER_FP
      if (!have_preg) {
        lg_gather_fp<<<(M * TOPK + 1) / 2, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x.data_ptr()),
          flatpos.data_ptr<int>(), M * TOPK, reinterpret_cast<uint4*>(xp));
      }
#endif
#endif

#if LG_WG
      static_assert(LG_DYN && LG_UNIT_ROWS == 256 && !LG_SPLIT, "split worker needs v39 row units");
      const auto hm1 = lg_hot_maps(xp, M * TOPK);
      const auto hm2 = lg_hot_maps(inter.data_ptr(), M * TOPK);
#if LG_HOT_MODE == 3
#else
      auto h1 = lg_gemm_hot<1, FAST>;
      auto h2 = lg_gemm_hot<2, FAST>;
      auto c1 = lg_gemm_chord<1, FAST, true>;
      auto c2 = lg_gemm_chord<2, FAST, true>;
      cudaFuncSetAttribute(h1, cudaFuncAttributeMaxDynamicSharedMemorySize, LG_HOT_SMEM);
      cudaFuncSetAttribute(h2, cudaFuncAttributeMaxDynamicSharedMemorySize, LG_HOT_SMEM);
      cudaFuncSetAttribute(c1, cudaFuncAttributeMaxDynamicSharedMemorySize, CC_SMEM);
      cudaFuncSetAttribute(c2, cudaFuncAttributeMaxDynamicSharedMemorySize, CC_SMEM);
      auto hs = LG_HOT_MODE == 1 ? at::cuda::getStreamFromPool(false, x.get_device()) : stream;
      if (LG_HOT_MODE == 1 && hs == stream) hs = at::cuda::getStreamFromPool(false, x.get_device());
      at::cuda::CUDAEvent ready, joined;
      if (LG_HOT_MODE == 1) { ready.record(stream); ready.block(hs); }
      h1<<<ncta, 384, LG_HOT_SMEM, hs>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), tp,
        nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), hm1 LG_GATHER_ARGS1);
      cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed=1;
      cudaLaunchConfig_t hcfg{}; hcfg.gridDim=ncta; hcfg.blockDim=384; hcfg.dynamicSmemBytes=LG_HOT_SMEM; hcfg.stream=hs; hcfg.attrs=&attr; hcfg.numAttrs=1;
      auto herr=cudaLaunchKernelEx(&hcfg,h2,w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), tp,
        normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), hm2 LG_GATHER_ARGS2);
      TORCH_CHECK(herr==cudaSuccess,cudaGetErrorString(herr));
      c1<<<ncta * CC_CTAS, CC_THREADS, CC_SMEM, stream>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), pair_tok.data_ptr<int>(), tp,
        nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), partial.data_ptr<float>(), maps1);
      cudaLaunchConfig_t ccfg{}; ccfg.gridDim=ncta * CC_CTAS; ccfg.blockDim=CC_THREADS; ccfg.dynamicSmemBytes=CC_SMEM; ccfg.stream=stream; ccfg.attrs=&attr; ccfg.numAttrs=1;
      auto cerr=cudaLaunchKernelEx(&ccfg,c2,w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), pair_tok.data_ptr<int>(), tp,
        normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), partial.data_ptr<float>(), maps2);
      TORCH_CHECK(cerr==cudaSuccess,cudaGetErrorString(cerr));
      if (LG_HOT_MODE == 1) { joined.record(hs); joined.block(stream); }
#endif
#endif
      if (M <= 128)  // r109 V2 (r168 R): the single-read finish where its CTAs fit one per SM (T = 128)
        lg_finish_single<<<M, 256, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      else
      lg_finish<<<M, 256, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      return;
    }
  }
  const size_t sm = LG_SMEM;
  auto k1 = lg_gemm<1, FAST>;
  auto k2 = lg_gemm<2, FAST>;
  cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
  k1<<<ncta, LG_THREADS, sm, stream>>>(w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(),
                                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), pair_tok.data_ptr<int>(), tp,
                                       nullptr, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), partial.data_ptr<float>());
  k2<<<ncta, LG_THREADS, sm, stream>>>(w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(),
                                       reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), pair_tok.data_ptr<int>(), tp,
                                       normw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr()), partial.data_ptr<float>());
  lg_finish<<<M, 256, 0, stream>>>(flatpos.data_ptr<int>(), topk_w.data_ptr<float>(),
                                   reinterpret_cast<const __nv_bfloat16*>(ybuf.data_ptr()),
                                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

}  // namespace

// Each build carries one scale path: OKC_FAST=1 (one-IMAD E4M3 scales, every code finite, positive and normal)
// or OKC_FAST=0 (the hardware conversion), chosen by prepare() from the weights.
#ifndef OKC_FAST
#define OKC_FAST 1
#endif
constexpr bool kFast = OKC_FAST != 0;

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor ecount, torch::Tensor out, torch::Tensor counter, torch::Tensor dyn, torch::Tensor norm_ss, int64_t fuse_norm, torch::Tensor ss0,
                 torch::Tensor ss1, torch::Tensor prof, torch::Tensor route_ready, torch::Tensor local_start, bool fast_scales) {
  TORCH_CHECK(fast_scales == kFast, "this build has the other scale path");
  const int M = x.size(0);
  const int* ls = local_start.data_ptr<int>();
  dispatch<kFast>(M, x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, ecount, out, counter, dyn, norm_ss, static_cast<int>(fuse_norm), ss0, ss1, prof, ls, reinterpret_cast<const unsigned long long*>(route_ready.data_ptr()));
}

void moe_large(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
               torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
               torch::Tensor out, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos, torch::Tensor partial, torch::Tensor local_start,
               bool fast_scales, bool routed, torch::Tensor pregathered) {
  TORCH_CHECK(fast_scales == kFast, "this build has the other scale path");
  launch_large<kFast>(x, ids, topk_w, w1, gs1, w2, gs2, normw, inter, ybuf, out, tab, pair_tok, flatpos, partial,
                      0, local_start.data_ptr<int>(), routed, pregathered);
}

// dl_v57r: the routing table alone, launched on the side stream right after the routing (same kernel, same arguments).
void moe_large_route(torch::Tensor ids, int64_t m, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos,
                     torch::Tensor local_start, torch::Tensor kh_buf, int64_t kh) {
  TORCH_CHECK(!kh_buf.numel() || kh_buf.numel() * kh_buf.element_size() >= LG_KH_BUF_BYTES, "r179: K-half workspace too small");
  const auto* gpu_props = at::cuda::getCurrentDeviceProperties();
  const int ncta = std::min(gpu_props->multiProcessorCount, LG_MAXCTA);
  const float cold_bw_factor = gpu_props->totalGlobalMem >= (120ull << 30) ? 0.70f : 1.0f;
  TORCH_CHECK(m <= 384, "lg_route: at most MOE_LARGE_MAX tokens");
  // dl_v59r: a PDL launch behind the routing kernel (griddepcontrol.wait before the ids) cut the post-routing
  // latency by ~2 us but failed graph replays from 64 tokens (the cuBLAS-router path): not used.
  // r136: table only (empty maps: the pre-expert norm places the pairs beside this kernel). lg_route then holds the
  // most dynamic shared memory a block may, so it owns its SM and no CTA of that norm lands beside it and waits for it.
  int r136_smem = 0;
  if (!pair_tok.numel()) {
    static int opt = -1;
    if (opt < 0) {
      cudaFuncAttributes a{};
      const int dyn = cudaFuncGetAttributes(&a, lg_route) == cudaSuccess
                          ? static_cast<int>(gpu_props->sharedMemPerBlockOptin) - static_cast<int>(a.sharedSizeBytes) : 0;
      opt = dyn > 0 && cudaFuncSetAttribute(lg_route, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn) == cudaSuccess ? dyn : 0;
    }
    r136_smem = opt;
  }
  lg_route<<<1, LGR_THREADS, r136_smem, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(),
      static_cast<int>(m) * TOPK, 0, local_start.data_ptr<int>(), ncta, cold_bw_factor,
      reinterpret_cast<LgTab*>(tab.data_ptr()), pair_tok.numel() ? pair_tok.data_ptr<int>() : nullptr,
      flatpos.numel() ? flatpos.data_ptr<int>() : nullptr, static_cast<int>(kh),
      kh_buf.numel() ? reinterpret_cast<int*>(kh_buf.data_ptr()) : nullptr);
}

__global__ void mark_routing_ready_kernel(unsigned long long* ready, const unsigned long long* counter) {
  if (threadIdx.x == 0) { const auto next = ld_acquire(counter) / FCTA * FCTA + FCTA; __threadfence(); atomicExch(ready, next); }
}
void mark_routing_ready(torch::Tensor ready, torch::Tensor counter) {
  mark_routing_ready_kernel<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<unsigned long long*>(ready.data_ptr()), reinterpret_cast<const unsigned long long*>(counter.data_ptr()));
}
int64_t large_tab_bytes() { return sizeof(LgTab); }
int64_t max_fused_tokens() { return MAX_FUSED_TOKENS; }
"""

MOE_CPP_SRC = """
void mark_routing_ready(torch::Tensor, torch::Tensor);
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
                 torch::Tensor ecount, torch::Tensor out, torch::Tensor counter, torch::Tensor dyn, torch::Tensor norm_ss, int64_t fuse_norm, torch::Tensor ss0,
                 torch::Tensor ss1, torch::Tensor prof, torch::Tensor route_ready, torch::Tensor local_start, bool fast_scales);
void moe_large(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor gs1,
               torch::Tensor w2, torch::Tensor gs2, torch::Tensor normw, torch::Tensor inter, torch::Tensor ybuf,
               torch::Tensor out, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos, torch::Tensor partial, torch::Tensor local_start,
               bool fast_scales, bool routed, torch::Tensor pregathered);
void moe_large_route(torch::Tensor ids, int64_t m, torch::Tensor tab, torch::Tensor pair_tok, torch::Tensor flatpos,
                     torch::Tensor local_start, torch::Tensor kh_buf, int64_t kh);
int64_t large_tab_bytes();
int64_t max_fused_tokens();
"""


_moe_module = None
_moe_module_static = None
_moe_fast = True


def _ext_name(tag, cflags):
    """An extension name that hashes the sources and every flag."""
    key = hashlib.sha256((MOE_CPP_SRC + MOE_CUDA_SRC + " ".join(cflags)).encode()).hexdigest()[:16]
    return f"okc_moe_pkg_{key}_{tag}_f{int(_moe_fast)}"


def _moe_ext(fast=None):
    """The MoE kernels, built with the one scale path prepare() chose from the weights (K23b's flags)."""
    global _moe_module, _moe_fast
    if _moe_module is None:
        if fast is not None:
            _moe_fast = fast
        cflags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                               f"-DOKC_FAST={int(_moe_fast)}", f"-DBANKS={R68_BANKS}", "-DLG_V33=1", "-DLG_V33_TMA=1", "-DLG_V33_TMA_MIN_G=4", "-DLG_V33_T4_G=0",
                               "-DLG_HOT_MODE=1", "-DLG_HOT_MIN_G=4", "-DLG_BIG_BLOCK=1", "-DLG_HOT_RATE=145", "-DLG_WG_DEPTH=2",
                               "-DLG_WG_CHUNK_BATCH=2", "-DLG_COLD_PRUNE=1", '-DCC_WARPS=4', '-DCC_CTAS=4', '-DCC_STAGES=3', '-DCC_MIN_CTAS=4', '-DCC_INTERLEAVED=1', '-DCC_ROW_TILE=128', '-DCC_DIRECT=0', '-DCC_TMA=1', '-DCC_K_TILE=128', '-DLG_PRMT=1', '-DLG_DESC_INC=1', '-DLG_H2_RELEASE=1', '-DCC_REFILL_FIRST=1', '-DLG_GATHER_FP=1', '-DLG_DESC64=1', f"-DR89_HOT={R89_DEC[0]}", f"-DR89_CHORD={R89_DEC[1]}", f"-DR89_CHORD_PR={R89_DEC[2]}", f"-DR89_FUSED={R89_DEC[3]}", "-DMOE_SELF_MARK=1"]
        _moe_module = load_inline(
            name=_ext_name("dyn", cflags), cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC,
            functions=["moe_forward", "moe_large", "moe_large_route", "large_tab_bytes", "mark_routing_ready"],
            extra_cuda_cflags=cflags, extra_ldflags=["-lcuda"])
    return _moe_module


def _moe_ext_static(fast=None):
    """Strided-static twin, with a second epilogue warp active only at M==1 (K23b's flags)."""
    global _moe_module_static, _moe_fast
    if _moe_module_static is None:
        if fast is not None:
            _moe_fast = fast
        cflags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                               f"-DOKC_FAST={int(_moe_fast)}", f"-DBANKS={R68_BANKS}", "-DLG_V33=1", "-DLG_V33_TMA=1", "-DLG_V33_TMA_MIN_G=4", "-DLG_V33_T4_G=0",
                               "-DLG_HOT_MODE=1", "-DLG_HOT_MIN_G=4", "-DLG_BIG_BLOCK=1", "-DLG_HOT_RATE=145", "-DLG_WG_DEPTH=2",
                               "-DLG_WG_CHUNK_BATCH=2", "-DLG_COLD_PRUNE=1", '-DCC_WARPS=4', '-DCC_CTAS=4', '-DCC_STAGES=3', '-DCC_MIN_CTAS=4', '-DCC_INTERLEAVED=1', '-DCC_ROW_TILE=128', '-DCC_DIRECT=0', '-DCC_TMA=1', '-DCC_K_TILE=128', '-DLG_PRMT=1', '-DLG_DESC_INC=1', '-DLG_H2_RELEASE=1', '-DCC_REFILL_FIRST=1', '-DLG_GATHER_FP=1', '-DLG_DESC64=1', f"-DR89_HOT={R89_DEC[0]}", f"-DR89_CHORD={R89_DEC[1]}", f"-DR89_CHORD_PR={R89_DEC[2]}", f"-DR89_FUSED={R89_DEC[3]}", "-DDYN=0", "-DSEPI2=1", "-DMOE_SELF_MARK=1"]
        _moe_module_static = load_inline(
            name=_ext_name("static", cflags), cpp_sources=MOE_CPP_SRC, cuda_sources=MOE_CUDA_SRC,
            functions=["moe_forward", "moe_large", "moe_large_route", "large_tab_bytes", "mark_routing_ready"],
            extra_cuda_cflags=cflags, extra_ldflags=["-lcuda"])
    return _moe_module_static


def _codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> uint8 [..., K] of E2M1 codes (element 2i in the low nibble)."""
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)


# Word bit positions of each code's (m, e0, e1, s), in register order: row g K+0, K+1 | row g+8 K+0, K+1 |
# row g K+2, K+3 | row g+8 K+2, K+3 (low / high BF16 of each pair). Decoded by dequant_word.
_BITS = ((0, 1, 2, 9), (16, 17, 18, 25), (4, 5, 6, 13), (20, 21, 22, 29),
         (10, 11, 12, 19), (26, 27, 28, 3), (14, 7, 8, 15), (30, 23, 24, 31))


def _tiles(codes: torch.Tensor, sf: torch.Tensor):
    """One expert's weights in tiles of 16 rows (rows already in tile order): codes uint8 [T*16, 4096],
    scales [T*16, 256]. Returns words uint8 [T, 32 chunks, 1024] and scales uint8 [T, 32 chunks, 128].

    The mma A fragment of lane (g, t) at k16 step s of chunk c covers rows g and g+8 at K
    128c + 32t + 4s + (0..3): one 32-bit word whose four BF16-pair registers (row g K+0/1, row g+8 K+0/1,
    row g K+2/3, row g+8 K+2/3) have their code bits (m, e0, e1, s) at _BITS (see dequant_word). A lane's
    8 words per chunk are contiguous (32 B), then the next lane's. Its 4 scale bytes: row g blocks 2t, 2t+1, row g+8 blocks
    2t, 2t+1 (blocks of the chunk)."""
    tiles = codes.shape[0] // 16
    v = codes.view(tiles, 2, 8, 32, 4, 8, 4).to(torch.int64)  # [tile, top/bottom, g, chunk, t, s, i]
    top, bot = v[:, 0], v[:, 1]
    words = torch.zeros_like(top[..., 0])  # [tile, g, chunk, t, s]
    for code, bits in zip((top[..., 0], top[..., 1], bot[..., 0], bot[..., 1],
                           top[..., 2], top[..., 3], bot[..., 2], bot[..., 3]), _BITS):
        for j, pos in enumerate(bits):  # code bit j: m, e0, e1, s
            words |= ((code >> j) & 1) << pos
    words = words.where(words < 2**31, words - 2**32).to(torch.int32)
    words = words.permute(0, 2, 1, 3, 4).reshape(tiles, 32, 256).view(torch.uint8)  # [tile, chunk, lane, s]
    sc = sf.view(torch.uint8).view(tiles, 2, 8, 32, 4, 2).permute(0, 3, 2, 4, 1, 5).reshape(tiles, 32, 128)
    return words, sc


def _large_layout(w: torch.Tensor, groups: int, stages: int, res: int, tiles: int) -> torch.Tensor:
    """The large-batch path's layout from the fused kernel's stage blocks ([expert][128 groups][stages][9216 B],
    each block [res][tile][1 KB] words then [res][tile][128 B] scales): [expert][row block][32 chunks][18432 B],
    a chunk being [group][tile][1 KB] words then [group][tile][128 B] scales for the row block's `groups` groups
    at one K chunk (stage, res). The same bytes, reordered."""
    E = w.shape[0]
    rbs = 128 // groups
    v = w.view(E, rbs, groups, stages, 9216)
    words = v[..., :8192].reshape(E, rbs, groups, stages, res, tiles, 1024).permute(0, 1, 3, 4, 2, 5, 6)
    scales = v[..., 8192:].reshape(E, rbs, groups, stages, res, tiles, 128).permute(0, 1, 3, 4, 2, 5, 6)
    return torch.cat((words.reshape(E, rbs, stages * res, groups * tiles * 1024),
                      scales.reshape(E, rbs, stages * res, groups * tiles * 128)), dim=-1).contiguous()


def _tiles_natural(codes: torch.Tensor, sf: torch.Tensor):
    """Natural-K packing for the mma.sync large consumer (lossless, same 9-op _BITS positions).

    Lane (g, t), k16 step s holds rows g/g+8 at K = 128c + 16s + {2t, 2t+1, 2t+8, 2t+9},
    the mma.sync A-fragment order, so dequant_word feeds mma.sync directly. Scales are
    [tile, chunk, g, top/bottom, step] (128 B), shared across t."""
    tiles = codes.shape[0] // 16
    v = codes.view(tiles, 2, 8, 32, 8, 2, 4, 2).to(torch.int64)  # [tile,tb,g,chunk,step,half,t,pair]
    top, bot = v[:, 0], v[:, 1]
    c0 = top[..., 0, :, 0]
    c1 = top[..., 0, :, 1]
    c2 = bot[..., 0, :, 0]
    c3 = bot[..., 0, :, 1]
    c4 = top[..., 1, :, 0]
    c5 = top[..., 1, :, 1]
    c6 = bot[..., 1, :, 0]
    c7 = bot[..., 1, :, 1]
    words = torch.zeros_like(c0)  # [tile, g, chunk, step, t]
    for code, bits in zip((c0, c1, c2, c3, c4, c5, c6, c7), _BITS):
        for j, pos in enumerate(bits):
            words |= ((code >> j) & 1) << pos
    words = words.where(words < 2**31, words - 2**32).to(torch.int32)
    words = words.permute(0, 2, 1, 4, 3).reshape(tiles, 32, 256).view(torch.uint8)
    sc = sf.view(torch.uint8).view(tiles, 2, 8, 32, 8).permute(0, 3, 2, 1, 4).reshape(tiles, 32, 128)
    return words, sc


def _large_layout_natural(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Sixteen natural-K 16-row tiles per 256-row block; one contiguous 18 KB chunk: 16 KB words, 2 KB scales."""
    rbs = words.shape[0] // 16
    w = words.view(rbs, 16, 32, 1024).permute(0, 2, 1, 3).reshape(rbs, 32, 16384)
    sc = scales.view(rbs, 16, 32, 128).permute(0, 2, 1, 3).reshape(rbs, 32, 2048)
    return torch.cat((w, sc), dim=-1).contiguous()



def _v33_large_banks(weights, w1, w2, order13, enabled=True):
    """Original bank followed by the natural-K bank; shared verbatim with decode_layer.

    The second bank is addressed only by v33 multi-group units. Everything
    derived from weights is prepared once; activations/routing remain timed.
    """
    w1L = _large_layout(w1, 4, 16, 2, 4)
    w2L = _large_layout(w2, 8, 8, 4, 2)
    if enabled:
        w1N, w2N = torch.empty_like(w1L), torch.empty_like(w2L)
        for e in range(w1.shape[0]):
            words, sc = _tiles_natural(_codes(weights["w13"][e])[order13], weights["w13_sf"][e][order13])
            w1N[e] = _large_layout_natural(words, sc)
            words, sc = _tiles_natural(_codes(weights["w2"][e]), weights["w2_sf"][e])
            w2N[e] = _large_layout_natural(words, sc)
        w1L, w2L = torch.cat((w1L, w1N), dim=0), torch.cat((w2L, w2N), dim=0)
    return w1L, w2L



def _chord_bank(w):
    """The original lossless bank supplies the 128-K compact pipeline."""
    E = w.shape[0] // 2
    original = w[:E]
    R = original.shape[1]
    words = original[..., :16384]
    scales = original[..., 16384:]
    words = words.reshape(E, R, 32, 2, 8192).permute(0, 1, 3, 2, 4).reshape(E, R * 2, 32, 8192)
    scales = scales.reshape(E, R, 32, 2, 1024).permute(0, 1, 3, 2, 4).reshape(E, R * 2, 32, 1024)
    bank = torch.cat((words, scales), dim=-1).contiguous().reshape_as(original)
    return torch.cat((w, bank), dim=0)


def _r68_block_perm(banks, dev):
    """r68: the byte gather (new byte i = old byte perm[i]) that turns one 9216-B stage block of _tiles' layout
    (8 x 1 KB of words, lane l's 8 words at l * 32; then 8 x 128 B of scales, lane l's 4 bytes at l * 4) into the
    placement consume_stage reads with BANKS = banks.
    1: each warp's words as two 512-B planes, plane h holding lane l's words 4h..4h+3 at h * 512 + l * 16, so a
       quarter-warp's 16-byte loads cover 128 contiguous bytes. Every lane gets the same words: bit-identical.
    2: also lane (g, t)'s k16 step s = 4h + s' covers K 64h + 16t + 4s' + 0..3 of the chunk (scale blocks t and 4 + t)
       instead of 32t + 4s: it takes the old word of lane 4g + 2h + t / 2, step 4 (t % 2) + s', and its scale byte
       2 tb + h holds block 4h + t. The products are the same; the MMAs sum them in other groups."""
    perm = torch.arange(9216, dtype=torch.int64)
    if banks:
        widx = torch.arange(8).view(8, 1, 1, 1, 1)
        h = torch.arange(2).view(1, 2, 1, 1, 1)
        lane = torch.arange(32).view(1, 1, 32, 1, 1)
        sp = torch.arange(4).view(1, 1, 1, 4, 1)
        byte = torch.arange(4).view(1, 1, 1, 1, 4)
        g, t = lane // 4, lane % 4
        src_lane = 4 * g + 2 * h + t // 2 if banks >= 2 else lane
        src_step = 4 * (t % 2) + sp if banks >= 2 else 4 * h + sp
        perm[:8192] = (widx * 1024 + src_lane * 32 + src_step * 4 + byte).flatten()
        if banks >= 2:
            lane = torch.arange(32).view(1, 32, 1, 1)
            g, t = lane // 4, lane % 4
            tb, h = torch.arange(2).view(1, 1, 2, 1), torch.arange(2).view(1, 1, 1, 2)
            perm[8192:] = (8192 + torch.arange(8).view(8, 1, 1, 1) * 128 + (4 * g + 2 * h + t // 2) * 4 + 2 * tb +
                           t % 2).flatten()
    assert torch.equal(perm.sort().values, torch.arange(9216)), "r68: the stage-block gather must be a permutation"
    return perm.to(dev)

def _r89_p15(Q0, Q1):
    """r89 pair-15 repack of today's word pairs (int64 holding uint32 values): the words dequant_pair decodes into
    dequant_word(Q0) and dequant_word(Q1). GF(2)-linear with rank 64: a lossless bijection on the pair's 64 bits."""
    q0 = ((Q0 >> 26 & 0x8) ^ (Q0 >> 8 & 0x00800080) ^ (Q0 >> 6 & 0x00702070) ^ (Q0 & 0x42074207)
          ^ (Q0 << 6 & 0x1C081C00) ^ (Q0 << 8 & 0x80008000) ^ (Q0 << 26 & 0x20000000)
          ^ (Q1 & 0x01800180) ^ (Q1 << 8 & 0x01000100))
    q1 = ((Q0 >> 8 & 0x00810081) ^ (Q0 >> 6 & 0x00400040) ^ (Q0 << 8 & 0x80008000) ^ (Q1 >> 24 & 0x2)
          ^ (Q1 >> 8 & 0x00400040) ^ (Q1 >> 2 & 0x081C081C) ^ (Q1 & 0x80008000) ^ (Q1 << 2 & 0x70207020)
          ^ (Q1 << 8 & 0x07020700))
    return q0, q1

def _r89_x8(w):
    """r89 XOR-8 repack of today's words (int64 holding uint32 values): the word dequant_word_x8 decodes into
    dequant_word(w). Flips bits 7, 8, 14, 15, 23 and 30 as functions of the word: a bijection (rank 32)."""
    d = ((w >> 8 & (1 << 23)) | ((w >> 8 ^ w >> 16) & (1 << 15)) | ((w >> 8 ^ w >> 16 ^ w >> 24) & (1 << 7))
         | (w << 8 & ((1 << 30) | (1 << 14))) | (w >> 8 & (1 << 8)))
    return w ^ d

def _r89_repack(bank, nbytes, shape, axis, dec):
    """r89: repack the code words of every chunk of one bank in place (prepare only, once per bank): the first nbytes
    of each chunk (the scale bytes after them are never touched), as int32 words viewed [..., *shape], where axis
    (size 2) holds the two words a consumer decodes together. dec 1: pair-15 on each pair; dec 2: XOR-8 on every
    word. Words are widened to int64 and masked to 32 bits (an int32 >> is arithmetic)."""
    for e in range(bank.shape[0]):
        v = bank[e][..., :nbytes].contiguous().view(torch.int32)
        w = v.to(torch.int64) & 0xFFFFFFFF
        if dec == 1:
            w = w.view(*w.shape[:-1], *shape)
            ax = axis - len(shape)
            q0, q1 = _r89_p15(w.select(ax, 0), w.select(ax, 1))
            w = torch.stack((q0, q1), dim=ax).reshape(v.shape)
        else:
            w = _r89_x8(w)
        bank[e][..., :nbytes] = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).view(torch.uint8)


def _moe_prepare(weights):
    """The 32 local experts in the fused kernel's stage blocks (a lossless reorder of the NVFP4 codes and scales)."""
    dev = weights["w13"].device
    w1 = torch.empty((LOCAL_EXPERTS, 128, 16, 9216), dtype=torch.uint8, device=dev)  # [expert, unit, stage, block]
    w2 = torch.empty((LOCAL_EXPERTS, 128, 8, 9216), dtype=torch.uint8, device=dev)
    pair = torch.arange(I, device=dev).view(I // 8, 8)
    order13 = torch.cat((pair, pair + I), dim=1).flatten()  # tile j: gate rows 8j..8j+7, then their up rows
    for e in range(LOCAL_EXPERTS):
        words, sc = _tiles(_codes(weights["w13"][e])[order13], weights["w13_sf"][e][order13])  # 512 tiles
        w1[e] = torch.cat((words.view(128, 4, 16, 2, 1024).permute(0, 2, 3, 1, 4).reshape(128, 16, 8192),
                           sc.view(128, 4, 16, 2, 128).permute(0, 2, 3, 1, 4).reshape(128, 16, 1024)), dim=-1)
        words, sc = _tiles(_codes(weights["w2"][e]), weights["w2_sf"][e])  # 256 tiles of 16 rows
        w2[e] = torch.cat((words.view(128, 2, 8, 4, 1024).permute(0, 2, 3, 1, 4).reshape(128, 8, 8192),
                           sc.view(128, 2, 8, 4, 128).permute(0, 2, 3, 1, 4).reshape(128, 8, 1024)), dim=-1)
    # The one-IMAD scale conversion is exact for finite, positive, normal E4M3 codes; anything else takes the
    # hardware-conversion path instead.
    sfs = torch.cat((weights["w13_sf"][:LOCAL_EXPERTS].reshape(-1), weights["w2_sf"][:LOCAL_EXPERTS].reshape(-1))).view(torch.uint8)
    fast = bool(((sfs & 0x78) != 0).all() & ((sfs & 0x80) == 0).all() & (sfs != 0x7F).all())
    w1L, w2L = _v33_large_banks(weights, w1, w2, order13, True)
    w1L, w2L = _chord_bank(w1L), _chord_bank(w2L)
    # r68: the large banks above read 32-B lane groups, so they are built from _tiles' layout first; then the fused
    # banks take consume_stage's conflict-free placement (a byte permutation of every stage block).
    if R68_BANKS:
        perm = _r68_block_perm(R68_BANKS, dev)
        for e in range(LOCAL_EXPERTS):
            w1[e] = w1[e].index_select(2, perm)
            w2[e] = w2[e].index_select(2, perm)
    # r89: the consumers' cheaper decodes read repacked code words (R89_DEC; the scale bytes stay): the hot consumer's
    # natural bank (tiles j, j + 4 of each 18 KB chunk, j in 0-3 and 8-11), the chord's bank (tiles 2w, 2w + 1 of each
    # 9 KB chunk), and the fused stage blocks after the r68 placement (words 2m, 2m + 1). The original bank
    # [0:LOCAL_EXPERTS] (lg_gemm, 33-127 tokens) is never repacked. Each bank exactly once.
    hot, chord, _, fused = R89_DEC
    if hot:
        for wl in (w1L, w2L):
            _r89_repack(wl[LOCAL_EXPERTS:2 * LOCAL_EXPERTS], 16384, (2, 2, 4, 256), 1, hot)
    if chord:
        for wl in (w1L, w2L):
            cb = wl[2 * LOCAL_EXPERTS:3 * LOCAL_EXPERTS]
            _r89_repack(cb.view(LOCAL_EXPERTS, -1, 9216), 8192, (4, 2, 256), 1, chord)
    if fused:
        for wf in (w1, w2):
            _r89_repack(wf, 8192, (1024, 2), 1, fused)
    return {
        "w1": w1, "gs1": weights["w13_gs"][:LOCAL_EXPERTS].float().contiguous(),
        "w2": w2, "gs2": weights["w2_gs"][:LOCAL_EXPERTS].float().contiguous(),
        "w1L": w1L, "w2L": w2L,
        "normw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "fast_scales": fast,
        "kh_buf": torch.zeros((6492160 // 4,), dtype=torch.float32, device=dev),  # r179 v2: the K-half workspace
        "route_ready": torch.zeros(1, dtype=torch.int64, device=dev),
        "counter": torch.zeros(1, dtype=torch.int64, device=dev),  # r46: call counter; every call adds exactly FCTA, each CTA once it has read the pooler sums (no barrier B)
        "ecount": torch.zeros(2 * 3072, dtype=torch.int32, device=dev),  # r46: [parity][64 slot + 32 token counters, one per 128-B line]; the kernel clears the idle parity
        "dyn": torch.zeros(4, dtype=torch.int32, device=dev),  # r46: unit claim counters [parity][phase]; the kernel clears the idle parity
        "normbuf": torch.zeros((MOE_FUSED_MAX,), dtype=torch.float32, device=dev),  # v41: pooler sums, reset by the kernel
        "ss0": torch.zeros((MOE_FUSED_MAX * TOP_K,), dtype=torch.float32, device=dev),  # per-pair sums of squares,
        "ss1": torch.zeros((MOE_FUSED_MAX * TOP_K,), dtype=torch.float32, device=dev),  # by call parity
        "prof": torch.zeros((2 * 2 * NCTA * 9 * 2 + 2 * NCTA * 8,), dtype=torch.int64, device=dev),  # 256 fused CTAs
    }


def _moe_fused(x, topk_weights, topk_ids, local_start, moe, fuse_norm=0):
    tokens = x.shape[0]
    dev = x.device
    # r140 (FA2 / FX1, 9-32 tokens): inter holds the stage-major intermediate (8 x 256 rows of 520 elements) and then x
    # gathered by pair (16 x 256 rows of 264 elements): 524 rows of 4096.
    inter = torch.empty((max(tokens * TOP_K, 524) if tokens > 8 else tokens * TOP_K, I), dtype=torch.bfloat16, device=dev)
    ybuf = torch.empty((tokens * TOP_K, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, H), dtype=torch.bfloat16, device=dev)
    (_moe_ext_static() if tokens == 1 else _moe_ext()).moe_forward(x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
                           moe["w1"], moe["gs1"], moe["w2"], moe["gs2"], moe["normw"], inter, ybuf, moe["ecount"], out,
                           moe["counter"], moe["dyn"], moe["normbuf"], fuse_norm, moe["ss0"], moe["ss1"], moe["prof"], moe["route_ready"],
                           local_start.to(torch.int32).contiguous(), moe["fast_scales"])
    return out


def _moe_large_buffers(tokens, dev):
    """The routing table and pair maps lg_route writes (dl_v57r: allocated before the side-stream fork)."""
    n_pairs = tokens * TOP_K
    return (torch.empty((_moe_ext().large_tab_bytes(),), dtype=torch.uint8, device=dev),
            torch.empty((n_pairs,), dtype=torch.int32, device=dev),
            torch.empty((n_pairs,), dtype=torch.int32, device=dev))


def _moe_large(x, topk_weights, topk_ids, local_start, moe, routed=None, pregathered=None):
    tokens = x.shape[0]
    dev = x.device
    ext = _moe_ext()
    n_pairs = tokens * TOP_K
    inter = torch.empty((n_pairs, I), dtype=torch.bfloat16, device=dev)
    ybuf = torch.empty((n_pairs, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((tokens, H), dtype=torch.bfloat16, device=dev)
    tab, pair_tok, flatpos = routed if routed is not None else _moe_large_buffers(tokens, dev)
    partial = moe["kh_buf"]  # r179 v2: the chord phase-2 K-half workspace (S, tickets, partial sums)
    # r109 V1: pregathered is the fused kernel's gathered buffer (V33 only); empty means gather inside.
    preg = pregathered if pregathered is not None else torch.empty((0,), dtype=torch.bfloat16, device=dev)
    ext.moe_large(x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
                  moe["w1L"], moe["gs1"], moe["w2L"], moe["gs2"], moe["normw"], inter, ybuf, out, tab, pair_tok, flatpos,
                  partial, local_start.to(torch.int32).contiguous(), moe["fast_scales"], routed is not None, preg.contiguous())
    return out


def _sgl_prepare(weights):
    import types
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    sl = slice(0, LOCAL_EXPERTS)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    dev = weights["w13"].device
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=dev)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(dev, max_blocks_per_sm=4),
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
    }


def _sgl_kernel_fn(data, bank):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=bank["norm_w"], eps=1e-8, weight_first=True, slot_expert_ids=local_ids)


def prepare(weights):
    state = _moe_prepare(weights)
    state["local_start"] = torch.zeros(1, dtype=torch.int32, device=weights["w13"].device)
    state["sgl"] = _sgl_prepare(weights)
    _moe_ext(state["fast_scales"])
    _moe_ext_static(state["fast_scales"])
    return state


def kernel_fn(data, state):
    x = data["hidden_states"]
    cfg = data["config"]
    m = x.shape[0]
    if cfg["local_start"] != 0 or cfg["local_count"] != LOCAL_EXPERTS or m > MOE_LARGE_MAX:
        return _sgl_kernel_fn(data, state["sgl"])
    if m > MOE_FUSED_MAX:
        # decode_layer's large path (_ffn): the routing table, then the GEMMs; here both on the one stream.
        routed = _moe_large_buffers(m, x.device)
        _moe_ext().moe_large_route(data["topk_ids"].to(torch.int32).contiguous(), m, *routed, state["local_start"],
                                   state["kh_buf"], R179_KH)
        return _moe_large(x, data["topk_weights"], data["topk_ids"], state["local_start"], state, routed)
    # moe_pkg v2: no mark_routing_ready launch; the fused kernel computes its call's mark (MOE_SELF_MARK).
    return _moe_fused(x, data["topk_weights"], data["topk_ids"], state["local_start"], state)
