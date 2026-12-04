/**
 * \brief Fused W4A16 MoE for small decode / target-verify batches over the Marlin NVFP4 expert bank (SM90).
 *
 * One persistent launch computes an expert-parallel rank's whole MoE block for 1 <= T <= 32 tokens: routing to the
 * local experts, gate/up GEMM, SiLU(gate) * up, down GEMM, the post-expert RMS norm and the top-k weighted sum.
 * Expert weights stream through a TMA ring straight from the Marlin bank (int32 tiles and E4M3-derived scale bytes)
 * that the Marlin MoE runner already holds, so no second copy of the weights exists. A unit is one Marlin tile column
 * (64 rows); its 4-bit codes are decoded in registers into mma.sync A fragments. The FP32 sums are rounded the way
 * the Marlin path rounds both GEMM outputs (BF16 after the K reduction, then times the BF16 global scale), so the
 * result tracks the Marlin runner closely; only the K order of the FP32 sums differs. A FAST scale decode serves banks
 * whose scale bytes are all positive normal E4M3 values; the general decode serves every bank.
 *
 * Grid: 128 CTAs (at most one per SM), each with 16 consumer warps (two 8-warp sub-blocks per ring slot), a weight warp
 * (TMA copies of the tiles and scales), an activation warp (bulk copies of the token rows, and the phase-2 readiness
 * waits, so the weight stream never stalls on them) and an epilogue warp. CTAs claim units dynamically from global
 * counters, so the result never depends on how many CTAs are resident at once; a fully resident grid is what makes it
 * fast (prepare() reports residency). CTAs synchronize through acquire/release counters, not a cooperative launch:
 * per-slot phase-1 completions gate the phase-2 inputs and per-token completions gate the finish. Every call adds
 * exactly 128 arrivals to a monotonic call counter; its value at a call's start selects the per-call counters and
 * sums, so a captured launch replays with no host resets and no extra launch. When every unit spans whole ring
 * revolutions (hidden % 1024 == 0 and intermediate % 2048 == 0) the consumers address each ring slot with constants.
 *
 * The grid is persistent and relies on forward progress of resident CTAs (no CTA waits on work that
 * is not already claimed by a running CTA); the per-pair sums of squares of the post-expert norm accumulate with
 * float atomics, so their order (and the last bits of the result) can vary run to run.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <array>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <map>
#include <mutex>

namespace sglang {

namespace {

constexpr int kMaxTokens = 32;  // tokens per call
constexpr int NCTA = 128;       // persistent CTAs, at most one per SM
constexpr int FCTA = NCTA;      // arrivals every call adds to the call counter
constexpr int kSuperStage = 2;  // 8-warp sub-blocks per ring slot (16 consumer warps)
constexpr int kStages = 4;      // ring depth: about 74 KB of weights in flight per SM
constexpr int QD = 16;          // dynamic unit-queue depth (shared); the weight warp stays < 2 units ahead via the ring
// Per-parity global counters (ints), each on its own 128-byte line so that pollers and the epilogues' increments
// never share one: phase-1 completions of slot k at SLOTS * k, completed phase-2 units of token t at TOK_BASE +
// TOK_STRIDE * t.
constexpr int SLOTS = 32, TOK_BASE = 64 * SLOTS, TOK_STRIDE = 32, ECNT_PARITY = TOK_BASE + TOK_STRIDE * kMaxTokens;
constexpr int WBLOCK = 9216;  // a sub-block's stage: 8 KB of Marlin tiles, then their 1 KB of scale bytes

/// \brief Static shape of one rank's expert block.
template <int kNumLocalExperts, int kHiddenSize, int kIntermediateSize, int kTopK>
struct MoeShape {
  static constexpr int NLOCAL = kNumLocalExperts;
  static constexpr int HIDDEN = kHiddenSize;
  static constexpr int INTER = kIntermediateSize;
  static constexpr int TOPK = kTopK;
  static constexpr int MAXP = kMaxTokens * kTopK;           // both per-pair sum buffers cover every pair of a call
  static constexpr int GROUPS1 = INTER / 64;                // phase-1 units per expert: 64 inter columns
  static constexpr int GROUPS2 = HIDDEN / 64;               // phase-2 units per expert: 64 output rows
  static constexpr int NS1 = HIDDEN / (128 * kSuperStage);  // ring stages per phase-1 unit (8 K slabs per sub-block)
  static constexpr int NS2 = INTER / (256 * kSuperStage);   // ring stages per phase-2 unit (16 K slabs per sub-block)
  static_assert(NLOCAL >= 1 && NLOCAL <= 32, "routing gives each local expert one lane of a warp");
  static_assert(TOPK >= 1 && TOPK <= NLOCAL, "top-k must fit the local experts of a fully local token");
  static_assert(
      HIDDEN % (128 * kSuperStage) == 0 && INTER % (256 * kSuperStage) == 0,
      "a ring stage covers 256 K of the gate/up GEMM and 512 K of the down GEMM");
};

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE uint32_t lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}
// Local copies, not sgl_kernel/mbarrier.cuh: the arrive / expect_tx / wait forms here carry a "memory" clobber.
SGL_DEVICE void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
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
// The same wait as one warp-uniform loop: every lane tests the phase, vote.all makes the outcome uniform and the
// branch back is bra.uni, so no convergence barrier wraps the wait and no WARPSYNC precedes the next mma.sync.
SGL_DEVICE void mbar_wait_warp(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_PHASE:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " vote.sync.all.pred p, p, 0xffffffff;\n"
      " @!p bra.uni WAIT_PHASE;\n}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
// Weights are read once per call: their L2 lines go first, ahead of the activations and the intermediate.
SGL_DEVICE uint64_t l2_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

SGL_DEVICE void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// a * {lo(p), lo(p)} and a * {hi(p), hi(p)}: BF16 pair products with a broadcast scale.
SGL_DEVICE uint32_t bf16x2_mul_lo(uint32_t a, uint32_t p) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
SGL_DEVICE uint32_t bf16x2_mul_hi(uint32_t a, uint32_t p) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// ---------------------------------------------------------------- the Marlin bank, whole tiles
// The bank is what prepare_moe_nvfp4_layer_for_marlin (srt/layers/quantization/marlin_utils_fp4.py) builds; scale
// bytes decode as dequant_fp8_scales (jit/csrc/gemm/marlin/dequant.h).
// Per local expert: w13 int32 [hidden / 16 slabs of K][2 * intermediate / 64 tiles][128 words] (the first half of the
// tiles gate rows, the second half up rows), w2 int32 [intermediate / 16][hidden / 64][128], scale bytes
// [hidden / 16][2 * intermediate] / [intermediate / 16][hidden] (row n of a slab at its 64-row tile's base + (n & 63)'s
// permuted column). Word lane * 4 + nw of a tile holds rows 16 nw + g, 16 nw + g + 8 (lane = 4 g + t) at the slab's K
// 2t, 2t+1, 2t+8, 2t+9: exactly lane (g, t)'s mma.sync A fragment of that 16-row group.
struct BankMaps {
  CUtensorMap w1, sf1, w2, sf2;
};

SGL_DEVICE void
tma4(void* dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, "
      "%4, %5}], [%6], %7;\n" ::"r"(smem_u32(dst)),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}
SGL_DEVICE void
tma5(void* dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, int c4, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, "
      "%4, %5, %6}], [%7], %8;\n" ::"r"(smem_u32(dst)),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(c4),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}
// Phase 1, stage kc of unit (e, grp): SS sub-blocks of 8 slabs, each [slab][gate, up][512 B] (one box) and
// [slab][gate, up][64 B] (one box). Phase 2: SS sub-blocks of 16 slabs, [slab][512 B] and [slab][64 B].
template <int SS>
SGL_DEVICE void tma_w13(uint8_t* stage, const BankMaps& maps, int e, int grp, int kc, uint64_t* bar, uint64_t policy) {
#pragma unroll
  for (int sub = 0; sub < SS; ++sub) {
    const int slab = (kc * SS + sub) * 8;
    tma5(stage + sub * 8192, &maps.w1, 0, grp, 0, slab, e, bar, policy);
    tma5(stage + SS * 8192 + sub * 1024, &maps.sf1, 0, grp, 0, slab, e, bar, policy);
  }
}
template <int SS>
SGL_DEVICE void tma_w2(uint8_t* stage, const BankMaps& maps, int e, int grp, int kc, uint64_t* bar, uint64_t policy) {
#pragma unroll
  for (int sub = 0; sub < SS; ++sub) {
    const int slab = (kc * SS + sub) * 16;
    tma4(stage + sub * 8192, &maps.w2, 0, grp, slab, e, bar, policy);
    tma4(stage + SS * 8192 + sub * 1024, &maps.sf2, 0, grp, slab, e, bar, policy);
  }
}
// Row-major B, natural K: lane L supplies row L & 7 of matrix L >> 3 (K step (L >> 4) & 1, K half (L >> 3) & 1).
SGL_DEVICE void ldsm_x4(const void* p, uint32_t (&b)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
               : "r"(smem_u32(p)));
}

// One Marlin word -> the A fragment's four BF16 pairs (value * 2^-126: sign at bit 15 / 31, magnitude e1 e0 m at 8:6 /
// 24:22). Nibble i holds (row, K) = (g,2t) (g,2t+8) (g+8,2t) (g+8,2t+8) (g,2t+1) (g,2t+9) (g+8,2t+1) (g+8,2t+9):
// register a0 pairs nibbles 0|4, a1 2|6, a2 1|5, a3 3|7, each pair 16 bits apart. A multiply by 2^a + 2^b lays two
// disjoint shifted copies of a masked pair at once; a1 and a3 share q >> 6. 12 integer ops per 8 codes.
// Same bits as marlin_dequant_word in marlin_moe_large_m.cuh (marlin_scale2 as its marlin_scale_pair, per byte).
SGL_DEVICE void marlin_frag(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  const uint32_t r = q >> 6;
  a[0] = ((q & 0x000F000Fu) * 0x1040u) & P;      // magnitude << 6, sign << 12
  a[2] = ((q & 0x00F000F0u) * 0x0104u) & P;      // << 2, << 8
  a[1] = ((r & 0x003C003Cu) * 0x0410u) & P;      // (q >> 6) << 4, << 10
  a[3] = (q & 0x80008000u) | (r & 0x01C001C0u);  // sign in place, magnitude >> 6
}

// Two scale bytes x = lo | hi << 16 -> the BF16 pair the Marlin runner multiplies its dequantized codes by.
template <bool Fast>
SGL_DEVICE uint32_t marlin_scale2(uint32_t x) {
  if constexpr (Fast) return x * 0x10u + 0x38003800u;
  // Exactly the Marlin runner's dequant of FP8 E4M3 scales to a BF16 pair, per byte.
  return ((x & 0x00800080u) << 7) | ((x & 0x007F007Fu) << 4);
}

// The Marlin runner's output rounding: BF16 of the FP32 sum, then BF16 of its product with the global scale.
SGL_DEVICE float mirror_gemm(float acc, float gs) {
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(acc)) * gs));
}
// A down-projection output row times its post-expert norm gain.
SGL_DEVICE float marlin_y_product(float acc, float gs, float weight) {
  return mirror_gemm(acc, gs) * weight;
}

// ---------------------------------------------------------------- the fused kernel
// One persistent kernel, NCTA CTAs x (16 consumer warps + weight warp + epilogue warp + activation warp), one CTA
// per SM:
//   0. every CTA builds the routing in shared memory (pair lists in a stable order)
//   1. gate/up units -> inter (BF16); each slot publishes GROUPS1 completions
//   2. down units -> y (FP32) and per-pair sums of squares; each unit publishes to its tokens' counters
//   3. finish: out[t] = sum over t's local pairs of weight * y * rsqrt(mean(y^2) + eps)
// One TMA ring runs through phases 1 and 2. The weight warp streams phase 2's weights as soon as ring slots free up
// (they don't depend on phase 1); the activation warp fills the same slots' token rows, and only it waits for a
// slot's phase-1 completions before its inter copies. Each stage's full barrier takes one arrival from each copy warp,
// with the bytes it expects. The call counter is never reset: every call adds exactly FCTA arrivals.
//
// Weights are the mma A operand (16 rows), tokens the B operand (8 per group). A unit is 64 rows (phase 1: 64 inter
// columns = their gate tile and up tile; phase 2: 64 output rows); a warp owns a tile pair (two 16-row groups) and a
// 4-slab residue of each sub-block (see Geo).

template <int NSLOT>
struct alignas(16) Shared {
  int counts[32], running[32];
  int n_touched;
  int expert[NSLOT], off[NSLOT + 1];
};

template <typename Shape, int GMAX, int NT, int NSLOT, bool VIRTUAL>
__device__ void build_routing(
    const int* __restrict__ topk_ids,
    int n_pairs,
    int local_start,
    Shared<NSLOT>& sh,
    int16_t* flatpos,
    int16_t* pair_tok,
    int8_t* ids_s) {
  constexpr int NLOCAL = Shape::NLOCAL, TOPK = Shape::TOPK;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // The caller zeroed sh.counts before its last CTA barrier.
  for (int p = tid; p < n_pairs; p += NT) {  // one global read of the routing; the walk reads ids_s
    int e = topk_ids[p] - local_start;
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
    sh.running[lane] = incl - c;
    if constexpr (VIRTUAL) {
      // Virtual slots: an expert with more than CAP pairs spreads over several slots of at most CAP pairs.
      constexpr int CAP = GMAX * 8, PER_EXPERT = kMaxTokens / CAP;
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

SGL_DEVICE unsigned long long ld_relaxed(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE int ld_acquire_s32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE void spin_count(const int* p, int target) {
  while (ld_acquire_s32(p) < target) {
    __nanosleep(64);
  }
}
// Entry `tail` of the shared unit queue, read with warp-uniform control flow: every lane spins on lane 0's view of
// the head and takes lane 0's entry, so the readers' loops stay convergent.
SGL_DEVICE int queue_read(volatile int* qhead, const int* uq, int tail) {
  while (__shfl_sync(0xffffffffu, *qhead, 0) <= tail) {
  }
  __threadfence_block();
  return __shfl_sync(0xffffffffu, uq[tail % QD], 0);
}
// The weight warp's publication of its next claim (lane 0): queue entry `head`, then the head itself.
SGL_DEVICE void queue_publish(int* uq, volatile int* qhead, int& head, int value) {
  uq[head % QD] = value;
  __threadfence_block();
  *qhead = head + 1;
  ++head;
}

// A super-stage is SS consecutive stage blocks (each one 8-warp stage: WBLOCK of weights and scales), fetched with
// SS pairs of TMA copies and consumed by 8 * SS consumer warps: warp w works in sub-block w / 8 exactly as an 8-warp
// kernel would, so the layout is the same for every SS. The super-stage is [SS x 8 KB tiles][SS x 1 KB scales][rows].
template <int GMAX, int SS>
struct Cfg {
  static constexpr int NC = 8 * SS;  // consumer warps
  static constexpr int MMAX = GMAX * 8;
  static constexpr int XB1 = SS * 256, XB2 = SS * 512;      // activation bytes per row per super-stage
  static constexpr int XROW1 = XB1 + 16, XROW2 = XB2 + 16;  // padded: ldmatrix rows on distinct banks
  static constexpr int WB = SS * WBLOCK;
  static constexpr int WW = SS * 8192;                                 // the scales' offset
  static constexpr int STAGE = (WB + MMAX * XROW2 + 127) / 128 * 128;  // sized for phase 2
  static constexpr int NACC = GMAX >= 2 ? 1 : 2;                       // x 2 tiles: four independent MMA chains
  static constexpr int PARTS1 = 2 * SS, PARTS2 = 4 * SS;               // warps sharing a tile's K, per phase
  static constexpr int EPI_FLOATS = 2 * NC * 2 * GMAX * 32 * 4;        // [buffer][warp][tile][group][lane] float4
  static constexpr int THREADS = (NC + 3) * 32;  // + weight warp NC, epilogue warp NC + 1, activation warp NC + 2
};

// Per phase: K slabs (16 deep) per sub-block, bytes per slab (weights, scales), tile pairs per unit, 4-slab residues
// per sub-block. Phase 1's slab is [gate, up][512 B]; a tile pair tp is gate rows 0-31 / 32-63, up 0-31 / 32-63 of
// the unit (tp >> 1 = up, Marlin warp slots 2 (tp & 1), +1). Phase 2's slab is [512 B]; tp = rows 0-31 / 32-63.
template <int PH>
struct Geo {
  static constexpr int SL = PH == 1 ? 8 : 16;
  static constexpr int WS = PH == 1 ? 1024 : 512;
  static constexpr int SC = PH == 1 ? 128 : 64;
  static constexpr int NTP = PH == 1 ? 4 : 2;
  static constexpr int R = 8 / NTP;
};

// An opaque register move: keeps the consumer's per-warp shared-memory offsets in registers instead of letting
// ptxas rematerialize them from threadIdx inside the stage loop.
SGL_DEVICE void pin_offsets(int& a, int& b, int& c) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c));
}

template <int NC>
SGL_DEVICE void consumers_sync() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(NC * 32));
}

// One super-stage's worth of a consumer warp's MMA work, shared by both phases: its tile pair at its four slabs.
// Per slab one LDS.64 reads both 16-row groups' A words, one LDS.32 their four scale bytes (Marlin's permutation puts
// rows g, g + 8 of warp slots 2a, 2a + 1 at bytes 8g + 4a .. +3 as [2a g, 2a+1 g, 2a g+8, 2a+1 g+8]); the B fragments
// of two slabs come from one ldmatrix.x4 per token group. G is compile-time: the MMAs and loads are unconditional.
template <int PH, int GMAX, int G, bool FASTSCALE, int NACC>
SGL_DEVICE void
consume_stage(const uint8_t* st, int woff, int soff, int xoff, int xrow, float (&acc)[2][GMAX][NACC][4]) {
  using GE = Geo<PH>;
  uint2 w[4];
  uint32_t sw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w[j] = *reinterpret_cast<const uint2*>(st + woff + j * GE::WS);
    sw[j] = *reinterpret_cast<const uint32_t*>(st + soff + j * GE::SC);
  }
#pragma unroll
  for (int jp = 0; jp < 2; ++jp) {
    // Rows past the expert's tokens hold stale bytes; they only feed C columns never written.
    uint32_t b[G][4];
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
      ldsm_x4(st + xoff + gi * 8 * xrow + jp * 64, b[gi]);
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int j = 2 * jp + jj;
      uint32_t a0[4], a1[4];
      marlin_frag(w[j].x, a0);
      marlin_frag(w[j].y, a1);
      const uint32_t p0 = marlin_scale2<FASTSCALE>(__byte_perm(sw[j], 0u, 0x4240));  // slot 2a: rows g, g + 8
      const uint32_t p1 = marlin_scale2<FASTSCALE>(__byte_perm(sw[j], 0u, 0x4341));  // slot 2a + 1
      a0[0] = bf16x2_mul_lo(a0[0], p0);
      a0[2] = bf16x2_mul_lo(a0[2], p0);
      a0[1] = bf16x2_mul_hi(a0[1], p0);
      a0[3] = bf16x2_mul_hi(a0[3], p0);
      a1[0] = bf16x2_mul_lo(a1[0], p1);
      a1[2] = bf16x2_mul_lo(a1[2], p1);
      a1[1] = bf16x2_mul_hi(a1[1], p1);
      a1[3] = bf16x2_mul_hi(a1[3], p1);
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        mma_bf16(acc[0][gi][j % NACC], a0[0], a0[1], a0[2], a0[3], b[gi][2 * jj], b[gi][2 * jj + 1]);
        mma_bf16(acc[1][gi][j % NACC], a1[0], a1[1], a1[2], a1[3], b[gi][2 * jj], b[gi][2 * jj + 1]);
      }
    }
  }
}

// One ring stage of a consumer warp: wait for slot s, consume it, release it. The slot's next fill is an async-proxy
// write, so each lane orders its own shared reads before it with a proxy fence and arrives itself (the empty
// barriers count every consumer lane).
template <int PH, int GMAX, int G, bool FASTSCALE, int NACC, int STAGE>
SGL_DEVICE void consume_slot(
    const uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int s,
    uint32_t parity,
    int woff,
    int soff,
    int xoff,
    int xrow,
    float (&acc)[2][GMAX][NACC][4]) {
  mbar_wait_warp(&full[s], parity);
  consume_stage<PH, GMAX, G, FASTSCALE, NACC>(smem + s * STAGE, woff, soff, xoff, xrow, acc);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  mbar_arrive(&empty[s]);
}

// A unit's NS stages for one consumer warp with G token groups. ALIGNED: every unit of the phase starts on ring slot
// 0 and spans whole revolutions, which are unrolled so that each slot's shared addresses and barriers are constants.
// Otherwise whole revolutions from slot 0 are unrolled the same way and a partial revolution loops with the slot as
// its induction variable. The stages, slots, parities, loads, products and MMA order are the same either way.
template <int PH, int GMAX, int G, bool FASTSCALE, int NACC, int NS, int STAGE, bool ALIGNED>
SGL_DEVICE void consume_unit(
    const uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& slot,
    uint32_t& parity,
    int woff,
    int soff,
    int xoff,
    int xrow,
    float (&acc)[2][GMAX][NACC][4]) {
#define CONSUME_SLOT(S) \
  consume_slot<PH, GMAX, G, FASTSCALE, NACC, STAGE>(smem, full, empty, S, parity, woff, soff, xoff, xrow, acc)
  if constexpr (ALIGNED) {
    static_assert(NS % kStages == 0, "an aligned phase spans whole ring revolutions per unit");
#pragma unroll 1
    for (int r = 0; r < NS / kStages; ++r) {
#pragma unroll
      for (int s = 0; s < kStages; ++s)
        CONSUME_SLOT(s);
      parity ^= 1u;
    }
  } else {
    int rem = NS;  // stages of this unit still to consume
#pragma unroll 1
    while (true) {
      if (slot == 0) {
#pragma unroll 1
        while (rem >= kStages) {
#pragma unroll
          for (int s = 0; s < kStages; ++s)
            CONSUME_SLOT(s);
          parity ^= 1u;
          rem -= kStages;
        }
        if (rem == 0) break;
      }
      const int end = min(kStages, slot + rem);  // > slot: rem > 0 and slot < kStages here
      rem -= end - slot;
#pragma unroll 1
      do {
        CONSUME_SLOT(slot);
      } while (++slot < end);
      if (slot == kStages) {
        slot = 0;
        parity ^= 1u;
      }
      if (rem == 0) break;
    }
  }
#undef CONSUME_SLOT
}

// consume_unit for the unit's run-time group count (1..GMAX), each count its own unconditional loop.
template <int PH, int GMAX, bool FASTSCALE, int NACC, int NS, int STAGE, bool ALIGNED>
SGL_DEVICE void consume_unit_g(
    int groups,
    const uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& slot,
    uint32_t& parity,
    int woff,
    int soff,
    int xoff,
    int xrow,
    float (&acc)[2][GMAX][NACC][4]) {
#define CONSUME_UNIT(GG)                                           \
  consume_unit<PH, GMAX, GG, FASTSCALE, NACC, NS, STAGE, ALIGNED>( \
      smem, full, empty, slot, parity, woff, soff, xoff, xrow, acc)
  if (GMAX == 1 || groups <= 1)
    CONSUME_UNIT(1);
  else if (GMAX == 2 || groups == 2)
    CONSUME_UNIT(GMAX >= 2 ? 2 : 1);
  else if (GMAX == 3 || groups == 3)
    CONSUME_UNIT(GMAX >= 3 ? 3 : 1);
  else
    CONSUME_UNIT(GMAX >= 4 ? 4 : 1);
#undef CONSUME_UNIT
}

// Staging is [buffer][part * tile pairs + tile pair == consumer warp][tile][group][lane][float4].
// Keeping lane next to float4 makes each shared vector access contiguous within an eight-lane wavefront.
template <int GMAX, int NC>
SGL_DEVICE void publish_unit(
    float* stg,
    uint64_t* epi_full,
    uint64_t* epi_empty,
    int& unit,
    int warp,
    int lane,
    const float (&tot)[2][GMAX][4]) {
  const int b = unit & 1;
  mbar_wait_warp(&epi_empty[b], ((unit >> 1) & 1) ^ 1u);
  float4* dst = reinterpret_cast<float4*>(stg) + (b * NC + warp) * 2 * GMAX * 32 + lane;
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi)
      dst[(j * GMAX + gi) * 32] = make_float4(tot[j][gi][0], tot[j][gi][1], tot[j][gi][2], tot[j][gi][3]);
  // All lanes' stores precede the elected lane's release arrival.
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_full[b]);
  ++unit;
}

// A tile (pair tp, member j) for token group gi: part zero, then parts 1, 2, ... added in order.
template <int NTP, int NP, int GMAX>
SGL_DEVICE float4 tile_sum(const float4* src, int tp, int j, int gi) {
  float4 v = src[((tp * 2 + j) * GMAX + gi) * 32];
#pragma unroll
  for (int r = 1; r < NP; ++r) {
    const float4 p = src[(((r * NTP + tp) * 2 + j) * GMAX + gi) * 32];
    v.x += p.x;
    v.y += p.y;
    v.z += p.z;
    v.w += p.w;
  }
  return v;
}

// SiLU(gate) * up for one inter element, from both GEMM outputs rounded as the Marlin runner rounds them.
SGL_DEVICE __nv_bfloat16 silu_up(float gv, float uv, float gs) {
  const float gate = mirror_gemm(gv, gs);
  const float up = mirror_gemm(uv, gs);
  return __float2bfloat16_rn(gate / (1.f + expf(-gate)) * up);
}

// Column block nb of a unit's 64 rows (16 nb + g, 16 nb + g + 8 for C rows g / g + 8): phase 1 writes those inter
// columns from its gate tile v and up tile u, phase 2 those y rows (times the post-expert norm gains n0 / n1, and
// their squares) from tile v. LD is the row length of the buffer written.
template <int PHASE, int GMAX, int LD>
SGL_DEVICE void epi_block(
    int nb,
    const float4 (&v)[GMAX],
    const float4 (&u)[GMAX],
    int grp,
    int g,
    int t,
    int pos0,
    int m_e,
    float gs,
    float n0,
    float n1,
    __nv_bfloat16* inter,
    float* ybuf,
    float (&ssq)[GMAX][2]) {
  const int row0 = grp * 64 + nb * 16 + g, row1 = row0 + 8;
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi) {
    const float val[4] = {v[gi].x, v[gi].y, v[gi].z, v[gi].w};
    const float uvl[4] = {u[gi].x, u[gi].y, u[gi].z, u[gi].w};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = gi * 8 + 2 * t + j;
      if (i < m_e) {
        const long long row = static_cast<long long>(pos0 + i) * LD;
        if constexpr (PHASE == 1) {
          inter[row + row0] = silu_up(val[j], uvl[j], gs);
          inter[row + row1] = silu_up(val[2 + j], uvl[2 + j], gs);
        } else {
          const float b0 = marlin_y_product(val[j], gs, n0);
          const float b1 = marlin_y_product(val[2 + j], gs, n1);
          ybuf[row + row0] = b0;
          ybuf[row + row1] = b1;
          ssq[gi][j] += b0 * b0 + b1 * b1;
        }
      }
    }
  }
}

template <typename Shape, int PHASE, int GMAX, int SS, int NSLOT>
SGL_DEVICE void epilogue_unit(
    const float* stg,
    uint64_t* epi_full,
    uint64_t* epi_empty,
    int unit,
    int q,
    const Shared<NSLOT>& sh,
    int lane,
    const float* gs1,
    const float* gs2,
    const float* normw,
    __nv_bfloat16* inter,
    float* ybuf,
    int* ecount,
    float* ss,
    const int16_t* pair_tok) {
  using C = Cfg<GMAX, SS>;
  constexpr int NTP = Geo<PHASE>::NTP, NP = PHASE == 1 ? C::PARTS1 : C::PARTS2;
  constexpr int LD = PHASE == 1 ? Shape::INTER : Shape::HIDDEN;
  constexpr int GROUPS = PHASE == 1 ? Shape::GROUPS1 : Shape::GROUPS2;
  const int b = unit & 1, slot = q / GROUPS, grp = q % GROUPS;
  const int e = sh.expert[slot], pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
  const int g = lane >> 2, t = lane & 3;
  // The unit's global scale and, in phase 2, its eight norm-gain rows depend only on q: their loads overlap the
  // consumers' last stages.
  const float gs = PHASE == 1 ? __ldg(gs1 + e) : __ldg(gs2 + e);
  float nw[4][2];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    nw[nb][0] = PHASE == 2 ? __ldg(normw + grp * 64 + nb * 16 + g) : 0.f;
    nw[nb][1] = PHASE == 2 ? __ldg(normw + grp * 64 + nb * 16 + g + 8) : 0.f;
  }
  mbar_wait(&epi_full[b], (unit >> 1) & 1u);
  const float4* src = reinterpret_cast<const float4*>(stg) + b * C::NC * 2 * GMAX * 32 + lane;
  float ssq[GMAX][2];
#pragma unroll
  for (int gi = 0; gi < GMAX; ++gi) {
    ssq[gi][0] = 0.f;
    ssq[gi][1] = 0.f;
  }
  // Column block nb: phase 1's gate tile (nb >> 1, nb & 1) and up tile (2 + (nb >> 1), nb & 1); phase 2's tile
  // (nb >> 1, nb & 1).
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    float4 vv[GMAX], uu[GMAX];
#pragma unroll
    for (int gi = 0; gi < GMAX; ++gi) {
      vv[gi] = tile_sum<NTP, NP, GMAX>(src, nb >> 1, nb & 1, gi);
      uu[gi] = PHASE == 1 ? tile_sum<NTP, NP, GMAX>(src, 2 + (nb >> 1), nb & 1, gi) : vv[gi];
    }
    epi_block<PHASE, GMAX, LD>(nb, vv, uu, grp, g, t, pos0, m_e, gs, nw[nb][0], nw[nb][1], inter, ybuf, ssq);
  }
  if constexpr (PHASE == 2) {
    // Each pair's 64 rows are written by 8 lanes (same t, g = 0..7): sum the 8 partials (8 values
    // each: 4 tiles x row0/row1) with 3 xors (xor masks preserve lane&3) and atomically add once per pair.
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
  // No staging reads remain. Release the buffer before the global fence to overlap the next unit.
  __syncwarp();
  if (lane == 0) mbar_arrive(&epi_empty[b]);
  // Fence every writing lane, then publish one completion for this unit: phase 1's for the activation warp's inter
  // copies (it acquires GROUPS1 of them), phase 2's towards the finish of the slot's tokens.
  __threadfence();
  __syncwarp();
  if constexpr (PHASE == 1) {
    if (lane == 0) atomicAdd(ecount + SLOTS * slot, 1);
  } else {
    // Each of the slot's tokens (a token has at most one pair per slot) counts this unit: a token is ready for the
    // finish once it has GROUPS2 units from each slot holding one of its pairs.
    if (lane < m_e) atomicAdd(ecount + TOK_BASE + TOK_STRIDE * pair_tok[pos0 + lane], 1);
  }
}

// The ring position of a copy warp: the slot it fills next and the parity of that slot's next release.
struct RingPos {
  int slot = 0;
  uint32_t parity = 1;
  SGL_DEVICE void advance() {
    if (++slot == kStages) {
      slot = 0;
      parity ^= 1u;
    }
  }
};

template <typename Shape, int GMAX, bool FASTSCALE, bool VIRTUAL>
__global__ void __launch_bounds__(Cfg<GMAX, kSuperStage>::THREADS, 1) moe_fused(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ gs1,
    const float* __restrict__ gs2,
    const float* __restrict__ normw,
    __nv_bfloat16* __restrict__ inter,
    float* __restrict__ ybuf,
    int* __restrict__ ecount,
    __nv_bfloat16* __restrict__ out,
    unsigned long long* __restrict__ counter,
    int* __restrict__ dyn,
    float* __restrict__ ss0,
    float* __restrict__ ss1,
    int M,
    const int* __restrict__ local_start_ptr,
    const __grid_constant__ BankMaps maps) {
  constexpr int NLOCAL = Shape::NLOCAL, TOPK = Shape::TOPK, HIDDEN = Shape::HIDDEN, INTER = Shape::INTER;
  constexpr int GROUPS1 = Shape::GROUPS1, GROUPS2 = Shape::GROUPS2, NS1 = Shape::NS1, NS2 = Shape::NS2;
  constexpr int SS = kSuperStage;
  using C = Cfg<GMAX, SS>;
  constexpr int NC = C::NC, STAGE = C::STAGE, NACC = C::NACC, THREADS = C::THREADS;
  constexpr int CTAS = NCTA;
  constexpr unsigned long long ARRIVE = FCTA / CTAS;  // call-counter arrivals per CTA: every call adds FCTA
  constexpr int NSLOT = VIRTUAL ? NLOCAL * (kMaxTokens / (GMAX * 8)) : NLOCAL;
  static_assert(NSLOT <= 64, "per-slot counters (one 128-byte line each) must stay below TOK_BASE");
  // Phase 1 starts on ring slot 0; phase 2 too when every phase-1 unit is whole revolutions.
  constexpr bool ALIGNED1 = NS1 % kStages == 0, ALIGNED2 = ALIGNED1 && NS2 % kStages == 0;
  constexpr int WARP_W = NC, WARP_E = NC + 1, WARP_A = NC + 2;
  const int local_start = *local_start_ptr;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * STAGE);
  uint64_t* empty = full + kStages;
  Shared<NSLOT>& sh = *reinterpret_cast<Shared<NSLOT>*>(empty + kStages);
  uint64_t* epi_full = reinterpret_cast<uint64_t*>(&sh + 1);
  uint64_t* epi_empty = epi_full + 2;
  float* stg = reinterpret_cast<float*>(epi_full + 4);
  int16_t* flatpos = reinterpret_cast<int16_t*>(stg + C::EPI_FLOATS);
  int16_t* pair_tok = flatpos + M * TOPK;
  int8_t* ids_s = reinterpret_cast<int8_t*>(pair_tok + M * TOPK);
  // The unit queue [QD] and its head, 4-byte aligned past the per-pair tables.
  int* uq = reinterpret_cast<int*>(smem + (reinterpret_cast<uint8_t*>(ids_s + M * TOPK) - smem + 3) / 4 * 4);
  volatile int* qhead = reinterpret_cast<volatile int*>(uq + QD);
  // The warp index through a shuffle: ptxas then treats the role branches below as warp-uniform.
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int n_pairs = M * TOPK;
  // The call's base: calls on a workspace are stream-ordered, so the previous call's FCTA arrivals all landed and left
  // the counter at base, and before this CTA arrives (after this read) at most FCTA - ARRIVE of this call's arrivals
  // precede it. base's parity selects this call's counters and sums; the other parity's, last used by the previous
  // call, are cleared for the next one.
  const unsigned long long base = ld_relaxed(counter) / FCTA * FCTA;
  const int par = static_cast<int>((base / FCTA) & 1ULL);
  if (tid < 32) sh.counts[tid] = 0;  // build_routing's expert counts
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 2);         // one arrival from each copy warp, with its expected bytes
      mbar_init(&empty[s], NC * 32);  // every consumer lane releases
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      mbar_init(&epi_full[b], NC);
      mbar_init(&epi_empty[b], 1);
    }
    *qhead = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // Phase-1 completions per slot (the activation warp's phase-2 dependency) and completed phase-2 units per token
  // (the finish's readiness); see SLOTS / TOK_BASE.
  int* const ecnt = ecount + par * ECNT_PARITY;
  int* const dynp = dyn + par * 2;  // dynamic unit claims, per phase
  build_routing<Shape, GMAX, THREADS, NSLOT, VIRTUAL>(topk_ids, n_pairs, local_start, sh, flatpos, pair_tok, ids_s);
  if (tid == 0) atomicAdd(counter, ARRIVE);  // nobody waits on the call counter within a call
  float* ss = (par ? ss1 : ss0);  // this call's per-pair y^2 accumulator; the other buffer is for the next call
  if (blockIdx.x == 0) {  // the previous call's parity is untouched by this call and stream-ordered before the next
    float* other = (par ? ss0 : ss1);
    int* other_cnt = ecount + (par ^ 1) * ECNT_PARITY;
    for (int i = tid; i < Shape::MAXP; i += THREADS)
      other[i] = 0.f;
    if (tid < 64) other_cnt[SLOTS * tid] = 0;
    if (tid < kMaxTokens) other_cnt[TOK_BASE + TOK_STRIDE * tid] = 0;
    if (tid < 2) dyn[(par ^ 1) * 2 + tid] = 0;
  }
  const int total1 = sh.n_touched * GROUPS1, total2 = sh.n_touched * GROUPS2;

  if (warp == WARP_W) {
    // ---- weight warp: claims the units (publishing each to the CTA's queue, one ahead of its stream) and streams
    // their tiles and scales, one stage per ring slot. It waits only for ring slots, never on another CTA.
    const uint64_t policy = l2_evict_first();
    RingPos ring;
    int head = 0, nxt = 0;
    if (lane == 0) {
      nxt = atomicAdd(dynp, 1);
      queue_publish(uq, qhead, head, nxt < total1 ? nxt : -1);
    }
    while (true) {
      const int q = __shfl_sync(0xffffffffu, nxt, 0);
      if (q >= total1) break;
      const int e = sh.expert[q / GROUPS1], grp = q % GROUPS1;
      // K stage c of this unit is (c + rot) mod NS1. The units of a slot then read different activation lines at
      // any moment instead of all the same ones; the FP32 sum runs in the rotated order.
      const int rot = grp % NS1;
      for (int c = 0; c < NS1; ++c, ring.advance()) {
        const int s = ring.slot, kc = (c + rot) % NS1;
        mbar_wait(&empty[s], ring.parity);
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB);
          tma_w13<SS>(smem + s * STAGE, maps, e, grp, kc, &full[s], policy);
          if (c == 0) {  // the next claim's atomic hides under this unit's stream
            nxt = atomicAdd(dynp, 1);
            queue_publish(uq, qhead, head, nxt < total1 ? nxt : -1);
          }
        }
        __syncwarp();
      }
    }
    if (lane == 0) {
      nxt = atomicAdd(dynp + 1, 1);
      queue_publish(uq, qhead, head, nxt < total2 ? nxt : -2);
    }
    while (true) {
      const int q = __shfl_sync(0xffffffffu, nxt, 0);
      if (q >= total2) break;
      const int e = sh.expert[q / GROUPS2], grp = q % GROUPS2;
      const int rot = grp % NS2;  // as in phase 1
      for (int c = 0; c < NS2; ++c, ring.advance()) {
        const int s = ring.slot, kc = (c + rot) % NS2;
        mbar_wait(&empty[s], ring.parity);
        if (lane == 0) {
          mbar_expect_tx(&full[s], C::WB);
          tma_w2<SS>(smem + s * STAGE, maps, e, grp, kc, &full[s], policy);
          if (c == 0) {
            nxt = atomicAdd(dynp + 1, 1);
            queue_publish(uq, qhead, head, nxt < total2 ? nxt : -2);
          }
        }
        __syncwarp();
      }
    }
    return;
  }

  if (warp == WARP_A) {
    // ---- activation warp: the token rows of every stage (lane i copies row i of the unit), in queue order. Before a
    // slot's first phase-2 stage it waits until all GROUPS1 phase-1 units of that slot are done, so that its inter rows
    // are written; each lane that issues copies acquires that, and a proxy fence makes it visible to the copies.
    RingPos ring;
    int tail = 0;
    int q = queue_read(qhead, uq, tail);
    while (q != -1) {
      ++tail;
      const int slot = q / GROUPS1, grp = q % GROUPS1;
      const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const long long my_row = lane < m_e ? pair_tok[pos0 + lane] : 0;
      const int rot = grp % NS1;
      for (int c = 0; c < NS1; ++c, ring.advance()) {
        const int s = ring.slot, kc = (c + rot) % NS1;
        mbar_wait(&empty[s], ring.parity);
        if (lane == 0) mbar_expect_tx(&full[s], m_e * C::XB1);
        __syncwarp();
        if (lane < m_e)
          bulk_g2s(
              smem + s * STAGE + C::WB + lane * C::XROW1, x + my_row * HIDDEN + kc * (C::XB1 / 2), C::XB1, &full[s]);
      }
      q = queue_read(qhead, uq, tail);
    }
    ++tail;          // skip -1
    int ready = -1;  // the touched slot whose phase-1 units are known complete
    q = queue_read(qhead, uq, tail);
    while (q != -2) {
      ++tail;
      const int slot = q / GROUPS2, grp = q % GROUPS2;
      const int pos0 = sh.off[slot], m_e = sh.off[slot + 1] - pos0;
      const int rot = grp % NS2;
      if (ready != slot) {
        if (lane == 0) spin_count(ecnt + SLOTS * slot, GROUPS1);
        __syncwarp();
        ld_acquire_s32(ecnt + SLOTS * slot);
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        ready = slot;
      }
      for (int c = 0; c < NS2; ++c, ring.advance()) {
        const int s = ring.slot, kc = (c + rot) % NS2;
        mbar_wait(&empty[s], ring.parity);
        if (lane == 0) mbar_expect_tx(&full[s], m_e * C::XB2);
        __syncwarp();
        if (lane < m_e)
          bulk_g2s(
              smem + s * STAGE + C::WB + lane * C::XROW2,
              inter + static_cast<long long>(pos0 + lane) * INTER + kc * (C::XB2 / 2),
              C::XB2,
              &full[s]);
      }
      q = queue_read(qhead, uq, tail);
    }
    return;
  }

  if (warp == WARP_E) {
    // ---- epilogue: the units in claim order, continuous through both phases
    int unit = 0;
    int tail = 0;
    int q = queue_read(qhead, uq, tail);
    while (q != -1) {
      ++tail;
      epilogue_unit<Shape, 1, GMAX, SS>(
          stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss, pair_tok);
      ++unit;
      q = queue_read(qhead, uq, tail);
    }
    ++tail;  // skip -1
    q = queue_read(qhead, uq, tail);
    while (q != -2) {
      ++tail;
      epilogue_unit<Shape, 2, GMAX, SS>(
          stg, epi_full, epi_empty, unit, q, sh, lane, gs1, gs2, normw, inter, ybuf, ecnt, ss, pair_tok);
      ++unit;
      q = queue_read(qhead, uq, tail);
    }
    // Every unit's stores were fenced and published (ecount) in epilogue_unit.
    return;
  }

  // ---- consumers: warp w works in sub-block w / 8 of each super-stage
  const int g = lane >> 2;
  const int sub = warp >> 3, w8 = warp & 7;
  float acc[2][GMAX][NACC][4];
  int rslot = 0;  // ring slot and parity (`slot` is the unit's touched-expert index below)
  uint32_t rpar = 0;
  int epi_unit = 0;
  int ctail = 0;
  // Phase 1: a warp's tile pair tp = w8 & 3 (gate / up, Marlin slots 2 (tp & 1), +1), residue r = w8 >> 2 (slabs
  // 4r..4r+3 of its sub-block); part = sub * 2 + r. B rows: lane & 7 of each group, matrix lane >> 3.
  {
    using GE = Geo<1>;
    const int tp = w8 & 3, r = w8 >> 2, slab0 = sub * GE::SL + r * 4;
    int woff = slab0 * GE::WS + (tp >> 1) * 512 + lane * 16 + (tp & 1) * 8;
    int soff = C::WW + slab0 * GE::SC + (tp >> 1) * 64 + g * 8 + (tp & 1) * 4;
    int xoff = C::WB + (lane & 7) * C::XROW1 + slab0 * 32 + ((lane >> 4) & 1) * 32 + ((lane >> 3) & 1) * 16;
    pin_offsets(woff, soff, xoff);
    int q = queue_read(qhead, uq, ctail);
    while (q != -1) {
      ++ctail;
      const int slot = q / GROUPS1;
      const int m_e = sh.off[slot + 1] - sh.off[slot];
      const int groups = (m_e + 7) >> 3;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
          for (int a = 0; a < NACC; ++a)
            acc[tt][gi][a][0] = acc[tt][gi][a][1] = acc[tt][gi][a][2] = acc[tt][gi][a][3] = 0.f;
      consume_unit_g<1, GMAX, FASTSCALE, NACC, NS1, STAGE, ALIGNED1>(
          groups, smem, full, empty, rslot, rpar, woff, soff, xoff, C::XROW1, acc);
      float tot[2][GMAX][4];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float v = 0.f;
#pragma unroll
            for (int a = 0; a < NACC; ++a)
              v += acc[tt][gi][a][k];
            tot[tt][gi][k] = v;
          }
      publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      q = queue_read(qhead, uq, ctail);
    }
    ++ctail;  // skip -1
  }
  // Phase 2: tile pair tp = w8 & 1 (rows 0-31 / 32-63 of the unit), residue r = w8 >> 1; part = sub * 4 + r.
  {
    using GE = Geo<2>;
    const int tp = w8 & 1, r = w8 >> 1, slab0 = sub * GE::SL + r * 4;
    int woff = slab0 * GE::WS + lane * 16 + tp * 8;
    int soff = C::WW + slab0 * GE::SC + g * 8 + tp * 4;
    int xoff = C::WB + (lane & 7) * C::XROW2 + slab0 * 32 + ((lane >> 4) & 1) * 32 + ((lane >> 3) & 1) * 16;
    pin_offsets(woff, soff, xoff);
    int q = queue_read(qhead, uq, ctail);
    while (q != -2) {
      ++ctail;
      const int slot = q / GROUPS2;
      const int m_e = sh.off[slot + 1] - sh.off[slot];
      const int groups = (m_e + 7) >> 3;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
          for (int a = 0; a < NACC; ++a)
            acc[tt][gi][a][0] = acc[tt][gi][a][1] = acc[tt][gi][a][2] = acc[tt][gi][a][3] = 0.f;
      consume_unit_g<2, GMAX, FASTSCALE, NACC, NS2, STAGE, ALIGNED2>(
          groups, smem, full, empty, rslot, rpar, woff, soff, xoff, C::XROW2, acc);
      float tot[2][GMAX][4];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int gi = 0; gi < GMAX; ++gi)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float v = 0.f;
#pragma unroll
            for (int a = 0; a < NACC; ++a)
              v += acc[tt][gi][a][k];
            tot[tt][gi][k] = v;
          }
      publish_unit<GMAX, NC>(stg, epi_full, epi_empty, epi_unit, warp, lane, tot);
      q = queue_read(qhead, uq, ctail);
    }
  }
  // Lets a successor launched with programmatic serialization start its prologue during the finish; its
  // griddepcontrol.wait still waits for this grid to complete.
  if (tid == 0) device::PDLTriggerSecondary<true>();
  // ---- finish: no grid barrier. Item (token, column block) waits only until every slot holding one of its token's
  // local pairs has completed phase 2 (the token's counter at TOK_BASE + TOK_STRIDE * token counts their units), then
  // out = sum over those pairs, in pair order, of weight * rsqrt(mean(y^2) + eps) * y. Each consumer thread takes CPT
  // adjacent columns, two once M * hidden columns outnumber the grid's consumer threads; CTA c takes items c, c + 128,
  // ... (at most one when hidden is a multiple of 512 up to 4096). When hidden is not a multiple of the block width,
  // a token's last column block is partial: its threads past the row end join the readiness barrier and skip the rest.
  {
    constexpr bool kWholeBlocks = HIDDEN % (NC * 32 * 2) == 0;  // every column block is full at both widths
    const int cpt = M * HIDDEN > CTAS * NC * 32 ? 2 : 1;
    const int fc = NC * 32 * cpt, ncb = (HIDDEN + fc - 1) / fc;
    const int nitems = M * ncb;
    for (int item = blockIdx.x; item < nitems; item += CTAS) {
      const int tok = item / ncb, col = (item - tok * ncb) * fc + tid * cpt;
      int nloc = 0;
#pragma unroll
      for (int s = 0; s < TOPK; ++s)
        nloc += flatpos[tok * TOPK + s] >= 0;
      // One poller per CTA (with backoff), then every reading thread acquires the final count itself.
      if (nloc > 0) {
        const int* cnt = ecnt + TOK_BASE + TOK_STRIDE * tok;
        if (tid == 0) {
          spin_count(cnt, nloc * GROUPS2);
        }
        consumers_sync<NC>();
        ld_acquire_s32(cnt);
      }
      if (!kWholeBlocks && col >= HIDDEN) continue;
      // eps 1e-8 is Muse Spark's post_norm_eps; muse_spark_fp4_moe_sm90.py binds only post-expert norms with it.
      if (cpt == 1) {
        float accv = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = topk_w[p] * rsqrtf(__ldcg(ss + pos) * (1.f / static_cast<float>(HIDDEN)) + 1e-8f);
          const float yv = __ldcg(ybuf + static_cast<long long>(pos) * HIDDEN + col);
          accv += sc * yv;
        }
        out[static_cast<long long>(tok) * HIDDEN + col] = __float2bfloat16_rn(accv);
      } else {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          const int p = tok * TOPK + s;
          const int pos = flatpos[p];
          if (pos < 0) continue;
          const float sc = topk_w[p] * rsqrtf(__ldcg(ss + pos) * (1.f / static_cast<float>(HIDDEN)) + 1e-8f);
          const float* yp = ybuf + static_cast<long long>(pos) * HIDDEN + col;
          const float2 yv = make_float2(__ldcg(yp), __ldcg(yp + 1));
          a0 += sc * yv.x;
          a1 += sc * yv.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<long long>(tok) * HIDDEN + col) =
            __floats2bfloat162_rn(a0, a1);
      }
    }
  }
}

// Dynamic shared memory of one launch: the ring, its barriers, the routing block, the epilogue staging, the per-pair
// tables (flatpos, pair_tok, ids) and the unit queue with its head.
template <typename Shape, int GMAX, bool VIRTUAL>
size_t fused_smem(int M) {
  using C = Cfg<GMAX, kSuperStage>;
  constexpr int NSLOT = VIRTUAL ? Shape::NLOCAL * (kMaxTokens / (GMAX * 8)) : Shape::NLOCAL;
  const size_t tables = 5 * static_cast<size_t>(M) * Shape::TOPK;
  return kStages * C::STAGE + (2 * kStages + 4) * sizeof(uint64_t) + sizeof(Shared<NSLOT>) +
         C::EPI_FLOATS * sizeof(float) + (tables + 3) / 4 * 4 + (QD + 1) * sizeof(int);
}

inline int64_t byte_size(const tvm::ffi::TensorView t) {
  return t.numel() * ((t.dtype().bits * t.dtype().lanes + 7) / 8);
}

inline void require_not_capturing(DLDevice device) {
  cudaStreamCaptureStatus status;
  host::RuntimeDeviceCheck(cudaStreamIsCapturing(host::LaunchKernel::resolve_device(device), &status));
  host::RuntimeCheck(
      status == cudaStreamCaptureStatusNone, "marlin_moe_small_batch: prepare before CUDA graph capture");
}

// A tensor map over a Marlin bank region: boxes of one sub-block (8 slabs of gate + up tiles, 16 slabs of a w2 tile)
// and their scale bytes. A captured graph keeps the descriptors by value (grid constant).
inline CUtensorMap encode_map(
    void* base, CUtensorMapDataType dt, int rank, const uint64_t* dims, const uint64_t* strides, const uint32_t* box) {
  CUtensorMap m;
  const uint32_t es[5] = {1, 1, 1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(
      &m,
      dt,
      rank,
      base,
      dims,
      strides,
      box,
      es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "marlin_moe_small_batch: cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  return m;
}

// The four tensor maps of one bank, built once per (device, bank addresses) before capture and reused by every launch.
template <typename Shape>
const BankMaps& bank_maps(
    const tvm::ffi::TensorView w1,
    const tvm::ffi::TensorView sf1,
    const tvm::ffi::TensorView w2,
    const tvm::ffi::TensorView sf2,
    bool prepare) {
  using host::RuntimeCheck;
  constexpr uint64_t E = Shape::NLOCAL, KS1 = Shape::HIDDEN / 16, KS2 = Shape::INTER / 16;
  constexpr uint64_t T1 = Shape::INTER / 64, T2 = Shape::HIDDEN / 64;  // 64-row tiles per slab (gate or up / w2)
  const tvm::ffi::TensorView all[4] = {w1, sf1, w2, sf2};
  const int64_t want[4] = {
      int64_t(E * KS1 * 2 * T1 * 512),
      int64_t(E * KS1 * 2 * T1 * 64),
      int64_t(E * KS2 * T2 * 512),
      int64_t(E * KS2 * T2 * 64)};
  const DLDevice device = w1.device();
  for (int i = 0; i < 4; ++i) {
    RuntimeCheck(all[i].is_contiguous(), "marlin_moe_small_batch: Marlin bank views must be contiguous");
    RuntimeCheck(
        all[i].device().device_type == kDLCUDA && all[i].device().device_id == device.device_id,
        "marlin_moe_small_batch: Marlin bank tensors must share one CUDA device");
    RuntimeCheck(
        byte_size(all[i]) == want[i],
        "marlin_moe_small_batch: bank tensor ",
        i,
        " has ",
        byte_size(all[i]),
        " bytes, expected ",
        want[i]);
  }
  static std::mutex mutex;
  static std::map<std::array<uintptr_t, 5>, BankMaps> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  const std::array<uintptr_t, 5> key = {
      static_cast<uintptr_t>(device.device_id),
      reinterpret_cast<uintptr_t>(w1.data_ptr()),
      reinterpret_cast<uintptr_t>(sf1.data_ptr()),
      reinterpret_cast<uintptr_t>(w2.data_ptr()),
      reinterpret_cast<uintptr_t>(sf2.data_ptr())};
  const auto found = cache.find(key);
  if (found != cache.end()) return found->second;
  RuntimeCheck(prepare, "marlin_moe_small_batch: the bank must be prepared before forward or capture");
  // w13 tiles [expert][slab][gate, up][tiles][128 words]; strides in bytes, dims innermost first.
  const uint64_t d1[5] = {128, T1, 2, KS1, E}, t1[4] = {512, T1 * 512, 2 * T1 * 512, KS1 * 2 * T1 * 512};
  const uint32_t b1[5] = {128, 1, 2, 8, 1};
  const uint64_t d1s[5] = {64, T1, 2, KS1, E}, t1s[4] = {64, T1 * 64, 2 * T1 * 64, KS1 * 2 * T1 * 64};
  const uint32_t b1s[5] = {64, 1, 2, 8, 1};
  // w2 tiles [expert][slab][tiles][128 words].
  const uint64_t d2[4] = {128, T2, KS2, E}, t2[3] = {512, T2 * 512, KS2 * T2 * 512};
  const uint32_t b2[4] = {128, 1, 16, 1};
  const uint64_t d2s[4] = {64, T2, KS2, E}, t2s[3] = {64, T2 * 64, KS2 * T2 * 64};
  const uint32_t b2s[4] = {64, 1, 16, 1};
  BankMaps maps;
  maps.w1 = encode_map(w1.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 5, d1, t1, b1);
  maps.sf1 = encode_map(sf1.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, d1s, t1s, b1s);
  maps.w2 = encode_map(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 4, d2, t2, b2);
  maps.sf2 = encode_map(sf2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, d2s, t2s, b2s);
  return cache.emplace(key, maps).first->second;
}

// Sets one instantiation's dynamic shared-memory limit (its largest call) and reports whether its whole grid fits on
// the current device at once.
template <typename Shape, int GMAX, bool FAST, bool VIRTUAL>
bool prepare_launch(int tokens) {
  auto k = moe_fused<Shape, GMAX, FAST, VIRTUAL>;
  const size_t sm = fused_smem<Shape, GMAX, VIRTUAL>(tokens);
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
  int per_sm = 0, sms = 0, device = 0;
  host::RuntimeDeviceCheck(cudaGetDevice(&device));
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  host::RuntimeDeviceCheck(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, Cfg<GMAX, kSuperStage>::THREADS, sm));
  return per_sm * sms >= FCTA;
}

}  // namespace

/**
 * \brief Host entry points of the fused small-batch MoE for one static shape.
 *
 * \tparam kNumLocalExperts  Experts on this rank (expert-parallel shard), at most 32.
 * \tparam kHiddenSize       Model hidden size, a multiple of 256.
 * \tparam kIntermediateSize Expert intermediate size, a multiple of 512.
 * \tparam kTopK             Experts per token, at most kNumLocalExperts.
 *
 * prepare() runs before CUDA graph capture (it refuses during capture): it builds the bank's tensor maps and sets the
 * kernels' shared-memory limits. run() is capturable; calls that share a workspace must be stream-ordered.
 */
template <int kNumLocalExperts, int kHiddenSize, int kIntermediateSize, int kTopK>
struct MarlinMoeSmallBatch {
  using Shape = MoeShape<kNumLocalExperts, kHiddenSize, kIntermediateSize, kTopK>;

  /// Byte offsets of the workspace regions. Zero-fill the workspace once at allocation; one workspace serves every
  /// layer on a device as long as calls are stream-ordered.
  struct Workspace {
    static constexpr int64_t kInter = 0;  // bf16 [32 * top_k][intermediate]
    static constexpr int64_t kY =
        kInter + int64_t(kMaxTokens) * kTopK * kIntermediateSize * 2;                       // fp32 [32 * top_k][hidden]
    static constexpr int64_t kEcount = kY + int64_t(kMaxTokens) * kTopK * kHiddenSize * 4;  // int32 [2][ECNT_PARITY]
    static constexpr int64_t kCounter = kEcount + 2 * ECNT_PARITY * 4;                      // uint64 call counter
    static constexpr int64_t kDyn = kCounter + 8;                                           // int32 [2][2] unit claims
    static constexpr int64_t kSS0 = kDyn + 16;               // fp32 [32 * top_k] per-pair sums, parity 0
    static constexpr int64_t kSS1 = kSS0 + 4 * Shape::MAXP;  // parity 1
    static constexpr int64_t kBytes = kSS1 + 4 * Shape::MAXP;
  };

  /// \brief Builds the bank's tensor maps and the launch attributes; returns whether the persistent grid is resident.
  static bool prepare(
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale) {
    using namespace host;
    const DLDevice device = w13.device();
    RuntimeCheck(device.device_type == kDLCUDA, "marlin_moe_small_batch: the bank must be on a CUDA device");
    int current = -1;
    RuntimeDeviceCheck(cudaGetDevice(&current));
    RuntimeCheck(current == device.device_id, "marlin_moe_small_batch: prepare on the bank's device");
    require_not_capturing(device);
    (void)bank_maps<Shape>(w13, w13_scale, w2, w2_scale, true);
    bool resident = true;
    resident &= prepare_launch<Shape, 1, false, false>(8);
    resident &= prepare_launch<Shape, 2, false, false>(16);
    resident &= prepare_launch<Shape, 2, false, true>(kMaxTokens);
    resident &= prepare_launch<Shape, 1, true, false>(8);
    resident &= prepare_launch<Shape, 2, true, false>(16);
    resident &= prepare_launch<Shape, 2, true, true>(kMaxTokens);
    return resident;
  }

  /**
   * \brief out[T, hidden] = the MoE block of x over this rank's experts (pairs routed elsewhere contribute nothing).
   *
   * \param x                [T, hidden] bf16, the pre-normalized expert input, 16-byte aligned, 1 <= T <= 32.
   * \param topk_ids         [T, top_k] int32 global expert ids.
   * \param topk_weights     [T, top_k] fp32 routing weights.
   * \param w13, w13_scale   the Marlin w13 bank and its scale bytes (any dtype, contiguous, sizes checked).
   * \param w13_global_scale [num_local_experts] fp32 global scales of w13.
   * \param w2, w2_scale     the Marlin w2 bank and its scale bytes.
   * \param w2_global_scale  [num_local_experts] fp32 global scales of w2.
   * \param norm_weight      [hidden] fp32 post-expert norm gain.
   * \param local_start      [1] int32 global id of this rank's first local expert.
   * \param workspace        [Workspace::kBytes] uint8, zero-filled once, shared across calls.
   * \param out              [T, hidden] bf16.
   * \param fast_scales      every scale byte of the bank is a positive normal E4M3 value (FAST decode).
   */
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_global_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_global_scale,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView local_start,
      const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView out,
      bool fast_scales) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHiddenSize}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x).verify(out);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({kNumLocalExperts})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(w13_global_scale)
        .verify(w2_global_scale);
    TensorMatcher({kHiddenSize}).with_dtype<fp32_t>().with_device(device).verify(norm_weight);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(local_start);
    TensorMatcher({Workspace::kBytes}).with_dtype<uint8_t>().with_device(device).verify(workspace);
    const int M = static_cast<int>(T.unwrap());
    RuntimeCheck(M >= 1 && M <= kMaxTokens, "marlin_moe_small_batch: num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(w13.device().device_id == device.unwrap().device_id, "marlin_moe_small_batch: bank on another device");
    const BankMaps& maps = bank_maps<Shape>(w13, w13_scale, w2, w2_scale, false);
    const Args args = {
        x,
        topk_ids,
        topk_weights,
        w13_global_scale,
        w2_global_scale,
        norm_weight,
        local_start,
        workspace,
        out,
        maps,
        device.unwrap(),
        M};
    if (fast_scales)
      dispatch<true>(args);
    else
      dispatch<false>(args);
  }

 private:
  struct Args {
    tvm::ffi::TensorView x, ids, topk_w, gs1, gs2, normw, local_start, workspace, out;
    const BankMaps& maps;
    DLDevice device;
    int M;
  };

  template <int GMAX, bool FAST, bool VIRTUAL>
  static void launch(const Args& a) {
    const size_t sm = fused_smem<Shape, GMAX, VIRTUAL>(a.M);
    host::RuntimeCheck(
        sm <= static_cast<size_t>(227 * 1024), "marlin_moe_small_batch: shared memory exceeds the per-CTA budget");
    auto* ws = static_cast<uint8_t*>(a.workspace.data_ptr());
    host::LaunchKernel(NCTA, Cfg<GMAX, kSuperStage>::THREADS, a.device, sm)(
        moe_fused<Shape, GMAX, FAST, VIRTUAL>,
        static_cast<const __nv_bfloat16*>(a.x.data_ptr()),
        static_cast<const int*>(a.ids.data_ptr()),
        static_cast<const float*>(a.topk_w.data_ptr()),
        static_cast<const float*>(a.gs1.data_ptr()),
        static_cast<const float*>(a.gs2.data_ptr()),
        static_cast<const float*>(a.normw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ws + Workspace::kInter),
        reinterpret_cast<float*>(ws + Workspace::kY),
        reinterpret_cast<int*>(ws + Workspace::kEcount),
        static_cast<__nv_bfloat16*>(a.out.data_ptr()),
        reinterpret_cast<unsigned long long*>(ws + Workspace::kCounter),
        reinterpret_cast<int*>(ws + Workspace::kDyn),
        reinterpret_cast<float*>(ws + Workspace::kSS0),
        reinterpret_cast<float*>(ws + Workspace::kSS1),
        a.M,
        static_cast<const int*>(a.local_start.data_ptr()),
        a.maps);
  }

  template <bool FAST>
  static void dispatch(const Args& a) {
    if (a.M <= 8)
      launch<1, FAST, false>(a);  // one token group per expert slot
    else if (a.M <= 16)
      launch<2, FAST, false>(a);
    else
      launch<2, FAST, true>(a);  // virtual slots of at most 16 pairs
  }
};

}  // namespace sglang
