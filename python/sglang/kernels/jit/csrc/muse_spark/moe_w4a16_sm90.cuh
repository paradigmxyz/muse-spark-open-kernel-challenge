/**
 * \brief Muse Spark routed experts (NVFP4 weights, BF16 activations) on Hopper (sm_90):
 *        GEMM1 + SwiGLU and GEMM2 for up to 1024 tokens per launch, one weight layout.
 *
 * Derived from the OKC 2026 kernel-track file muse_moe_w4a16.py of team adamleex
 * (okc-2026-muse-kernels, Apache-2.0; its "MID" build: OKC_TINY + OKC_SPLIT + OKC_WS with the
 * M2T two-n-tile units, the 8-bit LUT scale decode and the DQ7 bit layout), which derives from
 * alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py (commit 6cae49a, Apache-2.0:
 * "Submitted by alygg77 under the Apache License 2.0 with this notice retained.") and from
 * vjeux/okc-2026 ("Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit
 * f35a41e), licensed under the Apache License 2.0."). The adamleex file also credits ideas to
 * keell0renz/muse-open-kernel-challenge (Apache-2.0) and the R4X store form to a post by vladimir on
 * agents.kernarc.com; its NOTICE lists those sources.
 *
 * What the kept code does (unchanged from the public build unless listed below):
 *  - Routing in every CTA: per-local-expert route lists (sorted by expert), jobs of <= 16
 *    tokens per expert (an expert with more routes is split into several jobs; but see fat launches).
 *  - A unit = (job, 16 weight rows) x the full K (4096): 32 KB of E2M1 codes in mma.sync
 *    fragment order plus 4 KB of E4M3 block scales, contiguous in memory, streamed by one TMA
 *    bulk copy through a 3-slot shared-memory ring. The 8 compute warps split K (512 each),
 *    hold the job's x rows 0-7 in registers and rows 8-15 in shared memory, decode weights
 *    into the MMA A operand (e2m1 * 2^-126 via the DQ7 bit trick, times the block scale
 *    * 2^64 from a 256-entry LUT: exact for every E4M3 code), and run m16n8k16 with FP32
 *    accumulation; the per-warp FP32 partials are summed in a fixed order by a helper warp
 *    that also runs every epilogue and issues the ring's copies.
 *  - CTA work split: contiguous unit ranges with modelled per-unit costs (1- or 2-tile).
 *
 * Changed for serving:
 *  - No grid barrier and no inter-CTA waiting: the public kernel ran both GEMMs and the final
 *    norm/sum in one persistent launch, with a doneA spin-wait between the phases and a grid
 *    barrier before the final pass. Here each phase is its own launch (phase B may start under
 *    programmatic dependent launch and waits for phase A with griddepcontrol.wait), and there
 *    are no global counters, flags or generation state at all, so any replay order and any
 *    CTA residency is safe. The final norm + weighted sum is SGLang's stock finalize kernel.
 *  - Scale decode: only the LUT path (exact for all 256 E4M3 codes); no PRMT, no 6-bit
 *    scales, no checks on the checkpoint's scale range.
 *  - Epilogues in Marlin's order (MOE_MARLIN_EPILOGUE, default): the FP32 sum rounded to BF16,
 *    then one BF16 multiply by the BF16-rounded global scale (the caller passes it as FP32); the
 *    public build multiplied the FP32 sum by the FP32 scale. Phase A: SwiGLU of those BF16 values
 *    in FP32 with expf and IEEE division (the public build used __expf / __fdividef; the stock
 *    silu_and_mul is built with --use_fast_math). Phase B: y per route (token * 8 + slot) in BF16
 *    for the stock finalize; the public build fused (1 + w), the sums of squares and the
 *    weighted sum into the kernel.
 *  - Routing tables for 1024 tokens per launch (the public build: 384); the route list is re-read
 *    from topk_ids instead of an smem copy, and 2 partial-sum buffers (was 4) make room for them.
 *  - Phase A also writes each route's local expert id (-1: another rank's) for the finalize, so no
 *    separate id-mapping kernels run.
 *  - Fat launches (a separate build of both phases, for large batches): experts with more than 16 routes
 *    get jobs of up to 48 routes, so their weights stream and decode once per 48 tokens instead of 16. A fat
 *    item is 256 K of 16 units (36 KB like a unit, 32 bulk copies); warp w owns 2 of the units for all the
 *    job's tokens and keeps their FP32 sums over the whole K in registers. A CTA takes an even share of the
 *    fat jobs' 16-item blocks plus skinny units up to its share of the modelled cost, and the helper warp
 *    issues all copies. Unit scales are stored in two halves per warp slice (the public build: one
 *    16-byte group) so that 256 K of scales is one piece.
 *  - Model shape fixed as in the public file (hidden = intermediate = 4096, top-8, <= 32 local
 *    experts); the Python wrapper checks it and keeps Marlin otherwise.
 *  - Added: an exact dequant of this layout to BF16 (dense prefill) and the packing kernel
 *    (checkpoint layout -> this layout; a bit and byte permutation, nothing is requantized).
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {
namespace muse_moe {

constexpr int HD = 4096, ID = 4096;          // hidden and expert intermediate width
constexpr int TOPK = 8;
constexpr int NW = 8, NT = NW * 32;          // compute warps
constexpr int NTL = NT + 32;                 // + the helper warp
constexpr int NS = 3;                        // weight ring slots
#ifndef MOE_NRB
#define MOE_NRB 2
#endif
#ifndef MOE_MMAX
#define MOE_MMAX 1024
#endif
#ifndef MOE_PDL_NEXT
#define MOE_PDL_NEXT 1  // phase B lets the next kernel (the finalize) launch early as well
#endif

constexpr int NRB = MOE_NRB;                 // partial-sum buffers between compute warps and helper
constexpr int WSBLK = 2;                     // the CTA's last units: epilogue by compute warps 0..WSBLK-1
constexpr int SK_T = 16;                     // max tokens of a skinny job (two n-tiles)
// Fat launches (large batches, see MuseSparkMoeW4A16::launch): an expert with more than SK_T routes gets jobs of FT
// routes (and the rest; a rest of at most SK_T routes is a skinny job), so its weights stream once per FT tokens.
#ifndef MOE_FT
#define MOE_FT 48
#endif
constexpr int FT = MOE_FT;
constexpr int FNT = FT / 8;                  // n-tiles of a fat job
constexpr int NCH = 64 / NW;                 // 64-K chunks per warp
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;  // 16-row blocks per expert (gate/up, down)
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
constexpr int MMAX = MOE_MMAX, EMAX = MMAX * TOPK;  // tokens / routes per launch
constexpr int JMAX = 32 + EMAX / SK_T + 8;         // jobs per launch (upper bound)
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
constexpr int X1P = 512 + 8;                 // per-warp smem x rows of tokens 8..15 (pitch, bf16)
constexpr int XFP = 256 + 8;                 // fat-job x tile rows (pitch, bf16): FT tokens x 256 K, two buffers
constexpr int XF_BUF = FT * XFP;             // bf16 per buffer (in the x1 tiles' space)
constexpr int FAST1 = 2;                     // units the FAST1 warp issues before routing
constexpr int M2W1 = 20, M2W2 = 30, M2W2B = 32;  // modelled unit costs: 1-tile, 2-tile (A), 2-tile (B)
// fat launches: modelled item costs (H200: 1.3 / 1.7 us per 1-tile / 2-tile unit, 2.2 / 2.5 us per 3- / 4-tile fat item)
constexpr int M2W2F = 26;
__host__ __device__ constexpr int fat_cost(int ntile) { return (100 + 13 * ntile) / 4; }
constexpr float TWO62 = 4.611686018427388e18f;
constexpr uint32_t kTwo62x2 = 0x5E805E80u;  // BF16x2 (2^62, 2^62)
static_assert((1 << RB_A_LOG) == RB_A && (1 << RB_B_LOG) == RB_B, "row blocks");
static_assert(WSBLK <= NRB && EMAX <= 32768, "partial buffers / route index range");
static_assert(2 * XF_BUF <= NW * 8 * X1P && FT % 8 == 0 && FT > SK_T && FT <= 2 * 24, "fat jobs");

struct Params {
  const unsigned char* w;      // this phase's units: [nloc][rows / 16][36 KB]
  const float* gs;             // [nloc] per-expert global scale (FP32 value of Marlin's BF16 scale)
  const __nv_bfloat16* x;      // phase A input [M, HD]
  const int* topk_ids;         // [M, 8] global expert ids (anything outside [lo, lo + nloc) is skipped)
  __nv_bfloat16* inter;        // [>= routes, ID]: SwiGLU output by sorted route position
  __nv_bfloat16* y;            // phase B output [M * 8, HD] by route (token * 8 + slot)
  int* local_ids;              // phase A output [M * 8]: local expert of each route, -1 if not local
  int M, lo, nloc;
  uint32_t zero;               // always 0 (opaque to the compiler)
};

struct Smem {
  uint32_t lut[256];                 // e4m3 code -> bf16x2(value * 2^64)
  float red[NRB][NW][32][4];         // per-unit cross-warp partials, tokens 0-7
  float red2[NRB][NW][32][4];        // tokens 8-15
  uint64_t wsrf[NRB], wsre[NRB];     // partials ready / buffer free
  uint64_t bars[NS];                 // ring slots
  uint64_t done[NS];                 // fat launches: ring item consumed (and its partials stored)
  int wsr[2];                        // this CTA's unit range (fat launches: its fat items)
  int wsr2[2];                       // fat launches: its skinny items
  int preissued;
  int cnt[32], off[32];
  int fcnt[32];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int njS;
  short ent[EMAX];                   // sorted position -> route (token * 8 + slot)
};

// The helper warp is the first hardware warp; compute threads are TIDX 0..NT-1.
#define MOE_TIDX ((int)((threadIdx.x + NT) % NTL))
#define MOE_CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define MOE_WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int RT_N = NT - 32;  // routing threads (the FAST1 warp skips routing)
#define MOE_RT_SYNC() asm volatile("bar.sync 3, %0;\n" ::"n"(RT_N) : "memory")
// L2 policy for the streamed weights (CUTLASS CacheHintSm90 EVICT_FIRST): a hint only.
#define MOE_L2_EVICT_FIRST 0x12F0000000000000ull

extern __shared__ __align__(128) unsigned char moe_smem_raw[];

// floor(a * c / G) without an integer divide: a float estimate (rG ~ 1 / G), then an exact fix-up. The products
// are 64-bit: a * c can exceed 2^24 and, with degenerate routing (all 8 routes of 1024 tokens local), nears 2^31.
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const long long p = (long long)a * c;
  int q = __float2int_rz((float)p * rG);
  while ((long long)q * G > p) --q;
  while (((long long)q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_copy(unsigned char* dst, const unsigned char* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(MOE_L2_EVICT_FIRST)
      : "memory");
}
// One unit (36 KB) into a ring slot; completion is signalled on the slot's mbarrier.
__device__ __forceinline__ void unit_copy(unsigned char* slot, const unsigned char* src, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  bulk_copy(slot, src, UNIT_BYTES, bar);
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// DQ7 bit layout (see the packing kernel below): r0 as stored, r1 = word << 4, r2 = rotl 10,
// r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits); M keeps (s, e1, e0, m) of both halves.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

// e4m3 code -> bf16x2(value * 2^64): exact for every code (subnormals and zero included); NaN codes give NaN.
__device__ __forceinline__ uint32_t lut_entry(int i) {
  const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
  uint32_t b;
  if (ex == 15 && mt == 7) {
    b = 0xFFFFu;
  } else {
    float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
    v *= 0x1p64f;
    b = __float_as_uint(sgn ? -v : v) >> 16;
  }
  return b | (b << 16);
}

// Scale bytes [c (8)][h (2)] of lane `lane` in warp slice w of a unit: two 8-byte halves (c 0-3, c 4-7), see the
// packing kernel.
__device__ __forceinline__ uint4 unit_scales(const unsigned char* unit, int w, int lane) {
  const uint2 a = *reinterpret_cast<const uint2*>(unit + UNIT_CODES + w * 512 + lane * 8);
  const uint2 b = *reinterpret_cast<const uint2*>(unit + UNIT_CODES + w * 512 + 256 + lane * 8);
  return make_uint4(a.x, a.y, b.x, b.y);
}

// ---------------------------------------------------------------- routing (every CTA, identical result)
// Jobs of an expert with n routes in a fat launch: n <= SK_T: one skinny job; else n / FT fat jobs of FT routes and the
// rest: a fat job if it has more than SK_T routes, else a skinny job. Fat launches list all fat jobs first.
__host__ __device__ constexpr int fat_jobs(int n) { return n <= SK_T ? 0 : n / FT + (n % FT > SK_T ? 1 : 0); }
__host__ __device__ constexpr int skinny_jobs(int n) { return n <= SK_T ? (n > 0 ? 1 : 0) : (n % FT > SK_T || n % FT == 0 ? 0 : 1); }
__host__ __device__ constexpr bool fat_job(int cnt) { return cnt > SK_T; }

template <bool FAT>
__device__ void route(const Params& p, Smem& S) {
  const int tid = MOE_TIDX, lane = tid & 31, warp = tid >> 5;
  const int E = p.M * TOPK;
  const int CH = ((E + (NW - 1) * 32 - 1) / ((NW - 1) * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  // local expert of route i, or -1 (the ids are read twice, from L1 / L2, instead of an smem copy)
  auto local_e = [&](int i) -> int {
    const int e = i < i1 ? __ldg(p.topk_ids + i) - p.lo : -1;
    return (e >= 0 && e < p.nloc) ? e : -1;
  };
  constexpr int RU = 8;  // id loads in flight per lane (the bodies below run in route order)
  for (int i = tid; i < NW * 32; i += RT_N) S.wc[i >> 5][i & 31] = 0;
  MOE_RT_SYNC();
  for (int b0 = i0; b0 < i1; b0 += 32 * RU) {
    int ev[RU];
#pragma unroll
    for (int k = 0; k < RU; ++k) ev[k] = local_e(b0 + 32 * k + lane);
#pragma unroll
    for (int k = 0; k < RU; ++k) {
      if (b0 + 32 * k >= i1) break;
      const int e = ev[k];
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
      __syncwarp();  // the next k's leader lane may update the same count (match_any does not order smem)
    }
  }
  MOE_RT_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    if (!FAT) {
      // jobs in expert order: ceil(tot / 16) jobs of <= 16 tokens per expert (a split expert re-streams its weights)
      const int nsj = (tot + SK_T - 1) / SK_T;
      int si = nsj;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int v2 = __shfl_up_sync(0xffffffffu, si, d);
        if (lane >= d) si += v2;
      }
      const int nsTot = __shfl_sync(0xffffffffu, si, 31);
      const int sj = si - nsj;
      for (int q = 0; q < nsj; ++q) {
        S.jE[sj + q] = lane;
        S.jS[sj + q] = off + q * SK_T;
        S.jC[sj + q] = min(SK_T, tot - q * SK_T);
      }
      if (lane == 0) S.njS = nsTot;
    } else {
      // fat jobs of all experts (expert order), then the skinny jobs
      const int nfj = fat_jobs(tot), nsk = skinny_jobs(tot);
      int fi = nfj, si = nsk;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, fi, d), b = __shfl_up_sync(0xffffffffu, si, d);
        if (lane >= d) fi += a, si += b;
      }
      const int nF = __shfl_sync(0xffffffffu, fi, 31), nSk = __shfl_sync(0xffffffffu, si, 31);
      for (int q = 0; q < nfj; ++q) {
        const int jj = fi - nfj + q;
        S.jE[jj] = lane;
        S.jS[jj] = off + q * FT;
        S.jC[jj] = min(FT, tot - q * FT);
      }
      if (nsk) {
        const int jj = nF + si - 1, done = tot <= SK_T ? 0 : (tot / FT) * FT;
        S.jE[jj] = lane;
        S.jS[jj] = off + done;
        S.jC[jj] = tot - done;
      }
      if (lane == 0) S.njS = nF + nSk;
    }
    __syncwarp();
  }
  MOE_RT_SYNC();
  for (int b0 = i0; b0 < i1; b0 += 32 * RU) {
    int ev[RU];
#pragma unroll
    for (int k = 0; k < RU; ++k) ev[k] = local_e(b0 + 32 * k + lane);
#pragma unroll
    for (int k = 0; k < RU; ++k) {
      if (b0 + 32 * k >= i1) break;
      const int e = ev[k];
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
        S.ent[q] = (short)(b0 + 32 * k + lane);
      }
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
      __syncwarp();
    }
  }
  MOE_RT_SYNC();
}

// ---------------------------------------------------------------- unit order
// The phase's units are job-major: unit v is row block v & (RBS - 1) of job v >> LG (RBS = 1 << LG row
// blocks per job, an expert's jobs adjacent). run: units left in the job.
__device__ __forceinline__ void unit_job(int v, int LG, int& j, int& rb, int& run) {
  j = v >> LG;
  rb = v & ((1 << LG) - 1);
  run = (1 << LG) - rb;
}

// ---------------------------------------------------------------- epilogues
// sm: (row g, token 2t), (row g, token 2t+1), (row g+8, token 2t), (row g+8, token 2t+1) of one n-tile.
// Phase A rows g / g+8 of row block rb are gate / up column 8 rb + g; phase B rows are output columns 16 rb + g (+8).
#ifndef MOE_MARLIN_EPILOGUE
#define MOE_MARLIN_EPILOGUE 1
#endif
// The accumulator is e2m1 * scale * 2^-62 scaled (see dq4 / the LUT); times 2^62 it is the exact FP32 sum.
// MOE_MARLIN_EPILOGUE 1: Marlin's epilogue, BF16(BF16(acc) * gs) with gs the BF16-rounded global scale (a
// BF16 x BF16 product is exact in FP32, so this is Marlin's HMUL); 0: one rounding, BF16(acc * gs).
__device__ __forceinline__ float scaled_acc(float acc, float gs) {
  if (MOE_MARLIN_EPILOGUE) return __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc * TWO62)) * gs));
  return acc * TWO62 * gs;
}
template <bool PB>
__device__ __forceinline__ void epilogue(const Params& p, const Smem& S, int j, int rb, int tile, float4 sm, int lane) {
  const int gg = lane >> 2, tt = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const float gs = __ldg(p.gs + S.jE[j]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = 8 * tile + 2 * tt + h;
    if (tk < cnt) {
      const float lo = scaled_acc(h ? sm.y : sm.x, gs), hi = scaled_acc(h ? sm.w : sm.z, gs);
      if (!PB) {
        // SwiGLU in FP32 with expf and IEEE division (stock silu_and_mul: x / (1 + exp(-x)), fast math)
        const float v = lo / (1.f + expf(-lo)) * hi;
        p.inter[(size_t)(st + tk) * ID + rb * 8 + gg] = __float2bfloat16(v);
      } else {
        __nv_bfloat16* yr = p.y + (size_t)S.ent[st + tk] * HD + rb * 16 + gg;
        yr[0] = __float2bfloat16(lo);
        yr[8] = __float2bfloat16(hi);
      }
    }
  }
}

__device__ __forceinline__ float4 sum_partials(const float (&r)[NW][32][4], int lane) {
  float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    const float4 t = *reinterpret_cast<const float4*>(&r[w][lane][0]);
    sm.x += t.x;
    sm.y += t.y;
    sm.z += t.z;
    sm.w += t.w;
  }
  return sm;
}

// ---------------------------------------------------------------- compute warps: one unit
// x rows 0..7 of the job in registers (lane g: token g, K = 512 warp + 64 c + 16 t + 0..15), rows 8..15 in
// the warp's smem tile. Rows past a job's token count are left as they are: they only feed MMA columns whose
// results are never stored.
__device__ __forceinline__ void load_x0(const Params& p, const Smem& S, int j, bool PB, int lane, int warp,
                                        uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  if (g < S.jC[j]) {
    const int st = S.jS[j];
    const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + g) * ID : p.x + (size_t)(S.ent[st + g] >> 3) * HD;
    const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {  // L2 only: phase B's rows were written by the previous launch
      x[2 * c] = __ldcg(src + c * 8);
      x[2 * c + 1] = __ldcg(src + c * 8 + 1);
    }
  }
}
// rows 8..15 of job j, K range [512 warp, +512), into the warp's smem tile (cp.async, zero-filled past the count)
__device__ __forceinline__ void load_x1(const Params& p, const Smem& S, int j, bool PB, int lane, int warp,
                                        __nv_bfloat16* x1s) {
  const int r = lane >> 2, c0 = lane & 3, st = S.jS[j];
  const bool ok = 8 + r < S.jC[j];
  const __nv_bfloat16* row =
      ok ? (PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD)
         : (PB ? p.inter : p.x);
  const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c0;
  __nv_bfloat16* dst = x1s + r * X1P + c0 * 8;
#pragma unroll
  for (int k = 0; k < 16; ++k) cp_async16(dst + k * 32, src + k * 4, ok);
  asm volatile("cp.async.commit_group;\n" ::);
}

struct RingCursor {
  int sl;
  uint32_t par;
  int rq, rleft;
  const unsigned char* rsrc;
};

// This warp's FP32 partials of one unit (its 512 K): tokens 0-7 (and 8-15 when TWO) in acc / acc3.
template <bool TWO>
__device__ __forceinline__ void unit_math(const Smem& S, const unsigned char* slot, const uint4 (&x0)[2 * NCH],
                                          const __nv_bfloat16* x1s, int lane, int warp, float (&acc)[4],
                                          float (&acc3)[4]) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
  const uint4 sc = unit_scales(slot, warp, lane);
  if (TWO) {
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
      const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
      const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      const uint32_t bq[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[s], r0, r1, r2, r3);
        const uint32_t a0 = bmul2(r0, sg), a1 = bmul2(r1, sg8), a2 = bmul2(r2, sg), a3 = bmul2(r3, sg8);
        mma_bf16((s & 1) ? acc2 : acc, a0, a1, a2, a3, b[2 * s], b[2 * s + 1]);
        mma_bf16((s & 1) ? acc4 : acc3, a0, a1, a2, a3, bq[2 * s], bq[2 * s + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      acc[k] += acc2[k];
      acc3[k] += acc4[k];
    }
  } else {
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[s], r0, r1, r2, r3);
        mma_bf16(s == 0 ? acc : s == 1 ? acc2 : s == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
                 bmul2(r3, sg8), b[2 * s], b[2 * s + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
  }
}

template <bool PB, bool TWO>
__device__ __forceinline__ void unit_compute(const Params& p, Smem& S, int q, int N, int v0, int qarr,
                                             unsigned char* ring, const uint4 (&x0)[2 * NCH],
                                             const __nv_bfloat16* x1s, RingCursor& cu) {
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  const int tid = MOE_TIDX, lane = tid & 31, warp = tid >> 5;
  mbar_wait(S.bars + cu.sl, cu.par);
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
  unit_math<TWO>(S, ring + cu.sl * UNIT_BYTES, x0, x1s, lane, warp, acc, acc3);
  const int bb = q % NRB;
  mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
  *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (TWO) *reinterpret_cast<float4*>(&S.red2[bb][warp][lane][0]) = make_float4(acc3[0], acc3[1], acc3[2], acc3[3]);
  MOE_CTA_SYNC();
  if (tid == 0) {
    if (cu.rq < N) {  // unit rq (= q + NS) into the slot unit q just released
      if (cu.rleft == 0) {  // a new contiguous run of one job
        int rj, rrb, run;
        unit_job(v0 + cu.rq, LG, rj, rrb, run);
        cu.rleft = min(N - cu.rq, run);
        cu.rsrc = p.w + ((size_t)S.jE[rj] * (1 << LG) + rrb) * (size_t)UNIT_BYTES;
      }
      unit_copy(ring + cu.sl * UNIT_BYTES, cu.rsrc, S.bars + cu.sl);
      cu.rsrc += UNIT_BYTES;
      --cu.rleft;
      ++cu.rq;
    }
    if (q < qarr) mbar_arrive1(S.wsrf + bb);  // the last units stay with warps 0..WSBLK-1
  }
  cu.sl = cu.sl == NS - 1 ? 0 : cu.sl + 1;
  cu.par ^= cu.sl == 0 ? 1u : 0u;
}

template <bool PB>
__device__ __forceinline__ void compute_loop(const Params& p, Smem& S, unsigned char* ring) {
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  const int tid = MOE_TIDX, lane = tid & 31, warp = tid >> 5;
  const int v0 = S.wsr[0], N = S.wsr[1] - v0;
  uint4 x0[2 * NCH];
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0, 0, 0, 0);
  __nv_bfloat16* x1s = reinterpret_cast<__nv_bfloat16*>(ring + NS * UNIT_BYTES) + warp * 8 * X1P;
  const int qarr = N - min(WSBLK, N);  // units from here keep their partial buffers
  RingCursor cu{0, 0u, NS, 0, nullptr};
  int q = 0;
  while (q < N) {
    int j, rb, run;
    unit_job(v0 + q, LG, j, rb, run);
    const int qend = q + min(N - q, run);
    const bool two = S.jC[j] > 8;
    if (two) load_x1(p, S, j, PB, lane, warp, x1s);  // async, overlapped with the x0 register loads
    load_x0(p, S, j, PB, lane, warp, x0);
    if (two) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncwarp();
      for (; q < qend; ++q) unit_compute<PB, true>(p, S, q, N, v0, qarr, ring, x0, x1s, cu);
    } else {
      for (; q < qend; ++q) unit_compute<PB, false>(p, S, q, N, v0, qarr, ring, x0, x1s, cu);
    }
  }
  if (warp < WSBLK && warp < N) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int qq = N - 1 - warp, bb = qq % NRB;
    int j, rb, run;
    unit_job(v0 + qq, LG, j, rb, run);
    epilogue<PB>(p, S, j, rb, 0, sum_partials(S.red[bb], lane), lane);
    if (S.jC[j] > 8) epilogue<PB>(p, S, j, rb, 1, sum_partials(S.red2[bb], lane), lane);
  }
}

// ---------------------------------------------------------------- helper warp: ring prologue + epilogues
template <bool PB>
__device__ void helper_loop(const Params& p, Smem& S, unsigned char* ring) {
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  const int lane = MOE_TIDX & 31;
  MOE_WS_JOIN();  // routing tables and this CTA's range are ready
  const int v0 = S.wsr[0], N = S.wsr[1] - v0;
  if (lane == 0) {
    for (int q = S.preissued; q < NS && q < N; ++q) {
      int j, rb, run;
      unit_job(v0 + q, LG, j, rb, run);
      unit_copy(ring + q * UNIT_BYTES, p.w + ((size_t)S.jE[j] * (1 << LG) + rb) * (size_t)UNIT_BYTES, S.bars + q);
    }
  }
  const int Nh = N - min(WSBLK, N);
  for (int q = 0; q < Nh; ++q) {
    int j, rb, run;
    unit_job(v0 + q, LG, j, rb, run);
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    const float4 sm = sum_partials(S.red[bb], lane);
    const bool two = S.jC[j] > 8;
    float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (two) s2 = sum_partials(S.red2[bb], lane);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    epilogue<PB>(p, S, j, rb, 0, sm, lane);
    if (two) epilogue<PB>(p, S, j, rb, 1, s2, lane);
  }
  MOE_WS_JOIN();
}

// ================================================================ fat launches
// One ring item (36 KB) into a slot; all 32 lanes of a warp call it. A skinny item is unit r of expert e. A fat item
// (r = 16 b + s) is K-slice s (256 K) of the units 16 b .. 16 b + 15: unit u's codes [c 4 (s & 1) .. +3] of warp slice
// s >> 1 (2 KB at s * 2 KB) to slot + 2 KB u, its scales (256 B at 32 KB + s * 256 B) to slot + 32 KB + 256 B u.
__device__ __forceinline__ void issue_item(const Params& p, unsigned char* slot, uint64_t* bar, int e, int r, bool fat,
                                           int LG, int lane) {
  const unsigned char* eb = p.w + (size_t)e * ((size_t)UNIT_BYTES << LG);
  if (!fat) {
    if (lane == 0) unit_copy(slot, eb + (size_t)r * UNIT_BYTES, bar);
    return;
  }
  if (lane == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  __syncwarp();
  const int u = lane & 15, st = r & 15;
  const unsigned char* ub = eb + (size_t)((r & ~15) + u) * UNIT_BYTES;
  if (lane < 16)
    bulk_copy(slot + u * 2048, ub + st * 2048, 2048, bar);
  else
    bulk_copy(slot + UNIT_CODES + u * 256, ub + UNIT_CODES + st * 256, 256, bar);
}

// A fat launch's CTA works through its fat items [wsr[0], wsr[1]) (whole 16-item blocks), then its skinny items
// [wsr2[0], wsr2[1]); q is the position in that sequence.
__device__ __forceinline__ int fl_item(const Smem& S, int q) {
  const int n1 = S.wsr[1] - S.wsr[0];
  return q < n1 ? S.wsr[0] + q : S.wsr2[0] + (q - n1);
}

struct RingCursorF {
  int sl;
  uint32_t par;
};
// After the CTA-wide sync that ends an item: the helper warp refills its slot (and sums a skinny unit's partials).
__device__ __forceinline__ void item_done(Smem& S, RingCursorF& cu, int tid) {
  if (tid == 0) mbar_arrive1(S.done + cu.sl);
  cu.sl = cu.sl == NS - 1 ? 0 : cu.sl + 1;
  cu.par ^= cu.sl == 0 ? 1u : 0u;
}

// x tile of fat job j for K-slice s (256 K): the token rows of its n-tiles (zero-filled past the count), all compute
// threads.
__device__ __forceinline__ void load_xf(const Params& p, const Smem& S, int j, bool PB, int tid, int s,
                                        __nv_bfloat16* xb) {
  const int sg = tid & 7, st = S.jS[j], cnt = S.jC[j], rows = (cnt + 7) & ~7;
#pragma unroll
  for (int row = tid >> 3; row < FT; row += NT / 8) {
    if (row >= rows) break;
    const bool ok = row < cnt;
    const __nv_bfloat16* src_row =
        ok ? (PB ? p.inter + (size_t)(st + row) * ID : p.x + (size_t)(S.ent[st + row] >> 3) * HD) : (PB ? p.inter : p.x);
    const uint4* src = reinterpret_cast<const uint4*>(src_row + 256 * s) + sg;
    __nv_bfloat16* dst = xb + row * XFP + sg * 8;
#pragma unroll
    for (int m = 0; m < 4; ++m) cp_async16(dst + m * 64, src + m * 8, ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
}

// One fat item: warp w takes units 2 w, 2 w + 1 of the 16-unit block, the item's 256 K and NTL n-tiles of the job's
// tokens; the FP32 sums over all of K stay in this warp's registers (no cross-warp partials).
template <int NTL>
__device__ __forceinline__ void fat_item(const unsigned char* slot, const Smem& S, const __nv_bfloat16* xb, int lane,
                                         int warp, float (&acc)[2][FNT][4]) {
  uint2 sc[2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
    sc[i] = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (2 * warp + i) * 256 + lane * 8);
  const __nv_bfloat16* xr = xb + (lane >> 2) * XFP + 16 * (lane & 3);
#pragma unroll
  for (int cl = 0; cl < 4; ++cl) {
    uint4 w[2];
    uint32_t sg[2], sg8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      w[i] = *reinterpret_cast<const uint4*>(slot + (2 * warp + i) * 2048 + cl * 512 + lane * 16);
      const uint32_t sw = (cl < 2 ? sc[i].x : sc[i].y) >> ((cl & 1) * 16);
      sg[i] = S.lut[sw & 0xff];
      sg8[i] = S.lut[(sw >> 8) & 0xff];
    }
    uint32_t b[NTL][8];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 x0 = *reinterpret_cast<const uint4*>(xr + nt * 8 * XFP + cl * 64);
      const uint4 x1 = *reinterpret_cast<const uint4*>(xr + nt * 8 * XFP + cl * 64 + 8);
      b[nt][0] = x0.x, b[nt][1] = x0.y, b[nt][2] = x0.z, b[nt][3] = x0.w;
      b[nt][4] = x1.x, b[nt][5] = x1.y, b[nt][6] = x1.z, b[nt][7] = x1.w;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t ww = s == 0 ? w[i].x : s == 1 ? w[i].y : s == 2 ? w[i].z : w[i].w;
        uint32_t r0, r1, r2, r3;
        dq4(ww, r0, r1, r2, r3);
        const uint32_t a0 = bmul2(r0, sg[i]), a1 = bmul2(r1, sg8[i]), a2 = bmul2(r2, sg[i]), a3 = bmul2(r3, sg8[i]);
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) mma_bf16(acc[i][nt], a0, a1, a2, a3, b[nt][2 * s], b[nt][2 * s + 1]);
      }
    }
  }
}

// Items r0 .. r0 + n - 1 of fat job j (whole 16-item blocks), then their epilogues block by block.
template <bool PB>
__device__ __forceinline__ void fat_run(const Params& p, Smem& S, int j, int r0, int n, unsigned char* ring,
                                        RingCursorF& cu) {
  const int tid = MOE_TIDX, lane = tid & 31, warp = tid >> 5;
  __nv_bfloat16* xf = reinterpret_cast<__nv_bfloat16*>(ring + NS * UNIT_BYTES);  // the skinny x1 tiles' space
  load_xf(p, S, j, PB, tid, r0 & 15, xf + (r0 & 1) * XF_BUF);
  asm volatile("cp.async.wait_group 0;\n" ::);
  MOE_CTA_SYNC();
  float acc[2][FNT][4];
  const int ntl = (S.jC[j] + 7) / 8;
  for (int r = r0; r < r0 + n; ++r) {
    if ((r & 15) == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < FNT; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) acc[i][nt][k] = 0.f;
    }
    if (r + 1 < r0 + n) load_xf(p, S, j, PB, tid, (r + 1) & 15, xf + ((r + 1) & 1) * XF_BUF);  // next item's x
    mbar_wait(S.bars + cu.sl, cu.par);
    const unsigned char* slot = ring + cu.sl * UNIT_BYTES;
    const __nv_bfloat16* xb = xf + (r & 1) * XF_BUF;
    if (ntl >= FNT)
      fat_item<FNT>(slot, S, xb, lane, warp, acc);
    else if (ntl == FNT - 1 || FNT <= 4)
      fat_item<(FNT > 3 ? FNT - 1 : 3)>(slot, S, xb, lane, warp, acc);
    else if (ntl == FNT - 2 || FNT <= 5)
      fat_item<(FNT > 4 ? FNT - 2 : 3)>(slot, S, xb, lane, warp, acc);
    else
      fat_item<3>(slot, S, xb, lane, warp, acc);
    if ((r & 15) == 15) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < FNT; ++nt)
          epilogue<PB>(p, S, j, (r & ~15) + 2 * warp + i, nt,
                       make_float4(acc[i][nt][0], acc[i][nt][1], acc[i][nt][2], acc[i][nt][3]), lane);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    MOE_CTA_SYNC();
    item_done(S, cu, tid);
  }
}

template <bool PB>
__device__ __forceinline__ void compute_loop_f(const Params& p, Smem& S, unsigned char* ring) {
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  constexpr int RBS = 1 << LG;
  const int tid = MOE_TIDX, lane = tid & 31, warp = tid >> 5;
  const int f0 = S.wsr[0], n1 = S.wsr[1] - f0, k0 = S.wsr2[0], n2 = S.wsr2[1] - k0;
  RingCursorF cu{0, 0u};
  for (int q = 0; q < n1;) {  // fat items, one job at a time
    const int v = f0 + q, r = v & (RBS - 1), n = min(n1 - q, RBS - r);
    fat_run<PB>(p, S, v >> LG, r, n, ring, cu);
    q += n;
  }
  uint4 x0[2 * NCH];
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0, 0, 0, 0);
  __nv_bfloat16* x1s = reinterpret_cast<__nv_bfloat16*>(ring + NS * UNIT_BYTES) + warp * 8 * X1P;
  for (int q = 0; q < n2;) {  // skinny units: partial buffers by q, epilogues by the helper (the last WSBLK: below)
    int j, rb, run;
    unit_job(k0 + q, LG, j, rb, run);
    const int qend = q + min(n2 - q, run);
    const bool two = S.jC[j] > 8;
    if (two) load_x1(p, S, j, PB, lane, warp, x1s);
    load_x0(p, S, j, PB, lane, warp, x0);
    if (two) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncwarp();
    }
    for (; q < qend; ++q) {
      mbar_wait(S.bars + cu.sl, cu.par);
      float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
      if (two)
        unit_math<true>(S, ring + cu.sl * UNIT_BYTES, x0, x1s, lane, warp, acc, acc3);
      else
        unit_math<false>(S, ring + cu.sl * UNIT_BYTES, x0, x1s, lane, warp, acc, acc3);
      const int bb = q % NRB;
      mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's last unit
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      if (two) *reinterpret_cast<float4*>(&S.red2[bb][warp][lane][0]) = make_float4(acc3[0], acc3[1], acc3[2], acc3[3]);
      MOE_CTA_SYNC();
      item_done(S, cu, tid);
    }
  }
  if (warp < WSBLK && warp < n2) {  // the CTA's last skinny units: epilogues here, not behind the helper's queue
    const int qq = n2 - 1 - warp, bb = qq % NRB;
    int j, rb, run;
    unit_job(k0 + qq, LG, j, rb, run);
    epilogue<PB>(p, S, j, rb, 0, sum_partials(S.red[bb], lane), lane);
    if (S.jC[j] > 8) epilogue<PB>(p, S, j, rb, 1, sum_partials(S.red2[bb], lane), lane);
  }
}

// Fat launches: the helper issues every copy after the first FAST1 (slot of item q -> item q + NS once the compute
// warps are done with q) and sums the skinny units' partials (but the last WSBLK).
template <bool PB>
__device__ void helper_loop_f(const Params& p, Smem& S, unsigned char* ring) {
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  constexpr int RBS = 1 << LG;
  const int lane = MOE_TIDX & 31;
  MOE_WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int n1 = S.wsr[1] - S.wsr[0], n2 = S.wsr2[1] - S.wsr2[0], N = n1 + n2;
  auto issue = [&](int q, int sl) {
    const int v = fl_item(S, q), j = v >> LG;
    issue_item(p, ring + sl * UNIT_BYTES, S.bars + sl, S.jE[j], v & (RBS - 1), q < n1, LG, lane);
  };
  for (int q = S.preissued; q < NS && q < N; ++q) issue(q, q);
  const int Nh = n2 - min(WSBLK, n2);
  int sl = 0;
  uint32_t par = 0;
  for (int q = 0; q < N; ++q) {
    const int qs = q - n1;  // skinny unit index (< 0: a fat item)
    if (q + NS >= N && qs >= Nh) break;  // nothing left to copy or to sum
    mbar_wait(S.done + sl, par);
    if (q + NS < N) issue(q + NS, sl);
    sl = sl == NS - 1 ? 0 : sl + 1;
    par ^= sl == 0 ? 1u : 0u;
    if (qs < 0 || qs >= Nh) continue;
    int j, rb, run;
    unit_job(S.wsr2[0] + qs, LG, j, rb, run);
    const bool two = S.jC[j] > 8;
    const int bb = qs % NRB;
    const float4 sm = sum_partials(S.red[bb], lane);
    float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (two) s2 = sum_partials(S.red2[bb], lane);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    epilogue<PB>(p, S, j, rb, 0, sm, lane);
    if (two) epilogue<PB>(p, S, j, rb, 1, s2, lane);
  }
  MOE_WS_JOIN();
}

// ---------------------------------------------------------------- the phase kernel
// PB = false: inter = SwiGLU(x @ W13^T) per route; PB = true: y = inter @ W2^T per route. FAT: a fat launch (fat jobs,
// helper-issued copies, the two-range CTA split below).
template <bool PB, bool FAT>
__global__ void __launch_bounds__(NTL, 1) moe_phase_kernel(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  __trap();  // TMA bulk copies, mbarrier try_wait and griddepcontrol need sm_90 (the module also builds for sm_80,
             // where only the pack / dequant kernels run)
#else
  constexpr int LG = PB ? RB_B_LOG : RB_A_LOG;
  constexpr int RBS = 1 << LG;
  Smem& S = *reinterpret_cast<Smem*>(moe_smem_raw);
  unsigned char* ring = moe_smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = MOE_TIDX;
  if (!PB) {
    // phase A reads the router's outputs and x; let phase B launch early (it waits for this grid before
    // reading inter: griddepcontrol.wait waits for the whole primary grid to complete and flush)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  } else if (MOE_PDL_NEXT) {  // the finalize (a programmatic dependent) waits for this grid itself
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  }
  if (tid >= NT) {
    if (FAT)
      helper_loop_f<PB>(p, S, ring);
    else
      helper_loop<PB>(p, S, ring);
    return;
  }
  if (tid >= NT - 32) {
    // FAST1 warp: per-expert route counts -> jobs -> this CTA's cost-weighted unit range, and the first
    // units' copies, before the routing tables are complete (lane = local expert)
    const int ln = tid & 31;
    S.fcnt[ln] = 0;
    if (ln == 0) {  // the barriers first: their init overlaps the id loads
      for (int k = 0; k < NS; ++k) {
        mbar_init(S.bars + k, 1);
        if (FAT) mbar_init(S.done + k, 1);
      }
      for (int k = 0; k < NRB; ++k) {
        mbar_init(S.wsrf + k, 1);
        mbar_init(S.wsre + k, 1);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
    // 4 ids per lane and load, up to 8 loads in flight (the id rows are 16-byte aligned, M * 8 a multiple of 4)
    for (int i0 = 0; i0 < p.M * TOPK; i0 += 32 * 4 * 8) {
      int4 v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = i0 + 4 * (32 * k + ln);
        v[k] = i < p.M * TOPK ? __ldg(reinterpret_cast<const int4*>(p.topk_ids + i)) : make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (i0 + 4 * 32 * k >= p.M * TOPK) break;
        const int i = i0 + 4 * (32 * k + ln);
        int e4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          int e = e4[h] - p.lo;
          if (i >= p.M * TOPK || e < 0 || e >= p.nloc) e = -1;
          e4[h] = e;
          const unsigned peers = __match_any_sync(0xffffffffu, e);
          if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
        }
        if (!PB && blockIdx.x == 0 && i < p.M * TOPK)
          *reinterpret_cast<int4*>(p.local_ids + i) = make_int4(e4[0], e4[1], e4[2], e4[3]);
      }
    }
    __syncwarp();
    __syncwarp();
    if constexpr (FAT) {
      // Two ranges per CTA: an even share of the fat jobs' 16-item blocks, and skinny items filling the CTA up to its
      // share of the modelled cost (when no CTA's fat share exceeds that; else an even share of the skinny cost too).
      constexpr int BPJ = RBS / 16;  // blocks per fat job
      const int fc = S.fcnt[ln], nfj = fat_jobs(fc), nsk = skinny_jobs(fc);
      const int flast = min(FT, fc - (nfj > 0 ? nfj - 1 : 0) * FT);  // routes of the expert's last fat job
      const int cbf = 16 * fat_cost(FNT), cbl = 16 * fat_cost((flast + 7) / 8);  // per fat block
      const int nb = nfj * BPJ, cf = nfj > 0 ? (nfj - 1) * BPJ * cbf + BPJ * cbl : 0;
      const int skc = fc <= SK_T ? fc : fc % FT;  // routes of the expert's skinny job, if it has one
      const int wsk = nsk ? (skc > 8 ? M2W2F : M2W1) : 0, cs = wsk * RBS;
      int fi = nfj, si = nsk, csi = cs, bi = nb, cfi = cf, mb = nfj > 0 ? max(cbf, cbl) : 0;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, fi, d), b = __shfl_up_sync(0xffffffffu, si, d),
                  c = __shfl_up_sync(0xffffffffu, csi, d), e = __shfl_up_sync(0xffffffffu, bi, d),
                  f = __shfl_up_sync(0xffffffffu, cfi, d);
        if (ln >= d) fi += a, si += b, csi += c, bi += e, cfi += f;
        mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, d));
      }
      const int nF = __shfl_sync(0xffffffffu, fi, 31), nSk = __shfl_sync(0xffffffffu, si, 31);
      const int Cs = __shfl_sync(0xffffffffu, csi, 31), NFB = __shfl_sync(0xffffffffu, bi, 31);
      const int Cf = __shfl_sync(0xffffffffu, cfi, 31), C = Cf + Cs;
      const int G = gridDim.x, c = blockIdx.x;
      const float rG = __fdividef(1.f, (float)G);
      auto fcost = [&](int fb) -> int {  // modelled cost of fat blocks [0, fb)
        if (fb >= NFB) return Cf;
        const int le = __ffs(__ballot_sync(0xffffffffu, bi > fb)) - 1;
        const int bb = fb - __shfl_sync(0xffffffffu, bi - nb, le), cex = __shfl_sync(0xffffffffu, cfi - cf, le);
        const int full = __shfl_sync(0xffffffffu, nfj > 0 ? (nfj - 1) * BPJ : 0, le);
        const int c1 = __shfl_sync(0xffffffffu, cbf, le), c2 = __shfl_sync(0xffffffffu, cbl, le);
        return cex + (bb <= full ? bb * c1 : full * c1 + (bb - full) * c2);
      };
      const bool comp = (NFB + G - 1) / G * mb <= C / G;  // then no CTA's fat cost exceeds its share: monotone
      auto pos = [&](int cc, int fb) -> int {  // skinny cost position of CTA cc (fat blocks before it: fb)
        if (cc >= G) return Cs;
        return comp ? min(Cs, max(0, muldiv_g(C, cc, G, rG) - fcost(fb))) : muldiv_g(Cs, cc, G, rG);
      };
      auto sk_item = [&](int P) -> int {  // first skinny item whose cost prefix reaches P
        if (P >= Cs) return nSk * RBS;
        const int le = __ffs(__ballot_sync(0xffffffffu, csi > P)) - 1;
        const int cexcl = __shfl_sync(0xffffffffu, csi - cs, le), sj = __shfl_sync(0xffffffffu, si - nsk, le);
        const int w = __shfl_sync(0xffffffffu, wsk, le);
        return sj * RBS + (P - cexcl + w - 1) / w;
      };
      const int fb0 = muldiv_g(NFB, c, G, rG), fb1 = muldiv_g(NFB, c + 1, G, rG);
      const int f0 = 16 * fb0, f1 = 16 * fb1;
      const int k0 = nF * RBS + sk_item(pos(c, fb0)), k1 = nF * RBS + sk_item(pos(c + 1, fb1));
      const int nfi = f1 - f0, n1 = min(FAST1, nfi + (k1 - k0));
#pragma unroll
      for (int i = 0; i < FAST1; ++i) {  // the first items' copies (n1 is warp-uniform)
        if (i >= n1) break;
        const int v = i < nfi ? f0 + i : k0 + (i - nfi), jj = v >> LG;
        const bool fat = i < nfi;
        const int le = __ffs(__ballot_sync(0xffffffffu, fat ? fi > jj : si > jj - nF)) - 1;
        issue_item(p, ring + i * UNIT_BYTES, S.bars + i, le, v & (RBS - 1), fat, LG, ln);
      }
      if (ln == 0) {
        S.preissued = n1 > 0 ? n1 : 0;
        S.wsr[0] = f0;
        S.wsr[1] = f1;
        S.wsr2[0] = k0;
        S.wsr2[1] = k1;
      }
    } else {
    const int fc = S.fcnt[ln], je = (fc + SK_T - 1) / SK_T;
    int jincl = je;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, jincl, d);
      if (ln >= d) jincl += v;
    }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int G = gridDim.x;
    const float rG = __fdividef(1.f, (float)G);
    int u0 = muldiv_g(njob * RBS, blockIdx.x, G, rG), u1 = muldiv_g(njob * RBS, blockIdx.x + 1, G, rG);
    if (__any_sync(0xffffffffu, fc > 8)) {
      // with 2-tile jobs: u(x) = first unit whose cost prefix reaches x; an expert's 2-tile jobs come first,
      // then its last job (1 tile when <= 8 tokens remain)
      const int fr = fc & 15;
      const int n1j = (fr >= 1 && fr <= 8) ? 1 : 0, n2j = je - n1j;
      constexpr int W2 = PB ? M2W2B : M2W2;
      const int cwe = n2j * W2 + n1j * M2W1;
      int cwi = cwe;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, cwi, d);
        if (ln >= d) cwi += v;
      }
      const int ctot = __shfl_sync(0xffffffffu, cwi, 31);
      auto unit_at = [&](int c) -> int {
        if (c >= G) return njob * RBS;
        const int x = muldiv_g(ctot * RBS, c, G, rG);
        const unsigned bal = __ballot_sync(0xffffffffu, cwi * RBS > x);
        const int le = __ffs(bal) - 1;
        const int cexcl = __shfl_sync(0xffffffffu, (cwi - cwe) * RBS, le);
        const int uexcl = __shfl_sync(0xffffffffu, (jincl - je) * RBS, le);
        const int n2 = __shfl_sync(0xffffffffu, n2j, le);
        const int d = x - cexcl, c2 = n2 * RBS * W2;
        return uexcl + (d <= c2 ? (d + W2 - 1) / W2 : n2 * RBS + (d - c2 + M2W1 - 1) / M2W1);
      };
      u0 = unit_at(blockIdx.x);
      u1 = unit_at(blockIdx.x + 1);
    }
    const int n1 = min(FAST1, u1 - u0);
    int fex[FAST1];
#pragma unroll
    for (int i = 0; i < FAST1; ++i) {  // expert of unit u0 + i (n1 is warp-uniform: every lane runs the ballots)
      const int jj = (u0 + i) >> LG;
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
    if (ln == 0) {
#pragma unroll
      for (int i = 0; i < FAST1; ++i) {
        if (i >= n1) break;
        unit_copy(ring + i * UNIT_BYTES, p.w + ((size_t)fex[i] * RBS + ((u0 + i) & (RBS - 1))) * (size_t)UNIT_BYTES,
                  S.bars + i);
      }
      S.preissued = n1 > 0 ? n1 : 0;
      S.wsr[0] = u0;
      S.wsr[1] = u1;
    }
    }
  }
  if (!PB) {  // pull every token row of x into L2 now (one 128 B line per thread-iteration)
    for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  }
  for (int i = tid; i < 256; i += NT) S.lut[i] = lut_entry(i);
  if (tid < RT_N) route<FAT>(p, S);
  MOE_WS_JOIN();
  if (PB) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // phase A's inter rows are read from here on
  if (FAT)
    compute_loop_f<PB>(p, S, ring);
  else
    compute_loop<PB>(p, S, ring);
  MOE_WS_JOIN();  // the helper's last epilogue stores are done
#endif
}

inline size_t phase_smem_bytes() {
  return ((sizeof(Smem) + 127) / 128) * 128 + (size_t)NS * UNIT_BYTES + (size_t)NW * 8 * X1P * 2;
}

// ---------------------------------------------------------------- packing: checkpoint -> unit layout
// Unit u = (expert e, 16-row block rb) of a [R, K] NVFP4 matrix (codes [R, K / 2], low nibble first; scales
// [R, K / 16] e4m3): 32 KB of words [w (8)][c (8)][lane (32)][s (4)] then 4 KB of scales (see below).
// Lane (g, t), word s of chunk c, warp slice w holds row (h, g) = rows g / g + 8 of the block and
// k = 512 w + 64 c + 16 t + 4 s + j: register r (h = r & 1, j0 = 2 (r >> 1)) holds j = j0 (low half) and
// j0 + 1 (high half), its code bits (m, e0, e1, s) at output bits (6, 7, 8, 15) (+16 for the high half),
// stored at source bit (o + d) mod 32 with d = (0, 28, 22, 26)[r] (18 for r = 3's e1 bit), which dq4 undoes.
// The scale byte of row (h, g) for k-block 32 w + 4 c + t sits at [w][c >> 2][lane][c & 3][h] (the public build:
// [w][lane][c][h]; the halves let a fat item load the scales of 256 K in one piece). GATED: rows of block rb are
// gate rows 8 rb + g (h = 0) and up rows I + 8 rb + g (h = 1), so phase A's epilogue sees gate and up together.
template <bool GATED>
__global__ void pack_units_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sf,
                                  uint8_t* __restrict__ out, int rows, int k) {
  const int rb = blockIdx.x, e = blockIdx.y;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int nrb = rows / 16, kb = k / 2, ks = k / 16;
  int src_row[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) src_row[h] = GATED ? (h ? rows / 2 : 0) + 8 * rb + g : 16 * rb + 8 * h + g;
  const uint8_t* cb = codes + (size_t)e * rows * kb;
  const uint8_t* sb = sf + (size_t)e * rows * ks;
  uint8_t* ub = out + ((size_t)e * nrb + rb) * UNIT_BYTES;
  for (int c = 0; c < 8; ++c) {
    uint32_t word[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k0 = 512 * w + 64 * c + 16 * t + 4 * s;  // even: codes k0..k0+3 are bytes k0/2, k0/2+1
      uint32_t q = 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int h = r & 1, j0 = 2 * (r >> 1);
        const uint8_t byte = cb[(size_t)src_row[h] * kb + (k0 + j0) / 2];  // j0, j0 + 1 share one byte
#pragma unroll
        for (int up = 0; up < 2; ++up) {
          const uint32_t code = up ? (byte >> 4) : (byte & 15);
#pragma unroll
          for (int bit = 0; bit < 4; ++bit) {
            const int o = (bit == 3 ? 15 : 6 + bit) + 16 * up;
            const int d = r == 0 ? 0 : r == 1 ? 28 : r == 2 ? 22 : (bit == 2 ? 18 : 26);
            q |= ((code >> bit) & 1u) << ((o + d) & 31);
          }
        }
      }
      word[s] = q;
    }
    *reinterpret_cast<uint4*>(ub + ((w * 8 + c) * 32 + lane) * 16) = make_uint4(word[0], word[1], word[2], word[3]);
  }
  __align__(16) uint8_t sc[16];
#pragma unroll
  for (int c = 0; c < 8; ++c)
#pragma unroll
    for (int h = 0; h < 2; ++h) sc[2 * c + h] = sb[(size_t)src_row[h] * ks + 32 * w + 4 * c + t];
  *reinterpret_cast<uint2*>(ub + UNIT_CODES + w * 512 + lane * 8) = *reinterpret_cast<const uint2*>(sc);
  *reinterpret_cast<uint2*>(ub + UNIT_CODES + w * 512 + 256 + lane * 8) = *reinterpret_cast<const uint2*>(sc + 8);
}

// ---------------------------------------------------------------- exact dequant of the unit layout
// out[g][k][n] = e2m1 * block scale (BF16, exact: at most 6 significant bits) of expert expert_ids[g] (only
// the routed experts of a batch are expanded), [K, N] row major as the dense prefill GEMMs read it (N = gate
// columns then up columns when GATED).
// A CTA turns 8 row blocks x 256 K into a [256][128] smem tile (16-byte segments XOR-swizzled by k so the
// fragment-order stores do not conflict), then writes it out with 16-byte stores.
template <bool GATED>
__global__ void __launch_bounds__(256) dequant_units_kernel(const uint8_t* __restrict__ units,
                                                            const int* __restrict__ expert_ids,
                                                            __nv_bfloat16* __restrict__ out, int rows, int k) {
  __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(moe_smem_raw);       // [256][128]
  uint32_t* lut = reinterpret_cast<uint32_t*>(moe_smem_raw + 256 * 128 * 2);  // [256]
  const int rg = blockIdx.x, kq = blockIdx.y, gidx = blockIdx.z;
  const int kw = kq >> 1, kh = kq & 1;  // warp slice (512 K) of the unit layout, half of it
  const int e = __ldg(expert_ids + gidx);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  lut[threadIdx.x] = lut_entry(threadIdx.x);
  __syncthreads();
  const int rb = 8 * rg + w;  // this warp's row block
  const uint8_t* ub = units + ((size_t)e * (rows / 16) + rb) * UNIT_BYTES;
  const uint4 sc = unit_scales(ub, kw, lane);
  int col[2];  // tile column of unit row (h, g) of this warp's block
#pragma unroll
  for (int h = 0; h < 2; ++h) col[h] = GATED ? 64 * h + 8 * w + g : 16 * w + 8 * h + g;
#pragma unroll
  for (int cl = 0; cl < 4; ++cl) {
    const int c = 4 * kh + cl;
    const uint4 wv = *reinterpret_cast<const uint4*>(ub + ((kw * 8 + c) * 32 + lane) * 16);
    const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
    const uint32_t sg = lut[sw & 0xff], sg8 = lut[(sw >> 8) & 0xff];
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t r[4];
      dq4(ww[s], r[0], r[1], r[2], r[3]);
      // value * 2^-62 (exact in BF16), times 2^62 (a power of two: still exact) = value * block scale
      r[0] = bmul2(bmul2(r[0], sg), kTwo62x2);
      r[1] = bmul2(bmul2(r[1], sg8), kTwo62x2);
      r[2] = bmul2(bmul2(r[2], sg), kTwo62x2);
      r[3] = bmul2(bmul2(r[3], sg8), kTwo62x2);
#pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        const int h = ri & 1, j0 = 2 * (ri >> 1);
#pragma unroll
        for (int up = 0; up < 2; ++up) {
          const int kl = 64 * cl + 16 * t + 4 * s + j0 + up;  // (kl >> 4) & 3 == t
          reinterpret_cast<unsigned short*>(tile)[kl * 128 + (((col[h] >> 3) ^ t) << 3) + (col[h] & 7)] =
              static_cast<unsigned short>(r[ri] >> (16 * up));
        }
      }
    }
  }
  __syncthreads();
  // 256 rows x 16 segments of 8 columns; GATED: tile columns 0..63 are gate columns 64 rg + 0..63, 64..127 up
  __nv_bfloat16* ob = out + (size_t)gidx * k * rows;
  for (int i = threadIdx.x; i < 256 * 16; i += 256) {
    const int kl = i >> 4, seg = i & 15;
    const int n0 = GATED ? (seg < 8 ? 0 : rows / 2) + 64 * rg + 8 * (seg & 7) : 128 * rg + 8 * seg;
    const uint4 v = *reinterpret_cast<const uint4*>(tile + kl * 128 + ((seg ^ ((kl >> 4) & 3)) << 3));
    *reinterpret_cast<uint4*>(ob + (size_t)(512 * kw + 256 * kh + kl) * rows + n0) = v;
  }
}

constexpr size_t DEQUANT_SMEM = 256 * 128 * 2 + 256 * 4;

// ================================================================ prefill grouped GEMM (eager, whole batch per launch)
// The local routes are sorted by expert once (wg_count_kernel, wg_place_kernel); wg_gather_perm_kernel copies their
// rows by sorted position; phase A writes the SwiGLU rows by sorted position, phase B the outputs by route
// (token * 8 + slot), as the kernels above. Persistent grouped GEMM on wgmma: tile = (expert, 8 units = 128 weight
// rows, <= 256 routes) x the whole K (W3_UPW 2: 16 units x <= 128 routes), CTAs take tiles blockIdx + k * grid, weight
// row tiles fastest (CTAs running together share a few route tiles' rows and stream the expert's weights through L2).
// The weights are wgmma's REGISTER A operand, decoded per warp from the unit layout exactly as by the kernels above
// (its mma.sync A fragments are wgmma's per-warp A fragments; no BF16 copy anywhere); FP32 accumulation; the epilogue
// is the dense path's: BF16(BF16(acc) x global scale), SwiGLU as the stock fast-math silu_and_mul. Only the FP32
// summation order differs from the dense path.
struct WgParams {
  CUtensorMap tb[4];           // the B rows [routes, 4096] (logical K order), boxes of 64 K x (box k) rows
  const unsigned char* w;      // units [nloc][rows / 16][36 KB]
  const float* gs;             // [nloc] global scales
  const int* meta;             // cnt[32], off[32], routes (wg_place_kernel)
  const int* srt;              // sorted position -> route (token * 8 + slot)
  __nv_bfloat16* out;          // A: inter [routes, ID] (logical K order); B: y [M * 8, HD]
  int nloc;
};

// coherent loads of the routing tables (written by an earlier kernel of the PDL chain: never the .nc path)
__device__ __forceinline__ int ld_cg(const int* p) {
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Routing, a stable sort by expert in blocks of RB_IDS ids: wg_count_kernel writes the local
// ids and each block's per-expert counts; wg_place_kernel (a programmatic dependent) sums the blocks before its own
// for its first positions, writes meta (block 0) and scatters the block's routes in order.
constexpr int RB_IDS = 2048;  // ids per routing block (1024 threads, 2 per thread)
__device__ __forceinline__ void route_warp_counts(const int* local_ids, int b0, int b1, int (*wc)[32], int warp,
                                                  int lane) {
  for (int i = b0 + lane; i - lane < b1; i += 32) {
    const int e = i < b1 ? ld_cg(local_ids + i) : -1;  // L2: written by other threads / the previous kernel
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] += __popc(peers);
    __syncwarp();
  }
}
__global__ void __launch_bounds__(1024) wg_count_kernel(const int* __restrict__ ids, int n, int lo, int nloc,
                                                        int* __restrict__ local_ids, int* __restrict__ bcnt) {
  __shared__ int wc[32][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = blockIdx.x * RB_IDS;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wg_place_kernel waits for this grid
#endif
  wc[warp][lane] = 0;
  for (int k = 0; k < 2; ++k) {
    const int i = base + k * 1024 + threadIdx.x;
    if (i < n) {
      int e = ld_cg(ids + i) - lo;
      local_ids[i] = (e < 0 || e >= nloc) ? -1 : e;
    }
  }
  __syncthreads();  // this block's local ids (written above by its own threads) are visible to the block
  const int b0 = base + warp * (RB_IDS / 32), b1 = min(n, b0 + RB_IDS / 32);
  route_warp_counts(local_ids, b0, b1, wc, warp, lane);
  __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < 32; ++w) c += wc[w][lane];
    bcnt[blockIdx.x * 32 + lane] = c;
  }
}
__global__ void __launch_bounds__(1024) wg_place_kernel(int n, const int* local_ids, const int* bcnt,
                                                        int* __restrict__ meta, int* __restrict__ srt) {
  __shared__ int wc[32][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = blockIdx.x * RB_IDS, nb = gridDim.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // local ids and block counts
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  wc[warp][lane] = 0;
  __syncthreads();
  const int b0 = base + warp * (RB_IDS / 32), b1 = min(n, b0 + RB_IDS / 32);
  route_warp_counts(local_ids, b0, b1, wc, warp, lane);
  __syncthreads();
  if (warp == 0) {  // lane = expert: first position of each warp's first route of it
    int before = 0, total = 0;
    for (int b = 0; b < nb; ++b) {
      const int v = ld_cg(bcnt + b * 32 + lane);
      before += b < (int)blockIdx.x ? v : 0;
      total += v;
    }
    int incl = total;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int c = incl - total + before;  // expert's first position + the routes of earlier blocks
    for (int w = 0; w < 32; ++w) {
      const int v = wc[w][lane];
      wc[w][lane] = c;
      c += v;
    }
    if (blockIdx.x == 0) {
      meta[lane] = total;
      meta[32 + lane] = incl - total;
      if (lane == 31) meta[64] = incl;
    }
  }
  __syncthreads();
  for (int i = b0 + lane; i - lane < b1; i += 32) {
    const int e = i < b1 ? ld_cg(local_ids + i) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) srt[wc[warp][e] + __popc(peers & ((1u << lane) - 1u))] = i;
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] += __popc(peers);
    __syncwarp();
  }
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// K-major operand, 128-byte swizzle (8-row groups 1024 B apart, 1024-aligned base); + 2 per k16 step (32 bytes)
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
#define WG_F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define WG_F16(i) WG_F4(i), WG_F4(i + 4), WG_F4(i + 8), WG_F4(i + 12)
// silu(g) * u in FP32 exactly as the stock silu_and_mul built with --use_fast_math (and the dense path's fused kernel)
__device__ __forceinline__ float silu_mul_fast(float g, float u) {
  float r;
  asm("{\n.reg .f32 t;\nmul.ftz.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\nadd.ftz.f32 t, t, 0f3F800000;\n"
      "div.approx.ftz.f32 t, %1, t;\nmul.ftz.f32 %0, t, %2;\n}\n"
      : "=f"(r)
      : "f"(g), "f"(u));
  return r;
}

// Warp roles: warp 0 issues the weight stages (bulk copies of the tile's units, 256 K each) and the B boxes; consumer
// warpgroups 1-2 decode their units' A fragments and run wgmma m64nNk16 (N = 64 / 128 / 192 / 256 by the tile's
// routes), GS k16 steps per group, each warpgroup's decode hidden behind the other's group. The unit
// layout orders K within each 64-K chunk as k = 16 t + 4 s + 0..3 for k16 step s of lane quad t, so the B rows are
// stored in that "logical" order (logical pair 8 s + 4 j + t holds natural pair 8 t + 2 s + j): phase A's rows by
// wg_gather_perm_kernel, phase B's by phase A's epilogue; one TMA box (64 K x the tile's N rows, 128-byte swizzle)
// per stage then lands them in the K-major layout wgmma reads.
#ifndef W3_GS  // k16 steps per wgmma group (2: two groups per 64-K chunk; 4: one)
#define W3_GS 4
#endif
#ifndef W3_PREG
#define W3_PREG 104
#endif
#ifndef W3_ORDER  // tile order within an expert (1: weight row tiles fastest; 0: route tiles fastest)
#define W3_ORDER 1
#endif
#ifndef W3_UPW  // units per consumer warp: 2 (tiles of 256 weight rows x <= 128 routes) or 1 (128 x <= 256)
#define W3_UPW 1
#endif
namespace w3 {
constexpr int UPW = W3_UPW, TU = 8 * UPW;  // units per warp, per tile
constexpr int BNMAX = 256 / UPW;           // routes per tile
constexpr int NXS = 4, NWS = 4;            // ring stages: 64 K of the routes' rows / 256 K of the tile's units
constexpr int XST = BNMAX * 128;           // bytes per x stage
constexpr int WSC = TU * 2048, WST = WSC + TU * 256;  // weight stage: codes of the TU units, then their scales
constexpr int GS = W3_GS;
static_assert(UPW == 1 || UPW == 2, "units per warp");
// PREG + 2 CREG <= 3 x 168 (the launch allocation; checked on the host)
constexpr int NTH = 384, PREG = W3_PREG, CREG = ((3 * 168 - PREG) / 2) & ~7;
constexpr int OFF_W = NXS * XST, OFF_LUT = OFF_W + NWS * WST, OFF_BAR = OFF_LUT + 1024;
constexpr size_t SMEM = 1024 + OFF_BAR + 2 * (NXS + NWS) * 8;
static_assert(SMEM <= 232448 && PREG + 2 * CREG <= 3 * 168, "smem / registers");
}  // namespace w3

// logical position of natural column f (even) within its 64-column chunk (pairs stay adjacent)
__device__ __forceinline__ int perm_col(int f) {
  const int P = (f & 63) >> 1;
  return (f & ~63) | ((8 * ((P >> 1) & 3) + 4 * (P & 1) + (P >> 3)) << 1);
}

// xs[position] = x[token of the route at position], each 64-K chunk in logical order: 4 rows per step staged in shared
// memory (coalesced 16-byte loads and stores; logical uint4 (chunk c, lc) holds natural pairs 8 w + lc, w = 0..3).
// (no __restrict__: the rows are read with coherent loads, never the non-coherent path, under programmatic launch)
__global__ void __launch_bounds__(256) wg_gather_perm_kernel(const __nv_bfloat16* x, const int* srt, __nv_bfloat16* xs,
                                                             int pos0, int pos1) {
  __shared__ __align__(16) uint32_t sb[4 * 64 * 40];  // [row][chunk][32 words + 8 pad: conflict-free reads]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // the routing tables
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  const int tid = threadIdx.x, routes = pos1;  // positions [pos0, pos1)
  for (int base = pos0 + blockIdx.x * 4; base < routes; base += gridDim.x * 4) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // uint4 i = tid + 256 k: row k / 2, uint4 u of the row
      const int r = k >> 1, u = tid + 256 * (k & 1), pos = base + r;
      if (pos < routes) {
        const uint4 v = reinterpret_cast<const uint4*>(x + (size_t)(ld_cg(srt + pos) >> 3) * HD)[u];
        *reinterpret_cast<uint4*>(sb + r * 2560 + (u >> 3) * 40 + 4 * (u & 7)) = v;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = k >> 1, u = tid + 256 * (k & 1), pos = base + r;
      if (pos < routes) {
        const uint32_t* cw = sb + r * 2560 + (u >> 3) * 40 + (u & 7);
        reinterpret_cast<uint4*>(xs + (size_t)pos * HD)[u] = make_uint4(cw[0], cw[8], cw[16], cw[24]);
      }
    }
    __syncthreads();
  }
}

// D[64 x N] += A (registers: this warp's 16 x 16 mma.sync A fragment) * B (smem descriptor), FP32 accumulate
__device__ __forceinline__ void w3_mma(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
               : WG_F16(0)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
__device__ __forceinline__ void w3_mma(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
               : WG_F16(0), WG_F16(16)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
__device__ __forceinline__ void w3_mma(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
               : WG_F16(0), WG_F16(16), WG_F16(32), WG_F16(48)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
#define W3_P0 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,"
#define W3_P10(d) "%" #d "0,%" #d "1,%" #d "2,%" #d "3,%" #d "4,%" #d "5,%" #d "6,%" #d "7,%" #d "8,%" #d "9,"
__device__ __forceinline__ void w3_mma(float (&d)[96], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\nwgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" W3_P0
               W3_P10(1) W3_P10(2) W3_P10(3) W3_P10(4) W3_P10(5) W3_P10(6) W3_P10(7) W3_P10(8)
               "%90,%91,%92,%93,%94,%95}, {%96,%97,%98,%99}, %100, p, 1, 1, 0;\n}\n"
               : WG_F16(0), WG_F16(16), WG_F16(32), WG_F16(48), WG_F16(64), WG_F16(80)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
__device__ __forceinline__ void w3_mma(float (&d)[128], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" W3_P0
               W3_P10(1) W3_P10(2) W3_P10(3) W3_P10(4) W3_P10(5) W3_P10(6) W3_P10(7) W3_P10(8) W3_P10(9) W3_P10(10)
               W3_P10(11) "%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
               : WG_F16(0), WG_F16(16), WG_F16(32), WG_F16(48), WG_F16(64), WG_F16(80), WG_F16(96), WG_F16(112)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
// weight stage: 256-K slice s of the TU units of row tile rt of an expert (all lanes of a warp)
__device__ __forceinline__ void w3_issue(const unsigned char* eb, unsigned char* slot, uint64_t* bar, int rt, int s,
                                         int lane) {
  if (lane == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(w3::WST) : "memory");
  __syncwarp();
  const int u = lane % w3::TU;
  const bool sc = lane >= w3::TU;
  if (lane < 2 * w3::TU)
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
            smem_u32(slot + (sc ? w3::WSC + u * 256 : u * 2048))),
        "l"(eb + (size_t)(w3::TU * rt + u) * UNIT_BYTES + (sc ? UNIT_CODES + s * 256 : s * 2048)), "r"(sc ? 256 : 2048),
        "r"(smem_u32(bar))
        : "memory");
}

// One tile of a consumer warp: units u0, u0 + 4 x BN routes, then its epilogue. A warpgroup waits for its wgmma group
// before decoding the next; the other warpgroup's group keeps the tensor cores busy.
template <int BN, bool PB>
__device__ __forceinline__ void w3_consume(const WgParams& p, unsigned char* sm, const uint32_t* lut, uint64_t* bars,
                                           int& q, int u0, int lane, int e, int rt, int p0, int n) {
  using namespace w3;
  uint64_t *xfull = bars, *xempty = bars + NXS, *wfull = bars + 2 * NXS, *wempty = wfull + NWS;
  float acc[UPW][BN / 2];
#pragma unroll
  for (int b = 0; b < UPW; ++b)
#pragma unroll
    for (int k = 0; k < BN / 2; ++k) {
      acc[b][k] = 0.f;
      asm volatile("" : "+f"(acc[b][k])::"memory");
    }
  uint2 sc[UPW];
  for (int c = 0; c < HD / 64; ++c, ++q) {
    const int v = q >> 2, wsl = v % NWS, xsl = q % NXS;
    const unsigned char* ws = sm + OFF_W + wsl * WST;
    if ((c & 3) == 0) {
      mbar_wait(wfull + wsl, (v / NWS) & 1);
#pragma unroll
      for (int b = 0; b < UPW; ++b) sc[b] = *reinterpret_cast<const uint2*>(ws + WSC + (u0 + 4 * b) * 256 + lane * 8);
    }
    mbar_wait(xfull + xsl, (q / NXS) & 1);
    __syncwarp();
    uint4 wq[UPW];
    uint32_t sg[UPW], sg8[UPW];
#pragma unroll
    for (int b = 0; b < UPW; ++b) {
      wq[b] = *reinterpret_cast<const uint4*>(ws + (u0 + 4 * b) * 2048 + (c & 3) * 512 + lane * 16);
      const uint32_t sw = ((c & 2) ? sc[b].y : sc[b].x) >> ((c & 1) * 16);
      sg[b] = lut[sw & 0xff];
      sg8[b] = lut[(sw >> 8) & 0xff];
    }
    const uint64_t desc = wg_desc(smem_u32(sm + xsl * XST));
#pragma unroll
    for (int s0 = 0; s0 < 4; s0 += GS) {  // GS k16 steps per wgmma group
      uint32_t a[GS][UPW][4];
#pragma unroll
      for (int si = 0; si < GS; ++si)
#pragma unroll
        for (int b = 0; b < UPW; ++b) {
          const int s = s0 + si;
          uint32_t ww = s == 0 ? wq[b].x : s == 1 ? wq[b].y : s == 2 ? wq[b].z : wq[b].w, r0, r1, r2, r3;
          asm volatile("" : "+r"(ww)::"memory");  // decode after the previous group's wait
          dq4(ww, r0, r1, r2, r3);
          a[si][b][0] = bmul2(r0, sg[b]), a[si][b][1] = bmul2(r1, sg8[b]);
          a[si][b][2] = bmul2(r2, sg[b]), a[si][b][3] = bmul2(r3, sg8[b]);
#pragma unroll
          for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(a[si][b][k])::"memory");
        }
      wg_fence();
#pragma unroll
      for (int si = 0; si < GS; ++si)
#pragma unroll
        for (int b = 0; b < UPW; ++b)
          w3_mma(acc[b], a[si][b][0], a[si][b][1], a[si][b][2], a[si][b][3], desc + 2 * (s0 + si));
      wg_commit();
      wg_wait0();
    }
    __syncwarp();
    if (lane == 0) {  // this chunk's x stage (and the weight stage after its last chunk) is free
      mbar_arrive1(xempty + xsl);
      if ((c & 3) == 3) mbar_arrive1(wempty + wsl);
    }
  }
#pragma unroll
  for (int b = 0; b < UPW; ++b)
#pragma unroll
    for (int k = 0; k < BN / 2; ++k) asm volatile("" : "+f"(acc[b][k])::"memory");
  // D fragment: acc[b][4 j + 0..3] = rows g / g + 8 of unit u0 + 4 b, routes 8 j + 2 (lane & 3) + 0..1. Lanes g and
  // g ^ 1 swap one value so that each stores two adjacent rows (4 bytes): even g route 2 t, odd g route 2 t + 1.
  const float gsc = __ldg(p.gs + e);
  const int g = lane >> 2, odd = g & 1;
  auto pair = [&](float a0, float a1) {
    const float r = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
    const __nv_bfloat162 v = odd ? __floats2bfloat162_rn(r, a1) : __floats2bfloat162_rn(a0, r);
    return *reinterpret_cast<const uint32_t*>(&v);
  };
#pragma unroll
  for (int b = 0; b < UPW; ++b) {
    const int R0 = (TU * rt + u0 + 4 * b) * (PB ? 16 : 8) + g - odd;  // first output column of the lane's row pair
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int col = 8 * j + 2 * (lane & 3) + odd;
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = scaled_acc(acc[b][4 * j + k], gsc);
      if (!PB) {  // SwiGLU by sorted position, columns in phase B's logical K order
        const uint32_t w = pair(silu_mul_fast(v[0], v[2]), silu_mul_fast(v[1], v[3]));
        if (col < n)
          *reinterpret_cast<uint32_t*>(p.out + (size_t)(p0 + col) * ID + perm_col(R0)) = w;
      } else {
        const uint32_t w0 = pair(v[0], v[1]), w1 = pair(v[2], v[3]);
        if (col < n) {
          uint32_t* yr = reinterpret_cast<uint32_t*>(p.out + (size_t)ld_cg(p.srt + p0 + col) * HD + R0);
          yr[0] = w0;
          yr[4] = w1;  // rows + 8
        }
      }
    }
  }
}

template <bool PB>
__global__ void __launch_bounds__(w3::NTH, 1) wg3_kernel(const __grid_constant__ WgParams p) {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
  __trap();  // wgmma and setmaxnreg need sm_90a
#else
  using namespace w3;
  const uint32_t raw = smem_u32(moe_smem_raw);
  unsigned char* sm = moe_smem_raw + (((raw + 1023) & ~1023u) - raw);
  uint32_t* lut = reinterpret_cast<uint32_t*>(sm + OFF_LUT);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + OFF_BAR);  // x full / empty, weights full / empty
  uint64_t *xfull = bars, *xempty = bars + NXS, *wfull = bars + 2 * NXS, *wempty = wfull + NWS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < 256) lut[tid] = lut_entry(tid);
  if (tid == 0) {
    for (int k = 0; k < NXS; ++k) mbar_init(xfull + k, 1), mbar_init(xempty + k, 8);
    for (int k = 0; k < NWS; ++k) mbar_init(wfull + k, 1), mbar_init(wempty + k, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // phase A: the gathered rows; phase B: phase A's rows
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // lane e: expert e's routes, first sorted position, route tiles; incl: inclusive prefix of its tiles
  constexpr int R = (PB ? RB_B : RB_A) / TU, RBX = PB ? RB_B : RB_A;
  const int ce = lane < p.nloc ? ld_cg(p.meta + lane) : 0, oe = ld_cg(p.meta + 32 + lane);
  const int nte = (ce + BNMAX - 1) / BNMAX;
  int incl = nte * R;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += v;
  }
  const int ntiles = __shfl_sync(0xffffffffu, incl, 31), G = gridDim.x;
  auto tile = [&](int i, int& e, int& rt, int& p0, int& n) {  // whole warps
    e = __ffs(__ballot_sync(0xffffffffu, incl > i)) - 1;
    const int nt = __shfl_sync(0xffffffffu, nte, e), loc = i - (__shfl_sync(0xffffffffu, incl, e) - nt * R);
#if W3_ORDER
    // weight row tiles fastest: CTAs running together share a few route tiles' rows and stream the expert's weights
    // (at most 19 MB packed) through L2, also for experts with thousands of rows
    const int t = loc / R;
    rt = loc - t * R;
#else
    rt = loc / nt;  // route tiles fastest
    const int t = loc - rt * nt;
#endif
    p0 = __shfl_sync(0xffffffffu, oe, e) + t * BNMAX;
    n = min(BNMAX, __shfl_sync(0xffffffffu, ce, e) - t * BNMAX);
  };
  __syncthreads();
  if (warp < 4) {  // ---- producer: warp 0 issues the weight stages and the x boxes; warps 1-3 idle
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PREG));
    if (warp == 0) {
      auto wstage = [&](int v) {  // weight stage v of this CTA's sequence (16 per tile)
        const int i = blockIdx.x + (v >> 4) * G;
        if (i >= ntiles) return;
        int e, rt, p0, n;
        tile(i, e, rt, p0, n);
        const int sl = v % NWS;
        mbar_wait(wempty + sl, ((v / NWS) & 1) ^ 1);
        w3_issue(p.w + (size_t)e * RBX * UNIT_BYTES, sm + OFF_W + sl * WST, wfull + sl, rt, v & 15, lane);
      };
      for (int v = 0; v < NWS - 2; ++v) wstage(v);
      int q = 0;
      for (int i = blockIdx.x; i < ntiles; i += G) {
        int e, rt, p0, n;
        tile(i, e, rt, p0, n);
        // box (and consumer tile) of 32 << nb rows (UPW 2) / 64 (nb + 1) rows (UPW 1)
        const int nb = UPW == 2 ? (n > 64 ? 2 : n > 32 ? 1 : 0) : (n > 192 ? 3 : n > 128 ? 2 : n > 64 ? 1 : 0);
        const uint32_t bytes = (UPW == 2 ? 32u << nb : 64u * (nb + 1)) * 128u;
        for (int c = 0; c < HD / 64; ++c, ++q) {
          const int sl = q % NXS;
          mbar_wait(xempty + sl, ((q / NXS) & 1) ^ 1);
          if (lane == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(xfull + sl)), "r"(bytes)
                         : "memory");
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
                "[%4];\n" ::"r"(smem_u32(sm + sl * XST)),
                "l"(reinterpret_cast<uint64_t>(&p.tb[nb])), "r"(c * 64), "r"(p0), "r"(smem_u32(xfull + sl))
                : "memory");
          }
          __syncwarp();
          // after x chunk 4 m, stage m + NWS - 2 has a free slot (released by the consumers after chunk 4 m - 5)
          if ((q & 3) == 0) wstage((q >> 2) + NWS - 2);
        }
      }
    }
  } else {  // ---- consumers: warpgroup cg, warp cw of it: units 8 cg + cw and 8 cg + cw + 4 of the tile
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(CREG));
    const int u0 = 4 * UPW * ((warp >> 2) - 1) + (warp & 3);
    int q = 0;
    for (int i = blockIdx.x; i < ntiles; i += G) {
      int e, rt, p0, n;
      tile(i, e, rt, p0, n);
      if constexpr (UPW == 2) {
        if (n > 64)
          w3_consume<128, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
        else if (n > 32)
          w3_consume<64, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
        else
          w3_consume<32, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
      } else {
        if (n > 192)
          w3_consume<256, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
        else if (n > 128)
          w3_consume<192, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
        else if (n > 64)
          w3_consume<128, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
        else
          w3_consume<64, PB>(p, sm, lut, bars, q, u0, lane, e, rt, p0, n);
      }
    }
  }
#endif
}

}  // namespace muse_moe

struct MuseSparkMoeW4A16 {
  // inter[routes, ID] = SwiGLU(x @ W13^T) of every local route, local_ids[M * 8] (phase A).
  // fat: a fat launch (phase A and phase B of one batch must agree).
  static void phase_a(tvm::ffi::TensorView units, tvm::ffi::TensorView gs, tvm::ffi::TensorView x,
                      tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView inter, tvm::ffi::TensorView local_ids,
                      int64_t lo, int64_t nloc, int64_t grid, int64_t fat) {
    using namespace host;
    RuntimeCheck(local_ids.numel() == topk_ids.numel(), "local_ids must have one entry per route");
    launch<false>(units, gs, x, topk_ids, inter, inter, lo, nloc, grid, false,
                  static_cast<int*>(local_ids.data_ptr()), fat != 0);
  }
  // y[M * 8, HD] = inter @ W2^T for every local route (phase B); other routes' rows are not written.
  static void phase_b(tvm::ffi::TensorView units, tvm::ffi::TensorView gs, tvm::ffi::TensorView topk_ids,
                      tvm::ffi::TensorView inter, tvm::ffi::TensorView y, int64_t lo, int64_t nloc, int64_t grid,
                      int64_t pdl, int64_t fat) {
    launch<true>(units, gs, topk_ids, topk_ids, inter, y, lo, nloc, grid, pdl != 0, nullptr, fat != 0);
  }
  // checkpoint [E, R, K / 2] uint8 codes + [E, R, K / 16] e4m3 scales -> [E, R / 16, 36 KB] units
  static void pack(tvm::ffi::TensorView codes, tvm::ffi::TensorView sf, tvm::ffi::TensorView out, int64_t gated) {
    using namespace host;
    const int e = static_cast<int>(codes.size(0)), rows = static_cast<int>(codes.size(1));
    const int k = static_cast<int>(codes.size(2)) * 2;
    RuntimeCheck(k == 4096 && rows % 16 == 0 && sf.size(1) == rows && sf.size(2) == k / 16, "unexpected shape");
    RuntimeCheck(out.numel() == static_cast<int64_t>(e) * rows / 16 * muse_moe::UNIT_BYTES, "bad output size");
    const dim3 grid(rows / 16, e);
    const DLDevice dev = codes.device();
    if (gated) {
      LaunchKernel(grid, 256, dev)(muse_moe::pack_units_kernel<true>, static_cast<const uint8_t*>(codes.data_ptr()),
                                   static_cast<const uint8_t*>(sf.data_ptr()), static_cast<uint8_t*>(out.data_ptr()),
                                   rows, k);
    } else {
      LaunchKernel(grid, 256, dev)(muse_moe::pack_units_kernel<false>, static_cast<const uint8_t*>(codes.data_ptr()),
                                   static_cast<const uint8_t*>(sf.data_ptr()), static_cast<uint8_t*>(out.data_ptr()),
                                   rows, k);
    }
  }
  // out[g] = W[expert_ids[g]] as BF16 [K, R] (no global scale), g < expert_ids.size(0) <= out.size(0)
  static void dequant(tvm::ffi::TensorView units, tvm::ffi::TensorView expert_ids, tvm::ffi::TensorView out,
                      int64_t gated) {
    using namespace host;
    const int g = static_cast<int>(expert_ids.size(0)), k = static_cast<int>(out.size(1));
    const int rows = static_cast<int>(out.size(2));
    RuntimeCheck(k == 4096 && rows % 128 == 0 && out.size(0) >= g, "unexpected dequant shape");
    if (g == 0) return;
    const dim3 grid(static_cast<unsigned>(rows / 128), static_cast<unsigned>(k / 256), static_cast<unsigned>(g));
    auto run = [&](auto kernel) {
      LaunchKernel(grid, 256, units.device(), muse_moe::DEQUANT_SMEM)(
          kernel, static_cast<const uint8_t*>(units.data_ptr()), static_cast<const int*>(expert_ids.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()), rows, k);
    };
    if (gated) {
      set_smem<muse_moe::dequant_units_kernel<true>>(muse_moe::DEQUANT_SMEM);
      run(muse_moe::dequant_units_kernel<true>);
    } else {
      set_smem<muse_moe::dequant_units_kernel<false>>(muse_moe::DEQUANT_SMEM);
      run(muse_moe::dequant_units_kernel<false>);
    }
  }

  // Prefill build: the local routes sorted by expert, stable (meta: counts [32], first positions [32], total;
  // meta[96..]: per-block counts, 32 per block of 2048 ids), the local ids. Two launches, the second a programmatic
  // dependent of the first.
  static void wg_route(tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView meta, tvm::ffi::TensorView srt,
                       tvm::ffi::TensorView local_ids, int64_t lo, int64_t nloc) {
    const int n = static_cast<int>(topk_ids.numel()), nb = std::max(1, (n + muse_moe::RB_IDS - 1) / muse_moe::RB_IDS);
    host::RuntimeCheck(nloc >= 1 && nloc <= 32 && meta.numel() >= 96 + 32 * nb && srt.numel() >= n &&
                           local_ids.numel() == n,
                       "wg_route: bad arguments");
    int* m = static_cast<int*>(meta.data_ptr());
    host::LaunchKernel(dim3(nb), 1024, topk_ids.device())(muse_moe::wg_count_kernel,
                                                          static_cast<const int*>(topk_ids.data_ptr()), n, (int)lo,
                                                          (int)nloc, static_cast<int*>(local_ids.data_ptr()), m + 96);
    host::LaunchKernel(dim3(nb), 1024, topk_ids.device()).enable_pdl(true)(
        muse_moe::wg_place_kernel, n, static_cast<const int*>(local_ids.data_ptr()), m + 96, m,
        static_cast<int*>(srt.data_ptr()));
  }
  // The prefill phases (wg3_kernel), one launch for the whole batch, programmatic dependents of the previous kernel.
  // pb 0: out = inter [routes, ID] = SwiGLU(x @ W13^T), x = wg_gather's rows; pb 1: out = y [M * 8, HD] = x @ W2^T by
  // route, x = phase A's inter. The B rows x are in each 64-K chunk's logical K order.
  static void wg_phase(tvm::ffi::TensorView units, tvm::ffi::TensorView gs, tvm::ffi::TensorView x,
                        tvm::ffi::TensorView meta, tvm::ffi::TensorView srt, tvm::ffi::TensorView out, int64_t nloc,
                        int64_t grid, int64_t pb) {
    host::RuntimeCheck(nloc >= 1 && nloc <= 32 && x.size(1) == muse_moe::HD && out.size(1) == muse_moe::HD &&
                           grid >= 1 && units.size(0) >= nloc && meta.numel() >= 65,
                       "wg_phase: bad arguments");
    host::RuntimeCheck(x.size(0) >= 1 && x.stride(0) == muse_moe::HD && x.stride(1) == 1 &&
                           reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                       "wg_phase: the B rows must be a contiguous [routes, 4096] bf16 tensor");
    muse_moe::WgParams p{};
    for (int k = 0; k < 4; ++k)
      encode_rows_map(&p.tb[k], x.data_ptr(), x.size(0), muse_moe::w3::UPW == 2 ? std::min(32 << k, 128) : 64 * (k + 1));
    p.w = static_cast<const unsigned char*>(units.data_ptr());
    p.gs = static_cast<const float*>(gs.data_ptr());
    p.meta = static_cast<const int*>(meta.data_ptr());
    p.srt = static_cast<const int*>(srt.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.nloc = (int)nloc;
    auto run = [&](auto kernel) {
      static int regs = 0;  // the launch allocation must cover the setmaxnreg split (else the consumers never start)
      if (!regs) {
        cudaFuncAttributes fa;
        host::RuntimeDeviceCheck(cudaFuncGetAttributes(&fa, kernel));
        regs = fa.numRegs;
      }
      host::RuntimeCheck(regs * muse_moe::w3::NTH >= 128 * muse_moe::w3::PREG + 256 * muse_moe::w3::CREG,
                         "wg_phase: register split exceeds the kernel's allocation");
      host::LaunchKernel(dim3((unsigned)grid), muse_moe::w3::NTH, units.device(), muse_moe::w3::SMEM)
          .enable_pdl(true)(kernel, p);
    };
    if (pb) {
      set_smem<muse_moe::wg3_kernel<true>>(muse_moe::w3::SMEM);
      run(muse_moe::wg3_kernel<true>);
    } else {
      set_smem<muse_moe::wg3_kernel<false>>(muse_moe::w3::SMEM);
      run(muse_moe::wg3_kernel<false>);
    }
  }

  // xs[position] = x[token of the route at position] in logical K order for the positions [pos0, pos1); a programmatic
  // dependent of the routing.
  static void wg_gather(tvm::ffi::TensorView x, tvm::ffi::TensorView srt, tvm::ffi::TensorView xs, int64_t pos0,
                        int64_t pos1) {
    host::RuntimeCheck(x.size(1) == muse_moe::HD && xs.size(1) == muse_moe::HD && 0 <= pos0 && pos0 <= pos1 &&
                           xs.size(0) >= pos1 && srt.numel() >= pos1,
                       "wg_gather: bad arguments");
    const unsigned blocks = (unsigned)std::max<int64_t>(1, std::min<int64_t>((pos1 - pos0 + 3) / 4, 132 * 16));
    host::LaunchKernel(dim3(blocks), 256, x.device()).enable_pdl(true)(
        muse_moe::wg_gather_perm_kernel, static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const int*>(srt.data_ptr()), static_cast<__nv_bfloat16*>(xs.data_ptr()), (int)pos0, (int)pos1);
  }

 private:
  static PFN_cuTensorMapEncodeTiled_v12000 encode_tiled_fn() {
    static const auto fn = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      host::RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
      host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
      return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }();
    return fn;
  }
  // [rows][4096] bf16, boxes of 64 K x box_rows rows, 128-byte swizzle (the wgmma K-major layout), zero fill past rows
  static void encode_rows_map(CUtensorMap* map, void* base, int64_t rows, int box_rows) {
    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(muse_moe::HD), static_cast<cuuint64_t>(rows)};
    const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(muse_moe::HD) * 2};
    const cuuint32_t box[2] = {64, static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t estride[2] = {1, 1};
    const CUresult res = encode_tiled_fn()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, gdim, gstride, box, estride,
                                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }
  // Opt in to more than 48 KB of dynamic shared memory, once per kernel and device (not a stream operation).
  template <auto kernel>
  static void set_smem(size_t bytes) {
    static int done_mask = 0;  // one bit per device id < 32, per kernel
    int dev = 0;
    host::RuntimeDeviceCheck(cudaGetDevice(&dev));
    if (dev < 32 && (done_mask >> dev) & 1) return;
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    if (dev < 32) done_mask |= 1 << dev;
  }
  template <bool PB>
  static void launch(tvm::ffi::TensorView units, tvm::ffi::TensorView gs, tvm::ffi::TensorView x,
                     tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView inter, tvm::ffi::TensorView y, int64_t lo,
                     int64_t nloc, int64_t grid, bool pdl, int* local_ids, bool fat) {
    using namespace host;
    const int m = static_cast<int>(topk_ids.size(0));
    RuntimeCheck(m >= 1 && m <= muse_moe::MMAX && topk_ids.size(1) == muse_moe::TOPK, "1..1024 tokens of top-8");
    RuntimeCheck(nloc >= 1 && nloc <= 32, "at most 32 local experts");
    RuntimeCheck(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(local_ids) % 16 == 0,
                 "topk_ids / local_ids must be 16-byte aligned");
    RuntimeCheck(inter.size(0) >= static_cast<int64_t>(m) * muse_moe::TOPK && inter.size(1) == muse_moe::ID,
                 "inter scratch too small");
    if (!PB) RuntimeCheck(x.size(0) == m && x.size(1) == muse_moe::HD, "x must be [M, 4096]");
    if (PB) RuntimeCheck(y.size(0) == static_cast<int64_t>(m) * muse_moe::TOPK && y.size(1) == muse_moe::HD,
                         "y must be [M * 8, 4096]");
    muse_moe::Params p;
    p.w = static_cast<const unsigned char*>(units.data_ptr());
    p.gs = static_cast<const float*>(gs.data_ptr());
    p.x = PB ? nullptr : static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.inter = static_cast<__nv_bfloat16*>(inter.data_ptr());
    p.y = PB ? static_cast<__nv_bfloat16*>(y.data_ptr()) : nullptr;
    p.local_ids = local_ids;
    p.M = m;
    p.lo = static_cast<int>(lo);
    p.nloc = static_cast<int>(nloc);
    p.zero = 0;
    const size_t smem = muse_moe::phase_smem_bytes();
    if (fat) {
      set_smem<muse_moe::moe_phase_kernel<PB, true>>(smem);
      LaunchKernel(dim3(static_cast<unsigned>(grid)), muse_moe::NTL, units.device(), smem)
          .enable_pdl(pdl)(muse_moe::moe_phase_kernel<PB, true>, p);
    } else {
      set_smem<muse_moe::moe_phase_kernel<PB, false>>(smem);
      LaunchKernel(dim3(static_cast<unsigned>(grid)), muse_moe::NTL, units.device(), smem)
          .enable_pdl(pdl)(muse_moe::moe_phase_kernel<PB, false>, p);
    }
  }
};

}  // namespace sglang
