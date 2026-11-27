# okc: problem=muse_moe_w4a16
"""v31. Routed NVFP4 experts on H200 in two hand-written paths, both reading weights repacked losslessly
in prepare() and both fusing routing, SwiGLU, the post-expert RMSNorm and the weighted sum.

bs <= 16 runs a CUDA swap-AB weight-streaming kernel (two launches of one persistent grid, one CTA of
16 warps per SM). Each CTA builds the routing from topk_ids and takes a byte-equal share of work units
of (job of at most JT tokens, 16 weight rows, full K); the weights are the 16-row A operand of
mma.sync m16n8k16 loaded straight into registers, the job's token rows (x in phase A, inter in phase B) are staged
in shared memory by one cp.async.bulk per 8 KB row onto an mbarrier, warp groups split K and reduce in shared memory, and a
third PDL-chained kernel applies the norm and the routing weights, so no CTA waits on another CTA of its grid and
no launch needs co-residency. Each warp issues its next chunk's weight loads behind the first decoded word of the
current chunk. At bs 8 the three kernels run on 128 CTAs, so no phase share carries a remainder. The routing
build's per-expert job loop is kept rolled and phase A computes its share bounds in 32-bit arithmetic, so phase A's
prologue carries no dead code; with less code ahead of it, phase B stays in its fast state when its replay follows
another module's.

bs > 16 runs one Triton pass that builds the routing and an expert-grouped, K-permuted copy of the routed token
rows, one CUDA grid for both grouped GEMMs (wgmma with A from registers) and one combine kernel, which above 132 tokens
loads each token's local route rows four at a time so that the call runs in one wave. A CTA is 128
weight rows by one tile of up to 64 routes of one expert (above bs 256, up to 128 for an expert above 64), sized from the real per-expert counts; the grid holds every
GEMM1 CTA and then every GEMM2 CTA, and a GEMM2 CTA waits only for its own tile's GEMM1 CTAs, through a per-tile
counter, so the GEMM2 work of early tiles fills the SM slots that GEMM1's last wave leaves idle. From bs 17 to 256 the grid
is a lean form of three CTAs per SM (80 registers: weights one K step ahead, one A-fragment set, tiles of at most 48
routes, so an expert of 33 to 48 routes is ingested once), which covers prologue, epilogue and idle slots better than two.
In each phase the lean grid hands out the tiles of more than 8 routes first and the rest after them, so its last wave
holds the shortest items. The routing pass also writes each lean ticket's item (expert, tile, row block and
route count) into a table, so a lean CTA claims its ticket and loads one int4 instead of scanning the counts.
A lean CTA takes its ticket by a wrapping atomicInc and sets up its barriers before its dependency wait, and above
32 tokens the routing pass also prefetches into L2 the first K step of every first-wave lean item. Up to 32 tokens
the routing pass runs at four warps and requests the token's row at entry.
The lean form is our own, from our Codex builder's decode 32 study. From bs 17 to 32 a
lean_kernel<32> instance serves the calls, built in a second extension from the same kernel text, so it drops the
ltile<48> body no call that small runs while the first extension compiles as before. Up to bs 32 the
routing pass runs one program a route and releases the grid at its entry; the grid's dependency wait still waits for it.
Each warp streams its 16-row unit from HBM straight into registers and decodes it into the A fragments, and the
tile's rows are the B operand in a 128B-swizzled ring: on the 2-CTA grid one TMA box a K step (the tile's rows
rounded up to 8 by 256 columns) onto a per-slot mbarrier, on the lean grid the same for N 32 and 48 tiles, whose block scales arrive by a second tensor box on the same slot
mbarrier, and
per-thread cp.async for N 8 and 16. GEMM1 applies SwiGLU
(its division by __fdividef) and writes inter in the K order GEMM2's weights are packed in. The per-tile readiness counters follow FlashDMoE (arXiv 2506.04667) as an idea.
On both fat grids the narrow tiles stream their weights through shared memory instead: prepare() permutes the
packed grouped weights into step-major blocks of 18,432 bytes, and thread 0 loads one block a K step with a single
cp.async.bulk onto a per-slot mbarrier, which the warps read by LDS into the same dequant and wgmma step. The 2-CTA
grid rings its N 8 and 16 tiles at depth 4 and its N 32 tiles at depth 3, the lean grid rings N 8 at depth 3 and N 16
at depth 2, and the wider tiles keep the register stream. On the lean ring tiles the K loop is unrolled by four
(the activation ring's slot count), the weight slot and parity are carried as counters with the slot's code and
scale words read at a uniform shared base, and each thread builds its activation copy's source, slot address and
row guard once per item, an absent row zero-filled through cp.async's source size. The y rows are stored without an L2 hint. The lean grid's ring copies load evict_first so that the once-read weight
stream does not displace the activation and inter rows. The 2-CTA grid's ring copies
carry no hint, because a hinted copy there pushes that kernel past its 128-register cap into spills.

bs 1 runs a dynamic-claim pair instead: two PDL-chained persistent kernels (W13 + SwiGLU, then W2 + norm +
weighted sum) of two 8-warp CTAs per SM. A token's eight ids are distinct, so each job is one route: lanes 0 to 7
of every warp read the ids, three shuffles OR the expert bits, and the job list sits in one 64-bit register, with
no shared job table and no CTA barrier for the routing; the W13 kernel issues its token row at entry. A W2 CTA claims whole 16-row units from an atomic counter, and a W13 CTA
takes units blockIdx.x + k G in a static order, with each unit's partial sums reduced by one warp in rotation that
named barriers hand off, so the other seven warps move on without a CTA barrier. Each warp loads its 4.6 KB K slice of a unit straight into registers, with a second register slot that loads the next
unit while the current one is decoded, and reads the token row as broadcast B fragments from its own 1 KB shared
slice, filled from L2 once per expert (and once per call in the W13 kernel, whose only token is token 0). The block
scale is applied after the mma: every B column holds token 0 at bs 1, so lane (g, t) feeds only column g with its
block's x and reads a shared zero row otherwise, the four mmas of a k step run on the unscaled codes, and two FFMA a
step apply the row scales, with the token row staged times 2^64 and the global scale taking 2^-64. A third PDL-chained kernel of one CTA
finds the token's route rows and their routing weights from topk_ids before its dependency wait, then, specialized on
the token's local route count, reduces their norms and sums them, so no
CTA waits on another CTA of its grid. The design is
our own; it was informed by our bf16 ldg_gemv measurements (small dynamically balanced work streams faster than
static shares), by FlashDMoE's persistent MoE (arXiv 2506.04667), by Cursor's warp-decode write-up and by the
flag-in-data idea of NCCL's LL protocol, as ideas only. A Stream-K-style shallower claim depth (one claimed unit
ahead, Osama et al. 2023, as an idea) was measured and lost 4.8 us, because the claim tails are one unit of
quantization rather than commitment depth.

The skinny and claim paths' block scales are stored losslessly as 5-bit codes: prepare() takes, for every group of
512 scales a warp reads together (one skinny chunk), the smallest E4M3 byte as the group's base and
stores each scale as byte - base, which the challenge's log-normal scales keep under 32. The base travels as a K word, the BF16x2 pattern of (base << 4) + 0x7780, and a scale pair is
decoded as 16 code + K, the BF16 pattern of the scale times 2^119, exact for positive normal scales. A lane's eight codes of a 256-K step sit as three 10-bit pairs in one word (rows g and g + 8
at bits 0..4 and 16..20, block b at shift 5 b) and the fourth pair as two bytes, so a step moves 2,240 B instead
of 2,304. The grouped weights keep one E4M3 byte a scale, decoded arithmetically as the byte shifted left by 4 plus
0x7780; on the lean grid the shift is a multiply by a launch parameter of 16, so ptxas issues it on the FMA pipe
as an IMAD. From bs 17 to 32 the lean grid's ring tiles (N 8 and 16) stream a second copy of the grouped weights
in the same 5-bit form, 2,240 B a step with each step's K word in a 512 B shared table, built in prepare() beside
the byte-scale copy. Weights whose block scales do not all fit this form (a chunk spanning more than 32 bytes, or a
scale that is zero, negative, subnormal or NaN) take the table build instead: prepare() packs only the one-byte-scale
grouped weights, compiles with SCALE_TABLE so every scale byte decodes through a 256-entry table of BF16(e4m3(b) *
2^119), exact for every byte, and kernel_fn runs every batch size on the grouped path.

PDL = True launches the first kernel of each path (skinny phase A, claim phase A, the grouped routing pass) as a
programmatic dependent of the kernel before it in the stream; each waits on its predecessor before reading
topk_ids or the activations, so only launch and setup overlap. The kernels after the first are always chained
this way, each starting its weight stream before its wait.

In the skinny path an expert with more than JT routes is several jobs that each stream all of its units. A CTA
whose share lies inside a later such job walks its units rotated (ALIGN 1) so that each is read in the same round
and warp group as the first job's reader, and the repeat read meets the first in L2. The rotation is compiled only
into the phase kernel instances that serve more than 16 tokens, so at 16 tokens and fewer the hot loop keeps the
plain walk's shorter index arithmetic. Since v23 the skinny path serves at most 16 tokens, so the rotated
instances run only when SKINNY_MAX_M is raised. Our own
design; the idea of co-scheduling readers of the same data for L2 locality follows threadblock rasterization
(CUTLASS's threadblock swizzle) as an idea only.

Both paths decode E2M1 codes into BF16 with a rotate and a mask placed by the repack, multiply by a
BF16 copy of the E4M3 block scale scaled by a power of two, and apply the global scale to the FP32
accumulator, which is exact."""

from typing import TypedDict

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait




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
TOP_K = 8
POST_NORM_EPS = 1e-8
LOCAL_COUNT = 32
SKINNY_MAX_M = 16
# Skinny path: tokens per job, register ring depth in chunks, 64-wide K blocks per chunk (4 or 8), and the
# warps that split K in phase A and phase B, keyed by the largest bs they serve.
JT = 8
NBUF = 2
CHB = 8
KS = {1: (2, 8), 8: (2, 8), 16: (4, 8), 32: (2, 8)}
# The dynamic-claim pair serves bs 1 only (its combine kernel reduces one token).
CLAIM_MAX_M = 1
# Launch the first kernel of each path as a programmatic dependent of the previous kernel in the stream.
PDL = False
# Skinny path: CTAs whose share lies inside a later job of an expert read each unit right behind the first job;
# 1 above 16 tokens, 2 at every size.
ALIGN = 1
# bs SKINNY_MAX_M + 1 .. LEAN_MAX_M run the grouped GEMMs on the 3-CTA lean grid in tiles of LEAN_CAP routes (at bs 256 a call has at
# most 2048 / 48 + 32 = 75 tiles, inside the sync array's 128 counters); larger bs keep v13's 2-CTA grid.
LEAN_MAX_M = 256
LEAN_CAP = 48
PL2_D = 1  # K steps of each first-wave item prefetched into L2 by _prep
PL2_W = 3  # first-wave tickets prefetched, per SM
# one L2 prefetch of the first PL2_D K steps, from the thread whose tid.x is the ticket's slot $3 (the 1-D blocked
# layout puts slot i at thread i and its replicas at i + TB, i + 2 TB, ...)
_PL2_ASM = tl.constexpr("{ .reg .pred p; .reg .u32 t; mov.u32 t, %tid.x; "
                        "setp.eq.u32 p, t, $3; setp.ne.and.u32 p, $2, 0, p; "
                        "@p cp.async.bulk.prefetch.L2.global [$1], 18432; mov.u32 $0, 0; }")
# Route cap of a grouped-grid tile: 128 adds the N 128 body for experts above 64 routes.
GTC = 128

CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {
constexpr int KD = 4096;             // reduction width of both GEMMs (H = I)
constexpr int NW = 16;               // warps per CTA, one CTA per SM
constexpr int NT = NW * 32;          // >= 256 routing entries (32 tokens x 8)
constexpr int UNIT16 = 35968 / 16;   // one unit: 16 rows x 4096 K = NCH chunks of 64 CHB K, then 128 B of the chunks' K words, in uint4
constexpr int NCH = 64 / CHB;
constexpr int CHUNK16 = CHB * 35;    // one chunk: CHB blocks x 32 lanes x 16 B codes, then 32 lanes x 8 B of 5-bit scale codes, then 32 lanes x 4 B
static_assert(CHB == 8, "the 5-bit scale pack holds 8 blocks per chunk");
constexpr int XP = KD + 8;           // smem token row pitch in bf16: +16 B puts rows g and g+1 on other banks
constexpr int MAXJ = 64;
constexpr int NC = (JT + 7) / 8;     // 8-token MMA chunks per job

#ifdef SCALE_TABLE
// lut[b] holds BF16(e4m3(b) * 2^119) in both halves.
__device__ __forceinline__ uint32_t sdup(const uint32_t* lut, uint32_t sw, int byte) { return lut[(sw >> (8 * byte)) & 0xFFu]; }
__device__ __forceinline__ uint32_t spair(const uint32_t* lut, uint32_t w, int hi) {
  return (__ldg(lut + ((w >> (16 * hi)) & 0xFFu)) & 0xFFFFu) | (__ldg(lut + ((w >> (16 * hi + 8)) & 0xFFu)) << 16);
}
#else
__device__ __forceinline__ uint32_t sdup(const uint32_t*, uint32_t sw, int byte) {
  return __byte_perm(sw, 0u, byte ? 0x4141 : 0x4040) * 16u + 0x77807780u;
}
__device__ __forceinline__ uint32_t spair(const uint32_t*, uint32_t w, int hi) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * 16u + 0x77807780u;
}
#endif
#ifdef SCALE_TABLE
__device__ __forceinline__ uint32_t spair_k(const uint32_t* lut, uint32_t w, int hi, uint32_t) { return spair(lut, w, hi); }
#else
__device__ __forceinline__ uint32_t spair_k(const uint32_t*, uint32_t w, int hi, uint32_t k16) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * k16 + 0x77807780u;
}
#endif

struct Params {
  const uint4* w; const float* gs; const uint32_t* lut; const int* topk; const __nv_bfloat16* src;
  __nv_bfloat16* inter; float* ybuf; float* ss; const __nv_bfloat16* nw; const float* topw; __nv_bfloat16* out;
  int M, lo, align;
};


struct Shared {
  uint32_t lut[256];
  int wc[NW][32];
  int jexp[MAXJ], jstart[MAXJ], jcnt[MAXJ];
  float jsc[MAXJ];
  __nv_bfloat16 nwb[MAXJ * 256 / 128 * 16];  // phase B: post_norm_w rows of the CTA's share as given, unit w at 16 w
  float nws[MAXJ * 256 / 128 * 16];          // the same rows as 1 + w in FP32
  int njob;
  unsigned long long mbar;
  short rtok[NT];
  short pos[NT];
};

constexpr int RED_FLOATS = 2 * NW * NC * 128;  // [group][parity][warp in group][nc][lane][4]
constexpr size_t SH_BYTES = (sizeof(Shared) + 15) / 16 * 16;
constexpr size_t SMEM = SH_BYTES + RED_FLOATS * 4 + (size_t)2 * JT * XP * 2;

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t ldg_stream1(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}

// A scale pair from two 5-bit codes at bits 0..4 and 16..20 of v: 16 code + K, K the group's base pattern in both halves.
__device__ __forceinline__ uint32_t p5(uint32_t v, uint32_t K) { return (v & 0x001F001Fu) * 16u + K; }
__device__ __forceinline__ uint32_t kword(const uint8_t* hdr, int i) { return __ldg(reinterpret_cast<const uint32_t*>(hdr) + i); }

__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}


__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk_row_ef(void* s, const void* g, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g), "r"(bytes), "r"(bar), "l"(pol_first()) : "memory");
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g));
}

__device__ __forceinline__ void bulk_row(void* s, const void* g, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g), "r"(bytes), "r"(bar) : "memory");
}

__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t p) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&p)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Eight E2M1 codes -> the four bf16x2 A registers (value * 2^-126). r0 = row g, k j0..1; r1 = row g+8,
// k j0..1; r2 = row g, k j2..3; r3 = row g+8, k j2..3. prepare() places the bits and applies E to match:
// 2 SHF, 1 IMAD.SHL or SHF, 5 LOP3.
__device__ __forceinline__ void dqx(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t ax = __funnelshift_l(q, q, 3), bx = q ^ ax;
  r0 = q & M;
  r1 = ax & M;
  r2 = (bx * 32u) & M;
  r3 = __funnelshift_l(bx, bx, 11) & M;
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// x times 2^64, exact: the unscaled codes sit at 2^-126, so the products stay FP32-normal.
__device__ __forceinline__ uint4 xsc(uint4 v) {
  const __nv_bfloat162 m = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)0x5F80u), __ushort_as_bfloat16((unsigned short)0x5F80u));
  uint32_t* w = &v.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) { __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&w[i]), m); w[i] = *reinterpret_cast<uint32_t*>(&r); }
  return v;
}

// Every CTA builds the same routing: routes sorted by (local expert, entry index); jobs of <= JT routes.
template <int RP>
__device__ void route(const Params& p, Shared& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t lv = tid < 256 ? __ldg(p.lut + tid) : 0u;
  const float gsl = tid < 32 ? 128.f * __ldg(p.gs + tid) : 0.f;
  int e = -1;
  if (tid < p.M * 8) {
    const int v = __ldg(p.topk + tid) - p.lo;
    e = (v >= 0 && v < 32) ? v : -1;
  }
  if (RP == 0) __syncwarp();
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(peers & ((1u << lane) - 1));
  if (tid < 256) S.lut[tid] = lv;
  S.wc[warp][lane] = 0;
  __syncthreads();
  if (e >= 0 && rank == 0) S.wc[warp][e] = __popc(peers);
  __syncthreads();
  if (warp == 0) {
    if (RP == 0) __syncwarp();
    int c[NW], tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = S.wc[w][lane]; tot += c[w]; }
    int incl = tot;
    const int nj = (tot + JT - 1) / JT;
    int jincl = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, jincl, d);
      if (lane >= d) { incl += a; jincl += b; }
    }
    const int off = incl - tot, j0 = jincl - nj;
    int o = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o; o += c[w]; }
#pragma unroll 1
    for (int q = 0; q < nj; ++q) {
      const int a = q * tot / nj, b = (q + 1) * tot / nj;
      S.jexp[j0 + q] = lane; S.jstart[j0 + q] = off + a; S.jcnt[j0 + q] = b - a; S.jsc[j0 + q] = gsl;
    }
    if (lane == 31) S.njob = jincl;
  }
  __syncthreads();
  int ps = -1;
  if (e >= 0) { ps = S.wc[warp][e] + rank; S.rtok[ps] = (short)(tid >> 3); }
  S.pos[tid] = (short)ps;
  __syncthreads();
}

// Work: the CTA's byte-equal share [v0, v1) of all jobs' units (16 rows x full K each). Warp group gi of KS
// warps takes units v0 + gi, v0 + gi + NG, ...; warp wk of the group takes chunks [wk CPW, (wk + 1) CPW)
// of each, and the group reduces in shared memory behind its own named barrier. The share is shorter than
// one job's units, so it touches at most two jobs, whose token rows are staged in shared memory once.
// AL: the aligned walk is compiled only into the instances that run it, so the instances at 16 tokens and fewer keep
// the plain walk's index arithmetic in the hot loop.
template <int P, int KS, bool AL>
__global__ void __launch_bounds__(NT, 1) phase_kernel(Params p) {
  constexpr int UPJ = P == 0 ? 512 : 256;
  constexpr int NG = NW / KS, CPW = NCH / KS;
  extern __shared__ __align__(16) unsigned char smraw[];
  Shared& S = *reinterpret_cast<Shared*>(smraw);
  float* red = reinterpret_cast<float*>(smraw + SH_BYTES);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(red + RED_FLOATS);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int gi = warp / KS, wk = warp % KS;
  // Phase A waits before releasing phase B, so that B's routing and the combine, which read topk_ids before their own
  // waits, never run ahead of the kernel that wrote it.
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&S.mbar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (P == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (!(P == 0 && KS == 2)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  route<P>(p, S);
  if (P == 0 && blockIdx.x == 0 && tid < p.M * 8) p.ss[tid] = 0.f;
  const int U = S.njob * UPJ, G = gridDim.x;
  const int v0 = P == 0 ? (int)(blockIdx.x * (unsigned)U / (unsigned)G) : (int)((long long)blockIdx.x * U / G);
  const int v1 = P == 0 ? (int)((blockIdx.x + 1u) * (unsigned)U / (unsigned)G) : (int)((long long)(blockIdx.x + 1) * U / G);
  const int len = v1 - v0;
  const int nu = len > gi ? (len - gi + NG - 1) / NG : 0;
  const int nq = nu * CPW;
  if (P == 1) {
    const int w = tid >> 1;
    if (w < len) cp_async16(&S.nwb[w * 16 + (tid & 1) * 8], p.nw + ((v0 + w) % UPJ) * 16 + (tid & 1) * 8);
  }
  // A share inside a later job of an expert walks its units rotated so that each unit is read in the same
  // round and warp group as the expert's first job reads it, so the two reads meet in L2. align 0 keeps the
  // plain order.
  int rot = 0;
  if (AL && len > 0) {
    const int jb = v0 / UPJ;
    if ((v1 - 1) / UPJ == jb && jb > 0 && S.jexp[jb] == S.jexp[jb - 1]) {
      int ja = jb - 1;
      while (ja > 0 && S.jexp[ja - 1] == S.jexp[jb]) --ja;
      const int pp = v0 - jb * UPJ;
      const long long a = (long long)ja * UPJ + pp;
      const long long cb = (a * G + U - 1) / U;
      const int B = (int)(cb * U / G - (long long)ja * UPJ);
      rot = B < pp + len ? B - pp : 0;
    }
  }
  uint4 buf[NBUF][CHB + 1];
  auto load = [&](uint4 (&b)[CHB + 1], int q, uint32_t dep) {
    int w = gi + NG * (q / CPW) + rot;
    if (AL && w >= len) w -= len;
    const int v = v0 + w, c = wk * CPW + q % CPW;
    const uint4* base = p.w + (size_t)(S.jexp[v / UPJ] * UPJ + v % UPJ) * UNIT16 + c * CHUNK16;
    asm volatile("" : "+l"(base) : "r"(dep));
#pragma unroll
    for (int k = 0; k < CHB; ++k) b[k] = ldg_stream(base + k * 32 + lane);
    const uint2 w5 = ldg_stream2(reinterpret_cast<const uint2*>(base + CHB * 32) + lane);
    b[CHB].x = w5.x; b[CHB].y = w5.y;
    b[CHB].z = ldg_stream1(reinterpret_cast<const uint32_t*>(base + CHB * 32 + 16) + lane);
    b[CHB].w = kword(reinterpret_cast<const uint8_t*>(base + (NCH - c) * CHUNK16), c);
  };
  const int jA = v1 > v0 ? v0 / UPJ : 0, jB = v1 > v0 ? (v1 - 1) / UPJ : -1;
  // One thread per staged row issues its 8 KB as a single bulk copy; thread 0 arms the barrier with the total.
  auto stage = [&]() {
    const int T0 = jB >= jA ? S.jcnt[jA] : 0, T1 = jB > jA ? S.jcnt[jB] : 0;
    if (tid == 0)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"((T0 + T1) * KD * 2) : "memory");
    if (tid < T0 + T1) {
      const int jj = tid < T0 ? jA : jB, n = tid < T0 ? tid : tid - T0;
      const int js = S.jstart[jj];
      const int row = P == 0 ? (int)S.rtok[js + n] : js + n;
      bulk_row(xs + (jj - jA) * JT * XP + n * XP, p.src + (size_t)row * KD, KD * 2, bar);
    }
  };
  // Token rows are requested ahead of the weight stream so they are not queued behind it.
  if (P == 0) stage();
#pragma unroll
  for (int i = 0; i < NBUF - 1; ++i)
    if (i < nq) load(buf[i], i, 0u);
  if (P == 1) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    stage();
  }
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n" ::"r"(bar) : "memory");
  if (P == 1) {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    const int w = tid >> 1;
    if (w < len)
#pragma unroll
      for (int i = 0; i < 8; ++i) S.nws[w * 16 + (tid & 1) * 8 + i] = 1.f + __bfloat162float(S.nwb[w * 16 + (tid & 1) * 8 + i]);
  }
  __syncthreads();

  float acc[NC][4];
#pragma unroll
  for (int nc = 0; nc < NC; ++nc) acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.f;
  float* gred = red + gi * (2 * KS * NC * 128);
  for (int q0 = 0; q0 < nq; q0 += NBUF) {
    if (P == 0 && KS == 2 && q0 + NBUF >= nq) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < NBUF; ++i) {
      const int q = q0 + i;
      if (q < nq) {
        const int iu = q / CPW;
        int w = gi + NG * iu + rot;
        if (AL && w >= len) w -= len;
        const int v = v0 + w, c = wk * CPW + q % CPW;
        const int j = v / UPJ, u = v % UPJ, T = S.jcnt[j], ncj = (T + 7) >> 3;
        const __nv_bfloat16* xl = xs + (j - jA) * JT * XP + g * XP + c * (64 * CHB) + t * 16;
        const uint4 (&b)[CHB + 1] = buf[i];
        const uint32_t* scw = &b[CHB].x;
        const uint32_t ph0 = __byte_perm(scw[2], 0u, 0x4140u), ph1 = __byte_perm(scw[2], 0u, 0x4342u);
#pragma unroll
        for (int k = 0; k < CHB; ++k) {
          const uint32_t pr = p5((k & 3) == 3 ? (k < 4 ? ph0 : ph1) : scw[k >> 2] >> (5 * (k & 3)), scw[3]);
          uint4 xa[NC][2];
#pragma unroll
          for (int nc = 0; nc < NC; ++nc) {
            if (NC == 1 || nc < ncj) {
              const uint4* xp = reinterpret_cast<const uint4*>(xl + nc * 8 * XP + k * 64);
              xa[nc][0] = xp[0]; xa[nc][1] = xp[1];
            }
          }
          const uint32_t* qw = &b[k].x;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            uint32_t r0, r1, r2, r3;
            dqx(qw[s], r0, r1, r2, r3);
            if (k == 0 && s == 0 && q + NBUF - 1 < nq) load(buf[(i + NBUF - 1) % NBUF], q + NBUF - 1, r0);
            r0 = bmul_lo(r0, pr); r1 = bmul_hi(r1, pr); r2 = bmul_lo(r2, pr); r3 = bmul_hi(r3, pr);
#pragma unroll
            for (int nc = 0; nc < NC; ++nc) {
              if (NC == 1 || nc < ncj) {
                const uint32_t* xw = &xa[nc][s >> 1].x;
                mma(acc[nc], r0, r1, r2, r3, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
              }
            }
          }
        }
        if (q % CPW == CPW - 1) {
          float* rb = gred + (iu & 1) * (KS * NC * 128);
#pragma unroll
          for (int nc = 0; nc < NC; ++nc) {
            if (NC == 1 || nc < ncj) *reinterpret_cast<float4*>(&rb[((wk * NC + nc) * 32 + lane) * 4]) =
                make_float4(acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3]);
            acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.f;
          }
          if (KS > 1) asm volatile("bar.sync %0, %1;\n" ::"r"(1 + gi), "r"(KS * 32) : "memory");
          else __syncwarp();
          const int js = S.jstart[j];
          const float sc = S.jsc[j];
          const int gt = wk * 32 + lane;
          if (P == 0) {
            for (int o = gt; o < ncj * 64; o += KS * 32) {
              const int nc = o >> 6, n = (o >> 3) & 7, gg = o & 7, tok = nc * 8 + n;
              if (tok < T) {
                const int L = 4 * gg + (n >> 1), cc = n & 1;
                float ga = 0.f, up = 0.f;
#pragma unroll
                for (int w = 0; w < KS; ++w) {
                  ga += rb[((w * NC + nc) * 32 + L) * 4 + cc];
                  up += rb[((w * NC + nc) * 32 + L) * 4 + 2 + cc];
                }
                ga *= sc; up *= sc;
                p.inter[(size_t)(js + tok) * KD + u * 8 + gg] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
              }
            }
          } else {
            for (int o = gt; o < ncj * 128; o += KS * 32) {
              const int nc = o >> 7, n = (o >> 4) & 7, r = o & 15, tok = nc * 8 + n;
              const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) * 2 + (n & 1);
              float y = 0.f;
#pragma unroll
              for (int w = 0; w < KS; ++w) y += rb[((w * NC + nc) * 32 + L) * 4 + cc];
              y *= sc * S.nws[(v - v0) * 16 + r];
              float sq = 0.f;
              if (tok < T) { p.ybuf[(size_t)(js + tok) * KD + u * 16 + r] = y; sq = y * y; }
              sq += __shfl_xor_sync(0xffffffffu, sq, 8);
              sq += __shfl_xor_sync(0xffffffffu, sq, 4);
              sq += __shfl_xor_sync(0xffffffffu, sq, 2);
              sq += __shfl_xor_sync(0xffffffffu, sq, 1);
              if (r == 0 && tok < T) atomicAdd(&p.ss[js + tok], sq);
            }
          }
        }
      }
    }
  }
  if (P == 0 && KS == 2) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Loads that issue only when on and otherwise leave zeros, so a guarded route needs no branch between its load and
// the next route's: all of a thread's route loads leave before the first use.
__device__ __forceinline__ float ldz_cg(const float* a, bool on) {
  float r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n mov.f32 %0, 0f00000000;\n @q ld.global.cg.f32 %0, [%1];\n}\n"
               : "=f"(r) : "l"(a), "r"((int)on));
  return r;
}
__device__ __forceinline__ float ldz_w(const float* a, bool on) {
  float r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n mov.f32 %0, 0f00000000;\n @q ld.global.f32 %0, [%1];\n}\n"
               : "=f"(r) : "l"(a), "r"((int)on) : "memory");
  return r;
}
__device__ __forceinline__ float4 ldz4(const float4* a, bool on) {
  float4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n mov.f32 %0, 0f00000000;\n mov.f32 %1, 0f00000000;\n"
               " mov.f32 %2, 0f00000000;\n mov.f32 %3, 0f00000000;\n @q ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n}\n"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(a), "r"((int)on));
  return r;
}
__device__ __forceinline__ float4 ldz4_l2(const float4* a, bool on) {
  float4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n mov.f32 %0, 0f00000000;\n mov.f32 %1, 0f00000000;\n"
               " mov.f32 %2, 0f00000000;\n mov.f32 %3, 0f00000000;\n @q ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];\n}\n"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(a), "r"((int)on) : "memory");
  return r;
}

// out[t] = sum over local slots of w[t, s] * rsqrt(ss / 4096 + eps) * y[route(t, s)], one float4 of out a thread,
// four CTAs a token. Before waiting on phase B each CTA finds its token's route rows from the routing inputs: the row
// of local entry i to expert e is #{local j: e_j < e, or e_j == e and j < i}, the order route() builds.
__global__ void __launch_bounds__(256) combine_kernel(Params p) {
  __shared__ int es[8];
  const int tid = threadIdx.x, tk = blockIdx.x >> 2, h4 = (blockIdx.x & 3) * 256 + tid;
  int ej = -1;
  if (tid < p.M * 8) {
    const int v = __ldg(p.topk + tid) - p.lo;
    ej = (v >= 0 && v < 32) ? v : -1;
  }
  if (tid >= tk * 8 && tid < tk * 8 + 8) es[tid - tk * 8] = ej;
  __syncthreads();
  int ps[8];
  float wt[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int i = tk * 8 + s, ei = es[s];
    const int r = __syncthreads_count(ej >= 0 && (ej < ei || (ej == ei && tid < i)));
    ps[s] = ei < 0 ? -1 : r;
    wt[s] = ei < 0 ? 0.f : p.topw[i];
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      const float cf = wt[s] * rsqrtf(__ldcg(p.ss + ps[s]) * (1.f / KD) + 1e-8f);
      const float4 y = __ldcg(reinterpret_cast<const float4*>(p.ybuf) + (size_t)ps[s] * (KD / 4) + h4);
      a.x += cf * y.x; a.y += cf * y.y; a.z += cf * y.z; a.w += cf * y.w;
    }
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
  uint2 o; o.x = *reinterpret_cast<uint32_t*>(&lo); o.y = *reinterpret_cast<uint32_t*>(&hi);
  reinterpret_cast<uint2*>(p.out)[(size_t)tk * (KD / 4) + h4] = o;
}

template <typename K, typename... A>
void launch(K kern, int grid, int block, size_t smem, cudaStream_t st, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  TORCH_CHECK(e == cudaSuccess, "launch of a grid of ", grid, ": ", cudaGetErrorString(e));
}

template <int P, bool AL>
void launch_al(int ks, int grid, cudaStream_t st, bool pdl, const Params& p) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(phase_kernel<P, 1, AL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    cudaFuncSetAttribute(phase_kernel<P, 2, AL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    cudaFuncSetAttribute(phase_kernel<P, 4, AL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    cudaFuncSetAttribute(phase_kernel<P, 8, AL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    init = true;
  }
  if (ks == 1) launch(phase_kernel<P, 1, AL>, grid, NT, SMEM, st, pdl, p);
  else if (ks == 2) launch(phase_kernel<P, 2, AL>, grid, NT, SMEM, st, pdl, p);
  else if (ks == 4) launch(phase_kernel<P, 4, AL>, grid, NT, SMEM, st, pdl, p);
  else launch(phase_kernel<P, 8, AL>, grid, NT, SMEM, st, pdl, p);
}

// align 1 runs the aligned walk above 16 tokens, where experts with several jobs are common; align 2 runs it at
// every size.
template <int P>
void launch_phase(int ks, int grid, cudaStream_t st, bool pdl, const Params& p) {
  if (p.align == 2 || (p.align && p.M > 16)) launch_al<P, true>(ks, grid, st, pdl, p);
  else launch_al<P, false>(ks, grid, st, pdl, p);
}

// Dynamic-claim pair for bs <= 8. Each CTA of DW warps takes whole units (one touched expert, 16 rows,
// full K); warp w multiplies chunk w (K slice [512w, 512w + 512)) with all 9 uint4 per lane loaded at once.
// Units are claimed from a counter ahead of use, so fast SMs take more. Token rows (the n8 B operand,
// column n = token n of the expert) come straight from L2 into registers, once per expert.
constexpr int DW = 8;
#define FBCW_RING 1
constexpr int DT = DW * 32;
// the claim kernels that run the rotating epilogue warp in place of the per-unit CTA barrier
template <int P> __host__ __device__ constexpr bool claim_rw() { return P == 0 ? true : false; }
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

struct DParams {
  const uint4* w; const float* gs; const uint32_t* lut; const int* topk; const __nv_bfloat16* src;
  __nv_bfloat16* inter; float* ybuf; const __nv_bfloat16* nw; const float* topw; __nv_bfloat16* out;
  int* ctr;
  int M, lo;
};

struct DShared {
  float red[2][DW][32][4];
  uint32_t lut[256];
  int wc[2][32];
  int jexp[32], jstart[32], jcnt[32], ejob[32], jdone[32];
  short rtok[64], pos[64], ent[64], cps[8][8], cslot[8][8];
  int slot[2];
  int nroute[8];
  __align__(16) __nv_bfloat16 xrow[DW][512 + 8];
  __align__(128) __nv_bfloat16 zrow[512 + 192];
  int mark[8];
  int njob, nmark;
};

// Routing for M <= 8 (64 entries in warps 0 and 1): jobs = touched experts in order, routes sorted by
// (expert, entry), identical in every CTA.
template <bool LUT>
__device__ void droute(const DParams& p, DShared& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (LUT) S.lut[tid] = __ldg(p.lut + tid);
  int e = -1;
  if (tid < p.M * 8) {
    const int v = __ldg(p.topk + tid) - p.lo;
    e = (v >= 0 && v < 32) ? v : -1;
  }
  unsigned peers = 0;
  int rank = 0;
  if (warp < 2) {
    peers = __match_any_sync(0xffffffffu, e);
    rank = __popc(peers & ((1u << lane) - 1));
    S.wc[warp][lane] = 0;
  }
  if (tid < 8) S.nroute[tid] = 0;
  if (tid == 0) S.nmark = 0;
  __syncthreads();
  if (warp < 2 && e >= 0 && rank == 0) S.wc[warp][e] = __popc(peers);
  if (e >= 0) atomicAdd(&S.nroute[tid >> 3], 1);
  __syncthreads();
  if (warp == 0) {
    const int c0 = S.wc[0][lane], tot = c0 + S.wc[1][lane], nz = tot > 0;
    int incl = tot, jincl = nz;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, jincl, d);
      if (lane >= d) { incl += a; jincl += b; }
    }
    const int off = incl - tot, j = jincl - nz;
    S.wc[0][lane] = off; S.wc[1][lane] = off + c0;
    S.ejob[lane] = j; S.jdone[lane] = 0;
    if (nz) { S.jexp[j] = lane; S.jstart[j] = off; S.jcnt[j] = tot; }
    if (lane == 31) S.njob = jincl;
  }
  __syncthreads();
  if (warp < 2) {
    int ps = -1;
    if (e >= 0) { ps = S.wc[warp][e] + rank; S.rtok[ps] = (short)(tid >> 3); }
    S.pos[tid] = (short)ps;
    S.ent[tid] = (short)(e >= 0 ? S.ejob[e] : -1);
    // each token's local routes, compacted: route k of token t is slot cslot[t][k] at position cps[t][k]
    const unsigned grp = (__ballot_sync(0xffffffffu, e >= 0) >> (lane & 24)) & 0xFFu;
    if (e >= 0) {
      const int k = __popc(grp & ((1u << (lane & 7)) - 1));
      S.cps[tid >> 3][k] = (short)ps; S.cslot[tid >> 3][k] = (short)(tid & 7);
    }
  }
  __syncthreads();
}

#ifdef SCALE_TABLE
constexpr bool TABLE = true;
#else
constexpr bool TABLE = false;
#endif

__device__ __forceinline__ float4 ld_l2(const float4* a) {
  float4 r;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(a) : "memory");
  return r;
}


// bs 1 routing in registers: one token's eight ids are distinct, so a job is one route, jobs in expert order. Lanes 0 to
// 7 of every warp read the ids and OR their expert bits; no shared memory, no barrier.
struct RRoute { unsigned long long jx; int nj; };
__device__ __forceinline__ RRoute rroute(const DParams& p) {
  const int lane = threadIdx.x & 31;
  unsigned m = 0;
  if (lane < 8) {
    const int v = __ldg(p.topk + lane) - p.lo;
    if (v >= 0 && v < 32) m = 1u << v;
  }
  m |= __shfl_xor_sync(0xffffffffu, m, 1);
  m |= __shfl_xor_sync(0xffffffffu, m, 2);
  m |= __shfl_xor_sync(0xffffffffu, m, 4);
  m = __shfl_sync(0xffffffffu, m, 0);
  RRoute r; r.nj = __popc(m); r.jx = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    r.jx |= (unsigned long long)(__ffs(m) - 1 & 31) << (5 * j);
    m &= m - 1;
  }
  return r;
}

// P 0: W13 units (512 per expert), SwiGLU to inter. P 1: W2 units (256 per expert), y.
// fb-moe-claimwarp arm: the token row lives in a per-warp shared slice (broadcast B fragments, one k-block ahead)
// and FBCW_RING weight slots are held per warp (0: one slot as v23; 1: two slots, parity-unrolled; 2: two slots
// swapped by register moves).
template <int P>
__global__ void __launch_bounds__(DT, 2) claim_kernel(DParams p) {
  constexpr bool RW = claim_rw<P>();
  constexpr int UPJ = P == 0 ? 512 : 256;
  __shared__ __align__(16) DShared S;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  // dqs: the shared zero row that lanes off their column read; every warp reads it, so the CTA syncs once after it
  if (tid < (512 + 192) / 8) reinterpret_cast<uint4*>(S.zrow)[tid] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  if (P == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  uint4 x00, x01;
  __nv_bfloat16* xrow0 = S.xrow[warp];
  if (P == 0) {
    const uint4* xr = reinterpret_cast<const uint4*>(p.src + warp * 512 + lane * 16);
    x00 = __ldg(xr); x01 = __ldg(xr + 1);
  }
  const RRoute rr = rroute(p);
  const unsigned long long jx = rr.jx;
  if (!claim_rw<1>() && P == 0 && blockIdx.x == 0 && tid == 0) p.ctr[1] = 0;
  const int U = rr.nj * UPJ, G = gridDim.x;
  auto jexp = [&](int j) { return (int)((jx >> (5 * j)) & 31); };
  constexpr bool RING = FBCW_RING != 0;
  uint4 wa[9], wb[9];  // the weight slots (wb unused in arm x): one unit's 512-K chunk per warp each
  uint4 xb[2][2];                 // the token row's B fragments of one k-block, read one k-block ahead
  __nv_bfloat16* xrow = S.xrow[warp];
  // unit v's chunk into a slot, issued after the word dep (the first decoded word of the unit in compute) so that
  // ptxas keeps these loads behind that use and the scoreboard drain there covers only the unit in use
  auto loadw = [&](uint4 (&slot)[9], int v, uint32_t dep) {
    const uint4* base = p.w + (size_t)(jexp(v / UPJ) * UPJ + v % UPJ) * UNIT16 + warp * CHUNK16;
    asm volatile("" : "+l"(base) : "r"(dep));
#pragma unroll
    for (int k = 0; k < 8; ++k) slot[k] = ldg_stream(base + k * 32 + lane);
    const uint2 w5 = ldg_stream2(reinterpret_cast<const uint2*>(base + 8 * 32) + lane);
    slot[8].x = w5.x; slot[8].y = w5.y;
    slot[8].z = ldg_stream1(reinterpret_cast<const uint32_t*>(base + 8 * 32 + 16) + lane);
    slot[8].w = kword(reinterpret_cast<const uint8_t*>(base + (NCH - warp) * CHUNK16), warp);
  };
  // the job's token row (token 0 at bs 1): this warp's 512-K slice, lane l the 16 K at 16 l, to its own shared row
  auto loadx = [&](int j, uint4& x0, uint4& x1) {
    const uint4* xr = reinterpret_cast<const uint4*>(p.src + (size_t)(P == 0 ? 0 : j) * KD + warp * 512 + lane * 16);
    x0 = __ldg(xr); x1 = __ldg(xr + 1);
  };
  auto storex = [&](const uint4& x0, const uint4& x1) {
    __syncwarp();
    uint4* xs = reinterpret_cast<uint4*>(xrow + lane * 16);
    xs[0] = xsc(x0); xs[1] = xsc(x1);
    __syncwarp();
  };
  // lane (g, t) reads k-block k's fragments x[64 k + 16 t + 0..7] and [+8..15] of the warp's slice, the same for every
  // g (four addresses a warp, each a broadcast), so every accumulator column holds token 0's product
  // dqs: lane (g, t) feeds B column g, which carries quad lane g >> 1's block; the other lanes read zeros at the same
  // bank offset plus 16 B
  const __nv_bfloat16* xbase = xrow + 16 * t;
  if ((g >> 1) != t) {
    const uint32_t xa = (uint32_t)__cvta_generic_to_shared(xbase), za = (uint32_t)__cvta_generic_to_shared(S.zrow);
    xbase = S.zrow + (((xa + 16u - za) & 127u) >> 1);
  }
  auto ldx = [&](int k, uint4 (&xf)[2]) {
    const uint4* xs = reinterpret_cast<const uint4*>(xbase + 64 * k);
    xf[0] = xs[0]; xf[1] = xs[1];
  };
  // claims run two units ahead: v_0 = blockIdx.x, v_1 = + G, v_2 = + 2G, later ones 3G + the counter
  int v = blockIdx.x, vn = blockIdx.x + G, cl = blockIdx.x + 2 * G, jcur = -1;
  const uint32_t zm = (uint32_t)p.M >> 31, one = zm + 1u;  // dqs: zero at run time, unknown to the compiler
  if (P == 0) storex(x00, x01);
  if (v < U) loadw(wa, v, 0u);
  if (P == 1) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if (!claim_rw<0>() && blockIdx.x == 0 && tid == 0) p.ctr[0] = 0;
  }
  if (P == 1 && v < U) { jcur = v / UPJ; uint4 x0, x1; loadx(jcur, x0, x1); storex(x0, x1); }
  auto unit = [&](uint4 (&cur)[9], uint4 (&nxt)[9], int i) {
    const int j = v / UPJ, u = v % UPJ;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t tz[4] = {0u, 0u, 0u, 0u};
    ldx(0, xb[0]);
    const uint32_t* scw = &cur[8].x;
    const uint32_t ph0 = __byte_perm(scw[2], 0u, 0x4140u), ph1 = __byte_perm(scw[2], 0u, 0x4342u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < 7) ldx(k + 1, xb[(k + 1) & 1]);
      const uint32_t pr = p5((k & 3) == 3 ? (k < 4 ? ph0 : ph1) : scw[k >> 2] >> (5 * (k & 3)), scw[3]);
      const uint32_t* qw = &cur[k].x;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t r0, r1, r2, r3;
        uint32_t qd = qw[s];
        if (s == 0 && k >= 2) asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(qd) : "r"(tz[k & 3]), "r"(zm));
        dqx(qd, r0, r1, r2, r3);
        if (RING && k == 0 && s == 0 && vn < U) loadw(nxt, vn, r0);
        const uint32_t* xw = &xb[k & 1][s >> 1].x;
        mma(d, r0, r1, r2, r3, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
      }
      acc[0] = fmaf(d[0], __uint_as_float(pr << 16), acc[0]);
      acc[2] = fmaf(d[2], __uint_as_float(pr & 0xFFFF0000u), acc[2]);
      { uint32_t tq; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(tq) : "r"(__float_as_uint(acc[0])), "r"(one), "r"(__float_as_uint(acc[2]))); tz[(k + 2) & 3] = tq; }
    }
    acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
    acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 1);
    acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
    acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 2);
    uint4 xn0, xn1;
    bool xp = false;
    if (vn < U) {
      if (!RING) loadw(cur, vn, 0u);
      // the claim published now was issued one unit ago, so its latency hides behind a whole unit
      if (!RW && tid == 0) {
        S.slot[i & 1] = cl;
        cl = cl < U ? 3 * G + atomicAdd(p.ctr + P, 1) : U;
      }
      if (P == 1 && vn / UPJ != jcur) { jcur = vn / UPJ; loadx(jcur, xn0, xn1); xp = true; }
    }
    float* rb = &S.red[i & 1][0][0][0];
    if (RW) {
      // unit i's epilogue warp is i % DW; unit i - 2's epilogue warp freed this parity itself, so it skips the wait
      const int ew = i % DW;
      if (i >= 2 && warp != (i - 2) % DW) nbar_sync(3 + (i & 1), DT);
      *reinterpret_cast<float4*>(&rb[(warp * 32 + lane) * 4]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      if (warp != ew) {
        nbar_arrive(1 + (i & 1), DT);
      } else {
        constexpr int T = 1;
        const int js = j;
        const float sc = 0x1p-57f * p.gs[jexp(j)];
        const float nwv = P == 1 ? 1.f + __bfloat162float(p.nw[u * 16 + (lane & 15)]) : 0.f;
        nbar_sync(1 + (i & 1), DT);
        if (P == 0) {
          for (int q = lane; q < T * 8; q += 32) {
            const int n = q >> 3, gg = q & 7, L = 4 * gg + (n >> 1), cc = n & 1;
            float ga = 0.f, up = 0.f;
#pragma unroll
            for (int w = 0; w < DW; ++w) { ga += rb[(w * 32 + L) * 4 + cc]; up += rb[(w * 32 + L) * 4 + 2 + cc]; }
            ga *= sc; up *= sc;
            p.inter[(size_t)(js + n) * KD + u * 8 + gg] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
          }
        } else {
          for (int q = lane; q < T * 16; q += 32) {
            const int n = q >> 4, r = q & 15;
            const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) * 2 + (n & 1);
            float y = 0.f;
#pragma unroll
            for (int w = 0; w < DW; ++w) y += rb[(w * 32 + L) * 4 + cc];
            y *= sc * nwv;
            p.ybuf[(size_t)(js + n) * KD + u * 16 + r] = y;
          }
        }
        if (v + 2 * G < U) nbar_arrive(3 + (i & 1), DT);
      }
      if (xp) storex(xn0, xn1);
      v = vn;
      vn = vn < U ? vn + G : U;
      return;
    }
    *reinterpret_cast<float4*>(&rb[(warp * 32 + lane) * 4]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    constexpr int T = 1;
    const int js = j;
    const float sc = 0x1p-57f * p.gs[jexp(j)];
    if (P == 0) {
      if (tid < T * 8) {
        const int n = tid >> 3, gg = tid & 7, L = 4 * gg + (n >> 1), cc = n & 1;
        float ga = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < DW; ++w) { ga += rb[(w * 32 + L) * 4 + cc]; up += rb[(w * 32 + L) * 4 + 2 + cc]; }
        ga *= sc; up *= sc;
        p.inter[(size_t)(js + n) * KD + u * 8 + gg] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
      }
    } else {
      if (tid < 128) {
        const int n = tid >> 4, r = tid & 15;
        const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) * 2 + (n & 1);
        float y = 0.f;
#pragma unroll
        for (int w = 0; w < DW; ++w) y += rb[(w * 32 + L) * 4 + cc];
        y *= sc * (1.f + __bfloat162float(p.nw[u * 16 + r]));
        if (n < T) p.ybuf[(size_t)(js + n) * KD + u * 16 + r] = y;
      }
    }
    if (xp) storex(xn0, xn1);
    v = vn;
    vn = vn < U ? S.slot[i & 1] : U;
  };
  if constexpr (!RING) {
    for (int i = 0; v < U; ++i) unit(wa, wa, i);
  } else if constexpr (FBCW_RING == 1) {
    for (int i = 0; v < U; i += 2) {
      unit(wa, wb, i);
      if (v >= U) break;
      unit(wb, wa, i + 1);
    }
  } else {
    for (int i = 0; v < U; ++i) {
      unit(wa, wb, i);
#pragma unroll
      for (int k = 0; k < 9; ++k) wa[k] = wb[k];
    }
  }
  // FBCW_EXIT
}

// The bs 1 combine: one CTA of the claim kernel's shape finds the token's route rows from topk_ids before waiting on
// the W2 kernel, then reduces each row's sum of squares and adds the normalized rows with their routing weights.
template <int RK>
__device__ __forceinline__ void ccr_body(const DParams& p, DShared& S, const float* tw, int R, int tid, int lane, int warp) {
    float* sqb = &S.red[0][0][0][0];
    float4 y[RK][4];
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      const float4* yr = reinterpret_cast<const float4*>(p.ybuf) + (size_t)S.cps[0][k < R ? k : 0] * (KD / 4) + tid;
#pragma unroll
      for (int q = 0; q < 4; ++q) y[k][q] = ldz4_l2(yr + q * DT, k < R);
    }
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      float sq = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) sq += y[k][q].x * y[k][q].x + y[k][q].y * y[k][q].y + y[k][q].z * y[k][q].z + y[k][q].w * y[k][q].w;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
      if (lane == 0) sqb[k * DW + warp] = sq;
    }
    __syncthreads();
    float4 a[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) a[q] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      float ss = 0.f;
#pragma unroll
      for (int w = 0; w < DW; ++w) ss += sqb[k * DW + w];
      const float cf = tw[k] * rsqrtf(ss * (1.f / KD) + 1e-8f);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a[q].x += cf * y[k][q].x; a[q].y += cf * y[k][q].y; a[q].z += cf * y[k][q].z; a[q].w += cf * y[k][q].w;
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[q].x, a[q].y), hi = __floats2bfloat162_rn(a[q].z, a[q].w);
      uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&lo); ov.y = *reinterpret_cast<uint32_t*>(&hi);
      reinterpret_cast<uint2*>(p.out)[q * DT + tid] = ov;
    }
}

__global__ void __launch_bounds__(DT) claim_combine_kernel(DParams p) {
  __shared__ __align__(16) DShared S;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  droute<false>(p, S);
  const int R = S.nroute[0];
  float tw[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) tw[k] = ldz_w(p.topw + S.cslot[0][k < R ? k : 0], k < R);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (R <= 1) ccr_body<1>(p, S, tw, R, tid, lane, warp);
  else if (R <= 2) ccr_body<2>(p, S, tw, R, tid, lane, warp);
  else if (R <= 3) ccr_body<3>(p, S, tw, R, tid, lane, warp);
  else if (R <= 4) ccr_body<4>(p, S, tw, R, tid, lane, warp);
  else if (R <= 5) ccr_body<5>(p, S, tw, R, tid, lane, warp);
  else if (R <= 6) ccr_body<6>(p, S, tw, R, tid, lane, warp);
  else if (R <= 7) ccr_body<7>(p, S, tw, R, tid, lane, warp);
  else ccr_body<8>(p, S, tw, R, tid, lane, warp);
}

// Grouped path (bs > 32): one grid of 8-warp CTAs, two per SM, holds every GEMM1 unit (tile, 128-row block) and
// then every GEMM2 unit. A unit is 128 weight rows (8 warps of 16, two wgmma warpgroups of 64) by one tile of up to
// 64 routes of one expert. Each warp streams its own 16-row unit
// from HBM straight into registers and decodes it into register A fragments of wgmma m64nNk16; the tile's activation
// rows reach a 128B-swizzled ring as the B operand by TMA, one box a K step of the route count rounded up to 8 rows
// by 256 columns (per-thread 16-byte copies were measured 1.5 percent slower at bs 256; boxes of 8 rows by 64 columns
// 13 percent slower). N is the tile's route count rounded up to 8, 16, 32 or 64. A GEMM2 unit stages its activations once all GEMM1 units of its tile have published their inter rows.
constexpr int GSTEP = 2304;        // one warp's K step of 256: codes [b 4][lane 32][16 B], then scales [lane 32][8 B]
constexpr int GUNIT = 16 * GSTEP;  // 16 rows x full K of one warp; 8 of them a row block
constexpr int GXS = 64 * 512;      // the widest x slot
constexpr int GSC = 8 * 256;      // one K step's block scales of the CTA's 8 warps
constexpr int GFL = 3 * GXS + 4 * GSC;  // route list offset, past the largest rings (N 16: 4 x 8 KB activation slots, 4 weight steps)
constexpr int GSMEM = GFL + 128 * 4 + 64 + 32 + 1024;  // epilogue values, the claimed item, slot barriers, weight slot barriers, alignment slack
constexpr int GEP = GFL + 128 * 4;  // the unit's epilogue values
constexpr int GMB = GEP + 64;  // the weight ring's slot barriers
#ifdef Q5RING
constexpr int CSTEP = 8 * GSTEP;  // one K step of a row block, step-major: 8 warps x 2,304 B
constexpr int GSTEP5 = 2240;       // the ring tiles' 5-bit pack: 8 x 2,048 B of codes, the 8 x 128 B scale-code plane, the 8 x 64 B pair-3 plane per CTA step
constexpr int CSTEP5 = 8 * GSTEP5;
constexpr int GRB5 = 16 * CSTEP5 + 512;  // a row block of the 5-bit pack: 16 K steps, then the K words of (step, warp)
#else
constexpr int CSTEP = 8 * GSTEP;  // one K step of a row block, step-major: 8 warps x 2,304 B
#endif
template <int N> __host__ __device__ constexpr int gring() { return N <= 16 ? 4 : N <= 32 ? 3 : 0; }
constexpr int GNRB1 = 64, GNRB2 = 32;  // 128-row blocks of W13 (8192 rows) and W2 (4096 rows)

struct GParams {
#ifdef Q5RING
  const uint8_t* w1; const uint8_t* w2; const uint8_t* w1q; const uint8_t* w2q; const float* gs1; const float* gs2; const uint32_t* lut; const int* cnt;
#else
  const uint8_t* w1; const uint8_t* w2; const float* gs1; const float* gs2; const uint32_t* lut; const int* cnt;
#endif
  const int* lists;
  const __nv_bfloat16* xg; __nv_bfloat16* inter; float* y;
  int* sync;  // [0] the unit claims, wrapping at the grid size; [1 + tile] finished GEMM1 units of the tile, zeroed by _prep
  const int4* itab;  // the lean grid's item of each ticket, written by _prep
  int P, maxt;
  uint32_t k16;
};

__device__ __forceinline__ int ld_acquire(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16s(uint32_t s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
// sz 16 copies the row, sz 0 zero-fills the 16 destination bytes and reads nothing
__device__ __forceinline__ void cp_async16z(uint32_t s, const void* g, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(sz));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)) : "memory");
}
// Tensor maps of xg and inter for boxes of 8, 16, ..., 64 rows.
struct ActMaps { CUtensorMap x[8]; CUtensorMap i[8]; };
// The step-major weight buffers as [units][2,304 B] in boxes of (256 B, 8 units): one K step's block scales of a row block.
struct ScMaps { CUtensorMap w[2]; };
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// K-major 128B-swizzled B: rows at 128 B, 8-row groups at 1024 B (SBO), leading offset unused.
__device__ __forceinline__ uint64_t gdesc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void ring_fill(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int rd) {
  const int s = t % rd;
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
}

__device__ __forceinline__ void ring_fill_ef(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int rd) {
  const int s = t % rd;
#ifdef Q5RING
  mbar_expect_tx(mb + s, CSTEP5);
  bulk_row_ef(rg + s * CSTEP5, wblk + (size_t)t * CSTEP5, CSTEP5, smem_u32(mb + s));
#else
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row_ef(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
#endif
}
__device__ __forceinline__ void ring_fill_at(uint8_t* rg, uint64_t* mb, const uint8_t* wblk, int t, int s) {
#ifdef Q5RING
  mbar_expect_tx(mb + s, CSTEP5);
  bulk_row_ef(rg + s * CSTEP5, wblk + (size_t)t * CSTEP5, CSTEP5, smem_u32(mb + s));
#else
  mbar_expect_tx(mb + s, CSTEP);
  bulk_row_ef(rg + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, smem_u32(mb + s));
#endif
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

template <int N> struct Wg;

template <> struct Wg<8> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};


template <> struct Wg<16> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};


template <> struct Wg<32> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};


template <> struct Wg<48> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};


template <> struct Wg<64> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};


template <> struct Wg<128> {
  __device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
  }
};

// One k16 A fragment from its word and the BF16x2 (row g, row g + 8) scale pair.
__device__ __forceinline__ void dqs(uint32_t q, uint32_t sp, uint32_t (&a)[4]) {
  uint32_t r0, r1, r2, r3;
  dqx(q, r0, r1, r2, r3);
  const __nv_bfloat162 s = *reinterpret_cast<__nv_bfloat162*>(&sp);
  const __nv_bfloat162 lo = __low2bfloat162(s), hi = __high2bfloat162(s);
  __nv_bfloat162 v;
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r0), lo); a[0] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r1), hi); a[1] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r2), lo); a[2] = *reinterpret_cast<uint32_t*>(&v);
  v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r3), hi); a[3] = *reinterpret_cast<uint32_t*>(&v);
}

// The unit's epilogue: GEMM1 writes SiLU(gate) * up to inter, GEMM2 the unscaled y rows of its routes.
template <int N>
__device__ __forceinline__ void gepi(const GParams& p, const uint8_t* sm, float (&acc)[N / 2], int cnt) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  const int* fl = reinterpret_cast<const int*>(sm + GFL);
  const int* ep = reinterpret_cast<const int*>(sm + GEP);
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");
  const bool glu = ep[0];
  const int rb = ep[1], r0 = ep[3];
  const float scl = 128.f * (glu ? p.gs1 : p.gs2)[ep[2]];
  if (glu) {
    // inter column 64 rb + 16 tt + 4 ss + jj is stored at 64 rb + 16 ss + (2 tt, 2 tt + 1, 2 tt + 8, 2 tt + 9)[jj],
    // the K order the next GEMM's weights are packed in.
    __nv_bfloat16* inter = p.inter;
    const int r = 8 * warp + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
    const int col = rb * 64 + 16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1);
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          const float ga = acc[4 * j + c] * scl, up = acc[4 * j + 2 + c] * scl;
          inter[(size_t)(r0 + n) * KD + col] = __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * up);
        }
      }
  } else {
    __syncthreads();
    float* y = p.y;
    const int row = rb * 128 + warp * 16 + g;
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          yr[0] = acc[4 * j + c] * scl;
          yr[8] = acc[4 * j + 2 + c] * scl;
        }
      }
  }
}


template <int N>
__device__ __forceinline__ void gtile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
                                      int tile, const CUtensorMap* tms, uint64_t* fb) {
  constexpr int XS = N * 512;
  const CUtensorMap* tm = tms + ((cnt - 1) >> 3);
  // the box of cnt rows rounded up to 8 lands packed: column blocks at that many 128-byte rows (bp in 16-byte units)
  const uint32_t xbytes = ((cnt + 7) >> 3) * 4096;
  const int bp = ((cnt + 7) >> 3) * 64;
  // Activation ring slots. With 4, the slot refilled at step ks held step ks - 2, whose wgmmas have retired by
  // then, so a step starts without draining the wgmma pipe; at N 64 only 3 fit beside the other CTA.
  constexpr int RD = gring<N>();
  constexpr int NSL = (N == 64 || (RD > 0 && N >= 32)) ? 3 : 4;
  static_assert(NSL * XS + (RD > 0 ? RD * CSTEP : NSL * GSC) <= GFL, "the rings overlap the route list");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int* fl = reinterpret_cast<int*>(sm + GFL);
  // Values only the epilogue needs go through shared memory so that they hold no register across the K loop.
  int* ep = reinterpret_cast<int*>(sm + GEP);
  if (tid == 0) { ep[0] = glu; ep[1] = rb; ep[2] = e; ep[3] = r0; }
  const uint8_t* wbase = glu ? p.w1 : p.w2;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wblk = wbase + (size_t)ub * GUNIT;
  const uint8_t* wp = wblk + warp * GSTEP + lane * 16;
  uint64_t* mb = reinterpret_cast<uint64_t*>(sm + GMB);
  uint4 q[2][4];
  if constexpr (RD == 0) {
#pragma unroll
  for (int s = 0; s < 2; ++s)
#pragma unroll
    for (int b = 0; b < 4; ++b) q[s][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + s * CSTEP + b * 512));
  } else if (tid == 0) {
#pragma unroll
    for (int s = 0; s < RD; ++s) ring_fill(sm + NSL * XS, mb, wblk, s, RD);
  }
  // Off the ring the block scales travel with the activation stage: threads 0..127 copy warp tid / 16's 256 B of step ks.
  const uint8_t* ssrc = wblk + (tid >> 4) * GSTEP + 2048 + (tid & 15) * 16;
  const uint32_t ss0 = smem_u32(sm + NSL * XS) + tid * 16;
  if (!glu) {
    // every thread polls the tile's GEMM1 counter (one transaction per warp) after its first two weight steps
    while (ld_acquire(p.sync + 1 + tile) < GNRB1) __nanosleep(256);
    // the tile's inter rows were written through the generic proxy and are read below through the async proxy
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    if (tid < N) fl[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
  const uint32_t xs0 = smem_u32(sm);
  // Activation rows r0 .. r0 + cnt - 1 are contiguous (grouped and K-permuted by the producer).
  // Rows past cnt read neighbours or zero fill, which only feed columns the epilogue drops.
  auto xload = [&](int ks) {
    if constexpr (RD == 0) {
      if (tid < 128) cp_async16s(ss0 + (ks % NSL) * GSC, ssrc + ks * CSTEP);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    if (tid == 0) {
      mbar_expect_tx(fb + ks % NSL, xbytes);
      tma_3d(xs0 + (ks % NSL) * XS, tm, 0, r0, 4 * ks, fb + ks % NSL);
    }
  };
  xload(0);
  xload(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t a[2][4][4];
  const uint64_t d0 = gdesc(xs0);
#pragma unroll 1
  for (int k0 = 0; k0 < 16; k0 += 2) {
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int ks = k0 + hb;
      const bool more = ks + 2 < 16;
      // With 3 slots the slot refilled below last fed both warpgroups' wgmmas of step ks - 1.
      if (NSL == 3) wg_wait<0>();
      if constexpr (RD == 0) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      mbar_wait(fb + ks % NSL, (ks / NSL) & 1);
      __syncthreads();
      if (more) xload(ks + 2);
      else if constexpr (RD == 0) asm volatile("cp.async.commit_group;\n" ::: "memory");
      const uint64_t d = d0 + (uint64_t)((ks % NSL) * (XS >> 4));
      uint4 qr[4];
      uint2 scw;
      if constexpr (RD == 0) {
        scw = *reinterpret_cast<const uint2*>(sm + NSL * XS + (ks % NSL) * GSC + warp * 256 + lane * 8);
#pragma unroll
        for (int b = 0; b < 4; ++b) qr[b] = q[hb][b];
      } else {
        // The slot refilled here held step ks - 1, which every warp read into registers before the barrier above.
        if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill(sm + NSL * XS, mb, wblk, ks - 1 + RD, RD);
        mbar_wait(mb + ks % RD, (ks / RD) & 1);
        const uint8_t* wr = sm + NSL * XS + (ks % RD) * CSTEP + warp * GSTEP;
#pragma unroll
        for (int b = 0; b < 4; ++b) qr[b] = *reinterpret_cast<const uint4*>(wr + b * 512 + lane * 16);
        scw = *reinterpret_cast<const uint2*>(wr + 2048 + lane * 8);
      }
      uint32_t prs[4];
#pragma unroll
      for (int b = 0; b < 4; ++b)
        prs[b] = spair(p.lut, b < 2 ? scw.x : scw.y, b & 1);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint32_t pr = prs[b];
        const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
        // a[b & 1] last fed the wgmma group of block b - 2: at most the group just issued may still run.
        if (NSL == 4 || b >= 2) wg_wait<1>();
#pragma unroll
        for (int s = 0; s < 4; ++s) dqs(w4[s], pr, a[b & 1][s]);
        if constexpr (RD == 0) if (more) q[hb][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 2) * CSTEP + b * 512));
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; ++s) Wg<N>::run(acc, a[b & 1][s], d + (uint64_t)(b * bp + s * 2));
        wg_commit();
      }
    }
  }
  gepi<N>(p, sm, acc, cnt);
}

// N 128 tiles stage activations in 128-K half steps: slot h % NH holds K [128 h, 128 h + 128) of the
// tile's rows as two 64-K sub-blocks of N 128-B swizzled rows; the block scales stay per 256-K step in 3 slots.
template <int N>
struct Half {
  static constexpr int HX = N * 256;
  static constexpr int NH = 3 * GXS / HX;
  const uint32_t xs0, ss0;
  const __nv_bfloat16* xsrc;
  const uint8_t* ssrc;
  int cnt;
  __device__ __forceinline__ Half(const GParams& p, uint8_t* sm, bool glu, int ub, int cnt_, int r0)
      : xs0(smem_u32(sm)), ss0(smem_u32(sm + 3 * GXS) + threadIdx.x * 16),
        xsrc((glu ? p.xg : p.inter) + (size_t)(r0 + (threadIdx.x >> 4)) * KD + (threadIdx.x & 15) * 8),
        ssrc((glu ? p.w1 : p.w2) + (size_t)ub * GUNIT + (threadIdx.x >> 4) * GSTEP + 2048 + (threadIdx.x & 15) * 16),
        cnt(cnt_) {}
  // half step h and, for even h, the scales of step h / 2; one commit group
  __device__ __forceinline__ void load(int h) const {
    const int tid = threadIdx.x;
    if (h < 32) {
      if (!(h & 1) && tid < 128) cp_async16s(ss0 + ((h >> 1) % 3) * GSC, ssrc + (h >> 1) * CSTEP);
      const uint32_t xs = xs0 + (h % NH) * HX;
#pragma unroll
      for (int i = 0; i < N / 16; ++i) {
        const int n = (tid >> 4) + 16 * i, kc = tid & 15;
        if (n < cnt) cp_async16s(xs + (kc >> 3) * (N * 128) + n * 128 + (((kc & 7) ^ (n & 7)) << 4),
                                 xsrc + (size_t)(16 * i) * KD + h * 128);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  // descriptor of 64-K block bb of half step h
  __device__ __forceinline__ uint64_t desc(int h, int bb) const {
    return gdesc(xs0) + (uint64_t)(((h % NH) * HX + bb * (N * 128)) >> 4);
  }
  __device__ __forceinline__ const uint8_t* scales(const uint8_t* sm, int ks) const {
    return sm + 3 * GXS + (ks % 3) * GSC + (threadIdx.x >> 5) * 256 + (threadIdx.x & 31) * 8;
  }
};

__device__ __forceinline__ void unit_start(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int j0, int rb,
                                           int tile, int n) {
  const int tid = threadIdx.x;
  int* ep = reinterpret_cast<int*>(sm + GEP);
  if (tid == 0) { ep[0] = glu; ep[1] = rb; ep[2] = e; }
  if (!glu) {
    while (ld_acquire(p.sync + 1 + tile) < GNRB1) __nanosleep(256);
    if (tid < n) reinterpret_cast<int*>(sm + GFL)[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
}

// N 128 at two CTAs per SM: weights one step ahead, one A-fragment set (each block waits for the previous block's
// wgmmas), one scale pair live per block, three half-step slots. The slot refilled before half step h held h - 1,
// retired by the wait that precedes the barrier.
__device__ __forceinline__ void wtile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
                                      int tile) {
  constexpr int N = 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) reinterpret_cast<int*>(sm + GEP)[3] = r0;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wp = (glu ? p.w1 : p.w2) + (size_t)ub * GUNIT + warp * GSTEP + lane * 16;
  uint4 q[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));
  unit_start(p, sm, glu, e, cnt, j0, rb, tile, N);
  const Half<N> hr(p, sm, glu, ub, cnt, r0);
  hr.load(0);
  hr.load(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t a[4][4];
#pragma unroll 1
  for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int h = 2 * ks + j;
      wg_wait<0>();
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      hr.load(h + 2);
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(hr.scales(sm, ks) + 4 * j);
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        const int b = 2 * j + bb;
        const uint32_t w4[4] = {q[b].x, q[b].y, q[b].z, q[b].w};
        const uint32_t pr = spair(p.lut, sw, bb);
        if (bb) wg_wait<0>();
#pragma unroll
        for (int s = 0; s < 4; ++s) dqs(w4[s], pr, a[s]);
        if (ks + 1 < 16) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 1) * CSTEP + b * 512));
        const uint64_t d = hr.desc(h, bb);
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; ++s) Wg<N>::run(acc, a[s], d + (uint64_t)(s * 2));
        wg_commit();
      }
    }
  }
  gepi<N>(p, sm, acc, cnt);
}

// Lean grouped tiles for three CTAs per SM (80 registers a thread): weights one K step ahead and one A-fragment set.
// Every ring fits below LFL: N <= 32 holds 4 slots two steps ahead; N 48 holds 2 slots one step ahead, so the slot
// refilled at a step's top last fed the previous step and the wgmma pipe drains first.
constexpr int LXS = 32 * 512;
constexpr int LFL = 4 * LXS + 4 * GSC;
constexpr int LEP = LFL + 64 * 4;
#ifdef Q5RING
constexpr int LSMEM = LFL + 64 * 4 + 32 + 56 + 512 + 1024;
constexpr int LMB = LEP + 32;  // the weight ring's slot barriers
constexpr int LKT = LMB + 56;  // the K words of (warp, step) of the ring tiles' 5-bit pack, past the activation barriers
#else
constexpr int LSMEM = LFL + 64 * 4 + 32 + 56 + 1024;
constexpr int LMB = LEP + 32;  // the weight ring's slot barriers
#endif
template <int N> __host__ __device__ constexpr int lring() { return N <= 8 ? 3 : N <= 16 ? 2 : 0; }

template <int N>
__device__ __forceinline__ void ltile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
                                      int tile, const CUtensorMap* tms, const ScMaps& scm) {
  constexpr int XS = N * 512;
  constexpr int NSL = N <= 32 ? 4 : 2;
  constexpr int LA = NSL == 2 ? 1 : 2;
  constexpr int RD = lring<N>();
  // TX widths take their activation slots by one TMA box a K step onto the slot's mbarrier
  constexpr bool TX = N >= 32;
#ifdef Q5RING
  static_assert(NSL * XS + (RD > 0 ? RD * CSTEP5 : NSL * GSC) <= LFL, "the rings overlap the route list");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  int* fl = reinterpret_cast<int*>(sm + LFL);
#else
  static_assert(NSL * XS + (RD > 0 ? RD * CSTEP : NSL * GSC) <= LFL, "the rings overlap the route list");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
  int* fl = reinterpret_cast<int*>(sm + LFL);
#endif
  int* ep = reinterpret_cast<int*>(sm + LEP);
  if (tid == 0) { ep[0] = glu; ep[1] = rb; ep[2] = e; ep[3] = r0; }
  const int lv = !TX && !glu && tid < N && tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  const uint8_t* wbase = glu ? p.w1 : p.w2;
  const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
  const uint8_t* wblk = wbase + (size_t)ub * GUNIT;
  const uint8_t* wp = wblk + warp * GSTEP + lane * 16;
  uint64_t* mb = reinterpret_cast<uint64_t*>(sm + LMB);
  uint64_t* xb = mb + 3;  // the activation slots' barriers, after the weight ring's three
#ifdef Q5RING
  // The ring tiles stream the 5-bit pack; the register tiles keep the byte scales.
  const uint8_t* wq = (glu ? p.w1q : p.w2q) + (size_t)(ub >> 3) * GRB5;
  uint32_t kv = 0u;  // the K words of (warp, step), stored to the table once the ring and x copies are issued
  if constexpr (RD > 0) if (lane < 16) kv = kword(wq + 16 * CSTEP5, lane * 8 + warp);
#endif
  uint4 q[4];
  if constexpr (RD == 0) {
#pragma unroll
    for (int b = 0; b < 4; ++b) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));
  } else if (tid == 0) {
#pragma unroll
#ifdef Q5RING
    for (int s = 0; s < RD; ++s) ring_fill_ef(sm + NSL * XS, mb, wq, s, RD);
#else
    for (int s = 0; s < RD; ++s) ring_fill_ef(sm + NSL * XS, mb, wblk, s, RD);
#endif
  }
  const uint8_t* ssrc = wblk + (tid >> 4) * GSTEP + 2048 + (tid & 15) * 16;
  const uint32_t ss0 = smem_u32(sm + NSL * XS) + tid * 16;
  if (!glu) {
    while (ld_acquire(p.sync + 1 + tile) < GNRB1) __nanosleep(256);
    // the tile's inter rows were written through the generic proxy and the boxes read them through the async proxy
    if constexpr (TX) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    if constexpr (TX) if (tid < N) fl[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
  }
  const uint32_t xs0 = smem_u32(sm);
  // a box holds the tile's rows rounded up to 8 and lands packed, so its column blocks sit bp 16-byte units apart
  const CUtensorMap* tm = tms + ((cnt - 1) >> 3);
  const uint32_t xbytes = ((cnt + 7) >> 3) * 4096;
  const int bp = TX ? ((cnt + 7) >> 3) * 64 : N * 8;
  const __nv_bfloat16* xsrc = (glu ? p.xg : p.inter) + (size_t)(r0 + (tid >> 5)) * KD + (tid & 31) * 8;
  // RD > 0: TR = 256 / N threads share a row; thread tid copies row n = tid / TR at 16-byte K chunks c + TR j of every
  // K step (c = tid % TR, j < N / 8), so its copies sit 16 TR bytes apart in the source and 2 N 128 TR / 32 bytes apart
  // in the swizzled slot. Source pointer, slot address and the row guard are built once per item; a step adds a uniform
  // slot term and a uniform 512-byte K offset. A row past cnt is zero-filled (src-size 0).
  constexpr int TR = 256 / N;
  const int xn = tid / TR, xc = tid % TR;
  const uint32_t xd = xs0 + (xc >> 3) * (N * 128) + xn * 128 + (((xc & 7) ^ (xn & 7)) << 4);
  const char* xq = reinterpret_cast<const char*>((glu ? p.xg : p.inter) + (size_t)(r0 + xn) * KD + xc * 8);
  const uint32_t xz = xn < cnt ? 16u : 0u;
  auto xload = [&](int ks, bool cm = true) {
    const uint32_t xs = xs0 + (ks % NSL) * XS;
    if constexpr (RD == 0 && !TX) if (tid < 128) cp_async16s(ss0 + (ks % NSL) * GSC, ssrc + ks * CSTEP);
    if constexpr (TX) {
      if (tid == 0) {
        mbar_expect_tx(xb + ks % NSL, xbytes + GSC);
        tma_3d(xs, tm, 0, r0, 4 * ks, xb + ks % NSL);
        tma_2d(xs0 + NSL * XS + (ks % NSL) * GSC, scm.w + (glu ? 0 : 1), 2048, ub * 16 + ks * 8, xb + ks % NSL);
      }
    } else {
      if constexpr (RD > 0) {
#pragma unroll
        for (int j = 0; j < N / 8; ++j) cp_async16z(xd + (ks % NSL) * XS + j * (TR / 8) * (N * 128), xq + (size_t)(uint32_t)(ks * 512) + j * TR * 16, xz);
      } else {
#pragma unroll
        for (int i = 0; i < N / 8; ++i) {
          const int n = (tid >> 5) + 8 * i, kc = tid & 31;
          if (n < cnt) cp_async16s(xs + (kc >> 3) * (N * 128) + n * 128 + (((kc & 7) ^ (n & 7)) << 4),
                                   xsrc + (size_t)(8 * i) * KD + ks * 256);
        }
      }
    }
    if constexpr (!TX) if (cm) asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  xload(0);
  if (LA == 2) xload(1);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t a[4][4];
  const uint64_t d0 = gdesc(xs0);
  // The weight ring's slot and parity carried across K steps; the lane parts of the slot's code and scale addresses.
  [[maybe_unused]] const uint32_t wb0 = smem_u32(sm + NSL * XS);
  [[maybe_unused]] const uint32_t wlq = warp * GSTEP + lane * 16, wls = warp * GSTEP + 2048 + lane * 8;
  [[maybe_unused]] int wsl = 0;
#ifdef Q5RING
  [[maybe_unused]] const uint32_t wlq5 = warp * 2048 + lane * 16, wls5 = 16384 + warp * 128 + lane * 4, wlh5 = 17408 + warp * 64 + lane * 2;
#endif
  [[maybe_unused]] uint32_t wph = 0;
#ifdef Q5RING
  if constexpr (RD > 0) if (lane < 16) reinterpret_cast<uint32_t*>(sm + LKT)[warp * 16 + lane] = kv;
#endif
  if constexpr (!TX) if (!glu && tid < N) fl[tid] = lv;
#pragma unroll (RD > 0 ? 4 : 1)
  for (int ks = 0; ks < 16; ++ks) {
    // With 4 slots the slot refilled here held step ks - 2, retired by every thread's wait before block 3 of step
    // ks - 1; with fewer it held step ks - 1, whose last wgmma group must retire first.
    if constexpr (RD > 0) {
      // Two K steps a group (ks & 1 is a constant in each copy of the unrolled body). The even step retires this
      // thread's last wgmma group (block 3 of step ks - 1), waits both steps' activation copies, fences them once and
      // passes the barrier, then refills the slots of steps ks - 2 (retired at block 0 of step ks - 1) and ks - 1
      // (retired by that wait) with steps ks + 2 and ks + 3 under one commit. The odd step's slot was fenced by its
      // writer before the even step's barrier; the odd step's own barrier is the weight ring's.
      if ((ks & 1) == 0) {
        wg_wait<0>();
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (ks + 2 < 16) {
          xload(ks + 2, false);
          xload(ks + 3);
        }
      } else {
        __syncthreads();
      }
    } else {
      if (NSL < 4) wg_wait<0>();
      if constexpr (!TX) {
        if (LA == 2) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      if constexpr (TX) mbar_wait(xb + ks % NSL, (ks / NSL) & 1);
      else asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      if (ks + LA < 16) xload(ks + LA);
      else if (LA == 2 && !TX) asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    // RD > 0: the slot offset never carries out of the descriptor's low word, so the high word is gdesc's constant.
    const uint64_t d = RD > 0 ? (gdesc(0) >> 32 << 32 | (uint32_t)((uint32_t)d0 + (ks % NSL) * (XS >> 4)))
                              : d0 + (uint64_t)((ks % NSL) * (XS >> 4));
    uint4 qr[4];
#ifdef Q5RING
    uint2 scw = make_uint2(0u, 0u);
    uint32_t sw = 0u, sh = 0u, K = 0u;
    if constexpr (RD == 0) {
      scw = *reinterpret_cast<const uint2*>(sm + NSL * XS + (ks % NSL) * GSC + warp * 256 + lane * 8);
#else
    uint2 scw;
    if constexpr (RD == 0) {
      scw = *reinterpret_cast<const uint2*>(sm + NSL * XS + (ks % NSL) * GSC + warp * 256 + lane * 8);
#endif
#pragma unroll
      for (int b = 0; b < 4; ++b) qr[b] = q[b];
    } else {
#ifdef Q5RING
      if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill_at(sm + NSL * XS, mb, wq, ks - 1 + RD, 4 % RD == 0 ? (ks - 1) % RD : wsl ? wsl - 1 : RD - 1);
#else
      if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill_at(sm + NSL * XS, mb, wblk, ks - 1 + RD, 4 % RD == 0 ? (ks - 1) % RD : wsl ? wsl - 1 : RD - 1);
#endif
      const int WSL = 4 % RD == 0 ? ks % RD : wsl;
      mbar_wait(mb + WSL, (4 % RD == 0 ? (ks / RD) & 1 : wph));
#ifdef Q5RING
      const uint32_t wr = wb0 + WSL * CSTEP5;
#pragma unroll
      for (int b = 0; b < 4; ++b) qr[b] = lds128(wr + wlq5 + b * 512);
      sw = lds32(wr + wls5);
      sh = lds16(wr + wlh5);
      K = reinterpret_cast<const uint32_t*>(sm + LKT)[warp * 16 + ks];
      wsl = wsl + 1 == RD ? 0 : wsl + 1;
      wph ^= wsl == 0;
    }
    const uint32_t ph = __byte_perm(sh, 0u, 0x4140u);
#else
      const uint32_t wr = wb0 + WSL * CSTEP;
#pragma unroll
      for (int b = 0; b < 4; ++b) qr[b] = lds128(wr + wlq + b * 512);
      scw = lds64(wr + wls);
      wsl = wsl + 1 == RD ? 0 : wsl + 1;
      wph ^= wsl == 0;
    }
#endif
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
#ifdef Q5RING
      const uint32_t pr = RD > 0 ? p5(b == 3 ? ph : sw >> (5 * b), K) : spair_k(p.lut, b < 2 ? scw.x : scw.y, b & 1, p.k16);
#else
      const uint32_t pr = spair_k(p.lut, b < 2 ? scw.x : scw.y, b & 1, p.k16);
#endif
      // a last fed the wgmma group of block b - 1 (at an even ring step, the step's top retired it)
      if (RD == 0 || (ks & 1) || b) wg_wait<0>();
#pragma unroll
      for (int s = 0; s < 4; ++s) dqs(w4[s], pr, a[s]);
      if constexpr (RD == 0) if (ks + 1 < 16) q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 1) * CSTEP + b * 512));
      wg_fence();
#pragma unroll
      for (int s = 0; s < 4; ++s) Wg<N>::run(acc, a[s], d + (uint64_t)(b * bp + s * 2));
      wg_commit();
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");
  {
  const bool glu = ep[0];
  const int rb = ep[1], r0 = ep[3];
  const float scl = 128.f * (glu ? p.gs1 : p.gs2)[ep[2]];
  if (glu) {
    __nv_bfloat16* inter = p.inter;
    const int r = 8 * warp + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
    const int col = rb * 64 + 16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1);
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          const float ga = acc[4 * j + c] * scl, up = acc[4 * j + 2 + c] * scl;
          inter[(size_t)(r0 + n) * KD + col] = __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * up);
        }
      }
  } else {
    __syncthreads();
    float* y = p.y;
    const int row = rb * 128 + warp * 16 + g;
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          yr[0] = acc[4 * j + c] * scl;
          yr[8] = acc[4 * j + 2 + c] * scl;
        }
      }
  }
  }
}

// Every expert in tiles of up to CAP routes; items and readiness counters as in grouped_kernel.
template <int CAP>
__global__ void __launch_bounds__(256, 3) lean_kernel(GParams p, const __grid_constant__ ActMaps am,
                                                      const __grid_constant__ ScMaps scm) {
  extern __shared__ __align__(1024) uint8_t gsm_raw[];
  uint8_t* sm = gsm_raw + ((1024 - (smem_u32(gsm_raw) & 1023)) & 1023);
  const int tid = threadIdx.x;
  // The ticket needs nothing the routing pass writes, and the counter wraps at the grid size, so every launch returns
  // it to zero: thread 0 takes it and inits the barriers before the dependency wait, and only the itab load follows.
  int* claim = reinterpret_cast<int*>(sm + LEP + 16);
  int tk = 0;
  if (tid == 0) {
    tk = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), gridDim.x - 1);
#pragma unroll
    for (int i = 0; i < 7; ++i) mbar_init(reinterpret_cast<uint64_t*>(sm + LMB) + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (tid == 0) *claim = tk;
  __syncthreads();
  // The ticket's item from _prep's table (_tickets): x = glu << 16 | e (-1 empty), y = tile, z = rb << 8 | cnt,
  // w = j0 << 16 | r0.
  const int4 it = p.itab[*claim];
  if (it.x < 0) return;
  const bool glu = it.x >> 16;
  const int e = it.x & 0xffff, tile = it.y, cnt = it.z & 0xff, rb = it.z >> 8, r0 = it.w & 0xffff, j0 = it.w >> 16;
  const CUtensorMap* tms = glu ? am.x : am.i;
  if (cnt > 32) ltile<CAP>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 16) ltile<32>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else if (cnt > 8) ltile<16>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  else ltile<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);
  if (glu) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(p.sync + 1 + tile, 1);
    }
  }
}

__global__ void __launch_bounds__(256, 2) grouped_kernel(GParams p, const __grid_constant__ ActMaps am) {
  extern __shared__ __align__(1024) uint8_t gsm_raw[];
  uint8_t* sm = gsm_raw + ((1024 - (smem_u32(gsm_raw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int* claim = reinterpret_cast<int*>(sm + GEP + 16);
  uint64_t* fb = reinterpret_cast<uint64_t*>(sm + GEP + 32);  // four activation slots, then the four weight slots at GMB
  if (tid == 0) {
    *claim = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), gridDim.x - 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) mbar_init(fb + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int c = p.cnt[lane], nt = (c + GTC - 1) / GTC;
  int incl = nt, cincl = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, cincl, d);
    if (lane >= d) { incl += a; cincl += b; }
  }
  // Work items [0, 64 T) are GEMM1 units (tile, row block) in v8's order for the T real tiles, the next 32 T GEMM2
  // units, and the grid's empty items (sized for maxt) come last. Each CTA claims one item from sync[0], which wraps
  // at the grid size, so a GEMM2 item is claimed only after every GEMM1 item of its tile was claimed by a running CTA: under
  // any dispatch order the lowest unfinished item never waits, so no CTA spins on a tile owned by an undispatched
  // CTA. The claim is issued right after the dependency wait so the routing prefix sums overlap its round trip.
  const int b1 = __shfl_sync(0xffffffffu, incl, 31) * GNRB1;
  __syncthreads();
  const int item = *claim;
  const bool glu = item < b1;
  const int w = glu ? item : item - b1;
  const int tile = glu ? w >> 6 : w >> 5, rb = glu ? w & 63 : w & 31;
  const int e = __popc(__ballot_sync(0xffffffffu, incl <= tile));
  if (e >= 32) return;
  const int ts = __shfl_sync(0xffffffffu, incl - nt, e), ce = __shfl_sync(0xffffffffu, c, e);
  const int cx = __shfl_sync(0xffffffffu, cincl - c, e);
  const int j0 = (tile - ts) * GTC, cnt = min(ce - j0, GTC), r0 = cx + j0;
  if (GTC > 64 && cnt > 64) wtile(p, sm, glu, e, cnt, r0, j0, rb, tile);
  else if (cnt > 32) gtile<64>(p, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (cnt > 16) gtile<32>(p, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else if (cnt > 8) gtile<16>(p, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  else gtile<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, glu ? am.x : am.i, fb);
  if (glu) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(p.sync + 1 + tile, 1);
    }
  }
}

// A [rows, 4096] BF16 activation buffer as (64 columns, rows, 64 column blocks) in boxes of (64, n, 4): a K step of n
// rows lands as 4 column blocks of n 128-byte rows, 128B-swizzled; rows past the end read as zero.
ActMaps act_maps(const torch::Tensor& xg, const torch::Tensor& inter) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult status;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000,
                                     cudaEnableDefault, &status);
    TORCH_CHECK(encode && status == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled is unavailable");
  }
  ActMaps am;
  for (int w = 0; w < 8; ++w)
    for (int b = 0; b < 2; ++b) {
      const torch::Tensor& t = b ? inter : xg;
      cuuint64_t dims[3] = {64, (cuuint64_t)t.size(0), KD / 64};
      cuuint64_t strides[2] = {(cuuint64_t)KD * 2, 128};
      cuuint32_t box[3] = {64, (cuuint32_t)(8 * (w + 1)), 4};
      cuuint32_t elem[3] = {1, 1, 1};
      const CUresult res = encode(b ? &am.i[w] : &am.x[w], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), dims,
                                  strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
    }
  return am;
}

ScMaps sc_maps(const torch::Tensor& w13, const torch::Tensor& w2) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult status;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000,
                                     cudaEnableDefault, &status);
    TORCH_CHECK(encode && status == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled is unavailable");
  }
  ScMaps scm;
  for (int b = 0; b < 2; ++b) {
    const torch::Tensor& t = b ? w2 : w13;
    cuuint64_t dims[2] = {GSTEP, (cuuint64_t)(t.numel() / GSTEP)};
    cuuint64_t strides[1] = {GSTEP};
    cuuint32_t box[2] = {256, 8};
    cuuint32_t elem[2] = {1, 1};
    const CUresult res = encode(&scm.w[b], CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, t.data_ptr(), dims, strides, box, elem,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
  }
  return scm;
}

void launch_grouped(const GParams& p, const ActMaps& am, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(grouped_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, grouped_kernel, 256, GSMEM);
    TORCH_CHECK(nb == 2, "the grouped grid needs 2 CTAs per SM, got ", nb);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((GNRB1 + GNRB2) * p.maxt); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = GSMEM; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, grouped_kernel, p, am);
  TORCH_CHECK(e == cudaSuccess, "launch of the grouped grid ", cfg.gridDim.x, ": ", cudaGetErrorString(e));
}

template <int CAP>
void launch_lean(const GParams& p, const ActMaps& am, const ScMaps& scm, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(lean_kernel<CAP>, cudaFuncAttributeMaxDynamicSharedMemorySize, LSMEM);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, lean_kernel<CAP>, 256, LSMEM);
    TORCH_CHECK(nb == 3, "the lean grouped grid of cap ", CAP, " needs 3 CTAs per SM, got ", nb);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((GNRB1 + GNRB2) * p.maxt); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = LSMEM; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, lean_kernel<CAP>, p, am, scm);
  TORCH_CHECK(e == cudaSuccess, "launch of the lean grouped grid ", cfg.gridDim.x, ": ", cudaGetErrorString(e));
}

}  // namespace

void run(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
         torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
         torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out, int64_t lo, int64_t grid,
         int64_t ks_a, int64_t ks_b, bool pdl, int64_t align) {
  TORCH_CHECK(x.size(0) <= 32 && grid >= 128, "the skinny path needs M <= 32 and a share shorter than one job");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  Params p;
  p.lut = (const uint32_t*)lut.data_ptr(); p.topk = topk.data_ptr<int>(); p.topw = topw.data_ptr<float>();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.nw = (const __nv_bfloat16*)nw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.M = x.size(0); p.lo = (int)lo; p.align = (int)align;
  p.w = (const uint4*)w13.data_ptr(); p.gs = gs13.data_ptr<float>(); p.src = (const __nv_bfloat16*)x.data_ptr();
  launch_phase<0>((int)ks_a, (int)grid, st, pdl, p);
  p.w = (const uint4*)w2.data_ptr(); p.gs = gs2.data_ptr<float>(); p.src = (const __nv_bfloat16*)inter.data_ptr();
  launch_phase<1>((int)ks_b, (int)grid, st, true, p);
  launch(combine_kernel, 4 * p.M, 256, 0, st, true, p);
}

void run_claim(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
               torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
               torch::Tensor ybuf, torch::Tensor ctr, torch::Tensor out, int64_t lo, int64_t sms, bool pdl) {
  TORCH_CHECK(x.size(0) == 1, "the claim path needs M 1");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  DParams p;
  p.lut = (const uint32_t*)lut.data_ptr(); p.topk = topk.data_ptr<int>(); p.topw = topw.data_ptr<float>();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.ybuf = ybuf.data_ptr<float>();
  p.nw = (const __nv_bfloat16*)nw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.ctr = ctr.data_ptr<int>();
  p.M = x.size(0); p.lo = (int)lo;
  DParams pa = p, pb = p;
  pa.w = (const uint4*)w13.data_ptr(); pa.gs = gs13.data_ptr<float>(); pa.src = (const __nv_bfloat16*)x.data_ptr();
  pb.w = (const uint4*)w2.data_ptr(); pb.gs = gs2.data_ptr<float>(); pb.src = (const __nv_bfloat16*)inter.data_ptr();
  launch(claim_kernel<0>, (int)(2 * sms), DT, 0, st, pdl, pa);
  launch(claim_kernel<1>, (int)(2 * sms), DT, 0, st, true, pb);
  launch(claim_combine_kernel, 1, DT, 0, st, true, pb);
}

void grouped(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
             torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
             torch::Tensor sync, torch::Tensor itab, int64_t P, int64_t maxt, bool lean) {
  TORCH_CHECK(w13.size(1) == GNRB1 * 8 && w2.size(1) == GNRB2 * 8, "the grouped path needs I = H = 4096");
  GParams p;
  p.w1 = (const uint8_t*)w13.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
  p.gs1 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.lut = (const uint32_t*)lut.data_ptr();
  p.cnt = cnt.data_ptr<int>();
  p.lists = lists.data_ptr<int>(); p.xg = (const __nv_bfloat16*)xg.data_ptr();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.sync = sync.data_ptr<int>();
  p.itab = (const int4*)itab.data_ptr();
  p.P = (int)P; p.maxt = (int)maxt; p.k16 = 16u;
  if (lean) launch_lean<LCAP>(p, act_maps(xg, inter), sc_maps(w13, w2), at::cuda::getCurrentCUDAStream());
  else launch_grouped(p, act_maps(xg, inter), at::cuda::getCurrentCUDAStream());
}
"""

CPP_SRC = """
void run(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
         torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
         torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out, int64_t lo, int64_t grid,
         int64_t ks_a, int64_t ks_b, bool pdl, int64_t align);
void run_claim(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
               torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
               torch::Tensor ybuf, torch::Tensor ctr, torch::Tensor out, int64_t lo, int64_t sms, bool pdl);
void grouped(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
             torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
             torch::Tensor sync, torch::Tensor itab, int64_t P, int64_t maxt, bool lean);
"""


# bs 17 to 32 run lean_kernel<32> from a second extension: the same kernel text, so the first unit compiles exactly as
# before, while the <32> instance (no dead ltile<48> body) lives in its own unit.
SMALL_SRC = CUDA_SRC.split("}  // namespace")[0] + """}  // namespace

void grouped_small(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13q, torch::Tensor w2q, torch::Tensor gs13,
                   torch::Tensor gs2, torch::Tensor lut, torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
                   torch::Tensor sync, torch::Tensor itab, int64_t P, int64_t maxt) {
  GParams p;
  p.w1 = (const uint8_t*)w13.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
  p.gs1 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.lut = (const uint32_t*)lut.data_ptr();
  p.cnt = cnt.data_ptr<int>();
  p.lists = lists.data_ptr<int>(); p.xg = (const __nv_bfloat16*)xg.data_ptr();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.sync = sync.data_ptr<int>();
  p.itab = (const int4*)itab.data_ptr();
  p.P = (int)P; p.maxt = (int)maxt; p.k16 = 16u;
  p.w1q = (const uint8_t*)w13q.data_ptr(); p.w2q = (const uint8_t*)w2q.data_ptr();
  launch_lean<32>(p, act_maps(xg, inter), sc_maps(w13, w2), at::cuda::getCurrentCUDAStream());
}
"""

SMALL_CPP = """
void grouped_small(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13q, torch::Tensor w2q, torch::Tensor gs13,
                   torch::Tensor gs2, torch::Tensor lut, torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
                   torch::Tensor sync, torch::Tensor itab, int64_t P, int64_t maxt);
"""

# The second extension's ltile in the runtime-K split form (fb-redesign-d32tail-moe, d32tail/mk2.py).
def _small_split(src):
    a = src.index("template <int N>\n__device__ __forceinline__ void ltile(")
    b = src.index("// Every expert in tiles of up to CAP routes")
    s = src[a:b]

    def rp(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (a[:70], s.count(a))
        s = s.replace(a, b)
    rp("""template <int N>
__device__ __forceinline__ void ltile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
                                      int tile, const CUtensorMap* tms, const ScMaps& scm) {
""", """template <int N>
__device__ __forceinline__ void ltile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
                                      int tile, const CUtensorMap* tms, const ScMaps& scm, int sh) {
  // sh: -1 the whole item, 0 its first eight K steps, 1 its last eight (a GEMM2 half; y is first + second)
  const int K0 = sh > 0 ? 8 : 0, K1 = sh == 0 ? 8 : 16;
""")
    rp("q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));",
       "q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + K0 * CSTEP + b * 512));")
    for w in ("wq", "wblk"):
        rp(f"for (int s = 0; s < RD; ++s) ring_fill_ef(sm + NSL * XS, mb, {w}, s, RD);",
           f"for (int s = 0; s < RD; ++s) if (K0 == 0) ring_fill_ef(sm + NSL * XS, mb, {w}, s, RD);"
           f" else ring_fill_at(sm + NSL * XS, mb, {w}, K0 + s, s);")
        rp(f"if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill_at(sm + NSL * XS, mb, {w},",
           f"if (tid == 0 && ks >= K0 + 1 && ks - 1 + RD < K1) ring_fill_at(sm + NSL * XS, mb, {w},")
    rp("  xload(0);\n  if (LA == 2) xload(1);", "  xload(K0);\n  if (LA == 2) xload(K0 + 1);")
    rp("""#pragma unroll (RD > 0 ? 4 : 1)
  for (int ks = 0; ks < 16; ++ks) {
""", """#pragma unroll 1
  for (int kq = K0 >> 2; kq < (K1 >> 2); ++kq)
#pragma unroll (RD > 0 ? 4 : 1)
  for (int ku = 0; ku < 4; ++ku) {
    const int ks = 4 * kq + ku;
""")
    rp("if (ks + 2 < 16) {", "if (ks + 2 < K1) {")
    rp("if (ks + LA < 16) xload(ks + LA);", "if (ks + LA < K1) xload(ks + LA);")
    rp("if constexpr (RD == 0) if (ks + 1 < 16) q[b]", "if constexpr (RD == 0) if (ks + 1 < K1) q[b]")
    rp("""    const int row = rb * 128 + warp * 16 + g;
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          yr[0] = acc[4 * j + c] * scl;
          yr[8] = acc[4 * j + 2 + c] * scl;
        }
      }
""", """    const int row = rb * 128 + warp * 16 + g;
    int* hf = p.sync + 128 + 32 * tile + rb;
    if (sh == 1) {
      while (ld_acquire(hf) == 0) __nanosleep(64);
      __syncthreads();
      if (tid == 0) *hf = 0;
    }
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          if (sh == 1) {
            atomicAdd(yr, acc[4 * j + c] * scl);
            atomicAdd(yr + 8, acc[4 * j + 2 + c] * scl);
          } else {
            yr[0] = acc[4 * j + c] * scl;
            yr[8] = acc[4 * j + 2 + c] * scl;
          }
        }
      }
    if (sh == 0) {
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(hf, 1);
      }
    }
""")
    s = src[:a] + s + src[b:]
    rp("  const bool glu = it.x >> 16;\n", "  const bool glu = (it.x >> 16) & 1;\n  const int sh = (it.x >> 20) & 1 ? (it.x >> 21) & 1 : -1;\n")
    rp("(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);", "(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm, sh);", 4)
    rp("cfg.gridDim = dim3((GNRB1 + GNRB2) * p.maxt); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = LSMEM;",
       "cfg.gridDim = dim3((GNRB1 + GNRB2) * p.maxt + GNRB2 * 1); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = LSMEM;")
    return s


SMALL_SRC = _small_split(SMALL_SRC)

# The first extension's ltile in the runtime-K split form (rk35's, moe_w4a16/rkfat35/mk.py).
def _runtime_k(s):
    def rp(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (a[:70], s.count(a))
        s = s.replace(a, b)
    rp("""int tile, const CUtensorMap* tms, const ScMaps& scm) {
""", """int tile, const CUtensorMap* tms, const ScMaps& scm, int sh) {
  // sh: -1 the whole item, 0 its first eight K steps, 1 its last eight (a GEMM2 half; y is first + second)
  const int K0 = sh > 0 ? 8 : 0, K1 = sh == 0 ? 8 : 16;
""")
    rp("q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + b * 512));",
       "q[b] = ldg_stream(reinterpret_cast<const uint4*>(wp + K0 * CSTEP + b * 512));")
    for w in ("wq", "wblk"):
        rp(f"for (int s = 0; s < RD; ++s) ring_fill_ef(sm + NSL * XS, mb, {w}, s, RD);",
           f"for (int s = 0; s < RD; ++s) ring_fill_at(sm + NSL * XS, mb, {w}, K0 + s, s);")
        rp(f"if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill_at(sm + NSL * XS, mb, {w},",
           f"if (tid == 0 && ks >= K0 + 1 && ks - 1 + RD < K1) ring_fill_at(sm + NSL * XS, mb, {w},")
    rp("  xload(0);\n  if (LA == 2) xload(1);", "  xload(K0);\n  if (LA == 2) xload(K0 + 1);")
    rp("""#pragma unroll (RD > 0 ? 4 : 1)
  for (int ks = 0; ks < 16; ++ks) {
""", """#pragma unroll 1
  for (int kq = K0 >> 2; kq < (K1 >> 2); ++kq)
#pragma unroll (RD > 0 ? 4 : 1)
  for (int ku = 0; ku < 4; ++ku) {
    const int ks = 4 * kq + ku;
""")
    rp("if (ks + 2 < 16) {", "if (ks + 2 < K1) {")
    rp("if (ks + LA < 16) xload(ks + LA);", "if (ks + LA < K1) xload(ks + LA);")
    rp("if constexpr (RD == 0) if (ks + 1 < 16) q[b]", "if constexpr (RD == 0) if (ks + 1 < K1) q[b]")
    rp("""    const int row = rb * 128 + warp * 16 + g;
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          yr[0] = acc[4 * j + c] * scl;
          yr[8] = acc[4 * j + 2 + c] * scl;
        }
      }
""", """    const int row = rb * 128 + warp * 16 + g;
    int* hf = p.sync + 128 + 32 * tile + rb;
    if (sh == 1) {
      while (ld_acquire(hf) == 0) __nanosleep(64);
      __syncthreads();
      if (tid == 0) *hf = 0;
    }
#pragma unroll
    for (int j = 0; j < N / 8; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t + c;
        if (n < cnt) {
          float* yr = y + (size_t)fl[n] * KD + row;
          if (sh == 1) {
            atomicAdd(yr, acc[4 * j + c] * scl);
            atomicAdd(yr + 8, acc[4 * j + 2 + c] * scl);
          } else {
            yr[0] = acc[4 * j + c] * scl;
            yr[8] = acc[4 * j + 2 + c] * scl;
          }
        }
      }
    if (sh == 0) {
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(hf, 1);
      }
    }
""")
    return s



def _split16(src):
    a = src.index("template <int N>\n__device__ __forceinline__ void ltile(")
    b = src.index("// Every expert in tiles of up to CAP routes")
    src = src[:b] + _runtime_k(src[a:b]).replace("void ltile(", "void ltileh(", 1) + src[b:]
    def rp(x, y):
        nonlocal src
        assert src.count(x) == 1, (x[:70], src.count(x))
        src = src.replace(x, y)
    rp("template <int CAP>\n__global__ void __launch_bounds__(256, 3) lean_kernel(",
       "template <int CAP, int SP = 0>\n__global__ void __launch_bounds__(256, 3) lean_kernel(")
    rp("  const bool glu = it.x >> 16;\n",
       "  const bool glu = SP ? (it.x >> 16) & 1 : it.x >> 16;\n"
       "  const int sh = SP && (it.x >> 20) & 1 ? (it.x >> 21) & 1 : -1;\n")
    rp("  else ltile<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);\n",
       "  else if constexpr (SP) ltileh<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm, sh);\n"
       "  else ltile<8>(p, sm, glu, e, cnt, r0, j0, rb, tile, tms, scm);\n")
    k = src.index("template <int CAP>\nvoid launch_lean(")
    e = src.index("}  // namespace", k)
    body = src[k:e].replace("template <int CAP>", "template <int CAP, int SP = 0>", 1).replace("lean_kernel<CAP>", "lean_kernel<CAP, SP>")
    assert body.count("lean_kernel<CAP, SP>") == 3
    src = src[:k] + body + src[e:]
    rp("int64_t P, int64_t maxt, bool lean) {", "int64_t P, int64_t maxt, bool lean, bool spl) {")
    rp("  if (lean) launch_lean<LCAP>(p, act_maps(xg, inter), sc_maps(w13, w2), at::cuda::getCurrentCUDAStream());\n",
       "  if (lean && spl) launch_lean<LCAP, 1>(p, act_maps(xg, inter), sc_maps(w13, w2), at::cuda::getCurrentCUDAStream());\n"
       "  else if (lean) launch_lean<LCAP>(p, act_maps(xg, inter), sc_maps(w13, w2), at::cuda::getCurrentCUDAStream());\n")
    return src


CUDA_SRC = _split16(CUDA_SRC)
assert CPP_SRC.count("int64_t P, int64_t maxt, bool lean);") == 1
CPP_SRC = CPP_SRC.replace("int64_t P, int64_t maxt, bool lean);", "int64_t P, int64_t maxt, bool lean, bool spl);")


def _build(table):
    return load_inline(
        name=f"moe_v37_jt{JT}_nb{NBUF}_c{CHB}_t{int(table)}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
        functions=["run", "run_claim", "grouped"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DJT={JT}", f"-DNBUF={NBUF}", f"-DCHB={CHB}", f"-DGTC={GTC}", f"-DLCAP={LEAN_CAP}"]
        + (["-DSCALE_TABLE"] if table else []))


def _build_small(table):
    return load_inline(
        name=f"moe_v37s_jt{JT}_nb{NBUF}_c{CHB}_t{int(table)}", cpp_sources=SMALL_CPP, cuda_sources=SMALL_SRC,
        functions=["grouped_small"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DQ5RING", f"-DJT={JT}", f"-DNBUF={NBUF}", f"-DCHB={CHB}", f"-DGTC={GTC}", f"-DLCAP={LEAN_CAP}"]
        + (["-DSCALE_TABLE"] if table else []))


def _rotation(reg, bit):
    if reg == 3:
        return 14 if bit % 16 == 8 else 6
    return (0, 4, 10)[reg]


def _word_bit_positions():
    """[(h, j)] x [code bit] -> bit of the 32-bit word, for the 8 codes of one lane's k16 step."""
    pos = []
    for h in range(2):
        for j in range(4):
            reg, half = h + 2 * (j >> 1), j & 1
            pos.append([(16 * half + off - _rotation(reg, 16 * half + off)) % 32 for off in (6, 7, 8, 15)])
    flat = [b for p in pos for b in p]
    assert sorted(flat) == list(range(32))
    return pos


def _dq_rows(dq):
    m = 0x81C081C0
    cols = [dq(1 << j) for j in range(32)]
    return [sum(((cols[j][o] >> b) & 1) << j for j in range(32)) for o in range(4) for b in range(32) if m >> b & 1]


def _rotl(x, k):
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def _dq_old(q):
    m = 0x81C081C0
    return q & m, (q * 16) & m, _rotl(q, 10) & m, ((q * 64) & 0x80C080C0) | (_rotl(q, 14) & 0x01000100)


def _dq_new(q):
    m = 0x81C081C0
    ax = _rotl(q, 3)
    bx = q ^ ax
    return q & m, ax & m, (bx << 5) & m, _rotl(bx, 11) & m


def _recode_groups():
    """E as (rotation, mask) pairs: E(w) = XOR over d of rotl(w & mask_d, d)."""
    rows = [list(r) for r in zip(_dq_rows(_dq_new), _dq_rows(_dq_old))]
    for c in range(32):
        p = next(i for i in range(c, 32) if rows[i][0] >> c & 1)
        rows[c], rows[p] = rows[p], rows[c]
        for i in range(32):
            if i != c and rows[i][0] >> c & 1:
                rows[i] = [rows[i][0] ^ rows[c][0], rows[i][1] ^ rows[c][1]]
    masks = [0] * 32
    for i in range(32):
        for j in range(32):
            if rows[i][1] >> j & 1:
                masks[(i - j) % 32] |= 1 << j
    return [(d, m) for d, m in enumerate(masks) if m]


_RECODE = _recode_groups()


def _recode(word):
    out = torch.zeros_like(word)
    for d, m in _RECODE:
        t = word & m
        out ^= ((t << d) | (t >> (32 - d))) & 0xFFFFFFFF
    return out


def _pack_units(codes, sf, gate_up):
    """One expert's matrix (codes uint8 [R, 2048], sf e4m3 [R, 256]) -> [R / 16 units, 35968] uint8.

    A unit is 16 rows x full K. Tile row 8h + g is gate row 8u + g / up row I + 8u + g (gate_up) or row
    16u + 8h + g. K = 64 CHB c + 64 b + 16 t + 4 s + j: chunk c, block b, lane (g, t), MMA step s, element j.
    Chunk c holds codes [b][lane][s] (the word for rows g and g + 8), then scales [lane][b][h]."""
    rows = codes.shape[0]
    units = rows // 16
    dev = codes.device
    if gate_up:
        u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
    else:
        order = torch.arange(rows, device=dev)
    c = codes[order]
    nch = 64 // CHB
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(units, 2, 8, nch, CHB, 4, 4, 4)  # u h g c b t s j
    nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)       # [u c b g t s], (h j)
    word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
    for el, bits in enumerate(_word_bit_positions()):
        for i, b in enumerate(bits):
            word |= ((nib[:, el] >> i) & 1) << b
    word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, nch, 512 * CHB)
    s = sf.view(torch.uint8)[order].reshape(units, 2, 8, nch, CHB, 4).to(torch.int64)  # u h g c b t
    s = s.permute(0, 3, 2, 5, 4, 1)                                                   # u c g t b h
    base = s.amin((2, 3, 4, 5))                                                        # u c
    c5 = s - base[:, :, None, None, None, None]
    if int(c5.max()) > 31:
        raise ValueError("a chunk's block scales span more than 32 E4M3 bytes")
    c5 = c5.reshape(units, nch, 32, 2, 4, 2)                                          # u c lane half b h
    sh = torch.tensor([0, 5, 10], device=dev)[:, None] + 16 * torch.arange(2, device=dev)
    w = (c5[..., :3, :] << sh).sum((4, 5)).to(torch.int32).view(torch.uint8).reshape(units, nch, 256)
    hh = c5[..., 3, 0] | (c5[..., 3, 1] << 8)                                          # u c lane half
    hw = (hh[..., 0] | (hh[..., 1] << 16)).to(torch.int32).view(torch.uint8).reshape(units, nch, 128)
    kw = ((base * 16 + 0x7780) * 0x10001).to(torch.int32).view(torch.uint8).reshape(units, nch * 4)
    hdr = torch.cat((kw, torch.zeros((units, 128 - nch * 4), dtype=torch.uint8, device=dev)), 1)
    return torch.cat((torch.cat((word, w, hw), 2).reshape(units, nch * 4480), hdr), 1)


def _pack_grouped5(codes, sf, gate_up):
    """One expert's matrix (codes uint8 [R, 2048], sf e4m3 [R, 256]) -> [R / 128 row blocks, 287232] uint8, the 5-bit
    scale pack of the lean grid's ring tiles. Rows and the codes' K order as _pack_grouped; each (K step, warp) group's
    scales are 5-bit codes against the group's smallest byte, whose K word sits in the row block's 512 B header
    [ks][warp]. A step holds the 8 warps' 2,048 B of codes, then their 128 B planes of three 10-bit pairs a lane, then
    their 64 B planes of the fourth pair."""
    rows = codes.shape[0]
    units = rows // 16
    dev = codes.device
    if gate_up:
        u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
    else:
        order = torch.arange(rows, device=dev)
    c = codes[order]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(units, 2, 8, 16, 4, 4, 4, 4)     # u h g ks b t s j
    nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)          # [u ks b g t s], (h j)
    word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
    for el, bits in enumerate(_word_bit_positions()):
        for i, b in enumerate(bits):
            word |= ((nib[:, el] >> i) & 1) << b
    word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, 16, 2048)
    s = sf.view(torch.uint8)[order].reshape(units, 2, 8, 16, 4, 4).to(torch.int64)      # u h g ks b t
    s = s.permute(0, 3, 2, 5, 4, 1)                                                     # u ks g t b h
    base = s.amin((2, 3, 4, 5))                                                          # u ks
    c5 = s - base[:, :, None, None, None, None]
    if int(c5.max()) > 31:
        raise ValueError("a K step's block scales span more than 32 E4M3 bytes")
    c5 = c5.reshape(units, 16, 32, 4, 2)                                                # u ks lane b h
    sh = torch.tensor([0, 5, 10], device=dev)[:, None] + 16 * torch.arange(2, device=dev)
    w = (c5[..., :3, :] << sh).sum((3, 4)).to(torch.int32).view(torch.uint8).reshape(units, 16, 128)
    hh = (c5[..., 3, 0] | (c5[..., 3, 1] << 8)).to(torch.int16).view(torch.uint8).reshape(units, 16, 64)
    kw = ((base * 16 + 0x7780) * 0x10001).to(torch.int32)                                # u ks
    nrb = units // 8
    word = word.reshape(nrb, 8, 16, 2048).permute(0, 2, 1, 3).reshape(nrb, 16, 16384)   # rb ks warp
    w = w.reshape(nrb, 8, 16, 128).permute(0, 2, 1, 3).reshape(nrb, 16, 1024)
    hh = hh.reshape(nrb, 8, 16, 64).permute(0, 2, 1, 3).reshape(nrb, 16, 512)
    steps = torch.cat((word, w, hh), 2).reshape(nrb, 16 * 17920)
    hdr = kw.reshape(nrb, 8, 16).permute(0, 2, 1).reshape(nrb, 128).contiguous().view(torch.uint8)  # [ks][warp]
    return torch.cat((steps, hdr), 1)


def _pack_grouped(codes, sf, gate_up):
    """One expert's matrix (codes uint8 [R, 2048], sf e4m3 [R, 256]) -> [R / 16 units, 36864] uint8 for the grouped
    wgmma path. Rows within a unit as in _pack_units. A unit is 16 K steps of 256; a step holds the codes
    [b][lane (g, t)][s], the word of rows g, g + 8 at k = 256 ks + 64 b + 16 t + 4 s + j (the K order of _pack_units,
    which the activations are permuted to), then the scales [lane (g, t)][b][h] of the 16-K blocks 4 b + t."""
    rows = codes.shape[0]
    units = rows // 16
    dev = codes.device
    if gate_up:
        u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
    else:
        order = torch.arange(rows, device=dev)
    c = codes[order]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(units, 2, 8, 16, 4, 4, 4, 4)     # u h g ks b t s j
    nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)          # [u ks b g t s], (h j)
    word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
    for el, bits in enumerate(_word_bit_positions()):
        for i, b in enumerate(bits):
            word |= ((nib[:, el] >> i) & 1) << b
    word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, 16, 2048)
    s = sf.view(torch.uint8)[order].reshape(units, 2, 8, 16, 4, 4)                     # u h g ks b t
    s = s.permute(0, 3, 2, 5, 4, 1).reshape(units, 16, 256)                             # u ks g t b h
    return torch.cat((word, s), 2).reshape(units, 36864)


@triton.jit
def _tickets(ids, local, itab_ptr, pid, G, E: tl.constexpr, TB: tl.constexpr, CAP: tl.constexpr, NP=1,
             PW: tl.constexpr = 1, SPL: tl.constexpr = 0, NAR: tl.constexpr = 0):
    """lean_kernel's item of tickets pid * TB to pid * TB + TB - 1 below G, as int4 (glu << 16 | e, or -1 for an empty
    ticket; tile; rb << 8 | cnt; j0 << 16 | r0). Each phase hands out the tiles of more than 8 routes first (an expert's
    first nw tiles), then the rest, so the grid's last wave holds the shortest items; GEMM1 tickets come first, 64 row
    blocks a tile, then GEMM2's 32."""
    ex = tl.arange(0, E)
    c = tl.histogram(tl.where(local, ids, 0), E) - tl.where(ex == 0, tl.sum((~local).to(tl.int32), axis=0), 0)
    nt = (c + CAP - 1) // CAP
    nw = (c + CAP - 1 - 8) // CAP
    incl = tl.cumsum(nt, 0)
    wincl = tl.cumsum(nw, 0)
    cincl = tl.cumsum(c, 0)
    T = tl.sum(nt, axis=0)
    W = tl.sum(nw, axis=0)
    tk = pid * TB + tl.arange(0, TB)
    glu = tk < T * 64
    w = tl.where(glu, tk, tk - T * 64)
    st = tl.where(glu, w >> 6, w >> 5)
    rb = tl.where(glu, w & 63, w & 31)
    if SPL > 0:
        if NAR:
            Tu = tl.maximum(T - tl.minimum(SPL, (G - 96 * T) // 32), W)
        else:
            Tu = tl.maximum(T - SPL, 0)
        sp = (~glu) & (w >= 32 * Tu)
        w2 = w - 32 * Tu
        st = tl.where(sp, Tu + (w2 >> 6), st)
        rb = tl.where(sp, (w2 >> 1) & 31, rb)
        kh = w2 & 1
    wide = st < W
    q = tl.where(wide, st, st - W)
    e = tl.sum((tl.where(wide[:, None], wincl[None, :], (incl - wincl)[None, :]) <= q[:, None]).to(tl.int32), axis=1)
    oh = ex[None, :] == e[:, None]
    ts = tl.sum(tl.where(oh, (incl - nt)[None, :], 0), axis=1)
    tile = tl.where(wide, ts + q - tl.sum(tl.where(oh, (wincl - nw)[None, :], 0), axis=1),
                    tl.sum(tl.where(oh, incl[None, :], 0), axis=1) - 1)
    j0 = (tile - ts) * CAP
    cn = tl.minimum(tl.sum(tl.where(oh, c[None, :], 0), axis=1) - j0, CAP)
    r0 = tl.sum(tl.where(oh, (cincl - c)[None, :], 0), axis=1) + j0
    m = tk < G
    xv = (glu.to(tl.int32) << 16) | e
    if SPL > 0:
        xv = tl.where(sp, (1 << 20) | (kh << 21) | e, xv)
    tl.store(itab_ptr + tk * 4, tl.where(st < T, xv, -1), mask=m)
    tl.store(itab_ptr + tk * 4 + 1, tile, mask=m)
    tl.store(itab_ptr + tk * 4 + 2, (rb << 8) | cn, mask=m)
    tl.store(itab_ptr + tk * 4 + 3, (j0 << 16) | r0, mask=m)
    # the prefetch's tickets, strided over the programs: pid, pid + NP, ..., so the first wave spreads over all SMs
    tk2 = pid + NP * tl.arange(0, PW)
    glu2 = tk2 < T * 64
    w2 = tl.where(glu2, tk2, tk2 - T * 64)
    st2 = tl.where(glu2, w2 >> 6, w2 >> 5)
    wide2 = st2 < W
    q2 = tl.where(wide2, st2, st2 - W)
    e2 = tl.sum((tl.where(wide2[:, None], wincl[None, :], (incl - wincl)[None, :]) <= q2[:, None]).to(tl.int32), axis=1)
    return tl.where(st2 < T, (glu2.to(tl.int32) << 16) | e2, -1), tl.where(glu2, w2 & 63, w2 & 31), tk2


@triton.jit
def _l2pf(w13_ptr, w2_ptr, xe, rb, tk, FW, PW: tl.constexpr, slot):
    """L2 prefetch of the first PL2_D K steps of the lean grid's step-major row block of every real item among
    tickets tk below FW (w13 row block 64 e + rb for GEMM1, w2 row block 32 e + rb for GEMM2, 294,912 B a block),
    one issue a ticket from the thread whose tid.x is the ticket's slot among the program's PW; nothing waits on it."""
    glu = (xe >> 16) == 1
    off = ((xe & 0xFFFF) * tl.where(glu, 64, 32) + rb).to(tl.int64) * 294912
    a = tl.where(glu, w13_ptr + off, w2_ptr + off)
    ok = ((xe >= 0) & (tk < FW)).to(tl.int32)
    tl.inline_asm_elementwise(
        _PL2_ASM,
        "=r,l,r,r", [a, ok, slot], dtype=tl.int32, is_pure=False,
        pack=1)


@triton.jit
def _prep(ids_ptr, cnt_ptr, lists_ptr, x_ptr, xg_ptr, sync_ptr, itab_ptr, P, G, w13_ptr, w2_ptr, FW,
          E: tl.constexpr, PB: tl.constexpr, K: tl.constexpr, TB: tl.constexpr, CAP: tl.constexpr,
          PW: tl.constexpr, SPL: tl.constexpr = 0):
    """Routing and the expert-grouped activations in one pass, program m per token. A local route i to expert e
    takes position pos = #{j < i: ids[j] == e} of e's list and row prefix(cnt)[e] + pos of the grouped copy,
    which holds token m's row K-permuted within each 64 (position 16 s + (2 t, 2 t + 1, 2 t + 8, 2 t + 9)[j]
    takes k = 16 t + 4 s + j). Program e < E also writes cnt[e]; the grouped path has bs > 32 >= E programs."""
    gdc_wait()
    m = tl.program_id(0)
    j = tl.arange(0, PB)
    ids = tl.load(ids_ptr + j, mask=j < P, other=-1)
    local = (ids >= 0) & (ids < E)
    if m < E:
        tl.store(cnt_ptr + m, tl.sum((ids == m).to(tl.int32), axis=0))
    if m == 0:
        o = tl.arange(0, 128)
        tl.store(sync_ptr + o, tl.zeros([128], dtype=tl.int32), mask=o > 0)
    q = tl.arange(0, K)
    r = q % 16
    src = (q // 64) * 64 + ((r % 8) // 2) * 16 + ((q // 16) % 4) * 4 + (r % 2) + 2 * (r // 8)
    row = tl.load(x_ptr + m.to(tl.int64) * K + src)
    xe, rb, tk = _tickets(ids, local, itab_ptr, m, G, E, TB, CAP, tl.num_programs(0), PW, SPL, 1)
    _l2pf(w13_ptr, w2_ptr, xe, rb, tk, FW, PW, tl.arange(0, PW))
    for s in tl.static_range(8):
        i = m * 8 + s
        e = tl.load(ids_ptr + i)
        if (e >= 0) & (e < E):
            pos = tl.sum(((ids == e) & (j < i)).to(tl.int32), axis=0)
            base = tl.sum((local & (ids < e)).to(tl.int32), axis=0)
            tl.store(lists_ptr + e * P + pos, i)
            tl.store(xg_ptr + (base + pos).to(tl.int64) * K + q, row)


@triton.jit
def _prep_s(ids_ptr, cnt_ptr, lists_ptr, x_ptr, xg_ptr, sync_ptr, itab_ptr, P, G, E: tl.constexpr, PB: tl.constexpr,
            K: tl.constexpr, TB: tl.constexpr, CAP: tl.constexpr, SPL: tl.constexpr = 0):
    """_prep for bs 17 to 32, program i per route, so no program stores more than one row (P >= E programs write
    cnt). It releases the grid at entry; the grid's dependency wait still waits for every store here, so the token's
    row is requested at entry beside the ids, before the routing math, and stored only on a local route."""
    gdc_wait()
    gdc_launch_dependents()
    i = tl.program_id(0)
    j = tl.arange(0, PB)
    ids = tl.load(ids_ptr + j, mask=j < P, other=-1)
    q = tl.arange(0, K)
    r = q % 16
    src = (q // 64) * 64 + ((r % 8) // 2) * 16 + ((q // 16) % 4) * 4 + (r % 2) + 2 * (r // 8)
    row = tl.load(x_ptr + (i // 8).to(tl.int64) * K + src)
    local = (ids >= 0) & (ids < E)
    if i < E:
        tl.store(cnt_ptr + i, tl.sum((ids == i).to(tl.int32), axis=0))
    if i == 0:
        o = tl.arange(0, 128)
        tl.store(sync_ptr + o, tl.zeros([128], dtype=tl.int32), mask=o > 0)
    _tickets(ids, local, itab_ptr, i, G, E, TB, CAP, 1, 1, SPL)
    e = tl.sum(tl.where(j == i, ids, 0), axis=0)
    if (e >= 0) & (e < E):
        pos = tl.sum(((ids == e) & (j < i)).to(tl.int32), axis=0)
        base = tl.sum((local & (ids < e)).to(tl.int32), axis=0)
        tl.store(lists_ptr + e * P + pos, i)
        tl.store(xg_ptr + (base + pos).to(tl.int64) * K + q, row)


def _scale_lut(device):
    """[256] int32: BF16(e4m3(b) * 2^119) in both halves, exact for every byte (NaN stays NaN)."""
    b = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
    v = (b * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return (v | (v << 16)).to(device)


@triton.jit
def _combine(y_ptr, ids_ptr, wt_ptr, nw_ptr, out_ptr, eps, E: tl.constexpr, H: tl.constexpr):
    """Token t's eight route rows loaded as one masked [8, H] block; the inputs GEMM2 does not write are read before
    the dependency wait (build-bf16-largem's batched combine)."""
    t = tl.program_id(0)
    s = tl.arange(0, 8)
    cols = tl.arange(0, H)
    ex = tl.load(ids_ptr + t * 8 + s)
    loc = (ex >= 0) & (ex < E)
    wt = tl.load(wt_ptr + t * 8 + s)
    nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
    gdc_wait()
    y = tl.load(y_ptr + (t * 8 + s).to(tl.int64)[:, None] * H + cols[None, :], mask=loc[:, None], other=0.0)
    y = y * nw[None, :]
    r = tl.rsqrt(tl.sum(y * y, axis=1) / H + eps)
    acc = tl.sum(y * tl.where(loc, r * wt, 0.0)[:, None], axis=0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _combine_r(y_ptr, ids_ptr, wt_ptr, nw_ptr, out_ptr, eps, E: tl.constexpr, H: tl.constexpr, R: tl.constexpr):
    """_combine's math over the token's local route rows R at a time, compacted by rank."""
    t = tl.program_id(0)
    s = tl.arange(0, 8)
    ex = tl.load(ids_ptr + t * 8 + s)
    loc = (ex >= 0) & (ex < E)
    wt = tl.load(wt_ptr + t * 8 + s)
    rank = tl.cumsum(loc.to(tl.int32), axis=0) - 1
    nloc = tl.sum(loc.to(tl.int32), axis=0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
    r = tl.arange(0, R)
    gdc_wait()
    acc = tl.zeros([H], dtype=tl.float32)
    for g in range(0, nloc, R):
        hit = loc[None, :] & (rank[None, :] == (g + r)[:, None])
        slot = tl.sum(tl.where(hit, s[None, :], 0), axis=1)
        w = tl.sum(tl.where(hit, wt[None, :], 0.0), axis=1)
        ok = (g + r) < nloc
        y = tl.load(y_ptr + (t * 8 + slot).to(tl.int64)[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
        y = y * nw[None, :]
        rs = tl.rsqrt(tl.sum(y * y, axis=1) / H + eps)
        acc += tl.sum(y * tl.where(ok, rs * w, 0.0)[:, None], axis=0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


def _positive_normal(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80 == 0) & (b & 0x78 != 0) & (b != 0x7F)).all())


def _fits5(sf, gate_up):
    """True when every 512-K chunk of every 16-row unit (rows in _pack_units' order) spans at most 32 E4M3 bytes:
    _pack_units' groups, whose halves are _pack_grouped5's K-step groups."""
    rows = sf.shape[0]
    dev = sf.device
    if gate_up:
        u = torch.arange(rows // 16, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
    else:
        order = torch.arange(rows, device=dev)
    s = sf.view(torch.uint8)[order].reshape(rows // 16, 16, 8, 32).to(torch.int16)
    return bool(((s.amax((1, 3)) - s.amin((1, 3))) <= 31).all())


def prepare(weights):
    device = weights["w13"].device
    E = LOCAL_COUNT
    table = not all(_positive_normal(weights[k][:E]) and all(_fits5(weights[k][e], k == "w13_sf") for e in range(E))
                    for k in ("w13_sf", "w2_sf"))
    gw13 = torch.stack([_pack_grouped(weights["w13"][e], weights["w13_sf"][e], True) for e in range(E)])
    gw2 = torch.stack([_pack_grouped(weights["w2"][e], weights["w2_sf"][e], False) for e in range(E)])
    # step-major: a row block's K step is one contiguous 18,432 B block of its 8 warps' 2,304 B
    gw13 = gw13.view(E, -1, 8, 16, 2304).permute(0, 1, 3, 2, 4).reshape(E, -1, 36864)
    gw2 = gw2.view(E, -1, 8, 16, 2304).permute(0, 1, 3, 2, 4).reshape(E, -1, 36864)
    state = {
        "table": table, "ext": _build(table), "lut": _scale_lut(device),
        "inter": torch.empty((SKINNY_MAX_M * TOP_K, 4096), dtype=torch.bfloat16, device=device),
        "ybuf": torch.empty((SKINNY_MAX_M * TOP_K, 4096), dtype=torch.float32, device=device),
        "ss": torch.empty((SKINNY_MAX_M * TOP_K,), dtype=torch.float32, device=device),
        "ctr": torch.zeros((2,), dtype=torch.int32, device=device),
        "ybuf1": torch.empty((TOP_K, 4096), dtype=torch.float32, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
        "pl2fw": PL2_W * torch.cuda.get_device_properties(device).multi_processor_count,
        "gw13": gw13, "gw2": gw2, "sync": torch.zeros((128 + 32 * 128,), dtype=torch.int32, device=device),
        "itab": torch.empty((96 * (-(-LEAN_MAX_M * TOP_K // LEAN_CAP) + LOCAL_COUNT), 4), dtype=torch.int32, device=device),
        "gs13": weights["w13_gs"][:E].float().contiguous(), "gs2": weights["w2_gs"][:E].float().contiguous(),
        "nw": weights["post_norm_w"].contiguous(), "E": E, "n13": weights["w13"].shape[1],
    }
    if not table:
        state.update(
            ext_s=_build_small(table),
            w13p=torch.stack([_pack_units(weights["w13"][e], weights["w13_sf"][e], True) for e in range(E)]),
            w2p=torch.stack([_pack_units(weights["w2"][e], weights["w2_sf"][e], False) for e in range(E)]),
            gw13q=torch.stack([_pack_grouped5(weights["w13"][e], weights["w13_sf"][e], True) for e in range(E)]),
            gw2q=torch.stack([_pack_grouped5(weights["w2"][e], weights["w2_sf"][e], False) for e in range(E)]))
    torch.cuda.synchronize()
    return state


def _ks(m):
    return KS[min(b for b in KS if b >= m)]


def _skinny(data, state):
    x = data["hidden_states"]
    out = torch.empty_like(x)
    state["ext"].run(x, data["topk_ids"], data["topk_weights"], state["w13p"], state["w2p"], state["gs13"],
                     state["gs2"], state["lut"], state["nw"], state["inter"], state["ybuf"], state["ss"],
                     out, data["config"]["local_start"], 128 if x.shape[0] == 8 else state["grid"], *_ks(x.shape[0]), PDL, ALIGN)
    return out


def _claim(data, state):
    x = data["hidden_states"]
    out = torch.empty_like(x)
    state["ext"].run_claim(x, data["topk_ids"], data["topk_weights"], state["w13p"], state["w2p"], state["gs13"],
                           state["gs2"], state["lut"], state["nw"], state["inter"], state["ybuf1"], state["ctr"],
                           out, data["config"]["local_start"], state["grid"], PDL)
    return out


def _grouped_cuda(data, state):
    x = data["hidden_states"]
    m, hdim = x.shape
    ids = data["topk_ids"]
    E = state["E"]
    n13 = state["n13"]
    p = m * TOP_K
    lean = m <= LEAN_MAX_M
    maxt = min(p, -(-p // LEAN_CAP) + E) if lean else min(p, -(-p // GTC) + E)
    dev = x.device
    cnt = torch.empty(E, dtype=torch.int32, device=dev)
    lists = torch.empty(E * p, dtype=torch.int32, device=dev)
    xg = torch.empty(p, hdim, dtype=torch.bfloat16, device=dev)
    small = m <= 32 and not state["table"]
    spl = 32 < m <= 128
    prep, programs = (_prep_s, p) if small else (_prep, m)
    g = (96 * maxt + (32 * 1 if small else 0)) if lean else 0
    pf = dict(SPL=1) if small else dict(w13_ptr=state["gw13"], w2_ptr=state["gw2"], FW=state["pl2fw"] if lean else 0,
                                 PW=triton.next_power_of_2(-(-state["pl2fw"] // m)), SPL=1 if spl else 0)
    prep[(programs,)](ids, cnt, lists, x, xg, state["sync"], state["itab"], p, g, E=E, PB=triton.next_power_of_2(p), K=hdim,
                      TB=triton.next_power_of_2(max(1, -(-g // programs))), CAP=LEAN_CAP, num_warps=8 if m > 32 else 4, launch_pdl=PDL,
                      **pf)
    inter = torch.empty(p, n13 // 2, dtype=torch.bfloat16, device=dev)
    y = torch.empty(p, hdim, dtype=torch.float32, device=dev)
    ext = state["ext"]
    if small:
        state["ext_s"].grouped_small(state["gw13"], state["gw2"], state["gw13q"], state["gw2q"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg, inter, y, state["sync"], state["itab"], p, maxt)
    else:
        ext.grouped(state["gw13"], state["gw2"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg, inter, y, state["sync"], state["itab"], p, maxt, lean, spl)
    out = torch.empty(m, hdim, dtype=torch.bfloat16, device=dev)
    if m > 132:
        _combine_r[(m,)](y, ids, data["topk_weights"], state["nw"], out, POST_NORM_EPS, E=E, H=hdim, R=4,
                         num_warps=8, launch_pdl=True)
    else:
        _combine[(m,)](y, ids, data["topk_weights"], state["nw"], out, POST_NORM_EPS, E=E, H=hdim, num_warps=8,
                       launch_pdl=True)
    return out


def kernel_fn(data, state):
    if state["table"]:
        return _grouped_cuda(data, state)
    if data["config"]["bs"] <= CLAIM_MAX_M:
        return _claim(data, state)
    if data["config"]["bs"] <= SKINNY_MAX_M:
        return _skinny(data, state)
    return _grouped_cuda(data, state)
