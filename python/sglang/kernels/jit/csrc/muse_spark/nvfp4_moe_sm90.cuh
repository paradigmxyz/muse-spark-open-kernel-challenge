/**
 * \brief Routed NVFP4 experts for Muse Spark on Hopper (SM90): the gate/up GEMM with SiLU and the
 * down GEMM, in place of the Marlin W4A16 sequence (align, GEMM, SiLU, GEMM).
 *
 * The experts stay packed (E2M1 codes, one E4M3 scale per 16 values) in a layout whose 16-byte lane
 * records are the A fragments of four k16 MMA steps (see pack_nvfp4_experts_sm90 in
 * kernels/ops/moe/muse_spark_nvfp4_moe_sm90.py). One persistent CTA per SM streams the weights of
 * the experts that have tokens through a shared-memory ring with TMA bulk copies; consumer
 * warpgroups decode them into registers and run wgmma against the pass's activations.
 *
 * The sums are Marlin's, bit for bit. The tensor core truncates every accumulation, so a sum's low
 * bits depend on which products share an MMA step and which steps share an accumulator. As in
 * Marlin's launch for these shapes (gemm/marlin_moe/marlin_template.h, 64 x 128 tiles on 128
 * threads): an MMA step is one 16-wide K block; the blocks of even and of odd index run in
 * increasing K on two accumulators, whose FP32 sums are added; and where two of Marlin's thread
 * blocks share a column, the column's K range is cut and the pieces are added from the last to the
 * first (cut_mask). The sum is rounded to BF16 and multiplied by the BF16 global scale, and
 * SiLU(gate) * up is taken in FP32 and rounded to BF16.
 *
 * Marlin's row blocks follow its sort kernel, which orders an expert's routes differently on every
 * call. With more than one row block for an expert, Marlin's own output changes from call to call;
 * this kernel then gives the output for the routes in increasing order.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace muse_spark_nvfp4_moe {

constexpr int KDIM = 4096;    // K of both GEMMs: the expert hidden size and the intermediate size
constexpr int NCW = 8;        // routing slices (warps 0..7 rank the routes)
constexpr int PLAN_NCW = 32;  // routing slices of moe_plan: all 32 warps of its CTA rank routes
constexpr int MAXE = 32;      // local experts handled
constexpr int TOPK = 8;       // routes per token

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}" ::"r"(smem_u32(bar)) : "memory");
}

// mbar_arrive whose address depends on dep (always 0): it cannot issue before the loads that produced
// dep return. ptxas places a plain arrive right behind the last load of a stage, before that load's
// data is back, and a refill of the stage from L2 can then overwrite it under the load.
__device__ __forceinline__ void mbar_arrive_after(uint64_t* bar, uint32_t dep) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}" ::"r"(smem_u32(bar) + dep) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n"
      " mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void bulk_g2s(char* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void
mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Eight packed E2M1 values -> the four bf16x2 A registers, each value times 2^-126, in 8 integer ops.
// Register 3's fields sit where one wide multiply places them: x is its 8 bits, and x * kw with
// kw = 2^29 + 2^24 + 2^2 puts x << 2 (the signs, 13 -> 15) in the low word and x >> 3 (the exponents,
// 11,10 -> 8,7) plus x >> 8 (the mantissas, 14 -> 6) in the high word. x's low 10 bits are zero and
// the three copies never overlap, so the sums are ors. kw must be opaque to the compiler (from a
// kernel argument), or the multiply turns back into shifts.
__device__ __forceinline__ void fp4x8(uint32_t q, uint32_t kw, uint32_t (&r)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  r[0] = q & M;
  r[1] = (q << 3) & M;
  r[2] = (q << 6) & M;
  uint32_t lo, hi;  // explicit mul.wide: from C++, ptxas adds a zero to the high word
  asm("{\n\t.reg .u64 t;\n\tmul.wide.u32 t, %2, %3;\n\tmov.b64 {%0, %1}, t;\n\t}"
      : "=r"(lo), "=r"(hi)
      : "r"(q & 0x6C006C00u), "r"(kw));
  r[3] = (lo | hi) & M;
}

// a * {s.lo, s.lo} and a * {s.hi, s.hi}: ptxas folds the broadcast into the multiply's operand.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 b = __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s));
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), b);
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 b = __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s));
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), b);
  return *reinterpret_cast<uint32_t*>(&r);
}

// The block scales of two MMA steps A and B, bytes [A lo-row, B lo-row, A hi-row, B hi-row] (see
// _pack_scales) -> bf16x2 {lo-row, hi-row} of scale * 2^64 for A and for B. A byte b moved to
// b << 4 is the bf16 of scale * 2^-120, subnormal scales included. FS (every block scale is a normal
// E4M3, checked when packing): adding 184 to the exponent field makes that scale * 2^64; the exact
// path multiplies by 2^120 and 2^64 instead.
template <bool FS>
__device__ __forceinline__ void scale_pair(uint32_t sc, uint32_t& sa, uint32_t& sb) {
  const uint32_t a = (sc & 0x007F007Fu) << 4, b = (sc & 0x7F007F00u) >> 4;
  if (FS) {
    sa = a + 0x5C005C00u;
    sb = b + 0x5C005C00u;
  } else {
    sa = bmul2(bmul2(a, 0x7B807B80u), 0x5F805F80u);
    sb = bmul2(bmul2(b, 0x7B807B80u), 0x5F805F80u);
  }
}

struct Routing {
  int* cnt;     // [MAXE]
  int* off;     // [MAXE + 1]
  int* act;     // [MAXE]
  int* routes;  // [M * 8], each expert's routes in increasing order
  int n_act;
};

__host__ __device__ constexpr int routing_ints(int M, int ncw = NCW) {
  return 3 * MAXE + 2 + 1 + ncw * MAXE + 16 * M;
}

// Every CTA builds the same routing tables from topk_ids. Each expert's routes are in increasing
// route order, so every CTA and both GEMMs agree on the passes: warp w ranks the routes of its
// slice with __match_any_sync, and slices go in warp order.
// NT = 0: every thread of the block takes part; otherwise the first NT threads of the warps that call it
// (named barrier 3), so that one warp can work apart meanwhile. Its work sits in threads < M * 8.
template <int NT = 0>
__device__ __forceinline__ void routing_sync() {
  if (NT == 0)
    __syncthreads();
  else
    asm volatile("bar.sync 3, %0;" ::"n"(NT) : "memory");
}

// GM: the tables are in global memory (moe_plan). The slices' counters then stay in shared memory
// (scnt, NS * MAXE ints) and both passes read the expert ids from topk_ids, AHEAD steps of 32
// routes at once, so that their global loads wait together.
template <int NT = 0, int NS = NCW, bool GM = false>
__device__ __forceinline__ void build_routing(
    int* smem,
    const int* __restrict__ topk_ids,
    int M,
    int local_start,
    int n_local,
    Routing& rt,
    int* scnt = nullptr) {
  int* cnt = smem;
  int* off = cnt + MAXE;
  int* act = off + MAXE + 1;
  int* meta = act + MAXE;
  int* wcnt = GM ? scnt : meta + 1;
  int* eid = meta + 1 + NS * MAXE;
  int* routes = eid + M * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int R = M * 8;
  constexpr int AHEAD = GM ? 4 : 1;
  auto local_id = [&](int i) {
    const int e = topk_ids[i] - local_start;
    return static_cast<unsigned>(e) < static_cast<unsigned>(n_local) ? e : -1;
  };
  for (int i = tid; i < NS * n_local; i += blockDim.x)
    wcnt[i] = 0;
  if constexpr (!GM)
    for (int i = tid; i < R; i += blockDim.x)
      eid[i] = local_id(i);
  routing_sync<NT>();
  const int per = (R + NS - 1) / NS;
  const int beg = warp < NS ? min(R, warp * per) : R, end = min(R, beg + per);
  auto slice_ids = [&](int i0, int* e) {
#pragma unroll
    for (int s = 0; s < AHEAD; ++s) {
      const int i = i0 + 32 * s + lane;
      if constexpr (GM)
        e[s] = i < end ? local_id(i) : -1;
      else
        e[s] = i < end ? eid[i] : -1;
    }
  };
  for (int i0 = beg; i0 < end; i0 += 32 * AHEAD) {
    int e[AHEAD];
    slice_ids(i0, e);
#pragma unroll
    for (int s = 0; s < AHEAD; ++s) {
      const unsigned peers = __match_any_sync(0xffffffffu, e[s]);
      if (e[s] >= 0 && lane == __ffs(peers) - 1) wcnt[warp * n_local + e[s]] += __popc(peers);
      __syncwarp();
    }
  }
  routing_sync<NT>();
  if (tid < 32) {
    int c = 0;
    if (tid < n_local)
      for (int w = 0; w < NS; ++w)
        c += wcnt[w * n_local + tid];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    const unsigned has = __ballot_sync(0xffffffffu, tid < n_local && c > 0);
    if (tid < n_local) {
      cnt[tid] = c;
      off[tid] = incl - c;
      int b = incl - c;
      for (int w = 0; w < NS; ++w) {
        const int cw = wcnt[w * n_local + tid];
        wcnt[w * n_local + tid] = b;
        b += cw;
      }
      if (c > 0) act[__popc(has & ((1u << tid) - 1))] = tid;
    }
    if (tid == n_local - 1) off[n_local] = incl;
    if (tid == 0) meta[0] = __popc(has);
  }
  routing_sync<NT>();
  for (int i0 = beg; i0 < end; i0 += 32 * AHEAD) {
    int e[AHEAD];
    slice_ids(i0, e);
#pragma unroll
    for (int s = 0; s < AHEAD; ++s) {
      const int i = i0 + 32 * s + lane;
      const unsigned peers = __match_any_sync(0xffffffffu, e[s]);
      if (e[s] >= 0) routes[wcnt[warp * n_local + e[s]] + __popc(peers & ((1u << lane) - 1))] = i;
      __syncwarp();
      if (e[s] >= 0 && lane == __ffs(peers) - 1) wcnt[warp * n_local + e[s]] += __popc(peers);
      __syncwarp();
    }
  }
  routing_sync<NT>();
  rt.cnt = cnt;
  rt.off = off;
  rt.act = act;
  rt.routes = routes;
  rt.n_act = meta[0];
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void spin_until(const int* p, int target) {
  while (ld_acquire(p) < target)
    __nanosleep(128);
}

__device__ __forceinline__ int ld_acquire_cta_shared(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_cta_shared(int* p, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}

// A unit is 256 weight rows (16 tiles) of one expert against one pass of its tokens (up to 32, or 64).
// Consumer warpgroups each own 64 rows (an m64 tile) and run RS-wgmma: the decoded FP4 weights are
// the A operand, in registers; the pass's activations are the B operand, in shared memory. K streams
// in stages of WKS, each three bulk copies: the 16 tiles' weights, their scales, and the pass's
// activation tile, which sits in global memory already in wgmma's layout (K-major with the 128-byte
// swizzle, K permuted inside each 64-wide chunk the way the weight lanes hold it). gemm1 gathers its
// tiles from x at its start and writes gemm2's in its epilogue. CTAs take units from a global counter.
// Two forms, by TT, the 16-row tiles per consumer warp. TT = 1 (up to 32 tokens): 16 consumer warps
// (four warpgroups), the producer and the release warp, 96 registers each; ptxas serializes the
// wgmmas there (C7512), which costs little on such small passes. TT = 2 (larger batches): 8 consumer
// warps (two warpgroups) with two tiles each, and a third warpgroup (producer, release warp, two idle
// warps) that gives its registers to the consumers (setmaxnreg), which ptxas then needs to pipeline
// the wgmmas (it serializes them below ~232 registers).
// UT: the 16-row tiles of a unit, 16 (256 rows) or 8 (128 rows: a third form, for the passes of 96
// tokens of a planned launch without cuts, one tile per warp on 8 consumer warps with the registers
// of the TT = 2 form; the same weights then meet three times the tokens of a 32-token pass).
__host__ __device__ constexpr int wg_cw(int tt, int ut) {
  return ut / tt;
}  // consumer warps
__host__ __device__ constexpr int wg_nth(int tt, int ut) {
  return (ut / tt + (ut / tt == 8 ? 4 : 2)) * 32;
}
constexpr int WREG_C = 232, WREG_P = 40;  // 8 consumer warps: registers per consumer and per other thread
static_assert(8 * WREG_C + 4 * WREG_P == (65536 / wg_nth(2, 16)) / 8 * 8 * (8 + 4), "the pool at launch");
constexpr int WREL = 64;          // the release queue's slots
constexpr int WCH = 4;            // 64-wide chunks per stage
constexpr int WKS = 64 * WCH;     // K per stage
constexpr int WNST = KDIM / WKS;  // stages per unit
constexpr int WSTAGES = 3;
constexpr int WNMAX = 32;  // tokens per wgmma: m64n32k16 is the one shape (ptxas serializes
                           // all of a kernel's wgmmas when it holds two)
constexpr int WACC = 48;   // accumulators a tile and chain at most (m64n96k16)
// A stage's weights (ut tiles x WCH chunks) and their scales (per tile and chunk, 8 row pairs x 8 bytes)
__host__ __device__ constexpr int ww_bytes(int ut) {
  return ut * WCH * 512;
}
__host__ __device__ constexpr int ws_bytes(int ut) {
  return ut * WCH * 64;
}
// A pass is NB blocks of 32 tokens, padded: 32 tokens, or 96 in a launch without cuts that moe_plan
// plans, where an expert has many passes and each one re-reads the expert's weights.
__host__ __device__ constexpr int wb_bytes(int nb) {
  return nb * WNMAX * WKS * 2;
}  // a stage's activations
// 52 or 66 KB, a multiple of 1 KB (the tile's swizzle)
__host__ __device__ constexpr int wstage(int nb, int ut) {
  return ww_bytes(ut) + ws_bytes(ut) + wb_bytes(nb);
}
constexpr int MAXP = 192;             // passes of a launch planned in shared memory (pass_bound)
constexpr int MAXCUT = 16;            // cuts in one column while Marlin's stripes are 4 K tiles or more
constexpr int WG_MAX_M = 512;         // tokens of a launch planned in shared memory
constexpr int WG_PLAN_MAX_M = 16384;  // tokens of a launch planned by moe_plan

// Cross-CTA counters of one launch; CTA 0 zeroes them at the end, for the next launch or graph replay.
struct Work {
  int wnext;         // the next unit
  int xg_ready;      // CTAs done gathering gemm1's activation tiles
  int ndone;         // CTAs that no longer touch the counters
  int done1p[MAXP];  // gemm1 units finished, per pass (a planned launch has more: plan_ints)
};

struct WgSmem {
  char* ring;
  uint64_t* full;
  uint64_t* empty;
  int* uq;   // [4]: the units the producer took, in order (>= U ends)
  int* pas;  // [5][MAXP]: expert, first route, tokens, first activation row, Marlin row block;
             // then the count and Marlin's K tiles per thread block for each GEMM (0: no cuts)
  int* rel;  // [WREL + 1]: passes whose gemm1 unit the consumers finished; rel[WREL] = how many
  int* routing;
};

__device__ __forceinline__ WgSmem carve_wg(char* base, int nb, int ut) {
  WgSmem s;
  s.ring = base;
  s.full = reinterpret_cast<uint64_t*>(base + WSTAGES * wstage(nb, ut));
  s.empty = s.full + WSTAGES;
  s.uq = reinterpret_cast<int*>(s.empty + WSTAGES);
  s.pas = s.uq + 4;
  s.rel = s.pas + 5 * MAXP + 3;
  s.routing = s.rel + WREL + 1;
  return s;
}

// The routing tables the units read (count, offset, active list, routes); build_routing's scratch
// lives in the ring until the passes are built.
__host__ __device__ constexpr int wg_routing_ints(int M) {
  return 3 * MAXE + 1 + 8 * M;
}
static_assert(routing_ints(512) * 4 <= WSTAGES * wstage(1, 16), "the routing's scratch fits the ring");

constexpr size_t wg_smem_bytes(int M, int nb, int ut) {
  return (size_t)WSTAGES * wstage(nb, ut) + 2 * WSTAGES * 8 + (4 + 5 * MAXP + 3 + WREL + 1) * 4 +
         (size_t)wg_routing_ints(M) * 4;
}

// Byte offset of activation (row n, K index k) in a pass's tile of npad rows: stage k / WKS, then
// its WCH 64-wide chunks, each npad rows of 128 bytes with the 128-byte swizzle. MMA step j of a
// chunk takes the chunk's K 16j .. 16j + 15.
__device__ __forceinline__ uint32_t btile_off(int n, int k, int npad) {
  const int kk = k & 63;
  return (uint32_t)(k / WKS) * (npad * WKS * 2) + ((k >> 6) % WCH) * (npad * 128) + n * 128 +
         ((((kk >> 3) ^ (n & 7)) << 4) | ((kk & 7) << 1));
}

__device__ __forceinline__ uint64_t wdesc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
// wgmma reads its A registers and writes its accumulators asynchronously: these empty asm
// statements keep the compiler from reusing or reading those registers before the wait that
// retires the wgmma.
__device__ __forceinline__ void reg_fence(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("" : "+r"(a[i][j])::"memory");
}
template <int N>
__device__ __forceinline__ void acc_fence(float (&d)[WACC]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}

// D (64 x 32, FP32) += A (64 x 16, the decoded weights in registers) B^T (B: 32 x 16 activations in
// shared memory). The kernel's one wgmma shape: ptxas serializes every wgmma of a kernel that holds two.
__device__ __forceinline__ void wg_n32(float (&d)[WACC], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

// The same against 96 tokens (a launch of 96-token passes holds this shape only).
__device__ __forceinline__ void wg_n96(float (&d)[WACC], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, "
      "{%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

// One 64-wide chunk of a lane's tile: four words -> the A registers of four k16 steps. Step j is the
// chunk's j-th 16-wide K block, one NVFP4 scale block per row: s01 and s23 hold the steps' scales.
template <bool FS>
__device__ __forceinline__ void decode_chunk(uint4 wv, uint32_t s01, uint32_t s23, uint32_t kw, uint32_t (&a)[4][4]) {
  uint32_t s[4];
  scale_pair<FS>(s01, s[0], s[1]);
  scale_pair<FS>(s23, s[2], s[3]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t r[4];
    fp4x8((&wv.x)[j], kw, r);
    a[j][0] = bmul2_lo(r[0], s[j]);
    a[j][1] = bmul2_hi(r[1], s[j]);
    a[j][2] = bmul2_lo(r[2], s[j]);
    a[j][3] = bmul2_hi(r[3], s[j]);
  }
}

// Passes of a launch at most. A pass is up to pt routes of one row block: with 32, a block of 48 or 64
// takes two, and an expert's last block up to two more.
__host__ __device__ constexpr int pass_bound(int M, int block, int n_local, int pt) {
  return M * TOPK / (block / ((block + pt - 1) / pt)) + 2 * n_local;
}

// A planned launch's tables, in global memory: its routing no longer fits the shared memory of a
// CTA, so moe_plan builds them once and every CTA of moe_wgf reads them. With MP = pass_bound:
// [PLAN_HEAD: passes, Marlin's stripe for each GEMM][5 x MP: the pass table][4 + MP: Work]
// [8 M: the pass of each route position][routing_ints(M, PLAN_NCW): build_routing's tables].
constexpr int PLAN_HEAD = 8;
__host__ __device__ constexpr int plan_work_at(int MP) {
  return PLAN_HEAD + 5 * MP;
}
__host__ __device__ constexpr int plan_pass_of_at(int MP) {
  return plan_work_at(MP) + 4 + MP;
}
__host__ __device__ constexpr int plan_routing_at(int M, int MP) {
  return plan_pass_of_at(MP) + 8 * M;
}
__host__ __device__ constexpr int plan_ints(int M, int MP) {
  return plan_routing_at(M, MP) + routing_ints(M, PLAN_NCW);
}

// moe_plan's routing tables at base (build_routing's, with PLAN_NCW slices), without building them.
__device__ __forceinline__ Routing routing_at(int* base, int M) {
  Routing rt;
  rt.cnt = base;
  rt.off = rt.cnt + MAXE;
  rt.act = rt.off + MAXE + 1;
  rt.routes = rt.act + MAXE + 1 + PLAN_NCW * MAXE + M * 8;
  rt.n_act = 0;
  return rt;
}

// The passes, experts with the most tokens first (costly units start early); warp 0, a lane an
// expert. Marlin's row blocks are mblock routes of one expert, numbered in expert order: a pass
// stays inside one block, whose number sets where Marlin cuts its columns. Every lane returns the
// launch's passes and row blocks.
__device__ __forceinline__ void build_passes(
    const Routing& rt,
    int n_local,
    int mblock,
    int pt,
    int* pe,
    int* pt0,
    int* pn,
    int* prow,
    int* pblk,
    int& passes,
    int& blocks) {
  const int e = threadIdx.x & 31, c = e < n_local ? rt.cnt[e] : 0;  // lanes past n_local hold no tokens
  int blk0 = 0, nblk = (c + mblock - 1) / mblock;
#pragma unroll
  for (int f = 0; f < 32; ++f) {
    const int nf = __shfl_sync(0xffffffffu, nblk, f);
    if (f < e) blk0 += nf;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    nblk += __shfl_xor_sync(0xffffffffu, nblk, d);
  auto pass_len = [&](int r) { return min(min(pt, c - r), mblock - r % mblock); };
  int npass = 0;
  for (int r = 0; r < c; r += pass_len(r))
    ++npass;
  int rank = 0;  // among experts with tokens, by count descending, then id
#pragma unroll
  for (int f = 0; f < 32; ++f) {
    const int cf = __shfl_sync(0xffffffffu, c, f);
    rank += cf > c || (cf == c && f < e);
  }
  int incl = 0;  // passes of the experts ranked before this one
#pragma unroll
  for (int f = 0; f < 32; ++f) {
    const int nf = __shfl_sync(0xffffffffu, npass, f), rf = __shfl_sync(0xffffffffu, rank, f);
    if (rf < rank) incl += nf;
  }
  for (int r = 0, i = incl; r < c; ++i) {
    const int len = pass_len(r);
    pe[i] = e;
    pt0[i] = rt.off[e] + r;
    pn[i] = len;
    prow[i] = i * pt;
    pblk[i] = blk0 + r / mblock;
    r += len;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    npass += __shfl_xor_sync(0xffffffffu, npass, d);
  passes = npass;
  blocks = nblk;
}

// Marlin's stripe: 64 K tiles x N tiles x row blocks over its grid, rounded up (0: no cuts).
__host__ __device__ constexpr int marlin_stripe(int n_tiles, int blocks, int grid) {
  return grid > 0 ? (64 * n_tiles * blocks + grid - 1) / grid : 0;
}

// Marlin gives each of its thread blocks `iters` consecutive K tiles of the columns laid end to end
// (a column: 64 K tiles of 64), so it cuts column col before tile t where 64 col + t is a multiple
// of iters, and it adds the pieces' FP32 sums from the last to the first. Bit t of the mask: a cut.
__device__ __forceinline__ uint64_t cut_mask(int col, int iters) {
  uint64_t m = 0;
  if (iters > 0)
    for (int t = iters - (col * 64) % iters; t < 64; t += iters)
      m |= 1ull << t;
  return m;
}

// The finished pieces of a unit's columns, per tile and row half (MMA rows g: accumulators 4i and
// 4i + 1 of n8 block i; rows g + 8: 4i + 2 and 4i + 3), NH accumulators a half.
template <int TT, int NH>
struct Pieces {
  float sum[TT][2][MAXCUT][NH];
  int n[TT][2];
};

// The piece that ends before chunk t: its two chains' sums, added; the chains start again.
template <int TT, int NH, int NA>
__device__ __forceinline__ void
pieces_cut(Pieces<TT, NH>& pc, const uint64_t (&cut)[TT][2], int t, float (&acc)[TT][WACC], float (&odd)[TT][NA]) {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if ((cut[tt][h] >> t) & 1) {
        float* sum = pc.sum[tt][h][pc.n[tt][h]++];
#pragma unroll
        for (int j = 0; j < NH; ++j) {
          const int i = 4 * (j >> 1) + 2 * h + (j & 1);
          sum[j] = acc[tt][i] + odd[tt][i];
          acc[tt][i] = 0.f;
          odd[tt][i] = 0.f;
        }
      }
}

// A column's sum into acc: the last piece, then each earlier piece plus the running sum.
template <int TT, int NH, int NA>
__device__ __forceinline__ void
pieces_sum(const Pieces<TT, NH>& pc, float (&acc)[TT][WACC], const float (&odd)[TT][NA]) {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < NH; ++j) {
        const int i = 4 * (j >> 1) + 2 * h + (j & 1);
        float sum = acc[tt][i] + odd[tt][i];
        for (int k = pc.n[tt][h] - 1; k >= 0; --k)
          sum = pc.sum[tt][h][k][j] + sum;
        acc[tt][i] = sum;
      }
}

// The pointers a unit's epilogue writes through.
struct WgOut {
  const __nv_bfloat16* gs1;
  const __nv_bfloat16* gs2;
  const int* routes;
  char* inter2;
  __nv_bfloat16* y;
};

// A unit's epilogue for one 16-row tile and the pass's tokens n0 .. n0 + 31, from accumulators in the
// m16n8 layout (n8 block i: rows g and g + 8, tokens n0 + 8i + 2t and n0 + 8i + 2t + 1). npad: the
// rows of the pass's activation tile.
template <int MODE>
__device__ __forceinline__ void wg_epilogue(
    const float* acc, int tile, int lane, int e, int cnt, int r0, int row, const WgOut& o, int nv, int n0, int npad) {
  constexpr int NV = 4;  // n8 blocks: the path's nv of them hold tokens
  const int g = lane >> 2, tl = lane & 3;
  const __nv_bfloat16 gsb = (MODE == 1 ? o.gs1 : o.gs2)[e];
  const int T = tile;  // the 16-row tile among the expert's rows
  if (MODE == 1) {     // SiLU(gate) * up into gemm2's activation tile; MMA rows g are gate, g + 8 up
    char* bd = o.inter2 + (size_t)row * 8192;
    const int kidx = T * 8 + g;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      if (i >= nv) break;
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int n = n0 + 8 * i + 2 * tl + v;
        if (n < cnt) {
          const float gt = __bfloat162float(__hmul(__float2bfloat16(acc[4 * i + v]), gsb));
          const float up = __bfloat162float(__hmul(__float2bfloat16(acc[4 * i + 2 + v]), gsb));
          *reinterpret_cast<__nv_bfloat16*>(bd + btile_off(n, kidx, npad)) =
              __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
        }
      }
    }
  } else {  // the expert output, one row per route (token * 8 + slot)
    const int n_lo = T * 16 + g, n_hi = n_lo + 8;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      if (i >= nv) break;
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int n = n0 + 8 * i + 2 * tl + v;
        if (n < cnt) {
          __nv_bfloat16* y = o.y + (size_t)o.routes[r0 + n] * KDIM;
          y[n_lo] = __hmul(__float2bfloat16(acc[4 * i + v]), gsb);
          y[n_hi] = __hmul(__float2bfloat16(acc[4 * i + 2 + v]), gsb);
        }
      }
    }
  }
}

// A consumer warp's TT tiles of a unit: t0 = 4 wg + q (warp q of warpgroup wg supplies rows 16q.. of
// the warpgroup's m64 block wg) and, at TT = 2, t0 + 8 (the same rows of block wg + 2). Both tiles
// meet the same activations, so a pass's B operand is read once for both.

// A stage's weights and scales for the warp's two tiles. The four lanes of a row pair share its
// scales: two words per chunk, steps 0-1 and 2-3.
template <int TT, int UT>
__device__ __forceinline__ void
load_tiles(const char* stg, int t0, int lane, uint4 (&w)[TT][WCH], uint32_t (&sc)[TT][2 * WCH]) {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt) {
    const int t = t0 + 8 * tt;
#pragma unroll
    for (int c = 0; c < WCH; ++c)
      w[tt][c] = *reinterpret_cast<const uint4*>(stg + (t * WCH + c) * 512 + lane * 16);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(stg + ww_bytes(UT) + t * (WCH * 64) + (lane >> 2) * 8);
#pragma unroll
    for (int c = 0; c < WCH; ++c) {
      sc[tt][2 * c] = sp[16 * c];
      sc[tt][2 * c + 1] = sp[16 * c + 1];
    }
  }
}

// One unit on RS-wgmma m64n(8NV)k16: NV = 4 for a pass of 32 tokens, 12 for one of 96. 16 stages of WCH
// chunks; each chunk's wgmmas (four per tile) are a group, and a stage goes back to the producer once
// its groups are done (one chunk late). A chunk's steps 0 and 2 accumulate in acc and its steps 1 and
// 3 in odd: Marlin's two chains (see the top of the file). acc returns the sum. Returns the stage count.
// CUT: the chains are cut where Marlin cuts them. A cut writes the accumulators between two
// wgmmas, and ptxas then serializes every wgmma of the kernel (C7513): only the TT = 1 kernel,
// whose wgmmas are serialized anyway, takes cuts here; at TT = 2 a unit with cuts runs on sm_unit.
template <int TT, int NV, bool FS, bool CUT, int UT>
__device__ __forceinline__ int wg_unit(
    const WgSmem& sm,
    int t0,
    int lane,
    uint32_t kw,
    int it,
    const uint64_t (&cut)[TT][2],
    float (&acc)[TT][WACC],
    uint32_t (&a0)[TT][4][4],
    uint32_t (&a1)[TT][4][4]) {
  static_assert(!CUT || NV == 4, "cuts run on 32-token passes");
  constexpr int NPAD = 8 * NV;                        // the tile's rows
  constexpr int WB_AT = ww_bytes(UT) + ws_bytes(UT);  // the activation tile in a stage
  float odd[TT][WACC];
  Pieces<TT, CUT ? 2 * NV : 1> pc;
  uint64_t cuts = 0;
#pragma unroll
  for (int tt = 0; tt < TT; ++tt) {
#pragma unroll
    for (int i = 0; i < 4 * NV; ++i) {
      acc[tt][i] = 0.f;
      odd[tt][i] = 0.f;
    }
    if constexpr (CUT) {
      pc.n[tt][0] = pc.n[tt][1] = 0;
      cuts |= cut[tt][0] | cut[tt][1];
    }
  }
  int pend = -1;
  int s = it % WSTAGES, ph = (it / WSTAGES) & 1;
  for (int st = 0; st < WNST; ++st, ++it) {
    if (st > 0) mbar_wait(&sm.full[s], ph);
    const char* stg = sm.ring + s * wstage(NV / 4, UT);
    uint4 w[TT][WCH];
    uint32_t sc[TT][2 * WCH];
    load_tiles<TT, UT>(stg, t0, lane, w, sc);
    const uint64_t bdesc = wdesc(smem_u32(stg + WB_AT));
#pragma unroll
    for (int c = 0; c < WCH; ++c) {
      if constexpr (CUT) {
        if ((cuts >> (st * WCH + c)) & 1) {
          wg_wait<0>();
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) {
            acc_fence<4 * NV>(acc[tt]);
            acc_fence<4 * NV>(odd[tt]);
          }
          pieces_cut<TT, 2 * NV, WACC>(pc, cut, st * WCH + c, acc, odd);
        }
      }
      uint32_t (&a)[TT][4][4] = (c & 1) ? a1 : a0;
      wg_wait<1>();  // the group that last read these registers is done (a no-op on a unit's first two)
#pragma unroll
      for (int tt = 0; tt < TT; ++tt)
        reg_fence(a[tt]);
      if (c == 1) {
        if (st > 0 && lane == 0) mbar_arrive(&sm.empty[pend]);  // every group of the previous stage is done
        pend = s;
      }
#pragma unroll
      for (int tt = 0; tt < TT; ++tt)
        decode_chunk<FS>(w[tt][c], sc[tt][2 * c], sc[tt][2 * c + 1], kw, a[tt]);
      // the descriptors are ready before the fence: ptxas serializes every wgmma when a non-wgmma
      // instruction writes one's inputs inside the pipeline stage. A descriptor's address field is the
      // shared address / 16, far from overflowing into the next field: each is the stage's first plus
      // a constant.
      uint64_t dsc[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // (with 16 consumer warps from the address each time, which keeps the kernel within 96 registers)
        dsc[j] = UT / TT == 16 ? wdesc(smem_u32(stg + WB_AT) + c * (NPAD * 128) + 32 * j)
                               : bdesc + (uint64_t)((c * (NPAD * 128) + 32 * j) >> 4);
        asm volatile("" : "+l"(dsc[j]));
      }
      wg_fence();
#pragma unroll
      for (int tt = 0; tt < TT; ++tt)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (NV == 12)
            wg_n96((j & 1) ? odd[tt] : acc[tt], a[tt][j], dsc[j]);
          else
            wg_n32((j & 1) ? odd[tt] : acc[tt], a[tt][j], dsc[j]);
        }
      wg_commit();
    }
    if (++s == WSTAGES) {
      s = 0;
      ph ^= 1;
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int tt = 0; tt < TT; ++tt) {
    reg_fence(a0[tt]);
    reg_fence(a1[tt]);
    acc_fence<4 * NV>(acc[tt]);
    acc_fence<4 * NV>(odd[tt]);
    if constexpr (!CUT) {
#pragma unroll
      for (int i = 0; i < 4 * NV; ++i)
        acc[tt][i] += odd[tt][i];
    }
  }
  if constexpr (CUT) pieces_sum<TT, 2 * NV, WACC>(pc, acc, odd);
  if (lane == 0) mbar_arrive(&sm.empty[pend]);
  return it;
}

// The same unit with mma.sync for passes of up to 8 NT tokens: one m16n8k16 per 8 tokens, k16 step
// and tile, its B fragments read from the swizzled activation tile with ldmatrix once for both tiles.
// The chains are cut where Marlin cuts them.
template <int TT, int NT, bool FS, int NB, int UT>
__device__ __forceinline__ int
sm_unit(const WgSmem& sm, int t0, int lane, uint32_t kw, int it, const uint64_t (&cut)[TT][2], float (&acc)[TT][WACC]) {
  float odd[TT][4 * NT];
  Pieces<TT, 2 * NT> pc;
  uint64_t cuts = 0;
#pragma unroll
  for (int tt = 0; tt < TT; ++tt) {
#pragma unroll
    for (int i = 0; i < 4 * NT; ++i) {
      acc[tt][i] = 0.f;
      odd[tt][i] = 0.f;
    }
    pc.n[tt][0] = pc.n[tt][1] = 0;
    cuts |= cut[tt][0] | cut[tt][1];
  }
  // ldmatrix rows: lane l gives token row 8 (l >> 4) + (l & 7) of matrix (l >> 3) & 1 (k 0-7 or 8-15)
  const int lr = lane & 7, lm = (lane >> 3) & 1, li = NT >= 2 ? lane >> 4 : 0;
  int s = it % WSTAGES, ph = (it / WSTAGES) & 1;
  for (int st = 0; st < WNST; ++st, ++it) {
    if (st > 0) mbar_wait(&sm.full[s], ph);
    const char* stg = sm.ring + s * wstage(NB, UT);
    const uint32_t brow = smem_u32(stg + ww_bytes(UT) + ws_bytes(UT)) + (8 * li + lr) * 128;
#pragma unroll
    for (int c = 0; c < WCH; ++c) {
      if ((cuts >> (st * WCH + c)) & 1) pieces_cut<TT, 2 * NT, 4 * NT>(pc, cut, st * WCH + c, acc, odd);
      // The chunk's weights and its steps' scales (see load_tiles), decoded a step at a time: few
      // registers stay live next to the accumulators.
      uint4 w[TT];
      uint32_t sp[TT][4];
#pragma unroll
      for (int tt = 0; tt < TT; ++tt) {
        const int t = t0 + 8 * tt;
        w[tt] = *reinterpret_cast<const uint4*>(stg + (t * WCH + c) * 512 + lane * 16);
        const uint32_t* sc =
            reinterpret_cast<const uint32_t*>(stg + ww_bytes(UT) + t * (WCH * 64) + c * 64 + (lane >> 2) * 8);
        scale_pair<FS>(sc[0], sp[tt][0], sp[tt][1]);
        scale_pair<FS>(sc[1], sp[tt][2], sp[tt][3]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t addr = brow + c * (WNMAX * NB * 128) + (((2 * j + lm) ^ lr) << 4);
        uint32_t b[8];
        if (NT >= 2)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                       : "r"(addr));
        else
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
        if (NT == 4)  // tokens 16 to 31
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
                       : "r"(addr + 16 * 128));
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          uint32_t r[4];
          fp4x8((&w[tt].x)[j], kw, r);
          const uint32_t a0 = bmul2_lo(r[0], sp[tt][j]), a1 = bmul2_hi(r[1], sp[tt][j]);
          const uint32_t a2 = bmul2_lo(r[2], sp[tt][j]), a3 = bmul2_hi(r[3], sp[tt][j]);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            float (&d)[4] = *reinterpret_cast<float (*)[4]>((j & 1) ? &odd[tt][4 * i] : &acc[tt][4 * i]);
            mma16816(d, a0, a1, a2, a3, b[2 * i], b[2 * i + 1]);
          }
        }
      }
    }
    __syncwarp();
    // the stage goes back once its loads are in: the arrive's address depends on each tile's last MMA,
    // which depends on all of that tile's loads and every ldmatrix (kw ^ 0x21000004 is an opaque zero)
    if (lane == 0)
      mbar_arrive_after(
          &sm.empty[s],
          (__float_as_uint(acc[0][0]) ^ __float_as_uint(odd[0][0]) ^
           (TT == 2 ? __float_as_uint(acc[TT - 1][0]) ^ __float_as_uint(odd[TT - 1][0]) : 0u)) &
              (kw ^ 0x21000004u));
    if (++s == WSTAGES) {
      s = 0;
      ph ^= 1;
    }
  }
  pieces_sum<TT, 2 * NT, 4 * NT>(pc, acc, odd);
  return it;
}

// Both expert GEMMs as one persistent launch. The units are every pass's
// gemm1 blocks, then every pass's gemm2 blocks; a gemm2 unit's activations are its pass's gemm1
// output, so the producer waits for that pass's 32 gemm1 units before copying them (normally long
// done). After a gemm1 unit's epilogue the consumers hand the pass to a release warp, which counts
// it on the pass's counter: a gpu-scope release waits for the SM's outstanding memory traffic.
// PLAN: the routing and the passes come from moe_plan's tables (plan) and work is the plan's Work;
// otherwise every CTA builds them in its shared memory and plan is unused.
// NB: 32-token blocks per pass, and UT the unit's tiles. Passes of 96 on 128-row units run launches
// without cuts (their units have no sm_unit form above 16 tokens).
template <bool FS, int TT, bool PLAN, int NB, int UT>
__global__ void __launch_bounds__(wg_nth(TT, UT), 1) moe_wgf(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const char* __restrict__ w1s,
    const char* __restrict__ s1s,
    const char* __restrict__ w2s,
    const char* __restrict__ s2s,
    const __nv_bfloat16* __restrict__ gs1,
    const __nv_bfloat16* __restrict__ gs2,
    char* __restrict__ xg,
    char* __restrict__ inter2,
    __nv_bfloat16* __restrict__ y,
    Work* __restrict__ work,
    int* __restrict__ plan,
    int M,
    int local_start,
    int n_local,
    int mblock,
    int grid1,
    int grid2,
    int opaque_zero) {
  static_assert(NB == 1 ? UT == 16 : (PLAN && TT == 1 && UT == 8), "wide passes: planned launches, 128-row units");
  constexpr int WCW = wg_cw(TT, UT), WNTH = wg_nth(TT, UT);
  constexpr int B1 = 512 / UT, B2 = 256 / UT;  // units of gemm1 and of gemm2 a pass
  constexpr int PT = WNMAX * NB;               // tokens per pass, and rows of its activation tile
  extern __shared__ __align__(1024) char smem_raw[];
  const WgSmem sm = carve_wg(smem_raw, NB, UT);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  int u0 = 0;  // this CTA's first unit, asked for before the routing, which hides the atomic
  if (tid == 0) {
    u0 = atomicAdd(&work->wnext, 1);
    for (int s = 0; s < WSTAGES; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], WCW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    sm.rel[WREL] = 0;
  }
  const int MP = PLAN ? pass_bound(M, mblock, n_local, PT) : MAXP;  // the pass table's rows
  Routing rt;
  if constexpr (PLAN) {
    rt = routing_at(plan + plan_routing_at(M, MP), M);
  } else {
    // the routing's scratch (its expert ids above all) lives in the idle ring; the tables the units
    // read move out of it before anything is copied into the ring
    build_routing(reinterpret_cast<int*>(sm.ring), topk_ids, M, local_start, n_local, rt);
  }
  // The gather of gemm1's activation tiles, in pieces of 512 bytes (four 64-wide chunks of a route):
  // piece i goes to gathering warp i / G of CTA i % G, so every CTA has a share, and lane l of the warp
  // loads the piece's 16 bytes l. x is cold in DRAM: a warp's first XPRE pieces are loaded now, and
  // arrive while the pass table is built.
  constexpr int NG = WCW * 32;  // the gathering threads: the consumers (the release warp waits for them)
  constexpr int XPRE = 4;
  const int tg = tid - (warp > WCW ? 32 : 0), gw = tg >> 5;
  const int R = rt.off[n_local];
  auto xpiece = [&](int i) {
    return __ldg(reinterpret_cast<const uint4*>(x + (size_t)(rt.routes[i >> 4] >> 3) * KDIM + (i & 15) * 256) + lane);
  };
  uint4 xv[XPRE];
#pragma unroll
  for (int r = 0; r < XPRE; ++r)
    if (warp < WCW && b + G * (gw + (NG / 32) * r) < R * 16) xv[r] = xpiece(b + G * (gw + (NG / 32) * r));
  if constexpr (!PLAN) {
    int* routes = sm.routing + 3 * MAXE + 1;
    for (int i = tid; i < 3 * MAXE + 1; i += WNTH)
      sm.routing[i] = rt.cnt[i];  // cnt, off, act
    for (int i = tid; i < R; i += WNTH)
      routes[i] = rt.routes[i];
    __syncthreads();
    rt.cnt = sm.routing;
    rt.off = rt.cnt + MAXE;
    rt.act = rt.off + MAXE + 1;
    rt.routes = routes;
  }
  int* pe = PLAN ? plan + PLAN_HEAD : sm.pas;
  int* pt0 = pe + MP;
  int* pn = pt0 + MP;
  int* prow = pn + MP;
  int* pblk = prow + MP;
  const int* pass_of = plan + plan_pass_of_at(MP);  // (PLAN) the pass of each route position
  // sm.pas[5 MAXP ..]: the passes and Marlin's stripe for each GEMM
  if constexpr (PLAN) {
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < 3; ++i)
        sm.pas[5 * MAXP + i] = plan[i];
      sm.uq[0] = u0;
    }
  } else if (warp == 0) {
    int passes, blocks;
    build_passes(rt, n_local, mblock, PT, pe, pt0, pn, prow, pblk, passes, blocks);
    if (lane == 0) {
      sm.pas[5 * MAXP] = passes;
      sm.pas[5 * MAXP + 1] = marlin_stripe(64, blocks, grid1);
      sm.pas[5 * MAXP + 2] = marlin_stripe(32, blocks, grid2);
      sm.uq[0] = u0;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the producer's copies overwrite the scratch
  __syncthreads();
  const int np = sm.pas[5 * MAXP];  // units: every pass's gemm1 blocks, then its gemm2 blocks
  const int U1 = np * B1, U = U1 + np * B2;
  u0 = sm.uq[0];

  // The last warpgroup gives registers to the consumers; its code is a branch of its own, which ptxas
  // then fits in WREG_P registers.
  if (warp >= WCW) {
    if constexpr (WCW == 8) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WREG_P));
    if (warp == WCW + 1) {  // release: count this CTA's gather in, then the consumers' finished gemm1 units
      asm volatile("bar.sync 2, %0;" ::"n"(WCW * 32 + 32) : "memory");
      if (lane == 0) {
        red_release_add(&work->xg_ready, 1);
        for (int i = 0;; ++i) {
          while (ld_acquire_cta_shared(&sm.rel[WREL]) <= i)
            __nanosleep(64);
          const int p = sm.rel[i % WREL];
          if (p < 0) break;
          red_release_add(&work->done1p[p], 1);
        }
        // The CTA's last use of the counters. CTA 0 zeroes them once every other CTA is past its
        // own; a plan's counters are zeroed by moe_plan.
        if constexpr (!PLAN) {
          if (b != 0) {
            red_release_add(&work->ndone, 1);
          } else {
            spin_until(&work->ndone, G - 1);
            for (int i = 0; i < MAXP; ++i)
              work->done1p[i] = 0;
            work->wnext = 0;
            work->xg_ready = 0;
            work->ndone = 0;
          }
        }
      }
    }
    if (warp != WCW) return;  // the release warp is done (with 8 consumer warps the other two are idle)
  }
  if (warp == WCW) {  // producer
    if (lane == 0) {
      bool xready = false;
      int it = 0, k = 0;
      int u = u0;
      uint64_t wpol;  // the weights stream once: let them go first, before the shared activation tiles
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
      while (true) {
        // The next unit is claimed near this one's end, not at its start: a CTA busy with a long
        // unit then doesn't hold one of the last units while other CTAs run out of work.
        int un = U;
        sm.uq[k & 3] = u;
        if (u >= U) {
          const int s = it % WSTAGES;
          mbar_wait(&sm.empty[s], ((it / WSTAGES) & 1) ^ 1);
          mbar_arrive(&sm.full[s]);  // no data: the consumers find the end in uq
          break;
        }
        const bool g1 = u < U1;
        const int v = g1 ? u : u - U1, nb = g1 ? B1 : B2;
        const int p = v / nb, blk = v - p * nb;
        // the packed weights are in 256-row blocks of 16 tiles a stage: a unit is one, or its half
        constexpr int PARTS = 16 / UT;
        const size_t wb = (size_t)(pe[p] * (nb / PARTS) + blk / PARTS) * WNST;
        const char* wp = (g1 ? w1s : w2s) + wb * ww_bytes(16) + (blk % PARTS) * ww_bytes(UT);
        const char* sp = (g1 ? s1s : s2s) + wb * ws_bytes(16) + (blk % PARTS) * ws_bytes(UT);
        const char* bp = (g1 ? xg : inter2) + (size_t)prow[p] * 8192;
        // The activation tiles: gemm1's come from the gather, gemm2's from the pass's gemm1.
        for (int st = 0; st < WNST; ++st, ++it) {
          const int s = it % WSTAGES;
          if (st == WNST - 2) un = atomicAdd(&work->wnext, 1);  // back by the time it is read
          // the first unit's stage 1 waits for stage 0's data, which then doesn't queue behind the rest
          if (k == 0 && st == 1) mbar_wait(&sm.full[0], 0);
          mbar_wait(&sm.empty[s], ((it / WSTAGES) & 1) ^ 1);
          char* stg = sm.ring + s * wstage(NB, UT);
          asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(&sm.full[s])),
                       "r"(wstage(NB, UT))
                       : "memory");
          asm volatile(
              "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
              "%4;" ::"r"(smem_u32(stg)),
              "l"(wp + st * ww_bytes(16)),
              "r"(ww_bytes(UT)),
              "r"(smem_u32(&sm.full[s])),
              "l"(wpol)
              : "memory");
          asm volatile(
              "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
              "%4;" ::"r"(smem_u32(stg + ww_bytes(UT))),
              "l"(sp + st * ws_bytes(16)),
              "r"(ws_bytes(UT)),
              "r"(smem_u32(&sm.full[s])),
              "l"(wpol)
              : "memory");
          if (st == 0) {
            if (!xready) {  // every CTA's share of the gather is in
              spin_until(&work->xg_ready, G);
              xready = true;
            }
            if (!g1) spin_until(&work->done1p[p], B1);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          bulk_g2s(stg + ww_bytes(UT) + ws_bytes(UT), bp + st * wb_bytes(NB), wb_bytes(NB), &sm.full[s]);
        }
        u = un;
        ++k;
      }
    }
    return;
  }
  if constexpr (WCW == 8) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WREG_C));
  // The consumers: the gather's stores. Lane l holds K 8j .. 8j + 7 (j = l & 7) of the piece's chunk
  // l >> 3, which is the 16-byte group j of the chunk's row (swizzled).
  auto xput = [&](int i, const uint4& v) {
    const int ri = i >> 4, c64 = (i & 15) * 4 + (lane >> 3), j = lane & 7;
    int p = 0;
    if constexpr (PLAN) {
      p = pass_of[ri];
    } else {
      while (ri < pt0[p] || ri >= pt0[p] + pn[p])
        ++p;
    }
    const int n = ri - pt0[p];
    char* d = xg + (size_t)prow[p] * 8192 + (c64 / WCH) * (PT * WKS * 2) + (c64 % WCH) * (PT * 128) + n * 128;
    *reinterpret_cast<uint4*>(d + ((j ^ (n & 7)) << 4)) = v;
  };
#pragma unroll
  for (int r = 0; r < XPRE; ++r)
    if (b + G * (gw + (NG / 32) * r) < R * 16) xput(b + G * (gw + (NG / 32) * r), xv[r]);
  for (int i = b + G * (gw + (NG / 32) * XPRE); i < R * 16; i += G * (NG / 32))
    xput(i, xpiece(i));
  asm volatile("bar.sync 2, %0;" ::"n"(NG + 32) : "memory");

  // consumers
  const int t16 = warp;  // this warp's first tile of each unit (the second is t16 + 8)
  const uint32_t kw = 0x21000004u + opaque_zero;
  const WgOut o{gs1, gs2, rt.routes, inter2, y};
  float acc[TT][WACC];                  // a tile's sums: 16 per 32 tokens
  uint32_t a0[TT][4][4], a1[TT][4][4];  // the A registers of a stage's two chunks
  int it = 0, nrel = 0;
  for (int k = 0;; ++k) {
    {
      const int s = it % WSTAGES;
      mbar_wait(&sm.full[s], (it / WSTAGES) & 1);
    }
    const int u = sm.uq[k & 3];
    if (u >= U) break;
    const bool g1 = u < U1;
    const int v = g1 ? u : u - U1, nb = g1 ? B1 : B2;
    const int p = v / nb, blk = v - p * nb;
    const int e = pe[p], cnt = pn[p], r0 = pt0[p], row = prow[p];
    uint64_t cut[TT][2];
    {
      const int iters = NB == 1 ? sm.pas[5 * MAXP + (g1 ? 1 : 2)] : 0;
#pragma unroll
      for (int tt = 0; tt < TT; ++tt) {
        if (g1) {  // a 256-row block is Marlin's N tile blk for its gate rows and 32 + blk for its up rows
          cut[tt][0] = cut_mask(pblk[p] * 64 + blk, iters);
          cut[tt][1] = cut_mask(pblk[p] * 64 + 32 + blk, iters);
        } else {  // and two of the down GEMM's N tiles, eight 16-row tiles each
          cut[tt][0] = cut[tt][1] = cut_mask(pblk[p] * 32 + 2 * blk + ((t16 + 8 * tt) >> 3), iters);
        }
      }
    }
    if (cnt <= 8) {
      it = sm_unit<TT, 1, FS, NB, UT>(sm, t16, lane, kw, it, cut, acc);
    } else if (cnt <= 16) {
      it = sm_unit<TT, 2, FS, NB, UT>(sm, t16, lane, kw, it, cut, acc);
    } else if constexpr (WCW == 8) {  // every warp of a unit sees the same cuts: its tiles span both N tiles
      if (NB == 1 && (cut[0][0] | cut[0][1] | cut[TT - 1][0] | cut[TT - 1][1]))
        it = sm_unit<TT, 4, FS, NB, UT>(sm, t16, lane, kw, it, cut, acc);
      else
        it = wg_unit<TT, 4 * NB, FS, false, UT>(sm, t16, lane, kw, it, cut, acc, a0, a1);
    } else {
      it = wg_unit<TT, 4, FS, true, UT>(sm, t16, lane, kw, it, cut, acc, a0, a1);
    }
    const int nv = cnt <= 8 ? 1 : cnt <= 16 ? 2 : 4;
    if (g1) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
        if (nb == 0 || cnt > WNMAX * nb)
#pragma unroll
          for (int tt = 0; tt < TT; ++tt)
            wg_epilogue<1>(acc[tt] + 16 * nb, blk * UT + t16 + 8 * tt, lane, e, cnt, r0, row, o, nv, WNMAX * nb, PT);
      // every consumer warp's part of the pass's activation tile is written: hand the pass over
      asm volatile("bar.sync 1, %0;" ::"n"(WCW * 32) : "memory");
      if (tid == 0) {
        sm.rel[nrel % WREL] = p;
        st_release_cta_shared(&sm.rel[WREL], nrel + 1);
      }
      nrel += 1;
    } else {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
        if (nb == 0 || cnt > WNMAX * nb)
#pragma unroll
          for (int tt = 0; tt < TT; ++tt)
            wg_epilogue<2>(acc[tt] + 16 * nb, blk * UT + t16 + 8 * tt, lane, e, cnt, r0, row, o, nv, WNMAX * nb, PT);
    }
  }
  if (tid == 0) {  // the release warp's end
    sm.rel[nrel % WREL] = -1;
    st_release_cta_shared(&sm.rel[WREL], nrel + 1);
  }
}

// The tables of a planned launch (see plan_ints): the routing and the passes as moe_wgf builds them
// in shared memory for a small launch, the pass of every route position, and zeroed counters.
__global__ void __launch_bounds__(1024, 1) moe_plan(
    const int* __restrict__ topk_ids,
    int* __restrict__ plan,
    int M,
    int local_start,
    int n_local,
    int mblock,
    int pt,
    int grid1,
    int grid2) {
  const int tid = threadIdx.x, MP = pass_bound(M, mblock, n_local, pt);
  int* pe = plan + PLAN_HEAD;
  int* pt0 = pe + MP;
  int* pn = pt0 + MP;
  int* prow = pn + MP;
  int* pblk = prow + MP;
  int* work = plan + plan_work_at(MP);
  int* pass_of = plan + plan_pass_of_at(MP);
  Routing rt;
  __shared__ int slice_counts[PLAN_NCW * MAXE];
  build_routing<0, PLAN_NCW, true>(plan + plan_routing_at(M, MP), topk_ids, M, local_start, n_local, rt, slice_counts);
  if (tid < 32) {
    int passes, blocks;
    build_passes(rt, n_local, mblock, pt, pe, pt0, pn, prow, pblk, passes, blocks);
    if (tid == 0) {
      plan[0] = passes;
      plan[1] = marlin_stripe(64, blocks, grid1);
      plan[2] = marlin_stripe(32, blocks, grid2);
    }
  }
  for (int i = tid; i < 4 + MP; i += blockDim.x)
    work[i] = 0;
  __syncthreads();
  const int np = plan[0];
  for (int i = tid; i < np; i += blockDim.x) {
    const int first = pt0[i], last = first + pn[i];  // read once: pass_of may alias them for the compiler
    for (int r = first; r < last; ++r)
      pass_of[r] = i;
  }
}

}  // namespace muse_spark_nvfp4_moe

/**
 * \brief The routed NVFP4 experts of one Muse Spark layer on this rank: gate/up GEMM, SiLU, down GEMM.
 *
 * \param x [M, 4096] bf16, the expert input after the pre-expert norm.
 * \param topk_ids [M, 8] int32, global expert ids.
 * \param w13, s13, w2, s2 uint8, the packed gate/up and down weights and block scales.
 * \param gs13, gs2 [num_local_experts] bf16, the global scales times 2^62.
 * \param act_tiles, inter_tiles [>= pass_tokens * passes, 4096] bf16 scratch (a pass's activations, tiled).
 * \param y [M, 8, 4096] bf16, each route's expert output; slots of other ranks' experts are not written.
 * \param work int32: without plan, the Work counters, zero between calls (M <= 512 and pass_bound
 *        <= 192); with plan, unused.
 * \param plan int32 [plan_ints] scratch for a launch planned in global memory (M <= 16384), or empty.
 * \param marlin_block_size the block_size_m the Marlin path would use for the batch.
 * \param marlin_gate_up_blocks, marlin_down_blocks the thread blocks Marlin would launch for its
 *        two GEMMs (0: do not reproduce its cuts).
 * \param scales_normal every block scale is a normal E4M3 value (checked when packing).
 * \param pass_tokens tokens of an expert that share one read of its weights: 32, or 96 for a planned
 *        launch without cuts (marlin_block_size is then 96).
 */
inline void muse_spark_nvfp4_moe_sm90(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView act_tiles,
    tvm::ffi::TensorView inter_tiles,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView work,
    tvm::ffi::TensorView plan,
    int64_t local_expert_start,
    int64_t num_local_experts,
    int64_t marlin_block_size,
    int64_t marlin_gate_up_blocks,
    int64_t marlin_down_blocks,
    bool scales_normal,
    int64_t pass_tokens) {
  using namespace host;
  namespace moe = muse_spark_nvfp4_moe;

  SymbolicSize M{"num_tokens"};
  SymbolicSize H{"hidden_size"};
  SymbolicSize K{"topk"};
  SymbolicSize E{"num_local_experts"};
  SymbolicSize T{"tile_rows"};
  SymbolicSize W{"work_ints"};
  SymbolicSize P{"plan_ints"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({M, K, H}).with_dtype<bf16_t>().with_device(device_).verify(y);
  TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(act_tiles);
  TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(inter_tiles);
  TensorMatcher({W}).with_dtype<int32_t>().with_device(device_).verify(work);
  TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(plan);

  const int num_tokens = static_cast<int>(M.unwrap());
  const int num_local = static_cast<int>(num_local_experts);
  const DLDevice device = device_.unwrap();
  const bool planned = P.unwrap() > 0;
  RuntimeCheck(H.unwrap() == moe::KDIM, "hidden size ", H.unwrap(), ", compiled for ", moe::KDIM);
  RuntimeCheck(K.unwrap() == moe::TOPK, "topk ", K.unwrap(), ", compiled for ", moe::TOPK);
  RuntimeCheck(num_local >= 1 && num_local <= moe::MAXE && E.unwrap() == num_local, "num_local_experts ", num_local);
  const int block = static_cast<int>(marlin_block_size);
  int grid1 = static_cast<int>(marlin_gate_up_blocks), grid2 = static_cast<int>(marlin_down_blocks);
  const int pt = static_cast<int>(pass_tokens), nb = pt / moe::WNMAX;
  const bool wide = pt == 3 * moe::WNMAX;
  RuntimeCheck(
      pt == moe::WNMAX || (wide && planned && grid1 <= 0 && grid2 <= 0),
      "pass_tokens ",
      pt,
      ": 32, or 96 for a planned launch without cuts");
  RuntimeCheck(
      wide ? block == pt : block == 8 || block == 16 || block == 32 || block == 48 || block == 64,
      "marlin_block_size ",
      block);
  const int passes = moe::pass_bound(num_tokens, block, num_local, pt);
  RuntimeCheck(T.unwrap() >= pt * passes, "the activation tiles need ", pt * passes, " rows");
  if (planned) {
    RuntimeCheck(num_tokens >= 1 && num_tokens <= moe::WG_PLAN_MAX_M, "num_tokens ", num_tokens, " not in [1, 16384]");
    RuntimeCheck(P.unwrap() >= moe::plan_ints(num_tokens, passes), "plan needs ", moe::plan_ints(num_tokens, passes));
  } else {
    RuntimeCheck(num_tokens >= 1 && num_tokens <= moe::WG_MAX_M, "num_tokens ", num_tokens, " not in [1, 512]");
    RuntimeCheck(passes <= moe::MAXP, "too many passes: ", num_tokens, " tokens in row blocks of ", block);
    RuntimeCheck(W.unwrap() * 4 >= static_cast<int64_t>(sizeof(moe::Work)), "work is smaller than Work");
  }
  // MAXCUT cuts bound a column only while Marlin's stripes are 4 K tiles or more.
  if (grid1 <= 0 || grid2 <= 0 || (64 * 64 + grid1 - 1) / grid1 < 4 || (64 * 32 + grid2 - 1) / grid2 < 4)
    grid1 = grid2 = 0;

  auto* plan_ptr = static_cast<int*>(plan.data_ptr());
  auto* work_ptr = planned ? reinterpret_cast<moe::Work*>(plan_ptr + moe::plan_work_at(passes))
                           : static_cast<moe::Work*>(work.data_ptr());
  if (planned) {
    LaunchKernel(dim3(1), dim3(1024), device)(
        moe::moe_plan,
        static_cast<const int*>(topk_ids.data_ptr()),
        plan_ptr,
        num_tokens,
        static_cast<int>(local_expert_start),
        num_local,
        block,
        pt,
        grid1,
        grid2);
  }
  // one tile a warp below 33 tokens (16 consumer warps) and in a wide launch (8)
  const int tt = (num_tokens <= 32 && !planned) || wide ? 1 : 2, ut = wide ? 8 : 16;
  auto kernel = wide      ? (scales_normal ? moe::moe_wgf<true, 1, true, 3, 8> : moe::moe_wgf<false, 1, true, 3, 8>)
                : planned ? (scales_normal ? moe::moe_wgf<true, 2, true, 1, 16> : moe::moe_wgf<false, 2, true, 1, 16>)
                : tt == 1
                    ? (scales_normal ? moe::moe_wgf<true, 1, false, 1, 16> : moe::moe_wgf<false, 1, false, 1, 16>)
                    : (scales_normal ? moe::moe_wgf<true, 2, false, 1, 16> : moe::moe_wgf<false, 2, false, 1, 16>);
  // A planned launch keeps no routing in shared memory.
  const std::size_t smem = moe::wg_smem_bytes(planned ? 0 : num_tokens, nb, ut);
  // The limit is a property of the function, shared by every captured graph node that launches it:
  // set it to the largest size once, never to this call's.
  RuntimeDeviceCheck(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(moe::wg_smem_bytes(planned ? 0 : moe::WG_MAX_M, nb, ut))));
  const dim3 grid(runtime::get_sm_count(device.device_id));
  LaunchKernel(grid, dim3(moe::wg_nth(tt, ut)), device, smem)(
      kernel,
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const int*>(topk_ids.data_ptr()),
      static_cast<const char*>(w13.data_ptr()),
      static_cast<const char*>(s13.data_ptr()),
      static_cast<const char*>(w2.data_ptr()),
      static_cast<const char*>(s2.data_ptr()),
      static_cast<const __nv_bfloat16*>(gs13.data_ptr()),
      static_cast<const __nv_bfloat16*>(gs2.data_ptr()),
      static_cast<char*>(act_tiles.data_ptr()),
      static_cast<char*>(inter_tiles.data_ptr()),
      static_cast<__nv_bfloat16*>(y.data_ptr()),
      work_ptr,
      plan_ptr,
      num_tokens,
      static_cast<int>(local_expert_start),
      num_local,
      block,
      grid1,
      grid2,
      0);
}

}  // namespace sglang
