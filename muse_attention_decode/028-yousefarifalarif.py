# okc: problem=muse_attention_decode
"""Muse Spark gated attention for one decode step or 8-token verify block, as one fused CUDA
kernel per call.

Each CTA takes one request, one group of two KV heads (16 query heads) and a contiguous range of
that request's keys. A producer warp gathers the range's K and V rows (128 bytes per key each,
through the page table) with cp.async into an 8-stage ring and signals mbarriers; it never
waits on its own copies. Two consumer warpgroups run QK^T and PV on FP8 tensor cores (wgmma,
FP32 accumulate) with an online softmax in the log2 domain between them, P scaled by 2^8 and
rounded to E4M3 as FA3 does, and V transposed in shared memory for the PV product. At q_len 8
each warpgroup serves one KV head (64 rows: 8 tokens x 8 heads); at q_len 1 the two heads are
packed block-diagonally into one 16-row product and the warpgroups take alternate tiles.

The CTA whose range holds the block's own positions normalizes their keys (RoPE on sliding
layers), writes the FP8 keys and values to the cache and attends to them from shared memory.
The CTAs of a thread block cluster merge their partial softmax states through distributed
shared memory; when a request needs more than one cluster, the last cluster to finish merges
the rest from global memory. The merged rows get the RMSNorm and sigmoid gate and are written
as bfloat16."""

import math
from typing import TypedDict

import torch

DEBUG = False  # self-test and per-shape timing printed on the first call; off for submissions


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <math.h>
#include <limits.h>

namespace cg = cooperative_groups;

namespace muse {

constexpr int TK = 64;               // keys per tile
constexpr int NS1 = 10, NS8 = 8;     // K/V pipeline stages at L = 1 and L = 8
constexpr int STAGE = 2 * TK * 128;  // one tile of K then V: 128 bytes per key (two KV heads)
constexpr int VTB = 64 * 128;        // one V^T tile: 64 dims x 128 bytes (both heads' keys)
constexpr int NC = 256;              // consumer threads: two warpgroups
constexpr int NP = 4;                // producer warps
constexpr int NT = NC + 32 * NP;     // and the producer warps
constexpr int KPW = TK / NP;         // keys of a tile each producer warp copies
constexpr int NX = 128;              // L = 8 in pairs: a fourth warpgroup builds the V^T tiles
// Threads per CTA: consumers, producer warps, and at L = 8 in pairs (V = 0) with XV the V^T
// warpgroup (the launches set XV for B > 1: at B = 1 the extra warpgroup's setup costs more than
// its V^T saves on the critical path).
template <int L, int V, bool XV>
constexpr int kNTH = L == 8 && V == 0 && XV ? NT + NX : NT;
// attn_bal at q_len 8 in pairs without the V^T warpgroup: + a signal warp (signal8).
template <int L, int V, bool XV>
constexpr int kNTB = L == 8 && V == 0 && !XV ? NT + NX : kNTH<L, V, XV>;
constexpr int PTA = 11;              // the producer's page-table lookahead, in tiles (>= the stage count)
constexpr int PTR = 16;              // page-table ring slots (tiles) per producer warp
static_assert(PTA >= NS1 && PTA >= NS8 && PTR > PTA, "page-table ring");
constexpr int MAXU = 64;             // (request, KV-head group) units of the balanced mode
constexpr unsigned FULL = 0xffffffffu;
#ifdef MUSE_PROF
constexpr bool kProf = true;  // debug builds: per-tile clock stamps when given a buffer
#else
constexpr bool kProf = false;
#endif

struct Params {
  const __nv_bfloat16* qkv;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq_lens;
  const long long* cache_loc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* wso;
  float* wsm;
  float* wsl;
  int* cnt;
  int Hq, Hkv, page, page_shift, max_pages, window, rope, U, csize;
  int B, G;  // batch, and the balanced mode's CTAs
  int oflags;  // occupancy mode: 2 = prefetch the guessed prologue reads
  long long* prof;  // debug: clock64 stamps of CTA 0's tiles, or null
  float coef;  // qk_scale_factor * sm_scale * log2(e); times k_scale in the kernel
  int sw_cs;   // sliding mode: CTAs (one cluster) per group
  int sw_pd;   // sliding mode: blocks a key slice copies ahead (1 .. its ring stages - 1)
  int bal_w;   // balanced mode, q_len 8: key slots each unit's end weighs in the split (its merge)
};

// One CTA's share of one (request, KV-head group) unit: keys [k0, k1) of request b. Its tiles
// are the CTA's tiles t0 .. t0+nt-1. In the balanced mode it writes partial state slot c + u;
// the unit's pieces are slots s0 .. s0+np-1.
struct Seg {
  int b, hg, k0, k1, seq, t0, nt, u, s0, np;
};

// Shared memory. At L = 1 each warpgroup takes every other tile and keeps its own softmax
// state, so there are two partial states per CTA and each warpgroup has two V^T buffers.
template <int L>
struct Cfg {
  static constexpr int R = 16 * L;  // output rows per CTA: (token, query head)
  static constexpr int NPART = L == 1 ? 2 : 1;
  static constexpr int NVT = L == 1 ? 4 : 2;
  static constexpr int NS = L == 1 ? NS1 : NS8;
  // V^T buffer stride: at L = 8 each buffer has 8 more rows of FP8 ones after the 64 dims, so
  // that a 72-wide PV accumulates each row's sum of P next to its output.
  static constexpr int VTS = L == 1 ? VTB : VTB + 1024;
  static constexpr int OFF_VT = NS * STAGE;
  static constexpr int OFF_Q = OFF_VT + NVT * VTS;      // queries, two segments
  static constexpr int OFF_NK = OFF_Q + 2 * L * 1024;   // the block's new keys, two segments
  static constexpr int OFF_NV = OFF_NK + 2 * L * 128;   // and values
  static constexpr int OFF_ROPE = OFF_NV + 2 * L * 128;
  static constexpr int OFF_GATE = OFF_ROPE + L * 256;
  // The prologue's staged rows: raw queries, new K/V, inv_freq, cache slots. In cluster mode,
  // once the cluster is past its prologues, the partial states pushed to this CTA: O, m, l.
  static constexpr int OFF_STG = OFF_GATE + R * 128;
  static constexpr int STG_KV = L * 2048, STG_F = L * 2560, STG_LOC = STG_F + 128;
  // Cluster mode's partial-state records: a row's O (64 floats), m, l, two pad floats.
  static constexpr int REC = 68;
  static constexpr int RECV = NPART * R * REC * 4;
  static constexpr int STG_SIZE = ((STG_LOC + L * 8 > RECV ? STG_LOC + L * 8 : RECV) + 127) / 128 * 128;
  static constexpr int OFF_SCR = OFF_STG + STG_SIZE;  // L = 1 balanced mode: warpgroup 1's state
  static constexpr int OFF_SEG = OFF_SCR + (L == 1 ? 16 * 256 + 16 * 8 : 0);
  static constexpr int OFF_UNIT = OFF_SEG + MAXU * static_cast<int>(sizeof(Seg));  // P, n, lo, seq per unit
  static constexpr int OFF_LIST = OFF_UNIT + MAXU * 16;  // segments whose unit this CTA merges
  static constexpr int OFF_BAR = OFF_LIST + MAXU * 4;    // full[NS], then empty[NS], then receive
  static constexpr int OFF_MISC = OFF_BAR + 2 * NS * 8 + 8;
  static constexpr int OFF_PTR = (OFF_MISC + 16 + 15) & ~15;  // page-table ring: NP warps x PTR tiles x 16 keys
  // L = 8: the V^T warpgroup's vt_full[2], vt_empty[2] (per KV head), k_fenced[2][2] (per KV
  // head, by pair parity)
  static constexpr int OFF_VTB = OFF_PTR + NP * PTR * 64;
  static constexpr int SMEM = OFF_VTB + 64 + 1024;  // + slack to align the base to 1024
  static_assert(SMEM <= 232448, "shared memory");
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// Debug: the latest (or earliest) globaltimer reading of a kernel phase over all CTAs.
__device__ __forceinline__ void gstamp(const Params& p, int slot, bool latest) {
  unsigned long long* a = reinterpret_cast<unsigned long long*>(p.prof + 1024 + slot);
  if (latest)
    atomicMax(a, gtimer());
  else
    atomicMin(a, gtimer());
}
// Split cluster barrier: arrive releases this thread's earlier accesses, wait acquires the others'.
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
// Generic-proxy shared memory writes (cp.async, st.shared) before wgmma reads them.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
// Arrives once this thread's earlier cp.async copies have landed.
__device__ __forceinline__ void mb_arrive_cp(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
// This CTA's shared address `a` as seen from (in) cluster CTA `rank`.
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
// TMA: bytes from this CTA's shared memory to a cluster CTA's (dst, bar: mapa addresses); the
// copy's bytes complete on that CTA's barrier. Then wait until the source has been read.
__device__ __forceinline__ void bulk_to_cluster(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      "cp.async.bulk.commit_group;\n"
      "cp.async.bulk.wait_group.read 0;\n" ::"r"(dst),
      "r"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
// The warpgroup's register budget (every warp of the warpgroup runs the same one).
template <int R>
__device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R)); }
template <int R>
__device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R)); }
// The producer and V^T warpgroups back at 128 registers once the consumers have given theirs back
// (named barrier 8, the consumers arriving): asleep at the barrier rather than spinning on the
// allocation, which takes the consumers' issue slots.
__device__ __forceinline__ void reg_join() {
  bar_sync(8, NT + NX);
  reg_inc<128>();
}
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// Pins accumulator registers in program order (CUTLASS's warpgroup_fence_operand): placed after
// a wait, reads of the wgmma results cannot be hoisted above it (ptxas would then serialize).
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a 128-byte-swizzled tile (wgmma's
// SWIZZLE_128B: the chunk index is XORed with the row's position in its 8-row, 1 KB atom).
__device__ __forceinline__ int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }

// wgmma descriptor of a K-major operand in that layout: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}

// D[64 x 64] (+)= A[64 x 32] B[32 x 64], FP8 E4M3 in, FP32 accumulate; A from registers.
__device__ __forceinline__ void wgmma_rs(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint64_t bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bdesc), "r"(acc));
}

// D[64 x 72] (+)= A[64 x 32] B[32 x 72]: d holds columns 0-63, e columns 64-71.
__device__ __forceinline__ void wgmma_rs72(float (&d)[32], float (&e)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                           uint32_t a3, uint64_t bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bdesc));
}

// wgmma descriptor of a K-major operand with 64-byte rows in the SWIZZLE_64B layout (8-row atoms of
// 512 bytes, the 16-byte chunk index XORed with (row >> 1) & 3), atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw64(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (2ull << 62);
}
// D[64 x 64] (+)= A[64 x 32] B[32 x 64], FP8 E4M3 in, FP32 accumulate; A and B from shared memory.
__device__ __forceinline__ void wgmma_ss(float (&d)[32], uint64_t adesc, uint64_t bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}

// Predicated shared loads (always issued, no branch): 0 when pred is false.
__device__ __forceinline__ float lds_pred(const float* ptr, bool pred) {
  float v = 0.f;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.shared.f32 %0, [%1];\n}\n" : "+f"(v)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))), "r"(static_cast<int>(pred)));
  return v;
}
__device__ __forceinline__ float4 lds_pred4(const float* ptr, bool pred) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))), "r"(static_cast<int>(pred)));
  return v;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Four floats to E4M3 bytes, x0 in the low byte.
// x / sc, correctly rounded as the reference's: a power-of-two scale (1 in the scored cases) is a
// multiplication by its exact reciprocal; any other keeps the IEEE division (a branchy chain).
struct QDiv {
  float sc, rc;
  bool p2;
  __device__ __forceinline__ explicit QDiv(float s) : sc(s) {
    const uint32_t u = __float_as_uint(s), e = (u >> 23) & 255u;
    p2 = (u & 0x807FFFFFu) == 0u && e >= 2u && e <= 252u;
    rc = p2 ? __uint_as_float((254u - e) << 23) : 0.f;
  }
  __device__ __forceinline__ float operator()(float x) const { return p2 ? x * rc : x / sc; }
};
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\n"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n"
      : "=r"(r)
      : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
// The E4M3 code of 2^x, x = s coef - sh, on the FMA pipe (FA4's exp2 emulation, here straight to
// the FP8 byte, so it also skips the conversion): y = sat(s coef / 16 + (7 - sh) / 16) clamps x =
// 16 y - 7 to [-7, 9]; a round-down onto the integer grid of [2^23, 2^24) gives n = floor(x), a
// minimax quadratic 8 + c1 f + c2 f^2 ~ 8 2^f (f = x - n) is rounded by the same grid, and the
// code 8 (n + 7) + round(8 2^f) - 8 lands in the low byte of the result's bits (the rest is the
// grid's constant). Codes below 2^-6 (P under 2^-14 of the row max) are flushed or coarser.
// poly_check.py models it against exact 2^x rounded to E4M3.
__device__ __forceinline__ uint32_t e4m3_poly(float s, float c16, float b) {
  constexpr float M = 12582912.f;  // 1.5 * 2^23
  float y;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;\n" : "=f"(y) : "f"(s), "f"(c16), "f"(b));
  const float t = __fmaf_rd(y, 16.f, M - 7.f);  // M + floor(x)
  const float w = __fsub_rn(M - 7.f, t);        // -(floor(x) + 7)
  const float f = __fmaf_rn(y, 16.f, w);        // x - floor(x)
  const float h = __fmaf_rn(f, 2.6854687f, 5.2904453f);
  const float c = __fmaf_rn(w, -8.f, M);  // M + 8 floor(x) + 56
  return __float_as_uint(__fmaf_rn(f, h, c));
}
// Four of them, x0 in the low byte (as e4m3x4).
__device__ __forceinline__ uint32_t e4m3_poly4(float x0, float x1, float x2, float x3, float c16, float b) {
  const uint32_t lo = prmt(e4m3_poly(x0, c16, b), e4m3_poly(x1, c16, b), 0x0040u);
  const uint32_t hi = prmt(e4m3_poly(x2, c16, b), e4m3_poly(x3, c16, b), 0x0040u);
  return prmt(lo, hi, 0x5410u);
}
__device__ __forceinline__ void bf16x4_to_f32(uint2 v, float (&x)[4]) {
  x[0] = __uint_as_float(v.x << 16);
  x[1] = __uint_as_float(v.x & 0xffff0000u);
  x[2] = __uint_as_float(v.y << 16);
  x[3] = __uint_as_float(v.y & 0xffff0000u);
}
__device__ __forceinline__ float sum16(float v) {
  v += __shfl_xor_sync(FULL, v, 1);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 8);
  return v;
}
// Scaleless RMSNorm over a 64-wide head held 4 per lane by 16 lanes, then interleaved RoPE on
// the lane's two pairs (rt: their (cos, sin)), when given.
__device__ __forceinline__ void rms_rope(float (&x)[4], const float2* rt) {
  const float ss = sum16(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k) x[k] *= rs;
  if (rt != nullptr) {
    const float2 r0 = rt[0], r1 = rt[1];
    float e = x[0], o = x[1];
    x[0] = e * r0.x - o * r0.y;
    x[1] = e * r0.y + o * r0.x;
    e = x[2];
    o = x[3];
    x[2] = e * r1.x - o * r1.y;
    x[3] = e * r1.y + o * r1.x;
  }
}

// rmsnorm(o / l * v_scale) * sigmoid(gate) for 4 dims of one output row; 16 lanes hold a row.
// gate: this row's 64 gate logits (shared or global memory).
__device__ __forceinline__ void finalize(const Params& p, bool valid, int row, int dg, float4 o, float l,
                                         float vsc, const __nv_bfloat16* gate, int b, int hg, int L) {
  const float inv = valid ? vsc / l : 0.f;
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  const float ss = sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  if (valid) {
    float gt[4];
    bf16x4_to_f32(*reinterpret_cast<const uint2*>(gate + dg * 4), gt);
    const float y0 = a0 * rn / (1.f + __expf(-gt[0]));
    const float y1 = a1 * rn / (1.f + __expf(-gt[1]));
    const float y2 = a2 * rn / (1.f + __expf(-gt[2]));
    const float y3 = a3 * rn / (1.f + __expf(-gt[3]));
    const int j = row >> 4, h = row & 15;
    const size_t t = static_cast<size_t>(b) * L + j;
    __nv_bfloat162 lo = __floats2bfloat162_rn(y0, y1), hi = __floats2bfloat162_rn(y2, y3);
    uint2 v;
    v.x = *reinterpret_cast<uint32_t*>(&lo);
    v.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p.out + t * (p.Hq * 64) + (hg * 16 + h) * 64 + dg * 4) = v;
  }
}

// Merges np partial states (pieces base .. base+np-1 of the workspace) of rows r0 .. r0+nr-1 and
// writes them. Each of the 24 slots of 16 lanes takes a (row, piece group) pair and folds the
// group's pieces in one pass; the groups then combine through `scratch` (free shared memory,
// nr * 264 bytes or 24 * 264, whichever is more). NCALL threads call it, the first NTH working (the
// rest, a V^T warpgroup's, only meet its barriers: a 512-thread merge measured ~1.5 us slower at
// v1f); gate(row) is the row's gate.
template <int L, int NTH, int NCALL = NTH, typename GateFn>
__device__ __forceinline__ void merge_global(const Params& p, float* scratch, int tid, int base, int np, int r0,
                                             int nr, float vsc, int b, int hg, GateFn gate) {
  constexpr int R = 16 * L;
  const int dg = tid & 15, slot = tid >> 4;
  constexpr int SLOTS = NTH / 16;
  const int ug = max(1, min(np, SLOTS / nr));  // piece groups per row
  const int npair = nr * ug;
  float* sm = scratch;
  float* sl = sm + max(npair, SLOTS);
  float* so = sl + max(npair, SLOTS);
#pragma unroll 1
  for (int idx = slot; idx < npair && (NCALL == NTH || tid < NTH); idx += SLOTS) {
    const int rl = idx % nr, gi0 = idx / nr;
    const int row = r0 + rl;
    float m = -INFINITY, l = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int k = gi0; k < np; k += ug) {
      const size_t gi = static_cast<size_t>(base + k) * R + row;
      const float mk = __ldcg(p.wsm + gi);
      const float lk = __ldcg(p.wsl + gi);
      const float4 v = __ldcg(reinterpret_cast<const float4*>(p.wso + gi * 64 + dg * 4));
      if (mk != -INFINITY) {
        const float mn = fmaxf(m, mk);
        const float fa = ex2(m - mn), fb = ex2(mk - mn);
        l = l * fa + lk * fb;
        o.x = o.x * fa + v.x * fb;
        o.y = o.y * fa + v.y * fb;
        o.z = o.z * fa + v.z * fb;
        o.w = o.w * fa + v.w * fb;
        m = mn;
      }
    }
    if (dg == 0) {
      sm[idx] = m;
      sl[idx] = l;
    }
    *reinterpret_cast<float4*>(so + idx * 64 + dg * 4) = o;
  }
  __syncthreads();
  if (kProf && p.prof != nullptr && tid == 0) gstamp(p, 14, true);
#pragma unroll 1
  for (int b0 = 0; b0 < nr * 16 && (NCALL == NTH || tid < NTH); b0 += NTH) {
    const int idx = b0 + tid;
    const bool valid = idx < nr * 16;
    const int rl = valid ? (idx >> 4) : 0;
    float M = -INFINITY;
    for (int k = 0; k < ug; ++k) M = fmaxf(M, sm[k * nr + rl]);
    float l = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (M != -INFINITY) {
      for (int k = 0; k < ug; ++k) {
        const int pi = k * nr + rl;
        const float f = ex2(sm[pi] - M);
        l += f * sl[pi];
        const float4 v = *reinterpret_cast<const float4*>(so + pi * 64 + dg * 4);
        o.x += f * v.x;
        o.y += f * v.y;
        o.z += f * v.z;
        o.w += f * v.w;
      }
    }
    finalize(p, valid, r0 + rl, dg, o, l, vsc, gate(r0 + rl), b, hg, L);
  }
  __syncthreads();  // the scratch is free again
}

// finalize with the scale 1 / l (inv) and the row's 4 gate logits (raw bf16) already in hand.
__device__ __forceinline__ void finalize_v(const Params& p, bool valid, int row, int dg, float4 o, float inv,
                                           uint2 graw, int b, int hg, int L) {
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  const float ss = sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  if (valid) {
    float gt[4];
    bf16x4_to_f32(graw, gt);
    const float y0 = a0 * rn / (1.f + __expf(-gt[0]));
    const float y1 = a1 * rn / (1.f + __expf(-gt[1]));
    const float y2 = a2 * rn / (1.f + __expf(-gt[2]));
    const float y3 = a3 * rn / (1.f + __expf(-gt[3]));
    const int j = row >> 4, h = row & 15;
    const size_t t = static_cast<size_t>(b) * L + j;
    __nv_bfloat162 lo = __floats2bfloat162_rn(y0, y1), hi = __floats2bfloat162_rn(y2, y3);
    uint2 v;
    v.x = *reinterpret_cast<uint32_t*>(&lo);
    v.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p.out + t * (p.Hq * 64) + (hg * 16 + h) * 64 + dg * 4) = v;
  }
}

// merge_global's job with its loads in flight together: merge_global folds a row's pieces one
// after another, a memory latency per piece and row. Here (A) every piece's row maxima and sums
// come into scratch in one pass, (B) a thread per row turns them into the weights 2^(m - M) and
// 1/L, and (C) each thread sums its EG (row, 4 dims) elements at a time over KC pieces at a time,
// all EG * KC loads issued before any is used (EG * KC float4 registers). piece(k) is piece k's
// workspace index. scratch: (2 * np + 1) * nr floats. All NTH threads call it.
template <int L, int NTH, int EG, int KC, typename PieceFn, typename GateFn>
__device__ __forceinline__ void merge_hm(const Params& p, float* scratch, int tid, int np, int r0, int nr,
                                         float vsc, int b, int hg, PieceFn piece, GateFn gate) {
  constexpr int R = 16 * L;
  static_assert(NTH % 32 == 0, "16 lanes per row");
  float* sw = scratch;           // [np][nr]: the pieces' maxima, then their weights
  float* sl = sw + np * nr;      // [np][nr]: their sums
  float* sil = sl + np * nr;     // [nr]: v_scale / L
#pragma unroll 4
  for (int i = tid; i < np * nr; i += NTH) {
    const int k = i / nr, rl = i - k * nr;
    const size_t gi = static_cast<size_t>(piece(k)) * R + r0 + rl;
    sw[i] = __ldcg(p.wsm + gi);
    sl[i] = __ldcg(p.wsl + gi);
  }
  __syncthreads();
#pragma unroll 1
  for (int rl = tid; rl < nr; rl += NTH) {
    float M = -INFINITY;
    for (int k = 0; k < np; ++k) M = fmaxf(M, sw[k * nr + rl]);
    float Ls = 0.f;
    for (int k = 0; k < np; ++k) {
      const float w = M == -INFINITY ? 0.f : ex2(sw[k * nr + rl] - M);
      sw[k * nr + rl] = w;
      Ls += w * sl[k * nr + rl];
    }
    sil[rl] = Ls > 0.f ? vsc / Ls : 0.f;
  }
  __syncthreads();
  const int dg = tid & 15, ne = nr * 16;
#pragma unroll 1
  for (int e0 = tid; e0 < ne; e0 += NTH * EG) {
    int rl[EG];
    float4 acc[EG];
    uint2 gr[EG];
#pragma unroll
    for (int j = 0; j < EG; ++j) {
      const int e = e0 + j * NTH;
      rl[j] = e < ne ? (e >> 4) : 0;
      acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      gr[j] = *reinterpret_cast<const uint2*>(gate(r0 + rl[j]) + dg * 4);
    }
#pragma unroll 1
    for (int k0 = 0; k0 < np; k0 += KC) {
      float4 v[KC][EG];
#pragma unroll
      for (int kk = 0; kk < KC; ++kk) {
        const size_t pb = static_cast<size_t>(piece(min(k0 + kk, np - 1))) * R + r0;
#pragma unroll
        for (int j = 0; j < EG; ++j)
          v[kk][j] = __ldcg(reinterpret_cast<const float4*>(p.wso + (pb + rl[j]) * 64 + dg * 4));
      }
#pragma unroll
      for (int kk = 0; kk < KC; ++kk) {
        if (k0 + kk < np) {
#pragma unroll
          for (int j = 0; j < EG; ++j) {
            const float w = sw[(k0 + kk) * nr + rl[j]];
            acc[j].x += w * v[kk][j].x;
            acc[j].y += w * v[kk][j].y;
            acc[j].z += w * v[kk][j].z;
            acc[j].w += w * v[kk][j].w;
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < EG; ++j) {
      const int e = e0 + j * NTH;
      finalize_v(p, e < ne, r0 + rl[j], dg, acc[j], sil[rl[j]], gr[j], b, hg, L);
    }
  }
  __syncthreads();  // the scratch is free again
}

// Online softmax over one 64-key tile for a thread's two accumulator rows: S[4c], S[4c+1] are
// row 0 at keys kt + 8c + 2q (+1), S[4c+2], S[4c+3] row 1. Row r attends to keys in
// [lo_r, hi_r). Returns the rescale factors of the running output; P (times 2^8, as FA3 does
// so that small probabilities keep E4M3 precision) comes back as wgmma A fragments.
// LSUM = false leaves l0, l1 alone (the caller gets the row sums from the PV wgmma).
template <bool LSUM = true>
__device__ __forceinline__ void softmax_tile(float (&S)[32], float coef, bool need_mask, int kt, int q, int lo0,
                                             int hi0, int lo1, int hi1, float& m0, float& m1, float& l0,
                                             float& l1, float& al0, float& al1, uint32_t (&pa)[2][4]) {
  // S holds raw scores: coef (> 0) is applied in the exponent's FMA, and to the max.
  if (need_mask) {
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const int s = kt + 8 * (e >> 2) + 2 * q + (e & 1);
      const bool ok = (e & 2) ? (s >= lo1 && s < hi1) : (s >= lo0 && s < hi0);
      if (!ok) S[e] = -INFINITY;
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    mx0 = fmaxf(mx0, fmaxf(S[4 * c], S[4 * c + 1]));
    mx1 = fmaxf(mx1, fmaxf(S[4 * c + 2], S[4 * c + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
  mx0 *= coef;
  mx1 *= coef;
  const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
  const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0;
  const float mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
  al0 = ex2(m0 - mu0);
  al1 = ex2(m1 - mu1);
  m0 = mn0;
  m1 = mn1;
  if (LSUM) {
    l0 *= al0;
    l1 *= al1;
  }
  const float sh0 = mu0 - 8.f, sh1 = mu1 - 8.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    S[4 * c] = ex2(fmaf(S[4 * c], coef, -sh0));
    S[4 * c + 1] = ex2(fmaf(S[4 * c + 1], coef, -sh0));
    S[4 * c + 2] = ex2(fmaf(S[4 * c + 2], coef, -sh1));
    S[4 * c + 3] = ex2(fmaf(S[4 * c + 3], coef, -sh1));
    if (LSUM) {
      l0 += S[4 * c] + S[4 * c + 1];
      l1 += S[4 * c + 2] + S[4 * c + 3];
    }
  }
  // The A fragment of P for keys 32kb..32kb+31 holds logical key 16h + 4q + t at physical key
  // 32kb + 16h + 8(t >> 1) + 2q + (t & 1); V^T is laid out to match.
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const float* s = S + 16 * kb;
    pa[kb][0] = e4m3x4(s[0], s[1], s[4], s[5]);
    pa[kb][1] = e4m3x4(s[2], s[3], s[6], s[7]);
    pa[kb][2] = e4m3x4(s[8], s[9], s[12], s[13]);
    pa[kb][3] = e4m3x4(s[10], s[11], s[14], s[15]);
  }
}

// One task of the V^T transpose: a 4-key x 4-dim byte block, read as four 32-bit words (one per
// key) and written as four (one per dim). The lane layout and rotation keep it conflict-free.
__device__ __forceinline__ void vt_task(const uint8_t* Vs, uint8_t* VT, const int (&ld)[4], const int (&st)[4],
                                        uint32_t sel01, uint32_t sel23) {
  const uint32_t r0 = *reinterpret_cast<const uint32_t*>(Vs + ld[0]);
  const uint32_t r1 = *reinterpret_cast<const uint32_t*>(Vs + ld[1]);
  const uint32_t r2 = *reinterpret_cast<const uint32_t*>(Vs + ld[2]);
  const uint32_t r3 = *reinterpret_cast<const uint32_t*>(Vs + ld[3]);
  const uint32_t t0 = prmt(r0, r1, sel01), t1 = prmt(r2, r3, sel01);
  const uint32_t t2 = prmt(r0, r1, sel23), t3 = prmt(r2, r3, sel23);
  *reinterpret_cast<uint32_t*>(VT + st[0]) = prmt(t0, t1, 0x5410u);
  *reinterpret_cast<uint32_t*>(VT + st[1]) = prmt(t0, t1, 0x7632u);
  *reinterpret_cast<uint32_t*>(VT + st[2]) = prmt(t2, t3, 0x5410u);
  *reinterpret_cast<uint32_t*>(VT + st[3]) = prmt(t2, t3, 0x7632u);
}

// ------------------------------------------------------------------------------------------
// Producer warps: gather the K and V rows of the CTA's segments' tiles into the stage ring
// (one warp cannot keep enough copies in flight). Warp pw copies keys KPW*pw .. KPW*pw+KPW-1 of
// each tile: lane (h, sub) 16 bytes of K (sub < 8) or V of key KPW*pw + 2j + h, j < KPW/2. The
// page-table entries of those keys come through the warp's ring in shared memory, copied by
// lanes 0-15 PTA tiles ahead (under full load a copy takes several microseconds, longer than a
// few tiles). Each tile's commit group holds its K/V copies and the entries PTA tiles ahead, so
// waiting for all but PTA - 1 groups lands tile tau's entries (and tile tau - PTA's copies, long
// consumed). Keys at or past a request's cached length are the block's own: copied from shared
// memory once the consumers have published them (named barrier 3, once per segment holding them).
template <int L>
__device__ __forceinline__ void produce(const Params& p, uint8_t* smem, const Seg* segs, int nseg, int pw,
                                        int lane, uint32_t full_bar, uint32_t empty_bar, bool prof) {
  using C = Cfg<L>;
  const int h = lane >> 4, sub = lane & 15, isv = sub >> 3, c = sub & 7;
  // The loop keeps its segments' fields in registers (shared-memory reloads put a load latency
  // in each tile's dependency chain) and the launch constants pinned (else rematerialized by LDC).
  int pg = p.page, psh = p.page_shift;
  int row_bytes = p.Hkv * 64;
  asm volatile("" : "+r"(pg), "+r"(psh), "+r"(row_bytes));
  const int kbase = KPW * pw;
  int ntot = nseg > 0 ? segs[nseg - 1].t0 + segs[nseg - 1].nt : 0;
  int* ring = reinterpret_cast<int*>(smem + C::OFF_PTR) + pw * PTR * 16;
  int pf = 0;  // segment of the next tile whose page-table entries are fetched
  int f_t0 = segs[0].t0, f_end = f_t0 + segs[0].nt, f_k0 = segs[0].k0, f_kend = min(segs[0].k1, segs[0].seq);
  const int* f_pt = p.pt + static_cast<size_t>(segs[0].b) * p.max_pages;
  auto issue_pt = [&](int tau) {
    if (tau < ntot) {
      while (tau >= f_end) {
        ++pf;
        f_t0 = segs[pf].t0;
        f_end = f_t0 + segs[pf].nt;
        f_k0 = segs[pf].k0;
        f_kend = min(segs[pf].k1, segs[pf].seq);
        f_pt = p.pt + static_cast<size_t>(segs[pf].b) * p.max_pages;
      }
      const int s = f_k0 + (tau - f_t0) * TK + kbase + sub;
      // Slot (sub & 1) * 8 + (sub >> 1): lane half h reads its keys' entries (kbase + 2j + h) at h * 8 + j.
      if (h == 0 && s < f_kend)
        cp_async4(ring + (tau % PTR) * 16 + (sub & 1) * 8 + (sub >> 1), f_pt + (psh >= 0 ? (s >> psh) : (s / pg)));
    }
    cp_commit();
  };
#pragma unroll 1
  for (int i = 0; i < PTA; ++i) issue_pt(i);
  int cur = 0, released = -1;
  int c_t0 = segs[0].t0, c_end = c_t0 + segs[0].nt, c_k0 = segs[0].k0, c_k1 = segs[0].k1, c_seq = segs[0].seq;
  const uint8_t* gsrc = (isv ? p.vc : p.kc) + segs[0].hg * 128 + c * 16;
#pragma unroll 1
  for (int tau = 0; tau < ntot; ++tau) {
    while (tau >= c_end) {
      ++cur;
      c_t0 = segs[cur].t0;
      c_end = c_t0 + segs[cur].nt;
      c_k0 = segs[cur].k0;
      c_k1 = segs[cur].k1;
      c_seq = segs[cur].seq;
      gsrc = (isv ? p.vc : p.kc) + segs[cur].hg * 128 + c * 16;
    }
    const int st = tau % C::NS;
    if (prof && tau < 127) p.prof[tau * 8 + 0] = clock64();
    if (tau >= C::NS) mb_wait(empty_bar + 8 * st, ((tau / C::NS) - 1) & 1);
    cp_wait_group<PTA - 1>();
    __syncwarp();
    if (prof && tau < 127) p.prof[tau * 8 + 1] = clock64();
    int pv[KPW / 2];
    {
      const int4* rv = reinterpret_cast<const int4*>(ring + (tau % PTR) * 16 + h * 8);
      const int4 r0 = rv[0], r1 = rv[1];
      pv[0] = r0.x, pv[1] = r0.y, pv[2] = r0.z, pv[3] = r0.w;
      pv[4] = r1.x, pv[5] = r1.y, pv[6] = r1.z, pv[7] = r1.w;
    }
    const int k1 = c_k1, seq = c_seq;
    const int kt = c_k0 + (tau - c_t0) * TK;
    const int kend = min(k1, seq);
    uint8_t* stage = smem + st * STAGE + isv * (TK * 128);
    if (kt + TK <= kend && tau + 1 < c_end) {
      if (psh == 0) {
#pragma unroll
        for (int j = 0; j < KPW / 2; ++j)
          cp_async16(stage + swz(kbase + 2 * j + h, c),
                     gsrc + static_cast<uint64_t>(static_cast<uint32_t>(pv[j])) * static_cast<uint32_t>(row_bytes));
      } else {
#pragma unroll
        for (int j = 0; j < KPW / 2; ++j) {
          const int kk = kbase + 2 * j + h;
          const int s = kt + kk;
          const int e = psh >= 0 ? (s >> psh) : (s / pg);
          cp_async16(stage + swz(kk, c), gsrc + (static_cast<long long>(pv[j]) * pg + (s - e * pg)) * row_bytes);
        }
      }
    } else {
      // The segment's last tile, or one holding new keys or padding: the cached keys, then
      // (once the consumers have published them) the new ones.
#pragma unroll
      for (int j = 0; j < KPW / 2; ++j) {
        const int kk = kbase + 2 * j + h;
        const int s = kt + kk;
        if (s < kend) {
          const int e = psh >= 0 ? (s >> psh) : (s / pg);
          cp_async16(stage + swz(kk, c), gsrc + (static_cast<long long>(pv[j]) * pg + (s - e * pg)) * row_bytes);
        }
      }
      if (k1 > seq && released < cur) {
        bar_sync(3, NT);
        released = cur;
      }
      const uint8_t* nsrc = smem + (isv ? C::OFF_NV : C::OFF_NK) + (cur & 1) * L * 128 + c * 16;
#pragma unroll
      for (int j = 0; j < KPW / 2; ++j) {
        const int kk = kbase + 2 * j + h;
        const int s = kt + kk;
        uint8_t* dst = stage + swz(kk, c);
        if (s >= kend && s < k1) {
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(nsrc + (s - seq) * 128);
        } else if (s >= k1) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    mb_arrive_cp(full_bar + 8 * st);
    mb_arrive(full_bar + 8 * st);
    if (prof && tau < 127) p.prof[tau * 8 + 2] = clock64();
    issue_pt(tau + PTA);
  }
}

// ------------------------------------------------------------------------------------------
// Consumers, at the start of a segment: its queries (normalized, RoPE on sliding layers, FP8)
// into query buffer `par`, and the block's own keys and values in its range to the cache and
// to new-key buffer `par`. Ends with the release of the producer (barrier 3) and a consumer
// barrier (4).
// Consumer threads: copies of what a segment's prologue reads (none of it depends on the
// sequence length) into the staging area: request b's raw queries and new keys and values of
// KV-head group hg, the inverse frequencies, the cache slots. One commit group.
template <int L>
__device__ __forceinline__ void stage_rows(const Params& p, uint8_t* smem, int b, int hg, int tid) {
  using C = Cfg<L>;
  uint8_t* stg = smem + C::OFF_STG;
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const __nv_bfloat16* tok = p.qkv + static_cast<size_t>(b) * L * tokstride;
  for (int idx = tid; idx < L * 128; idx += NC) {
    const int j = idx >> 7, hh = (idx >> 3) & 15, c = idx & 7;
    cp_async16(stg + (j * 16 + hh) * 128 + c * 16, tok + static_cast<size_t>(j) * tokstride + (hg * 16 + hh) * 64 + c * 8);
  }
  for (int idx = tid; idx < L * 32; idx += NC) {
    const int j = idx >> 5, kind = (idx >> 4) & 1, kh = (idx >> 3) & 1, c = idx & 7;
    cp_async16(stg + C::STG_KV + ((j * 2 + kind) * 2 + kh) * 128 + c * 16,
               tok + static_cast<size_t>(j) * tokstride + (p.Hq + kind * p.Hkv + 2 * hg + kh) * 64 + c * 8);
  }
  if (p.rope && tid < 8) cp_async16(stg + C::STG_F + tid * 16, p.inv_freq + tid * 4);
  if (tid < L) cp_async8(stg + C::STG_LOC + tid * 8, p.cache_loc + static_cast<size_t>(b) * L + tid);
  cp_commit();
}

// Consumers, at the start of a segment whose rows stage_rows has staged: the RoPE table, the
// queries (normalized, rotated, E4M3) and the block's new keys and values (also written to the
// cache). Then the staging area is free: the next segment's rows, if any, are staged.
template <int L>
__device__ __forceinline__ void seg_prologue(const Params& p, uint8_t* smem, const Seg& s, int par, int tid,
                                             float ksc, float vsc, const Seg* next) {
  using C = Cfg<L>;
  const uint8_t* stg = smem + C::OFF_STG;
  cp_wait_all();
  bar_sync(4, NC);  // the staged rows
  uint8_t* qs = smem + C::OFF_Q + par * L * 1024;
  uint8_t* nks = smem + C::OFF_NK + par * L * 128;
  uint8_t* nvs = smem + C::OFF_NV + par * L * 128;
  float2* rope_t = reinterpret_cast<float2*>(smem + C::OFF_ROPE);
  const int l16 = tid & 15;
  const int row_bytes = p.Hkv * 64;
  if (p.rope) {
    for (int idx = tid; idx < L * 32; idx += NC) {
      const int j = idx >> 5, i = idx & 31;
      const float f = reinterpret_cast<const float*>(stg + C::STG_F)[i];
      const float ang = __fmul_rn(static_cast<float>(s.seq + j), f);
      float sn, cs;
      sincosf(ang, &sn, &cs);
      rope_t[idx] = make_float2(cs, sn);
    }
    bar_sync(4, NC);
  }
#pragma unroll 1
  for (int r = tid >> 4; r < L * 16; r += NC / 16) {
    const int j = r >> 4, hh = r & 15;
    float x[4];
    bf16x4_to_f32(*reinterpret_cast<const uint2*>(stg + (j * 16 + hh) * 128 + 8 * l16), x);
    rms_rope(x, p.rope ? rope_t + j * 32 + 2 * l16 : nullptr);
    // At L = 8 consume8 reads the queries as wgmma's A operand from shared memory: token j's heads
    // 8 wg .. 8 wg + 7 are an 8-row atom of the SWIZZLE_64B layout (rows 64 bytes, atoms 1024 apart).
    const int qo = L == 8 ? (((l16 >> 2) ^ ((hh >> 1) & 3)) << 4) | ((4 * l16) & 15) : 4 * l16;
    *reinterpret_cast<uint32_t*>(qs + j * 1024 + hh * 64 + qo) = e4m3x4(x[0], x[1], x[2], x[3]);
  }
  const int sn0 = max(s.k0, s.seq);
  const int nnew = s.k1 - sn0;
#pragma unroll 1
  for (int r = tid >> 4; r < nnew * 4; r += NC / 16) {
    const int jj = r >> 2, kind = (r >> 1) & 1, kh = r & 1;  // kind is uniform per warp
    const int j = sn0 + jj - s.seq;
    const int kvh = 2 * s.hg + kh;
    float x[4];
    bf16x4_to_f32(*reinterpret_cast<const uint2*>(stg + C::STG_KV + ((j * 2 + kind) * 2 + kh) * 128 + 8 * l16), x);
    float scale = vsc;
    if (kind == 0) {
      rms_rope(x, p.rope ? rope_t + j * 32 + 2 * l16 : nullptr);
      scale = ksc;
    }
    const uint32_t packed = e4m3x4(x[0] / scale, x[1] / scale, x[2] / scale, x[3] / scale);
    *reinterpret_cast<uint32_t*>((kind ? nvs : nks) + j * 128 + kh * 64 + 4 * l16) = packed;
    const long long crow = reinterpret_cast<const long long*>(stg + C::STG_LOC)[j];
    *reinterpret_cast<uint32_t*>((kind ? p.vc : p.kc) + crow * row_bytes + kvh * 64 + 4 * l16) = packed;
  }
  if (s.k1 > s.seq) bar_arrive(3, NT);  // the producer may now copy the new keys
  if (L == 8) fence_async();  // the queries' writers, for consume8's wgmma reads of them
  bar_sync(4, NC);    // the queries are in shared memory; the staging area is read
  if (next != nullptr) stage_rows<L>(p, smem, next->b, next->hg, tid);
}

// V^T task offsets (see vt_task) of this thread for head 0; head 1's are these XOR 64.
struct VtMap {
  int ld[2][4], st[2][4];
  uint32_t sel01, sel23;
};
__device__ __forceinline__ VtMap vt_map(int lane, int wl) {
  VtMap m;
  const int dql = lane & 7, tq = lane >> 3;
  const uint32_t rot = (dql >> 1) & 3;
  const uint32_t ra = rot, rb = (rot + 1) & 3, rc = (rot + 2) & 3, rd = (rot + 3) & 3;
  m.sel01 = ra | ((4 + ra) << 4) | (rb << 8) | ((4 + rb) << 12);
  m.sel23 = rc | ((4 + rc) << 4) | (rd << 8) | ((4 + rd) << 12);
#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int combo = wl * 2 + tau;
    const int b3 = combo & 1, tkb = (combo >> 1) & 1, th = combo >> 2;
    const int dq = b3 * 8 + dql;
    const int p0 = 32 * tkb + 16 * th + 2 * tq;
    const int lchunk = dq >> 2;
    const int rows[4] = {p0, p0 + 1, p0 + 8, p0 + 9};
#pragma unroll
    for (int i = 0; i < 4; ++i) m.ld[tau][i] = swz(rows[i], lchunk) + 4 * (dq & 3);
    const int schunk = 2 * tkb + th;
#pragma unroll
    for (int jx = 0; jx < 4; ++jx) {
      const int d = 4 * dq + static_cast<int>((jx + rot) & 3);
      m.st[tau][jx] = swz(d, schunk) + 4 * tq;
    }
  }
  return m;
}

// L = 1 consumers, one segment. Each warpgroup takes every other tile with both KV heads,
// block-diagonally: QK^T is a 16 x 128 query matrix (rows 0-7 KV head 0's query heads over
// dims 0-63, rows 8-15 KV head 1's over dims 64-127) against the tile's 128-byte key rows, and
// PV is P stacked the same way (rows 0-7 over keys 0-63 of head 0, rows 8-15 over head 1's)
// against V^T rows of 128 bytes (both heads' keys). Warp `sel` of the warpgroup holds those rows
// (off SM sub-partition 0); its other warps carry zeros and help with V^T.
__device__ __forceinline__ void consume1(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                         int lane, uint32_t full_bar, uint32_t empty_bar, const VtMap& vm,
                                         float coef, float (&O)[32], float& m0, float& m1, float& l0, float& l1,
                                         bool prof) {
  using C = Cfg<1>;
  const int g = lane >> 2, q = lane & 3;
  const bool act = wl == 1 + wg;
  const bool rec = prof && act && lane == 0;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t q0a = sbase + C::OFF_Q + par * 1024 + g * 64 + 4 * q;
  const uint32_t q1a = q0a + 8 * 64;
  float S[32];
  // Global tiles s.t0 .. s.t0+nt-1; this warpgroup takes those of its parity.
  const int first = s.t0 + ((s.t0 & 1) != wg ? 1 : 0);
#pragma unroll 1
  for (int tau = first; tau < s.t0 + s.nt; tau += 2) {
    const int st = tau % C::NS;
    if (rec && tau < 127) p.prof[tau * 8 + 3] = clock64();
    mb_wait(full_bar + 8 * st, (tau / C::NS) & 1);
    if (rec && tau < 127) p.prof[tau * 8 + 4] = clock64();
    fence_async();
    uint32_t qa[4][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = act ? lds32(q0a + 32 * ks) : 0u;
      qa[ks][1] = 0u;
      qa[ks][2] = act ? lds32(q0a + 32 * ks + 16) : 0u;
      qa[ks][3] = 0u;
      qa[2 + ks][0] = 0u;
      qa[2 + ks][1] = act ? lds32(q1a + 32 * ks) : 0u;
      qa[2 + ks][2] = 0u;
      qa[2 + ks][3] = act ? lds32(q1a + 32 * ks + 16) : 0u;
    }
    const uint32_t kaddr = sbase + st * STAGE;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      wgmma_rs(S, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], desc_sw128(kaddr + 32 * ks), ks > 0 ? 1 : 0);
    wg_commit();
    // Meanwhile, V^T of both heads into this warpgroup's buffer for the tile.
    const int vb = wg * 2 + ((tau >> 1) & 1);
    const uint8_t* Vs = smem + st * STAGE + TK * 128;
    uint8_t* VT = smem + C::OFF_VT + vb * VTB;
#pragma unroll
    for (int tau2 = 0; tau2 < 2; ++tau2) {
      vt_task(Vs, VT, vm.ld[tau2], vm.st[tau2], vm.sel01, vm.sel23);
      int ld1[4], st1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ld1[i] = vm.ld[tau2][i] ^ 64;
        st1[i] = vm.st[tau2][i] ^ 64;
      }
      vt_task(Vs, VT, ld1, st1, vm.sel01, vm.sel23);
    }
    fence_async();
    wg_wait0();
    mb_arrive(empty_bar + 8 * st);
    if (rec && tau < 127) p.prof[tau * 8 + 5] = clock64();

    uint32_t pa[2][4];
    if (act) {
      const int kt = s.k0 + (tau - s.t0) * TK;
      float al0, al1;
      softmax_tile(S, coef, kt + TK > s.k1, kt, q, INT_MIN, s.k1, INT_MIN, s.k1, m0, m1, l0, l1, al0, al1, pa);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        O[4 * c] *= al0;
        O[4 * c + 1] *= al0;
        O[4 * c + 2] *= al1;
        O[4 * c + 3] *= al1;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) pa[kb][0] = pa[kb][1] = pa[kb][2] = pa[kb][3] = 0u;
    }
    if (rec && tau < 127) p.prof[tau * 8 + 6] = clock64();
    bar_sync(1 + wg, 128);  // the warpgroup's V^T writes are done
    const uint32_t vt = sbase + C::OFF_VT + vb * VTB;
    wg_fence();
    wgmma_rs(O, pa[0][0], 0u, pa[0][2], 0u, desc_sw128(vt), 1);
    wgmma_rs(O, pa[1][0], 0u, pa[1][2], 0u, desc_sw128(vt + 32), 1);
    wgmma_rs(O, 0u, pa[0][1], 0u, pa[0][3], desc_sw128(vt + 64), 1);
    wgmma_rs(O, 0u, pa[1][1], 0u, pa[1][3], desc_sw128(vt + 96), 1);
    wg_commit();
    wg_wait0();
    if (rec && tau < 127) p.prof[tau * 8 + 7] = clock64();
  }
  l0 += __shfl_xor_sync(FULL, l0, 1);
  l1 += __shfl_xor_sync(FULL, l1, 1);
  l0 += __shfl_xor_sync(FULL, l0, 2);
  l1 += __shfl_xor_sync(FULL, l1, 2);
}

// L = 8 V^T: vt_map's two tasks for one head, as two load bases and four store bases (kept in
// registers; recomputing vt_map's sixteen swizzled offsets per tile cost ~100 instructions). Of a
// task's four key rows, the third and fourth are the first and second + 8 rows (+1024 bytes);
// the second task reads chunk ^ 2 (address ^ 32) and writes 32 dims further (+4096 bytes).
// An opaque copy: the compiler must keep the value in a register rather than recompute it.
__device__ __forceinline__ uint32_t pin(uint32_t v) {
  uint32_t r;
  asm volatile("mov.b32 %0, %1;\n" : "=r"(r) : "r"(v));
  return r;
}
struct Vt8 {
  uint32_t l0, l1, s0, s1, s2, s3, sel01, sel23;
};
__device__ __forceinline__ Vt8 vt8_map(const VtMap& vm, int wg) {
  const uint32_t x = static_cast<uint32_t>(wg) * 64u;  // the head's half of the 128-byte rows
  Vt8 m;
  m.l0 = static_cast<uint32_t>(vm.ld[0][0]) ^ x;
  m.l1 = static_cast<uint32_t>(vm.ld[0][1]) ^ x;
  m.s0 = static_cast<uint32_t>(vm.st[0][0]) ^ x;
  m.s1 = static_cast<uint32_t>(vm.st[0][1]) ^ x;
  m.s2 = static_cast<uint32_t>(vm.st[0][2]) ^ x;
  m.s3 = static_cast<uint32_t>(vm.st[0][3]) ^ x;
  m.sel01 = vm.sel01;
  m.sel23 = vm.sel23;
  // Loop-invariant: without pinning, the compiler recomputes them from the lane id every tile.
  m.l0 = pin(m.l0);
  m.l1 = pin(m.l1);
  m.s0 = pin(m.s0);
  m.s1 = pin(m.s1);
  m.s2 = pin(m.s2);
  m.s3 = pin(m.s3);
  m.sel01 = pin(m.sel01);
  m.sel23 = pin(m.sel23);
  return m;
}
template <int OFF>
__device__ __forceinline__ uint32_t lds_at(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1+%2];\n" : "=r"(v) : "r"(a), "n"(OFF));
  return v;
}
template <int OFF>
__device__ __forceinline__ void sts_at(uint32_t a, uint32_t v) {
  asm volatile("st.shared.b32 [%0+%1], %2;\n" ::"r"(a), "n"(OFF), "r"(v));
}
// vsrc: shared address of the stage's V rows; vdst: of the V^T buffer.
__device__ __forceinline__ void vt8_tile(uint32_t vsrc, uint32_t vdst, const Vt8& m) {
  const uint32_t a0 = vsrc + m.l0, a1 = vsrc + m.l1;
  const uint32_t b0 = a0 ^ 32u, b1 = a1 ^ 32u;
  const uint32_t r0 = lds_at<0>(a0), r1 = lds_at<0>(a1), r2 = lds_at<1024>(a0), r3 = lds_at<1024>(a1);
  const uint32_t u0 = lds_at<0>(b0), u1 = lds_at<0>(b1), u2 = lds_at<1024>(b0), u3 = lds_at<1024>(b1);
  const uint32_t d0 = vdst + m.s0, d1 = vdst + m.s1, d2 = vdst + m.s2, d3 = vdst + m.s3;
  {
    const uint32_t t0 = prmt(r0, r1, m.sel01), t1 = prmt(r2, r3, m.sel01);
    const uint32_t t2 = prmt(r0, r1, m.sel23), t3 = prmt(r2, r3, m.sel23);
    sts_at<0>(d0, prmt(t0, t1, 0x5410u));
    sts_at<0>(d1, prmt(t0, t1, 0x7632u));
    sts_at<0>(d2, prmt(t2, t3, 0x5410u));
    sts_at<0>(d3, prmt(t2, t3, 0x7632u));
  }
  {
    const uint32_t t0 = prmt(u0, u1, m.sel01), t1 = prmt(u2, u3, m.sel01);
    const uint32_t t2 = prmt(u0, u1, m.sel23), t3 = prmt(u2, u3, m.sel23);
    sts_at<4096>(d0, prmt(t0, t1, 0x5410u));
    sts_at<4096>(d1, prmt(t0, t1, 0x7632u));
    sts_at<4096>(d2, prmt(t2, t3, 0x5410u));
    sts_at<4096>(d3, prmt(t2, t3, 0x7632u));
  }
}

// ldmatrix .trans / stmatrix, four 8 x 8 b16 matrices: lane l gives the address of row l & 7 of
// matrix l >> 3; thread t holds (rows 2 (t & 3), +1; column t >> 2) of each matrix after the
// .trans load, and gives (row t >> 2; columns 2 (t & 3), +1) of each to the store.
template <int OFF>
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4+%5];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a), "n"(OFF));
}
template <int OFF>
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0+%1], {%2, %3, %4, %5};\n" ::"r"(a), "n"(OFF), "r"(r0),
               "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
// One tile of the warp's 32 dims of head h: per 16-key group g, an ldmatrix .trans of keys
// 16g + 0..7 and + 8..15 (matrices 0, 1) at 16 dims, and of the next 16 dims (2, 3). Its thread
// t then holds, of dims 2c, 2c + 1 (c = t >> 2) and keys 2j, 2j + 1 (j = t & 3), those keys and
// keys + 8: the V^T word of either dim at wgmma k-positions 4j .. 4j + 3 of the group (keys
// 2j, 2j + 1, 2j + 8, 2j + 9: vt_map's order), which is the thread's part of row c of an stmatrix.
// The rows are dims 2c + e, e = (c >= 4) in the first matrix of each 16 dims and the other dim in
// the second, so that both matrices' rows fall in distinct swizzle chunks (no bank conflicts).
struct Vtx {
  uint32_t ld, st[4], sel1, sel2;
};
__device__ __forceinline__ Vtx vtx_map(uint32_t sbase, int h, int db, int lane) {
  using C = Cfg<8>;
  Vtx x;
  const int m = lane >> 3, r = lane & 7, c = lane >> 2;
  x.ld = static_cast<uint32_t>((8 * (m & 1) + r) * 128 + (((4 * h + db + (m >> 1)) ^ r) << 4));
  const int d = 16 * (db + (m >> 1)) + 2 * r + ((m & 1) ^ (r >= 4 ? 1 : 0));
#pragma unroll
  for (int g = 0; g < 4; ++g) x.st[g] = pin(sbase + C::OFF_VT + d * 128 + (((4 * h + g) ^ (d & 7)) << 4));
  x.sel1 = pin(c >= 4 ? 0x7531u : 0x6420u);
  x.sel2 = pin(c >= 4 ? 0x6420u : 0x7531u);
  x.ld = pin(x.ld);
  return x;
}
__device__ __forceinline__ void vtx_ld(uint32_t vsrc, const Vtx& x, uint32_t (&R)[16]) {
  ldsm4t<0>(vsrc + x.ld, R);
  ldsm4t<2048>(vsrc + x.ld, R + 4);
  ldsm4t<4096>(vsrc + x.ld, R + 8);
  ldsm4t<6144>(vsrc + x.ld, R + 12);
}
template <int OFF>
__device__ __forceinline__ void vtx_st(const Vtx& x, const uint32_t (&R)[16]) {
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t* q = R + 4 * g;
    stsm4<OFF>(x.st[g], prmt(q[0], q[1], x.sel1), prmt(q[0], q[1], x.sel2), prmt(q[2], q[3], x.sel1),
               prmt(q[2], q[3], x.sel2));
  }
}

// A consumer warp's tile (all 16 values live at once would spill attn_bal's consumers): each
// group's store goes as soon as its load and the next one's are issued.
__device__ __forceinline__ void vtx_tile(uint32_t vsrc, const Vtx& x) {
  uint32_t R[16];
  const uint32_t a = vsrc + x.ld;
  auto st = [&](int g) {
    const uint32_t* q = R + 4 * g;
    stsm4<0>(x.st[g], prmt(q[0], q[1], x.sel1), prmt(q[0], q[1], x.sel2), prmt(q[2], q[3], x.sel1),
             prmt(q[2], q[3], x.sel2));
  };
  ldsm4t<0>(a, R);
  ldsm4t<2048>(a, R + 4);
  st(0);
  ldsm4t<4096>(a, R + 8);
  st(1);
  ldsm4t<6144>(a, R + 12);
  st(2);
  st(3);
}

// L = 8 in pairs: the V^T warpgroup. Warps 2h and 2h + 1 build KV head h's half of the pair's two
// V^T buffers (dims 32 (xw & 1) .. + 31 each: vtx_map, below), for warpgroup h of the consumers, which wait on vt_full[h] before their PV and arrive on vt_empty[h] once that
// PV has run. The stage goes back to the producer (with the consumers' arrivals for its keys)
// as soon as its values are in registers. Not the producer's warps: a proxy fence waits for the
// thread's own cp.async copies in flight.
constexpr bool kKF = true;
__device__ __forceinline__ void transpose8(const Params& p, uint8_t* smem, const Seg* segs, int nseg, int xw,
                                           int lane, uint32_t full_bar, uint32_t empty_bar, uint32_t vt_bar,
                                           bool prof) {
  using C = Cfg<8>;
  const bool rec = kProf && prof && xw == 0 && lane == 0;  // debug: entries 3072 + 4 n + 0..2
  const int h = xw >> 1;
  const uint32_t sbase = smem_u32(smem);
  const Vtx x = vtx_map(sbase, h, 2 * (xw & 1), lane);
  const uint32_t vtf = vt_bar + 8 * h, vte = vt_bar + 16 + 8 * h, kfb = vt_bar + 32 + 16 * h;
  {
    // Head h's half of both buffers' ones rows (never overwritten): 2 x 8 rows x 64 bytes.
    const int t = (xw & 1) * 32 + lane;
    *reinterpret_cast<uint4*>(smem + C::OFF_VT + (t >> 5) * C::VTS + VTB + ((t >> 2) & 7) * 128 + h * 64 +
                              (t & 3) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
  auto full = [&](int t) { mb_wait(full_bar + 8 * stg(t), (static_cast<uint32_t>(t) / C::NS) & 1); };
  int n = 0;  // pairs so far, over the segments
#pragma unroll 1
  for (int si = 0; si < nseg; ++si) {
    const int t0 = segs[si].t0, last = t0 + segs[si].nt - 1;
#pragma unroll 1
    for (int ta = t0; ta <= last; ta += 2, ++n) {
      const int tb = min(ta + 1, last);  // as consume8: an odd segment's last pair repeats its tile
      uint32_t ra[16], rb[16];
      full(ta);
      if (tb != ta) full(tb);
      if (kKF) {
        // The pair's cp.async-written keys, for the consumers' QK. Two barriers by pair parity:
        // pair n + 1's arrive may come before the consumers' wait for pair n's (pair n waits for
        // no PV, nor does a segment's first pair for one of the same segment), never n + 2's.
        fence_async();
        mb_arrive(kfb + 8 * (n & 1));
      }
      vtx_ld(sbase + stg(ta) * STAGE + TK * 128, x, ra);
      mb_arrive(empty_bar + 8 * stg(ta));
      vtx_ld(sbase + stg(tb) * STAGE + TK * 128, x, rb);
      if (tb != ta) mb_arrive(empty_bar + 8 * stg(tb));
      if (n > 0) mb_wait(vte, static_cast<uint32_t>(n - 1) & 1);  // the previous pair's PV is done
      if (rec && n < 64) p.prof[3072 + 4 * n] = clock64();
      vtx_st<0>(x, ra);
      vtx_st<C::VTS>(x, rb);
      if (rec && n < 64) p.prof[3072 + 4 * n + 1] = clock64();
      fence_async();
      mb_arrive(vtf);
      if (rec && n < 64) p.prof[3072 + 4 * n + 2] = clock64();
    }
  }
}

// L = 8 consumers, one segment, a tile at a time (v12's; consume8 below takes pairs). Warpgroup
// wg serves KV head wg: 64 rows = 8 tokens x 8 query heads; warp wl holds rows (token 2wl, head g)
// and (token 2wl + 1, head g).
__device__ __forceinline__ void consume8_1(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                         int lane, uint32_t full_bar, uint32_t empty_bar, const VtMap& vm,
                                         float coef, float (&O)[32], float& m0, float& m1, float& l0, float& l1,
                                         bool prof) {
  using C = Cfg<8>;
  const bool rec = kProf && prof && wg == 0 && wl == 0 && lane == 0;
  const int g = lane >> 2, q = lane & 3;
  const int j0 = 2 * wl, j1 = 2 * wl + 1;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t q0a = sbase + C::OFF_Q + par * 8 * 1024 + j0 * 1024 + (wg * 8 + g) * 64 + 4 * q;
  const uint32_t q1a = q0a + 1024;
  const uint32_t qsw = ((g >> 1) & 3) << 4;  // the row's chunk swizzle (SWIZZLE_64B)
  // Row r = token j attends to keys [lo_j, hi_j).
  const int W = p.window;
  const int lo0 = W > 0 ? s.seq + j0 - W + 1 : INT_MIN, lo1 = W > 0 ? s.seq + j1 - W + 1 : INT_MIN;
  const int hi0 = min(s.k1, s.seq + j0 + 1), hi1 = min(s.k1, s.seq + j1 + 1);
  const int lomax = max(lo0, lo1), himin = min(hi0, hi1);
  const Vt8 v8 = vt8_map(vm, wg);
  // This warpgroup's half of both V^T buffers' ones rows (never overwritten; published by the
  // proxy fence and warpgroup barrier before the first PV).
  {
    const int t = wl * 32 + lane;  // 128 threads, 2 buffers x 8 rows x 64 bytes = 8 bytes each
    *reinterpret_cast<uint2*>(smem + C::OFF_VT + (t >> 6) * C::VTS + VTB + ((t >> 3) & 7) * 128 + wg * 64 +
                              (t & 7) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
  float Ls[4] = {0.f, 0.f, 0.f, 0.f};  // columns 64-71 of the PV: the rows' sums of P
  // Each tile's PV stays in flight through the next tile's wait, QK and V^T. The warpgroups'
  // softmax phases (MUFU-bound) alternate, named barriers 5 (warpgroup 0's turn) and 6 (1's),
  // so that one's exponentials overlap the other's matrix work and transposes.
  // A tile's QK operands (the query fragments, reloaded per tile against the ptxas register
  // reuse bug, and the key descriptors) are set up before the previous PV is issued: ptxas
  // serializes wgmma when their input registers are written while one is in flight.
  const int last = s.t0 + s.nt - 1;
  uint32_t qa[2][4];
  uint64_t kd0, kd1;
  auto prep = [&](int tau) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = lds32(q0a + ((32 * ks) ^ qsw));  // the queries' SWIZZLE_64B layout
      qa[ks][1] = lds32(q1a + ((32 * ks) ^ qsw));
      qa[ks][2] = lds32(q0a + ((32 * ks + 16) ^ qsw));
      qa[ks][3] = lds32(q1a + ((32 * ks + 16) ^ qsw));
    }
    const uint32_t kaddr = sbase + (tau % C::NS) * STAGE + wg * 64;
    kd0 = desc_sw128(kaddr);
    kd1 = desc_sw128(kaddr + 32);
  };
  // fence.proxy.async compiles to MEMBAR.ALL.CTA, which also waits for in-flight wgmma. So each
  // tile has one fence, right after the wait (nothing in flight): it publishes the next tile's
  // V^T stores and its cp.async-written keys (their full barrier was waited before) to the
  // async proxy. The next tile's QK is issued with this tile's PV.
  float S[32];
  mb_wait(full_bar + 8 * (s.t0 % C::NS), (s.t0 / C::NS) & 1);
  vt8_tile(sbase + (s.t0 % C::NS) * STAGE + TK * 128, sbase + C::OFF_VT + (s.t0 & 1) * C::VTS, v8);
  fence_async();
  prep(s.t0);
  fence_regs(O);  // their initial values are set before the first wgmma's stage opens
  fence_regs(Ls);
  wg_fence();
  wgmma_rs(S, qa[0][0], qa[0][1], qa[0][2], qa[0][3], kd0, 0);
  wgmma_rs(S, qa[1][0], qa[1][1], qa[1][2], qa[1][3], kd1, 1);
  wg_commit();
#pragma unroll 1
  for (int tau = s.t0; tau <= last; ++tau) {
    const int st = tau % C::NS;
    if (rec && tau < 127) p.prof[tau * 8 + 3] = clock64();
    wg_wait0();  // this tile's QK and the previous tile's PV
    fence_regs(S);
    fence_regs(O);
    fence_regs(Ls);
    mb_arrive(empty_bar + 8 * st);  // its V^T was made with the previous tile
    if (rec && tau < 127) p.prof[tau * 8 + 4] = clock64();
    if (tau < last) {
      const int sn = (tau + 1) % C::NS;
      mb_wait(full_bar + 8 * sn, ((tau + 1) / C::NS) & 1);
      // The next tile's head of V^T, into the buffer the previous tile's (finished) PV read.
      vt8_tile(sbase + sn * STAGE + TK * 128, sbase + C::OFF_VT + ((tau + 1) & 1) * C::VTS, v8);
      fence_async();
    }
    if (rec && tau < 127) p.prof[tau * 8 + 5] = clock64();

    uint32_t pa[2][4];
    const int kt = s.k0 + (tau - s.t0) * TK;
    const bool need_mask = kt < lomax || kt + TK > himin;
    float al0, al1;
    if (wg == 1 || tau > s.t0) bar_sync(5 + wg, 256);
    softmax_tile<false>(S, coef, need_mask, kt, q, lo0, hi0, lo1, hi1, m0, m1, l0, l1, al0, al1, pa);
    if (wg == 0 || tau < last) bar_arrive(6 - wg, 256);
    if (__any_sync(FULL, al0 != 1.f || al1 != 1.f)) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        O[4 * c] *= al0;
        O[4 * c + 1] *= al0;
        O[4 * c + 2] *= al1;
        O[4 * c + 3] *= al1;
      }
      Ls[0] *= al0;
      Ls[1] *= al0;
      Ls[2] *= al1;
      Ls[3] *= al1;
    }
    if (rec && tau < 127) p.prof[tau * 8 + 6] = clock64();
    bar_sync(1 + wg, 128);  // the warpgroup's V^T writes (this tile's and the next's) are done
    const uint32_t vt = sbase + C::OFF_VT + (tau & 1) * C::VTS + wg * 64;
    const uint64_t vd0 = desc_sw128(vt), vd1 = desc_sw128(vt + 32);
    if (tau < last) prep(tau + 1);
    wg_fence();
    wgmma_rs72(O, Ls, pa[0][0], pa[0][1], pa[0][2], pa[0][3], vd0);
    wgmma_rs72(O, Ls, pa[1][0], pa[1][1], pa[1][2], pa[1][3], vd1);
    // Unconditional (a wgmma on a divergent path makes ptxas serialize them all): after the
    // last tile it rereads that tile's stage, and its result is never used.
    wgmma_rs(S, qa[0][0], qa[0][1], qa[0][2], qa[0][3], kd0, 0);
    wgmma_rs(S, qa[1][0], qa[1][1], qa[1][2], qa[1][3], kd1, 1);
    wg_commit();
    if (rec && tau < 127) p.prof[tau * 8 + 7] = clock64();
  }
  wg_wait0();
  fence_regs(O);
  fence_regs(Ls);
  l0 = Ls[0];  // every column of the ones block holds the row's sum
  l1 = Ls[2];
}

// L = 8 works on pairs of tiles, 128 keys: S0 holds keys kt + 8c + 2q (+1) as in softmax_tile, S1
// the same 64 keys further. One max, rescale, barrier, proxy fence and wgmma wait per pair halves
// the per-tile fixed costs and doubles the softmax's independent work.
// Which of a pair's 16 P words (bit 4 i + w: i = 2 tile + kb, w as pa's index) take e4m3_poly,
// the rest ex2 + cvt (F2FP runs on the ALU pipe; MUFU is 4 lanes per SMSP): a few, so that the
// exponential bursts are not MUFU-bound, but not so many that issue slots become the limit. Rows
// balanced (w even: row 0, odd: row 1).
constexpr uint32_t kPoly8 = 0x0000u;
// 1: the warpgroups' exponential phases alternate (named barriers 5: warpgroup 0's turn, 6: 1's),
// the turn passing right after them; 2: passing after the wgmma issue, which consumes them.
constexpr int kPP8 = 2;

// The masks and the running maxes m (mo: their values before the pair); mu is the exponent's
// reference (0 while a row has seen only masked keys). The output's rescale factors are
// 2^(mo - mu), 1 unless mo != mu: the callers compute them only then, which keeps their MUFU
// latency out of the chain from the maxes to the vote.
__device__ __forceinline__ void softmax8_max(float (&S0)[32], float (&S1)[32], float coef, bool need_mask, int kt,
                                             int q, int lo0, int hi0, int lo1, int hi1, float& m0, float& m1,
                                             float& mo0, float& mo1, float& mu0, float& mu1) {
  if (need_mask) {
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const int s = kt + 8 * (e >> 2) + 2 * q + (e & 1), u = s + TK;
      const bool ok0 = (e & 2) ? (s >= lo1 && s < hi1) : (s >= lo0 && s < hi0);
      const bool ok1 = (e & 2) ? (u >= lo1 && u < hi1) : (u >= lo0 && u < hi0);
      if (!ok0) S0[e] = -INFINITY;
      if (!ok1) S1[e] = -INFINITY;
    }
  }
  // Four independent chains (two rows x two tiles).
  float a0 = fmaxf(S0[0], S0[1]), a1 = fmaxf(S0[2], S0[3]), b0 = fmaxf(S1[0], S1[1]), b1 = fmaxf(S1[2], S1[3]);
#pragma unroll
  for (int c = 1; c < 8; ++c) {
    a0 = fmaxf(a0, fmaxf(S0[4 * c], S0[4 * c + 1]));
    a1 = fmaxf(a1, fmaxf(S0[4 * c + 2], S0[4 * c + 3]));
    b0 = fmaxf(b0, fmaxf(S1[4 * c], S1[4 * c + 1]));
    b1 = fmaxf(b1, fmaxf(S1[4 * c + 2], S1[4 * c + 3]));
  }
  float mx0 = fmaxf(a0, b0), mx1 = fmaxf(a1, b1);
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
  mx0 *= coef;
  mx1 *= coef;
  const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
  mu0 = (mn0 == -INFINITY) ? 0.f : mn0;
  mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
  mo0 = m0;
  mo1 = m1;
  m0 = mn0;
  m1 = mn1;
}
// P = 2^(s coef - mu + 8) as E4M3 wgmma A fragments: pa[2 tile + kb] as softmax_tile's pa[kb].
// attn_bal's variant: the rescale factors al computed with the maxes (its consumers measured
// faster so at 1230 MHz, v16f/v32f; attn_kernel's consume8 takes the deferred factors above).
__device__ __forceinline__ void softmax8_max_al(float (&S0)[32], float (&S1)[32], float coef, bool need_mask, int kt,
                                             int q, int lo0, int hi0, int lo1, int hi1, float& m0, float& m1,
                                             float& al0, float& al1, float& mu0, float& mu1) {
  if (need_mask) {
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const int s = kt + 8 * (e >> 2) + 2 * q + (e & 1), u = s + TK;
      const bool ok0 = (e & 2) ? (s >= lo1 && s < hi1) : (s >= lo0 && s < hi0);
      const bool ok1 = (e & 2) ? (u >= lo1 && u < hi1) : (u >= lo0 && u < hi0);
      if (!ok0) S0[e] = -INFINITY;
      if (!ok1) S1[e] = -INFINITY;
    }
  }
  // Four independent chains (two rows x two tiles).
  float a0 = fmaxf(S0[0], S0[1]), a1 = fmaxf(S0[2], S0[3]), b0 = fmaxf(S1[0], S1[1]), b1 = fmaxf(S1[2], S1[3]);
#pragma unroll
  for (int c = 1; c < 8; ++c) {
    a0 = fmaxf(a0, fmaxf(S0[4 * c], S0[4 * c + 1]));
    a1 = fmaxf(a1, fmaxf(S0[4 * c + 2], S0[4 * c + 3]));
    b0 = fmaxf(b0, fmaxf(S1[4 * c], S1[4 * c + 1]));
    b1 = fmaxf(b1, fmaxf(S1[4 * c + 2], S1[4 * c + 3]));
  }
  float mx0 = fmaxf(a0, b0), mx1 = fmaxf(a1, b1);
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
  mx0 *= coef;
  mx1 *= coef;
  const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
  mu0 = (mn0 == -INFINITY) ? 0.f : mn0;
  mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
  al0 = ex2(m0 - mu0);
  al1 = ex2(m1 - mu1);
  m0 = mn0;
  m1 = mn1;
}
// P = 2^(s coef - mu + 8) as E4M3 wgmma A fragments: pa[2 tile + kb] as softmax_tile's pa[kb].

__device__ __forceinline__ void softmax8_exp(const float (&S0)[32], const float (&S1)[32], float coef, float c16,
                                             float mu0, float mu1, uint32_t (&pa)[4][4]) {
  const float sh0 = mu0 - 8.f, sh1 = mu1 - 8.f;
  const float b0 = fmaf(mu0, -0.0625f, 0.9375f), b1 = fmaf(mu1, -0.0625f, 0.9375f);  // (7 - sh) / 16
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float* s = (i < 2 ? S0 : S1) + 16 * (i & 1);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int o = (w >> 1) * 8 + (w & 1) * 2;
      const float sh = (w & 1) ? sh1 : sh0, b = (w & 1) ? b1 : b0;
      if ((kPoly8 >> (4 * i + w)) & 1u)
        pa[i][w] = e4m3_poly4(s[o], s[o + 1], s[o + 4], s[o + 5], c16, b);
      else
        pa[i][w] = e4m3x4(ex2(fmaf(s[o], coef, -sh)), ex2(fmaf(s[o + 1], coef, -sh)), ex2(fmaf(s[o + 4], coef, -sh)),
                          ex2(fmaf(s[o + 5], coef, -sh)));
    }
  }
}
// softmax8_exp's half h (tile h of the pair: pa[2 h], pa[2 h + 1]).
template <int H, uint32_t LM>
__device__ __forceinline__ void softmax8_exp_h(const float (&S0)[32], const float (&S1)[32], float coef, float c16,
                                               float mu0, float mu1, uint32_t (&pa)[4][4]) {
  const float sh0 = mu0 - 8.f, sh1 = mu1 - 8.f;
  const float b0 = fmaf(mu0, -0.0625f, 0.9375f), b1 = fmaf(mu1, -0.0625f, 0.9375f);
#pragma unroll
  for (int i = 2 * H; i < 2 * H + 2; ++i) {
    const float* s = (i < 2 ? S0 : S1) + 16 * (i & 1);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int o = (w >> 1) * 8 + (w & 1) * 2;
      const float sh = (w & 1) ? sh1 : sh0, b = (w & 1) ? b1 : b0;
      if ((LM >> (4 * i + w)) & 1u)
        pa[i][w] = e4m3_poly4(s[o], s[o + 1], s[o + 4], s[o + 5], c16, b);
      else
      pa[i][w] = e4m3x4(ex2(fmaf(s[o], coef, -sh)), ex2(fmaf(s[o + 1], coef, -sh)), ex2(fmaf(s[o + 4], coef, -sh)),
                        ex2(fmaf(s[o + 5], coef, -sh)));
    }
  }
}
// desc_sw128 from its low word, the address field: shared addresses are below 256 KB, so adding
// a 16-byte multiple to the word moves the address.
__device__ __forceinline__ uint64_t desc_lo(uint32_t lo) { return (static_cast<uint64_t>(0x40000040u) << 32) | lo; }

// L = 8 consumers, one segment. Warpgroup wg serves KV head wg: 64 rows = 8 tokens x 8 query
// heads; warp wl holds rows (token 2wl, head g) and (token 2wl + 1, head g).
__device__ __forceinline__ void consume8(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                         int lane, uint32_t full_bar, uint32_t empty_bar, const VtMap& vm,
                                         float coef, float (&O)[32], float& m0, float& m1, float& l0, float& l1,
                                         bool prof) {
  using C = Cfg<8>;
  const bool rec = kProf && prof && wg == 0 && wl == 0 && lane == 0;
  const int g = lane >> 2, q = lane & 3;
  const int j0 = 2 * wl, j1 = 2 * wl + 1;
  // Warp-uniform values broadcast from lane 0, so that ptxas builds the wgmma descriptors in
  // uniform registers: otherwise each QGMMA waits for R2UR moves into the registers the previous
  // one is still reading.
  const uint32_t sbase = __shfl_sync(FULL, smem_u32(smem), 0);
  const int uwg = __shfl_sync(FULL, wg, 0), upar = __shfl_sync(FULL, par, 0);
  // The queries as wgmma's A operand in shared memory (SWIZZLE_64B, seg_prologue's layout): this
  // warpgroup's heads of token 0 are the first 8-row atom, token j's 1024 bytes on.
  const uint64_t qdesc = desc_sw64(sbase + C::OFF_Q + upar * 8 * 1024 + uwg * 512);
  // Row r = token j attends to keys [lo_j, hi_j).
  const int W = p.window;
  const int lo0 = W > 0 ? s.seq + j0 - W + 1 : INT_MIN, lo1 = W > 0 ? s.seq + j1 - W + 1 : INT_MIN;
  const int hi0 = min(s.k1, s.seq + j0 + 1), hi1 = min(s.k1, s.seq + j1 + 1);
  const int lomax = max(lo0, lo1), himin = min(hi0, hi1);
  const int t0 = __shfl_sync(FULL, s.t0, 0), k0 = s.k0;  // (the asm memory clobbers would reload s)
  const int last = t0 + __shfl_sync(FULL, s.nt, 0) - 1;
  const float c16 = coef * 0.0625f;
  // Warp wl builds dims 32 (wl & 1) .. + 31 of head wg in the V^T buffer of the pair's tile wl >> 1
  // (ldmatrix .trans / stmatrix: vtx_map; the tile's buffer offset rides in the store addresses).
  const Vtx vx = vtx_map(sbase + (wl >> 1) * C::VTS, wg, 2 * (wl & 1), lane);
  // This warpgroup's half of both V^T buffers' ones rows (never overwritten; published by the
  // proxy fence and warpgroup barrier before the first PV).
  {
    const int t = wl * 32 + lane;  // 128 threads, 2 buffers x 8 rows x 64 bytes = 8 bytes each
    *reinterpret_cast<uint2*>(smem + C::OFF_VT + (t >> 6) * C::VTS + VTB + ((t >> 3) & 7) * 128 + wg * 64 +
                              (t & 7) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
  float Ls[4] = {0.f, 0.f, 0.f, 0.f};  // columns 64-71 of the PV: the rows' sums of P
  // Pairs (ta, tb = ta + 1): an odd segment's last pair repeats its tile as a fully masked tb (the
  // stage's real data, so the V^T stays finite, and P = 0). Per pair: wait for its QK and the
  // previous pair's PV (issued together; a wait_group 1 between them makes ptxas serialize all
  // wgmma), the maxes, the pair's V^T (into buffers 0 and 1, which that PV read) next to its
  // exponentials, one proxy fence (nothing in flight: MEMBAR.ALL.CTA would wait for wgmma) for
  // those stores and the next pair's cp.async-written keys, then the next QK and this PV.
  // The QK's key descriptors are set before any wgmma is in flight: ptxas serializes them otherwise.
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
  auto full = [&](int t) { mb_wait(full_bar + 8 * stg(t), (static_cast<uint32_t>(t) / C::NS) & 1); };
  const uint32_t dk = static_cast<uint32_t>(desc_sw128(sbase + uwg * 64));            // stage 0's keys
  const uint32_t dv = static_cast<uint32_t>(desc_sw128(sbase + C::OFF_VT + uwg * 64));  // V^T buffer 0
  uint32_t ka, kb;
  auto prep = [&](int ta, int tb) {
    ka = dk + stg(ta) * (STAGE >> 4);
    kb = dk + stg(tb) * (STAGE >> 4);
  };
  // Both operands from shared memory: an RS QK must read its query fragments into registers per
  // pair (8 LDS queued behind the exponentials' MUFU work) and runs at ~45% of the FP8 peak.
  auto qk = [&](float (&S)[32], uint32_t kd) {
    wgmma_ss(S, qdesc, desc_lo(kd), 0);
    wgmma_ss(S, qdesc + 2, desc_lo(kd + 2), 1);
  };
  float S0[32], S1[32];
  {
    const int tb = min(t0 + 1, last);
    full(tb);  // (and so t0's: see the loop's key wait)
    fence_async();
    prep(t0, tb);
  }
  fence_regs(O);  // their initial values are set before the first wgmma's stage opens
  fence_regs(Ls);
  wg_fence();
  qk(S0, ka);
  qk(S1, kb);
  wg_commit();
#pragma unroll 1
  for (int ta = t0; ta <= last; ta += 2) {
    const int tb = min(ta + 1, last);
    const int na = ta + 2, nb = min(ta + 3, last);  // the next pair, if na <= last
    if (rec && ta < 127) p.prof[ta * 8 + 3] = clock64();
    wg_wait0();  // this pair's QK and the previous pair's PV: O and the V^T buffers are free
    fence_regs(S0);
    fence_regs(S1);
    fence_regs(O);
    fence_regs(Ls);
    if (rec && ta < 127) p.prof[ta * 8 + 4] = clock64();
    // The V^T first, so that the stages go back to the producer at once (its keys went to the
    // QK; the arrive releases the loads of its values): the producer's bytes in flight, not the
    // consumers, bound the long shapes.
    vtx_tile(sbase + stg(wl >= 2 ? tb : ta) * STAGE + TK * 128, vx);  // warps 0, 1: tile ta; 2, 3: tb
    mb_arrive(empty_bar + 8 * stg(ta));
    if (tb != ta) mb_arrive(empty_bar + 8 * stg(tb));
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 7] = clock64();
    const int kt = k0 + (ta - t0) * TK;
    const bool need_mask = kt < lomax || kt + 2 * TK > himin;  // includes a repeated tb
    float mo0, mo1, mu0, mu1;
    softmax8_max(S0, S1, coef, need_mask, kt, q, lo0, hi0, lo1, hi1, m0, m1, mo0, mo1, mu0, mu1);
    if (rec && ta < 127) p.prof[ta * 8 + 5] = clock64();
    if (__any_sync(FULL, mo0 != mu0 || mo1 != mu1)) {  // else the factors are 1
      const float al0 = ex2(mo0 - mu0), al1 = ex2(mo1 - mu1);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        O[4 * c] *= al0;
        O[4 * c + 1] *= al0;
        O[4 * c + 2] *= al1;
        O[4 * c + 3] *= al1;
      }
      Ls[0] *= al0;
      Ls[1] *= al0;
      Ls[2] *= al1;
      Ls[3] *= al1;
    }
    uint32_t pa[4][4];
    // The next pair's keys, before the turn: nb's phase alone. Each producer thread copies nb
    // after na, and nb's copy-tracking arrive fires only once all its earlier copies have
    // landed (its plain arrive releases its earlier stores), so nb's phase implies na's, with
    // na's data visible. One barrier test per pair: each takes ~100 cycles even when complete.
    if (na <= last) full(nb);
    const bool first = ta == t0, lastp = ta + 2 > last;
    if (kPP8 && (wg == 1 || !first)) bar_sync(5 + wg, 256);
    softmax8_exp(S0, S1, coef, c16, mu0, mu1, pa);
    if (kPP8 == 1 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 6] = clock64();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 3] = clock64();
    prep(min(na, last), nb);  // unconditional, so that qa and the descriptors die in between
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 4] = clock64();
    fence_async();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 5] = clock64();
    bar_sync(1 + wg, 128);  // the warpgroup's V^T stores are fenced
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 6] = clock64();
    wg_fence();
    // Unconditional (a wgmma on a divergent path makes ptxas serialize them all): after the last
    // pair it rereads that pair's stages, and its result is never used.
    wgmma_rs72(O, Ls, pa[0][0], pa[0][1], pa[0][2], pa[0][3], desc_lo(dv));
    wgmma_rs72(O, Ls, pa[1][0], pa[1][1], pa[1][2], pa[1][3], desc_lo(dv + 2));
    wgmma_rs72(O, Ls, pa[2][0], pa[2][1], pa[2][2], pa[2][3], desc_lo(dv + (C::VTS >> 4)));
    wgmma_rs72(O, Ls, pa[3][0], pa[3][1], pa[3][2], pa[3][3], desc_lo(dv + (C::VTS >> 4) + 2));
    qk(S0, ka);
    qk(S1, kb);
    wg_commit();
    if (kPP8 == 2 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 7] = clock64();
  }
  wg_wait0();
  fence_regs(O);
  fence_regs(Ls);
  l0 = Ls[0];  // every column of the ones block holds the row's sum
  l1 = Ls[2];
}

// attn_bal's consume8 (softmax8_max_al's rescale factors).
template <bool SG>
__device__ __forceinline__ void consume8_al(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                         int lane, uint32_t full_bar, uint32_t empty_bar, const VtMap& vm,
                                         float coef, float (&O)[32], float& m0, float& m1, float& l0, float& l1,
                                         bool prof) {
  using C = Cfg<8>;
  const bool rec = kProf && prof && wg == 0 && wl == 0 && lane == 0;
  const int g = lane >> 2, q = lane & 3;
  const int j0 = 2 * wl, j1 = 2 * wl + 1;
  // Warp-uniform values broadcast from lane 0, so that ptxas builds the wgmma descriptors in
  // uniform registers: otherwise each QGMMA waits for R2UR moves into the registers the previous
  // one is still reading.
  const uint32_t sbase = __shfl_sync(FULL, smem_u32(smem), 0);
  const int uwg = __shfl_sync(FULL, wg, 0), upar = __shfl_sync(FULL, par, 0);
  // The queries as wgmma's A operand in shared memory (SWIZZLE_64B, seg_prologue's layout): this
  // warpgroup's heads of token 0 are the first 8-row atom, token j's 1024 bytes on.
  const uint64_t qdesc = desc_sw64(sbase + C::OFF_Q + upar * 8 * 1024 + uwg * 512);
  // Row r = token j attends to keys [lo_j, hi_j).
  const int W = p.window;
  const int lo0 = W > 0 ? s.seq + j0 - W + 1 : INT_MIN, lo1 = W > 0 ? s.seq + j1 - W + 1 : INT_MIN;
  const int hi0 = min(s.k1, s.seq + j0 + 1), hi1 = min(s.k1, s.seq + j1 + 1);
  const int lomax = max(lo0, lo1), himin = min(hi0, hi1);
  const int t0 = __shfl_sync(FULL, s.t0, 0), k0 = s.k0;  // (the asm memory clobbers would reload s)
  const int last = t0 + __shfl_sync(FULL, s.nt, 0) - 1;
  const float c16 = coef * 0.0625f;
  // Warp wl builds dims 32 (wl & 1) .. + 31 of head wg in the V^T buffer of the pair's tile wl >> 1
  // (ldmatrix .trans / stmatrix: vtx_map; the tile's buffer offset rides in the store addresses).
  const Vtx vx = vtx_map(sbase + (wl >> 1) * C::VTS, wg, 2 * (wl & 1), lane);
  // This warpgroup's half of both V^T buffers' ones rows (never overwritten; published by the
  // proxy fence and warpgroup barrier before the first PV).
  {
    const int t = wl * 32 + lane;  // 128 threads, 2 buffers x 8 rows x 64 bytes = 8 bytes each
    *reinterpret_cast<uint2*>(smem + C::OFF_VT + (t >> 6) * C::VTS + VTB + ((t >> 3) & 7) * 128 + wg * 64 +
                              (t & 7) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
  float Ls[4] = {0.f, 0.f, 0.f, 0.f};  // columns 64-71 of the PV: the rows' sums of P
  // Pairs (ta, tb = ta + 1): an odd segment's last pair repeats its tile as a fully masked tb (the
  // stage's real data, so the V^T stays finite, and P = 0). Per pair: wait for its QK and the
  // previous pair's PV (issued together; a wait_group 1 between them makes ptxas serialize all
  // wgmma), the maxes, the pair's V^T (into buffers 0 and 1, which that PV read) next to its
  // exponentials, one proxy fence (nothing in flight: MEMBAR.ALL.CTA would wait for wgmma) for
  // those stores and the next pair's cp.async-written keys, then the next QK and this PV.
  // The QK's key descriptors are set before any wgmma is in flight: ptxas serializes them otherwise.
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
  auto full = [&](int t) { mb_wait(full_bar + 8 * stg(t), (static_cast<uint32_t>(t) / C::NS) & 1); };
  const uint32_t dk = static_cast<uint32_t>(desc_sw128(sbase + uwg * 64));            // stage 0's keys
  const uint32_t dv = static_cast<uint32_t>(desc_sw128(sbase + C::OFF_VT + uwg * 64));  // V^T buffer 0
  uint32_t ka, kb;
  auto prep = [&](int ta, int tb) {
    ka = dk + stg(ta) * (STAGE >> 4);
    kb = dk + stg(tb) * (STAGE >> 4);
  };
  // Both operands from shared memory: an RS QK must read its query fragments into registers per
  // pair (8 LDS queued behind the exponentials' MUFU work) and runs at ~45% of the FP8 peak.
  auto qk = [&](float (&S)[32], uint32_t kd) {
    wgmma_ss(S, qdesc, desc_lo(kd), 0);
    wgmma_ss(S, qdesc + 2, desc_lo(kd + 2), 1);
  };
  float S0[32], S1[32];
  {
    const int tb = min(t0 + 1, last);
    full(tb);  // (and so t0's)
    fence_async();
    prep(t0, tb);
  }
  fence_regs(O);  // their initial values are set before the first wgmma's stage opens
  fence_regs(Ls);
  wg_fence();
  qk(S0, ka);
  qk(S1, kb);
  wg_commit();
#pragma unroll 1
  for (int ta = t0; ta <= last; ta += 2) {
    const int tb = min(ta + 1, last);
    const int na = ta + 2, nb = min(ta + 3, last);  // the next pair, if na <= last
    if (rec && ta < 127) p.prof[ta * 8 + 3] = clock64();
    wg_wait0();  // this pair's QK and the previous pair's PV: O and the V^T buffers are free
    fence_regs(S0);
    fence_regs(S1);
    fence_regs(O);
    fence_regs(Ls);
    if (rec && ta < 127) p.prof[ta * 8 + 4] = clock64();
    // The V^T first, so that the stages go back to the producer at once (its keys went to the
    // QK; the arrive releases the loads of its values): the producer's bytes in flight, not the
    // consumers, bound the long shapes.
    vtx_tile(sbase + stg(wl >= 2 ? tb : ta) * STAGE + TK * 128, vx);  // warps 0, 1: tile ta; 2, 3: tb
    mb_arrive(empty_bar + 8 * stg(ta));
    if (tb != ta) mb_arrive(empty_bar + 8 * stg(tb));
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 7] = clock64();
    const int kt = k0 + (ta - t0) * TK;
    const bool need_mask = kt < lomax || kt + 2 * TK > himin;  // includes a repeated tb
    float al0, al1, mu0, mu1;
    softmax8_max_al(S0, S1, coef, need_mask, kt, q, lo0, hi0, lo1, hi1, m0, m1, al0, al1, mu0, mu1);
    if (rec && ta < 127) p.prof[ta * 8 + 5] = clock64();
    if (__any_sync(FULL, al0 != 1.f || al1 != 1.f)) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        O[4 * c] *= al0;
        O[4 * c + 1] *= al0;
        O[4 * c + 2] *= al1;
        O[4 * c + 3] *= al1;
      }
      Ls[0] *= al0;
      Ls[1] *= al0;
      Ls[2] *= al1;
      Ls[3] *= al1;
    }
    uint32_t pa[4][4];
    // The next pair's keys, before the turn: nb's phase alone (nb's copy-tracking arrive fires
    // after all the thread's earlier copies, na's included).
    if (!SG && na <= last) full(nb);
    const bool first = ta == t0, lastp = ta + 2 > last;
    if (SG) {  // the V^T stores and (the signal warp) the next pair's tiles
      fence_async();
      bar_sync(9 + wg, 160);
    }
    if (kPP8 && (wg == 1 || !first)) bar_sync(5 + wg, 256);
    softmax8_exp_h<0, 0x0000u>(S0, S1, coef, c16, mu0, mu1, pa);
    wg_fence();
    wgmma_rs72(O, Ls, pa[0][0], pa[0][1], pa[0][2], pa[0][3], desc_lo(dv));
    wgmma_rs72(O, Ls, pa[1][0], pa[1][1], pa[1][2], pa[1][3], desc_lo(dv + 2));
    softmax8_exp_h<1, 0x0000u>(S0, S1, coef, c16, mu0, mu1, pa);
    if (kPP8 == 1 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 6] = clock64();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 3] = clock64();
    prep(min(na, last), nb);  // unconditional, so that qa and the descriptors die in between
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 4] = clock64();
    if (!SG) fence_async();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 5] = clock64();
    if (!SG) bar_sync(1 + wg, 128);  // the warpgroup's V^T stores are fenced
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 6] = clock64();
    wg_fence();
    // Unconditional (a wgmma on a divergent path makes ptxas serialize them all): after the last
    // pair it rereads that pair's stages, and its result is never used.
    wgmma_rs72(O, Ls, pa[2][0], pa[2][1], pa[2][2], pa[2][3], desc_lo(dv + (C::VTS >> 4)));
    wgmma_rs72(O, Ls, pa[3][0], pa[3][1], pa[3][2], pa[3][3], desc_lo(dv + (C::VTS >> 4) + 2));
    qk(S0, ka);
    qk(S1, kb);
    wg_commit();
    if (kPP8 == 2 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 7] = clock64();
  }
  wg_wait0();
  fence_regs(O);
  fence_regs(Ls);
  l0 = Ls[0];  // every column of the ones block holds the row's sum
  l1 = Ls[2];
}


// L = 8 consumers, one segment. Warpgroup wg serves KV head wg: 64 rows = 8 tokens x 8 query
// heads; warp wl holds rows (token 2wl, head g) and (token 2wl + 1, head g). The V^T warpgroup
// (transpose8) builds the pairs' V^T; np8 counts the pairs over the CTA's segments.
__device__ __forceinline__ void consume8x(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                          int lane, uint32_t full_bar, uint32_t empty_bar, uint32_t vt_bar,
                                          int& np8, float coef, float (&O)[32], float& m0, float& m1, float& l0,
                                          float& l1, bool prof) {
  using C = Cfg<8>;
  const bool rec = kProf && prof && wg == 0 && wl == 0 && lane == 0;
  const int g = lane >> 2, q = lane & 3;
  const int j0 = 2 * wl, j1 = 2 * wl + 1;
  // Warp-uniform values broadcast from lane 0, so that ptxas builds the wgmma descriptors in
  // uniform registers: otherwise each QGMMA waits for R2UR moves into the registers the previous
  // one is still reading.
  const uint32_t sbase = __shfl_sync(FULL, smem_u32(smem), 0);
  const int uwg = __shfl_sync(FULL, wg, 0), upar = __shfl_sync(FULL, par, 0);
  // The queries as wgmma's A operand in shared memory (SWIZZLE_64B, seg_prologue's layout): this
  // warpgroup's heads of token 0 are the first 8-row atom, token j's 1024 bytes on.
  const uint64_t qdesc = desc_sw64(sbase + C::OFF_Q + upar * 8 * 1024 + uwg * 512);
  // Row r = token j attends to keys [lo_j, hi_j).
  const int W = p.window;
  const int lo0 = W > 0 ? s.seq + j0 - W + 1 : INT_MIN, lo1 = W > 0 ? s.seq + j1 - W + 1 : INT_MIN;
  const int hi0 = min(s.k1, s.seq + j0 + 1), hi1 = min(s.k1, s.seq + j1 + 1);
  const int lomax = max(lo0, lo1), himin = min(hi0, hi1);
  const int t0 = __shfl_sync(FULL, s.t0, 0), k0 = s.k0;  // (the asm memory clobbers would reload s)
  const int last = t0 + __shfl_sync(FULL, s.nt, 0) - 1;
  const float c16 = coef * 0.0625f;
  const uint32_t vtf = vt_bar + 8 * uwg, vte = vt_bar + 16 + 8 * uwg, kfb = vt_bar + 32 + 16 * uwg;
  // k_fenced of pair n: barrier n & 1, its completion n >> 1.
  auto kf_wait = [&](int n) { mb_wait(kfb + 8 * (n & 1), (static_cast<uint32_t>(n) >> 1) & 1); };
  float Ls[4] = {0.f, 0.f, 0.f, 0.f};  // columns 64-71 of the PV: the rows' sums of P
  // Pairs (ta, tb = ta + 1): an odd segment's last pair repeats its tile as a fully masked tb (the
  // stage's real data, so the V^T stays finite, and P = 0). Per pair: wait for its QK and the
  // previous pair's PV (issued together; a wait_group 1 between them makes ptxas serialize all
  // wgmma), which frees the pair's stages and V^T buffers, the maxes and exponentials, one proxy
  // fence (nothing in flight: MEMBAR.ALL.CTA would wait for wgmma) for the next pair's
  // cp.async-written keys, the pair's V^T, then the next QK and this PV.
  // The QK's key descriptors are set before any wgmma is in flight: ptxas serializes them otherwise.
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
  auto full = [&](int t) { mb_wait(full_bar + 8 * stg(t), (static_cast<uint32_t>(t) / C::NS) & 1); };
  const uint32_t dk = static_cast<uint32_t>(desc_sw128(sbase + uwg * 64));            // stage 0's keys
  const uint32_t dv = static_cast<uint32_t>(desc_sw128(sbase + C::OFF_VT + uwg * 64));  // V^T buffer 0
  uint32_t ka, kb;
  auto prep = [&](int ta, int tb) {
    ka = dk + stg(ta) * (STAGE >> 4);
    kb = dk + stg(tb) * (STAGE >> 4);
  };
  // Both operands from shared memory: an RS QK must read its query fragments into registers per
  // pair (8 LDS queued behind the exponentials' MUFU work) and runs at ~45% of the FP8 peak.
  auto qk = [&](float (&S)[32], uint32_t kd) {
    wgmma_ss(S, qdesc, desc_lo(kd), 0);
    wgmma_ss(S, qdesc + 2, desc_lo(kd + 2), 1);
  };
  float S0[32], S1[32];
  {
    const int tb = min(t0 + 1, last);
    if (kKF) {
      kf_wait(np8);
    } else {
      full(t0);
      if (tb != t0) full(tb);
      fence_async();
    }
    prep(t0, tb);
  }
  fence_regs(O);  // their initial values are set before the first wgmma's stage opens
  fence_regs(Ls);
  wg_fence();
  qk(S0, ka);
  qk(S1, kb);
  wg_commit();
#pragma unroll 1
  for (int ta = t0; ta <= last; ta += 2) {
    const int tb = min(ta + 1, last);
    const int na = ta + 2, nb = min(ta + 3, last);  // the next pair, if na <= last
    if (rec && ta < 127) p.prof[ta * 8 + 3] = clock64();
    wg_wait0();  // this pair's QK and the previous pair's PV: O and the V^T buffers are free
    fence_regs(S0);
    fence_regs(S1);
    fence_regs(O);
    fence_regs(Ls);
    if (rec && ta < 127) p.prof[ta * 8 + 4] = clock64();
    mb_arrive(empty_bar + 8 * stg(ta));  // its keys are read (its values were, by the V^T warpgroup)
    if (tb != ta) mb_arrive(empty_bar + 8 * stg(tb));
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 7] = clock64();
    const int kt = k0 + (ta - t0) * TK;
    const bool need_mask = kt < lomax || kt + 2 * TK > himin;  // includes a repeated tb
    float mo0, mo1, mu0, mu1;
    softmax8_max(S0, S1, coef, need_mask, kt, q, lo0, hi0, lo1, hi1, m0, m1, mo0, mo1, mu0, mu1);
    // The previous pair's PV is done with the V^T buffers (since the wait above). Released only
    // now: the V^T warpgroup shares the SM sub-partitions' issue slots, which the maxes fill and
    // the MUFU-bound exponentials leave free.
    if (ta != t0) mb_arrive(vte);
    if (rec && ta < 127) p.prof[ta * 8 + 5] = clock64();
    if (__any_sync(FULL, mo0 != mu0 || mo1 != mu1)) {  // else the factors are 1
      const float al0 = ex2(mo0 - mu0), al1 = ex2(mo1 - mu1);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        O[4 * c] *= al0;
        O[4 * c + 1] *= al0;
        O[4 * c + 2] *= al1;
        O[4 * c + 3] *= al1;
      }
      Ls[0] *= al0;
      Ls[1] *= al0;
      Ls[2] *= al1;
      Ls[3] *= al1;
    }
    uint32_t pa[4][4];
    if (na <= last) {  // the next pair's keys are waited for before the turn
      if (kKF) {
        kf_wait(np8 + 1);
      } else {
        full(na);
        if (nb != na) full(nb);
      }
    }
    const bool first = ta == t0, lastp = ta + 2 > last;
    if (kPP8 && (wg == 1 || !first)) bar_sync(5 + wg, 256);
    softmax8_exp(S0, S1, coef, c16, mu0, mu1, pa);
    if (kPP8 == 1 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 6] = clock64();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 3] = clock64();
    prep(min(na, last), nb);  // unconditional, so that qa and the descriptors die in between
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 4] = clock64();
    if (!kKF) fence_async();
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 5] = clock64();
    mb_wait(vtf, static_cast<uint32_t>(np8++) & 1);  // the pair's V^T
    if (rec && ta < 126) p.prof[(ta + 1) * 8 + 6] = clock64();
    wg_fence();
    // Unconditional (a wgmma on a divergent path makes ptxas serialize them all): after the last
    // pair it rereads that pair's stages, and its result is never used.
    wgmma_rs72(O, Ls, pa[0][0], pa[0][1], pa[0][2], pa[0][3], desc_lo(dv));
    wgmma_rs72(O, Ls, pa[1][0], pa[1][1], pa[1][2], pa[1][3], desc_lo(dv + 2));
    wgmma_rs72(O, Ls, pa[2][0], pa[2][1], pa[2][2], pa[2][3], desc_lo(dv + (C::VTS >> 4)));
    wgmma_rs72(O, Ls, pa[3][0], pa[3][1], pa[3][2], pa[3][3], desc_lo(dv + (C::VTS >> 4) + 2));
    qk(S0, ka);
    qk(S1, kb);
    wg_commit();
    if (kPP8 == 2 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if (rec && ta < 127) p.prof[ta * 8 + 7] = clock64();
  }
  wg_wait0();
  mb_arrive(vte);
  fence_regs(O);
  fence_regs(Ls);
  l0 = Ls[0];  // every column of the ones block holds the row's sum
  l1 = Ls[2];
}

// Common start of both kernels: the stage barriers, and the V^T warpgroup's.
template <int L, int V, bool XV>
__device__ __forceinline__ void init_barriers(uint32_t full_bar, uint32_t empty_bar) {
  constexpr bool X = kNTH<L, V, XV> > NT;
  for (int s = 0; s < Cfg<L>::NS; ++s) {
    mb_init(full_bar + 8 * s, 64 * NP);  // each producer lane: its stores, its copies
    // Every consumer thread that read the stage (and the V^T warpgroup's).
    mb_init(empty_bar + 8 * s, L == 1 ? 128 : X ? NC + NX : NC);
  }
  if constexpr (X) {
    const uint32_t vt_bar = full_bar - Cfg<L>::OFF_BAR + Cfg<L>::OFF_VTB;
    for (int h = 0; h < 2; ++h) {
      mb_init(vt_bar + 8 * h, NX / 2);       // vt_full[h]: head h's V^T threads
      mb_init(vt_bar + 16 + 8 * h, NC / 2);  // vt_empty[h]: consumer warpgroup h
      mb_init(vt_bar + 32 + 16 * h, NX / 2);  // k_fenced[h][0, 1]: head h's V^T threads
      mb_init(vt_bar + 40 + 16 * h, NX / 2);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

// The cluster mode's accumulator for one request over several clusters (attn_kernel, B = 1):
// p.cnt + AK_BASE: per KV-head group R x 64 O then R l floats; p.cnt + AK_FLAG + ci: fallback
// counts per (group, rank).
constexpr int AK_BASE = 1 << 17;
constexpr int AK_FLAG = 4096;
constexpr float AKW = 96.f;

// ------------------------------------------------------------------------------------------
// Cluster mode: CTA (part, hg, b) takes keys part*chunk .. of request b's range; the cluster's
// CTAs merge through distributed shared memory, and the request's U clusters, when U > 1,
// through global memory.
// V (L = 8): 0 takes tiles in pairs (consume8), 1 one at a time (consume8_1: sliding windows,
// whose short segments would ramp up slower in pairs). One kernel holding both runs short of
// registers for the wgmma pipeline.
// With the V^T warpgroup, the register budget per thread: consumers, and the other warpgroups
// (65536 in all), between the 128 each of the launch and of the merges.
constexpr int kRegC = 168, kRegX = 88;
static_assert(2 * kRegC + 2 * kRegX == 512 && (NT + NX) * 128 == 65536, "register file");

template <int L, int V = 0, bool XV = false>
__global__ void __launch_bounds__(kNTH<L, V, XV>, 1) attn_kernel(const Params p) {
  using C = Cfg<L>;
  constexpr int R = C::R;
  constexpr int NTH = kNTH<L, V, XV>;
  constexpr bool X = NTH > NT;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  cg::cluster_group cluster = cg::this_cluster();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int part = blockIdx.x, hg = blockIdx.y, b = blockIdx.z;
  const int NG = gridDim.y, P = gridDim.x;
  const int csize = p.csize;
  const int rank = static_cast<int>(cluster.block_rank());
  const int unit = part / csize;
  const int RPR = R / csize;  // rows this CTA merges and writes
  const int row0 = rank * RPR;
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full_bar = sbase + C::OFF_BAR, empty_bar = full_bar + C::NS * 8;
  const uint32_t recv_bar = empty_bar + C::NS * 8;
  __nv_bfloat16* gate_s = reinterpret_cast<__nv_bfloat16*>(smem + C::OFF_GATE);
  int* misc = reinterpret_cast<int*>(smem + C::OFF_MISC);
  Seg* segs = reinterpret_cast<Seg*>(smem + C::OFF_SEG);
  // Partial states sent to this CTA for its rows: record k * RPR + rl is row row0 + rl of piece
  // k = (rank, partial) of the cluster.
  const float* rec = reinterpret_cast<const float*>(smem + C::OFF_STG);
  const bool gprof = kProf && p.prof != nullptr && tid == 0;
  const bool wprof = kProf && p.prof != nullptr && lane == 0;  // per-warp phase stamps

  if (gprof) {
    atomicMin(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 3), gtimer());
    gstamp(p, 1, true);
  }
  if (tid == 0) {
    mb_init(recv_bar, 1);
    init_barriers<L, V, XV>(full_bar, empty_bar);
    mb_expect_tx(recv_bar, C::RECV);  // every piece's records of this CTA's rows
  }
  // What the prologue needs that doesn't depend on the sequence length, and the gate rows
  // this CTA may finalize: needed last, loaded first.
  if (tid < NC) {
    stage_rows<L>(p, smem, b, hg, tid);
    for (int idx = tid; idx < RPR * 8; idx += NC) {
      const int r = row0 + (idx >> 3), c = idx & 7;
      const int j = r >> 4, h = r & 15;
      cp_async16(gate_s + (r - row0) * 64 + c * 8,
                 p.qkv + (static_cast<size_t>(b) * L + j) * tokstride + (p.Hq + 2 * p.Hkv) * 64 +
                     (hg * 16 + h) * 64 + c * 8);
    }
    cp_commit();
  }
  const int seq = __ldg(p.seq_lens + b);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const int W = p.window;
  const int hi = seq + L;
  const int lo = W > 0 ? max(0, seq - W + 1) : 0;
  const int n = hi - lo;
  const int chunk = (n + P - 1) / P;
  const int k0 = min(hi, lo + part * chunk);
  const int k1 = min(hi, k0 + chunk);
  const int nseg = k1 > k0 ? 1 : 0;
  if (tid == 0 && nseg) {
    Seg s;
    s.b = b;
    s.hg = hg;
    s.k0 = k0;
    s.k1 = k1;
    s.seq = seq;
    s.t0 = 0;
    s.nt = (k1 - k0 + TK - 1) / TK;
    s.u = s.s0 = s.np = 0;
    segs[0] = s;
  }
  __syncthreads();  // barriers and the segment
  if (gprof) gstamp(p, 2, true);

  const bool prof = kProf && p.prof != nullptr && part == 0 && hg == 0 && b == 0;
  if (prof && tid == 0) {
    p.prof[127 * 8] = clock64();
    p.prof[127 * 8 + 5] = static_cast<long long>(gtimer());
  }
  // Cluster barrier: every CTA is past its prologue, so its staging area may take partial states.
  if (X && warp >= NT / 32) {
    if constexpr (X) {
      reg_dec<kRegX>();
      cl_arrive();
      transpose8(p, smem, segs, nseg, warp - NT / 32, lane, full_bar, empty_bar, sbase + C::OFF_VTB, prof);
      cl_wait();
      reg_join();
    }
  } else if (warp >= NC / 32) {
    if constexpr (X) reg_dec<kRegX>();
    cl_arrive();
    produce<L>(p, smem, segs, nseg, warp - NC / 32, lane, full_bar, empty_bar, prof && warp == NC / 32 && lane == 0);
    if (wprof) gstamp(p, 10, true);
    cl_wait();
    if constexpr (X) reg_join();
  } else {
    if constexpr (X) reg_inc<kRegC>();
    const int wg = warp >> 2, wl = warp & 3;
    const VtMap vm = vt_map(lane, wl);
    const float coef = p.coef * ksc;
    int np8 = 0;
    float O[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) O[i] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    if (nseg) {
      seg_prologue<L>(p, smem, segs[0], 0, tid, ksc, vsc, nullptr);
      if (prof && tid == 0) p.prof[127 * 8 + 1] = clock64();
      if (gprof) gstamp(p, 3, true);
    } else {
      cp_wait_all();
    }
    cl_arrive();
    if (nseg) {
      if constexpr (L == 1)
        consume1(p, smem, segs[0], 0, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
      else
        if constexpr (V == 1)
          consume8_1(p, smem, segs[0], 0, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
        else if constexpr (X)
          consume8x(p, smem, segs[0], 0, wg, wl, lane, full_bar, empty_bar, sbase + C::OFF_VTB, np8, coef, O, m0, m1,
                    l0, l1, prof);
        else
          consume8(p, smem, segs[0], 0, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
    }
    if (gprof) {
      gstamp(p, 4, false);
      gstamp(p, 5, true);
    }
    if (prof && tid == 0) p.prof[127 * 8 + 2] = clock64();
    if (wprof) gstamp(p, 9, true);
    // Send this CTA's partial states to the CTAs that merge their rows: records into the free
    // stage buffers, ordered (owner, partial, row) as the owners keep them, then one bulk copy
    // per owner.
    int ra, rb, wp;
    bool has;
    if constexpr (L == 1) {
      has = wl == 1 + wg;
      ra = g;
      rb = 8 + g;
      wp = wg;
    } else {
      has = true;
      ra = (2 * wl) * 16 + wg * 8 + g;
      rb = ra + 16;
      wp = 0;
    }
    float* srec = reinterpret_cast<float*>(smem);
    const bool sub = prof && tid == 0;
    if (sub) p.prof[126 * 8 + 0] = clock64();
    bar_sync(7, NC);  // every tile is consumed: the stage buffers are free
    if (sub) p.prof[126 * 8 + 1] = clock64();
    if (has) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = half ? rb : ra;
        const int own = r / RPR, rl = r - own * RPR;
        float* d = srec + ((own * C::NPART + wp) * RPR + rl) * C::REC;
#pragma unroll
        for (int c = 0; c < 8; ++c)
          *reinterpret_cast<float2*>(d + 8 * c + 2 * q) = make_float2(O[4 * c + 2 * half], O[4 * c + 2 * half + 1]);
        if (q == 0) *reinterpret_cast<float2*>(d + 64) = make_float2(half ? m1 : m0, half ? l1 : l0);
      }
      fence_async();  // the records, before the bulk copies read them
    }
    if (sub) p.prof[126 * 8 + 2] = clock64();
    bar_sync(7, NC);
    if (sub) p.prof[126 * 8 + 3] = clock64();
    cl_wait();
    if (sub) p.prof[126 * 8 + 4] = clock64();
    if (tid < csize) {
      const uint32_t bytes = C::NPART * RPR * C::REC * 4;
      bulk_to_cluster(mapa(smem_u32(rec) + rank * bytes, tid), sbase + tid * bytes, bytes, mapa(recv_bar, tid));
      if (wprof) gstamp(p, 11, true);
      if (sub) p.prof[126 * 8 + 5] = clock64();
    }
    if constexpr (X) {
      reg_dec<128>();
      bar_arrive(8, NTH);  // reg_join
    }
  }
  mb_wait(recv_bar, 0);  // every piece's records of this CTA's rows have landed
  if (prof && tid == 0) p.prof[126 * 8 + 6] = clock64();
  if (gprof) gstamp(p, 6, true);

  // Merge the cluster's partial states of rows row0 .. row0+RPR-1, 16 lanes per row.
  const bool single = (p.U == 1);
  const int npi = csize * C::NPART;
  const int nwork = RPR * 16;
  // One request over several clusters: each cluster also adds its rows' states, scaled to the
  // fixed reference 2^0, into a global FP32 accumulator (as b1k_kernel), so that the last
  // cluster finalizes from it instead of folding the U pieces. The pieces are still written:
  // a state outside the window [-AKW, AKW] sends the last cluster to the fold.
  const bool racc = p.B == 1 && !single;
  float* acc = reinterpret_cast<float*>(p.cnt + AK_BASE) + hg * (R * 65);
  bool oow = false;
#pragma unroll 1
  for (int base = 0; base < nwork; base += NTH) {
    const int idx = base + tid;
    const bool valid = idx < nwork;
    const int rl = valid ? (idx >> 4) : 0;
    const int row = row0 + rl;
    const int dg = idx & 15;
    float M = -INFINITY, l = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid) {
      for (int k = 0; k < npi; ++k) M = fmaxf(M, rec[(k * RPR + rl) * C::REC + 64]);
      if (M != -INFINITY) {
#pragma unroll 4
        for (int k = 0; k < npi; ++k) {
          const float* rk = rec + (k * RPR + rl) * C::REC;
          const float f = ex2(rk[64] - M);
          l += f * rk[65];
          const float4 v = *reinterpret_cast<const float4*>(rk + dg * 4);
          o.x += f * v.x;
          o.y += f * v.y;
          o.z += f * v.z;
          o.w += f * v.w;
        }
      }
    }
    if (single) {
      finalize(p, valid, row, dg, o, l, vsc, gate_s + rl * 64, b, hg, L);
    } else if (valid) {
      const size_t gi = (static_cast<size_t>((b * NG + hg) * p.U + unit)) * R + row;
      *reinterpret_cast<float4*>(p.wso + gi * 64 + dg * 4) = o;
      if (dg == 0) {
        p.wsm[gi] = M;
        p.wsl[gi] = l;
      }
      if (racc && M != -INFINITY) {
        if (M > AKW || M < -AKW) {
          oow = true;
        } else {
          const float w = ex2(M);
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(acc + row * 64 + dg * 4),
                       "f"(o.x * w), "f"(o.y * w), "f"(o.z * w), "f"(o.w * w)
                       : "memory");
          if (dg == 0) atomicAdd(acc + R * 64 + row, l * w);
        }
      }
    }
  }

  if (!single) {
    // The last of the request's U clusters merges their states for these rows.
    __threadfence();
    const bool anyoow = __syncthreads_or(oow) != 0;
    if (gprof) gstamp(p, 12, true);
    if (tid == 0) {
      const int ci = (b * NG + hg) * csize + rank;
      if (anyoow) {
        atomicAdd(p.cnt + AK_FLAG + ci, 1);
        __threadfence();
      }
      const int old = atomicAdd(p.cnt + ci, 1);
      const int last = (old == p.U - 1) ? 1 : 0;
      if (last) atomicExch(p.cnt + ci, 0);
      misc[0] = last;
      misc[1] = last && racc ? atomicExch(p.cnt + AK_FLAG + ci, 0) : 1;
    }
    __syncthreads();
    // With the accumulator, every CTA runs its rows' finalization: the other clusters' CTAs on
    // whatever the accumulator holds and writing nothing, so that the last cluster's run of the
    // same code (cold after the launch's L2 flush) finds it in L2.
    const bool fin = misc[0] && misc[1] == 0;
    if (racc && (fin || !misc[0])) {
      if (gprof && fin) gstamp(p, 13, true);
      __threadfence();
#pragma unroll 1
      for (int base = 0; base < nwork; base += NT) {
        const int idx = base + tid;
        const bool valid = idx < nwork;
        const int rl = valid ? (idx >> 4) : 0;
        const int row = row0 + rl;
        const int dg = idx & 15;
        const float4 o = __ldcg(reinterpret_cast<const float4*>(acc + row * 64 + dg * 4));
        const float l = __ldcg(acc + R * 64 + row);
        const float inv = __fdividef(vsc, l);
        const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
        const float rn = rsqrtf(sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3) * (1.f / 64.f) + 1e-5f);
        float gt[4];
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(gate_s + rl * 64 + dg * 4), gt);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(__fdividef(a0 * rn, 1.f + __expf(-gt[0])),
                                                        __fdividef(a1 * rn, 1.f + __expf(-gt[1])));
        const __nv_bfloat162 hi = __floats2bfloat162_rn(__fdividef(a2 * rn, 1.f + __expf(-gt[2])),
                                                        __fdividef(a3 * rn, 1.f + __expf(-gt[3])));
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&lo);
        ov.y = *reinterpret_cast<const uint32_t*>(&hi);
        if (fin && valid) {
          const int j = row >> 4, h = row & 15;
          *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(b) * L + j) * (p.Hq * 64) + (hg * 16 + h) * 64 + dg * 4) = ov;
          __stcg(reinterpret_cast<float4*>(acc + row * 64 + dg * 4), make_float4(0.f, 0.f, 0.f, 0.f));
          if (dg == 0) __stcg(acc + R * 64 + row, 0.f);
        }
      }
    }
    if (misc[0] && !fin) {
      {
        merge_global<L, NT, NTH>(p, reinterpret_cast<float*>(smem), tid, (b * NG + hg) * p.U, p.U, row0, RPR, vsc, b, hg,
                        [&](int row) { return gate_s + (row - row0) * 64; });
        if (racc) {  // the accumulator's rows back to zero
          for (int idx = tid; idx < RPR * 16; idx += NT) {
            const int row = row0 + (idx >> 4), dg = idx & 15;
            __stcg(reinterpret_cast<float4*>(acc + row * 64 + dg * 4), make_float4(0.f, 0.f, 0.f, 0.f));
            if (dg == 0) __stcg(acc + R * 64 + row, 0.f);
          }
        }
      }
    }
  }
  if (prof && tid == 0) {
    p.prof[127 * 8 + 6] = clock64();
    p.prof[127 * 8 + 7] = static_cast<long long>(gtimer());
  }
  if (gprof) {
    atomicMax(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 4), gtimer());
    gstamp(p, 7, true);
    gstamp(p, 8, false);
  }
}

__device__ __forceinline__ int ld_acq8(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
// The spread merge (q_len 8 balanced mode) of a unit's np pieces (workspace slots s0 ..): with three
// or more, the inner pieces' CTAs (one unit each) share its rows and the end pieces' CTAs (which
// also hold the neighbouring units) take none; otherwise every piece's CTA takes a share. Share ks
// of ns is rows ks R / ns .. (ks + 1) R / ns over all np pieces. 16 threads per row, 4 dims each (a
// warp reads two rows' 512 contiguous bytes: no bank conflicts): the pieces' O rows and the gate
// row come into shared memory with cp.async, while the row's lanes load the pieces' m and l and
// turn them into weights; then they sum, normalize, gate and write. The code runs once per launch,
// cold, so it is kept short. Returns early (CTA-uniform) when this piece's CTA takes no rows.
// NCALL threads call it, all working.
__device__ __forceinline__ int merge_share(int np, int kp) { return np >= 3 ? (kp == 0 || kp == np - 1 ? -1 : kp - 1) : kp; }
template <int L, int NTH, int NCALL = NTH>
__device__ __forceinline__ void merge_sp(const Params& p, uint8_t* smem, int tid, int s0, int np, int kp, float vsc,
                                         int b, int hg, int tokstride) {
  constexpr int R = Cfg<L>::R;
  constexpr int RP = NCALL / 16;  // rows per pass
  static_assert(NCALL % 32 == 0, "whole warps");
  const int ks = merge_share(np, kp), ns = np >= 3 ? np - 2 : np;
  if (ks < 0) return;
  const int r0 = ks * R / ns, nr = (ks + 1) * R / ns - r0;
  if (nr == 0) return;  // CTA-uniform
  const int nn = np * nr;  // (piece, row) pairs
  uint8_t* so = smem;                                     // [np][nr] rows of 64 floats
  float* sw = reinterpret_cast<float*>(smem + nn * 256);  // [np][nr]: the weights
  float* sil = sw + nn;                                   // [nr]: v_scale / L
  uint8_t* sg = smem + ((nn * 260 + nr * 4 + 127) & ~127);  // [nr] gate rows, 128 bytes
  const int c = tid & 15;
  const size_t pstr = static_cast<size_t>(R) * 64;  // floats from one piece's row to the next's
  // The first pass's m and l go out first: the weights wait on them, only the sums on the O rows.
  float mp = -INFINITY, lp = 0.f;
  if ((tid >> 4) < nr && c < np) {
    const size_t gi = static_cast<size_t>(s0 + c) * R + r0 + (tid >> 4);
    mp = __ldcg(p.wsm + gi);
    lp = __ldcg(p.wsl + gi);
  }
#pragma unroll 1
  for (int rr0 = 0; rr0 < nr; rr0 += RP) {
    const int rr = rr0 + (tid >> 4), r = r0 + rr;
    if (rr < nr) {
      const float* src = p.wso + (static_cast<size_t>(s0) * R + r) * 64 + c * 4;
      uint8_t* dst = so + rr * 256 + c * 16;
#pragma unroll 4
      for (int k = 0; k < np; ++k) cp_async16(dst + k * nr * 256, src + k * pstr);
      if (c < 8)
        cp_async16(sg + rr * 128 + c * 16, p.qkv + (static_cast<size_t>(b) * L + (r >> 4)) * tokstride +
                                               (p.Hq + 2 * p.Hkv) * 64 + (hg * 16 + (r & 15)) * 64 + c * 8);
    }
  }
  cp_commit();
  // The weights: lane c of a row holds pieces c, c + 16, ... (their m, then the weight, in sw).
#pragma unroll 1
  for (int rr0 = 0; rr0 < nr; rr0 += RP) {
    const int rr = rr0 + (tid >> 4);
    const bool valid = rr < nr;
    const size_t gi = static_cast<size_t>(s0) * R + r0 + (valid ? rr : 0);
    float mx = -INFINITY, m0 = mp, l0 = lp;
    if (rr0 > 0 && valid && c < np) {
      m0 = __ldcg(p.wsm + gi + c * R);
      l0 = __ldcg(p.wsl + gi + c * R);
    }
    mx = m0;
#pragma unroll 1
    for (int k = c + 16; valid && k < np; k += 16) {
      const float mk = __ldcg(p.wsm + gi + k * R);
      sw[k * nr + rr] = mk;
      mx = fmaxf(mx, mk);
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, o));
    float ls = 0.f;
    if (valid && c < np) {
      const float w = m0 == -INFINITY ? 0.f : ex2(m0 - mx);
      sw[c * nr + rr] = w;
      ls = w * l0;
    }
#pragma unroll 1
    for (int k = c + 16; valid && k < np; k += 16) {
      const float mk = sw[k * nr + rr];
      const float w = mk == -INFINITY ? 0.f : ex2(mk - mx);
      sw[k * nr + rr] = w;
      ls += w * __ldcg(p.wsl + gi + k * R);
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) ls += __shfl_xor_sync(FULL, ls, o);
    if (valid && c == 0) sil[rr] = ls > 0.f ? vsc / ls : 0.f;
  }
  cp_wait_all();
  __syncthreads();
#pragma unroll 1
  for (int rr0 = 0; rr0 < nr; rr0 += RP) {
    const int rr = rr0 + (tid >> 4);
    const bool valid = rr < nr;
    const int rv = valid ? rr : 0;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    const uint8_t* src = so + rv * 256 + c * 16;
#pragma unroll 4
    for (int k = 0; k < np; ++k) {
      const float w = sw[k * nr + rv];
      const float4 v = *reinterpret_cast<const float4*>(src + k * nr * 256);
      a[0] += w * v.x;
      a[1] += w * v.y;
      a[2] += w * v.z;
      a[3] += w * v.w;
    }
    const float inv = sil[rv];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      a[i] *= inv;
      ss += a[i] * a[i];
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(FULL, ss, o);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    if (valid) {
      float gt[4];
      bf16x4_to_f32(*reinterpret_cast<const uint2*>(sg + rr * 128 + c * 8), gt);
      uint32_t o[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float y0 = a[2 * i] * rn / (1.f + __expf(-gt[2 * i]));
        const float y1 = a[2 * i + 1] * rn / (1.f + __expf(-gt[2 * i + 1]));
        __nv_bfloat162 h2 = __floats2bfloat162_rn(y0, y1);
        o[i] = *reinterpret_cast<uint32_t*>(&h2);
      }
      const int row = r0 + rr, j = row >> 4, h = row & 15;
      const size_t t = static_cast<size_t>(b) * L + j;
      *reinterpret_cast<uint2*>(p.out + t * (p.Hq * 64) + (hg * 16 + h) * 64 + c * 4) = make_uint2(o[0], o[1]);
    }
  }
  __syncthreads();  // shared memory is free again
}

// attn_bal's signal warp (q_len 8, pairs): the consumers' loop over the CTA's pairs; for each pair
// with a next one, waits for that pair's later tile (its phase implies the earlier tile's, see
// consume8_al), fences the cp.async-written keys for the QK's async-proxy reads, and joins warpgroup
// 0's, then 1's pair barrier (9, 10), where the consumers pass before their next QK and V^T. Blocking
// here costs the consumers nothing; their own barrier test took ~150-200 cycles per pair.
// It runs in a fourth warpgroup (setmaxnreg is per warpgroup; the other three warps wait at the end).
// Registers: consumers kRegC, producers kRegGP, the signal warpgroup kRegGS, all at the launch's kRegGL
// (what ptxas -v reports for the kernel: check it) outside the loops.
constexpr int kRegGL = 128, kRegGP = kRegX, kRegGS = kRegX;
static_assert(256 * kRegC + 128 * kRegGP + 128 * kRegGS <= (NT + NX) * kRegGL, "register pool");
__device__ __forceinline__ void signal8(const Seg* segs, int nseg, uint32_t full_bar) {
  using C = Cfg<8>;
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
#pragma unroll 1
  for (int si = 0; si < nseg; ++si) {
    const int t0 = segs[si].t0, last = t0 + segs[si].nt - 1;
#pragma unroll 1
    for (int ta = t0; ta <= last; ta += 2) {
      const int na = ta + 2, nb = min(ta + 3, last);
      if (na <= last) {
        mb_wait(full_bar + 8 * stg(nb), (static_cast<uint32_t>(nb) / C::NS) & 1);
        fence_async();
      }
      bar_sync(9, 160);
      bar_sync(10, 160);
    }
  }
}

// ------------------------------------------------------------------------------------------
// Balanced mode: the B x NG units' keys, in order, are split evenly over the G CTAs, so a CTA
// may take the end of one unit and the start of the next. Each piece's partial state goes to
// global memory; the last piece of a unit to finish merges the unit's pieces and writes it.
template <int L, int V = 0, bool XV = false>
__global__ void __launch_bounds__(kNTB<L, V, XV>, 1) attn_bal(const Params p) {
  using C = Cfg<L>;
  constexpr int R = C::R;
  constexpr int NTH = kNTB<L, V, XV>;
  constexpr bool X = kNTH<L, V, XV> > NT;
  constexpr bool SG = NTH > kNTH<L, V, XV>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int cta = blockIdx.x, G = p.G;
  const int NG = p.Hkv / 2, nunits = p.B * NG;
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full_bar = sbase + C::OFF_BAR, empty_bar = full_bar + C::NS * 8;
  int* misc = reinterpret_cast<int*>(smem + C::OFF_MISC);
  Seg* segs = reinterpret_cast<Seg*>(smem + C::OFF_SEG);
  int* ut = reinterpret_cast<int*>(smem + C::OFF_UNIT);  // unit u: P (key offset), n, lo, seq
  int* list = reinterpret_cast<int*>(smem + C::OFF_LIST);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const int W = p.window;

  if (p.prof != nullptr && tid == 0) {
    atomicMin(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 3), gtimer());
    gstamp(p, 1, true);
  }
  if (tid == 0) init_barriers<L, V, XV>(full_bar, empty_bar);
  if (warp == 0) {
    // Unit lengths and their prefix sums, then this CTA's segments. At q_len 8 each unit is
    // followed by BW virtual key slots: the CTA holding a unit's end merges it, so it takes
    // fewer keys (the slots are no work).
    const int BW = L == 8 ? p.bal_w : 0;
    int carry = 0;
    for (int u0 = 0; u0 < nunits; u0 += 32) {
      const int u = u0 + lane;
      int n = 0, lo = 0, sq = 0;
      if (u < nunits) {
        sq = __ldg(p.seq_lens + u / NG);
        lo = W > 0 ? max(0, sq - W + 1) : 0;
        n = sq + L - lo;
      }
      int incl = u < nunits ? n + BW : 0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      if (u < nunits) {
        ut[4 * u] = carry + incl - n - BW;
        ut[4 * u + 1] = n;
        ut[4 * u + 2] = lo;
        ut[4 * u + 3] = sq;
      }
      carry += __shfl_sync(FULL, incl, 31);
    }
    __syncwarp();
    const long long T = carry;
    const long long A = static_cast<long long>(cta) * T / G, Bc = static_cast<long long>(cta + 1) * T / G;
    // The CTA whose range holds key offset x.
    auto cta_of = [&](long long x) { return static_cast<int>(((x + 1) * G + T - 1) / T - 1); };
    int ua = 0, ub = 0;
    for (int u0 = 0; u0 < nunits; u0 += 32) {
      const int u = u0 + lane;
      const bool before = u < nunits && ut[4 * u] + ut[4 * u + 1] <= A;
      const bool started = u < nunits && ut[4 * u] < Bc;
      ua += __popc(__ballot_sync(FULL, before));
      ub += __popc(__ballot_sync(FULL, started));
    }
    const int nseg = Bc > A ? ub - ua : 0;  // an empty range would make empty segments
    int tcarry = 0;
    for (int i0 = 0; i0 < nseg; i0 += 32) {
      const int i = i0 + lane;
      int nt = 0;
      Seg s;
      if (i < nseg) {
        const int u = ua + i;
        const int P0 = ut[4 * u], n = ut[4 * u + 1], lo = ut[4 * u + 2];
        s.b = u / NG;
        s.hg = u % NG;
        s.k0 = lo + static_cast<int>(max(A, static_cast<long long>(P0)) - P0);
        s.k1 = lo + static_cast<int>(min(Bc, static_cast<long long>(P0) + n) - P0);
        s.seq = ut[4 * u + 3];
        s.u = u;
        const int c0 = cta_of(P0);
        s.s0 = c0 + u;
        s.np = cta_of(static_cast<long long>(P0) + n - 1) - c0 + 1;
        nt = (s.k1 - s.k0 + TK - 1) / TK;
        s.nt = nt;
      }
      int incl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      if (i < nseg) {
        s.t0 = tcarry + incl - nt;
        segs[i] = s;
      }
      tcarry += __shfl_sync(FULL, incl, 31);
    }
    if (lane == 0) {
      misc[0] = nseg;
      misc[1] = 0;  // units to merge
    }
  }
  __syncthreads();  // barriers, segments
  const int nseg = misc[0];
  if (p.prof != nullptr && tid == 0) gstamp(p, 2, true);
  const bool prof = kProf && p.prof != nullptr && cta == 0;
  if (prof && tid == 0) p.prof[127 * 8] = clock64();

  if (X && warp >= NT / 32) {
    if constexpr (X) {
      reg_dec<kRegX>();
      transpose8(p, smem, segs, nseg, warp - NT / 32, lane, full_bar, empty_bar, sbase + C::OFF_VTB, prof);
      reg_join();
    }
  } else if (SG && warp >= NT / 32) {
    if constexpr (SG) {  // a whole warpgroup (setmaxnreg is per warpgroup): warp 0 signals
      reg_dec<kRegGS>();
      if (warp == NT / 32) signal8(segs, nseg, full_bar);
      bar_sync(8, NTH);
      reg_inc<kRegGL>();
    }
  } else if (warp >= NC / 32) {
    if constexpr (X) reg_dec<kRegX>();
    if constexpr (SG) reg_dec<kRegGP>();
    produce<L>(p, smem, segs, nseg, warp - NC / 32, lane, full_bar, empty_bar, prof && warp == NC / 32 && lane == 0);
    if constexpr (X) reg_join();
    if constexpr (SG) {
      bar_sync(8, NTH);  // the consumers are back at the launch budget
      reg_inc<kRegGL>();
    }
  } else {
    if constexpr (X) reg_inc<kRegC>();
    if constexpr (SG) reg_inc<kRegC>();
    const int wg = warp >> 2, wl = warp & 3;
    const VtMap vm = vt_map(lane, wl);
    const float coef = p.coef * ksc;
    int np8 = 0;
    if (nseg > 0) stage_rows<L>(p, smem, segs[0].b, segs[0].hg, tid);
#pragma unroll 1
    for (int si = 0; si < nseg; ++si) {
      const Seg s = segs[si];
      seg_prologue<L>(p, smem, s, si & 1, tid, ksc, vsc, si + 1 < nseg ? segs + si + 1 : nullptr);
      const size_t slot = static_cast<size_t>(cta) + s.u;
      if constexpr (L == 1) {
        float O[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) O[i] = 0.f;
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
        consume1(p, smem, s, si & 1, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
        // Warpgroup 1 hands its state to warpgroup 0, which merges and writes the piece.
        float* so = reinterpret_cast<float*>(smem + C::OFF_SCR);
        float* sm = so + 16 * 64;
        float* sl = sm + 16;
        const bool act = wl == 1 + wg;
        if (act && wg == 1) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            *reinterpret_cast<float2*>(so + g * 64 + 8 * c + 2 * q) = make_float2(O[4 * c], O[4 * c + 1]);
            *reinterpret_cast<float2*>(so + (8 + g) * 64 + 8 * c + 2 * q) = make_float2(O[4 * c + 2], O[4 * c + 3]);
          }
          if (q == 0) {
            sm[g] = m0;
            sl[g] = l0;
            sm[8 + g] = m1;
            sl[8 + g] = l1;
          }
        }
        bar_sync(4, NC);
        if (act && wg == 0) {
          const float mo0 = sm[g], mo1 = sm[8 + g];
          const float M0 = fmaxf(m0, mo0), M1 = fmaxf(m1, mo1);
          const float fa0 = M0 == -INFINITY ? 0.f : ex2(m0 - M0), fb0 = M0 == -INFINITY ? 0.f : ex2(mo0 - M0);
          const float fa1 = M1 == -INFINITY ? 0.f : ex2(m1 - M1), fb1 = M1 == -INFINITY ? 0.f : ex2(mo1 - M1);
          float* go = p.wso + slot * R * 64;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const float2 v0 = *reinterpret_cast<const float2*>(so + g * 64 + 8 * c + 2 * q);
            const float2 v1 = *reinterpret_cast<const float2*>(so + (8 + g) * 64 + 8 * c + 2 * q);
            *reinterpret_cast<float2*>(go + g * 64 + 8 * c + 2 * q) =
                make_float2(fa0 * O[4 * c] + fb0 * v0.x, fa0 * O[4 * c + 1] + fb0 * v0.y);
            *reinterpret_cast<float2*>(go + (8 + g) * 64 + 8 * c + 2 * q) =
                make_float2(fa1 * O[4 * c + 2] + fb1 * v1.x, fa1 * O[4 * c + 3] + fb1 * v1.y);
          }
          if (q == 0) {
            p.wsm[slot * R + g] = M0;
            p.wsl[slot * R + g] = fa0 * l0 + fb0 * sl[g];
            p.wsm[slot * R + 8 + g] = M1;
            p.wsl[slot * R + 8 + g] = fa1 * l1 + fb1 * sl[8 + g];
          }
          __threadfence();
        }
      } else {
        float O[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) O[i] = 0.f;
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
        if constexpr (V == 1)
          consume8_1(p, smem, s, si & 1, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
        else if constexpr (X)
          consume8x(p, smem, s, si & 1, wg, wl, lane, full_bar, empty_bar, sbase + C::OFF_VTB, np8, coef, O, m0, m1,
                    l0, l1, prof);
        else
          consume8_al<SG>(p, smem, s, si & 1, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1, prof);
        const int ra0 = (2 * wl) * 16 + wg * 8 + g, rb0 = ra0 + 16;
        float* go = p.wso + slot * R * 64;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          *reinterpret_cast<float2*>(go + ra0 * 64 + 8 * c + 2 * q) = make_float2(O[4 * c], O[4 * c + 1]);
          *reinterpret_cast<float2*>(go + rb0 * 64 + 8 * c + 2 * q) = make_float2(O[4 * c + 2], O[4 * c + 3]);
        }
        if (q == 0) {
          p.wsm[slot * R + ra0] = m0;
          p.wsl[slot * R + ra0] = l0;
          p.wsm[slot * R + rb0] = m1;
          p.wsl[slot * R + rb0] = l1;
        }
        // Pieces are published at the CTA's end (one fence after the last one): a fence right
        // after an early piece waits out the start's memory queue (~14 us on the H100).
        if (si + 1 == nseg) __threadfence();
      }
      bar_sync(4, NC);  // the piece is written
      if (tid == 0) {
        if constexpr (L == 8) {
          if (si + 1 == nseg) {
            for (int i = 0; i < nseg; ++i)
              if (segs[i].np > 1) atomicAdd(p.cnt + segs[i].u, 1);
          }
        } else {
          const int old = atomicAdd(p.cnt + s.u, 1);
          if (old == s.np - 1) {
            atomicExch(p.cnt + s.u, 0);
            list[misc[1]++] = si;
          }
        }
      }
    }
    if constexpr (X) {
      reg_dec<128>();
      bar_arrive(8, NTH);  // reg_join
    }
    if constexpr (SG) {
      reg_dec<kRegGL>();
      bar_arrive(8, NTH);
    }
  }
  if (p.prof != nullptr && tid == 0) {
    gstamp(p, 4, false);
    gstamp(p, 5, true);
    if (kProf) {  // debug: per-CTA tile end, segments, tiles (prof8.py --cta)
      int nt = 0;
      for (int i = 0; i < nseg; ++i) nt += segs[i].nt;
      p.prof[2048 + 4 * cta] = static_cast<long long>(gtimer());
      p.prof[2048 + 4 * cta + 2] = nseg;
      p.prof[2048 + 4 * cta + 3] = nt;
    }
  }
  __syncthreads();

  // Merge the units this CTA finished last (q_len 8: its share of the rows of every unit it holds a
  // piece of, once all the unit's pieces are in; the last CTA to leave a unit's counter resets it).
  int nlist = misc[1];
  if constexpr (L == 8) {
    nlist = nseg;
#pragma unroll 1
    for (int si = 0; si < nseg; ++si) {
      const Seg s = segs[si];
      const int kp = cta + s.u - s.s0, ns = s.np >= 3 ? s.np - 2 : s.np;
      if (merge_share(s.np, kp) < 0) continue;  // CTA-uniform
      if (tid == 0 && s.np > 1) {
        const int* c = p.cnt + s.u;
        while (ld_acq8(c) < s.np) __nanosleep(32);
      }
      __syncthreads();
      merge_sp<L, NT, NTH>(p, smem, tid, s.s0, s.np, kp, vsc, s.b, s.hg, tokstride);
      // Then this CTA leaves the unit's counter (np arrivals, then ns departures): the last resets it.
      if (tid == 0 && s.np > 1 && atomicAdd(p.cnt + s.u, 1) == s.np + ns - 1) p.cnt[s.u] = 0;
    }
  } else {
  if (nlist > 0) __threadfence();
#pragma unroll 1
  for (int li = 0; li < nlist; ++li) {
    const Seg s = segs[list[li]];
    merge_hm<L, NT, 6, 3>(p, reinterpret_cast<float*>(smem), tid, s.np, 0, R, vsc, s.b, s.hg,
                          [&](int k) { return s.s0 + k; }, [&](int row) {
      return p.qkv + (static_cast<size_t>(s.b) * L + (row >> 4)) * tokstride + (p.Hq + 2 * p.Hkv) * 64 +
             (s.hg * 16 + (row & 15)) * 64;
    });
  }
  }
  if (p.prof != nullptr && tid == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 4), gtimer());
    gstamp(p, 7, true);
    gstamp(p, 8, false);
    if (kProf) {
      p.prof[2048 + 4 * cta + 1] = static_cast<long long>(gtimer());
      p.prof[2048 + 4 * cta + 2] += 1000 * nlist;
    }
  }
}

// ------------------------------------------------------------------------------------------
// Occupancy mode, q_len 1. No warp specialization: each warp streams its own 32-key blocks
// into a private ring of NSW shared-memory stages with cp.async and computes them with
// mma.sync m16n8k16 F16 (Hopper has no FP8 mma.sync; E4M3 -> F16 is exact, so S and O match
// the FP8 path, and P is kept in F16). S (16 query heads x 8 keys) = Q K^T, block-diagonal over
// the unit's two KV heads (rows 0-7 are KV head 0's query heads, 8-15 KV head 1's), and O^T
// (16 dims x 8 query heads) += V^T P^T per KV head, the V^T fragments built in registers by
// byte permutes. The keys of all units are split evenly over the CTAs as in the balanced mode; a
// CTA's blocks go round-robin to its warps, which merge through shared memory at the end of
// each segment.
constexpr int OB = 32;                // keys per block
constexpr int OSTAGE = 2 * OB * 128;  // a block's K rows, then its V rows
constexpr int OSEG = 4;               // segments prepared at once

template <int W, int NSW>
struct OCfg {
  static constexpr int NTH = 32 * W;
  static constexpr int OFF_Q = W * NSW * OSTAGE;        // E4M3 queries per prepared segment, 16 x 64
  static constexpr int OFF_NK = OFF_Q + OSEG * 1024;    // the segment's new key row (both KV heads)
  static constexpr int OFF_NV = OFF_NK + OSEG * 128;    // and value row
  static constexpr int OFF_UNIT = OFF_NV + OSEG * 128;  // P, n, lo, seq per unit
  static constexpr int OFF_SEG = OFF_UNIT + MAXU * 16;
  static constexpr int OFF_LIST = OFF_SEG + MAXU * static_cast<int>(sizeof(Seg));
  static constexpr int OFF_FS = OFF_LIST + MAXU * 4;    // the stage each warp flushed its state to
  static constexpr int OFF_BOFF = OFF_FS + 32 * 4;      // first block of each prepared segment
  static constexpr int OFF_MISC = OFF_BOFF + (OSEG + 1) * 4;
  static constexpr int SMEM = OFF_MISC + 16 + 128;      // + slack to align the base to 128
};

// The 16-byte chunk swizzle of row r of a stage: conflict-free for the K fragment reads (rows
// g, g + 1 in a quarter warp) and for the V reads (rows 2t + c in a half warp).
__device__ __forceinline__ int oswz(int r) { return (r & 6) ^ ((r & 1) << 2); }
__device__ __forceinline__ void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(ptr));
}
__device__ __forceinline__ void cp_async16z(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// A read-only load the compiler can neither move nor redo (a rematerialized page-table load
// costs another DRAM round trip where the value is needed).
__device__ __forceinline__ int ldg_pin(const int* ptr) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Four E4M3 bytes to two F16 pairs: lo holds bytes 0, 1 (byte 0 in the low half), hi bytes 2, 3.
__device__ __forceinline__ void f8x4_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(x));
}
__device__ __forceinline__ uint32_t f16pair(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
// finalize with the row's four gate values already loaded.
__device__ __forceinline__ void finalize_v(const Params& p, bool valid, int row, int dg, float4 o, float l,
                                           float vsc, uint2 gv, int b, int hg, int L) {
  const float inv = valid ? vsc / l : 0.f;
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  const float ss = sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  if (valid) {
    float gt[4];
    bf16x4_to_f32(gv, gt);
    const float y0 = a0 * rn / (1.f + __expf(-gt[0]));
    const float y1 = a1 * rn / (1.f + __expf(-gt[1]));
    const float y2 = a2 * rn / (1.f + __expf(-gt[2]));
    const float y3 = a3 * rn / (1.f + __expf(-gt[3]));
    const int j = row >> 4, h = row & 15;
    const size_t t = static_cast<size_t>(b) * L + j;
    __nv_bfloat162 lo = __floats2bfloat162_rn(y0, y1), hi = __floats2bfloat162_rn(y2, y3);
    uint2 v;
    v.x = *reinterpret_cast<uint32_t*>(&lo);
    v.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p.out + t * (p.Hq * 64) + (hg * 16 + h) * 64 + dg * 4) = v;
  }
}

// Splits over more than OHMIN pieces merge in two levels: the last of each group of occ_gs(np)
// consecutive pieces folds the group into its first piece, and the last group folds those.
constexpr int OHMIN = 24;
constexpr int OCNT1 = 1 << 14;  // the group counters: p.cnt[OCNT1 + s0 + group]
__device__ __forceinline__ int occ_gs(int np) {
  if (np <= OHMIN) return np;
  int gs = 1;
  while (gs * gs < np) ++gs;
  return gs;
}

// Folds the n states (R rows each) of pieces base, base + stride, ... The thread of (row, dg)
// loads its float4 of OCH pieces at once, then rescales once per OCH. out < 0 finalizes the
// rows (gate(row): the row's gate); otherwise the folded state goes to piece out, which may be
// one of the inputs (each thread rewrites only what it read itself). out = -2 writes nothing.
constexpr int OCH = 12;
template <int R, int NTH, int L, typename GateFn>
__device__ __forceinline__ void occ_merge(const Params& p, int tid, int base, int stride, int n, int out, float vsc,
                                          int b, int hg, GateFn gate) {
#pragma unroll 1
  for (int b0 = 0; b0 < R * 16; b0 += NTH) {
    const int idx = b0 + tid;
    const bool valid = idx < R * 16;
    const int row = valid ? (idx >> 4) : 0, dg = idx & 15;
    uint2 gv = make_uint2(0u, 0u);
    if (out == -1 && valid) gv = *reinterpret_cast<const uint2*>(gate(row) + dg * 4);
    float m = -INFINITY, l = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int k0 = 0; k0 < n; k0 += OCH) {
      float mk[OCH], lk[OCH];
      float4 vk[OCH];
#pragma unroll
      for (int j = 0; j < OCH; ++j) {
        mk[j] = -INFINITY;
        lk[j] = 0.f;
        vk[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (valid && k0 + j < n) {
          const size_t gi = static_cast<size_t>(base + (k0 + j) * stride) * R + row;
          mk[j] = __ldcg(p.wsm + gi);
          lk[j] = __ldcg(p.wsl + gi);
          vk[j] = __ldcg(reinterpret_cast<const float4*>(p.wso + gi * 64 + dg * 4));
        }
      }
      float mc = m;
#pragma unroll
      for (int j = 0; j < OCH; ++j) mc = fmaxf(mc, mk[j]);
      if (mc != -INFINITY) {
        const float fa = ex2(m - mc);
        l *= fa;
        o.x *= fa;
        o.y *= fa;
        o.z *= fa;
        o.w *= fa;
#pragma unroll
        for (int j = 0; j < OCH; ++j) {
          const float f = ex2(mk[j] - mc);
          l += f * lk[j];
          o.x += f * vk[j].x;
          o.y += f * vk[j].y;
          o.z += f * vk[j].z;
          o.w += f * vk[j].w;
        }
        m = mc;
      }
    }
    if (out == -1) {
      finalize_v(p, valid, row, dg, o, l, vsc, gv, b, hg, L);
    } else if (out >= 0) {
      __syncwarp();  // the row's other lanes have read m and l of piece out
      if (valid) {
        const size_t gi = static_cast<size_t>(out) * R + row;
        *reinterpret_cast<float4*>(p.wso + gi * 64 + dg * 4) = o;
        if (dg == 0) {
          p.wsm[gi] = m;
          p.wsl[gi] = l;
        }
      }
    }
  }
}

__device__ __forceinline__ int ld_acquire(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

// Folds row `row` of the n states of pieces base .. base + n - 1 (16 rows each) and writes it:
// thread (piece group pg, dg) folds pieces pg, pg + NTH / 16, ..., OCH at a time; then warp 0
// combines the groups through `scratch` and finalizes. All NTH threads call it.
template <int NTH, int L, typename GateFn>
__device__ __forceinline__ void occ_merge_row(const Params& p, float* scratch, int tid, int base, int n, int row,
                                              float vsc, int b, int hg, GateFn gate, bool dry = false) {
  constexpr int NPG = NTH / 16;
  const int dg = tid & 15, pg = tid >> 4;
  uint2 gv = make_uint2(0u, 0u);
  if (tid < 16) gv = *reinterpret_cast<const uint2*>(gate(row) + dg * 4);
  float m = -INFINITY, l = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
  for (int k0 = pg; k0 < n; k0 += OCH * NPG) {
    float mk[OCH], lk[OCH];
    float4 vk[OCH];
#pragma unroll
    for (int j = 0; j < OCH; ++j) {
      mk[j] = -INFINITY;
      lk[j] = 0.f;
      vk[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      const int k = k0 + j * NPG;
      if (k < n) {
        const size_t gi = static_cast<size_t>(base + k) * 16 + row;
        mk[j] = __ldcg(p.wsm + gi);
        lk[j] = __ldcg(p.wsl + gi);
        vk[j] = __ldcg(reinterpret_cast<const float4*>(p.wso + gi * 64 + dg * 4));
      }
    }
    float mc = m;
#pragma unroll
    for (int j = 0; j < OCH; ++j) mc = fmaxf(mc, mk[j]);
    if (mc != -INFINITY) {
      const float fa = ex2(m - mc);
      l *= fa;
      o.x *= fa;
      o.y *= fa;
      o.z *= fa;
      o.w *= fa;
#pragma unroll
      for (int j = 0; j < OCH; ++j) {
        const float f = ex2(mk[j] - mc);
        l += f * lk[j];
        o.x += f * vk[j].x;
        o.y += f * vk[j].y;
        o.z += f * vk[j].z;
        o.w += f * vk[j].w;
      }
      m = mc;
    }
  }
  // scratch: NPG x 16 float4 of O, then NPG m and NPG l
  reinterpret_cast<float4*>(scratch)[pg * 16 + dg] = o;
  if (dg == 0) {
    scratch[NPG * 64 + pg] = m;
    scratch[NPG * 65 + pg] = l;
  }
  __syncthreads();
  if (tid < 32) {
    const bool valid = tid < 16 && !dry;
    float M = -INFINITY;
    for (int g = 0; g < NPG; ++g) M = fmaxf(M, scratch[NPG * 64 + g]);
    float lt = 0.f;
    float4 ot = make_float4(0.f, 0.f, 0.f, 0.f);
    if (M != -INFINITY) {
      for (int g = 0; g < NPG; ++g) {
        const float mg = scratch[NPG * 64 + g];
        if (mg != -INFINITY) {
          const float f = ex2(mg - M);
          lt += f * scratch[NPG * 65 + g];
          const float4 v = reinterpret_cast<const float4*>(scratch)[g * 16 + (tid & 15)];
          ot.x += f * v.x;
          ot.y += f * v.y;
          ot.z += f * v.z;
          ot.w += f * v.w;
        }
      }
    }
    finalize_v(p, valid, row, tid & 15, ot, lt, vsc, gv, b, hg, L);
  }
  __syncthreads();  // the scratch is free again
}

// The first segment of the prepared ones (cs .. cs + nsc - 1) that holds chunk block gb.
__device__ __forceinline__ int oseg_of(const int* boff, int nsc, int gb) {
  int k = 0;
  while (k + 1 < nsc && gb >= boff[k + 1]) ++k;
  return k;
}

template <int W, int NSW>
__global__ void __launch_bounds__(32 * W, 1) occ_kernel(const Params p) {
  using C = OCfg<W, NSW>;
  constexpr int NTH = C::NTH;
  constexpr int L = 1;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128u - (smem_u32(smem_raw) & 127u)) & 127u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x, G = p.G;
  const int NG = p.Hkv / 2, nunits = p.B * NG;
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const int row_bytes = p.Hkv * 64;
  const int pg = p.page, psh = p.page_shift;
  int* misc = reinterpret_cast<int*>(smem + C::OFF_MISC);
  Seg* segs = reinterpret_cast<Seg*>(smem + C::OFF_SEG);
  int* ut = reinterpret_cast<int*>(smem + C::OFF_UNIT);  // unit u: P (key offset), n, lo, seq
  int* list = reinterpret_cast<int*>(smem + C::OFF_LIST);
  int* fs = reinterpret_cast<int*>(smem + C::OFF_FS);
  int* boff = reinterpret_cast<int*>(smem + C::OFF_BOFF);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const float coef = p.coef * ksc;
  const int win = p.window;
  // Debug profile (CTA 0, warp 0): stamps in prof[0..6], per-block phase sums in prof[8..13].
  const bool prf = kProf && p.prof != nullptr && cta == 0 && warp == 0 && lane == 0;
  long long pw = 0, pq = 0, pm = 0, pv = 0, pn = 0, pc = 0;
  if (prf) p.prof[0] = clock64();
  if (kProf && p.prof != nullptr && tid == 0)
    atomicMin(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 3), gtimer());
  // Debug timeline of every CTA (global ns): start, warp 0's first block landed, blocks done, end.
  const bool ptl = kProf && p.prof != nullptr && cta < 240 && tid == 0;
  if (ptl) p.prof[16 + 4 * cta] = static_cast<long long>(gtimer());
  if ((p.oflags & 2) && win == 0) {
    // The lengths come from memory: meanwhile start what the prologue reads next, guessing that
    // every request has max_pages * page keys (their split over the CTAs is then known): this
    // CTA's first request's token rows (query, new key and value, gate) and its keys' pages.
    const long long Kmax = static_cast<long long>(p.max_pages) * pg, Tg = Kmax * nunits;
    const long long A0 = cta * Tg / G, A1 = (cta + 1) * Tg / G;
    const int u0 = static_cast<int>(min(A0 / Kmax, static_cast<long long>(nunits - 1))), b0 = u0 / NG;
    const int rows = 2 * p.Hq + 2 * p.Hkv;
    if (tid < rows) prefetch_l2(p.qkv + static_cast<size_t>(b0) * tokstride + tid * 64);
    // page-table lines (32 entries) of keys A0 .. A1 of request b0 (the CTA's first unit)
    const long long k0 = A0 - static_cast<long long>(u0) * Kmax, k1 = min(A1 - static_cast<long long>(u0) * Kmax, Kmax);
    const long long e0 = k0 / pg, e1 = (k1 + pg - 1) / pg;
    for (long long e = e0 + 32 * (tid - rows); tid >= rows && e < e1 + 31; e += 32 * (NTH - rows))
      prefetch_l2(p.pt + static_cast<size_t>(b0) * p.max_pages + min(e, e1 - 1));
  }

  // With one unit (and no RoPE) the queries need no lengths: the other warps prepare them while
  // warp 0 reads the lengths (oflags 8), and run the merge code once on dummy data (oflags 4).
  const bool qpre = (p.oflags & 8) && nunits == 1 && !p.rope;
  if (warp != 0 && qpre) {
#pragma unroll 1
    for (int idx = tid - 32; idx < 256; idx += NTH - 32) {
      const int r = idx >> 4, l16 = idx & 15;
      float x[4];
      bf16x4_to_f32(*reinterpret_cast<const uint2*>(p.qkv + r * 64 + 4 * l16), x);
      rms_rope(x, nullptr);
      *reinterpret_cast<uint32_t*>(smem + C::OFF_Q + r * 64 + 4 * l16) = e4m3x4(x[0], x[1], x[2], x[3]);
    }
  }
  if (warp != 0 && (p.oflags & 4))
    occ_merge<16, NTH, L>(p, tid - 32, cta, 1, 1, -2, vsc, 0, 0, [&](int) { return p.qkv; });

  if (warp == 0) {
    // Unit lengths and their prefix sums, then this CTA's segments (as in attn_bal).
    int carry = 0;
    for (int u0 = 0; u0 < nunits; u0 += 32) {
      const int u = u0 + lane;
      int n = 0, lo = 0, sq = 0;
      if (u < nunits) {
        sq = __ldg(p.seq_lens + u / NG);
        lo = win > 0 ? max(0, sq - win + 1) : 0;
        n = sq + L - lo;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      if (u < nunits) {
        ut[4 * u] = carry + incl - n;
        ut[4 * u + 1] = n;
        ut[4 * u + 2] = lo;
        ut[4 * u + 3] = sq;
      }
      carry += __shfl_sync(FULL, incl, 31);
    }
    __syncwarp();
    const long long T = carry;
    // Over min(G, T) CTAs, so that every CTA that a unit's pieces span owns keys.
    const int Ge = static_cast<int>(min(static_cast<long long>(G), T));
    const long long A = cta < Ge ? static_cast<long long>(cta) * T / Ge : T;
    const long long Bc = cta < Ge ? static_cast<long long>(cta + 1) * T / Ge : T;
    auto cta_of = [&](long long x) { return static_cast<int>(((x + 1) * Ge + T - 1) / T - 1); };
    int ua = 0, ub = 0;
    for (int u0 = 0; u0 < nunits; u0 += 32) {
      const int u = u0 + lane;
      const bool before = u < nunits && ut[4 * u] + ut[4 * u + 1] <= A;
      const bool started = u < nunits && ut[4 * u] < Bc;
      ua += __popc(__ballot_sync(FULL, before));
      ub += __popc(__ballot_sync(FULL, started));
    }
    const int nseg = Bc > A ? ub - ua : 0;
    for (int i0 = 0; i0 < nseg; i0 += 32) {
      const int i = i0 + lane;
      if (i < nseg) {
        Seg s;
        const int u = ua + i;
        const int P0 = ut[4 * u], n = ut[4 * u + 1], lo = ut[4 * u + 2];
        s.b = u / NG;
        s.hg = u % NG;
        s.k0 = lo + static_cast<int>(max(A, static_cast<long long>(P0)) - P0);
        s.k1 = lo + static_cast<int>(min(Bc, static_cast<long long>(P0) + n) - P0);
        s.seq = ut[4 * u + 3];
        s.u = u;
        const int c0 = cta_of(P0);
        s.s0 = c0 + u;
        s.np = cta_of(static_cast<long long>(P0) + n - 1) - c0 + 1;
        s.t0 = s.nt = 0;
        segs[i] = s;
      }
    }
    if (lane == 0) {
      misc[0] = nseg;
      misc[1] = 0;  // units to merge
    }
  }
  __syncthreads();
  const int nseg = misc[0];
  if (prf) p.prof[1] = clock64();

  uint8_t* ring = smem + warp * NSW * OSTAGE;
  const uint32_t ring_s = smem_u32(ring);
  const int q8 = lane >> 3, c8 = lane & 7;  // copies: key 4i + q8 of a block, 16-byte chunk c8
#pragma unroll 1
  for (int cs = 0; cs < nseg; cs += OSEG) {
    const int nsc = min(OSEG, nseg - cs);
    // Queries: scaleless RMSNorm, RoPE at the request's position, E4M3 (unless done above).
#pragma unroll 1
    for (int b0 = 0; b0 < (qpre ? 0 : nsc * 256); b0 += NTH) {
      const int idx = b0 + tid;
      const bool valid = idx < nsc * 256;
      const int k = valid ? (idx >> 8) : 0, r = (idx >> 4) & 15, l16 = idx & 15;
      const Seg& s = segs[cs + k];
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (valid)
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(s.b) * tokstride +
                                                      (s.hg * 16 + r) * 64 + 4 * l16),
                      x);
      float2 rt[2];
      if (p.rope) {
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          const float ang = __fmul_rn(static_cast<float>(s.seq), __ldg(p.inv_freq + 2 * l16 + k2));
          float sn, cn;
          sincosf(ang, &sn, &cn);
          rt[k2] = make_float2(cn, sn);
        }
      }
      rms_rope(x, p.rope ? rt : nullptr);
      if (valid) *reinterpret_cast<uint32_t*>(smem + C::OFF_Q + k * 1024 + r * 64 + 4 * l16) = e4m3x4(x[0], x[1], x[2], x[3]);
    }
    // The new key and value of segments that hold the request's last key: into shared memory
    // for the copies, and into the cache.
#pragma unroll 1
    for (int b0 = 0; b0 < nsc * 64; b0 += NTH) {
      const int idx = b0 + tid;
      const int k = min(idx >> 6, nsc - 1), r = (idx >> 4) & 3, l16 = idx & 15;
      const int kind = r >> 1, kh = r & 1;  // kind is uniform per warp
      const Seg& s = segs[cs + k];
      const bool valid = idx < nsc * 64 && s.k1 > s.seq;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (valid)
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(s.b) * tokstride +
                                                      (p.Hq + kind * p.Hkv + 2 * s.hg + kh) * 64 + 4 * l16),
                      x);
      float xn[4] = {x[0], x[1], x[2], x[3]};
      float2 rt[2];
      if (p.rope) {
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          const float ang = __fmul_rn(static_cast<float>(s.seq), __ldg(p.inv_freq + 2 * l16 + k2));
          float sn, cn;
          sincosf(ang, &sn, &cn);
          rt[k2] = make_float2(cn, sn);
        }
      }
      rms_rope(xn, p.rope ? rt : nullptr);
      if (valid) {
        const float sc = kind ? vsc : ksc;
        const uint32_t packed = kind ? e4m3x4(x[0] / sc, x[1] / sc, x[2] / sc, x[3] / sc)
                                     : e4m3x4(xn[0] / sc, xn[1] / sc, xn[2] / sc, xn[3] / sc);
        *reinterpret_cast<uint32_t*>(smem + (kind ? C::OFF_NV : C::OFF_NK) + k * 128 + kh * 64 + 4 * l16) = packed;
        const long long crow = p.cache_loc[s.b];
        *reinterpret_cast<uint32_t*>((kind ? p.vc : p.kc) + crow * row_bytes + (2 * s.hg + kh) * 64 + 4 * l16) = packed;
      }
    }
    if (tid == 0) {
      int o = 0;
      for (int k = 0; k < nsc; ++k) {
        boff[k] = o;
        o += (segs[cs + k].k1 - segs[cs + k].k0 + OB - 1) / OB;
      }
      boff[nsc] = o;
    }
    __syncthreads();  // queries, new rows, block offsets
    const int nb = boff[nsc];
    if (prf && cs == 0) p.prof[3] = clock64();

    // The page of key kt + lane of chunk block gb (keys before the new ones only; 0 for others).
    // Nothing here uses the loaded value, so the warp waits for it only when issue() does.
    auto load_pt = [&](int gb) {
      int r = 0;
      if (gb < nb) {
        const int k = oseg_of(boff, nsc, gb);
        const Seg& s = segs[cs + k];
        const int key = s.k0 + (gb - boff[k]) * OB + lane;
        const int e = psh >= 0 ? (key >> psh) : (key / pg);
        if (key < min(s.k1, s.seq)) r = __ldg(p.pt + static_cast<size_t>(s.b) * p.max_pages + e);
      }
      return r;
    };
    // Copies chunk block gb into stage st; pte holds its pages (load_pt). Always commits a group.
    auto issue = [&](int gb, int st, int pte) {
      if (gb < nb) {
        const int k = oseg_of(boff, nsc, gb);
        const Seg& s = segs[cs + k];
        const int kt = s.k0 + (gb - boff[k]) * OB;
        // Lane l's cache row (key kt + l) from its page, then the rows of this lane's copies.
        const int e = psh >= 0 ? ((kt + lane) >> psh) : ((kt + lane) / pg);
        const int ptv = pte * pg + (kt + lane - e * pg);
        int rid[OB / 4];
#pragma unroll
        for (int i = 0; i < OB / 4; ++i) rid[i] = __shfl_sync(FULL, ptv, 4 * i + q8);
        const int kend = min(s.k1, s.seq);
        const uint8_t* ksrc = p.kc + s.hg * 128 + c8 * 16;
        const uint8_t* vsrc = p.vc + s.hg * 128 + c8 * 16;
        const uint32_t dKs = ring_s + st * OSTAGE;
        if (kt + OB <= kend) {
#pragma unroll
          for (int i = 0; i < OB / 4; ++i) {
            const int r = 4 * i + q8;
            const uint32_t off = r * 128 + ((c8 ^ oswz(r)) << 4);
            const long long src = static_cast<long long>(rid[i]) * row_bytes;
            cp_async16z(dKs + off, ksrc + src);
            cp_async16z(dKs + OB * 128 + off, vsrc + src);
          }
        } else {
          // The unit's last block: new keys from shared memory, zeros past the segment.
          const int k1 = s.k1, sq = s.seq;
          const uint8_t* nk = smem + C::OFF_NK + k * 128 + c8 * 16;
          const uint8_t* nv = smem + C::OFF_NV + k * 128 + c8 * 16;
          uint8_t* dK = ring + st * OSTAGE;
#pragma unroll 1
          for (int i = 0; i < OB / 4; ++i) {
            const int r = 4 * i + q8;
            const int key = kt + r;
            const int off = r * 128 + ((c8 ^ oswz(r)) << 4);
            if (key < kend) {
              const long long src = static_cast<long long>(rid[i]) * row_bytes;
              cp_async16z(dKs + off, ksrc + src);
              cp_async16z(dKs + OB * 128 + off, vsrc + src);
            } else {
              uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
              if (key < k1) {
                kv = *reinterpret_cast<const uint4*>(nk + (key - sq) * 128);
                vv = *reinterpret_cast<const uint4*>(nv + (key - sq) * 128);
              }
              *reinterpret_cast<uint4*>(dK + off) = kv;
              *reinterpret_cast<uint4*>(dK + OB * 128 + off) = vv;
            }
          }
        }
      }
      cp_commit();
    };

    // This warp's blocks are warp, warp + W, ...: the first NSW - 1 now, then one per step,
    // with their cache rows two steps ahead.
    int ptA, ptB;
    {
      int pti[NSW - 1];
#pragma unroll
      for (int i = 0; i < NSW - 1; ++i) pti[i] = load_pt(warp + i * W);
      ptA = load_pt(warp + (NSW - 1) * W);
      ptB = load_pt(warp + NSW * W);
#pragma unroll
      for (int i = 0; i < NSW - 1; ++i) issue(warp + i * W, i, pti[i]);
    }

    int i = 0;  // the warp's next block to compute
#pragma unroll 1
    for (int k = 0; k < nsc; ++k) {
      const Seg s = segs[cs + k];
      // Q fragments in F16: qf[h][st][0] holds dims 16t + 4st + 0, 1 of row g (h = 0) or 8 + g
      // (h = 1), qf[h][st][1] dims + 2, + 3 -- the dims k-step st pairs with the keys' bytes.
      uint32_t qf[2][4][2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 qv = *reinterpret_cast<const uint4*>(smem + C::OFF_Q + k * 1024 + (8 * h + g) * 64 + 16 * t);
        f8x4_f16(qv.x, qf[h][0][0], qf[h][0][1]);
        f8x4_f16(qv.y, qf[h][1][0], qf[h][1][1]);
        f8x4_f16(qv.z, qf[h][2][0], qf[h][2][1]);
        f8x4_f16(qv.w, qf[h][3][0], qf[h][3][1]);
      }
      float O[2][4][4];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 0; m < 4; ++m) O[h][m][0] = O[h][m][1] = O[h][m][2] = O[h][m][3] = 0.f;
      float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
      const int bend = boff[k + 1];
#pragma unroll 1
      for (; warp + i * W < bend; ++i) {
        __syncwarp();  // every lane is done with the stage about to be refilled
        long long c0 = 0;
        if (prf) c0 = clock64();
        issue(warp + (i + NSW - 1) * W, (i + NSW - 1) % NSW, ptA);
        ptA = ptB;
        ptB = load_pt(warp + (i + NSW + 1) * W);
        cp_wait<NSW - 1>();
        __syncwarp();  // block i has landed, for every lane's copies
        const int kt = s.k0 + (warp + i * W - boff[k]) * OB;
        const uint8_t* stK = ring + (i % NSW) * OSTAGE;
        const uint8_t* stV = stK + OB * 128;
        if (ptl && warp == 0 && i == 0 && cs == 0) p.prof[16 + 4 * cta + 1] = static_cast<long long>(gtimer());
        long long c1 = 0;
        if (prf) {
          c1 = clock64();
          if (pn == 0) p.prof[4] = c1;
          pw += c1 - c0;
        }

        // S = Q K^T: rows g (KV head 0's query head g) and 8 + g (KV head 1's), keys 8j + 2t, + 1.
        float S[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint4 kv = *reinterpret_cast<const uint4*>(stK + (8 * j + g) * 128 + (((4 * h + t) ^ oswz(g)) << 4));
            uint32_t kb[4][2];
            f8x4_f16(kv.x, kb[0][0], kb[0][1]);
            f8x4_f16(kv.y, kb[1][0], kb[1][1]);
            f8x4_f16(kv.z, kb[2][0], kb[2][1]);
            f8x4_f16(kv.w, kb[3][0], kb[3][1]);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
              if (h == 0)
                mma16(S[j], qf[0][st][0], 0u, qf[0][st][1], 0u, kb[st][0], kb[st][1]);
              else
                mma16(S[j], 0u, qf[1][st][0], 0u, qf[1][st][1], kb[st][0], kb[st][1]);
            }
          }
        }
        long long c2 = 0;
        if (prf) {
          c2 = clock64();
          pq += c2 - c1;
        }
        // Online softmax in log2 units scaled by coef (> 0); P times 2^8 as in the FP8 path.
        const bool mask = kt + OB > s.k1;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (mask) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
              if (kt + 8 * j + 2 * t + (e & 1) >= s.k1) S[j][e] = -INFINITY;
          }
          mx0 = fmaxf(mx0, fmaxf(S[j][0], S[j][1]));
          mx1 = fmaxf(mx1, fmaxf(S[j][2], S[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
        const float mn0 = fmaxf(m0, mx0 * coef), mn1 = fmaxf(m1, mx1 * coef);
        const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
        const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        l0 *= al0;
        l1 *= al1;
        const float sh0 = 8.f - mu0, sh1 = 8.f - mu1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          S[j][0] = ex2(fmaf(S[j][0], coef, sh0));
          S[j][1] = ex2(fmaf(S[j][1], coef, sh0));
          S[j][2] = ex2(fmaf(S[j][2], coef, sh1));
          S[j][3] = ex2(fmaf(S[j][3], coef, sh1));
          l0 += S[j][0] + S[j][1];
          l1 += S[j][2] + S[j][3];
        }
        // P^T fragments of KV head h, k-step ks: keys 16ks + 2t, + 1 and 16ks + 8 + 2t, + 1.
        uint32_t pb[2][2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            pb[h][ks][0] = f16pair(S[2 * ks][2 * h], S[2 * ks][2 * h + 1]);
            pb[h][ks][1] = f16pair(S[2 * ks + 1][2 * h], S[2 * ks + 1][2 * h + 1]);
          }
        // O^T columns are query heads 2t, 2t + 1, whose rescale factors live in lanes 8t, 8t + 4.
        const float a0e = __shfl_sync(FULL, al0, 8 * t), a0o = __shfl_sync(FULL, al0, 8 * t + 4);
        const float a1e = __shfl_sync(FULL, al1, 8 * t), a1o = __shfl_sync(FULL, al1, 8 * t + 4);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          O[0][m][0] *= a0e;
          O[0][m][1] *= a0o;
          O[0][m][2] *= a0e;
          O[0][m][3] *= a0o;
          O[1][m][0] *= a1e;
          O[1][m][1] *= a1o;
          O[1][m][2] *= a1e;
          O[1][m][3] *= a1o;
        }
        long long c3 = 0;
        if (prf) {
          c3 = clock64();
          pm += c3 - c2;
        }
        // O^T += V^T P^T per KV head h: A rows g and g + 8 of m-tile m are dims 8g + 2m and
        // 8g + 2m + 1, so a lane reads 8 bytes (dims 8g .. 8g + 7) of 8 keys and pairs them.
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int cb = 4 * h + (g >> 1), ho = (g & 1) * 8;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint2 v[4];  // keys 16ks + 2t, + 1, 16ks + 8 + 2t, + 1
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              const int r = 16 * ks + 2 * t + (kk & 1) + 8 * (kk >> 1);
              v[kk] = *reinterpret_cast<const uint2*>(stV + r * 128 + ((cb ^ oswz(r)) << 4) + ho);
            }
            uint32_t a[4][4];  // m-tile, then A register
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const uint32_t x0 = half ? v[0].y : v[0].x, x1 = half ? v[1].y : v[1].x;
              const uint32_t x2 = half ? v[2].y : v[2].x, x3 = half ? v[3].y : v[3].x;
              f8x4_f16(prmt(x0, x1, 0x5140), a[2 * half][0], a[2 * half][1]);
              f8x4_f16(prmt(x0, x1, 0x7362), a[2 * half + 1][0], a[2 * half + 1][1]);
              f8x4_f16(prmt(x2, x3, 0x5140), a[2 * half][2], a[2 * half][3]);
              f8x4_f16(prmt(x2, x3, 0x7362), a[2 * half + 1][2], a[2 * half + 1][3]);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) mma16(O[h][m], a[m][0], a[m][1], a[m][2], a[m][3], pb[h][ks][0], pb[h][ks][1]);
          }
        }
        if (prf) {
          // the PV results are consumed by the next block; a dependent read closes the phase
          const float z = O[0][0][0] + O[1][3][3];
          const long long c4 = clock64();
          pv += c4 - c3;
          pn += 1;
          if (z == 12345.f) pc += 1;
        }
      }

      // The segment is done: this warp's state goes to its free stage (the last one it
      // computed), then the CTA merges the warps' states.
      l0 += __shfl_xor_sync(FULL, l0, 1);
      l1 += __shfl_xor_sync(FULL, l1, 1);
      l0 += __shfl_xor_sync(FULL, l0, 2);
      l1 += __shfl_xor_sync(FULL, l1, 2);
      const int fsi = (i + NSW - 1) % NSW;
      float* fb = reinterpret_cast<float*>(ring + fsi * OSTAGE);
      __syncwarp();
      if (t == 0) {
        fb[g] = m0;
        fb[8 + g] = m1;
        fb[16 + g] = l0;
        fb[24 + g] = l1;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int par = 0; par < 2; ++par)
            *reinterpret_cast<float2*>(fb + 32 + (8 * h + 2 * t + par) * 64 + 8 * g + 2 * m) =
                make_float2(O[h][m][par], O[h][m][par + 2]);
      if (lane == 0) fs[warp] = fsi;
      __syncthreads();
#pragma unroll 1
      for (int b0 = 0; b0 < 256; b0 += NTH) {
        const int idx = b0 + tid;
        const bool valid = idx < 256;
        const int row = valid ? (idx >> 4) : 0, dg = idx & 15;
        float M = -INFINITY;
        for (int w = 0; w < W; ++w)
          M = fmaxf(M, reinterpret_cast<const float*>(smem + (w * NSW + fs[w]) * OSTAGE)[row]);
        float l = 0.f;
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        if (M != -INFINITY) {
          for (int w = 0; w < W; ++w) {
            const float* wb = reinterpret_cast<const float*>(smem + (w * NSW + fs[w]) * OSTAGE);
            const float mw = wb[row];
            if (mw != -INFINITY) {
              const float f = ex2(mw - M);
              l += f * wb[16 + row];
              const float4 v = *reinterpret_cast<const float4*>(wb + 32 + row * 64 + dg * 4);
              o.x += f * v.x;
              o.y += f * v.y;
              o.z += f * v.z;
              o.w += f * v.w;
            }
          }
        }
        if (s.np == 1) {
          finalize(p, valid, row, dg, o, l, vsc,
                   p.qkv + static_cast<size_t>(s.b) * tokstride + (p.Hq + 2 * p.Hkv) * 64 + (s.hg * 16 + row) * 64,
                   s.b, s.hg, L);
        } else if (valid) {
          const size_t gi = (static_cast<size_t>(cta) + s.u) * 16 + row;
          *reinterpret_cast<float4*>(p.wso + gi * 64 + dg * 4) = o;
          if (dg == 0) {
            p.wsm[gi] = M;
            p.wsl[gi] = l;
          }
        }
      }
      __syncthreads();  // the states are read; the piece is written
      if (tid == 0 && s.np > 1) {
        // The last piece of the unit (or of its group of gs pieces, for large splits) merges.
        // One thread's fences order the CTA's piece (through the barrier) before its count and
        // the others' pieces after it (the chunk's closing barrier passes that on).
        // With oflags 16 a large split's last 16 arrivals each take one row (see below).
        const bool spread = (p.oflags & 16) && s.np > OHMIN;
        const int gs = spread ? s.np : occ_gs(s.np), j = cta + s.u - s.s0, gq = j / gs;
        int* c = gs < s.np ? p.cnt + OCNT1 + s.s0 + gq : p.cnt + s.u;
        __threadfence();
        const int old = atomicAdd(c, 1);
        if (spread) {
          if (old >= s.np - 16) list[misc[1]++] = (cs + k) | ((old - (s.np - 16)) << 8);
        } else if (old == min(gs, s.np - gq * gs) - 1) {
          atomicExch(c, 0);
          __threadfence();
          list[misc[1]++] = cs + k;
        }
      }
    }
    cp_wait<0>();
    __syncthreads();  // before the next chunk's prologue
  }

  if (prf) p.prof[5] = clock64();
  if (ptl) p.prof[16 + 4 * cta + 2] = static_cast<long long>(gtimer());
  // Merge the units (or groups) this CTA finished last.
  const int nlist = misc[1];
  // A CTA with nothing to merge runs the row fold once on dummy data (its own piece slot, nothing
  // written): the next launch's merging CTAs then find that code in their SM's instruction cache.
  const int nwarm = (p.oflags & 32) && nlist == 0 ? 1 : 0;
#pragma unroll 1
  for (int li = 0; li < nlist + nwarm; ++li) {
    const bool dry = li == nlist;
    Seg s = segs[dry ? 0 : (list[li] & 255)];
    if (dry) {
      s.b = s.hg = 0;
      s.u = 0;
      s.s0 = cta;
      s.np = OHMIN + 1;
    }
    auto gate = [&](int row) {
      return p.qkv + static_cast<size_t>(s.b) * tokstride + (p.Hq + 2 * p.Hkv) * 64 + (s.hg * 16 + row) * 64;
    };
    if (dry || ((p.oflags & 16) && s.np > OHMIN)) {
      // One of the unit's last 16 arrivals: once every piece is in, fold and write row `row`;
      // the last of the 16 to be done resets the counters.
      long long* mst = ptl && li == 0 && !dry ? p.prof + 1040 + 8 * cta : nullptr;  // debug: merge steps
      if (mst) mst[0] = static_cast<long long>(gtimer());
      const int row = dry ? 0 : list[li] >> 8;
      if (tid == 0 && !dry) {
        while (ld_acquire(p.cnt + s.u) < s.np) __nanosleep(32);
      }
      __syncthreads();
      if (mst) mst[1] = static_cast<long long>(gtimer());
      occ_merge_row<NTH, L>(p, reinterpret_cast<float*>(smem), tid, s.s0, dry ? 1 : s.np, row, vsc, s.b, s.hg, gate, dry);
      if (mst) mst[4] = static_cast<long long>(gtimer());
      if (tid == 0 && !dry && atomicAdd(p.cnt + OCNT1 + s.s0, 1) == 15) {
        atomicExch(p.cnt + s.u, 0);
        atomicExch(p.cnt + OCNT1 + s.s0, 0);
      }
      continue;
    }
    // One call site for both levels (the code runs cold, once per launch).
    const int gs = occ_gs(s.np), gq = (cta + s.u - s.s0) / gs, ng = (s.np + gs - 1) / gs;
    const bool two = gs < s.np;
    int base = s.s0 + gq * gs, stride = 1, n = min(gs, s.np - gq * gs), out = two ? base : -1;
    long long* mst = ptl && li == 0 ? p.prof + 1040 + 8 * cta : nullptr;  // debug: merge steps
    if (mst) mst[0] = static_cast<long long>(gtimer());
#pragma unroll 1
    while (true) {
      occ_merge<16, NTH, L>(p, tid, base, stride, n, out, vsc, s.b, s.hg, gate);
      if (mst) mst[out < 0 ? 4 : 1] = static_cast<long long>(gtimer());
      if (out < 0) break;
      // The group's state is in piece `out`: the last group folds the groups.
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(p.cnt + s.u, 1);
        const int fin = old == ng - 1 ? 1 : 0;
        if (fin) {
          atomicExch(p.cnt + s.u, 0);
          __threadfence();
        }
        misc[2] = fin;
      }
      __syncthreads();
      const bool fin = misc[2] != 0;
      __syncthreads();  // misc[2] is read before another group sets it
      if (mst) mst[2] = static_cast<long long>(gtimer());
      if (!fin) break;
      if (mst) mst[3] = static_cast<long long>(gtimer());
      base = s.s0;
      stride = gs;
      n = ng;
      out = -1;
    }
  }
  if (prf) {
    p.prof[6] = clock64();
    p.prof[8] = pw;
    p.prof[9] = pq;
    p.prof[10] = pm;
    p.prof[11] = pv;
    p.prof[12] = pn;
    p.prof[13] = pc;
  }
  if (ptl) p.prof[16 + 4 * cta + 3] = static_cast<long long>(gtimer());
  if (kProf && p.prof != nullptr && tid == 0)
    atomicMax(reinterpret_cast<unsigned long long*>(p.prof + 127 * 8 + 4), gtimer());
}

template <int W, int NSW>
static int launch_occ(const Params& p, cudaStream_t stream) {
  static bool done = false;
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(occ_kernel<W, NSW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         OCfg<W, NSW>::SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    done = true;
  }
  occ_kernel<W, NSW><<<p.G, 32 * W, OCfg<W, NSW>::SMEM, stream>>>(p);
  return static_cast<int>(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------
// One request, q_len 1, full attention (one unit: both KV heads). The keys 0 .. max_pages * page
// (the page table's size, known from the shapes) split evenly over the G CTAs, so a CTA's page-
// table entries load at once, next to the length, and its K/V gathers start one memory latency
// after the launch. Per warp: its 32-key blocks (warp, warp + NW, ...) in an NBW-stage cp.async
// ring, computed as in occ_kernel (F16 mma.sync, S = Q K^T over both heads, O^T += V^T P^T). The
// CTA merges its warps in shared memory, then adds its state, scaled to the fixed reference
// 2^0, into a global FP32 accumulator (red.global.add): no partial states to fold at the end.
// The last CTA to count in (one atomic) finalizes from the accumulator and zeroes it. A CTA
// whose maximum is outside [-BKW, BKW] (log2 units; real keys and queries stay within about
// +-64, since both are RMS-normalized) writes its state as a piece instead, and the last CTA
// folds those pieces into the accumulator's state: exact for any input.
constexpr int BK_REP = 16;      // accumulator copies (CTA c adds into copy c % BK_REP: less contention)
constexpr int BK_SET = BK_REP * 1040;  // floats of one set of copies: O[16][64], l[16] each
constexpr int BK_BASE = 32768;   // p.cnt + BK_BASE: two sets (calls alternate; one is zeroed early), then:
constexpr int BK_CNT = 2 * BK_SET;     // the arrival count (+ 65536 per fallback piece),
constexpr int BK_EPOCH = BK_CNT + 1;   // the number of calls so far (its parity picks the set),
constexpr int BK_NLIST = BK_CNT + 2;   // fallback list slots taken,
constexpr int BK_LIST = BK_CNT + 3;    // and the fallback pieces' CTAs
constexpr float BKW = 96.f;

template <int NW, int NBW>
struct BKCfg {
  static constexpr int NTH = 32 * NW;
  static constexpr int OFF_Q = NW * NBW * OSTAGE;  // E4M3 queries, 16 x 64
  static constexpr int OFF_NK = OFF_Q + 1024;      // the new key row (both KV heads), FP8
  static constexpr int OFF_NV = OFF_NK + 128;      // and value row
  static constexpr int OFF_GATE = OFF_NV + 128;    // the 16 gate rows, bf16
  static constexpr int OFF_MISC = OFF_GATE + 2048;
  static constexpr int SMEM = OFF_MISC + 16 + 128;
};

template <int NW, int NBW, int PD>
__global__ void __launch_bounds__(32 * NW, 1) b1k_kernel(const Params p) {
  static_assert(PD >= 1 && PD <= NBW, "blocks in flight per warp");
  using C = BKCfg<NW, NBW>;
  constexpr int NTH = C::NTH;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128u - (smem_u32(smem_raw) & 127u)) & 127u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x, G = p.G;
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const int row_bytes = p.Hkv * 64;
  const int pg = p.page, psh = p.page_shift;
  int* bk = p.cnt + BK_BASE;
  const int epoch = __ldg(bk + BK_EPOCH);
  float* acc = reinterpret_cast<float*>(bk) + (epoch & 1) * BK_SET;
  long long* xs = kProf && p.prof != nullptr && cta < 240 ? p.prof + 4096 + 16 * cta : nullptr;  // debug stamps
  if (xs && tid == 0) xs[0] = static_cast<long long>(gtimer());

  // CTA 0 (when G > 1) takes no keys: it finalizes, its code warmed while the others stream.
  // Worker wi's keys [k0c, k1c) of 0 .. Kmax, in nb blocks; the warp's are warp + j NW, j < nbw.
  const int nwk = G > 1 ? G - 1 : 1, wi = G > 1 ? cta - 1 : 0;
  const bool worker = cta > 0 || G == 1;
  const int Kmax = p.max_pages * pg, kq = Kmax / nwk, kr = Kmax - kq * nwk;
  const int k0c = worker ? wi * kq + min(wi, kr) : 0;
  const int k1c = worker ? k0c + kq + (wi < kr ? 1 : 0) : 0;
  const int nb = (k1c - k0c + OB - 1) / OB;
  const int nbw = warp < nb ? (nb - warp + NW - 1) / NW : 0;
  // The page of key kt + lane of the warp's block j (0 past the CTA's keys): nothing depends on
  // the length yet; entries past the request's pages are read but never used.
  auto load_pt = [&](int j) {
    int r = 0;
    const int key = k0c + (warp + j * NW) * OB + lane;
    if (j < nbw && key < k1c) r = __ldg(p.pt + (psh >= 0 ? (key >> psh) : (key / pg)));
    return r;
  };
  // Every load that does not depend on another goes out first: this thread's query or new-row
  // values (they would wait behind the gathers otherwise), the page-table entries, the length.
  uint2 xin = make_uint2(0u, 0u);
  for (int idx = tid; idx < 256 + 64; idx += NTH) {
    if (idx < 256) {
      xin = *reinterpret_cast<const uint2*>(p.qkv + (idx >> 4) * 64 + 4 * (idx & 15));
    } else {
      const int i2 = idx - 256, r = i2 >> 4;
      xin = *reinterpret_cast<const uint2*>(p.qkv + (p.Hq + (r >> 1) * p.Hkv + (r & 1)) * 64 + 4 * (i2 & 15));
    }
  }
  int pte[NBW];
#pragma unroll
  for (int j = 0; j < NBW; ++j) pte[j] = load_pt(j);
  const int seq = __ldg(p.seq_lens);
  const long long crow = __ldg(p.cache_loc);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const float coef = p.coef * ksc;
  // The gate rows, for the CTA that finalizes (one commit group, the oldest).
  if (tid < 128)
    cp_async16z(smem_u32(smem + C::OFF_GATE) + tid * 16,
                p.qkv + (p.Hq + 2 * p.Hkv) * 64 + tid * 8);
  cp_commit();
  const int kce = min(k1c, seq);      // keys before kce come from the cache
  const int kv = min(k1c, seq + 1);   // keys before kv are attended

  uint8_t* ring = smem + warp * NBW * OSTAGE;
  const uint32_t ring_s = smem_u32(ring);
  const int q8 = lane >> 3, c8 = lane & 7;  // copies: key 4i + q8 of a block, 16-byte chunk c8
  // Copies the warp's block j into stage st (cached keys only); always commits a group.
  auto issue = [&](int j, int st, int pv) {
    const int kt = k0c + (warp + j * NW) * OB;
    if (j < nbw && kt < kce) {
      const int e = psh >= 0 ? ((kt + lane) >> psh) : ((kt + lane) / pg);
      const int ptv = pv * pg + (kt + lane - e * pg);
      const uint8_t* ksrc = p.kc + c8 * 16;
      const uint8_t* vsrc = p.vc + c8 * 16;
      const uint32_t dKs = ring_s + st * OSTAGE;
#pragma unroll
      for (int i = 0; i < OB / 4; ++i) {
        const int r = 4 * i + q8;
        const int rid = __shfl_sync(FULL, ptv, r);
        if (kt + r < kce) {
          const uint32_t off = r * 128 + ((c8 ^ oswz(r)) << 4);
          const long long src = static_cast<long long>(rid) * row_bytes;
          cp_async16z(dKs + off, ksrc + src);
          cp_async16z(dKs + OB * 128 + off, vsrc + src);
        }
      }
    }
    cp_commit();
  };
  // Queries: scaleless RMSNorm, E4M3. The new key (RMSNorm) and value: FP8 rows in shared
  // memory and, by the CTA that holds key seq, into the cache.
  static_assert(NTH >= 256 + 64, "one query or new-row element group per thread");
  if (tid < 256 + 64) {
    const int idx = tid;
    if (idx < 256) {
      const int r = idx >> 4, l16 = idx & 15;
      float x[4];
      bf16x4_to_f32(xin, x);
      rms_rope(x, nullptr);
      *reinterpret_cast<uint32_t*>(smem + C::OFF_Q + r * 64 + 4 * l16) = e4m3x4(x[0], x[1], x[2], x[3]);
    } else {
      const int i2 = idx - 256, r = i2 >> 4, l16 = i2 & 15;
      const int kind = r >> 1, kh = r & 1;
      float x[4];
      bf16x4_to_f32(xin, x);
      float xn[4] = {x[0], x[1], x[2], x[3]};
      rms_rope(xn, nullptr);
      const float isc = __frcp_rn(kind ? vsc : ksc);
      const uint32_t packed = kind ? e4m3x4(x[0] * isc, x[1] * isc, x[2] * isc, x[3] * isc)
                                   : e4m3x4(xn[0] * isc, xn[1] * isc, xn[2] * isc, xn[3] * isc);
      *reinterpret_cast<uint32_t*>(smem + (kind ? C::OFF_NV : C::OFF_NK) + kh * 64 + 4 * l16) = packed;
      if (seq >= k0c && seq < k1c) {
        *reinterpret_cast<uint32_t*>((kind ? p.vc : p.kc) + crow * row_bytes + kh * 64 + 4 * l16) = packed;
      }
    }
  }
  __syncthreads();  // queries, new rows
  if (xs && tid == 0) xs[1] = static_cast<long long>(gtimer());

  // Q fragments in F16 (as occ_kernel's).
  uint32_t qf[2][4][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 qv = *reinterpret_cast<const uint4*>(smem + C::OFF_Q + (8 * h + g) * 64 + 16 * t);
    f8x4_f16(qv.x, qf[h][0][0], qf[h][0][1]);
    f8x4_f16(qv.y, qf[h][1][0], qf[h][1][1]);
    f8x4_f16(qv.z, qf[h][2][0], qf[h][2][1]);
    f8x4_f16(qv.w, qf[h][3][0], qf[h][3][1]);
  }
  // Only now the gathers: shared-memory accesses issued behind them wait for their copies to
  // leave the load/store queue, which takes most of the stream.
  if (xs) {  // debug: when the page-table entries are in (a dependent read)
    int z = 0;
#pragma unroll
    for (int j = 0; j < NBW; ++j) z += pte[j];
    if (lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(xs + 8), gtimer() + (z == 123456789 ? 1 : 0));
  }
#pragma unroll
  for (int j = 0; j < PD; ++j) issue(j, j, pte[j]);
  if (xs && lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(xs + 2), gtimer());
  float O[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int m = 0; m < 4; ++m) O[h][m][0] = O[h][m][1] = O[h][m][2] = O[h][m][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  int ptn = PD < NBW ? pte[PD] : load_pt(NBW);
#pragma unroll 1
  for (int i = 0; i < nbw; ++i) {
    cp_wait<PD - 1>();
    __syncwarp();  // block i has landed, for every lane's copies
    if (PD < NBW) {  // the next block into the stage the block before this one used
      issue(i + PD, (i + PD) % NBW, ptn);
      ptn = load_pt(i + PD + 1);
    }
    const int kt = k0c + (warp + i * NW) * OB;
    uint8_t* stK = ring + (i % NBW) * OSTAGE;
    uint8_t* stV = stK + OB * 128;
    if (xs && lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(xs + 3), gtimer());
    if (kt + OB > kce) {
      // Keys past the cached ones: the new key, zeros after it.
#pragma unroll 1
      for (int r = q8; r < OB; r += 4) {
        const int key = kt + r;
        if (key >= kce) {
          uint4 kq = make_uint4(0u, 0u, 0u, 0u), vq = kq;
          if (key == seq && key < k1c) {
            kq = *reinterpret_cast<const uint4*>(smem + C::OFF_NK + c8 * 16);
            vq = *reinterpret_cast<const uint4*>(smem + C::OFF_NV + c8 * 16);
          }
          const int off = r * 128 + ((c8 ^ oswz(r)) << 4);
          *reinterpret_cast<uint4*>(stK + off) = kq;
          *reinterpret_cast<uint4*>(stV + off) = vq;
        }
      }
      __syncwarp();
    }
    if (kt < kv) {
      // S = Q K^T: rows g (KV head 0's query head g) and 8 + g (KV head 1's), keys 8j + 2t, + 1.
      float S[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 kq = *reinterpret_cast<const uint4*>(stK + (8 * j + g) * 128 + (((4 * h + t) ^ oswz(g)) << 4));
          uint32_t kb[4][2];
          f8x4_f16(kq.x, kb[0][0], kb[0][1]);
          f8x4_f16(kq.y, kb[1][0], kb[1][1]);
          f8x4_f16(kq.z, kb[2][0], kb[2][1]);
          f8x4_f16(kq.w, kb[3][0], kb[3][1]);
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            if (h == 0)
              mma16(S[j], qf[0][st][0], 0u, qf[0][st][1], 0u, kb[st][0], kb[st][1]);
            else
              mma16(S[j], 0u, qf[1][st][0], 0u, qf[1][st][1], kb[st][0], kb[st][1]);
          }
        }
      }
      const bool mask = kt + OB > kv;
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (mask) {
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (kt + 8 * j + 2 * t + (e & 1) >= kv) S[j][e] = -INFINITY;
        }
        mx0 = fmaxf(mx0, fmaxf(S[j][0], S[j][1]));
        mx1 = fmaxf(mx1, fmaxf(S[j][2], S[j][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, 2));
      const float mn0 = fmaxf(m0, mx0 * coef), mn1 = fmaxf(m1, mx1 * coef);
      const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
      const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
      m0 = mn0;
      m1 = mn1;
      l0 *= al0;
      l1 *= al1;
      const float sh0 = 8.f - mu0, sh1 = 8.f - mu1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        S[j][0] = ex2(fmaf(S[j][0], coef, sh0));
        S[j][1] = ex2(fmaf(S[j][1], coef, sh0));
        S[j][2] = ex2(fmaf(S[j][2], coef, sh1));
        S[j][3] = ex2(fmaf(S[j][3], coef, sh1));
        l0 += S[j][0] + S[j][1];
        l1 += S[j][2] + S[j][3];
      }
      uint32_t pb[2][2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          pb[h][ks][0] = f16pair(S[2 * ks][2 * h], S[2 * ks][2 * h + 1]);
          pb[h][ks][1] = f16pair(S[2 * ks + 1][2 * h], S[2 * ks + 1][2 * h + 1]);
        }
      const float a0e = __shfl_sync(FULL, al0, 8 * t), a0o = __shfl_sync(FULL, al0, 8 * t + 4);
      const float a1e = __shfl_sync(FULL, al1, 8 * t), a1o = __shfl_sync(FULL, al1, 8 * t + 4);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        O[0][m][0] *= a0e;
        O[0][m][1] *= a0o;
        O[0][m][2] *= a0e;
        O[0][m][3] *= a0o;
        O[1][m][0] *= a1e;
        O[1][m][1] *= a1o;
        O[1][m][2] *= a1e;
        O[1][m][3] *= a1o;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int cb = 4 * h + (g >> 1), ho = (g & 1) * 8;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint2 v[4];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const int r = 16 * ks + 2 * t + (kk & 1) + 8 * (kk >> 1);
            v[kk] = *reinterpret_cast<const uint2*>(stV + r * 128 + ((cb ^ oswz(r)) << 4) + ho);
          }
          uint32_t a[4][4];
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const uint32_t x0 = half ? v[0].y : v[0].x, x1 = half ? v[1].y : v[1].x;
            const uint32_t x2 = half ? v[2].y : v[2].x, x3 = half ? v[3].y : v[3].x;
            f8x4_f16(prmt(x0, x1, 0x5140), a[2 * half][0], a[2 * half][1]);
            f8x4_f16(prmt(x0, x1, 0x7362), a[2 * half + 1][0], a[2 * half + 1][1]);
            f8x4_f16(prmt(x2, x3, 0x5140), a[2 * half][2], a[2 * half][3]);
            f8x4_f16(prmt(x2, x3, 0x7362), a[2 * half + 1][2], a[2 * half + 1][3]);
          }
#pragma unroll
          for (int m = 0; m < 4; ++m) mma16(O[h][m], a[m][0], a[m][1], a[m][2], a[m][3], pb[h][ks][0], pb[h][ks][1]);
        }
      }
    }
    if (PD == NBW) {
      __syncwarp();  // every lane is done with the stage
      issue(i + NBW, i % NBW, ptn);
      ptn = load_pt(i + NBW + 1);
    }
  }
  cp_wait<0>();
  if (xs && lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(xs + 5), gtimer());

  // The warp's state into its stage 0, then the CTA merges the warps' states per (row, 4 dims).
  l0 += __shfl_xor_sync(FULL, l0, 1);
  l1 += __shfl_xor_sync(FULL, l1, 1);
  l0 += __shfl_xor_sync(FULL, l0, 2);
  l1 += __shfl_xor_sync(FULL, l1, 2);
  {
    float* fb = reinterpret_cast<float*>(ring);
    __syncwarp();
    if (t == 0) {
      fb[g] = m0;
      fb[8 + g] = m1;
      fb[16 + g] = l0;
      fb[24 + g] = l1;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int par = 0; par < 2; ++par)
          *reinterpret_cast<float2*>(fb + 32 + (8 * h + 2 * t + par) * 64 + 8 * g + 2 * m) =
              make_float2(O[h][m][par], O[h][m][par + 2]);
  }
  __syncthreads();
  const bool valid = tid < 256;
  const int row = valid ? (tid >> 4) : 0, dg = tid & 15;
  float M = -INFINITY, l = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    float mw[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      mw[w] = reinterpret_cast<const float*>(smem + w * NBW * OSTAGE)[row];
      M = fmaxf(M, mw[w]);
    }
    const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* wb = reinterpret_cast<const float*>(smem + w * NBW * OSTAGE);
      const float f = ex2(mw[w] - Mu);  // 0 for a warp without keys
      const float4 v = *reinterpret_cast<const float4*>(wb + 32 + row * 64 + dg * 4);
      l += f * wb[16 + row];
      o.x += f * v.x;
      o.y += f * v.y;
      o.z += f * v.z;
      o.w += f * v.w;
    }
  }
  // Inside the window the state goes into the accumulator (reference 2^0); outside, as a piece.
  if (xs && tid == 0 && cta > 0) xs[11] = static_cast<long long>(gtimer() + (o.x == 1.2345f ? 1 : 0));
  const bool oow = valid && M != -INFINITY && (M > BKW || M < -BKW);
  const bool fallback = __syncthreads_or(oow) != 0;
  if (!fallback) {
    if (valid && M != -INFINITY) {
      const float w = ex2(M);
      float* a = acc + (cta % BK_REP) * 1040 + row * 64 + dg * 4;
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(a), "f"(o.x * w), "f"(o.y * w),
                   "f"(o.z * w), "f"(o.w * w)
                   : "memory");
      if (dg == 0) atomicAdd(acc + (cta % BK_REP) * 1040 + 1024 + row, l * w);
    }
  } else if (valid) {
    const size_t gi = static_cast<size_t>(cta) * 16 + row;
    __stcg(reinterpret_cast<float4*>(p.wso + gi * 64 + dg * 4), o);
    if (dg == 0) {
      __stcg(p.wsm + gi, M);
      __stcg(p.wsl + gi, l);
    }
  }
  if (xs && tid == 0 && cta > 0) xs[12] = static_cast<long long>(gtimer());
  // The CTA's adds (or piece stores), then its count (as cooperative groups' grid sync: the
  // barrier, then one thread's fence before its atomic).
  __syncthreads();
  if (xs && tid == 0) xs[6] = static_cast<long long>(gtimer());
  if (tid == 0 && worker) {
    if (fallback) {
      __threadfence();
      bk[BK_LIST + atomicAdd(bk + BK_NLIST, 1)] = cta;
    }
    __threadfence();
    if (xs && cta > 0) xs[13] = static_cast<long long>(gtimer());
    atomicAdd(bk + BK_CNT, fallback ? 65537 : 1);
    if (xs) xs[4] = static_cast<long long>(gtimer());
  }
  if (cta != 0) return;
  {  // the other set, for the next call: zeroed now, while the workers stream
    float4* o4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(bk) + ((epoch & 1) ^ 1) * BK_SET);
    for (int i = tid; i < BK_SET / 4; i += NTH) __stcg(o4 + i, make_float4(0.f, 0.f, 0.f, 0.f));
  }
  // CTA 0: the same code twice (one call site, so the second pass finds it in the instruction
  // cache): first on whatever the accumulators hold, writing nothing, then once every worker
  // has counted in. Folds any fallback pieces, finalizes, zeroes the state.
  cp_wait<0>();
#pragma unroll 1
  for (int pass = G > 1 ? 0 : 1; pass < 2; ++pass) {
    const bool dry = pass == 0;
    int* sh = reinterpret_cast<int*>(smem + C::OFF_MISC);
    if (!dry) {
      if (tid == 0) {
        int c;
        while (((c = ld_acquire(bk + BK_CNT)) & 65535) < nwk) __nanosleep(20);
        sh[0] = c >> 16;
      }
      __syncthreads();
      if (xs && tid == 0) xs[9] = static_cast<long long>(gtimer());
    }
    const int nfb = dry ? 1 : sh[0];
    if (valid) {
      float4 ar[BK_REP];
      float lr[BK_REP];
#pragma unroll
      for (int k = 0; k < BK_REP; ++k) {
        ar[k] = __ldcg(reinterpret_cast<const float4*>(acc + k * 1040 + row * 64 + dg * 4));
        lr[k] = __ldcg(acc + k * 1040 + 1024 + row);
      }
      if (xs && tid == 0 && !dry) xs[10] = static_cast<long long>(gtimer() + (lr[0] == 1.2345f ? 1 : 0));
      float4 a = ar[0];
      float la = lr[0];
#pragma unroll
      for (int k = 1; k < BK_REP; ++k) {
        a.x += ar[k].x;
        a.y += ar[k].y;
        a.z += ar[k].z;
        a.w += ar[k].w;
        la += lr[k];
      }
      if (xs && tid == 0 && !dry) xs[11] = static_cast<long long>(gtimer());
      if (nfb > 0) {
        float Ma = la > 0.f ? 0.f : -INFINITY;
#pragma unroll 1
        for (int k = 0; k < nfb; ++k) {
          const size_t gi = static_cast<size_t>(dry ? 0 : __ldcg(bk + BK_LIST + k)) * 16 + row;
          const float mk = __ldcg(p.wsm + gi);
          if (mk == -INFINITY) continue;
          const float lk = __ldcg(p.wsl + gi);
          const float4 vk = __ldcg(reinterpret_cast<const float4*>(p.wso + gi * 64 + dg * 4));
          const float Mn = fmaxf(Ma, mk);
          const float fa = ex2(Ma - Mn), fk = ex2(mk - Mn);
          la = la * fa + lk * fk;
          a.x = a.x * fa + vk.x * fk;
          a.y = a.y * fa + vk.y * fk;
          a.z = a.z * fa + vk.z * fk;
          a.w = a.w * fa + vk.w * fk;
          Ma = Mn;
        }
      }
      const uint2 gv = *reinterpret_cast<const uint2*>(smem + C::OFF_GATE + row * 128 + dg * 8);
      const float inv = __fdividef(vsc, la);
      const float a0 = a.x * inv, a1 = a.y * inv, a2 = a.z * inv, a3 = a.w * inv;
      const float rn = rsqrtf(sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3) * (1.f / 64.f) + 1e-5f);
      float gt[4];
      bf16x4_to_f32(gv, gt);
      const __nv_bfloat162 lo = __floats2bfloat162_rn(__fdividef(a0 * rn, 1.f + __expf(-gt[0])),
                                                      __fdividef(a1 * rn, 1.f + __expf(-gt[1])));
      const __nv_bfloat162 hi = __floats2bfloat162_rn(__fdividef(a2 * rn, 1.f + __expf(-gt[2])),
                                                      __fdividef(a3 * rn, 1.f + __expf(-gt[3])));
      uint2 ov;
      ov.x = *reinterpret_cast<const uint32_t*>(&lo);
      ov.y = *reinterpret_cast<const uint32_t*>(&hi);
      if (xs && tid == 0 && !dry) xs[12] = static_cast<long long>(gtimer() + (ov.x == 12345u ? 1 : 0));
      if (!dry) *reinterpret_cast<uint2*>(p.out + row * 64 + dg * 4) = ov;
    }
    if (tid == 0 && !dry) {
      bk[BK_NLIST] = 0;
      bk[BK_CNT] = 0;
      bk[BK_EPOCH] = epoch + 1;
      if (xs) xs[13] = static_cast<long long>(gtimer());
    }
  }
  if (xs && tid == 0) xs[7] = static_cast<long long>(gtimer());
}

template <int NW, int NBW, int PD>
static int launch_b1k(const Params& p, cudaStream_t stream) {
  static bool done = false;
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(b1k_kernel<NW, NBW, PD>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         BKCfg<NW, NBW>::SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    done = true;
  }
  b1k_kernel<NW, NBW, PD><<<p.G, 32 * NW, BKCfg<NW, NBW>::SMEM, stream>>>(p);
  return static_cast<int>(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------
// Sliding-window mode (window > 0), any batch, q_len 1 or 8. A window is only ~2K keys per
// request, so the time is the dependent chain seq_lens -> page table -> K/V rows plus the
// merge, and this mode keeps both short. A group is one (request, KV head; and at L = 8
// without PAIR, token half); the cs CTAs of the group's cluster split the window's keys evenly.
// Each CTA looks up its chunk's cache rows at once (coalesced, into shared memory), and every
// key slice (a warp, or with PAIR a pair of warps that splits the 8 tokens' 64 rows) issues the
// copies of its 32-key blocks into a ring at once, so the window streams in one go. Blocks are
// computed with F16 mma.sync in the FA2 layout: S = Q K^T with the CTA's rows in M (L = 1: the
// 8 query heads, rows 8-15 padding), then O += P V with P straight from S's registers and V's
// fragments built by byte permutes. The CTA merges its warps in shared memory, then pushes each
// row's partial state to the row's owner CTA with st.async, which completes the owner's
// mbarrier: no global workspace and no cluster barrier after the start. The code is kept compact
// (loops, not unrolled phases): under a cold L2 its instructions come from DRAM too.
constexpr int SB = 32;            // keys per block
constexpr int SSTAGE = SB * 128;  // a block's K rows (64 bytes: one KV head), then its V rows
constexpr int SNW = 8;            // warps per CTA
constexpr int SREC = 68;          // floats per pushed partial row: m, l, two pad, O[64]
constexpr int SPTMAX = 2304;      // cache rows of a chunk's keys the lookup table holds
constexpr int SWST = 8448;        // bytes of a warp's state: m[32], l[32], O[32][64]

template <int L, bool PAIR>
struct SCfg {
  static constexpr int MT = L == 1 ? 1 : 2;               // m16 tiles per warp
  static constexpr int NSL = PAIR ? 4 : 8;                // key slices
  static constexpr int NS = PAIR ? 11 : 6;                // ring stages per slice
  static constexpr int R = L == 1 ? 8 : (PAIR ? 64 : 32);  // the CTA's rows: 8 * token + head
  static constexpr int NREC = R + 15;                     // received rows: cs * ceil(R / cs) <= R + cs - 1
  static constexpr int OFF_Q = NSL * NS * SSTAGE;          // F16 queries, R rows of 128 bytes
  static constexpr int OFF_NK = OFF_Q + R * 128;           // the new keys' FP8 rows (64 bytes each)
  static constexpr int OFF_NV = OFF_NK + L * 64;           // and values
  static constexpr int OFF_PT = OFF_NV + L * 64;           // cache rows of the chunk's keys
  static constexpr int OFF_GATE = OFF_PT + SPTMAX * 4;     // the rows' gate logits, bf16
  static constexpr int OFF_RECV = OFF_GATE + R * 128;      // partial rows pushed to this CTA
  static constexpr int OFF_BAR = OFF_RECV + NREC * SREC * 4;
  static constexpr int SMEM = OFF_BAR + 16 + 128;          // + slack to align to 128
  static constexpr int NTASK = (R + 2 * L + 31) / 32;      // prologue rows per thread
  static_assert(!PAIR || L == 8, "token-pair warps are an L = 8 layout");
  static_assert(NS * SSTAGE >= (8 / NSL) * SWST, "a slice's warp states fit its ring");
  static_assert(NTASK * 32 * 128 <= NS * SSTAGE, "the prologue's raw rows fit the first ring");
  static_assert(SMEM <= 232448, "shared memory");
};

// Byte offset of 16-byte chunk c of key r's V row in a block. Keys 2m, 2m + 1 share line m and
// the chunks are permuted per line, so that the PV fragment reads (keys c' + 2t, t < 4, chunks
// {0, 1} or {2, 3} in a half warp) hit distinct banks.
__device__ __forceinline__ int svoff(int r, int c) {
  const int m = r >> 1;
  return SB * 64 + m * 128 + ((4 * ((r & 1) ^ (m & 1)) + (c ^ (2 * ((m >> 1) & 1)))) << 4);
}
// cp.async.wait_group with a run-time count (uniform), up to 9.
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    case 7: cp_wait<7>(); break;
    case 8: cp_wait<8>(); break;
    default: cp_wait<9>(); break;
  }
}
// Four E4M3 bytes to two F16 pairs. CVT 0 (cvt): lo = bytes 0, 1 and hi = bytes 2, 3, exact.
// CVT 1 (integer ops): lo = bytes 0, 2 and hi = bytes 1, 3, each value / 256 (still exact).
template <int CVT>
__device__ __forceinline__ void unpack8(uint32_t x, uint32_t& lo, uint32_t& hi) {
  if (CVT == 0) {
    f8x4_f16(x, lo, hi);
  } else {
    hi = (x & 0x80008000u) | ((x >> 1) & 0x3F803F80u);
    const uint32_t y = x << 8;
    lo = (y & 0x80008000u) | ((y >> 1) & 0x3F803F80u);
  }
}
__device__ __forceinline__ uint32_t bf16pair(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&x)[8]) {
  x[0] = __uint_as_float(v.x << 16);
  x[1] = __uint_as_float(v.x & 0xffff0000u);
  x[2] = __uint_as_float(v.y << 16);
  x[3] = __uint_as_float(v.y & 0xffff0000u);
  x[4] = __uint_as_float(v.z << 16);
  x[5] = __uint_as_float(v.z & 0xffff0000u);
  x[6] = __uint_as_float(v.w << 16);
  x[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ float sum8(float v) {
  v += __shfl_xor_sync(FULL, v, 1);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 4);
  return v;
}
// sin and cos of x as sincosf computes them for |x| < 105615 (its Cody-Waite reduction by
// pi / 2), with the hardware sin / cos on the reduced argument; sincosf beyond.
__device__ __forceinline__ void sincos_rr(float x, float& s, float& c) {
  if (fabsf(x) >= 105615.f) {
    sincosf(x, &s, &c);
    return;
  }
  const float k = rintf(x * 0.636619772367581343f);
  float r = fmaf(k, -1.57079625129699707031f, x);
  r = fmaf(k, -7.54978941586159635335e-08f, r);
  r = fmaf(k, -5.39030252995776476554e-15f, r);
  const float sr = __sinf(r), cr = __cosf(r);
  const int q = static_cast<int>(k) & 3;
  s = (q & 1) ? cr : sr;
  c = (q & 1) ? sr : cr;
  if (q & 2) s = -s;
  if ((q + 1) & 2) c = -c;
}
__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return static_cast<int>(r);
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t saddr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float4 v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(addr),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar)
               : "memory");
}
__device__ __forceinline__ void st_async1(uint32_t addr, float a, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n" ::"r"(addr), "f"(a), "r"(mbar)
               : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t addr, float a, float b, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n" ::"r"(addr), "f"(a),
               "f"(b), "r"(mbar)
               : "memory");
}
// Loads issued here and consumed later (asm volatile: not sunk to their use, so the latency
// overlaps the code in between); pred false gives 0.
__device__ __forceinline__ int ldg_pred(const int* ptr, bool pred) {
  int v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.nc.b32 %0, [%1];\n}\n" : "+r"(v) : "l"(ptr), "r"(static_cast<int>(pred)));
  return v;
}
__device__ __forceinline__ long long ldg64_pred(const long long* ptr, bool pred) {
  long long v = 0;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.nc.b64 %0, [%1];\n}\n" : "+l"(v) : "l"(ptr), "r"(static_cast<int>(pred)));
  return v;
}
__device__ __forceinline__ uint4 ldg128_pred(const void* ptr, bool pred) {
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(ptr), "r"(static_cast<int>(pred)));
  return v;
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(dst), "l"(src),
               "r"(static_cast<int>(pred))
               : "memory");
}
// sincosf of the angles beyond sincos_rr's reduction (never on the scored shapes), out of line.
__device__ __noinline__ void sincos4_slow(float4 x, float4* s, float4* c) {
  if (fabsf(x.x) >= 105615.f) sincosf(x.x, &s->x, &c->x);
  if (fabsf(x.y) >= 105615.f) sincosf(x.y, &s->y, &c->y);
  if (fabsf(x.z) >= 105615.f) sincosf(x.z, &s->z, &c->z);
  if (fabsf(x.w) >= 105615.f) sincosf(x.w, &s->w, &c->w);
}
// sincos_rr of four angles with one branch to sincosf (any |x| >= 105615), so that the four
// reductions interleave.
__device__ __forceinline__ void sincos_rr4(const float (&x)[4], float (&s)[4], float (&c)[4]) {
  bool big = false;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    big |= fabsf(x[k]) >= 105615.f;
    const float kq = rintf(x[k] * 0.636619772367581343f);
    float r = fmaf(kq, -1.57079625129699707031f, x[k]);
    r = fmaf(kq, -7.54978941586159635335e-08f, r);
    r = fmaf(kq, -5.39030252995776476554e-15f, r);
    const float sr = __sinf(r), cr = __cosf(r);
    const int q = static_cast<int>(kq) & 3;
    s[k] = (q & 1) ? cr : sr;
    c[k] = (q & 1) ? sr : cr;
    if (q & 2) s[k] = -s[k];
    if ((q + 1) & 2) c[k] = -c[k];
  }
  if (big) {
    float4 sv = make_float4(s[0], s[1], s[2], s[3]), cv = make_float4(c[0], c[1], c[2], c[3]);
    sincos4_slow(make_float4(x[0], x[1], x[2], x[3]), &sv, &cv);
    s[0] = sv.x, s[1] = sv.y, s[2] = sv.z, s[3] = sv.w;
    c[0] = cv.x, c[1] = cv.y, c[2] = cv.z, c[3] = cv.w;
  }
}
// Debug: this CTA's timeline, globaltimer readings in its own 16 slots.
__device__ __forceinline__ void sstamp(const Params& p, int slot) {
#ifdef MUSE_PCLK
  if (kProf && p.prof != nullptr)  // SM cycles (exact within a CTA; tune_slide_sl1.py --cycles)
    p.prof[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 16 + slot] = clock64();
#else
  if (kProf && p.prof != nullptr)
    p.prof[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 16 + slot] = static_cast<long long>(gtimer());
#endif
}

template <int L, int CVT, bool PAIR>
__global__ void __launch_bounds__(32 * SNW, 1) slide_kernel(const Params p) {
  using C = SCfg<L, PAIR>;
  constexpr int MT = C::MT, R = C::R, NS = C::NS, NSL = C::NSL;
  constexpr int NHF = L == 1 ? 1 : 2;           // real row halves of an m16 tile (L = 1: rows 8-15 are padding)
  constexpr int RH = (L == 8 && !PAIR) ? 2 : 1;  // CTAs (token halves) per (request, KV head)
  constexpr int NIT = PAIR ? 4 : 8;              // 16-byte copies per lane and block
  constexpr uint32_t SELA = CVT ? 0x5410u : 0x5140u, SELB = CVT ? 0x7632u : 0x7362u;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128u - (smem_u32(smem_raw) & 127u)) & 127u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int cs = p.sw_cs;
  const int rank = cs > 1 ? cluster_rank() : 0;
  const int grp = blockIdx.y;  // (b * Hkv + kh) * RH + rh
  const int rh = grp % RH, kh = (grp / RH) % p.Hkv, b = grp / (RH * p.Hkv);
  const int jc = 4 * rh;  // the CTA's first token
  const int QM = (R + cs - 1) / cs;  // rows a CTA finishes, at most
  const int nown = rank < R ? (R - 1 - rank) / cs + 1 : 0;  // rows this CTA finishes
  const uint32_t bar = smem_u32(smem + C::OFF_BAR);
  const int seq = ldg_pred(p.seq_lens + b, true);  // the root of the dependent chain: first
  const bool prof = kProf && p.prof != nullptr && tid == 0;
  if (prof) {
    sstamp(p, 0);
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.prof[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 16 + 15] = 1000000000000LL + smid;
  }
  if (cs > 1) {
    // The owner's mbarrier expects every CTA's pushes of its rows; then the cluster may push.
    if (tid == 0) {
      mb_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if (nown > 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cs * nown * 264)
                     : "memory");
    }
    cl_arrive_relaxed();
  }
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const int row_bytes = p.Hkv * 64;
  const int win = p.window, pg = p.page, psh = p.page_shift;
  const __nv_bfloat16* tok = p.qkv + static_cast<size_t>(b) * L * tokstride;
  const bool last = rank == cs - 1;  // the chunk with the request's new keys
  const int ntask = R + (last ? 2 * L : 0);  // prologue rows: queries, then new keys, new values

  // With seq_lens: the prologue's raw rows into the first ring stages (task k of thread
  // (qr, dg) is row qr + 32k, dims 8 dg .. 8 dg + 7), and the RoPE frequencies of its pairs.
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const int qr = tid >> 3, dg = tid & 7;
  long long crow[C::NTASK];  // the cache rows of this thread's new key / value tasks, by pass
#pragma unroll
  for (int k = 0; k < C::NTASK; ++k) {
    const int task = qr + 32 * k;
    crow[k] = ldg64_pred(p.cache_loc + static_cast<size_t>(b) * L + (task - R) % L, task >= R && task < ntask && rh == 0);
  }
  uint4 raw[C::NTASK];  // the prologue's rows (task k: row qr + 32k, dims 8 dg ..), straight into registers
#pragma unroll
  for (int k = 0; k < C::NTASK; ++k) {
    const int task = qr + 32 * k;
    const __nv_bfloat16* src;
    if (task < R) {
      src = tok + static_cast<size_t>(jc + (task >> 3)) * tokstride + (kh * 8 + (task & 7)) * 64;
    } else {
      const int kind = (task - R) / L, j = (task - R) % L;
      src = tok + static_cast<size_t>(j) * tokstride + (p.Hq + kind * p.Hkv + kh) * 64;
    }
    raw[k] = ldg128_pred(src + 8 * dg, task < ntask);
  }
#pragma unroll
  for (int r = qr; r < R; r += 32)
    cp_async16(smem + C::OFF_GATE + r * 128 + dg * 16, tok + static_cast<size_t>(jc + (r >> 3)) * tokstride +
                                                          (p.Hq + 2 * p.Hkv + kh * 8 + (r & 7)) * 64 + 8 * dg);
  cp_commit();
  float4 frq;
  {
    const uint4 f = ldg128_pred(reinterpret_cast<const float4*>(p.inv_freq) + dg, p.rope != 0);
    frq = make_float4(__uint_as_float(f.x), __uint_as_float(f.y), __uint_as_float(f.z), __uint_as_float(f.w));
  }

  // The chunk: keys [k0, k1) of the group's window [lo, seq + L); keys from seq on are new.
  const int lo = win > 0 ? max(0, seq - win + 1) : 0;
  const int n = seq + L - lo;
  const int k0 = lo + static_cast<int>(static_cast<unsigned>(rank * n) / static_cast<unsigned>(cs));
  const int k1 = lo + static_cast<int>(static_cast<unsigned>((rank + 1) * n) / static_cast<unsigned>(cs));
  const int kend = min(k1, seq);
  const int nb = (k1 - k0 + SB - 1) / SB;
  if (prof) sstamp(p, 1);
  // Key slice sl takes blocks sl, sl + NSL, ...; with PAIR its warps wr = 0, 1 hold rows 32 wr ..
  // 32 wr + 31 (tokens 4 wr .. 4 wr + 3) and each copies half of every block.
  const int sl = PAIR ? warp >> 1 : warp, wr = PAIR ? warp & 1 : 0;
  // The page-table entries of the slice's blocks: lane l, key l of block sl + NSL s (both warps of
  // a pair), in flight during the prep below; the first stages' copies take them by shuffles.
  constexpr int NPT = (SPTMAX + SB * NSL - 1) / (SB * NSL);
  int ptv[NPT];
  const int* ptb = p.pt + static_cast<size_t>(b) * p.max_pages;
  if (psh >= 0) {
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const int key = k0 + SB * (sl + NSL * i) + lane;
      ptv[i] = ldg_pred(ptb + (key >> psh), key < kend);
    }
  } else {
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const int key = k0 + SB * (sl + NSL * i) + lane;
      ptv[i] = ldg_pred(ptb + (key < kend ? key / pg : 0), key < kend);
    }
  }
  if (prof) sstamp(p, 2);

  // While the page table comes: the queries (RMSNorm, RoPE at their positions, F16 in the order
  // of the K fragments' pairs) and the new keys and values (FP8, also into the cache). The RoPE
  // angles of the thread's first task (all of them at L = 1) before its row lands.
  const float fr[4] = {frq.x, frq.y, frq.z, frq.w};
  float sn0[4], cn0[4];
  {
    const int j0 = qr < R ? jc + (qr >> 3) : (qr - R) % L;
    float ang[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) ang[k] = __fmul_rn(static_cast<float>(seq + j0), fr[k]);
    sincos_rr4(ang, sn0, cn0);
  }
  int kpass = 0;
#pragma unroll 1
  for (int task0 = (tid & ~31) >> 3; task0 < ntask; task0 += 32, ++kpass) {  // uniform per warp
    const int task = task0 + (qr & 3);
    const bool valid = task < ntask;
    float x[8];
    uint4 rv = raw[0];
#pragma unroll
    for (int k = 1; k < C::NTASK; ++k)
      if (kpass == k) rv = raw[k];
    bf16x8_to_f32(rv, x);
    const int kind = task < R ? 0 : 1 + (task - R) / L;  // query, new key, new value
    const int j = task < R ? jc + (task >> 3) : (task - R) % L;
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    const float rs = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (kind < 2) {  // queries and new keys: RMSNorm and RoPE
      float sn[4] = {sn0[0], sn0[1], sn0[2], sn0[3]}, cn[4] = {cn0[0], cn0[1], cn0[2], cn0[3]};
      if (L != 1 && kpass != 0) {
        float ang[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) ang[k] = __fmul_rn(static_cast<float>(seq + j), fr[k]);
        sincos_rr4(ang, sn, cn);
      }
      if (!p.rope) {
#pragma unroll
        for (int k = 0; k < 4; ++k) sn[k] = 0.f, cn[k] = 1.f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k] * rs, o = x[2 * k + 1] * rs;
        x[2 * k] = e * cn[k] - o * sn[k];
        x[2 * k + 1] = e * sn[k] + o * cn[k];
      }
    }
    if (valid) {
      if (kind == 0) {
        uint4 h;
        if (CVT == 0) {
          h = make_uint4(f16pair(x[0], x[1]), f16pair(x[2], x[3]), f16pair(x[4], x[5]), f16pair(x[6], x[7]));
        } else {
          h = make_uint4(f16pair(x[0], x[2]), f16pair(x[1], x[3]), f16pair(x[4], x[6]), f16pair(x[5], x[7]));
        }
        *reinterpret_cast<uint4*>(smem + C::OFF_Q + task * 128 + dg * 16) = h;
      } else {
        const float sc = kind == 1 ? ksc : vsc;
        const uint2 v = make_uint2(e4m3x4(x[0] / sc, x[1] / sc, x[2] / sc, x[3] / sc),
                                   e4m3x4(x[4] / sc, x[5] / sc, x[6] / sc, x[7] / sc));
        *reinterpret_cast<uint2*>(smem + (kind == 1 ? C::OFF_NK : C::OFF_NV) + j * 64 + 8 * dg) = v;
        if (rh == 0) {
          long long cr = crow[0];
#pragma unroll
          for (int k = 1; k < C::NTASK; ++k)
            if (kpass == k) cr = crow[k];
          *reinterpret_cast<uint2*>((kind == 1 ? p.kc : p.vc) + cr * row_bytes + kh * 64 + 8 * dg) = v;
        }
      }
    }
  }
  if (prof) sstamp(p, 3);
  // The entries to cache rows (lane-local), and into the table for the later stages' copies.
  int* pts = reinterpret_cast<int*>(smem + C::OFF_PT);
#pragma unroll
  for (int i = 0; i < NPT; ++i) {
    const int key = k0 + SB * (sl + NSL * i) + lane;
    const int e = psh >= 0 ? (key >> psh) : (key / pg);
    if (key < kend) pts[key - k0] = ptv[i] * pg + (key - e * pg);
  }
  __syncwarp();  // the warp reads only the entries its own lanes wrote (with PAIR both warps write them)
  uint8_t* ring = smem + sl * NS * SSTAGE;
  const uint32_t ring_s = smem_u32(ring);
  const int cq = lane >> 3, cc = lane & 7;  // copies: key rbase + 4 it + cq, chunk cc (K 0-3, V 4-7)
  const int rbase = PAIR ? 16 * wr : 0;
  const uint8_t* csrc = (cc < 4 ? p.kc : p.vc) + kh * 64 + (cc & 3) * 16;
  const int cdst = cc < 4 ? cc * 16 : 0;
  auto slice_sync = [&]() {
    if (PAIR)
      bar_sync(1 + sl, 64);
    else
      __syncwarp();
  };
  // Copies this warp's share of the slice's block s into stage st. Always commits a group.
  int coff[NIT];  // the lane's destination offsets in a stage
#pragma unroll
  for (int it = 0; it < NIT; ++it) {
    const int r = rbase + 4 * it + cq;
    coff[it] = cc < 4 ? r * 64 + cdst : svoff(r, cc - 4);
  }
  // New keys from shared memory and zeros past the chunk, for block blk's keys >= kend (stage st).
  auto fill = [&](int blk, int st) {
    const int kt = k0 + SB * blk;
#pragma unroll 1
    for (int it = 0; it < NIT; ++it) {
      const int r = rbase + 4 * it + cq;
      const int key = kt + r;
      if (key >= kend) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (key < k1)
          v = *reinterpret_cast<const uint4*>(smem + (cc < 4 ? C::OFF_NK : C::OFF_NV) + (key - seq) * 64 + (cc & 3) * 16);
        *reinterpret_cast<uint4*>(ring + st * SSTAGE + (cc < 4 ? r * 64 + cdst : svoff(r, cc - 4))) = v;
      }
    }
  };
  // Copies this warp's share of the slice's block s into stage st (cached keys: the table rows
  // first, then the copies back to back), with dofill also its new keys / zeros. Always commits.
  auto issue = [&](int s, int st, bool dofill) {
    const int blk = sl + NSL * s;
    if (blk < nb) {
      const int kt = k0 + SB * blk;
      const uint32_t dst = ring_s + st * SSTAGE;
      int rw[NIT];
#pragma unroll
      for (int it = 0; it < NIT; ++it) rw[it] = pts[min(kt + rbase + 4 * it + cq - k0, SPTMAX - 1)];
#pragma unroll
      for (int it = 0; it < NIT; ++it)
        cp_async16_pred(dst + coff[it], csrc + static_cast<long long>(rw[it]) * row_bytes, kt + rbase + 4 * it + cq < kend);
      if (dofill && kt + SB > kend) fill(blk, st);
    }
    cp_commit();
  };
  // The first NS - 1 stages: the cached keys' copies now (no barrier: the warp's own table
  // entries), the new keys and zeros after the barrier below.
#pragma unroll 1
  for (int i = 0; i < NS - 1; ++i) issue(i, i, false);
  if (prof) sstamp(p, 5);
  __syncthreads();  // queries, new rows, the table
  if (prof) sstamp(p, 4);
#pragma unroll 1
  for (int i = 0; i < NS - 1; ++i) {
    const int blk = sl + NSL * i;
    if (blk < nb && k0 + SB * blk + SB > kend) fill(blk, i);
  }

  // Q fragments, F16: qa[mt][ks][hf] holds row rq + 16 mt + 8 hf + g's pair that k-step ks
  // matches with the low pair of the keys' word ks (bytes 16t + 4ks ..), qa[mt][ks][2 + hf] the high one.
  const int rq = 32 * wr;  // the warp's first row
  uint32_t qa[MT][4][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (hf < NHF) {
        const uint8_t* qrow = smem + C::OFF_Q + (rq + 16 * mt + 8 * hf + g) * 128 + 32 * t;
        const uint4 v0 = *reinterpret_cast<const uint4*>(qrow), v1 = *reinterpret_cast<const uint4*>(qrow + 16);
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          qa[mt][ks][hf] = w[2 * ks];
          qa[mt][ks][2 + hf] = w[2 * ks + 1];
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) qa[mt][ks][hf] = qa[mt][ks][2 + hf] = 0u;
      }
    }

  const float coef = p.coef * ksc * (CVT ? 256.f : 1.f);  // CVT 1 keys come / 256
  float O[MT][8][4];
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) O[mt][nt][0] = O[mt][nt][1] = O[mt][nt][2] = O[mt][nt][3] = 0.f;
    m[mt][0] = m[mt][1] = -INFINITY;
    l[mt][0] = l[mt][1] = 0.f;
  }
  const int nbs = nb > sl ? (nb - sl + NSL - 1) / NSL : 0;
  // The rows' key ranges: L = 1 [k0, k1) (the chunk is inside the window); at L = 8 token j's
  // [seq + j - win + 1, min(k1, seq + j + 1)). A block needs masking when it reaches either end.
  const int jw = jc + (rq >> 3);  // the warp's first token
  const int mlo = L == 1 ? INT_MIN : seq + jw + 3 - win + 1;
  const int mhi = L == 1 ? k1 : min(k1, seq + jw + 1);
#pragma unroll 1
  for (int s = 0; s < nbs; ++s) {
    cp_wait<NS - 2>();  // this warp's copies of block s have landed
    slice_sync();       // and the other warp's; both are done with block s - 1's stage
    issue(s + NS - 1, (s + NS - 1) % NS, true);
    if (prof && s == 0) sstamp(p, 6);
    const int kt = k0 + SB * (sl + NSL * s);
    const uint8_t* st = ring + (s % NS) * SSTAGE;

    // S = Q K^T: n-tile nt holds keys kt + 8 nt + 2t, + 1 (rows g, g + 8 of each m-tile).
    float S[MT][4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint4 kv = *reinterpret_cast<const uint4*>(st + (8 * nt + g) * 64 + 16 * t);
      uint32_t kb[4][2];
      unpack8<CVT>(kv.x, kb[0][0], kb[0][1]);
      unpack8<CVT>(kv.y, kb[1][0], kb[1][1]);
      unpack8<CVT>(kv.z, kb[2][0], kb[2][1]);
      unpack8<CVT>(kv.w, kb[3][0], kb[3][1]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        S[mt][nt][0] = S[mt][nt][1] = S[mt][nt][2] = S[mt][nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          mma16(S[mt][nt], qa[mt][ks][0], qa[mt][ks][1], qa[mt][ks][2], qa[mt][ks][3], kb[ks][0], kb[ks][1]);
      }
    }
    if (kt < mlo || kt + SB > mhi) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = kt + 8 * nt + 2 * t + (e & 1);
            bool ok;
            if (L == 1) {
              ok = key < k1;
            } else {
              const int j = jw + 2 * mt + (e >> 1);
              ok = key < min(k1, seq + j + 1) && key >= seq + j - win + 1;
            }
            if (!ok) S[mt][nt][e] = -INFINITY;
          }
    }
    // Online softmax in log2 units scaled by coef (> 0); P times 2^8 as in the FP8 path.
    float al[MT][2];
    bool resc = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int hf = 0; hf < NHF; ++hf) {
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(S[mt][nt][2 * hf], S[mt][nt][2 * hf + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
        const float mn = fmaxf(m[mt][hf], mx * coef);
        const float mu = mn == -INFINITY ? 0.f : mn;
        al[mt][hf] = ex2(m[mt][hf] - mu);
        resc |= al[mt][hf] != 1.f;
        m[mt][hf] = mn;
        l[mt][hf] *= al[mt][hf];
        const float sh = 8.f - mu;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          S[mt][nt][2 * hf] = ex2(fmaf(S[mt][nt][2 * hf], coef, sh));
          S[mt][nt][2 * hf + 1] = ex2(fmaf(S[mt][nt][2 * hf + 1], coef, sh));
          l[mt][hf] += S[mt][nt][2 * hf] + S[mt][nt][2 * hf + 1];
        }
      }
    if (__any_sync(FULL, resc)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hf = 0; hf < NHF; ++hf)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            O[mt][nt][2 * hf] *= al[mt][hf];
            O[mt][nt][2 * hf + 1] *= al[mt][hf];
          }
    }
    // O += P V per 16 keys: P's A fragment comes from S's n-tiles 2kc, 2kc + 1; column g of
    // n-tile nt is dim 8g + nt, so a lane reads dims 8g .. 8g + 7 of keys 16kc + 2t, + 1, + 8, + 9.
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = f16pair(S[mt][2 * kc][0], S[mt][2 * kc][1]);
        pa[mt][1] = NHF > 1 ? f16pair(S[mt][2 * kc][2], S[mt][2 * kc][3]) : 0u;
        pa[mt][2] = f16pair(S[mt][2 * kc + 1][0], S[mt][2 * kc + 1][1]);
        pa[mt][3] = NHF > 1 ? f16pair(S[mt][2 * kc + 1][2], S[mt][2 * kc + 1][3]) : 0u;
      }
      const int r0 = 16 * kc + 2 * t, vo = 8 * (g & 1);
      const uint2 x0 = *reinterpret_cast<const uint2*>(st + svoff(r0, g >> 1) + vo);
      const uint2 x1 = *reinterpret_cast<const uint2*>(st + svoff(r0 + 1, g >> 1) + vo);
      const uint2 x2 = *reinterpret_cast<const uint2*>(st + svoff(r0 + 8, g >> 1) + vo);
      const uint2 x3 = *reinterpret_cast<const uint2*>(st + svoff(r0 + 9, g >> 1) + vo);
      uint32_t vb0[8], vb1[8];
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const uint32_t a0 = w ? x0.y : x0.x, a1 = w ? x1.y : x1.x;
        const uint32_t a2 = w ? x2.y : x2.x, a3 = w ? x3.y : x3.x;
        unpack8<CVT>(prmt(a0, a1, SELA), vb0[4 * w], vb0[4 * w + 1]);
        unpack8<CVT>(prmt(a0, a1, SELB), vb0[4 * w + 2], vb0[4 * w + 3]);
        unpack8<CVT>(prmt(a2, a3, SELA), vb1[4 * w], vb1[4 * w + 1]);
        unpack8<CVT>(prmt(a2, a3, SELB), vb1[4 * w + 2], vb1[4 * w + 3]);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) mma16(O[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], vb0[nt], vb1[nt]);
    }
  }
  if (prof) sstamp(p, 7);

  // The warp's state into its slice's ring (every copy of the slice has landed and been read):
  // m and l of its 32 rows (16 mt + 8 hf + g), then O, row-major; lane t holds dims 16t .. 16t + 15.
  cp_wait<0>();
  slice_sync();
  float* ws = reinterpret_cast<float*>(ring + wr * SWST);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int hf = 0; hf < NHF; ++hf) {
      float lv = l[mt][hf];
      lv += __shfl_xor_sync(FULL, lv, 1);
      lv += __shfl_xor_sync(FULL, lv, 2);
      const int row = 16 * mt + 8 * hf + g;
      if (t == 0) {
        ws[row] = m[mt][hf];
        ws[32 + row] = lv;
      }
      float* o = ws + 64 + row * 64 + 16 * t;
      const int c0 = 2 * hf, c1 = 2 * hf + 1;
      *reinterpret_cast<float4*>(o) = make_float4(O[mt][0][c0], O[mt][1][c0], O[mt][2][c0], O[mt][3][c0]);
      *reinterpret_cast<float4*>(o + 4) = make_float4(O[mt][4][c0], O[mt][5][c0], O[mt][6][c0], O[mt][7][c0]);
      *reinterpret_cast<float4*>(o + 8) = make_float4(O[mt][0][c1], O[mt][1][c1], O[mt][2][c1], O[mt][3][c1]);
      *reinterpret_cast<float4*>(o + 12) = make_float4(O[mt][4][c1], O[mt][5][c1], O[mt][6][c1], O[mt][7][c1]);
    }
  __syncthreads();
  if (prof) sstamp(p, 8);

  // Row r's state, dims 8 dg .. 8 dg + 7, merged over the warps that hold it (PAIR: one warp
  // per slice, warp state wr = r / 32, its row r % 32). cs == 1: the row is finished right
  // away; otherwise it goes to CTA r % cs, record (this rank) * QM + r / cs.
  float* recv = reinterpret_cast<float*>(smem + C::OFF_RECV);
  auto finish = [&](int r, float M, float lsum, const float (&o)[8]) {
    const float inv = lsum > 0.f ? vsc * (CVT ? 256.f : 1.f) / lsum : 0.f;
    float a[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      a[k] = o[k] * inv;
      ss += a[k] * a[k];
    }
    const float rn = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (r < R) {
      const int j = jc + (r >> 3), h = kh * 8 + (r & 7);
      float gt[8];
      bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + C::OFF_GATE + r * 128 + dg * 16), gt);
      uint32_t y[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        y[k] = bf16pair(a[2 * k] * rn / (1.f + __expf(-gt[2 * k])), a[2 * k + 1] * rn / (1.f + __expf(-gt[2 * k + 1])));
      *reinterpret_cast<uint4*>(p.out + (static_cast<size_t>(b) * L + j) * (p.Hq * 64) + h * 64 + 8 * dg) =
          make_uint4(y[0], y[1], y[2], y[3]);
    }
  };
  if (cs > 1) asm volatile("barrier.cluster.wait;\n" ::: "memory");  // every CTA's mbarrier is set up
  if (prof) sstamp(p, 9);
  if (cs > 1) {
    // Row r's partial (16 lanes, dims 4c .. 4c + 3: conflict-free) merged over the warps that hold
    // it, branch-free, then pushed to CTA r % cs, record (this rank) * QM + r / cs.
    constexpr int NWR = PAIR ? NSL : SNW;  // warps holding a row
    const int c = tid & 15;
#pragma unroll 1
    for (int r = tid >> 4; r < R; r += 32 * SNW / 16) {
      const int rr = r & 31;
      float mw[NWR], M = -INFINITY;
#pragma unroll
      for (int w = 0; w < NWR; ++w) {
        mw[w] = reinterpret_cast<const float*>(smem + w * NS * SSTAGE + (PAIR ? (r >> 5) * SWST : 0))[rr];
        M = fmaxf(M, mw[w]);
      }
      const float Ms = M == -INFINITY ? 0.f : M;
      float lsum = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NWR; ++w) {
        const float* wb = reinterpret_cast<const float*>(smem + w * NS * SSTAGE + (PAIR ? (r >> 5) * SWST : 0));
        const float f = ex2(mw[w] - Ms);
        lsum += f * wb[32 + rr];
        const float4 u = *reinterpret_cast<const float4*>(wb + 64 + rr * 64 + 4 * c);
        o.x += f * u.x;
        o.y += f * u.y;
        o.z += f * u.z;
        o.w += f * u.w;
      }
      const int own = r % cs;
      const uint32_t rec = mapa_u32(smem_u32(recv + (rank * QM + r / cs) * SREC), own);
      const uint32_t rbar = mapa_u32(bar, own);
      if (c == 0) st_async2(rec, M, lsum, rbar);
      st_async4(rec + 16 + 16 * c, o, rbar);
    }
  }
#pragma unroll 1
  for (int r0 = 0; r0 < (cs == 1 ? R : 0); r0 += 32) {  // uniform
    const int r = r0 + qr;
    float M = -INFINITY, lsum = 0.f, o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    if (r < R) {
      // Branch-free: an empty warp state (m = -inf, l = 0, O = 0) gets weight 0.
      constexpr int NWR = PAIR ? NSL : SNW;  // warps holding a row
      const int rr = r & 31;
      float mw[NWR];
#pragma unroll
      for (int w = 0; w < NWR; ++w) {
        const float* wb = reinterpret_cast<const float*>(smem + w * NS * SSTAGE + (PAIR ? (r >> 5) * SWST : 0));
        mw[w] = wb[rr];
        M = fmaxf(M, mw[w]);
      }
      const float Ms = M == -INFINITY ? 0.f : M;
#pragma unroll
      for (int w = 0; w < NWR; ++w) {
        const float* wb = reinterpret_cast<const float*>(smem + w * NS * SSTAGE + (PAIR ? (r >> 5) * SWST : 0));
        const float f = ex2(mw[w] - Ms);
        lsum += f * wb[32 + rr];
        const float4 u = *reinterpret_cast<const float4*>(wb + 64 + rr * 64 + 8 * dg);
        const float4 v = *reinterpret_cast<const float4*>(wb + 68 + rr * 64 + 8 * dg);
        o[0] += f * u.x;
        o[1] += f * u.y;
        o[2] += f * u.z;
        o[3] += f * u.w;
        o[4] += f * v.x;
        o[5] += f * v.y;
        o[6] += f * v.z;
        o[7] += f * v.w;
      }
    }
    if (cs == 1) {
      finish(r, M, lsum, o);
    } else if (r < R) {
      const int own = r % cs;
      const uint32_t rec = mapa_u32(smem_u32(recv + (rank * QM + r / cs) * SREC), own);
      const uint32_t rbar = mapa_u32(bar, own);
      if (dg == 0) st_async2(rec, M, lsum, rbar);
      st_async4(rec + 16 + 32 * dg, make_float4(o[0], o[1], o[2], o[3]), rbar);
      st_async4(rec + 32 + 32 * dg, make_float4(o[4], o[5], o[6], o[7]), rbar);
    }
  }
  if (prof) sstamp(p, 10);
  if (cs > 1 && nown > 0) {
    // The owner: every CTA's state of its rows rank, rank + cs, ... (record src * QM + q). Warp
    // per row; half hs of the warp takes sources hs, hs + 2, ... (all loads at once, no branches),
    // lane c of the half dims 4c .. 4c + 3; the halves combine by one exchange.
    mb_wait(bar, 0);
    if (prof) sstamp(p, 11);
    const int hs = lane >> 4, c = lane & 15;
#pragma unroll 1
    for (int q = warp; q < nown; q += SNW) {  // uniform per warp
      float mv[8], lv[8];
      float4 ov[8];
      float M = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int src = hs + 2 * i;
        const float* rec = recv + (min(src, cs - 1) * QM + q) * SREC;
        mv[i] = src < cs ? rec[0] : -INFINITY;
        lv[i] = rec[1];
        ov[i] = *reinterpret_cast<const float4*>(rec + 4 + 4 * c);
        M = fmaxf(M, mv[i]);
      }
      M = fmaxf(M, __shfl_xor_sync(FULL, M, 16));
      const float Ms = M == -INFINITY ? 0.f : M;
      float lsum = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float f = ex2(mv[i] - Ms);
        lsum += f * lv[i];
        o.x += f * ov[i].x;
        o.y += f * ov[i].y;
        o.z += f * ov[i].z;
        o.w += f * ov[i].w;
      }
      if (prof && q == 0) sstamp(p, 12);
      lsum += __shfl_xor_sync(FULL, lsum, 16);
      o.x += __shfl_xor_sync(FULL, o.x, 16);
      o.y += __shfl_xor_sync(FULL, o.y, 16);
      o.z += __shfl_xor_sync(FULL, o.z, 16);
      o.w += __shfl_xor_sync(FULL, o.w, 16);
      const int r = q * cs + rank;
      const float inv = lsum > 0.f ? vsc * (CVT ? 256.f : 1.f) / lsum : 0.f;
      const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
      float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      ss += __shfl_xor_sync(FULL, ss, 4);
      ss += __shfl_xor_sync(FULL, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      if (hs == 0) {
        const int j = jc + (r >> 3), h = kh * 8 + (r & 7);
        float gt[4];
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(smem + C::OFF_GATE + r * 128 + 8 * c), gt);
        const uint32_t y0 = bf16pair(__fdividef(a0 * rn, 1.f + __expf(-gt[0])), __fdividef(a1 * rn, 1.f + __expf(-gt[1])));
        const uint32_t y1 = bf16pair(__fdividef(a2 * rn, 1.f + __expf(-gt[2])), __fdividef(a3 * rn, 1.f + __expf(-gt[3])));
        *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(b) * L + j) * (p.Hq * 64) + h * 64 + 4 * c) =
            make_uint2(y0, y1);
      }
      if (prof && q == 0) sstamp(p, 14);
    }
  }
  if (prof) sstamp(p, 13);
}

template <int L, int CVT, bool PAIR>
static cudaError_t slide_configure() {
  static bool done = false;
  if (done) return cudaSuccess;
  auto kern = slide_kernel<L, CVT, PAIR>;
  cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SCfg<L, PAIR>::SMEM);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (e != cudaSuccess) return e;
  done = true;
  return cudaSuccess;
}

template <int L, int CVT, bool PAIR>
static int launch_slide(const Params& p, int groups, cudaStream_t stream) {
  cudaError_t e = slide_configure<L, CVT, PAIR>();
  if (e != cudaSuccess) return static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.sw_cs, groups, 1);
  cfg.blockDim = dim3(32 * SNW, 1, 1);
  cfg.dynamicSmemBytes = SCfg<L, PAIR>::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.sw_cs;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, slide_kernel<L, CVT, PAIR>, p));
}

template <int L, int CVT, bool PAIR>
static int slide_max_clusters(int csize) {
  cudaError_t e = slide_configure<L, CVT, PAIR>();
  if (e != cudaSuccess) return -static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(csize, 32, 1);
  cfg.blockDim = dim3(32 * SNW, 1, 1);
  cfg.dynamicSmemBytes = SCfg<L, PAIR>::SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = csize;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, slide_kernel<L, CVT, PAIR>, &cfg);
  return e == cudaSuccess ? n : -static_cast<int>(e);
}


// ---------------------------------------------------------------------------------------------
// Sliding mode, q_len 1, KV heads packed in pairs: a CTA (cluster of cs per group) holds one
// request's 16 rows of a KV-head pair (row 8 * head + query head) for one chunk of its window,
// so that every copy is a whole 128-byte cache row (both heads' K, then both heads' V: per-head
// 64-byte halves stream ~15% slower) and the m16 tile has no padding rows. The chunk's page-table
// entries are loaded at once and each warp issues its first NS blocks straight from them
// (shuffles), before the queries are prepared, so the window streams from the first ~1 us.
// QK^T per 8 keys is 8 F16 k-steps over the 128-byte row with the queries block-diagonal (lanes
// t < 2 hold head 0's dims, t >= 2 head 1's: each head's rows see only its own keys' dims); PV
// takes both heads' 64 dims as 16 n-tiles (rows of the other head discarded). Merge as in
// slide_kernel. Rows are SW128 (16-byte chunk c of key r at c ^ (r & 7)): the K and V fragment
// reads are conflict-free.
#ifndef MUSE_PPAD
#define MUSE_PPAD 1
#endif
#ifndef MUSE_POWN
#define MUSE_POWN 1
#endif
#ifndef MUSE_PPUSH
#define MUSE_PPUSH 1
#endif
// pslide's merge: warp-state rows PSWR floats apart (68: the state stores and the merge's loads are
// conflict-free; 64 put a warp's float4 stores 16-way on two bank groups); owners of contiguous row
// blocks (row r to CTA r / QM: each pushing warp sends to one peer); push targets set before the
// main loop and the owner's merge unrolled over its sources.
constexpr int PSWR = MUSE_PPAD ? 68 : 64;
constexpr bool kPOwnBlk = MUSE_POWN;
constexpr bool kPPush = MUSE_PPUSH;
constexpr int PSB = 32;              // keys per block
constexpr int PSST = PSB * 256;      // a block: 32 K rows of 128 bytes, then 32 V rows
constexpr int PSR = 16;              // rows: 8 * head + query head
constexpr int PSNT = PSR + 4;        // prologue rows: queries, new keys (2), new values (2)
constexpr int PSWST = (2 * PSR + PSR * 68) * 4;  // a warp's state: m[16], l[16], O[16][PSWR]

template <int NS>
struct PCfg {
  static constexpr int NREC = PSR + 15;
  static constexpr int OFF_Q = SNW * NS * PSST;             // F16 queries, 16 rows x 64 dims
  static constexpr int OFF_NK = OFF_Q + PSR * 128;          // the new keys (both heads, FP8)
  static constexpr int OFF_NV = OFF_NK + 128;               // and values
  static constexpr int OFF_PT = OFF_NV + 128;               // cache rows of the chunk's keys
  static constexpr int OFF_GATE = OFF_PT + SPTMAX * 4;      // the rows' gate logits, bf16
  static constexpr int OFF_RAW = OFF_GATE + PSR * 128;      // the prologue's raw bf16 rows
  static constexpr int OFF_SIG = OFF_RAW + PSNT * 128;      // the gates' sigmoids, f32 (before the loop)
  static constexpr int OFF_RECV = OFF_SIG + PSR * PSWR * 4;  // partial rows pushed to this CTA
  static constexpr int OFF_BAR = OFF_RECV + NREC * SREC * 4;
  static constexpr int SMEM = OFF_BAR + 16 + 128;
  static_assert(NS * PSST >= PSWST, "a warp's state fits its ring");
  static_assert(NS <= SPTMAX / (32 * SNW), "the first NS blocks come from the page-table registers");
  static_assert(SMEM <= 232448, "shared memory");
};

// sin and cos of pos * fr (the RoPE angles of a thread's four pairs) as sincos_rr computes them,
// with sincosf's slow path once in a loop (not four inlined copies) for the rare large angles.
__device__ __forceinline__ void rope_sc4(float pos, float4 fr, float (&sn)[4], float (&cn)[4]) {
  const float f[4] = {fr.x, fr.y, fr.z, fr.w};
  bool slow = false;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float x = __fmul_rn(pos, f[k]);
    slow |= fabsf(x) >= 105615.f;
    const float q = rintf(x * 0.636619772367581343f);
    float r = fmaf(q, -1.57079625129699707031f, x);
    r = fmaf(q, -7.54978941586159635335e-08f, r);
    r = fmaf(q, -5.39030252995776476554e-15f, r);
    const float sr = __sinf(r), cr = __cosf(r);
    const int qi = static_cast<int>(q) & 3;
    float s = (qi & 1) ? cr : sr, c = (qi & 1) ? sr : cr;
    if (qi & 2) s = -s;
    if ((qi + 1) & 2) c = -c;
    sn[k] = s;
    cn[k] = c;
  }
  if (slow) {
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const float fk = k == 0 ? fr.x : k == 1 ? fr.y : k == 2 ? fr.z : fr.w;
      const float x = __fmul_rn(pos, fk);
      if (fabsf(x) >= 105615.f) {
        float s, c;
        sincosf(x, &s, &c);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sn[j] = j == k ? s : sn[j];
          cn[j] = j == k ? c : cn[j];
        }
      }
    }
  }
}

// PG1: page size 1 (a key's cache row is its page entry), which the scored shapes use.
template <int NS, bool PG1>
__global__ void __launch_bounds__(32 * SNW, 1) pslide_kernel(const Params p) {
  using C = PCfg<NS>;
  constexpr int R = PSR, L = 1;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128u - (smem_u32(smem_raw) & 127u)) & 127u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int cs = p.sw_cs;
  const int rank = cs > 1 ? cluster_rank() : 0;
  const int np = p.Hkv >> 1;  // head pairs
  const int kp = blockIdx.y % np, b = blockIdx.y / np;
  const int QM = (R + cs - 1) / cs;
  const int nown = kPOwnBlk ? max(0, min(QM, R - rank * QM)) : rank < R ? (R - 1 - rank) / cs + 1 : 0;
  const uint32_t bar = smem_u32(smem + C::OFF_BAR);
  const bool prof = kProf && p.prof != nullptr && tid == 0;
  if (prof) sstamp(p, 0);
  if (cs > 1) {
    if (tid == 0) {
      mb_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if (nown > 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cs * nown * 264)
                     : "memory");
    }
    cl_arrive_relaxed();
  }
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const int row_bytes = p.Hkv * 64;
  const int win = p.window, pg = p.page, psh = p.page_shift;
  const __nv_bfloat16* tok = p.qkv + static_cast<size_t>(b) * tokstride;
  const bool last = rank == cs - 1;  // the chunk with the request's new key
  const int ntask = R + (last ? 4 : 0);

  // The raw rows (task k = query 8 hh + h, then new keys and values of heads 2 kp + hh), dims
  // 8 dg .. 8 dg + 7 for thread (qr, dg), and the gate logits: one copy group.
  const int qr = tid >> 3, dg = tid & 7;
  const int seq = __ldg(p.seq_lens + b);  // the root of the dependent chain: first
  if (qr < ntask) {
    const __nv_bfloat16* src = qr < R ? tok + (kp * 16 + qr) * 64
                                      : tok + (p.Hq + ((qr - R) >> 1) * p.Hkv + 2 * kp + ((qr - R) & 1)) * 64;
    cp_async16(smem + C::OFF_RAW + qr * 128 + dg * 16, src + 8 * dg);
  }
  if (qr < R) cp_async16(smem + C::OFF_GATE + qr * 128 + dg * 16, tok + (p.Hq + 2 * p.Hkv + kp * 16 + qr) * 64 + 8 * dg);
  cp_commit();
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  float4 frq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (p.rope) frq = __ldg(reinterpret_cast<const float4*>(p.inv_freq) + dg);
  // The new rows' cache row, before the gathers (behind them, a load waits for the window).
  const long long crow = qr >= R && qr < ntask ? __ldg(p.cache_loc + b) : 0;

  // The chunk: keys [k0, k1) of the window [lo, seq + 1); the key at seq is new.
  const int lo = win > 0 ? max(0, seq - win + 1) : 0;
  const int n = seq + L - lo;
  const int k0 = lo + static_cast<int>(static_cast<unsigned>(rank * n) / static_cast<unsigned>(cs));
  const int k1 = lo + static_cast<int>(static_cast<unsigned>((rank + 1) * n) / static_cast<unsigned>(cs));
  const int kend = min(k1, seq);
  const int nb = (k1 - k0 + PSB - 1) / PSB;
  if (prof) sstamp(p, 1);
  // Page-table entries of keys k0 + tid + 256 i: lane l of warp w holds key l of its block w + 8 i.
  constexpr int NPT = SPTMAX / (32 * SNW);
  int ptv[NPT];
  {
    const int* ptb = p.pt + static_cast<size_t>(b) * p.max_pages;
    const int kl = max(kend - 1, 0), npt = (kend - k0 + 32 * SNW - 1) / (32 * SNW);
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const int key = min(k0 + tid + 32 * SNW * i, kl);
      ptv[i] = 0;
      if (i < npt) ptv[i] = __ldg(ptb + (PG1 ? key : psh >= 0 ? key >> psh : key / pg));
    }
  }
  if (prof) sstamp(p, 2);

  // The warp's blocks warp, warp + 8, ...: block u of the warp in stage u % NS. Lane (cq, cc)
  // copies 16-byte chunk cc of keys 4 it + cq (K, then V). Keys from kend on are written after
  // the prologue (the new key, zeros past the chunk). One copy group per block, always.
  uint8_t* ring = smem + warp * NS * PSST;
  const uint32_t ring_s = smem_u32(ring);
  const int cq = lane >> 3, cc = lane & 7;
  const uint8_t* ksrc = p.kc + kp * 128 + cc * 16;
  const uint8_t* vsrc = p.vc + kp * 128 + cc * 16;
  const int nbs = nb > warp ? (nb - warp + SNW - 1) / SNW : 0;
  auto rowof = [&](int e, int key) { return PG1 ? e : psh >= 0 ? (e << psh) + (key & (pg - 1)) : e * pg + key % pg; };
#pragma unroll
  for (int u = 0; u < NS; ++u) {
    const int kt = k0 + PSB * (warp + SNW * u);
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
      const int r = 4 * it + cq, key = kt + r;
      const int e = __shfl_sync(FULL, ptv[u], r);
      if (u < nbs && key < kend) {
        const long long row = static_cast<long long>(rowof(e, key)) * row_bytes;
        const uint32_t d = ring_s + u * PSST + r * 128 + ((cc ^ (r & 7)) << 4);
        cp_async16z(d, ksrc + row);
        cp_async16z(d + PSB * 128, vsrc + row);
      }
    }
    cp_commit();
  }
  if (prof) sstamp(p, 5);

  // The queries (RMSNorm, RoPE at seq, F16) and the new key and value (FP8, also to the cache).
  cp_wait<NS>();
  __syncwarp();
  if (qr < ntask) {
    const int kind = qr < R ? 0 : 1 + ((qr - R) >> 1);  // query, new key, new value
    float x[8];
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + C::OFF_RAW + qr * 128 + dg * 16), x);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    const float rs = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (kind < 2) {
      float sn[4] = {0.f, 0.f, 0.f, 0.f}, cn[4] = {1.f, 1.f, 1.f, 1.f};
      if (p.rope) rope_sc4(static_cast<float>(seq), frq, sn, cn);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k] * rs, o = x[2 * k + 1] * rs;
        x[2 * k] = e * cn[k] - o * sn[k];
        x[2 * k + 1] = e * sn[k] + o * cn[k];
      }
    }
    if (kind == 0) {
      *reinterpret_cast<uint4*>(smem + C::OFF_Q + qr * 128 + dg * 16) =
          make_uint4(f16pair(x[0], x[1]), f16pair(x[2], x[3]), f16pair(x[4], x[5]), f16pair(x[6], x[7]));
    } else {
      const QDiv dv(kind == 1 ? ksc : vsc);
      const int hh = (qr - R) & 1;
      const uint2 v = make_uint2(e4m3x4(dv(x[0]), dv(x[1]), dv(x[2]), dv(x[3])),
                                 e4m3x4(dv(x[4]), dv(x[5]), dv(x[6]), dv(x[7])));
      *reinterpret_cast<uint2*>(smem + (kind == 1 ? C::OFF_NK : C::OFF_NV) + hh * 64 + 8 * dg) = v;
      *reinterpret_cast<uint2*>((kind == 1 ? p.kc : p.vc) + crow * row_bytes + (2 * kp + hh) * 64 + 8 * dg) = v;
    }
  }
  if (prof) sstamp(p, 3);
  int* pts = reinterpret_cast<int*>(smem + C::OFF_PT);
  if (nb > SNW * NS) {  // later blocks come from shared memory
#pragma unroll
    for (int i = NS; i < NPT; ++i) {
      const int key = k0 + tid + 32 * SNW * i;
      if (key < kend) pts[key - k0] = rowof(ptv[i], key);
    }
  }
  __syncthreads();  // queries, new rows, cache rows
  if (prof) sstamp(p, 4);

  // Block u's keys from kend on: the new key from shared memory, zeros past the chunk.
  auto tail = [&](int u, int st) {
    const int kt = k0 + PSB * (warp + SNW * u);
    if (kt + PSB > kend) {
#pragma unroll 1
      for (int it = 0; it < 8; ++it) {
        const int r = 4 * it + cq, key = kt + r;
        if (key >= kend) {
          uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
          if (key < k1) {
            kv = *reinterpret_cast<const uint4*>(smem + C::OFF_NK + cc * 16);
            vv = *reinterpret_cast<const uint4*>(smem + C::OFF_NV + cc * 16);
          }
          uint8_t* d = ring + st * PSST + r * 128 + ((cc ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(d) = kv;
          *reinterpret_cast<uint4*>(d + PSB * 128) = vv;
        }
      }
    }
  };
  // Block u (>= NS) from the shared page table into stage st; always commits a group.
  auto refill = [&](int u, int st) {
    if (u < nbs) {
      const int kt = k0 + PSB * (warp + SNW * u);
#pragma unroll 1
      for (int it = 0; it < 8; ++it) {
        const int r = 4 * it + cq, key = kt + r;
        if (key < kend) {
          const long long row = static_cast<long long>(pts[key - k0]) * row_bytes;
          const uint32_t d = ring_s + st * PSST + r * 128 + ((cc ^ (r & 7)) << 4);
          cp_async16z(d, ksrc + row);
          cp_async16z(d + PSB * 128, vsrc + row);
        }
      }
      tail(u, st);
    }
    cp_commit();
  };
#pragma unroll
  for (int u = 0; u < NS; ++u)
    if (u < nbs) tail(u, u);

  // The gates' sigmoids, off the epilogue's path: thread tid takes row tid / 16, dims 4 (tid % 16) ..
  {
    float gt[4];
    bf16x4_to_f32(*reinterpret_cast<const uint2*>(smem + C::OFF_GATE + (tid >> 4) * 128 + (tid & 15) * 8), gt);
    *reinterpret_cast<float4*>(smem + C::OFF_SIG + ((tid >> 4) * PSWR + 4 * (tid & 15)) * 4) =
        make_float4(__fdividef(1.f, 1.f + __expf(-gt[0])), __fdividef(1.f, 1.f + __expf(-gt[1])),
                    __fdividef(1.f, 1.f + __expf(-gt[2])), __fdividef(1.f, 1.f + __expf(-gt[3])));
  }
  // This thread's push target (row qr of the merge): its owner's record (this rank) * QM + local row.
  float* recv = reinterpret_cast<float*>(smem + C::OFF_RECV);
  uint32_t push_rec = 0, push_bar = 0;
  if (kPPush && cs > 1 && qr < R) {
    const int own = kPOwnBlk ? qr / QM : qr % cs, lr = kPOwnBlk ? qr - own * QM : qr / cs;
    push_rec = mapa_u32(smem_u32(recv + (rank * QM + lr) * SREC), own);
    push_bar = mapa_u32(bar, own);
  }
  // Q fragments: lane (g, t) holds its head's (t >> 1) row 8 (t >> 1) + g, dims 32 (t & 1) ..
  // + 31, F16 pairs in order; k-step j takes pair 2j (a0 / a1) and 2j + 1 (a2 / a3), the other
  // head's registers zero.
  uint32_t qw[16];
  {
    const uint4* qrow = reinterpret_cast<const uint4*>(smem + C::OFF_Q + (8 * (t >> 1) + g) * 128 + 64 * (t & 1));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 v = qrow[k];
      qw[4 * k] = v.x;
      qw[4 * k + 1] = v.y;
      qw[4 * k + 2] = v.z;
      qw[4 * k + 3] = v.w;
    }
  }
  const bool h0 = t < 2;
  const float coef = p.coef * ksc;
  float O[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll 1
  for (int s = 0; s < nbs; ++s) {
    cp_wait<NS - 1>();  // this lane's copies of block s
    __syncwarp();       // and the warp's
    if (prof && s == 0) sstamp(p, 6);
    const int kt = k0 + PSB * (warp + SNW * s);
    const uint8_t* st = ring + (s % NS) * PSST;

    // S = Q K^T: n-tile nt holds keys kt + 8 nt + 2t, + 1 (rows g: head 0, g + 8: head 1).
    float S[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int r = 8 * nt + g;
      const uint4 x0 = *reinterpret_cast<const uint4*>(st + r * 128 + (((2 * t) ^ (r & 7)) << 4));
      const uint4 x1 = *reinterpret_cast<const uint4*>(st + r * 128 + (((2 * t + 1) ^ (r & 7)) << 4));
      const uint32_t kw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0, b1;
        f8x4_f16(kw[j], b0, b1);
        const uint32_t qa = qw[2 * j], qb = qw[2 * j + 1];
        mma16(S[nt], h0 ? qa : 0u, h0 ? 0u : qa, h0 ? qb : 0u, h0 ? 0u : qb, b0, b1);
      }
    }
    if (kt + PSB > k1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (kt + 8 * nt + 2 * t + (e & 1) >= k1) S[nt][e] = -INFINITY;
    }
    // Online softmax in log2 units scaled by coef (> 0); P times 2^8 as in the FP8 path.
    float al[2];
    bool resc = false;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(S[nt][2 * hf], S[nt][2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
      const float mn = fmaxf(m[hf], mx * coef);
      const float mu = mn == -INFINITY ? 0.f : mn;
      al[hf] = ex2(m[hf] - mu);
      resc |= al[hf] != 1.f;
      m[hf] = mn;
      l[hf] *= al[hf];
      const float sh = 8.f - mu;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        S[nt][2 * hf] = ex2(fmaf(S[nt][2 * hf], coef, sh));
        S[nt][2 * hf + 1] = ex2(fmaf(S[nt][2 * hf + 1], coef, sh));
        l[hf] += S[nt][2 * hf] + S[nt][2 * hf + 1];
      }
    }
    if (__any_sync(FULL, resc)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        O[nt][0] *= al[0];
        O[nt][1] *= al[0];
        O[nt][2] *= al[1];
        O[nt][3] *= al[1];
      }
    }
    // O += P V per 16 keys: lane (g, t) reads dims 8g .. 8g + 7 of each head (column g of
    // n-tile 8 hh + nt is dim 8g + nt of head hh) of keys 16kc + 2t, + 1, + 8, + 9.
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      const uint32_t pa0 = f16pair(S[2 * kc][0], S[2 * kc][1]), pa1 = f16pair(S[2 * kc][2], S[2 * kc][3]);
      const uint32_t pa2 = f16pair(S[2 * kc + 1][0], S[2 * kc + 1][1]), pa3 = f16pair(S[2 * kc + 1][2], S[2 * kc + 1][3]);
      const int r0 = 16 * kc + 2 * t;
      const uint8_t* vs = st + PSB * 128 + 8 * (g & 1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int c = 4 * hh + (g >> 1);
        const uint2 x0 = *reinterpret_cast<const uint2*>(vs + r0 * 128 + ((c ^ (r0 & 7)) << 4));
        const uint2 x1 = *reinterpret_cast<const uint2*>(vs + (r0 + 1) * 128 + ((c ^ ((r0 + 1) & 7)) << 4));
        const uint2 x2 = *reinterpret_cast<const uint2*>(vs + (r0 + 8) * 128 + ((c ^ (r0 & 7)) << 4));
        const uint2 x3 = *reinterpret_cast<const uint2*>(vs + (r0 + 9) * 128 + ((c ^ ((r0 + 1) & 7)) << 4));
        uint32_t vb0[8], vb1[8];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          const uint32_t a0 = w ? x0.y : x0.x, a1 = w ? x1.y : x1.x;
          const uint32_t a2 = w ? x2.y : x2.x, a3 = w ? x3.y : x3.x;
          f8x4_f16(prmt(a0, a1, 0x5140u), vb0[4 * w], vb0[4 * w + 1]);
          f8x4_f16(prmt(a0, a1, 0x7362u), vb0[4 * w + 2], vb0[4 * w + 3]);
          f8x4_f16(prmt(a2, a3, 0x5140u), vb1[4 * w], vb1[4 * w + 1]);
          f8x4_f16(prmt(a2, a3, 0x7362u), vb1[4 * w + 2], vb1[4 * w + 3]);
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) mma16(O[8 * hh + nt], pa0, pa1, pa2, pa3, vb0[nt], vb1[nt]);
      }
    }
    __syncwarp();  // every lane is done with the stage
    refill(s + NS, s % NS);
  }
  if (prof) sstamp(p, 7);

  // The warp's state into its ring: m and l of its 16 rows, then O row-major; lane t holds dims
  // 16t .. 16t + 15 of rows g (head 0) and g + 8 (head 1).
  cp_wait<0>();
  __syncwarp();
  float* ws = reinterpret_cast<float*>(ring);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float lv = l[hf];
    lv += __shfl_xor_sync(FULL, lv, 1);
    lv += __shfl_xor_sync(FULL, lv, 2);
    const int row = 8 * hf + g;
    if (t == 0) {
      ws[row] = m[hf];
      ws[R + row] = lv;
    }
    float* o = ws + 2 * R + row * PSWR + 16 * t;
    const int c0 = 2 * hf, c1 = 2 * hf + 1, b8 = 8 * hf;
    *reinterpret_cast<float4*>(o) = make_float4(O[b8][c0], O[b8 + 1][c0], O[b8 + 2][c0], O[b8 + 3][c0]);
    *reinterpret_cast<float4*>(o + 4) = make_float4(O[b8 + 4][c0], O[b8 + 5][c0], O[b8 + 6][c0], O[b8 + 7][c0]);
    *reinterpret_cast<float4*>(o + 8) = make_float4(O[b8][c1], O[b8 + 1][c1], O[b8 + 2][c1], O[b8 + 3][c1]);
    *reinterpret_cast<float4*>(o + 12) = make_float4(O[b8 + 4][c1], O[b8 + 5][c1], O[b8 + 6][c1], O[b8 + 7][c1]);
  }
  __syncthreads();
  if (prof) sstamp(p, 8);

  // Row r's state, dims 8 dg .. 8 dg + 7, merged over the warps; cs == 1 finishes it, else it
  // goes to its owner (CTA r / QM, or r % cs).
  auto finish = [&](int r, float lsum, const float (&o)[8]) {
    const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
    float a[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      a[k] = o[k] * inv;
      ss += a[k] * a[k];
    }
    const float rn = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (r < R) {
      const float4 g0 = *reinterpret_cast<const float4*>(smem + C::OFF_SIG + (r * PSWR + 8 * dg) * 4);
      const float4 g1 = *reinterpret_cast<const float4*>(smem + C::OFF_SIG + (r * PSWR + 8 * dg + 4) * 4);
      const float sg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
      uint32_t y[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) y[k] = bf16pair(a[2 * k] * rn * sg[2 * k], a[2 * k + 1] * rn * sg[2 * k + 1]);
      *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(b) * (p.Hq * 64) + (kp * 16 + r) * 64 + 8 * dg) =
          make_uint4(y[0], y[1], y[2], y[3]);
    }
  };
  if (cs > 1) asm volatile("barrier.cluster.wait;\n" ::: "memory");
  if (prof) sstamp(p, 9);
  if (qr < R) {
    const int r = qr;
    float M = -INFINITY, lsum = 0.f, o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    // Branch-free, every load issued at once (a warp without keys has m = -inf, l = 0, O = 0).
    float mw[SNW];
#pragma unroll
    for (int w = 0; w < SNW; ++w) {
      mw[w] = reinterpret_cast<const float*>(smem + w * NS * PSST)[r];
      M = fmaxf(M, mw[w]);
    }
    const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
    for (int w = 0; w < SNW; ++w) {
      const float* wb = reinterpret_cast<const float*>(smem + w * NS * PSST);
      const float f = ex2(mw[w] - Mu);
      lsum += f * wb[R + r];
      const float4 u = *reinterpret_cast<const float4*>(wb + 2 * R + r * PSWR + 8 * dg);
      const float4 v = *reinterpret_cast<const float4*>(wb + 2 * R + 4 + r * PSWR + 8 * dg);
      o[0] += f * u.x;
      o[1] += f * u.y;
      o[2] += f * u.z;
      o[3] += f * u.w;
      o[4] += f * v.x;
      o[5] += f * v.y;
      o[6] += f * v.z;
      o[7] += f * v.w;
    }
    if (prof) sstamp(p, 12);
    if (cs == 1) {
      finish(r, lsum, o);
    } else {
      uint32_t rec = push_rec, rbar = push_bar;
      if (!kPPush) {
        const int own = kPOwnBlk ? r / QM : r % cs, lr = kPOwnBlk ? r - own * QM : r / cs;
        rec = mapa_u32(smem_u32(recv + (rank * QM + lr) * SREC), own);
        rbar = mapa_u32(bar, own);
      }
      if (dg == 0) st_async2(rec, M, lsum, rbar);
      st_async4(rec + 16 + 32 * dg, make_float4(o[0], o[1], o[2], o[3]), rbar);
      st_async4(rec + 32 + 32 * dg, make_float4(o[4], o[5], o[6], o[7]), rbar);
    }
  }
  if (prof) sstamp(p, 10);
  // Only the warps holding owned rows wait (spinning try_waits on the shared-memory barrier would
  // slow the other warps' merge loads).
  if (cs > 1 && 4 * warp < nown) {  // uniform: sum8 in finish needs the whole warp
    mb_wait(bar, 0);
    if (prof) sstamp(p, 11);
    const int q = qr;
    {
      float M = -INFINITY, lsum = 0.f, o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
      if (kPPush && q < nown && cs <= 8) {
        // Every source's loads at once and no branches: sources past cs re-read the last one and
        // get weight 0 (m = -inf).
        float ms[8], ls[8];
        float4 us[8], vs[8];
#pragma unroll
        for (int src = 0; src < 8; ++src) {
          const float* rec = recv + (min(src, cs - 1) * QM + q) * SREC;
          const float mv = rec[0];
          ms[src] = src < cs ? mv : -INFINITY;
          ls[src] = rec[1];
          us[src] = *reinterpret_cast<const float4*>(rec + 4 + 8 * dg);
          vs[src] = *reinterpret_cast<const float4*>(rec + 8 + 8 * dg);
          M = fmaxf(M, ms[src]);
        }
        const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
        for (int src = 0; src < 8; ++src) {
          const float f = ex2(ms[src] - Mu);
          lsum += f * ls[src];
          o[0] += f * us[src].x;
          o[1] += f * us[src].y;
          o[2] += f * us[src].z;
          o[3] += f * us[src].w;
          o[4] += f * vs[src].x;
          o[5] += f * vs[src].y;
          o[6] += f * vs[src].z;
          o[7] += f * vs[src].w;
        }
      } else if (q < nown) {  // branch-free as above
#pragma unroll 4
        for (int src = 0; src < cs; ++src) M = fmaxf(M, recv[(src * QM + q) * SREC]);
        const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll 4
        for (int src = 0; src < cs; ++src) {
          const float* rec = recv + (src * QM + q) * SREC;
          const float f = ex2(rec[0] - Mu);
          lsum += f * rec[1];
          const float4 u = *reinterpret_cast<const float4*>(rec + 4 + 8 * dg);
          const float4 v = *reinterpret_cast<const float4*>(rec + 8 + 8 * dg);
          o[0] += f * u.x;
          o[1] += f * u.y;
          o[2] += f * u.z;
          o[3] += f * u.w;
          o[4] += f * v.x;
          o[5] += f * v.y;
          o[6] += f * v.z;
          o[7] += f * v.w;
        }
      }
      if (prof) sstamp(p, 14);
      finish(q < nown ? (kPOwnBlk ? rank * QM + q : q * cs + rank) : R, lsum, o);
    }
  }
  if (prof) sstamp(p, 13);
}

template <int NS, bool PG1>
static cudaError_t pslide_configure() {
  static bool done = false;
  if (done) return cudaSuccess;
  auto kern = pslide_kernel<NS, PG1>;
  cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, PCfg<NS>::SMEM);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (e != cudaSuccess) return e;
  done = true;
  return cudaSuccess;
}

template <int NS, bool PG1>
static int launch_pslide(const Params& p, int groups, cudaStream_t stream) {
  cudaError_t e = pslide_configure<NS, PG1>();
  if (e != cudaSuccess) return static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.sw_cs, groups, 1);
  cfg.blockDim = dim3(32 * SNW, 1, 1);
  cfg.dynamicSmemBytes = PCfg<NS>::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.sw_cs;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, pslide_kernel<NS, PG1>, p));
}

template <int NS, bool PG1>
static int pslide_max_clusters(int csize) {
  cudaError_t e = pslide_configure<NS, PG1>();
  if (e != cudaSuccess) return -static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(csize, 32, 1);
  cfg.blockDim = dim3(32 * SNW, 1, 1);
  cfg.dynamicSmemBytes = PCfg<NS>::SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = csize;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, pslide_kernel<NS, PG1>, &cfg);
  return e == cudaSuccess ? n : -static_cast<int>(e);
}

// Sliding mode, wgmma (L = 8): a CTA holds a (request, KV head)'s 64 rows (8 tokens x 8 query
// heads, row 8 * token + head) for one chunk of its window, as in slide_kernel's PAIR layout.
// Its NWG warpgroups are key slices: warpgroup w takes TK-key tiles w, w + NWG, ... Per tile:
// S = Q K^T by FP8 wgmma straight from the copied cache rows (no conversion), the softmax in
// registers, and O += P V by F16 wgmma with P from S's registers and V converted once (each warp
// a quarter of the keys) into an F16 tile. Producer warp w copies warpgroup w's tiles with
// cp.async into its ring (full / empty mbarriers per stage), so that the window streams in while
// the tiles are computed, and the consumers never have copies in flight at their proxy fences
// (MEMBAR.ALL.CTA, which would wait for them). The merge is slide_kernel's: warpgroups in shared
// memory, then st.async pushes to the rows' owner CTAs.
#ifndef MUSE_WSBAR
#define MUSE_WSBAR 0
#endif
constexpr bool kWsBar = MUSE_WSBAR;  // a warpgroup barrier before each tile's wgmma (each warp's own fence is enough)
#ifndef MUSE_WBLK
#define MUSE_WBLK 1
#endif
constexpr bool kWBlk = MUSE_WBLK;  // the partial rows' owners: 1 blocks of QM rows, 0 interleaved (r % cs)
#ifndef MUSE_WINIT
#define MUSE_WINIT 0
#endif
constexpr bool kWInit = MUSE_WINIT;  // the stage barriers' init: 0 the last warp, after the page-table loads; 1 warp i, at the start
constexpr int WSR = 72;            // floats per row of a warpgroup's O state (padded: conflict-free)
constexpr int WREC = 72;           // floats per pushed partial row: m, l, two pad, O[64], pad

template <int NWG, int NS, int TK>
struct WCfg {
  static constexpr int WST = TK * 128;                      // a tile's rows: 128 bytes per key, K chunks 0-3, V 4-7 (SW128)
  static constexpr int NC = 128 * NWG;                       // consumer threads
  static constexpr int NTH = NC + 32 * NWG;                  // and a producer warp per warpgroup
  static constexpr int R = 64;                              // rows
  static constexpr int WGB = NS * 2 * WST;                  // a warpgroup's ring: per stage the FP8 rows, then F16 V
  static constexpr int OFF_Q = NWG * WGB;                   // FP8 queries: 64 rows of 128 bytes (SW128, 0-63 used)
  static constexpr int OFF_NK = OFF_Q + R * 128;            // the new keys' FP8 rows (64 bytes each)
  static constexpr int OFF_NV = OFF_NK + 8 * 64;            // and values
  static constexpr int NPT = (SPTMAX + NTH - 1) / NTH;      // page-table entries per thread
  static constexpr int OFF_PT = OFF_NV + 8 * 64;            // cache rows of the chunk's keys
  static constexpr int OFF_GATE = OFF_PT + NPT * NTH * 4;   // the rows' gate logits, bf16
  static constexpr int NREC = R + 15;                       // received rows
  static constexpr int OFF_SIG = OFF_GATE + R * 128;        // the gates' sigmoids, f32 (before the loop)
  static constexpr int OFF_RECV = OFF_SIG + R * 64 * 4;
  static constexpr int OFF_MB = OFF_RECV + NREC * WREC * 4;  // full[NWG][NS], then empty[NWG][NS]
  static constexpr int OFF_BAR = OFF_MB + 2 * NWG * NS * 8;
  static constexpr int SMEM = OFF_BAR + 16 + 1024;          // + slack to align to 1024 (SW128 atoms)
  static constexpr int TPP = NTH / 8;                       // prologue rows per pass
  static constexpr int NTASK = (R + 16 + TPP - 1) / TPP;    // prologue rows per thread
  static_assert(WGB >= (2 * R + R * WSR) * 4, "a warpgroup's state fits its region");
  static_assert(NS >= 3, "the producer converts a tile NS - 2 tiles behind its copies");
  static_assert((R + 16) * 128 <= WGB, "the prologue's raw rows fit warpgroup 0's region");
  static_assert(NS >= 2 && SMEM <= 232448, "shared memory");
  static_assert(NTASK <= 2, "the prologue's cache rows are prefetched for two passes");
  static_assert(NWG * NS <= 32, "one warp initializes the stage barriers");
};

// D[64 x 64] (+)= A[64 x 32] B[64 x 32]^T, E4M3 from shared memory (K-major SW128 descriptors).
__device__ __forceinline__ void wgmma_qk64(float (&d)[32], uint64_t ad, uint64_t bd, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(ad), "l"(bd), "r"(acc));
}
// D[64 x 32] (+)= A[64 x 32] B[32 x 32]^T, E4M3 from shared memory (K-major SW128 descriptors).
__device__ __forceinline__ void wgmma_qk32(float (&d)[16], uint64_t ad, uint64_t bd, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(ad), "l"(bd), "r"(acc));
}
// D[64 x 64] += A[64 x 16] B[16 x 64], F16; A from registers, B MN-major (transposed) SW128.
__device__ __forceinline__ void wgmma_pv16(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint64_t bd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(bd));
}

template <int NWG, int NS, int TK, int LGD = 2>
__global__ void __launch_bounds__(160 * NWG, 1) wslide_kernel(const Params p) {
  using C = WCfg<NWG, NS, TK>;
  constexpr int NTH = C::NTH, R = C::R, L = 8, TPP = C::TPP, WST = C::WST, WTK = TK;
  constexpr int KPL = TK / 4;  // keys a producer lane copies per tile
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;  // warpgroup (key slice), warp in it (rows 16 wl .. 16 wl + 15)
  const int cs = p.sw_cs;
  const int rank = cs > 1 ? cluster_rank() : 0;
  const int kh = blockIdx.y % p.Hkv, b = blockIdx.y / p.Hkv;
  const int QM = (R + cs - 1) / cs;
  const int nown = kWBlk ? max(0, min(R, (rank + 1) * QM) - rank * QM) : rank < R ? (R - 1 - rank) / cs + 1 : 0;
  const uint32_t bar = smem_u32(smem + C::OFF_BAR);
  const bool prof = kProf && p.prof != nullptr && tid == 0;
  if (prof) sstamp(p, 0);
  const uint32_t mbs = smem_u32(smem + C::OFF_MB);
  auto full = [&](int w, int st) { return mbs + (w * NS + st) * 8; };
  auto empty = [&](int w, int st) { return mbs + ((NWG + w) * NS + st) * 8; };
  if (kWInit && lane == 0 && warp < NWG * NS) {  // bs: stage barrier i by lane 0 of warp i, first thing
    mb_init(mbs + warp * 8, 32);
    mb_init(mbs + (NWG * NS + warp) * 8, 4);
  }
  if (cs > 1) {
    if (tid == 0) {
      mb_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if (nown > 0)  // its own rows are written directly: cs - 1 sources over DSMEM
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"((cs - 1) * nown * 264)
                     : "memory");
    }
    cl_arrive_relaxed();
  }
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64;
  const int row_bytes = p.Hkv * 64;
  const int win = p.window, pg = p.page, psh = p.page_shift;
  const __nv_bfloat16* tok = p.qkv + static_cast<size_t>(b) * L * tokstride;
  const bool last = rank == cs - 1;
  const int ntask = R + (last ? 2 * L : 0);

  // The prologue's raw rows into warpgroup 0's region (task k of thread (qr, dg): row qr + TPP k).
  const int seq = __ldg(p.seq_lens + b);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const int qr = tid >> 3, dg = tid & 7;
  long long crow[2] = {0, 0};  // the cache rows of this thread's new key / value tasks (passes 0, 1)
#pragma unroll
  for (int k = 0; k < C::NTASK; ++k) {
    const int task = qr + TPP * k;
    if (task >= R && task < ntask) crow[k] = __ldg(p.cache_loc + static_cast<size_t>(b) * L + (task - R) % L);
  }
#pragma unroll
  for (int k = 0; k < C::NTASK; ++k) {
    const int task = qr + TPP * k;
    if (task < ntask) {
      const __nv_bfloat16* src;
      if (task < R) {
        src = tok + static_cast<size_t>(task >> 3) * tokstride + (kh * 8 + (task & 7)) * 64;
      } else {
        const int kind = (task - R) / L, j = (task - R) % L;
        src = tok + static_cast<size_t>(j) * tokstride + (p.Hq + kind * p.Hkv + kh) * 64;
      }
      cp_async16(smem + task * 128 + dg * 16, src + 8 * dg);
    }
  }
  for (int r = qr; r < R; r += TPP)
    cp_async16(smem + C::OFF_GATE + r * 128 + dg * 16,
               tok + static_cast<size_t>(r >> 3) * tokstride + (p.Hq + 2 * p.Hkv + kh * 8 + (r & 7)) * 64 + 8 * dg);
  cp_commit();
  float4 frq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (p.rope) frq = __ldg(reinterpret_cast<const float4*>(p.inv_freq) + dg);

  const int lo = max(0, seq - win + 1);
  const int n = seq + L - lo;
  const int k0 = lo + static_cast<int>(static_cast<unsigned>(rank * n) / static_cast<unsigned>(cs));
  const int k1 = lo + static_cast<int>(static_cast<unsigned>((rank + 1) * n) / static_cast<unsigned>(cs));
  const int kend = min(k1, seq);
  const int nb = (k1 - k0 + WTK - 1) / WTK;
  if (prof) sstamp(p, 1);
  int ptv[C::NPT];  // all in flight at once, as in slide_kernel
  {
    const int* ptb = p.pt + static_cast<size_t>(b) * p.max_pages;
    const int kl = max(kend - 1, 0), npt = (kend - k0 + NTH - 1) / NTH;
#pragma unroll
    for (int i = 0; i < C::NPT; ++i) {
      const int key = min(k0 + tid + NTH * i, kl);
      if (i < npt) ptv[i] = ldg_pin(ptb + (psh >= 0 ? (key >> psh) : (key / pg)));
    }
  }
  // The stage barriers, by the last warp while the loads are in flight (each init is a fence and
  // an exchange, serialized over the lanes: ~1 us on the first warp's path at the start).
  if (!kWInit && warp == NTH / 32 - 1 && lane < NWG * NS) {
    mb_init(mbs + lane * 8, 32);                // each producer lane, its share converted
    mb_init(mbs + (NWG * NS + lane) * 8, 4);    // each consumer warp of the warpgroup
  }
  if (prof) sstamp(p, 2);
  // Queries (RMSNorm, RoPE, E4M3 into the SW128 tile) and the new keys and values (also into the cache).
  cp_wait_all();
  __syncwarp();
#pragma unroll 1
  for (int task0 = (tid & ~31) >> 3; task0 < ntask; task0 += TPP) {  // uniform per warp
    const int task = task0 + (qr & 3);  // = qr + TPP * pass
    const bool valid = task < ntask;
    float x[8];
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + task * 128 + dg * 16), x);
    const int kind = task < R ? 0 : 1 + (task - R) / L;
    const int j = task < R ? (task >> 3) : (task - R) % L;
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    const float rs = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (kind < 2) {
      const float fr[4] = {frq.x, frq.y, frq.z, frq.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float sn = 0.f, cn = 1.f;
        if (p.rope) sincos_rr(__fmul_rn(static_cast<float>(seq + j), fr[k]), sn, cn);
        const float e = x[2 * k] * rs, o = x[2 * k + 1] * rs;
        x[2 * k] = e * cn - o * sn;
        x[2 * k + 1] = e * sn + o * cn;
      }
    }
    if (valid) {
      if (kind == 0) {
        *reinterpret_cast<uint2*>(smem + C::OFF_Q + task * 128 + ((((dg >> 1) ^ (task & 7))) << 4) + 8 * (dg & 1)) =
            make_uint2(e4m3x4(x[0], x[1], x[2], x[3]), e4m3x4(x[4], x[5], x[6], x[7]));
      } else {
        const QDiv dv(kind == 1 ? ksc : vsc);
        const uint2 v = make_uint2(e4m3x4(dv(x[0]), dv(x[1]), dv(x[2]), dv(x[3])),
                                   e4m3x4(dv(x[4]), dv(x[5]), dv(x[6]), dv(x[7])));
        *reinterpret_cast<uint2*>(smem + (kind == 1 ? C::OFF_NK : C::OFF_NV) + j * 64 + 8 * dg) = v;
        const long long cr = task0 >= TPP ? crow[1] : crow[0];
        *reinterpret_cast<uint2*>((kind == 1 ? p.kc : p.vc) + cr * row_bytes + kh * 64 + 8 * dg) = v;
      }
    }
  }
  if (prof) sstamp(p, 3);
  int* pts = reinterpret_cast<int*>(smem + C::OFF_PT);
#pragma unroll
  for (int i = 0; i < C::NPT; ++i) {
    const int key = k0 + tid + NTH * i;
    if (key < kend) pts[key - k0] = ptv[i] * pg + (psh >= 0 ? key & (pg - 1) : key % pg);
  }
  if (warp < C::NC / 32) fence_async();  // the queries go to the wgmma (only consumers wrote them)
  __syncthreads();  // queries, new rows, cache rows; the raw rows are read
  if (prof) sstamp(p, 4);

  const float coef = p.coef * ksc;
  float O[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) O[i] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  const int sl = wg;
  uint8_t* wbase = smem + wg * C::WGB;
  if (warp >= C::NC / 32) {
    // Producer warp w: warpgroup w's tile u is block w + NWG u, in stage u % NS (its FP8 rows at
    // 0, its F16 values at WST). Lane (cq, cc) copies keys KPL cq .. KPL cq + KPL - 1, 16-byte chunk
    // cc (K 0-3, V 4-7). LAG tiles behind the copies, a tile's values go to F16 (lane: keys 8 i +
    // (lane & 7), dims 16 (lane >> 3) ..) and the tile is published to the consumers.
    constexpr int LAG = NS - LGD;
    static_assert(LAG >= 0 && LAG <= NS - 2, "the producer publishes tile u - LAG before it waits for stage u's release");
    const int cq = lane >> 3, cc = lane & 7, w = warp - C::NC / 32;
    const uint8_t* csrc = (cc < 4 ? p.kc : p.vc) + kh * 64 + (cc & 3) * 16;
    const int nbs = nb > w ? (nb - w + NWG - 1) / NWG : 0;
    uint8_t* ring = smem + w * C::WGB;
    auto publish = [&](int u) {
      const int st = u % NS;
      const uint8_t* stg = ring + st * 2 * WST;
      uint8_t* v16 = ring + st * 2 * WST + WST;
      const int q = lane >> 3;
#pragma unroll
      for (int i = 0; i < TK / 8; ++i) {
        const int r = 8 * i + (lane & 7);
        const uint4 x = *reinterpret_cast<const uint4*>(stg + r * 128 + (((4 + q) ^ (r & 7)) << 4));
        uint32_t h[8];
        f8x4_f16(x.x, h[0], h[1]);
        f8x4_f16(x.y, h[2], h[3]);
        f8x4_f16(x.z, h[4], h[5]);
        f8x4_f16(x.w, h[6], h[7]);
        *reinterpret_cast<uint4*>(v16 + r * 128 + (((2 * q) ^ (r & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4*>(v16 + r * 128 + (((2 * q + 1) ^ (r & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
      }
      mb_arrive(full(w, st));
    };
#pragma unroll 1
    for (int u = 0; u < nbs + LAG; ++u) {
      if (u < nbs) {
        const int st = u % NS, blk = w + NWG * u;
        if (u >= NS) mb_wait(empty(w, st), ((u / NS) - 1) & 1);
        const int kt = k0 + WTK * blk;
        const uint32_t dst = smem_u32(ring + st * 2 * WST);
        if (kt + WTK <= kend) {
#pragma unroll
          for (int i4 = 0; i4 < KPL / 4; ++i4) {
            const int4 pr = *reinterpret_cast<const int4*>(pts + (kt - k0) + KPL * cq + 4 * i4);
            const int rows[4] = {pr.x, pr.y, pr.z, pr.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int r = KPL * cq + 4 * i4 + e;
              cp_async16z(dst + r * 128 + ((cc ^ (r & 7)) << 4), csrc + static_cast<long long>(rows[e]) * row_bytes);
            }
          }
        } else {
#pragma unroll 1
          for (int it = 0; it < KPL; ++it) {
            const int r = KPL * cq + it, key = kt + r;
            const int off = r * 128 + ((cc ^ (r & 7)) << 4);
            if (key < kend) {
              cp_async16z(dst + off, csrc + static_cast<long long>(pts[key - k0]) * row_bytes);
            } else {
              uint4 v = make_uint4(0u, 0u, 0u, 0u);
              if (key < k1)
                v = *reinterpret_cast<const uint4*>(smem + (cc < 4 ? C::OFF_NK : C::OFF_NV) + (key - seq) * 64 + (cc & 3) * 16);
              *reinterpret_cast<uint4*>(ring + st * 2 * WST + off) = v;
            }
          }
        }
      }
      cp_commit();
      if (u >= LAG) {
        cp_wait<LAG>();  // tile u - LAG's copies (this lane's)
        __syncwarp();    // and the warp's
        publish(u - LAG);
      }
    }
  } else {
    // A consumer warpgroup: its tiles s = 0 .. nbs - 1 (blocks sl + NWG s).
    const uint32_t wbase_s = smem_u32(wbase);
    const int nbs = nb > sl ? (nb - sl + NWG - 1) / NWG : 0;
    const uint32_t qd = static_cast<uint32_t>(desc_sw128(smem_u32(smem + C::OFF_Q)));
    const uint32_t sd = static_cast<uint32_t>(desc_sw128(wbase_s));  // stage 0's rows; its F16 values at + WST
    float S[TK / 2];
    // Rows g and g + 8 are tokens 2 wl and 2 wl + 1: token j attends to [seq + j - win + 1, min(k1, seq + j + 1)).
    const int mlo = seq + 2 * wl + 1 - win + 1, mhi = min(k1, seq + 2 * wl + 1);
    auto qk = [&](int s) {
      const uint32_t kd = sd + (((static_cast<unsigned>(s) % NS) * 2 * WST) >> 4);
      if constexpr (TK == 64) {
        wgmma_qk64(S, desc_lo(qd), desc_lo(kd), 0);
        wgmma_qk64(S, desc_lo(qd + 2), desc_lo(kd + 2), 1);
      } else {
        wgmma_qk32(S, desc_lo(qd), desc_lo(kd), 0);
        wgmma_qk32(S, desc_lo(qd + 2), desc_lo(kd + 2), 1);
      }
    };
#pragma unroll 1
    for (int i = tid; i < R * 8; i += C::NC) {  // the gates' sigmoids while the first tile comes: row i / 8, dims 8 (i % 8) ..
      float gt[8];
      bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + C::OFF_GATE + (i >> 3) * 128 + (i & 7) * 16), gt);
      float* sg = reinterpret_cast<float*>(smem + C::OFF_SIG) + i * 8;
      *reinterpret_cast<float4*>(sg) =
          make_float4(__fdividef(1.f, 1.f + __expf(-gt[0])), __fdividef(1.f, 1.f + __expf(-gt[1])),
                      __fdividef(1.f, 1.f + __expf(-gt[2])), __fdividef(1.f, 1.f + __expf(-gt[3])));
      *reinterpret_cast<float4*>(sg + 4) =
          make_float4(__fdividef(1.f, 1.f + __expf(-gt[4])), __fdividef(1.f, 1.f + __expf(-gt[5])),
                      __fdividef(1.f, 1.f + __expf(-gt[6])), __fdividef(1.f, 1.f + __expf(-gt[7])));
    }
    if (nbs > 0) mb_wait(full(wg, 0), 0);
    fence_async();
    bar_sync(1 + wg, 128);
    if (prof) sstamp(p, 5);
    fence_regs(O);
    wg_fence();
    qk(0);  // unconditional (with no tile it reads stage 0's leftovers, unused)
    wg_commit();
#pragma unroll 1
    for (int s = 0; s < nbs; ++s) {
      const bool itp = kProf && p.prof != nullptr && tid == 0 && blockIdx.x == 0 && blockIdx.y == 0 && s < 64;
      if (itp) p.prof[65536 + 8 * s] = static_cast<long long>(gtimer());
      wg_wait0();  // QK(s) and PV(s - 1): S, O, P and tile s - 1's stage are free
      fence_regs(S);
      fence_regs(O);
      if (itp) p.prof[65536 + 8 * s + 1] = static_cast<long long>(gtimer());
      if (prof && s == 0) sstamp(p, 6);
      if (s > 0 && lane == 0) mb_arrive(empty(wg, static_cast<unsigned>(s - 1) % NS));
      const int kt = k0 + WTK * (sl + NWG * s);
      if (kt < mlo || kt + WTK > mhi) {
#pragma unroll
        for (int i = 0; i < TK / 2; ++i) {
          const int key = kt + 8 * (i >> 2) + 2 * t + (i & 1), j = 2 * wl + ((i >> 1) & 1);
          if (!(key < min(k1, seq + j + 1) && key >= seq + j - win + 1)) S[i] = -INFINITY;
        }
      }
      float al[2];
      bool resc = false;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float mx = -INFINITY;
#pragma unroll
        for (int jn = 0; jn < TK / 8; ++jn) mx = fmaxf(mx, fmaxf(S[4 * jn + 2 * hf], S[4 * jn + 2 * hf + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
        // The exponent's reference moves only when the tile's max passes it by more than 7 (P =
        // 2^(s coef - m + 8) <= 2^15 stays in F16 range), so the output is rarely rescaled.
        const float mxc = mx * coef;
        const bool up = mxc > m[hf] + 7.f;
        const float mn = up ? mxc : m[hf];
        const float mu = mn == -INFINITY ? 0.f : mn;
        al[hf] = up ? ex2(m[hf] - mu) : 1.f;
        resc |= up;
        m[hf] = mn;
        l[hf] *= al[hf];
        const float sh = 8.f - mu;
#pragma unroll
        for (int jn = 0; jn < TK / 8; ++jn) {
          S[4 * jn + 2 * hf] = ex2(fmaf(S[4 * jn + 2 * hf], coef, sh));
          S[4 * jn + 2 * hf + 1] = ex2(fmaf(S[4 * jn + 2 * hf + 1], coef, sh));
          l[hf] += S[4 * jn + 2 * hf] + S[4 * jn + 2 * hf + 1];
        }
      }
      if (__any_sync(FULL, resc)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) O[i] *= al[(i >> 1) & 1];
      }
      uint32_t pa[TK / 16][4];
#pragma unroll
      for (int kk = 0; kk < TK / 16; ++kk) {
        pa[kk][0] = f16pair(S[8 * kk], S[8 * kk + 1]);
        pa[kk][1] = f16pair(S[8 * kk + 2], S[8 * kk + 3]);
        pa[kk][2] = f16pair(S[8 * kk + 4], S[8 * kk + 5]);
        pa[kk][3] = f16pair(S[8 * kk + 6], S[8 * kk + 7]);
      }
      if (itp) p.prof[65536 + 8 * s + 2] = static_cast<long long>(gtimer());
      if (s + 1 < nbs) mb_wait(full(wg, static_cast<unsigned>(s + 1) % NS), (static_cast<unsigned>(s + 1) / NS) & 1);
      if (itp) p.prof[65536 + 8 * s + 3] = static_cast<long long>(gtimer());
      fence_async();  // tile s + 1's keys and F16 values (written by the producer) go to the wgmma
      if (itp) p.prof[65536 + 8 * s + 4] = static_cast<long long>(gtimer());
      if (kWsBar) bar_sync(1 + wg, 128);
      if (itp) p.prof[65536 + 8 * s + 5] = static_cast<long long>(gtimer());
      const uint32_t vds = sd + (((static_cast<unsigned>(s) % NS) * 2 * WST + WST) >> 4);
      wg_fence();
      qk(min(s + 1, nbs - 1));  // unconditional: the last one rereads tile s, unused
#pragma unroll
      for (int kk = 0; kk < TK / 16; ++kk)
        wgmma_pv16(O, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], desc_lo(vds + kk * (2048 >> 4)));
      wg_commit();
      if (itp) p.prof[65536 + 8 * s + 6] = static_cast<long long>(gtimer());
    }
    wg_wait0();
    fence_regs(O);
    fence_regs(S);
    if (prof) sstamp(p, 7);
  }

  // The warpgroup's state into its region: m[64], l[64], then O rows of WSR floats.
  if (warp < C::NC / 32) {
    bar_sync(1 + wg, 128);
    float* ws = reinterpret_cast<float*>(wbase);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
    float lv = l[hf];
    lv += __shfl_xor_sync(FULL, lv, 1);
    lv += __shfl_xor_sync(FULL, lv, 2);
    const int row = 16 * wl + 8 * hf + g;
    if (t == 0) {
      ws[row] = m[hf];
      ws[64 + row] = lv;
    }
    float* o = ws + 128 + row * WSR + 2 * t;
#pragma unroll
    for (int jn = 0; jn < 8; ++jn)
      *reinterpret_cast<float2*>(o + 8 * jn) = make_float2(O[4 * jn + 2 * hf], O[4 * jn + 2 * hf + 1]);
    }
  }
  __syncthreads();
  if (prof) sstamp(p, 8);

  // Row r's dims 4 dg .. 4 dg + 3 and 32 + 4 dg .. 32 + 4 dg + 3, merged over the warpgroups;
  // cs == 1: finished here, otherwise pushed to its owner: CTA r / QM (record rank * QM + r % QM; a
  // warp's rows go to one CTA), or with !kWBlk CTA r % cs (record rank * QM + r / cs).
  float* recv = reinterpret_cast<float*>(smem + C::OFF_RECV);
  auto finish = [&](int r, float lsum, const float (&o)[8]) {
    const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
    float a[8], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      a[k] = o[k] * inv;
      ss += a[k] * a[k];
    }
    const float rn = rsqrtf(sum8(ss) * (1.f / 64.f) + 1e-5f);
    if (r < R) {
      const int j = r >> 3, h = kh * 8 + (r & 7);
      const float* sgr = reinterpret_cast<const float*>(smem + C::OFF_SIG) + r * 64 + 4 * dg;
      const float4 g0 = *reinterpret_cast<const float4*>(sgr), g1 = *reinterpret_cast<const float4*>(sgr + 32);
      const float sg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
      uint32_t y[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) y[k] = bf16pair(a[2 * k] * rn * sg[2 * k], a[2 * k + 1] * rn * sg[2 * k + 1]);
      __nv_bfloat16* dst = p.out + (static_cast<size_t>(b) * L + j) * (p.Hq * 64) + h * 64 + 4 * dg;
      *reinterpret_cast<uint2*>(dst) = make_uint2(y[0], y[1]);
      *reinterpret_cast<uint2*>(dst + 32) = make_uint2(y[2], y[3]);
    }
  };
  if (cs > 1) asm volatile("barrier.cluster.wait;\n" ::: "memory");
  if (prof) sstamp(p, 9);
#pragma unroll 1
  for (int r0 = 0; r0 < R; r0 += TPP) {  // uniform
    const int r = r0 + qr;
    float M = -INFINITY, lsum = 0.f, o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    if (r < R) {  // branch-free, every load at once (a warpgroup without keys: m = -inf, l = 0, O = 0)
      float mw[NWG];
#pragma unroll
      for (int w = 0; w < NWG; ++w) {
        mw[w] = reinterpret_cast<const float*>(smem + w * C::WGB)[r];
        M = fmaxf(M, mw[w]);
      }
      const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
      for (int w = 0; w < NWG; ++w) {
        const float* wb = reinterpret_cast<const float*>(smem + w * C::WGB);
        const float f = ex2(mw[w] - Mu);
        lsum += f * wb[64 + r];
        const float4 u = *reinterpret_cast<const float4*>(wb + 128 + r * WSR + 4 * dg);
        const float4 v = *reinterpret_cast<const float4*>(wb + 128 + r * WSR + 32 + 4 * dg);
        o[0] += f * u.x;
        o[1] += f * u.y;
        o[2] += f * u.z;
        o[3] += f * u.w;
        o[4] += f * v.x;
        o[5] += f * v.y;
        o[6] += f * v.z;
        o[7] += f * v.w;
      }
    }
    if (cs == 1) {
      finish(r, lsum, o);
    } else if (r < R) {
      const int own = kWBlk ? r / QM : r % cs;
      float* lrec = recv + (rank * QM + (kWBlk ? r - own * QM : r / cs)) * WREC;
      if (own == rank) {  // its own rows: straight into the receive region
        if (dg == 0) *reinterpret_cast<float2*>(lrec) = make_float2(M, lsum);
        *reinterpret_cast<float4*>(lrec + 4 + 4 * dg) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(lrec + 36 + 4 * dg) = make_float4(o[4], o[5], o[6], o[7]);
      } else {
        const uint32_t rec = mapa_u32(smem_u32(lrec), own);
        const uint32_t rbar = mapa_u32(bar, own);
        if (dg == 0) st_async2(rec, M, lsum, rbar);
        st_async4(rec + 16 + 16 * dg, make_float4(o[0], o[1], o[2], o[3]), rbar);
        st_async4(rec + 144 + 16 * dg, make_float4(o[4], o[5], o[6], o[7]), rbar);
      }
    }
  }
  if (cs > 1) __syncthreads();  // the CTA's own rows are in its receive region
  if (prof) sstamp(p, 10);
  if (cs >= 8 && nown > 0) {
    // Many sources (bs): a warp per owned row q (row q cs + rank); half hs of the warp takes sources
    // hs, hs + 2, .. (all loads at once, predicated), lane c of the half dims 4 c .. 4 c + 3.
    mb_wait(bar, 0);
    if (prof) sstamp(p, 11);
    const int hs = lane >> 4, c = lane & 15;
#pragma unroll 1
    for (int q = warp; q < nown; q += NTH / 32) {  // uniform per warp
      const int r = kWBlk ? rank * QM + q : q * cs + rank;
      float mv[8], lv[8];
      float4 ov[8];
      float M = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int src = hs + 2 * i;
        const bool ok = src < cs;
        const float* rec = recv + (min(src, cs - 1) * QM + q) * WREC;
        const float mraw = lds_pred(rec, ok);
        mv[i] = ok ? mraw : -INFINITY;
        lv[i] = lds_pred(rec + 1, ok);
        ov[i] = lds_pred4(rec + 4 + 4 * c, ok);
        M = fmaxf(M, mv[i]);
      }
      const float4 sg = *reinterpret_cast<const float4*>(smem + C::OFF_SIG + (r * 64 + 4 * c) * 4);
      M = fmaxf(M, __shfl_xor_sync(FULL, M, 16));
      const float Mu = M == -INFINITY ? 0.f : M;
      float lsum = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float f = ex2(mv[i] - Mu);
        lsum += f * lv[i];
        o.x += f * ov[i].x;
        o.y += f * ov[i].y;
        o.z += f * ov[i].z;
        o.w += f * ov[i].w;
      }
      lsum += __shfl_xor_sync(FULL, lsum, 16);
      o.x += __shfl_xor_sync(FULL, o.x, 16);
      o.y += __shfl_xor_sync(FULL, o.y, 16);
      o.z += __shfl_xor_sync(FULL, o.z, 16);
      o.w += __shfl_xor_sync(FULL, o.w, 16);
      const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
      const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
      float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      ss += __shfl_xor_sync(FULL, ss, 4);
      ss += __shfl_xor_sync(FULL, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      if (hs == 0) {
        const int j = r >> 3, h = kh * 8 + (r & 7);
        *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(b) * L + j) * (p.Hq * 64) + h * 64 + 4 * c) =
            make_uint2(bf16pair(a0 * rn * sg.x, a1 * rn * sg.y), bf16pair(a2 * rn * sg.z, a3 * rn * sg.w));
      }
    }
  } else if (cs > 1 && nown > 0) {  // few sources: 8 threads per row, a loop over them
    mb_wait(bar, 0);
    if (prof) sstamp(p, 11);
#pragma unroll 1
    for (int q0 = 0; q0 < nown; q0 += TPP) {  // uniform
      const int q = q0 + qr;
      float M = -INFINITY, lsum = 0.f, o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = 0.f;
      if (q < nown) {  // branch-free as above
#pragma unroll 4
        for (int src = 0; src < cs; ++src) M = fmaxf(M, recv[(src * QM + q) * WREC]);
        const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll 4
        for (int src = 0; src < cs; ++src) {
          const float* rec = recv + (src * QM + q) * WREC;
          const float f = ex2(rec[0] - Mu);
          lsum += f * rec[1];
          const float4 u = *reinterpret_cast<const float4*>(rec + 4 + 4 * dg);
          const float4 v = *reinterpret_cast<const float4*>(rec + 36 + 4 * dg);
          o[0] += f * u.x;
          o[1] += f * u.y;
          o[2] += f * u.z;
          o[3] += f * u.w;
          o[4] += f * v.x;
          o[5] += f * v.y;
          o[6] += f * v.z;
          o[7] += f * v.w;
        }
      }
      finish(q < nown ? (kWBlk ? rank * QM + q : q * cs + rank) : R, lsum, o);
    }
  }
  if (prof) sstamp(p, 13);
}

template <int NWG, int NS, int TK, int LGD = 2>
static cudaError_t wslide_configure() {
  static bool done = false;
  if (done) return cudaSuccess;
  auto kern = wslide_kernel<NWG, NS, TK, LGD>;
  cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, WCfg<NWG, NS, TK>::SMEM);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (e != cudaSuccess) return e;
  done = true;
  return cudaSuccess;
}

template <int NWG, int NS, int TK, int LGD = 2>
static int launch_wslide(const Params& p, int groups, cudaStream_t stream) {
  cudaError_t e = wslide_configure<NWG, NS, TK, LGD>();
  if (e != cudaSuccess) return static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.sw_cs, groups, 1);
  cfg.blockDim = dim3(WCfg<NWG, NS, TK>::NTH, 1, 1);
  cfg.dynamicSmemBytes = WCfg<NWG, NS, TK>::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.sw_cs;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, wslide_kernel<NWG, NS, TK, LGD>, p));
}

template <int NWG, int NS, int TK, int LGD = 2>
static int wslide_max_clusters(int csize) {
  cudaError_t e = wslide_configure<NWG, NS, TK, LGD>();
  if (e != cudaSuccess) return -static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(csize, 32, 1);
  cfg.blockDim = dim3(WCfg<NWG, NS, TK>::NTH, 1, 1);
  cfg.dynamicSmemBytes = WCfg<NWG, NS, TK>::SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = csize;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, wslide_kernel<NWG, NS, TK, LGD>, &cfg);
  return e == cudaSuccess ? n : -static_cast<int>(e);
}


// ------------------------------------------------------------------------------------------
// Sliding mode, one request at q_len 8, page size 1 (v1k): a cluster of V1_CS CTAs per KV head
// holds its 64 rows (8 tokens x 8 query heads, row 8 * token + head). The window's keys [lo,
// seq + 8) split evenly over the cluster, at most V1_NP per CTA, and each of the CTA's V1_NWG
// warpgroups computes a V1_NW-key slice of its chunk in one pass: S = Q K^T by FP8 wgmma from
// shared memory, the softmax in registers, then O = P V by F16 wgmma (V converted once). The code
// runs once per call from a cold L2 and each warp's chain is latency bound, so the work is
// spread over many warps and kept short. The page-table entries load as soon as the length is
// in, and the chunk's rows are copied at once right after them (the queries are prepared
// meanwhile, RoPE from a per-token table). The 8 new keys are ordinary slots of the last chunks,
// copied from the prepared rows. Warpgroup 0 folds the others' states (same register layout,
// elementwise), stores the rows' states in owner order (row r belongs to CTA r % 16) and pushes
// each owner's 4 rows with one bulk copy; the owner merges its rows' 16 states.
constexpr int V1_CS = 16;                          // CTAs per KV head (one cluster)
constexpr int V1_NWG = 3;                          // warpgroups per CTA
constexpr int V1_NW = 48;                          // key slots per warpgroup (S columns)
constexpr int V1_NP = V1_NWG * V1_NW;              // key slots per CTA
constexpr int V1_NTH = 128 * V1_NWG;
constexpr int V1_REC = 66;                         // floats per row state: m, l, O[64]
constexpr int V1_DST = 4 * V1_REC * 4;             // bytes pushed to one owner: its 4 rows (its own stay here)
constexpr int V1_DSTP = V1_DST + 16;               // their stride in the outgoing buffer (banks)
constexpr int V1_OFF_KV = 0;                       // per slot a 128-byte line: K chunks 0-3, E4M3 V 4-7 (SW128)
constexpr int V1_OFF_V16 = V1_NP * 128;            // F16 V, a line per slot (SW128)
constexpr int V1_OFF_Q = 2 * V1_NP * 128;          // E4M3 queries: 64 lines, bytes 0-63 used (SW128)
constexpr int V1_OFF_RAW = V1_OFF_Q + 64 * 128;    // the token rows (bf16): 64 queries, 8 keys, 8 values
constexpr int V1_OFF_NEW = V1_OFF_RAW + 80 * 128;  // E4M3 new keys (8 x 64 bytes), then values
constexpr int V1_OFF_ROPE = V1_OFF_NEW + 1024;     // (cos, sin) of token j's pair i at 32 j + i
constexpr int V1_OFF_X = V1_OFF_ROPE + 8 * 32 * 8;  // warpgroups 1.. states: per warpgroup 9 float4 x 128 threads
constexpr int V1_OFF_ST = V1_OFF_X + (V1_NWG - 1) * 9 * 128 * 16;  // outgoing states, per owner
constexpr int V1_OFF_RECV = V1_OFF_ST + V1_CS * V1_DSTP;  // incoming states, per source CTA
constexpr int V1_OFF_SG = V1_OFF_RECV + V1_CS * V1_DST;  // warpgroup 0's gate sigmoids (a float2 per thread)
constexpr int V1_OFF_BAR = V1_OFF_SG + 128 * 8;
constexpr int V1_SMEM = V1_OFF_BAR + 16 + 1024;    // + slack to align to 1024 (SW128 atoms)
static_assert(V1_NW % 16 == 0 && V1_NW * 128 % 1024 == 0 && V1_OFF_Q % 1024 == 0 && V1_OFF_ST % 16 == 0 &&
              V1_OFF_RECV % 16 == 0 && V1_SMEM <= 232448, "layout");
static_assert(V1_NTH >= 320 && V1_NTH / 2 >= V1_NP, "one token-row task and at most two keys per lane quad");

// A bulk copy to a cluster CTA's shared memory, signalling its barrier; not waited for (bulk_wait_read).
__device__ __forceinline__ void bulk_issue(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      "cp.async.bulk.commit_group;\n" ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }

// D[64 x 48] (+)= A[64 x 32] B[48 x 32]^T, E4M3 from shared memory (K-major SW128 descriptors).
__device__ __forceinline__ void wgmma_qk48(float (&d)[24], uint64_t ad, uint64_t bd, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, "
      "%24, %25, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(ad), "l"(bd), "r"(acc));
}

__device__ __forceinline__ unsigned long long gtimer_after_i(int x) {
  unsigned long long t;
  asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %1, 2147483647;\n@q mov.u64 %0, 0;\n@!q mov.u64 %0, %%globaltimer;\n}\n" : "=l"(t) : "r"(x));
  return t;
}
// Debug: globaltimer read once x is computed (the read is predicated on it).
__device__ __forceinline__ unsigned long long gtimer_after(float x) {
  unsigned long long t;
  asm volatile("{\n.reg .pred q;\nsetp.eq.f32 q, %1, 0f7F7FFFFF;\n@q mov.u64 %0, 0;\n@!q mov.u64 %0, %%globaltimer;\n}\n" : "=l"(t) : "f"(x));
  return t;
}
// Debug stamps: the global timer, or the SM clock (clk).
__device__ __forceinline__ unsigned long long v1_stamp(bool clk) {
  if (clk) return static_cast<unsigned long long>(clock64());
  return gtimer();
}
__device__ __forceinline__ unsigned long long v1_stamp_after_i(bool clk, int x) {
  unsigned long long t;
  if (clk)
    asm volatile("{\n.reg .pred q;\nsetp.eq.s32 q, %1, 2147483647;\n@q mov.u64 %0, 0;\n@!q mov.u64 %0, %%clock64;\n}\n" : "=l"(t) : "r"(x));
  else
    t = gtimer_after_i(x);
  return t;
}
__device__ __forceinline__ unsigned long long v1_stamp_after(bool clk, float x) {
  unsigned long long t;
  if (clk)
    asm volatile("{\n.reg .pred q;\nsetp.eq.f32 q, %1, 0f7F7FFFFF;\n@q mov.u64 %0, 0;\n@!q mov.u64 %0, %%clock64;\n}\n" : "=l"(t) : "f"(x));
  else
    t = gtimer_after(x);
  return t;
}
__global__ void __launch_bounds__(V1_NTH, 1) v1k_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, lane = tid & 31, warp = wtid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank(), kh = blockIdx.y;
  const uint32_t sb = smem_u32(smem), bar = sb + V1_OFF_BAR;
  const bool prof = kProf && p.prof != nullptr && tid == ((p.sw_pd >> 8) & 511);  // debug: the stamping thread
  const bool clk = p.sw_pd & 64;  // debug: stamps in SM clocks
  unsigned long long tsr[16];  // debug: globaltimer stamps, written at the end (a fence would wait for stores)
#pragma unroll
  for (int k = 0; k < 16; ++k) tsr[k] = 0;
  if (prof) tsr[0] = v1_stamp(clk);
  // Every load that does not wait for the length goes out first: the token rows (thread t <
  // 320: row t / 4, its 32-byte quarter; row 64 + j is new key j, 72 + j new value j), the gate
  // values warpgroup 0 finishes with, the new rows' cache slots, the length, scales and RoPE
  // frequencies.
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64, row_bytes = p.Hkv * 64;
  const int r = tid >> 2, q4 = tid & 3;
  if (tid < 320) {
    const __nv_bfloat16* src = (r < 64 ? p.qkv + (r >> 3) * tokstride + (kh * 8 + (r & 7)) * 64
                                       : p.qkv + (r & 7) * tokstride + (p.Hq + ((r - 64) >> 3) * p.Hkv + kh) * 64) + 16 * q4;
    cp_async16z(sb + V1_OFF_RAW + r * 128 + q4 * 32, src);
    cp_async16z(sb + V1_OFF_RAW + r * 128 + q4 * 32 + 16, src + 8);
  }
  cp_commit();
  const int orow = rank + 16 * warp;  // the row warp `warp` of warpgroup 0 finishes (dims 2 lane, 2 lane + 1)
  const uint32_t gate = static_cast<uint32_t>(ldg_pred(
      reinterpret_cast<const int*>(p.qkv + (orow >> 3) * tokstride + (p.Hq + 2 * p.Hkv + kh * 8 + (orow & 7)) * 64) +
          lane, wg == 0));
  const long long crow = ldg64_pred(p.cache_loc + ((tid >> 2) & 7), rank == 0 && tid >= 128 && tid < 192);  // see the end
  const int seq = __ldg(p.seq_lens);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  float4 frq = make_float4(0.f, 0.f, 0.f, 0.f);  // the four RoPE table pairs of thread t < 64 (0 without RoPE)
  if (p.rope && tid < 64) frq = __ldg(reinterpret_cast<const float4*>(p.inv_freq) + (tid & 7));
  if (p.max_pages <= (1 << 18)) {  // the page-table row into L2 while the length is in flight (sl1's d1k)
    const int nl = (p.max_pages * 4 + 127) >> 7;
    const char* row = reinterpret_cast<const char*>(p.pt);
    for (int i = (kh * V1_CS + rank) * V1_NTH + tid; i < nl; i += p.Hkv * V1_CS * V1_NTH)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128 * i));
  }
  if (tid == 0) {
    mb_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    mb_expect_tx(bar, (V1_CS - 1) * V1_DST);
  }
  cl_arrive_relaxed();

  // The chunk [k0, k1) of the window's keys; those before kend are cached, and their page-table
  // entries load as soon as the length is in.
  const int win = p.window;
  const int lo = max(0, seq - win + 1), n = seq + 8 - lo;
  const int k0 = lo + ((rank * n) >> 4), k1 = lo + (((rank + 1) * n) >> 4);
  const int kend = min(k1, seq), nc = max(kend - k0, 0);
  // Four lanes per key (16 bytes of its K and V rows each), keys tid / 4 and tid / 4 + 96: a
  // copy instruction covers whole rows.
  const int ks = tid >> 2, q4k = tid & 3, ks2 = ks + V1_NTH / 4;
  const int ptv = ldg_pred(p.pt + k0 + ks, ks < nc);
  const int ptv2 = ldg_pred(p.pt + k0 + ks2, ks2 < nc && ks2 < V1_NP);
  if (prof) tsr[1] = v1_stamp(clk);
  if ((p.sw_pd & 4) && prof) tsr[15] = v1_stamp_after_i(clk, ptv);  // debug: when the page-table entry is in
  if (tid < 64) {  // the RoPE table: token tid / 8, pairs 4 (tid % 8) ..
    const float pos = static_cast<float>(seq + (tid >> 3));
    const float ang[4] = {__fmul_rn(pos, frq.x), __fmul_rn(pos, frq.y), __fmul_rn(pos, frq.z), __fmul_rn(pos, frq.w)};
    float sn[4], cn[4];
    sincos_rr4(ang, sn, cn);
    float4* rt = reinterpret_cast<float4*>(smem + V1_OFF_ROPE + 32 * tid);
    rt[0] = make_float4(cn[0], sn[0], cn[1], sn[1]);
    rt[1] = make_float4(cn[2], sn[2], cn[3], sn[3]);
  }
  if (prof) tsr[9] = v1_stamp_after_i(clk, ptv);

  // The chunk's cached rows, all at once, as soon as the page-table entries are in (before the
  // token rows: their copies land later than these entries).
  if (ks < nc) {
    const int sw = ks & 7;
    const long long off = static_cast<long long>(ptv) * row_bytes + kh * 64 + 16 * q4k;
    const uint32_t d = sb + V1_OFF_KV + ks * 128;
    cp_async16z(d + ((q4k ^ sw) << 4), p.kc + off);
    cp_async16z(d + (((4 + q4k) ^ sw) << 4), p.vc + off);
  }
  if (ks2 < nc && ks2 < V1_NP) {
    const int sw = ks2 & 7;
    const long long off = static_cast<long long>(ptv2) * row_bytes + kh * 64 + 16 * q4k;
    const uint32_t d = sb + V1_OFF_KV + ks2 * 128;
    cp_async16z(d + ((q4k ^ sw) << 4), p.kc + off);
    cp_async16z(d + (((4 + q4k) ^ sw) << 4), p.vc + off);
  }
  cp_commit();
  if (prof && !(p.sw_pd & 128)) tsr[3] = v1_stamp(clk);
  __syncthreads();  // the RoPE table

  // The token rows: RMSNorm (not the values), RoPE (queries and keys), E4M3; the new rows also
  // into the cache (rank 0). A row's four lanes are a quad, each on the quarter it loaded.
  cp_wait_group<1>();  // the token rows' group (the chunk's rows may still be in flight)
  if (prof) tsr[10] = v1_stamp(clk);
  if (tid < 320) {  // uniform per warp
    float x[16];
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + V1_OFF_RAW + r * 128 + q4 * 32), *reinterpret_cast<float(*)[8]>(x));
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + V1_OFF_RAW + r * 128 + q4 * 32 + 16),
                  *reinterpret_cast<float(*)[8]>(x + 8));
    const int j = r < 64 ? r >> 3 : r & 7;
    const bool val = r >= 72;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      s0 += x[k] * x[k];
      s1 += x[8 + k] * x[8 + k];
    }
    float ss = s0 + s1;
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    if (!val) {
      const float4* rt = reinterpret_cast<const float4*>(smem + V1_OFF_ROPE + 8 * (32 * j + 8 * q4));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 cs = rt[k];
        float e = x[4 * k] * rs, o = x[4 * k + 1] * rs;
        x[4 * k] = e * cs.x - o * cs.y;
        x[4 * k + 1] = e * cs.y + o * cs.x;
        e = x[4 * k + 2] * rs, o = x[4 * k + 3] * rs;
        x[4 * k + 2] = e * cs.z - o * cs.w;
        x[4 * k + 3] = e * cs.w + o * cs.z;
      }
    }
    const float is = r < 64 ? 1.f : __fdividef(1.f, val ? vsc : ksc);
    const uint4 v = make_uint4(e4m3x4(x[0] * is, x[1] * is, x[2] * is, x[3] * is),
                               e4m3x4(x[4] * is, x[5] * is, x[6] * is, x[7] * is),
                               e4m3x4(x[8] * is, x[9] * is, x[10] * is, x[11] * is),
                               e4m3x4(x[12] * is, x[13] * is, x[14] * is, x[15] * is));
    if (r < 64) {
      *reinterpret_cast<uint4*>(smem + V1_OFF_Q + r * 128 + ((q4 ^ (r & 7)) << 4)) = v;
    } else {
      *reinterpret_cast<uint4*>(smem + V1_OFF_NEW + (r - 64) * 64 + 16 * q4) = v;
    }
  }
  if (prof && !(p.sw_pd & 128)) tsr[2] = v1_stamp(clk);
  __syncthreads();  // the new rows
  // The slots past the cached keys: the new keys' rows, zeros past the chunk.
#pragma unroll 1
  for (int idx = tid + 8 * nc; idx < V1_NP * 8; idx += V1_NTH) {
    const int s = idx >> 3, c = idx & 7, key = k0 + s;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (key < k1) v = *reinterpret_cast<const uint4*>(smem + V1_OFF_NEW + (c >> 2) * 512 + (key - seq) * 64 + (c & 3) * 16);
    *reinterpret_cast<uint4*>(smem + V1_OFF_KV + s * 128 + ((c ^ (s & 7)) << 4)) = v;
  }
  cp_wait_all();
  fence_async();  // the rows go to the wgmma
  __syncthreads();
  if (prof) tsr[4] = v1_stamp(clk);

  // Warpgroup wg: S = Q K^T over its slots 48 wg .. (their values go to F16 during the softmax).
  const int s0w = V1_NW * wg;
  float S[V1_NW / 2];
  {
    const uint32_t qd = static_cast<uint32_t>(desc_sw128(sb + V1_OFF_Q));
    const uint32_t kd = static_cast<uint32_t>(desc_sw128(sb + V1_OFF_KV + s0w * 128));
    wg_fence();
    wgmma_qk48(S, desc_lo(qd), desc_lo(kd), 0);
    wgmma_qk48(S, desc_lo(qd + 2), desc_lo(kd + 2), 1);
    wg_commit();
  }
  if ((p.sw_pd & 128) && prof) tsr[15] = v1_stamp(clk);
  wg_wait0();
  fence_regs(S);
  if (prof) tsr[5] = v1_stamp_after(clk, S[0] + S[23]);

  // The softmax (log2 domain, P scaled by 2^8). Rows g, g + 8 are tokens 2 warp, 2 warp + 1;
  // token j sees keys [seq + j - win + 1, seq + j + 1) of the chunk (column c: key k0 + 48 wg + c).
  const float coef = p.coef * ksc;
  const int kw = k0 + s0w;
  float mrow[2], lrow[2];  // the rows' maxima; this thread's part of their sums (the quad adds them up at the end)
  // Most slices are whole for both tokens: then no masking (uniform per warp). The window's start
  // (token j: key seq + j - win + 1) lies within the first 8 keys of the chunk, if in it; the end
  // (key min(seq + j + 1, k1)) is mostly the chunk's, the same for both tokens. Both rows go
  // through each step together, so that their shuffles overlap.
  const int j0 = 2 * warp;
  if (max(seq + j0 - win + 2, kw) > kw) {
    const int clo0 = max(seq + j0 - win + 1, kw) - kw - 2 * t, clo1 = max(seq + j0 - win + 2, kw) - kw - 2 * t;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      if (e < clo0) S[e] = -INFINITY;
      if (e < clo1) S[2 + e] = -INFINITY;
    }
  }
  if (min(seq + j0 + 1, k1) < kw + V1_NW) {
    const int chi0 = min(seq + j0 + 1, k1) - kw - 2 * t, chi1 = min(seq + j0 + 2, k1) - kw - 2 * t;
    if (chi0 == chi1) {
#pragma unroll
      for (int jn = 0; jn < V1_NW / 8; ++jn)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          if (8 * jn + e >= chi0) {
            S[4 * jn + e] = -INFINITY;
            S[4 * jn + 2 + e] = -INFINITY;
          }
    } else {
#pragma unroll
      for (int jn = 0; jn < V1_NW / 8; ++jn)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * jn + e >= chi0) S[4 * jn + e] = -INFINITY;
          if (8 * jn + e >= chi1) S[4 * jn + 2 + e] = -INFINITY;
        }
    }
  }
  float mx[2];
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float a = fmaxf(S[2 * hf], S[2 * hf + 1]), b = fmaxf(S[4 + 2 * hf], S[4 + 2 * hf + 1]);
#pragma unroll
    for (int jn = 2; jn < V1_NW / 8; jn += 2) {
      a = fmaxf(a, fmaxf(S[4 * jn + 2 * hf], S[4 * jn + 2 * hf + 1]));
      b = fmaxf(b, fmaxf(S[4 * jn + 4 + 2 * hf], S[4 * jn + 4 + 2 * hf + 1]));
    }
    mx[hf] = fmaxf(a, b);
  }
  if ((p.sw_pd & 128) && prof) tsr[2] = v1_stamp_after(clk, mx[0] + mx[1]);
#pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
    const float x0 = __shfl_xor_sync(FULL, mx[0], m), x1 = __shfl_xor_sync(FULL, mx[1], m);
    mx[0] = fmaxf(mx[0], x0);
    mx[1] = fmaxf(mx[1], x1);
  }
  if ((p.sw_pd & 128) && prof) tsr[3] = v1_stamp_after(clk, mx[0] + mx[1]);
  // Meanwhile the slice's values to F16 (independent work for the gaps in the softmax chains).
#pragma unroll
  for (int it = 0; it < (V1_NW * 4 + 127) / 128; ++it) {
    const int idx = wtid + 128 * it;
    if (idx < V1_NW * 4) {
      const int s = s0w + (idx >> 2), c = idx & 3, sw = s & 7;
      const uint4 x = *reinterpret_cast<const uint4*>(smem + V1_OFF_KV + s * 128 + (((4 + c) ^ sw) << 4));
      uint32_t h[8];
      f8x4_f16(x.x, h[0], h[1]);
      f8x4_f16(x.y, h[2], h[3]);
      f8x4_f16(x.z, h[4], h[5]);
      f8x4_f16(x.w, h[6], h[7]);
      *reinterpret_cast<uint4*>(smem + V1_OFF_V16 + s * 128 + (((2 * c) ^ sw) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
      *reinterpret_cast<uint4*>(smem + V1_OFF_V16 + s * 128 + (((2 * c + 1) ^ sw) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const float mn = mx[hf] * coef, sh = 8.f - (mn == -INFINITY ? 0.f : mn);
    float la = 0.f, lb = 0.f;
#pragma unroll
    for (int jn = 0; jn < V1_NW / 8; ++jn) {
      float& s0 = S[4 * jn + 2 * hf];
      float& s1 = S[4 * jn + 2 * hf + 1];
      s0 = ex2(fmaf(s0, coef, sh));
      s1 = ex2(fmaf(s1, coef, sh));
      la += s0;
      lb += s1;
    }
    mrow[hf] = mn;
    lrow[hf] = la + lb;
  }
  if (prof) tsr[11] = v1_stamp_after(clk, lrow[1] + lrow[0]);
  uint32_t pa[V1_NW / 16][4];
#pragma unroll
  for (int kk = 0; kk < V1_NW / 16; ++kk) {
    pa[kk][0] = f16pair(S[8 * kk], S[8 * kk + 1]);
    pa[kk][1] = f16pair(S[8 * kk + 2], S[8 * kk + 3]);
    pa[kk][2] = f16pair(S[8 * kk + 4], S[8 * kk + 5]);
    pa[kk][3] = f16pair(S[8 * kk + 6], S[8 * kk + 7]);
  }
  fence_async();  // the F16 values go to the wgmma
  bar_sync(1 + wg, 128);  // the warpgroup's F16 values
  if (prof) tsr[14] = v1_stamp(clk);
  float O[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) O[i] = 0.f;
  {
    const uint32_t vd = static_cast<uint32_t>(desc_sw128(sb + V1_OFF_V16 + s0w * 128));
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < V1_NW / 16; ++kk) wgmma_pv16(O, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], desc_lo(vd + kk * 128));
    wg_commit();
    wg_wait0();
    fence_regs(O);
  }
  if (prof) tsr[6] = v1_stamp_after(clk, O[0] + O[31]);

  // Warpgroups 1.. hand their states to warpgroup 0 (thread wtid's elements, float4 k at k x 128 + wtid).
  float4* xs = reinterpret_cast<float4*>(smem + V1_OFF_X);
  if (wg > 0) {
    float4* x = xs + (wg - 1) * 9 * 128 + wtid;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[128 * k] = make_float4(O[4 * k], O[4 * k + 1], O[4 * k + 2], O[4 * k + 3]);
    x[128 * 8] = make_float4(mrow[0], mrow[1], lrow[0], lrow[1]);
  }
  float2* sgp = reinterpret_cast<float2*>(smem + V1_OFF_SG) + wtid;
  if (wg == 0)  // the gate's sigmoids, while the others finish (stored and loaded back after the
                // barrier wait: ptxas would otherwise sink them past it)
    *sgp = make_float2(__fdividef(1.f, 1.f + __expf(-__uint_as_float(gate << 16))),
                       __fdividef(1.f, 1.f + __expf(-__uint_as_float(gate & 0xffff0000u))));
  __syncthreads();
  if (wg > 0) {
    // Rank 0 writes the new rows into the cache last (warpgroup 1, thread 4 i + q: row i, quarter q),
    // so that no fence waits for these stores.
    if (rank == 0 && tid < 192) {
      const int rr = wtid >> 2, qq = wtid & 3;
      *reinterpret_cast<uint4*>((rr >= 8 ? p.vc : p.kc) + crow * row_bytes + kh * 64 + 16 * qq) =
          *reinterpret_cast<const uint4*>(smem + V1_OFF_NEW + rr * 64 + 16 * qq);
    }
    if (prof) {  // debug: a stamping thread of these warpgroups
      tsr[13] = v1_stamp(clk);
#pragma unroll
      for (int k = 0; k < 16; ++k) p.prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + k] = static_cast<long long>(tsr[k]);
    }
    return;
  }
  // Fold them (branch-free: a slice without keys has m = -inf, l = 0, O = 0), every load first, and
  // push the rows' states (row 16 warp + g + 8 hf belongs to CTA g + 8 hf, its row warp there) in two
  // waves, the token 2 warp rows' as soon as they are folded.
  float4 ml[V1_NWG - 1], u[V1_NWG - 1][8];
#pragma unroll
  for (int w = 0; w < V1_NWG - 1; ++w) {
    ml[w] = xs[(w * 9 + 8) * 128 + wtid];
#pragma unroll
    for (int k = 0; k < 8; ++k) u[w][k] = xs[(w * 9 + k) * 128 + wtid];
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float M = mrow[hf];
#pragma unroll
    for (int w = 0; w < V1_NWG - 1; ++w) M = fmaxf(M, hf ? ml[w].y : ml[w].x);
    const float Mu = M == -INFINITY ? 0.f : M;
    const float f0 = ex2(mrow[hf] - Mu);
    float f[V1_NWG - 1];
#pragma unroll
    for (int w = 0; w < V1_NWG - 1; ++w) f[w] = ex2((hf ? ml[w].y : ml[w].x) - Mu);
    float l = lrow[hf] * f0;
#pragma unroll
    for (int w = 0; w < V1_NWG - 1; ++w) l += f[w] * (hf ? ml[w].w : ml[w].z);
    l += __shfl_xor_sync(FULL, l, 1);
    l += __shfl_xor_sync(FULL, l, 2);
    const int ow = g + 8 * hf;  // (this CTA's own rows go straight to its incoming buffer)
    float* rec = reinterpret_cast<float*>(smem + (ow == rank ? V1_OFF_RECV + rank * V1_DST : V1_OFF_ST + ow * V1_DSTP)) + warp * V1_REC;
    if (t == 0) *reinterpret_cast<float2*>(rec) = make_float2(M, l);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float o0 = O[4 * k + 2 * hf] * f0, o1 = O[4 * k + 2 * hf + 1] * f0;
#pragma unroll
      for (int w = 0; w < V1_NWG - 1; ++w) {
        o0 += f[w] * (hf ? u[w][k].z : u[w][k].x);
        o1 += f[w] * (hf ? u[w][k].w : u[w][k].y);
      }
      *reinterpret_cast<float2*>(rec + 2 + 8 * k + 2 * t) = make_float2(o0, o1);
    }
    if (prof && hf == 1) tsr[12] = v1_stamp(clk);
    fence_async();  // the states go to the bulk copies
    if (hf == 0) asm volatile("barrier.cluster.wait;\n" ::: "memory");  // every owner's barrier is set up
    bar_sync(1, 128);
    // Lane i to CTA 8 hf + (rank + 1 + i) % 8 (not to itself): the CTAs' copies go to different owners at a time.
    const int ow2 = 8 * hf + ((rank + 1 + wtid) & 7);
    if (wtid < 8 && ow2 != rank)
      bulk_issue(mapa(sb + V1_OFF_RECV + rank * V1_DST, ow2), sb + V1_OFF_ST + ow2 * V1_DSTP, V1_DST, mapa(bar, ow2));
  }
  if (prof) tsr[7] = v1_stamp(clk);

  // Row orow's 16 states merged (branch-free, every load first), RMSNorm, the gate, bf16.
  if (wtid < 8) bulk_wait_read();  // this CTA's copies have read their states
  mb_wait(bar, 0);
  const float2 sg = *sgp;
  const float sg0 = sg.x, sg1 = sg.y;
  if (prof) tsr[8] = v1_stamp(clk);
  const float* rv = reinterpret_cast<const float*>(smem + V1_OFF_RECV) + warp * V1_REC;
  float ms[V1_CS], lw[V1_CS];
  float2 v[V1_CS];
#pragma unroll
  for (int s = 0; s < V1_CS; ++s) {
    const float* rec = rv + s * (V1_DST / 4);
    const float2 ml = *reinterpret_cast<const float2*>(rec);
    ms[s] = ml.x;
    lw[s] = ml.y;
    v[s] = *reinterpret_cast<const float2*>(rec + 2 + 2 * lane);
  }
  float M4[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) M4[k] = fmaxf(fmaxf(ms[k], ms[k + 4]), fmaxf(ms[k + 8], ms[k + 12]));
  const float M = fmaxf(fmaxf(M4[0], M4[1]), fmaxf(M4[2], M4[3]));
  const float Mu = M == -INFINITY ? 0.f : M;
  float lq[2] = {0.f, 0.f}, oq0[2] = {0.f, 0.f}, oq1[2] = {0.f, 0.f};
#pragma unroll
  for (int s = 0; s < V1_CS; ++s) {
    const float f = ex2(ms[s] - Mu);
    lq[s & 1] += f * lw[s];
    oq0[s & 1] += f * v[s].x;
    oq1[s & 1] += f * v[s].y;
  }
  const float lsum = lq[0] + lq[1], o0 = oq0[0] + oq0[1], o1 = oq1[0] + oq1[1];
  const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
  const float a0 = o0 * inv, a1 = o1 * inv;
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) ss += __shfl_xor_sync(FULL, ss, m);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  *reinterpret_cast<uint32_t*>(p.out + (orow >> 3) * (p.Hq * 64) + (kh * 8 + (orow & 7)) * 64 + 2 * lane) =
      bf16pair(a0 * rn * sg0, a1 * rn * sg1);
  if (prof) {
    tsr[13] = v1_stamp(clk);
#pragma unroll
    for (int k = 0; k < 16; ++k) p.prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + k] = static_cast<long long>(tsr[k]);
  }
}

static int launch_v1k(const Params& p, cudaStream_t stream) {
  static bool done = false;
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(v1k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, V1_SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaFuncSetAttribute(v1k_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return static_cast<int>(e);
    done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(V1_CS, p.Hkv, 1);
  cfg.blockDim = dim3(V1_NTH, 1, 1);
  cfg.dynamicSmemBytes = V1_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = V1_CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, v1k_kernel, p));
}

// Sliding mode, q_len 1, a few requests (d1k): a cluster of D1_CS CTAs per (request, KV head)
// holds its 8 rows (query heads). The window's keys [lo, seq + 1) split evenly over the cluster,
// at most D1_NP per CTA. The code runs once per call from a cold L2, so each step is a latency
// chain: the request's page-table row is prefetched into L2 while seq is in flight (a few requests),
// the rows are copied at once as soon as their page-table entries are in, K and V in
// separate groups (S starts once K is in). Warp w computes S^T = K Q^T for slots 16 w .. by F16
// mma.sync (K from E4M3 in registers, the k order permuted so that ldmatrix gives each thread
// its four bytes) and P with its own row maxima (F16, to shared memory). After one barrier,
// warps 0-3 compute O = P V for 16 dims each over the chunk (V's bytes by ldmatrix .trans, two
// keys of one dim per F16 pair) with each k-step's P rescaled by 2^(m_warp - m_CTA), and warp 4
// the row sums as P times ones. The states go to their owners (row h to CTA h) straight from
// registers by st.async, each row's CTA maximum ahead of them (the owner's warp 5 has the merge
// factors ready when the states land); the owner merges the 16 states (a lane per half of the
// sources and four dims), then the RMSNorm and the gate.
constexpr int D1_CS = 16;                             // CTAs per (request, KV head): one cluster
constexpr int D1_NP = 128;                            // key slots per CTA
constexpr int D1_NTH = 256;
constexpr int D1_PTPF = 1 << 18;                      // page-table entries (all requests) prefetched whole
constexpr int D1_REC = 68;                            // floats per row state: m, l, two pad, O[64]
constexpr int D1_DST = D1_REC * 4;                    // an owner's record per source CTA
constexpr int D1_PUSH = 8 + 256;                      // bytes one CTA pushes to an owner: m, l, O[64]
constexpr int D1_PS = 272;                            // bytes per head of P (F16 [head][slot])
constexpr int D1_QS = 144;                            // bytes per head of the F16 queries
constexpr int D1_OFF_KV = 0;                          // per slot a 128-byte line: K chunks 0-3, V 4-7 (SW128)
constexpr int D1_OFF_RAW = D1_NP * 128;               // token rows (bf16): 8 queries, the new key, value
constexpr int D1_OFF_ROPE = D1_OFF_RAW + 10 * 128;    // (cos, sin) of pair i at 8 i
constexpr int D1_OFF_Q = D1_OFF_ROPE + 32 * 8;        // F16 queries, dim 16 kk + 4 t + j at 16 t + 4 kk + j
constexpr int D1_OFF_NEW = D1_OFF_Q + 8 * D1_QS;      // E4M3 new key (64 bytes), then value
constexpr int D1_OFF_MX = D1_OFF_NEW + 128;           // the warps' row maxima [head][warp] (exponent units)
constexpr int D1_OFF_P = D1_OFF_MX + 256;
constexpr int D1_OFF_RECV = D1_OFF_P + 8 * D1_PS;     // incoming states, per source CTA
constexpr int D1_OFF_BAR = D1_OFF_RECV + D1_CS * D1_DST;  // the states' barrier, then the maxima's
constexpr int D1_OFF_EM = D1_OFF_BAR + 16;              // the sources' row maxima, sent early
constexpr int D1_OFF_F = D1_OFF_EM + 4 * D1_CS;          // the sources' merge factors 2^(m_i - M)
constexpr int D1_OFF_SG = D1_OFF_F + 4 * D1_CS;          // the owner's gate sigmoids, 64 floats
constexpr int D1_SMEM = D1_OFF_SG + 256;
static_assert(D1_OFF_Q % 16 == 0 && D1_OFF_P % 16 == 0 && D1_OFF_RECV % 16 == 0 &&
              D1_NP == 16 * (D1_NTH / 32) && D1_NTH / 2 >= D1_NP, "layout");

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void ldsm4tr(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// Debug (MUSE_D1EXIT builds): p.sw_pd == k ends the kernel at phase k once v is in.
#ifdef MUSE_D1EXIT
#define D1_EXIT(k, v)                                                     \
  if ((p.sw_pd & 15) == (k)) {                                            \
    if ((v) == 0x7fffffff) p.out[0] = __float2bfloat16(0.f);             \
    return;                                                               \
  }
#else
#define D1_EXIT(k, v)
#endif
// Debug: stamp slot once x is computed (SM clock; the read is predicated on x).
__device__ __forceinline__ void sstamp_v(const Params& p, int slot, float x) {
  if (kProf && p.prof != nullptr) {
    long long c;
    asm volatile("{\n.reg .pred q;\nsetp.eq.f32 q, %1, 0f7F7FFFFF;\n@q mov.u64 %0, 0;\n@!q mov.u64 %0, %%clock64;\n}\n"
                 : "=l"(c) : "f"(x));
    p.prof[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 16 + slot] = c;
  }
}
__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__global__ void __launch_bounds__(D1_NTH, 1) d1k_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank(), kh = blockIdx.y, b = blockIdx.z;
  const uint32_t sb = smem_u32(smem), bar = sb + D1_OFF_BAR;
  const bool prof = kProf && p.prof != nullptr && tid == 0;
  if (prof) sstamp(p, 0);
  const int seq = ldg_pin(p.seq_lens + b);  // the root of the dependent chain: first
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64, row_bytes = p.Hkv * 64;
  const __nv_bfloat16* tok = p.qkv + static_cast<size_t>(b) * tokstride;
  if (tid < 80) {
    const int r = tid >> 3, hr = r < 8 ? kh * 8 + r : p.Hq + (r - 8) * p.Hkv + kh;
    cp_async16z(sb + D1_OFF_RAW + tid * 16, tok + hr * 64 + 8 * (tid & 7));
  }
  cp_commit();
  const bool owner = rank < 8;  // CTA h finishes row (query head) h; its warp 0 lane l: dims 4 (l % 16) ..
  const long long gate = ldg64_pred(
      reinterpret_cast<const long long*>(tok + (p.Hq + 2 * p.Hkv + kh * 8 + (rank & 7)) * 64) + (lane & 15),
      owner && warp == 0);
  const long long crow = ldg64_pred(p.cache_loc + b, rank == 0 && warp == 4);
  float4 frq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (p.rope && tid < 8) frq = __ldg(reinterpret_cast<const float4*>(p.inv_freq) + tid);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  if (p.B * p.max_pages <= D1_PTPF) {  // the request's page-table row into L2 while seq is in flight
    const int nl = (p.max_pages * 4 + 127) >> 7;
    const char* row = reinterpret_cast<const char*>(p.pt + static_cast<size_t>(b) * p.max_pages);
    for (int i = (kh * D1_CS + rank) * D1_NTH + tid; i < nl; i += p.Hkv * D1_CS * D1_NTH)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128 * i));
  }
  D1_EXIT(2, seq)
  if (tid == 0 && owner) {
    mb_init(bar, 2);  // this arrival with the states' bytes, and warp 5's once the factors are in
    mb_init(bar + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    mb_expect_tx(bar, D1_CS * D1_PUSH);
    mb_expect_tx(bar + 8, D1_CS * 4);
  }
  cl_arrive_relaxed();

  const int lo = max(0, seq - p.window + 1), n = seq + 1 - lo;
  const int k0 = lo + rank * n / D1_CS, k1 = lo + (rank + 1) * n / D1_CS;
  const int nk = k1 - k0, nc = max(min(k1, seq) - k0, 0);
  // Warp w copies its QK slots 16 w ..: lane (i, c) chunk c of slots 16 w + i, + 8 (a row per
  // four lanes, eight rows per instruction).
  const int ks = 16 * warp + (lane >> 2), cc = lane & 3, key = k0 + ks;
  const int* ptb = p.pt + static_cast<size_t>(b) * p.max_pages;
  const int ptv0 = ldg_pred(ptb + (key >> p.page_shift), ks < nc);
  const int ptv1 = ldg_pred(ptb + ((key + 8) >> p.page_shift), ks + 8 < nc);
  if (prof) sstamp(p, 1);
  D1_EXIT(3, ptv0 + ptv1)
  if (tid < 8) {
    const float pos = static_cast<float>(seq);
    const float ang[4] = {__fmul_rn(pos, frq.x), __fmul_rn(pos, frq.y), __fmul_rn(pos, frq.z), __fmul_rn(pos, frq.w)};
    float sn[4], cn[4];
    sincos_rr4(ang, sn, cn);
    float4* rt = reinterpret_cast<float4*>(smem + D1_OFF_ROPE + 32 * tid);
    rt[0] = make_float4(cn[0], sn[0], cn[1], sn[1]);
    rt[1] = make_float4(cn[2], sn[2], cn[3], sn[3]);
  }
#pragma unroll 1
  for (int idx = tid + 8 * nk; idx < D1_NP * 8; idx += D1_NTH)
    *reinterpret_cast<uint4*>(smem + D1_OFF_KV + idx * 16) = make_uint4(0u, 0u, 0u, 0u);
  {  // the chunk's cached rows: K (one group), then V (the next); slots s and s + 8 share s & 7
    const int sw = ks & 7;
    const long long off0 = ((static_cast<long long>(ptv0) << p.page_shift) + (key & (p.page - 1))) * row_bytes + kh * 64 + 16 * cc;
    const long long off1 = ((static_cast<long long>(ptv1) << p.page_shift) + ((key + 8) & (p.page - 1))) * row_bytes + kh * 64 + 16 * cc;
    const uint32_t d = sb + D1_OFF_KV + ks * 128;
    if (ks < nc) cp_async16z(d + ((cc ^ sw) << 4), p.kc + off0);
    if (ks + 8 < nc) cp_async16z(d + 8 * 128 + ((cc ^ sw) << 4), p.kc + off1);
    cp_commit();
    if (ks < nc) cp_async16z(d + (((4 + cc) ^ sw) << 4), p.vc + off0);
    if (ks + 8 < nc) cp_async16z(d + 8 * 128 + (((4 + cc) ^ sw) << 4), p.vc + off1);
    cp_commit();
  }
  if (prof) sstamp(p, 2);
  __syncthreads();  // the RoPE table

  cp_wait_group<2>();  // the token rows
  if (warp < 2) {
    const int r = tid >> 2, q4 = tid & 3;
    float x[16];
    const uint8_t* src = smem + D1_OFF_RAW + min(r, 9) * 128 + q4 * 32;
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(src), *reinterpret_cast<float(*)[8]>(x));
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(src + 16), *reinterpret_cast<float(*)[8]>(x + 8));
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    const float rs = r == 9 ? 1.f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    if (r < 9) {
      const float4* rt = reinterpret_cast<const float4*>(smem + D1_OFF_ROPE + 64 * q4);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 cs = rt[k];
        float e = x[4 * k] * rs, o = x[4 * k + 1] * rs;
        x[4 * k] = e * cs.x - o * cs.y;
        x[4 * k + 1] = e * cs.y + o * cs.x;
        e = x[4 * k + 2] * rs, o = x[4 * k + 3] * rs;
        x[4 * k + 2] = e * cs.z - o * cs.w;
        x[4 * k + 3] = e * cs.w + o * cs.z;
      }
    }
    if (r < 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        *reinterpret_cast<uint2*>(smem + D1_OFF_Q + r * D1_QS + (16 * k + 4 * q4) * 2) =
            make_uint2(f16pair(x[4 * k], x[4 * k + 1]), f16pair(x[4 * k + 2], x[4 * k + 3]));
    } else if (r < 10) {
      // x / scale correctly rounded, as the reference's: a power-of-two scale (1 on the scored
      // shapes) is a multiplication by its exact reciprocal; any other takes the IEEE divisions,
      // behind a branch (QDiv's select computed both: ~0.2 us).
      const QDiv dv(r == 9 ? vsc : ksc);
      if (dv.p2) {
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] *= dv.rc;
      } else {
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k] = x[k] / dv.sc;
      }
      const uint4 v = make_uint4(e4m3x4(x[0], x[1], x[2], x[3]), e4m3x4(x[4], x[5], x[6], x[7]),
                                 e4m3x4(x[8], x[9], x[10], x[11]), e4m3x4(x[12], x[13], x[14], x[15]));
      *reinterpret_cast<uint4*>(smem + D1_OFF_NEW + (r - 8) * 64 + 16 * q4) = v;
      const int sn = seq - k0;
      if (sn >= 0 && sn < nk)
        *reinterpret_cast<uint4*>(smem + D1_OFF_KV + sn * 128 + (((4 * (r - 8) + q4) ^ (sn & 7)) << 4)) = v;
    }
  }
  if (prof) sstamp(p, 3);
  __syncthreads();  // the queries, the new key's slot, the zeroed slots
  asm volatile("barrier.cluster.wait;\n" ::: "memory");  // every owner's barrier is set up (long since)
  const uint4 q0 = *reinterpret_cast<const uint4*>(smem + D1_OFF_Q + g * D1_QS + 32 * t);
  const uint4 q1 = *reinterpret_cast<const uint4*>(smem + D1_OFF_Q + g * D1_QS + 32 * t + 16);
  cp_wait_group<1>();  // K of this warp's slots (V may still be in flight)
  __syncwarp();
  if (prof) sstamp(p, 4);
  D1_EXIT(4, tid)
#ifdef MUSE_D1EXIT
  if ((p.sw_pd & 15) == 12) {  // debug: V in
    cp_wait_group<0>();
    return;
  }
#endif

  // S^T = K Q^T over slots 16 warp ..: rows g, g + 8 of the m16 tile are slots 16 warp + g, + 8;
  // column n is head n; k-step kk takes dims 16 kk .. with thread t's k 2t, 2t+1, 2t+8, 2t+9 as
  // dims 16 kk + 4 t .. + 3 (one ldmatrix row of 16 E4M3 bytes gives each thread four). Two
  // accumulator chains. Then P (scaled by 2^8: F16 keeps the small ones) with this warp's row
  // maxima mw (exponent units; the PV warps rescale).
  float* mx = reinterpret_cast<float*>(smem + D1_OFF_MX);
  const float coef = p.coef * ksc;
  {
    float S0[4] = {0.f, 0.f, 0.f, 0.f}, S1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t qb[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const int s = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t r[4];
      ldsm4(sb + D1_OFF_KV + s * 128 + (((2 * kp + (lane >> 4)) ^ (s & 7)) << 4), r);
      uint32_t a0, a1, a2, a3;
      f8x4_f16(r[0], a0, a2);
      f8x4_f16(r[1], a1, a3);
      mma16(S0, a0, a1, a2, a3, qb[4 * kp], qb[4 * kp + 1]);
      f8x4_f16(r[2], a0, a2);
      f8x4_f16(r[3], a1, a3);
      mma16(S1, a0, a1, a2, a3, qb[4 * kp + 2], qb[4 * kp + 3]);
    }
    float S[4] = {S0[0] + S1[0], S0[1] + S1[1], S0[2] + S1[2], S0[3] + S1[3]};
    const int sA = 16 * warp + g, sB = sA + 8;
    if (sA >= nk) S[0] = S[1] = -INFINITY;
    if (sB >= nk) S[2] = S[3] = -INFINITY;
    float m0 = fmaxf(S[0], S[2]), m1 = fmaxf(S[1], S[3]);  // heads 2t, 2t + 1
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, o));
      m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, o));
    }
    const float mc0 = m0 * coef, mc1 = m1 * coef;
    if (g == 0) {
      mx[16 * t + warp] = mc0;
      mx[16 * t + 8 + warp] = mc1;
    }
    const float sh0 = 8.f - (mc0 == -INFINITY ? 0.f : mc0), sh1 = 8.f - (mc1 == -INFINITY ? 0.f : mc1);
    __half* P = reinterpret_cast<__half*>(smem + D1_OFF_P);
    P[(2 * t) * (D1_PS / 2) + sA] = __float2half_rn(ex2(fmaf(S[0], coef, sh0)));
    P[(2 * t + 1) * (D1_PS / 2) + sA] = __float2half_rn(ex2(fmaf(S[1], coef, sh1)));
    P[(2 * t) * (D1_PS / 2) + sB] = __float2half_rn(ex2(fmaf(S[2], coef, sh0)));
    P[(2 * t + 1) * (D1_PS / 2) + sB] = __float2half_rn(ex2(fmaf(S[3], coef, sh1)));
  }
  if (prof) sstamp(p, 5);
  D1_EXIT(5, tid)
  cp_wait_group<0>();  // V
  __syncthreads();     // P, the warps' maxima, V
  if (prof) sstamp(p, 6);
  D1_EXIT(6, tid)
  if (warp > 4) {
    if (owner && warp == 5) {  // the merge factors, while the states are being computed
      mb_wait(bar + 8, 0);
      const float m = lane < D1_CS ? reinterpret_cast<const float*>(smem + D1_OFF_EM)[lane] : -INFINITY;
      float M = m;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) M = fmaxf(M, __shfl_xor_sync(FULL, M, o));
      if (lane < D1_CS) reinterpret_cast<float*>(smem + D1_OFF_F)[lane] = ex2(m - (M == -INFINITY ? 0.f : M));
      __syncwarp();
      if (lane == 0) mb_arrive(bar);
    }
    return;
  }

  // O = P V (warps 0-3) or l = P 1 (warp 4), P of k-step j (QK warp j's slots) scaled by
  // 2^(mw_j - M) for row g, M the CTA's maximum. Every fragment load first. Warp w < 4 takes dims
  // 16 w ..: A = P (rows g: head g; rows g + 8 zero), B = V with the even n-tile on dims 16 w + 2 n,
  // the odd one on 16 w + 2 n + 1. An ldmatrix .trans of V's bytes as b16 gives thread (g, t) keys
  // 2t, 2t + 1 of dims 16 w + 2 g, + 1; a byte permute pairs each dim's two keys. Four
  // accumulator chains per n-tile.
  {
    uint32_t pa[4][4], vb[4][4];
#pragma unroll
    for (int jp = 0; jp < D1_NP / 32; ++jp)
      ldsm4(sb + D1_OFF_P + (lane & 7) * D1_PS + (32 * jp + 8 * (lane >> 3)) * 2, pa[jp]);
    if (warp < 4) {
      const int sl = (lane & 7) + 8 * ((lane >> 3) & 1) + 16 * (lane >> 4);
#pragma unroll
      for (int jp = 0; jp < D1_NP / 32; ++jp) {
        const int s = 32 * jp + sl;
        ldsm4tr(sb + D1_OFF_KV + s * 128 + (((4 + warp) ^ (s & 7)) << 4), vb[jp]);
      }
    }
    const float4 ma = *reinterpret_cast<const float4*>(mx + 8 * g);
    const float4 mb = *reinterpret_cast<const float4*>(mx + 8 * g + 4);
    const float mw[8] = {ma.x, ma.y, ma.z, ma.w, mb.x, mb.y, mb.z, mb.w};
    const float M = fmaxf(fmaxf(fmaxf(mw[0], mw[1]), fmaxf(mw[2], mw[3])), fmaxf(fmaxf(mw[4], mw[5]), fmaxf(mw[6], mw[7])));
    const float Mu = M == -INFINITY ? 0.f : M;
    if (warp == 4 && t == 0)  // row g's maximum to its owner now: the factors are ready before the states
      st_async1(mapa_u32(sb + D1_OFF_EM + rank * 4, g), M, mapa_u32(bar + 8, g));

    uint32_t cj[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float c = ex2(mw[j] - Mu);
      cj[j] = f16pair(c, c);
    }
    if (prof) sstamp_v(p, 9, __uint_as_float(cj[0] ^ cj[7]));
    D1_EXIT(7, static_cast<int>(cj[0] ^ cj[7]))
#pragma unroll
    for (int jp = 0; jp < D1_NP / 32; ++jp)
#pragma unroll
      for (int e = 0; e < 4; ++e) pa[jp][e] = hmul2_u32(pa[jp][e], cj[2 * jp + (e >> 1)]);
    float ae[4][4], ao[4][4];  // even / odd dims (warp 4: l), k-step j into chain j % 4
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) ae[c][i] = ao[c][i] = 0.f;
    if (warp == 4) {
      const uint32_t ones = 0x3C003C00u;
#pragma unroll
      for (int jp = 0; jp < D1_NP / 32; ++jp) {
        mma16(ae[(2 * jp) & 3], pa[jp][0], 0u, pa[jp][1], 0u, ones, ones);
        mma16(ae[(2 * jp + 1) & 3], pa[jp][2], 0u, pa[jp][3], 0u, ones, ones);
      }
    } else {
#pragma unroll
      for (int jp = 0; jp < D1_NP / 32; ++jp)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t be0, bo0, be1, bo1;
          f8x4_f16(prmt(vb[jp][2 * e], vb[jp][2 * e], 0x3120u), be0, bo0);
          f8x4_f16(prmt(vb[jp][2 * e + 1], vb[jp][2 * e + 1], 0x3120u), be1, bo1);
          mma16(ae[(2 * jp + e) & 3], pa[jp][2 * e], 0u, pa[jp][2 * e + 1], 0u, be0, be1);
          mma16(ao[(2 * jp + e) & 3], pa[jp][2 * e], 0u, pa[jp][2 * e + 1], 0u, bo0, bo1);
        }
    }
    if (prof) sstamp_v(p, 7, ae[0][0] + ao[3][1]);
    D1_EXIT(9, __float_as_int(ae[0][0] + ao[3][1] + ae[3][1]))
    // To owner g: (m, l) from warp 4, row g's dims 16 w + 4 t .. + 3 from warp w < 4.
    const uint32_t rec = mapa_u32(sb + D1_OFF_RECV + rank * D1_DST, g), rbar = mapa_u32(bar, g);
    const float e0 = (ae[0][0] + ae[1][0]) + (ae[2][0] + ae[3][0]), e1 = (ae[0][1] + ae[1][1]) + (ae[2][1] + ae[3][1]);
    if (warp == 4) {
      if (t == 0) st_async2(rec, M, e0, rbar);
    } else {
      const float d0 = (ao[0][0] + ao[1][0]) + (ao[2][0] + ao[3][0]), d1 = (ao[0][1] + ao[1][1]) + (ao[2][1] + ao[3][1]);
      st_async4(rec + (4 + 16 * warp + 4 * t) * 4, make_float4(e0, d0, e1, d1), rbar);
    }
  }
  if (prof) sstamp(p, 11);
  if (rank == 0 && warp == 4 && lane < 8)  // the new key and value into the cache, last
    *reinterpret_cast<uint4*>((lane < 4 ? p.kc : p.vc) + crow * row_bytes + kh * 64 + 16 * (lane & 3)) =
        *reinterpret_cast<const uint4*>(smem + D1_OFF_NEW + 16 * lane);
  if (!owner || warp != 0) return;

  // Row rank's 16 states merged: lane (h, q) takes sources 8 h .. 8 h + 7, dims 4 q .. 4 q + 3.
  const int hs = lane >> 4, dq = lane & 15;
  float sg[4];
  {
    const uint32_t g01 = static_cast<uint32_t>(gate), g23 = static_cast<uint32_t>(gate >> 32);
    const float gv[4] = {__uint_as_float(g01 << 16), __uint_as_float(g01 & 0xffff0000u), __uint_as_float(g23 << 16),
                         __uint_as_float(g23 & 0xffff0000u)};
#pragma unroll
    for (int k = 0; k < 4; ++k) sg[k] = __fdividef(1.f, 1.f + __expf(-gv[k]));
  }
  // Parked in shared memory: computed before the wait (ptxas sinks register values to their use).
  if (hs == 0) *reinterpret_cast<float4*>(smem + D1_OFF_SG + 16 * dq) = make_float4(sg[0], sg[1], sg[2], sg[3]);
  mb_wait(bar, 0);
  if (prof) sstamp(p, 10);
  D1_EXIT(8, tid)
#ifdef MUSE_D1EXIT
  if ((p.sw_pd & 15) == 10) {  // debug: the output store alone
    if (hs == 0)
      *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(b) * p.Hq + kh * 8 + rank) * 64 + 4 * dq) =
          make_uint2(bf16pair(sg[0], sg[1]), bf16pair(sg[2], sg[3]));
    return;
  }
#endif
  const float* rv = reinterpret_cast<const float*>(smem + D1_OFF_RECV) + 8 * hs * D1_REC;
  float2 ml[8];
  float4 ov[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ml[i] = *reinterpret_cast<const float2*>(rv + i * D1_REC);
    ov[i] = *reinterpret_cast<const float4*>(rv + i * D1_REC + 4 + 4 * dq);
  }
  if (prof) sstamp_v(p, 12, ov[7].w + ml[7].y + ov[0].x);
  D1_EXIT(13, __float_as_int(ov[7].w + ml[7].y + ov[0].x))
  const float4 sgv = *reinterpret_cast<const float4*>(smem + D1_OFF_SG + 16 * dq);
  const float4 fa = *reinterpret_cast<const float4*>(smem + D1_OFF_F + 32 * hs);
  const float4 fb = *reinterpret_cast<const float4*>(smem + D1_OFF_F + 32 * hs + 16);
  const float fs[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
  float l = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float f = fs[i];
    l += f * ml[i].y;
    o[0] += f * ov[i].x;
    o[1] += f * ov[i].y;
    o[2] += f * ov[i].z;
    o[3] += f * ov[i].w;
  }
  l += __shfl_xor_sync(FULL, l, 16);
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] += __shfl_xor_sync(FULL, o[k], 16);
  if (prof) sstamp_v(p, 14, o[3] + l);
  D1_EXIT(14, __float_as_int(o[3] + l + o[0]))
  // RMSNorm of o / l: the squares' sum on o (the reciprocal meanwhile), scaled by (vsc / l)^2.
  const float inv = l > 0.f ? __fdividef(vsc, l) : 0.f;
  float ss = (o[0] * o[0] + o[1] * o[1]) + (o[2] * o[2] + o[3] * o[3]);
#pragma unroll
  for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULL, ss, m);
  const float rn = rsqrtf(ss * (inv * inv) * (1.f / 64.f) + 1e-5f) * inv;
  D1_EXIT(15, __float_as_int(rn))
  if (prof) sstamp_v(p, 15, rn);
  if (hs == 0)
    *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(b) * p.Hq + kh * 8 + (rank & 7)) * 64 + 4 * dq) =
        make_uint2(bf16pair(o[0] * rn * sgv.x, o[1] * rn * sgv.y), bf16pair(o[2] * rn * sgv.z, o[3] * rn * sgv.w));
  if (prof) sstamp(p, 13);
}

static int launch_d1k(const Params& p, int B, cudaStream_t stream) {
  static bool done = false;
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(d1k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, D1_SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    e = cudaFuncSetAttribute(d1k_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return static_cast<int>(e);
    done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(D1_CS, p.Hkv, B);
  cfg.blockDim = dim3(D1_NTH, 1, 1);
  cfg.dynamicSmemBytes = D1_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = D1_CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, d1k_kernel, p));
}

// Clusters of d1k_kernel the GPU holds at once.
static int d1k_max_clusters() {
  cudaError_t e = cudaFuncSetAttribute(d1k_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (e != cudaSuccess) return -static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(D1_CS, 32, 1);
  cfg.blockDim = dim3(D1_NTH, 1, 1);
  cfg.dynamicSmemBytes = D1_SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = D1_CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, d1k_kernel, &cfg);
  return e == cudaSuccess ? n : -static_cast<int>(e);
}

// v1f: a bulk copy to a cluster CTA's shared memory, signalling its barrier; not waited for.
__device__ __forceinline__ void v1f_bulk(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      "cp.async.bulk.commit_group;\n" ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void v1f_bulk_wait() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }

// ------------------------------------------------------------------------------------------
// Full attention, one request at q_len 8, page size 1 (v1f): F_NCL clusters of F_CS CTAs per KV
// head. CTA u = F_CS c + rank (cluster c) of head kh holds keys [n u / F_U, n (u + 1) / F_U) of
// the n = seq + 8. Its 64 rows (8 tokens x 8 query heads, row 8 token + head) stream over them in
// 96-key chunks, CTA chunk g to warpgroup g % 3: S = Q K^T by FP8 wgmma from shared memory, the
// online softmax in registers, O += P V by F16 wgmma (values converted per chunk). A warpgroup's
// two warp pairs copy its alternate chunks, two ahead, so that a pair fences only when its own
// chunk is in. Warpgroup 0 folds the warpgroups' states and sends them to the cluster's owners
// (row r: CTA r % 8) in two staggered bulk waves; each owner merges its 8 rows over the cluster
// into global memory, and the last of the head's F_NCL owners of those rows merges those, then
// RMSNorm, the gate, bf16.
constexpr int F_CS = 8, F_NCL = 7, F_U = F_CS * F_NCL;
constexpr int F_NWG = 3, F_NW = 96, F_NBUF = 4, F_NTH = 128 * F_NWG;
constexpr int F_PTMAX = 2048;                    // page-table entries per CTA
constexpr int F_REC = 66;                        // floats per row state: m, l, O[64]
constexpr int F_WAVE = 4 * F_REC * 4;            // bytes per (source, owner, wave): 4 rows
constexpr int F_DST = 2 * F_WAVE;                // per (source, owner): the owner's 8 rows
constexpr int F_DSTP = F_DST + 16;               // their stride in the outgoing buffer
constexpr int F_OFF_KV = 0;                      // [warpgroup][ring buffer][48 slots]: K chunks 0-3, E4M3 V 4-7 (SW128)
constexpr int F_OFF_V16 = F_OFF_KV + F_NWG * F_NBUF * F_NW * 128;  // [warpgroup][48 slots] F16 V (SW128)
constexpr int F_OFF_Q = F_OFF_V16 + F_NWG * F_NW * 128;            // E4M3 queries (SW128)
constexpr int F_OFF_RAW = F_OFF_Q + 64 * 128;    // the token rows (bf16): 64 queries, 8 keys, 8 values
constexpr int F_OFF_NEW = F_OFF_RAW + 80 * 128;  // E4M3 new keys (8 x 64 bytes), then values
constexpr int F_OFF_ROPE = F_OFF_NEW + 1024;     // (cos, sin) of token j's pair i at 32 j + i
constexpr int F_OFF_PT = F_OFF_ROPE + 8 * 32 * 8;  // the CTA's page-table entries
constexpr int F_OFF_X = F_OFF_KV;                // after the chunks: warpgroups 1.. states (9 float4 x 128 threads each)
constexpr int F_OFF_ST = F_OFF_X + (F_NWG - 1) * 9 * 128 * 16;  // and the outgoing states, per owner
constexpr int F_OFF_RECV = F_OFF_PT + F_PTMAX * 4;              // incoming states, per source CTA
constexpr int F_OFF_MISC = F_OFF_RECV + F_CS * F_DST;           // the arrival number
constexpr int F_OFF_BAR = F_OFF_MISC + 16;
constexpr int F_OFF_CB = F_OFF_BAR + 16;                         // [warpgroup][ring buffer] chunk barriers
constexpr int F_SMEM = F_OFF_CB + F_NWG * F_NBUF * 8 + 1024;
static_assert(F_NW * 128 % 1024 == 0 && F_OFF_V16 % 1024 == 0 && F_OFF_Q % 1024 == 0 && F_OFF_ST % 16 == 0 &&
              F_OFF_ST + F_CS * F_DSTP <= F_OFF_V16 &&
              F_OFF_RECV % 16 == 0 && F_SMEM <= 232448, "layout");
static_assert(F_NTH == 384 && F_NW == 96, "token-row tasks on threads < 320; a warp pair copies 16 keys per pass");

// D[64 x 96] (+)= A[64 x 32] B[96 x 32]^T, E4M3 from shared memory (K-major SW128 descriptors).
__device__ __forceinline__ void wgmma_qk96(float (&d)[48], uint64_t ad, uint64_t bd, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, "
      "%48, %49, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(ad), "l"(bd), "r"(acc));
}

__global__ void __launch_bounds__(F_NTH, 1) v1f_kernel(const Params p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, lane = tid & 31, warp = wtid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank(), kh = blockIdx.y / F_NCL, cl = blockIdx.y % F_NCL, u = cl * F_CS + rank;
  const uint32_t sb = smem_u32(smem), bar = sb + F_OFF_BAR;
  const bool prof = kProf && p.prof != nullptr && tid == 0;
  unsigned long long tsr[12];  // debug: globaltimer stamps, written at the end
#pragma unroll
  for (int i = 0; i < 12; ++i) tsr[i] = 0;
  if (prof) tsr[0] = gtimer();
  // Every load that does not wait for the length goes out first: the token rows (thread t <
  // 320: row t / 4, its 32-byte quarter; row 64 + j is new key j, 72 + j new value j), the gate
  // values of the rows this CTA may finish (warpgroup 0, warp w, half h: token 2 w + h, head
  // rank, dims 4 (lane % 16) ..), the new rows' cache slots, the length, scales, RoPE frequencies.
  const int tokstride = (2 * p.Hq + 2 * p.Hkv) * 64, row_bytes = p.Hkv * 64;
  {  // zero F16 values: the first P V (P = 0) reads them; fenced before any copy is in flight
    uint4* v = reinterpret_cast<uint4*>(smem + F_OFF_V16);
#pragma unroll
    for (int i = tid; i < F_NWG * F_NW * 8; i += F_NTH) v[i] = make_uint4(0u, 0u, 0u, 0u);
    fence_async();
  }
  const int r = tid >> 2, q4 = tid & 3;
  if (tid < 320) {
    const __nv_bfloat16* src = (r < 64 ? p.qkv + (r >> 3) * tokstride + (kh * 8 + (r & 7)) * 64
                                       : p.qkv + (r & 7) * tokstride + (p.Hq + ((r - 64) >> 3) * p.Hkv + kh) * 64) + 16 * q4;
    cp_async16z(sb + F_OFF_RAW + r * 128 + q4 * 32, src);
    cp_async16z(sb + F_OFF_RAW + r * 128 + q4 * 32 + 16, src + 8);
  }
  cp_commit();
  const int half = lane >> 4, l16 = lane & 15, ftok = 2 * warp + half;
  const long long gate = ldg64_pred(
      reinterpret_cast<const long long*>(p.qkv + ftok * tokstride + (p.Hq + 2 * p.Hkv + kh * 8 + rank) * 64) + l16,
      wg == 0);
  const bool cw = cl == 0 && rank == 0;  // this CTA writes the new rows into the cache (see the end)
  const long long crow = ldg64_pred(p.cache_loc + ((tid >> 2) & 7), cw && tid >= 128 && tid < 192);
  const int seq = __ldg(p.seq_lens);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  float4 frq = make_float4(0.f, 0.f, 0.f, 0.f);  // the four RoPE table pairs of thread t < 64 (0 without RoPE)
  if (p.rope && tid < 64) frq = __ldg(reinterpret_cast<const float4*>(p.inv_freq) + (tid & 7));
  if (p.max_pages <= (1 << 18)) {  // the page-table row into L2 while the length is in flight
    const int nl = (p.max_pages * 4 + 127) >> 7;
    const char* row = reinterpret_cast<const char*>(p.pt);
    for (int i = blockIdx.y * F_CS * F_NTH + rank * F_NTH + tid; i < nl; i += gridDim.y * F_CS * F_NTH)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128 * i));
  }
  if (tid == 0) {
    mb_init(bar, 1);
    for (int i = 0; i < F_NWG * F_NBUF; ++i) mb_init(sb + F_OFF_CB + 8 * i, 128);  // the warpgroup's copies
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    mb_expect_tx(bar, (F_CS - 1) * F_DST);
  }
  cl_arrive_relaxed();

  // The CTA's keys [k0, k1); those before kend are cached: their page-table entries to shared memory.
  const int n = seq + 8;
  const int k0 = static_cast<int>(static_cast<long long>(n) * u / F_U);
  const int k1 = static_cast<int>(static_cast<long long>(n) * (u + 1) / F_U);
  const int kend = min(k1, seq), nc = max(kend - k0, 0);
  int* pts = reinterpret_cast<int*>(smem + F_OFF_PT);
#pragma unroll 1
  for (int i0 = 0; i0 < nc; i0 += 4 * F_NTH) {
    int v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = ldg_pred(p.pt + k0 + i0 + k * F_NTH + tid, i0 + k * F_NTH + tid < nc);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (i0 + k * F_NTH + tid < nc) pts[i0 + k * F_NTH + tid] = v[k];
  }
  if (tid < 64) {  // the RoPE table: token tid / 8, pairs 4 (tid % 8) ..
    const float pos = static_cast<float>(seq + (tid >> 3));
    const float ang[4] = {__fmul_rn(pos, frq.x), __fmul_rn(pos, frq.y), __fmul_rn(pos, frq.z), __fmul_rn(pos, frq.w)};
    float sn[4], cn[4];
    sincos_rr4(ang, sn, cn);
    float4* rt = reinterpret_cast<float4*>(smem + F_OFF_ROPE + 32 * tid);
    rt[0] = make_float4(cn[0], sn[0], cn[1], sn[1]);
    rt[1] = make_float4(cn[2], sn[2], cn[3], sn[3]);
  }
  __syncthreads();  // the page-table entries, the RoPE table
  if (prof) tsr[1] = gtimer();

  // Warpgroup wg's chunks: c = 0 .. nch - 1 is CTA chunk 3 c + wg (keys k0 + 48 (3 c + wg) ..),
  // in ring buffer c % 3, copied by warp pair c % 2 (lane quad: a key; lane: 16 bytes of its K and V rows).
  const int nch = ((k1 - k0 + F_NW - 1) / F_NW - wg + F_NWG - 1) / F_NWG;
  // Every thread of the warpgroup copies its part of a chunk (lane quad: a key) and arrives on the
  // chunk's ring-buffer barrier once its copies have landed; the warpgroup fences after the wait.
  constexpr int F_DA = F_NBUF - 1;  // chunks in flight ahead
  const int kq = wtid >> 2, kp = wtid & 3;
  auto cbar = [&](int c) { return sb + F_OFF_CB + 8 * (wg * F_NBUF + c % F_NBUF); };
  auto issue = [&](int c, int ps0 = 0, int ps1 = F_NW / 32) {
    const int gk = k0 + F_NW * (F_NWG * c + wg);
    const uint32_t d = sb + F_OFF_KV + (wg * F_NBUF + c % F_NBUF) * F_NW * 128;
#pragma unroll
    for (int ps = ps0; ps < ps1; ++ps) {
      const int s = kq + 32 * ps, key = gk + s;
      if (key < kend) {
        const int sw = s & 7;
        const long long off = static_cast<long long>(pts[key - k0]) * row_bytes + kh * 64 + 16 * kp;
        cp_async16z(d + s * 128 + ((kp ^ sw) << 4), p.kc + off);
        cp_async16z(d + s * 128 + (((4 + kp) ^ sw) << 4), p.vc + off);
      }
    }
  };
  if (nch > 0) {  // chunk 0 first: it lands sooner without the next chunks' rows in the way
    issue(0);
    mb_arrive_cp(cbar(0));
  }
  cp_commit();

  // The token rows: RMSNorm (not the values), RoPE (queries and keys), E4M3. A row's four lanes
  // are a quad, each on the quarter it loaded.
  cp_wait_group<1>();  // the token rows' group (the chunks' rows may still be in flight)
  if (tid < 320) {  // uniform per warp
    float x[16];
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + F_OFF_RAW + r * 128 + q4 * 32), *reinterpret_cast<float(*)[8]>(x));
    bf16x8_to_f32(*reinterpret_cast<const uint4*>(smem + F_OFF_RAW + r * 128 + q4 * 32 + 16),
                  *reinterpret_cast<float(*)[8]>(x + 8));
    const int j = r < 64 ? r >> 3 : r & 7;
    const bool val = r >= 72;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      s0 += x[k] * x[k];
      s1 += x[8 + k] * x[8 + k];
    }
    float ss = s0 + s1;
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    if (!val) {
      const float4* rt = reinterpret_cast<const float4*>(smem + F_OFF_ROPE + 8 * (32 * j + 8 * q4));
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 cs = rt[k];
        float e = x[4 * k] * rs, o = x[4 * k + 1] * rs;
        x[4 * k] = e * cs.x - o * cs.y;
        x[4 * k + 1] = e * cs.y + o * cs.x;
        e = x[4 * k + 2] * rs, o = x[4 * k + 3] * rs;
        x[4 * k + 2] = e * cs.z - o * cs.w;
        x[4 * k + 3] = e * cs.w + o * cs.z;
      }
    }
    const float is = r < 64 ? 1.f : __fdividef(1.f, val ? vsc : ksc);
    const uint4 v = make_uint4(e4m3x4(x[0] * is, x[1] * is, x[2] * is, x[3] * is),
                               e4m3x4(x[4] * is, x[5] * is, x[6] * is, x[7] * is),
                               e4m3x4(x[8] * is, x[9] * is, x[10] * is, x[11] * is),
                               e4m3x4(x[12] * is, x[13] * is, x[14] * is, x[15] * is));
    if (r < 64) {
      *reinterpret_cast<uint4*>(smem + F_OFF_Q + r * 128 + ((q4 ^ (r & 7)) << 4)) = v;
    } else {
      *reinterpret_cast<uint4*>(smem + F_OFF_NEW + (r - 64) * 64 + 16 * q4) = v;
    }
    fence_async();  // the queries go to the wgmma
  }
#pragma unroll 1
  for (int c = 1; c < min(F_DA, nch); ++c) {  // the next ones once the token rows are done
    issue(c);
    mb_arrive_cp(cbar(c));
  }
  __syncthreads();  // the queries, the new rows
  if (prof) tsr[2] = gtimer();

  // The chunks: the online softmax (log2 domain, P scaled by 2^8). Rows g, g + 8 of warp w are
  // tokens 2 w, 2 w + 1; token j sees keys below min(seq + j + 1, k1).
  const float coef = p.coef * ksc;
  const int j0 = 2 * warp;
  float O[32], mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};  // lrow: this thread's part of the sums
#pragma unroll
  for (int i = 0; i < 32; ++i) O[i] = 0.f;
  const uint32_t qd = static_cast<uint32_t>(desc_sw128(sb + F_OFF_Q));
  const uint32_t vd = static_cast<uint32_t>(desc_sw128(sb + F_OFF_V16 + wg * F_NW * 128));
  uint32_t pa[F_NW / 16][4];  // chunk c - 1's P (F16), for its P V in iteration c (zeros for c = 0)
#pragma unroll
  for (int kk = 0; kk < F_NW / 16; ++kk) pa[kk][0] = pa[kk][1] = pa[kk][2] = pa[kk][3] = 0u;
#pragma unroll 1
  for (int c = 0; c < nch; ++c) {
    const int gk = k0 + F_NW * (F_NWG * c + wg);
    const uint32_t kvo = F_OFF_KV + (wg * F_NBUF + c % F_NBUF) * F_NW * 128;
    mb_wait(cbar(c), (c / F_NBUF) & 1);
    if (gk + F_NW > kend) {  // the slots past the cached keys: the new keys' rows, zeros past the CTA's keys
#pragma unroll 1
      for (int idx = wtid; idx < F_NW * 8; idx += 128) {
        const int s = idx >> 3, ch = idx & 7, key = gk + s;
        if (key >= kend) {
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (key < k1) v = *reinterpret_cast<const uint4*>(smem + F_OFF_NEW + (ch >> 2) * 512 + (key - seq) * 64 + (ch & 3) * 16);
          *reinterpret_cast<uint4*>(smem + kvo + s * 128 + ((ch ^ (s & 7)) << 4)) = v;
        }
      }
    }
    fence_async();  // the chunk goes to the wgmma
    bar_sync(1 + wg, 128);  // chunk c is in
    const bool cpy = c + F_DA < nch;  // the warpgroup copies chunk c + F_DA in two parts
    float S[F_NW / 2];
    {  // chunk c - 1's P V and chunk c's Q K^T in one batch
      const uint32_t kd = static_cast<uint32_t>(desc_sw128(sb + kvo));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < F_NW / 16; ++kk) wgmma_pv16(O, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], desc_lo(vd + kk * 128));
      wgmma_qk96(S, desc_lo(qd), desc_lo(kd), 0);
      wgmma_qk96(S, desc_lo(qd + 2), desc_lo(kd + 2), 1);
      wg_commit();
    }
    wg_wait0();
    fence_regs(S);
    fence_regs(O);
#pragma unroll
    for (int kk = 0; kk < F_NW / 16; ++kk)
      asm volatile("" ::"r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]));  // read by the P V until now
    if (prof && c == 0) tsr[3] = gtimer();
    if (min(seq + j0 + 1, k1) < gk + F_NW) {  // the chunk's end lies within it for a token (uniform per warp)
      const int chi0 = min(seq + j0 + 1, k1) - gk - 2 * t, chi1 = min(seq + j0 + 2, k1) - gk - 2 * t;
#pragma unroll
      for (int jn = 0; jn < F_NW / 8; ++jn)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (8 * jn + e >= chi0) S[4 * jn + e] = -INFINITY;
          if (8 * jn + e >= chi1) S[4 * jn + 2 + e] = -INFINITY;
        }
    }
    float mx[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float a = fmaxf(S[2 * hf], S[2 * hf + 1]), b = fmaxf(S[4 + 2 * hf], S[4 + 2 * hf + 1]);
#pragma unroll
      for (int jn = 2; jn < F_NW / 8; jn += 2) {
        a = fmaxf(a, fmaxf(S[4 * jn + 2 * hf], S[4 * jn + 2 * hf + 1]));
        b = fmaxf(b, fmaxf(S[4 * jn + 4 + 2 * hf], S[4 * jn + 4 + 2 * hf + 1]));
      }
      mx[hf] = fmaxf(a, b);
    }
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1) {
      const float x0 = __shfl_xor_sync(FULL, mx[0], m), x1 = __shfl_xor_sync(FULL, mx[1], m);
      mx[0] = fmaxf(mx[0], x0);
      mx[1] = fmaxf(mx[1], x1);
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float mn = fmaxf(mrow[hf], mx[hf] * coef), mu = mn == -INFINITY ? 0.f : mn;
      const float al = ex2(mrow[hf] - mu), sh = 8.f - mu;
      float la = 0.f, lb = 0.f;
#pragma unroll
      for (int jn = 0; jn < F_NW / 8; ++jn) {
        float& s0 = S[4 * jn + 2 * hf];
        float& s1 = S[4 * jn + 2 * hf + 1];
        s0 = ex2(fmaf(s0, coef, sh));
        s1 = ex2(fmaf(s1, coef, sh));
        la += s0;
        lb += s1;
      }
      lrow[hf] = fmaf(lrow[hf], al, la + lb);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        O[4 * k + 2 * hf] *= al;
        O[4 * k + 2 * hf + 1] *= al;
      }
      mrow[hf] = mn;
    }
#pragma unroll
    for (int kk = 0; kk < F_NW / 16; ++kk) {
      pa[kk][0] = f16pair(S[8 * kk], S[8 * kk + 1]);
      pa[kk][1] = f16pair(S[8 * kk + 2], S[8 * kk + 3]);
      pa[kk][2] = f16pair(S[8 * kk + 4], S[8 * kk + 5]);
      pa[kk][3] = f16pair(S[8 * kk + 6], S[8 * kk + 7]);
    }
    // The chunk's values to F16 for its P V (chunk c - 1's is done with the buffer).
#pragma unroll
    for (int it = 0; it < (F_NW * 4 + 127) / 128; ++it) {
      const int idx = wtid + 128 * it;
      if (idx < F_NW * 4) {
        const int s = idx >> 2, ch = idx & 3, sw = s & 7;
        const uint4 x = *reinterpret_cast<const uint4*>(smem + kvo + s * 128 + (((4 + ch) ^ sw) << 4));
        uint32_t h[8];
        f8x4_f16(x.x, h[0], h[1]);
        f8x4_f16(x.y, h[2], h[3]);
        f8x4_f16(x.z, h[4], h[5]);
        f8x4_f16(x.w, h[6], h[7]);
        uint8_t* vr = smem + F_OFF_V16 + (wg * F_NW + s) * 128;
        *reinterpret_cast<uint4*>(vr + (((2 * ch) ^ sw) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<uint4*>(vr + (((2 * ch + 1) ^ sw) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
      }
    }
    fence_async();  // the F16 values go to the wgmma
    if (cpy) {
      issue(c + F_DA);
      mb_arrive_cp(cbar(c + F_DA));
    }
  }
  // The last chunk's P V (P = 0 if the warpgroup had none).
  bar_sync(1 + wg, 128);
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < F_NW / 16; ++kk) wgmma_pv16(O, pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], desc_lo(vd + kk * 128));
  wg_commit();
  wg_wait0();
  fence_regs(O);

  if (prof) tsr[4] = gtimer();
  // Warpgroups 1.. hand their states to warpgroup 0 (thread wtid's elements, float4 k at k x 128 + wtid),
  // in the ring buffers once every warpgroup is done with its chunks.
  float4* xs = reinterpret_cast<float4*>(smem + F_OFF_X);
  __syncthreads();
  if (wg > 0) {
    float4* x = xs + (wg - 1) * 9 * 128 + wtid;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[128 * k] = make_float4(O[4 * k], O[4 * k + 1], O[4 * k + 2], O[4 * k + 3]);
    x[128 * 8] = make_float4(mrow[0], mrow[1], lrow[0], lrow[1]);
  }
  // The gate's sigmoids, while the others finish.
  float sg[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t w2 = static_cast<uint32_t>(static_cast<unsigned long long>(gate) >> (32 * (k >> 1)));
    sg[k] = __fdividef(1.f, 1.f + __expf(-__uint_as_float((k & 1) ? (w2 & 0xffff0000u) : (w2 << 16))));
  }
  __syncthreads();
  if (prof) tsr[5] = gtimer();
  if (wg > 0) {
    // CTA 0 of cluster 0 writes the new rows into the cache (warpgroup 1, thread 4 i + q: row i, quarter q).
    if (cw && tid < 192) {
      const int rr = wtid >> 2, qq = wtid & 3;
      *reinterpret_cast<uint4*>((rr >= 8 ? p.vc : p.kc) + crow * row_bytes + kh * 64 + 16 * qq) =
          *reinterpret_cast<const uint4*>(smem + F_OFF_NEW + rr * 64 + 16 * qq);
    }
    return;
  }
  // Fold them (branch-free: a slice without keys has m = -inf, l = 0, O = 0), every load first, and
  // send the rows' states (row 16 warp + g + 8 hf belongs to CTA g, its record 4 hf + warp there)
  // in two waves, the hf = 0 rows' as soon as they are folded.
  float4 ml[F_NWG - 1], uu[F_NWG - 1][8];
#pragma unroll
  for (int w = 0; w < F_NWG - 1; ++w) {
    ml[w] = xs[(w * 9 + 8) * 128 + wtid];
#pragma unroll
    for (int k = 0; k < 8; ++k) uu[w][k] = xs[(w * 9 + k) * 128 + wtid];
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float M = mrow[hf];
#pragma unroll
    for (int w = 0; w < F_NWG - 1; ++w) M = fmaxf(M, hf ? ml[w].y : ml[w].x);
    const float Mu = M == -INFINITY ? 0.f : M;
    const float f0 = ex2(mrow[hf] - Mu);
    float f[F_NWG - 1];
#pragma unroll
    for (int w = 0; w < F_NWG - 1; ++w) f[w] = ex2((hf ? ml[w].y : ml[w].x) - Mu);
    float l = lrow[hf] * f0;
#pragma unroll
    for (int w = 0; w < F_NWG - 1; ++w) l += f[w] * (hf ? ml[w].w : ml[w].z);
    l += __shfl_xor_sync(FULL, l, 1);
    l += __shfl_xor_sync(FULL, l, 2);
    float* rec = reinterpret_cast<float*>(smem + (g == rank ? F_OFF_RECV + rank * F_DST : F_OFF_ST + g * F_DSTP)) +
                 (4 * hf + warp) * F_REC;
    if (t == 0) *reinterpret_cast<float2*>(rec) = make_float2(M, l);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float o0 = O[4 * k + 2 * hf] * f0, o1 = O[4 * k + 2 * hf + 1] * f0;
#pragma unroll
      for (int w = 0; w < F_NWG - 1; ++w) {
        o0 += f[w] * (hf ? uu[w][k].z : uu[w][k].x);
        o1 += f[w] * (hf ? uu[w][k].w : uu[w][k].y);
      }
      *reinterpret_cast<float2*>(rec + 2 + 8 * k + 2 * t) = make_float2(o0, o1);
    }
    fence_async();  // the states go to the bulk copies
    if (hf == 0) asm volatile("barrier.cluster.wait;\n" ::: "memory");  // every owner's barrier is set up
    bar_sync(1, 128);
    // Copy i (lane i % 2 of warp i / 2) to CTA (rank + 1 + i) % 8: the CTAs' copies go to different
    // owners at a time, and the warps issue them in parallel.
    const int ci = 2 * warp + (lane & 1), ow = (rank + 1 + ci) & (F_CS - 1);
    if (lane < 2 && ci < F_CS - 1)
      v1f_bulk(mapa(sb + F_OFF_RECV + rank * F_DST + hf * F_WAVE, ow), sb + F_OFF_ST + ow * F_DSTP + hf * F_WAVE, F_WAVE,
               mapa(bar, ow));
  }

  // The owner's rows over the cluster (warp w, half h: record 4 h + w, i.e. token 2 w + h of
  // head rank; lane: dims 4 (lane % 16) ..), into global memory.
  if (prof) tsr[6] = gtimer();
  if (lane < 2 && 2 * warp + lane < F_CS - 1) v1f_bulk_wait();  // this CTA's copies have read their states
  mb_wait(bar, 0);
  if (prof) tsr[7] = gtimer();
  const float* rv = reinterpret_cast<const float*>(smem + F_OFF_RECV) + (4 * half + warp) * F_REC;
  float ms[F_CS], lw[F_CS];
  float4 vv[F_CS];
#pragma unroll
  for (int s = 0; s < F_CS; ++s) {
    const float* rec = rv + s * (F_DST / 4);
    const float2 m2 = *reinterpret_cast<const float2*>(rec);
    const float2 a = *reinterpret_cast<const float2*>(rec + 2 + 4 * l16), b = *reinterpret_cast<const float2*>(rec + 4 + 4 * l16);
    ms[s] = m2.x;
    lw[s] = m2.y;
    vv[s] = make_float4(a.x, a.y, b.x, b.y);
  }
  float M = ms[0];
#pragma unroll
  for (int s = 1; s < F_CS; ++s) M = fmaxf(M, ms[s]);
  float Mu = M == -INFINITY ? 0.f : M;
  float lsum = 0.f, o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < F_CS; ++s) {
    const float f = ex2(ms[s] - Mu);
    lsum += f * lw[s];
    o4[0] += f * vv[s].x;
    o4[1] += f * vv[s].y;
    o4[2] += f * vv[s].z;
    o4[3] += f * vv[s].w;
  }
  // Clusters 1..: the owner's partial of the rows to global memory (its words are never the
  // all-ones NaN that marks a free word); cluster 0's owner then merges them in as they come,
  // marking each word free again.
  const int prow = ((kh * F_CS + rank) * F_NCL) * 8 + 4 * half + warp;  // partial (cluster c) at + 8 c rows
  float* gp = p.wso + static_cast<size_t>(prow) * F_REC;
  if (cl > 0) {
    float* gc = gp + cl * 8 * F_REC;
    if (l16 == 0) *reinterpret_cast<float2*>(gc) = make_float2(M, lsum);
    *reinterpret_cast<float2*>(gc + 2 + 4 * l16) = make_float2(o4[0], o4[1]);
    *reinterpret_cast<float2*>(gc + 4 + 4 * l16) = make_float2(o4[2], o4[3]);
    if (prof) {
      tsr[8] = gtimer();
#pragma unroll
      for (int i = 0; i < 12; ++i) p.prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + i] = static_cast<long long>(tsr[i]);
    }
    return;
  }
  if (prof) tsr[8] = gtimer();
  // Every partial's words at once, until none is free.
  uint32_t pw[F_NCL - 1][6];
  bool ok;
  do {
#pragma unroll
    for (int c = 1; c < F_NCL; ++c) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(gp + c * 8 * F_REC);
      asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(pw[c - 1][0]), "=r"(pw[c - 1][1]) : "l"(w));
      asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(pw[c - 1][2]), "=r"(pw[c - 1][3]) : "l"(w + 2 + 4 * l16));
      asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(pw[c - 1][4]), "=r"(pw[c - 1][5]) : "l"(w + 4 + 4 * l16));
    }
    ok = true;
#pragma unroll
    for (int c = 0; c < F_NCL - 1; ++c)
#pragma unroll
      for (int k = 0; k < 6; ++k) ok = ok && pw[c][k] != ~0u;
  } while (!__all_sync(FULL, ok));
  {
    float Mn = M;
#pragma unroll
    for (int c = 0; c < F_NCL - 1; ++c) Mn = fmaxf(Mn, __uint_as_float(pw[c][0]));
    const float Mv = Mn == -INFINITY ? 0.f : Mn, fa = ex2(M - Mv);
    lsum *= fa;
#pragma unroll
    for (int k = 0; k < 4; ++k) o4[k] *= fa;
#pragma unroll
    for (int c = 0; c < F_NCL - 1; ++c) {
      const float fb = ex2(__uint_as_float(pw[c][0]) - Mv);
      lsum = fmaf(__uint_as_float(pw[c][1]), fb, lsum);
#pragma unroll
      for (int k = 0; k < 4; ++k) o4[k] = fmaf(__uint_as_float(pw[c][2 + k]), fb, o4[k]);
    }
    M = Mn;
  }
#pragma unroll
  for (int c = 1; c < F_NCL; ++c) {
    uint32_t* wf = reinterpret_cast<uint32_t*>(gp + c * 8 * F_REC);
    if (l16 == 0) *reinterpret_cast<uint2*>(wf) = make_uint2(~0u, ~0u);
    *reinterpret_cast<uint2*>(wf + 2 + 4 * l16) = make_uint2(~0u, ~0u);
    *reinterpret_cast<uint2*>(wf + 4 + 4 * l16) = make_uint2(~0u, ~0u);
  }
  const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
  float a4[4], ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    a4[k] = o4[k] * inv;
    ss += a4[k] * a4[k];
  }
#pragma unroll
  for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULL, ss, m);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  uint2 ob = make_uint2(bf16pair(a4[0] * rn * sg[0], a4[1] * rn * sg[1]), bf16pair(a4[2] * rn * sg[2], a4[3] * rn * sg[3]));
  *reinterpret_cast<uint2*>(p.out + ftok * (p.Hq * 64) + (kh * 8 + rank) * 64 + 4 * l16) = ob;
  if (prof) {
    tsr[9] = gtimer();
#pragma unroll
    for (int i = 0; i < 12; ++i) p.prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + i] = static_cast<long long>(tsr[i]);
  }
}

static int launch_v1f(const Params& p, cudaStream_t stream) {
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(v1f_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, F_SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(F_CS, F_NCL * p.Hkv, 1);
  cfg.blockDim = dim3(F_NTH, 1, 1);
  cfg.dynamicSmemBytes = F_SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = F_CS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, v1f_kernel, p));
}

template <int L, bool BAL, int V = 0, bool XV = false>
static cudaError_t configure() {
  static bool done = false;
  if (done) return cudaSuccess;
  auto kern = BAL ? attn_bal<L, V, XV> : attn_kernel<L, V, XV>;
  cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<L>::SMEM);
  if (e != cudaSuccess) return e;
  if (!BAL) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
  }
  done = true;
  return cudaSuccess;
}

template <int L, int V = 0, bool XV = false>
static int launch(const Params& p, int B, int NG, int P, cudaStream_t stream) {
  cudaError_t e = configure<L, false, V, XV>();
  if (e != cudaSuccess) return static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(P, NG, B);
  cfg.blockDim = dim3(kNTH<L, V, XV>, 1, 1);
  cfg.dynamicSmemBytes = Cfg<L>::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.csize;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return static_cast<int>(cudaLaunchKernelEx(&cfg, attn_kernel<L, V, XV>, p));
}

template <int L, int V = 0, bool XV = false>
static int launch_bal(const Params& p, cudaStream_t stream) {
  cudaError_t e = configure<L, true, V, XV>();
  if (e != cudaSuccess) return static_cast<int>(e);
  attn_bal<L, V, XV><<<p.G, kNTB<L, V, XV>, Cfg<L>::SMEM, stream>>>(p);
  return static_cast<int>(cudaGetLastError());
}

template <int L>
static int max_clusters(int csize) {
  cudaError_t e = configure<L, false>();
  if (e != cudaSuccess) return -static_cast<int>(e);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(csize * 32, 1, 1);
  cfg.blockDim = dim3(kNTH<L, 0, false>, 1, 1);
  cfg.dynamicSmemBytes = Cfg<L>::SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = csize;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, attn_kernel<L>, &cfg);
  return e == cudaSuccess ? n : -static_cast<int>(e);
}

// ------------------------------------------------------------------------------------------
// One-shot mode (lp1): one request, one query token, one unit (2 KV heads), full attention, up
// to LP_CW * LP_NB * LP_KB keys per CTA. Each CTA (one per SM) owns a fixed slice of the page
// table's Tm keys, so nothing waits for the length: at once it copies its slice's pages, the
// length and the token's rows into shared memory. Then it gathers all its keys at once (LP_NB
// blocks of LP_KB per compute warp), computes each block as it lands, folds its warps, and adds its
// state, rescaled to a reference every CTA computes alike (the row's score of the new key), to
// one of LP_NSLOT accumulator copies with vector reductions. The last CTA to arrive sums the
// copies and writes the output. A CTA whose max is far above the reference flags the call; the
// last CTA then merges the pieces every CTA also wrote, exactly (any input stays finite).
// A block: S^T = K Q^T per KV head with FP8 mma.sync (keys in M, straight from shared memory by
// ldmatrix; the 8 query heads in N), so each lane's softmax columns are the same two query heads
// as its O^T columns; P^T's fragments by movmatrix; O^T += V^T P^T in F16 (V^T by byte permutes).
constexpr int LP_W = 16, LP_CW = 15, LP_NT = 32 * LP_W, LP_KB = 16, LP_NB = 3;  // warps, compute warps
constexpr int LP_STAGE = LP_KB * 256;                    // a block's K rows, then its V rows
constexpr int LP_OFF_PT = LP_CW * LP_NB * LP_STAGE;      // per compute warp: its keys' page entries
constexpr int LP_OFF_TOK = LP_OFF_PT + LP_CW * 64 * 4;   // the token's q (16 x 64), k, v (2 x 64) in BF16
constexpr int LP_OFF_GATE = LP_OFF_TOK + 2560;           // its gate (16 x 64 BF16)
constexpr int LP_OFF_MISC = LP_OFF_GATE + 2048;          // seq, k_scale, v_scale, -, cache row (8 bytes), ..., then seq per warp
constexpr int LP_OFF_NK = LP_OFF_MISC + 128;             // the new key row (E4M3, both heads), then value row
constexpr int LP_OFF_Q = LP_OFF_NK + 256;                // E4M3 queries, 16 x 64
constexpr int LP_OFF_R = LP_OFF_Q + 1024;                // each row's reference (log2 units)
constexpr int LP_OFF_SG = LP_OFF_R + 64;                // a reader's gate sigmoids (its row, 64 floats)
constexpr int LP_SMEM = LP_OFF_SG + 256 + 128;          // + slack to align the base to 128
constexpr int LP_PIECE = 16 * 64 + 32;                   // O, then m, l of a CTA's 16 rows
constexpr float LP_RANGE = 96.f;                         // max - reference allowed for the accumulator
constexpr int LP_SLOT = 1056;                            // a CTA's partial: O (16 x 64), then (l, flag word) per row
constexpr int LP_NRD = 16, LP_NSRC = 5;                  // readers (CTA k: row k); sources per reader thread (G <= 160)

struct LPP {
  const __nv_bfloat16* qkv;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq_lens;
  const long long* cache_loc;
  const float* k_scale;
  const float* v_scale;
  __nv_bfloat16* out;
  float* acc;     // LP_NSLOT x (16 x 64 O, then 16 l): zero between calls
  float* pieces;  // per warp (CTA * LP_CW + warp) LP_PIECE floats: the flagged warps' states
  int* cnt;       // arrivals, flagged pieces (zero between calls), then the flagged warps
  float* dummy;   // the warm-up runs' targets, LP_DSZ floats per CTA
  long long* prof;
  int Tm, page, psh, G, flags;
  float coef;
};

__device__ __forceinline__ int lswz(int r) { return r & 7; }  // 16-byte chunk swizzle of a stage row
__device__ __forceinline__ void lp_cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void lp_cp8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src) : "memory");
}
// Predicated (not branched over), so that a warm-up run fetches the same instructions.
__device__ __forceinline__ void lp_cp16p(uint32_t dst, const void* src, bool on) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(dst),
               "l"(src), "r"(static_cast<int>(on))
               : "memory");
}
__device__ __forceinline__ void lp_red4p(float* a, float4 v, bool on) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n}\n" ::"l"(a),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(static_cast<int>(on))
               : "memory");
}
__device__ __forceinline__ void lp_red1p(float* a, float v, bool on) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q red.global.add.f32 [%0], %1;\n}\n" ::"l"(a), "f"(v),
               "r"(static_cast<int>(on))
               : "memory");
}
__device__ __forceinline__ float4 lp_ld4p(const float* a, bool on) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
               : "l"(a), "r"(static_cast<int>(on))
               : "memory");
  return v;
}
__device__ __forceinline__ float lp_ld1p(const float* a, bool on) {
  float v = 0.f;
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.global.cg.f32 %0, [%1];\n}\n" : "+f"(v) : "l"(a), "r"(static_cast<int>(on))
               : "memory");
  return v;
}
__device__ __forceinline__ float lp_nz(float x) { return __fadd_rn(x, 0.f); }  // -0 to +0: -0.0f marks "not yet"
__device__ __forceinline__ bool lp_sent(float x) { return __float_as_uint(x) == 0x80000000u; }
__device__ __forceinline__ void lp_st4r(float* a, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void lp_st2r(float* a, float2 v) {
  asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1, %2};\n" ::"l"(a), "f"(v.x), "f"(v.y) : "memory");
}
__device__ __forceinline__ float4 lp_ld4rp(const float* a, bool on) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
               : "l"(a), "r"(static_cast<int>(on))
               : "memory");
  return v;
}
__device__ __forceinline__ float2 lp_ld2rp(const float* a, bool on) {
  float2 v = make_float2(0.f, 0.f);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n@q ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];\n}\n"
               : "+f"(v.x), "+f"(v.y)
               : "l"(a), "r"(static_cast<int>(on))
               : "memory");
  return v;
}
// Two E4M3 bytes (picked from a, b by a sign-replicating prmt selector) as an F16 pair of 2^-8
// times their values, exactly (denormals too), by integer ops: [s e4 m3] -> [s 0 e4 m3 0000000].
__device__ __forceinline__ uint32_t lp_e2h(uint32_t a, uint32_t b, uint32_t sel) {
  return (prmt(a, b, sel) & 0x017F017Fu) << 7;
}
__device__ __forceinline__ void lp_ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ uint32_t lp_movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ void lp_mma8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Writes row `row` (dims 4 dg .. 4 dg + 3) of the output from its unnormalized O and l.
__device__ __forceinline__ void lp_finalize(__nv_bfloat16* out, const uint8_t* gate, int row, int dg, float4 o,
                                            float l, float vsc) {
  const float inv = __fdividef(vsc, l);
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  const float ss = sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  float gt[4];
  bf16x4_to_f32(*reinterpret_cast<const uint2*>(gate + row * 128 + dg * 8), gt);
  __nv_bfloat162 lo = __floats2bfloat162_rn(__fdividef(a0 * rn, 1.f + __expf(-gt[0])), __fdividef(a1 * rn, 1.f + __expf(-gt[1])));
  __nv_bfloat162 hi = __floats2bfloat162_rn(__fdividef(a2 * rn, 1.f + __expf(-gt[2])), __fdividef(a3 * rn, 1.f + __expf(-gt[3])));
  uint2 v;
  v.x = *reinterpret_cast<uint32_t*>(&lo);
  v.y = *reinterpret_cast<uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(out + row * 64 + dg * 4) = v;
}

// As lp_finalize, with the row's gate sigmoids sg (dims 4 dg .. 4 dg + 3) computed beforehand.
__device__ __forceinline__ void lp_finalize_sg(__nv_bfloat16* out, float4 sg, int row, int dg, float4 o, float l,
                                               float vsc) {
  const float inv = __fdividef(vsc, l);
  const float a0 = o.x * inv, a1 = o.y * inv, a2 = o.z * inv, a3 = o.w * inv;
  const float ss = sum16(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  __nv_bfloat162 lo = __floats2bfloat162_rn(a0 * rn * sg.x, a1 * rn * sg.y);
  __nv_bfloat162 hi = __floats2bfloat162_rn(a2 * rn * sg.z, a3 * rn * sg.w);
  uint2 v;
  v.x = *reinterpret_cast<uint32_t*>(&lo);
  v.y = *reinterpret_cast<uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(out + row * 64 + dg * 4) = v;
}

// The flagged slow path (not inlined, so its code stays out of the hot path's way): row `row`'s
// accumulated state (max m, with l and o) merged exactly with the n pieces in the list, then
// written. Threads 0..255 (row, 4 dims) call it.
__device__ __noinline__ void lp_exact(const float* pieces, const int* list, int n, __nv_bfloat16* out, const uint8_t* gate,
                                      float vsc, int row, int dg, float m, float4 o, float l) {
#pragma unroll 1
  for (int c = 0; c < n; ++c) {
    const float* pc = pieces + static_cast<size_t>(list[c]) * LP_PIECE;
    const float mc = __ldcg(pc + 1024 + row);
    if (mc == -INFINITY) continue;
    const float lc = __ldcg(pc + 1040 + row);
    const float4 vc = __ldcg(reinterpret_cast<const float4*>(pc + row * 64 + dg * 4));
    const float mn = fmaxf(m, mc), fa = m == -INFINITY ? 0.f : ex2(m - mn), fb = ex2(mc - mn);
    l = l * fa + lc * fb;
    o.x = o.x * fa + vc.x * fb;
    o.y = o.y * fa + vc.y * fb;
    o.z = o.z * fa + vc.z * fb;
    o.w = o.w * fa + vc.w * fb;
    m = mn;
  }
  lp_finalize(out, gate, row, dg, o, l, vsc);
}

__device__ __forceinline__ void lp_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ bool lp_bar_or(int id, int n, bool v) {
  int r;
  asm volatile("{\n.reg .pred a, b;\nsetp.ne.b32 a, %3, 0;\nbar.red.or.pred b, %1, %2, a;\nselp.s32 %0, 1, 0, b;\n}\n"
               : "=r"(r)
               : "r"(id), "r"(n), "r"(static_cast<int>(v))
               : "memory");
  return r != 0;
}

// PG1: page size 1 (a key's page entry is its cache row). Warps 0 .. LP_CW - 1 gather and
// compute; warp LP_CW prepares the token's rows, and first runs the code after the blocks (the
// fold, the adds, the arrival and the output) on dummy targets, alone (barrier 15 of 32 threads),
// while the first reads land: that code then comes from L2, not from DRAM behind the gathers.
template <bool PG1>
__global__ void __launch_bounds__(LP_NT, 1) lp1_kernel(const LPP p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128u - (smem_u32(smem_raw) & 127u)) & 127u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x, G = p.G;
  const int A = static_cast<int>(static_cast<unsigned>(cta * p.Tm) / static_cast<unsigned>(G));  // Tm * G < 2^31
  const int Bk = static_cast<int>(static_cast<unsigned>((cta + 1) * p.Tm) / static_cast<unsigned>(G));
  const int pg = p.page, psh = p.psh;
  const uint32_t sbase = smem_u32(smem);
  int* misc = reinterpret_cast<int*>(smem + LP_OFF_MISC);
  const int* wpt = reinterpret_cast<const int*>(smem + LP_OFF_PT) + warp * 64;
  const uint8_t* tok = smem + LP_OFF_TOK;
  const uint8_t* gate = smem + LP_OFF_GATE;
  float* Rs = reinterpret_cast<float*>(smem + LP_OFF_R);
  uint8_t* ring = smem + warp * LP_NB * LP_STAGE;
  const uint32_t ring_s = sbase + warp * LP_NB * LP_STAGE;
  const bool cw = warp < LP_CW;
  long long* prof = kProf && p.prof != nullptr && tid == 0 ? p.prof + 16 * cta : nullptr;
  if (prof) prof[0] = static_cast<long long>(gtimer());
  long long* wprof = kProf && p.prof != nullptr && cta < 4 && lane == 0 ? p.prof + 16 * G + (cta * LP_W + warp) * 8 : nullptr;

  // Everything the CTA reads first, at once: each compute warp its keys' page entries (its
  // blocks are warp + LP_CW j) and the length; the service warp the token's rows, the length,
  // the scales and the new token's cache row, and into L2 the lines the adds and the arrival
  // update later (so those don't queue for DRAM behind the gathers).
  if (cw) {
#pragma unroll 1
    for (int e = lane; e < LP_NB * LP_KB; e += 32) {
      const int key = A + (warp + LP_CW * (e >> 4)) * LP_KB + (e & 15);
      if (key < Bk) lp_cp4(sbase + LP_OFF_PT + (warp * 64 + e) * 4, p.pt + (PG1 ? key : psh >= 0 ? key >> psh : key / pg));
    }
    if (lane == 0) lp_cp4(sbase + LP_OFF_MISC + 64 + 4 * warp, p.seq_lens);
  } else {
#pragma unroll 1
    for (int c = lane; c < 288; c += 32) cp_async16(smem + LP_OFF_TOK + 16 * c, p.qkv + 8 * c);  // q, k, v, then gate
    if (lane == 0) lp_cp4(sbase + LP_OFF_MISC, p.seq_lens);
    if (lane == 1) lp_cp4(sbase + LP_OFF_MISC + 4, p.k_scale);
    if (lane == 2) lp_cp4(sbase + LP_OFF_MISC + 8, p.v_scale);
    if (lane == 3) lp_cp8(sbase + LP_OFF_MISC + 16, p.cache_loc);
    // the CTA's slot into L2 now: its partial writes and the readers' polls then don't wait for DRAM
    for (int ln = lane; ln < LP_SLOT / 32; ln += 32) prefetch_l2(p.acc + static_cast<size_t>(cta) * LP_SLOT + 32 * ln);
  }
  cp_commit();

  const int q8 = lane >> 3, c8 = lane & 7;  // copies: key 4i + q8 of a block, 16-byte chunk c8
  float vsc = 1.f;
  {
    constexpr bool warm = false;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f, M = -INFINITY;
    if (!warm) {
      cp_wait_all();
      __syncwarp();
      if (cw) {
        if (prof) prof[1] = static_cast<long long>(gtimer());
        // Gathers first: this warp's blocks, all at once, one copy group each (rows past kend later).
        const int seq = misc[16 + warp];
        const int kend = min(Bk, seq);  // keys before kend come from the cache
#pragma unroll 1
        for (int j = 0; j < LP_NB; ++j) {
          const int kt = A + (warp + LP_CW * j) * LP_KB;
          const uint32_t dKs = ring_s + j * LP_STAGE;
#pragma unroll
          for (int i = 0; i < LP_KB / 4; ++i) {
            const int r = 4 * i + q8, key = kt + r;
            const bool on = key < kend;
            const int pe = on ? wpt[LP_KB * j + r] : 0;
            const long long row = PG1 ? pe : static_cast<long long>(pe) * pg + (psh >= 0 ? (key & (pg - 1)) : key % pg);
            const uint32_t off = r * 128 + ((c8 ^ lswz(r)) << 4);
            lp_cp16p(dKs + off, p.kc + row * 128 + c8 * 16, on);
            lp_cp16p(dKs + LP_KB * 128 + off, p.vc + row * 128 + c8 * 16, on);
          }
          cp_commit();
        }
        if (prof) prof[2] = static_cast<long long>(gtimer());
        if (wprof) wprof[0] = static_cast<long long>(gtimer());
      } else {
        // The token's rows. Queries: scaleless RMSNorm, E4M3 (rows 2i + (lane >> 4), 4 dims a lane).
        const float ksc = __int_as_float(misc[1]);
        vsc = __int_as_float(misc[2]);
        const int h = lane >> 4, l16 = lane & 15;
#pragma unroll 1
        for (int r = h; r < 16; r += 2) {
          float x[4];
          bf16x4_to_f32(*reinterpret_cast<const uint2*>(tok + r * 128 + 8 * l16), x);
          rms_rope(x, nullptr);
          *reinterpret_cast<uint32_t*>(smem + LP_OFF_Q + r * 64 + 4 * l16) = e4m3x4(x[0], x[1], x[2], x[3]);
        }
        // The new key (RMSNorm) and value of KV head h, E4M3: into shared memory and (CTA 0) the cache.
        float x[4], v[4];
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(tok + 2048 + h * 128 + 8 * l16), x);
        bf16x4_to_f32(*reinterpret_cast<const uint2*>(tok + 2304 + h * 128 + 8 * l16), v);
        rms_rope(x, nullptr);
        const uint32_t kp = e4m3x4(__fdividef(x[0], ksc), __fdividef(x[1], ksc), __fdividef(x[2], ksc), __fdividef(x[3], ksc));
        const uint32_t vp = e4m3x4(__fdividef(v[0], vsc), __fdividef(v[1], vsc), __fdividef(v[2], vsc), __fdividef(v[3], vsc));
        *reinterpret_cast<uint32_t*>(smem + LP_OFF_NK + h * 64 + 4 * l16) = kp;
        *reinterpret_cast<uint32_t*>(smem + LP_OFF_NK + 128 + h * 64 + 4 * l16) = vp;
        if (cta == 0) {
          const long long crow = *reinterpret_cast<const long long*>(misc + 4);
          *reinterpret_cast<uint32_t*>(p.kc + crow * 128 + h * 64 + 4 * l16) = kp;
          *reinterpret_cast<uint32_t*>(p.vc + crow * 128 + h * 64 + 4 * l16) = vp;
        }
        if (lane == 0) misc[9] = misc[10] = misc[11] = 0;
        __syncwarp();
        // Each row's reference: its score of the new key (lane: row lane & 15, dims 32 (lane >> 4) ..).
        {
          const int r = lane & 15, hf = lane >> 4;
          const float coef = p.coef * ksc;
          float d = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            const uint32_t qw = *reinterpret_cast<const uint32_t*>(smem + LP_OFF_Q + r * 64 + 32 * hf + 4 * w);
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(smem + LP_OFF_NK + (r >> 3) * 64 + 32 * hf + 4 * w);
            uint32_t a0, a1, b0, b1;
            f8x4_f16(qw, a0, a1);
            f8x4_f16(kw, b0, b1);
            const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&a0));
            const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&a1));
            const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&b0));
            const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&b1));
            d = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, d))));
          }
          d += __shfl_xor_sync(FULL, d, 16);
          if (hf == 0) Rs[r] = d * coef;
        }
        if (cta < LP_NRD && lane < 16) {  // a reader's gate sigmoids now (off the final path)
          float gt[4];
          bf16x4_to_f32(*reinterpret_cast<const uint2*>(gate + cta * 128 + lane * 8), gt);
          *reinterpret_cast<float4*>(smem + LP_OFF_SG + 16 * lane) =
              make_float4(__fdividef(1.f, 1.f + __expf(-gt[0])), __fdividef(1.f, 1.f + __expf(-gt[1])),
                          __fdividef(1.f, 1.f + __expf(-gt[2])), __fdividef(1.f, 1.f + __expf(-gt[3])));
        }
      }
      __syncthreads();  // queries, new rows, references
      if (cw) {
        const int seq = misc[0];
        const int k1 = min(Bk, seq + 1);  // keys [A, k1) are attended; the new one is key seq
        const int kend = min(Bk, seq);
        const float coef = p.coef * __int_as_float(misc[1]);
        // Rows past kend of this warp's last block: the new key, zeros after it.
#pragma unroll 1
        for (int j = 0; j < LP_NB; ++j) {
          const int kt = A + (warp + LP_CW * j) * LP_KB;
          if (kt + LP_KB <= kend || kt >= k1) continue;
          uint8_t* dK = ring + j * LP_STAGE;
#pragma unroll 1
          for (int i = 0; i < LP_KB / 4; ++i) {
            const int r = 4 * i + q8, key = kt + r;
            if (key < kend) continue;
            const int off = r * 128 + ((c8 ^ lswz(r)) << 4);
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
            if (key < k1) {
              kv = *reinterpret_cast<const uint4*>(smem + LP_OFF_NK + c8 * 16);
              vv = *reinterpret_cast<const uint4*>(smem + LP_OFF_NK + 128 + c8 * 16);
            }
            *reinterpret_cast<uint4*>(dK + off) = kv;
            *reinterpret_cast<uint4*>(dK + LP_KB * 128 + off) = vv;
          }
        }
        // Q^T fragments (B of m16n8k32): qb[h][ks][0] holds dims 32ks + 4t .. + 3 of query head
        // 8h + g, qb[h][ks][1] dims + 16.
        uint32_t qb[2][2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            qb[h][ks][0] = *reinterpret_cast<const uint32_t*>(smem + LP_OFF_Q + (8 * h + g) * 64 + 32 * ks + 4 * t);
            qb[h][ks][1] = *reinterpret_cast<const uint32_t*>(smem + LP_OFF_Q + (8 * h + g) * 64 + 32 * ks + 16 + 4 * t);
          }

        // Each block as it lands. Lane (g, t): S^T rows (keys) g, g + 8, columns (query heads of
        // KV head h) 2t, 2t + 1; O^T rows dims 8g + 2m (+ 1 for c2, c3), the same two columns.
        float O[2][4][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int m = 0; m < 4; ++m) O[h][m][0] = O[h][m][1] = O[h][m][2] = O[h][m][3] = 0.f;
        float mx[2][2], ls[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) mx[h][0] = mx[h][1] = -INFINITY, ls[h][0] = ls[h][1] = 0.f;
        // ldmatrix rows: lane L reads key (L & 7) + 8 ((L >> 3) & 1), chunk + (L >> 4)
        const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1), lch = lane >> 4;
#pragma unroll 1
        for (int j = 0; j < LP_NB; ++j) {
          const int kt = A + (warp + LP_CW * j) * LP_KB;
          if (kt >= k1) break;
          if (j == 0)
            cp_wait<LP_NB - 1>();
          else if (j == 1)
            cp_wait<LP_NB - 2>();
          else
            cp_wait<0>();
          __syncwarp();  // block j has landed, for every lane's copies (and its stores)
          if (wprof) wprof[1 + 2 * j] = static_cast<long long>(gtimer());
          if (kProf && (p.flags & 2)) continue;  // debug: no compute
          const uint32_t stK = ring_s + j * LP_STAGE;
          const uint8_t* stV = ring + j * LP_STAGE + LP_KB * 128;
          float S[2][4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            S[h][0] = S[h][1] = S[h][2] = S[h][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t a[4];
              lp_ldsm4(stK + lrow * 128 + (((4 * h + 2 * ks + lch) ^ lswz(lrow)) << 4), a);
              lp_mma8(S[h], a, qb[h][ks][0], qb[h][ks][1]);
            }
          }
          // Online softmax in log2 units scaled by coef (> 0); P times 2^8 (F16 headroom).
          const bool mask = kt + LP_KB > k1;
          uint32_t pb[2][2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (mask) {
              if (kt + g >= k1) S[h][0] = S[h][1] = -INFINITY;
              if (kt + g + 8 >= k1) S[h][2] = S[h][3] = -INFINITY;
            }
            float al[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              float b = fmaxf(S[h][c], S[h][c + 2]);
              b = fmaxf(b, __shfl_xor_sync(FULL, b, 4));
              b = fmaxf(b, __shfl_xor_sync(FULL, b, 8));
              b = fmaxf(b, __shfl_xor_sync(FULL, b, 16));
              const float mn = fmaxf(mx[h][c], b * coef);
              const float mu = mn == -INFINITY ? 0.f : mn;
              al[c] = ex2(mx[h][c] - mu);
              mx[h][c] = mn;
              const float sh = 8.f - mu;
              S[h][c] = ex2(fmaf(S[h][c], coef, sh));
              S[h][c + 2] = ex2(fmaf(S[h][c + 2], coef, sh));
              ls[h][c] = ls[h][c] * al[c] + S[h][c] + S[h][c + 2];
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              O[h][m][0] *= al[0];
              O[h][m][1] *= al[1];
              O[h][m][2] *= al[0];
              O[h][m][3] *= al[1];
            }
            // P^T's B fragments (keys 2t, 2t + 1 | 2t + 8, 2t + 9; head g): transposes of S^T's
            pb[h][0] = lp_movt(f16pair(S[h][0], S[h][1]));
            pb[h][1] = lp_movt(f16pair(S[h][2], S[h][3]));
          }
          // O^T += V^T P^T per KV head h: A rows g and g + 8 of m-tile m are dims 8g + 2m and
          // 8g + 2m + 1, so a lane reads 8 bytes (dims 8g .. 8g + 7) of 4 keys and pairs them.
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int cb = 4 * h + (g >> 1), ho = (g & 1) * 8;
            uint2 v[4];  // keys 2t, 2t + 1, 2t + 8, 2t + 9
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              const int r = 2 * t + (kk & 1) + 8 * (kk >> 1);
              v[kk] = *reinterpret_cast<const uint2*>(stV + r * 128 + ((cb ^ lswz(r)) << 4) + ho);
            }
            uint32_t a[4][4];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const uint32_t x0 = half ? v[0].y : v[0].x, x1 = half ? v[1].y : v[1].x;
              const uint32_t x2 = half ? v[2].y : v[2].x, x3 = half ? v[3].y : v[3].x;
              a[2 * half][0] = lp_e2h(x0, x1, 0xC480);
              a[2 * half][1] = lp_e2h(x0, x1, 0xD591);
              a[2 * half + 1][0] = lp_e2h(x0, x1, 0xE6A2);
              a[2 * half + 1][1] = lp_e2h(x0, x1, 0xF7B3);
              a[2 * half][2] = lp_e2h(x2, x3, 0xC480);
              a[2 * half][3] = lp_e2h(x2, x3, 0xD591);
              a[2 * half + 1][2] = lp_e2h(x2, x3, 0xE6A2);
              a[2 * half + 1][3] = lp_e2h(x2, x3, 0xF7B3);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) mma16(O[h][m], a[m][0], a[m][1], a[m][2], a[m][3], pb[h][0], pb[h][1]);
          }
          if (wprof) wprof[2 + 2 * j] = static_cast<long long>(gtimer()) + (O[0][0][0] == 12345.f ? 1 : 0);
        }
        // The warp's state, rescaled to each row's reference (log2 units, and the 2^8 the block's
        // P carries undone), into its first two stages for the CTA's sum. A warp with a row whose
        // max is past LP_RANGE above the reference instead lists its piece (m, l, O^T as rows of
        // 64 dims) for the last CTA to merge exactly.
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            ls[h][c] += __shfl_xor_sync(FULL, ls[h][c], 4);
            ls[h][c] += __shfl_xor_sync(FULL, ls[h][c], 8);
            ls[h][c] += __shfl_xor_sync(FULL, ls[h][c], 16);
          }
        float fs[2][2];
        bool bigw = false;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const float e = mx[h][c] - Rs[8 * h + 2 * t + c] - 8.f;
            bigw |= mx[h][c] != -INFINITY && (e > LP_RANGE || (p.flags & 4));  // flags 4: test the slow path
            fs[h][c] = mx[h][c] == -INFINITY ? 0.f : ex2(e);
          }
        float* fb = reinterpret_cast<float*>(ring);  // the warp's first two stages: l (16), then O as rows of 64
        __syncwarp();
        if (!__any_sync(FULL, bigw)) {
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              if (g == 0) fb[8 * h + 2 * t + c] = fs[h][c] * ls[h][c];
#pragma unroll
              for (int hf = 0; hf < 2; ++hf)  // in fragment order (no bank conflicts): dims 8g + 4hf ..
                *reinterpret_cast<float4*>(fb + 16 + (((2 * h + c) * 2 + hf) * 32 + lane) * 4) =
                    make_float4(fs[h][c] * O[h][2 * hf][c], fs[h][c] * O[h][2 * hf][c + 2], fs[h][c] * O[h][2 * hf + 1][c],
                                fs[h][c] * O[h][2 * hf + 1][c + 2]);
            }
        } else {
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              if (g == 0) fb[8 * h + 2 * t + c] = 0.f;
#pragma unroll
              for (int hf = 0; hf < 2; ++hf)
                *reinterpret_cast<float4*>(fb + 16 + (((2 * h + c) * 2 + hf) * 32 + lane) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          const int slot = cta * LP_CW + warp;
          float* pc = p.pieces + static_cast<size_t>(slot) * LP_PIECE;
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              if (g == 0) {
                pc[1024 + 8 * h + 2 * t + c] = mx[h][c];
                pc[1040 + 8 * h + 2 * t + c] = ls[h][c];
              }
#pragma unroll
              for (int m = 0; m < 4; ++m)
                *reinterpret_cast<float2*>(pc + (8 * h + 2 * t + c) * 64 + 8 * g + 2 * m) = make_float2(O[h][m][c], O[h][m][c + 2]);
            }
          if (lane == 0) atomicOr(misc + 9, 1 << warp);
        }
      }
    }

    // ---- After the blocks: threads 0..255 (row, 4 dims) fold the warps' rescaled states and
    // store the CTA's partial into its own slot, every word != LP_SENT (-0.0f), so the readers
    // spin on the data itself: no fence, no counter. CTA k < LP_NRD reads row k of every slot,
    // each word as it lands (then puts LP_SENT back for the next call), sums, writes row k.
    lp_bar(2, LP_NT);  // the warps' states are in shared memory
    if (prof) prof[3] = static_cast<long long>(gtimer());
    const int flo = misc[9];  // this CTA's flagged warps (pieces written)
    float* red = reinterpret_cast<float*>(smem + 4224);  // in warp 0's ring past its state: 16 x 16 float4, l[16], own row
    if (tid < 256) {
      // the warps' fragment order: float4 (2h + c) * 2 + hf of lane (g, t) holds dims 8g + 4hf .. of row 8h + 2t + c
      const int k = tid >> 5, row = 8 * (k >> 2) + 2 * (lane & 3) + ((k >> 1) & 1), d0 = 8 * (lane >> 2) + 4 * (k & 1);
      const bool lead = (lane >> 2) == 0 && (k & 1) == 0;  // one thread per row: its l and canary
      float4 v[LP_CW];
      float lw[LP_CW];
#pragma unroll
      for (int w = 0; w < LP_CW; ++w) {
        const float* wb = reinterpret_cast<const float*>(smem + w * LP_NB * LP_STAGE);
        v[w] = *reinterpret_cast<const float4*>(wb + 16 + tid * 4);
        lw[w] = wb[row];
      }
#pragma unroll
      for (int w = 0; w < LP_CW; ++w) {
        o.x += v[w].x;
        o.y += v[w].y;
        o.z += v[w].z;
        o.w += v[w].w;
        l += lw[w];
      }
      if (row == cta) {  // a reader's own row stays here
        *reinterpret_cast<float4*>(red + 1040 + d0) = o;
        if (lead) red[1104] = l;
      } else {
        float* sl = p.acc + static_cast<size_t>(cta) * LP_SLOT;
        if (flo != 0 && lead) __threadfence();  // the flagged pieces before this row's flag word
        lp_st4r(sl + row * 64 + d0, make_float4(lp_nz(o.x), lp_nz(o.y), lp_nz(o.z), lp_nz(o.w)));
        if (lead) lp_st2r(sl + 1024 + 2 * row, make_float2(lp_nz(l), __int_as_float(flo)));  // the row's canary
      }
    }
    if (prof) prof[4] = static_cast<long long>(gtimer());
    if (cta >= LP_NRD) return;

    // A reader: half-warp sg takes sources sg + 32 i (i < LP_NSRC), lane dc their dims 4 dc ..
    // Lane i polls source i's canary (its l and flag word); a source's data is read once its
    // canary has landed, or right away when it is the half-warp's last: a short loop with few
    // loads in flight, which costs the gathers still in flight and the issue slots little.
    const int dc = tid & 15, sg = tid >> 4;
    int* fwl = reinterpret_cast<int*>(smem + 9472);  // each source's flag word (warp 0's ring, past red)
    unsigned all = 0u;
#pragma unroll
    for (int i = 0; i < LP_NSRC; ++i)
      if (sg + 32 * i < G && sg + 32 * i != cta) all |= 1u << i;
    unsigned pend = all, dd = 0u, dq = 0u;  // canaries to come; data done (this lane); data to read
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
    int myf = 0;
    const int cs = sg + 32 * dc;  // lane dc < LP_NSRC: the source whose canary it polls
    float* csl = p.acc + static_cast<size_t>(cs) * LP_SLOT + 1024 + 2 * cta;
#pragma unroll 1
    while (__any_sync(FULL, (pend | (all & ~dd)) != 0u)) {
      const unsigned want = dq | (__popc(pend) <= 5 ? pend & ~dd : 0u);
      const float2 c = lp_ld2rp(csl, dc < LP_NSRC && ((pend >> dc) & 1));
      float4 x[LP_NSRC];
#pragma unroll
      for (int i = 0; i < LP_NSRC; ++i)
        x[i] = lp_ld4rp(p.acc + static_cast<size_t>(sg + 32 * i) * LP_SLOT + cta * 64 + dc * 4, (want >> i) & 1);
      const bool cok = dc < LP_NSRC && ((pend >> dc) & 1) && !lp_sent(c.x) && !lp_sent(c.y);
      if (cok) {
        la += c.x;
        fwl[cs] = __float_as_int(c.y);
        myf |= __float_as_int(c.y);
        __stcg(reinterpret_cast<float2*>(csl), make_float2(-0.f, -0.f));
      }
      const unsigned rdy = (__ballot_sync(FULL, cok) >> (lane & 16)) & ((1u << LP_NSRC) - 1u);
      pend &= ~rdy;
#pragma unroll
      for (int i = 0; i < LP_NSRC; ++i) {
        if (!((want >> i) & 1) || lp_sent(x[i].x) || lp_sent(x[i].y) || lp_sent(x[i].z) || lp_sent(x[i].w)) continue;
        dd |= 1u << i;
        a.x += x[i].x;
        a.y += x[i].y;
        a.z += x[i].z;
        a.w += x[i].w;
        __stcg(reinterpret_cast<float4*>(p.acc + static_cast<size_t>(sg + 32 * i) * LP_SLOT + cta * 64 + dc * 4),
               make_float4(-0.f, -0.f, -0.f, -0.f));
      }
      dq = (dq | rdy) & ~dd;
    }
    if (prof) prof[5] = static_cast<long long>(gtimer());
    if (tid == 0) fwl[cta] = flo;
    la += __shfl_xor_sync(FULL, la, 1);  // the half-warp's l: lanes 0 .. LP_NSRC - 1
    la += __shfl_xor_sync(FULL, la, 2);
    la += __shfl_xor_sync(FULL, la, 4);
    if (prof) prof[5] = static_cast<long long>(gtimer());
    // The sum: source-group pairs by shuffle, then the 16 warps (and the own row) in shared memory.
    a.x += __shfl_xor_sync(FULL, a.x, 16);
    a.y += __shfl_xor_sync(FULL, a.y, 16);
    a.z += __shfl_xor_sync(FULL, a.z, 16);
    a.w += __shfl_xor_sync(FULL, a.w, 16);
    la += __shfl_xor_sync(FULL, la, 16);
    if (lane < 16) {
      *reinterpret_cast<float4*>(red + (warp * 16 + dc) * 4) = a;
      if (dc == 0) red[1024 + warp] = la;
    }
    const bool anyf = __syncthreads_or(myf != 0 || flo != 0);
    const float vs = __int_as_float(misc[2]) * 256.f;  // V^T's F16 carry 2^-8
    if (!anyf) {
      if (warp == 0) {
        float4 r = *reinterpret_cast<const float4*>(red + 1040 + dc * 4);
        float lr = red[1104];
#pragma unroll
        for (int w = 0; w < LP_W; ++w) {
          const float4 q = *reinterpret_cast<const float4*>(red + (w * 16 + dc) * 4);
          r.x += q.x;
          r.y += q.y;
          r.z += q.z;
          r.w += q.w;
          lr += red[1024 + w];
        }
        if (prof) prof[6] = static_cast<long long>(gtimer());
        lp_finalize_sg(p.out, *reinterpret_cast<const float4*>(smem + LP_OFF_SG + 16 * dc), cta, dc, r, lr, vs);
        if (prof) prof[7] = static_cast<long long>(gtimer());
      }
      return;
    }
    // Flagged (rare): the pieces' list, then the exact merge. Warp 1's ring is free now.
    int* list = reinterpret_cast<int*>(smem + LP_NB * LP_STAGE);
    if (tid < G)
      for (int m = fwl[tid]; m; m &= m - 1) list[atomicAdd(misc + 10, 1)] = tid * LP_CW + __ffs(m) - 1;
    __syncthreads();
    if (warp == 0) {
      float4 r = *reinterpret_cast<const float4*>(red + 1040 + dc * 4);
      float lr = red[1104];
#pragma unroll 1
      for (int w = 0; w < LP_W; ++w) {
        const float4 q = *reinterpret_cast<const float4*>(red + (w * 16 + dc) * 4);
        r.x += q.x;
        r.y += q.y;
        r.z += q.z;
        r.w += q.w;
        lr += red[1024 + w];
      }
      __threadfence();  // the pieces after their flag words
      lp_exact(p.pieces, list, misc[10], p.out, gate, vs, cta, dc, lr > 0.f ? Rs[cta] + 8.f : -INFINITY, r, lr);
    }
  }
}

static int launch_lp1(const LPP& p, cudaStream_t stream) {
  static bool done = false;
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(lp1_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, LP_SMEM);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(lp1_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, LP_SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    done = true;
  }
  if (p.page == 1)
    lp1_kernel<true><<<p.G, LP_NT, LP_SMEM, stream>>>(p);
  else
    lp1_kernel<false><<<p.G, LP_NT, LP_SMEM, stream>>>(p);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace muse

// G > 0 selects the balanced mode on G CTAs; otherwise P = U clusters of csize CTAs per unit.
int muse_attn_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                     int64_t vs, int64_t invf, int64_t out, int64_t ws, int64_t cnt, int64_t cap, int64_t L,
                     int64_t B, int64_t Hq, int64_t Hkv, int64_t page, int64_t max_pages, int64_t window,
                     int64_t rope, int64_t U, int64_t csize, int64_t P, int64_t G, double coef, int64_t prof,
                     int64_t occ, int64_t balw, int64_t stream) {
  muse::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.seq_lens = reinterpret_cast<const int*>(seq);
  p.cache_loc = reinterpret_cast<const long long*>(loc);
  p.k_scale = reinterpret_cast<const float*>(ks);
  p.v_scale = reinterpret_cast<const float*>(vs);
  p.inv_freq = reinterpret_cast<const float*>(invf);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.wso = reinterpret_cast<float*>(ws);
  p.wsm = p.wso + cap * 64;
  p.wsl = p.wsm + cap;
  p.cnt = reinterpret_cast<int*>(cnt);
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.page = static_cast<int>(page);
  p.page_shift = -1;
  for (int s = 0; s < 31; ++s)
    if ((1LL << s) == page) p.page_shift = s;
  p.max_pages = static_cast<int>(max_pages);
  p.window = static_cast<int>(window);
  p.rope = static_cast<int>(rope);
  p.U = static_cast<int>(U);
  p.csize = static_cast<int>(csize);
  p.B = static_cast<int>(B);
  p.G = static_cast<int>(G);
  p.coef = static_cast<float>(coef);
  p.prof = reinterpret_cast<long long*>(prof);
  p.bal_w = static_cast<int>(balw);
  const int NG = static_cast<int>(Hkv / 2);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (occ > 0) {
    // The occupancy mode on G CTAs, q_len 1 only; occ picks (warps, stages per warp).
    if (L != 1 || B * NG > muse::MAXU || G <= 0) return -3;
    p.oflags = static_cast<int>(occ >> 8);
    switch (occ & 255) {
      case 1: return muse::launch_occ<8, 3>(p, st);
      case 2: return muse::launch_occ<9, 3>(p, st);
      case 3: return muse::launch_occ<4, 3>(p, st);
      case 4: return muse::launch_occ<12, 2>(p, st);
      case 5: return muse::launch_occ<10, 2>(p, st);
      case 6: return B * NG == 1 ? muse::launch_b1k<10, 2, 2>(p, st) : -3;
      case 7: return B * NG == 1 ? muse::launch_b1k<10, 2, 1>(p, st) : -3;
      default: return -3;
    }
  }
  if (G > 0) {
    if (B * NG > muse::MAXU) return -2;
    if (L == 1) return muse::launch_bal<1>(p, st);
    if (L == 8)
      return window > 0 ? muse::launch_bal<8, 1>(p, st)
                        : muse::launch_bal<8>(p, st);
    return -1;
  }
  if (L == 1) return muse::launch<1>(p, static_cast<int>(B), NG, static_cast<int>(P), st);
  if (L == 8)
    return window > 0 ? muse::launch<8, 1>(p, static_cast<int>(B), NG, static_cast<int>(P), st)
                      : muse::launch<8>(p, static_cast<int>(B), NG, static_cast<int>(P), st);
  return -1;
}

int64_t muse_attn_max_clusters(int64_t L, int64_t csize) {
  if (L == 1) return muse::max_clusters<1>(static_cast<int>(csize));
  if (L == 8) return muse::max_clusters<8>(static_cast<int>(csize));
  return -1;
}

// The sliding-window mode: cs CTAs (a cluster) per (request, KV head, token half at L = 8);
// cvt picks the E4M3 -> F16 conversion (0: cvt, 1: integer ops).
int muse_v1f_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
                    int64_t invf, int64_t out, int64_t ws, int64_t cnt, int64_t Hq, int64_t Hkv, int64_t max_pages,
                    int64_t rope, double coef, int64_t prof, int64_t stream) {
  muse::Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.seq_lens = reinterpret_cast<const int*>(seq);
  p.cache_loc = reinterpret_cast<const long long*>(loc);
  p.k_scale = reinterpret_cast<const float*>(ks);
  p.v_scale = reinterpret_cast<const float*>(vs);
  p.inv_freq = reinterpret_cast<const float*>(invf);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.wso = reinterpret_cast<float*>(ws);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.page = 1;
  p.page_shift = 0;
  p.max_pages = static_cast<int>(max_pages);
  p.rope = static_cast<int>(rope);
  p.B = 1;
  p.coef = static_cast<float>(coef);
  p.prof = reinterpret_cast<long long*>(prof);
  if (Hq != 8 * Hkv || Hkv < 1 || Hkv > 2) return -3;
  return muse::launch_v1f(p, reinterpret_cast<cudaStream_t>(stream));
}

int muse_slide_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                      int64_t vs, int64_t invf, int64_t out, int64_t L, int64_t B, int64_t Hq, int64_t Hkv,
                      int64_t page, int64_t max_pages, int64_t window, int64_t rope, int64_t cs, int64_t cvt,
                      int64_t pair, double coef, int64_t prof, int64_t pd, int64_t stream) {
  muse::Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.seq_lens = reinterpret_cast<const int*>(seq);
  p.cache_loc = reinterpret_cast<const long long*>(loc);
  p.k_scale = reinterpret_cast<const float*>(ks);
  p.v_scale = reinterpret_cast<const float*>(vs);
  p.inv_freq = reinterpret_cast<const float*>(invf);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.page = static_cast<int>(page);
  p.page_shift = -1;
  for (int s = 0; s < 31; ++s)
    if ((1LL << s) == page) p.page_shift = s;
  p.max_pages = static_cast<int>(max_pages);
  p.window = static_cast<int>(window);
  p.rope = static_cast<int>(rope);
  p.B = static_cast<int>(B);
  p.coef = static_cast<float>(coef);
  p.prof = reinterpret_cast<long long*>(prof);
  p.sw_cs = static_cast<int>(cs);
  if (cs < 1 || cs > 16 || Hq != 8 * Hkv) return -3;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  p.sw_pd = static_cast<int>(pd);
  if (cvt == 9) {  // one request at q_len 8, page size 1: v1k_kernel, a cluster of 16 CTAs per KV head
    if (L != 8 || B != 1 || page != 1) return -4;
    return muse::launch_v1k(p, st);
  }
  if (cvt == 10) {  // q_len 1, a few requests: d1k_kernel, a cluster of 16 CTAs per (request, KV head)
    if (L != 1 || p.page_shift < 0) return -4;
    return muse::launch_d1k(p, static_cast<int>(B), st);
  }
  if (cvt >= 3) {  // the wgmma kernel: L = 8, one CTA (cluster of cs) per (request, KV head)
    if (L != 8) return -4;
    const int groups = static_cast<int>(B * Hkv);
    if (cvt == 3) return muse::launch_wslide<4, 4, 32>(p, groups, st);
    if (cvt == 4) return muse::launch_wslide<3, 3, 64>(p, groups, st);
    if (cvt == 5) return muse::launch_wslide<4, 5, 32>(p, groups, st);
    if (cvt == 6) return muse::launch_wslide<2, 4, 64>(p, groups, st);
    if (cvt == 7) return muse::launch_wslide<4, 3, 32, 2>(p, groups, st);  // values converted one tile behind
    if (cvt == 8) return muse::launch_wslide<4, 4, 32, 3>(p, groups, st);
    return -5;
  }
  if (L == 1 && cvt == 2) {  // packed head pairs
    return page == 1 ? muse::launch_pslide<3, true>(p, static_cast<int>(B * Hkv / 2), st)
                     : muse::launch_pslide<3, false>(p, static_cast<int>(B * Hkv / 2), st);
  }
  if (L == 1) {
    const int groups = static_cast<int>(B * Hkv);
    return cvt ? muse::launch_slide<1, 1, false>(p, groups, st) : muse::launch_slide<1, 0, false>(p, groups, st);
  }
  if (L == 8) {
    // pair: one CTA per (request, KV head) holds all 8 tokens (warp pairs share each block).
    const int groups = static_cast<int>(B * Hkv * (pair ? 1 : 2));
    if (pair) return cvt ? muse::launch_slide<8, 1, true>(p, groups, st) : muse::launch_slide<8, 0, true>(p, groups, st);
    return cvt ? muse::launch_slide<8, 1, false>(p, groups, st) : muse::launch_slide<8, 0, false>(p, groups, st);
  }
  return -1;
}

int64_t muse_slide_max_clusters(int64_t L, int64_t csize, int64_t pair) {
  if (pair == 10) return muse::d1k_max_clusters();  // d1k_kernel (clusters of 16)
  if (pair == 3) return muse::wslide_max_clusters<4, 4, 32>(static_cast<int>(csize));
  if (pair == 4) return muse::wslide_max_clusters<3, 3, 64>(static_cast<int>(csize));
  if (pair == 5) return muse::wslide_max_clusters<4, 5, 32>(static_cast<int>(csize));
  if (pair == 6) return muse::wslide_max_clusters<2, 4, 64>(static_cast<int>(csize));
  if (pair == 7) return muse::wslide_max_clusters<4, 3, 32, 2>(static_cast<int>(csize));
  if (pair == 8) return muse::wslide_max_clusters<4, 4, 32, 3>(static_cast<int>(csize));
  if (L == 1 && pair == 2) return muse::pslide_max_clusters<3, true>(static_cast<int>(csize));
  if (L == 1) return muse::slide_max_clusters<1, 0, false>(static_cast<int>(csize));
  if (L == 8) return pair ? muse::slide_max_clusters<8, 0, true>(static_cast<int>(csize))
                          : muse::slide_max_clusters<8, 0, false>(static_cast<int>(csize));
  return -1;
}

int muse_lp1_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
                    int64_t out, int64_t acc, int64_t pieces, int64_t cnt, int64_t dummy, int64_t Tm, int64_t page,
                    int64_t G, int64_t flags, double coef, int64_t prof, int64_t stream) {
  muse::LPP p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.seq_lens = reinterpret_cast<const int*>(seq);
  p.cache_loc = reinterpret_cast<const long long*>(loc);
  p.k_scale = reinterpret_cast<const float*>(ks);
  p.v_scale = reinterpret_cast<const float*>(vs);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.acc = reinterpret_cast<float*>(acc);
  p.pieces = reinterpret_cast<float*>(pieces);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.dummy = reinterpret_cast<float*>(dummy);
  p.prof = reinterpret_cast<long long*>(prof);
  p.Tm = static_cast<int>(Tm);
  p.page = static_cast<int>(page);
  int sh = -1;
  for (int k = 0; k < 31; ++k)
    if ((1 << k) == page) sh = k;
  p.psh = sh;
  p.G = static_cast<int>(G);
  p.flags = static_cast<int>(flags);
  p.coef = static_cast<float>(coef);
  return muse::launch_lp1(p, reinterpret_cast<cudaStream_t>(stream));
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
int muse_attn_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                     int64_t vs, int64_t invf, int64_t out, int64_t ws, int64_t cnt, int64_t cap, int64_t L,
                     int64_t B, int64_t Hq, int64_t Hkv, int64_t page, int64_t max_pages, int64_t window,
                     int64_t rope, int64_t U, int64_t csize, int64_t P, int64_t G, double coef, int64_t prof,
                     int64_t occ, int64_t balw, int64_t stream);
int64_t muse_attn_max_clusters(int64_t L, int64_t csize);
int muse_slide_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                      int64_t vs, int64_t invf, int64_t out, int64_t L, int64_t B, int64_t Hq, int64_t Hkv,
                      int64_t page, int64_t max_pages, int64_t window, int64_t rope, int64_t cs, int64_t cvt,
                      int64_t pair, double coef, int64_t prof, int64_t pd, int64_t stream);
int64_t muse_slide_max_clusters(int64_t L, int64_t csize, int64_t pair);

void run(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
         int64_t invf, int64_t out, int64_t ws, int64_t cnt, int64_t cap, int64_t L, int64_t B, int64_t Hq,
         int64_t Hkv, int64_t page, int64_t max_pages, int64_t window, int64_t rope, int64_t U, int64_t csize,
         int64_t P, int64_t G, double coef, int64_t prof, int64_t occ, int64_t balw, int64_t stream) {
  const int err = muse_attn_launch(qkv, kc, vc, pt, seq, loc, ks, vs, invf, out, ws, cnt, cap, L, B, Hq, Hkv, page,
                                   max_pages, window, rope, U, csize, P, G, coef, prof, occ, balw, stream);
  TORCH_CHECK(err == 0, "muse attention launch failed with CUDA error ", err);
}

int64_t max_clusters(int64_t L, int64_t csize) { return muse_attn_max_clusters(L, csize); }

void slide(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
           int64_t invf, int64_t out, int64_t L, int64_t B, int64_t Hq, int64_t Hkv, int64_t page, int64_t max_pages,
           int64_t window, int64_t rope, int64_t cs, int64_t cvt, int64_t pair, double coef, int64_t prof,
           int64_t pd, int64_t stream) {
  const int err = muse_slide_launch(qkv, kc, vc, pt, seq, loc, ks, vs, invf, out, L, B, Hq, Hkv, page, max_pages,
                                    window, rope, cs, cvt, pair, coef, prof, pd, stream);
  TORCH_CHECK(err == 0, "muse sliding attention launch failed with CUDA error ", err);
}

int64_t slide_max_clusters(int64_t L, int64_t csize, int64_t pair) { return muse_slide_max_clusters(L, csize, pair); }
int muse_lp1_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
                    int64_t out, int64_t acc, int64_t pieces, int64_t cnt, int64_t dummy, int64_t Tm, int64_t page,
                    int64_t G, int64_t flags, double coef, int64_t prof, int64_t stream);
void lp1(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
         int64_t out, int64_t acc, int64_t pieces, int64_t cnt, int64_t dummy, int64_t Tm, int64_t page, int64_t G,
         int64_t flags, double coef, int64_t prof, int64_t stream) {
  const int err = muse_lp1_launch(qkv, kc, vc, pt, seq, loc, ks, vs, out, acc, pieces, cnt, dummy, Tm, page, G, flags,
                                  coef, prof, stream);
  TORCH_CHECK(err == 0, "muse one-shot attention launch failed with CUDA error ", err);
}

int muse_v1f_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs,
                    int64_t invf, int64_t out, int64_t ws, int64_t cnt, int64_t Hq, int64_t Hkv, int64_t max_pages,
                    int64_t rope, double coef, int64_t prof, int64_t stream);
void v1f(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs, int64_t invf,
         int64_t out, int64_t ws, int64_t cnt, int64_t Hq, int64_t Hkv, int64_t max_pages, int64_t rope, double coef,
         int64_t prof, int64_t stream) {
  const int err = muse_v1f_launch(qkv, kc, vc, pt, seq, loc, ks, vs, invf, out, ws, cnt, Hq, Hkv, max_pages, rope, coef,
                                  prof, stream);
  TORCH_CHECK(err == 0, "muse v1f attention launch failed with CUDA error ", err);
}
"""

LOG2E = 1.4426950408889634
_EXT = None
_MAXC = {}
_SWMAXC = {}
_WS = {}
_INV_FREQ = {}
_PLANS = {}
_WS_ROWS = 1 << 16
_CNT = 1 << 18  # counters; from 32768 on b1k_kernel's accumulators, from 131072 on attn_kernel's (B = 1)


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(name="muse_attn_v22d", cpp_sources=CPP_SRC,
                           cuda_sources=("#define MUSE_PROF\n" if DEBUG else "") + CUDA_SRC,
                           functions=["run", "max_clusters", "slide", "slide_max_clusters", "lp1", "v1f"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                           verbose=False)
        for length in (1, 8):
            for cs in (1, 2, 4, 8, 16):
                _MAXC[(length, cs)] = int(_EXT.max_clusters(length, cs))
        for length, pair in ((1, 0), (1, 2), (8, 0), (8, 1), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8)):
            for cs in range(2, 17):
                _SWMAXC[(length, cs, pair)] = int(_EXT.slide_max_clusters(length, cs, pair))
        _SWMAXC[(1, 16, 10)] = int(_EXT.slide_max_clusters(1, 16, 10))  # d1k_kernel
        print("muse attention: max active clusters", _MAXC, "sliding", _SWMAXC, flush=True)
    return _EXT


def _workspace(device):
    ws = _WS.get(device)
    if ws is None:
        ws = (torch.empty(_WS_ROWS * 66, dtype=torch.float32, device=device),
              torch.zeros(_CNT, dtype=torch.int32, device=device))
        _WS[device] = ws
    return ws


def _inv_freq(theta, device):
    key = (theta, device)
    t = _INV_FREQ.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, dtype=torch.float32, device=device)
        _INV_FREQ[key] = t
    return t


_V1F = True  # one request at q_len 8, full attention, page size 1: v1f_kernel (7 clusters of 8 CTAs per KV head)
_V1F_WS = {}


def _v1f_workspace(device):
    ws = _V1F_WS.get(device)
    if ws is None:
        ws = (torch.full((2 * 8 * 7 * 8 * 66,), -1, dtype=torch.int32, device=device).view(torch.float32),
              torch.zeros(16, dtype=torch.int32, device=device))  # all-ones words: free
        _V1F_WS[device] = ws
    return ws


_FORCE_PLAN = None  # (csize, units, G): the self-test's plan sweep
_PROF = None  # debug: int64 buffer the kernel stamps tile timings into
_SMS = {}
MAXU = 64  # units (request, KV-head group) the balanced mode takes


def _sms(device):
    n = _SMS.get(device)
    if n is None:
        n = _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return n


# Plan cost model (microseconds), a least-squares fit to the self-test's sweep of every plan on
# the scored shapes (H200, two runs; mean error ~7%). Terms: per tile of the busiest CTA (its pipeline is
# latency bound), the data all CTAs move per tile step, a global merge (across clusters, or
# of balanced pieces) with its volume (rows x pieces x 264 bytes the last CTA reads), a
# cluster's distributed shared memory merge, and the balanced mode's segment bookkeeping.
_COST = {"tile1": 0.743, "tile8": 1.219, "mb": 0.038, "gmerge": 2.3, "vol": 3.0, "dsmem": -0.27, "bal": 3.69}


def _plan_cost(length, groups, keys, csize, units, G, sms, full=False):
    c = _COST
    rows = 16 * length
    if G:
        # Page tables are sized for the longest request; the balanced mode splits the actual
        # keys evenly, so it pays for the mean length (~93% of the longest under agentic spread).
        ctas, per = G, -(-int(groups * keys * (0.93 if full else 1.0)) // G)
        pieces, nr = -(-G // groups) + 1, rows
    else:
        ctas, per = groups * csize * units, -(-keys // (csize * units))
        pieces, nr = units, rows // csize
    tiles = -(-per // 64)
    t = tiles * (c["tile1"] if length == 1 else c["tile8"]) + c["mb"] * tiles * 16384 * min(ctas, sms) / 1e6
    if G or units > 1:
        t += c["gmerge"] + c["vol"] * nr * pieces * 264 / 1e5
    if csize > 1:
        t += c["dsmem"]
    if G:
        t += c["bal"]
    return t


def _unit_keys(length, window, max_ctx):
    return (min(window, max_ctx) + length - 1) if window else (max_ctx + length)


def _plans(length, batch, groups_per_req, window, max_ctx, sms):
    """Feasible plans with their modelled cost, cheapest first: (csize, units, 0) when all the
    clusters fit on the GPU at once, and (0, 0, G) balanced over G CTAs."""
    keys = _unit_keys(length, window, max_ctx)
    groups = batch * groups_per_req
    out = []
    for csize in (16, 8, 4, 2, 1):
        cap = _MAXC.get((length, csize), 0)
        units = 1
        while groups * units <= cap and groups * units * 16 * length <= _WS_ROWS:
            if keys < 64 * csize * units and units > 1:
                break  # no CTA would get a whole tile
            out.append((_plan_cost(length, groups, keys, csize, units, 0, sms, not window), (csize, units, 0)))
            units += 1
    if groups <= MAXU:
        for G in (sms, sms // 2):
            if G >= 2 and groups * keys >= 64 * G:
                out.append((_plan_cost(length, groups, keys, 0, 0, G, sms, not window), (0, 0, G)))
    out.sort(key=lambda x: x[0])
    return out


def _sweep_plans(length, batch, groups_per_req, window, max_ctx, sms):
    """The self-test's alternatives: per cluster size the most clusters per unit that fit, half
    that and one, then the balanced mode."""
    keys = _unit_keys(length, window, max_ctx)
    groups = batch * groups_per_req
    out = []
    for csize in (16, 8, 4, 2, 1):
        most = min(_MAXC.get((length, csize), 0), _WS_ROWS // (16 * length)) // groups
        most = min(most, max(1, -(-keys // (64 * csize))))
        for units in sorted({most, (most + 1) // 2, 1}, reverse=True):
            if units >= 1 and groups * units <= _MAXC.get((length, csize), 0):
                out.append((csize, units, 0))
    if groups <= MAXU:
        for G in (sms, sms // 2):
            if G >= 2 and groups * keys >= 64 * G:
                out.append((0, 0, G))
    return out


def _plan(length, batch, groups_per_req, window, max_ctx, sms):
    """(csize, units, G) from shapes only: G > 0 is the balanced mode on G CTAs; otherwise each
    unit gets units clusters of csize CTAs."""
    if _FORCE_PLAN is not None:
        return _FORCE_PLAN
    key = (length, batch, groups_per_req, window, max_ctx)
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    # Plans measured best on Hopper (tune.py sweep over every feasible plan) where the cost model misses.
    long_ctx = max_ctx >= (window if window else 65536)
    tuned = _TUNED.get((length, batch, groups_per_req, bool(window))) if long_ctx else None
    if tuned is not None and tuned in [p for _, p in _plans(length, batch, groups_per_req, window, max_ctx, sms)]:
        _PLANS[key] = tuned
        return tuned
    # q_len 8 full attention: the balanced mode on every SM for four or more units once each CTA
    # gets 16 or more tiles (its spread merge and weighted split beat the cluster plans there:
    # measured B = 4 .. 48, contexts 40K .. 120K; at B = 2 a unit's 66 pieces make the merge slow).
    if (length == 8 and not window and 4 <= batch * groups_per_req <= MAXU
            and batch * groups_per_req * (max_ctx + length) >= 64 * 16 * sms):
        _PLANS[key] = (0, 0, sms)
        return _PLANS[key]
    cands = _plans(length, batch, groups_per_req, window, max_ctx, sms)
    plan = cands[0][1] if cands else (1, 1, 0)
    _PLANS[key] = plan
    if DEBUG:
        print(f"muse attention plan L={length} B={batch} groups={groups_per_req} window={window} max_ctx={max_ctx}:"
              f" {plan}", flush=True)
    return plan


# q_len 8 balanced mode: key slots each unit's end weighs in the split. The CTA holding a unit's last
# keys merges the unit when the other pieces are in (its own tail piece needs no publishing), so it
# takes about a merge's and a second segment's worth of keys fewer. At most 1/8 of a CTA's keys.
_BAL_W = 768


def _bal_w(length, batch, groups_per_req, max_ctx, G):
    if length != 8 or G <= 0:
        return 0
    return max(0, min(_BAL_W, batch * groups_per_req * (max_ctx + length) // (8 * G)))


_TUNED = {(1, 16, 1, True): (4, 1, 0), (8, 16, 1, True): (4, 1, 0)}
_FORCE_OCC = None  # the self-test's occupancy-mode variant (0: off)
_FORCE_FLAGS = None  # the occupancy mode's flags (occ_kernel's p.oflags), None: by shape
# Occupancy-mode variants: (warps per CTA, stages per warp, CTAs per SM).
_OCC = {1: (8, 3, 1), 2: (9, 3, 1), 3: (4, 3, 2), 4: (12, 2, 1), 5: (10, 2, 1), 6: (10, 2, 1), 7: (10, 2, 1)}
_B1K = 6  # one unit (q_len 1, full): b1k_kernel (variants 6, 7), 0: off


def _occ(length, batch, groups_per_req, window):
    """The occupancy mode's variant for these shapes, or 0: q_len 1 full attention."""
    if _FORCE_OCC is not None:
        return _FORCE_OCC
    if _FORCE_PLAN is not None:
        return 0
    units = batch * groups_per_req
    if length != 1 or window or units > MAXU:
        return 0
    # Few units split each over every CTA (merged in two levels): ten warps of two stages keep a
    # warp's blocks at two there. Four or more units: eight warps of three stages.
    if units == 1 and _B1K:
        return _B1K
    return 5 if units < 4 else 4  # (12 warps x 2 stages: +4-5% d16f/d32f on the H200)


def _occ_flags(batch, groups_per_req, window):
    """occ_kernel's p.oflags: with fewer than four units (each split over every CTA), the other
    warps prepare the queries while warp 0 reads the lengths (8), the merge is one level spread
    over the last 16 CTAs to finish (16), and the others warm its code for the next call (32)."""
    if _FORCE_FLAGS is not None:
        return _FORCE_FLAGS
    return 8 | 16 | 32 if batch * groups_per_req < 4 else 0


def _occ_ctas(v, length, batch, groups_per_req, window, max_ctx, sms):
    """CTAs for occupancy variant v: about one 32-key block per warp at the largest lengths
    these shapes allow, at most the CTAs that fit on the GPU at once."""
    w, nsw, cps = _OCC[v]
    keys = (min(window, max_ctx) if window else max_ctx) + length
    total = batch * groups_per_req * keys
    return max(1, min(sms * cps, -(-total // (w * 32))))


_FORCE_SLIDE = None  # the self-test's sliding-mode override: (cs, cvt, pair[, pd]), or False for the older modes
# The wgmma sliding kernel for q_len 8: 4 warpgroups of 32-key tiles, each tile's values converted one
# tile behind its copies, cvt 7 with 3 stages while a warpgroup gets at most _WSLIDE_DEEP[1] tiles, else
# cvt 8 with 4; each CTA with at least _WSLIDE_MINK keys (tune_slide_sl1.py at 1755 MHz over cvt 3: v1s
# 5.9%, v16s 3.7%, v32s 4.9% faster).
_WSLIDE = (7, 0)
_WSLIDE_DEEP = (8, 2)
_WSLIDE_MINK = 160
_SLIDE_CVT = 0  # E4M3 -> F16 conversion of the sliding mode: 0 cvt, 1 integer ops
_PSLIDE = True  # q_len 1: the packed kernel (a CTA per request and KV-head pair) from _PSLIDE_MING pairs on
_PSLIDE_MING = 8  # (fewer: slide_kernel per KV head, at B 2-6 4-20% faster; tune_slide_sl1.py at 1755 MHz)
_SPTMAX = 2304  # keys of a sliding-mode chunk the kernel's page-table copy holds
_V1K = True  # one request at q_len 8, page size 1: v1k_kernel
_V1K_FLAGS = 0  # experiments (p.sw_pd)
_D1K = True  # q_len 1, as many requests as one wave of its clusters holds: d1k_kernel


def _slide_cs(length, batch, hkv, window, max_ctx, sms, pair, mink=64):
    """CTAs (one cluster) per group of the sliding mode, or 0 if a chunk would not fit: the most
    that keep every group's cluster on the GPU in one wave, each CTA with at least mink keys."""
    groups = batch * hkv * (2 if length == 8 and not pair else 1) // (2 if length == 1 and pair == 2 else 1)
    keys = min(window, max_ctx) + length - 1
    for cs in range(16, 1, -1):
        if groups * cs <= sms and groups <= _SWMAXC.get((length, cs, pair), 0) and keys >= mink * cs:
            break
    else:
        cs = 1
    return cs if -(-keys // cs) <= _SPTMAX else 0


def _slide_plan(length, batch, hkv, window, max_ctx, sms, page=0):
    """(cs, cvt, pair) of the sliding mode, or None when it does not apply."""
    if _FORCE_SLIDE is not None:
        return _FORCE_SLIDE or None
    if (_V1K and length == 8 and batch == 1 and hkv <= 2 and page == 1
            and -(-(min(window, max_ctx) + 7) // 16) <= 144):
        return (16, 9, 1, _V1K_FLAGS)  # v1k_kernel: a cluster of 16 CTAs per KV head, one key chunk each
    if (_D1K and length == 1 and batch * hkv <= _SWMAXC.get((1, 16, 10), 0) and page & (page - 1) == 0
            and -(-min(window, max_ctx) // 16) <= 128):
        # d1k_kernel: a cluster of 16 CTAs per (request, KV head), one key chunk each (B 1-8 at 1755
        # MHz: 2.9-4.8 us vs 5.4-6.4 for slide_kernel / pslide; at B 12, past one wave, 8.3 vs 7.0)
        return (16, 10, 0)
    if length == 1:
        if _PSLIDE and batch * hkv // 2 >= _PSLIDE_MING:  # KV-head pairs packed: whole 128-byte rows
            cs = _slide_cs(1, batch, hkv, window, max_ctx, sms, 2)
            # Of the one-wave cluster sizes, the largest power of two that still has every block of a
            # CTA's chunk in flight at once (at most 3 per warp: the ring's stages).
            for c in (8, 4, 2):
                if c <= cs and -(-(min(window, max_ctx) // c + 1) // 32) <= 3 * 8:
                    cs = c
                    break
            if cs:
                return (cs, 2, 2)
        cs = _slide_cs(1, batch, hkv, window, max_ctx, sms, 0)
        if cs > 2:  # a power of two here too (B 4: cs 8 6% faster than 9)
            cs = 1 << (cs.bit_length() - 1)
        return (cs, _SLIDE_CVT, 0) if cs else None
    if _WSLIDE:
        cs = _slide_cs(8, batch, hkv, window, max_ctx, sms, _WSLIDE[0], _WSLIDE_MINK)
        if not cs:
            return None
        keys = min(window, max_ctx) + 7
        if _WSLIDE_DEEP and -(-keys // (128 * cs)) > _WSLIDE_DEEP[1] and \
                _slide_cs(8, batch, hkv, window, max_ctx, sms, _WSLIDE_DEEP[0], _WSLIDE_MINK) == cs:
            return (cs, _WSLIDE_DEEP[0], 1, 0)
        return (cs, _WSLIDE[0], 1, _WSLIDE[1])
    pair = 0 if batch == 1 else 1  # one request: a cluster per (KV head, half of the block) measured fastest
    cs = _slide_cs(8, batch, hkv, window, max_ctx, sms, pair)
    return (cs, _SLIDE_CVT, pair) if cs else None


def _supported(cfg):
    return (cfg["head_dim"] == 64 and cfg["q_len"] in (1, 8) and cfg["num_kv_heads"] % 2 == 0
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"])


# One-shot mode (lp1, see the CUDA): one request, one token, one unit, full attention.
_LP_KEYS = 720  # keys per CTA it holds (LP_CW * LP_NB * LP_KB)
_LP_FLAGS = 0   # bits 4..11: the readers' back-off (ns) between polls
_LP_EXP = False  # experiments only: LP_FLAGS / LP_OFF from the environment
_LPWS = {}


def _lp1_ok(cfg, batch, length, hkv, window, tm, sms, qkv):
    if _LP_EXP:
        import os
        global _LP_FLAGS
        _LP_FLAGS = int(os.environ.get("LP_FLAGS", _LP_FLAGS))
        if os.environ.get("LP_OFF"):
            return False
    return (batch == 1 and length == 1 and hkv == 2 and window == 0 and 16 <= sms <= 160 and 64 * sms <= tm <= _LP_KEYS * sms and tm * sms < 2**31
            and qkv.data_ptr() % 16 == 0 and qkv.is_contiguous())


def _lp_ws(device, sms):
    ws = _LPWS.get(device)
    if ws is None:
        ws = (torch.full((sms * 1056,), -2**31, dtype=torch.int32, device=device),
              torch.empty(sms * 15 * 1056, dtype=torch.float32, device=device),
              torch.zeros(4 + 15 * sms, dtype=torch.int32, device=device),
              torch.zeros(sms * 2688, dtype=torch.float32, device=device))
        _LPWS[device] = ws
    return ws


def _lp1(ext, data, cfg, max_pages, page, sms):
    qkv = data["qkv"]
    device = qkv.device
    acc, pieces, cnt, dummy = _lp_ws(device, sms)
    out = torch.empty((1, 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=device)
    coef = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.lp1(qkv.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["page_table"].data_ptr(),
            data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_scale"].data_ptr(),
            data["v_scale"].data_ptr(), out.data_ptr(), acc.data_ptr(), pieces.data_ptr(), cnt.data_ptr(),
            dummy.data_ptr(), max_pages * page, page, sms, _LP_FLAGS, coef, 0 if _PROF is None else _PROF.data_ptr(),
            torch.cuda.current_stream(device).cuda_stream)
    return out


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if not _supported(cfg):
        return _torch_kernel(data)
    ext = _ext()
    if DEBUG and not _SELFTEST_DONE:
        _selftest(data["qkv"].device)
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    page_table = data["page_table"]
    max_pages = page_table.shape[1]
    plan = (_slide_plan(length, batch, hkv, cfg["window"], max_pages * page, _sms(device), page)
            if cfg["window"] > 0 else None)
    if plan is not None:
        cs, cvt, pair = plan[:3]
        pd = plan[3] if len(plan) > 3 else 0
        out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
        coef = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
        ext.slide(qkv.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), page_table.data_ptr(),
                  data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_scale"].data_ptr(),
                  data["v_scale"].data_ptr(), _inv_freq(cfg["rope_theta"], device).data_ptr(), out.data_ptr(),
                  length, batch, hq, hkv, page, max_pages, cfg["window"], 1 if cfg["rope_theta"] else 0, cs, cvt,
                  pair, coef, 0 if _PROF is None else _PROF.data_ptr(), pd, torch.cuda.current_stream(device).cuda_stream)
        return out
    if _lp1_ok(cfg, batch, length, hkv, cfg["window"], max_pages * page, _sms(device), qkv):
        return _lp1(ext, data, cfg, max_pages, page, _sms(device))
    if (_V1F and cfg["window"] == 0 and length == 8 and batch == 1 and page == 1 and 1 <= hkv <= 2
            and hq == 8 * hkv and max_pages * page + 8 <= 56 * 2048):
        ws, cnt = _v1f_workspace(device)
        out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
        coef = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
        ext.v1f(qkv.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), page_table.data_ptr(),
                data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_scale"].data_ptr(),
                data["v_scale"].data_ptr(), _inv_freq(cfg["rope_theta"], device).data_ptr(), out.data_ptr(),
                ws.data_ptr(), cnt.data_ptr(), hq, hkv, max_pages, 1 if cfg["rope_theta"] else 0, coef,
                0 if _PROF is None else _PROF.data_ptr(), torch.cuda.current_stream(device).cuda_stream)
        return out
    occ = _occ(length, batch, hkv // 2, cfg["window"])
    if occ:
        csize, units = 0, 0
        ctas = _occ_ctas(occ, length, batch, hkv // 2, cfg["window"], max_pages * page, _sms(device))
    else:
        csize, units, ctas = _plan(length, batch, hkv // 2, cfg["window"], max_pages * page, _sms(device))
    ws, cnt = _workspace(device)
    inv_freq = _inv_freq(cfg["rope_theta"], device)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
    coef = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.run(qkv.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), page_table.data_ptr(),
            data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_scale"].data_ptr(),
            data["v_scale"].data_ptr(), inv_freq.data_ptr(), out.data_ptr(), ws.data_ptr(), cnt.data_ptr(),
            _WS_ROWS, length, batch, hq, hkv, page, max_pages, cfg["window"], 1 if cfg["rope_theta"] else 0,
            units, csize, csize * units, ctas, coef, 0 if _PROF is None else _PROF.data_ptr(),
            occ | (_occ_flags(batch, hkv // 2, cfg["window"]) << 8) if occ else 0,
            _bal_w(length, batch, hkv // 2, max_pages * page, ctas), torch.cuda.current_stream(device).cuda_stream)
    return out


# ---------------------------------------------------------------------------------------------
# Plain PyTorch path (unsupported configs) and the debug self-test.


def _rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope(x, pos, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _torch_kernel(data, fp8_query=False, write_cache=True):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _rope(q, pos, cfg["rope_theta"]), _rope(k, pos, cfg["rope_theta"])
    if fp8_query:
        qkf = cfg["qk_scale_factor"]
        q = (q / qkf).to(torch.float8_e4m3fn).float() * qkf
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_new = (k / k_scale).to(torch.float8_e4m3fn)
    v_new = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    k_flat = data["k_cache"].view(-1, hkv, d)
    v_flat = data["v_cache"].view(-1, hkv, d)
    if write_cache:
        slots = data["cache_loc"].view(batch, length)
        k_flat[slots] = k_new
        v_flat[slots] = v_new
    out = torch.empty((batch, length, hq, d), dtype=torch.float32, device=q.device)
    group = hq // hkv
    for b in range(batch):
        seq = int(data["seq_lens"][b])
        past = torch.arange(seq, device=q.device)
        rows = data["page_table"][b].long()[past // page] * page + past % page
        keys = torch.cat([k_flat[rows].float(), k_new[b].float()]) * k_scale
        vals = torch.cat([v_flat[rows].float(), v_new[b].float()]) * v_scale
        for j in range(length):
            p = seq + j
            start = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[b, j].view(hkv, group, d), keys[start:p + 1]) * cfg["sm_scale"]
            out[b, j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[start:p + 1]).reshape(hq, d)
    out = _rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


_SELFTEST_DONE = False


def _make_inputs(batch, ctx, heads, layer, q_len=1, page=64, spread="fixed", kv_scale=1.0, seed=0,
                 device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    hq, hkv = {"tp8": (16, 2), "dp": (128, 16)}[heads]
    if spread == "agentic":
        u = torch.rand((batch,), generator=gen, device=device)
        seq_lens = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1)
        longest = math.ceil(ctx * 1.075)
    else:
        seq_lens = torch.full((batch,), ctx, dtype=torch.int64, device=device)
        longest = ctx
    pages_per = (seq_lens + q_len + page - 1) // page
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)
    offsets = torch.cumsum(pages_per, 0) - pages_per
    for b in range(batch):
        n, o = int(pages_per[b]), int(offsets[b])
        page_table[b, :n] = perm[o:o + n]
    shape = (total, page, hkv, 64)
    k_cache = (torch.randn(shape, generator=gen, device=device) / kv_scale).to(torch.float8_e4m3fn)
    v_cache = (torch.randn(shape, generator=gen, device=device) / kv_scale).to(torch.float8_e4m3fn)
    qkv = torch.randn((batch, q_len, (2 * hq + 2 * hkv) * 64), generator=gen, device=device).to(torch.bfloat16)
    positions = (seq_lens[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    sliding = layer == "sliding"
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq_lens + q_len).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=device),
        "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "page_table": page_table, "seq_lens": seq_lens.to(torch.int32),
        "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64,
                   "page_size": page, "window": 2048 if sliding else 0, "rope_theta": 500000.0 if sliding else 0.0,
                   "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": kv_scale},
    }


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _selftest(device):
    global _SELFTEST_DONE
    _SELFTEST_DONE = True
    print("muse attention self-test", flush=True)
    cases = [
        dict(batch=1, ctx=10, heads="tp8", layer="sliding"),
        dict(batch=3, ctx=2047, heads="tp8", layer="sliding"),
        dict(batch=5, ctx=5000, heads="tp8", layer="sliding", q_len=8, page=1),
        dict(batch=4, ctx=3000, heads="tp8", layer="full"),
        dict(batch=2, ctx=6000, heads="dp", layer="full", q_len=8),
        dict(batch=1, ctx=80000, heads="tp8", layer="full", q_len=8, page=1),
        dict(batch=1, ctx=80000, heads="tp8", layer="full", q_len=1, page=1),
        dict(batch=1, ctx=80000, heads="tp8", layer="sliding", q_len=1, page=1),
        dict(batch=1, ctx=80000, heads="tp8", layer="sliding", q_len=8, page=1),
        dict(batch=3, ctx=4000, heads="tp8", layer="sliding", q_len=8, page=1, kv_scale=0.015625),
        dict(batch=16, ctx=8000, heads="tp8", layer="full", q_len=1, page=1, spread="agentic"),
        dict(batch=2, ctx=6000, heads="dp", layer="full", occ=1),
        dict(batch=8, ctx=100, heads="tp8", layer="full", page=1, occ=1),
        dict(batch=4, ctx=10, heads="tp8", layer="full", page=1, occ=1),
        dict(batch=16, ctx=5000, heads="tp8", layer="sliding", page=1, occ=1),
        dict(batch=3, ctx=4000, heads="tp8", layer="full", page=1, kv_scale=0.015625, occ=3),
        dict(batch=16, ctx=8000, heads="tp8", layer="full", page=1, spread="agentic", occ=2),
        dict(batch=16, ctx=8000, heads="tp8", layer="full", page=1, spread="agentic", occ=4),
        dict(batch=16, ctx=8000, heads="tp8", layer="full", page=1, spread="agentic", occ=5),
        dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, occ=1),
        dict(batch=32, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", occ=1),
        # two-level merges: 132 pieces (groups of 12), 264 (groups of 17), 31 one-key pieces
        dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, occ=5),
        dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, occ=3),
        dict(batch=1, ctx=30, heads="tp8", layer="full", page=1, occ=5),
        dict(batch=1, ctx=10, heads="tp8", layer="full", page=1, occ=4),
        dict(batch=2, ctx=9000, heads="tp8", layer="full", kv_scale=0.015625, occ=5),
        dict(batch=3, ctx=4000, heads="tp8", layer="full", occ=4),
        dict(batch=1, ctx=20000, heads="dp", layer="full", occ=2),
    ]
    global _FORCE_OCC
    for case in cases:
        case = dict(case)
        _FORCE_OCC = case.pop("occ", None)
        try:
            data = _make_inputs(device=device, **case)
            ref_in = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in data.items()}
            out = kernel_fn(data)
            torch.cuda.synchronize()
            ref = _torch_kernel(ref_in, fp8_query=True)
            cfg = data["config"]
            hkv = cfg["num_kv_heads"]
            slots = data["cache_loc"]
            kerr = _rel(data["k_cache"].view(-1, hkv, 64)[slots].float(), ref_in["k_cache"].view(-1, hkv, 64)[slots].float())
            verr = _rel(data["v_cache"].view(-1, hkv, 64)[slots].float(), ref_in["v_cache"].view(-1, hkv, 64)[slots].float())
            err = _rel(out, ref)
            rows = (out.float() - ref.float()).view(-1, 64).norm(dim=-1) / ref.float().view(-1, 64).norm(dim=-1).clamp_min(1e-6)
            worst = int(rows.argmax())
            print(f"  {case} occ {_FORCE_OCC}: out err {err:.3e} (worst row {float(rows.max()):.3e} at {worst}),"
                  f" new k {kerr:.2e} v {verr:.2e}, nan {bool(torch.isnan(out.float()).any())}", flush=True)
        except Exception as exc:  # report and keep going
            print(f"  {case} occ {_FORCE_OCC}: FAILED {type(exc).__name__}: {exc}", flush=True)
        _FORCE_OCC = None
    _time_scored(device)


def _time_graph(data, flush, reps=30):
    kernel_fn(data)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel_fn(data)
    times = []
    for _ in range(reps):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    del graph
    times.sort()
    return times[len(times) // 2], times[0]


def _profile(data, flush):
    """One cold-L2 call with clock64 stamps: per-tile producer and consumer phases of the first CTA."""
    global _PROF
    _PROF = torch.zeros(4096, dtype=torch.int64, device=flush.device)
    for i in (127 * 8 + 3, 1024 + 4, 1024 + 8):  # earliest-time slots (all others are latest)
        _PROF[i] = (1 << 63) - 1
    flush.zero_()
    kernel_fn(data)
    torch.cuda.synchronize()
    allp = _PROF.cpu().tolist()
    pr = [allp[8 * i:8 * i + 8] for i in range(128)]
    gs = allp[1024:1040]
    _PROF = None
    head = pr[127]
    span = ""
    if head[4]:
        g0 = head[3]
        us = lambda v: f"{(v - g0) / 1000:.2f}" if v and v < (1 << 62) else "-"
        span = (f"span {(head[4] - head[3]) / 1000:.2f} us [last start {us(gs[1])} seg {us(gs[2])} prologue {us(gs[3])}"
                f" tiles {us(gs[4])}..{us(gs[5])} consumers done {us(gs[9])} producers done {us(gs[10])}"
                f" pushed {us(gs[11])} merge {us(gs[6])} merge1 {us(gs[14])} gpartial {us(gs[12])}"
                f" gmerge {us(gs[13])} end {us(gs[8])}..{us(gs[7])}] | ")
        if head[0] and head[6] > head[0] and head[7] > head[5] and head[5]:
            # CTA 0's tiles on the same clock: clock64 cycles scaled by its start/end globaltimer.
            nspc = (head[7] - head[5]) / (head[6] - head[0])
            at = lambda c: f"{((head[5] - g0) + (c - head[0]) * nspc) / 1000:.2f}" if c else "-"
            rows = [f"t{i}: prod {at(r[0])}/{at(r[1])}/{at(r[2])} cons {at(r[3])}/{at(r[4])}/{at(r[5])}/{at(r[6])}/{at(r[7])}"
                    for i, r in enumerate(pr[:12]) if r[0] or r[3]]
            sub = pr[126]
            span += ("cta0 send: consumed " + "/".join(at(c) for c in sub[:7]) + " | ")
            span += (f"cta0 start {at(head[0])} prologue {at(head[1])} tiles-end {at(head[2])} end {at(head[6])}"
                     f" ({1 / nspc:.2f} GHz) || " + " | ".join(rows) + " || ")
    t0 = head[0]
    if not t0:
        return span + "no profile"
    tiles = [r for r in pr[:127] if r[3] or r[0]]
    if not tiles:
        return span + f"no tiles; start->prologue {head[1] - t0 if head[1] else -1}"
    def avg(i, j):
        v = [r[j] - r[i] for r in tiles if r[i] and r[j]]
        return sum(v) / len(v) if v else -1.0
    starts = [r[3] for r in tiles if r[3]]
    gap = (starts[-1] - starts[0]) / max(1, len(starts) - 1) if len(starts) > 1 else -1.0
    first = min(r[0] for r in tiles if r[0]) - t0 if any(r[0] for r in tiles) else -1
    last = max(r[7] for r in tiles) - t0
    end = head[2] - t0 if head[2] else -1
    return (span + f"tiles {len(tiles)} prologue {head[1] - t0 if head[1] else -1} first-issue {first} last-PV {last} end {end}"
            f" | per tile: empty-wait {avg(0, 1):.0f} issue {avg(1, 2):.0f} full-wait {avg(3, 4):.0f}"
            f" QK {avg(4, 5):.0f} softmax {avg(5, 6):.0f} PV {avg(6, 7):.0f} tile-gap {gap:.0f} (cycles)")


def _profile_occ(data, flush):
    """One cold-L2 call of the occupancy mode with stamps from CTA 0's warp 0 (cycles)."""
    global _PROF
    _PROF = torch.zeros(4096, dtype=torch.int64, device=flush.device)
    _PROF[127 * 8 + 3] = (1 << 63) - 1
    flush.zero_()
    kernel_fn(data)
    torch.cuda.synchronize()
    a = _PROF.cpu().tolist()
    _PROF = None
    if not a[0]:
        return "no profile"
    t0 = a[0]
    st = lambda i: a[i] - t0 if a[i] else -1
    n = max(1, a[12])
    span = (a[127 * 8 + 4] - a[127 * 8 + 3]) / 1000 if a[127 * 8 + 4] else -1
    return (f"span {span:.2f} us | segs {st(1)} first-copies {st(2)} queries {st(3)} first-block {st(4)}"
            f" blocks-done {st(5)} end {st(6)} | {a[12]} blocks: wait {a[8] / n:.0f} QK {a[9] / n:.0f}"
            f" softmax {a[10] / n:.0f} PV {a[11] / n:.0f} (cycles)")


def _time_scored(device):
    """Graph-replay timing of the scored shapes, L2 flushed per replay: for full q_len 1 every
    occupancy-mode variant against v7's plans; elsewhere the chosen plan."""
    global _FORCE_PLAN, _FORCE_OCC
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    tiny = torch.zeros(1, device=device)
    tiny.zero_()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tiny.zero_()
    times = []
    for _ in range(30):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    times.sort()
    print(f"  time of a one-kernel graph (zero_ of one float): median {times[15]:.2f} us (min {times[0]:.2f})", flush=True)
    del graph
    for layer in ("sliding", "full"):
        for q_len in (1, 8):
            for batch in (1, 16, 32):
                try:
                    data = _make_inputs(batch=batch, ctx=80000, heads="tp8", layer=layer, q_len=q_len, page=1,
                                        spread="agentic" if batch > 1 else "fixed", device=device, seed=batch)
                    cfg = data["config"]
                    max_ctx = data["page_table"].shape[1]
                    _FORCE_PLAN = None
                    sms = _sms(device)
                    chosen = _plan(q_len, batch, 1, cfg["window"], max_ctx, sms)
                    med, mn = _time_graph(data, flush)
                    occ = _occ(q_len, batch, 1, cfg["window"])
                    line = (f"  time {layer:7s} L={q_len} B={batch:2d}: median {med:7.2f} us (min {mn:7.2f})"
                            f" plan {('occ%d' % occ) if occ else chosen}")
                    alts = []
                    if q_len == 1:
                        nbytes = float((torch.clamp(data["seq_lens"].double(), max=cfg["window"] - 1) if cfg["window"]
                                        else data["seq_lens"].double()) + 1).sum() * 256
                        for v in sorted(_OCC):
                            _FORCE_OCC = v
                            omed, omn = _time_graph(data, flush, reps=20)
                            alts.append(f"occ{v}{_OCC[v]}:{omed:.1f}({nbytes / omed / 1e6:.2f}TB/s)")
                        _FORCE_OCC = 1
                        prof_line = "    occ1 profile " + _profile_occ(data, flush)
                        _FORCE_OCC = None
                    else:
                        prof_line = None
                    sweep = _sweep_plans(q_len, batch, 1, cfg["window"], max_ctx, sms)
                    for plan in sweep:
                        if plan == chosen:
                            continue
                        _FORCE_PLAN = plan
                        amed, _ = _time_graph(data, flush, reps=15)
                        cost = _plan_cost(q_len, batch, _unit_keys(q_len, cfg["window"], max_ctx), plan[0], plan[1],
                                          plan[2], sms, not cfg["window"])
                        alts.append(f"{plan[0]}x{plan[1]}/{plan[2]}:{amed:.1f}(~{cost:.0f})")
                    _FORCE_PLAN = None
                    print(line + " | " + " ".join(alts), flush=True)
                    if prof_line:
                        print(prof_line, flush=True)
                    del data
                except Exception as exc:
                    _FORCE_PLAN = None
                    _FORCE_OCC = None
                    print(f"  time {layer} L={q_len} B={batch}: FAILED {type(exc).__name__}: {exc}", flush=True)
    del flush
    torch.cuda.empty_cache()
