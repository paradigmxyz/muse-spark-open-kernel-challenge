"""Muse Spark TARGET_VERIFY attention for full-attention layers on Hopper (SM90).

One kernel does MuseSpark1xAttention.forward's qkv -> o_proj input for a speculative verify block on a full-attention
layer: the weightless QK RMS norm, the FP8 K/V store of the block's tokens, attention over each request's whole FP8
cache (page size 1, causal inside the block), and the weightless output RMS norm times sigmoid(gate). Keys are split
evenly over every SM on device from the lengths (so it is CUDA-graph safe), and each request's pieces are merged in a
fixed order (deterministic). No CTA ever waits for another: the CTA whose finished piece completes a request's set
merges that request (hang-free whatever else holds SMs). Hopper wgmma; the FA3 path is used everywhere else.
Known limit: each request is merged by one CTA, so a batch where one request holds most of the keys runs slower than
FA3 (measured up to 2.4x at batch 8 with one long request); a two-level last-arriver merge (pieces merged
per group by the group's last arriver, then the groups by the last group merger) would remove it.

Precision is never below the default path (FusedQKNorm, FA3 flash_attn_with_kvcache, FusedRMSNormGate): Q, K, V and P
are E4M3 as FA3 uses them (P = exp2 relative to the running row max at FA3's Max_offset 8), S, PV, the row sums and
the merge accumulate in FP32 (the row sum over the FP32 P before E4M3, as FA3 does), new K entries are rounded FP32 ->
BF16 -> E4M3 as the KV store does (V: BF16 -> E4M3), and the output norm reads the FP32 attention output.
"""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_CUDA_SRC = r"""#include <cuda_runtime.h>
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
// Threads per CTA: consumers, producer warps, and (L = 8 pairs with XV) the V^T warpgroup.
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

struct Params {
  const __nv_bfloat16* qkv;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq_lens;
  int seq_off;  // subtracted from seq_lens (TARGET_VERIFY passes prefix + q_len)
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
  int oflags;  // unused by attn_bal
  long long* prof;  // unused by attn_bal (always null)
  float coef;  // qk_scale_factor * sm_scale * log2(e); times k_scale in the kernel
  int sw_cs;   // unused by attn_bal
  int sw_pd;   // unused by attn_bal
  int bal_w;   // balanced mode, q_len 8: key slots each unit's end weighs in the split (its merge)
};

// One CTA's share of one (request, KV-head group) unit: keys [k0, k1) of request b, tiles t0 .. t0+nt-1.
struct Seg {
  int b, hg, k0, k1, seq, t0, nt, u, s0, np;
};

// Shared memory. At L = 1 each warpgroup takes every other tile and keeps its own softmax state.
template <int L>
struct Cfg {
  static constexpr int R = 16 * L;  // output rows per CTA: (token, query head)
  static constexpr int NPART = L == 1 ? 2 : 1;
  static constexpr int NVT = L == 1 ? 4 : 2;
  static constexpr int NS = L == 1 ? NS1 : NS8;
  static constexpr int VTS = L == 1 ? VTB : VTB + 1024;
  static constexpr int OFF_VT = NS * STAGE;
  static constexpr int OFF_Q = OFF_VT + NVT * VTS;      // queries, two segments
  static constexpr int OFF_NK = OFF_Q + 2 * L * 1024;   // the block's new keys, two segments
  static constexpr int OFF_NV = OFF_NK + 2 * L * 128;   // and values
  static constexpr int OFF_ROPE = OFF_NV + 2 * L * 128;
  static constexpr int OFF_GATE = OFF_ROPE + L * 256;
  static constexpr int OFF_STG = OFF_GATE + R * 128;
  static constexpr int STG_KV = L * 2048, STG_F = L * 2560, STG_LOC = STG_F + 128;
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
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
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
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// Pins accumulator registers in program order after a wgmma wait (CUTLASS's warpgroup_fence_operand).
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a 128-byte-swizzled tile (wgmma SWIZZLE_128B).
__device__ __forceinline__ int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }

// wgmma descriptor of a K-major operand in that layout: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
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

// wgmma descriptor of a K-major operand with 64-byte rows in the SWIZZLE_64B layout.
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
// Scaleless RMSNorm over a 64-wide head held 4 per lane by 16 lanes, then interleaved RoPE when rt is given.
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

// Producer warps: gather the K and V rows of the CTA's segments' tiles into the stage ring.
template <int L, int FD = 0>
__device__ __forceinline__ void produce(const Params& p, uint8_t* smem, const Seg* segs, int nseg, int pw,
                                        int lane, uint32_t full_bar, uint32_t empty_bar) {
  using C = Cfg<L>;
  const int h = lane >> 4, sub = lane & 15, isv = sub >> 3, c = sub & 7;
  int pg = FD == 1 ? 1 : p.page, psh = FD == 1 ? 0 : p.page_shift;
  int row_bytes = p.Hkv * 64;
  if constexpr (FD == 1) asm volatile("" : "+r"(row_bytes));
  else asm volatile("" : "+r"(pg), "+r"(psh), "+r"(row_bytes));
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
    if (tau >= C::NS) mb_wait(empty_bar + 8 * st, ((tau / C::NS) - 1) & 1);
    cp_wait_group<PTA - 1>();
    __syncwarp();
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
    issue_pt(tau + PTA);
  }
}

// Consumers, at the start of a segment: its queries (normalized, RoPE on sliding layers, FP8)
template <int L, int FD = 0>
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
  if constexpr (FD != 1) if (p.rope && tid < 8) cp_async16(stg + C::STG_F + tid * 16, p.inv_freq + tid * 4);
  if (tid < L) cp_async8(stg + C::STG_LOC + tid * 8, p.cache_loc + static_cast<size_t>(b) * L + tid);
  cp_commit();
}

// Consumers, at the start of a segment whose rows stage_rows has staged: RoPE table, queries, new K and V.
template <int L, int FD = 0>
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
  if constexpr (FD != 1) if (p.rope) {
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
    rms_rope(x, (FD != 1 && p.rope) ? rope_t + j * 32 + 2 * l16 : nullptr);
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
      rms_rope(x, (FD != 1 && p.rope) ? rope_t + j * 32 + 2 * l16 : nullptr);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) x[kk] = __bfloat162float(__float2bfloat16_rn(x[kk]));  // stock's BF16 step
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

// V^T task offsets of this thread for head 0; head 1's are these XOR 64.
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

// L = 8 V^T: vt_map's two tasks for one head, as two load bases and four store bases kept in registers;
// pin is an opaque copy, so the compiler keeps the value in a register instead of recomputing it.
__device__ __forceinline__ uint32_t pin(uint32_t v) {
  uint32_t r;
  asm volatile("mov.b32 %0, %1;\n" : "=r"(r) : "r"(v));
  return r;
}

// ldmatrix .trans / stmatrix, four 8 x 8 b16 matrices: lane l gives the address of row l & 7 of matrix l >> 3.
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
// One tile of the warp's 32 dims of head h: per 16-key group, ldmatrix .trans loads and stmatrix stores.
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

// A consumer warp's tile: each group's store goes as soon as its load and the next one's are issued.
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

// 1: the warpgroups' exponential phases alternate (named barriers 5: warpgroup 0's turn, 6: 1's);
// 2: the turn passes after the wgmma issue.
constexpr int kPP8 = 2;

// P = 2^(s coef - mu + 8) as E4M3 wgmma A fragments: pa[2 tile + kb] as softmax_tile's pa[kb].
template <int FD = 0>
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
  float a0 = fmaxf(S0[0], S0[1]), a1 = fmaxf(S0[2], S0[3]), b0 = fmaxf(S1[0], S1[1]), b1 = fmaxf(S1[2], S1[3]);
#pragma unroll
  for (int c = 1; c < 8; ++c) {
    a0 = fmaxf(a0, fmaxf(S0[4 * c], S0[4 * c + 1]));
    a1 = fmaxf(a1, fmaxf(S0[4 * c + 2], S0[4 * c + 3]));
    b0 = fmaxf(b0, fmaxf(S1[4 * c], S1[4 * c + 1]));
    b1 = fmaxf(b1, fmaxf(S1[4 * c + 2], S1[4 * c + 3]));
  }
  float mx0 = fmaxf(a0, b0), mx1 = fmaxf(a1, b1);
  if constexpr (FD == 1) {  // this lane's maxes, for consume8_al's vote
    m0 = mx0;
    m1 = mx1;
    return;
  }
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

// FA3's row sums: r0 / r1 += this thread's FP32 P of rows 0 / 1, before the E4M3 conversion.
template <int H>
__device__ __forceinline__ void softmax8_exp_sr(const float (&S0)[32], const float (&S1)[32], float coef, float sh0, float sh1,
                                                uint32_t (&pa)[4][4], float& r0, float& r1) {
#pragma unroll
  for (int i = 2 * H; i < 2 * H + 2; ++i) {
    const float* s = (i < 2 ? S0 : S1) + 16 * (i & 1);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int o = (w >> 1) * 8 + (w & 1) * 2;
      const float sh = (w & 1) ? sh1 : sh0;
      const float e0 = ex2(fmaf(s[o], coef, -sh)), e1 = ex2(fmaf(s[o + 1], coef, -sh));
      const float e2 = ex2(fmaf(s[o + 4], coef, -sh)), e3 = ex2(fmaf(s[o + 5], coef, -sh));
      if (w & 1) r1 += (e0 + e1) + (e2 + e3);
      else r0 += (e0 + e1) + (e2 + e3);
      pa[i][w] = e4m3x4(e0, e1, e2, e3);
    }
  }
}
template <int H>
__device__ __forceinline__ void softmax8_exp_hr(const float (&S0)[32], const float (&S1)[32], float coef, float mu0, float mu1,
                                                uint32_t (&pa)[4][4], float& r0, float& r1) {
  softmax8_exp_sr<H>(S0, S1, coef, mu0 - 8.f, mu1 - 8.f, pa, r0, r1);
}
// desc_sw128 from its low word, the address field (shared addresses are below 256 KB).
__device__ __forceinline__ uint64_t desc_lo(uint32_t lo) { return (static_cast<uint64_t>(0x40000040u) << 32) | lo; }
__device__ __forceinline__ uint64_t desc_q(uint32_t lo) { return (static_cast<uint64_t>(0x80000040u) << 32) | lo; }

// attn_bal's consume8 (softmax8_max_al's rescale factors).
template <bool SG, int FD = 0>
__device__ __forceinline__ void consume8_al(const Params& p, uint8_t* smem, const Seg& s, int par, int wg, int wl,
                                         int lane, uint32_t full_bar, uint32_t empty_bar, const VtMap& vm,
                                         float coef, float (&O)[32], float& m0, float& m1, float& l0, float& l1) {
  using C = Cfg<8>;
  const int g = lane >> 2, q = lane & 3;
  const int j0 = 2 * wl, j1 = 2 * wl + 1;
  const uint32_t sbase = __shfl_sync(FULL, smem_u32(smem), 0);
  const int uwg = __shfl_sync(FULL, wg, 0), upar = __shfl_sync(FULL, par, 0);
  const uint64_t qdesc = desc_sw64(sbase + C::OFF_Q + upar * 8 * 1024 + uwg * 512);
  const uint32_t ql = FD == 1 ? __shfl_sync(FULL, static_cast<uint32_t>(qdesc), 0) : 0;
  const int W = FD == 1 ? 0 : p.window;
  const int lo0 = W > 0 ? s.seq + j0 - W + 1 : INT_MIN, lo1 = W > 0 ? s.seq + j1 - W + 1 : INT_MIN;
  const int hi0 = min(s.k1, s.seq + j0 + 1), hi1 = min(s.k1, s.seq + j1 + 1);
  const int lomax = max(lo0, lo1), himin = min(hi0, hi1);
  const int t0 = __shfl_sync(FULL, s.t0, 0), k0 = s.k0;  // (the asm memory clobbers would reload s)
  const int last = FD == 1 ? __shfl_sync(FULL, t0 + s.nt - 1, 0) : t0 + __shfl_sync(FULL, s.nt, 0) - 1;
  const float c16 = coef * 0.0625f;
  const int mt = t0 + ((himin - k0 - 2 * TK) >> 6);
  const Vtx vx = vtx_map(sbase + (wl >> 1) * C::VTS, wg, 2 * (wl & 1), lane);
  {
    const int t = wl * 32 + lane;  // 128 threads, 2 buffers x 8 rows x 64 bytes = 8 bytes each
    *reinterpret_cast<uint2*>(smem + C::OFF_VT + (t >> 6) * C::VTS + VTB + ((t >> 3) & 7) * 128 + wg * 64 +
                              (t & 7) * 8) = make_uint2(0x38383838u, 0x38383838u);
  }
  float Ls[4] = {0.f, 0.f, 0.f, 0.f};  // columns 64-71 of the PV: the rows' sums of P
  float lp0 = 0.f, lp1 = 0.f;  // FA3's row sums: this thread's FP32 P before E4M3, rescaled like O
  float mr0 = -INFINITY, mr1 = -INFINITY, sh0 = 0.f, sh1 = 0.f;  // FD 1: each row's largest q.k so far, before coef
  const int upt = FD == 1 ? pin(wl >> 1) : 0;  // FD 1: warps 0, 1: tile ta; 2, 3: tb, by this offset
  auto stg = [](int t) { return static_cast<uint32_t>(t) % C::NS; };
  auto full = [&](int t) { mb_wait(full_bar + 8 * stg(t), (static_cast<uint32_t>(t) / C::NS) & 1); };
  const uint32_t dk0 = static_cast<uint32_t>(desc_sw128(sbase + uwg * 64));            // stage 0's keys
  const uint32_t dv0 = static_cast<uint32_t>(desc_sw128(sbase + C::OFF_VT + uwg * 64));  // V^T buffer 0
  const uint32_t dk = FD == 1 ? __shfl_sync(FULL, dk0, 0) : dk0, dv = FD == 1 ? __shfl_sync(FULL, dv0, 0) : dv0;
  uint32_t ka, kb;
  auto prep = [&](int ta, int tb) {
    ka = dk + stg(ta) * (STAGE >> 4);
    kb = dk + stg(tb) * (STAGE >> 4);
  };
  auto qk = [&](float (&S)[32], uint32_t kd) {
    if constexpr (FD == 1) {
      wgmma_ss(S, desc_q(ql), desc_lo(kd), 0);
      wgmma_ss(S, desc_q(ql + 2), desc_lo(kd + 2), 1);
    } else {
      wgmma_ss(S, qdesc, desc_lo(kd), 0);
      wgmma_ss(S, qdesc + 2, desc_lo(kd + 2), 1);
    }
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
    wg_wait0();  // this pair's QK and the previous pair's PV: O and the V^T buffers are free
    fence_regs(S0);
    fence_regs(S1);
    fence_regs(O);
    fence_regs(Ls);
    if constexpr (FD == 1) vtx_tile(sbase + stg(min(ta + upt, last)) * STAGE + TK * 128, vx);
    else vtx_tile(sbase + stg(wl >= 2 ? tb : ta) * STAGE + TK * 128, vx);  // warps 0, 1: tile ta; 2, 3: tb
    mb_arrive(empty_bar + 8 * stg(ta));
    if constexpr (FD == 1) {
      if (ta != last) mb_arrive(empty_bar + 8 * stg(ta + 1));
    } else {
      if (tb != ta) mb_arrive(empty_bar + 8 * stg(tb));
    }
    const int kt = k0 + (ta - t0) * TK;
    const bool need_mask = FD == 1 ? ta > mt : kt < lomax || kt + 2 * TK > himin;  // includes a repeated tb
    float al0, al1, mu0, mu1;
    float lx0, lx1;
    softmax8_max_al<FD>(S0, S1, coef, need_mask, kt, q, lo0, hi0, lo1, hi1, FD == 1 ? lx0 : m0, FD == 1 ? lx1 : m1, al0, al1, mu0, mu1);
    if constexpr (FD == 1) {
      if (__any_sync(FULL, lx0 >= mr0)) {
        float r0 = fmaxf(lx0, __shfl_xor_sync(FULL, lx0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(FULL, r0, 2));
        const float o0 = mr0 == -INFINITY ? -INFINITY : mr0 * coef;
        mr0 = fmaxf(mr0, r0);
        const float u0 = mr0 == -INFINITY ? 0.f : mr0 * coef;
        sh0 = u0 - 8.f;
        const float f0 = ex2(o0 - u0);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          O[4 * c] *= f0;
          O[4 * c + 1] *= f0;
        }
        Ls[0] *= f0;
        Ls[1] *= f0;
        lp0 *= f0;
      }
      if (__any_sync(FULL, lx1 >= mr1)) {
        float r1 = fmaxf(lx1, __shfl_xor_sync(FULL, lx1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(FULL, r1, 2));
        const float o1 = mr1 == -INFINITY ? -INFINITY : mr1 * coef;
        mr1 = fmaxf(mr1, r1);
        const float u1 = mr1 == -INFINITY ? 0.f : mr1 * coef;
        sh1 = u1 - 8.f;
        const float f1 = ex2(o1 - u1);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          O[4 * c + 2] *= f1;
          O[4 * c + 3] *= f1;
        }
        Ls[2] *= f1;
        Ls[3] *= f1;
        lp1 *= f1;
      }
    }
    if (FD != 1 && __any_sync(FULL, al0 != 1.f || al1 != 1.f)) {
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
      lp0 *= al0;
      lp1 *= al1;
    }
    uint32_t pa[4][4];
    if (!SG && na <= last) full(nb);
    const bool first = ta == t0, lastp = ta + 2 > last;
    if (SG) {  // the V^T stores and (the signal warp) the next pair's tiles
      fence_async();
      bar_sync(9 + wg, 160);
    }
    if constexpr (FD == 1) bar_sync(5 + wg, 256);
    else if (kPP8 && (wg == 1 || !first)) bar_sync(5 + wg, 256);
    if constexpr (FD == 1) softmax8_exp_sr<0>(S0, S1, coef, sh0, sh1, pa, lp0, lp1);
    else softmax8_exp_hr<0>(S0, S1, coef, mu0, mu1, pa, lp0, lp1);
    wg_fence();
    wgmma_rs72(O, Ls, pa[0][0], pa[0][1], pa[0][2], pa[0][3], desc_lo(dv));
    wgmma_rs72(O, Ls, pa[1][0], pa[1][1], pa[1][2], pa[1][3], desc_lo(dv + 2));
    if constexpr (FD == 1) softmax8_exp_sr<1>(S0, S1, coef, sh0, sh1, pa, lp0, lp1);
    else softmax8_exp_hr<1>(S0, S1, coef, mu0, mu1, pa, lp0, lp1);
    if (kPP8 == 1 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
    if constexpr (FD == 1) prep(na, na + 1);
    else prep(min(na, last), nb);  // unconditional, so that qa and the descriptors die in between
    if (!SG) fence_async();
    if (!SG) bar_sync(1 + wg, 128);  // the warpgroup's V^T stores are fenced
    wg_fence();
    wgmma_rs72(O, Ls, pa[2][0], pa[2][1], pa[2][2], pa[2][3], desc_lo(dv + (C::VTS >> 4)));
    wgmma_rs72(O, Ls, pa[3][0], pa[3][1], pa[3][2], pa[3][3], desc_lo(dv + (C::VTS >> 4) + 2));
    qk(S0, ka);
    qk(S1, kb);
    wg_commit();
    if constexpr (FD == 1) bar_arrive(6 - wg, 256);
    else if (kPP8 == 2 && (wg == 0 || !lastp)) bar_arrive(6 - wg, 256);
  }
  wg_wait0();
  fence_regs(O);
  fence_regs(Ls);
  if constexpr (FD == 1) {
    m0 = mr0 == -INFINITY ? -INFINITY : mr0 * coef;
    m1 = mr1 == -INFINITY ? -INFINITY : mr1 * coef;
  }
  lp0 += __shfl_xor_sync(FULL, lp0, 1);
  lp1 += __shfl_xor_sync(FULL, lp1, 1);
  lp0 += __shfl_xor_sync(FULL, lp0, 2);
  lp1 += __shfl_xor_sync(FULL, lp1, 2);
  l0 = lp0;
  l1 = lp1;
}

// Kernel start: the stage barriers, and the V^T warpgroup's.
template <int L, int V, bool XV>
__device__ __forceinline__ void init_barriers(uint32_t full_bar, uint32_t empty_bar) {
  constexpr bool X = kNTH<L, V, XV> > NT;
  for (int s = 0; s < Cfg<L>::NS; ++s) {
    mb_init(full_bar + 8 * s, 64 * NP);  // each producer lane: its stores, its copies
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

// Register budgets per thread (65536 in all): consumers kRegC, the other warpgroups kRegX.
constexpr int kRegC = 168, kRegX = 88;
static_assert(2 * kRegC + 2 * kRegX == 512 && (NT + NX) * 128 == 65536, "register file");

template <int L, int NTH, int NCALL = NTH>
__device__ __forceinline__ void merge_rows(const Params& p, uint8_t* smem, int tid, int s0, int np, int r0, int nr,
                                           float vsc, int b, int hg, int tokstride) {
  constexpr int R = Cfg<L>::R;
  constexpr int RP = NCALL / 16;  // rows per pass
  static_assert(NCALL % 32 == 0, "whole warps");
  const int nn = np * nr;  // (piece, row) pairs
  uint8_t* so = smem;                                     // [np][nr] rows of 64 floats
  float* sw = reinterpret_cast<float*>(smem + nn * 256);  // [np][nr]: the weights
  float* sil = sw + nn;                                   // [nr]: v_scale / L
  uint8_t* sg = smem + ((nn * 260 + nr * 4 + 127) & ~127);  // [nr] gate rows, 128 bytes
  const int c = tid & 15;
  const size_t pstr = static_cast<size_t>(R) * 64;  // floats from one piece's row to the next's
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

// attn_bal registers: consumers kRegC, producers kRegGP, the signal warpgroup kRegGS, the launch kRegGL.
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

// Balanced mode: the B x NG units' keys, in order, are split evenly over the G CTAs.
template <int L, int V = 0, bool XV = false, int FD = 0>
__global__ void __launch_bounds__(kNTB<L, V, XV>, 1) attn_bal(const Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using C = Cfg<L>;
  constexpr int R = C::R;
  constexpr int NTH = kNTB<L, V, XV>;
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
  const int W = FD == 1 ? 0 : p.window;

  if (tid == 0) init_barriers<L, V, XV>(full_bar, empty_bar);
  if (warp == 0) {
    const int BW = L == 8 ? p.bal_w : 0;
    int carry = 0;
    for (int u0 = 0; u0 < (FD == 1 ? 1 : nunits); u0 += 32) {
      const int u = u0 + lane;
      int n = 0, lo = 0, sq = 0;
      if (u < nunits) {
        sq = __ldg(p.seq_lens + u / NG) - p.seq_off;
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
    auto cta_of = [&](long long x) { return static_cast<int>(((x + 1) * G + T - 1) / T - 1); };
    int ua = 0, ub = 0;
    for (int u0 = 0; u0 < (FD == 1 ? 1 : nunits); u0 += 32) {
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

  if (SG && warp >= NT / 32) {
    if constexpr (SG) {  // a whole warpgroup (setmaxnreg is per warpgroup): warp 0 signals
      reg_dec<kRegGS>();
      if (warp == NT / 32) signal8(segs, nseg, full_bar);
      bar_sync(8, NTH);
      reg_inc<kRegGL>();
    }
  } else if (warp >= NC / 32) {
    if constexpr (SG) reg_dec<kRegGP>();
    produce<L, FD>(p, smem, segs, nseg, warp - NC / 32, lane, full_bar, empty_bar);
    if constexpr (SG) {
      bar_sync(8, NTH);  // the consumers are back at the launch budget
      reg_inc<kRegGL>();
    }
  } else {
    if constexpr (SG) reg_inc<kRegC>();
    const int wg = warp >> 2, wl = warp & 3;
    if constexpr (FD == 1) {
      if (wg == 1) bar_arrive(5, 256);
    }
    const VtMap vm = vt_map(lane, wl);
    const float coef = p.coef * ksc;
    if (nseg > 0) stage_rows<L, FD>(p, smem, segs[0].b, segs[0].hg, tid);
#pragma unroll 1
    for (int si = 0; si < nseg; ++si) {
      const Seg s = segs[si];
      seg_prologue<L, FD>(p, smem, s, si & 1, tid, ksc, vsc, si + 1 < nseg ? segs + si + 1 : nullptr);
      const size_t slot = static_cast<size_t>(cta) + s.u;
      float O[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) O[i] = 0.f;
      float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
      consume8_al<SG, FD>(p, smem, s, si & 1, wg, wl, lane, full_bar, empty_bar, vm, coef, O, m0, m1, l0, l1);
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
      if (si + 1 == nseg) __threadfence();
      bar_sync(4, NC);  // the piece is written
      if (tid == 0) {
        if (si + 1 == nseg) {
          for (int i = 0; i < nseg; ++i)
            if (segs[i].np == 1 || atomicAdd(p.cnt + segs[i].u, 1) == segs[i].np - 1) {
              if (segs[i].np > 1) atomicExch(p.cnt + segs[i].u, 0);
              list[misc[1]++] = i;
            }
        }
      }
    }
    if constexpr (SG) {
      reg_dec<kRegGL>();
      bar_arrive(8, NTH);
    }
  }
  __syncthreads();

  int nlist = misc[1];
  if (nlist > 0) __threadfence();
#pragma unroll 1
  for (int li = 0; li < nlist; ++li) {
    const Seg s = segs[list[li]];
    const int cap = max(1, (Cfg<L>::OFF_SEG - 128) / (s.np * 260 + 132));
#pragma unroll 1
    for (int r0 = 0; r0 < R; r0 += cap) {
      __syncthreads();
      merge_rows<L, NT, NTH>(p, smem, tid, s.s0, s.np, r0, min(cap, R - r0), vsc, s.b, s.hg, tokstride);
    }
  }
}

template <int L, int V = 0, bool XV = false, int FD = 0>
static int launch_bal(const Params& p, cudaStream_t stream) {
  static bool attr_done = false;
  if (!attr_done) {
    cudaError_t e = cudaFuncSetAttribute(attn_bal<L, V, XV, FD>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<L>::SMEM);
    if (e != cudaSuccess) return static_cast<int>(e);
    attr_done = true;
  }
  attn_bal<L, V, XV, FD><<<p.G, kNTB<L, V, XV>, Cfg<L>::SMEM, stream>>>(p);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace muse

// TARGET_VERIFY full layers (q_len 8, page size 1, Hq = 8 Hkv, Hkv even): store + QK-norm + attention + norm-gate.
int muse_verify_attn_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                            int64_t vs, int64_t out, int64_t ws, int64_t cnt, int64_t cap, int64_t B, int64_t Hq,
                            int64_t Hkv, int64_t max_pages, int64_t G, double coef, int64_t balw, int64_t seq_off, int64_t stream) {
  muse::Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.seq_lens = reinterpret_cast<const int*>(seq);
  p.seq_off = static_cast<int>(seq_off);
  p.cache_loc = reinterpret_cast<const long long*>(loc);
  p.k_scale = reinterpret_cast<const float*>(ks);
  p.v_scale = reinterpret_cast<const float*>(vs);
  p.inv_freq = nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.wso = reinterpret_cast<float*>(ws);
  p.wsm = p.wso + cap * 64;
  p.wsl = p.wsm + cap;
  p.cnt = reinterpret_cast<int*>(cnt);
  p.Hq = static_cast<int>(Hq);
  p.Hkv = static_cast<int>(Hkv);
  p.page = 1;
  p.page_shift = 0;
  p.max_pages = static_cast<int>(max_pages);
  p.window = 0;
  p.rope = 0;
  p.B = static_cast<int>(B);
  p.G = static_cast<int>(G);
  p.coef = static_cast<float>(coef);
  p.prof = nullptr;
  p.bal_w = static_cast<int>(balw);
  if (G <= 0 || B * (Hkv / 2) > 32 || Hq != 8 * Hkv) return -2;
  return muse::launch_bal<8, 0, false, 1>(p, reinterpret_cast<cudaStream_t>(stream));
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
int muse_verify_attn_launch(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks,
                            int64_t vs, int64_t out, int64_t ws, int64_t cnt, int64_t cap, int64_t B, int64_t Hq,
                            int64_t Hkv, int64_t max_pages, int64_t G, double coef, int64_t balw, int64_t seq_off,
                            int64_t stream);
void run(int64_t qkv, int64_t kc, int64_t vc, int64_t pt, int64_t seq, int64_t loc, int64_t ks, int64_t vs, int64_t out,
         int64_t ws, int64_t cnt, int64_t cap, int64_t B, int64_t Hq, int64_t Hkv, int64_t max_pages, int64_t G,
         double coef, int64_t balw, int64_t seq_off, int64_t stream) {
  const int err = muse_verify_attn_launch(qkv, kc, vc, pt, seq, loc, ks, vs, out, ws, cnt, cap, B, Hq, Hkv, max_pages,
                                          G, coef, balw, seq_off, stream);
  TORCH_CHECK(err == 0, "muse verify attention launch failed: ", err);
}
"""

LOG2E = 1.4426950408889634
Q_LEN = 8  # 8 tokens x 16 query heads: one 128-row wgmma tile; other lengths use FA3
WS_ROWS = 1 << 16  # merge rows: a slot per (CTA, unit) piece, 128 rows each
CNT = 4096  # per-unit counters (zero between calls: the last CTA to leave a unit resets it)
BAL_W = 768  # max key slots a unit's end weighs in the split (the merging CTA takes fewer keys); chosen by sweep
_EXT = None
_STATE = {}


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(
            name="muse_verify_attn_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _EXT


def prepare():
    """Build (or load the cached build of) the extension and allocate the workspace on the current device: once per
    process, at model load (before KV-pool sizing and outside any CUDA-graph capture)."""
    _ext()
    _state(torch.device("cuda", torch.cuda.current_device()))


def _state(device):
    st = _STATE.get(device)
    if st is None:
        st = {
            "ws": torch.empty(WS_ROWS * 66, dtype=torch.float32, device=device),
            "cnt": torch.zeros(CNT, dtype=torch.int32, device=device),
            "one": torch.ones(1, dtype=torch.float32, device=device),
            "sms": torch.cuda.get_device_properties(device).multi_processor_count,
        }
        _STATE[device] = st
    return st


def supported(num_heads, num_kv_heads, head_dim, eps) -> bool:
    """Static eligibility (the hook checks the FP8 E4M3 cache and page size 1 per call): Hopper and the Muse head layout
    this kernel is built for (16 query heads per pair of KV heads, head_dim 64, RMS eps 1e-5)."""
    if not envs.SGLANG_MUSE_VERIFY_ATTN.get() or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_capability() == (9, 0)
        and head_dim == 64
        and num_kv_heads % 2 == 0
        and num_heads == 8 * num_kv_heads
        and eps == 1e-5
    )


def eligible(device, batch: int, num_kv_heads: int, max_ctx: int) -> bool:
    """Per-shape (once per CUDA-graph batch size): 8 to 32 (request, KV-head pair) units, each SM 16+ tiles. Under
    8 a request's one merging CTA is slower than FA3 (H200: 1.35-1.40x at 4 units, 0.69-0.71x at 8); 32 is the
    single-warp unit scan's limit."""
    units = batch * (num_kv_heads // 2)
    sms = _state(device)["sms"]
    return 8 <= units <= 32 and units * (max_ctx + Q_LEN) >= 64 * 16 * sms


def run(qkv, k_cache, v_cache, page_table, cache_seqlens, cache_loc, k_scale, v_scale, scaling, num_heads,
        num_kv_heads, out):
    """qkv: [B * 8, (2 Hq + 2 Hkv) * 64] BF16 (q | k | v | gate), contiguous. k_cache / v_cache: the layer's FP8 pool
    rows [slots, Hkv * 64]. page_table: int32 [B, >= max length] rows (row stride = stride(0)). cache_seqlens: int32 [B],
    prefix + 8 (FA3's). cache_loc: int64 [B * 8] slots of the block's tokens. out: [B * 8, Hq * 64] BF16 (gated)."""
    device = qkv.device
    st = _state(device)
    batch = cache_seqlens.shape[0]
    if not st.get("logged"):
        st["logged"] = True
        logger.info(f"Muse verify attention: attn_bal on full-attention TARGET_VERIFY (first at bs {batch})")
    G = st["sms"]
    max_ctx = page_table.shape[1]
    balw = max(0, min(BAL_W, batch * (num_kv_heads // 2) * (max_ctx + Q_LEN) // (8 * G)))
    ks = st["one"] if k_scale is None else k_scale
    vs = st["one"] if v_scale is None else v_scale
    _ext().run(
        qkv.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(),
        cache_loc.data_ptr(), ks.data_ptr(), vs.data_ptr(), out.data_ptr(), st["ws"].data_ptr(), st["cnt"].data_ptr(),
        WS_ROWS, batch, num_heads, num_kv_heads, page_table.stride(0), G, scaling * LOG2E, balw, Q_LEN,
        torch.cuda.current_stream(device).cuda_stream,
    )
    return out
