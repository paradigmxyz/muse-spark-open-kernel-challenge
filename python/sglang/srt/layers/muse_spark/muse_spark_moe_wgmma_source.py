"""CUDA template of the Muse Spark MoE WGMMA engine and the generator of its register-sourced WGMMA loops.

Terms used in the comments:
  phase, MODE  1 = gate/up projection (gemm1), 2 = down projection (gemm2).
  row          one (token, slot) pair routed to a local expert. A token has 8 slots.
  active       an expert with at least one row on this rank; `a` numbers the active experts, most rows first.
  pass         up to 64 rows of one expert, multiplied by all of that expert's weights.
  token group  8 rows of a pass. NT is the number of token groups in a pass, from 1 to 8.
  tile         one warp's share of the output columns: 8 columns in phase 1, 16 in phase 2. tau is its number.
  item         8 consecutive tiles of one pass, the unit of work one CTA claims from the queue.
  chunk        64 input columns. A group is the chunks staged together, a stage the shared memory holding one group's token values.
  A, B         the multiply's operands: A = weights decoded into registers, B = token values read from shared memory.
  small pass   a pass of at most 8 rows (NT 1). It runs on mma.sync in cta_pass; every other pass runs register-sourced WGMMA in cta_pass_rs.
  item pair    a CTA running a small pass may claim two consecutive items at once, see PAIR_LEAD.
  PDL          programmatic dependent launch: a kernel may start before its predecessor ends, and griddepcontrol.wait blocks until it has.

Kept as is on purpose. Some pieces of this source have no effect, and a comment says so at each: the qoff parameter and
the prefetch block it guards (the wrapper passes qoff = 0), the W1o/S1o/W2o/S2o arguments (the wrapper passes the same
weights again), `jt % NT` and `jt / NT` in run_pass (always jt and 0), the zero second halves in combine_tokens, and the
meta[3] store and the ss[0..P) clear in route_kernel. A build that removed them (Nov 2026) changed the PTX of fused_kernel
and route_kernel and hung the first benchmark rung of two full serving runs on 8 x H200; builds with this source have run
the full ladder without a hang. The once-run loop in the small-pass path also stays (removing it raises register spills).
Remove any of these only together with a native re-validation of the whole serving ladder.
"""

from sglang.srt.layers.muse_spark.muse_spark_moe_common_source import (
    CUDA_BF16_AND_SYNC_HELPERS,
    CUDA_MMA_AND_MEMORY_HELPERS,
    CUDA_PDL_AND_ACTINFO_HELPERS,
)

SCALE_SLOT_OFFSET = 73824  # byte offset of the per-thread scale slots in the fused kernel's dynamic shared memory

_CUDA_TEMPLATE = (
    r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256
// g_p2a[pass number] = active expert owning that pass, filled by fused_kernel. At most 2048 tokens give at most 508 passes.
#define PASS_TABLE_MAX 1024
__shared__ unsigned short g_p2a[PASS_TABLE_MAX];
#define PASS_TOK 64     // rows per pass
#define PASS_SHIFT 6
''' +
    CUDA_MMA_AND_MEMORY_HELPERS +
    CUDA_BF16_AND_SYNC_HELPERS +
    r'''// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per active expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so the previous call's combine completes before route resets anything. Fused and combine may
// start work on independent inputs early, but wait before every read of something a predecessor produces. Route re-zeroes
// the queue and done[] each call, and the first P entries of ss (phase 2 then writes every ss entry combine reads).
// PDL never replaces the release/acquire protocol between the two phases inside fused_kernel.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

''' +
    CUDA_PDL_AND_ACTINFO_HELPERS +
    r'''
// Rebuilds the routing tables for this call in meta (CTA 0) and permutes x into perm_x (all other CTAs).
extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
  pdl_launch();  // every CTA does this, whichever work it has below
  if (blockIdx.x != 0) {   // each row's words go in the order the register-sourced loops read them
    const int stride = (gridDim.x - 1) * blockDim.x;
    int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int k = i & 31;
    int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
    for (; i < M * 2048; i += stride, old += stride) perm_x[i] = x[old];
    return;
  }
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  const int local_start = *ls_ptr;  // layer: ids are global, the first local id comes from the device
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  {  // deterministic ranks: rank = number of earlier slots of the same expert (slot order); s_cnt = per-expert totals
    int* wcnt = s_rank + P;                                   // [32 warps][local_count] counts, then warp bases
    for (int j = tid; j < 32 * local_count; j += blockDim.x) wcnt[j] = 0;
    __syncthreads();
    const int ch = ((P + 1023) >> 10) << 5;                   // slots per warp (blockDim.x == 1024), multiple of 32
    const int b0 = wid * ch, b1 = min(P, b0 + ch);
    int* wc = wcnt + wid * local_count;
    for (int i0 = b0; i0 < b1; i0 += 32) {
      const int i = i0 + lane;
      const int e = i < b1 ? ids[i] - local_start : -1;
      if ((unsigned)e < (unsigned)local_count) atomicAdd(&wc[e], 1);
    }
    __syncthreads();
    for (int e = tid; e < local_count; e += blockDim.x) {
      int run = 0;
      for (int w = 0; w < 32; ++w) { const int v = wcnt[w * local_count + e]; wcnt[w * local_count + e] = run; run += v; }
      s_cnt[e] = run;
    }
    __syncthreads();
    for (int i0 = b0; i0 < b1; i0 += 32) {
      const int i = i0 + lane;
      const int e = i < b1 ? ids[i] - local_start : -1;
      const bool loc = (unsigned)e < (unsigned)local_count;
      const unsigned grp = __match_any_sync(0xffffffffu, loc ? e : -1);
      const int below = __popc(grp & ((1u << lane) - 1u));
      const int r = loc ? wc[e] + below : -1;
      __syncwarp();
      if (loc && below == __popc(grp) - 1) wc[e] += __popc(grp);
      __syncwarp();
      if (i < b1) s_rank[i] = r;
    }
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt / PASS_TOK))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // Marlin keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    // No kernel of this engine reads meta[3]; the store is kept for PTX identity (see the module docstring).
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;   // not needed (phase 2 writes every ss entry combine reads); kept for PTX identity
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u

// masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to Marlin's SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\n\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\n\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\n\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\n\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\n\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\n\t"
      "mul.ftz.f32 %0, sl_s, %2;\n\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// A CTA (8 warps) takes an item and each warp computes one tile of it. The token values are staged once per CTA in shared
// memory (cp.async, XOR-swizzled); the weights stream straight into registers.
#define WRING 8                  // chunks of weights a warp holds in registers
#define NSTAGE 2                 // stages in shared memory
#define CH 8                     // chunks per group at NT <= 4
#define STAGE_MAX (CH * 4096)    // bytes of one stage
// Item pairs: while item + PAIR_LEAD * gridDim.x < total, the claim a small pass makes at its end takes 2 consecutive items
// (slot value | PAIR_BIT). If both are in one pass they run in a single cta_pass call, which keeps the staged B and the weights in registers.
#define PAIR_LEAD 3
#define PAIR_BIT (1 << 30)

// Phase 1 reads x, which does not change during the kernel, with .ca. Phase 2 reads inter, written earlier in this kernel, with .cg, which does not allocate in L1.
template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Output column that the register-sourced form of phase 1 stores for canonical column c.
__device__ __forceinline__ int gperm_col(int c) {
  return (c & ~63) | ((c & 12) << 2) | ((c & 2) << 2) | ((c & 48) >> 3) | (c & 1);
}
// The generated register-sourced loops, NT >= 2. No C++ code touches the live A or accumulator registers.
%RS_ASM%


// Computes one tile of a small pass, or two with a run (flags bit 1), using mma.sync. Returns the number of items computed.
template <int MODE>
__device__ __noinline__ int cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ b_src, bool b_copy, int b_dst,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int flags) {
  constexpr int SUB = 1024;                  // bytes of one chunk: 8 rows of 128 bytes
  constexpr int STAGE_BYTES = CH * SUB;
  constexpr int NGRP = 64 / 8;               // groups per tile
  const int g = lane >> 2, t = lane & 3;
  float acc[4], acc2[4];
  // flags bit 0 = finalize form (see the comment in phase 2's epilogue).
  // flags bit 1 = run: this warp computes tile tau and then tile tau + 1, because the CTA holds a pair of items in one pass.
  //   Both tiles use the same rows and layout, so all of B stays in shared memory with no reload, wait or barrier between them. The
  //   weight and scale streams continue into tau + 1, so the first tile's last group refills the registers from tau + 1's start.
  // flags bit 2 = the claim made at the end of this call takes 2 consecutive items.
  const bool claim_pair = (flags & 4) != 0;
  bool run_next = (flags & 2) != 0;
  // All 64 chunks of B are staged at once (64 KB, both stages) and stay resident for the whole call.
  if (b_copy) {
#pragma unroll 1
    for (int k = 0; k < NGRP; ++k) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + b_dst, b_src + (CH * k + h) * 128);
    }
  }
  cp_commit();
  const uint4* wpc = wp;
  uint4 wr[WRING];
#pragma unroll
  for (int i = 0; i < WRING; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp;
  uint4 sq = ldg_stream(spc);
  cp_wait<0>();
  __syncthreads();
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  static_assert(CH == 8 && NSTAGE == 2 && WRING <= 8, "the group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0, nitem = 1;
#pragma unroll 1
  for (;;) {   // one iteration per tile; a run iterates twice
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i] = 0.f; acc2[i] = 0.f; }
    for (int grp = 0; grp < NGRP; ++grp) {
      // The CTA takes its next item from the queue at the start of the last group of this item. In a run that is
      // only in the second tile, because the CTA already owns the run's second item.
      if (qctr != nullptr && !run_next && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, claim_pair ? 2 : 1);   // result used after the loop
      uint4 sn;
      const bool more = (grp + 1 < NGRP);
      const bool refill = more || run_next;   // a run's first tile streams on into tile tau + 1
      if (refill) sn = ldg_stream(spc + 32);
      const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
      const u32 so = (u32)grp * (u32)STAGE_BYTES;
      const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 wq = wr[c % WRING];
        if (refill) wr[c % WRING] = ldg_stream(wpc + (c + WRING) * 32);
        const u32 q = sw[c >> 1];
        const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
        u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
        // Two K = 16 steps per loop: decode both sets of weights, read one 16-byte token fragment, and multiply each half of it.
        // The order of these multiplies is the order the accumulators see, which decides the rounding of the sum.
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          u32 a0, a1, a2, a3, d0, d1, d2, d3;
          decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
          decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB));
          mma16816(acc, a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2, d0, d1, d2, d3, bv.z, bv.w);
        }
      }
      if (refill) sq = sn;
      wpc += 8 * 32;   // after the last group these point at tile tau + 1
      spc += 32;
    }
    const bool last = !run_next;   // a run's first tile ends without any CTA barrier (B stays, read-only)
    if (last) {
      if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed | (claim_pair ? PAIR_BIT : 0);     // read by all threads after the CTA barrier that ends the item
      cp_wait<0>();
      __syncthreads();   // all warps done reading the stages
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += acc2[i];
    if (MODE == 1) {
      u16* inter = (u16*)outp;
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 2 * t + qq;
        if (ti < cnt) {
          // Marlin GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    } else {
      u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in Marlin
      const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 2 * t + qq;
        // Marlin GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (flags & 1) {
          // Variance partials from 32 tokens: per adjacent column pair fma(f_even, f_even, f_odd^2 rounded), the form of
          // stock's Triton finalize.
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // Variance partials below 32 tokens: every square rounded to FP32, no fused multiply-add. Stock's NVFP4 path
          // uses the fused form above at every size, so below 32 tokens the variance is rounded differently from stock's.
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
    if (last) break;
    // The run's second tile: wpc and spc already point at it, B is the same, and its first 8 chunks and first scales are loaded.
    tau += 1;
    run_next = false;
    ++nitem;
  }
  return nitem;
}

// The same job as cta_pass for NT >= 2, with register-sourced WGMMA: the weights are decoded into registers and fed to wgmma.mma_async.
// The whole issue, fence and wait sequence must inline through run_pass, one_pass and do_item into fused_kernel, including the
// lifetime of the accumulators. The epilogues are the same as cta_pass's, except for the phase 1 column order.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    const char* __restrict__ bsrc1, bool bl1, int bd1,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 8, "register-sourced WGMMA covers NT 2 to 8");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each group of four warps shares a B descriptor. Each warp's tile supplies rows 16*w..16*w+15 of the WGMMA, in the register
  // layout PTX defines for A. The assembly keeps two banks of A registers and waits for each commit group before the next stage.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0, bsrc1, bl1, (u32)bd1,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups have retired B before any stage is reused
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // Marlin GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + gperm_col(8 * tau + g)] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in Marlin
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // Marlin GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // Variance partials from 32 tokens: per adjacent column pair fma(f_even, f_even, f_odd^2 rounded), the form of
          // stock's Triton finalize.
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // Variance partials below 32 tokens: every square rounded to FP32, no fused multiply-add. Stock's NVFP4 path
          // uses the fused form above at every size, so below 32 tokens the variance is rounded differently from stock's.
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
  }
}

// Works out which token values this thread stages, then runs the pass. Returns the number of items computed (2 for a run).
template <int MODE, int NT>
__device__ __forceinline__ int run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int NSEG = NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = token group jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;   // jt < NT, so j = jt and kk = 0, but the compiler cannot see it and simplifying changes the code
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * 8192;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  int used = 1;
  if constexpr (NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
    used = cta_pass<MODE>(wpo, spo, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  }
  return used;
}

// Runs the part of pass p that belongs to tile tau, with the loop form that fits its size.
template <int MODE>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri, int pair_flags, int& used) {
  const int tg0 = PASS_TOK * p;
  // pair_flags bit 3 = the CTA already owns the next item (from a 2-item claim): then only a run (bit 1) claims, in its second tile.
  // pair_flags bit 2 = a small pass's claim may take 2 items. Register-sourced passes always claim 1 and never run.
  const int run = pair_flags & 2;
  int* const q_small = ((pair_flags & 8) != 0 && run == 0) ? nullptr : qctr;
  int* const q_large = ((pair_flags & 8) != 0) ? nullptr : qctr;
  const int ptok = min(PASS_TOK, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = 8;
  // PASS_TOK is 8 token groups, so this loop runs once. Removing the loop, the min or the claim test changes the compiled code.
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (nt == 1) {
      used = run_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? q_small : nullptr, qslot, tri | run | (pair_flags & 4));
    } else if (nt == 2) {
      run_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else if (nt == 3) {
      run_pass<MODE, 3>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else if (nt == 4) {
      run_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else if (nt == 5) {
      run_pass<MODE, 5>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else if (nt == 6) {
      run_pass<MODE, 6>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else if (nt == 7) {
      run_pass<MODE, 7>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    } else {
      run_pass<MODE, 8>(wp, sp, wpo, spo, bin, row_tok, tid, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                       (t0 + 8 * nt >= ptok) ? q_large : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bperm, const char* __restrict__ bcanon,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri, int pair_flags, int& used) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int ipe = NTILES / 8;              // items per (expert, pass)
  const int ps = item / ipe;
  const int gi = item % ipe;
  // the active expert whose pass range contains ps
  const int a = g_p2a[ps];
  const int p = ps - s_info[a].cp;
  // Run (bit 1) if the CTA owns the next item (pair_flags bit 3), that item is in the same phase and pass (gi + 1 < ipe: same
  // expert, tokens and B rows) and the pass is small. The pair's 16 tiles then go 2 per warp: tiles 2 * warp and 2 * warp + 1,
  // adjacent in memory, so each warp's weight and scale streams run on from one to the other.
  const int flags = pair_flags | (((pair_flags & 8) != 0 && (gi + 1 < ipe && min(PASS_TOK, s_info[a].cnt - PASS_TOK * p) <= 8))
                        ? 2 : 0);
  const int tau = gi * 8 + ((flags & 2) ? 2 * warp : warp);
  const int e = s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Only phase 1 needs two input tensors: x for small passes, the permuted x for the others. inter rows already match phase 2.
  const char* bin = (MODE == 1 && min(PASS_TOK, cnt - PASS_TOK * p) <= 8) ? bcanon : bperm;
  // All global offsets stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * 2048 + lane;
  const uint4* sp = Sr + tile * (8 * 32) + lane;
  const uint4* wpo = Wo + tile * 2048 + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
  one_pass<MODE>(wp, sp, wpo, spo, bin, row_tok, tid, smem_all, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, flags, used);
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; a host may use qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). The wrapper always passes qoff = 0: every item comes from the queue. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(256, 2)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, const int* __restrict__ ls_ptr, int M, const int* ids, int local_count,
             // W1o/S1o/W2o/S2o: the wrapper passes W1/S1/W2/S2 again; kept for PTX identity (see the module docstring)
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff, const char* xp) {
  const int local_start = *ls_ptr;  // ids are global; weights and scales are rank-local, indexed from 0
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // The WGMMA B descriptor's 128-byte swizzle needs a real 1024-byte base alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
  // The prologue, up to pdl_wait below, reads only original inputs (ids), prepared global scales and immutable weights: no meta, queue
  // counter or scratch tensor a predecessor writes.
  // Rebuild route_kernel's per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  if (tid < LC_MAX) { f_cnt[tid] = 0; f_ac[tid] = 0; f_ae[tid] = 0;
    if (tid < local_count) { f_g1[tid] = gs1[tid]; f_g2[tid] = gs2[tid]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + PASS_TOK - 1) >> PASS_SHIFT; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  for (int i = tid; i < n_act; i += blockDim.x) { const int c0 = s_info[i].cp, c1 = s_info[i + 1].cp; 
    for (int q = c0; q < c1 && q < PASS_TABLE_MAX; ++q) g_p2a[q] = (unsigned short)i; }
  __syncthreads();
  const int tri = M >= 32;     // variance-partial form (see cta_pass): FMA pairs from 32 tokens, separately rounded squares below
  const int npass_total = s_info[n_act].cp;
  const int total1 = npass_total * (512 / 8);
  const int total2 = npass_total * (256 / 8);
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  // No effect, and it never runs because the wrapper passes qoff = 0: what is left of a removed prefetch. The compiler keeps the
  // search and `tile` holds the PTX's instruction order, so deleting this block changes fused_kernel's PTX. A later change can.
  if (item < qoff && item < total) {
    const bool p1 = item < total1;
    const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1;
    const int ipe = NTILES / 8;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const unsigned long long tile = (unsigned long long)s_info[lo].e * NTILES + gi * 8 + warp;
    (void)tile;
  }
  pdl_wait();  // before the first read of route's metadata or the queue counter
  pdl_launch();  // lets combine start; all CTAs do this, including those with no queue work
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
  // A small pass's claim takes 2 consecutive items while item + PAIR_LEAD * grid < total (the final waves keep single
  // items). The CTA computes them in order (a pair in one pass in one cta_pass call) and claims again only in the
  // second, so a CTA still claims only after its current item passed its wait. Deadlock freedom holds as
  // above: a pending item is always current + 1, so the smallest unfinished phase-1 item is always being computed and
  // a phase-1 item never waits; a pair whose first item is phase 2 has a phase-2 second item.
  int claim_state = 1;   // bit 0: slot the next claim goes to; bit 1: the CTA also owns item + 1 (2-item claim) and has not started it
  while (item < total) {
    int a = -1, used = 1;
    const int pair_flags = (item + PAIR_LEAD * (int)gridDim.x < total ? 4 : 0) | ((claim_state & 2) << 2);
    if (item < total1)
      a = do_item<1>(item, W1, S1, xp, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done,
                     smem_all, tid, lane, warp, counter, s_next + (claim_state & 1), tri, pair_flags, used);
    else
      do_item<2>(item - total1, W2, S2, inter, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done,
                 smem_all, tid, lane, warp, counter, s_next + (claim_state & 1), tri, pair_flags, used);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, used * 8);   // all of the CTA's stores to inter[] precede this
    if ((claim_state & 2) && used == 1) {
      // The pair's second item did not run with the first (other pass, or register-sourced): take it now. No claim was made,
      // so the other slot still holds the pair.
      item = (s_next[(claim_state & 1) ^ 1] & (PAIR_BIT - 1)) + 1 + qoff;
      claim_state &= 1;
    } else {
      const int v = s_next[claim_state & 1];
      item = (v & (PAIR_BIT - 1)) + qoff;
      claim_state = ((claim_state & 1) ^ 1) | ((v >> 30) << 1);
    }
  }
}

// Marlin's finalize accumulates with Triton's fused multiply-add at every call size.
__device__ __forceinline__ void combine_tokens(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
                                               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out) {
  const int t = blockIdx.x / 2;
  const int col_slice = blockIdx.x % 2;
  const int tid = threadIdx.x;
  const int col = (col_slice * 256 + tid) * 8;
  const int* pos = meta + META_POS;
  float wv[8];
  {
    const uint4* wp = (const uint4*)(nw + col);
    // b, py[s][1] and o[1] below are zero halves that nothing reads; kept for PTX identity (see the module docstring).
    const uint4 a = pdl_load_u4(wp), b = make_uint4(0,0,0,0);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // before any read of pos[], ss[] or y[]

  // Every tensor produced by fused_kernel is first read after the PDL wait.
  // Issue the BF16 output reads while the independent norm partials reduce.
  uint4 py[8][2];
  unsigned int live = 0;
  const uint4 p0 = pdl_load_u4((const uint4*)(pos + t * 8));
  const uint4 p1 = pdl_load_u4((const uint4*)(pos + t * 8 + 4));
  const int rows[8] = {(int)p0.x,(int)p0.y,(int)p0.z,(int)p0.w,
                       (int)p1.x,(int)p1.y,(int)p1.z,(int)p1.w};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int row = rows[s];
    uint4 a = make_uint4(0,0,0,0), b = a;
    if (row >= 0) {
      live |= 1u << s;
      const uint4* yp = (const uint4*)(y + (long long)row * 4096 + col);
      a = pdl_load_u4(yp);
    }
    py[s][0] = a; py[s][1] = b;
  }
  __shared__ float partial_inv[8];
  const int nslot = tid >> 5, nlane = tid & 31;
  const int nrow = pdl_load_i(pos + t * 8 + nslot);
  float nsum = 0.f;
  if (nrow >= 0) {
    const float* np = ss + (long long)nrow * 256 + nlane;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) nsum += pdl_load_f(np + ni * 32);
#pragma unroll
    for (int nd = 16; nd; nd >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, nd);
  }
  if (nlane == 0) partial_inv[nslot] = rsqrtf(__fadd_rn(__fmul_rn(nsum, 1.f / 4096.f), 1e-8f));
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if ((live >> s) & 1u) {
      const float inv = partial_inv[s], sw = slot_w[s];
      const uint4 a = py[s][0], b = py[s][1];
      const u32 yr[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float n0 = __fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv);
        const float n1 = __fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv);
        acc[2 * i] = __fmaf_rn(n0, sw, acc[2 * i]);
        acc[2 * i + 1] = __fmaf_rn(n1, sw, acc[2 * i + 1]);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 4; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + col);
  dst[0] = o[0];
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out) {
  combine_tokens(y, ss, meta, tw, nw, out);
}

'''
)

_RS_DISPATCH = (
    r'''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, const char* bs1, bool bl1, u32 bd1,
    u32 sm, int* qc, u32 qs) {
  static_assert(NT >= 2 && NT <= 8, "register-sourced WGMMA covers NT 2 to 8");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_1_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_1_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_1_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_1_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_2_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_2_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_2_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_2_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  }
}
'''
)


def _generate_rs_assembly():
    """The register-sourced WGMMA loops, one per NT and phase; phase 1 stages B with cache policy ca, phase 2 with cg.
    Up to NT 4 a group is 8 chunks, from NT 5 up it is 4. From NT 5 up each group's scales come from this thread's shared
    slot (byte SCALE_SLOT_OFFSET + 8 * tid of the dynamic shared memory) rather than a global load at the group start: the scales
    of group g + 1 are copied by cp.async in their own commit group after chunk 0's decode (the slot's old value is
    consumed by then) and read back (ld.shared) after group g + 1's cp.async.wait_group."""
    result = []
    for nt in (2, 3, 4, 5, 6, 7, 8):
        ch = 4 if nt >= 5 else 8
        ng = 64 // ch
        nr = 4 * nt
        sb = ch * nt * 1024
        staged_scales = nt >= 5   # scales come through a shared-memory slot; otherwise from a global load at the group start
        names = ("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid") + (("bs1", "bl1", "bd1") if nt >= 5 else ())
        inp = {name: f"%{nr + i}" for i, name in enumerate(names)}
        slot = [f"mad.lo.u32 dst, {inp['tid']}, 8, {inp['sm']};", f"add.u32 dst, dst, {SCALE_SLOT_OFFSET};"]
        p = [
            "{",
            ".reg .pred accumulate, copy, copy1, more, claim;",
            f".reg .b32 wr<{4 * ch}>, aa<16>, bb<16>, sf<4>;",
            ".reg .b32 sgp, sf_late, rr0, rr1, rr2, rr3, tmp;",
            ".reg .b32 grp, cur, dst, off, got;",
            ".reg .b64 dbase;",
            ".reg .b64 wp_, sp_, bp_, bp1_, ptr_, desc;",
            "setp.ne.u32 accumulate, 1, 0;",
            f"mov.u64 wp_, {inp['wp']};",
            f"mov.u64 sp_, {inp['sp']};",
            f"mov.u64 bp_, {inp['bs']};",
            "mov.u32 grp, 0;",
            "mov.u32 got, 0;",
            f"setp.ne.u32 copy, {inp['bl']}, 0;",
        ]
        if nt >= 5:
            p += [f"mov.u64 bp1_, {inp['bs1']};", f"setp.ne.u32 copy1, {inp['bl1']}, 0;"]
        if not staged_scales:
            p += ["ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];"]
        for h in range(ch):
            p += [
                f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                f"add.u32 dst, dst, {inp['bd']};",
                f"add.u64 ptr_, bp_, {h * 128};",
                "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;",
            ]
            if nt >= 5:
                p += [
                    f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                    f"add.u32 dst, dst, {inp['bd1']};",
                    f"add.u64 ptr_, bp1_, {h * 128};",
                    "@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;",
                ]
        if staged_scales:
            p += slot + ["cp.async.ca.shared.global [dst], [sp_], 8;"]
        p += ["cp.async.commit_group;"]
        for c in range(ch):
            regs = ",".join((f"wr{4 * c + i}" for i in range(4)))
            p += [f"add.u64 ptr_, wp_, {c * 512};", f"ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];"]

        def sgp_of(c):
            return [
                f"prmt.b32 sgp, sf{c // 2}, 0, {('0x4140' if c % 2 == 0 else '0x4342')};",
                "mad.lo.u32 sgp, sgp, 16, 0x76007600;",
            ]

        def decode(c, sg):
            bank, out = ("aa" if c % 2 == 0 else "bb", [])
            for s in range(4):
                w = f"wr{4 * c + s}"
                out += [
                    f"and.b32 rr0, {w}, 0x81c081c0;",
                    f"shf.l.wrap.b32 rr1, {w}, {w}, 10;",
                    "shl.b32 rr2, rr1, 3;",
                    "and.b32 rr1, rr1, 0x81c081c0;",
                    "mov.b32 rr2, rr2;",
                    "and.b32 rr2, rr2, 0x81c081c0;",
                    f"and.b32 rr3, {w}, 0x001b001b;",
                    "mul.lo.u32 rr3, rr3, 0x4108;",
                    "and.b32 rr3, rr3, 0x81c081c0;",
                    "{ .reg .b16 lo, hi; .reg .b32 sl, sh;",
                    f"mov.b32 {{lo,hi}}, {sg};",
                    "mov.b32 sl, {lo,lo};",
                    "mov.b32 sh, {hi,hi};",
                    f"mul.rn.bf16x2 {bank}{4 * s}, rr0, sl;",
                    f"mul.rn.bf16x2 {bank}{4 * s + 1}, rr1, sh;",
                    f"mul.rn.bf16x2 {bank}{4 * s + 2}, rr2, sl;",
                    f"mul.rn.bf16x2 {bank}{4 * s + 3}, rr3, sh;",
                    "}",
                ]
            return out

        def mmas(c):
            bank, outs, q = ("aa" if c % 2 == 0 else "bb", ",".join((f"%{i}" for i in range(nr))), [])
            for s in range(4):
                ars = ",".join((f"{bank}{4 * s + i}" for i in range(4)))
                q += [
                    f"add.s64 desc, dbase, {c * nt * 1024 + s * 32 >> 4};",
                    f"wgmma.mma_async.sync.aligned.m64n{8 * nt}k16.f32.bf16.bf16 {{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;",
                ]
            return q + ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 1;"]

        def wnext(c):
            regs = ",".join((f"wr{4 * c + i}" for i in range(4)))
            return [
                f"add.u64 ptr_, wp_, {(ch + c) * 512};",
                f"@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];",
            ]

        def snext():
            return [
                "add.u32 tmp, grp, 1;",
                "shr.u32 tmp, tmp, 1;",
                "mul.wide.u32 ptr_, tmp, 512;",
                "add.u64 ptr_, sp_, ptr_;",
                "add.u32 tmp, grp, 1;",
                "and.b32 tmp, tmp, 1;",
                "shl.b32 tmp, tmp, 3;",
                "cvt.u64.u32 desc, tmp;",
                "add.u64 ptr_, ptr_, desc;",
                *slot,
                "@more cp.async.ca.shared.global [dst], [ptr_], 8;",
                "cp.async.commit_group;",
            ]

        def scale_dec(c):
            if staged_scales:
                return sgp_of(c) + decode(c, "sgp")
            q = []
            if c != 7:
                q += sgp_of(c)
            if c == 6:
                q += [
                    "prmt.b32 sf_late, sf3, 0, 0x4342;",
                    "mad.lo.u32 sf_late, sf_late, 16, 0x76007600;",
                    "add.u64 sp_, sp_, 512;",
                    "@more ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];",
                ]
            return q + decode(c, "sf_late" if c == 7 else "sgp")

        def bcopies():
            q = [
                "xor.b32 off, grp, 1;",
                "and.b32 off, off, 1;",
                f"mul.lo.u32 off, off, {sb};",
                f"add.u32 off, {inp['sm']}, off;",
                f"add.u32 off, off, {inp['bd']};",
                "and.pred copy, copy, more;",
            ] + (["and.pred copy1, copy1, more;"] if nt >= 5 else [])
            for h in range(ch):
                q += [
                    f"add.u32 dst, off, {h * nt * 1024};",
                    f"add.u64 ptr_, bp_, {ch * 128 + h * 128};",
                    "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;",
                ]
                if nt >= 5:
                    q += [
                        "xor.b32 dst, grp, 1;",
                        "and.b32 dst, dst, 1;",
                        f"mul.lo.u32 dst, dst, {sb};",
                        f"add.u32 dst, {inp['sm']}, dst;",
                        f"add.u32 dst, dst, {inp['bd1']};",
                        f"add.u32 dst, dst, {h * nt * 1024};",
                        f"add.u64 ptr_, bp1_, {ch * 128 + h * 128};",
                        "@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;",
                    ]
            return q + ["cp.async.commit_group;"]

        head = [
            "RS_GROUP:",
            f"setp.lt.u32 more, grp, {ng - 1};",
            f"setp.eq.u32 claim, grp, {ng - 1};",
            f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
            f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;",
            f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;",
            "and.b32 off, grp, 1;",
            f"mul.lo.u32 off, off, {sb};",
            f"add.u32 cur, {inp['sm']}, off;",
            "shr.u32 dst, cur, 4;",
            "cvt.u64.u32 dbase, dst;",
            "or.b64 dbase, dbase, 0x4000004000010000;",
        ]
        p += (
            head
            + ["cp.async.wait_group 0;"]
            + (slot + ["ld.shared.v2.u32 {sf0,sf1}, [dst];"] if staged_scales else [])
        )
        p += ["bar.sync 0;", "fence.proxy.async.shared::cta;"] + bcopies()
        for c in range(ch):
            p += scale_dec(c) + (snext() if staged_scales and c == 0 else []) + wnext(c) + ["wgmma.fence.sync.aligned;"] + mmas(c)
        p += ["wgmma.wait_group.sync.aligned 0;"]
        p += [
            f"add.u64 wp_, wp_, {ch * 512};",
            f"add.u64 bp_, bp_, {ch * 128};",
            "add.u32 grp, grp, 1;",
            *([f"add.u64 bp1_, bp1_, {ch * 128};"] if nt >= 5 else []),
            "@more bra RS_GROUP;",
            f"setp.ne.u64 claim, {inp['qc']}, 0;",
            f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
            f"@claim st.shared.u32 [{inp['qs']}], got;",
            "}",
        ]
        body = "\n".join(('      "' + line + '\\n"' for line in p))
        outputs = ", ".join((f'"+&f"(acc[{i}])' for i in range(nr)))
        inputs = '"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), "r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)'
        if nt >= 5:
            inputs += ', "l"(bs1), "r"((u32)bl1), "r"(bd1)'
        extra_args = ", const char* bs1, bool bl1, u32 bd1" if nt >= 5 else ""
        for mode, policy in ((1, "ca"), (2, "cg")):
            result.append(
                f'\n__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,\n    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,\n'
                f'    u32 sm, int* qc, u32 qs{extra_args}) {{\n  asm volatile(\n{body.replace("%CP%", policy)}\n    : {outputs}\n    : {inputs}\n    : "memory");\n}}\n'
            )
    result.append(_RS_DISPATCH)
    return "\n".join(result)


def cuda_source():
    """The WGMMA engine's complete CUDA source."""
    assembly = _generate_rs_assembly()
    return _CUDA_TEMPLATE.replace("%RS_ASM%", assembly)
