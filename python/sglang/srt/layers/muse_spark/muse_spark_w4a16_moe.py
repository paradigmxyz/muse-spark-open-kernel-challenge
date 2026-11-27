"""Muse Spark routed experts on H200: NVFP4 x BF16 kernels on ONE in-place weight layout for every token count.

Replaces Marlin (and moe_align, silu_and_mul, the post-expert finalize) behind the stock Marlin backend selection:
``MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading`` calls ``repack_layer`` and
``MuseSpark1xFp4Experts._forward_marlin`` calls ``forward``. The kernels are compiled in-process with NVRTC at load
(never under graph capture) and checked against references before they serve; any failure keeps stock Marlin.
  T <= GV_MAX_TOKENS: gv_fused, one persistent kernel (routing, GEMM1+SwiGLU, GEMM2, finalize). Its grid barriers need
  every SM, so it is off when SMs are shared (PD multiplexing, MPS); the wgmma path then serves these T.
  larger T: moe_route_gather(_small) -> moe_gemm12 (persistent wgmma GEMM1+GEMM2) -> moe_finalize(1), in calls of
  <= MAX_TOKENS_PER_CALL tokens.
  T >= W4_MIN_TOKENS (large prefill chunks): w4_route_* -> w4_gemm1 -> w4_gemm2 (grouped GEMMs on the same layout) ->
  moe_finalize_bf16, in calls of <= W4_MAX_TOKENS tokens; calls of >= PF_MIN_TOKENS run the PF path instead (one fused
  persistent expert kernel on the same layout, bitwise equal to W4: _pf_selfcheck) when it passes its load check.

Shared expert layout (the contract every kernel family reads; there is no second copy). The checkpoint parameters
keep their names, shapes and dtypes; only their bytes are rewritten, losslessly, one expert at a time:
  gate_up_proj u8 [32, 8192, 2048] + gate_up_proj_weight_scale e4m3 [32, 8192, 256]   (GEMM1, N = 8192)
  down_proj    u8 [32, 4096, 2048] + down_proj_weight_scale    e4m3 [32, 4096, 256]   (GEMM2, N = 4096)
  * 16-row tile t of an expert: GEMM1 rows 0-7 = gate rows 8t..8t+7, rows 8-15 = up rows I+8t.. (SwiGLU pairs in
    one thread); GEMM2 rows 16t..16t+15. 128-row block rb = 8 tiles, t = 8 rb + ti.
  * codes, viewed as u32: [rb][G 32][ti 8][mid 2][lane 32][lo 4]. k16 step ks = 8 G + 4 mid + lo (G = 128-k group).
    Lane 4g + c holds the mma/wgmma A fragment of rows (g, g+8) x k = 16 ks + {2c, 2c+1, 2c+8, 2c+9}: 8 E2M1 nibbles,
    bits (mantissa, e0, e1, sign) at row g k 2c|2c+1 -> (6,7,8,15)|(22,23,24,31), row g k 2c+8|2c+9 ->
    (0,1,2,9)|(16,17,18,25), row g+8 k 2c|2c+1 -> (10,11,12,19)|(26,27,28,3), row g+8 k 2c+8|2c+9 ->
    (4,5,14,13)|(20,21,30,29). 9 integer ops give bf16 bits of e2m1 * 2^-126. A 16-block with scale 0 has zero codes.
  * scales, viewed as u8: [rb][G 32][ti 8][g 8][ks8 8][half 2] (half 0 = row g, 1 = row g+8); byte u with
    bf16(sf * 2^119) = 0x7000 + (u << 4), exact for every E4M3 >= 0 (0 -> 0). bf16 code * bf16 scale pair = the exact
    bf16 weight e2m1 * sf * 2^-7.
  * per (rb, G): 8 KB of codes and 1 KB of scales, contiguous (one moe_gemm12 stage); per (tile, G): 1 KB + 128 B.
  * global scales (new fp32 [32] attributes, the native scale_2 stay): muse_gs13 = bf16(gate_up_proj_weight_scale_2[:, 0])
    * 2^7 (stock Marlin keeps the gate column, in bf16; the post-expert RMSNorm cancels the up/gate ratio, as in
    stock), muse_gs2 = bf16(down_proj_weight_scale_2) * 2^7. Applied to the fp32 accumulators.
  Readers: moe_gemm12 TMA-loads one (rb, G) stage. gv_fused warp w reads G = 2w, 2w+1 of a tile: 4 x 16 B of codes per
  lane and 2 x 128 B of scales per warp. The W4 grouped GEMMs (w4_gemm1/2, prefill calls of >= W4_MIN_TOKENS) load
  128-k stages (their 64-k blocks = mid 0/1, codes and scales from two pointers) with this scale encoding.

Numerics follow stock's rounding points: GEMM outputs bf16(bf16(acc) * gs) as Marlin writes them, SwiGLU as stock's
silu_and_mul from those bf16 values, finalize with stock's bf16 effective norm weight and its operation order.
"""

import ctypes
import functools
import logging
import re
import struct
import types

import torch

from sglang.srt.environ import envs

try:
    from cuda.bindings import driver, nvrtc
except ImportError:  # CPU-only installs; usable() keeps the stock path then
    driver = nvrtc = None

logger = logging.getLogger(__name__)

# False keeps stock Marlin for every layer.
USE_W4A16 = envs.SGLANG_MUSE_SPARK_W4A16_MOE.get()
# gv_fused at T <= this (its tables allow <= 32), the wgmma path above. Not bitwise vs the wgmma path at the same T
# (fp32 split-K order, expert-block rel-L2 ~3-6e-4). H200, one MoE layer, gv / wgmma time: T=16 +1.4..4.7% (4 cases,
# 2 routings); T=24 +8.6..9.3% at 13-16 local routes but -0.2..-1.5% at 26-28 (the busiest EP rank sets the step).
GV_MAX_TOKENS = envs.SGLANG_MUSE_GV_MAX_TOKENS.get()
assert 0 <= GV_MAX_TOKENS <= 32, GV_MAX_TOKENS
# Prefill calls of <= this many tokens. H200, EP8-like routing (~1 local route/token), MoE us at 16K tokens: calls of
# 2048 4529, 4096 4001, 6144 3923. Transient y + staged chunks ~2.4 GB at 6144, below stock Marlin's caches at a 16K
# chunk (~3 GB).
MAX_TOKENS_PER_CALL = 6144
# Prefill calls of >= W4_MIN_TOKENS tokens run the W4 grouped GEMMs (W4_MAX_TOKENS below): the measured crossover on
# balanced EP8 routing (~1 local route/token over 32 experts). H200, W4 / wgmma MoE time: 2048 1.037, 2304 1.004,
# 2560 0.967, 2816 0.904, 3072 0.918, 3584 0.892; a concentrated routing (softmax(1.2 randn) over 256 experts,
# ~0.9 local routes/token) still favours wgmma at 2048..3584 (1.02..1.18).
W4_MIN_TOKENS = 2560
# moe_finalize_bf16: 8-column groups per thread (512 / FIN_NG threads per token); every choice gives bitwise the same
# output. H200 MoE us, NG 1 -> 4: 16K tokens 3273 -> 3203 (EP8 routing), 2560 743 -> 740.
FIN_NG = 4
# moe_finalize1 (one read of y, registers) at M <= this, moe_finalize (two reads) above: the measured crossover lies
# between 128 and 256 tokens. H200, finalize alone, us two-pass / one-pass: M=24 9.5 / 8.7, 64 9.8 / 9.1,
# 128 9.3 / 8.8, 256 11.2 / 12.0, 753 16.7 / 20.4.
FIN_ONE_MAX_TOKENS = 128

TOP_K = 8
LOCAL = 32
H = 4096
I = 4096
# W4 / PF calls take at most this many tokens: their transient expert-order rows (x, reused as y, and act: TOP_K x
# (H + I) bf16 per token) stay within 2 GiB, about what a wgmma call of MAX_TOKENS_PER_CALL tokens uses.
W4_MAX_TOKENS = (2 << 30) // (TOP_K * (H + I) * 2)
WG_CHUNK = 64
WG_MAX_NTL = WG_CHUNK // 8
WG_CFG = {"WG_ST": 4, "WG_MINB": 2, "WG_CH": 2, "WG_BATCH": 4}


def _wg_smem(cfg):
    # stages | full[ST], empty[ST] mbarriers + uq[4] rounded up to 128 B (WG_ST >= 7 overflowed a fixed 128) | pairs
    return cfg["WG_ST"] * (8192 + 1024 + WG_CHUNK * 256) + (16 * cfg["WG_ST"] + 16 + 127) // 128 * 128 + 8 * 32 * 16
RG_MAX_R = 48 * 1024   # moe_route_gather: 4 * R B of dynamic smem (+ ~5.9 KB static) must fit the 227-KB opt-in limit
assert MAX_TOKENS_PER_CALL * TOP_K <= RG_MAX_R
assert 1 + LOCAL + RG_MAX_R // WG_CHUNK <= 1024   # moe_route_gather zeroes the 1 + cmax counters one per thread
XS_CHUNK_ELEMS = 32 * 16 * 8 * 2 * 8 * 8   # staged activations per chunk (bf16 elements, 1 MB)

CUDA_TEMPLATE = r"""typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__

DEVI u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEVI void mbar_init(u64* bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void tma_1d(void* dst, const void* src, u32 bytes, u64* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEVI u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEVI float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
DEVI float rbf(float v) { return bf2f(f2bf(v)); }
// Stock's rounding points, so outputs follow stock bit for bit wherever the fp32 sums round alike: Marlin writes
// bf16(bf16(acc) * gs) (gs = bf16 global scale, mul.rn.bf16x2); silu_and_mul (JIT, --use_fast_math on sm90) then
// computes bf16(g / (1 + expf(-g)) * u) from those bf16 values (fast-math '/' = div.full, expf = __expf).
DEVI float marlin_out(float acc, float gs) { return rbf(rbf(acc) * gs); }
DEVI u16 silu_mul_stock(float g, float u) {
  float d;
  asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(g), "f"(1.f + __expf(-g)));
  return f2bf(d * u);
}

// One u32 of codes = one lane's A fragment (8 x E2M1) of an m16k16 tile, bit-permuted at repack time so that each
// o_k gives bf16x2 bits of e2m1 * 2^-126 (subnormal-exact) with 9 integer ops (a rotate, 3 shifts, 5 masks; the
// placement is the minimum for 4 bf16x2 outputs, found by exhaustive search); hmul2 by the bf16x2 scale pair then
// gives the exact bf16 weight e2m1 * sf * 2^-7. Scale code u: bf16(sf * 2^119) = 0x7000 + (u << 4).
DEVI void dequant(u32 q, u32 sg, u32 sh, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 o0 = q & 0x81C081C0u;
  const u32 o1 = __funnelshift_r(q, q, 4) & 0x81C081C0u;
  const u32 o2 = (q << 6) & 0x81C081C0u;
  const u32 o3 = ((q << 2) & 0x80C080C0u) | ((q >> 6) & 0x01000100u);
  a0 = hmul2(o0, sg); a1 = hmul2(o1, sh); a2 = hmul2(o2, sg); a3 = hmul2(o3, sh);
}
// Programmatic dependent launch: every kernel but the first of a chain (moe_route_gather, w4_route_count) is launched with
// programmatic stream serialization, so it can start while its predecessor finishes; griddepcontrol.wait blocks until
// the predecessor has completed and its writes are visible. Each kernel lets its dependents launch once it has passed
// its own wait (nothing is read or written in global memory before it).
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// byte k of word -> bf16x2 (0x7000 + (u << 4)) in both halves; the multiply-add runs on the FMA pipe (IMAD), which
// has slack, instead of the integer ALU pipe that the dequantization saturates. sel = 0x4040 + 0x0101 * k.
DEVI u32 scale_pair(u32 word, u32 sel) { return __byte_perm(word, 0u, 0x4440u | (sel & 0xFu)) * 0x00100010u + 0x70007000u; }

// ---------------------------------------------------------------- wgmma path (M > GV_MAX_TOKENS)
// Staged activations ("xs"): per (chunk, 128-k stage) a 32-KB block in the wgmma K-major no-swizzle canonical layout
// [ng 16][ks 8][khalf 2][row 8][8 bf16]: token = 8 ng + row, k = 128 stage + 16 ks + 8 khalf + e. One TMA copy of
// the first ceil(ntok/8) ng blocks per stage. Core matrices: LBO (K) = 128 B, SBO (N) = 2048 B.
DEVI u64 xs_offset(int j, int s, int tk, int k_in_stage) {  // element offset
  return ((((((u64)j * 32 + s) * 16 + (tk >> 3)) * 8 + (k_in_stage >> 4)) * 2 + ((k_in_stage >> 3) & 1)) * 8
          + (tk & 7)) * 8 + (k_in_stage & 7);
}
// Routing + gather (one launch, grid = #SMs, 1024 threads). meta: [0] num_chunks | chunk_expert[cmax] |
// chunk_pos[cmax] | chunk_ntok[cmax] | moe_gemm12's counters [1 + cmax]. Chunks of
// <= WG_CHUNK_TOK tokens of one expert: all full ones (expert order), then the partial ones by size, largest first;
// positions are stable (route order) within an expert. Every CTA computes these tables on its own (deterministic, so
// identical, no grid sync); CTA 0 publishes meta, pos_of_route and the zeroed counters; then all CTAs gather token rows
// into the staged layout, one 16-B piece per thread, pieces flattened over local route positions (512 per row).
// Dynamic smem: R ints (the sorted tokens). SMALL (moe_route_gather_small, caller ensures R <= 2 * grid and R <= 1024:
// T <= 33 on 132 SMs): 512 threads per route instead; each thread loads its piece of route r's token row
// before any table exists (the load latency hides under them) and r's stable position is one barrier count (earlier
// routes of r's expert), so no sort and no second pass. Same tables and staged rows as the sorted path, bitwise.
template <bool SMALL>
DEVI void route_gather(
    const int* __restrict__ ids, int R, int ls, int cmax, int* __restrict__ meta, int* __restrict__ pos_of_route,
    const u16* __restrict__ x, u16* __restrict__ xs) {
  extern __shared__ int s_sorted[];
  __shared__ int cnt[32], base[32], running[32], cfirst[32], cnfull[32], cpart[32];
  __shared__ int wc[32][32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool pub = blockIdx.x == 0;
  const int r0 = blockIdx.x * 2, fr = r0 + (tid >> 9);   // SMALL: this CTA's routes r0, r0 + 1; this thread's fr
  if (SMALL && r0 >= R && !pub) return;
  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
  if (SMALL && fr < R) xv = *(const uint4*)(x + (u64)(fr >> 3) * 4096 + (tid & 511) * 8);
  pdl_launch();
  int* chunk_expert = meta + 1;
  int* chunk_pos = chunk_expert + cmax;
  int* chunk_ntok = chunk_pos + cmax;
  int* ctrs = chunk_ntok + cmax;
  if (tid < 32) { cnt[tid] = 0; running[tid] = 0; }
  if (pub && tid < 1 + cmax) ctrs[tid] = 0;   // moe_gemm12's work counter + per-chunk GEMM1 counters
  __syncthreads();
  for (int r = tid; r < R; r += 1024) {
    const int e = ids[r] - ls;
    if (e >= 0 && e < 32) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (warp == 0) {  // chunks of WG_CHUNK_TOK: all full ones (expert order), then the partial ones by size, largest first
    const int v = cnt[lane], nfull = v / WG_CHUNK_TOK, rem = v - nfull * WG_CHUNK_TOK;
    int incl = v, fincl = nfull;
    for (int o = 1; o < 32; o <<= 1) {
      int a = __shfl_up_sync(0xffffffffu, incl, o), b = __shfl_up_sync(0xffffffffu, fincl, o);
      if (lane >= o) { incl += a; fincl += b; }
    }
    const int F = __shfl_sync(0xffffffffu, fincl, 31);
    int rank = 0, npart = 0;
    for (int o = 0; o < 32; ++o) {
      const int r2 = __shfl_sync(0xffffffffu, rem, o);
      npart += r2 > 0;
      rank += (r2 > rem) || (r2 == rem && o < lane);
    }
    base[lane] = incl - v; cfirst[lane] = fincl - nfull; cnfull[lane] = nfull; cpart[lane] = F + rank;
    if (pub) {
      for (int k = 0; k < nfull; ++k) {
        const int j = fincl - nfull + k;
        chunk_expert[j] = lane; chunk_pos[j] = incl - v + WG_CHUNK_TOK * k; chunk_ntok[j] = WG_CHUNK_TOK;
      }
      if (rem > 0) {
        const int j = F + rank;
        chunk_expert[j] = lane; chunk_pos[j] = incl - v + WG_CHUNK_TOK * nfull; chunk_ntok[j] = rem;
      }
      if (lane == 0) meta[0] = F + npart;
    }
  }
  if constexpr (SMALL) {
    auto local = [&](int r) { const int xe = r < R ? ids[r] - ls : -1; return xe >= 0 && xe < 32 ? xe : -1; };
    const int et = local(tid), e0 = local(r0), e1 = local(r0 + 1);
    // o = earlier routes of the same expert (the sorted path's stable rank); the first count also publishes the tables
    const int o0 = __syncthreads_count(e0 >= 0 && et == e0 && tid < r0);
    const int o1 = __syncthreads_count(e1 >= 0 && et == e1 && tid < r0 + 1);
    if (fr < R) {
      const int e = tid >> 9 ? e1 : e0, o = tid >> 9 ? o1 : o0, q = tid & 511;
      if (q == 0) pos_of_route[fr] = e >= 0 ? base[e] + o : -1;
      if (e >= 0) {
        const int k = o / WG_CHUNK_TOK;
        const int j = k < cnfull[e] ? cfirst[e] + k : cpart[e];
        *(uint4*)(xs + xs_offset(j, q >> 4, o % WG_CHUNK_TOK, (q & 15) * 8)) = xv;
      }
    }
    return;
  }
  for (int b0 = 0; b0 < R; b0 += 1024) {  // stable positions (route order within an expert)
    ((int*)wc)[tid] = 0;
    __syncthreads();
    const int r = b0 + tid;
    int e = -1;
    if (r < R) { const int xe = ids[r] - ls; if (xe >= 0 && xe < 32) e = xe; }
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(m & ((1u << lane) - 1u));
    if (e >= 0 && rank == 0) wc[warp][e] = __popc(m);
    __syncthreads();
    if (r < R) {
      int p = -1;
      if (e >= 0) {
        p = base[e] + running[e] + rank;
        for (int w2 = 0; w2 < warp; ++w2) p += wc[w2][e];
        s_sorted[p] = r >> 3;
      }
      if (pub) pos_of_route[r] = p;
    }
    __syncthreads();
    if (tid < 32) { int s = 0; for (int w2 = 0; w2 < 32; ++w2) s += wc[w2][tid]; running[tid] += s; }
    __syncthreads();
  }
  const int P = base[31] + cnt[31];                       // local routes
  for (int i = blockIdx.x * 1024 + tid; i < P * 512; i += gridDim.x * 1024) {
    const int p = i >> 9, q = i & 511;                    // position p, k = 8q
    int e = 0;                                            // largest e with base[e] <= p: the expert owning p
#pragma unroll
    for (int st = 16; st > 0; st >>= 1)
      if (base[e + st] <= p) e += st;
    const int o = p - base[e], k = o / WG_CHUNK_TOK;
    const int j = k < cnfull[e] ? cfirst[e] + k : cpart[e];
    const uint4 v = *(const uint4*)(x + (u64)s_sorted[p] * 4096 + q * 8);
    *(uint4*)(xs + xs_offset(j, q >> 4, o % WG_CHUNK_TOK, (q & 15) * 8)) = v;
  }
}
extern "C" __global__ void __launch_bounds__(1024) moe_route_gather(
    const int* __restrict__ ids, int R, int ls, int cmax, int* __restrict__ meta, int* __restrict__ pos_of_route,
    const u16* __restrict__ x, u16* __restrict__ xs) {
  route_gather<false>(ids, R, ls, cmax, meta, pos_of_route, x, xs);
}
extern "C" __global__ void __launch_bounds__(1024) moe_route_gather_small(
    const int* __restrict__ ids, int R, int ls, int cmax, int* __restrict__ meta, int* __restrict__ pos_of_route,
    const u16* __restrict__ x, u16* __restrict__ xs) {
  route_gather<true>(ids, R, ls, cmax, meta, pos_of_route, x, xs);
}

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
//@@WGMMA_FNS@@

// wc: [32][ROWS/128][32 stages][8 tiles][2 groups][32 lanes][4] u32; ws: [32][ROWS/128][32][8 tiles][8 g][8 k16][2]
// Unit = (chunk of <= 64 tokens, 128-row block, full K). 8 consumer warps = 2 warpgroups x 4 tiles; each k16 step:
// every warp dequantizes its tile's A fragment into registers, the warpgroup issues one async wgmma m64nNk16
// (B = staged tokens in smem). One producer warp: 3 TMA copies per 128-k stage.
#ifndef WG_ST
#define WG_ST 5
#endif
#ifndef WG_MINB
#define WG_MINB 1
#endif
#define WG_CODE 8192
#define WG_SC 1024
#define WG_X (WG_CHUNK_TOK * 256)      // staged tokens per 128-k stage
#define WG_XB 32768                     // global staged block per (chunk, stage) (layout fixed for <= 128 tokens)
#define WG_STAGE (WG_CODE + WG_SC + WG_X)
#ifndef WG_CH
#define WG_CH 2
#endif
#ifndef WG_BATCH
#define WG_BATCH 2
#endif
#ifndef WG_ACCMAX
#define WG_ACCMAX 32
#endif
// K-interleaved accumulator chains: k-step ks accumulates into chain ks % CH, so consecutive wgmmas are independent
// (a single accumulator serializes every wgmma on its predecessor's latency, ~115 cycles at N = 8).
template <int MODE, int NTL>
DEVI void wg_unit(float* d, const unsigned char* smem, uint4* pairs, u64* full, u64* empty, int q0, int nst,
                  int warp, int lane) {
  constexpr int ND = 4 * NTL;
  constexpr int CH0 = WG_CH * ND <= WG_ACCMAX ? WG_CH : (2 * ND <= WG_ACCMAX ? 2 : 1);
  constexpr int CH = CH0 < 1 ? 1 : CH0;
  constexpr int NB = 8 / WG_BATCH;
  const int g = lane >> 2;
  float acc[CH][ND];
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int k = 0; k < ND; ++k) acc[c][k] = 0.f;
  // slot = s % WG_ST is a compile-time constant inside the unrolled body (32 % WG_ST == 0), so the smem stage
  // address and every wgmma descriptor are a per-CTA base plus an immediate
  static_assert(16 % WG_ST == 0, "WG_ST must divide 16 (q0 is a multiple of 16)");
  for (int s0 = 0; s0 < nst; s0 += WG_ST)
#pragma unroll
  for (int slot = 0; slot < WG_ST; ++slot) {
    const int s = s0 + slot, q = q0 + s, rnd = q / WG_ST;
    mbar_wait(&full[slot], rnd & 1);
    const unsigned char* st = smem + slot * WG_STAGE;
    const uint4* cw = (const uint4*)(st + warp * 1024) + lane;
    const u32 xa = smem_u32(st + WG_CODE + WG_SC);
    {  // lane l: scale word l of this warp = rows (g', g'+8) x k-steps 2m, 2m+1 (g' = l / 4, m = l % 4)
      const u32 w = *((const u32*)(st + WG_CODE + warp * 128) + lane);
      uint4 pr;
      pr.x = scale_pair(w, 0x4040); pr.y = scale_pair(w, 0x4141);
      pr.z = scale_pair(w, 0x4242); pr.w = scale_pair(w, 0x4343);
      pairs[lane] = pr;                                   // [g'][m] -> 16 B: (sg, sh) of k-steps 2m, 2m+1
      __syncwarp();
    }
    const uint4 q4a = cw[0], q4b = cw[32];
    const u32 dlo0 = ((xa & 0x3FFFFu) >> 4) | (8u << 16);
    u32 A[2][WG_BATCH][4];
    auto deqb = [&](int b, u32 (&a)[WG_BATCH][4]) {
#pragma unroll
      for (int h = 0; h < WG_BATCH; h += 2) {
        const int ks0 = b * WG_BATCH + h;
        const uint4 pp = pairs[g * 4 + (ks0 >> 1)];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int ks = ks0 + e;
          const uint4& q4 = ks < 4 ? q4a : q4b;
          const int jj = ks & 3;
          const u32 qq = jj == 0 ? q4.x : jj == 1 ? q4.y : jj == 2 ? q4.z : q4.w;
          dequant(qq, e ? pp.z : pp.x, e ? pp.w : pp.y, a[h + e][0], a[h + e][1], a[h + e][2], a[h + e][3]);
        }
      }
    };
    deqb(0, A[0]);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      wg_fence();
#pragma unroll
      for (int h = 0; h < WG_BATCH; ++h) {
        const int ks = b * WG_BATCH + h;
        if constexpr (NTL == 1) {   // hi = SBO 2048 B >> 4, as wgmma_nt
          const u64 dl0 = ((u64)0x80u << 32) | dlo0;
          switch (ks) {
#define WGK(K) case K: wgmma_ntk<NTL, K>(acc[ks % CH], A[b & 1][h][0], A[b & 1][h][1], A[b & 1][h][2], A[b & 1][h][3], dl0); break;
            WGK(0) WGK(1) WGK(2) WGK(3) WGK(4) WGK(5) WGK(6) WGK(7)
#undef WGK
          }
        } else
        wgmma_nt<NTL>(acc[ks % CH], A[b & 1][h][0], A[b & 1][h][1], A[b & 1][h][2], A[b & 1][h][3],
                      dlo0 + (u32)(ks * 16));
      }
      wg_commit();
      if (b + 1 < NB) deqb(b + 1, A[(b + 1) & 1]);
      wg_wait<0>();
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
#pragma unroll
  for (int k = 0; k < ND; ++k) {
    float v = acc[0][k];
#pragma unroll
    for (int c = 1; c < CH; ++c) v += acc[c][k];
    d[k] = v;
  }
}


// ---------------------------------------------------------------- fused persistent GEMM1 + GEMM2 (M >= 33)
// One launch walks a single work list: units [0, U1) = GEMM1 (chunk j, 128-row block rb of 64), units [U1, UT) =
// GEMM2 (chunk j, rb of 32). The producer grabs units dynamically from a global counter (sched[0]) and hands them
// to the consumers through smem (uq); a GEMM2 unit's activations (GEMM1's output for chunk j) are loaded only after
// all 64 GEMM1 blocks of chunk j have signalled sched[1 + j] (its weights are prefetched before the wait). Units are
// grabbed in increasing order by resident CTAs, so every awaited GEMM1 block is already running: no deadlock.
DEVI int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
// Schedule details that keep the arithmetic (H200, measured faster at every T in 17..2559): one shared-memory arrival
// count per GEMM1 unit end, weight copies with L2 evict_first (each weight byte is read once per call), a producer that
// walks 32-stage units with pointer bumps and places the unit's info in shared memory, and a bf16 y.
DEVI int atom_add_acqrel_cta(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
  return old;
}
DEVI void tma_1dp(void* dst, u64 src, u32 bytes, u64* bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
extern "C" __global__ void __launch_bounds__(288, WG_MINB) moe_gemm12(
    const u32* __restrict__ wc1, const unsigned char* __restrict__ ws1, const float* __restrict__ gs1,
    const u32* __restrict__ wc2, const unsigned char* __restrict__ ws2, const float* __restrict__ gs2,
    const u16* __restrict__ xs1, u16* __restrict__ xs2, const int* __restrict__ meta, int cmax,
    u16* __restrict__ y, long long yhalf, int* __restrict__ sched) {
  // y: bf16 GEMM2 outputs, rows = route positions (yhalf is unused)
  extern __shared__ __align__(128) unsigned char smem[];
  u64* full = (u64*)(smem + WG_ST * WG_STAGE);
  u64* empty = full + WG_ST;
  volatile int* uq = (volatile int*)(empty + WG_ST);
  uint4* pairs_all = (uint4*)(smem + WG_ST * WG_STAGE + (16 * WG_ST + 16 + 127) / 128 * 128);  // past full, empty, uq
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  pdl_wait();      // meta, sched and xs1 (moe_route_gather)
  pdl_launch();
  const int num_chunks = meta[0];
  const int* chunk_expert = meta + 1;
  const int* chunk_pos = chunk_expert + cmax;
  const int* chunk_ntok = chunk_pos + cmax;
  const int U1 = num_chunks * 64, UT = U1 + num_chunks * 32;
  volatile int* uqx = uq + 4;   // per uq slot: ntok, pos0, gs bits (fills the 128-B barrier block exactly)
  __shared__ int s_arr;         // consumer-warp GEMM1 unit-end arrivals (mod 8)
  if (threadIdx.x == 0) s_arr = 0;
  if (threadIdx.x == 0) {
    for (int s = 0; s < WG_ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 8) {  // producer
    if (lane == 0) {   // q = 32 i + s (every unit has 32 stages), slot = s % 4, parity per 4 stages
      static_assert(WG_ST == 4, "the producer assumes 4 slots and 32-stage units");
      u64 pol;
      asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));   // non-volatile: created once
      for (int i = 0;; ++i) {
        const int u = atomicAdd(&sched[0], 1);
        if (u >= UT) {
          mbar_wait(&empty[0], 1);   // q = 32 i: slot 0; a fresh barrier passes parity 1
          uq[i & 3] = -1;
          mbar_arrive(&full[0]);
          break;
        }
        const bool g1 = u < U1;
        const int uu = g1 ? u : u - U1;
        const int j = g1 ? (uu >> 6) : (uu >> 5);
        const int e = chunk_expert[j], ntok = chunk_ntok[j];
        const u32 xb = (u32)((ntok + 7) >> 3) * 2048u;
        const u64 blk = (u64)e * (g1 ? 64 : 32) + (g1 ? (uu & 63) : (uu & 31));
        u64 wa = (u64)(g1 ? wc1 : wc2) + blk * (32 * WG_CODE), sa = (u64)(g1 ? ws1 : ws2) + blk * (32 * WG_SC);
        u64 xa = (u64)(g1 ? xs1 : (const u16*)xs2) + (u64)j * (32 * WG_XB);   // all three bumped per stage
        uqx[(i & 3) * 3] = ntok;
        uqx[(i & 3) * 3 + 1] = chunk_pos[j];
        uqx[(i & 3) * 3 + 2] = __float_as_int((g1 ? gs1 : gs2)[e]);
#pragma unroll 1
        for (int s0 = 0; s0 < 32; s0 += 8) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int slot = k & 3;
            unsigned char* st = smem + slot * WG_STAGE;
            mbar_wait(&empty[slot], ((k >> 2) & 1) ^ 1);
            if (k == 0 && s0 == 0) uq[i & 3] = u;
            mbar_expect_tx(&full[slot], WG_CODE + WG_SC + xb);
            tma_1dp(st, wa, WG_CODE, &full[slot], pol);
            tma_1dp(st + WG_CODE, sa, WG_SC, &full[slot], pol);
            if (k == 0 && s0 == 0 && !g1) {
              while (ld_acquire(&sched[1 + j]) < 64) __nanosleep(100);
              fence_proxy_async();
            }
            tma_1d(st + WG_CODE + WG_SC, (const void*)xa, xb, &full[slot]);
            wa += WG_CODE; sa += WG_SC; xa += WG_XB;
          }
        }
      }
    }
    return;
  }
  const int g = lane >> 2, c = lane & 3;
  int q0 = 0;
  for (int i = 0;; ++i) {
    const int slot0 = q0 % WG_ST, rnd0 = q0 / WG_ST;
    mbar_wait(&full[slot0], rnd0 & 1);
    const int u = uq[i & 3];
    if (u < 0) break;
    const bool g1 = u < U1;
    const int uu = g1 ? u : u - U1;
    const int j = g1 ? (uu >> 6) : (uu / 32);
    const int rb = g1 ? (uu & 63) : (uu & 31);
    const int nst = 32;
    const int ntok = uqx[(i & 3) * 3], pos0 = uqx[(i & 3) * 3 + 1];   // from the producer
    const float gs = __int_as_float(uqx[(i & 3) * 3 + 2]);
    const int ntl = (ntok + 7) >> 3;
    float d[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) d[k] = 0.f;
    switch (ntl) {
//@@WG_SWITCH12@@
    }
    q0 += nst;
    const int t = rb * 8 + warp;
    if (g1) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntl) {
          const int t0 = nt * 8 + 2 * c, t1 = t0 + 1;
          const float* dd = d + nt * 4;
          const int col = t * 8 + g;
          if (t0 < ntok) xs2[xs_offset(j, col >> 7, t0, col & 127)] = silu_mul_stock(marlin_out(dd[0], gs), marlin_out(dd[2], gs));
          if (t1 < ntok) xs2[xs_offset(j, col >> 7, t1, col & 127)] = silu_mul_stock(marlin_out(dd[1], gs), marlin_out(dd[3], gs));
        }
      }
      fence_proxy_async();
      __syncwarp();   // the unit's last-arriving warp releases (no bar.sync, one gpu-scope fence per unit)
      if (lane == 0 && (atom_add_acqrel_cta(&s_arr, 1) & 7) == 7) red_release_add(&sched[1 + j], 1);
    } else {
      u16* yk = y;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        if (nt < ntl) {
          const int t0 = nt * 8 + 2 * c, t1 = t0 + 1;
          const float* dd = d + nt * 4;
          const int n = t * 16 + g;
          if (t0 < ntok) { yk[(u64)(pos0 + t0) * 4096 + n] = f2bf(marlin_out(dd[0], gs)); yk[(u64)(pos0 + t0) * 4096 + n + 8] = f2bf(marlin_out(dd[2], gs)); }
          if (t1 < ntok) { yk[(u64)(pos0 + t1) * 4096 + n] = f2bf(marlin_out(dd[1], gs)); yk[(u64)(pos0 + t1) * 4096 + n + 8] = f2bf(marlin_out(dd[3], gs)); }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- post-expert norm + weighted sum
// y: bf16 rows from moe_gemm12.
// ONE: keep the 8 scaled rows in registers between the sum of squares and the weighted sum (one read of y; 106
// registers, so 1 CTA/SM: wins at small M, loses at large M); else re-read them (L1/L2 hits). Same arithmetic, bitwise.
template <bool ONE>
DEVI void finalize_body(
    const u16* __restrict__ y, const int* __restrict__ pos_of_route, const float* __restrict__ tw,
    const u16* __restrict__ pw, u16* __restrict__ out, long long yhalf) {
  // y rows: route positions; yhalf > 0 would add a second partial at y + yhalf (callers pass 0).
  // Two passes over each row (sum of squares, then the weighted sum; the re-read hits L1/L2) keep registers low.
  __shared__ float red[16][8];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int col = tid * 8;
  float sc[8];
  {
    const uint4 p = *(const uint4*)(pw + col);
    const u32 pv[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sc[2 * k] = bf2f((u16)(pv[k] & 0xffffu));
      sc[2 * k + 1] = bf2f((u16)(pv[k] >> 16));
    }
  }
  int pos[8];
  float ss[8];
  float keep[ONE ? 8 : 1][8];
  pdl_wait();  // y from moe_gemm12
  auto row = [&](int p, float (&v)[8]) {
    const u16* yr = y + (u64)p * 4096 + col;
    float4 a, b;
    {
      const uint4 h = *(const uint4*)yr;
      a = make_float4(bf2f(h.x & 0xffffu), bf2f(h.x >> 16), bf2f(h.y & 0xffffu), bf2f(h.y >> 16));
      b = make_float4(bf2f(h.z & 0xffffu), bf2f(h.z >> 16), bf2f(h.w & 0xffffu), bf2f(h.w >> 16));
    }
    if (yhalf > 0) {
      const float4 a2 = *(const float4*)(yr + yhalf), b2 = *(const float4*)(yr + yhalf + 4);
      a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w; b.x += b2.x; b.y += b2.y; b.z += b2.z; b.w += b2.w;
    }
    v[0] = a.x * sc[0]; v[1] = a.y * sc[1]; v[2] = a.z * sc[2]; v[3] = a.w * sc[3];
    v[4] = b.x * sc[4]; v[5] = b.y * sc[5]; v[6] = b.z * sc[6]; v[7] = b.w * sc[7];
  };
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    pos[s] = pos_of_route[t * 8 + s];
    ss[s] = 0.f;
    if (pos[s] >= 0) {
      float v[8];
      row(pos[s], v);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss[s] += v[k] * v[k];
      if constexpr (ONE) {
#pragma unroll
        for (int k = 0; k < 8; ++k) keep[s][k] = v[k];
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane < 8) {
    float mine = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) if (lane == s) mine = ss[s];
    red[warp][lane] = mine;
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (pos[s] >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < 16; ++w2) tot += red[w2][s];
      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), wt = tw[t * 8 + s];
      float v[8];
      if constexpr (ONE) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = keep[s][k];
      } else {
        row(pos[s], v);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += (v[k] * r) * wt;   // stock: ((y * w) * rsqrt) * topk_weight
    }
  }
  uint4 o;
  o.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
  o.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
  o.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
  o.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
  *(uint4*)(out + (u64)t * 4096 + col) = o;
}
extern "C" __global__ void __launch_bounds__(512) moe_finalize(
    const u16* __restrict__ y, const int* __restrict__ pos_of_route, const float* __restrict__ tw,
    const u16* __restrict__ pw, u16* __restrict__ out, long long yhalf) {
  finalize_body<false>(y, pos_of_route, tw, pw, out, yhalf);
}
extern "C" __global__ void __launch_bounds__(512) moe_finalize1(
    const u16* __restrict__ y, const int* __restrict__ pos_of_route, const float* __restrict__ tw,
    const u16* __restrict__ pw, u16* __restrict__ out, long long yhalf) {
  finalize_body<true>(y, pos_of_route, tw, pw, out, yhalf);
}
// bf16 y (W4 path), 512 / NG threads per token, NG 8-column groups per thread (more bytes in flight per thread). Thread j
// covers finalize_body's threads j + g * 512 / NG: the same per-thread, per-256-column-warp and 16-way sums in the same
// order, so the output is bitwise finalize_body<u16, false>'s. KEEP: rows stay in registers for the second pass.
template <int NG>
DEVI void finalize_bf16_body(
    const u16* __restrict__ y, const int* __restrict__ pos_of_route, const float* __restrict__ tw,
    const u16* __restrict__ pw, u16* __restrict__ out) {
  constexpr int NT = 512 / NG;
  __shared__ float red[16][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  float sc[NG][8];
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    const uint4 p = *(const uint4*)(pw + (tid + g * NT) * 8);
    const u32 pv[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) { sc[g][2 * k] = bf2f((u16)(pv[k] & 0xffffu)); sc[g][2 * k + 1] = bf2f((u16)(pv[k] >> 16)); }
  }
  pdl_wait();  // y from w4_gemm2 (pos_of_route from w4_route_scatter, earlier)
  int pos[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) pos[s] = pos_of_route[t * 8 + s];
  auto unpack = [&](const uint4& q, int g, float (&v)[8]) {
    v[0] = bf2f(q.x & 0xffffu) * sc[g][0]; v[1] = bf2f(q.x >> 16) * sc[g][1]; v[2] = bf2f(q.y & 0xffffu) * sc[g][2];
    v[3] = bf2f(q.y >> 16) * sc[g][3]; v[4] = bf2f(q.z & 0xffffu) * sc[g][4]; v[5] = bf2f(q.z >> 16) * sc[g][5];
    v[6] = bf2f(q.w & 0xffffu) * sc[g][6]; v[7] = bf2f(q.w >> 16) * sc[g][7];
  };
  auto load = [&](int s, int g) { return *(const uint4*)(y + (u64)pos[s] * 4096 + (tid + g * NT) * 8); };
  float ss[NG][8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      ss[g][s] = 0.f;
      if (pos[s] >= 0) {
        const uint4 q = load(s, g);
        float v[8];
        unpack(q, g, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss[g][s] += v[k] * v[k];
      }
    }
  }
#pragma unroll
  for (int g = 0; g < NG; ++g) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[g][s] += __shfl_xor_sync(0xffffffffu, ss[g][s], o);
    }
    if (lane < 8) {
      float mine = 0.f;
#pragma unroll
      for (int s = 0; s < 8; ++s) if (lane == s) mine = ss[g][s];
      red[(tid >> 5) + g * (NT / 32)][lane] = mine;
    }
  }
  __syncthreads();
  float acc[NG][8];
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[g][k] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (pos[s] >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < 16; ++w2) tot += red[w2][s];
      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f), wt = tw[t * 8 + s];
#pragma unroll
      for (int g = 0; g < NG; ++g) {
        float v[8];
        unpack(load(s, g), g, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[g][k] += (v[k] * r) * wt;   // stock: ((y * w) * rsqrt) * topk_weight
      }
    }
  }
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    uint4 o;
    o.x = (u32)f2bf(acc[g][0]) | ((u32)f2bf(acc[g][1]) << 16);
    o.y = (u32)f2bf(acc[g][2]) | ((u32)f2bf(acc[g][3]) << 16);
    o.z = (u32)f2bf(acc[g][4]) | ((u32)f2bf(acc[g][5]) << 16);
    o.w = (u32)f2bf(acc[g][6]) | ((u32)f2bf(acc[g][7]) << 16);
    *(uint4*)(out + (u64)t * 4096 + (tid + g * NT) * 8) = o;
  }
}
extern "C" __global__ void __launch_bounds__(512 / FIN_NG) moe_finalize_bf16(
    const u16* __restrict__ y, const int* __restrict__ pos_of_route, const float* __restrict__ tw,
    const u16* __restrict__ pw, u16* __restrict__ out) {
  finalize_bf16_body<FIN_NG>(y, pos_of_route, tw, pw, out);
}
//@@W4_PREFILL@@
"""


# ---------------------------------------------------------------- prefill W4 path (M >= W4_MIN_TOKENS)
# Grouped GEMMs (9-op decode, test_wait, largest-first snake schedule) reading the shared
# layout in place: a work item is (expert, 128-row block rb, chunk of <= 128 of the expert's tokens); the weights are the
# wgmma A operand decoded in registers (warp (g, w) of block rb = shared tile 8 rb + 4 g + w; 64-k block
# 2 G + mid = shared (G, mid)); the tokens are B, TMA-loaded (128B swizzle) from rows base[e] + chunk * 128 of a plain
# [routes, 4096] bf16 matrix in expert order. Epilogues use stock's rounding points, as moe_gemm12.
W4_SRC = r"""
#define W4_BT 128
#define W4_WST 3
#define W4_XST 4
#define W4_WSTAGE (2 * (WG_CODE + WG_SC))   // two 128-k groups: 16 KB of codes, then 2 KB of scales
#define W4_XB (W4_BT * 256)
struct __align__(64) TmaDesc { u64 v[16]; };

DEVI void w4_init(u32 bar, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n)); }
DEVI void w4_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void w4_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void w4_wait(u32 bar, u32 parity) {
  u32 done = 0, spins = 0;
  while (!done) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (!done && ++spins > (1u << 28)) asm volatile("trap;");  // a lost transaction: fail loudly, never hang
  }
}
// Non-blocking phase test, issued early so its latency hides under the decode (a blocking wait follows only on a miss).
DEVI u32 w4_test(u32 bar, u32 parity) {
  u32 done;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return done;
}
DEVI void w4_bulk(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void w4_tma2d(u32 dst, const TmaDesc* desc, u32 bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((u64)desc), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEVI uint4 w4_lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
DEVI uint2 w4_lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
DEVI u64 w4_xdesc(u32 addr) {  // K-major bf16 tile, rows of 128 B, 128B swizzle: SBO = 1024 B (8-row atoms)
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void w4_st(u16* p, u16 v) { asm volatile("st.global.b16 [%0], %1;" :: "l"(p), "h"(v) : "memory"); }
// One 64-k block of this lane's A fragments (4 k16 steps x 4 regs): code words lo = 0..3 and its row pair's scale
// bytes (step lo: byte 2 lo = row g, 2 lo + 1 = row g + 8), decoded exactly as moe_gemm12 does.
DEVI void w4_decode(const uint4& wv, const uint2& sv, u32* a) {
  const u32 qs[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int lo = 0; lo < 4; ++lo) {
    const u32 sw = lo < 2 ? sv.x : sv.y, k = (2 * lo) & 3;
    dequant(qs[lo], scale_pair(sw, k), scale_pair(sw, k + 1), a[4 * lo], a[4 * lo + 1], a[4 * lo + 2], a[4 * lo + 3]);
  }
}

template <int MODE> struct W4Cfg;
template <> struct W4Cfg<1> { static constexpr int NBLK = 64; };   // GEMM1: 64 blocks of 8 tiles (8 gate + 8 up rows)
template <> struct W4Cfg<2> { static constexpr int NBLK = 32; };   // GEMM2: 32 blocks of 128 rows
struct W4Item { int e, nb, chunk, ntok; };

// Work items, largest first: all full 128-token chunks in (expert, block, chunk) order (pref = prefix of full chunks),
// then each expert's partial last chunk, largest remainder first (pord), block fastest. WARP: the whole warp decodes
// the same item, lane j testing expert j (pref is non-decreasing: the number of passing lanes is the expert).
template <bool WARP>
DEVI W4Item w4_decode_item(int item, const int* pref, const int* cnt, const int* pord, int nblk) {
  W4Item it;
  const int nfull = pref[32] * nblk;
  if (item < nfull) {
    int e = 0;
    if (WARP) {
      const int lane = threadIdx.x & 31;
      e = __popc(__ballot_sync(0xffffffffu, lane < 31 && pref[lane + 1] * nblk <= item));
    } else {
#pragma unroll 1
      while (e < 31 && pref[e + 1] * nblk <= item) ++e;
    }
    const int nch = pref[e + 1] - pref[e];
    const int local = item - pref[e] * nblk;
    it.e = e;
    it.nb = local / nch;
    it.chunk = local - it.nb * nch;
  } else {
    const int u = item - nfull, k = u / nblk;
    it.e = pord[k];
    it.nb = u - k * nblk;
    it.chunk = cnt[it.e] / W4_BT;
  }
  it.ntok = min(W4_BT, cnt[it.e] - it.chunk * W4_BT);
  return it;
}
// Snake order over rounds of gridDim.x items, so a CTA that takes a larger item in one round takes a smaller one next.
DEVI int w4_item_of(int r) {
  return r * (int)gridDim.x + ((r & 1) ? (int)gridDim.x - 1 - (int)blockIdx.x : (int)blockIdx.x);
}
template <int N>
DEVI void w4_mma_kblock(float* d, const u32* a, u32 xb) {
#pragma unroll
  for (int s = 0; s < 4; ++s) wgmma_n<N>(d, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], w4_xdesc(xb + s * 32));
}

template <int MODE, int N>
DEVI void w4_consume(const W4Item& itm, int rbase, int& it, u32 sx, u32 sw, u32 wfull, u32 wempty, u32 xfull,
                     u32 xempty, const float* __restrict__ gs, u16* __restrict__ out, int ct, int g, int w, int l) {
  // `it` counts 128-k groups. A W stage holds 2 groups; an X stage holds one.
  float d[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) d[i] = 0.f;
  u32 a0[32], a1[32];
  const u32 woff = (ct >> 5) * 1024 + l * 16, soff = 2 * WG_CODE + ((ct >> 5) * 8 + (l >> 2)) * 16;
  u32 wr = 0;  // the next W stage was already seen full (tested right after the previous MMA issue)
#pragma unroll 1
  for (int kp = 0; kp < 32; kp += 2) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      u32* a = h == 0 ? a0 : a1;
      const int wit = it >> 1, sub = it & 1;
      const int ws = wit % W4_WST, xs = it % W4_XST;
      if (sub == 0 && !wr) w4_wait(wfull + ws * 8, (u32)((wit / W4_WST) & 1));
      const u32 xr = w4_test(xfull + xs * 8, (u32)((it / W4_XST) & 1));
      const u32 wb = sw + ws * W4_WSTAGE;
      const uint4 wv0 = w4_lds128(wb + sub * WG_CODE + woff);
      const uint4 wv1 = w4_lds128(wb + sub * WG_CODE + woff + 512);
      const uint2 sv0 = w4_lds64(wb + sub * WG_SC + soff);
      const uint2 sv1 = w4_lds64(wb + sub * WG_SC + soff + 8);
      w4_decode(wv0, sv0, a);
      w4_decode(wv1, sv1, a + 16);
      if (!xr) w4_wait(xfull + xs * 8, (u32)((it / W4_XST) & 1));
      const u32 xb = sx + xs * W4_XB;
      wg_fence();
      w4_mma_kblock<N>(d, a, xb);
      w4_mma_kblock<N>(d, a + 16, xb + W4_XB / 2);
      wg_commit();
      if (sub == 1) {
        const int nw = wit + 1;
        wr = w4_test(wfull + (nw % W4_WST) * 8, (u32)((nw / W4_WST) & 1));
      }
      wg_wait<1>();
      if (kp + h > 0 && (ct & 127) == 0) {
        const int p = it - 1;
        w4_arrive(xempty + (p % W4_XST) * 8);
        if (p & 1) w4_arrive(wempty + ((p >> 1) % W4_WST) * 8);
      }
      ++it;
    }
  }
  wg_wait<0>();
  if ((ct & 127) == 0) {
    const int p = it - 1;
    w4_arrive(xempty + (p % W4_XST) * 8);
    w4_arrive(wempty + ((p >> 1) % W4_WST) * 8);
  }
  const float gsc = gs[itm.e];
  const int tq = 2 * (l & 3);
  if (MODE == 1) {
    const int col = itm.nb * 64 + g * 32 + w * 8 + (l >> 2);
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const int t0 = 8 * j + tq;
      if (t0 < itm.ntok) {
        w4_st(out + (u64)(rbase + t0) * 4096 + col, silu_mul_stock(marlin_out(d[4 * j], gsc), marlin_out(d[4 * j + 2], gsc)));
        if (t0 + 1 < itm.ntok)
          w4_st(out + (u64)(rbase + t0 + 1) * 4096 + col, silu_mul_stock(marlin_out(d[4 * j + 1], gsc), marlin_out(d[4 * j + 3], gsc)));
      }
    }
  } else {
    const int col = itm.nb * 128 + g * 64 + w * 16 + (l >> 2);
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const int t0 = 8 * j + tq;
      if (t0 < itm.ntok) {
        w4_st(out + (u64)(rbase + t0) * 4096 + col, f2bf(marlin_out(d[4 * j], gsc)));
        w4_st(out + (u64)(rbase + t0) * 4096 + col + 8, f2bf(marlin_out(d[4 * j + 2], gsc)));
        if (t0 + 1 < itm.ntok) {
          w4_st(out + (u64)(rbase + t0 + 1) * 4096 + col, f2bf(marlin_out(d[4 * j + 1], gsc)));
          w4_st(out + (u64)(rbase + t0 + 1) * 4096 + col + 8, f2bf(marlin_out(d[4 * j + 3], gsc)));
        }
      }
    }
  }
}

// cb: counts[32] | base[32] (w4_route_scan). Warp 0 builds the schedule; one producer thread each for weights and
// tokens (setmaxnreg 24), two consumer warpgroups (setmaxnreg 240) = the 128-row block's 8 tiles.
template <int MODE>
DEVI void w4_gemm_body(const TmaDesc* tmap, const u32* __restrict__ wc, const unsigned char* __restrict__ wsc,
                       const float* __restrict__ gs, const int* __restrict__ cb, u16* __restrict__ out) {
  constexpr int NBLK = W4Cfg<MODE>::NBLK;
  extern __shared__ __align__(16) unsigned char w4_smem[];
  const u32 sx = (smem_u32(w4_smem) + 1023u) & ~1023u;   // 1024-aligned for the 128B-swizzled tiles
  const u32 sw = sx + W4_XST * W4_XB;
  const u32 wfull = sw + W4_WST * W4_WSTAGE;
  const u32 wempty = wfull + W4_WST * 8;
  const u32 xfull = wempty + W4_WST * 8;
  const u32 xempty = xfull + W4_XST * 8;
  __shared__ int s_pref[33], s_cnt[32], s_base[32], s_pord[33];
  const int tid = threadIdx.x;
  pdl_wait();      // cb and the token rows from w4_route_scatter (w4_gemm1) / act from w4_gemm1 (w4_gemm2)
  pdl_launch();    // the next kernel cannot be co-resident (registers); it takes each SM as this one leaves it
  if (tid < 32) {
    const int c = cb[tid];
    s_cnt[tid] = c;
    s_base[tid] = cb[32 + tid];
    const int nf = c / W4_BT;
    int inc = nf;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, o);
      if (tid >= o) inc += v;
    }
    s_pref[tid] = inc - nf;
    if (tid == 31) s_pref[32] = inc;
    const int rem = c % W4_BT;
    int rank = 0;
#pragma unroll 1
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(0xffffffffu, rem, j);
      rank += (rj > rem) || (rj == rem && j < tid);
    }
    if (rem > 0) s_pord[rank] = tid;
    const int np = __popc(__ballot_sync(0xffffffffu, rem > 0));
    if (tid == 0) s_pord[32] = np;
  }
  if (tid == 0) {
    for (int s = 0; s < W4_WST; ++s) { w4_init(wfull + s * 8, 1); w4_init(wempty + s * 8, 2); }
    for (int s = 0; s < W4_XST; ++s) { w4_init(xfull + s * 8, 1); w4_init(xempty + s * 8, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = (s_pref[32] + s_pord[32]) * NBLK;
  if (tid < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
    if (tid == 0) {            // weights + scales: two 128-k groups per stage, one bulk copy each for codes and scales
      int it = 0;
#pragma unroll 1
      for (int r = 0; r * (int)gridDim.x < total; ++r) {
        const int item = w4_item_of(r);
        if (item >= total) break;
        const W4Item itm = w4_decode_item<false>(item, s_pref, s_cnt, s_pord, NBLK);
        const u64 blk = ((u64)itm.e * NBLK + itm.nb) * 32;
#pragma unroll 1
        for (int G = 0; G < 32; G += 2, ++it) {
          const int st = it % W4_WST;
          w4_wait(wempty + st * 8, (u32)(((it / W4_WST) & 1) ^ 1));
          w4_expect(wfull + st * 8, W4_WSTAGE);
          w4_bulk(sw + st * W4_WSTAGE, (const unsigned char*)wc + (blk + G) * WG_CODE, 2 * WG_CODE, wfull + st * 8);
          w4_bulk(sw + st * W4_WSTAGE + 2 * WG_CODE, wsc + (blk + G) * WG_SC, 2 * WG_SC, wfull + st * 8);
        }
      }
    } else if (tid == 32) {    // token tiles: 32-row TMA boxes, only the item's rows
      int it = 0;
#pragma unroll 1
      for (int r = 0; r * (int)gridDim.x < total; ++r) {
        const int item = w4_item_of(r);
        if (item >= total) break;
        const W4Item itm = w4_decode_item<false>(item, s_pref, s_cnt, s_pord, NBLK);
        const int row0 = s_base[itm.e] + itm.chunk * W4_BT;
        const int nbox = (itm.ntok + 31) / 32;
#pragma unroll 1
        for (int kp = 0; kp < 32; ++kp, ++it) {
          const int st = it % W4_XST;
          w4_wait(xempty + st * 8, (u32)(((it / W4_XST) & 1) ^ 1));
          w4_expect(xfull + st * 8, nbox * 8192);
          for (int b = 0; b < nbox; ++b) {
            w4_tma2d(sx + st * W4_XB + b * 4096, tmap, xfull + st * 8, kp * 128, row0 + b * 32);
            w4_tma2d(sx + st * W4_XB + W4_XB / 2 + b * 4096, tmap, xfull + st * 8, kp * 128 + 64, row0 + b * 32);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
  const int ct = tid - 128;
  const int g = ct >> 7, w = (ct >> 5) & 3, l = ct & 31;
  int it = 0;
#pragma unroll 1
  for (int r = 0; r * (int)gridDim.x < total; ++r) {
    const int item = w4_item_of(r);
    if (item >= total) break;
    const W4Item itm = w4_decode_item<true>(item, s_pref, s_cnt, s_pord, NBLK);
    const int rbase = s_base[itm.e] + itm.chunk * W4_BT;
    if (itm.ntok <= 32) w4_consume<MODE, 32>(itm, rbase, it, sx, sw, wfull, wempty, xfull, xempty, gs, out, ct, g, w, l);
    else if (itm.ntok <= 64) w4_consume<MODE, 64>(itm, rbase, it, sx, sw, wfull, wempty, xfull, xempty, gs, out, ct, g, w, l);
    else w4_consume<MODE, 128>(itm, rbase, it, sx, sw, wfull, wempty, xfull, xempty, gs, out, ct, g, w, l);
  }
}

extern "C" __global__ void __launch_bounds__(384, 1)
w4_gemm1(const __grid_constant__ TmaDesc tmap, const u32* __restrict__ wc, const unsigned char* __restrict__ wsc,
         const float* __restrict__ gs, const int* __restrict__ cb, u16* __restrict__ out) {
  w4_gemm_body<1>(&tmap, wc, wsc, gs, cb, out);
}
extern "C" __global__ void __launch_bounds__(384, 1)
w4_gemm2(const __grid_constant__ TmaDesc tmap, const u32* __restrict__ wc, const unsigned char* __restrict__ wsc,
         const float* __restrict__ gs, const int* __restrict__ cb, u16* __restrict__ out) {
  w4_gemm_body<2>(&tmap, wc, wsc, gs, cb, out);
}

// Routing for the W4 path in blocks of 256 routes (no size limit): per-block expert counts; exclusive block offsets
// and cb = counts | base; then stable positions (route order within an expert) and the token rows gathered to them.
extern "C" __global__ void __launch_bounds__(256) w4_route_count(const int* __restrict__ ids, int R, int ls,
                                                                 int* __restrict__ hist) {
  __shared__ int c[32];
  const int tid = threadIdx.x, r = blockIdx.x * 256 + tid;
  pdl_launch();   // launched without PDL (first of the chain): w4_route_scan may start, it waits for hist
  if (tid < 32) c[tid] = 0;
  __syncthreads();
  if (r < R) {
    const int e = ids[r] - ls;
    if (e >= 0 && e < 32) atomicAdd(&c[e], 1);
  }
  __syncthreads();
  if (tid < 32) hist[blockIdx.x * 32 + tid] = c[tid];
}
// hist [nb][32] -> per-block exclusive offsets within each expert, in place; cb = counts | exclusive base. Warp w scans
// blocks [w S, w S + S) with lane = expert (coalesced rows of hist), then adds the sum of the earlier warps' segments.
extern "C" __global__ void __launch_bounds__(1024) w4_route_scan(int* __restrict__ hist, int nb, int* __restrict__ cb) {
  __shared__ int seg[32][32];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int S = (nb + 31) / 32, b0 = w * S, b1 = min(b0 + S, nb);
  pdl_wait();      // hist from w4_route_count
  pdl_launch();
  int run = 0;
#pragma unroll 4
  for (int b = b0; b < b1; ++b) run += hist[b * 32 + lane];
  seg[w][lane] = run;
  __syncthreads();
  int off = 0, tot = 0;
#pragma unroll
  for (int w2 = 0; w2 < 32; ++w2) {
    const int v = seg[w2][lane];
    off += w2 < w ? v : 0;
    tot += v;
  }
#pragma unroll 4
  for (int b = b0; b < b1; ++b) {
    const int v = hist[b * 32 + lane];
    hist[b * 32 + lane] = off;
    off += v;
  }
  if (w == 0) {
    int inc = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += t;
    }
    cb[lane] = tot;
    cb[32 + lane] = inc - tot;
  }
}
extern "C" __global__ void __launch_bounds__(256) w4_route_scatter(
    const int* __restrict__ ids, int R, int ls, const int* __restrict__ hist, const int* __restrict__ cb,
    int* __restrict__ pos_of_route, const u16* __restrict__ x, u16* __restrict__ xm) {
  __shared__ int wc[8][32], s_r[256], s_p[256], n_loc;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = blockIdx.x * 256 + tid;
  int e = -1;
  pdl_wait();      // hist and cb from w4_route_scan
  pdl_launch();
  if (r < R) { const int xe = ids[r] - ls; if (xe >= 0 && xe < 32) e = xe; }
  const unsigned m = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  ((int*)wc)[tid] = 0;
  if (tid == 0) n_loc = 0;
  __syncthreads();
  if (e >= 0 && rank == 0) wc[warp][e] = __popc(m);
  __syncthreads();
  if (r < R) {
    int p = -1;
    if (e >= 0) {
      p = cb[32 + e] + hist[blockIdx.x * 32 + e] + rank;
      for (int w2 = 0; w2 < warp; ++w2) p += wc[w2][e];
      const int k = atomicAdd(&n_loc, 1);
      s_r[k] = r;
      s_p[k] = p;
    }
    pos_of_route[r] = p;
  }
  __syncthreads();
  // 8 independent 16-B loads in flight per thread before their stores (one at a time left HBM idle at ~3 TB/s)
  const int n = n_loc * 512;
#pragma unroll 1
  for (int i0 = tid; i0 < n; i0 += 8 * 256) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * 256, k = i >> 9, q = i & 511;
      if (i < n) v[u] = *(const uint4*)(x + (u64)(s_r[k] >> 3) * 4096 + q * 8);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int i = i0 + u * 256, k = i >> 9, q = i & 511;
      if (i < n) *(uint4*)(xm + (u64)s_p[k] * 4096 + q * 8) = v[u];
    }
  }
}
"""
W4_SMEM = 1024 + 4 * 128 * 256 + 3 * 2 * (8192 + 1024) + 16 * (3 + 4)   # W4_XST, W4_BT, W4_WST of W4_SRC

def _cuda_source():
    # B descriptor = {lo, hi}: lo = smem address >> 4 | LBO (128 B) << 16, hi = SBO (2048 B) >> 4, no swizzle.
    fns = ["template <int NTL> DEVI void wgmma_nt(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 dlo);"]
    for ntl in range(1, WG_MAX_NTL + 1):
        n, nd = 8 * ntl, 4 * ntl
        outs = ",".join(f"%{i}" for i in range(nd))
        regs = ",".join(f"%{nd + i}" for i in range(4))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        fns.append(
            f"template <> DEVI void wgmma_nt<{ntl}>(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 dlo) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %{nd + 6}, 0;\\n"\n'
            f'               "mov.b64 dd, {{%{nd + 4}, %{nd + 5}}};\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{regs}}}, dd,'
            f' p, 1, 1, 0;\\n}}\\n"\n'
            f"               : {cons}\n"
            f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(dlo), "r"(0x80u), "r"(1) : "memory");\n}}')
    # wgmma_ntk (NTL 1 only): the same descriptor as a 64-bit stage base + per-k-step immediate, which ptxas keeps in
    # one 64-bit uniform add; same descriptor value, bitwise
    fns.append("template <int NTL, int KS> DEVI void wgmma_ntk(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 dl);")
    for ntl in (1,):
        n, nd = 8 * ntl, 4 * ntl
        outs = ",".join(f"%{i}" for i in range(nd))
        regs = ",".join(f"%{nd + i}" for i in range(4))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        for ks in range(8):
            fns.append(
                f"template <> DEVI void wgmma_ntk<{ntl}, {ks}>(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 dl) {{\n"
                f'  asm volatile("{{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
                f'               "add.s64 dd, %{nd + 4}, {16 * ks};\\n"\n'
                f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{regs}}}, dd,'
                f' p, 1, 1, 0;\\n}}\\n"\n'
                f"               : {cons}\n"
                f'               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(dl), "r"(1) : "memory");\n}}')
    switch12 = "\n".join(f"      case {k}: wg_unit<1, {k}>(d, smem, pairs_all + warp * 32, full, empty, q0, nst, warp, lane); break;"
                         for k in range(1, WG_MAX_NTL + 1))
    # wgmma_n<N> (W4 path): m64nNk16, B K-major with 128B swizzle from one 64-bit descriptor
    fns.append("template <int N> DEVI void wgmma_n(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc);")
    for n in (32, 64, 128):
        nd = n // 2
        regs = ", ".join(f"%{i}" for i in range(nd))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        fns.append(
            f"template <> DEVI void wgmma_n<{n}>(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nd}, %{nd + 1}, %{nd + 2},'
            f' %{nd + 3}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {cons}\n"
            f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n}}')
    return (CUDA_TEMPLATE.replace("//@@WGMMA_FNS@@", "\n".join(fns)).replace("//@@WG_SWITCH12@@", switch12)
            .replace("//@@W4_PREFILL@@", W4_SRC))


_K = {}


def _check(res, what):
    if int(res[0]) != 0:
        raise RuntimeError(f"{what} failed: {res[0]}")
    return res[1] if len(res) == 2 else None


def _kernels():
    """Compile once with NVRTC in-process and load the module (no files, no subprocess)."""
    if _K:
        return _K
    cfg = WG_CFG
    major, minor = torch.cuda.get_device_capability()
    prog = _check(nvrtc.nvrtcCreateProgram(_cuda_source().encode(), b"moe_w4a16.cu", 0, [], []), "nvrtcCreateProgram")
    opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++17", f"-DWG_CHUNK_TOK={WG_CHUNK}".encode()]
    opts += [f"-D{k}={v}".encode() for k, v in cfg.items()] + [f"-DFIN_NG={FIN_NG}".encode()]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "get cubin")
    mod = _check(driver.cuModuleLoadData(cubin), "cuModuleLoadData")
    ks = {"mod": mod, "wg_smem": _wg_smem(cfg), "wg_minb": cfg["WG_MINB"]}
    for name in ("moe_route_gather", "moe_route_gather_small", "moe_gemm12", "moe_finalize", "moe_finalize1", "moe_finalize_bf16", "w4_gemm1", "w4_gemm2",
                 "w4_route_count", "w4_route_scan", "w4_route_scatter"):
        ks[name] = _check(driver.cuModuleGetFunction(mod, name.encode()), f"get {name}")
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    _check(driver.cuFuncSetAttribute(ks["moe_gemm12"], attr, ks["wg_smem"]), "set smem")
    for name in ("w4_gemm1", "w4_gemm2"):
        _check(driver.cuFuncSetAttribute(ks[name], attr, W4_SMEM), "set w4 smem")
    # moe_route_gather's dynamic smem is 4 * R bytes (the sorted tokens): allow R up to RG_MAX_R, asserted in _wg_forward
    _check(driver.cuFuncSetAttribute(ks["moe_route_gather"], attr, 4 * RG_MAX_R), "set route_gather smem")
    _K.update(ks)
    return _K


P = ctypes.c_void_p
INT = ctypes.c_int
LL = ctypes.c_longlong


def _launch(name, grid, block, smem, args, ks=None, pdl=True):
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    # args: [(value, ctypes type)], or the address of a void* array (by-value TMA descriptors)
    params = args if isinstance(args, int) else (tuple(a for a, _ in args), tuple(t for _, t in args))
    if not pdl:
        err = driver.cuLaunchKernel((ks or _kernels())[name], *grid, block, 1, 1, smem, stream, params, 0)[0]
    else:  # programmatic stream serialization (the kernel waits on griddepcontrol.wait)
        attr = driver.CUlaunchAttribute()
        attr.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg = driver.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = stream
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        err = driver.cuLaunchKernelEx(cfg, (ks or _kernels())[name], params, 0)[0]
    if int(err) != 0:
        raise RuntimeError(f"launch {name} failed: {err}")


# ---------------------------------------------------------------- lossless repack
def _place(code, pos):
    """code: int64 nibble (bit0 m, bit1 e0, bit2 e1, bit3 s) -> its 4 bits at positions pos (m, e0, e1, s)."""
    out = torch.zeros_like(code)
    for b, p in enumerate(pos):
        out |= ((code >> b) & 1) << p
    return out


def _scale_codes(sf):
    """E4M3 scale -> u8 with bf16(sf * 2^119) == 0x7000 + (u << 4) (exact for every E4M3 >= 0); 0 -> 0."""
    v = (sf.float() * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32)
    zero = sf.float() == 0
    assert bool(((sf.float() >= 0) | zero).all()), "negative block scales are not supported"
    u = (v - 0x7000) >> 4
    ok = zero | ((v >= 0x7000) & ((v & 0xF) == 0) & (u < 256))
    assert bool(ok.all()), "block scale outside the encodable range"
    return torch.where(zero, torch.zeros_like(u), u).to(torch.uint8), zero


def _repack(w, sf, gemm1):
    """w uint8 [E, N, 2048], sf e4m3 [E, N, 256] -> wgmma layout (codes, scales) of the lossless re-encoding.
    16-row tile t: GEMM1 rows 0-7 = gate rows 8t.., rows 8-15 = the matching up rows (SwiGLU pairs in one
    thread); GEMM2 rows 16t... Lane (g, c) of k16 step ks holds rows g, g+8 x k = 16ks + {2c, 2c+1, 2c+8, 2c+9}."""
    E, N, _ = w.shape
    T, RB = N // 16, N // 128
    dev = w.device
    t = torch.arange(T, device=dev).view(T, 1)
    r = torch.arange(16, device=dev).view(1, 16)
    rows = (torch.where(r < 8, 8 * t + r, N // 2 + 8 * t + (r - 8)) if gemm1 else 16 * t + r).flatten()
    wg_c = torch.empty((E, RB, 32, 8, 2, 32, 4), dtype=torch.int32, device=dev)
    wg_s = torch.empty((E, RB, 32, 8, 8, 8, 2), dtype=torch.uint8, device=dev)
    for e in range(E):  # per expert keeps the int64 temporaries small
        u, zero = _scale_codes(sf[e][rows])                                     # [N, 256]
        b = w[e][rows]
        b = torch.where(zero.repeat_interleave(8, dim=1), torch.zeros_like(b), b)
        b = b.view(T, 2, 8, 256, 2, 4).long()                                   # [T, half, g, ks, k8, c]
        A, B = b[:, 0, :, :, 0], b[:, 0, :, :, 1]                               # row g:   k 2c,2c+1 | 2c+8,2c+9
        C, D = b[:, 1, :, :, 0], b[:, 1, :, :, 1]                               # row g+8
        q = (_place(A & 15, (6, 7, 8, 15)) | _place(A >> 4, (22, 23, 24, 31))      # a0 = q & M
             | _place(C & 15, (10, 11, 12, 19)) | _place(C >> 4, (26, 27, 28, 3))   # a1 = rotr(q, 4) & M
             | _place(B & 15, (0, 1, 2, 9)) | _place(B >> 4, (16, 17, 18, 25))      # a2 = (q << 6) & M
             | _place(D & 15, (4, 5, 14, 13)) | _place(D >> 4, (20, 21, 30, 29)))   # a3 = 2 pieces; [T, g, ks, c]
        q = (q - ((q >> 31) << 32)).to(torch.int32)
        wg_c[e] = q.view(RB, 8, 8, 32, 2, 4, 4).permute(0, 3, 1, 4, 2, 6, 5).reshape(RB, 32, 8, 2, 32, 4)
        uv = u.view(T, 2, 8, 256)                                               # [T, half, g, ks]
        wg_s[e] = uv.view(RB, 8, 2, 8, 32, 8).permute(0, 4, 1, 3, 5, 2)
    return wg_c, wg_s


# ---------------------------------------------------------------- small-M path (M <= GV_MAX_TOKENS): one fused kernel
#
# gv_fused: one persistent kernel, grid = #SMs (1 CTA of 16 warps per SM, all co-resident), no prep kernel:
#   1. warp 0 computes the routing from topk_ids (32 ballots + scans); all threads build this CTA's unit tables.
#      Unit = (subchunk of <= 8 tokens of one local expert, 16-row weight tile, full K); a CTA owns a contiguous
#      range of units (ordered expert, subchunk, tile).
#   2. GEMM1 (W13 -> SwiGLU -> inter bf16). Warp w always does the K slice [256w, 256w+256) of every unit: each lane
#      streams its share of the unit's codes/scales with cp.async into a 2-unit smem ring (codes: its own bytes;
#      scale words: shared through smem as bf16x2 pairs); the subchunk's B fragments stay in registers until the
#      subchunk changes. Split-K partials
#      go to a 4-slot smem ring; unit v is reduced (fixed order: deterministic) by warp v%16 two units later.
#   3. grid arrive (fence first, before any new copy is in flight) -> first W2 units issued -> grid wait.
#   4. GEMM2 (W2 -> y fp32, global scale applied), same scheme.
#   5. finalize inputs loaded, grid barrier, CTA t < M: y * w, fp32 RMS norm, routing-weighted sum -> out.
# Weights: the shared layout (module docstring), read directly: no second copy of the experts.

GV_NW = 16      # warps per CTA = K slices per unit
GV_NS = 4       # split-K partial slots
GV_NST = 2      # cp.async ring depth (units)
GV_SMEM = GV_NS * GV_NW * 32 * 16 + GV_NW * GV_NST * 2304 + 2 * GV_NS * 8 + 2048 + 4 * 512 + GV_NW * 1024

GV_SRC = r"""typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define GV_NW 16
#define GV_NS 4
#define GV_DR 2                                           // reduction delay (units); GV_NS >= GV_DR + 2
#define GV_NST 2
#define GV_SUB 8                                          // tokens per subchunk (one n8 MMA tile)
#define GV_MAXCH 64                                       // >= 32 + 8*32/GV_SUB subchunks (M <= 32)
#define GV_MAXU 256                                       // >= units per CTA (<= 60 * 512 / 132)
#define GV_STAGE 2304                                     // per warp-stage: 2 KB codes + 256 B scales (2 x 128-k)

DEVI u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEVI void mbar_init(u64* bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
// The expert stream is read once per subchunk pass: L2 evict_first (+0.5-3% at T 8-32). Same bytes, same order.
DEVI u64 gv_pol() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(gv_pol()) : "memory");
}
DEVI void cp_async8(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;" :: "r"(dst), "l"(src), "l"(gv_pol()) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEVI void prefetch_l2(const void* p, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DEVI u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEVI float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
DEVI float rbf(float v) { return bf2f(f2bf(v)); }
// Stock's rounding points, so outputs follow stock bit for bit wherever the fp32 sums round alike: Marlin writes
// bf16(bf16(acc) * gs) (gs = bf16 global scale, mul.rn.bf16x2); silu_and_mul (JIT, --use_fast_math on sm90) then
// computes bf16(g / (1 + expf(-g)) * u) from those bf16 values (fast-math '/' = div.full, expf = __expf).
DEVI float marlin_out(float acc, float gs) { return rbf(rbf(acc) * gs); }
DEVI u16 silu_mul_stock(float g, float u) {
  float d;
  asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(g), "f"(1.f + __expf(-g)));
  return f2bf(d * u);
}

// The shared layout's decode (same as moe_gemm12): one u32 = lane (g, c)'s A fragment of one k16 step, rows g, g+8 x
// k = 16 ks + {2c, 2c+1, 2c+8, 2c+9}; 9 integer ops give bf16x2 bits of e2m1 * 2^-126, hmul2 by the scale pairs
// (row g: sg, row g+8: sh) gives the exact bf16 e2m1 * sf * 2^-7.
DEVI void dequant(u32 q, u32 sg, u32 sh, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 o0 = q & 0x81C081C0u;
  const u32 o1 = __funnelshift_r(q, q, 4) & 0x81C081C0u;
  const u32 o2 = (q << 6) & 0x81C081C0u;
  const u32 o3 = ((q << 2) & 0x80C080C0u) | ((q >> 6) & 0x01000100u);
  a0 = hmul2(o0, sg); a1 = hmul2(o1, sh); a2 = hmul2(o2, sg); a3 = hmul2(o3, sh);
}
// byte k of word -> bf16x2 (0x7000 + (u << 4)) in both halves. sel = 0x4040 + 0x0101 * k.
DEVI u32 scale_pair(u32 word, u32 sel) { return __byte_perm(word, 0u, 0x4440u | (sel & 0xFu)) * 0x00100010u + 0x70007000u; }

struct GvRoute {
  int ch_pos0[GV_MAXCH], ch_ntok[GV_MAXCH];
  unsigned char ch_tok[GV_MAXCH][GV_SUB];
  u32 tm[32];                                             // per local expert: token mask
  int pb[32];                                             // per local expert: first route position
  int cb[32];                                             // per local expert: first subchunk
  int total;                                              // subchunks
};

// Warp 0, M <= 32. Routes are numbered by (expert, token); expert e's tokens split into subchunks of <= 8.
DEVI void gv_route(const int* __restrict__ ids, int M, int ls, GvRoute* rt, int lane) {
  u32 mask = 0;                                           // lane = token: its local experts
  if (lane < M) {
    const int4 a = *(const int4*)(ids + lane * 8), b = *(const int4*)(ids + lane * 8 + 4);
    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = v[j] - ls;
      if ((unsigned)e < 32u) mask |= 1u << e;
    }
  }
  u32 tm = 0;                                             // lane = expert: its tokens
#pragma unroll
  for (int e = 0; e < 32; ++e) {
    const u32 b = __ballot_sync(0xffffffffu, (mask >> e) & 1u);
    if (lane == e) tm = b;
  }
  const int cnt = __popc(tm), nsub = (cnt + GV_SUB - 1) / GV_SUB;
  int ic = cnt, is = nsub;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, ic, o), b = __shfl_up_sync(0xffffffffu, is, o);
    if (lane >= o) { ic += a; is += b; }
  }
  const int pb = ic - cnt, cb = is - nsub;
  rt->tm[lane] = tm;
  rt->pb[lane] = pb;
  rt->cb[lane] = cb;
  if (lane == 31) rt->total = is;
  for (int j = 0; j < nsub; ++j) {                        // expert lanes: subchunk headers
    const int ci = cb + j;
    rt->ch_pos0[ci] = pb + GV_SUB * j;
    rt->ch_ntok[ci] = min(GV_SUB, cnt - GV_SUB * j);
  }
  __syncwarp();
  const u32 below = (1u << lane) - 1u;                    // token lanes: token t is the r-th token of expert e
  u32 mm = mask;
  while (mm) {
    const int e = __ffs(mm) - 1;
    mm &= mm - 1;
    const int r = __popc(rt->tm[e] & below);
    rt->ch_tok[rt->cb[e] + r / GV_SUB][r % GV_SUB] = (unsigned char)lane;
  }
}

// All threads: this CTA's unit table, units of expert e = [RT*cb_e, RT*(cb_e+nsub_e)) in (subchunk, tile) order;
// utab[i] = subchunk << 16 | (expert * RT + tile): the global tile, so gv_issue / reduce need no expert lookup.
// Returns the unit count.
template <int RT>
DEVI int gv_utab(const GvRoute* rt, int* utab, int tid, int nthr) {
  const unsigned U = (unsigned)rt->total * RT;           // <= 64 * 512, so blockIdx * U fits 32 bits
  const int u0 = (int)((blockIdx.x * U) / gridDim.x);
  const int n = (int)(((blockIdx.x + 1) * U) / gridDim.x) - u0;
  for (int i = tid; i < n; i += nthr) {
    const int u = u0 + i;
    int e = 0;                                            // largest e with RT*cb_e <= u: the expert owning unit u
#pragma unroll
    for (int st = 16; st > 0; st >>= 1)
      if (rt->cb[e + st] * RT <= u) e += st;
    const int v = u - rt->cb[e] * RT;
    utab[i] = ((rt->cb[e] + v / RT) << 16) | (e * RT + v % RT);   // e * RT + tile < 32 * 512
  }
  return n;
}

struct GvSmem {
  float4* red; u64* full; u64* empty; GvRoute* rt; int* utab; uint4* pairs; unsigned char* myring; u32 myring_s;
};
// Per-lane loop invariants, computed once; opq() hides them from the compiler so the unit loop does not rebuild them
// from %tid every unit. All but coff / soff are shared-window addresses.
DEVI u32 opq(u32 v) { asm volatile("" : "+r"(v)); return v; }
struct GvLane { u32 ring, sring, coff, soff, srd, red, pst, pld; };
template <int OFF> DEVI uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a), "n"(OFF));
  return v;
}
template <int OFF> DEVI u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(v) : "r"(a), "n"(OFF));
  return v;
}
template <int OFF> DEVI void sts128(u32 a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0+%1], {%2,%3,%4,%5};" :: "r"(a), "n"(OFF), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEVI GvSmem gv_smem(unsigned char* smem, int w) {
  GvSmem s;
  s.red = (float4*)smem;                                                 // [NS][NW][32] float4
  unsigned char* ring = smem + GV_NS * GV_NW * 32 * 16;                  // [NW][NST][GV_STAGE]
  s.full = (u64*)(ring + GV_NW * GV_NST * GV_STAGE);
  s.empty = s.full + GV_NS;
  s.rt = (GvRoute*)(s.empty + GV_NS);
  s.utab = (int*)((unsigned char*)s.rt + 2048);                          // [2][GV_MAXU]
  s.pairs = (uint4*)(s.utab + 2 * GV_MAXU) + w * 64;                     // this warp's scale pairs [2 G][32 lanes]
  s.myring = ring + w * (GV_NST * GV_STAGE);
  s.myring_s = smem_u32(s.myring);
  return s;
}
DEVI GvLane gv_lane(const GvSmem& S, int w, int lane) {
  const u32 g = (u32)lane >> 2, cc = (u32)lane & 3u;
  GvLane L;
  L.ring = opq(S.myring_s + (u32)lane * 16u);                     // this lane's 16 B of codes in stage 0
  L.sring = opq(S.myring_s + 2048u + (u32)lane * 8u);            // this lane's 8 B of scales in stage 0
  L.coff = opq((u32)(w * 16384 + lane * 16));                     // code bytes of (warp, lane) at a tile's G = 0
  L.soff = opq((u32)(w * 2048 + (lane >> 4) * 1024 + 8 * (lane & 15)));   // scale bytes of (warp, lane) likewise
  L.srd = opq(S.myring_s + 2048u + 16u * g + 4u * cc);   // scale word of (g, k-steps 2cc, +1)
  L.red = opq(smem_u32(S.red) + (u32)((w * 32 + lane) * 16));     // this lane's float4 of split-K slot 0
  L.pst = opq(smem_u32(S.pairs) + (u32)lane * 16u);               // this lane's scale pairs, G = 2w (G = 2w+1: + 512)
  L.pld = opq(smem_u32(S.pairs) + g * 64u);                       // row group g's scale pairs
  return L;
}

// unit i's codes + scales of warp w's K slice -> ring stage (dst, sdst) (one cp.async group per call, empty
// if i >= n). Shared layout: per (16-row tile tl, 128-k group G) 1 KB of codes [k-step quad 2][lane 32][4 u32] and
// 128 B of scales [g 8][k-step 8][row half 2]; the 8 tiles of a 128-row block are interleaved per G. Warp w's K slice
// is G = 2w, 2w+1: 4 x 16 B of codes per lane (stage bytes q * 512 + 16 lane) and 2 x 128 B of scales, 8 B per lane
// at sdst = 2048 + 8 lane (a 16 B stride measured no faster and grows smem past 132 KB).
template <int RT>
DEVI void gv_issue(const uint4* __restrict__ wc, const unsigned char* __restrict__ wsc, const int* utab,
                   int i, int n, u32 dst, u32 sdst, const GvLane& L) {
  if (i < n) {
    const u32 tl = ((const u16*)utab)[2 * i];                     // low half = global tile
    const u32 cb = (tl >> 3) * 262144u + (tl & 7u) * 1024u;       // tile's code bytes at G = 0, < 2^29; scales: cb / 8
    const char* src = (const char*)wc + (cb + L.coff);
    cp_async16(dst, src);                                         // q = 0..3: G = 2w + (q >> 1), k-step quad q & 1
    cp_async16(dst + 512, src + 512);
    cp_async16(dst + 1024, src + 8192);
    cp_async16(dst + 1536, src + 8704);
    cp_async8(sdst, wsc + ((cb >> 3) + L.soff));
  }
  cp_async_commit();
}

// One GEMM over this CTA's n units (units 0..NST-1 already issued). seq = running split-K slot index.
// MODE 1: W13, x = hidden_states, out = inter (bf16, SwiGLU applied). MODE 2: W2, x = inter, out = y (fp32).
template <int MODE>
DEVI void gv_phase(const uint4* __restrict__ wc, const unsigned char* __restrict__ wsc, const float* __restrict__ gsf,
                   const u16* __restrict__ xsrc, void* __restrict__ out, const GvSmem& S, const GvLane& L,
                   const int* utab, int n, int w, int lane, int& seq) {
  constexpr int RT = MODE == 1 ? 512 : 256;
  const u32 lane0 = opq(lane == 0 ? 1u : 0u);
  const uint4* wcp = wc;
  const unsigned char* wscp = wsc;
  asm volatile("" : "+l"(wcp), "+l"(wscp));
  const GvRoute* rt = S.rt;
  const int g = lane >> 2, cc = lane & 3;
  int cur_c = -1;
  u32 xr[16][2];                                      // B fragments of this warp's 16 k16 steps
  // standard m16n8k16 B fragment of step s: lane (g, cc) holds x[token g][k + 2cc, +1] and [k + 2cc + 8, +9], k = 256w + 16s
  auto load_x = [&](int c) {
    const int ntok = rt->ch_ntok[c];
    const int row = g < ntok ? ((MODE == 1) ? (int)rt->ch_tok[c][g] : rt->ch_pos0[c] + g) : -1;
    const u32* xrow = (const u32*)(xsrc + (long long)(row < 0 ? 0 : row) * 4096 + 256 * w) + cc;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      xr[s][0] = row < 0 ? 0u : (MODE == 1) ? xrow[8 * s] : __ldcg(xrow + 8 * s);          // inter: other CTAs'
      xr[s][1] = row < 0 ? 0u : (MODE == 1) ? xrow[8 * s + 4] : __ldcg(xrow + 8 * s + 4);
    }
  };
  auto reduce = [&](int v) {
    const u32 q = (u32)(seq + v), slot = q % GV_NS;   // unsigned: shifts / masks only
    mbar_wait(&S.full[slot], (q / GV_NS) & 1);
    float4 t = S.red[(slot * GV_NW) * 32 + lane];
#pragma unroll
    for (int w2 = 1; w2 < GV_NW; ++w2) {
      const float4 p = S.red[(slot * GV_NW + w2) * 32 + lane];
      t.x += p.x; t.y += p.y; t.z += p.z; t.w += p.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.empty[slot]);
    const int ent = utab[v], c = ent >> 16;
    const u32 tl = (u32)ent & 0xFFFFu;
    const int r = (int)(tl % RT);
    const int ntok = rt->ch_ntok[c], pos0 = rt->ch_pos0[c];
    const float gs = gsf[tl / RT];
    const int t0 = 2 * cc, t1 = t0 + 1;                // C fragment: rows g, g+8 x tokens t0, t1
    if (MODE == 1) {                                   // rows g / g+8 = gate / up of inter column 8r+g
      u16* inter = (u16*)out;
      const int col = 8 * r + g;
      if (t0 < ntok) inter[(long long)(pos0 + t0) * 4096 + col] = silu_mul_stock(marlin_out(t.x, gs), marlin_out(t.z, gs));
      if (t1 < ntok) inter[(long long)(pos0 + t1) * 4096 + col] = silu_mul_stock(marlin_out(t.y, gs), marlin_out(t.w, gs));
    } else {
      float* y = (float*)out;
      const int nn = 16 * r + g;
      if (t0 < ntok) { y[(long long)(pos0 + t0) * 4096 + nn] = marlin_out(t.x, gs); y[(long long)(pos0 + t0) * 4096 + nn + 8] = marlin_out(t.z, gs); }
      if (t1 < ntok) { y[(long long)(pos0 + t1) * 4096 + nn] = marlin_out(t.y, gs); y[(long long)(pos0 + t1) * 4096 + nn + 8] = marlin_out(t.w, gs); }
    }
  };

  static_assert((GV_NST & (GV_NST - 1)) == 0, "ring stage = i % GV_NST");
  for (int i = 0; i < n; ++i) {
    const u32 so = (u32)(i % GV_NST) * GV_STAGE;
    const int c = utab[i] >> 16;
    if (c != cur_c) { cur_c = c; load_x(c); }
    cp_async_wait<GV_NST - 1>();                       // this lane's copies of unit i landed
    __syncwarp();                                      // ... and every lane's: scale words are read across lanes
    const u32 sa = L.ring + so;                        // one shared address for the LDS and the refill
    uint4 cw[4];
    cw[0] = lds128<0>(sa); cw[1] = lds128<512>(sa); cw[2] = lds128<1024>(sa); cw[3] = lds128<1536>(sa);
    // scale words of rows (g, g+8) x k-steps 2cc, 2cc+1 of G = 2w and 2w + 1
    const u32 sw0 = lds32<0>(L.srd + so), sw1 = lds32<128>(L.srd + so);
    // the stage is refilled below: make sure its values are in registers first, in every lane
    asm volatile("" :: "r"(cw[0].x), "r"(cw[0].y), "r"(cw[0].z), "r"(cw[0].w), "r"(cw[1].x), "r"(cw[1].y),
                 "r"(cw[1].z), "r"(cw[1].w), "r"(cw[2].x), "r"(cw[2].y), "r"(cw[2].z), "r"(cw[2].w), "r"(cw[3].x),
                 "r"(cw[3].y), "r"(cw[3].z), "r"(cw[3].w), "r"(sw0), "r"(sw1) : "memory");
    __syncwarp();
    gv_issue<RT>(wcp, wscp, utab, i + GV_NST, n, sa, L.sring + so, L);
    // lane (g', m) publishes (sg, sh) of k-steps 2m, 2m+1 of row group g' (the previous unit's reads ended at its
    // __syncwarp after the partials store)
    sts128<0>(L.pst, make_uint4(scale_pair(sw0, 0x4040), scale_pair(sw0, 0x4141), scale_pair(sw0, 0x4242), scale_pair(sw0, 0x4343)));
    sts128<512>(L.pst, make_uint4(scale_pair(sw1, 0x4040), scale_pair(sw1, 0x4141), scale_pair(sw1, 0x4242), scale_pair(sw1, 0x4343)));
    __syncwarp();
    float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 4; ++q) {                      // step s = 4q + jj: G = 2w + (q >> 1), k-step (s & 7) of it
      const u32 ww[4] = {cw[q].x, cw[q].y, cw[q].z, cw[q].w};
#pragma unroll
      for (int jj = 0; jj < 4; jj += 2) {
        const uint4 pp = lds128<0>(L.pld + (u32)(((q >> 1) * 32 + (q & 1) * 2 + (jj >> 1)) * 16));
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int s = q * 4 + jj + e;
          u32 A0, A1, A2, A3;
          dequant(ww[jj + e], e ? pp.z : pp.x, e ? pp.w : pp.y, A0, A1, A2, A3);
          mma16816((s & 1) ? a1 : a0, A0, A1, A2, A3, xr[s][0], xr[s][1]);
        }
      }
    }
    const u32 q = (u32)(seq + i), slot = q % GV_NS;
    if (q >= GV_NS) mbar_wait(&S.empty[slot], ((q / GV_NS) - 1) & 1);
    const float4 pa = make_float4(a0[0] + a1[0], a0[1] + a1[1], a0[2] + a1[2], a0[3] + a1[3]);
    sts128<0>(L.red + slot * (GV_NW * 32 * 16), make_uint4(__float_as_uint(pa.x), __float_as_uint(pa.y),
                                                           __float_as_uint(pa.z), __float_as_uint(pa.w)));
    __syncwarp();
    if (lane0) mbar_arrive(&S.full[slot]);
    if (i >= GV_DR && ((i - GV_DR) % GV_NW) == w) reduce(i - GV_DR);
  }
  for (int v = (n > GV_DR ? n - GV_DR : 0); v < n; ++v)
    if (v % GV_NW == w) reduce(v);
  seq += n;
}

// per token: its local slots' y * w (stock's bf16 effective weight), fp32 RMS norm, routing-weighted sum; zeros if none.
struct GvFin { float sc[8]; int pos[8]; float wt[8]; };
DEVI void gv_fin_prep(GvFin& F, int t, const int* __restrict__ ids, const float* __restrict__ tw,
                      const u16* __restrict__ pw, int ls, const u32* s_tm, const int* s_pb) {
  const int col = threadIdx.x * 8;
  const uint4 p = *(const uint4*)(pw + col);
  const u32 pv[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    F.sc[2 * k] = bf2f((u16)(pv[k] & 0xffffu));
    F.sc[2 * k + 1] = bf2f((u16)(pv[k] >> 16));
  }
  const u32 below = (1u << t) - 1u;                       // t < 32
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int e = ids[t * 8 + s] - ls;
    F.pos[s] = ((unsigned)e < 32u) ? s_pb[e] + __popc(s_tm[e] & below) : -1;
    F.wt[s] = tw[t * 8 + s];
  }
}
DEVI void gv_fin_run(const GvFin& F, int t, const float* __restrict__ y, u16* __restrict__ out, float (*red)[8]) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int col = tid * 8;
  float v[8][8], ss[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) v[s][k] = 0.f;
    if (F.pos[s] >= 0) {
      const float4 a = __ldcg((const float4*)(y + (long long)F.pos[s] * 4096 + col));
      const float4 b = __ldcg((const float4*)(y + (long long)F.pos[s] * 4096 + col + 4));
      v[s][0] = a.x * F.sc[0]; v[s][1] = a.y * F.sc[1]; v[s][2] = a.z * F.sc[2]; v[s][3] = a.w * F.sc[3];
      v[s][4] = b.x * F.sc[4]; v[s][5] = b.y * F.sc[5]; v[s][6] = b.z * F.sc[6]; v[s][7] = b.w * F.sc[7];
#pragma unroll
      for (int k = 0; k < 8; ++k) ss[s] += v[s][k] * v[s][k];
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane < 8) {
    float mine = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) if (lane == s) mine = ss[s];
    red[warp][lane] = mine;
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (F.pos[s] >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < 16; ++w2) tot += red[w2][s];
      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += (v[s][k] * r) * F.wt[s];   // stock: ((y * w) * rsqrt) * topk_weight
    }
  }
  uint4 o;
  o.x = (u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
  o.y = (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
  o.z = (u32)f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
  o.w = (u32)f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
  *(uint4*)(out + (long long)t * 4096 + col) = o;
}

// Grid barrier for co-resident CTAs (grid = #SMs, 1 CTA/SM; _ready() checks the occupancy). bar is 0 at every launch:
// gv_fused's 2 barriers count it to 2*gridDim.x, then each CTA departs (+1) and the last one out resets it to 0.
// A barrier completes at the next multiple of gridDim.x. Call grid_arrive after __syncthreads: thread 0 fences the
// CTA's writes and arrives.
DEVI void grid_arrive(unsigned int* bar, unsigned int& target) {
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned int old = atomicAdd(bar, 1u);
    target = (old / gridDim.x + 1u) * gridDim.x;
  }
}
DEVI void grid_wait(unsigned int* bar, unsigned int target) {
  if (threadIdx.x == 0) {
    unsigned int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
      if ((int)(v - target) >= 0) break;
      __nanosleep(20);
    }
  }
  __syncthreads();
}

extern "C" __global__ void __launch_bounds__(GV_NW * 32, 1) gv_fused(
    const uint4* __restrict__ w13c, const unsigned char* __restrict__ w13s, const float* __restrict__ gs13,
    const uint4* __restrict__ w2c, const unsigned char* __restrict__ w2s, const float* __restrict__ gs2,
    const u16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw, const u16* __restrict__ pw,
    int M, int ls, u16* __restrict__ inter, float* __restrict__ y, u16* __restrict__ out, unsigned int* bar) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const GvSmem S = gv_smem(smem, w);
  const GvLane L = gv_lane(S, w, lane);
  int* utab2 = S.utab + GV_MAXU;
  if (blockIdx.x == 0 && tid == 0) prefetch_l2(x, (u32)M * 8192u);
  if (w == 0) gv_route(ids, M, ls, S.rt, lane);
  if (tid == 32) {                                    // CTA-local mbarriers: __syncthreads publishes the init
    for (int s = 0; s < GV_NS; ++s) { mbar_init(&S.full[s], GV_NW); mbar_init(&S.empty[s], 1); }
  }
  __syncthreads();
  const int n1 = gv_utab<512>(S.rt, S.utab, tid, GV_NW * 32);
  const int n2 = gv_utab<256>(S.rt, utab2, tid, GV_NW * 32);
  __syncthreads();
#pragma unroll
  for (int s = 0; s < GV_NST; ++s) gv_issue<512>(w13c, w13s, S.utab, s, n1, L.ring + s * GV_STAGE, L.sring + s * GV_STAGE, L);
  int seq = 0;
  gv_phase<1>(w13c, w13s, gs13, x, inter, S, L, S.utab, n1, w, lane, seq);
  __syncthreads();
  unsigned int target = 0;
  grid_arrive(bar, target);                            // fence inter before any W2 copy is in flight
#pragma unroll
  for (int s = 0; s < GV_NST; ++s) gv_issue<256>(w2c, w2s, utab2, s, n2, L.ring + s * GV_STAGE, L.sring + s * GV_STAGE, L);
  grid_wait(bar, target);
  gv_phase<2>(w2c, w2s, gs2, inter, y, S, L, utab2, n2, w, lane, seq);
  GvFin F;
  const bool fin = (int)blockIdx.x < M;
  if (fin) gv_fin_prep(F, blockIdx.x, ids, tw, pw, ls, S.rt->tm, S.rt->pb);
  __syncthreads();
  grid_arrive(bar, target);
  grid_wait(bar, target);
  // every CTA has left both waits once all gridDim.x departures are in: the last one resets bar for the next call.
  // The departure is issued here, its result consumed after the finalize (off the finalize's path).
  unsigned int dep = 0u;
  if (tid == 0) dep = atomicAdd(bar, 1u);
  if (fin) gv_fin_run(F, blockIdx.x, y, out, (float (*)[8])S.red);
  if (tid == 0 && dep == 3u * gridDim.x - 1u) atomicExch(bar, 0u);
}

// load-time self-check: tile blockIdx.x of the shared layout -> the bf16x2 A fragments gv_phase feeds its MMAs (same
// addressing, scale words, scale_pair and dequant; read straight from global memory), out [tile][warp][step][lane][4].
extern "C" __global__ void gv_deq_check(const uint4* __restrict__ wc, const unsigned char* __restrict__ wsc, u32* __restrict__ out) {
  const int tl = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
  const long long gb = (long long)(tl >> 3) * 32 + 2 * w;
  const int ti = tl & 7;
  for (int s = 0; s < 16; ++s) {
    const int q = s >> 2, ks = s & 7;
    const uint4 c = wc[(((gb + (q >> 1)) * 8 + ti) * 2 + (q & 1)) * 32 + lane];
    const u32 ww[4] = {c.x, c.y, c.z, c.w};
    const u32 sw = *(const u32*)(wsc + ((gb + (q >> 1)) * 8 + ti) * 128 + g * 16 + 4 * (ks >> 1));
    u32* o = out + (((long long)(tl * 16 + w) * 16 + s) * 32 + lane) * 4;
    dequant(ww[s & 3], scale_pair(sw, (ks & 1) ? 0x4242 : 0x4040), scale_pair(sw, (ks & 1) ? 0x4343 : 0x4141),
            o[0], o[1], o[2], o[3]);
  }
}
"""


_GV = {}
GV_MAXCH, GV_MAXU = (int(re.search(rf"#define {n} (\d+)", GV_SRC)[1]) for n in ("GV_MAXCH", "GV_MAXU"))


def _gv_kernels():
    """Compile the small-M module once with NVRTC in-process (no files, no subprocess)."""
    if _GV:
        return _GV
    major, minor = torch.cuda.get_device_capability()
    prog = _check(nvrtc.nvrtcCreateProgram(GV_SRC.encode(), b"moe_gv.cu", 0, [], []), "nvrtcCreateProgram")
    opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++17"]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "get cubin")
    mod = _check(driver.cuModuleLoadData(cubin), "cuModuleLoadData")
    fn = _check(driver.cuModuleGetFunction(mod, b"gv_fused"), "get gv_fused")
    _check(driver.cuFuncSetAttribute(fn, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     GV_SMEM), "set smem")
    _GV.update(mod=mod, fn=fn, check=_check(driver.cuModuleGetFunction(mod, b"gv_deq_check"), "get gv_deq_check"))
    return _GV


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant(w, sf):
    """NVFP4 reference: w uint8 [N, K/2] (element 2i in the low nibble), sf e4m3 [N, K/16] -> fp32 [N, K]."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
    v = torch.stack((lut[(w & 15).long()], lut[(w >> 4).long()]), dim=-1).reshape(w.shape[0], -1)
    return v * sf.float().repeat_interleave(16, dim=1)


def _gv_selfcheck(dev):
    """Every E2M1 code x every finite E4M3 scale >= 0 (0 included) through _repack + gv's addressing, scale words and
    dequant vs the NVFP4 reference * 2^-7 (exact in bf16), bit for bit. One 128-row GEMM2 block, K = 4096."""
    n, k = 128, 4096
    w = (torch.arange(n * k // 2, device=dev) % 256).to(torch.uint8).view(1, n, k // 2)
    sf = (torch.arange(n * k // 16, device=dev) % 127).to(torch.uint8).view(torch.float8_e4m3fn).view(1, n, k // 16)
    codes, scales = _repack(w, sf, gemm1=False)
    out = torch.empty((8, GV_NW, 16, 32, 4), dtype=torch.int32, device=dev)            # [tile, warp, step, lane, f]
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    params = ((codes.data_ptr(), scales.data_ptr(), out.data_ptr()), (P, P, P))
    _check(driver.cuLaunchKernel(_gv_kernels()["check"], 8, 1, 1, GV_NW * 32, 1, 1, 0, stream, params, 0), "check launch")
    got = out.view(torch.bfloat16).view(8, GV_NW, 16, 32, 4, 2).float()
    ref = (_dequant(w[0], sf[0]) * 2.0 ** -7).to(torch.bfloat16).float()
    tl, wi, s, lane, f, h = torch.meshgrid(*(torch.arange(d, device=dev) for d in (8, GV_NW, 16, 32, 4, 2)), indexing="ij")
    row = 16 * tl + (lane >> 2) + 8 * (f & 1)                # a0/a2 row g, a1/a3 row g+8
    kk = 256 * wi + 16 * s + 2 * (lane & 3) + 8 * (f >> 1) + h
    if not torch.equal(got, ref[row, kk]):
        raise RuntimeError("gv dequant self-check failed: kernel weights != NVFP4 reference")


W4_CHECK_TOL = 1e-2  # rel-L2 bound of _w4_selfcheck: a wrong layout/schedule/descriptor gives ~1


def _rand_layer(dev, M, seed=0):
    """A random 2-expert layer in the shared layout and M tokens of inputs (x, topk weights, post-norm weight)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    E = 2

    def w(n):  # E random experts of n rows in the shared layout; block scales 0.25..0.94 (E4M3 0x28..0x37)
        c = torch.randint(0, 256, (E, n, H // 2), generator=g, device=dev, dtype=torch.uint8)
        sf = torch.randint(0x28, 0x38, (E, n, H // 16), generator=g, device=dev, dtype=torch.uint8)
        c, s = _repack(c, sf.view(torch.float8_e4m3fn), n == 2 * I)
        return c.view(torch.uint8), s.view(torch.float8_e4m3fn)

    (c13, s13), (c2, s2) = w(2 * I), w(H)
    gs = torch.full((LOCAL,), 128.0 / 16, device=dev)
    layer = types.SimpleNamespace(gate_up_proj=c13, gate_up_proj_weight_scale=s13, muse_gs13=gs, down_proj=c2,
                                  down_proj_weight_scale=s2, muse_gs2=gs, local_expert_offset=0)
    x = torch.randn((M, H), generator=g, device=dev).to(torch.bfloat16)
    tw = torch.rand((M, TOP_K), generator=g, device=dev)
    pw = (1 + 0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
    return layer, x, tw, pw


def _w4_selfcheck(dev):
    """W4 path (w4_route_* -> w4_gemm1/2 -> moe_finalize_bf16) vs the wgmma path on the same random 2-expert layer:
    319 routes per expert (2 full 128-token chunks + a partial one), a token with no local expert (must stay 0).
    Both read the shared layout with stock's rounding points; only fp32 summation order differs. Returns rel-L2."""
    M = 320
    layer, x, tw, pw = _rand_layer(dev, M)
    ids = torch.arange(LOCAL, LOCAL + TOP_K, device=dev, dtype=torch.int32).repeat(M, 1)  # other ranks' experts
    ids[1:, 2], ids[1:, 5] = 0, 1
    a, b = (torch.empty((M, H), dtype=torch.bfloat16, device=dev) for _ in range(2))
    _w4_forward(layer, x, ids, tw, pw, a)
    _wg_forward(layer, x, ids, tw, pw, b)
    rel = float((a.float() - b.float()).norm() / b.float().norm())
    if not (bool(torch.isfinite(a).all()) and bool((a[0] == 0).all()) and rel < W4_CHECK_TOL):
        raise RuntimeError(f"W4 self-check failed: w4 vs wgmma rel-L2 {rel:.3e}")
    return rel


@functools.cache
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


_GV_OK = {}


def _sm_shared(device_index):
    """True when this process may not get every SM at once (PD multiplexing's SM partitions, MPS): gv_fused's grid
    barriers would wait for CTAs that never become resident. The other kernels claim work in order, so they need not."""
    from sglang.srt.runtime_context import get_disagg

    try:
        if get_disagg().enable_pdmux:
            return True
    except ValueError:  # no server config (kernels used standalone)
        pass
    attr = getattr(driver.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_MPS_ENABLED", None)
    return attr is not None and _check(driver.cuDeviceGetAttribute(attr, device_index), "MPS attribute") != 0


@functools.cache
def _ready(device_index):
    """Compile both modules and run the load-time checks once per process; '' when the kernels can serve."""
    try:
        _kernels()
        gv = _gv_kernels()
        # gv_fused's grid barriers need all #SMs CTAs co-resident (1 CTA/SM) and its unit tables must fit
        occ = _check(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(gv["fn"], GV_NW * 32, GV_SMEM), "occupancy")
        if occ < 1:
            return f"gv_fused cannot be resident on every SM (occupancy {occ})"
        if _num_sms(device_index) * GV_MAXU < GV_MAXCH * 512:
            return "gv_fused unit table too small for this GPU"
        _GV_OK[device_index] = not _sm_shared(device_index)
        if _GV_OK[device_index]:
            _gv_selfcheck(torch.device("cuda", device_index))
        _w4_selfcheck(torch.device("cuda", device_index))
        torch.cuda.synchronize()
    except Exception as e:  # never take the server down: stock Marlin serves instead
        return f"{type(e).__name__}: {e}"
    if PF_ON:
        try:
            _pf_kernels()
            _pf_selfcheck(torch.device("cuda", device_index))
            torch.cuda.synchronize()
            _PF_OK[device_index] = True
        except Exception as e:  # the W4 path serves the large prefill calls instead
            logger.warning("Muse PF prefill expert kernel not used (%s: %s); the W4 path serves", type(e).__name__, e)
    return ""


def _unusable(layer):
    """Why this layer cannot run on these kernels, or ''."""
    if not USE_W4A16:
        return "disabled"
    if driver is None or not torch.cuda.is_available() or torch.version.hip is not None:
        return "needs CUDA and cuda.bindings"
    if torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0):
        return "needs sm90"
    if (layer.num_local_experts, layer.hidden_size, layer.intermediate_size_per_partition, layer.top_k) != (LOCAL, H, I, TOP_K):
        return "shape"
    if not layer.moe_runner_config.is_gated or layer.quant_config.group_size != 16:
        return "not gated NVFP4 with 16-blocks"
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    norm = getattr(layer, "post_expert_norm", None)
    # the finalize kernels hardcode stock's weight-first form rms(y * w) and eps 1e-8
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or float(norm.eps) != 1e-8:
        return "post-expert norm form"
    for t in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        b = t.data.view(torch.uint8)
        if bool(((b & 0x80) != 0).any()) or bool((b == 0x7F).any()):
            return "negative or NaN block scales"
    return _ready(layer.gate_up_proj.device.index)


_warned = set()


@torch.no_grad()
def repack_layer(layer) -> bool:
    """Rewrite one layer's loaded NVFP4 experts in place into the shared layout. False: keep stock Marlin."""
    reason = _unusable(layer)
    if reason:
        if reason not in _warned:
            _warned.add(reason)
            logger.warning("Muse W4A16 expert kernels not used (%s); stock Marlin serves these layers", reason)
        return False
    for codes, scales, gemm1 in (
        (layer.gate_up_proj, layer.gate_up_proj_weight_scale, True),
        (layer.down_proj, layer.down_proj_weight_scale, False),
    ):
        for e in range(codes.shape[0]):  # one expert at a time keeps the temporaries small
            c, s = _repack(codes.data[e : e + 1], scales.data[e : e + 1], gemm1)
            codes.data[e].copy_(c.view(torch.uint8).reshape(codes.shape[1:]))
            scales.data[e].copy_(s.view(scales.dtype).reshape(scales.shape[1:]))
    s13 = layer.gate_up_proj_weight_scale_2
    s13 = s13[:, 0] if s13.dim() == 2 else s13
    # stock Marlin's global scales are bf16 (marlin_utils_fp4.py _process_global_scale); x 2^7 for our decode
    layer.muse_gs13 = (s13.to(torch.bfloat16).float() * 128.0).contiguous()
    layer.muse_gs2 = (layer.down_proj_weight_scale_2.to(torch.bfloat16).float() * 128.0).contiguous()
    layer.muse_gv_bar = torch.zeros((1,), dtype=torch.int32, device=codes.device)  # gv_fused's grid barrier
    if _PF_OK.get(codes.device.index, False):
        _pf_attach(layer)
    layer.muse_w4a16 = True
    return True


def _weights(layer):
    return [(layer.gate_up_proj.data_ptr(), P), (layer.gate_up_proj_weight_scale.data_ptr(), P),
            (layer.muse_gs13.data_ptr(), P), (layer.down_proj.data_ptr(), P),
            (layer.down_proj_weight_scale.data_ptr(), P), (layer.muse_gs2.data_ptr(), P)]


def _gv_forward(layer, x, ids, tw, pw, out):
    """T <= GV_MAX_TOKENS: one persistent kernel, grid = #SMs (1 CTA/SM, all co-resident: it has grid barriers)."""
    M = x.shape[0]
    inter = torch.empty((M * TOP_K, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((M * TOP_K, H), dtype=torch.float32, device=x.device)
    args = _weights(layer) + [
        (x.data_ptr(), P), (ids.data_ptr(), P), (tw.data_ptr(), P), (pw.data_ptr(), P), (M, INT),
        (layer.local_expert_offset, INT), (inter.data_ptr(), P), (y.data_ptr(), P), (out.data_ptr(), P),
        (layer.muse_gv_bar.data_ptr(), P)]
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    err = driver.cuLaunchKernel(_gv_kernels()["fn"], _num_sms(x.device.index), 1, 1, GV_NW * 32, 1, 1, GV_SMEM, stream,
                                (tuple(a for a, _ in args), tuple(t for _, t in args)), 0)[0]
    if int(err) != 0:
        raise RuntimeError(f"launch gv_fused failed: {err}")


def _wg_forward(layer, x, ids, tw, pw, out):
    """Routing + gather -> fused persistent GEMM1 + GEMM2 (wgmma) -> finalize."""
    ks = _kernels()
    M = x.shape[0]
    R = M * TOP_K
    assert R <= RG_MAX_R, f"{M} tokens exceed moe_route_gather's smem sort (R <= {RG_MAX_R})"
    dev = x.device
    cmax = LOCAL + (R + WG_CHUNK - 1) // WG_CHUNK      # sum over experts of ceil(T_e / chunk)
    meta = torch.empty((1 + 3 * cmax + 1 + cmax,), dtype=torch.int32, device=dev)   # + moe_gemm12 counters
    ctr = meta.data_ptr() + 4 * (1 + 3 * cmax)
    pos_of_route = torch.empty((R,), dtype=torch.int32, device=dev)
    y = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    xs1 = torch.empty((cmax * XS_CHUNK_ELEMS,), dtype=torch.bfloat16, device=dev)
    xs2 = torch.empty((cmax * XS_CHUNK_ELEMS,), dtype=torch.bfloat16, device=dev)
    nsm = _num_sms(dev.index)
    # not PDL: the first kernel must not overlap whatever ran before the call
    small = R <= min(2 * nsm, 1024)   # moe_route_gather_small: one 512-thread half CTA per route
    _launch("moe_route_gather_small" if small else "moe_route_gather", (nsm, 1, 1), 1024, 0 if small else 4 * R,
            [(ids.data_ptr(), P), (R, INT), (layer.local_expert_offset, INT), (cmax, INT), (meta.data_ptr(), P),
             (pos_of_route.data_ptr(), P), (x.data_ptr(), P), (xs1.data_ptr(), P)], ks, pdl=False)
    _launch("moe_gemm12", (nsm * ks["wg_minb"], 1, 1), 288, ks["wg_smem"],
            _weights(layer) + [(xs1.data_ptr(), P), (xs2.data_ptr(), P), (meta.data_ptr(), P), (cmax, INT),
                               (y.data_ptr(), P), (R * H, LL), (ctr, P)], ks)
    fin = "moe_finalize1" if M <= FIN_ONE_MAX_TOKENS else "moe_finalize"
    _launch(fin, (M, 1, 1), 512, 0, [(y.data_ptr(), P), (pos_of_route.data_ptr(), P), (tw.data_ptr(), P),
                                     (pw.data_ptr(), P), (out.data_ptr(), P), (0, LL)], ks)


def _tmap(x):
    """TMA descriptor (128 B) of a bf16 [rows, 4096] matrix: boxes of 32 rows x 64 columns, 128B swizzle."""
    u32, u64 = driver.cuuint32_t, driver.cuuint64_t
    tm = _check(driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, u32(2), x.data_ptr(),
        [u64(4096), u64(x.shape[0])], [u64(4096 * 2)], [u32(64), u32(32)], [u32(1), u32(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled")
    return ctypes.string_at(tm.getPtr(), 128)


def _w4_gemm(ks, name, x, codes, scales, gs, cb, out):
    # the 128-B TMA descriptor is a by-value kernel parameter, so the arguments go as a void** array
    args = [(ctypes.c_ubyte * 128).from_buffer_copy(_tmap(x))]
    args += [ctypes.c_void_p(t.data_ptr()) for t in (codes, scales, gs, cb, out)]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    _launch(name, (_num_sms(x.device.index), 1, 1), 384, W4_SMEM, ctypes.addressof(ptrs), ks)


def _w4_forward(layer, x, ids, tw, pw, out):
    """Routing (blocks of 256 routes) -> rows of x in expert order -> W4 GEMM1 (+SwiGLU) -> W4 GEMM2 -> finalize."""
    ks = _kernels()
    M = x.shape[0]
    R = M * TOP_K
    dev = x.device
    nb = (R + 255) // 256
    hist = torch.empty((nb * 32,), dtype=torch.int32, device=dev)
    cb = torch.empty((64,), dtype=torch.int32, device=dev)   # counts[32] | base[32]
    pos_of_route = torch.empty((R,), dtype=torch.int32, device=dev)
    xm = torch.empty((R, H), dtype=torch.bfloat16, device=dev)   # also y: x rows are dead after GEMM1
    act = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    _launch("w4_route_count", (nb, 1, 1), 256, 0, [(ids.data_ptr(), P), (R, INT), (layer.local_expert_offset, INT),
                                                   (hist.data_ptr(), P)], ks, pdl=False)
    _launch("w4_route_scan", (1, 1, 1), 1024, 0, [(hist.data_ptr(), P), (nb, INT), (cb.data_ptr(), P)], ks)
    _launch("w4_route_scatter", (nb, 1, 1), 256, 0,
            [(ids.data_ptr(), P), (R, INT), (layer.local_expert_offset, INT), (hist.data_ptr(), P), (cb.data_ptr(), P),
             (pos_of_route.data_ptr(), P), (x.data_ptr(), P), (xm.data_ptr(), P)], ks)
    _w4_gemm(ks, "w4_gemm1", xm, layer.gate_up_proj, layer.gate_up_proj_weight_scale, layer.muse_gs13, cb, act)
    _w4_gemm(ks, "w4_gemm2", act, layer.down_proj, layer.down_proj_weight_scale, layer.muse_gs2, cb, xm)
    _launch("moe_finalize_bf16", (M, 1, 1), 512 // FIN_NG, 0, [(xm.data_ptr(), P), (pos_of_route.data_ptr(), P),
                                                     (tw.data_ptr(), P), (pw.data_ptr(), P), (out.data_ptr(), P)], ks)


# ---------------------------------------------------------------- prefill PF path (calls of >= PF_MIN_TOKENS)
# One fused persistent expert kernel reading the shared layout in place: one launch runs GEMM1 (+SwiGLU) and GEMM2
# over 256-row token tiles plus one remainder tile of 32/64/128/160/192/256 rows per expert, the weights decoded in
# registers as the wgmma A operand (codes of a 64-k block by one 4-D TMA op, scales by bulk copies). Same A fragments,
# B, k order (one fp32 chain), rounding points and finalize as the W4 path, so its output is the W4 path's, bit for
# bit; _pf_selfcheck checks that at load, else the W4 path serves.
# False = the W4 path serves every large prefill call.
PF_ON = envs.SGLANG_MUSE_SPARK_PF_MOE.get()
PF_SRC = r"""// Fused persistent NVFP4 x BF16 expert kernel (GEMM1 + SwiGLU + GEMM2) for prefill calls of >= PF_MIN_TOKENS tokens.
// Adapted from vjeux/okc-2026 (v116s, commit 3fa2f6b8c529), Copyright (c) vjeux, licensed under the Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
// ANY KIND. Modified: reads this module's shared expert layout and decode, rounds at stock's points, MoE kernels only.
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
struct __align__(2) __nv_bfloat16 { unsigned short x; };
struct __align__(4) __nv_bfloat162 { __nv_bfloat16 x, y; };
__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
  __nv_bfloat16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r.x) : "f"(f)); return r;
}
__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
  unsigned int u; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(u) : "f"(lo), "f"(hi));
  return *reinterpret_cast<__nv_bfloat162*>(&u);
}
// Grouped NVFP4 x BF16 expert GEMM for Muse Spark's MoE (one H200 = 32 local experts).
// out^T[w_rows, tokens] = W_e[w_rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16)
// sm_90a: warp-specialized (1 producer warpgroup issuing cp.async.bulk, 2 consumer warpgroups
//         running wgmma m64nNk16 with the weights as the register A operand).

#define DEVI __device__ __forceinline__

struct SrvW { const uint8_t* codes; const uint8_t* scales; unsigned long long pad[6]; unsigned char tmap[128]; };
DEVI uint32_t srv_hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint16_t srv_f2bf(float f) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEVI float srv_rbf(float v) { return __uint_as_float(((uint32_t)srv_f2bf(v)) << 16); }
// stock's rounding points (marlin_out / silu_mul_stock of the wgmma path)
DEVI float srv_mo(float acc, float gs) { return srv_rbf(srv_rbf(acc) * gs); }
DEVI uint16_t srv_silu(float g, float u) {
  float d;
  asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(g), "f"(1.f + __expf(-g)));
  return srv_f2bf(d * u);
}
// the shared 9-op decode + scale code (bf16 = 0x7000 + (u << 4)); step j of a 64-k block: word sw = j < 2 ? lo : hi,
// byte (2j) & 3 = row g, + 1 = row g + 8 (as w4_decode)
DEVI void srv_deq(uint32_t q, uint32_t sw, int j, uint32_t (&a)[4]) {
  const uint32_t k = (2 * j) & 3;
  const uint32_t sg = __byte_perm(sw, 0u, 0x4440u | k) * 0x00100010u + 0x70007000u;
  const uint32_t sh = __byte_perm(sw, 0u, 0x4440u | (k + 1)) * 0x00100010u + 0x70007000u;
  const uint32_t o0 = q & 0x81C081C0u;
  const uint32_t o1 = __funnelshift_r(q, q, 4) & 0x81C081C0u;
  const uint32_t o2 = (q << 6) & 0x81C081C0u;
  const uint32_t o3 = ((q << 2) & 0x80C080C0u) | ((q >> 6) & 0x01000100u);
  a[0] = srv_hmul2(o0, sg); a[1] = srv_hmul2(o1, sh); a[2] = srv_hmul2(o2, sg); a[3] = srv_hmul2(o3, sh);
}
DEVI void srv_tma4(uint32_t dst, const void* tmap, uint32_t bar, int c1, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];"
               :: "r"(dst), "l"(tmap), "r"(bar), "r"(0), "r"(c1), "r"(0), "r"(c3) : "memory");
}

// ---- programmatic dependent launch: every kernel lets its successor launch as soon as all of its blocks
// are running, and waits for its predecessor's results before touching global memory (a no-op when the kernel was not
// launched with the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

namespace muse_moe {

constexpr int KS = 64;        // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}


DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }


// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
    "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
    "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
    "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, "
    "%81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, "
    "%109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, "
    "1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
      "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
      "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
      "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
    "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, "
    "%81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
    "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, "
    "%51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, "
    "%81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
      "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
      "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}


DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }



struct Args {
  const uint8_t* wrep;   // [E][NT][KS][WBLK]
  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;     // (expert, row0, n, 0)
  const int* ntiles;     // device scalar
  const float* gscale;   // [E]
  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int smem_bytes;
  int* counter;          // persistent kernel work queue (zeroed before launch)
  int flags;             // not read by the kernels
  uint32_t mul16, mul64;  // not read by the kernels
};



// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 43008;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=32 allows 1/2/4, N=64 and 128 1/2, N=256 1)
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// tile widths: 32, 64 (small: weight-conversion-bound), 128 (two k-blocks a stage), 160, 192, 256 (one k-block a
// stage; fine plans round an expert's last tile up to the next of these widths, not to 128/256)
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
// a stage (kps k-blocks of X and W) must fit its ring slot and kps must divide the 64 k-blocks
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");

// Copy-out queue in shared memory (fused sm_90 kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind,
// bytes or tokens}; base + 240 = jobs published (st.release by consumer thread 0; negative = -(count + 1) at exit),
// base + 244 = consumer thread 0's own count, base + 248 = jobs whose staging reads the publisher has finished.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  reinterpret_cast<volatile int*>(e)[6] = row0;   // GEMM2: the tile's first row and real row count (not read)
  reinterpret_cast<volatile int*>(e)[7] = nreal;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq (fused sm_90 kernel): instead of fencing and bumping `done` itself, the consumers hand the GEMM1 n-tile's
// completion to the producer warpgroup's publisher warp (smem queue at pubq = base + 256, published count at base + 240,
// consumer thread 0's running count at base + 244), so the next item's main loop does not wait for the store fence.
#define MOE_CB 128            // first consumer thread (threads 0..127: producer warpgroup)
#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
                        volatile long long* pubq = nullptr, int nreal = 256) {
  constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
  constexpr bool GROUP4 = N <= MOE_GROUP4_MAX;
  // one accumulator chain everywhere, so a row's sums do not depend on its tile size (bitwise-deterministic outputs
  // even though the router places rows with atomics)
  float acc[128];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t afrag[GROUP4 ? 8 : 2][4];
  int prev = -1;
  const int woff = (wg * 4 + w) * (KPS == 1 ? 512 : 1024) + lane * 16,
            soff = (KPS == 1 ? 4096 : KPS / 2 * 8192) + (wg * 4 + w) * 128 + g * 16;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  // per-stage descriptor base and weight/scale base pointers (constant per-k-block offsets)
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff + (KPS == 1 ? (it & 1) * 8 : 0);
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + ((kk + 1) >> 1) * 8192 + ((kk + 1) & 1) * 512);
        nsc = *reinterpret_cast<const uint2*>(sbase + ((kk + 1) >> 1) * 1024 + ((kk + 1) & 1) * 8);
      }
      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          srv_deq(q, sw, j, afrag[(kk & 1) * 4 + j]);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) wgmma_rs<N>(acc, afrag[(kk & 1) * 4 + j], desc + 2 * j, 1);
        wg_commit();
        wg_wait<1>();
        // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
        if (kk == 0 && prev >= 0) { mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          srv_deq(q, sw, j, afrag[j & 1]);
          wg_fence();
          wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
          wg_commit();
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) { mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  if (t_mid) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t_mid = t;
  }
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = p.gscale[e];
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int jj = 4 * j4 + u;
        r[u] = (uint32_t)srv_silu(srv_mo(acc[4 * jj], cs), srv_mo(acc[4 * jj + 2], cs)) |
               ((uint32_t)srv_silu(srv_mo(acc[4 * jj + 1], cs), srv_mo(acc[4 * jj + 3], cs)) << 16);
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                   "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    const int c0 = (wg * 4 + w) * 16 + g;
    // halves of up to 128 tokens through the 128-row staging buffer: half 1 (tiles over 128 rows) holds N - 128 rows
    auto gemm2_half = [&]<int half, int NJ>() {
      if (half) named_bar_sync(1, 256);  // (half 0 was copied out by the consumers themselves)
      // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
      if constexpr (NJ >= 2) {
#pragma unroll
        for (int j2 = 0; j2 < NJ / 2; ++j2) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int ai = 4 * (2 * j2 + u + half * 16);
            r[2 * u] = bf162_u32(__floats2bfloat162_rn(srv_mo(acc[ai], cs), srv_mo(acc[ai + 1], cs)));
            r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(srv_mo(acc[ai + 2], cs), srv_mo(acc[ai + 3], cs)));
          }
          const int m = lane >> 3, rr = lane & 7;
          const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
          const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                       "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int tl = 8 * jj + 2 * t + b;
            const int ai = 4 * (jj + half * 16) + b;
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
            r[c0] = __float2bfloat16_rn(srv_mo(acc[ai], cs));
            r[c0 + 8] = __float2bfloat16_rn(srv_mo(acc[ai + 2], cs));
          }
        }
      }
      constexpr int ntok = 8 * NJ;
      // the last half goes to the publisher warp (its copy loop overlaps the next item); a first half is copied by the
      // consumers, since the second half needs the staging buffer right away
      if (pubq && half == (N > 128 ? 1 : 0)) {
        named_bar_sync(1, 256);
        if (ctid == 0)
          enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
      } else {
        named_bar_sync(1, 256);
        for (int i = ctid; i < ntok * 16; i += 256) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
              *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
        }
      }
    };
    gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
  }
}


// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedArgs {
  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
  unsigned long long* dbg;  // optional per-item timeline: [item][start ns, end ns, smid, cta] (nullptr: off)
  int flags;       // bit 8: fine remainder tiles (FINE instantiation); bits 0, 1 (X / W loads of an item's first
                   // stages only) are for timing runs: 0 when serving
  void* reserved[10];  // unused (nullptr); keeps the layout the host mirrors
  int T;
};
static_assert(sizeof(Args) == 80 && sizeof(FusedArgs) == 272, "mirrored by _PFGemm / _PFArgs on the host");



template <int FINE>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  // publisher queue (sm_90): count at base + 240, 32 done-pointers at base + 256
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nt = *fa.g1.ntiles;
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {  // producer warpgroup: warp 0 lane 0 loads, warp 1 publishes
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int k = 0;
      uint32_t iph = 0;
      while (true) {
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = atomicAdd(fa.g1.counter, 1);
        iring[k] = item;
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        const int4 ti = p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        if (second) {
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const SrvW* srw = reinterpret_cast<const SrvW*>(p.wrep);
        const int crow = (e * p.NT + ntile) * 32;   // (expert, 128-row block) -> first 128-k group row of the shared layout
        const uint8_t* wcod = srw->codes + (size_t)crow * 8192;
        const uint8_t* wscl = srw->scales + (size_t)crow * 1024;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        const int gpb = kps >= 2 ? kps / 2 : 1;      // 128-k groups per stage (kps >= 2)
        for (int it = 0; it < KS / kps; ++it) {
          mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
          const uint32_t full = bars + 8 * slot;
          const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
          mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? (kps == 1 ? 5120 : kps * WBLK) : 0) + (!lx && !lw ? 16 : 0));
          const uint32_t dst = smem_u32(ring + slot * SLOT);
          if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
          if (lw) {
            const int k64 = it * kps, G = k64 >> 1;
            if (kps == 1) {  // codes of the 64-k block by one 4-D TMA op, its scales by a bulk copy
              srv_tma4(dst + xb, srw->tmap, full, k64 & 1, crow + G);
              bulk_g2s(dst + xb + 4096, wscl + (size_t)G * 1024, 1024, full);
            } else {
              bulk_g2s(dst + kps * xb, wcod + (size_t)G * 8192, gpb * 8192, full);
              bulk_g2s(dst + kps * xb + gpb * 8192, wscl + (size_t)G * 1024, gpb * 1024, full);
            }
          }
          if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
          if (++slot == NSLOT) { slot = 0; ph ^= 1; }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      // publisher warp: copies each staged epilogue tile out with bulk copies (the consumers go on with their next
      // item), frees the staging buffer once read, and for GEMM1 tiles waits for the writes, then a GPU-scope release
      // and the tile's done counter (read with acquire by other CTAs' producers)
      const int lane = threadIdx.x - 32;
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
            }
          }
          ++seen;
        }
        if (r < 0) break;
        __nanosleep(64);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      mbar_wait(ibar + 8 * k, iph);
      const int item = iring[k];
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // every reader orders its own read
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      unsigned long long t_start = 0;
      if (fa.dbg && threadIdx.x == MOE_CB) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      const int4 ti = p.tiles[tile];
      int* dn = first ? fa.done + tile : nullptr;
      unsigned long long t_mid = 0;
      unsigned long long* tm = (fa.dbg && threadIdx.x == MOE_CB) ? &t_mid : nullptr;
      switch (ti.z) {
        case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
        case 160:
          if constexpr (FINE != 0) consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          break;
        case 192:
          if constexpr (FINE != 0) consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
          break;
        default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
      }
      if (fa.dbg && threadIdx.x == MOE_CB) {
        unsigned long long t_end;
        unsigned int smid;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        fa.dbg[(size_t)item * 4 + 0] = t_start;
        fa.dbg[(size_t)item * 4 + 1] = t_end;
        fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
        fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 256 rows plus one remainder tile of 32/64/128/256 ----
// an expert's last (remainder) tile: 32 or 64 rows when it fits, else (fine) 128, 160, 192 or 256 rows
DEVI int rem_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (!fine) return r <= 128 ? 128 : 256;
  if (r <= 128) return 128;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}
// an expert's remainder rows as one or two tiles: without fine widths, 129..192 rows become 128 + 32/64 (cheaper than
// one 256-row tile: ~22 + 11..16 vs ~41 us per weight n-tile item)
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = rem_tile(r - 128, 0);
  } else {
    na = rem_tile(r, fine);
    nb = 0;
  }
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
  const int fine = order >> 8;  // bit 8: fine remainder tiles (the expert kernel must be the FINE instantiation)
  order &= 255;
  // Tile list order (the persistent kernel takes items from it through an atomic counter):
  //   0: expert order; 1: biggest first (all 256-row tiles, then 128, 64, 32: longest-processing-time);
  //   2: the 256/128-row (compute-bound) tiles biggest first with the 64/32-row (weight-streaming) tiles spread
  //      between them, the last fifth of the small tiles at the end.
  // Each expert's rows stay contiguous (offsets) in tile-row order.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 8, r = c & 255;
  int nr, nb;  // remainder tile widths (nb: second remainder tile or 0)
  rem_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // size classes, widest first: 256, 224, 192, 160, 128, 96 ("big", tensor-bound), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[9];
  if (order == 0) {
    const int t0 = incl[9] - nt;
    for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
    if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
    return;
  }
  // class bases in widest-first order; big ranks k (classes 0..5), small ranks j (classes 6, 7)
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
  auto pos_big = [&](int k) -> int {
    if (order == 1 || B == 0) return k;
    return k + min(S, (4 * k * S) / (5 * B));
  };
  auto pos_small = [&](int j) -> int {
    if (order == 1) return B + j;
    if (B == 0) return j;
    const int lim = (4 * S) / 5;
    const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
    return j + bb;
  };
  // class 0 (256): this expert's full tiles and a 256-row remainder, at in-class ranks incl - cnt ..
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k)
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; the first one, 128 rows, was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}


// ---- normalize the pooler output and scatter each token's row into its local routes' tile slots ----
// p: [T, 4096] bf16; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows; rrow[t*8+k] = row (or -1)
#define MOE_GATHER_MINB 1
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
// PLAN: the block works out the expert offsets itself (one warp scan over the 32 counts) and block 0 also writes the
// whole plan (offsets, tile list, tile count, rows per expert) for the expert kernel: no separate plan launch.
template <bool PLAN>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                                                         const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
                                                         const int* __restrict__ pos, const int* __restrict__ offsets_in,
                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
                                                         int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
                                                         int* __restrict__ rows_out = nullptr, int order = 0,
                                                         int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
                                                         int* __restrict__ qtail = nullptr) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int fine = order >> 8;
  __shared__ int off_s[32];
  const int* offsets = offsets_in;
  if constexpr (PLAN) {
    if (tid < 32) {
      const int c = counts[tid];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int rows = full * 256 + nr + nb;
      int v = rows;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int a2 = __shfl_up_sync(0xffffffffu, v, o);
        if (tid >= o) v += a2;
      }
      off_s[tid] = v - rows;
      if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
    }
    offsets = off_s;
  }
  if (tok >= T) {
    if constexpr (PLAN) __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int full = c >> 8, r = c & 255;
    int nr, nb;
    rem_tiles(r, fine, nr, nb);
    // remainder tile(s): pad rows [used, width) of each; tile layout: 64 stage blocks of width * 128 B
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stg = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
              make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  // thread handles elements [16*tid, 16*tid+16): stage tid/4, chunks 2*(tid%4), 2*(tid%4)+1
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  if constexpr (PLAN) __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int full = c >> 8, r = c & 255;
      int nr, nb;
      rem_tiles(r, fine, nr, nb);
      const int tl = ps >> 8;
      int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {  // a split remainder's second tile
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      rrow[tok * 8 + k] = row0 + lr;
      if (row_tok != nullptr) row_tok[row0 + lr] = tok;  // optional (nullptr here): which token a GEMM2 row belongs to
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
    if (cq != nullptr) {  // optional (nullptr here): queue the tokens without local routes
      const unsigned lm = __ballot_sync(0xffu, l >= 0);
      if (k == 0 && lm == 0) {
        const int i = atomicAdd(qtail, 1);
        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
      }
    }
  }
  __syncthreads();  // mrow / mn / mlr of the 8 route threads (x is already the normed expert input: rows copied as is)
  const uint32_t outw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

}  // namespace muse_moe

// ids -> lid (local expert or -1), pos (rank within the expert, in route order: the same stable order as
// w4_route_scatter) and counts, for the gather + plan. hist / cb come from w4_route_count / w4_route_scan (blocks of
// 256 routes).
extern "C" __global__ void __launch_bounds__(256) pf_route(const int* __restrict__ ids, int R, int ls,
                                                           const int* __restrict__ hist, const int* __restrict__ cb,
                                                           int* __restrict__ lid, int* __restrict__ pos,
                                                           int* __restrict__ cnt) {
  __shared__ int wc[8][32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = blockIdx.x * 256 + tid;
  int e = -1;
  pdl_enter();
  if (r < R) { const int xe = ids[r] - ls; if (xe >= 0 && xe < 32) e = xe; }
  const unsigned m = __match_any_sync(0xffffffffu, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  ((int*)wc)[tid] = 0;
  __syncthreads();
  if (e >= 0 && rank == 0) wc[warp][e] = __popc(m);
  __syncthreads();
  if (r < R) {
    int p = 0;
    if (e >= 0) {
      p = hist[blockIdx.x * 32 + e] + rank;
      for (int w2 = 0; w2 < warp; ++w2) p += wc[w2][e];
    }
    lid[r] = e;
    pos[r] = p;
  }
  if (blockIdx.x == 0 && tid < 32) cnt[tid] = cb[tid];
}
"""
PF_FUSED, PF_GATHER = "muse_moe::moe_fused_persistent<1>", "muse_moe::moe_gather_kernel<true>"
# PF serves calls of >= PF_MIN_TOKENS (PF is bitwise W4: speed only). H200, synthetic EP8 routings, PF / W4 time: 1.02
# at 2560 / 3012, 0.89..0.96 at 3072 / 3584, 0.84..0.88 at 4096, 0.81..0.88 at 4608 / 6144: 4096 is the first size
# where every measured routing gains over 10 %.
PF_MIN_TOKENS = 4096
PF_THREADS = 384        # MOE_FUSED_THREADS of PF_SRC
PF_SMEM = 227 * 1024
PF_ORDER = 1 | 1 << 8   # tile list biggest first; bit 8: fine remainder tiles (moe_fused_persistent<1>)
PF_PADFILL = 32 * 8     # gather blocks after the token blocks: pad-row zero fill (MOE_PADFILL_PARTS per expert)
_PF = {}
_PF_OK = {}


class _PFGemm(ctypes.Structure):  # Args of PF_SRC
    _fields_ = [("wrep", P), ("xt", P), ("tiles", P), ("ntiles", P), ("gscale", P), ("out", P), ("NT", INT),
                ("smem_bytes", INT), ("counter", P), ("flags", INT), ("mul16", ctypes.c_uint), ("mul64", ctypes.c_uint)]


class _PFArgs(ctypes.Structure):  # FusedArgs of PF_SRC; dbg and the reserved pointers stay null
    _fields_ = [("g1", _PFGemm), ("g2", _PFGemm), ("done", P), ("dbg", P), ("flags", INT), ("reserved", P * 10),
                ("T", INT)]


def _pf_kernels():
    """Compile PF_SRC once with NVRTC (its own module: the W4 / wgmma / gv cubins are unchanged)."""
    if "mod" in _PF:
        return _PF
    assert ctypes.sizeof(_PFGemm) == 80 and ctypes.sizeof(_PFArgs) == 272   # = the static_asserts in PF_SRC
    major, minor = torch.cuda.get_device_capability()
    prog = _check(nvrtc.nvrtcCreateProgram(PF_SRC.encode(), b"moe_pf.cu", 0, [], []), "nvrtcCreateProgram")
    for n in (PF_FUSED, PF_GATHER):
        _check(nvrtc.nvrtcAddNameExpression(prog, n.encode()), "nvrtcAddNameExpression")
    opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++20", b"-default-device"]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "get cubin")
    mod = _check(driver.cuModuleLoadData(cubin), "cuModuleLoadData")
    ks = {}
    for key, n in (("pf_fused", PF_FUSED), ("pf_gather", PF_GATHER), ("pf_route", None)):
        low = _check(nvrtc.nvrtcGetLoweredName(prog, n.encode()), "lowered name") if n else b"pf_route"
        ks[key] = _check(driver.cuModuleGetFunction(mod, low if isinstance(low, bytes) else low.encode()), f"get {key}")
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    _check(driver.cuFuncSetAttribute(ks["pf_fused"], attr, PF_SMEM), "set pf smem")
    _PF.update(ks, mod=mod)
    return _PF


def _pf_desc(codes, scales):
    """SrvW block of one weight tensor: codes ptr, scales ptr, 48 B pad, then a 4-D TMA map of the codes as u32
    [rb * 32 + G][ti 8][mid 2][128]: one op = a 64-k block (G, mid) of a 128-row block (8 strided 512-B pieces)."""
    u32, u64 = driver.cuuint32_t, driver.cuuint64_t
    tm = _check(driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32, u32(4), codes.data_ptr(),
        [u64(128), u64(2), u64(8), u64(codes.numel() // 8192)], [u64(512), u64(1024), u64(8192)],
        [u32(128), u32(1), u32(8), u32(1)], [u32(1)] * 4, driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE, driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled")
    blob = struct.pack("<QQ48x", codes.data_ptr(), scales.data_ptr()) + ctypes.string_at(tm.getPtr(), 128)
    return torch.frombuffer(bytearray(blob), dtype=torch.uint8).to(codes.device)


def _pf_key(layer):
    return tuple(t.data_ptr() for t in (layer.gate_up_proj, layer.gate_up_proj_weight_scale, layer.down_proj,
                                        layer.down_proj_weight_scale))


def _pf_attach(layer):
    """The two SrvW blocks (built once; the weights are rewritten in place, so their pointers stay)."""
    layer.muse_pf = (_pf_key(layer), _pf_desc(layer.gate_up_proj, layer.gate_up_proj_weight_scale),
                     _pf_desc(layer.down_proj, layer.down_proj_weight_scale))


def _pf_usable(layer):
    pf = getattr(layer, "muse_pf", None)
    return PF_ON and pf is not None and _PF_OK.get(layer.gate_up_proj.device.index, False) and pf[0] == _pf_key(layer)


def _pf_forward(layer, x, ids, tw, pw, out):
    """Routing (w4_route_count / w4_route_scan, pf_route) -> gather + plan -> fused GEMM1 + GEMM2 -> finalize."""
    ks, pk = _kernels(), _pf_kernels()
    M = x.shape[0]
    R = M * TOP_K
    dev = x.device
    nb = (R + 255) // 256
    rows = R + LOCAL * 256         # every expert's rows rounded up to its tile widths
    ntmax = R // 32 + 64
    i32 = torch.int32
    zb = torch.zeros((1 + ntmax,), dtype=i32, device=dev)   # work counter, then GEMM1 n-tiles done per token tile
    hist = torch.empty((nb * 32,), dtype=i32, device=dev)
    cb = torch.empty((64,), dtype=i32, device=dev)
    lid, pos, rrow = (torch.empty((R,), dtype=i32, device=dev) for _ in range(3))
    meta = torch.empty((3 * LOCAL + 4 + 4 * ntmax,), dtype=i32, device=dev)   # cnt, offsets, rows, ntiles, tiles
    # y is xt: GEMM2 of a token tile starts after all GEMM1 items of that tile (done counter), the only xt readers
    xt = y = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, I), dtype=torch.bfloat16, device=dev)
    m = meta.data_ptr()
    cnt, offs, nrows, ntiles, tiles = m, m + 4 * LOCAL, m + 8 * LOCAL, m + 12 * LOCAL, m + 12 * LOCAL + 16
    assert tiles % 16 == 0
    _launch("w4_route_count", (nb, 1, 1), 256, 0, [(ids.data_ptr(), P), (R, INT), (layer.local_expert_offset, INT),
                                                   (hist.data_ptr(), P)], ks, pdl=False)
    _launch("w4_route_scan", (1, 1, 1), 1024, 0, [(hist.data_ptr(), P), (nb, INT), (cb.data_ptr(), P)], ks)
    _launch("pf_route", (nb, 1, 1), 256, 0,
            [(ids.data_ptr(), P), (R, INT), (layer.local_expert_offset, INT), (hist.data_ptr(), P), (cb.data_ptr(), P),
             (lid.data_ptr(), P), (pos.data_ptr(), P), (cnt, P)], pk)
    _launch("pf_gather", (M + PF_PADFILL, 1, 1), 256, 0,
            [(x.data_ptr(), P), (0, P), (lid.data_ptr(), P), (pos.data_ptr(), P), (0, P), (cnt, P), (xt.data_ptr(), P),
             (rrow.data_ptr(), P), (M, INT), (offs, P), (tiles, P), (ntiles, P), (nrows, P), (PF_ORDER, INT), (0, P),
             (0, P), (0, P)], pk)
    pf = layer.muse_pf
    g = [_PFGemm(pf[1 + j].data_ptr(), a.data_ptr(), tiles, ntiles, gs.data_ptr(), o.data_ptr(), nt, PF_SMEM,
                 zb.data_ptr(), 1 << 8, 16, 64)
         for j, (a, gs, o, nt) in enumerate(((xt, layer.muse_gs13, inter, 2 * I // 128), (inter, layer.muse_gs2, y, H // 128)))]
    fa = _PFArgs(g1=g[0], g2=g[1], done=zb.data_ptr() + 4, flags=1 << 8, T=M)
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(fa))
    _launch("pf_fused", (_num_sms(dev.index), 1, 1), PF_THREADS, PF_SMEM, ctypes.addressof(ptrs), pk)
    _launch("moe_finalize_bf16", (M, 1, 1), 512 // FIN_NG, 0, [(y.data_ptr(), P), (rrow.data_ptr(), P),
                                                     (tw.data_ptr(), P), (pw.data_ptr(), P), (out.data_ptr(), P)], ks)


def _pf_selfcheck(dev):
    """PF vs the W4 path on random 2-expert layers, bitwise: expert counts chosen so that every tile width the plan
    makes (32 .. 256, full 256-row tiles) occurs, a token with no local expert (must stay 0)."""
    M = 2600
    layer, x, tw, pw = _rand_layer(dev, M, seed=1)
    _pf_attach(layer)
    for c0, c1 in ((2599, 2450), (2500, 2480), (2580, 2400)):   # remainders 39 / 146, 196 / 176, 20 / 96 rows
        ids = torch.arange(LOCAL, LOCAL + TOP_K, device=dev, dtype=torch.int32).repeat(M, 1)  # other ranks' experts
        ids[1:c0 + 1, 2], ids[M - c1:, 5] = 0, 1
        a, b = (torch.empty((M, H), dtype=torch.bfloat16, device=dev) for _ in range(2))
        _pf_forward(layer, x, ids, tw, pw, a)
        _w4_forward(layer, x, ids, tw, pw, b)
        if not (torch.equal(a, b) and bool((a[0] == 0).all())):
            raise RuntimeError(f"PF self-check failed: PF != W4 at expert counts {c0}, {c1}")


def forward(layer, x, topk_ids, topk_weights, post_norm_weight):
    """[T, 4096] bf16 pre-expert-normed tokens -> this rank's [T, 4096] bf16 sum over its local experts of
    topk_weight * post_norm(expert(x)), zeros for tokens without a local expert (as stock, before the all-reduce)."""
    M = x.shape[0]
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    pw = post_norm_weight.contiguous()
    if M <= GV_MAX_TOKENS and _GV_OK.get(x.device.index, False):
        _gv_forward(layer, x, ids, tw, pw, out)
        return out
    step = W4_MAX_TOKENS if M >= W4_MIN_TOKENS else MAX_TOKENS_PER_CALL
    for s in range(0, M, step):
        e = min(s + step, M)  # a short tail (< W4_MIN_TOKENS <= MAX_TOKENS_PER_CALL) takes the wgmma path
        if e - s >= W4_MIN_TOKENS:
            fwd = _pf_forward if e - s >= PF_MIN_TOKENS and _pf_usable(layer) else _w4_forward
            fwd(layer, x[s:e], ids[s:e], tw[s:e], pw, out[s:e])
        else:
            _wg_forward(layer, x[s:e], ids[s:e], tw[s:e], pw, out[s:e])
    return out
