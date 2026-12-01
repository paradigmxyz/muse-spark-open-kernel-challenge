// okc MoE, prefill family (EXTEND batches with at least PF_MIN_TOKENS tokens, see moe.py): grouped W4A16 GEMMs on
// wgmma for sm_90a (NVFP4 expert weights, bf16 activations) and the routing / gather / combine kernels around them.
//
// D[feature, route] = W_e[feature, :] . X[route, :]   (K = 4096 for both GEMMs)
//  * Weights are wgmma's A operand, from registers: each consumer warp dequantizes its 16-row tile from FP4 (the
//    mma.sync A-fragment layout) after the producer has bulk-copied the packed record ([E][rows / 128][64 chunks]
//    [4608 B]: 4096 B of codes + 512 B of scales per 128 rows x 64 K, see moe_common.cuh) into shared memory.
//  * Routed activation rows (sorted by expert, contiguous) are the B operand: K-major, 128-byte-swizzled tiles
//    loaded by TMA in 32-row boxes. The wgmma N of a unit is its route count rounded up to a compiled width.
//  * A CTA is 2 consumer warpgroups (232 registers) + 1 producer warpgroup (40 registers, one thread issues all
//    copies), connected by a ring of full/empty mbarriers. A unit is (expert, row block, tile of up to 256 routes);
//    each consumer warpgroup owns 64 rows of a 128-row record. CTAs are persistent and walk the unit list
//    round-robin (unit blockIdx.x, + gridDim.x, ...), longest units first.
//  * Gate/up (mode 1): rows interleave 8 gate / 8 up per 16-row tile, so the epilogue writes bf16
//    silu(gate) * up [routes, 4096]. Down (mode 2): bf16 y [routes, 4096].
//
// Host API (the moe_pf_* functions at the end of the file; every launch is graph-capturable, on the current stream):
//   moe_pf_route          counting sort of the routes to the experts local_start .. local_start + 31: info[0:32] =
//                         routes per local expert, info[32:64] = their offsets, route_tok[p] = token of sorted route
//                         p, pos_of[t * 8 + s] = sorted position of slot s of token t (-1 if not local)
//   moe_pf_norm_gather    xs[pos] = bf16(rms(x) * w1) for every local route
//   moe_pf_gemm           two-launch grouped GEMM: mode 1 out = silu(gate) * up, mode 2 out = act @ W2^T
//   moe_pf_moe2           the same two GEMMs fused into one persistent launch
//   moe_pf_combine        out[t] = sum over t's local routes of topk_w * rms(y * w1)
// Weights: wrec u8 [32, rows / 128, 64, 4608]; gs f32 [32] = widened stock BF16-rebiased global scale.
#include "moe_common.cuh"

#define WGDEV __device__ __forceinline__

namespace wgmoe {

using okc_moe::KDIM;
using okc_moe::LOCAL;
using okc_moe::NCHUNK;
using okc_moe::REC;
using okc_moe::TOPK;
using okc_moe::Tmap;
using okc_moe::bulk_g2s;
using okc_moe::desc_sw128;
using okc_moe::dequant;
using okc_moe::keep_f;
using okc_moe::keep_u;
using okc_moe::marlin_output;
using okc_moe::mbar_arrive;
using okc_moe::mbar_expect_tx;
using okc_moe::mbar_init;
using okc_moe::pdl_trigger;
using okc_moe::pdl_wait;
using okc_moe::scales4;
using okc_moe::smem_u32;
using okc_moe::tma_2d;
using okc_moe::wg_commit;
using okc_moe::wg_fence;
using okc_moe::wg_wait;
using okc_moe::wgmma_rs;

constexpr int BOX_ROWS = 32;  // TMA box: 32 routes x 64 bf16 = 4096 B
constexpr int NMAX = 256;     // routes per tile
// wgmma N widths compiled per kernel, as bitmasks over N = 32 * (bit + 1): a unit runs with the smallest compiled
// N >= its routes (the widest, 256, is always set). Few code paths let ptxas keep the wgmma pipeline (otherwise
// C7512 "insufficient register resources" serializes it).
constexpr int GEMM_NB_SET = 0xA4;  // two-launch GEMMs: N = 96, 192, 256
constexpr int HOT_NB_SET = 0xA8;   // fused kernel, hot units: N = 128, 192, 256
constexpr int GEMM_STAGES = 4;     // ring depth of the two-launch GEMMs (their staged epilogue shares the 227 KB)
constexpr int FUSED_STAGES = 6;    // ring depth of the fused kernel

// One 128-row record's k16 steps for this lane: code words wv (steps 0..3) and their scale bytes sv -> A fragments.
WGDEV void dequant_record(const uint4& wv, const uint2& sv, uint32_t (&a)[4][4]) {
  uint32_t sa0, sb0, sa1, sb1;
  scales4(sv.x, sa0, sb0);
  scales4(sv.y, sa1, sb1);
  dequant<0>(wv.x, sa0, sb0, a[0]);
  dequant<1>(wv.y, sa0, sb0, a[1]);
  dequant<0>(wv.z, sa1, sb1, a[2]);
  dequant<1>(wv.w, sa1, sb1, a[3]);
}
// Pins registers (all elements of an array) so that ptxas keeps them live across the wgmma groups reading them.
WGDEV void keep_all(uint32_t& x) { keep_u(x); }
WGDEV void keep_all(float& x) { keep_f(x); }
template <typename T, int N> WGDEV void keep_all(T (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) keep_all(a[i]);
}

// Loads of a predecessor kernel's output after pdl_wait() are asm volatile so that they cannot be hoisted above the
// wait (plain loads through const __restrict__ pointers can be, as non-coherent read-only loads).
WGDEV int ld_after(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
WGDEV float ld_afterf(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
WGDEV uint4 ld_after4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)
               : "memory");
  return v;
}
// This CTA's unit of static wave k.
WGDEV int wave_unit(int k) { return k * (int)gridDim.x + (int)blockIdx.x; }

WGDEV uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
WGDEV uint32_t mbar_poll(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok;
}
// Waits for the phase of an mbarrier; the first poll is peeled for the common case of a completed phase.
WGDEV void mbar_wait(uint32_t a, uint32_t parity) {
  if (mbar_poll(a, parity)) return;
  while (true) {
    if (mbar_poll(a, parity)) return;
  }
}
// Shared -> global TMA tensor store (bulk-group completion).
WGDEV void tma_store_2d(const Tmap* map, uint32_t src, int x, int y) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(map), "r"(src),
               "r"(x), "r"(y) : "memory");
}
WGDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
WGDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
WGDEV void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
// Orders this thread's generic-proxy accesses to shared memory before later async-proxy (TMA) accesses.
WGDEV void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
WGDEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
WGDEV void stsm4t(uint32_t a, const uint32_t* v) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v[0]),
               "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
}
WGDEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
WGDEV uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
// The mma.sync path of the narrow cold units (run_unit_cold2m).
WGDEV void ldsm_x4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
WGDEV void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Inclusive prefix sum over the 32 lanes of a warp.
WGDEV int warp_scan(int v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += t;
  }
  return v;
}
// Position of this lane's value in the warp's values sorted descending (ties by lane).
WGDEV int warp_rank_desc(int part, int lane) {
  int rank = 0;
#pragma unroll
  for (int q = 0; q < 32; ++q) {
    const int pq = __shfl_sync(0xffffffffu, part, q);
    rank += (pq > part || (pq == part && q < lane)) ? 1 : 0;
  }
  return rank;
}

// ---------------------------------------------------------------------------------------
// Multi-CTA routing (moe_pf_route): a counting sort over CTAs of RCH routes. route_count_kernel adds each CTA's
// per-expert counts to scr[0..32); route_scatter_kernel takes the offsets from them, reserves each CTA's slots per
// expert from scr[32..64) and places its routes (the order inside an expert is arbitrary). The last CTA to finish
// (scr[64] counts them) zeroes scr, so it stays zero between calls.
constexpr int RCH = 4096;
constexpr int ROUTE_SCR_INTS = 2 * LOCAL + 1;
WGDEV void route_chunk_counts(const int* __restrict__ ids, int n, int ls, int* cnt) {
  const int tid = threadIdx.x, lane = tid & 31, base = blockIdx.x * RCH;
  for (int i = base + tid; i < base + RCH; i += 1024) {
    const int e = i < n ? ld_after(ids + i) - ls : -1;
    const bool loc = e >= 0 && e < LOCAL;
    const unsigned grp = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (loc && lane == __ffs(grp) - 1) atomicAdd(&cnt[e], __popc(grp));
  }
}
__global__ void __launch_bounds__(1024) route_count_kernel(const int* __restrict__ ids, int n,
                                                           const int* __restrict__ local_start, int* __restrict__ scr) {
  __shared__ int cnt[LOCAL];
  const int tid = threadIdx.x;
  pdl_wait();
  pdl_trigger();
  if (tid < LOCAL) cnt[tid] = 0;
  __syncthreads();
  route_chunk_counts(ids, n, local_start[0], cnt);
  __syncthreads();
  if (tid < LOCAL && cnt[tid]) atomicAdd(&scr[tid], cnt[tid]);
}
__global__ void __launch_bounds__(1024) route_scatter_kernel(const int* __restrict__ ids, int n,
                                                             const int* __restrict__ local_start,
                                                             int* __restrict__ info, int* __restrict__ route_tok,
                                                             int* __restrict__ pos_of, int* __restrict__ scr) {
  __shared__ int cnt[LOCAL], fill[LOCAL];
  const int tid = threadIdx.x, lane = tid & 31, base = blockIdx.x * RCH;
  pdl_wait();
  pdl_trigger();
  const int ls = local_start[0];
  if (tid < LOCAL) cnt[tid] = 0;
  __syncthreads();
  route_chunk_counts(ids, n, ls, cnt);
  __syncthreads();
  if (tid < 32) {
    const int c = ld_after(&scr[tid]);
    const int incl = warp_scan(c, tid);
    if (blockIdx.x == 0) {
      info[tid] = c;
      info[32 + tid] = incl - c;
    }
    fill[tid] = incl - c + (cnt[tid] ? atomicAdd(&scr[LOCAL + tid], cnt[tid]) : 0);
  }
  __syncthreads();
  for (int i = base + tid; i < base + RCH; i += 1024) {
    const int e = i < n ? ld_after(ids + i) - ls : -1;
    const bool loc = e >= 0 && e < LOCAL;
    const unsigned grp = __match_any_sync(0xffffffffu, loc ? e : -1);
    const int leader = __ffs(grp) - 1;
    int pbase = 0;
    if (loc && lane == leader) pbase = atomicAdd(&fill[e], __popc(grp));
    pbase = __shfl_sync(0xffffffffu, pbase, leader);
    if (i < n) {
      int p = -1;
      if (loc) {
        p = pbase + __popc(grp & ((1u << lane) - 1u));
        route_tok[p] = i / TOPK;
      }
      pos_of[i] = p;
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&scr[2 * LOCAL], 1) == (int)gridDim.x - 1) {
      __threadfence();
      for (int k = 0; k < ROUTE_SCR_INTS; ++k) scr[k] = 0;
    }
  }
}

// xs[pos] = bf16(rms(x) * w1) of the token's row, one CTA of 256 threads per token.
__global__ void __launch_bounds__(256) norm_gather_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const float* __restrict__ w1, float eps,
                                                          const int* __restrict__ pos_of,
                                                          __nv_bfloat16* __restrict__ xs) {
  __shared__ float red[8];
  const int tok = blockIdx.x, tid = threadIdx.x;
  pdl_wait();
  pdl_trigger();
  const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)tok * KDIM);
  uint4 v[2] = {ld_after4(row + tid), ld_after4(row + tid + 256)};
  int pos[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) pos[s] = ld_after(pos_of + tok * TOPK + s);
  float ss = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot += red[w];
  const float r = rsqrtf(tot / KDIM + eps);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c0 = (tid + 256 * h) * 8;
    const float4 wa = *reinterpret_cast<const float4*>(w1 + c0);
    const float4 wb = *reinterpret_cast<const float4*>(w1 + c0 + 4);
    const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      p[i] = __floats2bfloat162_rn(f.x * r * ww[2 * i], f.y * r * ww[2 * i + 1]);
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] >= 0) {
      uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)pos[s] * KDIM);
      dst[tid] = v[0];
      dst[tid + 256] = v[1];
    }
  }
}

// ---------------------------------------------------------------------------------------
// The grouped GEMM kernels. 384 threads: warps 0-7 are the 2 consumer warpgroups, warps 8-11 the producer warpgroup
// (only warp 8, lane 0 issues copies).

// Shared memory of a ring of STAGES one-record stages: the route-tile (B) stages, the weight records, then the
// STAGES full barriers followed by the STAGES empty barriers.
template <int STAGES>
struct Smem {
  static constexpr int B_STAGE = NMAX * 128;
  static constexpr int W_STAGE = REC;
  static constexpr int W_OFF = STAGES * B_STAGE;
  static constexpr int BAR_OFF = W_OFF + STAGES * W_STAGE;
  static constexpr int BYTES = BAR_OFF + 2 * STAGES * 8 + 1024;  // + alignment slack
};

// Staged epilogue of the two-launch GEMMs: per warpgroup a [routes][row bytes] bf16 buffer, 1024-aligned, in the
// output tensor map's swizzle (mode 1: 32 features, 64B swizzle; mode 2: 64 features, 128B swizzle).
template <int MODE> constexpr int stg_rowb() { return MODE == 1 ? 64 : 128; }
template <int MODE> constexpr int stg_bytes() { return 1024 + 2 * NMAX * stg_rowb<MODE>(); }

// Direct epilogue of one 128-row record. wgmma D layout: ac[4 jn + q] is row g, ac[4 jn + 2 + q] row g + 8 of route
// column 8 jn + 2 t + q. Mode 1 stores silu(gate) * up of the interleaved rows, mode 2 stores y.
template <int MODE, int N>
WGDEV void store_record(const float* ac, int rec, int wg, int w, int g, int t, float gsv, int rowbase, int nv,
                        __nv_bfloat16* __restrict__ out, int mode_rt) {
#pragma unroll
  for (int jn = 0; jn < N / 8; ++jn) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int col = 8 * jn + 2 * t + q;
      if (col < nv) {
        const __nv_bfloat16 v0 = marlin_output(ac[4 * jn + q], gsv);
        const __nv_bfloat16 v1 = marlin_output(ac[4 * jn + 2 + q], gsv);
        __nv_bfloat16* orow = out + (size_t)(rowbase + col) * KDIM;
        if ((MODE ? MODE : mode_rt) == 1) {
          const int f = 64 * rec + 32 * wg + 8 * w + g;
          const float gate = __bfloat162float(v0), up = __bfloat162float(v1);
          orow[f] = __float2bfloat16(gate / (1.f + __expf(-gate)) * up);
        } else {
          const int r = 128 * rec + 64 * wg + 16 * w + g;
          orow[r] = v0;
          orow[r + 8] = v1;
        }
      }
    }
  }
}
// Epilogue of a unit of MB records (accumulators acc[MB * N / 2]) of the fused kernel; the mode is mode_rt.
template <int N, int MB>
WGDEV void unit_store(const float* acc, int wg, int w, int g, int t, int e, int fb, int rowbase, int nv,
                      const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int mode_rt) {
  const float gsv = gs[e];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb)
    store_record<0, N>(acc + mb * (N / 2), fb * MB + mb, wg, w, g, t, gsv, rowbase, nv, out, mode_rt);
}

// One unit: MB 128-row records x N routes, K = 4096. Each consumer warpgroup owns an m64 block of every record;
// warp w of warpgroup wg owns 16-row tile 4 * wg + w. MODE 1 / 2 (two-launch GEMMs): the mode is static and the
// epilogue goes through a staged TMA store (stg: this warpgroup's staging buffer, otm: the output's tensor map).
// MODE 0 (fused kernel): the mode is mode_rt and the epilogue stores directly. The weight records of stage s are at
// sbase + w_off + s * w_stage, its route tile at sbase + s * b_stage; the barriers at sbase + bar_off.
template <int MODE, int N, int MB>
WGDEV void run_unit(uint32_t sbase, int w_off, int w_stage, int bar_off, int b_stage, int stages, int& stage,
                    uint32_t& phase, int warp, int lane, int e, int fb, int rowbase, int nv,
                    const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int mode_rt = 0,
                    uint32_t stg = 0, const Tmap* otm = nullptr) {
  constexpr bool STG = MODE != 0;
  const int wg = warp >> 2, w = warp & 3, j = warp;
  const int g = lane >> 2, t = lane & 3;
  constexpr int R = N / 2;
  static_assert(MB * R <= 128, "accumulators");
  float acc[MB * R];
#pragma unroll
  for (int i = 0; i < MB * R; ++i) acc[i] = 0.f;
  // PD k64 stages in flight per warpgroup: dequantize stage c while the wgmma groups of stages c-PD+1 .. c-1 run;
  // wait_group PD-1 then frees the A registers and the shared memory of stage c-PD+1. The 2-record units of the
  // fused kernel (A registers: 32 per thread per stage) run with depth 1.
  constexpr int PD = MB == 2 ? 1 : 2;
  static_assert(NCHUNK % PD == 0, "pipeline depth must divide the chunk count");
  // Per-lane shared addresses at stage 0; a stage adds stage * w_stage (codes, scales), or its B tile offset to
  // the wgmma descriptor.
  const uint32_t wl = sbase + w_off + j * 512 + lane * 16;
  const uint32_t sl = sbase + w_off + 4096 + j * 64 + g * 8;
  const uint32_t full0 = sbase + bar_off, empty0 = sbase + bar_off + stages * 8;
  const uint64_t d0 = desc_sw128(sbase);
  uint32_t a[PD][MB][4][4];
  int held[PD];
#pragma unroll
  for (int k = 0; k < PD; ++k) {
    held[k] = 0;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb)
#pragma unroll
      for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int q = 0; q < 4; ++q) a[k][mb][st][q] = 0u;
  }
  for (int c0 = 0; c0 < NCHUNK; c0 += PD) {
#pragma unroll
    for (int k = 0; k < PD; ++k) {
      mbar_wait(full0 + stage * 8, phase);
      const uint32_t so = stage * w_stage;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 wv = lds128(wl + so + mb * REC);
        const uint2 sv = lds64(sl + so + mb * REC);
        dequant_record(wv, sv, a[k][mb]);
      }
      wg_fence();
      const uint64_t db = d0 + (uint64_t)((stage * b_stage) >> 4);
#pragma unroll
      for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int mb = 0; mb < MB; ++mb)
          wgmma_rs<N>(acc + mb * R, a[k][mb][st], db + 2 * st, (c0 + k == 0 && st == 0) ? 0 : 1);
      wg_commit();
      wg_wait<PD - 1>();
      const int kf = (k + 1) % PD;  // the buffer (and stage) of chunk c - PD + 1, now free
      keep_all(a[kf]);
      held[k] = stage;
      if (c0 + k >= PD - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + held[kf] * 8);
      }
      if (++stage == stages) { stage = 0; phase ^= 1u; }
    }
  }
  wg_wait<0>();
  keep_all(a);
  keep_all(acc);
  __syncwarp();
  if (lane == 0) {
    // The stages of the last PD - 1 chunks are still held.
#pragma unroll
    for (int k = 1; k < PD; ++k) mbar_arrive(empty0 + held[k] * 8);
  }
  const float gsv = gs[e];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const float* ac = acc + mb * R;
    const int rec = fb * MB + mb;
    if constexpr (STG) {
      // Staged epilogue: the warpgroup's bf16 tile goes to its staging buffer (stg: [routes][RB bytes], the TMA
      // 64B / 128B swizzle), then the full 32-route boxes leave as TMA tensor stores (one thread, asynchronous) and
      // the last partial box's rows as 16-byte stores by the warpgroup.
      static_assert(MB == 1 && (MODE == 1 || MODE == 2), "staged epilogue");
      constexpr int RB = stg_rowb<MODE>(), CH = RB / 16;
      const int bar = 6 + wg, wt = w * 32 + lane;
      if (wt == 0) bulk_wait_read0();  // its earlier tensor stores have read the buffer
      asm volatile("bar.sync %0, 128;" ::"r"(bar) : "memory");
      auto soff = [](int c, int b) {  // byte b of route row c, swizzled
        const int sw = MODE == 1 ? (c >> 1) & 3 : c & 7;
        return c * RB + ((((b >> 4) ^ sw) << 4) | (b & 15));
      };
      // stmatrix .trans: a lane's bf16x2 (feature row g, routes 2t, 2t + 1) of four 8x8 blocks; lane l addresses
      // row l % 8 of block l / 8, which after the transpose is one route's 8 features (16 bytes).
      auto pk = [](float lo, float hi) {
        __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<uint32_t*>(&h);
      };
      const int m = lane >> 3, r8 = lane & 7;
      if constexpr (MODE == 1) {
        auto sg = [&](float gt, float up) {
          gt = __bfloat162float(marlin_output(gt, gsv));
          up = __bfloat162float(marlin_output(up, gsv));
          return gt / (1.f + __expf(-gt)) * up;
        };
#pragma unroll
        for (int jn = 0; jn < N / 8; jn += 4) {
          uint32_t v[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float* p = ac + 4 * (jn + k);
            v[k] = pk(sg(p[0], p[2]), sg(p[1], p[3]));
          }
          stsm4t(stg + soff(8 * (jn + m) + r8, 16 * w), v);
        }
      } else {
#pragma unroll
        for (int jn = 0; jn < N / 8; jn += 2) {
          uint32_t v[4];
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const float* p = ac + 4 * (jn + k);
            v[2 * k] = pk(__bfloat162float(marlin_output(p[0], gsv)),
                          __bfloat162float(marlin_output(p[1], gsv)));
            v[2 * k + 1] = pk(__bfloat162float(marlin_output(p[2], gsv)),
                              __bfloat162float(marlin_output(p[3], gsv)));
          }
          stsm4t(stg + soff(8 * (jn + (m >> 1)) + r8, 32 * w + 16 * (m & 1)), v);
        }
      }
      fence_proxy_async_smem();
      asm volatile("bar.sync %0, 128;" ::"r"(bar) : "memory");
      const int foff = MODE == 1 ? 64 * rec + 32 * wg : 128 * rec + 64 * wg;
      const int nfull = nv > 0 ? nv / BOX_ROWS : 0;
      if (wt == 0 && nfull > 0) {
        for (int k = 0; k < nfull; ++k) tma_store_2d(otm, stg + k * BOX_ROWS * RB, foff, rowbase + k * BOX_ROWS);
        bulk_commit();
      }
      for (int i = wt; i < (nv - nfull * BOX_ROWS) * CH; i += 128) {
        const int c = nfull * BOX_ROWS + i / CH, ch = i % CH;
        const uint4 v = lds128(stg + soff(c, 16 * ch));
        *reinterpret_cast<uint4*>(out + (size_t)(rowbase + c) * KDIM + foff + 8 * ch) = v;
      }
      continue;
    }
    store_record<MODE, N>(ac, rec, wg, w, g, t, gsv, rowbase, nv, out, mode_rt);
  }
}

// Cold units (fused kernel) of at most 64 routes take two K chunks per stage. At most 32 routes: the two route boxes
// at +0 / +4096 and the records [record][chunk] at +8192. 33..64 routes: the boxes at +0 / +8192 and the records
// [chunk][record] at +16384, with record 3 in the hot-unit weight slot (w_off / w_stage).
template <int N>
WGDEV void run_unit_cold2(uint32_t sbase, int b_stage, int bar_off, int stages, int& stage, uint32_t& phase,
                          int warp, int lane, int e, int fb, int rowbase, int nv, const float* __restrict__ gs,
                          __nv_bfloat16* __restrict__ out, int mode_rt, int w_off = 0, int w_stage = 0) {
  constexpr int MB = 2, R = N / 2;
  static_assert(N == 8 || N == 16 || N == 32 || N == 48 || N == 64, "one or two route boxes per chunk");
  constexpr int KB = N <= BOX_ROWS ? BOX_ROWS * 128 : 2 * BOX_ROWS * 128;
  const int wg = warp >> 2, w = warp & 3, j = warp;
  const int g = lane >> 2, t = lane & 3;
  float acc[MB * R];
#pragma unroll
  for (int i = 0; i < MB * R; ++i) acc[i] = 0.f;
  const uint32_t wl = sbase + 2 * KB + j * 512 + lane * 16;
  const uint32_t sl = sbase + 2 * KB + 4096 + j * 64 + g * 8;
  const uint32_t wl3 = sbase + w_off + j * 512 + lane * 16, sl3 = sbase + w_off + 4096 + j * 64 + g * 8;
  const uint32_t full0 = sbase + bar_off, empty0 = sbase + bar_off + stages * 8;
  const uint64_t d0 = desc_sw128(sbase);
  uint32_t a[2][MB][4][4];
  for (int c = 0; c < NCHUNK; c += 2) {
    mbar_wait(full0 + stage * 8, phase);
    const uint32_t so = stage * b_stage;
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const bool w3 = N > BOX_ROWS && kc == 1 && mb == 1;
        const uint32_t ro = (N > BOX_ROWS ? 2 * kc + mb : 2 * mb + kc) * REC;
        const uint4 wv = lds128(w3 ? wl3 + stage * w_stage : wl + so + ro);
        const uint2 sv = lds64(w3 ? sl3 + stage * w_stage : sl + so + ro);
        dequant_record(wv, sv, a[kc][mb]);
      }
      wg_fence();
      const uint64_t db = d0 + (uint64_t)((so + kc * KB) >> 4);
#pragma unroll
      for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int mb = 0; mb < MB; ++mb)
          wgmma_rs<N>(acc + mb * R, a[kc][mb][st], db + 2 * st, (c + kc == 0 && st == 0) ? 0 : 1);
      wg_commit();
    }
    wg_wait<0>();
    keep_all(a);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + stage * 8);
    if (++stage == stages) { stage = 0; phase ^= 1u; }
  }
  keep_all(acc);
  unit_store<N, MB>(acc, wg, w, g, t, e, fb, rowbase, nv, gs, out, mode_rt);
}

// Narrow cold units (at most 16 routes): both chunks' operands are loaded before their shared slot is released,
// then mma.sync m16n8k16 runs on the dequantized A fragments (same layout as wgmma's) for ceil(nv / 8) n8 tiles.
// The accumulators use the wgmma D layout, so the epilogue is shared.
template <int N>
WGDEV void run_unit_cold2m(uint32_t sbase, int b_stage, int bar_off, int stages, int& stage, uint32_t& phase,
                           int warp, int lane, int e, int fb, int rowbase, int nv, const float* __restrict__ gs,
                           __nv_bfloat16* __restrict__ out, int mode_rt) {
  constexpr int MB = 2, NT = N / 8;
  static_assert(N == 8 || N == 16, "narrow cold routes");
  const int wg = warp >> 2, w = warp & 3, j = warp;
  const int g = lane >> 2, t = lane & 3, ntv = (nv + 7) >> 3;
  float acc[MB * NT * 4];
#pragma unroll
  for (int i = 0; i < MB * NT * 4; ++i) acc[i] = 0.f;
  const uint32_t wl = sbase + 8192 + j * 512 + lane * 16;
  const uint32_t sl = sbase + 8192 + 4096 + j * 64 + g * 8;
  const uint32_t full0 = sbase + bar_off, empty0 = sbase + bar_off + stages * 8;
  // ldmatrix.x4 of n8 tile jn, k16 steps 2p, 2p + 1: lane's matrix q = lane >> 3 is 16-byte k chunk 4p + q of route
  // row 8 jn + (lane & 7); 128-byte swizzle: chunk ^ (row & 7).
  const int lr = lane & 7, lq = lane >> 3;
  for (int c = 0; c < NCHUNK; c += 2) {
    mbar_wait(full0 + stage * 8, phase);
    const uint32_t so = stage * b_stage;
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      uint32_t a[MB][4][4];
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const uint4 wv = lds128(wl + so + (2 * mb + kc) * REC);
        const uint2 sv = lds64(sl + so + (2 * mb + kc) * REC);
        dequant_record(wv, sv, a[mb]);
      }
      const uint32_t bb = sbase + so + kc * BOX_ROWS * 128;
      uint32_t b[NT][2][4];
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
        if (jn < ntv) {
#pragma unroll
          for (int p = 0; p < 2; ++p)
            ldsm_x4(bb + (8 * jn + lr) * 128 + (((4 * p + lq) ^ lr) << 4), b[jn][p]);
        }
      }
      if (kc == 1) {
        fence_proxy_async_smem();
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + stage * 8);
      }
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
        if (jn < ntv) {
#pragma unroll
          for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int mb = 0; mb < MB; ++mb)
              mma16816(acc + (mb * NT + jn) * 4, a[mb][st], b[jn][st >> 1][2 * (st & 1)],
                       b[jn][st >> 1][2 * (st & 1) + 1]);
        }
      }
    }
    if (++stage == stages) { stage = 0; phase ^= 1u; }
  }
  unit_store<N, MB>(acc, wg, w, g, t, e, fb, rowbase, nv, gs, out, mode_rt);
}

// Unit schedule of the two-launch GEMMs: a unit is (expert, route tile, row block fb < FB). Order (longest first, so
// the static round robin ends on short units): every expert's full 256-route tiles as (expert, tile, row block), then
// the partial tiles, largest first. Row blocks vary fastest, so the units running together share one route tile
// and walk the expert's weights, both hot in L2.
struct Sched {  // pre: first unit of each expert's full tiles; off: its first route; pe / pn: partial tiles
  int pre[LOCAL + 1], cnt[LOCAL], off[LOCAL], full[LOCAL], pe[LOCAL], pn[LOCAL];  // cnt: only written
  int npart;
};
// Warp 0 fills s from the routing info (after pdl_wait); the caller syncs the CTA.
template <int FB>
WGDEV void sched_init(Sched& s, const int* __restrict__ info, int lane) {
  const int c = ld_after(info + lane);
  const int full = c / NMAX, part = c - full * NMAX;
  const int incl = warp_scan(full * FB, lane);
  s.pre[lane + 1] = incl;
  if (lane == 0) s.pre[0] = 0;
  const int rank = warp_rank_desc(part, lane);
  if (part > 0) { s.pe[rank] = lane; s.pn[rank] = part; }
  const unsigned pm = __ballot_sync(0xffffffffu, part > 0);
  if (lane == 0) s.npart = __popc(pm);
  s.full[lane] = full;
  s.cnt[lane] = c;
  s.off[lane] = ld_after(info + 32 + lane);
}
template <int FB> WGDEV int sched_units(const Sched& s) { return s.pre[LOCAL] + s.npart * FB; }
template <int FB>
WGDEV void sched_decode(const Sched& s, int u, int& e, int& fb, int& rowbase, int& nv) {
  const int UA = s.pre[LOCAL];
  int tt;
  if (u < UA) {
    e = 0;
    while (s.pre[e + 1] <= u) ++e;
    const int v = u - s.pre[e];
    tt = v / FB;
    fb = v - tt * FB;
    nv = NMAX;
  } else {
    const int v = u - UA;
    const int k = v / FB;
    fb = v - k * FB;
    e = s.pe[k];
    tt = s.full[e];
    nv = s.pn[k];
  }
  rowbase = s.off[e] + tt * NMAX;
}

// Two-launch grouped GEMM with 256-route tiles (mode 1: gate/up, mode 2: down). One CTA per SM; every unit is one
// 128-row record x up to 256 routes, staged through shared memory and written with TMA tensor stores so that the
// warpgroups go on to the next unit's main loop instead of waiting on scattered 2-byte stores. The producer loads
// the route tile with hmap (128-row boxes); tmap (32-row boxes) is only prefetched.
template <int MODE, int STAGES>
__global__ void __launch_bounds__(384, 1)
gemm_kernel(const __grid_constant__ Tmap tmap, const uint8_t* __restrict__ wrec, const float* __restrict__ gs,
            const int* __restrict__ info, __nv_bfloat16* __restrict__ out, const __grid_constant__ Tmap otmap,
            const __grid_constant__ Tmap hmap) {
  using L = Smem<STAGES>;
  constexpr int FB = MODE == 1 ? 64 : 32;  // 128-row records per expert = unit row blocks
  extern __shared__ uint8_t smem_raw[];
  __shared__ Sched sch;
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 256) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(sbase + L::BAR_OFF + s * 8, 1);                // full: the producer's expect_tx arrival
      mbar_init(sbase + L::BAR_OFF + (STAGES + s) * 8, 8);     // empty: one arrival per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmap) : "memory");
  }
  pdl_wait();
  if (warp == 0) sched_init<FB>(sch, info, lane);
  __syncthreads();
  pdl_trigger();
  const int U = sched_units<FB>(sch);
  auto decode = [&](int u, int& e, int& fb, int& rowbase, int& nv) { sched_decode<FB>(sch, u, e, fb, rowbase, nv); };

  int stage = 0;
  uint32_t phase = 0;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8 && lane == 0) {
      for (int k_ = 0, u = wave_unit(0); u < U; u = wave_unit(++k_)) {
        int e, fb, rowbase, nv;
        decode(u, e, fb, rowbase, nv);
        constexpr int HB = 128;  // route-tile box rows (hmap)
        const int nb = (nv + BOX_ROWS - 1) / BOX_ROWS;
        const int nbx = (nb * BOX_ROWS + HB - 1) / HB;
        const uint8_t* src = wrec + (size_t)(e * FB + fb) * NCHUNK * REC;
        for (int c = 0; c < NCHUNK; ++c) {
          const uint32_t full = sbase + L::BAR_OFF + stage * 8;
          mbar_wait(sbase + L::BAR_OFF + (STAGES + stage) * 8, phase ^ 1u);
          fence_proxy_async_smem();  // generic reads of the slot (consumers) -> async-proxy refill below
          mbar_expect_tx(full, REC + nbx * HB * 128);
          bulk_g2s(sbase + L::W_OFF + stage * L::W_STAGE, src + (size_t)c * REC, REC, full);
          for (int i = 0; i < nbx; ++i)
            tma_2d(sbase + stage * L::B_STAGE + i * HB * 128, &hmap, full, c * 64, rowbase + i * HB);
          if (++stage == STAGES) { stage = 0; phase ^= 1u; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");

  static_assert((GEMM_NB_SET >> (NMAX / BOX_ROWS - 1)) & 1, "the widest route tile must be compiled");
  const uint32_t stg = sbase + (L::BAR_OFF + 2 * STAGES * 8 + 1023) / 1024 * 1024 +
                       (warp >> 2) * NMAX * stg_rowb<MODE>();
  for (int k_ = 0, u = wave_unit(0); u < U; u = wave_unit(++k_)) {
    int e, fb, rowbase, nv;
    decode(u, e, fb, rowbase, nv);
    int nbc = (nv + BOX_ROWS - 1) / BOX_ROWS;
    while (!((GEMM_NB_SET >> (nbc - 1)) & 1)) ++nbc;
#define GEMM_CASE(NB) \
  case NB: \
    if constexpr ((GEMM_NB_SET >> (NB - 1)) & 1) \
      run_unit<MODE, NB * BOX_ROWS, 1>(sbase, L::W_OFF, L::W_STAGE, L::BAR_OFF, L::B_STAGE, STAGES, stage, \
                                       phase, warp, lane, e, fb, rowbase, nv, gs, out, 0, stg, &otmap); \
    break;
    switch (nbc) {
      GEMM_CASE(1)
      GEMM_CASE(2)
      GEMM_CASE(3)
      GEMM_CASE(4)
      GEMM_CASE(5)
      GEMM_CASE(6)
      GEMM_CASE(7)
      GEMM_CASE(8)
      default: break;
    }
#undef GEMM_CASE
  }
  // The output's bulk copies complete before the CTA exits.
  if ((warp & 3) == 0) bulk_wait0();
}

// ---------------------------------------------------------------------------------------
// Fused gate/up + down (moe_kernel_h, moe_pf_moe2): one persistent launch of the same CTA layout runs all gate/up
// units (u < U1, mode 1) and then all down units (mode 2), round robin, so the down GEMM starts on each SM as soon
// as that SM runs out of gate/up units instead of after the slowest gate/up CTA. A down unit (expert e, route tile
// tt) reads inter rows that every gate/up row block of (e, tt) writes: the consumers count finished gate/up units
// in sync[e * MAXT + tt] (release, after a generic-to-async proxy fence), and the producer acquires the count (then
// fences toward its TMA reads) before loading the unit. Every CTA runs its units in order and every gate/up unit
// precedes every down unit, so with all CTAs resident (grid = SMs, one CTA each) a waited-on unit never waits
// itself. The last CTA to finish zeroes sync (sync[LOCAL * MAXT] counts finished CTAs; the slot after it is
// spare), so sync stays zero between calls. Needs every expert's routes <= MAXT * 256.
//
// The tile height follows the tile's routes. Hot tiles (more than COLD_ROUTES routes: every full 256-route tile
// and large remainders) run 128-row units (one record, wgmma N from HOT_NB_SET), which are compute-bound. Cold
// tiles (at most COLD_ROUTES routes: the many lightly routed experts of a skewed routing) run 256-row units (two
// records, N 8 .. 96), whose cost is the weight stream: the two records share one route tile and one barrier
// round. A cold stage keeps its route tile at the stage's B offset and its two records at + COLD_WOFF, inside the
// stage's 32 KB route-tile region. Units per tile: gate/up 64 (hot) / 32 (cold), down 32 / 16.
constexpr int MAXT = 32;  // route tiles per expert the sync counters cover
constexpr int SYNC_INTS = LOCAL * MAXT + 2;
constexpr int COLD_ROUTES = 96;
constexpr int COLD_WOFF = 12288;

WGDEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Out of line (it only runs on the failure path, and an inlined trap would change the kernel's register allocation).
__device__ __noinline__ void trap_now() { __trap(); }
// Spin until *p >= target, then order the caller's later TMA reads after it. A wait of more than 2 s means a
// gate/up unit never signalled (lost or hung CTA); continuing would read stale data, so the kernel records err = 2
// and traps (the launch then fails with a device-side assert error).
WGDEV void wait_count(const int* p, int target, int* err) {
  if (ld_acquire(p) < target) {
    const uint64_t t0 = global_ns();
    while (ld_acquire(p) < target) {
      __nanosleep(128);
      if (global_ns() - t0 > 2000000000ull) { atomicExch(err, 2); trap_now(); break; }
    }
  }
  fence_proxy_async_global();
}

struct SchedH {  // as Sched, plus ppre: first unit of each partial tile; cnt, uhot: only written
  int pre[LOCAL + 1], cnt[LOCAL], off[LOCAL], full[LOCAL], pe[LOCAL], pn[LOCAL], ppre[LOCAL + 1];
  int npart, uhot;
};
// Warp 0 fills s (FBH / FBC row-block units per hot / cold tile of this GEMM); the caller syncs the CTA.
// Order: full tiles (expert, tile, row block), then partial tiles by routes, largest first.
template <int FBH, int FBC>
WGDEV void schedh_init(SchedH& s, const int* __restrict__ info, int lane) {
  const int c = ld_after(info + lane);
  const int full = c / NMAX, part = c - full * NMAX;
  const int incl = warp_scan(full * FBH, lane);
  s.pre[lane + 1] = incl;
  if (lane == 0) s.pre[0] = 0;
  const int rank = warp_rank_desc(part, lane);
  if (part > 0) { s.pe[rank] = lane; s.pn[rank] = part; }
  const int np = __popc(__ballot_sync(0xffffffffu, part > 0));
  __syncwarp();
  const bool hotp = lane < np && s.pn[lane] > COLD_ROUTES;
  const int nhp = __popc(__ballot_sync(0xffffffffu, hotp));
  const int pin = warp_scan(lane < np ? (hotp ? FBH : FBC) : 0, lane);
  s.ppre[lane + 1] = pin;
  const int ua = __shfl_sync(0xffffffffu, incl, 31), uh = __shfl_sync(0xffffffffu, pin, (nhp + 31) & 31);
  if (lane == 0) { s.ppre[0] = 0; s.npart = np; s.uhot = ua + (nhp > 0 ? uh : 0); }
  s.full[lane] = full;
  s.cnt[lane] = c;
  s.off[lane] = ld_after(info + 32 + lane);
}
WGDEV int schedh_units(const SchedH& s) { return s.pre[LOCAL] + s.ppre[s.npart]; }
template <int FBH>
WGDEV void schedh_decode(const SchedH& s, int u, int& e, int& fb, int& rowbase, int& nv, int& mb) {
  const int UA = s.pre[LOCAL];
  int tt;
  if (u < UA) {
    e = 0;
    while (s.pre[e + 1] <= u) ++e;
    const int v = u - s.pre[e];
    tt = v / FBH;
    fb = v - tt * FBH;
    nv = NMAX;
    mb = 1;
  } else {
    const int v = u - UA;
    int k = 0;
    while (s.ppre[k + 1] <= v) ++k;
    fb = v - s.ppre[k];
    e = s.pe[k];
    tt = s.full[e];
    nv = s.pn[k];
    mb = nv > COLD_ROUTES ? 1 : 2;
  }
  rowbase = s.off[e] + tt * NMAX;
}

// to1 / to2 are unused (they keep the parameter layout of the compiled kernel).
template <int STAGES>
__global__ void __launch_bounds__(384, 1)
moe_kernel_h(const __grid_constant__ Tmap tm1, const __grid_constant__ Tmap tm2, const uint8_t* __restrict__ w1,
             const uint8_t* __restrict__ w2, const float* __restrict__ gs1, const float* __restrict__ gs2,
             const int* __restrict__ info, __nv_bfloat16* inter, __nv_bfloat16* y, int* sync, int* err,
             const __grid_constant__ Tmap to1, const __grid_constant__ Tmap to2, const __grid_constant__ Tmap th1,
             const __grid_constant__ Tmap th2) {
  using L = Smem<STAGES>;
  static_assert(COLD_WOFF + 2 * REC <= L::B_STAGE && COLD_ROUTES <= 96 && COLD_ROUTES * 128 <= COLD_WOFF, "cold stage");
  static_assert((HOT_NB_SET >> (NMAX / BOX_ROWS - 1)) & 1, "the widest route tile must be compiled");
  extern __shared__ uint8_t smem_raw[];
  __shared__ SchedH sch1, sch2;
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 256) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(sbase + L::BAR_OFF + s * 8, 1);
      mbar_init(sbase + L::BAR_OFF + (STAGES + s) * 8, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tm1) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tm2) : "memory");
  }
  pdl_wait();
  if (warp == 0) schedh_init<64, 32>(sch1, info, lane);
  if (warp == 1) schedh_init<32, 16>(sch2, info, lane);
  __syncthreads();
  pdl_trigger();
  const int U1 = schedh_units(sch1), U = U1 + schedh_units(sch2);
  auto decode = [&](int u, int& mode, int& e, int& fb, int& rowbase, int& nv, int& tt, int& mb) {
    mode = u < U1 ? 1 : 2;
    const int g = u < U1 ? u : u - U1;
    if (mode == 1) schedh_decode<64>(sch1, g, e, fb, rowbase, nv, mb);
    else schedh_decode<32>(sch2, g, e, fb, rowbase, nv, mb);
    tt = (rowbase - sch1.off[e]) >> 8;
  };

  int stage = 0;
  uint32_t phase = 0;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8 && lane == 0) {
      for (int k_ = 0, u = wave_unit(0); u < U; u = wave_unit(++k_)) {
        int mode, e, fb, rowbase, nv, tt, mb;
        decode(u, mode, e, fb, rowbase, nv, tt, mb);
        const int nb = (nv + BOX_ROWS - 1) / BOX_ROWS;
        const int fbw = fb * mb;  // first 128-row record of the unit
        const uint8_t* src = mode == 1 ? w1 + (size_t)(e * 64 + fbw) * NCHUNK * REC
                                       : w2 + (size_t)(e * 32 + fbw) * NCHUNK * REC;
        const Tmap* tm = mode == 1 ? &tm1 : &tm2;
        if (mode == 2) wait_count(sync + e * MAXT + tt, 64 / mb, err);  // the tile's 64 gate/up records
        if (mb == 2 && nb == 2) {
          for (int c = 0; c < NCHUNK; c += 2) {
            const uint32_t full = sbase + L::BAR_OFF + stage * 8;
            mbar_wait(sbase + L::BAR_OFF + (STAGES + stage) * 8, phase ^ 1u);
            fence_proxy_async_smem();  // generic reads of the slot (consumers) -> async-proxy refill below
            mbar_expect_tx(full, 2 * (2 * REC + 2 * BOX_ROWS * 128));
            const uint32_t sb = sbase + stage * L::B_STAGE;
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                const int r = 2 * kc + i;
                const uint32_t dst = r == 3 ? sbase + L::W_OFF + stage * L::W_STAGE : sb + 16384 + r * REC;
                bulk_g2s(dst, src + ((size_t)i * NCHUNK + c + kc) * REC, REC, full);
              }
#pragma unroll
              for (int b = 0; b < 2; ++b)
                tma_2d(sb + kc * 8192 + b * 4096, tm, full, (c + kc) * 64, rowbase + b * 32);
            }
            if (++stage == STAGES) { stage = 0; phase ^= 1u; }
          }
        } else if (mb == 2 && nb == 1) {
          // Each record's adjacent chunks share a single bulk copy.
          for (int c = 0; c < NCHUNK; c += 2) {
            const uint32_t full = sbase + L::BAR_OFF + stage * 8;
            mbar_wait(sbase + L::BAR_OFF + (STAGES + stage) * 8, phase ^ 1u);
            fence_proxy_async_smem();
            mbar_expect_tx(full, 2 * (2 * REC + BOX_ROWS * 128));
            const uint32_t sb = sbase + stage * L::B_STAGE;
#pragma unroll
            for (int i = 0; i < 2; ++i)
              bulk_g2s(sb + 8192 + 2 * i * REC, src + ((size_t)i * NCHUNK + c) * REC, 2 * REC, full);
#pragma unroll
            for (int kc = 0; kc < 2; ++kc)
              tma_2d(sb + kc * BOX_ROWS * 128, tm, full, (c + kc) * 64, rowbase);
            if (++stage == STAGES) { stage = 0; phase ^= 1u; }
          }
        } else {
          // Hot units load the route tile in boxes of 64 rows (maps th1 / th2; rows past the tile are other routes'
          // or zero fill, read only by discarded accumulator columns): fewer TMA issues per chunk.
          const int hb = mb == 1 ? 64 : BOX_ROWS;
          const int nbx = (nb * BOX_ROWS + hb - 1) / hb;
          const Tmap* tmx = hb == BOX_ROWS ? tm : (mode == 1 ? &th1 : &th2);
          for (int c = 0; c < NCHUNK; ++c) {
            const uint32_t full = sbase + L::BAR_OFF + stage * 8;
            mbar_wait(sbase + L::BAR_OFF + (STAGES + stage) * 8, phase ^ 1u);
            fence_proxy_async_smem();
            mbar_expect_tx(full, mb * REC + nbx * hb * 128);
            const uint32_t wdst = mb == 1 ? sbase + L::W_OFF + stage * L::W_STAGE
                                          : sbase + stage * L::B_STAGE + COLD_WOFF;
            for (int i = 0; i < mb; ++i) bulk_g2s(wdst + i * REC, src + ((size_t)i * NCHUNK + c) * REC, REC, full);
            for (int i = 0; i < nbx; ++i)
              tma_2d(sbase + stage * L::B_STAGE + i * hb * 128, tmx, full, c * 64, rowbase + i * hb);
            if (++stage == STAGES) { stage = 0; phase ^= 1u; }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");

  for (int k_ = 0;; ++k_) {
    const int u = wave_unit(k_);
    if (u >= U) break;
    int mode, e, fb, rowbase, nv, tt, mb;
    decode(u, mode, e, fb, rowbase, nv, tt, mb);
    int nbc = (nv + BOX_ROWS - 1) / BOX_ROWS;
    const float* gs = mode == 1 ? gs1 : gs2;
    __nv_bfloat16* out = mode == 1 ? inter : y;
    if (mb == 1) {
      while (!((HOT_NB_SET >> (nbc - 1)) & 1)) ++nbc;
#define HOT_CASE(NB) \
  case NB: \
    if constexpr ((HOT_NB_SET >> (NB - 1)) & 1) \
      run_unit<0, NB * BOX_ROWS, 1>(sbase, L::W_OFF, L::W_STAGE, L::BAR_OFF, L::B_STAGE, STAGES, stage, \
                                    phase, warp, lane, e, fb, rowbase, nv, gs, out, mode); \
    break;
      switch (nbc) {
        HOT_CASE(1)
        HOT_CASE(2)
        HOT_CASE(3)
        HOT_CASE(4)
        HOT_CASE(5)
        HOT_CASE(6)
        HOT_CASE(7)
        HOT_CASE(8)
        default: break;
      }
#undef HOT_CASE
    } else if (nbc == 2) {
      if (nv <= 48)
        run_unit_cold2<48>(sbase, L::B_STAGE, L::BAR_OFF, STAGES, stage, phase, warp, lane, e, fb, rowbase, nv, gs,
                           out, mode, L::W_OFF, L::W_STAGE);
      else
        run_unit_cold2<64>(sbase, L::B_STAGE, L::BAR_OFF, STAGES, stage, phase, warp, lane, e, fb, rowbase, nv, gs,
                           out, mode, L::W_OFF, L::W_STAGE);
    } else if (nbc == 1) {
      if (nv <= 8)
        run_unit_cold2m<8>(sbase, L::B_STAGE, L::BAR_OFF, STAGES, stage, phase, warp, lane, e, fb, rowbase, nv, gs,
                           out, mode);
      else if (nv <= 16)
        run_unit_cold2m<16>(sbase, L::B_STAGE, L::BAR_OFF, STAGES, stage, phase, warp, lane, e, fb, rowbase, nv, gs,
                            out, mode);
      else
        run_unit_cold2<BOX_ROWS>(sbase, L::B_STAGE, L::BAR_OFF, STAGES, stage, phase, warp, lane, e, fb, rowbase, nv,
                                 gs, out, mode);
    } else {
      // Units of 1 and 2 route boxes took the branches above, so cases 1 and 2 are never taken.
#define COLD_CASE(NB) \
  case NB: \
    run_unit<0, NB * BOX_ROWS, 2>(sbase, COLD_WOFF, L::B_STAGE, L::BAR_OFF, L::B_STAGE, STAGES, stage, phase, \
                                  warp, lane, e, fb, rowbase, nv, gs, out, mode); \
    break;
      switch (nbc) {
        COLD_CASE(1)
        COLD_CASE(2)
        COLD_CASE(3)
        default: break;
      }
#undef COLD_CASE
    }
    if (mode == 1) {
      // This unit's inter stores (generic proxy) before the count that releases them to TMA readers.
      fence_proxy_async_global();
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (tid == 0) {
        __threadfence();
        atomicAdd(sync + e * MAXT + tt, 1);
      }
    }
  }
  __shared__ int last;
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(sync + LOCAL * MAXT, 1) == (int)gridDim.x - 1;
    if (last) __threadfence();
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (last)
    for (int i = tid; i < SYNC_INTS; i += 256) sync[i] = 0;
}

// out[t] = sum over t's local routes of topk_w * rms(y * w1), bf16 (y * w1 stays FP32, as the stock fused post-expert
// norm). One CTA of 256 threads per token, 16 elements per thread; the rows are read twice (sums of squares, then
// the sum; the second read hits L1/L2) so registers stay low and many CTAs share an SM.
WGDEV void load16(const __nv_bfloat16* row, int tid, const float* wv, float* v) {
  const uint4* r = reinterpret_cast<const uint4*>(row);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 u = ld_after4(r + tid + 256 * h);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      v[8 * h + 2 * i] = f.x * wv[8 * h + 2 * i];
      v[8 * h + 2 * i + 1] = f.y * wv[8 * h + 2 * i + 1];
    }
  }
}

__global__ void __launch_bounds__(256) combine_kernel(const __nv_bfloat16* __restrict__ y,
                                                      const int* __restrict__ pos_of,
                                                      const float* __restrict__ tw,
                                                      const float* __restrict__ w1, float eps,
                                                      __nv_bfloat16* __restrict__ out) {
  __shared__ float red[TOPK][8];
  __shared__ float scale[TOPK];
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float wv[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 a = *reinterpret_cast<const float4*>(w1 + (tid + 256 * h) * 8);
    const float4 b = *reinterpret_cast<const float4*>(w1 + (tid + 256 * h) * 8 + 4);
    wv[8 * h + 0] = a.x; wv[8 * h + 1] = a.y; wv[8 * h + 2] = a.z; wv[8 * h + 3] = a.w;
    wv[8 * h + 4] = b.x; wv[8 * h + 5] = b.y; wv[8 * h + 6] = b.z; wv[8 * h + 7] = b.w;
  }
  pdl_wait();
  pdl_trigger();
  int pos[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) pos[s] = ld_after(pos_of + tok * TOPK + s);
  float v[16];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float ss = 0.f;
    if (pos[s] >= 0) {
      load16(y + (size_t)pos[s] * KDIM, tid, wv, v);
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ss += red[tid][w];
    scale[tid] = ld_after(pos_of + tok * TOPK + tid) >= 0 ? ld_afterf(tw + tok * TOPK + tid) * rsqrtf(ss / KDIM + eps) : 0.f;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (pos[s] >= 0) {
      const float r = scale[s];
      load16(y + (size_t)pos[s] * KDIM, tid, wv, v);
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i] * r;
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(acc[8 * h + 2 * i], acc[8 * h + 2 * i + 1]);
    reinterpret_cast<uint4*>(out + (size_t)tok * KDIM)[tid + 256 * h] = u;
  }
}

}  // namespace wgmoe

// ---------------------------------------------------------------------------------------
// Host side (torch extension).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace wgmoe {

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeTiledFn encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  return fn;
}

// [rows, 4096] bf16, box `rows` x `inner` cols (inner 64: 128B swizzle, 32: 64B swizzle).
inline Tmap make_tmap(const at::Tensor& a, int inner = 64, int rows = BOX_ROWS) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.is_contiguous() && a.dim() == 2 && a.size(1) == KDIM);
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)a.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)KDIM * 2};
  cuuint32_t box[2] = {(cuuint32_t)inner, (cuuint32_t)rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE,
                           inner == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  Tmap t;
  static_assert(sizeof(CUtensorMap) == sizeof(Tmap), "tensor map size");
  memcpy(&t, &m, sizeof(t));
  return t;
}

inline int num_sms() {
  static int n = 0;
  if (n == 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

// Launch with programmatic stream serialization (PDL): the kernels call pdl_wait() before reading predecessor output.
template <typename Kern, typename... Args>
inline void launch_pdl(Kern kern, int grid, int block, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MODE, int STAGES>
inline void launch_gemm(const at::Tensor& act, const at::Tensor& wrec, const at::Tensor& gs, const at::Tensor& info,
                        at::Tensor& out, cudaStream_t stream) {
  using L = Smem<STAGES>;
  constexpr int BYTES = L::BYTES + stg_bytes<MODE>();
  static_assert(BYTES + (int)sizeof(Sched) <= 227 * 1024, "shared memory");
  // Keyed by the kernel pointer: two extensions built from this file may share this static.
  static const void* attr_set_for = nullptr;
  auto kern = gemm_kernel<MODE, STAGES>;
  if (attr_set_for != reinterpret_cast<const void*>(kern)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    attr_set_for = reinterpret_cast<const void*>(kern);
  }
  Tmap tm = make_tmap(act);
  Tmap otm = make_tmap(out, MODE == 1 ? 32 : 64);  // staged epilogue box: one warpgroup's features x 32 routes
  Tmap hm = make_tmap(act, 64, 128);               // the producer's route-tile boxes
  launch_pdl(kern, num_sms(), 384, BYTES, stream, tm, (const uint8_t*)wrec.data_ptr(),
             (const float*)gs.data_ptr<float>(), (const int*)info.data_ptr<int>(),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), otm, hm);
}

}  // namespace wgmoe

// scr: int32 [ROUTE_SCR_INTS = 65], zero before the first call (the kernels leave it zero).
void moe_pf_route(at::Tensor ids, at::Tensor local_start, at::Tensor info, at::Tensor route_tok, at::Tensor pos_of,
                  at::Tensor scr) {
  const c10::cuda::OptionalCUDAGuard device_guard(ids.device());
  TORCH_CHECK(scr.numel() >= wgmoe::ROUTE_SCR_INTS, "moe_pf_route: scr too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)ids.numel(), grid = (n + wgmoe::RCH - 1) / wgmoe::RCH;
  // A plain launch: in the model this is the first kernel after the router side stream's join, and a PDL launch
  // would not wait for the joined stream. Its early trigger still releases the scatter kernel.
  wgmoe::route_count_kernel<<<grid, 1024, 0, stream>>>((const int*)ids.data_ptr<int>(), n,
                                                        (const int*)local_start.data_ptr<int>(), scr.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  wgmoe::launch_pdl(wgmoe::route_scatter_kernel, grid, 1024, 0, stream, (const int*)ids.data_ptr<int>(), n,
                    (const int*)local_start.data_ptr<int>(), info.data_ptr<int>(), route_tok.data_ptr<int>(),
                    pos_of.data_ptr<int>(), scr.data_ptr<int>());
}

void moe_pf_norm_gather(at::Tensor x, at::Tensor w1, double eps, at::Tensor pos_of, at::Tensor xs) {
  const c10::cuda::OptionalCUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  wgmoe::launch_pdl(wgmoe::norm_gather_kernel, (int)x.size(0), 256, 0, stream,
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (const float*)w1.data_ptr<float>(),
                    (float)eps, (const int*)pos_of.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()));
}

// Two-launch grouped GEMM with 256-route tiles (the large-T path): mode 1 gate/up (act = gathered rows), mode 2 down.
// err is unused (kept for the binding).
void moe_pf_gemm(int64_t mode, at::Tensor act, at::Tensor wrec, at::Tensor gs, at::Tensor info, at::Tensor out,
                 at::Tensor /*err*/) {
  const c10::cuda::OptionalCUDAGuard device_guard(act.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (mode == 1) wgmoe::launch_gemm<1, wgmoe::GEMM_STAGES>(act, wrec, gs, info, out, stream);
  else wgmoe::launch_gemm<2, wgmoe::GEMM_STAGES>(act, wrec, gs, info, out, stream);
}

// The fused kernel (moe_kernel_h). Needs every expert's routes <= MAXT * 256; y may alias xs (a down unit
// overwrites only its own tile's rows, after the gate/up units that read them).
void moe_pf_moe2(at::Tensor xs, at::Tensor w13, at::Tensor gs13, at::Tensor inter, at::Tensor w2, at::Tensor gs2,
                 at::Tensor y, at::Tensor info, at::Tensor sync, int64_t a, int64_t b, int64_t c, at::Tensor err) {
  const c10::cuda::OptionalCUDAGuard device_guard(xs.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(a == 0, "moe_pf_moe2: variant 0 only");
  TORCH_CHECK(sync.scalar_type() == at::kInt && sync.numel() >= wgmoe::SYNC_INTS, "moe_pf_moe2: sync");
  TORCH_CHECK(xs.size(0) / wgmoe::TOPK <= wgmoe::MAXT * wgmoe::NMAX, "moe_pf_moe2: too many tokens for MAXT tiles");
  auto kern = wgmoe::moe_kernel_h<wgmoe::FUSED_STAGES>;
  constexpr int smem = wgmoe::Smem<wgmoe::FUSED_STAGES>::BYTES;
  static bool attr_set = false;
  if (!attr_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr_set = true;
  }
  wgmoe::Tmap t1 = wgmoe::make_tmap(xs), t2 = wgmoe::make_tmap(inter);
  // The hot units' route-tile maps (64-row boxes).
  wgmoe::Tmap h1 = wgmoe::make_tmap(xs, 64, 64), h2 = wgmoe::make_tmap(inter, 64, 64);
  wgmoe::launch_pdl(kern, wgmoe::num_sms(), 384, smem, stream, t1, t2, (const uint8_t*)w13.data_ptr(),
                    (const uint8_t*)w2.data_ptr(), (const float*)gs13.data_ptr<float>(),
                    (const float*)gs2.data_ptr<float>(), (const int*)info.data_ptr<int>(),
                    reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), sync.data_ptr<int>(), (int*)err.data_ptr<int>(),
                    t1, t2, h1, h2);
}

void moe_pf_combine(at::Tensor y, at::Tensor pos_of, at::Tensor tw, at::Tensor w1, double eps, at::Tensor out) {
  const c10::cuda::OptionalCUDAGuard device_guard(y.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  wgmoe::launch_pdl(wgmoe::combine_kernel, (int)out.size(0), 256, 0, stream,
                    reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), (const int*)pos_of.data_ptr<int>(),
                    (const float*)tw.data_ptr<float>(), (const float*)w1.data_ptr<float>(), (float)eps,
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}
