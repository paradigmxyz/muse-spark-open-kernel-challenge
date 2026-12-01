// okc MoE, decode / verify family (batches below the prefill threshold): the routed experts of one Muse Spark MoE
// layer on one GPU (32 local experts, hidden 4096, expert width 4096, top-8), NVFP4 weights in the canonical records
// (moe_common.cuh), BF16 activations, FP32 accumulation, output bf16 [T, 4096] =
//   sum over a token's local routes of weight * rmsnorm(y * pw1), with stock Marlin BF16 epilogue phases.
//
// Kernels (all PDL-chained):
//  * route_kernel: counting sort of the local routes (skipped when the GEMMs fold the routing).
//  * gemm_kernel: mma.sync W4A16 grouped GEMM, weights streamed to registers through a D-deep ring; a unit is
//    (expert, MT 16-row tiles, NT * 8 routes); the 8 warps of a CTA split K (warp w: chunks w, w + 8, ...).
//    MODE 1 (gate/up): bf16 silu(gate) * up rows; MODE 2 (down): BF16 y widened into FP32 scratch.
//  * wg::gemm_kernel: wgmma grouped GEMM for hot experts (records bulk-copied to smem, activation rows gathered by
//    gather_hot_kernel and TMA-loaded), concurrent with the mma.sync kernels.
//  * combine_reg_kernel / combine_regc_kernel: post-expert RMSNorm + weighted sum.
// Activation K order: the mma.sync kernels read x and the gate/up output either in the natural order (STD: eight
// 4-byte loads per lane and chunk) or permuted within each 64-wide chunk (k = 16 s + 8 hi + 2 t + lo stored at
// 16 t + 4 s + 2 hi + lo: two 16-byte loads); see perm_col.
#include "moe_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <type_traits>

namespace okc_moe {
namespace {

constexpr int NWARP = 8;
constexpr int CPW = 8;      // 64-wide K chunks per warp
constexpr int CH = NWARP * REC;  // record bytes between a warp's consecutive chunks

// Column of natural feature f in a permuted activation row.
OKC_DEV int perm_col(int f) {
  const int k = f & 63;
  return (f & ~63) | (((k >> 1) & 3) << 4) | ((k >> 4) << 2) | (((k >> 3) & 1) << 1) | (k & 1);
}

// A warp's B fragments of one 64-wide chunk: d[0] = (b0, b1) of steps 0, 1; d[1] of steps 2, 3.
// STD: p = row + 2 t (natural order); else p = row + 16 t of a permuted row.
template <bool STD> OKC_DEV void ld_b(uint4 (&d)[2], const __nv_bfloat16* p) {
  if constexpr (STD) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    d[0] = make_uint4(ldg32(q), ldg32(q + 4), ldg32(q + 8), ldg32(q + 12));
    d[1] = make_uint4(ldg32(q + 16), ldg32(q + 20), ldg32(q + 24), ldg32(q + 28));
  } else {
    d[0] = ldg_keep(p);
    d[1] = ldg_keep(p + 8);
  }
}

OKC_DEV uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Routing: counting sort of the routes to local experts (ids - ls in [0, 32)).
// info: [0] active experts, [1..32] their local ids, [33..64] route counts, [65..96] offsets;
// [97..128] route counts and [129..160] offsets per local expert (the wgmma kernel's view);
// [161..166] the GEMMs' dynamic unit counters. AHEAD (moe_route): ls from device memory, local ids written.
template <bool AHEAD>
__global__ void route_kernel(const int* __restrict__ ids, int n, int ls, int* __restrict__ info,
                             int* __restrict__ route_tok, int* __restrict__ pos_of, const int* __restrict__ ls_dev,
                             int* __restrict__ local_ids) {
  __shared__ int cnt[LOCAL], fill[LOCAL], off[LOCAL];
  const int tid = threadIdx.x;
  if (!AHEAD) pdl_trigger();  // gemm1's CTAs may launch now; they wait for this kernel before reading
  if (AHEAD) ls = __ldcg(ls_dev);
  if (tid < LOCAL) { cnt[tid] = 0; fill[tid] = 0; }
  if (tid < 2) { info[161 + tid] = 0; info[163 + tid] = 0; info[165 + tid] = 0; }
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const int e = AHEAD ? (ld_tab(ids + i) - ls) & 255 : ld_tab(ids + i) - ls;
    if (AHEAD) local_ids[i] = e;
    if (e >= 0 && e < LOCAL) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    off[tid] = incl - c;
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int rank = __popc(act & ((1u << tid) - 1u));
    if (c > 0) { info[1 + rank] = tid; info[33 + rank] = c; info[65 + rank] = incl - c; }
    info[97 + tid] = c;
    info[129 + tid] = incl - c;
    if (tid == 0) info[0] = __popc(act);
  }
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const int e = AHEAD ? (ld_tab(ids + i) - ls) & 255 : ld_tab(ids + i) - ls;
    int p = -1;
    if (e >= 0 && e < LOCAL) {
      p = off[e] + atomicAdd(&fill[e], 1);
      route_tok[p] = i / TOPK;
    }
    pos_of[i] = p;
  }
}

// Hot experts (more than `hot` routes) take the wgmma path, whose activations are TMA-loaded from rows sorted
// by expert: xs[pos] = x[token] in the natural K order (STD == false: x is permuted, so un-permute).
template <bool STD>
__global__ void __launch_bounds__(256) gather_hot_kernel(const __nv_bfloat16* __restrict__ x,
                                                         const int* __restrict__ ids, int ls,
                                                         const int* __restrict__ info,
                                                         const int* __restrict__ pos_of, int hot,
                                                         __nv_bfloat16* __restrict__ xs) {
  const int tok = blockIdx.x, tid = threadIdx.x;
  pdl_wait();
  pdl_trigger();
  const __nv_bfloat16* row = x + (size_t)tok * KDIM;
  uint4 v0, v1;
  if constexpr (STD) {
    v0 = ldg_keep(row + 8 * tid);
    v1 = ldg_keep(row + 8 * (tid + 256));
  } else {
    // Output uint4 u (natural pairs 4u..4u+3 of its chunk: s = (u & 7) >> 1, hi = u & 1, t = 0..3) reads the
    // stored pairs 8 t + 2 s + hi.
    auto gat = [&](int u) {
      const uint32_t* c = reinterpret_cast<const uint32_t*>(row + (u >> 3) * 64) + 2 * ((u & 7) >> 1) + (u & 1);
      return make_uint4(ldg32(c), ldg32(c + 8), ldg32(c + 16), ldg32(c + 24));
    };
    v0 = gat(tid);
    v1 = gat(tid + 256);
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    const int p = ld_tab(pos_of + tok * TOPK + s);
    if (p < 0 || ld_tab(info + 97 + ld_tab(ids + tok * TOPK + s) - ls) <= hot) continue;
    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * KDIM);
    dst[tid] = v0;
    dst[tid + 256] = v1;
  }
}

// Folded routing for up to 64 tokens: every CTA of the two GEMMs and of the combine sorts the routes itself,
// stably (by local expert, then route index). 256 threads, n <= FOLD_N routes.
constexpr int FOLD_N = 512;
struct FoldSmem {
  int cnt[LOCAL], off[LOCAL], base[LOCAL];
  int wc[NWARP][LOCAL];
  int pos[FOLD_N];  // sorted position of route i, or -1 when not local
};

OKC_DEV void fold_route(const int* ids, int n, int ls, FoldSmem& f, int* tok) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ev[FOLD_N / 256];
#pragma unroll
  for (int c = 0; c < FOLD_N / 256; ++c) {
    const int i = c * 256 + tid;
    const int e = i < n ? ld_tab(ids + i) - ls : -1;
    ev[c] = e >= 0 && e < LOCAL ? e : -1;
  }
  if (tid < LOCAL) f.base[tid] = 0;
#pragma unroll
  for (int c = 0; c < FOLD_N / 256; ++c) {
    if (c * 256 >= n) break;  // uniform across the CTA
    f.wc[warp][lane] = 0;
    __syncthreads();
    const int e = ev[c];
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int r = __popc(m & ((1u << lane) - 1u));
    if (e >= 0 && r == 0) f.wc[warp][e] = __popc(m);
    __syncthreads();
    if (e >= 0) {
      int b = f.base[e] + r;
      for (int w = 0; w < warp; ++w) b += f.wc[w][e];
      f.pos[c * 256 + tid] = b;  // rank within the expert for now
    }
    __syncthreads();
    if (tid < LOCAL) {
      int s = 0;
#pragma unroll
      for (int w = 0; w < NWARP; ++w) s += f.wc[w][tid];
      f.base[tid] += s;
    }
    __syncthreads();
  }
  if (tid < LOCAL) {
    const int c = f.base[tid];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    f.cnt[tid] = c;
    f.off[tid] = incl - c;
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < FOLD_N / 256; ++c) {
    const int i = c * 256 + tid;
    if (i < n) {
      const int p = ev[c] >= 0 ? f.off[ev[c]] + f.pos[i] : -1;
      f.pos[i] = p;
      if (tok != nullptr && p >= 0) tok[p] = i / TOPK;
    }
  }
  __syncthreads();
}

// mma.sync grouped NVFP4 GEMM. PF holds compile-time flags:
constexpr int PF_HYB = 1 << 15;   // concurrent with the wgmma kernel: no start wait, a wait at the end
constexpr int PF_FDYN = 1 << 27;  // folded routing, unit claims from the persistent err counters
constexpr int PF_STD = 1 << 30;   // activations in the natural K order (else permuted)
struct UnitPtrs {
  const uint8_t* w;              // this warp's codes, tile 0, chunk 0 (lane applied)
  const uint8_t* s;              // this warp's scales, tile 0, chunk 0 (g applied)
  const __nv_bfloat16* b[4];     // activation rows per n-tile (lane applied, this warp's chunk 0)
  int nvt;                       // n-tiles with at least one valid route
};

// early != 0 would fill the weight ring of a gate/up GEMM whose routing tables were complete before the predecessor
// launched before the PDL wait. That start raced the predecessor's tail, so the host always passes 0.
template <int MODE, int MT, int NT, int MINB, int FOLD, int PF>
__global__ void __launch_bounds__(256, MINB)
gemm_kernel(const uint8_t* __restrict__ W, const float* __restrict__ gsc, int ls, int fbn,
            const __nv_bfloat16* __restrict__ act, const int* __restrict__ info, const int* __restrict__ route_tok,
            void* __restrict__ outp, int hot, const int* __restrict__ ids, int n_ids, int early) {
  constexpr int D = 4;  // weight ring depth in chunks
  static_assert(CPW % D == 0 && MT <= 2, "ring depth must divide the chunks per warp");
  constexpr int GT = NT * 8;
  constexpr int RED = NWARP * MT * NT * 4 * 32;
  constexpr bool HYB = PF & PF_HYB;
  constexpr bool FDYN = FOLD && (PF & PF_FDYN);
  constexpr bool STD = PF & PF_STD;
  __shared__ int s_e[32], s_cnt[32], s_off[32], s_grp[32], s_pre[33];
  __shared__ float red[2 * RED];  // two buffers: no barrier between a unit's epilogue and the next unit's stores
  __shared__ int fold_raw[FOLD ? (int)(sizeof(FoldSmem) / sizeof(int)) : 1];
  __shared__ int s_tok[FOLD && MODE == 1 ? FOLD_N : 1];
  __shared__ int s_claim[2];
  FoldSmem& fs = *reinterpret_cast<FoldSmem*>(fold_raw);
  int buf = 0;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rbs = fbn * 8 / MT;
  if (MODE == 1 || HYB) {
    if (!HYB && !early) pdl_wait();
    if (HYB || !early) pdl_trigger();
  }
  int ecl0 = 0, ecl1 = 0;
  if constexpr (FDYN) {
    if (tid == 0) {
      int* const ctr = const_cast<int*>(info) + 7 + MODE;
      ecl0 = atomicAdd(ctr, 1);
      ecl1 = atomicAdd(ctr, 1);
    }
  }
  if constexpr (FOLD) fold_route(ids, n_ids, ls, fs, MODE == 1 ? s_tok : nullptr);

  if (warp == 0) {
    const int n_act = FOLD ? LOCAL : ld_tab(info);
    const bool on = lane < n_act;
    const int c = FOLD ? fs.cnt[lane] : (on ? ld_tab(info + 33 + lane) : 0);
    // hot: experts with more than (hot & 0xFFFF) routes run elsewhere (the wgmma path); with a low bound
    // (hot >> 16) only experts with more than that many routes are taken.
    const int grp = (c > (hot & 0xFFFF) || c <= (hot >> 16)) ? 0 : (c + GT - 1) / GT;
    int incl = grp * rbs;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    s_pre[lane + 1] = incl;
    if (lane == 0) s_pre[0] = 0;
    s_e[lane] = FOLD ? lane : (on ? ld_tab(info + 1 + lane) : 0);
    s_cnt[lane] = c;
    s_off[lane] = FOLD ? fs.off[lane] : (on ? ld_tab(info + 65 + lane) : 0);
    s_grp[lane] = grp;
  }
  __syncthreads();

  const int U = s_pre[32];
  // Every unit is claimed dynamically, one unit ahead of its use, from a global counter: the persistent err[8]
  // (gate/up) / err[9] (down), reset by the combine, when the routing is folded, else info[165..166].
  int* const wctr = FDYN ? const_cast<int*>(info) + 7 + MODE : const_cast<int*>(info) + 164 + MODE;
  // The unit claimed after `prev`. `prev + 1 < 0` never holds (claims are >= 0); it is kept so that the code
  // generation stays that of the tuned build.
  auto next_claim = [&](int prev) { return prev + 1 < 0 ? prev + 1 : atomicAdd(wctr, 1); };
  int u_begin, u_second;
  if (tid == 0) {
    const int a = FDYN ? ecl0 : atomicAdd(wctr, 1);
    s_claim[0] = a;
    s_claim[1] = a >= U ? U : FDYN ? ecl1 : next_claim(a);
  }
  __syncthreads();
  u_begin = s_claim[0];
  u_second = s_claim[1];
  __syncthreads();
  const int u_end = U;
  if (u_begin >= u_end) {
    // A grid must not complete before its predecessor does: a successor's wait only covers its immediate predecessor.
    // (Gate/up already waited at its start.)
    if (HYB || MODE == 2) pdl_wait();
    return;
  }

  auto decode = [&](int u, UnitPtrs& p, int& k, int& rb, int& tg) {
    if (u < s_pre[k]) k = 0;
    while (s_pre[k + 1] <= u) ++k;
    const int v = u - s_pre[k];
    const int grp = s_grp[k];
    if (grp == 1) {
      rb = v;
      tg = 0;
    } else {
      rb = v / grp;
      tg = v - rb * grp;
    }
    const int tile0 = rb * MT;
    const uint8_t* r0 = W + ((size_t)(s_e[k] * fbn + (tile0 >> 3)) * NCHUNK + warp) * REC;
    p.w = r0 + (tile0 & 7) * 512 + lane * 16;
    p.s = r0 + 4096 + (tile0 & 7) * 64 + g * 8;
    const int cnt = s_cnt[k], off = s_off[k];
    const int ntok = min(GT, cnt - tg * GT);
    p.nvt = (ntok + 7) >> 3;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = min(tg * GT + nt * 8 + g, cnt - 1);
      const int pos = off + j;
      const int row = MODE == 1 ? (FOLD ? s_tok[pos] : ld_tab(route_tok + pos)) : pos;
      p.b[nt] = act + (size_t)row * KDIM + warp * 64 + (STD ? 2 * t : 16 * t);
    }
  };

  UnitPtrs cur, nxt;
  int ck = 0, crb, ctg, nk = 0, nrb = 0, ntg = 0;
  decode(u_begin, cur, ck, crb, ctg);
  bool has_next = u_second < u_end;
  if (has_next) decode(u_second, nxt, nk, nrb, ntg);
  int u_nx = u_second;

  uint4 wa[D][MT];
  uint2 wsc[D][MT];
  uint4 bb[2][NT][2];
#pragma unroll
  for (int pc = 0; pc < D - 1; ++pc)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      wa[pc][mt] = ldg_relaxed(cur.w + mt * 512 + pc * CH);
      wsc[pc][mt] = ldg_relaxed2(cur.s + mt * 64 + pc * CH);
    }
  if ((MODE == 2 || early) && !HYB) {
    pdl_wait();
    pdl_trigger();
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    if (nt < cur.nvt) ld_b<STD>(bb[0][nt], cur.b[nt]);

  for (int it = 0;; ++it) {
    int claim = U;
    if (tid == 0 && has_next) claim = next_claim(u_nx);
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

#pragma unroll
    for (int cc = 0; cc < CPW; ++cc) {
      uint4 wcur[MT];
      uint2 scur[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        wcur[mt] = wa[cc % D][mt];
        scur[mt] = wsc[cc % D][mt];
      }
      const int pc = cc + D - 1;  // refill the slot chunk cc - 1 freed
      if (pc < CPW) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          wa[pc % D][mt] = ldg_relaxed(cur.w + mt * 512 + pc * CH);
          wsc[pc % D][mt] = ldg_relaxed2(cur.s + mt * 64 + pc * CH);
        }
      } else if (has_next) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          wa[pc % D][mt] = ldg_relaxed(nxt.w + mt * 512 + (pc - CPW) * CH);
          wsc[pc % D][mt] = ldg_relaxed2(nxt.s + mt * 64 + (pc - CPW) * CH);
        }
      }
      if (cc + 1 < CPW) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          if (nt < cur.nvt) ld_b<STD>(bb[(cc + 1) & 1][nt], cur.b[nt] + (cc + 1) * NWARP * 64);
      } else if (has_next) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          if (nt < nxt.nvt) ld_b<STD>(bb[0][nt], nxt.b[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t sa[2], sbv[2];
        scales4(scur[mt].x, sa[0], sbv[0]);
        scales4(scur[mt].y, sa[1], sbv[1]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a[4];
          if (s & 1) dequant<1>(word_of(wcur[mt], s), sa[s >> 1], sbv[s >> 1], a);
          else dequant<0>(word_of(wcur[mt], s), sa[s >> 1], sbv[s >> 1], a);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            if (NT == 1 || nt < cur.nvt) {
              const uint4 bv = bb[cc & 1][nt][s >> 1];
              mma16816(acc[mt][nt], a, (s & 1) ? bv.z : bv.x, (s & 1) ? bv.w : bv.y);
            }
        }
      }
    }

    // Reduce the eight K slices through shared memory, then the epilogue.
    float* rb = red + buf * RED;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) rb[(((warp * MT + mt) * NT + nt) * 4 + i) * 32 + lane] = acc[mt][nt][i];
    if (tid == 0) s_claim[it & 1] = claim;
    __syncthreads();
    const int off = s_off[ck];
    const int cnt = min(s_cnt[ck], GT * (ctg + 1));  // rows of this unit's group only
    const int e = s_e[ck];
    const float gs0 = MODE == 1 ? gsc[2 * e] : gsc[e];
    constexpr int ITEMS = MT * NT * 32;
    constexpr int TASKS = ITEMS * (MODE == 1 ? 2 : 4);
    constexpr int SPLIT = TASKS >= 256 ? 1 : 256 / TASKS;
    constexpr int WPS = NWARP / SPLIT;
#pragma unroll
    for (int base = 0; base < TASKS * SPLIT; base += 256) {
      const int idx = base + tid;
      const int task = idx / SPLIT, part = idx % SPLIT;
      const int item = task % ITEMS, sel = task / ITEMS;
      const int ln = item & 31, nt = (item >> 5) % NT, mt = item / (NT * 32);
      const float* rp = rb + (((part * WPS * MT + mt) * NT + nt) * 4) * 32 + ln;
      constexpr int WSTRIDE = MT * NT * 4 * 32;
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int w = 0; w < WPS; ++w) {
        a += rp[w * WSTRIDE + sel * 32];
        if (MODE == 1) b += rp[w * WSTRIDE + (2 + sel) * 32];
      }
#pragma unroll
      for (int o = 1; o < SPLIT; o <<= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        if (MODE == 1) b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      const int gg = ln >> 2, tt = ln & 3;
      const int tile = crb * MT + mt;
      if (MODE == 1) {
        const int j = GT * ctg + nt * 8 + 2 * tt + sel;
        if (part == 0 && j < cnt) {
          const float gate = __bfloat162float(marlin_output(a, gs0));
          const float up = __bfloat162float(marlin_output(b, gs0));
          const int f = tile * 8 + gg;
          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + j) * KDIM + (STD ? f : perm_col(f))] =
              __float2bfloat16(__fdividef(gate, 1.f + __expf(-gate)) * up);
        }
      } else {
        const int j = GT * ctg + nt * 8 + 2 * tt + (sel & 1);
        if (part == 0 && j < cnt)
          reinterpret_cast<float*>(outp)[(size_t)(off + j) * KDIM + tile * 16 + gg + 8 * (sel >> 1)] =
              __bfloat162float(marlin_output(a, gs0));
      }
    }
    buf ^= 1;

    if (!has_next) break;
    cur = nxt;
    ck = nk;
    crb = nrb;
    ctg = ntg;
    const int un = s_claim[it & 1];
    has_next = un < U;
    u_nx = un;
    if (has_next) decode(un, nxt, nk, nrb, ntg);
  }
  if (HYB) pdl_wait();
}

// out[t] = sum over t's local routes of weight * rmsnorm(y * pw1), bf16 (the post-expert norm, weight first).
// combine_reg_kernel keeps y * pw1 in registers (one read of y; one CTA per SM, up to COMB_REG_MAX_M tokens).
// FDYN: block 0 resets the folded GEMMs' unit counters once both GEMMs are complete.
template <int FOLD>
__global__ void __launch_bounds__(256)
combine_reg_kernel(const float* __restrict__ y, const int* __restrict__ pos_of, const float* __restrict__ tw,
                   const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out, float eps,
                   const int* __restrict__ ids, int n_ids, int ls, int* __restrict__ ctr_reset) {
  __shared__ float red[TOPK][8];
  __shared__ float scale[TOPK];
  __shared__ int fold_raw[FOLD ? (int)(sizeof(FoldSmem) / sizeof(int)) : 1];
  FoldSmem& fs = *reinterpret_cast<FoldSmem*>(fold_raw);
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_trigger();  // successors wait before reading out
  if constexpr (FOLD) fold_route(ids, n_ids, ls, fs, nullptr);
  int pos[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) pos[s] = FOLD ? fs.pos[tok * TOPK + s] : ld_tab(pos_of + tok * TOPK + s);
  float4 pw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) pw[j] = reinterpret_cast<const float4*>(pw1)[tid + 256 * j];
  const float tw_me = tid < TOPK ? tw[tok * TOPK + tid] : 0.f;
  int pme = -1;  // this thread's route position (threads < TOPK)
#pragma unroll
  for (int s = 0; s < TOPK; ++s) pme = tid == s ? pos[s] : pme;
  pdl_wait();  // y comes from the down GEMM
  if (ctr_reset != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    ctr_reset[8] = 0;
    ctr_reset[9] = 0;
  }
  float ss[TOPK];
  float4 yv[TOPK][4];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) yv[s][j] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (pos[s] >= 0) {
      const float4* row = reinterpret_cast<const float4*>(y + (size_t)pos[s] * KDIM);
#pragma unroll
      for (int j = 0; j < 4; ++j) yv[s][j] = ld_f4(row + tid + 256 * j);
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4& v = yv[s][j];
      v.x *= pw[j].x;
      v.y *= pw[j].y;
      v.z *= pw[j].z;
      v.w *= pw[j].w;
      ss[s] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float v = ss[s];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[s][warp] = v;
  }
  __syncthreads();
  if (tid < TOPK) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[tid][w];
    scale[tid] = pme >= 0 ? tw_me * rsqrtf(v / KDIM + eps) : 0.f;
  }
  __syncthreads();
  float4 acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    const float r = scale[s];  // 0 for routes that are not local (their yv is 0 too)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[j].x += yv[s][j].x * r;
      acc[j].y += yv[s][j].y * r;
      acc[j].z += yv[s][j].z * r;
      acc[j].w += yv[s][j].w * r;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[j].x, acc[j].y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(acc[j].z, acc[j].w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    reinterpret_cast<uint2*>(out + (size_t)tok * KDIM)[tid + 256 * j] = pk;
  }
}

// combine_regc_kernel: for larger batches (few local routes per token): the first RL local routes of a token
// stay in registers (two CTAs per SM); further local routes are read twice.
template <int RL>
__global__ void __launch_bounds__(256, 2)
combine_regc_kernel(const float* __restrict__ y, const int* __restrict__ pos_of, const float* __restrict__ tw,
                    const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[TOPK][8];
  __shared__ float scale[TOPK];
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_trigger();
  int pos[TOPK];
  unsigned mask = 0u;
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    pos[s] = ld_tab(pos_of + tok * TOPK + s);
    mask |= (pos[s] >= 0 ? 1u : 0u) << s;
  }
  auto pos_at = [&](int slot) {
    int p = -1;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) p = slot == s ? pos[s] : p;
    return p;
  };
  int rs[RL], rp[RL];
#pragma unroll
  for (int r = 0; r < RL; ++r) {
    rs[r] = mask ? __ffs(mask) - 1 : -1;
    rp[r] = rs[r] >= 0 ? pos_at(rs[r]) : -1;
    mask &= mask - 1u;
  }
  const unsigned extra = mask;
  float4 pw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) pw[j] = reinterpret_cast<const float4*>(pw1)[tid + 256 * j];
  const float tw_me = tid < TOPK ? tw[tok * TOPK + tid] : 0.f;
  const int pme = tid < TOPK ? pos_at(tid) : -1;
  pdl_wait();
  float4 yv[RL][4];
#pragma unroll
  for (int r = 0; r < RL; ++r) {
#pragma unroll
    for (int j = 0; j < 4; ++j) yv[r][j] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rp[r] >= 0) {
      const float4* row = reinterpret_cast<const float4*>(y + (size_t)rp[r] * KDIM);
#pragma unroll
      for (int j = 0; j < 4; ++j) yv[r][j] = ld_f4(row + tid + 256 * j);
    }
  }
  float ss[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; ++s) ss[s] = 0.f;
  for (unsigned m = extra; m; m &= m - 1u) {
    const int slot = __ffs(m) - 1;
    const float4* row = reinterpret_cast<const float4*>(y + (size_t)pos_at(slot) * KDIM);
    float v2 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v = ld_f4(row + tid + 256 * j);
      const float a = v.x * pw[j].x, b = v.y * pw[j].y, c = v.z * pw[j].z, d = v.w * pw[j].w;
      v2 += a * a + b * b + c * c + d * d;
    }
#pragma unroll
    for (int s = 0; s < TOPK; ++s) ss[s] += slot == s ? v2 : 0.f;
  }
#pragma unroll
  for (int r = 0; r < RL; ++r) {
    float v2 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4& v = yv[r][j];
      v.x *= pw[j].x;
      v.y *= pw[j].y;
      v.z *= pw[j].z;
      v.w *= pw[j].w;
      v2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int s = 0; s < TOPK; ++s) ss[s] += rs[r] == s ? v2 : 0.f;
  }
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    float v = ss[s];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[s][warp] = v;
  }
  __syncthreads();
  if (tid < TOPK) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[tid][w];
    scale[tid] = pme >= 0 ? tw_me * rsqrtf(v / KDIM + eps) : 0.f;
  }
  __syncthreads();
  float4 acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int r = 0; r < RL; ++r) {
    const float sc = rs[r] >= 0 ? scale[rs[r]] : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[j].x += yv[r][j].x * sc;
      acc[j].y += yv[r][j].y * sc;
      acc[j].z += yv[r][j].z * sc;
      acc[j].w += yv[r][j].w * sc;
    }
  }
  for (unsigned m = extra; m; m &= m - 1u) {
    const int slot = __ffs(m) - 1;
    const float sc = scale[slot];
    const float4* row = reinterpret_cast<const float4*>(y + (size_t)pos_at(slot) * KDIM);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v = ld_f4(row + tid + 256 * j);
      acc[j].x += v.x * pw[j].x * sc;
      acc[j].y += v.y * pw[j].y * sc;
      acc[j].z += v.z * pw[j].z * sc;
      acc[j].w += v.w * pw[j].w * sc;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[j].x, acc[j].y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(acc[j].z, acc[j].w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    reinterpret_cast<uint2*>(out + (size_t)tok * KDIM)[tid + 256 * j] = pk;
  }
}

// wgmma grouped GEMM for hot experts: D[feature, route] = W_e[feature, :] . X[route, :]. 384 threads: 2 consumer
// warpgroups (64 rows each, A from registers dequantized from the record in smem) + a producer warpgroup (one
// thread bulk-copies the record and TMA-loads the route tile). A unit is (expert, 128-row block, NMAX routes).
// Units are sorted by width and snaked over the CTAs; two CTAs per SM (setmaxnreg 40 / 96).
// hot: experts with more than (hot & 0xFFFFF) routes; bit 20: run on a share of the SMs weighted by passes
// (hot pass weight ((hot >> 21) & 7) + 1 vs a 16-route group pass); dense: per-expert counts / offsets.
namespace wg {

constexpr int BOX_ROWS = 32;  // TMA box: 32 rows x 64 bf16 = 4096 B

template <int NMAX, int STAGES>
struct Smem {
  static constexpr int B_STAGE = NMAX * 128;
  static constexpr int W_OFF = STAGES * B_STAGE;
  static constexpr int BAR_OFF = W_OFF + STAGES * REC;
  static constexpr int BYTES = BAR_OFF + 2 * STAGES * 8 + 1024;  // + alignment slack
};

template <int MODE, int N>
OKC_DEV void run_unit(float* acc, const uint8_t* smem, uint32_t sbase, int w_off, int bar_off, int b_stage,
                      int stages, int& stage, uint32_t& phase, int warp, int lane, int e, int fb, int rowbase, int nv,
                      const float* __restrict__ gs, void* __restrict__ outv) {
  const int wg = warp >> 2, w = warp & 3, j = warp;  // tile j = 4 * wg + w
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  // Two k64 stages in flight: dequantize stage c while the wgmmas of stage c - 1 run.
  uint32_t a0[4][4], a1[4][4];
#pragma unroll
  for (int st = 0; st < 4; ++st)
#pragma unroll
    for (int q = 0; q < 4; ++q) a1[st][q] = 0u;
  int prev = 0;
  auto step = [&](uint32_t(&cur)[4][4], uint32_t(&old)[4][4], bool first) {
    mbar_wait(sbase + bar_off + stage * 8, phase);
    const uint8_t* ws = smem + w_off + stage * REC;
    const uint4 wv = *reinterpret_cast<const uint4*>(ws + j * 512 + lane * 16);
    const uint2 sv = *reinterpret_cast<const uint2*>(ws + 4096 + j * 64 + g * 8);
    uint32_t sa0, sb0, sa1, sb1;
    scales4(sv.x, sa0, sb0);
    scales4(sv.y, sa1, sb1);
    dequant<0>(wv.x, sa0, sb0, cur[0]);
    dequant<1>(wv.y, sa0, sb0, cur[1]);
    dequant<0>(wv.z, sa1, sb1, cur[2]);
    dequant<1>(wv.w, sa1, sb1, cur[3]);
    wg_fence();
    const uint32_t bb = sbase + stage * b_stage;
#pragma unroll
    for (int st = 0; st < 4; ++st) wgmma_rs<N>(acc, cur[st], desc_sw128(bb + st * 32), 1);
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
      for (int q = 0; q < 4; ++q) keep_u(old[st][q]);
    if (!first) {
      __syncwarp();
      if (lane == 0) mbar_arrive(sbase + bar_off + (stages + prev) * 8);
    }
    prev = stage;
    if (++stage == stages) {
      stage = 0;
      phase ^= 1u;
    }
  };
  step(a0, a1, true);
  step(a1, a0, false);
  for (int c = 2; c < NCHUNK; c += 2) {
    step(a0, a1, false);
    step(a1, a0, false);
  }
  wg_wait<0>();
#pragma unroll
  for (int st = 0; st < 4; ++st)
#pragma unroll
    for (int q = 0; q < 4; ++q) keep_u(a1[st][q]);
#pragma unroll
  for (int i = 0; i < N / 2; ++i) keep_f(acc[i]);
  __syncwarp();
  if (lane == 0) mbar_arrive(sbase + bar_off + (stages + prev) * 8);
  // Stock collapses gate/up to gs[2e]; down uses gs[e]. Natural K order outputs.
  const float gs0 = MODE == 1 ? gs[2 * e] : gs[e];
#pragma unroll
  for (int jn = 0; jn < N / 8; ++jn) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int col = 8 * jn + 2 * t + q;
      if (col < nv) {
        const float v0 = __bfloat162float(marlin_output(acc[4 * jn + q], gs0));
        const float v1 = __bfloat162float(marlin_output(acc[4 * jn + 2 + q], gs0));
        if (MODE == 1) {
          __nv_bfloat16* orow = reinterpret_cast<__nv_bfloat16*>(outv) + (size_t)(rowbase + col) * KDIM;
          orow[64 * fb + 32 * wg + 8 * w + g] = __float2bfloat16(v0 / (1.f + __expf(-v0)) * v1);
        } else {
          float* orow = reinterpret_cast<float*>(outv) + (size_t)(rowbase + col) * KDIM;
          const int r = 128 * fb + 64 * wg + 16 * w + g;
          orow[r] = v0;
          orow[r + 8] = v1;
        }
      }
    }
  }
}

template <int MODE, int NMAX, int STAGES>
__global__ void __launch_bounds__(384, 2)
gemm_kernel(const __grid_constant__ Tmap tmap, const uint8_t* __restrict__ wrec, const float* __restrict__ gs,
            const int* __restrict__ info, void* __restrict__ out, int hot) {
  using L = Smem<NMAX, STAGES>;
  constexpr int FB = MODE == 1 ? 64 : 32;
  // (expert, route tile) list: up to 8 T / NMAX + 32 tiles; 2080 covers T <= 16384 at NMAX 64 and still leaves two
  // CTAs per SM their shared memory.
  constexpr int LMAX = 2080;
  extern __shared__ uint8_t smem_raw[];
  __shared__ int s_pre[LOCAL + 1], s_cnt[LOCAL], s_off[LOCAL];
  __shared__ int s_list[LMAX], s_ne, s_active;
  const bool part = (hot >> 20) & 1;
  const int wmul = ((hot >> 21) & 7) + 1;
  hot &= 0xFFFFF;
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 256) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(sbase + L::BAR_OFF + s * 8, 1);
      mbar_init(sbase + L::BAR_OFF + (STAGES + s) * 8, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmap) : "memory");
  }
  // Routing was complete before the predecessor triggered. Build tables before waiting on activations.
  if (warp == 0) {
    const int c = ld_tab(info + lane);
    const int tiles = c > hot ? (c + NMAX - 1) / NMAX : 0;
    int incl = tiles * FB;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    s_pre[lane + 1] = incl;
    if (lane == 0) s_pre[0] = 0;
    s_cnt[lane] = c;
    s_off[lane] = ld_tab(info + 32 + lane);
    {
      int ph = tiles * wmul, pc = (c > 0 && c <= hot) ? (c + 15) / 16 : 0;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        ph += __shfl_xor_sync(0xffffffffu, ph, d);
        pc += __shfl_xor_sync(0xffffffffu, pc, d);
      }
      const int gg = (int)gridDim.x;
      if (lane == 0) s_active = !part || ph + pc == 0 ? gg : max(1, min(gg, (gg * ph + (ph + pc) / 2) / (ph + pc)));
    }
    constexpr int NBMAX = NMAX / BOX_ROWS;
    const int last = tiles > 0 ? c - (tiles - 1) * NMAX : 0;
    const int nbl = (last + BOX_ROWS - 1) / BOX_ROWS;
    int base = 0;
    for (int q = NBMAX; q >= 1; --q) {
      const int mine = (q == NBMAX ? max(tiles - 1, 0) : 0) + (tiles > 0 && nbl == q ? 1 : 0);
      int inc = mine;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += v;
      }
      int pos = base + inc - mine;
      if (q == NBMAX)
        for (int i = 0; i + 1 < tiles; ++i, ++pos)
          if (pos < LMAX) s_list[pos] = lane | (i << 8);
      if (tiles > 0 && nbl == q && pos < LMAX) s_list[pos] = lane | ((tiles - 1) << 8);
      base += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) s_ne = min(base, LMAX);
  }
  __syncthreads();
  // Gate/up can release its cold peer: the gather has already waited for the original activations.
  // Down must not release its cold peer before all gate/up work completes.
  if constexpr (MODE == 1) pdl_trigger();
  const int U = s_ne * FB;
  const int G = s_active, bid = blockIdx.x;
  if (bid >= G) {
    if constexpr (MODE == 2) pdl_wait();
    return;
  }
  if constexpr (MODE == 1) pdl_wait();
  auto unit_at = [&](int r) { return r * G + ((r & 1) ? G - 1 - bid : bid); };
  auto decode = [&](int u, int& e, int& fb, int& rowbase, int& nv) {
    const int k = u / FB;
    fb = u - k * FB;
    e = s_list[k] & 255;
    const int tt = s_list[k] >> 8;
    rowbase = s_off[e] + tt * NMAX;
    nv = min(NMAX, s_cnt[e] - tt * NMAX);
  };

  int stage = 0;
  uint32_t phase = 0;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8 && lane == 0) {
      for (int r = 0; r * G < U; ++r) {
        const int u = unit_at(r);
        if (u >= U) continue;
        int e, fb, rowbase, nv;
        decode(u, e, fb, rowbase, nv);
        const int nb = (nv + BOX_ROWS - 1) / BOX_ROWS;
        const uint8_t* src = wrec + (size_t)(e * FB + fb) * NCHUNK * REC;
        for (int c = 0; c < NCHUNK; ++c) {
          const uint32_t full = sbase + L::BAR_OFF + stage * 8;
          mbar_wait(sbase + L::BAR_OFF + (STAGES + stage) * 8, phase ^ 1u);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // consumers' generic reads of the slot -> async-proxy refill
          mbar_expect_tx(full, REC + nb * BOX_ROWS * 128);
          bulk_g2s(sbase + L::W_OFF + stage * REC, src + (size_t)c * REC, REC, full);
          if constexpr (MODE == 2) {
            if (r == 0 && c == 0) {
              pdl_wait();
              pdl_trigger();
            }
          }
          for (int i = 0; i < nb; ++i)
            tma_2d(sbase + stage * L::B_STAGE + i * BOX_ROWS * 128, &tmap, full, c * 64, rowbase + i * BOX_ROWS);
          if (++stage == STAGES) {
            stage = 0;
            phase ^= 1u;
          }
        }
      }
    }
    return;
  }
  if constexpr (MODE == 2) pdl_wait();
  asm volatile("setmaxnreg.inc.sync.aligned.u32 96;");

  float acc[NMAX / 2];
  for (int r = 0; r * G < U; ++r) {
    const int u = unit_at(r);
    if (u >= U) continue;
    int e, fb, rowbase, nv;
    decode(u, e, fb, rowbase, nv);
    const int nb = (nv + BOX_ROWS - 1) / BOX_ROWS;
    if (nb == 1)
      run_unit<MODE, 32>(acc, smem, sbase, L::W_OFF, L::BAR_OFF, L::B_STAGE, STAGES, stage, phase, warp, lane, e, fb,
                         rowbase, nv, gs, out);
    else if constexpr (NMAX >= 64) {
      // Round the real route count to eight instead of doing 64 columns for every 33..64-route tile.
#define OKC_HOT_CASE(N) \
  case N: run_unit<MODE, N>(acc, smem, sbase, L::W_OFF, L::BAR_OFF, L::B_STAGE, STAGES, stage, phase, \
                            warp, lane, e, fb, rowbase, nv, gs, out); break;
      switch ((nv + 7) & ~7) {
        OKC_HOT_CASE(40)
        OKC_HOT_CASE(48)
        OKC_HOT_CASE(56)
        OKC_HOT_CASE(64)
      }
#undef OKC_HOT_CASE
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFn encode_fn() {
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

// [rows, 4096] bf16, box 32 rows x 64 cols, 128B swizzle.
Tmap make_tmap(const at::Tensor& a) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.is_contiguous() && a.dim() == 2 && a.size(1) == KDIM);
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)a.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)KDIM * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)BOX_ROWS};
  cuuint32_t es[2] = {1, 1};
  CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  Tmap t;
  static_assert(sizeof(CUtensorMap) == sizeof(Tmap), "tensor map size");
  memcpy(&t, &m, sizeof(t));
  return t;
}

}  // namespace wg

// The pre-expert RMSNorm writing the permuted K order the mma.sync GEMMs read: xp = bf16(x * rstd * w) with
// rstd = rsqrt(mean(x^2) + eps) in FP32 (F.rms_norm's math). One 256-thread CTA per token.
__global__ void __launch_bounds__(256) prep_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const __nv_bfloat16* __restrict__ w, float eps,
                                                   __nv_bfloat16* __restrict__ xp) {
  __shared__ __align__(16) __nv_bfloat16 row[KDIM];
  __shared__ float red[8];
  const int tok = blockIdx.x, tid = threadIdx.x;
  pdl_wait();  // x comes from the predecessor
  pdl_trigger();
  const uint4 v[2] = {ldg_keep(x + (size_t)tok * KDIM + 8 * tid), ldg_keep(x + (size_t)tok * KDIM + 8 * (tid + 256))};
  float f[16];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 p = __bfloat1622float2(h[j]);
      f[8 * i + 2 * j] = p.x;
      f[8 * i + 2 * j + 1] = p.y;
      ss += p.x * p.x + p.y * p.y;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rstd = rsqrtf(tot / KDIM + eps);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c0 = 8 * (tid + 256 * i);
    const uint4 wv = *reinterpret_cast<const uint4*>(w + c0);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(wh[j]);
      __nv_bfloat162 r = __floats2bfloat162_rn(f[8 * i + 2 * j] * rstd * wf.x, f[8 * i + 2 * j + 1] * rstd * wf.y);
      ow[j] = *reinterpret_cast<uint32_t*>(&r);
    }
    *reinterpret_cast<uint4*>(row + c0) = o;
  }
  __syncthreads();
  // Output uint4 u (stored pairs 4u..4u+3 of its chunk: t = (u & 7) >> 1, s = 2 (u & 1) + (q >> 1), hi = q & 1)
  // takes the natural pairs 8 s + 4 hi + t.
  const uint32_t* rw = reinterpret_cast<const uint32_t*>(row);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int u = tid + 256 * i, c = u >> 3, t = (u & 7) >> 1, s0 = 2 * (u & 1);
    const uint32_t* cw = rw + 32 * c + t;
    const uint4 o = make_uint4(cw[8 * s0], cw[8 * s0 + 4], cw[8 * s0 + 8], cw[8 * s0 + 12]);
    reinterpret_cast<uint4*>(xp + (size_t)tok * KDIM)[u] = o;
  }
}

int num_sms() {
  static int n = 0;
  if (n == 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

template <typename Kern, typename... Args>
void launch_pdl(Kern kern, int grid, int block, size_t smem, cudaStream_t stream, Args... args) {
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

constexpr int COMB_REG_MAX_M = 128;  // combine_reg_kernel up to this many tokens, combine_regc_kernel above
constexpr int WG_NMAX = 64, WG_STAGES = 8;

struct Args {
  const at::Tensor *x, *ids, *w13, *gs13, *w2, *gs2, *info, *route_tok, *pos_of, *inter, *y, *xs;
  int ls, hot;
  cudaStream_t stream;
};

template <int MODE, int MT, int NT, int MINB, int FOLD, int PF>
void launch_gemm(const Args& a, const at::Tensor& ctr, int hot) {
  const at::Tensor& W = MODE == 1 ? *a.w13 : *a.w2;
  const at::Tensor& gs = MODE == 1 ? *a.gs13 : *a.gs2;
  const at::Tensor& act = MODE == 1 ? *a.x : *a.inter;
  void* out = MODE == 1 ? a.inter->data_ptr() : a.y->data_ptr();
  launch_pdl(gemm_kernel<MODE, MT, NT, MINB, FOLD, PF>, num_sms() * MINB, 256, 0, a.stream,
             (const uint8_t*)W.data_ptr(), (const float*)gs.data_ptr<float>(), a.ls, MODE == 1 ? 64 : 32,
             reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()), (const int*)ctr.data_ptr<int>(),
             (const int*)a.route_tok->data_ptr<int>(), out, hot, (const int*)a.ids->data_ptr<int>(),
             (int)a.ids->numel(), 0);
}

template <int MODE>
void launch_wg(const Args& a, int hot) {
  using L = wg::Smem<WG_NMAX, WG_STAGES>;
  auto kern = wg::gemm_kernel<MODE, WG_NMAX, WG_STAGES>;
  static bool attr_set = false;
  if (!attr_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES));
    attr_set = true;
  }
  const at::Tensor& act = MODE == 1 ? *a.xs : *a.inter;
  const Tmap tm = wg::make_tmap(act);
  launch_pdl(kern, num_sms() * 2, 384, L::BYTES, a.stream, tm, (const uint8_t*)(MODE == 1 ? a.w13 : a.w2)->data_ptr(),
             (const float*)(MODE == 1 ? a.gs13 : a.gs2)->data_ptr<float>(), (const int*)a.info->data_ptr<int>() + 97,
             (MODE == 1 ? a.inter : a.y)->data_ptr(), hot);
}

// Variant 0 (T < 32): one n-tile; folded routing (no routing kernel) unless the routing was done ahead.
// Variant 11 (larger T): hybrid, experts with more than (hot & 0xFFFF) routes run on the wgmma kernels over a share
// of the SMs (hot pass weight 1 + (hot >> 16)), the rest concurrently on one-n-tile mma.sync kernels.
template <int STD>
void forward_impl(const Args& a, const at::Tensor& err, int M, int variant, int hot, bool routed, const at::Tensor& tw,
                  const at::Tensor& pw1, at::Tensor& out, double eps) {
  constexpr int S = STD ? PF_STD : 0;
  const int none = 0xFFFF;
  const bool fold = !routed && variant == 0 && M <= 64;
  if (!fold && !routed)
    route_kernel<false><<<1, 1024, 0, a.stream>>>(a.ids->data_ptr<int>(), M * TOPK, a.ls, a.info->data_ptr<int>(),
                                                  a.route_tok->data_ptr<int>(), a.pos_of->data_ptr<int>(), nullptr,
                                                  nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const at::Tensor& info = *a.info;
  if (variant == 0) {
    if (fold) {
      constexpr int F = PF_FDYN | S;
      launch_gemm<1, 2, 1, 2, 1, F>(a, err, none);
      if (M <= 4) launch_gemm<2, 1, 1, 3, 1, F>(a, err, none);
      else launch_gemm<2, 2, 1, 2, 1, F>(a, err, none);
    } else {
      launch_gemm<1, 2, 1, 2, 0, S>(a, info, none);
      if (M <= 4) launch_gemm<2, 1, 1, 3, 0, S>(a, info, none);
      else launch_gemm<2, 2, 1, 2, 0, S>(a, info, none);
    }
  } else {  // variant 11
    const int wh = (hot & 0xFFFF) | (1 << 20) | (((hot >> 16) & 7) << 21);
    launch_pdl(gather_hot_kernel<STD != 0>, M, 256, 0, a.stream,
               reinterpret_cast<const __nv_bfloat16*>(a.x->data_ptr()), (const int*)a.ids->data_ptr<int>(), a.ls,
               (const int*)info.data_ptr<int>(), (const int*)a.pos_of->data_ptr<int>(), hot & 0xFFFF,
               reinterpret_cast<__nv_bfloat16*>(a.xs->data_ptr()));
    launch_wg<1>(a, wh);
    launch_gemm<1, 2, 1, 2, 0, PF_HYB | S>(a, info, hot & 0xFFFF);
    launch_wg<2>(a, wh);
    launch_gemm<2, 2, 1, 2, 0, PF_HYB | S>(a, info, hot & 0xFFFF);
  }
  const float* y = (const float*)a.y->data_ptr<float>();
  const int* pos = (const int*)a.pos_of->data_ptr<int>();
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (M <= COMB_REG_MAX_M) {
    launch_pdl(fold ? combine_reg_kernel<1> : combine_reg_kernel<0>, M, 256, 0, a.stream, y, pos,
               (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(), o, (float)eps,
               (const int*)a.ids->data_ptr<int>(), (int)a.ids->numel(), a.ls, fold ? err.data_ptr<int>() : (int*)nullptr);
  } else {
    launch_pdl(combine_regc_kernel<3>, M, 256, 0, a.stream, y, pos, (const float*)tw.data_ptr<float>(),
               (const float*)pw1.data_ptr<float>(), o, (float)eps);
  }
}

}  // namespace
}  // namespace okc_moe

// The decode-family forward. x bf16 [M, 4096] (permuted K order unless std); ids int32 [M, 8] global expert ids
// (local experts are [ls, ls + 32)); tw fp32 [M, 8]; w13 / w2 uint8 records [32, 64 / 32, 64, 4608]; gs13 fp32
// [32, 2] (duplicated gate scale); gs2 fp32 [32], both widened stock BF16 rebias values; pw1 fp32 [4096]; out bf16.
// Scratch: info int32 [168], route_tok / pos_of int32 [8M], inter bf16 [8M, 4096], y fp32 [8M, 4096], xs bf16
// [8M, 4096] (variant 11), err int32 [>= 16] zero-initialized (the folded GEMMs' persistent unit counters).
// variant: 0 (folds the routing up to 64 tokens) or 11. routed != 0: info / route_tok / pos_of come from moe_route
// and ids are its local ids (ls = 0).
void moe_dec_forward(at::Tensor x, at::Tensor ids, at::Tensor tw, at::Tensor w13, at::Tensor gs13, at::Tensor w2,
                     at::Tensor gs2, at::Tensor pw1, at::Tensor out, at::Tensor info, at::Tensor route_tok,
                     at::Tensor pos_of, at::Tensor inter, at::Tensor y, at::Tensor xs, at::Tensor err, int64_t ls,
                     int64_t variant, int64_t hot, int64_t routed, double eps, bool std_order) {
  using namespace okc_moe;
  const int M = (int)x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == KDIM, "x");
  const c10::cuda::OptionalCUDAGuard device_guard(x.device());  // raw launches use the current device
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.numel() == (int64_t)M * TOPK, "ids");
  TORCH_CHECK(tw.scalar_type() == at::kFloat && tw.is_contiguous() && tw.numel() == (int64_t)M * TOPK, "tw");
  TORCH_CHECK(w13.numel() == (int64_t)LOCAL * 64 * NCHUNK * REC && w2.numel() == (int64_t)LOCAL * 32 * NCHUNK * REC,
              "weight records");
  TORCH_CHECK(gs13.numel() == 2 * LOCAL && gs2.numel() == LOCAL, "global scales");
  TORCH_CHECK(variant == 0 || variant == 11, "variant");
  TORCH_CHECK(variant != 0 || M <= 64 || routed, "variant 0 folds at most 64 tokens");
  TORCH_CHECK(inter.size(0) >= (int64_t)M * TOPK && y.size(0) >= (int64_t)M * TOPK, "scratch");
  TORCH_CHECK(variant == 0 || xs.size(0) >= (int64_t)M * TOPK, "xs");
  TORCH_CHECK(variant == 0 || M <= 16384, "the wgmma unit list covers at most 16384 tokens");
  // The early gate/up start (the weight ring filled before the PDL wait) raced the predecessor's tail: it corrupted
  // ~2% of graph replays at T = 21..31, so routed == 2 runs as routed == 1 and early stays 0.
  Args a{&x, &ids, &w13, &gs13, &w2, &gs2, &info, &route_tok, &pos_of, &inter, &y, &xs, (int)ls, (int)hot,
         at::cuda::getCurrentCUDAStream()};
  if (std_order)
    forward_impl<1>(a, err, M, (int)variant, (int)hot, routed != 0, tw, pw1, out, eps);
  else
    forward_impl<0>(a, err, M, (int)variant, (int)hot, routed != 0, tw, pw1, out, eps);
}

// Routing ahead of moe_dec_forward on the caller's current stream (e.g. the router's side stream): global ids, the
// first local expert in device memory; writes info, route_tok, pos_of and the local ids that moe_dec_forward
// (ls = 0, routed != 0) then takes as ids.
void moe_route(at::Tensor ids, at::Tensor ls, at::Tensor info, at::Tensor route_tok, at::Tensor pos_of,
               at::Tensor local_ids) {
  using namespace okc_moe;
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.is_contiguous() && ls.scalar_type() == at::kInt &&
                  local_ids.is_contiguous() && local_ids.numel() == ids.numel(),
              "moe_route: unexpected inputs");
  const c10::cuda::OptionalCUDAGuard device_guard(ids.device());
  route_kernel<true><<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), (int)ids.numel(), 0, info.data_ptr<int>(), route_tok.data_ptr<int>(),
      pos_of.data_ptr<int>(), ls.data_ptr<int>(), local_ids.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// xp bf16 [M, 4096] = the pre-expert RMSNorm of x (weight w bf16 [4096], eps) in the permuted K order.
void moe_prep(at::Tensor x, at::Tensor w, double eps, at::Tensor xp) {
  using namespace okc_moe;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(-1) == KDIM, "moe_prep: x");
  TORCH_CHECK(w.scalar_type() == at::kBFloat16 && w.is_contiguous() && w.numel() == KDIM, "moe_prep: w");
  TORCH_CHECK(xp.scalar_type() == at::kBFloat16 && xp.is_contiguous() && xp.numel() == x.numel(), "moe_prep: xp");
  const int M = (int)(x.numel() / KDIM);
  const c10::cuda::OptionalCUDAGuard device_guard(x.device());
  if (M == 0) return;
  // A plain launch: in the model it follows the router side stream's join, and a PDL launch there would not wait for
  // the joined stream. Its early trigger lets the gate/up GEMM's CTAs launch under it; they wait for its completion
  // before reading x or the routing.
  prep_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      (float)eps, reinterpret_cast<__nv_bfloat16*>(xp.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
