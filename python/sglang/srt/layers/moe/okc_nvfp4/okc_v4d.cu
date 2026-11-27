// okc_v4d: routed-expert MoE for Muse Spark decode/verify shapes (T = 1..256 tokens per GPU), sm_90a.
// Reads SGLang's own Marlin-repacked NVFP4 tensors in place (no second copy of the weights):
//   qweight int32 [E, size_k/16, size_n*2]   scales fp8 (processed) [E, size_k/16, size_n]   global scale bf16 [E]
// Per Marlin 16x64 tile and lane (g = lane>>2, t = lane&3): word w (n16 sub-tile w) nibble j, low nibble first:
//   j0 (k 2t, n g)  j1 (k 2t+8, n g)  j2 (k 2t, n g+8)  j3 (k 2t+8, n g+8)  j4..j7 the same with k+1.
// That is exactly one m16n8k16 A fragment (rows = output features, swap-AB), so no weight repack is needed.
// Pipeline: route -> gemm1+SwiGLU (gate/up tile pair per CTA unit) -> gemm2 -> post-expert RMSNorm + weighted sum.
// Numerics follow stock: bf16 product of the bf16-rounded accumulator with the bf16 global scale, bf16 gate/up and y.
// Two gemm instantiations share the body: TT=1 (8-token passes, 16-stage ring) and TT=4 (32-token passes, 8-stage ring).
// The route kernel picks one on the device from the routing, the other exits at once; both are launched on every call so
// the launch sequence is static under CUDA graphs.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

#ifndef OKC_K
#define OKC_K 4096
#endif
#ifndef OKC_N
#define OKC_N 4096
#endif

namespace okcmv {

typedef __nv_bfloat16 bf16;
constexpr int NWARP = 4;
constexpr int XROW_B = 48;                // 16 k * 2 B + 16 B pad: conflict-free B fragment reads
constexpr int XTILE_B = 8 * XROW_B;
constexpr int OFF_S = 1024;
constexpr int OFF_X = OFF_S + 128;
constexpr int MAXE = 32;
// meta layout (int32): [0] nact, [1] nrows, [2..33] estart, [34..65] ecnt, [66..97] active expert list, [98] small-pass flag,
// [99] hot flag (some expert holds more than one 32-token tile), [100] / [101] total (expert, 32-token tile, nb) units of gemm1 / gemm2,
// [102..133] / [134..165] exclusive prefix of those units over the active experts, in active-list order (gemm1 / gemm2)
constexpr int M_NACT = 0, M_ROWS = 1, M_START = 2, M_CNT = 34, M_ACT = 66, M_SMALL = 98, M_HOT = 99, M_TOT1 = 100, M_TOT2 = 101,
              M_PBASE1 = 102, M_PBASE2 = 134, M_INTS = 166;
constexpr int NB_GATE = OKC_N / 64, NB_DOWN = OKC_K / 128;  // (gate, up) tile pairs of gemm1 per expert, 128-feature tile pairs of gemm2
constexpr int TILE_TOK = 32;                                // token capacity of one TT=4 pass
template <int TT, int DEPTH> constexpr int smem_of() { return NWARP * DEPTH * (OFF_X + TT * XTILE_B); }
// The 8-token-pass kernel re-reads an expert's weight tiles once per pass, the 32-token-pass kernel once per 32 tokens.
// 5/4: use the 8-token kernel while it reads at most 25% more weight bytes than one pass per active expert.
constexpr int SMALL_NUM = 5, SMALL_DEN = 4;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, int bytes, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// bytes 1 and 3 of q (processed scale bytes) as a bf16x2 pair of (scale*128); same bits as scb() on each byte
__device__ __forceinline__ uint32_t dqs(uint32_t q) { return ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// two E2M1 codes (nibbles 3 and 7 of v) as a bf16x2 pair holding value * 2^-126 (Marlin's bias-free decode)
__device__ __forceinline__ uint32_t f4bf(uint32_t v) { return (v & 0x80008000u) | ((v & 0x70007000u) >> 6); }
// processed scale byte -> bf16 bits of (block scale * 128), as Marlin's dequant_fp8_scales
__device__ __forceinline__ uint32_t scb(uint32_t b) { return ((b & 0x80u) << 7) | ((b & 0x7Fu) << 4); }
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float finish(float acc, bf16 gs) { return __bfloat162float(__hmul(__float2bfloat16_rn(acc), gs)); }

// total_passes = sum over active experts of ceil(count / 8). Single point deciding which gemm instantiation runs.
__device__ __forceinline__ bool use_small_pass(int total_passes, int active_experts) { return SMALL_DEN * total_passes <= SMALL_NUM * active_experts; }

__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ ids, int T, int lo, int nloc, int* __restrict__ meta,
                                                     int* __restrict__ row_tok, int* __restrict__ slot_row) {
  __shared__ int cnt[MAXE], base[MAXE], fill[MAXE];
  const int tid = threadIdx.x, n = T * 8;
  pdl_trigger();
  if (tid < MAXE) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const int e = ids[i] - lo;
    if ((unsigned)e < (unsigned)nloc) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = tid < nloc ? cnt[tid] : 0;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    const int ex = incl - c;
    base[tid] = ex;
    meta[M_START + tid] = ex;
    meta[M_CNT + tid] = c;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) meta[M_ACT + __popc(m & ((1u << tid) - 1u))] = tid;
    int p8 = (c + 7) >> 3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) p8 += __shfl_xor_sync(0xffffffffu, p8, o);
    if (tid == 0) meta[M_SMALL] = use_small_pass(p8, __popc(m)) ? 1 : 0;
    // Hot split: an expert with more than one 32-token tile gets its tiles spread over CTAs as independent units.
    const int tiles = (c + TILE_TOK - 1) / TILE_TOK;
    int u1 = tiles * NB_GATE, u2 = tiles * NB_DOWN, i1 = u1, i2 = u2;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, i1, o), v2 = __shfl_up_sync(0xffffffffu, i2, o);
      if (tid >= o) { i1 += v1; i2 += v2; }
    }
    if (c > 0) {
      const int a = __popc(m & ((1u << tid) - 1u));
      meta[M_PBASE1 + a] = i1 - u1;
      meta[M_PBASE2 + a] = i2 - u2;
    }
    if (tid == 31) { meta[M_TOT1] = i1; meta[M_TOT2] = i2; }
    const unsigned hot = __ballot_sync(0xffffffffu, c > TILE_TOK);
    if (tid == 0) meta[M_HOT] = hot != 0u ? 1 : 0;
    if (tid == 31) { meta[M_NACT] = __popc(m); meta[M_ROWS] = incl; }
  }
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const int e = ids[i] - lo;
    if ((unsigned)e < (unsigned)nloc) {
      const int r = base[e] + atomicAdd(&fill[e], 1);
      row_tok[r] = i >> 3;
      slot_row[i] = r;
    } else {
      slot_row[i] = -1;
    }
  }
}

// GATED: unit = (expert, nb): gate tile nb and up tile NT/2+nb of the w13 matrix -> inter row-major [rows, SN/2]
// !GATED: unit = (expert, nb): output tiles 2nb, 2nb+1 of the w2 matrix        -> y     row-major [rows, SN]
template <bool GATED, int SK, int SN, int TT, int DEPTH>
__global__ void __launch_bounds__(128, 2)
gemm_kernel(const int4* __restrict__ wq, const uint8_t* __restrict__ sc, const bf16* __restrict__ gsc, const bf16* __restrict__ xin,
            bf16* __restrict__ out, const int* __restrict__ meta, const int* __restrict__ row_tok) {
  constexpr int KT = SK / 16, KTW = KT / NWARP, NT = SN / 64;
  constexpr int NB = NT / 2;
  static_assert(NB == (GATED ? NB_GATE : NB_DOWN), "route_kernel's unit prefixes assume these tile-pair counts");
  constexpr int OUT_W = GATED ? SN / 2 : SN;
  constexpr int PASS_TOK = TT * 8, STAGE_B = OFF_X + TT * XTILE_B, WARP_SMEM = DEPTH * STAGE_B, NF = 8 * TT;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  if (GATED) { pdl_wait(); pdl_trigger(); }  // gemm2 reads only meta (finished before gemm1 got here) ahead of its wait
  const int nact = meta[M_NACT];
  if ((TT == 1) != (meta[M_SMALL] != 0)) {  // the other pass-size kernel handles this call: keep the PDL chain moving and leave
    if (!GATED) pdl_wait();
    pdl_trigger();
    return;
  }
  const uint64_t pol = evict_first_policy();
  bool first = true;
  const uint32_t sbase = smem_u32(smem) + warp * WARP_SMEM;
  const uint8_t* wsm = smem + warp * WARP_SMEM;

  // Hot split (TT=4 only): unit = (expert, 32-token tile, nb), found by binary search over the exclusive prefix of units per active expert.
  const bool split = TT == 4 && meta[M_HOT] != 0;
  const int* pbase = meta + (GATED ? M_PBASE1 : M_PBASE2);
  const int nunits = split ? meta[GATED ? M_TOT1 : M_TOT2] : nact * NB;
  for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
    int a = u / NB, nb = u % NB, tile = 0;
    if (split) {
      int lo = 0, hi = nact - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (pbase[mid] <= u) lo = mid; else hi = mid - 1;
      }
      a = lo;
      tile = (u - pbase[a]) / NB;
      nb = (u - pbase[a]) % NB;
    }
    const int e = meta[M_ACT + a], cnt = meta[M_CNT + e], r0 = meta[M_START + e];
    const int tile0 = GATED ? nb : 2 * nb, tile1 = GATED ? NT / 2 + nb : 2 * nb + 1;
    const bf16 gs = gsc[e];
    const int kt0 = warp * KTW;
    const int4* w_e = wq + (size_t)e * KT * (NT * 32);
    const uint8_t* s_e = sc + (size_t)e * KT * SN;
    const int npass = (cnt + PASS_TOK - 1) / PASS_TOK;
    const int pass_lo = split ? tile : 0, pass_hi = split ? tile + 1 : npass;
    for (int pass = pass_lo; pass < pass_hi; ++pass) {
      const bf16* xs[TT];
      int xv[TT];
#pragma unroll
      for (int tt = 0; tt < TT; ++tt) {
        const int i = pass * PASS_TOK + tt * 8 + (lane >> 1);
        xv[tt] = (lane < 16 && i < cnt) ? 16 : 0;
        const size_t row = xv[tt] ? (GATED ? (size_t)row_tok[r0 + i] : (size_t)(r0 + i)) : 0;
        xs[tt] = xin + row * SK + (lane & 1) * 8;
      }
      auto issue = [&](int s, bool dow, bool dox, bool commit) {
        if (s < KTW) {
          const int kt = kt0 + s;
          const uint32_t st = sbase + (s % DEPTH) * STAGE_B;
          if (dow) {
            const int4* wp = w_e + (size_t)kt * (NT * 32);
            cp16h(st + lane * 16, wp + tile0 * 32 + lane, 16, pol);
            cp16h(st + 512 + lane * 16, wp + tile1 * 32 + lane, 16, pol);
            if (lane < 8) {
              const uint8_t* sp = s_e + (size_t)kt * SN + (lane < 4 ? tile0 : tile1) * 64 + (lane & 3) * 16;
              cp16h(st + OFF_S + lane * 16, sp, 16, pol);
            }
          }
          if (dox) {
#pragma unroll
            for (int tt = 0; tt < TT; ++tt)
              if (lane < 16) cp16(st + OFF_X + tt * XTILE_B + (lane >> 1) * XROW_B + (lane & 1) * 16, xs[tt] + kt * 16, xv[tt]);
          }
        }
        if (commit) cp_commit();
      };
      float acc[NF][4];
#pragma unroll
      for (int f = 0; f < NF; ++f) acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.f;
      if (!GATED && first) {  // w2 stages go out before the wait on gemm1; only the inter reads need it
#pragma unroll
        for (int s = 0; s < DEPTH - 1; ++s) issue(s, true, false, false);
        pdl_wait();
        pdl_trigger();
#pragma unroll
        for (int s = 0; s < DEPTH - 1; ++s) issue(s, false, true, true);
      } else {
#pragma unroll
        for (int s = 0; s < DEPTH - 1; ++s) issue(s, true, true, true);
      }
      first = false;
#pragma unroll 1
      for (int s = 0; s < KTW; ++s) {
        cp_wait<DEPTH - 2>();
        __syncwarp();
        issue(s + DEPTH - 1, true, true, true);
        const uint8_t* st = wsm + (s % DEPTH) * STAGE_B;
        const int4 q0 = *reinterpret_cast<const int4*>(st + lane * 16);
        const int4 q1 = *reinterpret_cast<const int4*>(st + 512 + lane * 16);
        const uint2 s0 = *reinterpret_cast<const uint2*>(st + OFF_S + g * 8);
        const uint2 s1 = *reinterpret_cast<const uint2*>(st + OFF_S + 64 + g * 8);
        uint32_t b0[TT], b1[TT];
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          b0[tt] = *reinterpret_cast<const uint32_t*>(st + OFF_X + tt * XTILE_B + g * XROW_B + t * 4);
          b1[tt] = *reinterpret_cast<const uint32_t*>(st + OFF_X + tt * XTILE_B + g * XROW_B + t * 4 + 16);
        }
#pragma unroll
        for (int tl = 0; tl < 2; ++tl) {
          const int4 q = tl ? q1 : q0;
          const uint2 sv = tl ? s1 : s0;
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const uint32_t w = sub == 0 ? (uint32_t)q.x : sub == 1 ? (uint32_t)q.y : sub == 2 ? (uint32_t)q.z : (uint32_t)q.w;
            const uint32_t sw = sub < 2 ? sv.x : sv.y;
            const uint32_t pr = (sub & 1) ? dqs(sw) : dqs(sw << 8);  // (scale row g, scale row g+8) of this sub-tile
            const uint32_t s_g = __byte_perm(pr, pr, 0x1010), s_g8 = __byte_perm(pr, pr, 0x3232);
            const uint32_t a3 = bmul2(f4bf(w), s_g8), a1 = bmul2(f4bf(w << 4), s_g8);
            const uint32_t a2 = bmul2(f4bf(w << 8), s_g), a0 = bmul2(f4bf(w << 12), s_g);
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) mma16816(acc[(tl * 4 + sub) * TT + tt], a0, a1, a2, a3, b0[tt], b1[tt]);
          }
        }
      }
      cp_wait<0>();
      __syncthreads();
      float4* red = reinterpret_cast<float4*>(smem);
#pragma unroll
      for (int f = 0; f < NF; ++f) red[(warp * NF + f) * 32 + lane] = make_float4(acc[f][0], acc[f][1], acc[f][2], acc[f][3]);
      __syncthreads();
#pragma unroll
      for (int tt = 0; tt < TT; ++tt) {
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = c0;
#pragma unroll
        for (int w2 = 0; w2 < NWARP; ++w2) {
          const float4 v0 = red[(w2 * NF + (0 * 4 + warp) * TT + tt) * 32 + lane];
          const float4 v1 = red[(w2 * NF + (1 * 4 + warp) * TT + tt) * 32 + lane];
          c0.x += v0.x; c0.y += v0.y; c0.z += v0.z; c0.w += v0.w;
          c1.x += v1.x; c1.y += v1.y; c1.z += v1.z; c1.w += v1.w;
        }
        const float f0[4] = {c0.x, c0.y, c0.z, c0.w}, f1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int tok = pass * PASS_TOK + tt * 8 + 2 * t + (j & 1);
          const int nn = 16 * warp + g + ((j >> 1) << 3);
          if (tok < cnt) {
            if (GATED) {
              const float gt = finish(f0[j], gs), up = finish(f1[j], gs);
              const float act = gt / (1.f + expf(-gt)) * up;
              out[(size_t)(r0 + tok) * OUT_W + nb * 64 + nn] = __float2bfloat16_rn(act);
            } else {
              bf16* o = out + (size_t)(r0 + tok) * OUT_W;
              o[tile0 * 64 + nn] = __float2bfloat16_rn(finish(f0[j], gs));
              o[tile1 * 64 + nn] = __float2bfloat16_rn(finish(f1[j], gs));
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ void unpack8(const uint4& v, float* f) {
  f[0] = bf_lo(v.x); f[1] = bf_hi(v.x); f[2] = bf_lo(v.y); f[3] = bf_hi(v.y);
  f[4] = bf_lo(v.z); f[5] = bf_hi(v.z); f[6] = bf_lo(v.w); f[7] = bf_hi(v.w);
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}

// out[t] = sum_k score[t,k] * norm(y[row(t,k)]); norm = rmsnorm of the bf16 expert output (weight first, or after)
__global__ void __launch_bounds__(256) final_kernel(const bf16* __restrict__ y, const int* __restrict__ slot_row, const float* __restrict__ scores,
                                                    const bf16* __restrict__ nw, bf16* __restrict__ out, float eps, int wfirst, int H) {
  __shared__ float rs[8];
  pdl_wait();
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = slot_row[tok * 8 + warp];
  float r = 0.f;
  if (row >= 0) {
    const uint4* yp = reinterpret_cast<const uint4*>(y + (size_t)row * H);
    const uint4* wp = reinterpret_cast<const uint4*>(nw);
    float ss = 0.f;
    for (int i = lane; i < H / 8; i += 32) {
      float xf[8], wf[8];
      unpack8(yp[i], xf);
      if (wfirst) unpack8(wp[i], wf);
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float v = wfirst ? xf[e] * wf[e] : xf[e]; ss += v * v; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    r = rsqrtf(ss / (float)H + eps);
  }
  if (lane == 0) rs[warp] = r;
  __syncthreads();
  for (int c = tid; c < H / 8; c += 256) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, wf[8];
    unpack8(reinterpret_cast<const uint4*>(nw)[c], wf);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int rk = slot_row[tok * 8 + k];
      if (rk < 0) continue;
      float xf[8];
      unpack8(reinterpret_cast<const uint4*>(y + (size_t)rk * H)[c], xf);
      const float sk = scores[tok * 8 + k], rr = rs[k];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] += (wfirst ? (xf[e] * wf[e]) * rr : (xf[e] * rr) * wf[e]) * sk;
    }
    uint4 o;
    o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);
    reinterpret_cast<uint4*>(out + (size_t)tok * H)[c] = o;
  }
}

template <typename... KArgs, typename... Args>
static void launch_k(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = b;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, k, args...);
}

}  // namespace okcmv

// x [T,K] bf16, ids [T,8] int32 global expert ids, scores [T,8] f32, w13/w2 Marlin int32, s13/s2 processed scales (fp8 bytes),
// g13/g2 bf16 [E] processed global scales, normw bf16 [K], out [T,K] bf16, inter [T*8,N] bf16, y [T*8,K] bf16, ibuf int32 scratch
void okc_v4d_run(torch::Tensor x, torch::Tensor ids, torch::Tensor scores, torch::Tensor w13, torch::Tensor s13, torch::Tensor g13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor normw, torch::Tensor out, torch::Tensor inter,
                 torch::Tensor y, torch::Tensor ibuf, int64_t lo, int64_t nloc, double eps, int64_t wfirst) {
  using namespace okcmv;
  const int T = (int)x.size(0);
  TORCH_CHECK(x.size(1) == OKC_K && out.size(1) == OKC_K && normw.numel() == OKC_K, "okc_v4d: hidden size mismatch");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && inter.scalar_type() == at::kBFloat16, "okc_v4d: bf16 only");
  TORCH_CHECK(nloc >= 1 && nloc <= MAXE && T >= 1 && T <= 1024, "okc_v4d: unsupported expert count or T");
  TORCH_CHECK(ids.is_contiguous() && scores.is_contiguous() && x.is_contiguous(), "okc_v4d: contiguous inputs");
  TORCH_CHECK(w13.size(1) == OKC_K / 16 && w13.size(2) == (int64_t)2 * OKC_N * 2, "okc_v4d: w13 is not a Marlin tensor of this size");
  TORCH_CHECK(w2.size(1) == OKC_N / 16 && w2.size(2) == (int64_t)OKC_K * 2, "okc_v4d: w2 is not a Marlin tensor of this size");
  TORCH_CHECK(ibuf.numel() >= M_INTS + 2 * 8 * T, "okc_v4d: scratch too small");
  int* meta = ibuf.data_ptr<int>();
  int* row_tok = meta + M_INTS;
  int* slot_row = row_tok + 8 * T;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gemm_kernel<true, OKC_K, 2 * OKC_N, 1, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<1, 16>());
    cudaFuncSetAttribute(gemm_kernel<false, OKC_N, OKC_K, 1, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<1, 16>());
    cudaFuncSetAttribute(gemm_kernel<true, OKC_K, 2 * OKC_N, 4, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<4, 8>());
    cudaFuncSetAttribute(gemm_kernel<false, OKC_N, OKC_K, 4, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of<4, 8>());
    attr = true;
  }
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const bool pdl = true;
  // One wave: __launch_bounds__(128, 2) allows two CTAs per SM; a CTA loops over (expert, tile) units.
  const int grid1 = std::min(MAXE * (OKC_N / 64), 2 * sms), grid2 = std::min(MAXE * (OKC_K / 128), 2 * sms);
  const int4* w13p = reinterpret_cast<const int4*>(w13.data_ptr());
  const uint8_t* s13p = reinterpret_cast<const uint8_t*>(s13.data_ptr());
  const bf16* g13p = reinterpret_cast<const bf16*>(g13.data_ptr());
  const int4* w2p = reinterpret_cast<const int4*>(w2.data_ptr());
  const uint8_t* s2p = reinterpret_cast<const uint8_t*>(s2.data_ptr());
  const bf16* g2p = reinterpret_cast<const bf16*>(g2.data_ptr());
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* interp = reinterpret_cast<bf16*>(inter.data_ptr());
  bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
  route_kernel<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), T, (int)lo, (int)nloc, meta, row_tok, slot_row);
  launch_k(gemm_kernel<true, OKC_K, 2 * OKC_N, 1, 16>, dim3(grid1), dim3(128), smem_of<1, 16>(), st, pdl, w13p, s13p, g13p, xp, interp, (const int*)meta, (const int*)row_tok);
  launch_k(gemm_kernel<true, OKC_K, 2 * OKC_N, 4, 8>, dim3(grid1), dim3(128), smem_of<4, 8>(), st, pdl, w13p, s13p, g13p, xp, interp, (const int*)meta, (const int*)row_tok);
  launch_k(gemm_kernel<false, OKC_N, OKC_K, 1, 16>, dim3(grid2), dim3(128), smem_of<1, 16>(), st, pdl, w2p, s2p, g2p, (const bf16*)interp, yp, (const int*)meta, (const int*)row_tok);
  launch_k(gemm_kernel<false, OKC_N, OKC_K, 4, 8>, dim3(grid2), dim3(128), smem_of<4, 8>(), st, pdl, w2p, s2p, g2p, (const bf16*)interp, yp, (const int*)meta, (const int*)row_tok);
  launch_k(final_kernel, dim3(T), dim3(256), 0, st, pdl, reinterpret_cast<const bf16*>(y.data_ptr()), (const int*)slot_row,
           (const float*)scores.data_ptr<float>(), reinterpret_cast<const bf16*>(normw.data_ptr()),
           reinterpret_cast<bf16*>(out.data_ptr()), (float)eps, (int)wfirst, (int)OKC_K);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &okc_v4d_run, "okc_v4d routed experts (device-side pass-size dispatch)"); }
