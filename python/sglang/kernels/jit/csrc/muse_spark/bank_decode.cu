// Fused NVFP4 (W4A16) MoE kernels for the decode and verify batches of Muse Spark. They read the
// expert bank that muse_spark_bank_moe.py packs at load: one stream of 128-wide K chunks per panel
// (16 gate + 16 up rows, or 32 down rows) whose per-lane words are mma.sync A fragments, plus E5M3
// block scales. Both kernel families end in the post-expert RMSNorm and the routing-weighted sum.
//
// r3g (1..32 tokens): two chained persistent kernels and a finalize, see its section below.
// r2l (1..512 tokens), one persistent kernel:
//  * every block computes the routing tables itself (deterministic token-ordered route lists in
//    shared memory), so no routing kernel and no ready flag;
//  * a task = (phase, expert, pass, row block of 32*MT rows, full K). A pass holds up to 8*NT
//    tokens of one expert (balanced split), so each weight fragment is dequantized once per pass
//    and reused for every token tile of the pass (the hot expert needs 2-3 passes, the others 1);
//  * weights AND activations stream through one cp.async shared-memory ring of D stages, so
//    D-1 stages (MT*KS*2.3 KB of weights each) are in flight per block;
//  * one task queue for GEMM1 (gate/up + SiLU), GEMM2 (down + norm statistics) and finalize,
//    ordered by expert size (largest first); GEMM2 tasks wait for their pass's GEMM1 tasks only
//    before loading activations.
// The Marlin MoE path's BF16 rounding points are kept: h (gate/up) and a are rounded to BF16, y is
// rounded to BF16, the norm statistics and the weighted sum are FP32.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#define DEVI __device__ __forceinline__

namespace r2l {

constexpr int H = 4096, I = 4096, E = 32, TOPK = 8, NCH = 32;
constexpr int GW1 = I / 16;   // gate/up panels per expert (16 gate + 16 up rows each)
constexpr int GW2 = H / 32;   // down panels per expert (32 rows each)
constexpr int MMAX = 512;     // tokens supported by the per-block routing tables
constexpr int MW = MMAX / 32; // bitmap words per expert
constexpr int MAXPG = 1024;   // pass slots for GEMM1 completion counters

struct Ctl {
  int claim, exited, done2, pad;
  int done1[MAXPG];
  int pairc[16 * MAXPG];   // phase-2 K-split pair arrivals (self-resetting)
};

DEVI void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
DEVI uint4 lds128(const uint4* p) {
  uint4 r;
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(s));
  return r;
}
DEVI uint2 lds64(const uint2* p) {
  uint2 r;
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(s));
  return r;
}
DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// One packed word -> four BF16 pairs (E2M1 * 2^-126) in the bank's bit layout.
DEVI void dq4(uint32_t q, uint32_t (&r)[4]) {
  r[0] = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  r[1] = __funnelshift_l(q, q, 14) & 0x81C081C0u;
  r[2] = __funnelshift_l(q, q, 20) & 0x81C081C0u;
  r[3] = (q & 0x80C080C0u) | (__funnelshift_l(q, q, 24) & 0x01000100u);
}
// E5M3 scale code in byte b of w -> BF16 pair of (scale * 2^100); selector 0x4040 + 0x0101 * b.
DEVI uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0u, sel) * 16u + 0x6C806C80u; }
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEVI void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
DEVI float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Marlin's epilogue rounding (marlin_moe/marlin_template.h write_result): the FP32 accumulator is
// rounded to BF16, then multiplied by the BF16 global scale and rounded again. 0: one rounding.
#ifndef MUSE_MARLIN_ROUNDING
#define MUSE_MARLIN_ROUNDING 1
#endif
DEVI float bf16_scaled(float acc, float gs) {
#if MUSE_MARLIN_ROUNDING
  return bf16r(bf16r(acc) * gs);
#else
  return bf16r(acc * gs);
#endif
}
// The same, ending in the BF16 value (stores); 0 keeps the single conversion of the plain product.
DEVI __nv_bfloat16 bf16_scaled_h(float acc, float gs) {
#if MUSE_MARLIN_ROUNDING
  return __float2bfloat16_rn(bf16r(acc) * gs);
#else
  return __float2bfloat16_rn(acc * gs);
#endif
}
// X row piece position: rows are 16 pieces of 16 B; keeps a quarter warp's 128-bit reads on
// 8 distinct bank groups.
DEVI int swz(int r, int p) { return p ^ (((p >> 3) & 1) << 1) ^ (r & 1); }

// Calls f(std::integral_constant<int, n>) for the runtime n, clamped to [K, N].
template <int K, int N, typename F> DEVI void dispatch_ntv(int n, F& f) {
  if constexpr (K < N) {
    if (n <= K) f(std::integral_constant<int, K>{});
    else dispatch_ntv<K + 1, N>(n, f);
  } else {
    f(std::integral_constant<int, K>{});
  }
}

// MT: panels (warps) per row block, KS: K splits over warps, NT: 8-token tiles per pass, D: ring
// stages, MINB: blocks per SM for the register budget, K2: K parts of a down (phase-2) task.
template <int MT, int KS, int NT, int D, int MINB, int K2>
__global__ void __launch_bounds__(MT * KS * 32, MINB)
r2l_kernel(const uint4* __restrict__ A1, const uint4* __restrict__ S1, const float* __restrict__ g1,
           const uint4* __restrict__ A2, const uint4* __restrict__ S2, const float* __restrict__ g2,
           const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw,
           const float* __restrict__ normw, int M, int local_start,
           Ctl* __restrict__ ctl, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ yb,
           float* __restrict__ ssp, __nv_bfloat16* __restrict__ out, float* __restrict__ part) {
  constexpr int NW = MT * KS, NTH = NW * 32, TMAX = 8 * NT;
  static_assert(K2 == 1 || KS == 1, "phase-2 K split needs KS == 1");
  constexpr int R1 = GW1 / MT, R2 = GW2 / MT;   // row blocks per expert and pass
  constexpr int CPS = NCH / KS;                 // chunks of 128 per K split
  constexpr int PPT = 4 * NT / MT;              // activation pieces per thread and chunk
  constexpr int XSLOT = KS * TMAX * 16;         // uint4 per activation stage
  constexpr int WSLOT = NW * 144;               // uint4 per weight stage (per warp 2 KB + 256 B)
  static_assert((4 * NT) % MT == 0 && PPT >= 1, "activation pieces must split evenly");
  static_assert(CPS >= D + 1, "the late claim needs D + 1 chunks per task");
  extern __shared__ __align__(128) uint4 smem[];
  uint4* xring = smem;
  uint4* wring = smem + D * XSLOT;
  float* red = reinterpret_cast<float*>(wring + D * WSLOT);
  uint16_t* s_list = reinterpret_cast<uint16_t*>(red + (KS - 1) * MT * 32 * 8 * NT);

  __shared__ unsigned s_bits[E * MW];
  __shared__ int s_wpre[E * MW];
  __shared__ int s_cnt[E], s_lbase[E], s_order[E], s_np[E], s_ps[E], s_pgb[E + 1];
  __shared__ int s_nt, s_npg, s_claim, s_ready, s_last;
  __shared__ float s_fw[TOPK];
  __shared__ int s_fr[TOPK];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // ---- routing tables (every block, deterministic) -------------------------------------------
  const int mw = (M + 31) >> 5;
  for (int i = tid; i < E * mw; i += NTH) s_bits[i] = 0u;
  __syncthreads();
  for (int r = tid; r < M * TOPK; r += NTH) {
    const int e = __ldg(ids + r) - local_start;
    if (e >= 0 && e < E) {
      const int tok = r >> 3;
      atomicOr(&s_bits[e * mw + (tok >> 5)], 1u << (tok & 31));
    }
  }
  __syncthreads();
  if (tid < E) {
    int run = 0;
    for (int w = 0; w < mw; ++w) {
      s_wpre[tid * mw + w] = run;
      run += __popc(s_bits[tid * mw + w]);
    }
    s_cnt[tid] = run;
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_lbase[lane] = incl - c;
    int rank = 0;
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      const int ck = __shfl_sync(0xffffffffu, c, k);
      rank += (ck > c) || (ck == c && k < lane);
    }
    s_order[rank] = lane;
    const int nt = __popc(__ballot_sync(0xffffffffu, c > 0));
    __syncwarp();
    const int cj = lane < nt ? s_cnt[s_order[lane]] : 0;
    const int np = cj > 0 ? (cj + TMAX - 1) / TMAX : 0;
    const int ps = np > 0 ? (cj + np - 1) / np : 0;
    int pincl = np;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pincl, o);
      if (lane >= o) pincl += v;
    }
    s_np[lane] = np;
    s_ps[lane] = ps;
    s_pgb[lane] = pincl - np;
    if (lane == 31) { s_pgb[32] = pincl; s_npg = pincl; }
    if (lane == 0) s_nt = nt;
  }
  __syncthreads();
  for (int r = tid; r < M * TOPK; r += NTH) {
    const int e = __ldg(ids + r) - local_start;
    if (e >= 0 && e < E) {
      const int tok = r >> 3, w = tok >> 5;
      const int rank = s_wpre[e * mw + w] + __popc(s_bits[e * mw + w] & ((1u << (tok & 31)) - 1u));
      s_list[s_lbase[e] + rank] = (uint16_t)r;
    }
  }
  __syncthreads();

  const int nt = s_nt, npg = s_npg;
  const int T2L = R2 * npg;                     // logical phase-2 tasks
  const int T1 = R1 * npg, T2 = T2L * K2;       // claimable tasks (phase 2 split in K2 parts)
  const int n_tasks = T1 + T2 + M;

  struct Task { int phase, e, rb, pg, lo, nv, kh, pair, nch; };
  auto decode = [&](int q) {
    Task k;
    int local, R;
    k.kh = 0;
    k.nch = CPS;
    if (q < T1) { k.phase = 1; local = q; R = R1; }
    else if (q < T1 + T2) {
      k.phase = 2; local = (q - T1) / K2; k.kh = (q - T1) - local * K2; R = R2;
      k.nch = CPS / K2;
    }
    else { k.phase = 3; k.e = 0; k.rb = q - T1 - T2; k.pg = 0; k.lo = 0; k.nv = 0; k.pair = 0; return k; }
    k.pair = local;
    int j = 0, hi = nt;
    while (j + 1 < hi) {
      const int mid = (j + hi) >> 1;
      if (s_pgb[mid] * R <= local) j = mid; else hi = mid;
    }
    const int np = s_np[j], ps = s_ps[j];
    const int lt = local - s_pgb[j] * R;
    k.rb = lt / np;
    const int pass = lt - k.rb * np;
    k.e = s_order[j];
    k.pg = s_pgb[j] + pass;
    k.lo = s_lbase[k.e] + pass * ps;
    k.nv = min(ps, s_cnt[k.e] - pass * ps);
    return k;
  };

  const int wc = warp % MT, ks = warp / MT;
  const int g = lane >> 2, t = lane & 3, xp = lane & 15;
  int xdst[PPT];
#pragma unroll
  for (int i = 0; i < PPT; ++i) {
    const int r = 2 * wc + (lane >> 4) + 2 * MT * i;
    xdst[i] = (ks * TMAX + r) * 16 + swz(r, xp);
  }
  const int kx = (2 * (t >> 1)) | (g & 1);
  int xrd[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) xrd[i] = (ks * TMAX + g) * 16 + 4 * t + (i ^ kx);

  // Per-task stream: this warp's chunk-0 weight / scale pointers and the activation source.
  struct Stream { const uint4* w; const uint4* s; const __nv_bfloat16* xb; };
  auto make_stream = [&](const Task& k) {
    Stream st;
    const size_t base = ((size_t)k.e * (k.phase == 1 ? GW1 : GW2) + k.rb * MT + wc) * NCH + ks * CPS + k.kh * k.nch;
    st.w = (k.phase == 1 ? A1 : A2) + base * 128 + lane;
    st.s = (k.phase == 1 ? S1 : S2) + base * 16 + (lane & 15);
    st.xb = k.phase == 1 ? x : inter;
    return st;
  };
  // Element offsets of this thread's activation pieces for a task (-1: padding row, not loaded).
  auto x_offsets = [&](const Task& k, int (&xo)[PPT]) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const int r = 2 * wc + (lane >> 4) + 2 * MT * i;
      if (r < k.nv) {
        const int route = s_list[k.lo + r];
        const int row = k.phase == 1 ? (route >> 3) : route;
        xo[i] = row * H + (ks * CPS + k.kh * k.nch) * 128 + xp * 8;
      } else {
        xo[i] = -1;
      }
    }
  };
  auto issue = [&](const Stream& st, const int (&xo)[PPT], int c, int slot, bool with_w, bool with_x) {
    if (with_w) {
      const uint4* ap = st.w + c * 128;
      uint4* dst = wring + slot * WSLOT + warp * 144 + lane;
#pragma unroll
      for (int v = 0; v < 4; ++v) cp_async16(dst + v * 32, ap + v * 32);
      if (lane < 16) cp_async16(dst + 128, st.s + c * 16);
    }
    if (with_x) {
      const __nv_bfloat16* xc = st.xb + c * 128;
      uint4* xd = xring + slot * XSLOT;
#pragma unroll
      for (int i = 0; i < PPT; ++i)
        if (xo[i] >= 0) cp_async16(xd + xdst[i], xc + xo[i]);
    }
  };

  if (tid == 0) s_claim = atomicAdd(&ctl->claim, 1);
  __syncthreads();
  int cur = s_claim;
  Task tc = decode(cur < n_tasks ? cur : 0);
  Task tn = tc;
  int nxt = n_tasks;
  Stream sc = make_stream(tc), sn = sc;
  int xo_c[PPT], xo_n[PPT];
#pragma unroll
  for (int i = 0; i < PPT; ++i) xo_c[i] = xo_n[i] = -1;
  int cs = 0;                 // ring slot of the next chunk to consume
  bool nx_deferred = false;   // next task's activation loads still owed

  if (cur < n_tasks && tc.phase < 3) {
    if (tc.phase == 2) {
      if (tid == 0)
        while (ld_acquire(ctl->done1 + tc.pg) < R1) __nanosleep(128);
      __syncthreads();
    }
    x_offsets(tc, xo_c);
#pragma unroll
    for (int d = 0; d < D - 1; ++d) {
      issue(sc, xo_c, d, d, true, true);
      cp_async_commit();
    }
  }

  // One GEMM task with a compile-time number of valid 8-token tiles.
  bool epi_done = true;
  auto gemm_task = [&](auto tag) {
    constexpr int NTV = decltype(tag)::value;
    const int nch = tc.nch;
    bool next_gemm = false, next_x_now = false;
    float acc0[NTV][4], acc1[NTV][4];
#pragma unroll
    for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc0[jj][i] = acc1[jj][i] = 0.f;

#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
      cp_async_wait<D - 2>();
      __syncthreads();
      // Late claim of the next task, spread over three chunks so that each step's shared
      // memory writes are ordered by the next chunk's barrier.
      if (c == nch - D - 1 && tid == 0) s_claim = atomicAdd(&ctl->claim, 1);
      if (c == nch - D) {
        nxt = s_claim;
        if (nxt < n_tasks) {
          tn = decode(nxt);
          if (tid == 0) s_ready = (tn.phase != 2) || (ld_acquire(ctl->done1 + tn.pg) >= R1);
        }
      }
      if (c == nch - D + 1) {
        next_gemm = nxt < n_tasks && tn.phase < 3;
        if (next_gemm) {
          sn = make_stream(tn);
          x_offsets(tn, xo_n);
          next_x_now = s_ready != 0;
          nx_deferred = !next_x_now;
        }
      }
      const int cn = c + D - 1;
      const int is = cs == 0 ? D - 1 : cs - 1;
      if (cn < nch) issue(sc, xo_c, cn, is, true, true);
      else if (next_gemm) issue(sn, xo_n, cn - nch, is, true, next_x_now);
      cp_async_commit();

      const uint4* xs = xring + cs * XSLOT;
      // cp.async stages hold [warp][2 KB weights + 256 B scales]
      const uint4* wsm = wring + cs * WSLOT + warp * 144;
      uint4 wv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) wv[v] = wsm[v * 32 + lane];
      const uint2 sw = reinterpret_cast<const uint2*>(wsm + 128)[lane];
      uint32_t sv[2][2][2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        sv[0][0][b] = sc2(sw.x, 0x4040u + 0x0101u * b);
        sv[0][1][b] = sc2(sw.x, 0x4242u + 0x0101u * b);
        sv[1][0][b] = sc2(sw.y, 0x4040u + 0x0101u * b);
        sv[1][1][b] = sc2(sw.y, 0x4242u + 0x0101u * b);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint4 xv[NTV];
#pragma unroll
        for (int jj = 0; jj < NTV; ++jj) xv[jj] = xs[xrd[i] + jj * 128];
        uint32_t q0g[4], q0h[4], q1g[4], q1h[4];
        dq4(word_of(wv[0], i), q0g);
        dq4(word_of(wv[1], i), q0h);
        dq4(word_of(wv[2], i), q1g);
        dq4(word_of(wv[3], i), q1h);
        const int b = i >> 1;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t a0[4], a1[4];
          a0[0] = bmul2(q0g[2 * sub], sv[0][0][b]);
          a0[1] = bmul2(q0h[2 * sub], sv[0][1][b]);
          a0[2] = bmul2(q0g[2 * sub + 1], sv[0][0][b]);
          a0[3] = bmul2(q0h[2 * sub + 1], sv[0][1][b]);
          a1[0] = bmul2(q1g[2 * sub], sv[1][0][b]);
          a1[1] = bmul2(q1h[2 * sub], sv[1][1][b]);
          a1[2] = bmul2(q1g[2 * sub + 1], sv[1][0][b]);
          a1[3] = bmul2(q1h[2 * sub + 1], sv[1][1][b]);
#pragma unroll
          for (int jj = 0; jj < NTV; ++jj) {
            const uint32_t b0 = sub ? xv[jj].z : xv[jj].x;
            const uint32_t b1 = sub ? xv[jj].w : xv[jj].y;
            mma16816(acc0[jj], a0, b0, b1);
            mma16816(acc1[jj], a1, b0, b1);
          }
        }
      }
      cs = cs + 1 == D ? 0 : cs + 1;
    }

    // K-split reduction through shared memory ([k][lane] so the stores are conflict free).
    if constexpr (KS > 1) {
      if (ks > 0) {
        float* dst = red + ((ks - 1) * MT + wc) * (8 * NT) * 32 + lane;
#pragma unroll
        for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dst[(jj * 8 + i) * 32] = acc0[jj][i];
            dst[(jj * 8 + 4 + i) * 32] = acc1[jj][i];
          }
      }
      __syncthreads();
      if (ks == 0) {
#pragma unroll
        for (int k2 = 1; k2 < KS; ++k2) {
          const float* src = red + ((k2 - 1) * MT + wc) * (8 * NT) * 32 + lane;
#pragma unroll
          for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              acc0[jj][i] += src[(jj * 8 + i) * 32];
              acc1[jj][i] += src[(jj * 8 + 4 + i) * 32];
            }
        }
      }
    }
    epi_done = true;
    if constexpr (K2 > 1) {
      if (tc.phase == 2) {
        constexpr int PW = 8 * NT * 32;  // floats per warp and part
        float* mine = part + ((size_t)(tc.pair * K2 + tc.kh) * NW + warp) * PW + lane;
#pragma unroll
        for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            mine[(jj * 8 + i) * 32] = acc0[jj][i];
            mine[(jj * 8 + 4 + i) * 32] = acc1[jj][i];
          }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          const int old = atomicAdd(ctl->pairc + tc.pair, 1);
          s_last = old == K2 - 1;
          if (old == K2 - 1) ctl->pairc[tc.pair] = 0;
          __threadfence();
        }
        __syncthreads();
        epi_done = s_last != 0;
        if (epi_done) {
          // fixed summation order over the K parts, whoever finishes last
          float s0[NTV][4], s1[NTV][4];
#pragma unroll
          for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
            for (int i = 0; i < 4; ++i) s0[jj][i] = s1[jj][i] = 0.f;
#pragma unroll
          for (int h = 0; h < K2; ++h) {
            const float* src = part + ((size_t)(tc.pair * K2 + h) * NW + warp) * PW + lane;
#pragma unroll
            for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                s0[jj][i] += h == tc.kh ? acc0[jj][i] : __ldcg(src + (jj * 8 + i) * 32);
                s1[jj][i] += h == tc.kh ? acc1[jj][i] : __ldcg(src + (jj * 8 + 4 + i) * 32);
              }
          }
#pragma unroll
          for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc0[jj][i] = s0[jj][i]; acc1[jj][i] = s1[jj][i]; }
        }
      }
    }
    if (ks == 0 && epi_done) {
      if (tc.phase == 1) {
        const float gs = __ldg(g1 + tc.e);
        const int nb = (tc.rb * MT + wc) * 16;
#pragma unroll
        for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int col = jj * 8 + 2 * t + (i & 1);
            if (col < tc.nv) {
              const int route = s_list[tc.lo + col];
              const float gt = bf16_scaled(acc0[jj][i], gs), up = bf16_scaled(acc1[jj][i], gs);
              inter[(size_t)route * I + nb + g + 8 * (i >> 1)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
            }
          }
      } else {
        const float gs = __ldg(g2 + tc.e);
        const int panel = tc.rb * MT + wc;
        const int nb = panel * 32;
        const float nw0 = __ldg(normw + nb + g), nw1 = __ldg(normw + nb + 8 + g);
        const float nw2 = __ldg(normw + nb + 16 + g), nw3 = __ldg(normw + nb + 24 + g);
#pragma unroll
        for (int jj = 0; jj < NTV; ++jj)
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int col = jj * 8 + 2 * t + u;
            const bool valid = col < tc.nv;
            const int route = valid ? (int)s_list[tc.lo + col] : 0;
            const float y0 = bf16_scaled(acc0[jj][u], gs), y1 = bf16_scaled(acc0[jj][2 + u], gs);
            const float y2 = bf16_scaled(acc1[jj][u], gs), y3 = bf16_scaled(acc1[jj][2 + u], gs);
            const float v0 = y0 * nw0, v1 = y1 * nw1, v2 = y2 * nw2, v3 = y3 * nw3;
            float part = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            if (valid) {
              __nv_bfloat16* yr = yb + (size_t)route * H + nb;
              yr[g] = __float2bfloat16(y0);
              yr[8 + g] = __float2bfloat16(y1);
              yr[16 + g] = __float2bfloat16(y2);
              yr[24 + g] = __float2bfloat16(y3);
            }
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            part += __shfl_xor_sync(0xffffffffu, part, 8);
            part += __shfl_xor_sync(0xffffffffu, part, 16);
            if (g == 0 && valid) ssp[(size_t)route * GW2 + panel] = part;
          }
      }
    }
  };

  while (cur < n_tasks) {
    if (tc.phase == 3) {
      // finalize token f: out[f] = sum over local routes of tw * v * rsqrt(mean(v^2) + eps),
      // v = y * (1 + w) in FP32 from the BF16 y.
      const int f = tc.rb;
      if (tid == 0)
        while (ld_acquire(&ctl->done2) < T2L) __nanosleep(256);
      __syncthreads();
      for (int s = warp; s < TOPK; s += NW) {
        const int r = f * TOPK + s;
        const int e = __ldg(ids + r) - local_start;
        const bool loc = e >= 0 && e < E;
        float ss = 0.f;
        if (loc)
          for (int p = lane; p < GW2; p += 32) ss += __ldcg(ssp + (size_t)r * GW2 + p);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) {
          s_fr[s] = loc ? r : -1;
          s_fw[s] = loc ? __ldg(tw + r) * rsqrtf(ss * (1.f / H) + 1e-8f) : 0.f;
        }
      }
      __syncthreads();
      for (int h8 = tid; h8 < H / 8; h8 += NTH) {
        float acc[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[q] = 0.f;
        const float4 n0 = __ldg(reinterpret_cast<const float4*>(normw) + 2 * h8);
        const float4 n1 = __ldg(reinterpret_cast<const float4*>(normw) + 2 * h8 + 1);
        const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
        for (int s = 0; s < TOPK; ++s) {
          if (s_fr[s] >= 0) {
            const uint4 v = __ldcg(reinterpret_cast<const uint4*>(yb + (size_t)s_fr[s] * H) + h8);
            const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
            const float w = s_fw[s];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[q]));
              acc[2 * q] += w * (p.x * nw[2 * q]);
              acc[2 * q + 1] += w * (p.y * nw[2 * q + 1]);
            }
          }
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
          ow[q] = *reinterpret_cast<uint32_t*>(&b);
        }
        reinterpret_cast<uint4*>(out + (size_t)f * H)[h8] = o;
      }
      __syncthreads();
      if (tid == 0) s_claim = atomicAdd(&ctl->claim, 1);
      __syncthreads();
      nxt = s_claim;
      if (nxt < n_tasks) tn = decode(nxt);
      nx_deferred = false;
    } else {
      dispatch_ntv<1, NT>((tc.nv + 7) >> 3, gemm_task);
      __syncthreads();
      if (tid == 0 && epi_done) {
        __threadfence();
        if (tc.phase == 1) atomicAdd(ctl->done1 + tc.pg, 1);
        else atomicAdd(&ctl->done2, 1);
      }
    }

    if (nxt >= n_tasks) break;
    // Rotate: the next task becomes current; its first D-1 chunks of weights are in flight.
    cur = nxt;
    tc = tn;
    sc = sn;
#pragma unroll
    for (int i = 0; i < PPT; ++i) xo_c[i] = xo_n[i];
    nxt = n_tasks;
    if (tc.phase < 3 && nx_deferred) {
      if (tid == 0)
        while (ld_acquire(ctl->done1 + tc.pg) < R1) __nanosleep(128);
      __syncthreads();
#pragma unroll
      for (int d = 0; d < D - 1; ++d) issue(sc, xo_c, d, cs + d >= D ? cs + d - D : cs + d, false, true);
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
    nx_deferred = false;
  }
  cp_async_wait<0>();

  // Last block out resets the control block for the next launch (and graph replay).
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&ctl->exited, 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < npg; ++i) ctl->done1[i] = 0;
      ctl->claim = 0;
      ctl->done2 = 0;
      __threadfence();
      ctl->exited = 0;
    }
  }
}

// Launches the persistent grid (every block that fits); returns its size, 0 if no block fits.
template <int MT, int KS, int NT, int D, int MINB, int K2>
static int launch(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
                  const torch::Tensor& A1, const torch::Tensor& S1, const torch::Tensor& g1,
                  const torch::Tensor& A2, const torch::Tensor& S2, const torch::Tensor& g2,
                  const torch::Tensor& normw, int local_start, torch::Tensor& ctl, torch::Tensor& out) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= MMAX, "r2l supports 1..", MMAX, " tokens");
  constexpr int NTH = MT * KS * 32, TMAX = 8 * NT;
  constexpr size_t ring = (size_t)D * (KS * TMAX * 16 + MT * KS * 144) * 16 + (size_t)(KS - 1) * MT * 32 * 8 * NT * 4;
  // route lists (uint16 per route) sized by M, so that small batches fit more blocks per SM
  const size_t smem = ring + (((size_t)M * TOPK * 2 + 15) / 16) * 16;
  constexpr size_t smem_max = ring + (size_t)MMAX * TOPK * 2;
  auto kern = r2l_kernel<MT, KS, NT, D, MINB, K2>;
  static int sms = -1;
  if (sms < 0) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const int static_smem = 8 * 1024;  // routing tables (static shared memory) and slack
    const int attr = (int)smem_max < optin - static_smem ? (int)smem_max : optin - static_smem;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, attr) != cudaSuccess) sms = 0;
    cudaGetLastError();
  }
  int per_sm = 0;
  if (sms > 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTH, smem);
  cudaGetLastError();
  const int grid = sms * per_sm;
  if (grid <= 0) return 0;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto inter = torch::empty({M * TOPK, I}, x.options());
  auto yb = torch::empty({M * TOPK, H}, x.options());
  auto ssp = torch::empty({M * TOPK, GW2}, x.options().dtype(torch::kFloat32));
  // fp32 K-split partials: [logical phase-2 task][part][warp][8 NT][32]; passes <= 32 + 8 M / TMAX
  const int64_t npg_max = E + (M * TOPK + TMAX - 1) / TMAX;
  auto part = torch::empty({K2 > 1 ? (GW2 / MT) * npg_max * K2 * MT * KS * 8 * NT * 32 : 1},
                           x.options().dtype(torch::kFloat32));
  kern<<<grid, NTH, smem, stream>>>(
      reinterpret_cast<const uint4*>(A1.data_ptr()), reinterpret_cast<const uint4*>(S1.data_ptr()),
      g1.data_ptr<float>(), reinterpret_cast<const uint4*>(A2.data_ptr()),
      reinterpret_cast<const uint4*>(S2.data_ptr()), g2.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), tw.data_ptr<float>(),
      normw.data_ptr<float>(), M, local_start, reinterpret_cast<Ctl*>(ctl.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), reinterpret_cast<__nv_bfloat16*>(yb.data_ptr()),
      ssp.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), part.data_ptr<float>());
  return grid;
}

// Programmatic dependent launch (sm_90): wait for / release the next kernel of the stream.
DEVI void pdl_wait_r3() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
DEVI void pdl_trigger_r3() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
static int r3s_major() {
  static int major = -1;
  if (major < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major;
}

// =============================================================================================
// r3g: decode batches (<= 32 tokens). Two persistent kernels, gate/up + SiLU and down + per-panel
// norm statistics, then a split finalize, chained with programmatic dependent launch:
//  * LA chunks of weights in flight per warp (register ring, LA divides D);
//  * every block routes for itself in shared memory (no route kernel, deterministic lists);
//  * the next task is claimed late (a few chunks before the end of the current one) so the
//    last tasks go to the blocks that finish first;
//  * the down kernel launches while the gate/up kernel runs: its blocks route, claim a task and
//    load its first LA-1 weight chunks, then wait only for the gate/up tasks of that task's pass
//    group, so they fill the gate/up kernel's tail;
//  * the finalize kernel resets every claim and completion counter (no exit counter, no fence).
// Rounding points as in r2l (h and a rounded to BF16, y FP32 of the BF16 down outputs).
// =============================================================================================
constexpr int R3G_MMAX = 32;

DEVI uint4 r3g_ldg(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEVI uint2 r3g_ldg2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
DEVI void r3g_cp16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(sz));
}
// Pass-group release / acquire (CUTLASS generic-barrier pattern: CTA barrier, then one thread publishes)
DEVI void r3g_release_add(int* p) {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(p) : "memory");
}
DEVI int r3g_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
constexpr int R3G_MAXPG = 256;  // pass-group completion counters (ctl + 8)

template <int MT> DEVI void r3g_group_sync(int ks) {
  if constexpr (MT == 1) {
    __syncwarp();
  } else {
    asm volatile("bar.sync %0, %1;" :: "r"(ks + 1), "n"(MT * 32) : "memory");
  }
}

// ctl: [0] gate/up claim counter, [1] down claim counter, [8 ..] finished gate/up tasks per pass
// group (all reset by the finalize kernel). The down kernel does not wait for the whole gate/up grid:
// its blocks (resident as gate/up blocks run out of tasks) wait per task for their pass group's
// gate/up tasks (DEP = gate/up tasks per pass group). Norm statistics are deterministic per-panel
// partials (ss = [route][GW2]) summed in a fixed order by the finalize kernel.
// MT: panels (warps) per row tile, NT: 8-token tiles per pass, KS: K splits over warps, D: X ring
// stages, LA: weight chunks in flight per warp, MINB: blocks per SM, GATED: gate/up (else down).
template <int MT, int NT, int KS, int D, int LA, int MINB, bool GATED, int DEP>
__global__ void __launch_bounds__(MT * KS * 32, MINB)
r3g_kernel(const uint4* __restrict__ A, const uint2* __restrict__ S, const float* __restrict__ gsc,
           const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, int M, int local_start,
           int* __restrict__ ctl, __nv_bfloat16* __restrict__ inter_out, float* __restrict__ y_out,
           const float* __restrict__ normw, float* __restrict__ ss) {
  constexpr int NTH = MT * KS * 32;
  constexpr int GW = GATED ? GW1 : GW2;
  constexpr int TILES = GW / MT;          // row tiles per expert
  constexpr int ROWS = 8 * NT;            // routed tokens per pass
  constexpr int CPS = NCH / KS;           // chunks per K split
  constexpr int WD = LA < D ? LA : D;     // weight chunks in flight per warp
  constexpr int PPT = 4 * NT / MT;        // X pieces each thread copies per chunk
  constexpr int SLOT = KS * ROWS * 16;    // uint4 per ring slot
  constexpr int CCLAIM = CPS - D - 1;     // chunk at which the next task is claimed
  static_assert(CPS % D == 0 && D % WD == 0, "ring depths must divide the chunks per split");
  static_assert(CCLAIM >= 0, "the late claim needs D + 1 chunks per K split");
  static_assert(PPT >= 1 && (4 * NT) % MT == 0, "X pieces must split evenly over a split's threads");
  extern __shared__ uint4 smem[];         // X ring [D][KS][ROWS][16 pieces], then the K-split reduction
  float* red = reinterpret_cast<float*>(smem + D * SLOT);
  __shared__ int s_claim;
  __shared__ int s_routes[2][ROWS];
  __shared__ unsigned s_bits[E];
  __shared__ unsigned char s_slot[E][R3G_MMAX];
  __shared__ unsigned char s_list[E][R3G_MMAX];
  __shared__ int s_cnt[E], s_touched[E], s_poff[E + 1], s_nt;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wc = warp % MT, ks = warp / MT;
  const int g = lane >> 2, t = lane & 3;
  int* done1 = ctl + 8;
  __shared__ int s_ready;
  if (GATED) {
    pdl_wait_r3();     // ids and x come from the previous kernel
    pdl_trigger_r3();  // the down kernel may now launch: it reads only ids before its own wait
  }

  // ---- routing (every block, deterministic token-ordered lists) --------------------------------
  if (tid < E) s_bits[tid] = 0u;
  __syncthreads();
  for (int r = tid; r < M * TOPK; r += NTH) {
    const int e = __ldcg(ids + r) - local_start;
    if (e >= 0 && e < E) {
      atomicOr(&s_bits[e], 1u << (r >> 3));
      s_slot[e][r >> 3] = (unsigned char)(r & 7);
    }
  }
  __syncthreads();
  if (warp == 0) {
    unsigned m = s_bits[lane];
    const int c = __popc(m);
    for (int k = 0; m != 0u; ++k) {
      const int tok = __ffs(m) - 1;
      m &= m - 1u;
      s_list[lane][k] = (unsigned char)(tok * 8 + s_slot[lane][tok]);
    }
    s_cnt[lane] = c;
    const unsigned tm = __ballot_sync(0xffffffffu, c > 0);
    const int pos = __popc(tm & ((1u << lane) - 1u));
    const int passes = (c + ROWS - 1) / ROWS;
    int incl = passes;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (c > 0) {
      s_touched[pos] = lane;
      s_poff[pos] = incl - passes;
    }
    if (lane == 31) {
      s_poff[__popc(tm)] = incl;
      s_nt = __popc(tm);
    }
  }
  int* counter = ctl + (GATED ? 0 : 1);
  __syncthreads();
  const int n_touched = s_nt;
  const int n_tasks = s_poff[n_touched] * TILES;
  if (tid == 0) s_claim = atomicAdd(counter, 1);
  __syncthreads();

  const int xp = lane & 15;
  int xdst[PPT];
#pragma unroll
  for (int i = 0; i < PPT; ++i) {
    const int r = 2 * wc + (lane >> 4) + 2 * MT * i;
    xdst[i] = (ks * ROWS + r) * 16 + swz(r, xp);
  }
  const int kx = (2 * (t >> 1)) | (g & 1);
  int xrd[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) xrd[i] = ks * ROWS * 16 + g * 16 + 4 * t + (i ^ kx);

  struct Task { int e, tile, pass, nv, pg; };
  auto decode = [&](int task) {
    int j = 0, hi = n_touched;
    while (j + 1 < hi) {
      const int mid = (j + hi) >> 1;
      if (s_poff[mid] * TILES <= task) j = mid;
      else hi = mid;
    }
    const int np = s_poff[j + 1] - s_poff[j];
    const int local = task - s_poff[j] * TILES;
    Task r;
    r.e = s_touched[j];
    r.tile = local / np;
    r.pass = local - r.tile * np;
    r.nv = min(ROWS, s_cnt[r.e] - r.pass * ROWS);
    r.pg = s_poff[j] + r.pass;
    return r;
  };
  auto fill_routes = [&](const Task& tk, int buf) {
    if (tid < ROWS) {
      const int idx = tk.pass * ROWS + tid;
      s_routes[buf][tid] = idx < s_cnt[tk.e] ? (int)s_list[tk.e][idx] : -1;
    }
  };
  auto stream_base = [&](const Task& tk) {
    return ((size_t)tk.e * GW + tk.tile * MT + wc) * NCH + ks * CPS;
  };
  auto x_offsets = [&](int buf, int (&xo)[PPT]) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const int route = s_routes[buf][2 * wc + (lane >> 4) + 2 * MT * i];
      const int row = GATED ? (route >> 3) : route;
      xo[i] = route < 0 ? -1 : row * H + ks * CPS * 128 + xp * 8;
    }
  };
  auto issue_w = [&](size_t base, int c, uint4 (&ra)[4], uint2& rs) {
    const uint4* Ap = A + (base + c) * 128 + lane;
#pragma unroll
    for (int v = 0; v < 4; ++v) ra[v] = r3g_ldg(Ap + v * 32);
    rs = r3g_ldg2(S + (base + c) * 32 + lane);
  };
  auto issue_x = [&](const int (&xo)[PPT], int c, int slot) {
    const __nv_bfloat16* Xc = X + c * 128;
#pragma unroll
    for (int i = 0; i < PPT; ++i)
      if (xo[i] >= 0) r3g_cp16(smem + slot * SLOT + xdst[i], Xc + xo[i], true);
  };

  int cur = s_claim;
  int nxt = n_tasks;
  Task tc = {0, 0, 0, 0, 0};
  if (n_tasks > 0) tc = decode(cur < n_tasks ? cur : 0);  // no decode of an empty task list
  Task tn = tc;
  if (cur < n_tasks) fill_routes(tc, 0);
  size_t base_c = stream_base(tc), base_n = base_c;
  uint4 ra[WD][4];
  uint2 rs[WD];
  if (cur < n_tasks) {
#pragma unroll
    for (int d = 0; d < WD - 1; ++d) issue_w(base_c, d, ra[d], rs[d]);
  }
  if (!GATED) {
    pdl_trigger_r3();  // the finalize kernel waits for this grid (which waits for gate/up at its end)
    if (cur < n_tasks && tid == 0)
      while (r3g_acquire(done1 + tc.pg) < DEP) __nanosleep(64);
  }
  __syncthreads();
  if (cur >= n_tasks) {
    if (!GATED) pdl_wait_r3();
    return;
  }
  int xo_c[PPT], xo_n[PPT];
  x_offsets(0, xo_c);
#pragma unroll
  for (int i = 0; i < PPT; ++i) xo_n[i] = -1;
#pragma unroll
  for (int d = 0; d < D - 1; ++d) {
    issue_x(xo_c, d, d);
    cp_async_commit();
  }

  int buf = 0;
  bool nx_ready = true;
  while (true) {
    const int ntv = (tc.nv + 7) >> 3;
    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (int jj = 0; jj < NT; ++jj)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc0[jj][i] = acc1[jj][i] = 0.f;
    bool has_next;

#pragma unroll 1
    for (int c0 = 0; c0 < CPS; c0 += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        const int c = c0 + d;
        cp_async_wait<D - 2>();
        // late claim of the next task (CTA-wide steps at three consecutive chunks)
        if (c == CCLAIM) {
          if (tid == 0) s_claim = atomicAdd(counter, 1);
        } else if (c == CCLAIM + 1) {
          __syncthreads();
          nxt = s_claim;
          if (nxt < n_tasks) {
            tn = decode(nxt);
            base_n = stream_base(tn);
            fill_routes(tn, buf ^ 1);
            if (!GATED && tid == 0) s_ready = r3g_acquire(done1 + tn.pg) >= DEP;
          }
        } else if (c == CCLAIM + 2) {
          __syncthreads();
          if (nxt < n_tasks) x_offsets(buf ^ 1, xo_n);
          if (!GATED) nx_ready = nxt >= n_tasks || s_ready != 0;
        }
        r3g_group_sync<MT>(ks);
        has_next = nxt < n_tasks && c >= CCLAIM + 2;
        const int cnw = c + WD - 1;
        const int ldw = (d + WD - 1) % WD;
        if (cnw < CPS)
          issue_w(base_c, cnw, ra[ldw], rs[ldw]);
        else if (has_next)
          issue_w(base_n, cnw - CPS, ra[ldw], rs[ldw]);
        const int cn = c + D - 1;
        const int ld = (d + D - 1) % D;
        if (cn < CPS)
          issue_x(xo_c, cn, ld);
        else if (has_next && (GATED || nx_ready))
          issue_x(xo_n, cn - CPS, ld);
        cp_async_commit();

        const uint4* xs = smem + d * SLOT;
        const uint2 rsw = rs[d % WD];
        uint32_t sv[2][2][2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          sv[0][0][b] = sc2(rsw.x, 0x4040u + 0x0101u * b);
          sv[0][1][b] = sc2(rsw.x, 0x4242u + 0x0101u * b);
          sv[1][0][b] = sc2(rsw.y, 0x4040u + 0x0101u * b);
          sv[1][1][b] = sc2(rsw.y, 0x4242u + 0x0101u * b);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint4 xv[NT];
#pragma unroll
          for (int jj = 0; jj < NT; ++jj)
            if (jj < ntv) xv[jj] = lds128(xs + xrd[i] + jj * 128);
          uint32_t q0g[4], q0h[4], q1g[4], q1h[4];
          dq4(word_of(ra[d % WD][0], i), q0g);
          dq4(word_of(ra[d % WD][1], i), q0h);
          dq4(word_of(ra[d % WD][2], i), q1g);
          dq4(word_of(ra[d % WD][3], i), q1h);
          const int b = i >> 1;
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            uint32_t a0[4], a1[4];
            a0[0] = bmul2(q0g[2 * sub], sv[0][0][b]);
            a0[1] = bmul2(q0h[2 * sub], sv[0][1][b]);
            a0[2] = bmul2(q0g[2 * sub + 1], sv[0][0][b]);
            a0[3] = bmul2(q0h[2 * sub + 1], sv[0][1][b]);
            a1[0] = bmul2(q1g[2 * sub], sv[1][0][b]);
            a1[1] = bmul2(q1h[2 * sub], sv[1][1][b]);
            a1[2] = bmul2(q1g[2 * sub + 1], sv[1][0][b]);
            a1[3] = bmul2(q1h[2 * sub + 1], sv[1][1][b]);
#pragma unroll
            for (int jj = 0; jj < NT; ++jj) {
              if (jj < ntv) {
                const uint32_t b0 = sub ? xv[jj].z : xv[jj].x;
                const uint32_t b1 = sub ? xv[jj].w : xv[jj].y;
                mma16816(acc0[jj], a0, b0, b1);
                mma16816(acc1[jj], a1, b0, b1);
              }
            }
          }
        }
      }
    }

    // K-split reduction through shared memory (the rings keep streaming the next task).
    if (ks > 0) {
      float* dst = red + (((ks - 1) * MT + wc) * 32 + lane) * (8 * NT);
#pragma unroll
      for (int jj = 0; jj < NT; ++jj)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dst[jj * 8 + i] = acc0[jj][i];
          dst[jj * 8 + 4 + i] = acc1[jj][i];
        }
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
        const float* src = red + (((k2 - 1) * MT + wc) * 32 + lane) * (8 * NT);
#pragma unroll
        for (int jj = 0; jj < NT; ++jj)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[jj][i] += src[jj * 8 + i];
            acc1[jj][i] += src[jj * 8 + 4 + i];
          }
      }
      const float gs = __ldg(gsc + tc.e);
      const int gw = tc.tile * MT + wc;
      if (GATED) {
        const int nb = gw * 16;
#pragma unroll
        for (int jj = 0; jj < NT; ++jj)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = g + 8 * (i >> 1);
            const int route = s_routes[buf][jj * 8 + 2 * t + (i & 1)];
            if (route >= 0) {
              const float gt = bf16_scaled(acc0[jj][i], gs), up = bf16_scaled(acc1[jj][i], gs);
              const float h = gt / (1.f + __expf(-gt)) * up;
              inter_out[(size_t)route * I + nb + row] = __float2bfloat16(h);
            }
          }
      } else {
        const int nb = gw * 32;
        const float nw0 = __ldg(normw + nb + g), nw1 = __ldg(normw + nb + g + 8);
        const float nw2 = __ldg(normw + nb + 16 + g), nw3 = __ldg(normw + nb + 24 + g);
#pragma unroll
        for (int jj = 0; jj < NT; ++jj)
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int route = s_routes[buf][jj * 8 + 2 * t + u];
            const float y0 = bf16_scaled(acc0[jj][u], gs) * nw0, y1 = bf16_scaled(acc0[jj][2 + u], gs) * nw1;
            const float y2 = bf16_scaled(acc1[jj][u], gs) * nw2, y3 = bf16_scaled(acc1[jj][2 + u], gs) * nw3;
            float part = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
            if (route >= 0) {
              float* yr = y_out + (size_t)route * H + nb;
              yr[g] = y0; yr[g + 8] = y1; yr[16 + g] = y2; yr[24 + g] = y3;
            }
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            part += __shfl_xor_sync(0xffffffffu, part, 8);
            part += __shfl_xor_sync(0xffffffffu, part, 16);
            if (g == 0 && route >= 0) ss[(size_t)route * GW2 + gw] = part;  // deterministic per-panel partials
          }
      }
    }
    if (GATED) {
      __syncthreads();  // every inter row of this task is stored
      if (tid == 0) r3g_release_add(done1 + tc.pg);
    }
    if (!(nxt < n_tasks)) break;
    // Rotate: the next task's first chunks are already in flight.
    __syncthreads();  // the epilogue's s_routes reads finish before the buffer is reused
    cur = nxt;
    tc = tn;
    base_c = base_n;
#pragma unroll
    for (int i = 0; i < PPT; ++i) xo_c[i] = xo_n[i];
    buf ^= 1;
    nxt = n_tasks;
    if (!GATED && !nx_ready) {
      // the next task's activation chunks were held back: wait for its pass group, then load them
      if (tid == 0)
        while (r3g_acquire(done1 + tc.pg) < DEP) __nanosleep(64);
      __syncthreads();
#pragma unroll
      for (int d = 0; d < D - 1; ++d) issue_x(xo_c, d, d);
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      nx_ready = true;
    }
  }
  cp_async_wait<0>();
  if (!GATED) pdl_wait_r3();  // completes only after the gate/up grid (stream order for the finalize)
}

// Split finalize (4 blocks per token, one float4 per thread): sums the per-panel norm partials,
// applies the norm and routing weights, and resets the claim and pass-group counters.
__global__ void __launch_bounds__(256) r3g_finalize(const int* __restrict__ ids, const float* __restrict__ tw,
                                                    const float* __restrict__ ss, const float* __restrict__ y,
                                                    __nv_bfloat16* __restrict__ out, int local_start,
                                                    int* __restrict__ ctl) {
  __shared__ float s_w[TOPK];
  __shared__ int s_r[TOPK];
  const int tk = blockIdx.x >> 2;
  pdl_wait_r3();
  pdl_trigger_r3();
  if (blockIdx.x == 0) {
    if (threadIdx.x == 0) ctl[1] = 0;
    if (threadIdx.x == 1) ctl[0] = 0;
    for (int i = threadIdx.x; i < R3G_MAXPG; i += blockDim.x) ctl[8 + i] = 0;
  }
  {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;  // 8 warps: warp s = route slot s
    const int r = tk * TOPK + w;
    const int e = __ldcg(ids + r) - local_start;
    const bool loc = e >= 0 && e < E;
    float v = 0.f;
    if (loc) {
      const float* p = ss + (size_t)r * GW2 + lane;
#pragma unroll
      for (int k = 0; k < GW2 / 32; ++k) v += __ldcg(p + 32 * k);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      s_w[w] = loc ? __ldcg(tw + r) * rsqrtf(v * (1.f / H) + 1e-8f) : 0.f;
      s_r[w] = loc ? r : -1;
    }
  }
  __syncthreads();
  const int h4 = (blockIdx.x & 3) * (H / 16) + threadIdx.x;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    if (s_r[s] >= 0) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t)s_r[s] * H) + h4);
      const float w = s_w[s];
      acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
    }
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(acc.x, acc.y), hi = __floats2bfloat162_rn(acc.z, acc.w);
  uint2 pk;
  pk.x = *reinterpret_cast<uint32_t*>(&lo);
  pk.y = *reinterpret_cast<uint32_t*>(&hi);
  reinterpret_cast<uint2*>(out + (size_t)tk * H)[h4] = pk;
}

template <typename... KArgs, typename... Args>
static void r3g_launch(void (*kern)(KArgs...), int grid, int block, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(grid);
  lc.blockDim = dim3(block);
  lc.dynamicSmemBytes = smem;
  lc.stream = st;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = la;
  lc.numAttrs = r3s_major() >= 9 ? 1 : 0;
  cudaLaunchKernelEx(&lc, kern, static_cast<KArgs>(args)...);
}

template <int MT, int NT, int KS, int D, int LA, int MINB, bool GATED, int DEP>
static int r3g_grid(size_t& smem) {
  smem = (size_t)D * KS * (8 * NT) * 16 * sizeof(uint4) + (size_t)(KS - 1) * MT * 32 * 8 * NT * sizeof(float);
  static int grid = -1;
  if (grid < 0) {
    auto kern = r3g_kernel<MT, NT, KS, D, LA, MINB, GATED, DEP>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    // the occupancy below assumes the largest shared-memory carveout; without this hint the
    // driver may pick a smaller one and fit fewer blocks per SM than the persistent grid has
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int per_sm = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, MT * KS * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaGetLastError();
    grid = sms * per_sm;
  }
  return grid;
}

// gate/up config (MT1, KS1, D1, LA1, MB1), down config (MT2, KS2, D2, LA2, MB2), shared NT.
// Returns the gate/up grid size, 0 if a kernel of the chain does not fit on this device.
template <int NT, int MT1, int KS1, int D1, int LA1, int MB1, int MT2, int KS2, int D2, int LA2, int MB2>
static int r3g_run(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
                   const torch::Tensor& A1, const torch::Tensor& S1, const torch::Tensor& g1,
                   const torch::Tensor& A2, const torch::Tensor& S2, const torch::Tensor& g2,
                   const torch::Tensor& normw, int local_start, torch::Tensor& ctl, torch::Tensor& out) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= R3G_MMAX, "r3g supports 1..", R3G_MMAX, " tokens");
  size_t sm1 = 0, sm2 = 0;
  constexpr int DEP = GW1 / MT1;  // gate/up tasks per pass group
  const int grid1 = r3g_grid<MT1, NT, KS1, D1, LA1, MB1, true, 0>(sm1);
  const int grid2 = r3g_grid<MT2, NT, KS2, D2, LA2, MB2, false, DEP>(sm2);
  if (grid1 <= 0 || grid2 <= 0) return 0;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto fopt = x.options().dtype(torch::kFloat32);
  torch::Tensor ss = torch::empty({M * TOPK * GW2}, fopt);
  torch::Tensor inter = torch::empty({M * TOPK, I}, x.options());
  torch::Tensor y = torch::empty({M * TOPK, H}, fopt);
  int* c = ctl.data_ptr<int>();
  r3g_launch(r3g_kernel<MT1, NT, KS1, D1, LA1, MB1, true, 0>, grid1, MT1 * KS1 * 32, sm1, stream,
             reinterpret_cast<const uint4*>(A1.data_ptr()), reinterpret_cast<const uint2*>(S1.data_ptr()),
             g1.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), M,
             local_start, c, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), (float*)nullptr,
             (const float*)nullptr, ss.data_ptr<float>());
  r3g_launch(r3g_kernel<MT2, NT, KS2, D2, LA2, MB2, false, DEP>, grid2, MT2 * KS2 * 32, sm2, stream,
             reinterpret_cast<const uint4*>(A2.data_ptr()), reinterpret_cast<const uint2*>(S2.data_ptr()),
             g2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()), ids.data_ptr<int>(), M,
             local_start, c, (__nv_bfloat16*)nullptr, y.data_ptr<float>(), normw.data_ptr<float>(),
             ss.data_ptr<float>());
  r3g_launch(r3g_finalize, 4 * M, 256, 0, stream, ids.data_ptr<int>(), tw.data_ptr<float>(), ss.data_ptr<float>(),
             y.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), local_start, c);
  return grid1;
}
}  // namespace r2l

// Kernel configurations, selected by position (muse_spark_bank_moe.py mirrors the names).
// r2l: (name, MT, KS, NT, D, MINB, K2).
#define R2L_CONFIGS(X)                  \
  X(R2L_FULL_K_DOWN, 8, 1, 4, 3, 2, 1) \
  X(R2L_SPLIT_K_DOWN, 8, 1, 4, 3, 2, 2)
// r3g: (name, NT, gate/up MT, KS, D, LA, MINB, down MT, KS, D, LA, MINB).
#define R3G_CONFIGS(X)                              \
  X(R3G_ONE_TILE, 1, 2, 2, 4, 4, 3, 2, 2, 4, 4, 3) \
  X(R3G_TWO_TILES, 2, 2, 2, 4, 2, 4, 2, 2, 4, 2, 4)
#define CONFIG_NAME(name, ...) name,
enum R2lConfig : int64_t { R2L_CONFIGS(CONFIG_NAME) };
enum R3gConfig : int64_t { R3G_CONFIGS(CONFIG_NAME) };
#undef CONFIG_NAME

// out = sum over the local routes of w * rmsnorm(normw * expert(x)) for 1..512 tokens; returns the
// grid size, 0 if the configuration does not fit on this device.
int64_t r2l_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor A1, torch::Tensor S1,
                    torch::Tensor g1, torch::Tensor A2, torch::Tensor S2, torch::Tensor g2, torch::Tensor normw,
                    int64_t local_start, torch::Tensor out, int64_t config, torch::Tensor ctl) {
  const at::cuda::CUDAGuard guard(x.device());
  switch (config) {
#define R2L_CASE(name, MT, KS, NT, D, MB, K2) \
    case name: return r2l::launch<MT, KS, NT, D, MB, K2>(x, ids, tw, A1, S1, g1, A2, S2, g2, normw, (int)local_start, ctl, out);
    R2L_CONFIGS(R2L_CASE)
#undef R2L_CASE
    default: TORCH_CHECK(false, "unknown r2l config ", config);
  }
  return 0;
}

// The same for 1..32 tokens.
int64_t r3g_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor A1, torch::Tensor S1,
                    torch::Tensor g1, torch::Tensor A2, torch::Tensor S2, torch::Tensor g2, torch::Tensor normw,
                    int64_t local_start, torch::Tensor out, int64_t config, torch::Tensor ctl) {
  const at::cuda::CUDAGuard guard(x.device());
  switch (config) {
#define R3G_CASE(name, NT, MT1, KS1, D1, LA1, MB1, MT2, KS2, D2, LA2, MB2) \
    case name: return r2l::r3g_run<NT, MT1, KS1, D1, LA1, MB1, MT2, KS2, D2, LA2, MB2>(x, ids, tw, A1, S1, g1, A2, S2, g2, normw, (int)local_start, ctl, out);
    R3G_CONFIGS(R3G_CASE)
#undef R3G_CASE
    default: TORCH_CHECK(false, "unknown r3g config ", config);
  }
  return 0;
}
