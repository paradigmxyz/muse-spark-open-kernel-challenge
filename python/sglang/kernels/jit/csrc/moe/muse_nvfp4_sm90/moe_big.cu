// Routed NVFP4 experts for Muse Spark on SM90 (H100/H200): moe_big, one persistent launch per call.
// Phase 0 routes and gathers this rank's (token, expert) rows, phase 1 runs W13 + SiLU, phase 2 runs W2
// and the weight-first post-expert RMSNorm, and finish sums each token's experts. Weight layout: see
// kernels/ops/moe/muse_nvfp4_sm90.py.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define KD 4096

struct Params {
  CUtensorMap tmx[6], tmi[6];  // xs, inter: boxes of 64 x {8..96} rows
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* pw;
  __nv_bfloat16* out;
  __nv_bfloat16* inter;
  float* ybuf;
  int* sync;
  __nv_bfloat16* xs;
  int bs, lstart, lcount;
};

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) {
  return __funnelshift_r(x, x, s);
}
// bf16x2 multiply by one half of s, broadcast
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a),
                       y = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(x, __low2bfloat162(y));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a),
                       y = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(x, __high2bfloat162(y));
  return *reinterpret_cast<const uint32_t*>(&r);
}
// One k16 step's A fragment. Scale words hold the even step's bytes at bits 4..11 and 20..27, the odd's at
// 12..19 and 28..3: w & 0x0FF00FF0 | 0x5000 (bias from constant memory: one LOP3) is bf16x2 scale * 2^40.
__constant__ uint32_t c_sbias = 0x50005000u;
__device__ __forceinline__ uint32_t big_scale(uint32_t wp, int odd) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(d) : "r"(odd ? rotr(wp, 8) : wp), "r"(c_sbias));
  return d;
}
// IMAD multipliers in constant memory, so the shifts stay on the FMA pipe instead of the busy ALU pipe.
__constant__ uint32_t c_mul[3] = {4u, 64u, 16u};
// Code words (XOR layout): registers T & (w ^ w << 2), T & (w ^ w << 6), T & rotl(w, 8), T & rotl(w, 12),
// T = 0x81C081C0.
__device__ __forceinline__ void dq_frag_s(uint32_t w, uint32_t s2, uint32_t* a) {
  const uint32_t v1 = w * c_mul[0], v2 = w * c_mul[1];
  a[0] = bmul_lo((w ^ v1) & 0x81C081C0u, s2);
  a[1] = bmul_hi((w ^ v2) & 0x81C081C0u, s2);
  a[2] = bmul_lo(__funnelshift_l(w, w, 8) & 0x81C081C0u, s2);
  a[3] = bmul_hi(__funnelshift_l(w, w, 12) & 0x81C081C0u, s2);
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// ---------------------------------------------------------------------------------------------
// An item is (expert, block of 16 tiles x 16 rows, token pass); its 16 consumer warps take a tile each over
// all of K, fed through a BG_STAGES ring by a producer warp with TMA (weights as bulk copies, token rows as
// 128B-swizzled tensor-map boxes from expert-sorted buffers). CTAs take items from one queue, planned per
// call from the routing, longest first.
#define BG_NC 16                       // consumer warps
#define BG_THREADS ((BG_NC + 2) * 32)  // + the producer warp and the signaler warp
#define BG_STAGES 4
#define BG_STAGE 53248
#define BG_NP 64
#define BG_ACH (16 * 1152)  // a stage's codes and scales per 128 of K
#define BG_MAXBS 512
#define BG_KP 4  // the last experts' phase-2 items take KD / BG_KP of K (partials added into ybuf)
#define BG_ILV 1
// Up to this many tokens nearly every expert gets at most one 8-token tile (cost 8), so the cost order is flat and
// interleaving its two ends balances nothing (value chosen empirically); larger calls interleave.
#define BG_ILV_MIN_T 32
#define BG_KPTAIL 4
#define BG_SYNC_P2 192  // sync[192 + e]: expert e's phase-2 items done
#define BG_SYNC_P1 64   // sync[64 + 4 e + kp]: its phase-1 items, K part kp

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void red_add4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void st4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
// L2 policies: the weights stream through once (evict first); token rows, inter and ybuf stay.
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void
tma3d_hint(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, "
      "%4}], [%5], %6;" ::"r"(dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ void
bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
// wgmma fence / commit / wait, and the descriptor of a K-major 128B-swizzled operand (atoms 1024 B apart).
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
template <int N>
__device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(r[i])::"memory");
}
// wgmma_n<N>(d, a, desc): D[64 x N] += A[64 x 16] (bf16, registers) x B[16 x N] (bf16, K-major smem)
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define WG_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)
template <>
__device__ __forceinline__ void wgmma_n<16>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
      "p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<24>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, "
      "%13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<32>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<40>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12), WG_D4(16)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<48>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12), WG_D4(16), WG_D4(20)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<56>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, "
      "0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12), WG_D4(16), WG_D4(20), WG_D4(24)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<64>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, "
      "%35}, %36, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12), WG_D4(16), WG_D4(20), WG_D4(24), WG_D4(28)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<80>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : WG_D4(0), WG_D4(4), WG_D4(8), WG_D4(12), WG_D4(16), WG_D4(20), WG_D4(24), WG_D4(28), WG_D4(32), WG_D4(36)
      : WG_IN);
}
template <>
__device__ __forceinline__ void wgmma_n<96>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, "
      "%35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : WG_D4(0),
        WG_D4(4),
        WG_D4(8),
        WG_D4(12),
        WG_D4(16),
        WG_D4(20),
        WG_D4(24),
        WG_D4(28),
        WG_D4(32),
        WG_D4(36),
        WG_D4(40),
        WG_D4(44)
      : WG_IN);
}

// Phase 0, in every CTA: per local expert its pair count and first sorted position, the touched experts, and
// each pair's sorted position (pos, 0xFFFF if not local; srt its inverse), the same in every CTA.
#define RS_RK 4  // chunks per warp held in registers: 18 warps cover T 288
template <int BK>
__device__ __forceinline__ void rs_prefetch(const Params& P, int (&ev)[RS_RK]) {
  constexpr int nw = BG_THREADS >> 5, RK = !BK ? RS_RK : BK == 128 ? 2 : 4;  // RK: chunks per warp that can hold pairs
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, np = P.bs * 8;
  const int ls = P.lstart;
#pragma unroll
  for (int k = 0; k < RS_RK; ++k) {
    const int p = (warp + k * nw) * 32 + lane;
    ev[k] = k < RK && p < np ? P.ids[p] - ls : -1;
  }
}
template <int BK, int X>
__device__ __forceinline__ void route_sorted(
    const Params& P,
    int* s_cnt,
    int* s_off,
    int* s_texp,
    int* s_D,
    uint16_t* pos,
    uint16_t* srt,
    uint16_t* cc,
    const int (&ev)[RS_RK]) {
  __shared__ int s_part[8][32];
  constexpr int nw = BG_THREADS >> 5,
                RK = !BK         ? RS_RK
                     : BK == 128 ? 2
                                 : 4,
                SH = BK == 128 ? 2 : 3;  // SH: a scan part is 1 << SH chunks (BK / 32)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int np = P.bs * 8, nch = (np + 31) >> 5, lc = BK ? 32 : P.lcount;
  auto has = [&](int k) { return k < RK && warp + k * nw < nch; };
  if constexpr ((X & 1) != 0) {
#pragma unroll
    for (int z = 0; z < RK; ++z) {
      const int i = tid + z * BG_THREADS;
      if (i < nch * 32) cc[i] = 0;
    }
  } else {
    for (int i = tid; i < nch * 32; i += BG_THREADS)
      cc[i] = 0;
  }
  __syncthreads();
  auto pass1 = [&](int ch, int e) {
    const bool loc = (unsigned)e < (unsigned)lc;
    const unsigned peers = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (loc && (peers & ((1u << lane) - 1u)) == 0) cc[ch * 32 + e] = (uint16_t)__popc(peers);
  };
#pragma unroll
  for (int k = 0; k < RS_RK; ++k)
    if (has(k)) pass1(warp + k * nw, ev[k]);
  if constexpr (BK == 0)
    for (int ch = warp + RS_RK * nw; ch < nch; ch += nw) {
      const int p = ch * 32 + lane;
      pass1(ch, p < np ? P.ids[p] - P.lstart : -1);
    }
  __syncthreads();
  if (tid < 256) {  // exclusive scan of cc[.][e] over chunks: 8 parts per expert
    const int e = tid & 31, part = tid >> 5, c0 = BK ? part << SH : part * nch / 8,
              c1 = BK ? min((part + 1) << SH, nch) : (part + 1) * nch / 8;
    int run = 0;
    for (int ch = c0; ch < c1; ++ch) {
      const int v = cc[ch * 32 + e];
      cc[ch * 32 + e] = (uint16_t)run;
      run += v;
    }
    s_part[part][e] = run;
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int part = 0; part < 8; ++part) {
      const int v = s_part[part][lane];
      s_part[part][lane] = c;
      c += v;
    }
    if (lane >= lc) c = 0;
    s_cnt[lane] = c;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_off[lane] = incl - c;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) s_texp[__popc(m & ((1u << lane) - 1u))] = lane;
    if (lane == 0) *s_D = __popc(m);
  }
  __syncthreads();
  auto pass2 = [&](int ch, int e) {
    const int p = ch * 32 + lane;
    const bool loc = (unsigned)e < (unsigned)lc;
    const unsigned peers = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (p < np) {
      if (loc) {
        int pp;
        if constexpr (BK != 0) {
          pp = ch >> SH;
        } else {
          const int part = (ch * 8) / nch;  // inverse of c0 = part * nch / 8 (largest part with c0 <= ch)
          pp = part;
          while (pp < 7 && (pp + 1) * nch / 8 <= ch)
            ++pp;
          while (pp > 0 && pp * nch / 8 > ch)
            --pp;
        }
        const int ps = s_off[e] + s_part[pp][e] + cc[ch * 32 + e] + __popc(peers & ((1u << lane) - 1u));
        pos[p] = (uint16_t)ps;
        srt[ps] = (uint16_t)p;
      } else {
        pos[p] = 0xFFFFu;
      }
    }
  };
#pragma unroll
  for (int k = 0; k < RS_RK; ++k)
    if (has(k)) pass2(warp + k * nw, ev[k]);
  if constexpr (BK == 0)
    for (int ch = warp + RS_RK * nw; ch < nch; ch += nw) {
      const int p = ch * 32 + lane;
      pass2(ch, p < np ? P.ids[p] - P.lstart : -1);
    }
  __syncthreads();
}

// The plan: per touched expert its passes, tokens per pass and cost per item; the queue runs phase 1 then
// phase 2, experts by decreasing cost per item. ord[r]: the r-th expert, I[ph][r]: its first item.
struct BigPlan {
  int pass[32], np[32], cost[32], ord[32], kpl[32];  // kpl: log2 of the expert's phase-2 K split
  int I[2][33];
  int kple[32];   // kpl by local expert (finish)
  int po[2][32];  // the queue's expert order per phase (index into s_texp)
};

// One item: phase, expert (index into s_texp), item k within that expert's phase.
struct BSeq {
  int ph, d, k;
};
template <int X>
__device__ __forceinline__ BSeq item_of(int it, const BigPlan& pl, int D) {
  BSeq q;
  q.ph = it < pl.I[0][D] ? 1 : 2;
  const int* S = pl.I[q.ph - 1];
  const int x = q.ph == 1 ? it : it - pl.I[0][D];
  int lo = 0, hi = D - 1;        // the last r with S[r] <= x
  if constexpr ((X & 1) != 0) {  // (it is the same in all lanes: lane r tests S[r])
    const int lne = threadIdx.x & 31;
    lo = 31 - __clz(__ballot_sync(0xffffffffu, lne < D && S[lne] <= x));
  } else
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (S[mid] <= x)
        lo = mid;
      else
        hi = mid - 1;
    }
  q.d = pl.po[q.ph - 1][lo];
  q.k = x - S[lo];
  return q;
}

// An item as the producer hands it on: x = first sorted position (< 0: no more), y = tokens | phase << 8 |
// box << 12 | kpl << 16, z = expert | row block << 16, w = local expert.
struct ItemDesc {
  int pos0, npp, ph, ri, eg, rb, e, kpl;  // kpl: log2 of the phase-2 item's K split
};
__device__ __forceinline__ int4 item_pack(const ItemDesc& d) {
  return make_int4(d.pos0, d.npp | (d.ph << 8) | (d.ri << 12) | (d.kpl << 16), d.eg | (d.rb << 16), d.e);
}
__device__ __forceinline__ ItemDesc item_unpack(int4 v) {
  ItemDesc d;
  d.pos0 = v.x;
  d.npp = v.y & 255;
  d.ph = (v.y >> 8) & 15;
  d.ri = (v.y >> 12) & 15;
  d.kpl = v.y >> 16;
  d.eg = v.z & 0xFFFF;
  d.rb = v.z >> 16;
  d.e = v.w;
  return d;
}

// Stage geometry from the expert's tokens per pass: K per stage, and the tensor-map box rows.
struct BigGeo {
  int KC, alen, R, ri;
};
template <int X>
__device__ __forceinline__ BigGeo big_geo(int npf) {
  BigGeo g;
  g.ri = npf <= 8 ? 0 : npf <= 16 ? 1 : npf <= 32 ? 2 : 3;
  g.R = 8 << g.ri;
  g.KC = g.ri <= 2 ? 256 : 128;
  g.alen = g.KC / 128 * 1152;
  if constexpr ((X & 32) != 0) {  // above 8 tiles: boxes of exactly 80 or 96 rows
    if (npf > 64) {
      g.ri = npf <= 80 ? 4 : 5;
      g.R = npf <= 80 ? 80 : 96;
    }
  }
  return g;
}
// An expert's passes (X & 32: one pass up to 96 tokens, 12 tiles; a 13th serializes wgmma)
template <int X>
__device__ __forceinline__ int big_pass(int n) {
  if constexpr ((X & 32) != 0)
    return n <= 96 ? 1 : (n + BG_NP - 1) / BG_NP;
  else
    return (n + BG_NP - 1) / BG_NP;
}

// One item for a consumer warp, NTL n8 token tiles (with 1-2 tiles two accumulator sets alternate).
// The signaler warp counts finished items off the consumers' path: they leave the counter index in g_sigq
// and arrive on named barrier 3 + jq % 4; it fences and adds. g_sigdone keeps a barrier from early reuse.
__shared__ int g_sigq[4];
__shared__ int g_sigdone;
__device__ __forceinline__ void sig_send(int jq, int idx) {
  if ((threadIdx.x & 31) == 0) {
    int sd;  // (B3) acquire: the signaler's reads of the slot this send reuses are done
    do {
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(sd) : "r"(smem_u32(&g_sigdone)) : "memory");
    } while (sd < jq - 3);
    if (threadIdx.x == 0) g_sigq[jq & 3] = idx;
  }
  __syncwarp();
  asm volatile("bar.arrive %0, %1;" ::"r"(3 + (jq & 3)), "r"((BG_NC + 1) * 32) : "memory");
}

// With WG (3+ tiles) each warpgroup multiplies its fragments by the token box with wgmma, which reads the
// box from shared memory once per warpgroup instead of an ldmatrix per warp.
template <int NTL, bool WG = false>
__device__ __forceinline__ void
big_item(const Params& P, const ItemDesc& q, uint32_t ring, uint32_t full0, uint32_t empty0, int& ks, int jq) {
  constexpr int NA = NTL <= 2 && !WG ? 2 : 1;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
  const int e = q.e, eg = q.eg, npp = q.npp, rb = q.rb, pos0 = q.pos0;
  // the stage geometry follows from the tile count (the producer picks it from the same npp)
  constexpr int RI = NTL <= 1   ? 0
                     : NTL <= 2 ? 1
                     : NTL <= 4 ? 2
                                : 3,
                R = NTL > 8 ? 8 * NTL : 8 << RI, KC = RI <= 2 ? 256 : 128;
  const int tt = rb * BG_NC + warp;
  // epilogue constants, loaded early
  float gsr;
  unsigned short pw0 = 0, pw1 = 0;
  if (q.ph == 1) {
    gsr = __ldg(P.gs13 + eg);
  } else {
    gsr = __ldg(P.gs2 + eg);
    pw0 = __ldg(reinterpret_cast<const unsigned short*>(P.pw) + 16 * tt + g);
    pw1 = __ldg(reinterpret_cast<const unsigned short*>(P.pw) + 16 * tt + g + 8);
  }
  // swizzled 16-byte chunk of this lane's ldmatrix row: k-step pair at (s & 3) == 0 or 2
  const int m = lane >> 3, r7 = lane & 7;
  const uint32_t off0 = (uint32_t)(m ^ r7) << 4, off1 = (uint32_t)((4 + m) ^ r7) << 4;
  float acc[NA][NTL][4];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int t = 0; t < NTL; ++t)
      acc[a][t][0] = acc[a][t][1] = acc[a][t][2] = acc[a][t][3] = 0.f;
  const int nch = (q.ph == 1 ? KD : KD >> q.kpl) / KC;
  for (int ch = 0; ch < nch; ++ch, ++ks) {
    const int slot = (int)((unsigned)ks & (BG_STAGES - 1));
    mb_wait(full0 + 8 * slot, ((unsigned)ks >> 2) & 1);
    const uint32_t st = ring + slot * BG_STAGE;
    const uint32_t A = st + warp * 1152;
    // the stage's codes and scales for this warp, all first
    uint4 cw[KC / 128][3];
#pragma unroll
    for (int pc = 0; pc < KC / 128; ++pc) {
      cw[pc][0] = lds128(A + pc * BG_ACH + lane * 16);
      cw[pc][1] = lds128(A + pc * BG_ACH + 512 + lane * 16);
      cw[pc][2] = lds128(A + pc * BG_ACH + 1024 + g * 16);
    }
    if (WG) {
      // descriptors: only the low word (start address >> 4, LBO 1) varies, by compile-time offsets
      const uint32_t dlo = (((st + KC / 128 * BG_ACH) & 0x3FFFFu) >> 4) | (1u << 16);
      constexpr uint32_t DHI = (1024 >> 4) | (1u << 30);
      const uint64_t d0 = ((uint64_t)DHI << 32) | dlo;
      float* d = &acc[0][0][0];
      uint32_t aa[2][2][4];
#pragma unroll
      for (int pc = 0; pc < KC / 128; ++pc) {
        const uint4 c0 = cw[pc][0], c1 = cw[pc][1], sc = cw[pc][2];
#pragma unroll
        for (int ip = 0; ip < 4; ++ip) {
          const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
          const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
          const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
          dq_frag_s(w0, big_scale(swd, 0), aa[ip & 1][0]);
          dq_frag_s(w1, big_scale(swd, 1), aa[ip & 1][1]);
          // k-steps 2 (ip & 1) and + 1 of box pc * 2 + (ip >> 1): 32 bytes each along the swizzled rows
          const uint32_t dof = (((pc * 2 + (ip >> 1)) * R * 128) >> 4) + 4 * (ip & 1);
          wg_fence();
          wgmma_n<8 * NTL>(d, aa[ip & 1][0], d0 + dof);
          wgmma_n<8 * NTL>(d, aa[ip & 1][1], d0 + dof + 2);
          wg_commit();
          // the previous group is done: its fragment buffer is free
          wg_wait<1>();
        }
      }
      wg_wait<0>();
      fence_regs<4 * NTL>(d);
    }
    const uint32_t Bb = st + KC / 128 * BG_ACH + r7 * 128;
#pragma unroll
    for (int pc = 0; pc < (WG ? 0 : KC / 128); ++pc) {
      const uint4 c0 = cw[pc][0], c1 = cw[pc][1], sc = cw[pc][2];
#pragma unroll
      for (int ip = 0; ip < 4; ++ip) {
        uint32_t a0[4], a1[4];
        const uint32_t w0 = ip == 0 ? c0.x : ip == 1 ? c0.z : ip == 2 ? c1.x : c1.z;
        const uint32_t w1 = ip == 0 ? c0.y : ip == 1 ? c0.w : ip == 2 ? c1.y : c1.w;
        const uint32_t swd = ip == 0 ? sc.x : ip == 1 ? sc.y : ip == 2 ? sc.z : sc.w;
        dq_frag_s(w0, big_scale(swd, 0), a0);
        dq_frag_s(w1, big_scale(swd, 1), a1);
        const uint32_t bk = Bb + (pc * 2 + (ip >> 1)) * R * 128 + ((ip & 1) ? off1 : off0);
#pragma unroll
        for (int t = 0; t < NTL; ++t) {
          uint32_t b[4];
          ldsm4(b, bk + t * 1024);
          mma16816(acc[0][t], a0, b[0], b[1]);
          mma16816(acc[NA - 1][t], a1, b[2], b[3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(empty0 + 8 * slot);
  }
  if (NA == 2) {
#pragma unroll
    for (int t = 0; t < NTL; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[0][t][i] += acc[NA - 1][t][i];
  }
  const float gsc = gsr * 0x1p86f;
  if (q.ph == 1) {
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * t + 2 * c + h;
        if (tok < npp) {
          const float gt = acc[0][t][h] * gsc, up = acc[0][t][2 + h] * gsc;
          const int icol = 8 * tt + g;
          P.inter[(size_t)(pos0 + tok) * KD + icol] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
        }
      }
    }
    if (q.kpl != 0)  // a split expert: its phase-2 items add into y, so zero y's columns 128 rb .. + 128 here
      for (int i = lane; i < 2 * npp; i += 32)
        *reinterpret_cast<float4*>(P.ybuf + (size_t)(pos0 + (i >> 1)) * KD + 128 * rb + 8 * warp + 4 * (i & 1)) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    sig_send(jq, BG_SYNC_P1 + 4 * e + rb / (2 * KD / 16 / BG_NC / BG_KP));
  } else {
    // y * w_eff for this K part, stored into ybuf, or added (a split expert's rows, zeroed in phase 1). Two
    // shuffles (g ^ 1, g ^ 2) leave each thread 4 adjacent columns of one token: one 16-byte store.
    const float s0 = gsc * __uint_as_float((uint32_t)pw0 << 16), s1 = gsc * __uint_as_float((uint32_t)pw1 << 16);
    const int hb = g & 1, b2 = (g >> 1) & 1;
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      const float y00 = acc[0][t][0] * s0, y10 = acc[0][t][1] * s0, y01 = acc[0][t][2] * s1, y11 = acc[0][t][3] * s1;
      const float r0 = __shfl_xor_sync(0xffffffffu, hb ? y00 : y10, 4),
                  r1 = __shfl_xor_sync(0xffffffffu, hb ? y01 : y11, 4);
      const float p0l = hb ? r0 : y00, p0h = hb ? y10 : r0, p1l = hb ? r1 : y01, p1h = hb ? y11 : r1;
      const float q0 = __shfl_xor_sync(0xffffffffu, b2 ? p0l : p1l, 8),
                  q1 = __shfl_xor_sync(0xffffffffu, b2 ? p0h : p1h, 8);
      const int tok = 8 * t + 2 * c + hb;
      if (tok < npp) {
        float* yr = P.ybuf + (size_t)(pos0 + tok) * KD + 16 * tt + (g & 4) + 8 * b2;
        const float v0 = b2 ? q0 : p0l, v1 = b2 ? q1 : p0h, v2 = b2 ? p1l : q0, v3 = b2 ? p1h : q1;
        if (q.kpl == 0)
          st4(yr, v0, v1, v2, v3);
        else
          red_add4(yr, v0, v1, v2, v3);
      }
    }
    sig_send(jq, BG_SYNC_P2 + e);  // finish waits for an expert's count before it reads its y rows
  }
}

// moe_big's end, no grid barrier: per token, once its experts' phase-2 items are counted, the RMSNorm of
// each y row and the weighted sum. The last CTA resets the counters for the next call.
template <int BK, int X>
__device__ void finish_big(const Params& P, int* S, const uint16_t* pos, const int* s_cnt, const int* kple) {
  constexpr bool ONE = BK == 128;  // (the launch checks grid >= 128: a CTA per token)
  __shared__ float s_red[BG_NC][8];
  __shared__ float s_scl[8], s_tw[8];
  __shared__ int s_row[8], s_tk[8], s_ns;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, G = gridDim.x;
  for (int t = blockIdx.x; t < P.bs;) {
    // this round: token t, and t + G too when both tokens' local pairs fit the 8 slots
    if (warp == 0) {
      const int j = lane >> 3, tt = t + j * G;
      const int r = (ONE ? lane < 8 : lane < 16 && tt < P.bs) ? pos[tt * 8 + (lane & 7)] : 0xFFFF;
      const unsigned m = __ballot_sync(0xffffffffu, r != 0xFFFF);
      const bool two = !ONE && t + G < P.bs && __popc(m & 0xFFFFu) <= 8;
      const unsigned mm = m & (two ? 0xFFFFu : 0xFFu);
      const int ns = __popc(mm);
      if ((mm >> lane) & 1u) {
        const int s = __popc(mm & ((1u << lane) - 1u));
        s_row[s] = r;
        s_tk[s] = j;
        s_tw[s] = P.tw[tt * 8 + (lane & 7)];
        const int e = P.ids[tt * 8 + (lane & 7)] - P.lstart,
                  n2 = ((KD / 16 / BG_NC) << kple[e]) * big_pass<X>(s_cnt[e]);
        while (ld_acquire(S + BG_SYNC_P2 + e) < n2)
          __nanosleep(64);
      }
      if (lane >= ns && lane < 8) s_row[lane] = -1;
      if (lane == 0) s_ns = two ? 2 : 1;
    }
    __syncthreads();
    float4 v[8][2];
    float sq[8];
    if (warp < BG_NC) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int r = s_row[s];
        if (r >= 0) {
          const float4* src = reinterpret_cast<const float4*>(P.ybuf + (size_t)r * KD + tid * 8);
          v[s][0] = __ldcg(src);
          v[s][1] = __ldcg(src + 1);
        } else {
          v[s][0] = v[s][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        float a = v[s][0].x * v[s][0].x + v[s][0].y * v[s][0].y + v[s][0].z * v[s][0].z + v[s][0].w * v[s][0].w;
        a += v[s][1].x * v[s][1].x + v[s][1].y * v[s][1].y + v[s][1].z * v[s][1].z + v[s][1].w * v[s][1].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          a += __shfl_xor_sync(0xffffffffu, a, o);
        sq[s] = a;
      }
      if (lane < 8) {
        float a = sq[0];
#pragma unroll
        for (int s = 1; s < 8; ++s)
          a = lane == s ? sq[s] : a;
        s_red[warp][lane] = a;
      }
    }
    __syncthreads();
    if (tid < 8) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < BG_NC; ++w)
        a += s_red[w][tid];
      s_scl[tid] = s_row[tid] >= 0 ? s_tw[tid] * rsqrtf(a * (1.f / KD) + 1e-8f) : 0.f;
    }
    __syncthreads();
    const int nt = s_ns;
    if (warp < BG_NC) {
      for (int j = 0; j < nt; ++j) {
        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const float gn = s_tk[s] == j ? s_scl[s] : 0.f;
          o[0] += gn * v[s][0].x;
          o[1] += gn * v[s][0].y;
          o[2] += gn * v[s][0].z;
          o[3] += gn * v[s][0].w;
          o[4] += gn * v[s][1].x;
          o[5] += gn * v[s][1].y;
          o[6] += gn * v[s][1].z;
          o[7] += gn * v[s][1].w;
        }
        uint4 ob;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&ob);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          __nv_bfloat162 h2 = __floats2bfloat162_rn(o[2 * k], o[2 * k + 1]);
          ow[k] = *reinterpret_cast<uint32_t*>(&h2);
        }
        *reinterpret_cast<uint4*>(P.out + (size_t)(t + j * G) * KD + tid * 8) = ob;
      }
    }
    t += nt * G;
    __syncthreads();
  }
}

// x / p for x < 65536, p in 1..4 (an expert has at most 256 pairs: 4 passes)
__device__ __forceinline__ int div_p4(int x, int p) {
  return p == 3 ? (int)(((unsigned)x * 0xAAABu) >> 17) : x >> (p >> 1);
}

template <int BK, int X>
__global__ void __launch_bounds__(BG_THREADS, 1) moe_big(const __grid_constant__ Params P) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // no-op: moe_big launches without PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int s_cnt[32], s_off[32], s_texp[32], s_D;
  __shared__ BigPlan pl;
  __shared__ __align__(8) uint64_t s_full[BG_STAGES], s_empty[BG_STAGES];
  __shared__ int4 itemq[4];  // the producer's items in order (item_pack); x < 0: no more
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);  // swizzle atoms need 1024 B
  uint16_t* pos = reinterpret_cast<uint16_t*>(smem + BG_STAGES * BG_STAGE);
  uint16_t* srt = reinterpret_cast<uint16_t*>(smem + BG_STAGE);  // phase-0 scratch in the ring
  uint16_t* cc = reinterpret_cast<uint16_t*>(smem + 2 * 8 * BG_MAXBS);
  const uint32_t ring = smem_u32(smem), full0 = smem_u32(s_full), empty0 = smem_u32(s_empty);
  // Counters: P.sync[0] is the call number E; call E counts in bank E & 1 (256 words at 256 (1 + (E & 1)))
  // and CTA 0 zeroes the other bank for call E + 1. The queue's last fetch moves E on.
  int ev[RS_RK];
  rs_prefetch<BK>(P, ev);
  const int E = *reinterpret_cast<volatile const int*>(P.sync);
  int* S = P.sync + 256 * (1 + (E & 1));
  if constexpr ((X & 1) != 0) {
    if (blockIdx.x == 0 && tid < 256) P.sync[256 * (2 - (E & 1)) + tid] = 0;
  } else if (blockIdx.x == 0) {
    for (int i = tid; i < 256; i += blockDim.x)
      P.sync[256 * (2 - (E & 1)) + i] = 0;
  }
  if (tid == 0) g_sigdone = 0;
  if (tid < BG_STAGES) {
    mb_init(full0 + 8 * tid, 1);
    mb_init(empty0 + 8 * tid, BG_NC);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  route_sorted<BK, X>(P, s_cnt, s_off, s_texp, &s_D, pos, srt, cc, ev);
  const int D = s_D;
  if (warp == ((X & 16) ? BG_NC + 1 : 0)) {  // (X & 16: the signaler warp plans, beside the consumers' gather)
    int cost = -1;
    if (lane < D) {
      // cost per item ~ cycles per k16 step per SM: memory ~8, dequant+issue ~7 + tiles, mma ~2 per tile
      const int n = s_cnt[s_texp[lane]];
      const int pass = big_pass<X>(n), np = BK ? div_p4(n + pass - 1, pass) : (n + pass - 1) / pass, nt = (np + 7) >> 3;
      const int ntr = nt <= 4 ? nt : nt <= 6 ? 6 : 8;  // big_item's rounding
      cost = max(max(8, 7 + ntr), 2 * ntr);
      pl.pass[lane] = pass;
      pl.np[lane] = np;
      pl.cost[lane] = cost;
    }
    int rank = 0;             // by decreasing cost, ties in expert order (lanes >= D rank last)
    if constexpr (BK != 0) {  // (the 6 values cost takes: ntr 8, 6, 4, 3, 2, 1)
#pragma unroll
      for (int ci = 0; ci < 6; ++ci) {
        const int cv = ci == 0 ? 16 : ci == 1 ? 13 : ci == 2 ? 11 : ci == 3 ? 10 : ci == 4 ? 9 : 8;
        const unsigned mk = __ballot_sync(0xffffffffu, cost == cv);
        const unsigned below = cost < cv ? 0xffffffffu : cost == cv ? (1u << lane) - 1u : 0u;
        rank += __popc(mk & below);
      }
    } else {
      for (int o = 0; o < 32; ++o) {
        const int co = __shfl_sync(0xffffffffu, cost, o);
        rank += co > cost || (co == cost && o < lane);
      }
    }
    if (lane < D) pl.ord[rank] = lane;
    __syncwarp();
    const int ps = lane < D ? pl.pass[pl.ord[lane]] : 0;
    // phase 2's K split for the last experts, until they hold BG_KPTAIL * grid items
    int tl = (KD / 16 / BG_NC) * BG_KP * ps;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {  // suffix sum: this and the later experts' items, split
      const int v = __shfl_down_sync(0xffffffffu, tl, o);
      if (lane + o < 32) tl += v;
    }
    const int prev = __shfl_down_sync(0xffffffffu, tl, 1);
    const bool split = lane + 1 >= D || prev < BG_KPTAIL * (int)gridDim.x;
    const int kpl = (split && !(X & 4096)) ? 2 : 0;  // X & 4096: deterministic (no split, no float atomics)
    static_assert(BG_KP == 4, "kpl");
    if (lane < D) {
      pl.kpl[pl.ord[lane]] = kpl;
      pl.kple[s_texp[pl.ord[lane]]] = kpl;
    }
    // queue order: the cost order with its two ends interleaved; phase 2's split tail last
    const int rs = __popc(__ballot_sync(0xffffffffu, lane < D && kpl == 0));
    if (lane < D) {
      const int h1 = (D + 1) >> 1, h2 = (rs + 1) >> 1;
      const int p1 = (!BG_ILV || P.bs <= BG_ILV_MIN_T) ? lane : lane < h1 ? 2 * lane : 2 * (D - 1 - lane) + 1;
      const int p2 = lane;
      pl.po[0][p1] = pl.ord[lane];
      pl.po[1][p2] = pl.ord[lane];
    }
    __syncwarp();
    const int d1 = lane < D ? pl.po[0][lane] : 0, d2 = lane < D ? pl.po[1][lane] : 0;
    int i1 = lane < D ? (2 * KD / 16 / BG_NC) * pl.pass[d1] : 0;
    int i2 = lane < D ? ((KD / 16 / BG_NC) << pl.kpl[d2]) * pl.pass[d2] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, i1, o), v2 = __shfl_up_sync(0xffffffffu, i2, o);
      if (lane >= o) {
        i1 += v1;
        i2 += v2;
      }
    }
    pl.I[0][lane + 1] = i1;
    pl.I[1][lane + 1] = i2;
    if (lane == 0) {
      pl.I[0][0] = 0;
      pl.I[1][0] = 0;
    }
  }
  if constexpr ((X & 16) == 0)
    __syncthreads();  // the plan is ready, and the ring's phase-0 scratch is free
  else if (warp == BG_NC || warp == BG_NC + 1)
    asm volatile("bar.sync 7, %0;" ::"r"(2 * 32)
                 : "memory");  // the plan, for the producer (the producer holds ring slot 1, the gather's scratch,
                               // until every gather is counted)

  const int ntot = pl.I[0][D] + pl.I[1][D];
  if (warp == BG_NC) {
    // ---- producer ----
    int ks = 0, waited = -1, nxt = 0;
    bool gathered = false;
    const uint64_t wpol = pol_evict_first(), apol = pol_evict_last();
    const int off = (ntot >= (int)gridDim.x) ? (int)gridDim.x : 0;
    if (off)
      nxt = blockIdx.x;
    else if (lane == 0)
      nxt = atomicAdd(S + 35, 1);
    for (int jq = 0;; ++jq) {
      const int it = __shfl_sync(0xffffffffu, nxt, 0);
      if (it >= ntot) {  // no more: wake the consumers on the next stage with an item of -1
        if (lane == 0 && it == ntot + (int)gridDim.x - 1) *reinterpret_cast<volatile int*>(P.sync) = E + 1;
        const int slot = ks % BG_STAGES;
        mb_wait(empty0 + 8 * slot, ((ks / BG_STAGES) & 1) ^ 1);
        if (lane == 0) {
          itemq[jq & 3] = make_int4(-1, 0, 0, 0);
          mb_arrive(full0 + 8 * slot);
        }
        break;
      }
      if constexpr ((X & 128) == 0) {
        if (lane == 0) nxt = atomicAdd(S + 35, 1) + off;  // the next item, ahead of time
      }
      const BSeq q = item_of<X>(it, pl, D);
      const int e = s_texp[q.d], eg = e;  // weights and global scales hold this rank's experts only
      const int pass = pl.pass[q.d], npf = pl.np[q.d];
      const int r = BK ? div_p4(q.k, pass) : q.k / pass, t0 = (q.k - r * pass) * npf;
      const int rb = q.ph == 1 ? r : r % (KD / 16 / BG_NC), kp = q.ph == 1 ? 0 : r / (KD / 16 / BG_NC);
      const int kpl = q.ph == 1 ? 0 : pl.kpl[q.d];
      const int npp = min(npf, s_cnt[e] - t0);
      const BigGeo geo = big_geo<X>(npp);  // must match big_item's geometry for (npp + 7) / 8 tiles
      const int pos0 = s_off[e] + t0;
      ItemDesc dsc;
      dsc.pos0 = pos0;
      dsc.npp = npp;
      dsc.ph = q.ph;
      dsc.ri = geo.ri;
      dsc.eg = eg;
      dsc.rb = rb;
      dsc.e = e;
      dsc.kpl = pl.kpl[q.d];  // (phase 1: tells the item to zero its share of a split expert's y rows)
      const int4 dpk = item_pack(dsc);
      const uint32_t acb = BG_ACH;  // a stage's copy per 128 K, 2 acb = a tile's bytes
      const uint8_t* wsrc =
          (q.ph == 1 ? P.w13 + ((size_t)eg * 512 + rb * BG_NC) * (2 * acb)
                     : P.w2 + ((size_t)eg * 256 + rb * BG_NC) * (2 * acb));
      const CUtensorMap* tm = q.ph == 1 ? &P.tmx[geo.ri] : &P.tmi[geo.ri];
      const uint32_t bbytes = geo.KC / 64 * geo.R * 128;
      const int nch =
          BK ? (q.ph == 1 ? KD : KD >> kpl) >> (geo.ri <= 2 ? 8 : 7) : (q.ph == 1 ? KD : KD >> kpl) / geo.KC;
      for (int ch = 0; ch < nch; ++ch, ++ks) {
        const int slot = ks % BG_STAGES;
        mb_wait(empty0 + 8 * slot, ((ks / BG_STAGES) & 1) ^ 1);
        const uint32_t st = ring + slot * BG_STAGE, fb = full0 + 8 * slot;
        if (lane == 0) {
          if (ch == 0) itemq[jq & 3] = dpk;  // published by the arrive below
          if constexpr ((X & 128) != 0) {    // claim the next item shortly before it's needed
            if (ch == nch - 2) nxt = atomicAdd(S + 35, 1) + off;
          }
          mb_expect_tx(fb, geo.KC / 128 * acb + bbytes);
        }
        __syncwarp();
        const int k0 = kp * (KD >> kpl) + ch * geo.KC;
        // a stage's weights: KC / 128 contiguous copies of 16 x 1152 B
        if (lane < geo.KC / 128)
          bulk_g2s_hint(st + lane * BG_ACH, wsrc + (size_t)(k0 / 128 + lane) * BG_ACH, BG_ACH, fb, wpol);
        // token rows: wait (once) for every CTA's gather, or (phase 2) for this expert's inter rows
        if (q.ph == 1 && !gathered) {
          if (lane == 0) {
            while (ld_acquire(S + 34) < (int)gridDim.x)
              __nanosleep(32);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
          gathered = true;
        }
        if (q.ph == 2 && waited != q.d) {
          // all of the expert's phase-1 items
          if (lane < BG_KP) {
            while (ld_acquire(S + BG_SYNC_P1 + 4 * e + lane) < (2 * KD / 16 / BG_NC / BG_KP) * pass)
              __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
          waited = q.d;
        }
        // one 3D box (64 k, R rows, KC / 64 chunks) -> smem [chunk][row][64]
        if (lane == 0) tma3d_hint(st + BG_NC * geo.alen, tm, 0, pos0, k0 / 64, fb, apol);
      }
    }
  } else if (warp == BG_NC + 1) {
    // ---- signaler ----
    for (int jq = 0;; ++jq) {
      asm volatile("bar.sync %0, %1;" ::"r"(3 + (jq & 3)), "r"((BG_NC + 1) * 32) : "memory");
      const int idx = g_sigq[jq & 3];
      __syncwarp();
      // (B3) release: every lane's g_sigq read (ordered by the __syncwarp) before the slot can be reused
      if (lane == 0)
        asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&g_sigdone)), "r"(jq + 1) : "memory");
      if (idx < 0) break;
      if (lane == 0) {
        __threadfence();
        atomicAdd(S + idx, 1);
      }
    }
  } else {
    // ---- consumers: warp owns tile rb * BG_NC + warp ----
    {  // this CTA's share of the sorted rows, each a copy of its token's x row
      const int L = s_off[31] + s_cnt[31];
      for (int i = tid;; i += BG_NC * 32) {
        const int r = blockIdx.x + (i / (KD / 8)) * (int)gridDim.x, part = i % (KD / 8);
        if (r >= L) break;
        const int p = srt[r];
        reinterpret_cast<uint4*>(P.xs + (size_t)r * KD)[part] =
            __ldg(reinterpret_cast<const uint4*>(P.x + (size_t)(p >> 3) * KD) + part);
      }
      asm volatile("bar.sync 2, %0;" ::"r"(BG_NC * 32) : "memory");
      if (tid == 0) {
        __threadfence();
        atomicAdd(S + 34, 1);
      }
    }
    int ks = 0;
    for (int jq = 0;; ++jq) {
      // the item's first stage carries it: wait for that stage (big_item's wait then passes at once)
      mb_wait(full0 + 8 * (ks % BG_STAGES), (ks / BG_STAGES) & 1);
      int4 v;
      asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "r"(smem_u32(itemq + (jq & 3))));
      if (v.x < 0) {
        sig_send(jq, -1);
        break;
      }
      const ItemDesc q = item_unpack(v);
      const int ntile = (q.npp + 7) >> 3;
      // ptxas lays this chain out last branch first: common classes' code sits early
      if (ntile > 2) {
        if constexpr ((X & 32) != 0) {
          if (ntile >= 9) {
            if (ntile >= 11)
              big_item<12, true>(P, q, ring, full0, empty0, ks, jq);
            else
              big_item<10, true>(P, q, ring, full0, empty0, ks, jq);
            continue;
          }
        }
        if (ntile >= 8)
          big_item<8, true>(P, q, ring, full0, empty0, ks, jq);
        else if (ntile == 7)
          big_item<7, true>(P, q, ring, full0, empty0, ks, jq);
        else if (ntile == 6)
          big_item<6, true>(P, q, ring, full0, empty0, ks, jq);
        else if (ntile == 5)
          big_item<5, true>(P, q, ring, full0, empty0, ks, jq);
        else if (ntile == 4)
          big_item<4, true>(P, q, ring, full0, empty0, ks, jq);
        else
          big_item<3, true>(P, q, ring, full0, empty0, ks, jq);
      } else if (ntile == 2)
        big_item<2, BK != 0>(P, q, ring, full0, empty0, ks, jq);
      else
        big_item<1, false>(P, q, ring, full0, empty0, ks, jq);
    }
  }
  finish_big<BK, X>(P, S, pos, s_cnt, pl.kple);
}

// ---------------------------------------------------------------------------------------------
// Host side. One launch per call; the instance is picked by the row count (tile geometry, like
// Marlin's block_size_m), and det selects the variant without the W2 K split (no float atomics).

static size_t smem_big(int bs) {
  return 1024 + (size_t)BG_STAGES * BG_STAGE + (((size_t)bs * 8 * 2 + 15) / 16) * 16;
}

namespace {
int g_attr_device = -1;  // file-local (not a function-local static: those can be merged across .so's)
}

static void set_attrs() {
  int dev = 0;
  cudaGetDevice(&dev);
  if (g_attr_device == dev) return;
  const int s = (int)smem_big(BG_MAXBS);
  cudaFuncSetAttribute(moe_big<0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  cudaFuncSetAttribute(moe_big<128, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  cudaFuncSetAttribute(moe_big<256, 177>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  cudaFuncSetAttribute(moe_big<0, 4096>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  cudaFuncSetAttribute(moe_big<128, 4097>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  cudaFuncSetAttribute(moe_big<256, 4273>, cudaFuncAttributeMaxDynamicSharedMemorySize, s);
  g_attr_device = dev;
}

int64_t max_ctas_per_sm(int64_t bs) {
  set_attrs();
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_big<0, 0>, BG_THREADS, smem_big((int)bs));
  return n;
}

// 12 CUtensorMaps (CPU uint8 [1536]): xs then inter, [rows, 4096] bf16, boxes 64 x {8, 16, 32, 64, 80, 96}
torch::Tensor make_tmaps(torch::Tensor xs, torch::Tensor inter) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&encode, cudaEnableDefault, &qr);
    TORCH_CHECK(encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  TORCH_CHECK(xs.is_cuda() && inter.is_cuda() && xs.is_contiguous() && inter.is_contiguous(), "workspace");
  TORCH_CHECK(xs.scalar_type() == at::kBFloat16 && inter.scalar_type() == at::kBFloat16, "workspace dtype");
  TORCH_CHECK(
      xs.size(1) == KD && inter.size(1) == KD && xs.size(0) >= 8 * BG_MAXBS && inter.size(0) >= 8 * BG_MAXBS,
      "workspace shape");
  auto out = torch::zeros({12 * (int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8));
  CUtensorMap* m = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  for (int b = 0; b < 2; ++b) {
    torch::Tensor t = b == 0 ? xs : inter;
    static const int rows[6] = {8, 16, 32, 64, 80, 96};
    for (int i = 0; i < 6; ++i) {
      // 3D view of the row-major [rows, KD] tensor: (64 k, rows, KD / 64 chunks), chunk stride 128 B
      cuuint64_t dims[3] = {64, (cuuint64_t)t.size(0), (cuuint64_t)KD / 64};
      cuuint64_t strides[2] = {(cuuint64_t)KD * 2, 128};
      cuuint32_t box[3] = {64, (cuuint32_t)rows[i], i <= 2 ? 4u : 2u};  // KC / 64 chunks (geo_ri: KC 256 up to 32 rows)
      cuuint32_t es[3] = {1, 1, 1};
      CUtensorMap tmp;
      CUresult r = encode(
          &tmp,
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          3,
          t.data_ptr(),
          dims,
          strides,
          box,
          es,
          CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
      memcpy(&m[b * 6 + i], &tmp, sizeof(CUtensorMap));
    }
  }
  return out;
}

template <typename K>
static void launch(K kernel, int grid, size_t smem, const Params& P) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(BG_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.numAttrs = 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, P));
}

// x [bs, 4096] bf16 (normed), ids [bs, 8] int32 global expert ids, tw [bs, 8] fp32, w13 / w2 the repacked
// local experts, gs13 / gs2 [32] fp32, pw [4096] bf16 effective post-norm weight, out [bs, 4096] bf16 (this
// rank's partial). The workspace is shared by all layers (calls are stream-ordered). bs <= 512.
void moe_big_forward(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor tw,
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor pw,
    torch::Tensor out,
    torch::Tensor inter,
    torch::Tensor ybuf,
    torch::Tensor sync,
    torch::Tensor xs,
    torch::Tensor tmaps,
    int64_t lstart,
    int64_t grid,
    bool det) {
  const int64_t bs = x.size(0);
  TORCH_CHECK(bs >= 1 && bs <= BG_MAXBS, "moe_big: 1..", BG_MAXBS, " rows per call, got ", bs);
  TORCH_CHECK(
      x.size(1) == KD && out.size(0) == bs && out.size(1) == KD && ids.size(0) == bs && ids.size(1) == 8 &&
          tw.size(0) == bs && tw.size(1) == 8 && x.is_contiguous() && out.is_contiguous() && ids.is_contiguous() &&
          tw.is_contiguous() && x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
          ids.scalar_type() == at::kInt && tw.scalar_type() == at::kFloat,
      "moe_big: x / ids / tw / out");
  TORCH_CHECK(
      tmaps.device().is_cpu() && tmaps.numel() == 12 * (int64_t)sizeof(CUtensorMap) && grid >= 1,
      "moe_big: tmaps / grid");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  Params P;
  memcpy(&P.tmx[0], tmaps.data_ptr(), 12 * sizeof(CUtensorMap));
  P.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.ids = ids.data_ptr<int>();
  P.tw = tw.data_ptr<float>();
  P.w13 = w13.data_ptr<uint8_t>();
  P.w2 = w2.data_ptr<uint8_t>();
  P.gs13 = gs13.data_ptr<float>();
  P.gs2 = gs2.data_ptr<float>();
  P.pw = reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  P.ybuf = ybuf.data_ptr<float>();
  P.sync = sync.data_ptr<int>();
  P.bs = (int)bs;
  P.lstart = (int)lstart;
  P.lcount = 32;
  set_attrs();
  const size_t sm = smem_big(P.bs);
  const bool b128 = P.bs <= 128 && grid >= 128, b256 = P.bs <= 256;
  if (!det) {
    if (b128)
      launch(moe_big<128, 1>, (int)grid, sm, P);
    else if (b256)
      launch(moe_big<256, 177>, (int)grid, sm, P);
    else
      launch(moe_big<0, 0>, (int)grid, sm, P);
  } else {
    if (b128)
      launch(moe_big<128, 4097>, (int)grid, sm, P);
    else if (b256)
      launch(moe_big<256, 4273>, (int)grid, sm, P);
    else
      launch(moe_big<0, 4096>, (int)grid, sm, P);
  }
}
