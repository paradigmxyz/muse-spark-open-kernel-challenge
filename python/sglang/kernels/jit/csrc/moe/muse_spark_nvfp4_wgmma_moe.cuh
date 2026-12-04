// NVFP4 W4A16 routed experts for Muse Spark on Hopper (SM90a), with the
// post-expert RMSNorm and the top-k weighted sum fused in.
//
// For every (token, slot) routed to one of this rank's 32 local experts:
//   h     = x[token] @ dequant(W13[e]).T            (gate rows [0, I), up rows [I, 2I))
//   inter = silu(h[:, :I]) * h[:, I:]               (rounded to bf16, as the GEMM2 operand)
//   y     = inter @ dequant(W2[e]).T
//   out[token] += topk_weight * rmsnorm(y * norm_w)  (norm_w = the effective post-norm weight)
// dequant(W) = e2m1 code * e4m3 block scale (16 values) * per-expert global scale;
// every product is accumulated in fp32.
//
// One persistent kernel (grid = #SMs, one CTA per SM) runs both GEMMs. Units of work
// (job, 256 weight rows) come from one global atomic queue: all gate/up units first,
// then all down units; a down stage only waits for the two gate/up units that wrote its
// inter columns. A job is one expert's tokens, split into equal chunks of at most 64
// (BIG = 0) or 128 (BIG = 1) tokens. Weights are the wgmma A operand, dequantized in
// registers; x / inter slices are the B operand, streamed into shared memory by TMA.
// SwiGLU runs in the gate/up epilogue; a small combine kernel applies the post-norm and the
// top-k sum. GEMM outputs are rounded to bf16 where stock's Marlin path stores them in bf16.
//
// The packed weight layout is produced by
// python/sglang/kernels/ops/moe/muse_spark_nvfp4_wgmma_moe.py (pack_experts).

#include <sgl_kernel/tensor.h>  // For TensorMatcher
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <stdint.h>

#include <type_traits>

namespace sglang::muse_spark_nvfp4_wgmma_moe {

typedef __nv_bfloat16 bf16;
constexpr int H = 4096, I = 4096;  // expert hidden size and intermediate size

// Weight bit layout (_pack_codes in muse_spark_nvfp4_wgmma_moe.py): fragment regs of a lane's 32-bit word q, before the scale FMA:
// v0 = q & M, v1 = (q*16) & M, v2 = rotl(q,10) & M, v3 = ((q*64) & 0x80C080C0) | ((q>>2) & 0x01000100), M = 0x81C081C0
// (bf16 m, e0, e1, sign at bits 6, 7, 8, 15 and +16; value e2m1 * 2^-126). 6 ALU ops per word; the shifts by 4, 6
// and the >>2 (umulhi by 2^30) are integer multiplies on the FMA pipe, with multipliers ptxas cannot fold.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t m16, uint32_t m64, uint32_t m30,
                                    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t v0 = q & M;
  const uint32_t v1 = (q * m16) & M;
  const uint32_t v2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t v3 = ((q * m64) & 0x80C080C0u) | (__umulhi(q, m30) & 0x01000100u);
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a0) : "r"(v0), "r"(sg), "r"(0x80008000u));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a1) : "r"(v1), "r"(sg8), "r"(0x80008000u));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a2) : "r"(v2), "r"(sg), "r"(0x80008000u));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a3) : "r"(v3), "r"(sg8), "r"(0x80008000u));
}


__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

// A GEMM output as Marlin's NVFP4 epilogue stores it: the fp32 accumulator rounded to bf16, then
// multiplied by the bf16 global scale and rounded again. The accumulator here carries a 2^9 factor
// from the dequant trick and gsc = global scale * 2^9; powers of two do not change the rounding.
__device__ __forceinline__ float marlin_out(float acc, float gsc) { return round_bf16(round_bf16(acc) * gsc); }

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Matches stock's finalize (fused_post_expert_norm_weighted_sum, weight-first): for every local route,
// v = y * norm_w, out += (v * rsqrt(mean(v^2) + eps)) * topk_weight. The sum of squares is a fixed-order
// block reduction, so the output is bitwise reproducible and independent of the batch.
__global__ void __launch_bounds__(512) combine_kernel(const int* __restrict__ ids, const float* __restrict__ tw,
    const bf16* __restrict__ y, const float* __restrict__ nw, bf16* __restrict__ out, int ls, float eps) {
  pdl_wait();
  __shared__ float part[2][16];
  const int tok = blockIdx.x, h0 = threadIdx.x * 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  float4 w0 = *reinterpret_cast<const float4*>(nw + h0), w1 = *reinterpret_cast<const float4*>(nw + h0 + 4);
  float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  int buf = 0;
  for (int s = 0; s < 8; ++s) {
    const int p = tok * 8 + s;
    const int e = ids[p] - ls;
    if (e < 0 || e >= 32) continue;  // the same for the whole block
    const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)p * H + h0);
    const bf16* yv = reinterpret_cast<const bf16*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(yv[i]);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= wv[i];
      q += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (lane == 0) part[buf][warp] = q;
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) ss += part[buf][w];
    buf ^= 1;  // the next route writes the other buffer, so no second barrier is needed
    const float r = rsqrtf(ss * (1.f / H) + eps), sc = tw[p];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += (v[i] * r) * sc;
  }
  __align__(16) bf16 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * H + h0) = *reinterpret_cast<uint4*>(o);
}

// ---- One persistent RS-wgmma kernel for both expert GEMMs.
// grid = #SMs, 1 CTA/SM, 20 warps: 16 consumer warps (4 warpgroups, each 64 rows of a 256-row unit), warp 16 streams
// weights (TMA bulk, 36 KB per 256-K stage), warp 17 streams x / inter slices (TMA bulk). Units (job, 256-row block)
// are handed out by one global atomic queue: all phase-A units (gate/up + SwiGLU) first, then phase-B units (down);
// a phase-B stage waits only for the two phase-A units that wrote its inter columns (per-unit done counters).
// A job = one expert's tokens, at most 64 (8 n-tiles); larger experts are split into equal jobs.
constexpr int WSLOT = 36864, LMAX = 24576;  // LMAX = routing scratch in the x ring (96 KB); list in global
// BIG = 1 is the large-batch tile config (384 threads: 2 consumer warpgroups, so the
// 168-register cap holds a 64 x 128 fp32 accumulator; 640 threads cap at 96 and ptxas ignores setmaxnreg there):
// 384 threads, units of 128 rows (half of a packed 256-row stage, so the weight packing is unchanged), jobs of <= 128
// tokens (wgmma N up to 128), 4 weight slots of 18 KB + 2 x slots of 64 KB, routing read straight from global ids
// (no smem scratch: any M), 1152 job slots.
template <int BIG> struct KC {
  static constexpr int NW = BIG ? 4 : 3, NX = BIG ? 4 : 3, WS_ = BIG ? WSLOT / 2 : WSLOT, XSLOT = 32768;  // BIG x ring = 4 half stages (128 K)
  static constexpr int JMAX = BIG ? 1152 : 448, JSH = BIG ? 7 : 6, NCW = BIG ? 8 : 16, NT = BIG ? 384 : 640;
  static constexpr int UA = BIG ? 64 : 32, UB = BIG ? 32 : 16;  // units per job, phase A / phase B
  static constexpr int SMEM = NW * WS_ + NX * XSLOT + 32 * 8 + (512 + 4 * (JMAX + 1) + 16) * 4;
};
struct WP {
  const uint8_t* wa; const uint8_t* wb; const float* gsa; const float* gsb; const bf16* x; const int* ids;
  int M, ls; bf16* xa; bf16* xb; bf16* y; int* ctr; uint32_t z; int* list; const int* plan;
};
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(su32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void tma_ld(void* d, const void* s, uint32_t n, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(d)), "l"(s), "r"(n), "r"(su32(b)) : "memory");
}
__device__ __forceinline__ void tma_ld_ef(void* d, const void* s, uint32_t n, uint64_t* b) {  // weights: L2 evict-first
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(su32(d)), "l"(s), "r"(n), "r"(su32(b)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// B (x) descriptor: K-major, no swizzle, core matrices [n8][32 k8][8 rows][16 B]: k8 neighbours 128 B apart, n8 4096 B
template <int H = 0> __device__ __forceinline__ uint64_t xdesc(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)((H ? 2048 : 4096) >> 4) << 32);
}
template <int N> struct WGM;
template <> struct WGM<1> {
  static __device__ __forceinline__ void mma0(float (&d)[1][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3"
        "}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[1][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3"
        "}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<2> {
  static __device__ __forceinline__ void mma0(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7"
        "}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7"
        "}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<3> {
  static __device__ __forceinline__ void mma0(float (&d)[3][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11"
        "}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[3][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11"
        "}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<4> {
  static __device__ __forceinline__ void mma0(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<5> {
  static __device__ __forceinline__ void mma0(float (&d)[5][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19"
        "}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[5][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19"
        "}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<6> {
  static __device__ __forceinline__ void mma0(float (&d)[6][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23"
        "}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[6][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23"
        "}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<7> {
  static __device__ __forceinline__ void mma0(float (&d)[7][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27"
        "}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[7][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27"
        "}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<8> {
  static __device__ __forceinline__ void mma0(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<9> {
  static __device__ __forceinline__ void mma0(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35"
        "}, {%36, %37, %38, %39}, %40, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[9][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35"
        "}, {%36, %37, %38, %39}, %40, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<10> {
  static __device__ __forceinline__ void mma0(float (&d)[10][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39"
        "}, {%40, %41, %42, %43}, %44, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[10][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39"
        "}, {%40, %41, %42, %43}, %44, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<11> {
  static __device__ __forceinline__ void mma0(float (&d)[11][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43"
        "}, {%44, %45, %46, %47}, %48, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[11][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43"
        "}, {%44, %45, %46, %47}, %48, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<12> {
  static __device__ __forceinline__ void mma0(float (&d)[12][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
        "}, {%48, %49, %50, %51}, %52, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[12][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
        "}, {%48, %49, %50, %51}, %52, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<13> {
  static __device__ __forceinline__ void mma0(float (&d)[13][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51"
        "}, {%52, %53, %54, %55}, %56, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]),
          "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[13][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51"
        "}, {%52, %53, %54, %55}, %56, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<14> {
  static __device__ __forceinline__ void mma0(float (&d)[14][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55"
        "}, {%56, %57, %58, %59}, %60, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]),
          "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[14][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55"
        "}, {%56, %57, %58, %59}, %60, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<15> {
  static __device__ __forceinline__ void mma0(float (&d)[15][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59"
        "}, {%60, %61, %62, %63}, %64, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]),
          "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]),
          "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[15][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59"
        "}, {%60, %61, %62, %63}, %64, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGM<16> {
  static __device__ __forceinline__ void mma0(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]),
          "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]),
          "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
          "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]),
          "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]),
          "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]),
          "=f"(d[12][0]), "=f"(d[12][1]), "=f"(d[12][2]), "=f"(d[12][3]), "=f"(d[13][0]), "=f"(d[13][1]), "=f"(d[13][2]), "=f"(d[13][3]),
          "=f"(d[14][0]), "=f"(d[14][1]), "=f"(d[14][2]), "=f"(d[14][3]), "=f"(d[15][0]), "=f"(d[15][1]), "=f"(d[15][2]), "=f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};

// x / inter slice layout of a job (rows n < npad, physical k as in the weight packing): element offset of
// (n, k) = st*npad*256 + ((n>>3)*32 + kb)*64 + (n&7)*8 + 2*tt + b, with k = 256 st + 64 cc + 16 tt + 4 s + 2 hk + b,
// kb = (4 cc + s)*2 + hk: the k16 step 4cc+s of the wgmma reads exactly the k values the packed A fragments hold.
template <int H = 0> __device__ __forceinline__ int xoff(int n, int k, int npad) {
  const int st = k >> 8, cc = (k >> 6) & 3, tt = (k >> 4) & 3, s = (k >> 2) & 3, hk = (k >> 1) & 1, b = k & 1;
  if (H)  // BIG: half stages of 128 K, each contiguous: (n, k) = h*npad*128 + ((n>>3)*16 + kb')*64 + ...
    return (k >> 7) * npad * 128 + ((n >> 3) * 16 + ((cc & 1) * 4 + s) * 2 + hk) * 64 + (n & 7) * 8 + 2 * tt + b;
  return st * npad * 256 + ((n >> 3) * 32 + (cc * 4 + s) * 2 + hk) * 64 + (n & 7) * 8 + 2 * tt + b;
}

struct WS {  // shared-memory views
  uint8_t* wring; uint8_t* xring; uint64_t* bars; int* list; int* cntw; int* jE; int* jS; int* jC; int* jrow; int* misc;
};

template <int NTT, bool PB, int BIG>
__device__ __forceinline__ void wg_unit(const WP& P, const WS& S, int j, int ub, int k) {
  constexpr int NW = KC<BIG>::NW, NX = KC<BIG>::NX, WS_ = KC<BIG>::WS_, XSLOT = KC<BIG>::XSLOT, JMAX = KC<BIG>::JMAX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = warp >> 2, w = warp & 3, g = lane >> 2, t = lane & 3;
  const uint32_t m16 = 16u + P.z, m64 = 64u + P.z, m30 = (1u << 30) + P.z, sk = 16u + P.z;
  uint64_t* wfull = S.bars; uint64_t* wempty = S.bars + 4; uint64_t* xfull = S.bars + 8; uint64_t* xempty = S.bars + 12;
  float d[NTT][4];
  int prev = -1;
  auto stage = [&](auto first, int st) {
    constexpr bool FIRST = decltype(first)::value;
    const int kk = k + st, rw = kk % NW;
    const int hx0 = BIG ? 2 * kk : kk, rs = hx0 % NX, rs1 = (hx0 + 1) % NX;
    const uint32_t ph = (uint32_t)(hx0 / NX) & 1u, ph1 = (uint32_t)((hx0 + 1) / NX) & 1u;
    mb_wait(wfull + rw, (uint32_t)(kk / NW) & 1u);
    const uint8_t* pc = S.wring + rw * WS_ + q * 9216;
    const uint2 sc = *reinterpret_cast<const uint2*>(pc + 8192 + (w * 32 + lane) * 8);
    bool xw = false;
    const uint64_t desc = xdesc<BIG>(su32(S.xring + rs * XSLOT));
    const uint64_t desc1 = xdesc<BIG>(su32(S.xring + rs1 * XSLOT));
    uint32_t af[2][2][4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const uint4 cwv = *reinterpret_cast<const uint4*>(pc + ((cc * 4 + w) * 32 + lane) * 16);
      if (cc == 3) { __syncwarp(); if (lane == 0) mb_arrive(wempty + rw); }
      const uint32_t wv = (cc >> 1) ? sc.y : sc.x;
      const uint32_t s0 = 0x4040u | ((2 * (cc & 1)) * 0x0101u), s1 = 0x4040u | ((2 * (cc & 1) + 1) * 0x0101u);
      const uint32_t sg = __byte_perm(wv, 0u, s0) * sk + 0x76807680u, sg8 = __byte_perm(wv, 0u, s1) * sk + 0x76807680u;
      const uint32_t* aw = &cwv.x;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int gi = cc * 2 + hh;  // commit group: 2 k16 steps
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2)
          dq4(aw[2 * hh + s2], sg, sg8, m16, m64, m30, af[gi & 1][s2][0], af[gi & 1][s2][1], af[gi & 1][s2][2], af[gi & 1][s2][3]);
        if (!xw) { mb_wait(xfull + rs, ph); xw = true; }
        if (BIG && cc == 2 && hh == 0) mb_wait(xfull + rs1, ph1);
        wg_fence();
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
          if (FIRST && gi == 0 && s2 == 0)
            WGM<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], desc);
          else
            WGM<NTT>::mma(d, af[gi & 1][s2][0], af[gi & 1][s2][1], af[gi & 1][s2][2], af[gi & 1][s2][3],
                          BIG ? ((cc >> 1) ? desc1 : desc) + (uint64_t)(((cc & 1) * 4 + 2 * hh + s2) * 16)
                              : desc + (uint64_t)((cc * 4 + 2 * hh + s2) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (gi == 0 && prev >= 0) { if (lane == 0) mb_arrive(xempty + prev); prev = -1; }
        if (BIG && gi == 4 && lane == 0) mb_arrive(xempty + rs);  // groups 0-3 (first half) are complete
      }
    }
    prev = BIG ? rs1 : rs;
  };
  stage(std::true_type{}, 0);
#pragma unroll 1
  for (int st = 1; st < 16; ++st) stage(std::false_type{}, st);
  wg_wait<0>();
  if (lane == 0) mb_arrive(xempty + prev);
  const int e = S.jE[j], cnt = S.jC[j], T = ub * (BIG ? 8 : 16) + q * 4 + w;
  if (!PB) {
    const float gsc = P.gsa[e] * 512.f;
    const int npad = S.jrow[j + 1] - S.jrow[j], odd = g & 1;
    const int ce = (8 * T + g) & ~1;
    bf16* xb = P.xb + (size_t)S.jrow[j] * 4096;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      // gate / up as stock's GEMM1 stores them (bf16), then SiLU(gate) * up in fp32.
      const float g0 = marlin_out(d[nt][0], gsc), g1 = marlin_out(d[nt][1], gsc);
      const float v0 = g0 / (1.f + __expf(-g0)) * marlin_out(d[nt][2], gsc);
      const float v1 = g1 / (1.f + __expf(-g1)) * marlin_out(d[nt][3], gsc);
      const float recv = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int n = nt * 8 + 2 * t + odd;
      if (n < cnt) {
        __nv_bfloat162 pr = __floats2bfloat162_rn(odd ? recv : v0, odd ? v1 : recv);
        *reinterpret_cast<__nv_bfloat162*>(xb + xoff<BIG>(n, ce, npad)) = pr;
      }
    }
    fence_async();
    __threadfence();
    asm volatile("bar.sync %0, 128;" ::"r"(2 + q) : "memory");
    if ((tid & 127) == 0) red_rel(P.ctr + 1 + JMAX + j * 32 + (BIG ? ub >> 1 : ub), 1);
  } else {
    const float gsc = P.gsb[e] * 512.f;
    const int n0 = 16 * T + g;
    const int* lj = S.list + S.jS[j];
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        // Rounded to bf16 as stock's GEMM2 output is.
        const float y0 = marlin_out(d[nt][h], gsc), y1 = marlin_out(d[nt][2 + h], gsc);
        const int tk = nt * 8 + 2 * t + h;
        if (tk < cnt) {
          const int p = lj[tk];
          P.y[(size_t)p * 4096 + n0] = __float2bfloat16(y0);  // exact: y0 is already bf16
          P.y[(size_t)p * 4096 + n0 + 8] = __float2bfloat16(y1);
        }
      }
    }
  }
}

template <int BIG>
__device__ __forceinline__ void wg_decode(int u, int nj, int& pb, int& j, int& ub) {
  constexpr int UA = KC<BIG>::UA, UB = KC<BIG>::UB;
  if (u < nj * UA) { pb = 0; j = u / UA; ub = u % UA; } else { pb = 1; const int v = u - nj * UA; j = v / UB; ub = v % UB; }
}

template <int BIG>
__global__ void __launch_bounds__(KC<BIG>::NT, 1) wg_kernel(WP P) {
  constexpr int NW = KC<BIG>::NW, NX = KC<BIG>::NX, WS_ = KC<BIG>::WS_, XSLOT = KC<BIG>::XSLOT, JMAX = KC<BIG>::JMAX;
  constexpr int JSH = KC<BIG>::JSH, NCW = KC<BIG>::NCW, UA = KC<BIG>::UA, UB = KC<BIG>::UB;
  extern __shared__ __align__(1024) uint8_t smraw[];
  WS S;
  S.wring = smraw; S.xring = smraw + NW * WS_;
  S.bars = reinterpret_cast<uint64_t*>(S.xring + NX * XSLOT);  // wfull 0-3, wempty 4-7, xfull 8-10, xempty 11-13, uq 14-21
  S.list = P.list;  // global (every CTA writes the same values)
  S.cntw = reinterpret_cast<int*>(S.bars + 32); S.jE = S.cntw + 512; S.jS = S.jE + JMAX + 1; S.jC = S.jS + JMAX + 1; S.jrow = S.jC + JMAX + 1;
  S.misc = S.jrow + JMAX + 1;  // [0] nj, [8..15] unit fifo
  int* uq = S.misc + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NE = P.M * 8;
  int* ids_s = reinterpret_cast<int*>(S.xring);  // routing scratch, before the x ring is used
  if (tid == 0) {
    for (int i = 0; i < NW; ++i) { mb_init(S.bars + i, 1); mb_init(S.bars + 4 + i, NCW); }
    for (int i = 0; i < NX; ++i) { mb_init(S.bars + 8 + i, 1); mb_init(S.bars + 12 + i, NCW); }
    for (int i = 0; i < 8; ++i) mb_init(S.bars + 16 + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (BIG) {  // routing was done once by rt_count / rt_plan / rt_scatter; copy the job table
    __syncthreads();
    const int nj0 = P.plan[0];
    const int* pj = P.plan + 16;
    for (int i = tid; i <= nj0; i += blockDim.x) {
      S.jE[i] = pj[i]; S.jS[i] = pj[JMAX + 1 + i]; S.jC[i] = pj[2 * (JMAX + 1) + i]; S.jrow[i] = pj[3 * (JMAX + 1) + i];
    }
    if (tid == 0) S.misc[0] = nj0;
    __syncthreads();
  } else {
  // ---- routing, identical in every CTA (deterministic order: by expert, then pair index)
  auto eid = [&](int i) -> int {
    if constexpr (BIG) { const int e = __ldg(P.ids + i) - P.ls; return (e >= 0 && e < 32) ? e : -1; }
    else return ids_s[i];
  };
  if constexpr (!BIG)
    for (int i = tid; i < NE; i += blockDim.x) { const int e = P.ids[i] - P.ls; ids_s[i] = (e >= 0 && e < 32) ? e : -1; }
  for (int i = tid; i < 512; i += blockDim.x) S.cntw[i] = 0;
  __syncthreads();
  const int SEG = ((NE + 32 * NCW - 1) / (32 * NCW)) * 32;
  if (warp < NCW) {
    for (int b = warp * SEG; b < min(NE, (warp + 1) * SEG); b += 32) {
      const int i = b + lane, e = i < NE ? eid(i) : -1;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(m) - 1) S.cntw[warp * 32 + e] += __popc(m);
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int e = lane;
    int run = 0;
    for (int w = 0; w < NCW; ++w) { const int c = S.cntw[w * 32 + e]; S.cntw[w * 32 + e] = run; run += c; }
    int inc = run;
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const int off = inc - run;
    for (int w = 0; w < NCW; ++w) S.cntw[w * 32 + e] += off;
    const int nje = (run + (1 << JSH) - 1) >> JSH;
    int jinc = nje;
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jinc, o); if (lane >= o) jinc += v; }
    const int nj = __shfl_sync(0xffffffffu, jinc, 31);
    for (int s = 0; s < nje; ++s) {
      const int jj = jinc - nje + s, a = run * s / nje, b = run * (s + 1) / nje;
      S.jE[jj] = e; S.jS[jj] = off + a; S.jC[jj] = b - a;
    }
    __syncwarp();
    if (lane == 0) {
      int r = 0;
      for (int jj = 0; jj < nj; ++jj) { S.jrow[jj] = r; r += (S.jC[jj] + 7) & ~7; }
      S.jrow[nj] = r; S.misc[0] = nj;
    }
  }
  __syncthreads();
  if (warp < NCW) {
    for (int b = warp * SEG; b < min(NE, (warp + 1) * SEG); b += 32) {
      const int i = b + lane, e = i < NE ? eid(i) : -1;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      int base = 0;
      if (e >= 0) base = S.cntw[warp * 32 + e];
      __syncwarp();
      if (e >= 0) {
        S.list[base + __popc(m & ((1u << lane) - 1))] = i;
        if (lane == __ffs(m) - 1) S.cntw[warp * 32 + e] = base + __popc(m);
      }
      __syncwarp();
    }
  }
  __syncthreads();
  }
  const int nj = S.misc[0];
  int* xready = P.ctr + 1;
  int* doneA = P.ctr + 1 + JMAX;
  if (warp >= NCW + 2) return;
  if (warp == NCW) {  // ---- weights producer
    if (lane != 0) return;
    const int total = nj * (UA + UB);
    for (int k = 0, m = 0;; k += 16, ++m) {
      int u = atomicAdd(P.ctr, 1);
      if (u >= total) u = -1;
      uq[m & 7] = u;
      mb_arrive(S.bars + 16 + (m & 7));
      if (u < 0) {
        if (k >= NW) mb_wait(S.bars + 4 + k % NW, (uint32_t)(k / NW - 1) & 1u);
        mb_arrive(S.bars + k % NW);
        return;
      }
      int pb, j, ub;
      wg_decode<BIG>(u, nj, pb, j, ub);
      const int e = S.jE[j], u2 = BIG ? ub >> 1 : ub;
      const uint8_t* src = (pb ? P.wb + (size_t)((e * 16 + u2) * 16) * WSLOT : P.wa + (size_t)((e * 32 + u2) * 16) * WSLOT)
                           + (BIG ? (ub & 1) * WS_ : 0);
      for (int st = 0; st < 16; ++st) {
        const int kk = k + st, rw = kk % NW;
        if (kk >= NW) mb_wait(S.bars + 4 + rw, (uint32_t)(kk / NW - 1) & 1u);
        mb_expect(S.bars + rw, WS_);
        tma_ld_ef(S.wring + rw * WS_, src + (size_t)st * WSLOT, WS_, S.bars + rw);
      }
    }
  }
  if (warp == NCW + 1) {  // ---- x / inter producer
    if (lane != 0) return;
    for (int k = 0, m = 0;; k += 16, ++m) {
      mb_wait(S.bars + 16 + (m & 7), (uint32_t)(m >> 3) & 1u);
      const int u = uq[m & 7];
      if (u < 0) return;
      int pb, j, ub;
      wg_decode<BIG>(u, nj, pb, j, ub);
      const int npad = S.jrow[j + 1] - S.jrow[j], cnt = S.jC[j];
      const bf16* xs = (pb ? P.xb : P.xa) + (size_t)S.jrow[j] * 4096;
      if (!pb) { while (ld_acq(xready + j) < cnt) __nanosleep(64); fence_async(); }
      if constexpr (BIG) {  // 32 half stages of 128 K (one phase-A unit's inter columns each)
        for (int h = 0; h < 32; ++h) {
          const int kk = 2 * k + h, rs = kk % NX;
          if (pb) { while (ld_acq(doneA + j * 32 + h) < 4) __nanosleep(64); fence_async(); }
          if (kk >= NX) mb_wait(S.bars + 12 + rs, (uint32_t)(kk / NX - 1) & 1u);
          mb_expect(S.bars + 8 + rs, (uint32_t)npad * 256u);
          tma_ld(S.xring + rs * XSLOT, xs + (size_t)h * npad * 128, (uint32_t)npad * 256u, S.bars + 8 + rs);
        }
      } else
      for (int st = 0; st < 16; ++st) {
        const int kk = k + st, rs = kk % NX;
        if (pb) {
          while (ld_acq(doneA + j * 32 + 2 * st) < 4 || ld_acq(doneA + j * 32 + 2 * st + 1) < 4) __nanosleep(64);
          fence_async();
        }
        if (kk >= NX) mb_wait(S.bars + 12 + rs, (uint32_t)(kk / NX - 1) & 1u);
        mb_expect(S.bars + 8 + rs, (uint32_t)npad * 512u);
        tma_ld(S.xring + rs * XSLOT, xs + (size_t)st * npad * 256, (uint32_t)npad * 512u, S.bars + 8 + rs);
      }
    }
  }
  // ---- consumers: gather this CTA's share of x rows into the phase-A slice layout
  {
    const int R = S.jrow[nj], G = gridDim.x, c = blockIdx.x;
    const int r0 = (int)((long long)R * c / G), r1 = (int)((long long)R * (c + 1) / G);
    for (int kh = 0; kh < 512 / (NCW * 32); ++kh) {
    const int k0 = (tid + kh * NCW * 32) * 8;
    int j = 0;
    for (int rb = r0; rb < r1; rb += 4) {
      uint4 v[4]; int dst[4]; int jj[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = rb + i;
        dst[i] = -1;
        if (r < r1) {
          while (S.jrow[j + 1] <= r) ++j;
          const int n = r - S.jrow[j];
          if (n < S.jC[j]) {
            const int tok = S.list[S.jS[j] + n] >> 3;
            v[i] = __ldg(reinterpret_cast<const uint4*>(P.x + (size_t)tok * 4096 + k0));
            dst[i] = n; jj[i] = j;
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (dst[i] < 0) continue;
        const int jb = jj[i], npad = S.jrow[jb + 1] - S.jrow[jb];
        bf16* xb = P.xa + (size_t)S.jrow[jb] * 4096;
        const uint32_t* vw = &v[i].x;
#pragma unroll
        for (int ww = 0; ww < 4; ++ww)
          *reinterpret_cast<uint32_t*>(xb + xoff<BIG>(dst[i], k0 + 2 * ww, npad)) = vw[ww];
      }
    }
    }
    fence_async();
    __threadfence();
    asm volatile("bar.sync 1, %0;" ::"r"(NCW * 32) : "memory");
    if (tid == 0) {
      for (int jb = 0; jb < nj; ++jb) {
        const int a = max(r0, S.jrow[jb]), b = min(r1, S.jrow[jb] + S.jC[jb]);
        if (b > a) red_rel(xready + jb, b - a);
      }
    }
  }
  // ---- consumers: units in queue order
  for (int k = 0, m = 0;; k += 16, ++m) {
    mb_wait(S.bars + k % NW, (uint32_t)(k / NW) & 1u);
    const int u = uq[m & 7];
    if (u < 0) break;
    int pb, j, ub;
    wg_decode<BIG>(u, nj, pb, j, ub);
    const int ntt = (S.jC[j] + 7) >> 3;
#define U_(N) case N: if (pb) wg_unit<N, true, BIG>(P, S, j, ub, k); else wg_unit<N, false, BIG>(P, S, j, ub, k); break;
    if constexpr (BIG) {
      switch (ntt) { U_(1) U_(2) U_(3) U_(4) U_(5) U_(6) U_(7) U_(8) U_(9) U_(10) U_(11) U_(12) U_(13) U_(14) U_(15)
        default: if (pb) wg_unit<16, true, BIG>(P, S, j, ub, k); else wg_unit<16, false, BIG>(P, S, j, ub, k); }
    } else {
      switch (ntt) { U_(1) U_(2) U_(3) U_(4) U_(5) U_(6) U_(7) default: if (pb) wg_unit<8, true, BIG>(P, S, j, ub, k); else wg_unit<8, false, BIG>(P, S, j, ub, k); }
    }
#undef U_
  }
}

// ---- Routing once for the big config, in three small kernels (the per-CTA routing over all ids cost
// ~350 us at 16384 tokens). Segment = 256 consecutive ids (one warp); order = by expert, then id (as before).
__global__ void __launch_bounds__(256) rt_count(const int* __restrict__ ids, int NE, int ls, int* __restrict__ cw) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, seg = blockIdx.x * 8 + warp;
  int e[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = seg * 256 + it * 32 + lane;
    e[it] = i < NE ? __ldg(ids + i) - ls : -1;
    if (e[it] < 0 || e[it] >= 32) e[it] = -1;
  }
  int c = 0;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const unsigned m = __match_any_sync(0xffffffffu, e[it]);
    const int src = __ffs(m) - 1, ee = e[it];
    // lane L counts expert L: add popc from the leader of the group whose expert is L
    const unsigned isl = __ballot_sync(0xffffffffu, ee >= 0 && lane == src);
    unsigned rem = isl;
    while (rem) {
      const int l = __ffs(rem) - 1; rem &= rem - 1;
      const int el = __shfl_sync(0xffffffffu, ee, l), pc = __shfl_sync(0xffffffffu, __popc(m), l);
      if (lane == el) c += pc;
    }
  }
  cw[seg * 32 + lane] = c;
}

template <int JMAX, int JSH>
__global__ void __launch_bounds__(1024) rt_plan(int* __restrict__ cw, int nseg, int* __restrict__ plan) {
  __shared__ int ps[32][33];
  __shared__ int base[32];
  const int tid = threadIdx.x, e = tid & 31, part = tid >> 5;
  const int per = (nseg + 31) / 32, s0 = part * per, s1 = min(nseg, s0 + per);
  int sum = 0;
  for (int sg = s0; sg < s1; ++sg) sum += cw[sg * 32 + e];
  ps[part][e] = sum;
  __syncthreads();
  if (part == 0) {
    int run = 0;
    for (int p = 0; p < 32; ++p) { const int c = ps[p][e]; ps[p][e] = run; run += c; }
    int inc = run;
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (e >= o) inc += v; }
    const int off = inc - run;
    base[e] = off;
    const int nje = (run + (1 << JSH) - 1) >> JSH;
    int jinc = nje;
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jinc, o); if (e >= o) jinc += v; }
    const int nj = __shfl_sync(0xffffffffu, jinc, 31);
    int* pj = plan + 16;
    for (int s = 0; s < nje; ++s) {
      const int jj = jinc - nje + s, a = run * s / nje, b = run * (s + 1) / nje;
      pj[jj] = e; pj[JMAX + 1 + jj] = off + a; pj[2 * (JMAX + 1) + jj] = b - a;
    }
    __syncwarp();
    __threadfence_block();
    if (e == 0) {
      int r = 0;
      for (int jj = 0; jj < nj; ++jj) { pj[3 * (JMAX + 1) + jj] = r; r += (pj[2 * (JMAX + 1) + jj] + 7) & ~7; }
      pj[3 * (JMAX + 1) + nj] = r; plan[0] = nj;
    }
  }
  __syncthreads();
  int run = base[e] + ps[part][e];
  for (int sg = s0; sg < s1; ++sg) { const int c = cw[sg * 32 + e]; cw[sg * 32 + e] = run; run += c; }
}

__global__ void __launch_bounds__(256) rt_scatter(const int* __restrict__ ids, int NE, int ls, const int* __restrict__ cw,
                                                  int* __restrict__ list) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, seg = blockIdx.x * 8 + warp;
  int e[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = seg * 256 + it * 32 + lane;
    e[it] = i < NE ? __ldg(ids + i) - ls : -1;
    if (e[it] < 0 || e[it] >= 32) e[it] = -1;
  }
  int cur = cw[seg * 32 + lane];  // lane L holds expert L's next slot
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const unsigned m = __match_any_sync(0xffffffffu, e[it]);
    const int b = __shfl_sync(0xffffffffu, cur, e[it] < 0 ? 0 : e[it]);
    if (e[it] >= 0) list[b + __popc(m & ((1u << lane) - 1))] = seg * 256 + it * 32 + lane;
    // advance: lane L adds the size of expert L's group in this round
    const unsigned isl = __ballot_sync(0xffffffffu, e[it] >= 0 && lane == __ffs(m) - 1);
    unsigned rem = isl;
    while (rem) {
      const int l = __ffs(rem) - 1; rem &= rem - 1;
      const int el = __shfl_sync(0xffffffffu, e[it], l), pc = __shfl_sync(0xffffffffu, __popc(m), l);
      if (lane == el) cur += pc;
    }
  }
}

template <typename... KA, typename... AA>
static void pdl_launch(void (*k)(KA...), dim3 grid, dim3 block, cudaStream_t st, AA... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  host::RuntimeCheck(cudaLaunchKernelEx(&cfg, k, ((KA)args)...) == cudaSuccess, "muse wgmma moe: combine launch failed");
}

template <int BIG>
static void wg_launch(const WP& P, cudaStream_t st) {
  static int nsm = 0;
  if (!nsm) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(wg_kernel<BIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, KC<BIG>::SMEM);
  }
  wg_kernel<BIG><<<nsm, KC<BIG>::NT, KC<BIG>::SMEM, st>>>(P);
  host::RuntimeCheck(cudaGetLastError() == cudaSuccess, "muse wgmma moe: kernel launch failed");
}

// x bf16 [M, H]; ids int32 [M, 8] global expert ids; tw fp32 [M, 8]; wa / wb the packed experts;
// gsa / gsb fp32 [32] global scales; nw fp32 [H]; out bf16 [M, H].
// Scratch (from the caller, so CUDA graphs own it): ctr int32 [1 + 33 JMAX], zeroed;
// list int32 [8 M]; xa / xb bf16 [8 M + 8 JMAX, H]; y bf16 [8 M, H]; rt int32 (BIG only) [route_scratch_size].
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView tw,
    tvm::ffi::TensorView wa,
    tvm::ffi::TensorView wb,
    tvm::ffi::TensorView gsa,
    tvm::ffi::TensorView gsb,
    tvm::ffi::TensorView nw,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ctr,
    tvm::ffi::TensorView list,
    tvm::ffi::TensorView xa,
    tvm::ffi::TensorView xb,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView rt,
    int64_t local_start,
    int64_t big,
    double eps) {
  using namespace host;
  const int M = static_cast<int>(x.shape()[0]);
  RuntimeCheck(x.shape()[1] == H && ids.shape()[0] == M && ids.shape()[1] == 8, "muse wgmma moe: bad shapes");
  if (big) {
    RuntimeCheck(M * 8 / 128 + 32 <= KC<1>::JMAX, "muse wgmma moe: too many tokens for one call");
  } else {
    RuntimeCheck(M * 8 <= LMAX, "muse wgmma moe: too many tokens for the 64-token config");
  }
  cudaStream_t st = LaunchKernel::resolve_device(x.device());
  const int JMAX = big ? KC<1>::JMAX : KC<0>::JMAX;
  WP P;
  P.wa = static_cast<const uint8_t*>(wa.data_ptr());
  P.wb = static_cast<const uint8_t*>(wb.data_ptr());
  P.gsa = static_cast<const float*>(gsa.data_ptr());
  P.gsb = static_cast<const float*>(gsb.data_ptr());
  P.x = static_cast<const bf16*>(x.data_ptr());
  P.ids = static_cast<const int*>(ids.data_ptr());
  P.M = M;
  P.ls = static_cast<int>(local_start);
  P.xa = static_cast<bf16*>(xa.data_ptr());
  P.xb = static_cast<bf16*>(xb.data_ptr());
  P.y = static_cast<bf16*>(y.data_ptr());
  int* C = static_cast<int*>(ctr.data_ptr());

  P.ctr = C;
  P.z = 0;  // a runtime zero: keeps the dequant multipliers from being constant-folded
  P.list = static_cast<int*>(list.data_ptr());
  if (big) {
    const int NE = M * 8, nseg = (NE + 255) / 256, nb = (nseg + 7) / 8;
    int* cw = static_cast<int*>(rt.data_ptr());
    int* plan = cw + nb * 8 * 32;
    rt_count<<<nb, 256, 0, st>>>(P.ids, NE, P.ls, cw);
    rt_plan<KC<1>::JMAX, KC<1>::JSH><<<1, 1024, 0, st>>>(cw, nb * 8, plan);
    rt_scatter<<<nb, 256, 0, st>>>(P.ids, NE, P.ls, cw, P.list);
    P.plan = plan;
    wg_launch<1>(P, st);
  } else {
    P.plan = nullptr;
    wg_launch<0>(P, st);
  }
  pdl_launch(
      combine_kernel,
      dim3(M),
      dim3(512),
      st,
      P.ids,
      static_cast<const float*>(tw.data_ptr()),
      static_cast<const bf16*>(P.y),
      static_cast<const float*>(nw.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      P.ls,
      static_cast<float>(eps));
}

}  // namespace sglang::muse_spark_nvfp4_wgmma_moe
