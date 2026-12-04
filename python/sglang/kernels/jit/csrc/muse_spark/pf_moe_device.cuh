// pf: the routed Muse Spark experts at prefill sizes on H200 (sm_90a). Device code of the judged pf kernel
// (kernels/muse_prefill_layer/dev/pf, passed on the prefill judge); only wgmma_gen.inc's long lines are wrapped.
// Grouped GEMMs on register-A wgmma: the NVFP4 weights are the A operand (m64 per instruction, decoded to bf16 in
// registers with the v37 code words: a0 = w & M, a1 = rotl(w, 10) & M, a2 = rotl(w, 13) & M,
// a3 = ((w & 0x1B001B) * 4228) & M, times the bf16 block-scale pair), the expert's tokens the B operand (N = 32 / 64 /
// 128 token rows x 64 k, a TMA box with the 128-byte swizzle). A CTA tile is 256 weight rows (two consumer
// warpgroups x two m64 tiles) x N tokens over the whole k (64 stages of 64 k: 9 KB of weights + the token box), fed
// by a producer warp that claims tiles dynamically (order expert, row block, token tile: the token tiles of one row
// block run side by side and share its weights in L2). Gemm 1's rows are interleaved (each 16-row tile: 8 gate rows,
// then the 8 up rows of the same features), so a thread holds gate and up of the same (feature, token) and writes
// silu(gate) * up; gemm 2 writes z = y * (1 + post-norm w) as bf16 and red.adds sum(z^2) per route.
// Launches: pf_route (local route counts; the last block lays out the experts and the tile tables), pf_gather
// (pre-expert norm, rows scattered to their expert-sorted positions), pf_gemm<1>, pf_gemm<2>, pf_final (per token:
// sum over its local routes of g * z * rsqrt(mean z^2 + 1e-8)).
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace pf {

constexpr int D = 4096;
constexpr int NE = 32;
constexpr int SLAB = 4608;               // one 128-row n-block's 64-k slab: 4096 B code words, 512 B scale words
constexpr int WST = 2 * SLAB;            // a stage's weights: two n-blocks (256 rows)
constexpr int NST = D / 64;              // stages per tile
constexpr int EROW = 144;                // epilogue staging row: 64 bf16 + 16 B pad
// CW consumer warpgroups (2: each one 128-row n-block = two m64 tiles; 4: each one m64 tile) + the producer
// warpgroup (one active thread); TT tokens per tile at most (token boxes of up to TT rows): smaller TT, smaller
// stages, more of them in flight (the small-token tiles of T <= 3000 are bound by the bytes in flight).
// WIDE: 128-row CTA tiles (one 128-row n-block: consumer warpgroup q takes its m64 tile q) x up to TT = 256 tokens
// (m64n256k16: half the wgmma instructions and the decode per flop of 2 x m64n128); its stages hold one slab.
template <int CW, int TT, bool WIDE = false> struct Cfg {
  static constexpr int XST = TT * 128;   // a stage's token box (TT rows x 64 k bf16, 128-byte swizzle)
  static constexpr int WSTG = WIDE ? SLAB : WST;
  static constexpr int STG = (XST + WSTG + 1023) / 1024 * 1024;   // every box 1 KB aligned
  static constexpr int EWG = (TT > 128 ? 128 : TT) * EROW;  // epilogue staging per consumer warpgroup (128 tokens a pass)
  static constexpr int NSR = (232448 - 3072 - CW * EWG) / (STG + 32);
  static constexpr int NS = NSR > 16 ? 16 : NSR;
  static constexpr int SMEM = 1024 + NS * STG + CW * EWG + 32 * NS + 1024;   // + barriers, tile infos, meta copy
  static constexpr int THREADS = (CW + 1) * 128;
  static constexpr int MT = WIDE ? 1 : 4 / CW;   // m64 tiles per consumer warpgroup
  static constexpr int RT = WIDE ? 128 : 256;    // weight rows per CTA tile
  // setmaxnreg only moves registers within the CTA's launch allocation (kernel registers x THREADS: 168 x 384 for
  // CW 2, 96 x 640 for CW 4), so CW x 128 x REGS + 128 x PREGS must not exceed it (else .inc stalls forever);
  // the host checks this against cudaFuncGetAttributes before the first launch
  static constexpr int REGS = CW == 2 ? 232 : 112;
  static constexpr int PREGS = CW == 2 ? 40 : 32;
  static_assert(STG % 1024 == 0 && SMEM <= 232448 && NS >= 4, "pf: stage layout");
};

// meta (int32): written by pf_route's last block, read by the GEMMs and the gather
constexpr int M_CNT = 0, M_OFF = 32, M_N = 64, M_NT = 96, M_B1 = 128, M_B2 = 161, M_TICKET = 200, M_P = 201,
              M_FILL = 208, M_CTR1 = 240, M_CTR2 = 241, M_ERR = 250, M_SIZE = 256;
constexpr int DEP_MAX = 8192;            // merged kernel: release counters per (expert, token tile) (zeroed by pf_route)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint32_t a, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  return ok != 0;
}
// Bounded wait: a protocol bug sets err (the self-test then falls back) instead of hanging; once err is set every
// later wait gives up quickly too.
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph, int* err) {
  if (mbar_try_wait(a, ph)) return;
#pragma unroll 1
  for (int i = 0; i < (1 << 21); ++i) {
    if (mbar_try_wait(a, ph)) return;
    if ((i & 4095) == 4095 && *reinterpret_cast<volatile int*>(err) != 0) return;
  }
  atomicOr(err, 1);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void red_add_f32(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void red_add_gpu(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// K-major B operand with the 128-byte swizzle (8-row groups 1024 B apart); +32 B (2 in the address field) per k-step
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024u >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N>
struct WgMma;
template <>
struct WgMma<32> {
  template <int NJA>
  static __device__ __forceinline__ void run(float (&d)[NJA][4], const uint32_t (&a)[4], uint64_t desc) {
    static_assert(NJA >= 4, "wg_mma: accumulator");
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <>
struct WgMma<64> {
  template <int NJA>
  static __device__ __forceinline__ void run(float (&d)[NJA][4], const uint32_t (&a)[4], uint64_t desc) {
    static_assert(NJA >= 8, "wg_mma: accumulator");
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <>
struct WgMma<128> {
  template <int NJA>
  static __device__ __forceinline__ void run(float (&d)[NJA][4], const uint32_t (&a)[4], uint64_t desc) {
    static_assert(NJA >= 16, "wg_mma: accumulator");
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <>
struct WgMma<256> {
  template <int NJA>
  static __device__ __forceinline__ void run(float (&d)[NJA][4], const uint32_t (&a)[4], uint64_t desc) {
    static_assert(NJA >= 32, "wg_mma: accumulator");
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "{%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]),
          "+f"(d[16][0]), "+f"(d[16][1]), "+f"(d[16][2]), "+f"(d[16][3]), "+f"(d[17][0]), "+f"(d[17][1]), "+f"(d[17][2]), "+f"(d[17][3]),
          "+f"(d[18][0]), "+f"(d[18][1]), "+f"(d[18][2]), "+f"(d[18][3]), "+f"(d[19][0]), "+f"(d[19][1]), "+f"(d[19][2]), "+f"(d[19][3]),
          "+f"(d[20][0]), "+f"(d[20][1]), "+f"(d[20][2]), "+f"(d[20][3]), "+f"(d[21][0]), "+f"(d[21][1]), "+f"(d[21][2]), "+f"(d[21][3]),
          "+f"(d[22][0]), "+f"(d[22][1]), "+f"(d[22][2]), "+f"(d[22][3]), "+f"(d[23][0]), "+f"(d[23][1]), "+f"(d[23][2]), "+f"(d[23][3]),
          "+f"(d[24][0]), "+f"(d[24][1]), "+f"(d[24][2]), "+f"(d[24][3]), "+f"(d[25][0]), "+f"(d[25][1]), "+f"(d[25][2]), "+f"(d[25][3]),
          "+f"(d[26][0]), "+f"(d[26][1]), "+f"(d[26][2]), "+f"(d[26][3]), "+f"(d[27][0]), "+f"(d[27][1]), "+f"(d[27][2]), "+f"(d[27][3]),
          "+f"(d[28][0]), "+f"(d[28][1]), "+f"(d[28][2]), "+f"(d[28][3]), "+f"(d[29][0]), "+f"(d[29][1]), "+f"(d[29][2]), "+f"(d[29][3]),
          "+f"(d[30][0]), "+f"(d[30][1]), "+f"(d[30][2]), "+f"(d[30][3]), "+f"(d[31][0]), "+f"(d[31][1]), "+f"(d[31][2]), "+f"(d[31][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <int N, int NJA>
__device__ __forceinline__ void wg_mma(float (&d)[NJA][4], const uint32_t (&a)[4], uint64_t desc) { WgMma<N>::run(d, a, desc); }

__device__ __forceinline__ uint32_t b2_as_u32(__nv_bfloat162 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __nv_bfloat162 u32_as_b2(uint32_t u) { return *reinterpret_cast<__nv_bfloat162*>(&u); }
// v37 scale words: (k-step 2i rows g, g+8, k-step 2i+1 rows g, g+8) -> the bf16x2 (row g, row g+8) of scale * 2^106
__device__ __forceinline__ uint32_t scale_pair_bf16(uint32_t s32, int odd) {
  uint32_t k7;
  asm("mov.b32 %0, 0x70007000;\n" : "=r"(k7));
  const uint32_t v = odd ? __funnelshift_l(s32, s32, 8) : s32;
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;\n" : "=r"(r) : "r"(v), "n"(0x0FF00FF0), "r"(k7));
  return r;
}
// one m16 x k16 A fragment (e2m1 * scale * 2^-20 as bf16) from its code word and scale pair
__device__ __forceinline__ void dec_frag(uint32_t (&a)[4], uint32_t w, uint32_t sc) {
  const __nv_bfloat162 s = u32_as_b2(sc);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  a[0] = b2_as_u32(__hmul2(u32_as_b2(w & 0x81C081C0u), slo));
  a[1] = b2_as_u32(__hmul2(u32_as_b2(__funnelshift_l(w, w, 10) & 0x81C081C0u), shi));
  a[2] = b2_as_u32(__hmul2(u32_as_b2(__funnelshift_l(w, w, 13) & 0x81C081C0u), slo));
  a[3] = b2_as_u32(__hmul2(u32_as_b2(((w & 0x001B001Bu) * 4228u) & 0x81C081C0u), shi));
}
template <int I>
__device__ __forceinline__ void dec_step(uint32_t (&a0)[4], uint32_t (&a1)[4], const uint4& cw0, const uint4& cw1,
                                         const uint2& sw0, const uint2& sw1) {
  const uint32_t w0 = I == 0 ? cw0.x : I == 1 ? cw0.y : I == 2 ? cw0.z : cw0.w;
  const uint32_t w1 = I == 0 ? cw1.x : I == 1 ? cw1.y : I == 2 ? cw1.z : cw1.w;
  dec_frag(a0, w0, scale_pair_bf16(I < 2 ? sw0.x : sw0.y, I & 1));
  dec_frag(a1, w1, scale_pair_bf16(I < 2 ? sw1.x : sw1.y, I & 1));
}

struct GP {
  const uint8_t* w;        // [32 e][XB][64 stages][2 n-blocks][SLAB]
  const float* gs;         // [32] global scale * 2^20
  int* meta;
  __nv_bfloat16* out;      // gemm 1: silu(gate) * up rows; gemm 2: z rows ([P][4096], expert-sorted positions)
  const float* pw1;        // gemm 2: 1 + post-expert-norm w [4096]
  float* sq;               // gemm 2: per-position sum of z^2 (zeroed by pf_gather)
  int XB;                  // row blocks per expert: 256-row 32 (gemm 1) / 16 (gemm 2); WIDE 128-row 64 / 32
  int gemm;                // 1 or 2
};
// tile info word (ring slot of a tile's first stage): ntok bits 0-8, N select bits 9-10 (32 << nsel), gemm 2 bit 11,
// (expert, token tile) index bits 12-30 (merged kernel)
__device__ __forceinline__ int info_word(int ntok, int nsel, int g2, int di) { return ntok | (nsel << 9) | (g2 << 11) | (di << 12); }

// One CTA tile of N tokens: 64 stages starting at ring index k0 (its first stage already waited), then the epilogue.
// Consumer warpgroup q takes n-block 2 xb + q / (CW / 2) and its m64 tiles t0 .. t0 + MT - 1 (t0 = 0 for CW 2,
// q & 1 for CW 4); warp wq of it decodes 16-row tile 4 t + wq of each. DBG (timing only): 2 = no wgmma.
template <int G, int N, int CW, int TT, int DBG, int GK, bool WIDE>
__device__ __forceinline__ void tile_run(const GP& p, unsigned char* sm, uint32_t base, uint32_t full0, uint32_t empty0,
                                         int k0, int4 inf, int q, int wq, int lane, unsigned char* epi, int* err,
                                         int* dep) {
  using C = Cfg<CW, TT, WIDE>;
  constexpr int NS = C::NS, MT = C::MT, NJ = N / 8, STG = C::STG, XST = C::XST, EWG = C::EWG;
  const int g = lane >> 2, c = lane & 3;
  const int nbh = WIDE ? 0 : (CW == 2 ? q : (q >> 1)), t0 = WIDE ? q : (CW == 2 ? 0 : (q & 1));
  float acc[MT][NJ][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[t][j][r] = 0.f;
  uint32_t a[2][MT][4];
  uint4 cw[MT];
  uint2 sw[MT];
  auto ldw = [&](int slot) {
    const unsigned char* ws = sm + slot * STG + XST + nbh * SLAB;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      cw[t] = *reinterpret_cast<const uint4*>(ws + (4 * (t0 + t) + wq) * 512 + lane * 16);
      sw[t] = *reinterpret_cast<const uint2*>(ws + 4096 + (4 * (t0 + t) + wq) * 64 + g * 8);
    }
  };
  auto dec = [&](uint32_t (&ab)[MT][4], int i) {   // i: a constant after unrolling
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint32_t w = i == 0 ? cw[t].x : i == 1 ? cw[t].y : i == 2 ? cw[t].z : cw[t].w;
      if constexpr (DBG & 4) {   // timing only: no decode (constant fragments)
        ab[t][0] = ab[t][1] = ab[t][2] = ab[t][3] = 0x3C003C00u ^ (w & 0x00010001u);
      } else {
        dec_frag(ab[t], w, scale_pair_bf16(i < 2 ? sw[t].x : sw[t].y, i & 1));
      }
    }
  };
  // GK k-steps per wgmma group (one fence / commit / wait per group, depth 1: the next group is decoded into the other
  // register buffer while this one runs)
  constexpr int GPS = 4 / GK, U = GK == 4 ? 2 : 1;   // groups per stage, stages per unrolled step
  uint32_t ab[2][GK][MT][4];
  auto decg = [&](uint32_t (&dst)[GK][MT][4], int i0) {
#pragma unroll
    for (int i = 0; i < GK; ++i) dec(dst[i], i0 + i);
  };
  auto mmag = [&](uint32_t (&src)[GK][MT][4], uint64_t d, int i0) {
    if constexpr (DBG & 2) {
#pragma unroll
      for (int i = 0; i < GK; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t)
          acc[t][0][0] += __uint_as_float(src[i][t][0] ^ src[i][t][1] ^ src[i][t][2] ^ src[i][t][3]) * (float)(d & 1);
    } else {
      wg_fence();
#pragma unroll
      for (int i = 0; i < GK; ++i)
#pragma unroll
        for (int t = 0; t < MT; ++t) wg_mma<N>(acc[t], src[i][t], d + (uint64_t)(2 * (i0 + i)));
      wg_commit();
      wg_wait<1>();
    }
  };
  int slot = k0 % NS;
  ldw(slot);
  decg(ab[0], 0);
#pragma unroll 1
  for (int st0 = 0; st0 < NST; st0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st = st0 + u;
      const uint64_t d0 = wg_desc(base + (uint32_t)(slot * STG));
#pragma unroll
      for (int gq = 0; gq < GPS; ++gq) {
        const int gi = u * GPS + gq;   // a constant: buffer gi & 1
        mmag(ab[gi & 1], d0, gq * GK);
        if (gq == 0 && st > 0) {   // the previous group, the last of the previous stage, is done: release its slot
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8u * (uint32_t)((k0 + st - 1) % NS));
        }
        if (gq + 1 < GPS) {
          decg(ab[(gi + 1) & 1], (gq + 1) * GK);
        } else if (st + 1 < NST) {
          const int kn = k0 + st + 1;
          slot = kn % NS;
          mbar_wait(full0 + 8u * (uint32_t)slot, (uint32_t)((kn / NS) & 1), err);
          ldw(slot);
          decg(ab[(gi + 1) & 1], 0);
        }
      }
    }
  }
  if constexpr (!(DBG & 2)) wg_wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(empty0 + 8u * (uint32_t)((k0 + NST - 1) % NS));

  const int e = inf.x, xb = inf.y, row0 = inf.z, ntok = inf.w & 0x1FF;
  const int nb = WIDE ? xb : 2 * xb + nbh;
  const float s = __ldg(p.gs + e);
  unsigned char* stg = epi + q * EWG;
  const int tq = (wq << 5) | lane;
  constexpr int NH = N > 128 ? 2 : 1, JH = NJ / NH;   // epilogue passes of up to 128 tokens
  if (G == 1) {
    // features 8 (4 t + wq) + g of n-block nb (gate rows g, up rows g + 8); staged as [token][32 MT features]
    constexpr int RB = 64 * MT + 16, PARTS = 4 * MT;
#pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
#pragma unroll
      for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int jj = 0; jj < JH; ++jj) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float gv = acc[t][hh * JH + jj][h] * s, uv = acc[t][hh * JH + jj][2 + h] * s;
            const float iv = gv / (1.f + __expf(-gv)) * uv;
            const int tok = 8 * jj + 2 * c + h, f = 8 * (4 * t + wq) + g;
            *reinterpret_cast<__nv_bfloat16*>(stg + tok * RB + f * 2) = __float2bfloat16(iv);
          }
        }
      }
      named_bar(1 + q, 128);
      __nv_bfloat16* dst = p.out + (size_t)(row0 + 128 * hh) * D + 64 * nb + 32 * t0;
      const int nv = ntok - 128 * hh;
      for (int idx = tq; idx < (N / NH) * PARTS; idx += 128) {
        const int tok = idx / PARTS, part = idx % PARTS;
        if (tok < nv)
          *reinterpret_cast<uint4*>(dst + (size_t)tok * D + part * 8) = *reinterpret_cast<const uint4*>(stg + tok * RB + part * 16);
      }
      if (hh == NH - 1 && dep != nullptr) fence_acq_rel_gpu();   // merged kernel: these rows, then the release below
      named_bar(1 + q, 128);
    }
    if (dep != nullptr && tq == 0) red_add_gpu(dep + (inf.w >> 12), 1);
  } else {
#pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
      float ssq[JH][2];
#pragma unroll
      for (int jj = 0; jj < JH; ++jj) ssq[jj][0] = ssq[jj][1] = 0.f;
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int rl = 16 * wq + g;   // row within this m64 tile (64 rows: 64 (t0 + t) .. of the n-block)
        const int r0 = 128 * nb + 64 * (t0 + t);
        const float pa = __ldg(p.pw1 + r0 + rl) * s, pb = __ldg(p.pw1 + r0 + rl + 8) * s;
#pragma unroll
        for (int jj = 0; jj < JH; ++jj) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float za = acc[t][hh * JH + jj][h] * pa, zb = acc[t][hh * JH + jj][2 + h] * pb;
            ssq[jj][h] += za * za + zb * zb;
            const int tok = 8 * jj + 2 * c + h;
            *reinterpret_cast<__nv_bfloat16*>(stg + tok * EROW + rl * 2) = __float2bfloat16(za);
            *reinterpret_cast<__nv_bfloat16*>(stg + tok * EROW + (rl + 8) * 2) = __float2bfloat16(zb);
          }
        }
        named_bar(1 + q, 128);
        __nv_bfloat16* dst = p.out + (size_t)(row0 + 128 * hh) * D + r0;
        const int nv = ntok - 128 * hh;
        for (int idx = tq; idx < (N / NH) * 8; idx += 128) {
          const int tok = idx >> 3, part = idx & 7;
          if (tok < nv)
            *reinterpret_cast<uint4*>(dst + (size_t)tok * D + part * 8) = *reinterpret_cast<const uint4*>(stg + tok * EROW + part * 16);
        }
        named_bar(1 + q, 128);
      }
#pragma unroll
      for (int jj = 0; jj < JH; ++jj) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float v = ssq[jj][h];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          const int tok = 128 * hh + 8 * jj + 2 * c + h;
          if (g == 0 && tok < ntok) red_add_f32(p.sq + row0 + tok, v);
        }
      }
    }
  }
}

// consumer side of both kernels: tiles from the ring until the producer's sentinel
template <int CW, int TT, int DBG, bool MERGED, int GK, bool WIDE>
__device__ __forceinline__ void consume(const GP& p1, const GP& p2, unsigned char* sm, uint32_t base, uint32_t full0,
                                        uint32_t empty0, const int4* info, int warp, int lane, unsigned char* epi,
                                        int* err, int* dep) {
  using C = Cfg<CW, TT, WIDE>;
  constexpr int NS = C::NS;
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(C::REGS) : "memory");
  const int q = warp >> 2, wq = warp & 3;
  int k = 0;
  for (;;) {
    const int slot = k % NS;
    mbar_wait(full0 + 8u * slot, (uint32_t)((k / NS) & 1), err);
    const int4 inf = info[slot];
    if (inf.x < 0) break;
    const int nsel = (inf.w >> 9) & 3;
    if (MERGED && ((inf.w >> 11) & 1)) {
      if (TT >= 128 && nsel == 2) tile_run<2, (TT >= 128 ? 128 : 32), CW, TT, DBG, GK, WIDE>(p2, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
      else if (TT >= 64 && nsel == 1) tile_run<2, (TT >= 64 ? 64 : 32), CW, TT, DBG, GK, WIDE>(p2, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
      else tile_run<2, 32, CW, TT, DBG, GK, WIDE>(p2, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
    } else {
      constexpr int G1 = MERGED ? 1 : 0;   // non-merged: p1 is this kernel's gemm (p1.gemm)
      if (MERGED || p1.gemm == 1) {
        if (TT >= 256 && nsel == 3) tile_run<1, (TT >= 256 ? 256 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, G1 ? dep : nullptr);
        else if (TT >= 128 && nsel == 2) tile_run<1, (TT >= 128 ? 128 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, G1 ? dep : nullptr);
        else if (TT >= 64 && nsel == 1) tile_run<1, (TT >= 64 ? 64 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, G1 ? dep : nullptr);
        else tile_run<1, 32, CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, G1 ? dep : nullptr);
      } else {
        if (TT >= 256 && nsel == 3) tile_run<2, (TT >= 256 ? 256 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
        else if (TT >= 128 && nsel == 2) tile_run<2, (TT >= 128 ? 128 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
        else if (TT >= 64 && nsel == 1) tile_run<2, (TT >= 64 ? 64 : 32), CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
        else tile_run<2, 32, CW, TT, DBG, GK, WIDE>(p1, sm, base, full0, empty0, k, inf, q, wq, lane, epi, err, nullptr);
      }
    }
    k += NST;
  }
}

// producer: claims tiles (one queue: [0, t1) gemm 1 of p1, then [t1, t1 + t2) gemm 2 of p2 when merged), streams each
// tile's 64 stages (weights bulk copy + token box); merged gemm-2 tiles wait for their token tile's gemm-1 releases.
// DBG 1: no token boxes (timing only).
template <int CW, int TT, int DBG, bool MERGED, bool WIDE>
__device__ __forceinline__ void produce(const GP& p1, const GP& p2, int* dep, int* smeta, uint32_t base, uint32_t full0,
                                        uint32_t empty0, int4* info, int lane, int* err, const CUtensorMap* a32,
                                        const CUtensorMap* a64, const CUtensorMap* a128, const CUtensorMap* b32,
                                        const CUtensorMap* b64, const CUtensorMap* b128, const CUtensorMap* a256) {
  using C = Cfg<CW, TT, WIDE>;
  constexpr int NS = C::NS, STG = C::STG, XST = C::XST, WSTG = C::WSTG;
  int* const meta = p1.meta;
  const bool g2only = !MERGED && p1.gemm == 2;
  smeta[lane] = meta[M_OFF + lane];
  smeta[32 + lane] = meta[M_N + lane];
  smeta[64 + lane] = meta[M_NT + lane];
  smeta[96 + lane] = meta[(g2only ? M_B2 : M_B1) + lane];
  smeta[129 + lane] = meta[M_B2 + lane];
  if (lane == 0) {
    smeta[128] = meta[(g2only ? M_B2 : M_B1) + 32];
    smeta[161] = MERGED ? meta[M_B2 + 32] : 0;
  }
  __syncwarp();
  if (lane != 0) return;
  int* const ctr = meta + (g2only ? M_CTR2 : M_CTR1);
  const int t1 = smeta[128], total = t1 + smeta[161];
  int k = 0;
  for (;;) {
    const int i = atomicAdd(ctr, 1);
    int e = -1, g2 = 0, r = i;
    const int* bs = smeta + 96;
    if (i >= t1) { g2 = 1; r = i - t1; bs = smeta + 129; }
    if (i < total) {
      e = 0;
      while (bs[e + 1] <= r) ++e;
    }
    const int slot0 = k % NS;
    if (k >= NS) mbar_wait(empty0 + 8u * slot0, (uint32_t)(((k / NS) - 1) & 1), err);
    if (e < 0) {
      info[slot0] = make_int4(-1, 0, 0, 0);
      mbar_arrive(full0 + 8u * slot0);
      break;
    }
    const int nt = smeta[64 + e];
    r -= bs[e];
    const int xb = r / nt, tt = r - xb * nt;
    const int row0 = smeta[e] + TT * tt, ntok = min(TT, smeta[32 + e] - TT * tt);
    const int nsel = (TT >= 256 && ntok > 128) ? 3 : (ntok > 64 ? 2 : (ntok > 32 ? 1 : 0));
    const int di = smeta[96 + e] / 32 + tt;   // (expert, token tile) index (merged: smeta[96] = gemm-1 bases)
    const bool second = MERGED && g2;
    const CUtensorMap* mp = second ? (nsel == 2 ? b128 : (nsel == 1 ? b64 : b32))
                                   : (nsel == 3 ? a256 : (nsel == 2 ? a128 : (nsel == 1 ? a64 : a32)));
    const uint32_t txb = (uint32_t)(WSTG + ((DBG & 1) ? 0 : (32 << nsel) * 128));
    info[slot0] = make_int4(e, xb, row0, info_word(ntok, nsel, second ? 1 : 0, di));
    const GP& gp = second ? p2 : p1;
    // WIDE: 128-row block xb = half xb & 1 of the stored 256-row block xb >> 1 (gp.XB counts 128-row blocks)
    const uint8_t* wsrc = WIDE ? gp.w + (size_t)(e * (gp.XB >> 1) + (xb >> 1)) * NST * WST + (size_t)(xb & 1) * SLAB
                               : gp.w + (size_t)(e * gp.XB + xb) * NST * WST;
    for (int s = 0; s < NST; ++s, ++k) {
      const int slot = k % NS;
      if (s > 0 && k >= NS) mbar_wait(empty0 + 8u * slot, (uint32_t)(((k / NS) - 1) & 1), err);
      const uint32_t st = base + (uint32_t)(slot * STG);
      mbar_expect_tx(full0 + 8u * slot, txb);
      bulk_g2s(st + XST, wsrc + (size_t)s * WST, WSTG, full0 + 8u * slot);
      if (second && s == 0) {   // this token tile's silu rows: all of gemm 1's releases
        const int need = 32 * CW;
        if (ld_acquire_gpu(dep + di) < need) {
#pragma unroll 1
          for (int it = 0; ld_acquire_gpu(dep + di) < need; ++it) {
            if (it > (1 << 22) || *reinterpret_cast<volatile int*>(err) != 0) { atomicOr(err, 2); break; }
            __nanosleep(64);
          }
        }
        fence_proxy_async_global();
      }
      if (!(DBG & 1)) tma_2d(st, mp, s * 64, row0, full0 + 8u * slot);
    }
  }
}

template <int CW, int TT, int DBG, bool MERGED, int GK, bool WIDE>
__device__ __forceinline__ void gemm_main(const GP& p1, const GP& p2, int* dep, const CUtensorMap* a32,
                                          const CUtensorMap* a64, const CUtensorMap* a128, const CUtensorMap* b32,
                                          const CUtensorMap* b64, const CUtensorMap* b128, const CUtensorMap* a256) {
  using C = Cfg<CW, TT, WIDE>;
  constexpr int NS = C::NS, STG = C::STG, EWG = C::EWG;
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  const uint32_t base = (smem_u32(sm_raw) + 1023u) & ~1023u;
  unsigned char* const sm = sm_raw + (base - smem_u32(sm_raw));
  unsigned char* const epi = sm + NS * STG;
  const uint32_t full0 = base + (uint32_t)(NS * STG + CW * EWG), empty0 = full0 + 8u * NS;
  int4* const info = reinterpret_cast<int4*>(sm + NS * STG + CW * EWG + 16 * NS);
  int* const smeta = reinterpret_cast<int*>(sm + NS * STG + CW * EWG + 32 * NS);   // off n nt base1[33] base2[33]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(full0 + 8u * i, 1u);
      mbar_init(empty0 + 8u * i, 4u * CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  pdl_trigger();
  pdl_wait();   // meta and the token rows come from the previous kernels
  int* const err = p1.meta + M_ERR;
  if (warp >= 4 * CW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(C::PREGS) : "memory");
    if (warp == 4 * CW)
      produce<CW, TT, DBG, MERGED, WIDE>(p1, p2, dep, smeta, base, full0, empty0, info, lane, err, a32, a64, a128, b32, b64, b128, a256);
    return;
  }
  consume<CW, TT, DBG, MERGED, GK, WIDE>(p1, p2, sm, base, full0, empty0, info, warp, lane, epi, err, dep);
}

// one GEMM (p.gemm 1 or 2)
template <int CW, int TT, int DBG, int GK, bool WIDE>
__global__ void __launch_bounds__(Cfg<CW, TT, WIDE>::THREADS, 1) pf_gemm(const __grid_constant__ GP p, const __grid_constant__ CUtensorMap m32,
                                                                        const __grid_constant__ CUtensorMap m64,
                                                                        const __grid_constant__ CUtensorMap m128,
                                                                        const __grid_constant__ CUtensorMap m256) {
  gemm_main<CW, TT, DBG, false, GK, WIDE>(p, p, nullptr, &m32, &m64, &m128, &m32, &m64, &m128, &m256);
}

// Both GEMMs in one persistent kernel: one dynamic queue (gemm-1 tiles, then gemm-2 tiles, each ordered expert, row
// block, token tile); a gemm-1 tile's warpgroups each release dep[(expert, token tile)] after their rows are stored,
// and a gemm-2 tile's producer streams its first stage's weights, then waits for all 32 x CW releases of its token
// tile before the token boxes (no kernel boundary between the GEMMs).
struct GP12 {
  GP g1, g2;
  int* dep;
};
template <int CW, int TT, int GK>
__global__ void __launch_bounds__(Cfg<CW, TT>::THREADS, 1) pf_gemm12(const __grid_constant__ GP12 p,
    const __grid_constant__ CUtensorMap x32, const __grid_constant__ CUtensorMap x64, const __grid_constant__ CUtensorMap x128,
    const __grid_constant__ CUtensorMap i32, const __grid_constant__ CUtensorMap i64, const __grid_constant__ CUtensorMap i128) {
  gemm_main<CW, TT, 0, true, GK, false>(p.g1, p.g2, p.dep, &x32, &x64, &x128, &i32, &i64, &i128, &x128);
}

// local route counts per expert; the last block lays out the experts (offsets, token tiles, tile bases) and
// zeroes the counters for the next call
__global__ void __launch_bounds__(1024) pf_route(const int* __restrict__ ids, int TK, const int* __restrict__ ls, int* meta,
                                                int* __restrict__ dep, int TT, int rbm) {
  __shared__ int hist[NE];
  __shared__ int last;
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x < NE) hist[threadIdx.x] = 0;
  __syncthreads();
  const int i = blockIdx.x * 1024 + threadIdx.x;
  if (i < TK) {
    const int e = (ids[i] - ls[0]) & 255;
    if (e < NE) atomicAdd(&hist[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < NE && hist[threadIdx.x]) atomicAdd(&meta[M_CNT + threadIdx.x], hist[threadIdx.x]);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&meta[M_TICKET], 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i2 = threadIdx.x; i2 < DEP_MAX; i2 += 1024) dep[i2] = 0;
  if (threadIdx.x < 32) {
    const int e = threadIdx.x;
    const int n = atomicExch(&meta[M_CNT + e], 0);
    const int nt = (n + TT - 1) / TT;
    int sn = n, snt = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xFFFFFFFFu, sn, o), b = __shfl_up_sync(0xFFFFFFFFu, snt, o);
      if (e >= o) { sn += a; snt += b; }
    }
    meta[M_OFF + e] = sn - n;
    meta[M_N + e] = n;
    meta[M_NT + e] = nt;
    meta[M_B1 + e] = 32 * rbm * (snt - nt);   // tiles per token tile: 8192 / 256 (x rbm 2: 128-row tiles)
    meta[M_B2 + e] = 16 * rbm * (snt - nt);
    if (e == 31) {
      meta[M_B1 + 32] = 32 * rbm * snt;
      meta[M_B2 + 32] = 16 * rbm * snt;
      meta[M_P] = sn;
    }
    meta[M_FILL + e] = 0;
    if (e == 0) {
      meta[M_CTR1] = 0;
      meta[M_CTR2] = 0;
      meta[M_TICKET] = 0;
    }
  }
}

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  return b2_as_u32(__floats2bfloat162_rn(a, b));
}

// one warp per token: rmsnorm(x) * (1 + w) as bf16, written to each of its local routes' positions
__global__ void __launch_bounds__(256) pf_gather(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                                 const int* __restrict__ ls, const float* __restrict__ prew, int* meta,
                                                 int* __restrict__ pos, float* __restrict__ sq, __nv_bfloat16* __restrict__ xg,
                                                 int T) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  int el = -1;
  if (lane < 8) {
    const int e = (ids[t * 8 + lane] - ls[0]) & 255;
    el = e < NE ? e : -1;
  }
  const unsigned msk = __ballot_sync(0xFFFFFFFFu, el >= 0);
  int pl = -1;
  if (el >= 0) {
    pl = meta[M_OFF + el] + atomicAdd(&meta[M_FILL + el], 1);
    sq[pl] = 0.f;
  }
  if (lane < 8) pos[t * 8 + lane] = pl;
  if (msk == 0) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)t * D);
  float ss = 0.f;
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    const uint4 v = xr[lane + 32 * m];
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = bf_lo(u[i]), b = bf_hi(u[i]);
      ss += a * a + b * b;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
  const float r = rsqrtf(ss * (1.f / D) + 1e-5f);
  int ps[8];
  int ns = 0;
  unsigned mm = msk;
#pragma unroll 1
  while (mm) {
    const int s = __ffs(mm) - 1;
    mm &= mm - 1;
    ps[ns & 7] = __shfl_sync(0xFFFFFFFFu, pl, s);
    ++ns;
  }
#pragma unroll 4
  for (int m = 0; m < 16; ++m) {
    const uint4 v = xr[lane + 32 * m];   // second read: L1 / L2
    const float4* wp = reinterpret_cast<const float4*>(prew + 8 * (lane + 32 * m));
    const float4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
    uint4 o;
    o.x = pack_bf2(bf_lo(v.x) * r * w0.x, bf_hi(v.x) * r * w0.y);
    o.y = pack_bf2(bf_lo(v.y) * r * w0.z, bf_hi(v.y) * r * w0.w);
    o.z = pack_bf2(bf_lo(v.z) * r * w1.x, bf_hi(v.z) * r * w1.y);
    o.w = pack_bf2(bf_lo(v.w) * r * w1.z, bf_hi(v.w) * r * w1.w);
#pragma unroll 1
    for (int i = 0; i < ns; ++i) reinterpret_cast<uint4*>(xg + (size_t)ps[i] * D)[lane + 32 * m] = o;
  }
}

// per token (256 threads x 16 columns): sum over its local routes of g * z * rsqrt(mean z^2 + 1e-8); the 8 slots'
// positions, weights and norms are loaded together, then every local row's loads are issued before any is used
__global__ void __launch_bounds__(256) pf_final(const int* __restrict__ pos, const float* __restrict__ tw,
                                                const float* __restrict__ sq, const __nv_bfloat16* __restrict__ z,
                                                __nv_bfloat16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, tid = threadIdx.x;
  const int4 pa = reinterpret_cast<const int4*>(pos + t * 8)[0], pb = reinterpret_cast<const int4*>(pos + t * 8)[1];
  const float4 wa = reinterpret_cast<const float4*>(tw + t * 8)[0], wb = reinterpret_cast<const float4*>(tw + t * 8)[1];
  const int ps[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
  const float ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  float f[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) f[s] = ps[s] >= 0 ? ws[s] * rsqrtf(sq[ps[s]] * (1.f / D) + 1e-8f) : 0.f;
  uint4 za[8], zb[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    za[s] = make_uint4(0u, 0u, 0u, 0u);
    zb[s] = za[s];
    if (ps[s] >= 0) {
      const uint4* zr = reinterpret_cast<const uint4*>(z + (size_t)ps[s] * D) + 2 * tid;
      za[s] = zr[0];
      zb[s] = zr[1];
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const uint32_t u[8] = {za[s].x, za[s].y, za[s].z, za[s].w, zb[s].x, zb[s].y, zb[s].z, zb[s].w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[2 * i] += f[s] * bf_lo(u[i]);
      acc[2 * i + 1] += f[s] * bf_hi(u[i]);
    }
  }
  uint4 o0, o1;
  o0.x = pack_bf2(acc[0], acc[1]); o0.y = pack_bf2(acc[2], acc[3]); o0.z = pack_bf2(acc[4], acc[5]); o0.w = pack_bf2(acc[6], acc[7]);
  o1.x = pack_bf2(acc[8], acc[9]); o1.y = pack_bf2(acc[10], acc[11]); o1.z = pack_bf2(acc[12], acc[13]); o1.w = pack_bf2(acc[14], acc[15]);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * D) + 2 * tid;
  dst[0] = o0;
  dst[1] = o1;
}

}  // namespace pf
