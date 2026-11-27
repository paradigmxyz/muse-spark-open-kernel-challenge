// R3: the routed experts' grouped GEMMs for MoE calls above moe.MAX_TOKENS tokens (r3.py), on Hopper (sm_90a), the
// NVFP4 weights dequantized in registers into wgmma's A operand:
//   K1: inter[row][128 m .. +127] = silu(gate s) (up s), gate / up = x[row] W13[e]^T
//   K2: out[out_rows[row]][256 m .. +255] = bf16(acc s), acc = inter[row] W2[e]^T
// s is the expert's tensor scale x 2^7; rows are the local routes sorted by expert (r3_route, r3_gather). The
// persistent main kernel claims items (up to 128 rows x 8 tile pairs) from a device-built list; mlight2 takes an
// expert's last tile of <= 32 rows, the wide kernel K2's whole 256-row tiles, each as the previous one's dependent.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pf {
// Register-A wgmma m64nNk16: d += A x B, A the decoded weights in registers, B the token box in shared memory.
template <int N> struct WgRS;
#define PF_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define PF_D16(i) PF_D4(i), PF_D4(i + 4), PF_D4(i + 8), PF_D4(i + 12)
template <> struct WgRS<32> {
  static __device__ __forceinline__ void run(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : PF_D16(0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WgRS<64> {
  static __device__ __forceinline__ void run(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : PF_D16(0), PF_D16(16)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WgRS<128> {
  static __device__ __forceinline__ void run(float (&d)[64], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63"
      "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : PF_D16(0), PF_D16(16), PF_D16(32), PF_D16(48)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};

template <> struct WgRS<96> {
  static __device__ __forceinline__ void run(float (&d)[48], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,"
      "%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
      "}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
      : PF_D16(0), PF_D16(16), PF_D16(32)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WgRS<256> {
  static __device__ __forceinline__ void run(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
      "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, "
      "%44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, "
      "%65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, "
      "%86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, "
      "%106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, "
      "%124, %125, %126, %127"
      "}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : PF_D16(0), PF_D16(16), PF_D16(32), PF_D16(48), PF_D16(64), PF_D16(80), PF_D16(96), PF_D16(112)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
#undef PF_D16
#undef PF_D4

// The main kernel's shared memory: a 1 KB header (mbarriers, a 16-byte item header a stage), STAGES stages of
// [128-row token box | 8 tile pairs], and the epilogue's staging tile (kPitch: a row plus 16 bytes).
constexpr int kTileBytes = 576, kPairBytes = 1152;
constexpr int kAct = 128 * 128;
constexpr int kW = 8 * kPairBytes;
constexpr int kStage = kAct + kW;
constexpr int STAGES = 7;
constexpr int KG = 64;
template <int NN> struct Ring { static constexpr int value = NN == 128 ? 4 : 2; };  // A sets in flight a consumer warp
constexpr int kPitch = 128 * 2 + 16;
constexpr int kStaging = 128 * kPitch;
constexpr int kHeader = 1024;
constexpr int kSmem = 1024 + kHeader + STAGES * kStage + kStaging;
static_assert(kSmem <= 232448, "smem");

// An item: (expert, first sorted row, rows, M-tile). Args: a GEMM's (out_rows: each sorted row's output row, or null).
struct Item { int expert, slot0, rows, mtile; };
struct Args {
  const Item* items;
  const int* n_items;
  int* claim;
  const uint8_t* w;
  const float* gs;
  const __nv_bfloat16* nw;
  __nv_bfloat16* out;
  const int* out_rows;
  uint32_t k16;
  int so;

};

// PTX wrappers
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n" ::"r"(bar),
               "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, int pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(pred)
               : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
               "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_4d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3,
                                       uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}],"
               " [%6];" ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar)
               : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts128(uint32_t a, int4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32f(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ void sts32i(uint32_t a, int v) { asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ int lds32i(uint32_t a) {
  int v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ float lds32f(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void stsm_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint64_t smem_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ void fence_a(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory");
}
__device__ __forceinline__ void fence_desc(uint64_t& d) { asm volatile("" : "+l"(d)::"memory"); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// SiLU as stock's activation kernel compiles it (--use_fast_math): approximate FP32 exp2 and reciprocal.
__device__ __forceinline__ float fast_silu(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return x * r;
}
// Decoding (Marlin's trick, vLLM / SGLang, Apache-2.0), as in moe_v3.cu.
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __bfloat162bfloat162(__low2bfloat16(sv)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __bfloat162bfloat162(__high2bfloat16(sv)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t scale_rows(uint2 s, int i, uint32_t k16) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(s.x), "r"(s.y), "r"(0xC480u + 0x1111u * i));
  return r * k16 + 0x77807780u;
}
__device__ __forceinline__ void dequant_tile(uint32_t q, uint32_t sc, uint32_t (&a)[4]) {
  constexpr uint32_t kMask = 0x81C081C0u;
  const uint32_t c2 = q << 2, c6 = q << 6, c8 = __funnelshift_l(q, q, 8), c12 = __funnelshift_l(q, q, 12);
  a[0] = hmul2_lo(c6 & kMask, sc);
  a[1] = hmul2_hi(c12 & kMask, sc);
  a[2] = hmul2_lo(c2 & kMask, sc);
  a[3] = hmul2_hi((q & 0x81808180u) | (c8 & 0x00400040u), sc);
}

struct Smem {  // shared addresses: barriers, headers, the ring, the staging tile
  uint32_t full0, empty0, hdr0, ring, stg;
};

// One item on one consumer warp: per stage, decode the A fragments and issue the wgmmas (the previous stage released
// once its wgmmas retire), then the epilogue via the staging tile (OP: output rows parked there early).
template <bool IS_K1, int NN, bool SS = false, bool OP = false>
__device__ __forceinline__ void run_item(const Args& a, const Item& it, const Smem& s, int& gi, int wg, int wi, int lane) {
  static_assert(!OP || !IS_K1, "OP: K2's epilogue");
  float d0[NN / 2], d1[NN / 2];
#pragma unroll
  for (int i = 0; i < NN / 2; ++i) d0[i] = d1[i] = 0.f;
  fence_acc(d0);
  fence_acc(d1);
  constexpr int RING = SS ? 4 : Ring<NN>::value;
  uint32_t A[RING][2][4];
  uint64_t sd[RING];
  const int g = lane >> 2;
  const uint32_t k16 = a.k16;
  const uint32_t woff = kAct + (uint32_t)(wg * 4 + wi) * kPairBytes;
  const int rel = (wi == 0 && lane == 0);
  int prev = -1;
  int my_orow = 0;
  if constexpr (OP) {
    const int ctid0 = wg * 128 + wi * 32 + lane;
    if (ctid0 < it.rows) my_orow = a.out_rows ? a.out_rows[it.slot0 + ctid0] : it.slot0 + ctid0;
  }
#pragma unroll 1
  for (int q = 0; q < KG; ++q, ++gi) {
    const int slot = gi % STAGES;
    const uint32_t sb = s.ring + (uint32_t)slot * kStage;
    mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STAGES) & 1);
    const uint4 cw0 = lds128(sb + woff + lane * 16), cw1 = lds128(sb + woff + kTileBytes + lane * 16);
    const uint2 sw0 = lds64(sb + woff + 512 + g * 8), sw1 = lds64(sb + woff + kTileBytes + 512 + g * 8);
    const uint64_t d_stage = smem_desc(sb);
    if constexpr (SS) {
#pragma unroll
      for (int t2 = 0; t2 < 2; ++t2) {
        wgmma_wait<1>();
        fence_a(A[t2][0]);
        fence_a(A[t2][1]);
        fence_a(A[t2 + 2][0]);
        fence_a(A[t2 + 2][1]);
        fence_desc(sd[t2]);
        fence_desc(sd[t2 + 2]);
        if (t2 == 1) mbar_arrive_if(s.empty0 + 8 * (prev < 0 ? 0 : prev), rel && prev >= 0);
        dequant_tile(t2 == 0 ? cw0.x : cw0.z, scale_rows(sw0, 2 * t2, k16), A[t2][0]);
        dequant_tile(t2 == 0 ? cw1.x : cw1.z, scale_rows(sw1, 2 * t2, k16), A[t2][1]);
        dequant_tile(t2 == 0 ? cw0.y : cw0.w, scale_rows(sw0, 2 * t2 + 1, k16), A[t2 + 2][0]);
        dequant_tile(t2 == 0 ? cw1.y : cw1.w, scale_rows(sw1, 2 * t2 + 1, k16), A[t2 + 2][1]);
        sd[t2] = d_stage + (uint64_t)(4 * t2);
        sd[t2 + 2] = d_stage + (uint64_t)(4 * t2 + 2);
        fence_a(A[t2][0]);
        fence_a(A[t2][1]);
        fence_a(A[t2 + 2][0]);
        fence_a(A[t2 + 2][1]);
        fence_desc(sd[t2]);
        fence_desc(sd[t2 + 2]);
        wgmma_fence();
        WgRS<NN>::run(d0, A[t2][0], sd[t2]);
        WgRS<NN>::run(d1, A[t2][1], sd[t2]);
        WgRS<NN>::run(d0, A[t2 + 2][0], sd[t2 + 2]);
        WgRS<NN>::run(d1, A[t2 + 2][1], sd[t2 + 2]);
        wgmma_commit();
      }
    } else {
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        const int b = t4 % RING;
        wgmma_wait<RING - 1>();
        fence_a(A[b][0]);
        fence_a(A[b][1]);
        fence_desc(sd[b]);
        if (t4 == RING - 1) mbar_arrive_if(s.empty0 + 8 * (prev < 0 ? 0 : prev), rel && prev >= 0);
        const uint32_t q0 = t4 == 0 ? cw0.x : t4 == 1 ? cw0.y : t4 == 2 ? cw0.z : cw0.w;
        const uint32_t q1 = t4 == 0 ? cw1.x : t4 == 1 ? cw1.y : t4 == 2 ? cw1.z : cw1.w;
        dequant_tile(q0, scale_rows(sw0, t4, k16), A[b][0]);
        dequant_tile(q1, scale_rows(sw1, t4, k16), A[b][1]);
        sd[b] = d_stage + (uint64_t)(t4 * 2);
        fence_a(A[b][0]);
        fence_a(A[b][1]);
        fence_desc(sd[b]);
        wgmma_fence();
        WgRS<NN>::run(d0, A[b][0], sd[b]);
        WgRS<NN>::run(d1, A[b][1], sd[b]);
        wgmma_commit();
      }
    }
    prev = slot;
  }
  wgmma_wait<0>();
  fence_acc(d0);
  fence_acc(d1);
#pragma unroll
  for (int b = 0; b < RING; ++b) {
    fence_a(A[b][0]);
    fence_a(A[b][1]);
    fence_desc(sd[b]);
  }
  mbar_arrive_if(s.empty0 + 8 * prev, rel);

  const int ctid = wg * 128 + wi * 32 + lane;
  const uint32_t lane_off = (uint32_t)((lane & 7) * kPitch + ((lane >> 3) & 1) * 16);
  if constexpr (IS_K1) {

    const float sc = a.gs[it.expert] * 128.f;
    const uint32_t wcol = (uint32_t)(wg * 4 + wi) * 32;
#pragma unroll
    for (int j = 0; j < NN / 8; ++j) {
      const uint32_t r0 = pack_bf16(fast_silu(d0[4 * j + 0] * sc) * (d1[4 * j + 0] * sc),
                                    fast_silu(d0[4 * j + 1] * sc) * (d1[4 * j + 1] * sc));
      const uint32_t r1 = pack_bf16(fast_silu(d0[4 * j + 2] * sc) * (d1[4 * j + 2] * sc),
                                    fast_silu(d0[4 * j + 3] * sc) * (d1[4 * j + 3] * sc));
      stsm_x2_trans(s.stg + (uint32_t)(8 * j * kPitch) + lane_off + wcol, r0, r1);
    }
    bar_sync(1, 256);

    for (int idx = ctid; idx < NN * 16; idx += 256) {
      const int t = idx >> 4, ch = idx & 15;
      if (t < it.rows) {
        const uint4 v = lds128(s.stg + (uint32_t)(t * kPitch + ch * 16));
        *reinterpret_cast<uint4*>(a.out + (size_t)(it.slot0 + t) * 4096 + it.mtile * 128 + ch * 8) = v;
      }
    }
    bar_sync(1, 256);
  } else {

    const float sc = a.gs[it.expert] * 128.f;
    const int row0 = 256 * it.mtile + 32 * (wg * 4 + wi);
    const bool has_nw = a.nw != nullptr;
    const float n00 = has_nw ? __bfloat162float(a.nw[row0 + g]) : 1.f;
    const float n01 = has_nw ? __bfloat162float(a.nw[row0 + g + 8]) : 1.f;
    const float n10 = has_nw ? __bfloat162float(a.nw[row0 + 16 + g]) : 1.f;
    const float n11 = has_nw ? __bfloat162float(a.nw[row0 + 24 + g]) : 1.f;

#pragma unroll
    for (int j = 0; j < NN / 8; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float nv0 = (i >> 1) ? n01 : n00, nv1 = (i >> 1) ? n11 : n10;
        d0[4 * j + i] = d0[4 * j + i] * sc * nv0;
        d1[4 * j + i] = d1[4 * j + i] * sc * nv1;
      }
    }
    if constexpr (OP) {
      if (ctid < it.rows) sts32i(s.stg + (uint32_t)(ctid * kPitch + 256), my_orow);
    }

#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
      if (wg == r) {
        const uint32_t wcol = (uint32_t)wi * 64;
#pragma unroll
        for (int j = 0; j < NN / 8; ++j) {
          stsm_x2_trans(s.stg + (uint32_t)(8 * j * kPitch) + lane_off + wcol, pack_bf16(d0[4 * j], d0[4 * j + 1]),
                        pack_bf16(d0[4 * j + 2], d0[4 * j + 3]));
          stsm_x2_trans(s.stg + (uint32_t)(8 * j * kPitch) + lane_off + wcol + 32, pack_bf16(d1[4 * j], d1[4 * j + 1]),
                        pack_bf16(d1[4 * j + 2], d1[4 * j + 3]));
        }
      }
      bar_sync(1, 256);
      for (int idx = ctid; idx < NN * 16; idx += 256) {
        const int t = idx >> 4, ch = idx & 15;
        if (t < it.rows) {
          const uint4 v = lds128(s.stg + (uint32_t)(t * kPitch + ch * 16));
          size_t orow;
          if constexpr (OP)
            orow = (size_t)lds32i(s.stg + (uint32_t)(t * kPitch + 256));
          else
            orow = a.out_rows ? (size_t)a.out_rows[it.slot0 + t] : (size_t)(it.slot0 + t);
          *reinterpret_cast<uint4*>(a.out + orow * 4096 + 256 * it.mtile + 128 * r + ch * 8) = v;
        }
      }
      bar_sync(1, 256);
    }
  }
}

// The main kernel's body. Warp 8 produces: it claims items, writes each item's header into its first stage and ends
// with expert -1. Warps 0-7 consume. TW: the producer waits for the previous kernel after its last copy, so this grid
// cannot complete before the wide chain's head.
template <bool IS_K1, bool W96 = false, bool TW = false, bool OP = false>
__device__ __forceinline__ void moe_gemm_body(const Args& a, const CUtensorMap& x128, const CUtensorMap& x64,
                                              const CUtensorMap& x32, const CUtensorMap& wmap) {
  extern __shared__ unsigned char smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  Smem s;
  s.full0 = base;
  s.empty0 = base + 8 * 16;
  s.hdr0 = base + 256;
  s.ring = base + kHeader;
  s.stg = s.ring + STAGES * kStage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < STAGES) {
    mbar_init(s.full0 + 8 * threadIdx.x, 1);
    mbar_init(s.empty0 + 8 * threadIdx.x, 2);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  constexpr int kPairs = IS_K1 ? 256 : 128;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8) {
      const int n_items = *reinterpret_cast<const volatile int*>(a.n_items);
      int gi = 0;
      for (;;) {
        int ii = 0;
        if (lane == 0) ii = atomicAdd(a.claim, 1);
        ii = __shfl_sync(0xffffffffu, ii, 0);
        const bool end = ii >= n_items;
        Item it{-1, 0, 0, 0};
        if (!end) it = a.items[ii];
        const uint32_t rows_box = it.rows <= 32 ? 32 : it.rows <= 64 ? 64 : 128;
        const CUtensorMap* map = rows_box == 32 ? &x32 : rows_box == 64 ? &x64 : &x128;
        const size_t pair = (size_t)it.expert * kPairs + it.mtile * 8 + (lane & 7);
        for (int q = 0; q < (end ? 1 : KG); ++q, ++gi) {
          const int slot = gi % STAGES;
          if (gi >= STAGES) mbar_wait(s.empty0 + 8 * slot, (uint32_t)(gi / STAGES - 1) & 1);
          if (lane == 0 && q == 0) sts128(s.hdr0 + 16 * slot, make_int4(it.expert, it.slot0, it.rows, it.mtile));
          if (end) {
            if (lane == 0) mbar_arrive(s.full0 + 8 * slot);
            break;
          }
          if (lane == 0) mbar_expect_tx(s.full0 + 8 * slot, kW + rows_box * 128);
          __syncwarp();
          const uint32_t sb = s.ring + (uint32_t)slot * kStage;
          // Bank order 2: one 9216-byte copy; 3: two TMA boxes of 4 pair records.
          if (a.so == 2) {
            if (lane == 0)
              bulk_g2s(sb + kAct, a.w + ((pair >> 3) * KG + q) * (size_t)kW, kW, s.full0 + 8 * slot);
          } else if (a.so == 3) {
            if (lane == 0) {
              const int g = (int)((pair >> 2) * (KG / 2) + (q >> 1));
              tma_4d(sb + kAct, &wmap, 0, q & 1, 0, g, s.full0 + 8 * slot);
              tma_4d(sb + kAct + 4 * kPairBytes, &wmap, 0, q & 1, 0, g + KG / 2, s.full0 + 8 * slot);
            }
          } else if (lane < 8) {
            const size_t run = a.so ? ((pair >> 2) * (KG / 2) + (q >> 1)) * 8 + (pair & 3) * 2 + (q & 1)
                                    : pair * KG + q;
            bulk_g2s(sb + kAct + lane * kPairBytes, a.w + run * kPairBytes, kPairBytes, s.full0 + 8 * slot);
          }
          if (lane == 8) tma_2d(sb, map, q * 64, it.slot0, s.full0 + 8 * slot);
        }
        if (end) break;
      }
      if constexpr (TW) asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int wg = warp >> 2, wi = warp & 3;
  int gi = 0;
#pragma unroll 1
  for (;;) {
    const int slot = gi % STAGES;
    mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STAGES) & 1);
    const uint4 h = lds128(s.hdr0 + 16 * slot);
    const Item it{(int)h.x, (int)h.y, (int)h.z, (int)h.w};
    if (it.expert < 0) break;
    if constexpr (W96) {
      if (it.rows <= 64)
        run_item<IS_K1, 64, false, OP>(a, it, s, gi, wg, wi, lane);
      else if (it.rows <= 96)
        run_item<IS_K1, 96, false, OP>(a, it, s, gi, wg, wi, lane);
      else
        run_item<IS_K1, 128, IS_K1, OP>(a, it, s, gi, wg, wi, lane);
    } else if (it.rows <= 32)
      run_item<IS_K1, 32, false, OP>(a, it, s, gi, wg, wi, lane);
    else if (it.rows <= 64)
      run_item<IS_K1, 64, false, OP>(a, it, s, gi, wg, wi, lane);
    else
      run_item<IS_K1, 128, IS_K1, OP>(a, it, s, gi, wg, wi, lane);
  }
}

// The main kernel. Every CTA first lets its programmatic dependent (mlight2) launch, to take the SMs this grid leaves.
template <bool IS_K1, bool W96 = false>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel_pdl(const Args a, const __grid_constant__ CUtensorMap x128,
                                                             const __grid_constant__ CUtensorMap x64,
                                                             const __grid_constant__ CUtensorMap x32,
                                                             const __grid_constant__ CUtensorMap wmap) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  moe_gemm_body<IS_K1, W96>(a, x128, x64, x32, wmap);
}

// K2's middle kernel in the wide chain: the W96 paths with OP stores, waiting for the chain's head (TW).
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel_tw_op(const Args a, const __grid_constant__ CUtensorMap x128,
                                                               const __grid_constant__ CUtensorMap x64,
                                                               const __grid_constant__ CUtensorMap x32,
                                                               const __grid_constant__ CUtensorMap wmap) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  moe_gemm_body<false, true, true, true>(a, x128, x64, x32, wmap);
}

// mlight2's arguments: Args plus done, its finished CTAs.
struct LArgs {
  const Item* items;
  const int* n_items;
  int* claim;
  int* done;
  const uint8_t* w;
  const float* gs;
  const __nv_bfloat16* nw;
  __nv_bfloat16* out;
  const int* out_rows;
  uint32_t k16;
  int so;
};

// mlight2: the light tiles (an expert's last token tile of <= 32 rows) on mma.sync m16n8k16, as the main kernel's
// programmatic dependent; its last CTA waits for that kernel, so the stream's next kernel sees both.
__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
constexpr int kMLightSTG = 6;  // stages of 2 k-groups: 2 x (a 32-row token box + 8 pairs)
constexpr int kM2Red = 8 * 32 * 32 * 4;
constexpr int kM2Ep = 32 * (256 + 16);
template <int STG> struct M2Cfg {
  static constexpr int kSlot = 2 * (32 * 128 + kW);
  static constexpr int kSmem = 1024 + 1024 + STG * kSlot + kM2Red;
  static_assert(STG >= 2 && STG <= 16 && kSmem <= 232448, "mlight2 smem");
};

// One light item on one consumer warp, its rows in NB 8-row blocks (one decode a k16 step for all blocks).
template <bool IS_K1, int NB, int STG>
__device__ __forceinline__ void mlight2_item(const LArgs& a, const Item& it, const Smem& s, int& gi, int warp,
                                             int lane) {
  using C = M2Cfg<STG>;
  float accA[NB][4], accB[NB][4];
#pragma unroll
  for (int tb = 0; tb < NB; ++tb)
#pragma unroll
    for (int i = 0; i < 4; ++i) accA[tb][i] = accB[tb][i] = 0.f;
  const int g = lane >> 2, c = lane & 3, pr = warp & 7, kk = warp >> 3;
  const uint32_t k16 = a.k16;

  const uint32_t wo = 2 * 32 * 128 + (uint32_t)(a.so == 3 ? (pr >> 2) * kW + ((pr & 3) * 2 + kk) * kPairBytes
                                                          : kk * kW + pr * kPairBytes);
  const uint32_t xo = (uint32_t)kk * (32 * 128) + (uint32_t)(lane & 7) * 128;

#pragma unroll 1
  for (int q = 0; q < KG / 2; ++q, ++gi) {
    const int slot = gi % STG;
    if (q > 0) mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STG) & 1);
    const uint32_t sb = s.ring + (uint32_t)slot * C::kSlot;
    const uint32_t pw = sb + wo;
    const uint4 cw0 = lds128(pw + lane * 16), cw1 = lds128(pw + kTileBytes + lane * 16);
    const uint2 sw0 = lds64(pw + 512 + g * 8), sw1 = lds64(pw + kTileBytes + 512 + g * 8);
#pragma unroll
    for (int t2 = 0; t2 < 4; t2 += 2) {
      const uint32_t ch = (uint32_t)(((2 * t2 + (lane >> 3)) ^ (lane & 7)) << 4);
      uint32_t bx[NB][4];
#pragma unroll
      for (int tb = 0; tb < NB; ++tb) ldsm_x4(bx[tb], sb + xo + (uint32_t)tb * 8 * 128 + ch);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t4 = t2 + h;
        uint32_t a0[4], a1[4];
        dequant_tile(t4 == 0 ? cw0.x : t4 == 1 ? cw0.y : t4 == 2 ? cw0.z : cw0.w, scale_rows(sw0, t4, k16), a0);
        dequant_tile(t4 == 0 ? cw1.x : t4 == 1 ? cw1.y : t4 == 2 ? cw1.z : cw1.w, scale_rows(sw1, t4, k16), a1);
#pragma unroll
        for (int tb = 0; tb < NB; ++tb) {
          mma_16816(accA[tb], a0, bx[tb][2 * h], bx[tb][2 * h + 1]);
          mma_16816(accB[tb], a1, bx[tb][2 * h], bx[tb][2 * h + 1]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(s.empty0 + 8 * slot);
  }
  if constexpr (IS_K1) {
    const uint32_t rv = s.stg + (uint32_t)(pr * 4096 + lane * 16), st = s.stg + kM2Red;
    const auto i4 = [](const float* f) {
      return make_int4(__float_as_int(f[0]), __float_as_int(f[1]), __float_as_int(f[2]), __float_as_int(f[3]));
    };
    if (kk == 1) {
#pragma unroll
      for (int tb = 0; tb < NB; ++tb) {
        sts128(rv + tb * 1024, i4(accA[tb]));
        sts128(rv + tb * 1024 + 512, i4(accB[tb]));
      }
    }
    bar_sync(1, 512);
    if (kk == 1) return;
    const float sc = a.gs[it.expert] * 128.f;
#pragma unroll
    for (int tb = 0; tb < NB; ++tb) {
      const uint4 u = lds128(rv + tb * 1024), v = lds128(rv + tb * 1024 + 512);
      float r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        r[i] = fast_silu((accA[tb][i] + __uint_as_float((&u.x)[i])) * sc) *
               ((accB[tb][i] + __uint_as_float((&v.x)[i])) * sc);
      stsm_x2_trans(st + (uint32_t)((8 * tb + (lane & 7)) * 272 + (lane & 8) * 2 + pr * 32), pack_bf16(r[0], r[1]),
                    pack_bf16(r[2], r[3]));
    }
    bar_sync(2, 256);
    for (int i = warp * 32 + lane; i < 128 * NB; i += 256)
      if (i >> 4 < it.rows)
        *reinterpret_cast<uint4*>(a.out + (size_t)(it.slot0 + (i >> 4)) * 4096 + it.mtile * 128 + (i & 15) * 8) =
            lds128(st + (uint32_t)((i >> 4) * 272 + (i & 15) * 16));
    return;
  }

  const uint32_t red = s.stg + (uint32_t)pr * (32 * 32 * 4) + (uint32_t)lane * 4;
  if (kk == 1) {
#pragma unroll
    for (int tb = 0; tb < NB; ++tb)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sts32f(red + (uint32_t)((8 * tb + i) * 128), accA[tb][i]);
        sts32f(red + (uint32_t)((8 * tb + 4 + i) * 128), accB[tb][i]);
      }
  }
  bar_sync(1, 512);
  if (kk == 1) return;
#pragma unroll
  for (int tb = 0; tb < NB; ++tb)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      accA[tb][i] += lds32f(red + (uint32_t)((8 * tb + i) * 128));
      accB[tb][i] += lds32f(red + (uint32_t)((8 * tb + 4 + i) * 128));
    }
  const float sc = a.gs[it.expert] * 128.f;
  const int col = 32 * (it.mtile * 8 + pr) + g;
  const bool has_nw = a.nw != nullptr;
  const float n00 = has_nw ? __bfloat162float(a.nw[col]) : 1.f;
  const float n01 = has_nw ? __bfloat162float(a.nw[col + 8]) : 1.f;
  const float n10 = has_nw ? __bfloat162float(a.nw[col + 16]) : 1.f;
  const float n11 = has_nw ? __bfloat162float(a.nw[col + 24]) : 1.f;
#pragma unroll
  for (int tb = 0; tb < NB; ++tb)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = 8 * tb + 2 * c + (i & 1);
      if (t < it.rows) {
        const size_t orow = a.out_rows ? (size_t)a.out_rows[it.slot0 + t] : (size_t)(it.slot0 + t);
        __nv_bfloat16* o = a.out + orow * 4096 + col + 8 * (i >> 1);
        o[0] = __float2bfloat16_rn(accA[tb][i] * sc * ((i >> 1) ? n01 : n00));
        o[16] = __float2bfloat16_rn(accB[tb][i] * sc * ((i >> 1) ? n11 : n10));
      }
    }
}

template <bool IS_K1, int STG>
__global__ void __launch_bounds__(544, 1)
    mlight2_kernel(const LArgs a, const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap) {
  using C = M2Cfg<STG>;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ unsigned char smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  Smem s;
  s.full0 = base;
  s.empty0 = base + 8 * 16;
  s.hdr0 = base + 256;
  s.ring = base + 1024;
  s.stg = s.ring + STG * C::kSlot;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < STG) {
    mbar_init(s.full0 + 8 * threadIdx.x, 1);
    mbar_init(s.empty0 + 8 * threadIdx.x, 16);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  constexpr int kPairsE = IS_K1 ? 256 : 128;
  if (warp == 16) {
    const int n_items = *reinterpret_cast<const volatile int*>(a.n_items);
    int gi = 0;
    for (;;) {
      int ii = 0;
      if (lane == 0) ii = atomicAdd(a.claim, 1);
      ii = __shfl_sync(0xffffffffu, ii, 0);
      const bool end = ii >= n_items;
      Item it{-1, 0, 0, 0};
      if (!end) it = a.items[ii];
      const size_t pb = (size_t)it.expert * kPairsE + (size_t)it.mtile * 8;
      for (int q = 0; q < (end ? 1 : KG / 2); ++q, ++gi) {
        const int slot = gi % STG;
        if (gi >= STG) mbar_wait(s.empty0 + 8 * slot, (uint32_t)(gi / STG - 1) & 1);
        if (lane == 0 && q == 0) sts128(s.hdr0 + 16 * slot, make_int4(it.expert, it.slot0, it.rows, it.mtile));
        if (end) {
          if (lane == 0) mbar_arrive(s.full0 + 8 * slot);
          break;
        }
        if (lane == 0) mbar_expect_tx(s.full0 + 8 * slot, C::kSlot);
        __syncwarp();
        const uint32_t sb = s.ring + (uint32_t)slot * C::kSlot;
        const uint32_t sw = sb + 2 * 32 * 128;
        if (a.so == 2) {
          if (lane == 0) bulk_g2s(sw, a.w + ((pb >> 3) * KG + (size_t)q * 2) * (size_t)kW, 2 * kW, s.full0 + 8 * slot);
        } else if (lane < 2) {
          bulk_g2s(sw + lane * kW, a.w + (((pb >> 2) + lane) * (KG / 2) + q) * (size_t)kW, kW, s.full0 + 8 * slot);
        }
        if (lane == 16 || lane == 17)
          tma_2d(sb + (lane - 16) * (32 * 128), &xmap, (2 * q + lane - 16) * 64, it.slot0, s.full0 + 8 * slot);
      }
      if (end) break;
    }
  } else {
    int gi = 0;
#pragma unroll 1
    for (;;) {
      const int slot = gi % STG;
      mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STG) & 1);
      const uint4 h = lds128(s.hdr0 + 16 * slot);
      const Item it{(int)h.x, (int)h.y, (int)h.z, (int)h.w};
      if (it.expert < 0) break;
      const int nb = (it.rows + 7) >> 3;
      if (nb >= 4)
        mlight2_item<IS_K1, 4, STG>(a, it, s, gi, warp, lane);
      else if (nb == 3)
        mlight2_item<IS_K1, 3, STG>(a, it, s, gi, warp, lane);
      else if (nb == 2)
        mlight2_item<IS_K1, 2, STG>(a, it, s, gi, warp, lane);
      else
        mlight2_item<IS_K1, 1, STG>(a, it, s, gi, warp, lane);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(a.done, 1) == (int)gridDim.x - 1)
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

// The wide K2 kernel, the head of K2's chain (r3_gemm_w2), on an expert's whole 256-row token tiles: each output's k16
// steps run in the main kernel's order, so the sums are the same bit for bit.
constexpr int kActW = 256 * 128, kWW = 4 * kPairBytes;
constexpr int kSlotW = (kActW + kWW + 1023) / 1024 * 1024;
constexpr int STG_W = 5;
constexpr int kSmemW = 1024 + 1024 + STG_W * kSlotW + 128 * kPitch;
static_assert(kSmemW <= 232448, "wide kernel smem");

__device__ __forceinline__ void wide_item_k2(const Args& a, const Item& it, const Smem& s, int& gi, int wg, int wi,
                                             int lane) {
  float d[128];
#pragma unroll
  for (int i = 0; i < 128; ++i) d[i] = 0.f;
  fence_acc(d);
  constexpr int RING = 4;
  uint32_t A[RING][4];
  uint64_t sd[RING];
  const int g = lane >> 2, t = wg * 4 + wi;
  const uint32_t k16 = a.k16;
  const uint32_t woff = kActW + (uint32_t)(t >> 1) * kPairBytes + (uint32_t)(t & 1) * kTileBytes;
  const int rel = (wi == 0 && lane == 0);
  int prev = -1;
  const int ctid0 = wg * 128 + wi * 32 + lane;  // (its output row, parked in its staging row for the stores)
  const int my_orow = ctid0 < it.rows ? (a.out_rows ? a.out_rows[it.slot0 + ctid0] : it.slot0 + ctid0) : 0;
#pragma unroll 1
  for (int q = 0; q < KG; ++q, ++gi) {
    const int slot = gi % STG_W;
    const uint32_t sb = s.ring + (uint32_t)slot * kSlotW;
    mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STG_W) & 1);
    const uint4 cw = lds128(sb + woff + lane * 16);
    const uint2 sw = lds64(sb + woff + 512 + g * 8);
    const uint64_t d_stage = smem_desc(sb);
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
      wgmma_wait<RING - 1>();
      fence_a(A[t4]);
      fence_desc(sd[t4]);
      if (t4 == RING - 1) mbar_arrive_if(s.empty0 + 8 * (prev < 0 ? 0 : prev), rel && prev >= 0);
      const uint32_t qv = t4 == 0 ? cw.x : t4 == 1 ? cw.y : t4 == 2 ? cw.z : cw.w;
      dequant_tile(qv, scale_rows(sw, t4, k16), A[t4]);
      sd[t4] = d_stage + (uint64_t)(t4 * 2);
      fence_a(A[t4]);
      fence_desc(sd[t4]);
      wgmma_fence();
      WgRS<256>::run(d, A[t4], sd[t4]);
      wgmma_commit();
    }
    prev = slot;
  }
  wgmma_wait<0>();
  fence_acc(d);
#pragma unroll
  for (int b = 0; b < RING; ++b) {
    fence_a(A[b]);
    fence_desc(sd[b]);
  }
  mbar_arrive_if(s.empty0 + 8 * prev, rel);

  const int ctid = ctid0;
  const float sc = a.gs[it.expert] * 128.f;
  const int row0 = 128 * it.mtile + 16 * t;
  const bool has_nw = a.nw != nullptr;
  const float n0 = has_nw ? __bfloat162float(a.nw[row0 + g]) : 1.f;
  const float n1 = has_nw ? __bfloat162float(a.nw[row0 + g + 8]) : 1.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) d[4 * j + i] = d[4 * j + i] * sc * ((i >> 1) ? n1 : n0);
  }
  if (ctid < it.rows) sts32i(s.stg + (uint32_t)((ctid & 127) * kPitch + 256 + 4 * (ctid >> 7)), my_orow);
  const uint32_t lane_off = (uint32_t)((lane & 7) * kPitch + ((lane >> 3) & 1) * 16);

#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      const int j = 16 * r + jj;
      stsm_x2_trans(s.stg + (uint32_t)(8 * jj * kPitch) + lane_off + (uint32_t)t * 32, pack_bf16(d[4 * j], d[4 * j + 1]),
                    pack_bf16(d[4 * j + 2], d[4 * j + 3]));
    }
    bar_sync(1, 256);
    for (int idx = ctid; idx < 128 * 16; idx += 256) {
      const int tk = idx >> 4, ch = idx & 15;
      if (128 * r + tk < it.rows) {
        const uint4 v = lds128(s.stg + (uint32_t)(tk * kPitch + ch * 16));
        const size_t orow = (size_t)lds32i(s.stg + (uint32_t)(tk * kPitch + 256 + 4 * r));
        *reinterpret_cast<uint4*>(a.out + orow * 4096 + 128 * it.mtile + ch * 8) = v;
      }
    }
    bar_sync(1, 256);
  }
}

// launch_dependents first, so the chain's middle kernel takes the SMs this grid leaves.
__device__ __forceinline__ void wide_head_body(const Args& a, const CUtensorMap& x256, const CUtensorMap& wmap) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ unsigned char smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  Smem s;
  s.full0 = base;
  s.empty0 = base + 8 * 16;
  s.hdr0 = base + 256;
  s.ring = base + 1024;
  s.stg = s.ring + STG_W * kSlotW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < STG_W) {
    mbar_init(s.full0 + 8 * threadIdx.x, 1);
    mbar_init(s.empty0 + 8 * threadIdx.x, 2);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (warp == 8) {
      const int n_items = *reinterpret_cast<const volatile int*>(a.n_items);
      int gi = 0;
      for (;;) {
        int ii = 0;
        if (lane == 0) ii = atomicAdd(a.claim, 1);
        ii = __shfl_sync(0xffffffffu, ii, 0);
        const bool end = ii >= n_items;
        Item it{-1, 0, 0, 0};
        if (!end) it = a.items[ii];
        const size_t pair4 = (size_t)it.expert * 128 + (size_t)it.mtile * 4;
        for (int q = 0; q < (end ? 1 : KG); ++q, ++gi) {
          const int slot = gi % STG_W;
          if (gi >= STG_W) mbar_wait(s.empty0 + 8 * slot, (uint32_t)(gi / STG_W - 1) & 1);
          if (lane == 0 && q == 0) sts128(s.hdr0 + 16 * slot, make_int4(it.expert, it.slot0, it.rows, it.mtile));
          if (end) {
            if (lane == 0) mbar_arrive(s.full0 + 8 * slot);
            break;
          }
          if (lane == 0) mbar_expect_tx(s.full0 + 8 * slot, kWW + kActW);
          __syncwarp();
          const uint32_t sb = s.ring + (uint32_t)slot * kSlotW;
          if (lane == 0) {
            if (a.so == 2)
              bulk_g2s(sb + kActW, a.w + (((pair4 >> 3) * KG + q) * 8 + (pair4 & 7)) * (size_t)kPairBytes, kWW,
                       s.full0 + 8 * slot);
            else
              tma_4d(sb + kActW, &wmap, 0, q & 1, 0, (int)((pair4 >> 2) * (KG / 2) + (q >> 1)), s.full0 + 8 * slot);
          }
          if (lane == 8) tma_2d(sb, &x256, q * 64, it.slot0, s.full0 + 8 * slot);
        }
        if (end) break;
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int wg = warp >> 2, wi = warp & 3;
    int gi = 0;
#pragma unroll 1
    for (;;) {
      const int slot = gi % STG_W;
      mbar_wait(s.full0 + 8 * slot, (uint32_t)(gi / STG_W) & 1);
      const uint4 h = lds128(s.hdr0 + 16 * slot);
      const Item it{(int)h.x, (int)h.y, (int)h.z, (int)h.w};
      if (it.expert < 0) break;
      wide_item_k2(a, it, s, gi, wg, wi, lane);
    }
  }
}

__global__ void __launch_bounds__(384, 1) wide_head_k2_op(const Args a, const __grid_constant__ CUtensorMap x256,
                                                         const __grid_constant__ CUtensorMap wmap) {
  wide_head_body(a, x256, wmap);
}

// Routing (r3_route): route_count_kernel counts each CTA's routes per local expert; the last CTA done (g_rdone, which
// it resets) turns the counts into offs, meta, g_rtab and each CTA's first rows. route_place_kernel, its programmatic
// dependent, places the routes (order: row -> route, inv: route -> row) and writes the item lists. meta: [0..4] the
// list sizes, [8..12] their claim counters, [14, 15] mlight2's done counters; globals: one routing at a time a GPU.
constexpr int kRouteThreads = 512, kRouteRB = 4, kRouteSlice = kRouteThreads * kRouteRB;
constexpr int kRouteMaxCtas = 1024;
struct RouteTab {
  int n1, n2, nl1, nl2, nw2;
  int start[65], rank[64], cnt[64], base2[64], first1[65], first2[65], fl1[65], fl2[65], fw2[65];
};
__device__ int g_rpart[kRouteMaxCtas * 64];
__device__ unsigned g_rdone;
__device__ RouteTab g_rtab;

__device__ __forceinline__ int warp_incl_scan(int v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += u;
  }
  return v;
}

__global__ void __launch_bounds__(kRouteThreads) route_count_kernel(const int* __restrict__ ids, int routes, int n_exp,
                                                                    int* __restrict__ offs, int* __restrict__ meta,
                                                                    int lpt, int lw1, int lw2, int wide2) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ int cnt[64], tot[64], start[65], rank[64], base2[64], first1[65], first2[65], fl1[65], fl2[65], fw2[65];
  __shared__ int last;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t < 64) cnt[t] = 0;
  __syncthreads();
  const int r_lo = (int)blockIdx.x * kRouteSlice, r_hi = min(routes, r_lo + kRouteSlice);
  int e[kRouteRB];
#pragma unroll
  for (int k = 0; k < kRouteRB; ++k) {
    const int r = r_lo + t + k * kRouteThreads;
    e[k] = r < r_hi ? __ldg(ids + r) : -1;
  }
#pragma unroll
  for (int k = 0; k < kRouteRB; ++k)
    if ((unsigned)e[k] < (unsigned)n_exp) atomicAdd(&cnt[e[k]], 1);
  __syncthreads();
  if (t < 64) g_rpart[blockIdx.x * 64 + t] = cnt[t];
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(&g_rdone, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int G = (int)gridDim.x;
  for (int ex = warp; ex < n_exp; ex += kRouteThreads / 32) {
    int s = 0;
    for (int b = lane; b < G; b += 32) s += __ldcg(g_rpart + b * 64 + ex);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) tot[ex] = s;
  }
  __syncthreads();
  if (warp == 0) {
    const int ea = 2 * lane, eb = 2 * lane + 1;
    const int ca = ea < n_exp ? tot[ea] : 0, cb = eb < n_exp ? tot[eb] : 0;
    const int incl = warp_incl_scan(ca + cb, lane);
    if (ea < n_exp) {
      start[ea] = incl - ca - cb;
      offs[ea] = incl - cb;
    }
    if (eb < n_exp) {
      start[eb] = incl - cb;
      offs[eb] = incl;
    }
    if (lane == 31) start[n_exp] = incl;

    for (int i = lane; i < 64; i += 32) {
      if (i < n_exp) {
        int pos = i;
        if (lpt) {
          const int ci = tot[i];
          pos = 0;
          for (int j = 0; j < n_exp; ++j) pos += tot[j] > ci || (tot[j] == ci && j < i);
        }
        rank[pos] = i;
      }
    }
    __syncwarp();
    int a1[2], a2[2], l1[2], l2[2], w2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = 2 * lane + h;
      a1[h] = a2[h] = l1[h] = l2[h] = w2[h] = 0;
      if (i < n_exp) {
        const int ex = rank[i], c = tot[ex];
        const int nw = wide2 ? c / 256 : 0, c2 = c - 256 * nw;
        const int rem1 = c % 128, rem2 = c2 % 128;
        const bool lt1 = lw1 && rem1 != 0 && rem1 <= 32, lt2 = lw2 && rem2 != 0 && rem2 <= 32;
        base2[ex] = 256 * nw;
        a1[h] = c / 128 + (rem1 != 0 && !lt1);
        a2[h] = c2 / 128 + (rem2 != 0 && !lt2);
        l1[h] = lt1;
        l2[h] = lt2;
        w2[h] = nw;
      }
    }
    const int s_a1 = warp_incl_scan(a1[0] + a1[1], lane), s_a2 = warp_incl_scan(a2[0] + a2[1], lane);
    const int s_l1 = warp_incl_scan(l1[0] + l1[1], lane), s_l2 = warp_incl_scan(l2[0] + l2[1], lane);
    const int s_w2 = warp_incl_scan(w2[0] + w2[1], lane);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = 2 * lane + h;
      if (i <= n_exp) {
        const int b1 = h ? a1[1] : a1[0] + a1[1], b2 = h ? a2[1] : a2[0] + a2[1], bl1 = h ? l1[1] : l1[0] + l1[1],
                  bl2 = h ? l2[1] : l2[0] + l2[1], bw2 = h ? w2[1] : w2[0] + w2[1];
        first1[i] = s_a1 - b1;
        first2[i] = s_a2 - b2;
        fl1[i] = s_l1 - bl1;
        fl2[i] = s_l2 - bl2;
        fw2[i] = s_w2 - bw2;
      }
    }
    if (n_exp == 64 && lane == 31) {
      first1[64] = s_a1;
      first2[64] = s_a2;
      fl1[64] = s_l1;
      fl2[64] = s_l2;
      fw2[64] = s_w2;
    }
  }
  __syncthreads();
  if (t == 0) {
    const int nl1 = lw1 ? fl1[n_exp] * (32 / lw1) : 0, nl2 = lw2 ? fl2[n_exp] * (16 / lw2) : 0;
    meta[0] = g_rtab.n1 = first1[n_exp] * 32;
    meta[1] = g_rtab.n2 = first2[n_exp] * 16;
    meta[2] = g_rtab.nl1 = nl1;
    meta[3] = g_rtab.nl2 = nl2;
    meta[4] = g_rtab.nw2 = fw2[n_exp] * 32;
    for (int i = 8; i < 18; ++i) meta[i] = 0;
  }
  for (int i = t; i < 65; i += kRouteThreads) {
    g_rtab.start[i] = start[i];
    g_rtab.first1[i] = first1[i];
    g_rtab.first2[i] = first2[i];
    g_rtab.fl1[i] = fl1[i];
    g_rtab.fl2[i] = fl2[i];
    g_rtab.fw2[i] = fw2[i];
    if (i < 64) {
      g_rtab.rank[i] = rank[i];
      g_rtab.cnt[i] = tot[i];
      g_rtab.base2[i] = base2[i];
    }
  }
  for (int ex = warp; ex < n_exp; ex += kRouteThreads / 32) {
    int carry = start[ex];
    for (int b0 = 0; b0 < G; b0 += 32) {
      const int b = b0 + lane, v = b < G ? __ldcg(g_rpart + b * 64 + ex) : 0;
      const int incl = warp_incl_scan(v, lane);
      if (b < G) g_rpart[b * 64 + ex] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  if (t == 0) g_rdone = 0u;
}

__global__ void __launch_bounds__(kRouteThreads) route_place_kernel(const int* __restrict__ ids, int routes, int n_exp,
                                                                    int* __restrict__ order, int* __restrict__ inv,
                                                                    Item* __restrict__ items1, Item* __restrict__ items2,
                                                                    Item* __restrict__ la1, Item* __restrict__ la2,
                                                                    Item* __restrict__ wl2, int lw1, int lw2) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ int base[64], fill[64];
  __shared__ RouteTab tab;
  const int t = threadIdx.x;
  const int r_lo = (int)blockIdx.x * kRouteSlice, r_hi = min(routes, r_lo + kRouteSlice);
  int e[kRouteRB];
#pragma unroll
  for (int k = 0; k < kRouteRB; ++k) {
    const int r = r_lo + t + k * kRouteThreads;
    e[k] = r < r_hi ? __ldg(ids + r) : -1;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    const int* src = reinterpret_cast<const int*>(&g_rtab);
    int* dst = reinterpret_cast<int*>(&tab);
    for (int i = t; i < (int)(sizeof(RouteTab) / 4); i += kRouteThreads) dst[i] = __ldcg(src + i);
  }
  if (t < 64) {
    base[t] = __ldcg(g_rpart + blockIdx.x * 64 + t);
    fill[t] = 0;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kRouteRB; ++k)
    if ((unsigned)e[k] < (unsigned)n_exp) {
      const int r = r_lo + t + k * kRouteThreads, row = base[e[k]] + atomicAdd(&fill[e[k]], 1);
      order[row] = r;
      inv[r] = row;
    }

  const int gt = (int)(blockIdx.x * blockDim.x) + t, gs = (int)(gridDim.x * blockDim.x);
  const int n1 = tab.n1, n2 = tab.n2;
  for (int i = gt; i < n1 + n2; i += gs) {
    const bool k1 = i < n1;
    const int j = k1 ? i : i - n1, m = k1 ? 32 : 16;
    const int tile = j / m, mtile = j - tile * m;
    const int* f = k1 ? tab.first1 : tab.first2;
    int i_e = 0;
    while (f[i_e + 1] <= tile) ++i_e;
    const int ex = tab.rank[i_e];
    const int slot0 = tab.start[ex] + (k1 ? 0 : tab.base2[ex]) + 128 * (tile - f[i_e]);
    (k1 ? items1 : items2)[j] = Item{ex, slot0, min(128, tab.start[ex + 1] - slot0), mtile};
  }
  const int m1 = lw1 ? 32 / lw1 : 0, m2 = lw2 ? 16 / lw2 : 0, nl1 = tab.nl1, nl2 = tab.nl2;
  for (int i = gt; i < nl1 + nl2; i += gs) {
    const bool k1 = i < nl1;
    const int j = k1 ? i : i - nl1, m = k1 ? m1 : m2;
    const int tile = j / m, mtile = j - tile * m;
    const int* f = k1 ? tab.fl1 : tab.fl2;
    int i_e = 0;
    while (f[i_e + 1] <= tile) ++i_e;
    const int ex = tab.rank[i_e];
    const int slot0 = tab.start[ex + 1] - (k1 ? tab.cnt[ex] : tab.cnt[ex] - tab.base2[ex]) % 128;
    (k1 ? la1 : la2)[j] = Item{ex, slot0, tab.start[ex + 1] - slot0, mtile};
  }
  for (int i = gt; i < tab.nw2; i += gs) {
    const int tile = i / 32, mtile = i - tile * 32;
    int i_e = 0;
    while (tab.fw2[i_e + 1] <= tile) ++i_e;
    const int ex = tab.rank[i_e];
    wl2[i] = Item{ex, tab.start[ex] + 256 * (tile - tab.fw2[i_e]), 256, mtile};
  }
}

// x[row] = h[order[row] / top_k] for the local rows, as route_place_kernel's programmatic dependent.
__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ h, const int* __restrict__ order,
                                                     const int* __restrict__ nloc, int top_k,
                                                     __nv_bfloat16* __restrict__ x) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane = threadIdx.x & 31, n = __ldcg(nloc);
  const int nwarps = (int)(gridDim.x * blockDim.x) >> 5;
  for (int row = (int)(blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < n; row += nwarps) {
    const int tok = __ldcg(order + row) / top_k;
    const uint4* src = reinterpret_cast<const uint4*>(h + (size_t)tok * 4096) + lane;
    uint4* dst = reinterpret_cast<uint4*>(x + (size_t)row * 4096) + lane;
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __ldg(src + 32 * i);
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[32 * i] = v[i];
  }
}

// As gather_kernel, RMS-normalizing the row (bf16(h rsqrt(mean(h^2) + eps) w), FP32 math); w is read before the wait.
__global__ void __launch_bounds__(256) gather_norm_kernel(const __nv_bfloat16* __restrict__ h,
                                                          const int* __restrict__ order, const int* __restrict__ nloc,
                                                          int top_k, const __nv_bfloat16* __restrict__ w, float eps,
                                                          __nv_bfloat16* __restrict__ x) {
  __shared__ float red[2][8];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w) + t), w1 = __ldg(reinterpret_cast<const uint4*>(w) + t + 256);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int n = __ldcg(nloc);
  auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
  auto hi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
  int par = 0;
  for (int row = (int)blockIdx.x; row < n; row += (int)gridDim.x, par ^= 1) {
    const int tok = __ldcg(order + row) / top_k;
    const uint4* src = reinterpret_cast<const uint4*>(h + (size_t)tok * 4096);
    uint4* dst = reinterpret_cast<uint4*>(x + (size_t)row * 4096);
    const uint4 a = __ldg(src + t), b = __ldg(src + t + 256);
    const uint32_t q[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += lo(q[j]) * lo(q[j]) + hi(q[j]) * hi(q[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[par][warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[par][i];
    const float rs = rsqrtf(tot / 4096.f + eps);
    const uint32_t c[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat162 r = __floats2bfloat162_rn(lo(q[j]) * rs * lo(c[j]), hi(q[j]) * rs * hi(c[j]));
      o[j] = *reinterpret_cast<const uint32_t*>(&r);
    }
    dst[t] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[t + 256] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

}  // namespace pf

// The host functions set each kernel's attributes once a process: an SGLang worker drives one GPU.

static PFN_cuTensorMapEncodeTiled_v12000 r3_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult status;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000,
                                                    cudaEnableDefault, &status));
    TORCH_CHECK(status == cudaDriverEntryPointSuccess && encode, "r3: cuTensorMapEncodeTiled unavailable");
  }
  return encode;
}

// Bank order 3 as 1152-byte records (144 x u64) [stage][4 pairs][2 k-groups]; a box is one k-group's 4 records.
static CUtensorMap r3_wmap(const void* base, int64_t stages) {
  CUtensorMap map;
  cuuint64_t dims[4] = {144, 2, 4, (cuuint64_t)stages};
  cuuint64_t strides[3] = {1152, 2304, 9216};
  cuuint32_t boxd[4] = {144, 1, 4, 1};
  cuuint32_t estrides[4] = {1, 1, 1, 1};
  const CUresult res = r3_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_UINT64, 4, const_cast<void*>(base), dims, strides,
                                   boxd, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "r3: bank tensor map");
  return map;
}

// A 2-D BF16 [rows][4096] tensor map: boxes of `box` rows x 64 columns, 128-byte swizzle.
static CUtensorMap r3_map(const void* base, int64_t rows, int box) {
  const auto encode = r3_encode();
  CUtensorMap map;
  cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
  cuuint64_t strides[1] = {4096 * 2};
  cuuint32_t boxd[2] = {64, (cuuint32_t)box};
  cuuint32_t estrides[2] = {1, 1};
  const CUresult res = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, boxd,
                              estrides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "r3: tensor map");
  return map;
}

static void r3_check_aligned(const torch::Tensor& t, const char* what) {
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0, "r3: ", what, " must be 16-byte aligned");
}

// r3_route's two kernels.
static void r3_route_launch(torch::Tensor& ids, torch::Tensor& offs, torch::Tensor& order, torch::Tensor& inv,
                            torch::Tensor& items1, torch::Tensor& items2, torch::Tensor& la1, torch::Tensor& la2,
                            torch::Tensor* wl2, torch::Tensor& meta, bool lpt) {
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous(), "r3: ids");
  TORCH_CHECK(offs.scalar_type() == torch::kInt32 && offs.numel() <= 64, "r3: offs");
  TORCH_CHECK(order.scalar_type() == torch::kInt32 && inv.scalar_type() == torch::kInt32 &&
              order.numel() >= ids.numel() && inv.numel() >= ids.numel(), "r3: order / inv");
  TORCH_CHECK(items1.scalar_type() == torch::kInt32 && items2.scalar_type() == torch::kInt32 &&
              meta.scalar_type() == torch::kInt32 && meta.numel() >= 18, "r3: item buffers");
  const int64_t n_exp = offs.numel();
  TORCH_CHECK(la1.scalar_type() == torch::kInt32 && la2.scalar_type() == torch::kInt32 &&
              la1.numel() >= 4 * n_exp * 32 && la2.numel() >= 4 * n_exp * 16, "r3: light item buffers");
  TORCH_CHECK(!wl2 || (wl2->scalar_type() == torch::kInt32 && wl2->numel() >= items2.numel()), "r3: wide item buffer");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  auto item = [](torch::Tensor* t) { return t ? reinterpret_cast<pf::Item*>(t->data_ptr<int>()) : nullptr; };
  const int routes = (int)ids.numel();
  const int ctas = std::max(1, (routes + pf::kRouteSlice - 1) / pf::kRouteSlice);
  TORCH_CHECK(ctas <= pf::kRouteMaxCtas, "r3: too many routes");
  pf::route_count_kernel<<<ctas, pf::kRouteThreads, 0, stream>>>(ids.data_ptr<int>(), routes, (int)n_exp,
                                                                 offs.data_ptr<int>(), meta.data_ptr<int>(), (int)lpt,
                                                                 1, 1, wl2 ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)ctas);
  cfg.blockDim = dim3(pf::kRouteThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &at;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pf::route_place_kernel, (const int*)ids.data_ptr<int>(), routes, (int)n_exp,
                                    order.data_ptr<int>(), inv.data_ptr<int>(), item(&items1), item(&items2),
                                    item(&la1), item(&la2), item(wl2), 1, 1));
}

// The routes' counting sort and the item lists. ids: local expert ids (-1: another rank's); lpt: LPT order. Both
// GEMMs' light tiles (an expert's last <= 32 rows) go on mlight2's lists.
void r3_route(torch::Tensor ids, torch::Tensor offs, torch::Tensor order, torch::Tensor inv, torch::Tensor items1,
              torch::Tensor items2, torch::Tensor light1, torch::Tensor light2, torch::Tensor meta, bool lpt) {
  r3_route_launch(ids, offs, order, inv, items1, items2, light1, light2, nullptr, meta, lpt);
}

// x[row] = h[order[row] / top_k] for the local rows, RMS-normalized with w if given; r3_route's programmatic dependent:
// call it right after r3_route, on the same stream.
void r3_gather(torch::Tensor h, torch::Tensor order, torch::Tensor offs, torch::Tensor x, int64_t top_k, torch::Tensor w,
               double eps) {
  TORCH_CHECK(h.is_cuda() && h.scalar_type() == torch::kBFloat16 && h.is_contiguous() && h.dim() == 2 &&
              h.size(1) == 4096, "r3: h");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == 4096 &&
              x.size(0) >= h.size(0) * top_k, "r3: x");
  TORCH_CHECK(order.scalar_type() == torch::kInt32 && order.numel() >= h.size(0) * top_k &&
              offs.scalar_type() == torch::kInt32 && offs.numel() >= 1 && top_k >= 1, "r3: order / offs / top_k");
  TORCH_CHECK(w.numel() == 0 || (w.scalar_type() == torch::kBFloat16 && w.is_contiguous() && w.numel() == 4096),
              "r3: w");
  r3_check_aligned(h, "h");
  r3_check_aligned(x, "x");
  if (w.numel() != 0) r3_check_aligned(w, "w");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  static int grid = 0;
  if (grid == 0) {
    int dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    grid = 8 * sms;
  }
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = &at;
  cfg.numAttrs = 1;
  const auto* hp = (const __nv_bfloat16*)h.data_ptr();
  const int* op = order.data_ptr<int>();
  const int* np = offs.data_ptr<int>() + (offs.numel() - 1);
  auto* xp = (__nv_bfloat16*)x.data_ptr();
  if (w.numel() != 0)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pf::gather_norm_kernel, hp, op, np, (int)top_k,
                                      (const __nv_bfloat16*)w.data_ptr(), (float)eps, xp));
  else
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pf::gather_kernel, hp, op, np, (int)top_k, xp));
}

static void r3_check_gemm(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& nw,
                          const torch::Tensor& out, const torch::Tensor& out_rows, const torch::Tensor& items,
                          const torch::Tensor& meta, bool k1, int64_t so) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == 4096, "r3: x");

  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.size(1) == 4096 &&
              (out_rows.numel() ? !k1 && out_rows.scalar_type() == torch::kInt32 : out.size(0) == x.size(0)),
              "r3: out");
  TORCH_CHECK(nw.numel() == 0 || (nw.scalar_type() == torch::kBFloat16 && nw.numel() == 4096), "r3: nw");
  TORCH_CHECK(w.scalar_type() == torch::kUInt8 && w.is_contiguous() && (so == 2 || so == 3) && w.numel() % 9216 == 0,
              "r3: bank");
  TORCH_CHECK(items.scalar_type() == torch::kInt32 && meta.scalar_type() == torch::kInt32 && meta.numel() >= 18,
              "r3: items / meta");
  r3_check_aligned(x, "x");
  r3_check_aligned(w, "bank");
  r3_check_aligned(out, "out");
}

static cudaLaunchAttribute r3_pdl_attr() {
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  return at;
}

// The main kernel over items, the chain head (mlight2 follows as its programmatic dependent); w96: its W96 paths.
static void r3_main(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& gs, const torch::Tensor& nw,
                    const torch::Tensor& out, const torch::Tensor& out_rows, const torch::Tensor& items, int* meta,
                    bool k1, int64_t ctas, int64_t so, const CUtensorMap& wm, cudaStream_t stream, bool w96) {
  const int64_t rows = x.size(0);
  const CUtensorMap m128 = r3_map(x.data_ptr(), rows, 128), m64 = r3_map(x.data_ptr(), rows, 64),
                    m32 = r3_map(x.data_ptr(), rows, 32);
  pf::Args a;
  a.items = reinterpret_cast<const pf::Item*>(items.data_ptr<int>());
  a.n_items = meta + (k1 ? 0 : 1);
  a.claim = meta + (k1 ? 8 : 9);
  a.w = w.data_ptr<uint8_t>();
  a.gs = gs.data_ptr<float>();
  a.nw = nw.numel() ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : nullptr;
  a.out_rows = out_rows.numel() ? out_rows.data_ptr<int>() : nullptr;
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.k16 = 16;
  a.so = (int)so;
  auto kern = w96 ? (k1 ? pf::moe_gemm_kernel_pdl<true, true> : pf::moe_gemm_kernel_pdl<false, true>)
                  : (k1 ? pf::moe_gemm_kernel_pdl<true> : pf::moe_gemm_kernel_pdl<false>);
  static bool attr[4] = {false, false, false, false};
  const int ki = 2 * (w96 ? 1 : 0) + (k1 ? 1 : 0);
  if (!attr[ki]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::kSmem));
    attr[ki] = true;
  }
  kern<<<(unsigned)ctas, 384, pf::kSmem, stream>>>(a, m128, m64, m32, so == 3 ? wm : m128);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// mlight2's arguments over a GEMM's light list (its size, claim and done counters in meta).
static pf::LArgs r3_largs(const torch::Tensor& w, const torch::Tensor& gs, const torch::Tensor& nw,
                          const torch::Tensor& out, const torch::Tensor& out_rows, const torch::Tensor& list, int* meta,
                          bool k1, int64_t so) {
  pf::LArgs l;
  l.items = reinterpret_cast<const pf::Item*>(list.data_ptr<int>());
  l.n_items = meta + (k1 ? 2 : 3);
  l.claim = meta + (k1 ? 10 : 11);
  l.done = meta + (k1 ? 14 : 15);
  l.w = w.data_ptr<uint8_t>();
  l.gs = gs.data_ptr<float>();
  l.nw = nw.numel() ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : nullptr;
  l.out_rows = out_rows.numel() ? out_rows.data_ptr<int>() : nullptr;
  l.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  l.k16 = 16;
  l.so = (int)so;
  return l;
}

template <bool K1>
static void r3_mlight2_launch(const pf::LArgs& la, const CUtensorMap& xm, int64_t grid, cudaStream_t stream, bool pdl) {
  using C = pf::M2Cfg<pf::kMLightSTG>;
  auto kern = pf::mlight2_kernel<K1, pf::kMLightSTG>;
  constexpr int smem = C::kSmem + (K1 ? pf::kM2Ep : 0);
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(544);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1] = {r3_pdl_attr()};
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, la, xm, xm));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// mlight2 over the light list, as the previous kernel's programmatic dependent.
static void r3_mlight2(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& gs, const torch::Tensor& nw,
                       const torch::Tensor& out, const torch::Tensor& out_rows, const torch::Tensor& list, int* meta,
                       bool k1, int64_t ctas, int64_t so, bool pdl, cudaStream_t stream) {
  const pf::LArgs l = r3_largs(w, gs, nw, out, out_rows, list, meta, k1, so);
  const CUtensorMap xm = r3_map(x.data_ptr(), x.size(0), 32);
  if (k1)
    r3_mlight2_launch<true>(l, xm, ctas, stream, pdl);
  else
    r3_mlight2_launch<false>(l, xm, ctas, stream, pdl);
}

// One GEMM: the main kernel over items (light 6: its W96 paths), then mlight2 over light_items as its programmatic
// dependent. x: the sorted rows; w: the bank (order so: 2 or 3); out_rows (K2): each row's row of out, or empty.
void r3_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor gs, torch::Tensor nw, torch::Tensor out,
             torch::Tensor out_rows, torch::Tensor items, torch::Tensor light_items, torch::Tensor meta, bool k1,
             int64_t ctas, int64_t so, int64_t light) {
  r3_check_gemm(x, w, nw, out, out_rows, items, meta, k1, so);
  TORCH_CHECK((light == 2 || light == 6) && light_items.scalar_type() == torch::kInt32, "r3: light / light items");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const CUtensorMap wm = so == 3 ? r3_wmap(w.data_ptr(), w.numel() / 9216) : CUtensorMap{};
  int* m = meta.data_ptr<int>();
  r3_main(x, w, gs, nw, out, out_rows, items, m, k1, ctas, so, wm, stream, light >= 4);
  r3_mlight2(x, w, gs, nw, out, out_rows, light_items, m, k1, ctas, so, true, stream);
}

// r3_route with K2's wide list wl2: meta[4] its size, meta[12] its claim counter.
void r3_route_w2(torch::Tensor ids, torch::Tensor offs, torch::Tensor order, torch::Tensor inv, torch::Tensor items1,
                 torch::Tensor items2, torch::Tensor light1, torch::Tensor light2, torch::Tensor wl2, torch::Tensor meta,
                 bool lpt) {
  r3_route_launch(ids, offs, order, inv, items1, items2, light1, light2, &wl2, meta, lpt);
}

// K2 after r3_route_w2, a chain of programmatic dependents: the wide kernel over wl2, the main kernel (W96) over
// items, mlight2 over light_items; the last two wait for their predecessors, so the next kernel sees all three.
void r3_gemm_w2(torch::Tensor x, torch::Tensor w, torch::Tensor gs, torch::Tensor nw, torch::Tensor out,
                torch::Tensor out_rows, torch::Tensor items, torch::Tensor light_items, torch::Tensor wl2,
                torch::Tensor meta, int64_t ctas, int64_t so) {
  r3_check_gemm(x, w, nw, out, out_rows, items, meta, false, so);
  TORCH_CHECK(light_items.scalar_type() == torch::kInt32 && wl2.scalar_type() == torch::kInt32, "r3: lists");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const CUtensorMap wm = so == 3 ? r3_wmap(w.data_ptr(), w.numel() / 9216) : CUtensorMap{};
  int* m = meta.data_ptr<int>();
  const int64_t rows = x.size(0);
  pf::Args a;
  a.items = reinterpret_cast<const pf::Item*>(wl2.data_ptr<int>());
  a.n_items = m + 4;
  a.claim = m + 12;
  a.w = w.data_ptr<uint8_t>();
  a.gs = gs.data_ptr<float>();
  a.nw = nw.numel() ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : nullptr;
  a.out_rows = out_rows.numel() ? out_rows.data_ptr<int>() : nullptr;
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.k16 = 16;
  a.so = (int)so;
  const CUtensorMap x256 = r3_map(x.data_ptr(), rows, 256);
  auto head = pf::wide_head_k2_op;
  auto mid = pf::moe_gemm_kernel_tw_op;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(head, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::kSmemW));
    C10_CUDA_CHECK(cudaFuncSetAttribute(mid, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::kSmem));
    attr = true;
  }
  head<<<(unsigned)ctas, 384, pf::kSmemW, stream>>>(a, x256, so == 3 ? wm : x256);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  a.items = reinterpret_cast<const pf::Item*>(items.data_ptr<int>());
  a.n_items = m + 1;
  a.claim = m + 9;
  const CUtensorMap m128 = r3_map(x.data_ptr(), rows, 128), m64 = r3_map(x.data_ptr(), rows, 64),
                    m32 = r3_map(x.data_ptr(), rows, 32);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ctas);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = pf::kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1] = {r3_pdl_attr()};
  cfg.attrs = at;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mid, (const pf::Args)a, m128, m64, m32, so == 3 ? wm : m128));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  r3_mlight2(x, w, gs, nw, out, out_rows, light_items, m, false, ctas, so, true, stream);
}