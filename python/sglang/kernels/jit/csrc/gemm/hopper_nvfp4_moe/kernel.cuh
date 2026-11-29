// Gated NVFP4 W4A16 MoE for Hopper: both expert GEMMs in one persistent kernel reading the weights in the P6S
// order repack_nvfp4_experts_to_p6s_ (ops/moe/hopper_nvfp4_moe.py) makes of Marlin's packing: Marlin's values.
// One CTA per SM: a loader thread fills a 4-slot ring with bulk copies, two consumer warpgroups run wgmma with
// the weights as register operand, a publisher warp copies staged results out. An item is one token tile of one
// expert x 64 gate/up columns or 128 down columns. Two width sets, as ptxas pipelines wgmma for at most six widths.
#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace device::hopper_nvfp4_moe {

constexpr int kNumSlots = 4;
// One K tile (16 rows): two 64-column blocks' codes (512 B each) and scales (64 B each).
constexpr int kTileBytes = 1152;
constexpr int kBlockBytes = 4 * kTileBytes;  // one K block (64 rows)
constexpr int kSlotBytes = 41984;            // the largest stage, width 128: 2 * (128 * 128 + kBlockBytes)
constexpr int kStagingBytes = 45056;
constexpr int kSmemBytes = 2048 + kNumSlots * kSlotBytes + kStagingBytes;
// Offsets from the 1024-aligned base.
constexpr uint32_t kFull = 0, kEmpty = 32, kMessage = 64, kConsumed = 80, kNop = 96;
constexpr uint32_t kMail = 128, kPublished = 240, kEnqueued = 244, kFreed = 248, kQueue = 256;
constexpr uint32_t kRing = 1024, kStaging = kRing + kNumSlots * kSlotBytes;
constexpr int kStagedRowBytes = 272;  // 256 B of a down-GEMM row + 16 B, so rows do not start on one bank
constexpr int kMaxTopK = 16;
constexpr int kMaxLocalExperts = 32;  // the plan kernel gives each expert one lane
constexpr int kChunkRoutes = 256;     // rank_kernel ranks the routes of one CTA against each other

struct MoeParams {
  const uint16_t* __restrict__ g13;  // [E] global scale, BF16 bits
  const uint16_t* __restrict__ g2;
  const uint8_t* __restrict__ x_tiles;  // per tile: [K block][route][64 values], 128 B swizzle
  uint8_t* inter_tiles;                 // the same layout over the intermediate
  __nv_bfloat16* out;                   // [routes, hidden]
  const int32_t* __restrict__ row_slot;  // route of each tile row, -1 on pad rows
  const int4* __restrict__ tiles;        // {expert, first row, width, routes}
  const int32_t* __restrict__ used;      // number of tiles
  int32_t* cursor;
  int32_t* done;  // per tile: gate/up items published
  const uint8_t* w13;
  const uint8_t* w13_scale;
  const uint8_t* w2;
  const uint8_t* w2_scale;
  uint32_t hidden;
  uint32_t inter;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}

// code * the low (kHigh false) or high half of scales, in both halves.
template <bool kHigh>
SGL_DEVICE uint32_t bf16x2_mul_half(uint32_t code, uint32_t scales) {
  uint32_t d;
  if constexpr (kHigh) {
    asm("{\n.reg .b16 l, h;\n.reg .b32 s;\nmov.b32 {l, h}, %2;\nmov.b32 s, {h, h};\nfma.rn.bf16x2 %0, %1, s, %3;\n}"
        : "=r"(d)
        : "r"(code), "r"(scales), "r"(0x80008000u));
  } else {
    asm("{\n.reg .b16 l, h;\n.reg .b32 s;\nmov.b32 {l, h}, %2;\nmov.b32 s, {l, l};\nfma.rn.bf16x2 %0, %1, s, %3;\n}"
        : "=r"(d)
        : "r"(code), "r"(scales), "r"(0x80008000u));
  }
  return d;
}

SGL_DEVICE uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Block-scale byte Q of a and b as BF16 (low, high half), Marlin's decode: scale * 128 for bytes >= 128, i.e.
// bit 7 to bit 14 and bits 6:0 to 10:4; the permute's sign-replicated copy puts bit 7 on bit 14 after the shift.
template <int Q>
SGL_DEVICE uint32_t scale_pair_q(uint32_t a, uint32_t b) {
  constexpr uint32_t sel = Q | ((8 | Q) << 4) | ((4 + Q) << 8) | ((8 | (4 + Q)) << 12);
  uint32_t t;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t) : "r"(a), "r"(b), "n"(sel));
  return (t << 4) & 0x47F047F0u;
}

// A registers of K tile q of P6S code word v, with the lane's scale bytes s (row r's 4, then row r + 8's). One
// mask after no shift, a shift or a rotate by 6 leaves each code's sign at bit 15 and magnitude at bits 6-8 of a
// half (E2M1 * 2^-126, Marlin's decode): reg 0 bits 6-8, 15 / 22-24, 31; reg 1 2-4, 11 / 18-20, 27;
// reg 2 12-14, 21 / 28-30, 5; reg 3 0, 9, 10, 17 / 16, 25, 26, 1.
SGL_DEVICE void p6s_fragment(uint32_t v, uint2 s, int q, uint32_t (&a)[4]) {
  const uint32_t sc = q == 0   ? scale_pair_q<0>(s.x, s.y)
                      : q == 1 ? scale_pair_q<1>(s.x, s.y)
                      : q == 2 ? scale_pair_q<2>(s.x, s.y)
                               : scale_pair_q<3>(s.x, s.y);
  constexpr uint32_t kMask = 0x81C081C0u;
  const uint32_t d = __funnelshift_r(v, v, 6);
  a[0] = bf16x2_mul_half<false>(v & kMask, sc);
  a[1] = bf16x2_mul_half<true>((v << 4) & kMask, sc);
  a[2] = bf16x2_mul_half<false>(d & kMask, sc);
  a[3] = bf16x2_mul_half<true>(lop3_or_and((v << 6) & 0x00400040u, d << 4, 0x81808180u), sc);
}

SGL_DEVICE uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// silu(gate) * up on BF16 pairs, in FP32 as activation.cuh computes it.
SGL_DEVICE uint32_t silu_mul(uint32_t gate, uint32_t up) {
  const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate));
  const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up));
  return pack_bf16x2(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y);
}

// A plain loop: a trap counter in it makes ptxas serialize the wgmma pipeline.
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n"
      ::"r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar)
      : "memory");
}
SGL_DEVICE uint32_t ld_shared(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
SGL_DEVICE uint32_t ld_shared_u8(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
SGL_DEVICE uint4 ld_shared_v4(uint32_t a) {
  uint4 v;
  asm volatile(
      "ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
SGL_DEVICE uint2 ld_shared_v2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
SGL_DEVICE uint32_t word_of(const uint4& v, int q) {
  return q == 0 ? v.x : (q == 1 ? v.y : (q == 2 ? v.z : v.w));
}
SGL_DEVICE void st_shared(uint32_t a, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
SGL_DEVICE uint32_t ld_acquire_shared(uint32_t a) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
SGL_DEVICE void st_release_shared(uint32_t a, uint32_t v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
SGL_DEVICE void consumer_sync() {
  asm volatile("bar.sync 1, 256;" ::: "memory");
}
SGL_DEVICE void st_matrix(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
      ::"r"(addr),
      "r"(r[0]),
      "r"(r[1]),
      "r"(r[2]),
      "r"(r[3])
      : "memory");
}
SGL_DEVICE void st_matrix_x2(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
SGL_DEVICE void st_matrix_x1(uint32_t addr, uint32_t r0) {
  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" ::"r"(addr), "r"(r0) : "memory");
}

// Waits until *p >= target, then acquires. Polls relaxed, so the SM's L1 is invalidated once, not per poll.
SGL_DEVICE void wait_at_least(const int32_t* p, int32_t target) {
  int32_t v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  if (v >= target) return;
  do {
    __nanosleep(128);
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  } while (v < target);
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
}

// Shared-memory matrix descriptor: 128 B swizzle, K-major, 8 rows of 128 B per stride.
SGL_DEVICE uint64_t smem_desc(uint32_t addr) {
  return uint64_t((addr >> 4) & 0x3fffu) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}

// Keeps accumulator accesses out of a wgmma pipeline stage.
template <int R>
SGL_DEVICE void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

#define SGL_NVFP4_ACC8(d, b) \
  "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), "+f"(d[b + 6]), "+f"(d[b + 7])
#define SGL_NVFP4_ACC16(d, b) SGL_NVFP4_ACC8(d, b), SGL_NVFP4_ACC8(d, b + 8)
#define SGL_NVFP4_ACC32(d, b) SGL_NVFP4_ACC16(d, b), SGL_NVFP4_ACC16(d, b + 16)
#define SGL_NVFP4_R0 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define SGL_NVFP4_R1 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define SGL_NVFP4_R2 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define SGL_NVFP4_R3 "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define SGL_NVFP4_R4 "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define SGL_NVFP4_R5 "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define SGL_NVFP4_R6 "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define SGL_NVFP4_R7 "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define SGL_NVFP4_MMA(n) "{\n.reg .pred p;\nsetp.ne.b32 p,1,0;\nwgmma.mma_async.sync.aligned.m64n" n "k16.f32.bf16.bf16 {"
#define SGL_NVFP4_OPS "p, 1, 1, 0;\n}"
#define SGL_NVFP4_IN(a, desc) "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)

// d += A (registers: 64 weight rows x 16 K) * B (descriptor: 16 K x N routes).
template <int N>
SGL_DEVICE void wgmma(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (N == 8) {
    asm volatile(SGL_NVFP4_MMA("8") "%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, " SGL_NVFP4_OPS
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 16) {
    asm volatile(SGL_NVFP4_MMA("16") "%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC8(d, 0)
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 32) {
    asm volatile(SGL_NVFP4_MMA("32") SGL_NVFP4_R0 "}, {%16,%17,%18,%19}, %20, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC16(d, 0)
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 64) {
    asm volatile(SGL_NVFP4_MMA("64") SGL_NVFP4_R0 "," SGL_NVFP4_R1 "}, {%32,%33,%34,%35}, %36, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC32(d, 0)
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 128) {
    asm volatile(SGL_NVFP4_MMA("128") SGL_NVFP4_R0 "," SGL_NVFP4_R1 "," SGL_NVFP4_R2 "," SGL_NVFP4_R3
                                      "}, {%64,%65,%66,%67}, %68, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC32(d, 0), SGL_NVFP4_ACC32(d, 32)
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 160) {
    asm volatile(SGL_NVFP4_MMA("160") SGL_NVFP4_R0 "," SGL_NVFP4_R1 "," SGL_NVFP4_R2 "," SGL_NVFP4_R3 "," SGL_NVFP4_R4
                                      "}, {%80,%81,%82,%83}, %84, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC32(d, 0), SGL_NVFP4_ACC32(d, 32), SGL_NVFP4_ACC16(d, 64)
                 : SGL_NVFP4_IN(a, desc));
  } else if constexpr (N == 192) {
    asm volatile(SGL_NVFP4_MMA("192") SGL_NVFP4_R0 "," SGL_NVFP4_R1 "," SGL_NVFP4_R2 "," SGL_NVFP4_R3 "," SGL_NVFP4_R4
                                      "," SGL_NVFP4_R5 "}, {%96,%97,%98,%99}, %100, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC32(d, 0), SGL_NVFP4_ACC32(d, 32), SGL_NVFP4_ACC32(d, 64)
                 : SGL_NVFP4_IN(a, desc));
  } else {
    static_assert(N == 256);
    asm volatile(SGL_NVFP4_MMA("256") SGL_NVFP4_R0 "," SGL_NVFP4_R1 "," SGL_NVFP4_R2 "," SGL_NVFP4_R3 "," SGL_NVFP4_R4
                                      "," SGL_NVFP4_R5 "," SGL_NVFP4_R6 "," SGL_NVFP4_R7
                                      "}, {%128,%129,%130,%131}, %132, " SGL_NVFP4_OPS
                 : SGL_NVFP4_ACC32(d, 0), SGL_NVFP4_ACC32(d, 32), SGL_NVFP4_ACC32(d, 64), SGL_NVFP4_ACC32(d, 96)
                 : SGL_NVFP4_IN(a, desc));
  }
}

// Publisher job {dst, aux, kind, amount}. Kind 0: `amount` staging bytes to dst, then +1 on the counter at aux.
// Kind 1: `amount` staged rows to the routes of tile rows aux...
SGL_DEVICE void enqueue(uint32_t base, const void* dst, long long aux, uint32_t kind, uint32_t amount) {
  const uint32_t n = ld_shared(base + kEnqueued);
  volatile long long* e = reinterpret_cast<volatile long long*>(__cvta_shared_to_generic(base + kQueue + 32 * (n & 7)));
  e[0] = reinterpret_cast<long long>(dst);
  e[1] = aux;
  reinterpret_cast<volatile uint32_t*>(e)[4] = kind;
  reinterpret_cast<volatile uint32_t*>(e)[5] = amount;
  st_shared(base + kEnqueued, n + 1);
  st_release_shared(base + kPublished, n + 1);
}

// Gate/up sums of N routes to silu(gate) * up in BF16, staged as one K step of the down GEMM's activation lines
// (128 B a route, 128 B swizzle). Marlin / silu_and_mul rounding: bf16(acc) * global scale in BF16, then the gate.
template <int N>
SGL_DEVICE void stage_gated(uint32_t stg, const float (&acc)[N / 2], uint32_t global_scale, int warp, int lane) {
  const int rr = lane & 7;
  auto value = [&](int j) {
    const uint32_t gate = bf16x2_mul(pack_bf16x2(acc[4 * j], acc[4 * j + 1]), global_scale);
    const uint32_t up = bf16x2_mul(pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]), global_scale);
    return silu_mul(gate, up);
  };
  if constexpr (N >= 32) {
#pragma unroll
    for (int j4 = 0; j4 < N / 32; ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) r[u] = value(4 * j4 + u);
      st_matrix(stg + (8 * (4 * j4 + (lane >> 3)) + rr) * 128 + ((warp ^ rr) << 4), r);
    }
  } else if constexpr (N == 16) {
    st_matrix_x2(stg + (8 * ((lane >> 3) & 1) + rr) * 128 + ((warp ^ rr) << 4), value(0), value(1));
  } else {
    st_matrix_x1(stg + rr * 128 + ((warp ^ rr) << 4), value(0));
  }
}

// Down sums of routes 8 kFirst .. 8 (kFirst + kGroups) - 1 to BF16 as Marlin rounds them, one staged row a route.
template <int kGroups, int kFirst, int R>
SGL_DEVICE void stage_down(uint32_t stg, const float (&acc)[R], uint32_t global_scale, int warp, int lane) {
  const int m = lane >> 3;
  if constexpr (kGroups == 1) {
    const uint32_t r0 = bf16x2_mul(pack_bf16x2(acc[4 * kFirst], acc[4 * kFirst + 1]), global_scale);
    const uint32_t r1 = bf16x2_mul(pack_bf16x2(acc[4 * kFirst + 2], acc[4 * kFirst + 3]), global_scale);
    st_matrix_x2(stg + (lane & 7) * kStagedRowBytes + (warp * 16 + 8 * (m & 1)) * 2, r0, r1);
  }
#pragma unroll
  for (int j2 = 0; j2 < kGroups / 2; ++j2) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int a = 4 * (2 * j2 + u + kFirst);
      r[2 * u] = bf16x2_mul(pack_bf16x2(acc[a], acc[a + 1]), global_scale);
      r[2 * u + 1] = bf16x2_mul(pack_bf16x2(acc[a + 2], acc[a + 3]), global_scale);
    }
    st_matrix(stg + (8 * (2 * j2 + (m >> 1)) + (lane & 7)) * kStagedRowBytes + (warp * 16 + 8 * (m & 1)) * 2, r);
  }
}

template <int N, bool kGated>
SGL_DEVICE void epilogue(
    const MoeParams& p,
    uint32_t base,
    int32_t tile,
    int32_t column,
    int32_t row0,
    uint32_t global_scale,
    const float (&acc)[N / 2],
    int warp,
    int consumer,
    int lane) {
  const uint32_t stg = base + kStaging;
  if constexpr (kGated) {
    stage_gated<N>(stg, acc, global_scale, warp, lane);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    if (consumer == 0) {
      const uint8_t* dst = p.inter_tiles + static_cast<size_t>(row0) * p.inter * 2 + static_cast<size_t>(column) * N * 128;
      enqueue(base, dst, reinterpret_cast<long long>(p.done + tile), 0, N * 128);
    }
  } else {
    __nv_bfloat16* out_column = p.out + column * 128;
    auto part = [&]<int kPart, int kGroups>() {
      stage_down<kGroups, kPart * 16>(stg, acc, global_scale, warp, lane);
      consumer_sync();
      constexpr int kRows = 8 * kGroups;
      const int32_t first_row = row0 + kPart * 128;
      if constexpr (kPart == (N > 128 ? 1 : 0)) {
        if (consumer == 0) enqueue(base, out_column, first_row, 1, kRows);
      } else {
        for (int i = consumer; i < kRows * 16; i += 256) {
          const int t = i >> 4, c = i & 15;
          const uint4 v = ld_shared_v4(stg + t * kStagedRowBytes + c * 16);
          const int32_t slot = p.row_slot[first_row + t];
          if (slot >= 0) *reinterpret_cast<uint4*>(out_column + static_cast<size_t>(slot) * p.hidden + c * 8) = v;
        }
        consumer_sync();
      }
    };
    part.template operator()<0, (N > 128 ? 16 : N / 8)>();
    if constexpr (N > 128) part.template operator()<1, (N - 128) / 8>();
  }
}

// One item on the consumers: N routes of one expert times this CTA's 128 weight rows.
template <int N>
SGL_DEVICE void run_item(
    const MoeParams& p, uint32_t base, int32_t tile, int32_t column, int32_t expert, int32_t row0, bool gated) {
  const int consumer = threadIdx.x - 128;
  const int lane = consumer & 31;
  const int warp = __shfl_sync(0xffffffffu, consumer >> 5, 0);
  const int ug = __shfl_sync(0xffffffffu, static_cast<int>(gated), 0);
  const uint32_t full = base + kFull, empty = base + kEmpty, ring = base + kRing;
  constexpr int kBlocksPerStage = N <= 32 ? 4 : (N <= 128 ? 2 : 1);
  constexpr int kSets = kBlocksPerStage;
  constexpr int kActBytes = N * 128;  // one K block of the activation tile
  float acc[N / 2], acc2[kSets > 1 ? N / 2 : 1], acc3[kSets > 2 ? N / 2 : 1], acc4[kSets > 2 ? N / 2 : 1];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    acc[i] = 0.f;
    if constexpr (kSets > 1) acc2[i] = 0.f;
    if constexpr (kSets > 2) {
      acc3[i] = 0.f;
      acc4[i] = 0.f;
    }
  }
  constexpr uint32_t kTiles = 4 * kBlocksPerStage;
  // P6S K step of 64: 4096 B of code words (warp w's 16 rows at 512 w, its rows on Marlin's layout), then the
  // stage's scales, 512 B a K step, 64 B a warp.
  const uint32_t p6s_codes = warp * 512 + lane * 16, p6s_scales = kTiles * 1024 + warp * 64 + (lane >> 2) * 8;
  uint4 p6s_words = make_uint4(0, 0, 0, 0);
  uint2 p6s_scale_words = make_uint2(0, 0);
  auto load_step = [&](uint32_t weight, uint32_t step) {
    p6s_words = ld_shared_v4(weight + step * 4096 + p6s_codes);
    p6s_scale_words = ld_shared_v2(weight + step * 512 + p6s_scales);
  };
  uint32_t a[2][kSets > 1 ? 4 : 1][4];
  const int stages = static_cast<int>((ug ? p.hidden : p.inter) / 64) / kBlocksPerStage;
  int slot = 0;
  uint32_t phase = 0, release = base + kNop;
  for (int stage = 0; stage < stages; ++stage) {
    mbar_wait(full + 8 * slot, phase);
    const uint32_t input = ring + slot * kSlotBytes, weight = input + kBlocksPerStage * kActBytes;
    // Each K block's words are loaded while the one before it decodes.
    if constexpr (kSets > 1) load_step(weight, 0);
#pragma unroll
    for (int h = 0; h < kBlocksPerStage; ++h) {
      const uint64_t descriptor = smem_desc(input + h * kActBytes);
      if constexpr (kSets > 1) {
        const uint4 words = p6s_words;
        const uint2 scale_words = p6s_scale_words;
        if (h + 1 < kBlocksPerStage) load_step(weight, h + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) p6s_fragment(word_of(words, q), scale_words, q, a[h & 1][q]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if constexpr (kSets > 2) {
            float (&d)[N / 2] = (h & 1) ? ((q & 1) ? acc4 : acc2) : ((q & 1) ? acc3 : acc);
            wgmma<N>(d, a[h & 1][q], descriptor + 2 * q);
          } else {
            float (&d)[N / 2] = (h & 1) ? acc2 : acc;
            wgmma<N>(d, a[h & 1][q], descriptor + 2 * q);
          }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (h == 0) mbar_arrive(release);
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (q == 0) load_step(weight, 0);
          p6s_fragment(word_of(p6s_words, q), p6s_scale_words, q, a[q & 1][0]);
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
          wgmma<N>(acc, a[q & 1][0], descriptor + 2 * q);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
          if (q == 0) mbar_arrive(release);
        }
      }
    }
    release = empty + 8 * slot;
    if (++slot == kNumSlots) {
      slot = 0;
      phase ^= 1;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc(acc);
  if constexpr (kSets > 1) fence_acc(acc2);
  if constexpr (kSets > 2) {
    fence_acc(acc3);
    fence_acc(acc4);
  }
  mbar_arrive(empty + 8 * (kNumSlots - 1));
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    if constexpr (kSets > 2) {
      acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
    } else if constexpr (kSets > 1) {
      acc[i] += acc2[i];
    }
  }
  const uint32_t global_bits = (ug ? p.g13 : p.g2)[expert];
  const uint32_t global_scale = global_bits | (global_bits << 16);
  // The staging area is free once the publisher has read the previous item out of it.
  if (consumer == 0) {
    const uint32_t n = ld_shared(base + kEnqueued);
    while (ld_acquire_shared(base + kFreed) < n) {
    }
  }
  consumer_sync();
  if (ug) {
    epilogue<N, true>(p, base, tile, column, row0, global_scale, acc, warp, consumer, lane);
  } else {
    epilogue<N, false>(p, base, tile, column, row0, global_scale, acc, warp, consumer, lane);
  }
}

#endif  // __CUDA_ARCH_FEAT_SM90_ALL

template <bool kNarrow>
__global__ void __launch_bounds__(384, 1) moe_kernel(const MoeParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t base = (static_cast<uint32_t>(__cvta_generic_to_shared(raw)) + 1023) & ~1023u;
  const uint32_t full = base + kFull, empty = base + kEmpty, message = base + kMessage, consumed = base + kConsumed;
  const uint32_t mail = base + kMail;
  if (threadIdx.x == 0) {
    st_shared(base + kPublished, 0);
    st_shared(base + kEnqueued, 0);
    st_shared(base + kFreed, 0);
    for (int i = 0; i < kNumSlots; ++i) {
      mbar_init(full + i * 8, 1);
      mbar_init(empty + i * 8, 256);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(message + i * 8, 1);
      mbar_init(consumed + i * 8, 256);
    }
    mbar_init(base + kNop, 256);
    asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  // Launched while gather_kernel runs: everything above overlaps it, the plan and the tiles are read below.
  PDLWaitPrimary<true>();
  const int32_t used = *p.used;
  const int32_t columns1 = p.inter / 64, columns2 = p.hidden / 128;
  const int32_t first_count = used * columns1, total = first_count + used * columns2;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      int entry = 0;
      uint32_t phase = 0;
      while (true) {
        mbar_wait(consumed + entry * 8, phase ^ 1);
        const int32_t item = atomicAdd(p.cursor, 1);
        st_shared(mail + entry * 4, item);
        mbar_arrive(message + entry * 8);
        if (item >= total) break;
        const bool second = item >= first_count;
        const int32_t columns = second ? columns2 : columns1;
        const int32_t local = second ? item - first_count : item;
        const int32_t tile = local / columns, column = local % columns;
        const int4 t = p.tiles[tile];
        const int width = t.z;
        const int level = width <= 32 ? 2 : (width <= 128 ? 1 : 0);
        const int32_t k_tiles = 4 << level;
        const uint32_t stage_act = (k_tiles / 4) * width * 128;
        if (second) {
          wait_at_least(p.done + tile, columns1);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const uint32_t size_k = second ? p.inter : p.hidden;
        const uint8_t* activation = (second ? p.inter_tiles : p.x_tiles) + static_cast<size_t>(t.y) * size_k * 2;
        const int stages = static_cast<int>(size_k / 16) / k_tiles;
        for (int stage = 0; stage < stages; ++stage) {
          const int slot = stage & 3;
          mbar_wait(empty + slot * 8, ((stage >> 2) & 1) ^ 1);
          const uint32_t destination = base + kRing + slot * kSlotBytes, bar = full + slot * 8;
          const uint32_t code_rows = destination + stage_act, scale_rows = code_rows + k_tiles * 1024;
          const int32_t k0 = stage * k_tiles;
          mbar_expect(bar, stage_act + k_tiles * kTileBytes);
          bulk_load(destination, activation + static_cast<size_t>(stage) * stage_act, stage_act, bar);
          const size_t groups = second ? p.hidden / 128 : p.inter / 64;
          const size_t unit = (static_cast<size_t>(t.x) * groups + column) * (size_k / 64) + k0 / 4;
          bulk_load(code_rows, (second ? p.w2 : p.w13) + unit * 4096, k_tiles * 1024, bar);
          bulk_load(scale_rows, (second ? p.w2_scale : p.w13_scale) + unit * 512, k_tiles * 128, bar);
        }
        entry ^= 1;
        if (entry == 0) phase ^= 1;
      }
    } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
      const int lane = threadIdx.x - 32;
      const uint32_t stg = base + kStaging;
      const size_t row_bytes = static_cast<size_t>(p.hidden) * 2;
      uint32_t seen = 0;
      while (true) {
        const int r = __shfl_sync(0xffffffffu, static_cast<int>(ld_acquire_shared(base + kPublished)), 0);
        const uint32_t ready = r < 0 ? -r - 1 : r;
        while (seen < ready) {
          const uint32_t e = base + kQueue + 32 * (seen & 7);
          const volatile long long* q = reinterpret_cast<const volatile long long*>(__cvta_shared_to_generic(e));
          char* dst = reinterpret_cast<char*>(q[0]);
          const long long aux = q[1];
          const uint32_t kind = ld_shared(e + 16), amount = ld_shared(e + 20);
          if (kind == 0) {
            if (lane == 0) {
              asm volatile(
                  "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(stg), "r"(amount)
                  : "memory");
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {
            const int32_t* slots = p.row_slot + aux;
            for (uint32_t i = lane; i < amount * 16; i += 32) {
              const uint32_t t = i >> 4, c = i & 15;
              const uint4 v = ld_shared_v4(stg + t * kStagedRowBytes + c * 16);
              const int32_t slot = slots[t];
              if (slot >= 0) *reinterpret_cast<uint4*>(dst + static_cast<size_t>(slot) * row_bytes + c * 16) = v;
            }
          }
          __syncwarp();
          if (lane == 0) {
            st_release_shared(base + kFreed, seen + 1);
            if (kind == 0) {
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
              asm volatile("fence.proxy.async.global;" ::: "memory");
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(reinterpret_cast<int32_t*>(aux), 1);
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
    int entry = 0;
    uint32_t phase = 0;
    while (true) {
      mbar_wait(message + entry * 8, phase);
      const int32_t item = ld_shared(mail + entry * 4);
      consumer_sync();
      mbar_arrive(consumed + entry * 8);
      if (item >= total) {
        if (threadIdx.x == 128) {
          const uint32_t n = ld_shared(base + kEnqueued);
          st_release_shared(base + kPublished, -(n + 1));
        }
        break;
      }
      entry ^= 1;
      if (entry == 0) phase ^= 1;
      const bool second = item >= first_count;
      const int32_t columns = second ? columns2 : columns1;
      const int32_t local = second ? item - first_count : item;
      const int32_t tile = local / columns, column = local % columns;
      const int4 t = p.tiles[tile];
      const auto run = [&]<int N>() { run_item<N>(p, base, tile, column, t.x, t.y, !second); };
      if constexpr (kNarrow) {
        switch (t.z) {
          case 8: run.template operator()<8>(); break;
          case 16: run.template operator()<16>(); break;
          case 32: run.template operator()<32>(); break;
          case 64: run.template operator()<64>(); break;
          case 192: run.template operator()<192>(); break;
          default: run.template operator()<256>(); break;
        }
      } else {
        switch (t.z) {
          case 32: run.template operator()<32>(); break;
          case 64: run.template operator()<64>(); break;
          case 128: run.template operator()<128>(); break;
          case 160: run.template operator()<160>(); break;
          case 192: run.template operator()<192>(); break;
          default: run.template operator()<256>(); break;
        }
      }
    }
  }
#endif
}

// An expert's last routes: tail tiles of the smallest width that holds them (< 64 pad rows). Widths sharing
// run_item's accumulator sets (8-32; 64, 128; 160-256) give equal sums, so kNarrow takes 65-128 routes as two
// 64-wide tiles and 129-160 as one 192-wide.
template <bool kNarrow>
SGL_DEVICE int32_t tail_width(int32_t rest) {
  if (rest == 0) return 0;
  if (kNarrow && rest <= 8) return 8;
  if (kNarrow && rest <= 16) return 16;
  if (rest <= 32) return 32;
  if (rest <= 64) return 64;
  if (rest <= 128) return kNarrow ? 64 : 128;
  if (!kNarrow && rest <= 160) return 160;
  if (rest <= 192) return 192;
  return 256;
}

// One CTA per chunk of 256 routes: each local route's rank among the chunk's routes to its expert, and
// the chunk's routes per expert. With a map, `ids` are global and the local ids are written to `local`.
__global__ void __launch_bounds__(kChunkRoutes) rank_kernel(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ map,
    int32_t* __restrict__ local,
    int32_t* __restrict__ rank,
    int32_t* __restrict__ hist,
    uint32_t num_routes) {
  __shared__ int32_t expert[kChunkRoutes];
  __shared__ int32_t bins[kMaxLocalExperts];
  PDLTriggerSecondary<true>();
  const uint32_t thread = threadIdx.x, route = blockIdx.x * kChunkRoutes + thread;
  int32_t e = route < num_routes ? ids[route] : -1;
  if (map != nullptr) {
    // A negative id is a dropped route, as in _map_topk_ids_to_local_experts.
    e = e < 0 ? -1 : map[e];
    if (route < num_routes) local[route] = e;
  }
  expert[thread] = e;
  if (thread < kMaxLocalExperts) bins[thread] = 0;
  __syncthreads();
  if (e >= 0) {
    int32_t before = 0;
    for (uint32_t i = 0; i < thread; ++i) before += expert[i] == e;
    rank[route] = before;
    atomicAdd(&bins[e], 1);
  }
  __syncthreads();
  if (thread < kMaxLocalExperts) hist[blockIdx.x * kMaxLocalExperts + thread] = bins[thread];
}

constexpr int kPlanWarps = 32;

// Lane e of warp w: expert e's routes in chunks [begin, end) of warp w, or (kWrite) the routes before each
// chunk in place of hist, from `before` on. Grouped loads overlap latencies.
template <bool kWrite>
SGL_DEVICE int32_t scan_chunks(int32_t* hist, uint32_t begin, uint32_t end, int e, int32_t before) {
  constexpr uint32_t kGroup = 8;
  for (uint32_t c = begin; c < end; c += kGroup) {
    int32_t n[kGroup];
#pragma unroll
    for (uint32_t i = 0; i < kGroup; ++i) n[i] = c + i < end ? hist[(c + i) * kMaxLocalExperts + e] : 0;
#pragma unroll
    for (uint32_t i = 0; i < kGroup; ++i) {
      if (kWrite && c + i < end) hist[(c + i) * kMaxLocalExperts + e] = before;
      before += n[i];
    }
  }
  return before;
}

// kPlanWarps warps, lane e = local expert e: routes before each chunk (in place of hist) and in all; then warp 0
// writes row offsets and the tile list (widest first, so SMs start on equal work) and zeroes the counters.
template <bool kNarrow>
__global__ void __launch_bounds__(kPlanWarps * 32) plan_kernel(
    int32_t* __restrict__ hist,
    uint32_t chunks,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int4* __restrict__ tiles,
    int32_t* __restrict__ used,
    int32_t* __restrict__ done,
    int32_t* __restrict__ cursor) {
  constexpr int32_t kWidths[6] = {
      256, 192, kNarrow ? 64 : 160, kNarrow ? 32 : 128, kNarrow ? 16 : 64, kNarrow ? 8 : 32};
  __shared__ int32_t partial[kPlanWarps][kMaxLocalExperts];
  const int e = threadIdx.x & 31, w = threadIdx.x >> 5;
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  const uint32_t share = (chunks + kPlanWarps - 1) / kPlanWarps;
  const uint32_t begin = min(chunks, w * share), end = min(chunks, begin + share);
  partial[w][e] = scan_chunks<false>(hist, begin, end, e, 0);
  __syncthreads();
  int32_t before = 0, count = 0;
#pragma unroll 1
  for (int i = 0; i < kPlanWarps; ++i) {
    before += i < w ? partial[i][e] : 0;
    count += partial[i][e];
  }
  scan_chunks<true>(hist, begin, end, e, before);
  if (w != 0) return;
  counts[e] = count;
  const int32_t full = count >> 8, rest = count & 255;
  const int32_t tail = tail_width<kNarrow>(rest), tails = (tail != 0) + (rest > tail);
  const int32_t rows = full * 256 + tails * tail;
  // have[0]: rows; have[1 + k]: tiles of width kWidths[k]. upto: the same summed over lanes <= e.
  int32_t have[7], upto[7], total[7];
  have[0] = rows;
#pragma unroll
  for (int k = 0; k < 6; ++k) have[k + 1] = (k == 0 ? full : 0) + (tail == kWidths[k]) * tails;
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    int32_t v = have[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += up;
    }
    upto[k] = v;
    total[k] = __shfl_sync(0xffffffffu, v, 31);
  }
  const int32_t first = upto[0] - rows;
  offsets[e] = first;
  int32_t base = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int32_t start = base + upto[k + 1] - have[k + 1];
    if (k == 0) {
      for (int32_t i = 0; i < full; ++i) {
        tiles[start + i] = make_int4(e, first + 256 * i, 256, 256);
        done[start + i] = 0;
      }
    }
    for (int32_t j = 0; j < (tail == kWidths[k] ? tails : 0); ++j) {
      const int32_t at = start + (k == 0 ? full : 0) + j;
      tiles[at] = make_int4(e, first + 256 * full + tail * j, tail, min(tail, rest - tail * j));
      done[at] = 0;
    }
    base += total[k + 1];
  }
  if (e == 0) {
    used[0] = base;
    cursor[0] = 0;
  }
}

// Copies row `token` of x into each route's tile line (width 0: none), K-major, 128 B swizzle as the wgmma
// descriptor reads: line lines[k] of the tile at byte start[k], width * 128 B a K block.
SGL_DEVICE void copy_token_lines(
    const __nv_bfloat16* x,
    uint32_t token,
    uint32_t hidden,
    uint32_t top_k,
    uint8_t* tiles,
    const long long* start,
    const int32_t* widths,
    const int32_t* lines) {
  for (uint32_t chunk = threadIdx.x; chunk < hidden / 8; chunk += blockDim.x) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(token) * hidden + chunk * 8);
    const uint32_t k_block = chunk >> 3, in_line = chunk & 7;
#pragma unroll 1
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t width = widths[k];
      if (width != 0) {
        uint8_t* line = tiles + start[k] + static_cast<size_t>(k_block) * width * 128;
        *reinterpret_cast<uint4*>(line + ((in_line ^ (lines[k] & 7)) << 4)) = v;
      }
    }
  }
}

// One CTA per token: its row into the tile lines of its local routes, and the route of each tile row.
template <bool kNarrow>
__global__ void __launch_bounds__(256) gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rank,
    const int32_t* __restrict__ hist,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ counts,
    uint8_t* __restrict__ tiles,
    int32_t* __restrict__ row_slot,
    uint32_t hidden,
    uint32_t top_k) {
  __shared__ long long start[kMaxTopK];
  __shared__ int32_t widths[kMaxTopK], lines[kMaxTopK];
  const uint32_t token = blockIdx.x, thread = threadIdx.x;
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  if (thread < top_k) {
    const uint32_t route = token * top_k + thread;
    const int32_t e = ids[route];
    if (e < 0) {
      widths[thread] = 0;
    } else {
      // Full tiles of 256 routes first, then the tail tile.
      const int32_t count = counts[e];
      const int32_t position = hist[(route / kChunkRoutes) * kMaxLocalExperts + e] + rank[route];
      const int32_t tile = position >> 8, row = offsets[e] + tile * 256;
      const int32_t width = tile < (count >> 8) ? 256 : tail_width<kNarrow>(count & 255);
      // Tail tiles of one expert are adjacent, `width` rows each.
      const int32_t line = (position & 255) % width, first = row + (position & 255) - line;
      row_slot[first + line] = route;
      start[thread] = static_cast<long long>(first) * hidden * 2 + line * 128;
      widths[thread] = width;
      lines[thread] = line;
    }
  }
  __syncthreads();
  copy_token_lines(x, token, hidden, top_k, tiles, start, widths, lines);
}

}  // namespace device::hopper_nvfp4_moe

namespace host::hopper_nvfp4_moe {

// The weights' sizes: Marlin-packed NVFP4 codes in their P6S order (same shapes) and one scale byte per 16.
inline void check_weights(
    const tvm::ffi::TensorView w13,
    const tvm::ffi::TensorView w13_scale,
    const tvm::ffi::TensorView w2,
    const tvm::ffi::TensorView w2_scale,
    int64_t num_experts,
    uint32_t hidden,
    uint32_t inter) {
  RuntimeCheck(
      w13.size(1) * 16 == hidden && w13.size(2) == 4 * inter && w2.size(1) * 16 == inter && w2.size(2) == 2 * hidden,
      "weights are not Marlin-packed for these sizes");
  RuntimeCheck(
      w13_scale.size(0) == num_experts && w13_scale.size(1) * 16 == hidden && w13_scale.size(2) == 2 * inter &&
          w2_scale.size(0) == num_experts && w2_scale.size(1) * 16 == inter && w2_scale.size(2) == hidden,
      "block scales do not match the weights");
}

}  // namespace host::hopper_nvfp4_moe

}  // namespace sglang
