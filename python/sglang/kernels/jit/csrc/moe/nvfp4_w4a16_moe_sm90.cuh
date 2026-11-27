// NVFP4-weight / BF16-activation routed-expert MoE for Hopper (SM90a).
//
// out[t] = sum_k  w[t,k] * post_norm( SwiGLU(x[t] @ W13[e]^T) @ W2[e]^T ),  e = topk_ids[t,k] local
//
// Launches:
//   1. route_kernel       local expert of every (token, slot), a stable expert-sorted
//                         route order, and the token tiles.
//   2. gather_kernel      xg[r]    = x[token(r)]  (routed rows made contiguous for TMA)
//   3. stream_moe_kernel  inter[r] = SwiGLU(xg[r] @ W13[e]^T), y[r] = inter[r] @ W2[e]^T
//      and/or grouped_gemm (one launch per GEMM; 128-route tiles of hot experts)
//   4. finalize_kernel    out[t]   = sum_k w[t,k] * post_norm(y[row(t,k)])  (FP32)
// Up to 256 (token, slot) pairs run instead in one fused launch (small_moe::).
//
// The GEMMs are persistent warp-specialized wgmma kernels in swap-AB form: the expert weight (M) is dequantized
// from a layout repacked at load time straight into A-fragment registers; the routed tokens (N) come by TMA.
// Numerics: FP32 accumulation over the whole K in one fixed order, FP32 global scales and SwiGLU; the
// intermediate and the GEMM2 output are rounded to BF16 once, never earlier than on the Marlin path.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang::nvfp4_moe_sm90 {

// ---- Tile geometry shared with the Python repack (keep in sync). ----
constexpr int kBlockM = 128;  // weight rows per CTA tile (2 consumer warpgroups x 64)
constexpr int kBlockK = 64;   // K per pipeline stage (one 128-byte swizzle row of BF16)
constexpr int kCodeBytesPerStage = kBlockM * kBlockK / 2;          // 4096
constexpr int kScaleBytesPerStage = kBlockM * kBlockK / 16;        // 512
// Repacked weights are stored by strip (16 rows over the whole K: one warp's A operand), in 64-deep stages of
// one A fragment per lane; the scales are a separate tensor in the same order.
constexpr int kStripRows = 16;
constexpr int kStripsPerTile = kBlockM / kStripRows;
constexpr int kStripCodeBytesPerStage = kStripRows * kBlockK / 2;    // 512
constexpr int kStripScaleBytesPerStage = kStripRows * kBlockK / 16;  // 64
constexpr int kNumThreads = 384;  // warpgroup 0: producer, warpgroups 1-2: consumers
constexpr int kSmemBudget = 227 * 1024;

// Scales are stored as e5m3 codes of scale * 2^7 (lossless for finite E4M3 >= 0); with this bias in the BF16
// exponent field a code reads as scale * 2^118. Codes decode to e2m1 * 2^-126, so weights carry 2^-8.
constexpr uint32_t kScaleExpBias = 223u << 7;
constexpr float kDequantCompensation = 256.0f;

struct Tile {
  int32_t expert;     // local expert
  int32_t row_start;  // first route row of the tile
  int32_t rows;       // valid rows (<= kBlockN)
  int32_t first;      // first tile of this expert
  int32_t count;      // number of tiles of this expert
  int32_t width;      // token-tile width the stream kernel runs it at (8, 16, 32 or 64)
  int32_t pad[2];
};
static_assert(sizeof(Tile) == 32);

// ---- PTX helpers ----
// Every launch uses PDL: let the next launch start, then wait for the previous one (only shared-memory setup
// comes before this).
SGL_DEVICE void pdl_entry() {
  device::PDLTriggerSecondary<true>();
  device::PDLWaitPrimary<true>();
}

// silu(gate) * up as the Marlin path's activation kernel computes it (fast math), on the unrounded FP32 GEMM1
// outputs. Every kernel uses this one formula, so an intermediate does not depend on the kernel.
SGL_DEVICE float swiglu(float gate, float up) {
  return __fdividef(gate, 1.0f + __expf(-gate)) * up;
}

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\t"
      "selp.u32 %0, 1, 0, p;\n\t}\n"
      : "=r"(done)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return done != 0;
}

SGL_DEVICE void bulk_copy_g2s_evict_first(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}

// 2D TMA tile load (coordinates: innermost first), completing on `bar`.
SGL_DEVICE void tma_load_2d(void* dst, const CUtensorMap* map, int32_t c0, int32_t c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(smem_u32(bar))
      : "memory");
}

// 3D TMA box load (coordinates: innermost first), completing on `bar`.
SGL_DEVICE void tma_load_3d(void* dst, const CUtensorMap* map, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(map)),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(smem_u32(bar))
      : "memory");
}

SGL_DEVICE uint4 ld_shared_v4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

SGL_DEVICE void st_shared_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

// (a, b) rounded to nearest-even as one bf16x2, a in the low half.
SGL_DEVICE uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

SGL_DEVICE uint32_t ld_shared_u16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// Keeps the compiler from reusing or reading wgmma operand registers early.
SGL_DEVICE void fence_operand(uint32_t& r) {
  asm volatile("" : "+r"(r)::"memory");
}
SGL_DEVICE void fence_operand(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}

SGL_DEVICE void named_barrier_sync(uint32_t id, uint32_t threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// Shared-memory matrix descriptor for a K-major BF16 operand stored as rows of
// 128 bytes with the 128B swizzle (8-row core-matrix groups 1024 bytes apart).
SGL_DEVICE uint64_t smem_desc_sw128(uint32_t addr) {
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  desc |= static_cast<uint64_t>(1) << 16;          // leading byte offset (unused for swizzled K-major)
  desc |= static_cast<uint64_t>(1024 >> 4) << 32;  // stride byte offset
  desc |= static_cast<uint64_t>(1) << 62;          // 128B swizzle
  return desc;
}

// The same descriptor from its low word: the high word is constant, so
// offsetting a descriptor is one 32-bit add.
SGL_DEVICE uint64_t smem_desc_sw128_lo(uint32_t lo) {
  uint64_t desc;
  asm("mov.b64 %0, {%1, %2};" : "=l"(desc) : "r"(lo), "r"(0x40000040u));
  return desc;
}

SGL_DEVICE uint32_t smem_desc_sw128_lo_of(uint32_t addr) {
  return ((addr & 0x3FFFF) >> 4) | (1u << 16);
}

// An opaque copy: ptxas cannot rematerialize it from its inputs.
SGL_DEVICE uint32_t opaque(uint32_t x) {
  asm volatile("" : "+r"(x));
  return x;
}

// Two 8x8 b16 matrices from shared memory (rows addressed by lanes 0-15).
SGL_DEVICE void ldmatrix_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// mma.sync m16n8k16, D(f32) += A(bf16) * B(bf16): one warp, registers only.
SGL_DEVICE void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// wgmma m64nNk16, D(f32) += A(bf16, registers) * B(bf16, shared memory, K-major); width 8 uses mma.sync.
template <int N>
struct WgmmaRS;

template <>
struct WgmmaRS<16> {
  SGL_DEVICE static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t desc_b, uint32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7"
        "}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
  }
};

template <>
struct WgmmaRS<32> {
  SGL_DEVICE static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t desc_b, uint32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
  }
};

template <>
struct WgmmaRS<64> {
  SGL_DEVICE static void mma(float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b, uint32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
  }
};

template <>
struct WgmmaRS<128> {
  SGL_DEVICE static void mma(float (&d)[64], const uint32_t (&a)[4], uint64_t desc_b, uint32_t scale_d) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
  }
};

// ---- NVFP4 fragment dequantization ----
// K order inside each 64-deep stage ("KPERM"). Lane t (= lane % 4) of an m16n8k16 fragment holds, in k16 step
// kk, logical k 16 kk + 8 h + 2 t + e (h, e in {0, 1}); the repack stores there physical k 16 t + 4 kk + 2 h + e.
// So over a stage a lane touches only 16-block t: one block scale per fragment row covers its 4 k16 steps, and
// its B operand is 16 consecutive activations (stored in the same order, see kperm_physical). Scale reuse by
// permuting K follows alygg77's and vjeux's Muse kernels (Apache-2.0).
SGL_DEVICE int kperm_physical(int l) {  // logical position -> physical k, within a stage
  return ((l >> 1) & 3) * 16 + (l >> 4) * 4 + ((l >> 3) & 1) * 2 + (l & 1);
}
SGL_DEVICE int kperm_logical(int k) {  // physical k -> logical position, within a stage
  return ((k >> 2) & 3) * 16 + ((k >> 1) & 1) * 8 + (k >> 4) * 2 + (k & 1);
}

// `q` holds this thread's 8 E2M1 codes of one k16 step; code i (row g + 8 (i & 1), logical k 2 (lane % 4) +
// 8 ((i >> 1) & 1) + (i >> 2)) goes to BF16 lane i / 4 of A register i % 4. The repack permutes the 32 bits so that
// one or two shifts and a mask put each code's sign on lane bit 15 and its other bits on 8..6: the BF16 pattern of
// e2m1 * 2^-126 (Marlin's placement). The pre-permuted layout follows, and the decode in dequant_k16 is adapted
// from, vjeux's and alygg77's Muse kernels (Apache-2.0).
constexpr uint32_t kCodeMask = 0x81C081C0u;

// A lane's block scales of one stage: e5m3 codes of rows g (byte 0) and g + 8 (byte 1), each broadcast to both
// BF16 lanes as scale * 2^118. `k16` is 16 but opaque to ptxas, so the widening is an IMAD on the FMA pipe, not a
// LEA on the saturated ALU pipe (adapted from vjeux's Muse kernels, Apache-2.0).
SGL_DEVICE void stage_scales(uint32_t s, uint32_t k16, uint32_t& s_lo, uint32_t& s_hi) {
  constexpr uint32_t kBias2 = kScaleExpBias | (kScaleExpBias << 16);
  s_lo = __byte_perm(s, 0, 0x4040) * k16 + kBias2;
  s_hi = __byte_perm(s, 0, 0x4141) * k16 + kBias2;
}

SGL_DEVICE void dequant_k16(uint32_t q, uint32_t s_lo, uint32_t s_hi, uint32_t (&a)[4]) {
  const uint32_t v0 = q & kCodeMask;
  const uint32_t v1 = (q * 16u) & kCodeMask;
  const uint32_t v2 = __funnelshift_l(q, q, 10) & kCodeMask;
  const uint32_t v3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  auto mul = [](uint32_t x, uint32_t y) -> uint32_t {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&x), *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<uint32_t*>(&r);
  };
  a[0] = mul(v0, s_lo);
  a[1] = mul(v1, s_hi);
  a[2] = mul(v2, s_lo);
  a[3] = mul(v3, s_hi);
}

// ---- Routing: local expert per slot, expert-sorted (stable) route rows, tiles. ----
constexpr int kRouteThreads = 1024;
constexpr int kRouteWarps = kRouteThreads / 32;

struct RouteParams {
  const int32_t* __restrict__ topk_ids;   // [T * topk] global expert ids
  const int32_t* __restrict__ num_valid;  // [1] real token count: later rows route nowhere, or null
  const int32_t* __restrict__ expert_map;  // [num_global] global -> local (-1 if remote), or null
  int32_t num_slots;
  int32_t topk;
  int32_t num_global;
  int32_t local_start;  // used when expert_map is null
  int32_t num_local;
  int32_t block_n;   // rows per tile (each expert's last tile holds the remainder)
  // Per-expert split (wide_n > 0): an expert with at least hot_rows routes
  // fills wide_n-row tiles of a second list while more than wide_min_rows of
  // its routes remain; all other routes go to block_n-row tiles of the first.
  // With auto_plan the router prices all-first, all-wide and the split at a
  // few wide_min_rows values (kSplitMinRows) and emits the cheapest
  // (route_plan_cost).
  int32_t wide_n;
  int32_t wide_min_rows;
  int32_t hot_rows;
  int32_t auto_plan;
  int32_t wide_grid;      // CTAs of a wide launch
  int32_t wide_units[2];  // work items per wide tile: GEMM1, GEMM2
  int32_t* __restrict__ slot_row;     // [T * topk] route row of each slot, -1 if not local
  int32_t* __restrict__ route_token;  // [T * topk] token of each route row
  Tile* __restrict__ tiles;           // [max_tiles]
  Tile* __restrict__ wide_tiles;      // [max_wide_tiles] (wide_n > 0)
  int32_t* __restrict__ num_tiles;    // [1], or [2] with wide_n > 0: tiles, wide tiles
  int32_t* __restrict__ sync;         // [sync_len] zeroed here (stream kernel queue and counters), or null
  int32_t sync_len;
  // Multi-CTA routing: slots per CTA, [CTA][num_local] route counts (then each CTA's first row per expert).
  int32_t seg_slots;
  int32_t* __restrict__ block_counts;
};

// Routing is one CTA (kRouteWhole) or, for many slots, per-CTA counts, one scan CTA and per-CTA row assignment.
// Both give every route the same row: per expert, routes in slot order.
constexpr int kRouteWhole = 0, kRouteCount = 1, kRouteAssign = 2;

SGL_DEVICE int32_t local_expert_of(const RouteParams& p, int32_t id) {
  if (id < 0 || id >= p.num_global) return -1;
  if (p.expert_map != nullptr) return p.expert_map[id];
  // (id - local_start) mod num_global: the local range may wrap around.
  int32_t e = id - p.local_start;
  if (e < 0) e += p.num_global;
  return e < p.num_local ? e : -1;
}

// Narrowest stream-kernel token-tile width that holds `rows` routes.
SGL_DEVICE int32_t stream_width(int32_t rows) {
  return rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
}

// Exclusive scan of one value per thread over the whole CTA; returns the total.
SGL_DEVICE int32_t block_exclusive_scan(int32_t v, int32_t& excl, int32_t* warp_sums) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int32_t n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  if (lane == 31) warp_sums[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int32_t w = lane < kRouteWarps ? warp_sums[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t n = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += n;
    }
    warp_sums[lane] = w;  // inclusive
  }
  __syncthreads();
  const int32_t warp_base = warp > 0 ? warp_sums[warp - 1] : 0;
  excl = warp_base + incl - v;
  const int32_t total = warp_sums[kRouteWarps - 1];
  __syncthreads();
  return total;
}

// Cost of a tile plan in 0.1 us of H200 time for both GEMMs (see SPLIT_MIN_ROUTES in the ops module): stream
// tiles by width with a floor per launch, wide launches by whole rounds of items, plus one boundary for both.
constexpr int32_t kCostStreamFloor = 450;
constexpr int32_t kCostWideItem = 390, kCostBothKernels = 200;

SGL_DEVICE int32_t stream_tile_cost(int32_t rows) {  // one tile of up to 8 / 16 / 32 / 64 routes
  return rows <= 8 ? 65 : rows <= 16 ? 71 : rows <= 32 ? 79 : 90;
}
SGL_DEVICE int32_t stream_tiles_cost(int32_t rows, int32_t block_n) {
  const int32_t full = rows / block_n, rem = rows - full * block_n;
  return full * stream_tile_cost(block_n) + (rem == 0 ? 0 : stream_tile_cost(rem));
}
SGL_DEVICE int32_t route_plan_cost(const RouteParams& p, int32_t stream_cost, int32_t wide_tiles) {
  const int32_t rounds = (wide_tiles * p.wide_units[0] + p.wide_grid - 1) / p.wide_grid +
                         (wide_tiles * p.wide_units[1] + p.wide_grid - 1) / p.wide_grid;
  const int32_t both = stream_cost != 0 && wide_tiles != 0 ? kCostBothKernels : 0;
  return (stream_cost == 0 ? 0 : max(kCostStreamFloor, stream_cost)) + rounds * kCostWideItem + both;
}

// Rows and tiles of each expert from its route total (CTA-wide scans); every thread calls it with its expert e
// (or e >= E) and gets e's first row. `carry`: rows, tiles and wide tiles of the experts before e0. An expert's
// wide tiles cover its first rows, the other tiles the rest.
SGL_DEVICE int32_t emit_expert_tiles(
    const RouteParams& p, int e, int e0, int32_t total, int32_t* warp_sums, int32_t* carry) {
  const int E = p.num_local;
  if (e0 == 0 && threadIdx.x == 0) carry[0] = carry[1] = carry[2] = 0;
  __syncthreads();
  int32_t nwide = 0;
  if (p.wide_n > 0 && total >= p.hot_rows) {
    nwide = total / p.wide_n;
    if (total - nwide * p.wide_n > p.wide_min_rows) ++nwide;
  }
  if (p.wide_n > 0 && p.auto_plan) {
    // Price all stream tiles, all wide tiles, and the per-expert split at each
    // kSplitMinRows threshold m (wide tiles while more than m of an expert's
    // routes remain); emit the cheapest. The same sums on every thread (over
    // the experts of this pass), so the whole CTA picks one plan; ties go to
    // the earlier plan.
    constexpr int32_t kSplitMinRows[] = {64, 96};
    int32_t unused;
    const int32_t all_wide = (total + p.wide_n - 1) / p.wide_n;
    int32_t best = route_plan_cost(p, block_exclusive_scan(stream_tiles_cost(total, p.block_n), unused, warp_sums), 0);
    nwide = 0;
    const int32_t b = route_plan_cost(p, 0, block_exclusive_scan(all_wide, unused, warp_sums));
    if (b < best) best = b, nwide = all_wide;
    for (const int32_t m : kSplitMinRows) {
      const int32_t n = total > m ? total / p.wide_n + (total % p.wide_n > m) : 0;
      const int32_t c = route_plan_cost(
          p, block_exclusive_scan(stream_tiles_cost(total - min(total, n * p.wide_n), p.block_n), unused, warp_sums),
          block_exclusive_scan(n, unused, warp_sums));
      if (c < best) best = c, nwide = n;
    }
  }
  const int32_t wide_rows = min(total, nwide * p.wide_n);
  int32_t row_off, tile_off, wide_off = 0, wide_sum = 0;
  const int32_t ntiles = (total - wide_rows + p.block_n - 1) / p.block_n;
  const int32_t row_sum = block_exclusive_scan(total, row_off, warp_sums);
  const int32_t tile_sum = block_exclusive_scan(ntiles, tile_off, warp_sums);
  if (p.wide_n > 0) wide_sum = block_exclusive_scan(nwide, wide_off, warp_sums);
  row_off += carry[0];
  tile_off += carry[1];
  wide_off += carry[2];
  if (e < E) {
    for (int i = 0; i < nwide; ++i) {
      const int32_t start = i * p.wide_n;
      const int32_t rows = min(p.wide_n, total - start);
      p.wide_tiles[wide_off + i] = Tile{e, row_off + start, rows, wide_off, nwide, p.wide_n, {0, 0}};
    }
    for (int i = 0; i < ntiles; ++i) {
      const int32_t start = wide_rows + i * p.block_n;
      const int32_t rows = min(p.block_n, total - start);
      p.tiles[tile_off + i] = Tile{e, row_off + start, rows, tile_off, ntiles, stream_width(rows), {0, 0}};
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    carry[0] += row_sum;
    carry[1] += tile_sum;
    carry[2] += wide_sum;
    if (e0 + kRouteThreads >= E) {
      p.num_tiles[0] = carry[1];
      if (p.wide_n > 0) p.num_tiles[1] = carry[2];
    }
  }
  __syncthreads();
  return row_off;
}

// One CTA: each expert's first row per CTA from the per-CTA counts, and the tiles.
__global__ void __launch_bounds__(kRouteThreads, 1) route_scan_kernel(const RouteParams __grid_constant__ p) {
  __shared__ int32_t warp_sums[kRouteWarps];
  __shared__ int32_t carry[3];
  const int E = p.num_local;
  const int blocks = (p.num_slots + p.seg_slots - 1) / p.seg_slots;
  pdl_entry();
  for (int i = threadIdx.x; i < p.sync_len; i += kRouteThreads) p.sync[i] = 0;
  for (int e0 = 0; e0 < E; e0 += kRouteThreads) {
    const int e = e0 + threadIdx.x;
    int32_t total = 0;
    if (e < E) {
      for (int b = 0; b < blocks; ++b) total += p.block_counts[b * E + e];
    }
    const int32_t row_off = emit_expert_tiles(p, e, e0, total, warp_sums, carry);
    if (e < E) {
      int32_t running = row_off;
      for (int b = 0; b < blocks; ++b) {
        const int32_t c = p.block_counts[b * E + e];
        p.block_counts[b * E + e] = running;
        running += c;
      }
    }
  }
}


// Dynamic shared memory: counts[kRouteWarps][num_local] (per-warp running offsets).
template <int kMode>
__global__ void __launch_bounds__(kRouteThreads, 1) route_kernel(const RouteParams __grid_constant__ p) {
  extern __shared__ int32_t counts[];
  __shared__ int32_t warp_sums[kRouteWarps];
  __shared__ int32_t carry[3];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int E = p.num_local;
  for (int i = threadIdx.x; i < kRouteWarps * E; i += kRouteThreads) counts[i] = 0;
  pdl_entry();
  // Slots of the rows past the real token count (CUDA-graph bucket padding).
  const int valid_slots = p.num_valid == nullptr ? p.num_slots : min(p.num_slots, max(*p.num_valid, 0) * p.topk);
  if constexpr (kMode == kRouteWhole) {
    for (int i = threadIdx.x; i < p.sync_len; i += kRouteThreads) p.sync[i] = 0;
  }
  __syncthreads();

  // This CTA's slots; each warp owns one contiguous segment, walked 32 at a time.
  const int cta_begin = kMode == kRouteWhole ? 0 : min(static_cast<int>(blockIdx.x) * p.seg_slots, p.num_slots);
  const int cta_end = kMode == kRouteWhole ? p.num_slots : min(cta_begin + p.seg_slots, p.num_slots);
  const int seg = (cta_end - cta_begin + kRouteWarps - 1) / kRouteWarps;
  const int seg_begin = min(cta_begin + warp * seg, cta_end);
  const int seg_end = min(seg_begin + seg, cta_end);
  int32_t* my = counts + warp * E;

  // Each lane loads kBatch ids ahead (one global-load latency per kBatch * 32 slots).
  constexpr int kBatch = 8;
  auto load_batch = [&](int base, int32_t (&e)[kBatch]) {
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int slot = base + j * 32 + lane;
      e[j] = slot < seg_end && slot < valid_slots ? local_expert_of(p, p.topk_ids[slot]) : -1;
    }
  };

  // Pass 1: per-warp, per-expert route counts.
  for (int base = seg_begin; base < seg_end; base += kBatch * 32) {
    int32_t ebatch[kBatch];
    load_batch(base, ebatch);
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int32_t e = ebatch[j];
      const uint32_t peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(peers) - 1) my[e] += __popc(peers);
      __syncwarp();
    }
  }
  __syncthreads();

  // Per expert: the per-warp counts become running offsets from the expert's first row in this CTA's slots.
  for (int e0 = 0; e0 < E; e0 += kRouteThreads) {
    const int e = e0 + threadIdx.x;
    int32_t total = 0;
    if (e < E) {
      for (int w = 0; w < kRouteWarps; ++w) {
        const int32_t c = counts[w * E + e];
        counts[w * E + e] = total;
        total += c;
      }
    }
    if constexpr (kMode == kRouteCount) {
      if (e < E) p.block_counts[blockIdx.x * E + e] = total;
      continue;
    }
    int32_t row_off;
    if constexpr (kMode == kRouteWhole) {
      row_off = emit_expert_tiles(p, e, e0, total, warp_sums, carry);
    } else {
      row_off = e < E ? p.block_counts[blockIdx.x * E + e] : 0;
    }
    if (e < E) {
      for (int w = 0; w < kRouteWarps; ++w) counts[w * E + e] += row_off;
    }
  }
  if constexpr (kMode == kRouteCount) return;
  __syncthreads();

  // Pass 2: same walk; each route takes the next row of its expert, in slot order.
  const unsigned lane_lt = (1u << lane) - 1u;
  for (int base = seg_begin; base < seg_end; base += kBatch * 32) {
    int32_t ebatch[kBatch];
    load_batch(base, ebatch);
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int slot = base + j * 32 + lane;
      const int32_t e = ebatch[j];
      const uint32_t peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int32_t row = my[e] + __popc(peers & lane_lt);
        p.slot_row[slot] = row;
        p.route_token[row] = slot / p.topk;
      } else if (slot < seg_end) {
        p.slot_row[slot] = -1;
      }
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) my[e] += __popc(peers);
      __syncwarp();
    }
  }
}

// ---- Phased passes (SP prefill overlap): the wide tiles as three lists, in one launch. ----
// Tile i of the expert-ordered list runs early when its tokens are all < split[0], late when all are >= split[1], else
// mixed. A wide launch runs rounds of `grid` items (`units` per tile) and a partial round costs a whole one, so the first
// tiles of the early and late sets past their whole rounds run mixed too. lists[1 + ph * n + j]: tile j of phase ph, in
// list order (an expert's tiles stay adjacent), first / count rebased to that list; sizes[ph]: its tiles.
constexpr int kPhaseMaxTiles = 2048;

struct PhaseParams {
  const Tile* __restrict__ tiles;          // [n]
  const int32_t* __restrict__ num_tiles;   // [1] valid tiles
  const int32_t* __restrict__ route_token;
  Tile* __restrict__ lists;                // [4 * n + 1]
  int32_t* __restrict__ sizes;             // [4]
  int32_t n, split[2], units, grid;
};

__global__ void __launch_bounds__(kRouteThreads, 1) phase_tiles_kernel(const PhaseParams __grid_constant__ p) {
  __shared__ int8_t phase[2][kPhaseMaxTiles];
  __shared__ int16_t expert[kPhaseMaxTiles];
  pdl_entry();
  const int nw = min(*p.num_tiles, p.n);
  for (int i = threadIdx.x; i < nw; i += kRouteThreads) {
    const Tile t = p.tiles[i];
    phase[0][i] = (p.route_token[t.row_start + t.rows - 1] >= p.split[0]) + (p.route_token[t.row_start] >= p.split[1]);
    expert[i] = static_cast<int16_t>(t.expert);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nw; i += kRouteThreads) {
    const int ph = phase[0][i];
    int rank = 0, total = 0;
    for (int j = 0; j < nw; ++j) {
      const int same = phase[0][j] == ph;
      total += same, rank += same & (j <= i);
    }
    phase[1][i] = rank <= (total * p.units % p.grid + p.units - 1) / p.units ? 1 : ph;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nw; i += kRouteThreads) {
    const int ph = phase[1][i], e = expert[i];
    Tile t = p.tiles[i];
    int rank = 0;
    t.first = 0, t.count = 0;
    for (int j = 0; j < nw; ++j) {
      const int same = phase[1][j] == ph;
      rank += same & (j <= i), t.first += same & (expert[j] < e), t.count += same & (expert[j] == e);
    }
    p.lists[ph * p.n + rank] = t;
  }
  if (threadIdx.x < 4) {
    int size = threadIdx.x == 3 ? p.n - nw : 0;
    for (int j = 0; j < nw; ++j) size += phase[1][j] == threadIdx.x;
    p.sizes[threadIdx.x] = size;
  }
}

// xg[slot_row[t * topk + k]] = x[t], K-permuted within every stage, or with a pre-norm weight
// bf16(x * rsqrt(mean(x^2) + eps) * w) (FP32, fixed-order sum, rounded once). One CTA per token, two threads per
// stage: thread (stage, half) loads the stage's 16-byte pieces of parity `half` and writes 64 bytes.
constexpr int kGatherMaxThreads = 256;  // 2 per stage (K <= 8192)

__global__ void __launch_bounds__(kGatherMaxThreads) gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ slot_row,
    __nv_bfloat16* __restrict__ xg,
    const __nv_bfloat16* __restrict__ norm_w,  // [K] or null
    float eps,
    int32_t topk,
    int32_t K) {
  __shared__ float warp_ss[kGatherMaxThreads / 32];
  __shared__ int32_t rows[32];
  pdl_entry();
  const int t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int stage = threadIdx.x / 2, half = threadIdx.x % 2;
  const bool active = stage * kBlockK < K;
  if (threadIdx.x < topk) rows[threadIdx.x] = slot_row[static_cast<size_t>(t) * topk + threadIdx.x];
  uint32_t in[16];  // pieces 2 i + half of the stage: physical pairs 8 i + 4 half .. + 3
#pragma unroll
  for (int j = 0; j < 16; ++j) in[j] = 0;
  const size_t base = static_cast<size_t>(stage) * kBlockK;
  if (active) {
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * K + base);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 q = src[2 * i + half];
      in[4 * i] = q.x, in[4 * i + 1] = q.y, in[4 * i + 2] = q.z, in[4 * i + 3] = q.w;
    }
  }
  if (norm_w != nullptr) {
    auto lo = [](uint32_t u) { return __uint_as_float(u << 16); };
    auto hi = [](uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); };
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) ss += lo(in[j]) * lo(in[j]) + hi(in[j]) * hi(in[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int wi = 0; wi < static_cast<int>(blockDim.x / 32); ++wi) total += warp_ss[wi];
    const float rstd = rsqrtf(total / static_cast<float>(K) + eps);
    if (active) {
      const uint4* wsrc = reinterpret_cast<const uint4*>(norm_w + base);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 q = wsrc[2 * i + half];
        const uint32_t wq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint32_t xv = in[4 * i + c];
          const __nv_bfloat162 r = __floats2bfloat162_rn(lo(xv) * rstd * lo(wq[c]), hi(xv) * rstd * hi(wq[c]));
          in[4 * i + c] = *reinterpret_cast<const uint32_t*>(&r);
        }
      }
    }
  } else {
    __syncthreads();  // rows[]
  }
  if (!active) return;
  // Logical pair 16 half + jj is physical pair 8 (jj % 4) + 4 half + 2 (jj / 8) + (jj / 4) % 2.
#define NVFP4_KP(jj) in[4 * ((jj) % 4) + 2 * ((jj) / 8) + ((jj) / 4) % 2]
  for (int k = 0; k < topk; ++k) {
    const int32_t row = rows[k];
    if (row < 0) continue;
    uint4* dst = reinterpret_cast<uint4*>(xg + static_cast<size_t>(row) * K + base) + 4 * half;
#pragma unroll
    for (int v = 0; v < 4; ++v) dst[v] = make_uint4(NVFP4_KP(4 * v), NVFP4_KP(4 * v + 1), NVFP4_KP(4 * v + 2), NVFP4_KP(4 * v + 3));
  }
#undef NVFP4_KP
}

// ---------------------------------------------------------------------------
// Grouped GEMM
// ---------------------------------------------------------------------------
struct GemmParams {
  // Activations [R, K] bf16 (GEMM1: gathered x; GEMM2: inter), boxes of
  // kBlockN rows x 64 columns with the 128B swizzle.
  CUtensorMap act_map;
  // The repacked codes / scales as [strip][stage][fragment bytes] (uint32
  // elements), boxes of one 128-row tile x kChunksPerSlot stages.
  CUtensorMap code_map;
  CUtensorMap scale_map;
  const uint8_t* __restrict__ codes;      // [E][n_rows * K / 2], repacked
  const uint8_t* __restrict__ scales;     // [E][n_rows * K / 16], repacked e5m3
  const float* __restrict__ global_scale;  // GEMM1: [E, 2] (gate, up); GEMM2: [E]
  __nv_bfloat16* __restrict__ out;        // GEMM1: inter [R, n_rows / 2]; GEMM2: y [R, n_rows]
  const Tile* __restrict__ tiles;
  const int32_t* __restrict__ num_tiles;
  int32_t K;
  int32_t n_rows;
};

// kTiles: 128-row weight tiles per work item; with 2, every activation byte
// brought to shared memory serves 256 weight rows.
template <int kBlockN, int kTiles, bool kGated>
struct GemmConfig {
  // 64-deep K chunks per pipeline slot (contiguous in the repacked layout: one
  // copy per tensor); narrow tiles move bigger slots per barrier handshake.
  static constexpr int kChunksPerSlot = kBlockN <= 32 ? 4 : (kBlockN <= 64 ? 2 : 1);
  static constexpr int kActChunkBytes = kBlockN * kBlockK * 2;
  static constexpr int kActBytes = kChunksPerSlot * kActChunkBytes;
  static constexpr int kCodeBytes = kTiles * kChunksPerSlot * kCodeBytesPerStage;
  static constexpr int kScaleBytes = kTiles * kChunksPerSlot * kScaleBytesPerStage;
  // The swizzled activation tiles must start on 1024-byte boundaries.
  static constexpr int kSlotBytes = (kActBytes + kCodeBytes + kScaleBytes + 1023) / 1024 * 1024;
  static constexpr int kReserved = 1024 /* alignment slack */ + 512 /* barriers */;
  // The epilogue's staging tile: the item's output columns (kTiles * 128 weight
  // rows, or half as many gate/up pairs) for kBlockN / 2 token pairs, bf16x2.
  static constexpr int kStageCols = kTiles * (kGated ? kBlockM / 2 : kBlockM);
  static constexpr int kStageRowBytes = kStageCols * 2;  // one token row
  static constexpr int kStageBytes = kBlockN * kStageRowBytes;
  static constexpr int kSlotsRaw = (kSmemBudget - kReserved - kStageBytes) / kSlotBytes;
  static constexpr int kSlots = kSlotsRaw > 16 ? 16 : kSlotsRaw;
  static constexpr int kSmemBytes = kSlots * kSlotBytes + kReserved + kStageBytes;
  static_assert(kSlots >= 3, "not enough shared memory for the pipeline");
};

// item -> (tile, n-tile), n-tile-major per expert, so concurrent CTAs share
// each weight tile across the expert's token tiles (one HBM read per tile).
SGL_DEVICE void decode_item(const GemmParams& p, int item, int n_tiles_w, Tile& tile, int& nt) {
  // Items [first * n_tiles_w, (first + count) * n_tiles_w) belong to one expert,
  // so item / n_tiles_w lands on one of its tiles.
  const Tile probe = p.tiles[item / n_tiles_w];
  const int local = item - probe.first * n_tiles_w;
  nt = local / probe.count;
  tile = p.tiles[probe.first + local % probe.count];
}

template <int kBlockN, bool kGated, int kTiles>
__global__ void __launch_bounds__(kNumThreads, 1) grouped_gemm_kernel(const GemmParams __grid_constant__ p) {
  using Cfg = GemmConfig<kBlockN, kTiles, kGated>;
  constexpr int kSlots = Cfg::kSlots;
  constexpr int kSub = Cfg::kChunksPerSlot;
  constexpr int kAcc = kBlockN / 2;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* slots = smem;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem + kSlots * Cfg::kSlotBytes);
  uint64_t* empty_bar = full_bar + kSlots;
  // The epilogue's staging tile and its handshake: the consumers fill it
  // (stage_full), the publisher warp copies it out (stage_free).
  uint64_t* stage_full = empty_bar + kSlots;
  uint64_t* stage_free = stage_full + 1;
  const uint32_t stage = smem_u32(smem + kSlots * Cfg::kSlotBytes + 512);

  const int K = p.K;
  const int k_chunks = K / kBlockK;
  const int n_tiles_w = p.n_rows / (kBlockM * kTiles);  // weight units (kTiles tiles) per expert
  const int strips_per_expert = p.n_rows / kStripRows;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kSlots; ++s) {
      mbar_init(&full_bar[s], 1);   // the producer's expect_tx arrive
      mbar_init(&empty_bar[s], 8);  // lane 0 of each consumer warp
    }
    mbar_init(stage_full, 8);  // lane 0 of each consumer warp
    mbar_init(stage_free, 1);  // lane 0 of the publisher warp
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_entry();
  const int num_items = *p.num_tiles * n_tiles_w;

  const int warpgroup = threadIdx.x / 128;
  const int lane = threadIdx.x % 32;

  if (warpgroup == 0) {
    // ------------------------- producer and publisher ------------------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (threadIdx.x / 32 == 1) {
      // ------------------------------ publisher ------------------------------
      // Copies each staged tile to global memory while the consumers compute
      // the next item: per lane, 8 columns of a token pair become one 16-byte
      // store per token (whole cache lines per warp), for the tile's rows only.
      const int out_cols = kGated ? p.n_rows / 2 : p.n_rows;
      constexpr int kPieces = Cfg::kStageRowBytes / 16;  // 8-column pieces per token row
      uint32_t stage_phase = 0;
      for (int item = blockIdx.x; item < num_items; item += gridDim.x) {
        Tile tile;
        int nt;
        decode_item(p, item, n_tiles_w, tile, nt);
        mbar_wait(stage_full, stage_phase);
        uint8_t* dst = reinterpret_cast<uint8_t*>(p.out) +
                       (static_cast<size_t>(tile.row_start) * out_cols + static_cast<size_t>(nt) * Cfg::kStageCols) * 2;
        for (int i = lane; i < ((tile.rows + 1) / 2) * kPieces; i += 32) {
          const int m = i / kPieces, c = i % kPieces;  // token pair, piece
          const uint32_t src = stage + m * (2 * Cfg::kStageRowBytes) + c * 32;
          const uint4 a = ld_shared_v4(src), b = ld_shared_v4(src + 16);
          uint8_t* row = dst + static_cast<size_t>(2 * m) * out_cols * 2 + c * 16;
          *reinterpret_cast<uint4*>(row) = make_uint4(
              __byte_perm(a.x, a.y, 0x5410), __byte_perm(a.z, a.w, 0x5410), __byte_perm(b.x, b.y, 0x5410),
              __byte_perm(b.z, b.w, 0x5410));
          if (2 * m + 1 < tile.rows) {
            *reinterpret_cast<uint4*>(row + static_cast<size_t>(out_cols) * 2) = make_uint4(
                __byte_perm(a.x, a.y, 0x7632), __byte_perm(a.z, a.w, 0x7632), __byte_perm(b.x, b.y, 0x7632),
                __byte_perm(b.z, b.w, 0x7632));
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(stage_free);
        stage_phase ^= 1;
      }
      return;
    }
    if (threadIdx.x != 0) return;
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.act_map)) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.code_map)) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.scale_map)) : "memory");
    int slot = 0;
    uint32_t phase = 0;
    for (int item = blockIdx.x; item < num_items; item += gridDim.x) {
      Tile tile;
      int nt;
      decode_item(p, item, n_tiles_w, tile, nt);
      // The tile's 8 strips: one 3D box (strip, stage, fragment bytes) per tensor.
      const int strip0 = tile.expert * strips_per_expert + nt * kTiles * kStripsPerTile;
      for (int kc = 0; kc < k_chunks; kc += kSub) {
        mbar_wait(&empty_bar[slot], phase ^ 1);
        uint8_t* st = slots + slot * Cfg::kSlotBytes;
        uint8_t* st_codes = st + Cfg::kActBytes;
        uint8_t* st_scales = st_codes + Cfg::kCodeBytes;
        mbar_arrive_expect_tx(&full_bar[slot], Cfg::kActBytes + Cfg::kCodeBytes + Cfg::kScaleBytes);
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
          tma_load_3d(st_codes + t * kSub * kCodeBytesPerStage, &p.code_map, 0, kc, strip0 + t * kStripsPerTile,
                      &full_bar[slot]);
          tma_load_3d(st_scales + t * kSub * kScaleBytesPerStage, &p.scale_map, 0, kc, strip0 + t * kStripsPerTile,
                      &full_bar[slot]);
        }
        // Rows past the tile belong to the next expert (or lie past the end and
        // are zero-filled); their output columns are never stored.
#pragma unroll
        for (int c = 0; c < kSub; ++c) {
          tma_load_2d(st + c * Cfg::kActChunkBytes, &p.act_map, (kc + c) * kBlockK, tile.row_start, &full_bar[slot]);
        }
        if (++slot == kSlots) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    return;
  }

  // ------------------------------- consumers --------------------------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int w = warpgroup - 1;            // weight rows [64 w, 64 w + 64) of the tile
  const int q = (threadIdx.x / 32) % 4;   // warp within the warpgroup: rows 16 q .. 16 q + 15
  const int g = lane / 4, tq = lane % 4;  // fragment row g (and g + 8), token pair 2 tq
  // 64-row block h of this warpgroup: rows 64 (kTiles w + h) .. + 63 of the
  // item (tile kTiles w + h) / 2's strips 4 (.. % 2) .. + 3); warp q reads strip
  // 4 (kTiles w + h) + q of the item's kTiles * 8 strips (as the TMA boxes land).
  auto frag_strip = [&](int h) { return (w * kTiles + h) * 4 + q; };
  const uint32_t frag_base = smem_u32(slots) + Cfg::kActBytes + frag_strip(0) * kSub * kStripCodeBytesPerStage + lane * 16;
  const uint32_t scale_base =
      smem_u32(slots) + Cfg::kActBytes + Cfg::kCodeBytes + frag_strip(0) * kSub * kStripScaleBytesPerStage + lane * 2;
  constexpr uint32_t kHalfCode = 4 * kSub * kStripCodeBytesPerStage, kHalfScale = 4 * kSub * kStripScaleBytesPerStage;
  auto load_raw = [&](int slot, int c, uint4 (&codes)[kTiles], uint32_t (&sc)[kTiles]) {
#pragma unroll
    for (int h = 0; h < kTiles; ++h) {
      codes[h] = ld_shared_v4(frag_base + h * kHalfCode + slot * Cfg::kSlotBytes + c * kStripCodeBytesPerStage);
      sc[h] = ld_shared_u16(scale_base + h * kHalfScale + slot * Cfg::kSlotBytes + c * kStripScaleBytesPerStage);
    }
  };
  const uint32_t k16 = 16u + static_cast<uint32_t>(p.K >> 30);  // 16, opaque to ptxas

  int slot = 0;
  uint32_t phase = 0;
  uint32_t stage_phase = 0;

  for (int item = blockIdx.x; item < num_items; item += gridDim.x) {
    Tile tile;
    int nt;
    decode_item(p, item, n_tiles_w, tile, nt);

    float acc[kTiles][kAcc];
#pragma unroll
    for (int h = 0; h < kTiles; ++h)
#pragma unroll
      for (int i = 0; i < kAcc; ++i) acc[h][i] = 0.0f;
    uint32_t frag[2][kTiles][4][4];
    auto fence_acc = [&] {
#pragma unroll
      for (int h = 0; h < kTiles; ++h)
#pragma unroll
        for (int i = 0; i < kAcc; ++i) fence_operand(acc[h][i]);
    };

    // Fragments are read one chunk ahead so the shared-memory latency overlaps
    // the current chunk's dequant.
    uint4 codes[kTiles];
    uint32_t sc[kTiles];
    mbar_wait(&full_bar[slot], phase);
    load_raw(slot, 0, codes, sc);
    int sub = 0;
    int prev_slot = slot;

    // One K chunk: fetch the next chunk's fragments, dequantize this one's,
    // issue its wgmmas as one group, retire the previous chunk's group (and
    // free its slot after the slot's last chunk).
    auto run_chunk = [&](auto buf_tag, int kc) {
      constexpr int buf = decltype(buf_tag)::value;
      int next_slot = slot, next_sub = sub + 1;
      uint32_t next_phase = phase;
      if (next_sub == kSub) {
        next_sub = 0;
        if (++next_slot == kSlots) {
          next_slot = 0;
          next_phase ^= 1;
        }
      }
      uint4 next_codes[kTiles];
      uint32_t next_sc[kTiles];
#pragma unroll
      for (int h = 0; h < kTiles; ++h) next_codes[h] = codes[h], next_sc[h] = sc[h];
      if (kc + 1 < k_chunks) {
        if (next_sub == 0) mbar_wait(&full_bar[next_slot], next_phase);
        load_raw(next_slot, next_sub, next_codes, next_sc);
      }
#pragma unroll
      for (int h = 0; h < kTiles; ++h) {
        uint32_t s_lo, s_hi;
        stage_scales(sc[h], k16, s_lo, s_hi);
        dequant_k16(codes[h].x, s_lo, s_hi, frag[buf][h][0]);
        dequant_k16(codes[h].y, s_lo, s_hi, frag[buf][h][1]);
        dequant_k16(codes[h].z, s_lo, s_hi, frag[buf][h][2]);
        dequant_k16(codes[h].w, s_lo, s_hi, frag[buf][h][3]);
      }
      fence_acc();
      wgmma_fence();
      const uint32_t act_addr = smem_u32(slots + slot * Cfg::kSlotBytes + sub * Cfg::kActChunkBytes);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int h = 0; h < kTiles; ++h) {
          WgmmaRS<kBlockN>::mma(acc[h], frag[buf][h][kk], smem_desc_sw128(act_addr + kk * 32), 1u);
        }
      }
      wgmma_commit();
      fence_acc();
      wgmma_wait<1>();
      // The previous chunk's group (it read frag[buf ^ 1]) has completed.
#pragma unroll
      for (int h = 0; h < kTiles; ++h)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int j = 0; j < 4; ++j) fence_operand(frag[buf ^ 1][h][kk][j]);
      if (kc > 0 && sub == 0 && lane == 0) mbar_arrive(&empty_bar[prev_slot]);
      prev_slot = slot;
      slot = next_slot;
      sub = next_sub;
      phase = next_phase;
#pragma unroll
      for (int h = 0; h < kTiles; ++h) codes[h] = next_codes[h], sc[h] = next_sc[h];
    };

    for (int kc = 0; kc < k_chunks; kc += 2) {
      run_chunk(std::integral_constant<int, 0>{}, kc);
      run_chunk(std::integral_constant<int, 1>{}, kc + 1);
    }
    wgmma_wait<0>();
    fence_acc();
    if (lane == 0) mbar_arrive(&empty_bar[prev_slot]);

    // ------------------------------- epilogue -------------------------------
    // acc[h][4 i + h']     : fragment row g,     token 8 i + 2 tq + h'
    // acc[h][4 i + 2 + h'] : fragment row g + 8, token 8 i + 2 tq + h'
    // Outputs go to the staging tile, [token pair][column] bf16x2: one rounding
    // and one shared store per pair, unconditionally; the publisher warp writes
    // the rows out during the next item. (Staging for a publisher warp follows
    // adamleex's prefill MoE kernel, Apache-2.0.)
    if (item != static_cast<int>(blockIdx.x)) mbar_wait(stage_free, stage_phase ^ 1);  // the previous tile is out
#pragma unroll
    for (int h = 0; h < kTiles; ++h) {
      // First physical weight row of this 64-row block within the expert.
      const int block_row = nt * kTiles * kBlockM + (w * kTiles + h) * 64;
      if constexpr (kGated) {
        // Rows g / g + 8 of each 16-row group are gate / up of the same column j.
        const int j = block_row / 2 + q * 8 + g;
        // Stored K-permuted: the intermediate is GEMM2's activation operand.
        const int j_pos = (j & ~(kBlockK - 1)) + kperm_logical(j & (kBlockK - 1));
        const float gate_scale = p.global_scale[2 * tile.expert] * kDequantCompensation;
        const float up_scale = p.global_scale[2 * tile.expert + 1] * kDequantCompensation;
        // Token pair 4 i + tq (tokens 8 i + 2 tq and + 1) of column j_pos.
        const uint32_t dst = stage + (tq * Cfg::kStageCols + (j_pos - nt * Cfg::kStageCols)) * 4;
#pragma unroll
        for (int i = 0; i < kBlockN / 8; ++i) {
          float act[2];
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float gate = acc[h][4 * i + hh] * gate_scale;
            const float up = acc[h][4 * i + 2 + hh] * up_scale;
            act[hh] = swiglu(gate, up);
          }
          st_shared_u32(dst + i * (4 * Cfg::kStageCols * 4), pack_bf16x2(act[0], act[1]));
        }
      } else {
        const int row = block_row + q * 16 + g;
        const float scale = p.global_scale[tile.expert] * kDequantCompensation;
        // Token pair 4 i + tq of columns row (fragment row g) and row + 8 (g + 8).
        const uint32_t dst = stage + (tq * Cfg::kStageCols + (row - nt * Cfg::kStageCols)) * 4;
#pragma unroll
        for (int i = 0; i < kBlockN / 8; ++i) {
          const uint32_t d = dst + i * (4 * Cfg::kStageCols * 4);
          st_shared_u32(d, pack_bf16x2(acc[h][4 * i] * scale, acc[h][4 * i + 1] * scale));
          st_shared_u32(d + 32, pack_bf16x2(acc[h][4 * i + 2] * scale, acc[h][4 * i + 3] * scale));
        }
      }
    }
    if (lane == 0) mbar_arrive(stage_full);  // this warp's part of the tile is staged
    stage_phase ^= 1;
  }
}

// ---------------------------------------------------------------------------
// Stream GEMM: the weight-streaming kernel for narrow token tiles (<= 64 routes)
// ---------------------------------------------------------------------------
// Same layout, numerics and output as grouped_gemm_kernel, for memory-bound narrow token tiles: four consumer
// warpgroups share each activation chunk across a unit of two 128-row weight tiles, and every token tile runs at
// its own width (8 to 64). One barrier wait per slot, wgmma descriptors advanced by constant offsets and a k16
// fragment's two block scales decoded into one bf16x2 follow the WGS kernel of vjeux's Muse kernels (Apache-2.0).
constexpr int kStreamUnitTiles = 2;  // 128-row weight tiles per unit, two warpgroups each
constexpr int kStreamConsumerWarps = 8 * kStreamUnitTiles;
constexpr int kStreamThreads = 32 * (kStreamConsumerWarps + 1);
constexpr int kStreamWidths = 4;  // token-tile widths 8, 16, 32, 64

// One GEMM of the fused launch.
struct StreamSide {
  CUtensorMap act_map[kStreamWidths];  // activations [R, K], boxes of (8 << i) rows x 64 columns, 128B swizzle
  CUtensorMap code_map;   // repacked weights, boxes of one 128-row tile x kSub stages
  CUtensorMap scale_map;
  const uint8_t* __restrict__ codes;      // [E][n_rows * K / 2], repacked
  const uint8_t* __restrict__ scales;     // [E][n_rows * K / 16], repacked e5m3
  const float* __restrict__ global_scale;  // GEMM1: [E, 2] (gate, up); GEMM2: [E]
  __nv_bfloat16* __restrict__ out;        // GEMM1: inter [R, n_rows / 2]; GEMM2: y [R, n_rows]
  int32_t K;
  int32_t n_rows;
};

struct StreamParams {
  StreamSide side[2];  // GEMM1 (gated, SwiGLU epilogue), GEMM2
  const Tile* __restrict__ tiles;
  const int32_t* __restrict__ num_tiles;
  // Zeroed by the router: [0] the work-queue head, [1 + t] GEMM1 warpgroup
  // epilogues finished for token tile t.
  int32_t* __restrict__ sync;
  uint32_t sixteen;  // 16, opaque to the compiler: the scale decode's multiply stays on the FMA pipe
};

// kSub: 64-deep K chunks per pipeline slot; kMaxN: widest token tile (every width from 8 up is compiled);
// kGroup: k16 steps per wgmma commit group.
template <int kSub_, int kMaxN_, int kGroup_>
struct StreamConfig {
  static constexpr int kSub = kSub_, kMaxN = kMaxN_, kGroup = kGroup_;
  static constexpr int kDepth = 2;  // commit groups in flight
  static constexpr int kMaxWidthIndex = kMaxN == 8 ? 0 : kMaxN == 16 ? 1 : kMaxN == 32 ? 2 : 3;
  static_assert((8 << kMaxWidthIndex) == kMaxN, "kMaxN must be 8, 16, 32 or 64");
  static constexpr int kActChunkBytes = kMaxN * kBlockK * 2;  // whatever the tile's width
  static constexpr int kActBytes = kSub * kActChunkBytes;
  static constexpr int kCodeBytes = kStreamUnitTiles * kSub * kCodeBytesPerStage;
  static constexpr int kScaleBytes = kStreamUnitTiles * kSub * kScaleBytesPerStage;
  static constexpr int kSlotBytes = (kActBytes + kCodeBytes + kScaleBytes + 1023) / 1024 * 1024;
  static constexpr int kReserved = 1024 + 1024;  // alignment slack; barriers and item records
  static constexpr int kSlotsRaw = (kSmemBudget - kReserved) / kSlotBytes;
  // A power of two, so it divides the slot count of every unit.
  static constexpr int kSlots = kSlotsRaw >= 8 ? 8 : kSlotsRaw >= 4 ? 4 : 2;
  static constexpr int kSmemBytes = kSlots * kSlotBytes + kReserved;
  static_assert(kSlotsRaw >= 2, "not enough shared memory for the pipeline");
  static_assert(4 % kGroup == 0, "commit groups split a 64-deep chunk evenly");
};

// A-fragment of one k16 step from its 8 codes `q` and the e5m3 scale codes of rows g and g + 8 in `s`.
SGL_DEVICE void dequant_k16_pair(uint32_t q, uint32_t s, uint32_t sixteen, uint32_t (&a)[4]) {
  constexpr uint32_t kBias2 = kScaleExpBias | (kScaleExpBias << 16);
  // (scale(row g), scale(row g + 8)) * 2^118 as one bf16x2, each broadcast.
  const uint32_t sp = __byte_perm(s, 0, 0x4140) * sixteen + kBias2;
  const __nv_bfloat162 spv = *reinterpret_cast<const __nv_bfloat162*>(&sp);
  const __nv_bfloat162 s_lo = __low2bfloat162(spv), s_hi = __high2bfloat162(spv);
  dequant_k16(q, *reinterpret_cast<const uint32_t*>(&s_lo), *reinterpret_cast<const uint32_t*>(&s_hi), a);
}

// A slot's weight bytes are released (wempty_bar) once read, its activation bytes (empty_bar) once its last wgmma
// retired.
struct StreamRing {
  uint32_t base;  // shared address of slot 0
  uint64_t* full_bar;
  uint64_t* empty_bar;
  uint64_t* wempty_bar;
  int slot;
  uint32_t phase;
};

// Count one warpgroup's finished GEMM1 rows of token tile `tile_index` (its stores ordered by a warpgroup barrier).
SGL_DEVICE void publish_rows(const StreamParams& p, int tile_index) {
  if (threadIdx.x % 128 == 0) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    atomicAdd(p.sync + 1 + tile_index, 1);
  }
}

// One unit at token-tile width N: this warpgroup's 64 weight rows over the whole K, then the epilogue.
template <int N, class Cfg>
SGL_DEVICE bool stream_unit(
    const StreamParams& params,
    const StreamSide& p,
    bool gated,
    StreamRing& ring,
    const Tile& tile,
    int unit,
    int& pending_publish) {
  constexpr int kSub = Cfg::kSub, kSlots = Cfg::kSlots;
  constexpr int kAcc = N / 2;
  float acc[kAcc];
  const int wg = threadIdx.x / 128;  // consumer warpgroup 0..3
  const int tsel = wg >> 1, w = wg & 1;
  const int q = (threadIdx.x / 32) % 4;
  const int lane = threadIdx.x % 32, g = lane / 4, tq = lane % 4;
  const int k_slots = p.K / (kSub * kBlockK);
  // This thread's fragments in slot 0, opaque so they are not recomputed in every iteration.
  const uint32_t code_addr0 = opaque(ring.base + Cfg::kActBytes + tsel * kSub * kCodeBytesPerStage +
                                     (w * 4 + q) * kSub * kStripCodeBytesPerStage + lane * 16);
  const uint32_t scale_addr0 = opaque(ring.base + Cfg::kActBytes + Cfg::kCodeBytes + tsel * kSub * kScaleBytesPerStage +
                                      (w * 4 + q) * kSub * kStripScaleBytesPerStage + lane * 2);
  // Shared addresses stay below 2^18, so adding a slot offset never carries out of the descriptor's address field.
  const uint32_t desc_lo0 = smem_desc_sw128_lo_of(ring.base);

#pragma unroll
  for (int i = 0; i < kAcc; ++i) acc[i] = 0.0f;
  // Width-8 tiles run per-warp mma.sync (B via ldmatrix), without the warpgroup synchronisation of narrow wgmmas.
  // Every width (and the wide path) adds the k16 steps into one accumulator chain in K order, so a route's value
  // does not depend on its tile or kernel.
  constexpr bool kWarpMma = N == 8;
  // ldmatrix row of this lane: token lane % 8, 16-byte piece 2 kk + (lane / 8) % 2 (stored at piece ^ token).
  uint32_t ldm_off[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint32_t r = lane & 7, piece = 2 * kk + ((lane >> 3) & 1);
    ldm_off[kk] = opaque(ring.base + r * 128 + ((piece ^ r) << 4));
  }
  // kDepth commit groups in flight: fragments rotate through kDepth buffers, each rewritten once its group retired.
  constexpr int kDepth = Cfg::kDepth;
  constexpr int kGroup = Cfg::kGroup;  // k16 steps per commit group
  constexpr int kGroupsPerSlot = kSub * 4 / kGroup;
  static_assert((kSlots * kGroupsPerSlot) % kDepth == 0 && kDepth >= 2 && kDepth - 2 < kGroupsPerSlot);
  uint32_t frag[kDepth][kGroup][4];
  auto fence_acc = [&] {
#pragma unroll
    for (int i = 0; i < kAcc; ++i) fence_operand(acc[i]);
  };
  // A unit spans whole ring cycles (host-checked): the slot loop unrolls with constant offsets.
  const int k_cycles = k_slots / kSlots;
  const int nt = unit * kStreamUnitTiles + tsel;
  if (nt * kBlockM >= p.n_rows) {
    // Past the expert's last weight tile (a partial unit): only keep the ring moving.
    for (int cyc = 0; cyc < k_cycles; ++cyc) {
#pragma unroll
      for (int sl = 0; sl < kSlots; ++sl) {
        mbar_wait(&ring.full_bar[sl], ring.phase);
        if (lane == 0) {
          mbar_arrive(&ring.wempty_bar[sl]);
          mbar_arrive(&ring.empty_bar[sl]);
        }
      }
      ring.phase ^= 1;
    }
    return false;
  }

#pragma unroll 1
  for (int cyc = 0; cyc < k_cycles; ++cyc) {
#pragma unroll
    for (int sl = 0; sl < kSlots; ++sl) {
      mbar_wait(&ring.full_bar[sl], ring.phase);
      const uint32_t slot_off = sl * Cfg::kSlotBytes;
      uint4 cw = ld_shared_v4(code_addr0 + slot_off);
      uint32_t sc = ld_shared_u16(scale_addr0 + slot_off);
      if (kSub == 1 && lane == 0) mbar_arrive(&ring.wempty_bar[sl]);
#pragma unroll
      for (int c = 0; c < kSub; ++c) {
        const uint4 cwc = cw;
        const uint32_t scc = sc;
        if (c + 1 < kSub) {
          cw = ld_shared_v4(code_addr0 + slot_off + (c + 1) * kStripCodeBytesPerStage);
          sc = ld_shared_u16(scale_addr0 + slot_off + (c + 1) * kStripScaleBytesPerStage);
          // The slot's last weight fragments are read: its weight bytes are free.
          if (c + 2 == kSub && lane == 0) mbar_arrive(&ring.wempty_bar[sl]);
        }
        const uint32_t words[4] = {cwc.x, cwc.y, cwc.z, cwc.w};
#pragma unroll
        for (int gi = 0; gi < 4 / kGroup; ++gi) {
          const int group = (c * 4) / kGroup + gi;                 // within the slot
          const int buf = (sl * kGroupsPerSlot + group) % kDepth;  // within the ring cycle
#pragma unroll
          for (int j = 0; j < kGroup; ++j) {
            const int kk = gi * kGroup + j;
            // KPERM: one (row g, row g + 8) scale pair serves the stage.
            dequant_k16_pair(words[kk], scc, params.sixteen, frag[buf][j]);
          }
          if constexpr (kWarpMma) {
#pragma unroll
            for (int j = 0; j < kGroup; ++j) {
              const int kk = gi * kGroup + j;
              uint32_t b0, b1;
              ldmatrix_x2(ldm_off[kk] + slot_off + c * Cfg::kActChunkBytes, b0, b1);
              mma_m16n8k16(*reinterpret_cast<float(*)[4]>(acc), frag[buf][j], b0, b1);
            }
          } else {
            fence_acc();
            wgmma_fence();
#pragma unroll
            for (int j = 0; j < kGroup; ++j) {
              const int kk = gi * kGroup + j;
              WgmmaRS<N>::mma(
                  acc, frag[buf][j],
                  smem_desc_sw128_lo(desc_lo0 + ((slot_off + c * Cfg::kActChunkBytes + kk * 32) >> 4)), 1u);
            }
            wgmma_commit();
            fence_acc();
            wgmma_wait<kDepth - 1>();
            // The group that read the next buffer has retired.
#pragma unroll
            for (int j = 0; j < kGroup; ++j)
#pragma unroll
              for (int r = 0; r < 4; ++r) fence_operand(frag[(buf + 1) % kDepth][j][r]);
          }
          // ... and so has the previous slot's last group: release that slot.
          if (group == kDepth - 2 && (cyc > 0 || sl > 0) && lane == 0) {
            mbar_arrive(&ring.empty_bar[(sl + kSlots - 1) % kSlots]);
          }
          // Publish the previous unit's GEMM1 rows now, when the GPU-scope fence no longer waits on their stores.
          if (cyc == 0 && sl == 0 && group == 0 && pending_publish >= 0) {
            publish_rows(params, pending_publish);
            pending_publish = -1;
          }
        }
      }
    }
    ring.phase ^= 1;
  }
  if constexpr (!kWarpMma) {
    wgmma_wait<0>();
    fence_acc();
  }
  if (lane == 0) mbar_arrive(&ring.empty_bar[kSlots - 1]);

  // ------------------------------- epilogue ---------------------------------
  // acc[4 i + h]     : fragment row g,     token 8 i + 2 tq + h
  // acc[4 i + 2 + h] : fragment row g + 8, token 8 i + 2 tq + h
  if (gated) {
    const int j = nt * (kBlockM / 2) + w * 32 + q * 8 + g;
    // Stored K-permuted: the intermediate is GEMM2's activation operand.
    const int j_pos = (j & ~(kBlockK - 1)) + kperm_logical(j & (kBlockK - 1));
    const int out_cols = p.n_rows / 2;
    const float gate_scale = p.global_scale[2 * tile.expert] * kDequantCompensation;
    const float up_scale = p.global_scale[2 * tile.expert + 1] * kDequantCompensation;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = 8 * i + 2 * tq + h;
        if (n < tile.rows) {
          const float gate = acc[4 * i + h] * gate_scale;
          const float up = acc[4 * i + 2 + h] * up_scale;
          p.out[static_cast<size_t>(tile.row_start + n) * out_cols + j_pos] = __float2bfloat16_rn(swiglu(gate, up));
        }
      }
    }
  } else {
    const int row = nt * kBlockM + w * 64 + q * 16 + g;
    const float scale = p.global_scale[tile.expert] * kDequantCompensation;
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = 8 * i + 2 * tq + h;
        if (n < tile.rows) {
          __nv_bfloat16* dst = p.out + static_cast<size_t>(tile.row_start + n) * p.n_rows + row;
          dst[0] = __float2bfloat16_rn(acc[4 * i + h] * scale);
          dst[8] = __float2bfloat16_rn(acc[4 * i + 2 + h] * scale);
        }
      }
    }
  }
  return true;
}

// Index i (width 8 << i) of the narrowest width that holds `width`.
SGL_DEVICE int stream_width_index(int width) {
  return width <= 8 ? 0 : width <= 16 ? 1 : width <= 32 ? 2 : 3;
}

// Work item -> (phase, token tile, unit). Items [0, n1) are GEMM1's, the rest
// GEMM2's; unit-major per expert, as in decode_item.
struct StreamItem {
  int phase;
  int unit;
  int tile_index;
  Tile tile;
};

SGL_DEVICE StreamItem decode_stream_item(const StreamParams& p, int item, int n1, int units1, int units2) {
  StreamItem it;
  it.phase = item >= n1;
  const int units = it.phase ? units2 : units1;
  const int i = it.phase ? item - n1 : item;
  const Tile probe = p.tiles[i / units];
  const int local = i - probe.first * units;
  it.unit = local / probe.count;
  it.tile_index = probe.first + local % probe.count;
  it.tile = p.tiles[it.tile_index];
  return it;
}

SGL_DEVICE int ld_acquire_gpu(const int32_t* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

// GEMM1 and GEMM2 in one persistent launch, fed by one work queue.
//
// The producer claims items in queue order (all GEMM1 items first), hands each
// to the consumers through its first slot, and before loading a GEMM2 item
// waits until every GEMM1 epilogue of that token tile has published. Those
// items were claimed earlier by running CTAs and never wait, so the wait ends
// without a grid barrier or any assumption on how many CTAs are resident.
// GEMM2 writes y over the tile's rows of the GEMM1 input, which only that
// tile's (finished) GEMM1 items read.
template <class Cfg>
__global__ void __launch_bounds__(kStreamThreads, 1) stream_moe_kernel(const StreamParams __grid_constant__ p) {
  constexpr int kSub = Cfg::kSub, kSlots = Cfg::kSlots;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem + kSlots * Cfg::kSlotBytes);
  uint64_t* empty_bar = full_bar + kSlots;
  uint64_t* wempty_bar = empty_bar + kSlots;
  // The decoded item starting in each slot (phase -1: no more work), written by
  // the producer before it arms the slot, so the consumers read no global memory.
  StreamItem* slot_item = reinterpret_cast<StreamItem*>(wempty_bar + kSlots);
  static_assert(3 * 8 * kSlots + sizeof(StreamItem) * kSlots <= Cfg::kReserved - 1024);

  constexpr int kUnitRows = kBlockM * kStreamUnitTiles;
  const int units1 = (p.side[0].n_rows + kUnitRows - 1) / kUnitRows;
  const int units2 = (p.side[1].n_rows + kUnitRows - 1) / kUnitRows;
  // Both warpgroups of every 128-row GEMM1 weight tile publish separately.
  const int published_per_tile = (p.side[0].n_rows / kBlockM) * 2;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kSlots; ++s) {
      mbar_init(&full_bar[s], 1);
      mbar_init(&empty_bar[s], kStreamConsumerWarps);
      mbar_init(&wempty_bar[s], kStreamConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_entry();
  const int num_tiles = *p.num_tiles;
  const int n1 = num_tiles * units1;
  const int num_items = n1 + num_tiles * units2;

  const int warp = threadIdx.x / 32;
  if (warp == kStreamConsumerWarps) {
    // ------------------------------- producer -------------------------------
    if (threadIdx.x % 32 != 0) return;
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int i = 0; i < kStreamWidths; ++i) {
        asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.side[s].act_map[i])) : "memory");
      }
    for (int s = 0; s < 2; ++s) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.side[s].code_map)) : "memory");
      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.side[s].scale_map)) : "memory");
    }
    int slot = 0;
    uint32_t phase = 0;
    while (true) {
      const int item = atomicAdd(p.sync, 1);
      if (item >= num_items) break;
      const StreamItem it = decode_stream_item(p, item, n1, units1, units2);
      const StreamSide& s = p.side[it.phase];
      const Tile& tile = it.tile;
      if (it.phase == 1) {
        const int32_t* published = p.sync + 1 + it.tile_index;
        while (ld_acquire_gpu(published) < published_per_tile) __nanosleep(64);
        // The rows were written through the generic proxy; TMA reads them.
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const int wi = min(stream_width_index(tile.width), Cfg::kMaxWidthIndex);
      const CUtensorMap* map = &s.act_map[wi];
      const uint32_t act_bytes = static_cast<uint32_t>(kSub * (8 << wi) * kBlockK * 2);
      const int k_chunks = s.K / kBlockK;
      const int unit_tiles = min(kStreamUnitTiles, s.n_rows / kBlockM - it.unit * kStreamUnitTiles);
      // The unit's tiles: one 3D box (8 strips x kSub stages) per tensor each.
      const int strip0 = tile.expert * (s.n_rows / kStripRows) + it.unit * kStreamUnitTiles * kStripsPerTile;
      for (int kc = 0; kc < k_chunks; kc += kSub) {
        mbar_wait(&wempty_bar[slot], phase ^ 1);
        if (kc == 0) slot_item[slot] = it;  // published by the barrier arrive below
        uint8_t* st = smem + slot * Cfg::kSlotBytes;
        uint8_t* st_codes = st + Cfg::kActBytes;
        uint8_t* st_scales = st_codes + Cfg::kCodeBytes;
        constexpr int kTileCodeBytes = kSub * kCodeBytesPerStage, kTileScaleBytes = kSub * kScaleBytesPerStage;
        mbar_arrive_expect_tx(&full_bar[slot], act_bytes + unit_tiles * (kTileCodeBytes + kTileScaleBytes));
#pragma unroll
        for (int t = 0; t < kStreamUnitTiles; ++t) {
          if (t >= unit_tiles) break;
          tma_load_3d(st_codes + t * kTileCodeBytes, &s.code_map, 0, kc, strip0 + t * kStripsPerTile, &full_bar[slot]);
          tma_load_3d(st_scales + t * kTileScaleBytes, &s.scale_map, 0, kc, strip0 + t * kStripsPerTile, &full_bar[slot]);
        }
        mbar_wait(&empty_bar[slot], phase ^ 1);
#pragma unroll
        for (int c = 0; c < kSub; ++c) {
          tma_load_2d(st + c * Cfg::kActChunkBytes, map, (kc + c) * kBlockK, tile.row_start, &full_bar[slot]);
        }
        if (++slot == kSlots) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    // Tell the consumers there is no more work.
    mbar_wait(&wempty_bar[slot], phase ^ 1);
    mbar_wait(&empty_bar[slot], phase ^ 1);
    slot_item[slot].phase = -1;
    mbar_arrive(&full_bar[slot]);
    return;
  }

  // ------------------------------- consumers --------------------------------
  StreamRing ring{smem_u32(smem), full_bar, empty_bar, wempty_bar, 0, 0};
  const int wg = threadIdx.x / 128;
  // This warpgroup's stored but uncounted GEMM1 rows: counted early in the next
  // unit, or at once if its data is not there yet (the producer may be waiting
  // on these very rows).
  int pending_publish = -1;
  while (true) {
    if (pending_publish >= 0 && !mbar_test(&full_bar[ring.slot], ring.phase)) {
      publish_rows(p, pending_publish);
      pending_publish = -1;
    }
    mbar_wait(&full_bar[ring.slot], ring.phase);
    const StreamItem it = slot_item[ring.slot];
    if (it.phase < 0) break;
    const StreamSide& s = p.side[it.phase];
    const bool gated = it.phase == 0;
    const int wi = min(stream_width_index(it.tile.width), Cfg::kMaxWidthIndex);
    bool had_tile = false;
    if (wi == 0) {
      had_tile = stream_unit<8, Cfg>(p, s, gated, ring, it.tile, it.unit, pending_publish);
    } else if (wi == 1 || Cfg::kMaxWidthIndex < 2) {
      had_tile = stream_unit<(Cfg::kMaxN < 16 ? Cfg::kMaxN : 16), Cfg>(p, s, gated, ring, it.tile, it.unit, pending_publish);
    } else if (wi == 2 || Cfg::kMaxWidthIndex < 3) {
      had_tile = stream_unit<(Cfg::kMaxN < 32 ? Cfg::kMaxN : 32), Cfg>(p, s, gated, ring, it.tile, it.unit, pending_publish);
    } else {
      had_tile = stream_unit<Cfg::kMaxN, Cfg>(p, s, gated, ring, it.tile, it.unit, pending_publish);
    }
    if (gated && had_tile) {
      // The warpgroup's stores of the intermediate, ordered before its
      // leader's later release.
      named_barrier_sync(1 + wg, 128);
      pending_publish = it.tile_index;
    }
  }
  if (pending_publish >= 0) publish_rows(p, pending_publish);
}

// ---- Finalize: per-route post-expert RMSNorm, then the top-k weighted sum. ----
// Schedule after adamleex/okc-muse-spark-kernels muse_prefill_layer.py moe_combine2_kernel (Apache-2.0; from vjeux/okc-2026
// f35a41e via alygg77): a CTA takes consecutive tokens, compacts their local routes and streams the route rows through a
// ring of smem slots, so every row is read once. The arithmetic is this file's (below), not theirs.
constexpr int kFinalizeVec = 8;
constexpr int kFinalizeThreads = 256;
constexpr int kFinalizeRing = 8;      // route rows in flight per CTA
constexpr int kFinalizeSlots = 256;   // (token, slot) pairs per CTA: one thread loads each

struct FinalizeParams {
  const __nv_bfloat16* __restrict__ y;      // [R, H]
  const int32_t* slot_row;                  // [T * topk] (read after the PDL wait: no __restrict__)
  const float* topk_weights;                // [T * topk]
  const __nv_bfloat16* __restrict__ norm_weight;  // [H] or null
  __nv_bfloat16* __restrict__ out;          // [T, H]
  int32_t T;
  int32_t tokens;  // per CTA
  int32_t H;
  int32_t topk;
  float eps;
  bool apply_norm;
  bool weight_first;
};

// Thread i owns the 8-element groups i + 256 g (g < kGroups): the groups, the per-group sums of squares, the 32-group
// butterflies and the in-order sum of their results are those of one thread per group (the Triton finalize's order).
template <int kGroups>
__global__ void __launch_bounds__(kFinalizeThreads) finalize_kernel(const FinalizeParams __grid_constant__ p) {
  constexpr int kSums = kGroups * (kFinalizeThreads / 32);
  constexpr int kSlotBytes = kGroups * kFinalizeThreads * kFinalizeVec * 2;
  extern __shared__ __align__(16) uint8_t ring[];  // kFinalizeRing slots; thread i's group g at g * 4096 + 16 i
  __shared__ int32_t s_row[kFinalizeSlots];
  __shared__ float s_weight[kFinalizeSlots];
  __shared__ int32_t s_before[kFinalizeSlots + 1];  // local routes of the CTA before each (token, slot)
  __shared__ int32_t s_warp[kFinalizeThreads / 32];
  __shared__ float red[2][kSums];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  device::PDLTriggerSecondary<true>();
  float wv[kGroups][kFinalizeVec];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const int h0 = (g * kFinalizeThreads + tid) * kFinalizeVec;
#pragma unroll
    for (int i = 0; i < kFinalizeVec; ++i) wv[g][i] = 1.0f;
    if (p.norm_weight != nullptr && h0 < p.H) {
      const uint4 raw = *reinterpret_cast<const uint4*>(p.norm_weight + h0);
      const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < kFinalizeVec; ++i) wv[g][i] = __bfloat162float(b[i]);
    }
  }
  device::PDLWaitPrimary<true>();
  const bool pre_weight = p.apply_norm && p.weight_first;
  const bool post_weight = p.apply_norm && !p.weight_first;
  const int t0 = blockIdx.x * p.tokens;
  const int ntok = min(p.tokens, p.T - t0);
  int32_t row = -1;
  float weight = 0.0f;
  if (tid < ntok * p.topk) {
    row = p.slot_row[static_cast<size_t>(t0) * p.topk + tid];
    weight = p.topk_weights[static_cast<size_t>(t0) * p.topk + tid];
  }
  const uint32_t live = __ballot_sync(0xffffffffu, row >= 0);
  if (lane == 0) s_warp[warp] = __popc(live);
  __syncthreads();
  int before = __popc(live & ((1u << lane) - 1u)), routes = 0;
#pragma unroll
  for (int i = 0; i < kFinalizeThreads / 32; ++i) {
    before += i < warp ? s_warp[i] : 0;
    routes += s_warp[i];
  }
  s_before[tid] = before;
  if (tid == 0) s_before[kFinalizeSlots] = routes;
  if (row >= 0) s_row[before] = row, s_weight[before] = weight;
  __syncthreads();
  const uint32_t mine = smem_u32(ring) + tid * 16;
  auto fetch = [&](int q) {  // route q of the CTA into slot q % kFinalizeRing: one group per route
    if (q < routes) {
      const __nv_bfloat16* src = p.y + static_cast<size_t>(s_row[q]) * p.H + tid * kFinalizeVec;
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        if ((g * kFinalizeThreads + tid) * kFinalizeVec < p.H) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(mine + (q % kFinalizeRing) * kSlotBytes + g * (kSlotBytes / kGroups)),
                       "l"(src + g * kFinalizeThreads * kFinalizeVec) : "memory");
        }
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int q = 0; q < kFinalizeRing - 1; ++q) fetch(q);
  int r = 0;
  for (int tt = 0; tt < ntok; ++tt) {
    float acc[kGroups][kFinalizeVec];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
      for (int i = 0; i < kFinalizeVec; ++i) acc[g][i] = 0.0f;
    }
    const int end = s_before[min((tt + 1) * p.topk, kFinalizeSlots)];
    for (; r < end; ++r) {
      fetch(r + kFinalizeRing - 1);
      asm volatile("cp.async.wait_group %0;" ::"n"(kFinalizeRing - 1) : "memory");
      float x[kGroups][kFinalizeVec];
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        const bool active = (g * kFinalizeThreads + tid) * kFinalizeVec < p.H;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (active) raw = *reinterpret_cast<const uint4*>(ring + (r % kFinalizeRing) * kSlotBytes + g * (kSlotBytes / kGroups) + tid * 16);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kFinalizeVec; ++i) {
          const float v = __bfloat162float(b[i]);
          x[g][i] = pre_weight ? v * wv[g][i] : v;
          ss += x[g][i] * x[g][i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[r & 1][g * (kFinalizeThreads / 32) + warp] = ss;
      }
      __syncthreads();  // the next route writes the other half of red
      float rs = 1.0f;
      if (p.apply_norm) {
        float total = 0.0f;
        for (int wi = 0; wi < kSums; ++wi) total += red[r & 1][wi];
        rs = rsqrtf(total / static_cast<float>(p.H) + p.eps);
      }
      const float w = s_weight[r];
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int i = 0; i < kFinalizeVec; ++i) {
          float v = x[g][i] * rs;
          if (post_weight) v *= wv[g][i];
          acc[g][i] += v * w;
        }
      }
    }
    __nv_bfloat16* orow = p.out + static_cast<size_t>(t0 + tt) * p.H;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int h0 = (g * kFinalizeThreads + tid) * kFinalizeVec;
      if (h0 < p.H) {
        uint4 raw;
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < kFinalizeVec; ++i) b[i] = __float2bfloat16_rn(acc[g][i]);
        *reinterpret_cast<uint4*>(orow + h0) = raw;
      }
    }
  }
}

// ---- Small-batch fused kernel ----
// One persistent launch streams the touched experts' weights once. Every CTA routes the slots itself into jobs
// (<= kJobRoutes routes of one expert); a claim-ordered queue hands out units: GEMM1 (job x W13 strips), GEMM2
// (job x W2 strips), then combine (token x column chunk). A unit's strips arrive by bulk copy; eight consumer
// warps each take 1/8 of K with mma.sync (weights A, the job's tokens B, kept in registers across a job's units);
// an epilogue warp sums the partials in a fixed order, writes the intermediate or y (FP32) and its sums of
// squares, and publishes per-job counts that GEMM2 and combine units wait for. A unit only waits for units
// claimed before it, so progress does not depend on how many CTAs are resident. Claims shrink over time (guided
// scheduling). Numerics as on the wgmma path, except that y stays FP32 until the fixed-order final sum.
namespace small_moe {

constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarp = kConsumerWarps;
constexpr int kEpilogueWarp0 = kConsumerWarps + 1;
constexpr int kEpilogueWarps = 3;  // sub-partitions 1-3 (the producer is on 0)
constexpr int kThreads = kConsumerThreads + 32 * (1 + kEpilogueWarps);
constexpr int kJobRoutes = 8;                                          // mma N
constexpr int kMaxStagesPerWarp = 8;                                   // B fragments held in registers
constexpr int kMaxK = kBlockK * kConsumerWarps * kMaxStagesPerWarp;   // 4096
constexpr int kKAlign = kBlockK * kConsumerWarps;                      // 512
constexpr int kMaxSlots = kConsumerThreads;                            // T * topk: one routing thread per slot
constexpr int kMaxJobs = kMaxSlots;
constexpr int kMaxRing = 8;
constexpr int kUnitStrips = 2;  // 16-row strips per unit
constexpr int kRedPerEpilogue = kUnitStrips == 1 ? 2 : 1;
constexpr int kRedBufs = kEpilogueWarps * kRedPerEpilogue;
constexpr int kCombineCols = 4 * kConsumerThreads;
constexpr int kMaxTopK = 32;
constexpr int kMaxLocalExperts = 1024;
// Workspace (int32, zero between launches): claim and exit counters, per job the GEMM1 and GEMM2 completion
// counts, per token a pre-normalized-row flag, and the claim counter of those rows.
constexpr int kWsClaim = 0;
constexpr int kWsExit = 1;
constexpr int kWsDone1 = 2;
constexpr int kWsDone2 = kWsDone1 + kMaxJobs;
constexpr int kWsNormed = kWsDone2 + kMaxJobs;
constexpr int kWsNormClaim = kWsNormed + kMaxSlots;
constexpr int kWsInts = kWsNormClaim + 1;

constexpr int kUnitGemm1 = 0;
constexpr int kUnitGemm2 = 1;
constexpr int kUnitCombine = 2;
constexpr int kUnitEnd = -1;

struct alignas(16) Smem {
  uint64_t ann[kMaxRing];  // the slot's unit id is published
  uint64_t full[kMaxRing];
  uint64_t empty[kMaxRing];
  uint64_t red_full[kRedBufs];
  uint64_t red_empty[kRedBufs];
  // A decoded unit: {kUnitGemm1 / kUnitGemm2 / kUnitCombine / kUnitEnd, job or token, strip or chunk, unused}.
  int4 slot_info[kMaxRing];
  int32_t slot_seen[kMaxRing];  // the producer saw the unit's job inputs complete (written after the announcement)
  int4 red_info[kRedBufs];
  int32_t slot_row[kMaxSlots];  // route row of each (token, k) slot, -1 if not local
  int32_t row_slot[kMaxSlots];  // slot of each route row
  int32_t row_job[kMaxSlots];   // job of each route row
  int32_t job_expert[kMaxJobs];
  int32_t job_row[kMaxJobs];   // first route row
  int32_t job_rows[kMaxJobs];  // routes (<= kJobRoutes)
  int32_t num_jobs;
  int32_t last_cta;
  int32_t norm_claim;  // pre-norm: the token row this CTA claimed
  float inv_rms[kMaxTopK];
  float pre_ss[kConsumerWarps];
  float4 red[kRedBufs][kConsumerWarps][32][kUnitStrips];
};

struct Params {
  const __nv_bfloat16* __restrict__ x;  // [T, H]
  const int32_t* __restrict__ topk_ids;  // [T, topk] global ids
  const float* __restrict__ topk_w;      // [T, topk]
  const int32_t* __restrict__ expert_map;  // [num_global] -> local or -1, or null
  const uint8_t* __restrict__ w13_codes;   // repacked [E, 2I, H/2]
  const uint8_t* __restrict__ w13_scales;  // repacked [E, 2I, H/16]
  const float* __restrict__ gs13;          // [E, 2] (gate, up)
  const uint8_t* __restrict__ w2_codes;    // repacked [E, H, I/2]
  const uint8_t* __restrict__ w2_scales;   // repacked [E, H, I/16]
  const float* __restrict__ gs2;           // [E]
  const __nv_bfloat16* __restrict__ norm_w;  // [H] or null
  // Pre-norm (both null without one): GEMM1 reads xn = RMSNorm(x), which the kernel writes itself.
  const __nv_bfloat16* __restrict__ pre_norm_w;  // [H]
  __nv_bfloat16* __restrict__ xn;                // [T, H]
  __nv_bfloat16* __restrict__ inter;         // [T * topk, I]
  float* __restrict__ y;                     // [T * topk, H]
  float* __restrict__ ss;                    // [T * topk, H / 16]
  __nv_bfloat16* __restrict__ out;           // [T, H]
  int32_t* __restrict__ ws;                  // [kWsInts]
  int32_t T, topk, H, I;
  int32_t num_global, local_start, num_local;
  int32_t ring_slots, slot_bytes, code_region;
  float eps, pre_eps;
  bool apply_norm, weight_first;
};

SGL_DEVICE int32_t ld_acquire(const int32_t* p) {
  int32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void wait_count(const int32_t* p, int32_t target) {
  while (ld_acquire(p) < target) __nanosleep(32);
}

// Loads of data other CTAs of this launch wrote (L2, never a stale L1 line).
SGL_DEVICE uint4 ld_cg_u32x4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SGL_DEVICE float ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
SGL_DEVICE float4 ld_cg_f32x4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

// Not volatile, so the scheduler can overlap it with the next stage's loads and dequantization.
SGL_DEVICE void mma_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One warp's share of a unit: kSPW 64-deep K stages of one strip, k16 step kk into accumulator chain kk.
template <int kSPW, int kMaxSPW>
SGL_DEVICE void strip_mma(
    const uint8_t* codes,
    const uint8_t* scales,
    const uint32_t (&b)[kMaxSPW][4][2],
    float (&acc)[4][4],
    uint32_t k16) {
  uint4 q[kSPW];
  uint32_t sc[kSPW];
#pragma unroll
  for (int st = 0; st < kSPW; ++st) {
    q[st] = *reinterpret_cast<const uint4*>(codes + st * kStripCodeBytesPerStage);
    sc[st] = *reinterpret_cast<const uint16_t*>(scales + st * kStripScaleBytesPerStage);
  }
#pragma unroll
  for (int st = 0; st < kSPW; ++st) {
    uint32_t s_lo, s_hi, a[4][4];
    stage_scales(sc[st], k16, s_lo, s_hi);
    dequant_k16(q[st].x, s_lo, s_hi, a[0]);
    dequant_k16(q[st].y, s_lo, s_hi, a[1]);
    dequant_k16(q[st].z, s_lo, s_hi, a[2]);
    dequant_k16(q[st].w, s_lo, s_hi, a[3]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) mma_16816(acc[kk], a[kk], b[st][kk]);
  }
}

// Claim i of a guided schedule over U units for G claimers: rounds of G claims of 1/(2G) of what is left (at
// least one unit). A pure function of (i, U, G), so every CTA agrees.
SGL_DEVICE int2 claim_range(int i, int U, int G) {
  const int round = i / G, pos = i - round * G;
  int base = 0, left = U;
  for (int r = 0;; ++r) {
    const int size = max(1, left / (2 * G));
    if (size == 1) {  // every later round is single units
      const int s = base + (round - r) * G + pos;
      return make_int2(min(s, U), min(s + 1, U));
    }
    if (r == round) {
      const int s = base + pos * size;
      return make_int2(min(s, U), min(s + size, U));
    }
    base += size * G;
    left -= size * G;
  }
}

struct Counts {
  int strips2;                   // 16-column strips of y (sum-of-squares entries per route)
  int units1, units2, chunks;    // per job / per token
  int u1, u2, total;             // GEMM1 units end, GEMM2 units end, all units
};

SGL_DEVICE Counts unit_counts(const Params& p, int num_jobs) {
  Counts c;
  c.strips2 = p.H / kStripRows;
  c.units1 = 2 * p.I / (kStripRows * kUnitStrips);
  c.units2 = p.H / (kStripRows * kUnitStrips);
  c.chunks = (p.H + kCombineCols - 1) / kCombineCols;
  c.u1 = num_jobs * c.units1;
  c.u2 = c.u1 + num_jobs * c.units2;
  c.total = c.u2 + p.T * c.chunks;
  return c;
}

SGL_DEVICE int local_expert(const Params& p, const int32_t* map, int32_t id) {
  if (id < 0 || id >= p.num_global) return -1;
  if (p.expert_map != nullptr) return map[id];
  // (id - local_start) mod num_global: the local range may wrap around.
  int e = id - p.local_start;
  if (e < 0) e += p.num_global;
  return e < p.num_local ? e : -1;
}

// Route rows: local slots stably sorted by expert; jobs: runs of <= kJobRoutes rows of one expert. `scratch`
// holds (kConsumerWarps + 3) * num_local + num_global ints. All threads call it.
SGL_DEVICE void route(const Params& p, Smem& sm, int32_t* scratch) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int E = p.num_local, S = p.T * p.topk;
  int32_t* cnt = scratch;              // [kConsumerWarps][E]: per-warp count, then offset
  int32_t* total = cnt + kConsumerWarps * E;  // [E]
  int32_t* row_start = total + E;      // [E]
  int32_t* job_start = row_start + E;  // [E]
  int32_t* map = job_start + E;        // [num_global]: expert_map, staged with the ids (one round trip)
  const int32_t id = tid < S ? p.topk_ids[tid] : -1;
  if (p.expert_map != nullptr) {
    for (int i = tid; i < p.num_global; i += blockDim.x) map[i] = p.expert_map[i];
  }
  for (int i = tid; i < kConsumerWarps * E; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  int e = -1, rank = 0;
  if (warp < kConsumerWarps) {
    if (tid < S) e = local_expert(p, map, id);
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
    rank = __popc(peers & ((1u << lane) - 1u));
    if (e >= 0 && lane == __ffs(peers) - 1) cnt[warp * E + e] = __popc(peers);
  }
  __syncthreads();
  for (int x = tid; x < E; x += blockDim.x) {
    int run = 0;
    for (int w = 0; w < kConsumerWarps; ++w) {
      const int c = cnt[w * E + x];
      cnt[w * E + x] = run;
      run += c;
    }
    total[x] = run;
  }
  __syncthreads();
  if (warp == 0) {  // exclusive scans of rows and jobs over the experts
    int rows_carry = 0, jobs_carry = 0;
    for (int base = 0; base < E; base += 32) {
      const int x = base + lane;
      const int r = x < E ? total[x] : 0;
      const int j = (r + kJobRoutes - 1) / kJobRoutes;
      int ri = r, ji = j;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int rn = __shfl_up_sync(0xffffffffu, ri, o), jn = __shfl_up_sync(0xffffffffu, ji, o);
        if (lane >= o) ri += rn, ji += jn;
      }
      if (x < E) {
        row_start[x] = rows_carry + ri - r;
        job_start[x] = jobs_carry + ji - j;
      }
      rows_carry += __shfl_sync(0xffffffffu, ri, 31);
      jobs_carry += __shfl_sync(0xffffffffu, ji, 31);
    }
    if (lane == 0) sm.num_jobs = jobs_carry;
  }
  __syncthreads();
  if (warp < kConsumerWarps && tid < S) {
    if (e >= 0) {
      const int within = cnt[warp * E + e] + rank;
      const int row = row_start[e] + within;
      sm.slot_row[tid] = row;
      sm.row_slot[row] = tid;
      sm.row_job[row] = job_start[e] + within / kJobRoutes;
    } else {
      sm.slot_row[tid] = -1;
    }
  }
  for (int x = tid; x < E; x += blockDim.x) {
    const int n = total[x];
    for (int j = 0; j * kJobRoutes < n; ++j) {
      const int job = job_start[x] + j;
      sm.job_expert[job] = x;
      sm.job_row[job] = row_start[x] + j * kJobRoutes;
      sm.job_rows[job] = min(kJobRoutes, n - j * kJobRoutes);
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(kThreads, 1) fused_small_kernel(const Params __grid_constant__ p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  uint8_t* ring = smem_raw + (sizeof(Smem) + 127) / 128 * 128;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  pdl_entry();

  // Pull this CTA's share of x into L2 before the weight stream fills the memory queues.
  {
    const int lines = p.T * p.H * 2 / 128;
    for (int i = blockIdx.x * blockDim.x + tid; i < lines; i += gridDim.x * blockDim.x) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint8_t*>(p.x) + static_cast<size_t>(i) * 128));
    }
  }
  if (tid == 0) {
    for (int s = 0; s < p.ring_slots; ++s) {
      mbar_init(&sm.ann[s], 1);
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], kConsumerWarps);
    }
    for (int r = 0; r < kRedBufs; ++r) {
      mbar_init(&sm.red_full[r], kConsumerWarps);
      mbar_init(&sm.red_empty[r], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // The producer's first claim and the claim of a row to pre-normalize travel while the CTA routes (the routing
  // scratch is the ring, idle until then).
  int first_claim = 0;
  if (warp == kProducerWarp && lane == 0) first_claim = atomicAdd(&p.ws[kWsClaim], 1);
  int norm_claim = 0;
  if (p.pre_norm_w != nullptr && tid == 0) norm_claim = atomicAdd(&p.ws[kWsNormClaim], 1);
  route(p, sm, reinterpret_cast<int32_t*>(ring));
  // Pre-norm: the consumers of the CTA that claims token t write xn[t] = bf16(x * rsqrt(mean(x^2) + eps) * w)
  // (FP32, fixed-order sum, rounded once, as RMSNorm) and flag it. Rows are claimed, so a load only waits for a
  // running CTA; they are written before the CTA's weight stream, which would otherwise delay them by microseconds.
  if (p.pre_norm_w != nullptr && warp < kConsumerWarps) {
    constexpr int kVecs = kMaxK / 8 / kConsumerThreads;  // 16-byte pieces per thread
    if (tid == 0) sm.norm_claim = norm_claim;
    named_barrier_sync(1, kConsumerThreads);
    for (int t = sm.norm_claim; t < p.T; t = sm.norm_claim) {
      int next = 0;
      if (tid == 0) next = atomicAdd(&p.ws[kWsNormClaim], 1);  // in flight during the row
      const uint4* row = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(t) * p.H);
      uint4 xv[kVecs], wv[kVecs];
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < kVecs; ++i) {
        const int c = tid + i * kConsumerThreads;
        if (c < p.H / 8) {
          xv[i] = ld_cg_u32x4(row + c);
          wv[i] = __ldg(reinterpret_cast<const uint4*>(p.pre_norm_w) + c);
        }
      }
#pragma unroll
      for (int i = 0; i < kVecs; ++i) {
        if (tid + i * kConsumerThreads < p.H / 8) {
          const uint32_t u[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float lo = __uint_as_float(u[j] << 16), hi = __uint_as_float(u[j] & 0xFFFF0000u);
            sq += lo * lo + hi * hi;
          }
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      if (lane == 0) sm.pre_ss[warp] = sq;
      named_barrier_sync(1, kConsumerThreads);
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) total += sm.pre_ss[w];
      const float rstd = rsqrtf(total / static_cast<float>(p.H) + p.pre_eps);
      auto norm2 = [&](uint32_t xu, uint32_t wu) {
        const float xl = __uint_as_float(xu << 16), xh = __uint_as_float(xu & 0xFFFF0000u);
        const float wl = __uint_as_float(wu << 16), wh = __uint_as_float(wu & 0xFFFF0000u);
        const __nv_bfloat162 r = __floats2bfloat162_rn(xl * rstd * wl, xh * rstd * wh);
        return *reinterpret_cast<const uint32_t*>(&r);
      };
      uint4* dst = reinterpret_cast<uint4*>(p.xn + static_cast<size_t>(t) * p.H);
#pragma unroll
      for (int i = 0; i < kVecs; ++i) {
        const int c = tid + i * kConsumerThreads;
        if (c < p.H / 8) {
          dst[c] = make_uint4(
              norm2(xv[i].x, wv[i].x), norm2(xv[i].y, wv[i].y), norm2(xv[i].z, wv[i].z), norm2(xv[i].w, wv[i].w));
        }
      }
      __threadfence();
      named_barrier_sync(1, kConsumerThreads);  // the row is written; pre_ss is free again
      if (tid == 0) {
        asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p.ws + kWsNormed + t), "r"(1) : "memory");
        sm.norm_claim = next;
      }
      named_barrier_sync(1, kConsumerThreads);
    }
  }
  if (p.pre_norm_w != nullptr) __syncthreads();  // (the producer waits for this CTA's rows)
  const int num_jobs = sm.num_jobs;
  const Counts cn = unit_counts(p, num_jobs);

  if (warp == kProducerWarp) {
    // ------------------------------- producer -------------------------------
    if (lane == 0) {
      // Weights stream through once: keep them from evicting what this launch reads back from L2.
      uint64_t l2_policy;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_policy));
      int slot = 0;
      uint32_t phase = 0;
      int claim = first_claim;
      int seen_key = -1;
      while (true) {
        const int2 r = claim_range(claim, cn.total, gridDim.x);
        if (r.x >= cn.total) break;
        const int next_claim = atomicAdd(&p.ws[kWsClaim], 1);  // in flight during this chunk
        for (int u = r.x; u < r.y; ++u) {
          mbar_wait(&sm.empty[slot], phase ^ 1);
          // Announce the decoded unit before its copies: consumers fetch a new job's B fragments meanwhile.
          int4 info;
          if (u < cn.u2) {
            const bool g1 = u < cn.u1;
            const int v = g1 ? u : u - cn.u1;
            const int per_job = g1 ? cn.units1 : cn.units2;
            const int job = v / per_job;
            info = make_int4(g1 ? kUnitGemm1 : kUnitGemm2, job, (v - job * per_job) * kUnitStrips, 0);
          } else {
            const int c = u - cn.u2, t = c / cn.chunks;
            info = make_int4(kUnitCombine, t, c - t * cn.chunks, 0);
          }
          sm.slot_seen[slot] = 0;
          sm.slot_info[slot] = info;
          mbar_arrive(&sm.ann[slot]);
          if (info.x != kUnitCombine) {
            const bool g1 = info.x == kUnitGemm1;
            const int strips_per_expert = (g1 ? cn.units1 : cn.units2) * kUnitStrips;
            const int job = info.y, strip = info.z;
            const int K = g1 ? p.H : p.I;
            const size_t strip_idx = static_cast<size_t>(sm.job_expert[job]) * strips_per_expert + strip;
            const uint8_t* codes = (g1 ? p.w13_codes : p.w2_codes) + strip_idx * (kStripRows / 2) * K;
            const uint8_t* scales = (g1 ? p.w13_scales : p.w2_scales) + strip_idx * (kStripRows / 16) * K;
            uint8_t* dst = ring + slot * p.slot_bytes;
            // The unit's strips are consecutive, so contiguous in both tensors.
            mbar_arrive_expect_tx(&sm.full[slot], kUnitStrips * (kStripRows / 2 + kStripRows / 16) * K);
            bulk_copy_g2s_evict_first(dst, codes, kUnitStrips * (kStripRows / 2) * K, &sm.full[slot], l2_policy);
            bulk_copy_g2s_evict_first(
                dst + p.code_region, scales, kUnitStrips * (kStripRows / 16) * K, &sm.full[slot], l2_policy);
            // A new job, except the CTA's first: one look at its inputs (the tokens' pre-normalized row flags or the
            // GEMM1 count) while the consumers are on the previous unit. Where all is there they skip their own
            // flag reads at the job switch; a look that comes too early leaves them on the path they had.
            const int key = 2 * job + info.x;
            if (key != seen_key && seen_key != -1) {
              int flags[kJobRoutes];
#pragma unroll
              for (int i = 0; i < kJobRoutes; ++i) flags[i] = 1;
              if (!g1) {
                flags[0] = ld_acquire(&p.ws[kWsDone1 + job]) >= cn.units1;
              } else if (p.xn != nullptr) {
                const int row0 = sm.job_row[job], rows = sm.job_rows[job];
#pragma unroll
                for (int i = 0; i < kJobRoutes; ++i) {
                  if (i < rows) flags[i] = ld_acquire(&p.ws[kWsNormed + sm.row_slot[row0 + i] / p.topk]);
                }
              }
              int all = 1;
#pragma unroll
              for (int i = 0; i < kJobRoutes; ++i) all &= flags[i] != 0;
              sm.slot_seen[slot] = all;
            }
            seen_key = key;
          } else {
            mbar_arrive(&sm.full[slot]);  // combine unit: no data
          }
          if (++slot == p.ring_slots) {
            slot = 0;
            phase ^= 1;
          }
        }
        claim = next_claim;
      }
      mbar_wait(&sm.empty[slot], phase ^ 1);
      sm.slot_info[slot] = make_int4(kUnitEnd, 0, 0, 0);
      mbar_arrive(&sm.ann[slot]);
      mbar_arrive(&sm.full[slot]);
    }
  } else if (warp >= kEpilogueWarp0) {
    // ------------------------------- epilogue -------------------------------
    // Epilogue warp e (one per SM sub-partition) takes every kEpilogueWarps-th unit of the CTA.
    const int ew = warp - kEpilogueWarp0;
    const int g = lane / 4, tq = lane % 4;
    int j = 0;
    int pend_ctr = 0, pend_n = 0;
    int cur_key = -1, e = 0, row0 = 0, rows = 0;
    float scale0 = 0.0f, scale1 = 0.0f;
    // Publish completed units: their stores, then one release per run of units of one counter.
    auto flush = [&] {
      if (pend_n == 0) return;
      __syncwarp();
      if (lane == 0) {
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p.ws + pend_ctr), "r"(pend_n) : "memory");
      }
      pend_n = 0;
    };
    while (true) {
      const int rb = ew + kEpilogueWarps * (j % kRedPerEpilogue);
      const uint32_t rphase = (j / kRedPerEpilogue) & 1;
      if (pend_n > 0) {
        const bool ready = __shfl_sync(0xffffffffu, lane == 0 ? mbar_test(&sm.red_full[rb], rphase) : false, 0);
        if (!ready) flush();
      }
      mbar_wait(&sm.red_full[rb], rphase);
      const int4 info = sm.red_info[rb];
      if (info.x == kUnitEnd) break;
      ++j;
      float4 vs[kUnitStrips];
#pragma unroll
      for (int j2 = 0; j2 < kUnitStrips; ++j2) {
        float4 v = sm.red[rb][0][lane][j2];
#pragma unroll
        for (int w = 1; w < kConsumerWarps; ++w) {
          const float4 t = sm.red[rb][w][lane][j2];
          v.x += t.x;
          v.y += t.y;
          v.z += t.z;
          v.w += t.w;
        }
        vs[j2] = v;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.red_empty[rb]);
      const bool g1 = info.x == kUnitGemm1;
      const int job = info.y;
      const int key = 2 * job + info.x;
      if (key != cur_key) {
        cur_key = key;
        e = sm.job_expert[job];
        row0 = sm.job_row[job];
        rows = sm.job_rows[job];
        scale0 = (g1 ? p.gs13[2 * e] : p.gs2[e]) * kDequantCompensation;
        scale1 = (g1 ? p.gs13[2 * e + 1] : 0.0f) * kDequantCompensation;
      }
#pragma unroll 1
      for (int j2 = 0; j2 < kUnitStrips; ++j2) {
        const int strip = info.z + j2;
        float4 v = vs[0];
#pragma unroll
        for (int i = 1; i < kUnitStrips; ++i) v = i == j2 ? vs[i] : v;  // (registers, not a local array)
        // (row g, tokens 2tq, 2tq + 1), (row g + 8, tokens 2tq, 2tq + 1) of the strip.
        const float acc[4] = {v.x, v.y, v.z, v.w};
        if (g1) {
          // Rows g / g + 8 of the strip are gate / up of intermediate column 8 strip + g.
          const int col = strip * 8 + g;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = 2 * tq + h;
            if (n < rows) {
              const float gate = acc[h] * scale0;
              const float up = acc[2 + h] * scale1;
              p.inter[static_cast<size_t>(row0 + n) * p.I + col] = __float2bfloat16_rn(swiglu(gate, up));
            }
          }
        } else {
          const int c0 = strip * kStripRows + g, c1 = c0 + 8;
          const bool pre = p.apply_norm && p.weight_first && p.norm_w != nullptr;
          const float nw0 = pre ? __bfloat162float(__ldg(p.norm_w + c0)) : 1.0f;
          const float nw1 = pre ? __bfloat162float(__ldg(p.norm_w + c1)) : 1.0f;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = 2 * tq + h;
            const float y0 = acc[h] * scale0, y1 = acc[2 + h] * scale0;
            if (n < rows) {
              float* dst = p.y + static_cast<size_t>(row0 + n) * p.H;
              dst[c0] = y0;
              dst[c1] = y1;
            }
            // Sum of squares of the strip's 16 columns of token n (lanes with this tq).
            float q = (y0 * nw0) * (y0 * nw0) + (y1 * nw1) * (y1 * nw1);
            q += __shfl_xor_sync(0xffffffffu, q, 4);
            q += __shfl_xor_sync(0xffffffffu, q, 8);
            q += __shfl_xor_sync(0xffffffffu, q, 16);
            if (g == 0 && n < rows) p.ss[static_cast<size_t>(row0 + n) * cn.strips2 + strip] = q;
          }
        }
      }
      const int ctr = (g1 ? kWsDone1 : kWsDone2) + job;
      if (pend_n > 0 && ctr != pend_ctr) flush();
      pend_ctr = ctr;
      ++pend_n;
    }
    flush();
  } else if (warp < kConsumerWarps) {
    // ------------------------------- consumers ------------------------------
    const int g = lane / 4, tq = lane % 4;
    uint32_t bfrag[kMaxStagesPerWarp][4][2];
    int cur_key = -1;
    int slot = 0, rb = 0;
    uint32_t phase = 0, rphase = 0;

    // B fragments of this warp's K range for the job's tokens (x rows, or its intermediate once GEMM1 is done).
    // `seen`: the producer found the inputs complete, so nothing is waited for.
    auto load_b = [&](bool g1, int job, bool seen) {
      const int rows = sm.job_rows[job], row0 = sm.job_row[job];
      if (!g1 && !seen) {
        if (lane == 0) wait_count(&p.ws[kWsDone1 + job], cn.units1);
        __syncwarp();
      }
      const __nv_bfloat16* src = nullptr;
      if (g < rows) {
        const int row = row0 + g;
        if (g1) {
          const int t = sm.row_slot[row] / p.topk;
          if (p.xn != nullptr) {
            if (!seen) wait_count(&p.ws[kWsNormed + t], 1);
            src = p.xn + static_cast<size_t>(t) * p.H;
          } else {
            src = p.x + static_cast<size_t>(t) * p.H;
          }
        } else {
          src = p.inter + static_cast<size_t>(row) * p.I;
        }
      }
      const int K = g1 ? p.H : p.I;
      const int spw = K / kKAlign;
      // KPERM: lane t's B operand of a stage is elements 16 t .. 16 t + 15.
      const int k0 = warp * spw * kBlockK + 16 * tq;
#pragma unroll
      for (int st = 0; st < kMaxStagesPerWarp; ++st) {
        uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
        if (src != nullptr && st < spw) {
          lo = ld_cg_u32x4(src + k0 + st * kBlockK);
          hi = ld_cg_u32x4(src + k0 + st * kBlockK + 8);
        }
        bfrag[st][0][0] = lo.x;
        bfrag[st][0][1] = lo.y;
        bfrag[st][1][0] = lo.z;
        bfrag[st][1][1] = lo.w;
        bfrag[st][2][0] = hi.x;
        bfrag[st][2][1] = hi.y;
        bfrag[st][3][0] = hi.z;
        bfrag[st][3][1] = hi.w;
      }
    };

    // Combine unit: out[t, chunk] = sum_k w_k * post_norm(y_k), in slot order.
    // Once the token's routes are complete, y and the sums of squares are
    // fetched together (one L2 round trip), then reduced.
    auto combine = [&](int t, int chunk) {
      constexpr int kHeld = 8;  // routes whose y is fetched up front
      const int* slot_row = sm.slot_row + t * p.topk;
      const int c0 = chunk * kCombineCols + tid * 4;
      const bool live = c0 < p.H;
      // (The inputs that do not depend on the experts load while they finish.)
      float nw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      if (live && p.apply_norm && p.norm_w != nullptr) {
#pragma unroll
        for (int i = 0; i < 4; ++i) nw[i] = __bfloat162float(__ldg(p.norm_w + c0 + i));
      }
      float held_w[kHeld];
#pragma unroll
      for (int k = 0; k < kHeld; ++k) held_w[k] = k < p.topk ? p.topk_w[t * p.topk + k] : 0.0f;
      for (int k = warp; k < p.topk; k += kConsumerWarps) {
        const int row = slot_row[k];
        if (row >= 0 && lane == 0) wait_count(&p.ws[kWsDone2 + sm.row_job[row]], cn.units2);
      }
      named_barrier_sync(1, kConsumerThreads);
      float4 yv[kHeld];
#pragma unroll
      for (int k = 0; k < kHeld; ++k) {
        const int row = k < p.topk ? slot_row[k] : -1;
        yv[k] = (row >= 0 && live) ? ld_cg_f32x4(p.y + static_cast<size_t>(row) * p.H + c0) : make_float4(0, 0, 0, 0);
      }
      if (p.apply_norm) {
        for (int k = warp; k < p.topk; k += kConsumerWarps) {
          const int row = slot_row[k];
          if (row < 0) continue;
          float sq = 0.0f;
          for (int i = lane; i < cn.strips2; i += 32) sq += ld_cg_f32(p.ss + static_cast<size_t>(row) * cn.strips2 + i);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
          if (lane == 0) sm.inv_rms[k] = rsqrtf(sq / static_cast<float>(p.H) + p.eps);
        }
      }
      named_barrier_sync(1, kConsumerThreads);
      if (live) {
        const bool pre = p.apply_norm && p.weight_first, post = p.apply_norm && !p.weight_first;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto add = [&](int k, const float4& v, float weight) {
          const float rs = p.apply_norm ? sm.inv_rms[k] : 1.0f;
          const float ys[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float x = pre ? ys[i] * nw[i] : ys[i];
            x *= rs;
            if (post) x *= nw[i];
            acc[i] += x * weight;
          }
        };
#pragma unroll
        for (int k = 0; k < kHeld; ++k) {
          if (k < p.topk && slot_row[k] >= 0) add(k, yv[k], held_w[k]);
        }
        for (int k = kHeld; k < p.topk; ++k) {
          const int row = slot_row[k];
          if (row >= 0) add(k, ld_cg_f32x4(p.y + static_cast<size_t>(row) * p.H + c0), p.topk_w[t * p.topk + k]);
        }
        __nv_bfloat162 lo = __floats2bfloat162_rn(acc[0], acc[1]);
        __nv_bfloat162 hi = __floats2bfloat162_rn(acc[2], acc[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&lo);
        packed.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(t) * p.H + c0) = packed;
      }
      named_barrier_sync(1, kConsumerThreads);  // inv_rms is reused by the next combine unit
    };

    auto next_red = [&] {
      if (++rb == kRedBufs) {
        rb = 0;
        rphase ^= 1;
      }
    };
    bool lb_pending = false;
    while (true) {
      mbar_wait(&sm.ann[slot], phase);
      const int4 info = sm.slot_info[slot];
      if (info.x == kUnitEnd) break;
      int spw = 0;
      if (info.x != kUnitCombine) {
        const bool g1 = info.x == kUnitGemm1;
        const int job = info.y;
        const int key = 2 * job + info.x;
        if (key != cur_key) {
          load_b(g1, job, sm.slot_seen[slot] != 0);
          cur_key = key;
          lb_pending = true;
        }
        spw = (g1 ? p.H : p.I) / kKAlign;
      }
      mbar_wait(&sm.full[slot], phase);
      if (lb_pending) {
        // A new job's B fragments: wait for their loads here, once the strip has landed.
        uint32_t x = 0;
#pragma unroll
        for (int st = 0; st < kMaxStagesPerWarp; ++st) x ^= bfrag[st][0][0] ^ bfrag[st][3][1];
        asm volatile("" ::"r"(x));
        lb_pending = false;
      }
      if (info.x == kUnitCombine) {
        combine(info.y, info.z);
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
      } else {
        const uint8_t* base = ring + slot * p.slot_bytes;
        const int K = spw * kKAlign;
        const uint32_t k16 = 16u + static_cast<uint32_t>(p.H >> 30);  // 16, opaque to ptxas
        mbar_wait(&sm.red_empty[rb], rphase ^ 1);
        // One strip at a time, each partial written as it completes: a loop, so
        // the unrolled strip code is fetched once when the launch starts cold.
#pragma unroll 1
        for (int j2 = 0; j2 < kUnitStrips; ++j2) {
          const uint8_t* codes = base + j2 * (kStripRows / 2) * K + warp * spw * kStripCodeBytesPerStage + lane * 16;
          const uint8_t* scales =
              base + p.code_region + j2 * (kStripRows / 16) * K + warp * spw * kStripScaleBytesPerStage + lane * 2;
          float a[4][4] = {};
          // Both GEMMs at the full K (the common shape): a branch on kernel parameters, uniform over the launch, in
          // front of the dispatch on the unit's stage count (a compare chain with divergence handling per strip).
          if (p.H == kMaxK && p.I == kMaxK) {
            strip_mma<kMaxStagesPerWarp>(codes, scales, bfrag, a, k16);
          } else {
            switch (spw) {
#define SMALL_MOE_CASE(n)                       \
  case n:                                       \
    strip_mma<n>(codes, scales, bfrag, a, k16); \
    break;
              SMALL_MOE_CASE(1)
              SMALL_MOE_CASE(2)
              SMALL_MOE_CASE(3)
              SMALL_MOE_CASE(4)
              SMALL_MOE_CASE(5)
              SMALL_MOE_CASE(6)
              SMALL_MOE_CASE(7)
              SMALL_MOE_CASE(8)
#undef SMALL_MOE_CASE
            }
          }
          sm.red[rb][warp][lane][j2] = make_float4((a[0][0] + a[1][0]) + (a[2][0] + a[3][0]),
                                                   (a[0][1] + a[1][1]) + (a[2][1] + a[3][1]),
                                                   (a[0][2] + a[1][2]) + (a[2][2] + a[3][2]),
                                                   (a[0][3] + a[1][3]) + (a[2][3] + a[3][3]));
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
        if (tid == 0) sm.red_info[rb] = info;
        __syncwarp();  // the warp's partials, then one release arrival per warp
        if (lane == 0) mbar_arrive(&sm.red_full[rb]);
        next_red();
      }
      if (++slot == p.ring_slots) {
        slot = 0;
        phase ^= 1;
      }
    }
    // Tell every epilogue warp there is nothing more (the next kEpilogueWarps buffers are one per warp).
    for (int i = 0; i < kEpilogueWarps; ++i) {
      mbar_wait(&sm.red_empty[rb], rphase ^ 1);
      if (tid == 0) sm.red_info[rb] = make_int4(kUnitEnd, 0, 0, 0);
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.red_full[rb]);
      next_red();
    }
  }

  // The last CTA to finish zeroes the workspace for the next launch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    sm.last_cta = atomicAdd(&p.ws[kWsExit], 1) == static_cast<int>(gridDim.x) - 1;
  }
  __syncthreads();
  if (sm.last_cta) {
    for (int i = tid; i < kWsInts; i += blockDim.x) p.ws[i] = 0;
  }
}

}  // namespace small_moe

// ---- Host entry points ----
inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled_fn() {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

// [rows, K] row-major BF16, boxes of box_rows x 64 with the 128B swizzle.
inline void encode_act_map(CUtensorMap* map, const void* base, int64_t rows, int64_t K, int box_rows) {
  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(K * 2)};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(kBlockK), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t estride[2] = {1, 1};
  const CUresult res = encode_tiled_fn()(
      map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      gdim,
      gstride,
      box,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
}

// Repacked weights [strips][stages][bytes_per_stage] as uint32, boxes of
// kStripsPerTile strips x box_stages stages x one stage.
inline void encode_weight_map(
    CUtensorMap* map, const void* base, int64_t strips, int64_t stages, int bytes_per_stage, int box_stages) {
  const cuuint64_t gdim[3] = {
      static_cast<cuuint64_t>(bytes_per_stage / 4), static_cast<cuuint64_t>(stages), static_cast<cuuint64_t>(strips)};
  const cuuint64_t gstride[2] = {
      static_cast<cuuint64_t>(bytes_per_stage), static_cast<cuuint64_t>(bytes_per_stage) * stages};
  const cuuint32_t box[3] = {
      static_cast<cuuint32_t>(bytes_per_stage / 4), static_cast<cuuint32_t>(box_stages), kStripsPerTile};
  const cuuint32_t estride[3] = {1, 1, 1};
  const CUresult res = encode_tiled_fn()(
      map,
      CU_TENSOR_MAP_DATA_TYPE_UINT32,
      3,
      const_cast<void*>(base),
      gdim,
      gstride,
      box,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled (weights) failed: ", static_cast<int>(res));
}

inline cudaStream_t stream_of(const tvm::ffi::TensorView& t) {
  return host::LaunchKernel::resolve_device(t.device());
}

template <typename T>
inline T* ptr(const tvm::ffi::TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}

inline void route(
    tvm::ffi::TensorView topk_ids,      // [T, topk] int32
    tvm::ffi::TensorView expert_map,    // [num_global] int32 or empty
    tvm::ffi::TensorView slot_row,      // [T * topk] int32
    tvm::ffi::TensorView route_token,   // [T * topk] int32
    tvm::ffi::TensorView tiles,         // [max_tiles, 8] int32
    tvm::ffi::TensorView wide_tiles,    // [max_wide_tiles, 8] int32 (empty unless wide_n > 0)
    tvm::ffi::TensorView num_tiles,     // [1] int32, or [2] with wide_n > 0
    tvm::ffi::TensorView sync,          // int32, zeroed (may be empty)
    tvm::ffi::TensorView block_counts,  // int32 [ceil(T * topk / seg_slots) * num_local] (multi-CTA only)
    int64_t num_global,
    int64_t local_start,
    int64_t num_local,
    int64_t block_n,
    int64_t seg_slots,  // 0: one CTA
    int64_t wide_n,     // 0: one tile list; else the per-expert split of RouteParams
    int64_t wide_min_rows,
    int64_t hot_rows,
    int64_t auto_plan,  // price the plans and emit the cheapest
    int64_t wide_units1,  // work items per wide tile: GEMM1, GEMM2
    int64_t wide_units2,
    tvm::ffi::TensorView num_valid) {  // [1] int32 real token count, or empty
  RouteParams p{};
  p.topk_ids = ptr<const int32_t>(topk_ids);
  p.num_valid = num_valid.numel() > 0 ? ptr<const int32_t>(num_valid) : nullptr;
  p.expert_map = expert_map.numel() > 0 ? ptr<const int32_t>(expert_map) : nullptr;
  p.num_slots = static_cast<int32_t>(topk_ids.numel());
  p.topk = static_cast<int32_t>(topk_ids.size(1));
  p.num_global = static_cast<int32_t>(num_global);
  p.local_start = static_cast<int32_t>(local_start);
  p.num_local = static_cast<int32_t>(num_local);
  p.block_n = static_cast<int32_t>(block_n);
  p.wide_n = static_cast<int32_t>(wide_n);
  p.wide_min_rows = static_cast<int32_t>(wide_min_rows);
  p.hot_rows = static_cast<int32_t>(std::max<int64_t>(hot_rows, 1));
  p.auto_plan = static_cast<int32_t>(auto_plan);
  p.wide_grid = static_cast<int32_t>(host::runtime::get_sm_count(topk_ids.device().device_id));
  p.wide_units[0] = static_cast<int32_t>(wide_units1);
  p.wide_units[1] = static_cast<int32_t>(wide_units2);
  host::RuntimeCheck(
      wide_n == 0 || (num_tiles.numel() >= 2 && wide_min_rows >= 0 && wide_min_rows < wide_n), "bad tile split");
  p.wide_tiles = wide_n > 0 ? ptr<Tile>(wide_tiles) : nullptr;
  p.slot_row = ptr<int32_t>(slot_row);
  p.route_token = ptr<int32_t>(route_token);
  p.tiles = ptr<Tile>(tiles);
  p.num_tiles = ptr<int32_t>(num_tiles);
  p.sync = sync.numel() > 0 ? ptr<int32_t>(sync) : nullptr;
  p.sync_len = static_cast<int32_t>(sync.numel());
  const size_t smem = static_cast<size_t>(kRouteWarps) * num_local * sizeof(int32_t);
  host::RuntimeCheck(smem <= 200 * 1024, "too many local experts for the routing kernel");
  const cudaStream_t stream = stream_of(topk_ids);
  if (seg_slots <= 0) {
    host::runtime::set_max_dynamic_smem_per_device<route_kernel<kRouteWhole>>(topk_ids.device(), 200 * 1024);
    host::LaunchKernel(1, kRouteThreads, stream, smem).enable_pdl()(route_kernel<kRouteWhole>, p);
  } else {
    p.seg_slots = static_cast<int32_t>(seg_slots);
    p.block_counts = ptr<int32_t>(block_counts);
    const int blocks = static_cast<int>((p.num_slots + seg_slots - 1) / seg_slots);
    host::RuntimeCheck(block_counts.numel() >= static_cast<int64_t>(blocks) * num_local, "block_counts too small");
    host::runtime::set_max_dynamic_smem_per_device<route_kernel<kRouteCount>>(topk_ids.device(), 200 * 1024);
    host::runtime::set_max_dynamic_smem_per_device<route_kernel<kRouteAssign>>(topk_ids.device(), 200 * 1024);
    if (blocks > 0) {
      host::LaunchKernel(blocks, kRouteThreads, stream, smem).enable_pdl()(route_kernel<kRouteCount>, p);
      host::LaunchKernel(1, kRouteThreads, stream, 0).enable_pdl()(route_scan_kernel, p);
      host::LaunchKernel(blocks, kRouteThreads, stream, smem).enable_pdl()(route_kernel<kRouteAssign>, p);
    }
  }
  host::RuntimeDeviceCheck(cudaGetLastError());
}

inline void phase_tiles(
    tvm::ffi::TensorView tiles,        // [n, 8] int32 wide tiles
    tvm::ffi::TensorView num_tiles,    // [1] int32
    tvm::ffi::TensorView route_token,  // int32
    tvm::ffi::TensorView lists,        // [4 * n + 1, 8] int32
    tvm::ffi::TensorView sizes,        // [4] int32
    int64_t split_in,
    int64_t split_out,
    int64_t units,
    int64_t grid) {
  PhaseParams p{ptr<const Tile>(tiles), ptr<const int32_t>(num_tiles), ptr<const int32_t>(route_token), ptr<Tile>(lists), ptr<int32_t>(sizes)};
  p.n = static_cast<int32_t>(tiles.size(0));
  p.split[0] = static_cast<int32_t>(split_in), p.split[1] = static_cast<int32_t>(split_out);
  p.units = static_cast<int32_t>(units), p.grid = static_cast<int32_t>(grid);
  host::RuntimeCheck(p.n <= kPhaseMaxTiles && lists.size(0) > 4 * p.n && sizes.numel() >= 4, "unsupported phase tile lists");
  host::LaunchKernel(1, kRouteThreads, stream_of(tiles), 0).enable_pdl()(phase_tiles_kernel, p);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

inline void gather(
    tvm::ffi::TensorView x,            // [T, K] bf16
    tvm::ffi::TensorView slot_row,     // [T * topk] int32
    tvm::ffi::TensorView xg,           // [>= routes, K] bf16
    tvm::ffi::TensorView norm_weight,  // [K] bf16, or empty: no pre-norm
    double eps,
    int64_t topk) {
  const int T = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  host::RuntimeCheck(K % kBlockK == 0 && 2 * (K / kBlockK) <= kGatherMaxThreads, "K must be a multiple of 64, at most 8192");
  host::RuntimeCheck(topk <= 32, "top-k above 32 is not supported");
  host::RuntimeCheck(norm_weight.numel() == 0 || norm_weight.numel() == K, "pre-norm weight size mismatch");
  if (T == 0) return;
  const int threads = std::max(32, (2 * (K / kBlockK) + 31) / 32 * 32);
  host::LaunchKernel(T, threads, stream_of(x), 0)
      .enable_pdl()(
          gather_kernel, ptr<const __nv_bfloat16>(x), ptr<const int32_t>(slot_row), ptr<__nv_bfloat16>(xg),
          norm_weight.numel() > 0 ? ptr<const __nv_bfloat16>(norm_weight) : nullptr, static_cast<float>(eps),
          static_cast<int32_t>(topk), K);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

template <int kBlockN, bool kGated, int kTiles>
inline void grouped_gemm(
    tvm::ffi::TensorView act,           // [R, K] bf16, route-ordered rows
    tvm::ffi::TensorView codes,         // [E, n_rows, K / 2] uint8 (repacked)
    tvm::ffi::TensorView scales,        // [E, n_rows, K / 16] (repacked e5m3)
    tvm::ffi::TensorView global_scale,  // [E, 2] or [E] fp32
    tvm::ffi::TensorView out,           // [R, n_rows / (1 + gated)] bf16
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    int64_t max_tiles) {
  using Cfg = GemmConfig<kBlockN, kTiles, kGated>;
  GemmParams p{};
  p.codes = ptr<const uint8_t>(codes);
  p.scales = ptr<const uint8_t>(scales);
  p.global_scale = ptr<const float>(global_scale);
  p.out = ptr<__nv_bfloat16>(out);
  p.tiles = ptr<const Tile>(tiles);
  p.num_tiles = ptr<const int32_t>(num_tiles);
  p.K = static_cast<int32_t>(act.size(1));
  p.n_rows = static_cast<int32_t>(codes.size(1));
  host::RuntimeCheck(
      p.K % (2 * Cfg::kChunksPerSlot * kBlockK) == 0, "K must be a multiple of 128 x the chunks per pipeline slot");
  host::RuntimeCheck(p.n_rows % (kBlockM * kTiles) == 0, "weight rows must be a multiple of 128 x the tiles per item");
  host::RuntimeCheck(codes.size(2) * 2 == p.K, "weight / activation K mismatch");
  constexpr auto kernel = grouped_gemm_kernel<kBlockN, kGated, kTiles>;
  host::runtime::set_max_dynamic_smem_per_device<kernel>(act.device(), Cfg::kSmemBytes);
  const int64_t max_items = max_tiles * (p.n_rows / (kBlockM * kTiles));
  const int64_t sms = host::runtime::get_sm_count(act.device().device_id);
  const int grid = static_cast<int>(std::min<int64_t>(sms, max_items));
  if (grid <= 0) return;
  encode_act_map(&p.act_map, act.data_ptr(), act.size(0), p.K, kBlockN);
  const int64_t strips = codes.size(0) * (p.n_rows / kStripRows);
  encode_weight_map(&p.code_map, codes.data_ptr(), strips, p.K / kBlockK, kStripCodeBytesPerStage, Cfg::kChunksPerSlot);
  encode_weight_map(
      &p.scale_map, scales.data_ptr(), strips, p.K / kBlockK, kStripScaleBytesPerStage, Cfg::kChunksPerSlot);
  host::LaunchKernel(grid, kNumThreads, stream_of(act), Cfg::kSmemBytes).enable_pdl()(kernel, p);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

inline void fill_stream_side(
    StreamSide& s,
    const tvm::ffi::TensorView& act,
    const tvm::ffi::TensorView& codes,
    const tvm::ffi::TensorView& scales,
    const tvm::ffi::TensorView& global_scale,
    const tvm::ffi::TensorView& out,
    int sub,
    int slots) {
  s.codes = ptr<const uint8_t>(codes);
  s.scales = ptr<const uint8_t>(scales);
  s.global_scale = ptr<const float>(global_scale);
  s.out = ptr<__nv_bfloat16>(out);
  s.K = static_cast<int32_t>(act.size(1));
  s.n_rows = static_cast<int32_t>(codes.size(1));
  host::RuntimeCheck(s.K % (sub * kBlockK * slots) == 0, "K must span whole pipeline ring cycles");
  host::RuntimeCheck(s.n_rows % kBlockM == 0, "weight rows must be a multiple of 128");
  host::RuntimeCheck(codes.size(2) * 2 == s.K, "weight / activation K mismatch");
  for (int i = 0; i < kStreamWidths; ++i) {
    encode_act_map(&s.act_map[i], act.data_ptr(), act.size(0), s.K, 8 << i);
  }
  const int64_t strips = codes.size(0) * (s.n_rows / kStripRows);
  encode_weight_map(&s.code_map, codes.data_ptr(), strips, s.K / kBlockK, kStripCodeBytesPerStage, sub);
  encode_weight_map(&s.scale_map, scales.data_ptr(), strips, s.K / kBlockK, kStripScaleBytesPerStage, sub);
}

// Both GEMMs in one launch: inter = SwiGLU(xg @ W13^T), then y = inter @ W2^T
// written over xg.
template <int kSub, int kMaxN, int kGroup>
inline void stream_moe(
    tvm::ffi::TensorView xg_y,      // [R, H] bf16: gathered input in, y out
    tvm::ffi::TensorView inter,     // [R, I] bf16
    tvm::ffi::TensorView w13,       // [E, 2I, H / 2] (repacked)
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w13_global_scale,  // [E, 2]
    tvm::ffi::TensorView w2,        // [E, H, I / 2] (repacked)
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView w2_global_scale,   // [E]
    tvm::ffi::TensorView tiles,     // routed with block_n <= 64
    tvm::ffi::TensorView num_tiles,
    tvm::ffi::TensorView sync,      // [1 + max_tiles] int32, zeroed by the router
    int64_t max_tiles) {
  using Cfg = StreamConfig<kSub, kMaxN, kGroup>;
  StreamParams p{};
  fill_stream_side(p.side[0], xg_y, w13, w13_scale, w13_global_scale, inter, kSub, Cfg::kSlots);
  fill_stream_side(p.side[1], inter, w2, w2_scale, w2_global_scale, xg_y, kSub, Cfg::kSlots);
  host::RuntimeCheck(p.side[0].n_rows == 2 * p.side[1].K && p.side[1].n_rows == p.side[0].K, "W13 / W2 shape mismatch");
  host::RuntimeCheck(sync.numel() >= 1 + max_tiles, "sync buffer too small");
  p.tiles = ptr<const Tile>(tiles);
  p.num_tiles = ptr<const int32_t>(num_tiles);
  p.sync = ptr<int32_t>(sync);
  p.sixteen = 16;
  constexpr auto kernel = stream_moe_kernel<Cfg>;
  host::runtime::set_max_dynamic_smem_per_device<kernel>(xg_y.device(), Cfg::kSmemBytes);
  const int64_t max_items = max_tiles * ((p.side[0].n_rows + kStreamUnitTiles * kBlockM - 1) / (kStreamUnitTiles * kBlockM));
  const int64_t sms = host::runtime::get_sm_count(xg_y.device().device_id);
  const int grid = static_cast<int>(std::min<int64_t>(sms, max_items));
  if (grid <= 0) return;
  host::LaunchKernel(grid, kStreamThreads, stream_of(xg_y), Cfg::kSmemBytes).enable_pdl()(kernel, p);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

inline void finalize(
    tvm::ffi::TensorView y,             // [R, H] bf16
    tvm::ffi::TensorView slot_row,      // [T * topk] int32
    tvm::ffi::TensorView topk_weights,  // [T, topk] fp32
    tvm::ffi::TensorView norm_weight,   // [H] bf16 or empty
    tvm::ffi::TensorView out,           // [T, H] bf16
    double eps,
    bool apply_norm,
    bool weight_first) {
  FinalizeParams p{};
  p.y = ptr<const __nv_bfloat16>(y);
  p.slot_row = ptr<const int32_t>(slot_row);
  p.topk_weights = ptr<const float>(topk_weights);
  p.norm_weight = norm_weight.numel() > 0 ? ptr<const __nv_bfloat16>(norm_weight) : nullptr;
  p.out = ptr<__nv_bfloat16>(out);
  p.H = static_cast<int32_t>(out.size(1));
  p.topk = static_cast<int32_t>(topk_weights.size(1));
  p.eps = static_cast<float>(eps);
  p.apply_norm = apply_norm;
  p.weight_first = weight_first;
  p.T = static_cast<int32_t>(out.size(0));
  host::RuntimeCheck(p.H % kFinalizeVec == 0 && p.H <= 1024 * kFinalizeVec, "unsupported hidden size");
  host::RuntimeCheck(p.topk <= 32, "top-k above 32 is not supported");
  if (p.T == 0) return;
  // Three CTAs per SM hold their rings; one wave of CTAs while it covers the tokens.
  const int wave = 3 * static_cast<int>(host::runtime::get_sm_count(out.device().device_id));
  p.tokens = std::clamp((p.T + wave - 1) / wave, 1, std::min(32, kFinalizeSlots / p.topk));
  const int grid = (p.T + p.tokens - 1) / p.tokens;
  // Up to H = 4096 (Muse Spark's expert width) two groups per thread: absent groups add exact zeros to the sums.
  if (p.H <= 512 * kFinalizeVec) {
    const size_t smem = kFinalizeRing * 2 * kFinalizeThreads * kFinalizeVec * 2;
    host::runtime::set_max_dynamic_smem_per_device<finalize_kernel<2>>(out.device(), smem);
    host::LaunchKernel(grid, kFinalizeThreads, stream_of(out), smem).enable_pdl()(finalize_kernel<2>, p);
  } else {
    const size_t smem = kFinalizeRing * 4 * kFinalizeThreads * kFinalizeVec * 2;
    host::runtime::set_max_dynamic_smem_per_device<finalize_kernel<4>>(out.device(), smem);
    host::LaunchKernel(grid, kFinalizeThreads, stream_of(out), smem).enable_pdl()(finalize_kernel<4>, p);
  }
  host::RuntimeDeviceCheck(cudaGetLastError());
}

inline void fused_small(
    tvm::ffi::TensorView x,             // [T, H] bf16
    tvm::ffi::TensorView topk_ids,      // [T, topk] int32
    tvm::ffi::TensorView topk_weights,  // [T, topk] fp32
    tvm::ffi::TensorView expert_map,    // [num_global] int32 or empty
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w13_global_scale,  // [E, 2] fp32
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView w2_global_scale,  // [E] fp32
    tvm::ffi::TensorView norm_weight,      // [H] bf16 or empty
    tvm::ffi::TensorView pre_norm_weight,  // [H] bf16 or empty
    tvm::ffi::TensorView xn,               // [T, H] bf16 (written), or empty without a pre-norm
    tvm::ffi::TensorView inter,            // [T * topk, I] bf16
    tvm::ffi::TensorView y,                // [T * topk, H] fp32
    tvm::ffi::TensorView ss,               // [T * topk, H / 16] fp32
    tvm::ffi::TensorView out,              // [T, H] bf16
    tvm::ffi::TensorView workspace,        // [small_moe::kWsInts] int32, zero
    int64_t num_global,
    int64_t local_start,
    double eps,
    double pre_eps,
    bool apply_norm,
    bool weight_first) {
  using namespace small_moe;
  Params p{};
  p.x = ptr<const __nv_bfloat16>(x);
  p.topk_ids = ptr<const int32_t>(topk_ids);
  p.topk_w = ptr<const float>(topk_weights);
  p.expert_map = expert_map.numel() > 0 ? ptr<const int32_t>(expert_map) : nullptr;
  p.w13_codes = ptr<const uint8_t>(w13);
  p.w13_scales = ptr<const uint8_t>(w13_scale);
  p.gs13 = ptr<const float>(w13_global_scale);
  p.w2_codes = ptr<const uint8_t>(w2);
  p.w2_scales = ptr<const uint8_t>(w2_scale);
  p.gs2 = ptr<const float>(w2_global_scale);
  p.norm_w = norm_weight.numel() > 0 ? ptr<const __nv_bfloat16>(norm_weight) : nullptr;
  p.pre_norm_w = pre_norm_weight.numel() > 0 ? ptr<const __nv_bfloat16>(pre_norm_weight) : nullptr;
  p.xn = p.pre_norm_w != nullptr ? ptr<__nv_bfloat16>(xn) : nullptr;
  p.inter = ptr<__nv_bfloat16>(inter);
  p.y = ptr<float>(y);
  p.ss = ptr<float>(ss);
  p.out = ptr<__nv_bfloat16>(out);
  p.ws = ptr<int32_t>(workspace);
  p.T = static_cast<int32_t>(x.size(0));
  p.H = static_cast<int32_t>(x.size(1));
  p.topk = static_cast<int32_t>(topk_ids.size(1));
  p.I = static_cast<int32_t>(w2.size(2) * 2);
  p.num_global = static_cast<int32_t>(num_global);
  p.local_start = static_cast<int32_t>(local_start);
  p.num_local = static_cast<int32_t>(w13.size(0));
  p.eps = static_cast<float>(eps);
  p.pre_eps = static_cast<float>(pre_eps);
  p.apply_norm = apply_norm;
  p.weight_first = weight_first;
  host::RuntimeCheck(
      p.pre_norm_w == nullptr || (pre_norm_weight.numel() == x.size(1) && xn.numel() == x.numel()),
      "small-batch MoE: pre-norm weight or output size");
  host::RuntimeCheck(p.T * p.topk <= kMaxSlots, "small-batch MoE: too many (token, slot) pairs");
  host::RuntimeCheck(p.topk <= kMaxTopK, "small-batch MoE: top-k above 32");
  host::RuntimeCheck(
      p.H % kKAlign == 0 && p.I % kKAlign == 0 && p.H <= kMaxK && p.I <= kMaxK,
      "small-batch MoE: hidden and intermediate sizes must be multiples of 512, at most 4096");
  host::RuntimeCheck(w13.size(1) == 2 * p.I && w13.size(2) * 2 == p.H && w2.size(1) == p.H, "weight shape mismatch");
  host::RuntimeCheck(p.num_local <= kMaxLocalExperts, "small-batch MoE: too many local experts");
  host::RuntimeCheck(workspace.numel() >= kWsInts, "small-batch MoE: workspace too small");
  const int kmax = std::max(p.H, p.I);
  p.code_region = kUnitStrips * (kStripRows / 2) * kmax;
  p.slot_bytes = kUnitStrips * (kStripRows / 2 + kStripRows / 16) * kmax;
  const int header = static_cast<int>((sizeof(Smem) + 127) / 128 * 128);
  p.ring_slots = std::min(kMaxRing, (kSmemBudget - header) / p.slot_bytes);
  host::RuntimeCheck(p.ring_slots >= 2, "small-batch MoE: not enough shared memory");
  host::RuntimeCheck(
      ((kConsumerWarps + 3) * p.num_local + p.num_global) * 4 <= p.ring_slots * p.slot_bytes,
      "small-batch MoE: routing scratch");
  const int smem = header + p.ring_slots * p.slot_bytes;
  host::runtime::set_max_dynamic_smem_per_device<fused_small_kernel>(x.device(), smem);
  const int grid = static_cast<int>(host::runtime::get_sm_count(x.device().device_id));
  host::LaunchKernel(grid, kThreads, stream_of(x), smem).enable_pdl()(fused_small_kernel, p);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace sglang::nvfp4_moe_sm90
