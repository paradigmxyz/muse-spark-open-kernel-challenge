// # routing, a token-parallel gather, and one persistent launch that runs both expert GEMMs (swap-AB: weights are the
// # wgmma register-A operand, dequantized in registers; tokens are the shared-memory B operand). This build reads the
// # expert bank in place in the WGS layout described under Provenance (the expert bank's single copy) instead of a
// # separate unit layout.
// #
// # Provenance. Derived from this patch's authors' unit-layout kernel (prefix pmb_). The WGS layout it reads, the DQ7 code decode, the
// # PRMT scale decode and the KPERM3 K order follow keell0renz/muse-open-kernel-challenge kernels/muse_moe_w4a16.py,
// # commit 8e30e1be994db4310794b8d04e90d18d895deb84 (Apache License 2.0; NOTICE: Copyright 2026 team keell0renz (Bohdan
// # Agarkov); portions Copyright vjeux, https://github.com/vjeux/okc-2026, commit f35a41e, Apache License 2.0).
// # Changes made here (Apache License 2.0): the unit-layout kernels moved onto that layout. The x gather writes
// # KPERM3 order; the consumers read WGS warpgroup pieces with DQ7 and per-step scale pairs, keeping the unit-layout
// # scale constant (scale x 2^118, so every BF16 operand is unchanged); phase 1 writes inter unpermuted (the bank's
// # gate / up rows are already in phase 2's K order). Each product equals the unit-layout kernel's on the same weights;
// # only the k16 grouping
// # (FP32 summation order) differs.
// #
// #   route   ids -> per-expert counts, each expert's rows padded to 128 (expert-contiguous layout), route -> row.
// #   gather  one block per token: its input row to every local route row, as the GEMM's SW128 K-major B operand.
// #   fused   phase 1: inter = SwiGLU(x @ W13^T * gs13); phase 2: y = BF16(inter @ W2^T * gs2) written per route.
// #           Tiles are 256 weight rows x NT tokens x 4096 K (NT 32 / 64 / 96 / 128), claimed largest first; a phase-2
// #           tile waits only for the 32 phase-1 tiles of its token block (per-block counters), never for a grid barrier.
//
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <atomic>
#include <mutex>
namespace sglang::expert_wgs {

#include <cuda_bf16.h>
#include <stdint.h>

#define PMB_KSLOT 36864  // weight ring slot: one WGS stage = 4 warpgroup pieces x 9,216 B = 256 rows x 256 K
#define PMB_XB 16384     // activation stage: up to 128 tokens x 64 K x 2 B
#define PMB_XST 5        // activation stages (64-K steps)
#define PMB_STG 67584    // epilogue staging: 128 token rows x 528 B
#define PMB_SMEM (2 * PMB_KSLOT + PMB_XST * PMB_XB + PMB_STG + 1024)  // + 1 KB for the 1024-byte alignment
#define PMB_SPIN_LIMIT (1u << 22)

__device__ __forceinline__ uint32_t pmb_s(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void pmb_mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(pmb_s(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void pmb_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pmb_s(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pmb_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(pmb_s(bar)) : "memory");
}
__device__ __forceinline__ uint32_t pmb_try_wait(uint32_t addr, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
  return ok;
}
// Consumers wait without a counter (it costs a register in the main loop); the producer's waits carry the guard:
// a lost phase stalls the producer too, which then traps instead of hanging the run.
__device__ __forceinline__ void pmb_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t a = pmb_s(bar);
  while (!pmb_try_wait(a, parity)) {
  }
}
__device__ __forceinline__ void pmb_wait_guard(uint64_t* bar, uint32_t parity) {
  const uint32_t a = pmb_s(bar);
  uint32_t n = 0;
  while (!pmb_try_wait(a, parity)) {
    if (++n == PMB_SPIN_LIMIT) asm volatile("trap;");
  }
}
__device__ __forceinline__ void pmb_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(pmb_s(dst)), "l"(src), "r"(bytes), "r"(pmb_s(bar)) : "memory");
}
// Expert weight tiles are read once per launch. The L2 evict-first hint keeps them from displacing the
// activations and outputs that are read again (the decode kernel's weight copies carry the same hint).
constexpr uint64_t kPmbEvictFirst = 0x12F0000000000000ull;
__device__ __forceinline__ void pmb_g2s_weights(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(pmb_s(dst)), "l"(src), "r"(bytes), "r"(pmb_s(bar)), "l"(kPmbEvictFirst) : "memory");
}
__device__ __forceinline__ void pmb_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void pmb_bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory");
}
// Programmatic dependent launch (pdl != 0; the launch carries cudaLaunchAttributeProgrammaticStreamSerialization):
// wait until the preceding grid completed and its writes are visible / let the next grid start launching. Behind a
// runtime branch so ptxas keeps loads of the predecessor's output below the wait (those use coherent loads too).
__device__ __forceinline__ void pmb_pdl_wait(int pdl) {
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pmb_pdl_trigger(int pdl) {
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// Four transposed 8x8 BF16 tiles to shared memory: lane 8 k + j gives the address of row j of tile k.
__device__ __forceinline__ void pmb_stmatrix_t4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pmb_bf16x2(float lo, float hi) {  // RN, lo in the low half (= two cvt.rn.bf16)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ int pmb_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void pmb_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void pmb_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void pmb_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
// Operand pins: keep register definitions of wgmma operands on their side of wgmma.fence / wait.
__device__ __forceinline__ void pmb_pin(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void pmb_pinf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

// SW128 K-major B descriptor: start >> 4, LBO unused, SBO = 1024 B (8 rows x 128 B), layout type 1 (128B swizzle).
__device__ __forceinline__ uint64_t pmb_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFFu) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

// a x (s.lo, s.lo) and a x (s.hi, s.hi), RN, no flush: ptxas folds each broadcast into the HMUL2 operand
// (.H0_H0 / .H1_H1), so one bf16x2 register carries both rows' scales.
__device__ __forceinline__ uint32_t pmb_bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pmb_bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
// One 32-bit word of WGS codes -> the four BF16x2 A registers of a k16 step (rows g, g+8), times the row scales
// (s2: row g's scale in the low half, row g + 8's in the high). DQ7 bit layout: code bits (m, e0, e1, s) of each half
// land at bits (6, 7, 8, 15) as e2m1 * 2^-126: 7 ALU + 2 IMAD.SHL per word (the unit layout needs 11).
__device__ __forceinline__ void pmb_deq7(uint32_t q, uint32_t s2, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = pmb_bmul_lo(q & M, s2);
  a[1] = pmb_bmul_hi((q * 16u) & M, s2);
  a[2] = pmb_bmul_lo(__funnelshift_l(q, q, 10) & M, s2);
  a[3] = pmb_bmul_hi(((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u), s2);
}
// Scale pair of k16 step j from a lane's 8 WGS scale bytes [j 4][h 2] (positive normal E4M3, the packer's fix-ups):
// bytes 2 j (row g) and 2 j + 1 (row g + 8) -> bf16x2 of scale * 2^118 = byte * 16 + 0x7700 per half (the unit layout's b'
// code gives the same BF16: b' = byte + 16, b' * 16 + 0x7600).
__device__ __forceinline__ uint32_t pmb_scale_pair(uint32_t sw, int j) {
  const uint32_t sb = (uint32_t)(j & 1) * 2u;
  return __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * 16u + 0x77007700u;
}
__device__ __forceinline__ void pmb_wgmma32(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void pmb_wgmma64(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void pmb_wgmma96(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
__device__ __forceinline__ void pmb_wgmma128(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

template <int NT> __device__ __forceinline__ void pmb_wgmma(float* d, const uint32_t* a, uint64_t desc) {
  if constexpr (NT == 32) pmb_wgmma32(d, a, desc);
  else if constexpr (NT == 64) pmb_wgmma64(d, a, desc);
  else if constexpr (NT == 96) pmb_wgmma96(d, a, desc);
  else pmb_wgmma128(d, a, desc);
}

// Tile schedule, built by every CTA from the per-expert route counts. Order (largest first, dynamic claim):
// all full 128-token blocks (expert-major), then each expert's partial block by decreasing size; the 256-row weight
// unit b varies fastest so concurrently claimed tiles share their token block (and expert weights) in L2.
struct PmbSched {
  int seg[33];     // first row of each expert's 128-row-padded segment
  int cnt[32];     // routes per expert
  int fpre[33];    // prefix count of full blocks
  int porder[32];  // experts with a partial block, by decreasing partial size
  int nfull, ntiles;
};
struct PmbTile { int e, b, r0, nt; };

template <int NB>
__device__ void pmb_sched_init(PmbSched& S, const int* __restrict__ count) {  // one thread
  int seg = 0, f = 0;
  for (int e = 0; e < 32; ++e) {
    const int c = __ldcg(count + e);
    S.cnt[e] = c;
    S.seg[e] = seg;
    S.fpre[e] = f;
    seg += (c + 127) & ~127;
    f += c >> 7;
  }
  S.seg[32] = seg;
  S.fpre[32] = f;
  S.nfull = f;
  int np = 0;
  for (int e = 0; e < 32; ++e) {
    const int rem = S.cnt[e] & 127;
    if (rem == 0) continue;
    int i = np++;
    while (i > 0 && (S.cnt[S.porder[i - 1]] & 127) < rem) {
      S.porder[i] = S.porder[i - 1];
      --i;
    }
    S.porder[i] = e;
  }
  S.ntiles = (f + np) * NB;
}

template <int NB>
__device__ __forceinline__ PmbTile pmb_decode(int tile, const PmbSched& S) {
  const int blk = tile / NB;
  int e, j, nv;
  if (blk < S.nfull) {
    e = 0;
    while (e < 31 && S.fpre[e + 1] <= blk) ++e;
    j = blk - S.fpre[e];
    nv = 128;
  } else {
    e = S.porder[blk - S.nfull];
    j = S.cnt[e] >> 7;
    nv = S.cnt[e] & 127;
  }
  PmbTile t;
  t.e = e;
  t.b = tile - blk * NB;
  t.r0 = S.seg[e] + 128 * j;
  t.nt = nv <= 32 ? 32 : (nv <= 64 ? 64 : (nv <= 96 ? 96 : 128));
  return t;
}

__shared__ float pmb_ep_gs[2];  // the tile's global scale, one copy per consumer warpgroup
__shared__ int pmb_ep_tile;     // tile staged for the copy warps (phase 1: t, phase 2: -2 - t; -1: no more)

// Marlin-compatible rounding (CMP). Stock Marlin's FP32 accumulator holds A * 2^-119 (A = the sum of x * e2m1 *
// block scale; this kernel's holds A * 2^-8): it is converted to BF16 and multiplied in BF16 by the global scale
// prepared as bf16(bf16(gs) * 2^119) (nvfp4_marlin_process_global_scale), overflow included.
__device__ __forceinline__ __nv_bfloat16 pmb_marlin_out(float acc, __nv_bfloat16 gsm) {
  return __hmul(__float2bfloat16_rn(ldexpf(acc, -111)), gsm);
}
// SGLang's act_and_mul SiLU as its fast-math build compiles it on sm_90: x / (1 + expf(-x)) * up.
__device__ __forceinline__ float pmb_stock_silu_mul(float g, float u) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(u), "f"(q));
  return r;
}

// One tile (256 weight rows x NT tokens x 4096 K) for the two consumer warpgroups, each owning two m64 subtiles.
// Weights come from a 2-slot ring of K-slots (4 K-steps each), activations from the 5-stage ring of 64-K steps; the
// ring positions (s, ph, wsl, wph) carry over from tile to tile. Per K-step: one conflict-free 128-bit code load per
// subtile, then batches of wgmma (two k16 slices per batch for tiles of up to 64 tokens, one above) with two A
// register buffers and wait_group 1; a K-slot's last batch drains with wait_group 0, then its weight slot and last
// activation stage are released (a release with a batch in flight made ptxas serialize the wgmma, C7513).
// Epilogue: each warpgroup stages its half of the tile (phase 2: transposed 8x8 tiles by stmatrix), then three
// producer warps copy it out while the consumers start the next tile. The hand-off uses named barriers over the
// consumers and the copy warps (no phase bit: a register live across the main loop serializes the wgmma, C7512):
// 2 = staged (consumers arrive, copy warps wait), 3 = staging buffer free (the reverse).
template <int PHASE, int NT, bool CMP>
__device__ __forceinline__ void pmb_tile(uint8_t* smem, uint8_t* stg, uint64_t* wfull, uint64_t* wempty,
                                         uint64_t* xfull, uint64_t* xempty, int& s, uint32_t& ph, int& wsl,
                                         uint32_t& wph, int tile) {
  constexpr int BS = NT <= 64 ? 2 : 1;  // k16 slices per wgmma batch
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, w = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][NT / 2];
#pragma unroll
  for (int ql = 0; ql < 2; ++ql)
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) acc[ql][i] = 0.f;
  // this lane's WGS warpgroup piece in a stage (subtile ql = m64 rows 64 (2 wg + ql): + ql * 9216); warp w's codes
  // [load group 4][warp 4][lane 32][16 B] and scales [warp 4][lane 32][8 B] inside it
  const uint32_t tofs = (2 * wg) * 9216;
  const uint32_t wbase = pmb_s(smem), xbase = wbase + 2 * PMB_KSLOT;
  uint32_t a[2][BS][2][4];  // [buffer][slice in the batch][subtile][register]
  int ps = 0;               // activation stage whose last batch may still be in flight
#pragma unroll 1
  for (int ks = 0; ks < 16; ++ks) {
    const int ws = wsl;
    pmb_wait(&wfull[ws], wph);
    const uint32_t sb = wbase + ws * PMB_KSLOT;
    uint32_t sp[2][4];  // per subtile, the scale pair of k16 step j: the same in each of the stage's 4 load groups
#pragma unroll
    for (int ql = 0; ql < 2; ++ql) {
      uint32_t sw0, sw1;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sw0), "=r"(sw1)
                   : "r"(sb + tofs + 8192 + w * 256 + lane * 8 + ql * 9216));
#pragma unroll
      for (int j = 0; j < 4; ++j) sp[ql][j] = pmb_scale_pair(j < 2 ? sw0 : sw1, j);
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      pmb_wait(&xfull[s], ph);
      const uint32_t xa = xbase + s * PMB_XB;
      const uint32_t wa = sb + tofs + st * 2048 + w * 512 + lane * 16;  // codes of load group st (+ ql * 9216)
      uint32_t cq[2][4];
#pragma unroll
      for (int ql = 0; ql < 2; ++ql)
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(cq[ql][0]), "=r"(cq[ql][1]), "=r"(cq[ql][2]), "=r"(cq[ql][3]) : "r"(wa + ql * 9216));
#pragma unroll
      for (int s4 = 0; s4 < 4; s4 += BS) {
        const int bf = (s4 / BS) % 2;
#pragma unroll
        for (int b = 0; b < BS; ++b)
#pragma unroll
          for (int ql = 0; ql < 2; ++ql) pmb_deq7(cq[ql][s4 + b], sp[ql][s4 + b], a[bf][b][ql]);
#pragma unroll
        for (int ql = 0; ql < 2; ++ql) {
#pragma unroll
          for (int b = 0; b < BS; ++b)
#pragma unroll
            for (int r = 0; r < 4; ++r) pmb_pin(a[bf][b][ql][r]);
#pragma unroll
          for (int i = 0; i < NT / 2; ++i) pmb_pinf(acc[ql][i]);
        }
        pmb_wg_fence();
#pragma unroll
        for (int b = 0; b < BS; ++b)
#pragma unroll
          for (int ql = 0; ql < 2; ++ql) pmb_wgmma<NT>(acc[ql], a[bf][b][ql], pmb_desc(xa + 32 * (s4 + b)));
        pmb_wg_commit();
        if (st == 3 && s4 == 4 - BS) pmb_wg_wait0();
        else asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
        for (int ql = 0; ql < 2; ++ql)
#pragma unroll
          for (int i = 0; i < NT / 2; ++i) pmb_pinf(acc[ql][i]);
        if (lane == 0) {
          if (s4 == 0 && st > 0) pmb_arrive(&xempty[ps]);  // the previous step's last batch is done
          if (st == 3 && s4 == 4 - BS) {                    // the whole K-slot is done
            pmb_arrive(&xempty[s]);
            pmb_arrive(&wempty[ws]);
          }
        }
      }
      ps = s;
      if (++s == PMB_XST) { s = 0; ph ^= 1; }
    }
    if (++wsl == 2) { wsl = 0; wph ^= 1; }
  }
  // Each warpgroup waits only for itself, reads the scale its leader stored at the tile's start (overwritten only
  // after barrier 3, which every thread of the warpgroup reaches after this read), then waits until the copy warps
  // have read the previous tile out of the staging buffer (3).
  pmb_bar(5 + wg, 128);
  const float gsv = pmb_ep_gs[wg];
  pmb_bar(3, 256 + 96);
  const float gsc = gsv * 256.f;  // the dequantized operand carries 2^-8
  // CMP: Marlin's global scale bf16(bf16(gs) * 2^119) (infinite if it overflows, as stock)
  const __nv_bfloat16 gsm = __float2bfloat16_rn(ldexpf(__bfloat162float(__float2bfloat16_rn(gsv)), 119));
  if constexpr (PHASE == 1) {
    // inter (B operand of phase 2): [K-step][row][128 B]; 16-byte chunk c of row r stored at c ^ (r & 7). Staged in
    // that final form. A tile covers 128 intermediate columns = K-steps 2 b and 2 b + 1 of inter (warpgroup wg stages
    // K-step 2 b + wg). WGS: the gate / up rows of tile position jl = 32 q + 8 w + g produce the inter value phase 2
    // multiplies at its stage column 128 b + jl (the bank's W13 row order), so column jl is written as is.
#pragma unroll
    for (int ql = 0; ql < 2; ++ql) {
      const int jl = 32 * (2 * wg + ql) + 8 * w + g;  // intermediate column within the tile (32 per subtile)
      const int P = jl & 63;
      uint8_t* base = stg + (jl >> 6) * (NT * 128) + 2 * (P & 7);
      const int pc = P >> 3;
#pragma unroll
      for (int i = 0; i < NT / 8; ++i)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int n = 8 * i + 2 * t + c;
          float gt = acc[ql][4 * i + c] * gsc, up = acc[ql][4 * i + 2 + c] * gsc;
          if constexpr (CMP) {  // Marlin's W13 output is BF16, then SGLang's act_and_mul (its fast-math SiLU)
            gt = __bfloat162float(pmb_marlin_out(acc[ql][4 * i + c], gsm));
            up = __bfloat162float(pmb_marlin_out(acc[ql][4 * i + 2 + c], gsm));
          }
          *reinterpret_cast<__nv_bfloat16*>(base + n * 128 + 16 * (pc ^ (n & 7))) =
              __float2bfloat16_rn(CMP ? pmb_stock_silu_mul(gt, up) : __fdividef(gt, 1.f + __expf(-gt)) * up);
        }
    }
    if (threadIdx.x == 0) pmb_ep_tile = tile;
  } else {
    // y rows: BF16(acc * gs2), staged [NT][528 B] (256 output columns + 16 pad bytes; warpgroup wg stages columns
    // 128 wg .. 128 wg + 127).
    if constexpr (!CMP) {
      // the accumulator fragment of (8 output columns) x (8 tokens) is an 8x8 tile with rows = columns; stored
      // transposed, row j of tile (i, h) = token 8 i + j, columns 16 w + 8 h .. + 7 of the subtile: 16 bytes of a
      // staging row. Same values as the scalar path below (cvt.rn.bf16x2 rounds each half as cvt.rn.bf16).
      const int k = lane >> 3, j = lane & 7;
#pragma unroll
      for (int ql = 0; ql < 2; ++ql) {
        const uint32_t cb = pmb_s(stg) + 2 * (64 * (2 * wg + ql) + 16 * w + 8 * (k & 1)) + (8 * (k >> 1) + j) * 528;
#pragma unroll
        for (int i = 0; i < NT / 8; i += 2)
          pmb_stmatrix_t4(cb + 8 * i * 528,
                          pmb_bf16x2(acc[ql][4 * i] * gsc, acc[ql][4 * i + 1] * gsc),
                          pmb_bf16x2(acc[ql][4 * i + 2] * gsc, acc[ql][4 * i + 3] * gsc),
                          pmb_bf16x2(acc[ql][4 * i + 4] * gsc, acc[ql][4 * i + 5] * gsc),
                          pmb_bf16x2(acc[ql][4 * i + 6] * gsc, acc[ql][4 * i + 7] * gsc));
      }
    } else {
#pragma unroll
      for (int ql = 0; ql < 2; ++ql) {
        const int o = 64 * (2 * wg + ql) + 16 * w + g;
#pragma unroll
        for (int i = 0; i < NT / 8; ++i)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int n = 8 * i + 2 * t + c;
            __nv_bfloat16* row = reinterpret_cast<__nv_bfloat16*>(stg + n * 528);
            row[o] = pmb_marlin_out(acc[ql][4 * i + c], gsm);  // bf16(bf16(acc) * bf16(gs)) as Marlin
            row[o + 8] = pmb_marlin_out(acc[ql][4 * i + 2 + c], gsm);
          }
      }
    }
    if (threadIdx.x == 0) pmb_ep_tile = -2 - tile;
  }
  pmb_bar_arrive(2, 256 + 96);
}

// Both phases in one persistent launch. The claim counter hands out every phase-1 tile before any phase-2 tile. The
// copy warps publish each phase-1 tile with one release on done[128-row token block]; a phase-2 tile's producer
// issues its first W2 K-slot, then waits until all 32 phase-1 units of its token block have published (done == 32)
// before copying inter. Phase-1 tiles never wait, and a producer issues all copies of its own phase-1 tiles before
// it claims a phase-2 tile, so every awaited tile completes and the wait always ends. Phase 2 then starts on finished
// blocks while other CTAs still run phase-1 tiles: no phase-1 tail, no second launch. Threads: two consumer
// warpgroups, then the producer warpgroup (warp 8, lane 0: copies; warps 9-11: copy-out).
template <bool CMP>
__global__ void __launch_bounds__(384, 1) pmb_fused_kernel(
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ xt,
    uint8_t* __restrict__ it, uint8_t* __restrict__ y, const int* __restrict__ count, const float* __restrict__ gs13,
    const float* __restrict__ gs2, int m_cap, int* __restrict__ claim, int* __restrict__ done,
    const int* __restrict__ row_route,  // each real y row goes to out[its route] ([T * 8][4096])
    int pdl) {  // programmatic launch: the producer's first activation copy waits for the gather kernel
  int pdl_wait = pdl;  // producer: the first activation copy has not waited yet
  extern __shared__ __align__(1024) uint8_t pmb_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(pmb_raw) + 1023) & ~(uintptr_t)1023);
  uint8_t* stg = smem + 2 * PMB_KSLOT + PMB_XST * PMB_XB;
  __shared__ __align__(8) uint64_t wfull[2], wempty[2], xfull[PMB_XST], xempty[PMB_XST];
  __shared__ int meta[PMB_XST];     // the tile of each activation stage (-1: no more)
  __shared__ float metag[PMB_XST];  // its global scale
  __shared__ PmbSched S1, S2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    pmb_sched_init<32>(S1, count);
    pmb_sched_init<16>(S2, count);
    for (int i = 0; i < 2; ++i) {
      pmb_mbar_init(&wfull[i], 1);
      pmb_mbar_init(&wempty[i], 8);
    }
    for (int i = 0; i < PMB_XST; ++i) {
      pmb_mbar_init(&xfull[i], 1);
      pmb_mbar_init(&xempty[i], 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
    // the producer warpgroup gives registers to the consumers: 128 x (168 - 40) = 2 x 128 x (232 - 168)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (warp == 8 && lane == 0) {
      int s = 0, wsl = 0;
      uint32_t ph = 0, wph = 0;
      const int n1 = S1.ntiles, nall = S1.ntiles + S2.ntiles;
      while (true) {
        const int tile = atomicAdd(claim, 1);
        pmb_wait_guard(&xempty[s], ph ^ 1);
        if (tile >= nall) {
          meta[s] = -1;
          pmb_arrive(&xfull[s]);
          // no more tiles here. A CTA that never waited (no tile at all) waits now, so that this grid's completion
          // implies the gather grid's even when no CTA has work; then the next grid may start launching.
          if (pdl_wait) pmb_pdl_wait(1);
          pmb_pdl_trigger(pdl);
          break;
        }
        meta[s] = tile;
        const bool p2 = tile >= n1;
        const PmbTile tl = p2 ? pmb_decode<16>(tile - n1, S2) : pmb_decode<32>(tile, S1);
        metag[s] = (p2 ? gs2 : gs13)[tl.e];  // released with the first stage's arrive
        const uint8_t* wsrc = p2 ? w2 + (size_t)(tl.e * 16 + tl.b) * 16 * PMB_KSLOT
                                 : w13 + (size_t)(tl.e * 32 + tl.b) * 16 * PMB_KSLOT;
        const uint8_t* xsrc = (p2 ? it : xt) + (size_t)tl.r0 * 128;
        const uint32_t xb = tl.nt * 128;
        for (int k = 0; k < 64; ++k) {
          if ((k & 3) == 0) {  // next ring slot wsl (its previous fill was released: phase wph ^ 1)
            pmb_wait_guard(&wempty[wsl], wph ^ 1);
            pmb_expect_tx(&wfull[wsl], PMB_KSLOT);
            pmb_g2s_weights(smem + wsl * PMB_KSLOT, wsrc + (size_t)(k >> 2) * PMB_KSLOT, PMB_KSLOT, &wfull[wsl]);
            if (++wsl == 2) { wsl = 0; wph ^= 1; }
          }
          if (p2 && k == 0) {  // inter of this token block: all 32 phase-1 units published
            const int* d = done + (tl.r0 >> 7);
            uint32_t n = 0;
            while (pmb_ld_acquire(d) < 32) {
              __nanosleep(128);
              if (++n == PMB_SPIN_LIMIT) asm volatile("trap;");
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");  // the bulk copy below reads generic-proxy stores
          }
          if (k > 0) pmb_wait_guard(&xempty[s], ph ^ 1);
          if (pdl_wait) {  // the first weight K-slot is in flight; xt is the gather kernel's output
            pmb_pdl_wait(1);
            pdl_wait = 0;
          }
          pmb_expect_tx(&xfull[s], xb);
          pmb_g2s(smem + 2 * PMB_KSLOT + s * PMB_XB, xsrc + (size_t)k * m_cap * 128, xb, &xfull[s]);
          if (++s == PMB_XST) { s = 0; ph ^= 1; }
        }
      }
    } else if (warp > 8) {  // copy warps: write each staged tile out, publish phase-1 tiles
      const int ct = tid - 256 - 32;  // 0 .. 95
      pmb_bar_arrive(3, 256 + 96);    // the staging buffer starts free
      while (true) {
        pmb_bar(2, 256 + 96);
        const int et = pmb_ep_tile;
        if (et == -1) break;
        const bool p2 = et < -1;
        const PmbTile tl = p2 ? pmb_decode<16>(-2 - et, S2) : pmb_decode<32>(et, S1);
        const int nt = tl.nt;
        if (!p2) {  // inter K-steps 2 b and 2 b + 1 of rows r0 .. r0 + nt - 1
          for (int u = ct; u < 2 * nt * 8; u += 96) {
            const int kk = u / (nt * 8), r = u - kk * (nt * 8);
            *reinterpret_cast<uint4*>(it + ((size_t)(2 * tl.b + kk) * m_cap + tl.r0) * 128 + r * 16) =
                *reinterpret_cast<const uint4*>(stg + kk * (nt * 128) + r * 16);
          }
          pmb_bar_arrive(3, 256 + 96);  // read out: the consumers may stage their next tile
          asm volatile("fence.proxy.async.global;" ::: "memory");  // inter is read by phase-2 bulk copies
          pmb_bar(4, 96);
          if (ct == 0) {
            __threadfence();
            atomicAdd(done + (tl.r0 >> 7), 1);
          }
        } else {
          const int valid = S2.cnt[tl.e] - (tl.r0 - S2.seg[tl.e]);  // real rows of the tile
          for (int u = ct; u < nt * 32; u += 96) {
            const int n = u >> 5, ch = u & 31;
            if (n >= valid) continue;
            *reinterpret_cast<uint4*>(y + ((size_t)row_route[tl.r0 + n] * 4096 + tl.b * 256) * 2 + ch * 16) =
                *reinterpret_cast<const uint4*>(stg + n * 528 + ch * 16);
          }
          pmb_bar_arrive(3, 256 + 96);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  int s = 0, wsl = 0;
  uint32_t ph = 0, wph = 0;
  while (true) {
    pmb_wait(&xfull[s], ph);
    const int tile = meta[s];
    if (tile < 0) break;
    if ((tid & 127) == 0) pmb_ep_gs[tid >> 7] = metag[s];
    const bool p2 = tile >= S1.ntiles;
    const int tt = p2 ? tile - S1.ntiles : tile;
    const int nt = p2 ? pmb_decode<16>(tt, S2).nt : pmb_decode<32>(tt, S1).nt;
#define PMB_TILE_ARGS smem, stg, wfull, wempty, xfull, xempty, s, ph, wsl, wph, tt
    if (!p2) {
      if (nt == 32) pmb_tile<1, 32, CMP>(PMB_TILE_ARGS);
      else if (nt == 64) pmb_tile<1, 64, CMP>(PMB_TILE_ARGS);
      else if (nt == 96) pmb_tile<1, 96, CMP>(PMB_TILE_ARGS);
      else pmb_tile<1, 128, CMP>(PMB_TILE_ARGS);
    } else {
      if (nt == 32) pmb_tile<2, 32, CMP>(PMB_TILE_ARGS);
      else if (nt == 64) pmb_tile<2, 64, CMP>(PMB_TILE_ARGS);
      else if (nt == 96) pmb_tile<2, 96, CMP>(PMB_TILE_ARGS);
      else pmb_tile<2, 128, CMP>(PMB_TILE_ARGS);
    }
#undef PMB_TILE_ARGS
  }
  // the last copy-out has read the staging buffer: tell the copy warps to stop
  pmb_bar(3, 256 + 96);
  if (tid == 0) pmb_ep_tile = -1;
  pmb_bar_arrive(2, 256 + 96);
}

// Token-parallel gather: one block per token loads the row once and writes two permuted, swizzled 16-byte chunks per
// thread to every local route row of the token: xt [64 K-steps][m_cap rows][128 B] with chunk c of row r at
// c ^ (r & 7), so a bulk copy of NT rows is an SW128 K-major wgmma B operand. K order KPERM3 (the WGS bank's): column
// p = 16 s + c of a 256-K stage holds K = 16 (4 t + (s & 3)) + 4 (s >> 2) + i, t = (c >> 1) & 3,
// i = (c & 1) | ((c >> 3) << 1); K-step 4 st + lg holds the stage's columns 64 lg ..; its 16-byte chunk c (k8 group
// G = 8 lg + c) holds the 32-bit words 128 st + 8 (c >> 1) + 2 lg + (c & 1) + 32 j, j = 0..3. Padding rows are not
// written: a padded token column only produces outputs that are never read. The row sits in shared memory as is: a
// warp's word reads then hit 32 distinct banks (8 (c >> 1) + 2 lg + (c & 1) covers 0..31).
__global__ void __launch_bounds__(256) pmb_gather2_kernel(const uint4* __restrict__ x, const int* __restrict__ route_row,
                                                          uint4* __restrict__ xt, int m_cap, int pdl) {
  __shared__ uint4 xs[512];
  const int t = blockIdx.x, tid = threadIdx.x;
  pmb_pdl_wait(pdl);     // route_row is the routing kernel's output
  pmb_pdl_trigger(pdl);  // the GEMM kernel may start launching (it waits for this grid before reading xt)
  const int4 ra = __ldcg(reinterpret_cast<const int4*>(route_row) + 2 * t);
  const int4 rb = __ldcg(reinterpret_cast<const int4*>(route_row) + 2 * t + 1);
  const int rr[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
  if (max(max(max(ra.x, ra.y), max(ra.z, ra.w)), max(max(rb.x, rb.y), max(rb.z, rb.w))) < 0) return;  // no local route
  const uint4* src = x + (size_t)t * 512;
  xs[tid] = src[tid];
  xs[tid + 256] = src[tid + 256];
  __syncthreads();
  const uint32_t* xw = reinterpret_cast<const uint32_t*>(xs);
  uint4 o[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + 256 * i, k = idx >> 3, c = idx & 7;
    const int w0 = 128 * (k >> 2) + 8 * (c >> 1) + 2 * (k & 3) + (c & 1);
    o[i] = make_uint4(xw[w0], xw[w0 + 32], xw[w0 + 64], xw[w0 + 96]);
  }
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int r = rr[q];
    if (r < 0) continue;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 256 * i, k = idx >> 3, c = idx & 7;
      xt[((size_t)k * m_cap + r) * 8 + (c ^ (r & 7))] = o[i];
    }
  }
}

// Routing. Local expert e = (id - local_start) & 255 (< 32 on this GPU). Each expert's rows start at a 128-padded
// segment; rows are placed by atomics (the outputs do not depend on the order: rows are independent).
// One block (up to a few thousand routes): counts, segment starts and rows in one launch, and it zeroes the GEMM
// counters (claim, done[]) so the GEMM launch needs no memset.
__global__ void __launch_bounds__(1024) pmb_route1_kernel(const int* __restrict__ ids, const int* __restrict__ ls,
    int n, int* __restrict__ count, int* __restrict__ route_row, int* __restrict__ zero, int nzero,
    int* __restrict__ row_route) {  // row_route: the route (token * 8 + slot) of each row
  __shared__ int sc[32], st[32], cur[32];
  const int tid = threadIdx.x;
  if (tid < 32) sc[tid] = cur[tid] = 0;
  for (int i = tid; i < nzero; i += 1024) zero[i] = 0;
  __syncthreads();
  const int l = ls[0];
  for (int i = tid; i < n; i += 1024) {
    const int e = (ids[i] - l) & 255;
    if (e < 32) atomicAdd(&sc[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int sg = 0;
    for (int e = 0; e < 32; ++e) {
      st[e] = sg;
      sg += (sc[e] + 127) & ~127;
    }
  }
  if (tid < 32) count[tid] = sc[tid];
  __syncthreads();
  for (int i = tid; i < n; i += 1024) {
    const int e = (ids[i] - l) & 255;
    int r = -1;
    if (e < 32) {
      r = st[e] + atomicAdd(&cur[e], 1);
      row_route[r] = i;
    }
    route_row[i] = r;
  }
}

// Multi-block routing (any token count): counts, then row placement. The caller's one memset zeroes count, cursor and
// the GEMM counters together (they are adjacent in one buffer).
__global__ void pmb_count_kernel(const int* __restrict__ ids, const int* __restrict__ ls, int n, int* __restrict__ count) {
  __shared__ int sc[32];
  if (threadIdx.x < 32) sc[threadIdx.x] = 0;
  __syncthreads();
  const int l = ls[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int e = (ids[i] - l) & 255;
    if (e < 32) atomicAdd(&sc[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < 32 && sc[threadIdx.x]) atomicAdd(&count[threadIdx.x], sc[threadIdx.x]);
}

__global__ void pmb_place_kernel(const int* __restrict__ ids, const int* __restrict__ ls, int n,
    const int* __restrict__ count, int* __restrict__ cursor, int* __restrict__ route_row, int* __restrict__ row_route) {
  __shared__ int st[32];
  if (threadIdx.x == 0) {
    int sg = 0;
    for (int e = 0; e < 32; ++e) {
      st[e] = sg;
      sg += (count[e] + 127) & ~127;
    }
  }
  __syncthreads();
  const int l = ls[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int e = (ids[i] - l) & 255;
    int r = -1;
    if (e < 32) {
      r = st[e] + atomicAdd(&cursor[e], 1);
      row_route[r] = i;
    }
    route_row[i] = r;
  }
}


}  // namespace sglang::expert_wgs

namespace sglang {
struct MuseSparkExpertWgs {
  inline static std::atomic<bool> ready[64] = {};
  inline static std::mutex init_mutex;

  static void prepare(tvm::ffi::TensorView bank) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({32 * int64_t(512) * 36864}).with_dtype<uint8_t>().with_device(device).verify(bank);
    const int id = device.unwrap().device_id;
    RuntimeCheck(id >= 0 && id < 64, "WGS device index out of range");
    // Python enters this tensor's device before preparation. Check rather than
    // mutating the caller's current device or initializing the wrong context.
    int current = -1;
    RuntimeDeviceCheck(cudaGetDevice(&current));
    RuntimeCheck(current == id, "WGS preparation requires the bank's current device");
    std::lock_guard<std::mutex> lock(init_mutex);
    if (!ready[id].load(std::memory_order_acquire)) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(expert_wgs::pmb_fused_kernel<true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, PMB_SMEM));
      ready[id].store(true, std::memory_order_release);
    }
  }

  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView out,
                  tvm::ffi::TensorView w13, tvm::ffi::TensorView w2,
                  tvm::ffi::TensorView gs13, tvm::ffi::TensorView gs2,
                  tvm::ffi::TensorView zbuf, tvm::ffi::TensorView route_row,
                  tvm::ffi::TensorView row_route, tvm::ffi::TensorView xt,
                  tvm::ffi::TensorView it, tvm::ffi::TensorView ls0, int64_t grid) {
    using namespace host;
    namespace ew = expert_wgs;
    auto T = SymbolicSize{"tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({T, 8, 4096}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({32 * int64_t(512) * 36864}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({32 * int64_t(256) * 36864}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({32}).with_dtype<fp32_t>().with_device(device).verify(gs13).verify(gs2);
    constexpr int mmax = 36864;  // ceil128(8 * 4096 + 32 * 128)
    TensorMatcher({65 + mmax / 128}).with_dtype<int32_t>().with_device(device).verify(zbuf);
    TensorMatcher({4096 * 8}).with_dtype<int32_t>().with_device(device).verify(route_row);
    TensorMatcher({mmax}).with_dtype<int32_t>().with_device(device).verify(row_route);
    TensorMatcher({int64_t(8192) * mmax}).with_dtype<uint8_t>().with_device(device).verify(xt).verify(it);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ls0);
    const int t = static_cast<int>(T.unwrap());
    RuntimeCheck(t >= 512 && t <= 4096, "WGS tokens must be in [512,4096]");
    RuntimeCheck(grid >= 1 && grid <= 264, "WGS grid out of range");
    const auto dev = device.unwrap();
    RuntimeCheck(dev.device_id >= 0 && dev.device_id < 64 && ready[dev.device_id].load(std::memory_order_acquire),
                 "WGS must be prepared on this device before capture");
    for (const auto tensor : {x, ids, out, w13, w2, gs13, gs2, zbuf, route_row, row_route, xt, it, ls0}) {
      RuntimeCheck(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0, "WGS tensors require 16-byte alignment");
    }
    const int m = ((8 * t + 4096 + 127) / 128) * 128;
    auto* z = static_cast<int*>(zbuf.data_ptr());
    auto* rr = static_cast<int*>(route_row.data_ptr());
    auto* rows = static_cast<int*>(row_route.data_ptr());
    auto* local_start = static_cast<const int*>(ls0.data_ptr());
    const auto stream = LaunchKernel::resolve_device(dev);
    if (t <= 512) {
      LaunchKernel(1, 1024, stream)(ew::pmb_route1_kernel, static_cast<const int*>(ids.data_ptr()),
          local_start, t * 8, z, rr, z + 64, 1 + m / 128, rows);
    } else {
      RuntimeDeviceCheck(cudaMemsetAsync(z, 0, sizeof(int) * (65 + m / 128), stream));
      const int blocks = (t * 8 + 255) / 256;
      LaunchKernel(blocks, 256, stream)(ew::pmb_count_kernel, static_cast<const int*>(ids.data_ptr()),
          local_start, t * 8, z);
      LaunchKernel(blocks, 256, stream)(ew::pmb_place_kernel, static_cast<const int*>(ids.data_ptr()),
          local_start, t * 8, static_cast<const int*>(z), z + 32, rr, rows);
    }
    // Normal stream dependencies; PDL is deliberately disabled for all stages.
    LaunchKernel(t, 256, stream)(ew::pmb_gather2_kernel, static_cast<const uint4*>(x.data_ptr()),
        static_cast<const int*>(rr), static_cast<uint4*>(xt.data_ptr()), m, 0);
    LaunchKernel(static_cast<unsigned>(grid), 384, stream, PMB_SMEM)(ew::pmb_fused_kernel<true>,
        static_cast<const uint8_t*>(w13.data_ptr()), static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const uint8_t*>(xt.data_ptr()), static_cast<uint8_t*>(it.data_ptr()),
        static_cast<uint8_t*>(out.data_ptr()), static_cast<const int*>(z),
        static_cast<const float*>(gs13.data_ptr()), static_cast<const float*>(gs2.data_ptr()),
        m, z + 64, z + 65, static_cast<const int*>(rows), 0);
  }
};
}  // namespace sglang
