/*
 * Portions Copyright 2026 vjeux, https://github.com/vjeux/okc-2026, licensed under the Apache License,
 * Version 2.0.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Origin: vjeux/okc-2026 commit f35a41ee1c13e316dabbf772830d47b23b453393, file muse_prefill_layer.py, the
 * _CUDA_SRC string (file lines 1626-5297), its first okc_moe block = lines 1626-3379 (line 1626 without the prefix).
 * Modified for SGLang:
 * - Guard PDL for sm_90 and later, use the sglang::nvfp4_grouped namespace, and add the shared-memory
 *   async-proxy fence before ring-slot reuse.
 * - Match Marlin's BF16 carrier and scale rounding in both GEMM epilogues; GEMM1 uses silu_and_mul's expression.
 * - Gather already-normalized input rows instead of applying RMSNorm; keep synchronization before the copy.
 * - Remove unused activation, standalone GEMM, planner, routing and combine kernels, the 96/224-wide WGMMA
 *   variants, and unused shared reduction storage. Shorten comments and update namespace markers.
 * - Fold fixed switches and remove their inactive branches/helpers: all-lane release enabled, per-stage L2
 *   prefetch removed; combine-in-tail, extra X prefetch, MMA32, consumer-first and uniform-WG modes disabled;
 *   fast scale and opaque multiply enabled; triangular accumulation, G4_96 and early init disabled;
 *   NACC2/NACC4, small-tile waits, hoisting and split remainders enabled; fine mask 6, fine noinline disabled.
 *   Remove the uninstantiated scalar GEMM2 epilogue path.
 * - Remove the runtime switches the launcher leaves off: the X / W load elision bits, the per-item timeline, the tile
 *   orders other than widest-first, the combine-in-the-tail inputs and stores, and the gather kernel's plan-less mode.
 * - Wrap long WGMMA templates and operand lists after each 16th operand, preserving the token stream and PTX.
 * Added for SGLang, not from the public source:
 * - Token tiles of 8 and 16 rows (wgmma_rs<8>, wgmma_rs<16>, the x1 / x2 stmatrix stores of both epilogues, the NARROW
 *   plan and gather, moe_fused_persistent<true>).
 * - Token tiles of at most 128 rows: an expert's rows in 128-row tiles plus one remainder tile; the 160 / 192 / 256-row
 *   widths, the split remainders and the fine plan's instantiation are removed.
 * - FP32 promotion of the accumulators (MOE_PROMOTE_KBLOCKS).
 * - The fused kernel's item hand-off: the producer claims one item ahead and passes each item's tile and scale to the
 *   consumers through the item ring, both read from a shared-memory copy of the plan (ItemSlot, TILE_CACHE).
 * - In the NARROW entry: the call's first claim and tile count, read while that copy loads; the call's first stage,
 *   issued before the first claim ahead (entry_s).
 * - Eight k-blocks per ring stage for 8-row tiles (MOE_KPS8), in ring slots of 45,056 bytes (the public source: 43,008).
 */
#pragma once
// Grouped NVFP4 x BF16 expert GEMM (32 local experts per H200): out^T[w_rows, tokens] = W_e x X^T, W_e decoded in registers;
// sm_90 warp-specialized: 1 producer warpgroup (cp.async.bulk), 2 consumer warpgroups (wgmma, weights as the A operand).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace sglang::nvfp4_grouped {

// ---- programmatic dependent launch: a kernel lets its successor launch once all of its blocks are running,
// and waits for its predecessor's results before touching global memory (a no-op without the PDL attribute) ----
__device__ __forceinline__ void pdl_enter() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

constexpr int KS = 64;        // k-stages of 64 elements (K = 4096)
constexpr int WBLK = 4608;    // bytes per (ntile, kstage) weight block: 4096 code bytes + 512 scale bytes

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// Unbounded spin on an mbarrier phase; the full[slot], empty[slot] and item-ring comments say what completes each.
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}

DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
// slot_proxy_fence (below) runs after the empty-barrier acquire;
// it orders the consumers' generic reads of a ring slot before the bulk copy overwriting it (PTX memory model).
DEVI void slot_proxy_fence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
// shared -> global bulk copy (async proxy), tracked per thread with bulk groups
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}


DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// wgmma descriptor for a K-major, 128B-swizzled B tile (rows of 128 B, 8-row atoms of 1024 B).
DEVI uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;           // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32; // SBO: 8 rows x 128 B
  d |= (uint64_t)1 << 62;           // SWIZZLE_128B
  return d;
}

template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<8>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<16>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}


DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }

// Two E4M3 block scales (low byte: row g, high byte: row g+8) -> bf16x2 of scale * 2^119: for a normal byte b the
// bits are (b << 4) + 0x7780 (other bytes do not decode exactly); one k16 step's pair straight from the word holding
// two steps' pairs: the byte permute selects bytes 0,1 (hi = 0) or 2,3 (hi = 1) itself (hi is a compile-time constant).
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;  // m16 opaque: IMAD on the FMA pipe
}

// 8 E2M1 codes -> 4 bf16x2 A registers: each half is sign << 15 | magnitude << 6 (bf16 bits of e2m1 * 2^-126), times scale * 2^119;
// the repack (its _CODE_POS) places the code bits so a0..a3 = q, q * 16, rotl(q, 10), q * 64 | rotl(q, 14), masked.
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}


// Marlin's epilogue: FP32 sum * 2^-119 (subnormal below 2^-7), RN to BF16, times bf16(gs * 2^119);
// these weights carry 2^-7, so that value is acc * 2^-112 (non-FTZ: the TU uses --use_fast_math), cs = gscale * 128.
DEVI float marlin_carrier(float acc) {
  float c;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(acc), "f"(0x1p-112f));
  return c;
}
DEVI __nv_bfloat162 stock_bf2(float a0, float a1, float cs) {
  const __nv_bfloat162 s = __float2bfloat162_rn(cs * (1.f / 128.f));
  return __hmul2(__floats2bfloat162_rn(marlin_carrier(a0), marlin_carrier(a1)), s);
}
DEVI float2 stock_scale2(float a0, float a1, float cs) { return __bfloat1622float2(stock_bf2(a0, a1, cs)); }

struct Args {
  const uint8_t* wrep;   // [E][NT][KS][WBLK]
  const uint8_t* xt;     // activations in tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
  const int4* tiles;     // (expert, first row, tile rows, real rows)
  const int* ntiles;     // device scalar
  const float* gscale;   // [E]
  uint8_t* out;          // GATED: tile layout (bytes); else row-major bf16 [rows, 4096]
  int NT;
  int* counter;          // persistent kernel work queue (zeroed before launch)
  uint32_t mul16, mul64;  // 16 and 64, from the host: multiplies by them stay IMAD (FMA-heavy pipe), since ptxas sees
                          // through an inline-asm zero and turns `x * (16 + 0)` back into an integer-pipe shift
};

// ---- persistent variant: grid = #SMs, items (tile, ntile) round-robin, fixed slot ring + separate staging ----
constexpr int SLOT = 45056;     // bytes per ring slot (1024-aligned): fits kps k-stages of any tile size
constexpr int NSLOT = 4;
constexpr int STG_BYTES = 45056; // epilogue staging
// Plan tiles and both GEMMs' global scales, copied to smem at entry: a per-item lookup then costs no L2 round trip.
// 64 tiles is the tile buffer's smallest size (plan()) and holds every plan of up to 512 tokens.
constexpr int TILE_CACHE = 64;
constexpr int NSCALE = 2 * 32;  // per GEMM, one scale per local expert (one warp lane each: plan_warp)
constexpr int CACHE_BYTES = TILE_CACHE * 16 + NSCALE * 4;

// k-blocks per ring stage by token-tile size (a stage must fit SLOT: N=8 allows up to 8, N=32 1/2/4, N=64 and 128 1/2)
#define MOE_KPS8 8
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX 128  // token tiles up to this size commit one wgmma group per stage (see GROUP4)
// Tile widths: 32/64/128, NARROW adds 8/16; see rem_tile.
// Stages hold eight k-blocks at width 8, four at 16/32 and two at 64/128.
DEVI int kps_for(int n) { return n <= 8 ? MOE_KPS8 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
// a stage (kps k-blocks of X and W) must fit its ring slot, and kps must divide the 64 k-blocks
static_assert(MOE_KPS8 * (8 * 128 + WBLK) <= SLOT && 64 % MOE_KPS8 == 0, "MOE_KPS8: stage does not fit a ring slot");
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
// FP32 promotion every MOE_PROMOTE_KBLOCKS k-blocks (64 of K each): the consumers drain their wgmmas, add the
// accumulator sets to an FP32 register sum (round to nearest) and restart them (scale-d = 0). Hopper's tensor cores
// truncate while they accumulate (addend aligned to the largest product exponent, bits below 2^-25 of it cut, RZ
// normalization: arXiv 2512.07004, Table 3), so a set's error grows with its chain of k16 steps: here 8 (four sets),
// 16 (two) or 32 (one), Marlin's 42..128. The drain is needed: ptxas serializes every wgmma when a set is read while a
// later group is in flight (C7514). 8 is the cheapest interval whose emulated error stays below Marlin's at every width.
#define MOE_PROMOTE_KBLOCKS 8
static_assert(MOE_PROMOTE_KBLOCKS % 2 == 0 && KS % MOE_PROMOTE_KBLOCKS == 0, "promotion: an even divisor of 64");

// Copy-out queue in smem (fused kernel): pubq = base + 256, 8 entries of 32 bytes {dst, done, kind, bytes or tokens};
// base + 240 jobs published (st.release; -(count + 1) at exit), + 244 consumer thread 0's count, + 248 jobs read.
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount) {
  volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;  // base + 244
  const int n = *cnt;
  volatile long long* e = pubq + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *cnt = n + 1;
  asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
}
// consumer thread 0: wait until the publisher has read every queued staging buffer. Unbounded spin; the publisher
// warp reads the published jobs in order, waiting only on its own copies, so this lasts the copy-out of queued tiles.
DEVI void wait_staging_free(volatile long long* pubq) {
  const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
  const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));  // base + 248
  while (true) {
    int f;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
    if (f >= n) break;
  }
}

// pubq: the consumers hand a GEMM1 n-tile's completion (store fence + `done` bump) to the publisher warp,
// so the next item's main loop does not wait for the store fence.
#define MOE_CB 128  // first consumer thread
#define MOE_PB 0  // first producer thread
#define MOE_FUSED_THREADS 384
// G4MAX: token tiles up to this size run the grouped main loop (GROUP4)
template <int N, int CB = 128, int G4MAX = MOE_GROUP4_MAX>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
                        float gscale, int row0, int ntile, bool GATED, int* done = nullptr,
                        volatile long long* pubq = nullptr) {
#define MOE_IMAD_MAXN 64  // IMAD shifts only for small token tiles (N=128 measured 2-3% slower with them)
  // small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe
  const uint32_t m16 = N <= MOE_IMAD_MAXN ? p.mul16 : 16u;
  const uint32_t m64 = N <= MOE_IMAD_MAXN ? p.mul64 : 64u;
  static_assert(N <= 128, "token tiles hold at most 128 rows");
  constexpr int KPS = N <= 8 ? MOE_KPS8 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
  constexpr int XB = N * 128;  // X bytes per k-stage
  const int ctid = threadIdx.x - CB;
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2;
  // small token tiles: the wgmma is short, so one commit group carries a whole k-stage (4 x k16) and the next
  // stage's conversions overlap it (one group in flight, double-buffered A fragments)
  constexpr bool GROUP4 = N <= G4MAX;
  // small token tiles: a commit group's MMAs are shorter than the wgmma latency, so consecutive groups accumulate into
  // two independent register sets summed at each promotion (32-row tiles: four, a group's k16 steps alternating);
  // 128-row tiles keep one set: two plus the sum do not fit the consumers' 232 registers (ptxas spills)
  constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : (N <= 64 ? 2 : 1)) : 1;
  float acc[128];
  float acc2[128];  // only the first N/2 are live (and only when NACC > 1)
  float acc3[128], acc4[128];  // NACC == 4 only
  float sum[128];  // the promoted FP32 sum
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) sum[i] = 0.f;
  // adds the drained sets to the sum: (acc + acc3) + (acc2 + acc4), acc + acc2, or acc
  auto promote = [&]() {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      if constexpr (NACC > 3) sum[i] += (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
      else if constexpr (NACC > 1) sum[i] += acc[i] + acc2[i];
      else sum[i] += acc[i];
    }
  };
  uint32_t afrag[GROUP4 ? 8 : 2][4];  // small tiles: two k-blocks' A fragments, by k-block parity
  int prev = -1;
  const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
  // packed weights/scales are loaded one k-block ahead, across stage boundaries too
  // full[slot]: completed by the producer's expect_tx arrival and its bulk copies, issued for every stage of the item
  mbar_wait(bars + 8 * slot, ph);
  uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
  uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
  for (int it = 0; it < KS / KPS; ++it) {
    uint8_t* st = ring + slot * SLOT;
    const uint8_t* wbase = st + KPS * XB + woff;
    const uint8_t* sbase = st + KPS * XB + soff;
    const uint64_t dbase = desc_sw128(smem_u32(st));
    if (it > 0) {
      mbar_wait(bars + 8 * slot, ph);
      nwq = *reinterpret_cast<const uint4*>(wbase);
      nsc = *reinterpret_cast<const uint2*>(sbase);
    }
#pragma unroll
    for (int kk = 0; kk < KPS; ++kk) {
      const uint4 wq = nwq;
      const uint2 sc = nsc;
      if (kk + 1 < KPS) {
        nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * WBLK);
        nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * WBLK);
      }

      // the k-block's X tile sits kk * XB bytes into the slot: its descriptor is the slot's plus kk * XB / 16
      const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
      const int b = it * KPS + kk;  // k-block; KPS is even, so b and kk have the same parity
      const int seg_kb = b % MOE_PROMOTE_KBLOCKS;
      // a set's first k-block in a promotion segment: two alternating sets start in its first two k-blocks
      const bool restart = seg_kb < (NACC > 1 ? 2 : 1);
      if constexpr (GROUP4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(kk & 1) * 4 + j], m16, m64);
        }
        if (seg_kb == 0 && b > 0) {  // the previous segment's sets: drain, add to the sum
          wg_wait<0>();
          promote();
        }
        // scale-d is a compile-time constant per branch: a runtime one is a predicate set between the fence and the
        // wgmmas, which serializes them (ptxas C7513)
        auto group = [&]<int SCALE0>() {  // SCALE0: scale-d of each set's first wgmma in this group
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j)
            wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
                                 : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
                        afrag[(kk & 1) * 4 + j], desc + 2 * j, j >= (NACC > 2 ? 2 : 1) ? 1 : SCALE0);
          wg_commit();
        };
        if (restart) group.template operator()<0>();
        else group.template operator()<1>();
        wg_wait<1>();
        // the previous stage's MMAs are complete after the first wait of this stage: hand its slot back early
        if (kk == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          const uint32_t sw = j < 2 ? sc.x : sc.y;  // scales of k16 steps (j & ~1, j | 1): bytes 0,1 and 2,3
          convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
          if (j == 0 && seg_kb == 0 && b > 0) {  // the previous segment's set: drain, add to the sum
            wg_wait<0>();
            promote();
          }
          // scale-d constant per branch (see GROUP4), fence and commit in each branch: either outside the branch makes
          // nvcc 13.0's ptxas inject warpgroup.arrive (C7519)
          if (j == 0 && restart) {
            wg_fence();
            wgmma_rs<N>(acc, afrag[0], desc, 0);
            wg_commit();
          } else {
            wg_fence();
            wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
            wg_commit();
          }
          wg_wait<1>();
          if (kk == 0 && j == 0 && prev >= 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
        }
      }
    }
    prev = slot;
    if (++slot == NSLOT) { slot = 0; ph ^= 1; }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NSLOT + 8 * prev);
  promote();  // the last segment
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = sum[i];
  // ---- epilogue through the dedicated staging buffer ----
  const float cs = gscale * 128.f;
  if (pubq && ctid == 0) wait_staging_free(pubq);
  named_bar_sync(1, 256);  // previous item's copy-out is done with the staging buffer
  if (GATED) {
    const int q = wg * 4 + w;
    // stmatrix.trans: the accumulator fragment of an 8-token group is an 8x8 matrix [row g][token]; stored transposed,
    // each token's 8 rows (16 bytes) land in its tile-layout chunk in one instruction per 4 groups
    constexpr int NG = N < 32 ? N / 8 : 4;  // groups per store: 8- and 16-token tiles hold one and two
#pragma unroll
    for (int j4 = 0; j4 < (N < 32 ? 1 : N / 32); ++j4) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < NG; ++u) {
        const int jj = 4 * j4 + u;
        const float2 g2 = stock_scale2(acc[4 * jj], acc[4 * jj + 1], cs),
                     u2 = stock_scale2(acc[4 * jj + 2], acc[4 * jj + 3], cs);
        const float h0 = g2.x / (1.0f + expf(-g2.x)) * u2.x;  // silu_and_mul's expression
        const float h1 = g2.y / (1.0f + expf(-g2.y)) * u2.y;
        r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
      }
      const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
      const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
      if constexpr (NG == 4) {
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      } else if constexpr (NG == 2) {  // x2 / x1 take their row addresses from lanes 0..15 / 0..7 only
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r[0]), "r"(r[1])
                     : "memory");
      } else {
        asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};" ::"r"(addr), "r"(r[0]) : "memory");
      }
    }
    if (pubq) {  // fused sm_90: the publisher warp copies the staged tile out (bulk copy) and then publishes `done`
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar_sync(1, 256);
      if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
    } else {
      named_bar_sync(1, 256);
      uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
      const uint4* src = reinterpret_cast<const uint4*>(stg);
      for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
      if (done) {  // fused kernel: publish this n-tile of the tile's intermediate rows
        __threadfence();
        named_bar_sync(1, 256);
        if (ctid == 0) atomicAdd(done, 1);
      }
    }
  } else {
    // stmatrix.trans: per 8-token group, two 8x8 matrices (this warp's columns 16w..16w+7 and 16w+8..16w+15)
    constexpr int NJ = N / 8;
    constexpr int NU = NJ < 2 ? 1 : 2;  // groups per store: an 8-token tile holds one
#pragma unroll
    for (int j2 = 0; j2 < (NJ + 1) / 2; ++j2) {
      uint32_t r[4];
#pragma unroll
      for (int u = 0; u < NU; ++u) {
        const int ai = 4 * (2 * j2 + u);
        r[2 * u] = bf162_u32(stock_bf2(acc[ai], acc[ai + 1], cs));
        r[2 * u + 1] = bf162_u32(stock_bf2(acc[ai + 2], acc[ai + 3], cs));
      }
      const int m = lane >> 3, rr = lane & 7;
      const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
      const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
      if constexpr (NU == 2) {
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
                     "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
      } else {  // x2 takes its row addresses from lanes 0..15 only
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r[0]), "r"(r[1])
                     : "memory");
      }
    }
    // the publisher warp copies the staged rows out (its copy loop overlaps the next item)
    named_bar_sync(1, 256);
    if (pubq) {
      if (ctid == 0) enqueue_out(pubq, p.out + ((size_t)row0 * 4096 + ntile * 128) * 2, done, 1, N);
    } else {
      for (int i = ctid; i < N * 16; i += 256) {
        const int tl = i >> 4, c = i & 15;
        *reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
            *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
      }
    }
  }
}

// ---- both expert GEMMs in one persistent launch: the queue holds every GEMM1 item, then every GEMM2 item; a GEMM2
// item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written (per-tile counters) ----
struct FusedArgs {
  Args g1, g2;     // GEMM1 (gated, writes inter in tile layout) and GEMM2 (reads inter, writes y)
  int* done;       // [max tiles] GEMM1 n-tiles finished per token tile (zeroed before launch)
};

// A claimed work item as the producer hands it to the consumers (item ring: two entries at base + 512).
struct ItemSlot {
  int item;      // queue index; an index past the queue ends the kernel
  int row0;      // first row of the item's token tile
  int width;     // rows of that tile
  float gscale;  // its expert's global scale for the item's GEMM
};
static_assert(sizeof(ItemSlot) == 16, "the consumers read an item ring entry as one int4");

// Software polls in this kernel have no bound; each waits for arrivals or counts from another role of this CTA,
// except the GEMM2 wait on `done`, bumped by the publisher warps of the CTAs that ran the tile's GEMM1 items.
// Separate from these: pdl_enter's wait on the predecessor grid, setmaxnreg.inc (see its comment),
// and hardware completions: the bulk copies (full[slot]'s tx bytes, cp.async.bulk.wait_group) and wgmma.wait_group.
// None has a timeout: a faulted CTA, or counts that break the ordering above, hangs the launch instead of
// raising. route_kernel zeroes the work counter and the `done` counters before every launch, and the load-time
// validation (muse_spark_fp4_grouped._validate) runs the kernel on real layers before it serves.
// NARROW selects the tile widths (the plan's must match): 32 / 64 / 128, and also 8 / 16 when set
template <bool NARROW>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
  pdl_enter();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
  uint8_t* base = smem_raw + pad;
  const uint32_t bars = smem_u32(base);
  const uint32_t ibar = bars + 16 * NSLOT;
  volatile ItemSlot* iring = reinterpret_cast<volatile ItemSlot*>(base + 512);
  uint8_t* ring = base + 1024;
  uint8_t* stg = ring + NSLOT * SLOT;
  int4* tcache = reinterpret_cast<int4*>(stg + STG_BYTES);
  float* gcache = reinterpret_cast<float*>(tcache + TILE_CACHE);  // GEMM1's scales, then GEMM2's
  // Publisher queue (sm_90): eight 32-byte records at base + 256; counts: published +240, enqueued +244, read +248.
  // Consumer thread 0 publishes records; the publisher warp releases staging after reads and GEMM1 done after writes.
  volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile int*>(base + 240) = 0;
    *reinterpret_cast<volatile int*>(base + 244) = 0;
    *reinterpret_cast<volatile int*>(base + 248) = 0;
    for (int s = 0; s < NSLOT; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);  // each lane of the 8 consumer warps releases the slot
    }
    for (int k = 0; k < 2; ++k) {
      mbar_init(ibar + 8 * k, 1);
      mbar_init(ibar + 16 + 8 * k, 256);  // each consumer thread releases the item slot it read
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // NARROW entry: the call's first claim and the tile count (base + 96, + 100), read by two otherwise idle producer-side
  // warps while the plan copy loads, so the producer's first item waits for one L2 round trip instead of three. The wide
  // entry keeps its order: its calls are long, and the earlier stage issue costs it more per item than it saves per call.
  int* entry_s = reinterpret_cast<int*>(base + 96);
  if constexpr (NARROW) {
    if (threadIdx.x == MOE_PB + 64) entry_s[0] = atomicAdd(fa.g1.counter, 1);
    if (threadIdx.x == MOE_PB + 96) entry_s[1] = *fa.g1.ntiles;
  }
  if (threadIdx.x < TILE_CACHE) tcache[threadIdx.x] = fa.g1.tiles[threadIdx.x];
  if (threadIdx.x < NSCALE) gcache[threadIdx.x] = (threadIdx.x < 32 ? fa.g1.gscale : fa.g2.gscale)[threadIdx.x & 31];
  __syncthreads();
  int nt;
  if constexpr (NARROW) {
    nt = entry_s[1];
  } else {
    nt = *fa.g1.ntiles;
  }
  const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
  int slot = 0;
  uint32_t ph = 0;
  if (threadIdx.x < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == MOE_PB) {
      int k = 0;
      uint32_t iph = 0;
      // Claimed one item ahead: the next claim's L2 round trip overlaps the stage loads of the item in hand.
      int next;
      if constexpr (NARROW) {
        next = entry_s[0];
      } else {
        next = atomicAdd(fa.g1.counter, 1);
      }
      bool first = true;
      while (true) {
        // item ring slot k: all 256 consumer threads arrive once they have read the item published there before
        mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
        const int item = next;
        const bool second = item >= n1;
        const Args& p = second ? fa.g2 : fa.g1;
        const int it2 = second ? item - n1 : item;
        const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
        int4 ti = make_int4(0, 0, 0, 0);  // the out-of-range item names no tile
        if (item < nitems) ti = tile < TILE_CACHE ? tcache[tile] : p.tiles[tile];
        const int e = ti.x, row0 = ti.y, n = ti.z;
        iring[k].item = item;
        iring[k].row0 = row0;
        iring[k].width = n;
        iring[k].gscale = gcache[(second ? NSCALE / 2 : 0) + e];
        mbar_arrive(ibar + 8 * k);
        if (item >= nitems) break;
        if (second) {
          // Items are claimed in counter order, GEMM1 items first, and a producer takes its claims in order: every GEMM1
          // item of this tile is loaded, in hand, or claimed ahead at a CTA whose item in hand is a GEMM1 item, and GEMM1
          // items load without waiting. A CTA waiting here holds this item only (its next claim comes after the wait). Each
          // GEMM1 item's publisher bumps `done` per n-tile written, so the wait ends with the tile's slowest GEMM1 item.
          const int need = fa.g1.NT;
          int v;
          while (true) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
            if (v >= need) break;
            __nanosleep(64);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if constexpr (!NARROW) next = atomicAdd(fa.g1.counter, 1);
        const int kps = kps_for(n);
        const uint32_t xb = n * 128;
        const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
        const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
        if constexpr (NARROW) {
          auto issue_stage = [&](int it) {
            // empty[slot]: each lane of the 8 consumer warps arrives once the stage NSLOT stages back is consumed
            mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
            slot_proxy_fence();
            const uint32_t full = bars + 8 * slot;
            mbar_expect_tx(full, kps * xb + kps * WBLK);
            const uint32_t dst = smem_u32(ring + slot * SLOT);
            bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
            bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
            if (++slot == NSLOT) { slot = 0; ph ^= 1; }
          };
          // The thread waits for a claim's result right after the atomic (ptxas's warp aggregation reads it), and at the
          // call's start no stage is in flight to hide that round trip: the call's first stage goes out before it.
          int it0 = 0;
          if (first) {
            first = false;
            issue_stage(0);
            it0 = 1;
          }
          // Claimed one item ahead, while earlier stages stream: the claim's round trip is not paid at the item boundary.
          next = atomicAdd(fa.g1.counter, 1);
          // Unroll 2x, the measured configuration; nvcc 13.0 / 13.4 unroll 4x by default, which spills the producer's 40 registers once the loop also issues L2 prefetches
#pragma unroll 2
          for (int it = it0; it < KS / kps; ++it) issue_stage(it);
        } else {
          // Unroll 2x, the measured configuration; nvcc 13.0 / 13.4 unroll 4x by default, which spills the producer's 40 registers once the loop also issues L2 prefetches
#pragma unroll 2
          for (int it = 0; it < KS / kps; ++it) {
            // empty[slot]: each lane of the 8 consumer warps arrives once the stage NSLOT stages back is consumed
            mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
            slot_proxy_fence();
            const uint32_t full = bars + 8 * slot;
            mbar_expect_tx(full, kps * xb + kps * WBLK);
            const uint32_t dst = smem_u32(ring + slot * SLOT);
            bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
            bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
            if (++slot == NSLOT) { slot = 0; ph ^= 1; }
          }
        }
        k ^= 1;
        if (k == 0) iph ^= 1;
      }
    } else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
      // publisher warp: bulk-copies each staged epilogue tile out and frees its staging buffer;
      // for GEMM1 tiles it waits for the writes, then releases (GPU scope) the done counter other CTAs acquire
      const int lane = threadIdx.x - (MOE_PB + 32);
      const uint32_t stg_s = smem_u32(stg);
      int seen = 0;
      // Polls until consumer thread 0 posts the exit mark (a negative count), which it does after reading the
      // out-of-range item every producer loop ends on.
      while (true) {
        int r = 0;
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
        r = __shfl_sync(0xffffffffu, r, 0);  // one value for the warp (a later lane may see a newer count)
        const int avail = r < 0 ? -r - 1 : r;
        while (seen < avail) {
          volatile long long* e = pubq + 4 * (seen & 7);
          uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
          int* d = reinterpret_cast<int*>(e[1]);
          const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy
            if (lane == 0) {
              bulk_s2g(dst, stg_s, amount);
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          } else {  // token rows of 256 bytes (272-byte staging pitch): the warp copies them, 16 bytes per lane
            for (int i = lane; i < amount * 16; i += 32) {
              const int tl = i >> 4, c = i & 15;
              *reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
            }
          }
          __syncwarp();  // after lane 0's bulk-copy read of the staging buffer has completed
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
          if (lane == 0) {
            if (d) {
              if (kind == 0) {  // a bulk (async-proxy) copy: wait for its writes first
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              asm volatile("fence.acq_rel.gpu;" ::: "memory");
              atomicAdd(d, 1);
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
    // Returns once the 128 producer-side threads have released their registers: needs the 168-register build,
    // since 128 x (168 - 40) = 256 x (232 - 168).
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    int k = 0;
    uint32_t iph = 0;
    volatile long long* pq = pubq;
    while (true) {
      // item ring slot k: the producer fills it with every claim, the final out-of-range one included
      mbar_wait(ibar + 8 * k, iph);
      // One 16-byte read: four field reads held across the bar.sync make ptxas (nvcc 13.4) spill k / iph to the stack.
      const int4 entry = *reinterpret_cast<const int4*>(const_cast<const ItemSlot*>(&iring[k]));
      const int item = entry.x, row0 = entry.y, width = entry.z;
      const float gs = __int_as_float(entry.w);
      named_bar_sync(1, 256);
      mbar_arrive(ibar + 16 + 8 * k);  // each reader orders its own reads
      if (item >= nitems) {
        if (threadIdx.x == MOE_CB) {  // the publisher drains the queue and exits
          const int pubn = *reinterpret_cast<volatile int*>(base + 244);
          asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
        }
        break;
      }
      k ^= 1;
      if (k == 0) iph ^= 1;
      const bool first = item < n1;
      const Args& p = first ? fa.g1 : fa.g2;
      const int it2 = first ? item : item - n1;
      const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
      int* dn = first ? fa.done + tile : nullptr;
      if constexpr (NARROW) {
        // 128-row tiles take the per-k16 main loop here (G4MAX = 64): the grouped one next to the 8- and 16-row
        // tiles spills (ptxas, nvcc 13.4: 72-byte stack, 84 / 116 bytes of spill stores / loads).
        switch (width) {
          case 8: consumer_item<8, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          case 16: consumer_item<16, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          default: consumer_item<128, MOE_CB, 64>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
        }
      } else {
        switch (width) {
          case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
          default: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, gs, row0, ntile, first, dn, pq); break;
        }
      }
    }
  }
}

// ---- routing plan: per-expert tiles of 128 rows plus one remainder tile of 32/64/128 (NARROW: also 8/16) ----
// Tiles hold at most 128 rows: wider wgmma accumulator sets do not fit next to the promotion sum (MOE_PROMOTE_KBLOCKS).
// an expert's last (remainder) tile for r = 0..127 rows: the smallest width that holds them
// NARROW: 8 or 16 rows when it fits (the expert kernel must be the NARROW instantiation)
template <bool NARROW>
DEVI int rem_tile(int r) {
  if (r == 0) return 0;
  if constexpr (NARROW) {
    if (r <= 8) return 8;
    if (r <= 16) return 16;
  }
  if (r <= 32) return 32;
  return r <= 64 ? 64 : 128;
}
template <bool NARROW>
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
                    int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int e) {
  // Tile list order (taken through an atomic counter; each expert's rows stay contiguous): widest tiles first.
  const int c = counts[e];  // one warp, lane e = expert e
  const int full = c >> 7, r = c & 127;
  const int nr = rem_tile<NARROW>(r);  // remainder tile width or 0
  const int rows = full * 128 + nr;
  const int nt = full + (nr > 0);
  // size classes, widest first: 128 ("big", tensor-bound), 64, 32 ("small")
  // cnt: [0] rows, [1 + k] tiles of class k (k = 0..2), [4] tiles; NARROW: [5] 16-row tiles, [6] 8-row tiles
  constexpr int NCNT = NARROW ? 7 : 5;
  int cnt[NCNT];
  cnt[0] = rows;
  cnt[1] = full + (nr == 128);
  cnt[2] = nr == 64;
  cnt[3] = nr == 32;
  cnt[4] = nt;
  if constexpr (NARROW) {
    cnt[5] = nr == 16;
    cnt[6] = nr == 8;
  }
  int incl[NCNT];
#pragma unroll
  for (int k = 0; k < NCNT; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[NCNT];
#pragma unroll
  for (int k = 0; k < NCNT; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  offsets[e] = r0;
  rows_per_expert[e] = rows;
  if (e == 31) *ntiles = tot[4];
  // The 128-row tiles first (this expert's full tiles and a 128-row remainder, at in-class ranks incl - cnt ..),
  // then the narrower remainders: 64 rows, then 32 (NARROW: then 16 and 8), after all B 128-row tiles.
  const int B = tot[1];
  const int p128 = incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[p128 + i] = make_int4(e, r0 + 128 * i, 128, 128);
  if (nr == 128) tiles[p128 + full] = make_int4(e, r0 + 128 * full, 128, r);
  if (nr == 64) tiles[B + incl[2] - 1] = make_int4(e, r0 + 128 * full, 64, r);
  if (nr == 32) tiles[B + tot[2] + incl[3] - 1] = make_int4(e, r0 + 128 * full, 32, r);
  if constexpr (NARROW) {
    const int b16 = tot[2] + tot[3], b8 = b16 + tot[5];
    if (nr == 16) tiles[B + b16 + incl[5] - 1] = make_int4(e, r0 + 128 * full, 16, r);
    if (nr == 8) tiles[B + b8 + incl[6] - 1] = make_int4(e, r0 + 128 * full, 8, r);
  }
}

// ---- scatter each token's row (already normalized by the caller) into its local routes' tile slots ----
// p: [T, 4096] bf16; lid/pos: [T, 8]; writes xt (tile layout); zero-fills pad rows; rrow[t*8+k] = row (or -1)
#define MOE_GATHER_MINB 1
#define MOE_PADFILL_PARTS 8  // pad-fill blocks per expert (fewer blocks: the gather grid fits one wave at small T)
// Each block works out the expert offsets itself (one warp scan over the 32 counts) and block 0 also writes the
// whole plan (offsets, tile list, tile count, rows per expert) for the expert kernel: no separate plan launch.
// NARROW: remainder tiles of 8 and 16 rows (rem_tile); the expert kernel must then be the NARROW instantiation
template <bool NARROW>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
                                                         const int* __restrict__ lid, const int* __restrict__ pos,
                                                         const int* __restrict__ counts, uint8_t* __restrict__ xt,
                                                         int* __restrict__ rrow, int T, int* __restrict__ offsets_out,
                                                         int4* __restrict__ tiles, int* __restrict__ ntiles,
                                                         int* __restrict__ rows_out) {
  pdl_enter();
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int off_s[32];
  if (tid < 32) {
    const int c = counts[tid];
    const int rows = (c >> 7) * 128 + rem_tile<NARROW>(c & 127);
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    off_s[tid] = v - rows;
    if (blockIdx.x == 0) plan_warp<NARROW>(counts, offsets_out, tiles, ntiles, rows_out, tid);
  }
  const int* offsets = off_s;
  if (tok >= T) {
    __syncthreads();
    // pad-row zero fill: block (T + e*PARTS + part) zeroes part of expert e's pad rows
    const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
    const int c = counts[e];
    const int r = c & 127, n = rem_tile<NARROW>(r);
    // remainder tile: pad rows [r, n); tile layout: 64 stage blocks of n * 128 B
    const int r0 = offsets[e] + 128 * (c >> 7);
    for (int lr = r + part; lr < n; lr += MOE_PADFILL_PARTS) {
      for (int i = tid; i < 64 * 8; i += 256) {
        const int stg = i >> 3, ch = i & 7;
        *reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
            make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
  // thread handles elements [16*tid, 16*tid+16): stage tid/4, chunks 2*(tid%4), 2*(tid%4)+1
  const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
  uint4 v0 = src[0], v1 = src[1];
  // the token's routes (row base, tile rows, row in tile), worked out by 8 threads while the row load is in flight
  __shared__ long long mrow[8];
  __shared__ int mn[8], mlr[8];
  __syncwarp();
  if (tid < 8) {
    const int k = tid;
    const int l = lid[tok * 8 + k];
    if (l < 0) {
      rrow[tok * 8 + k] = -1;
      mn[k] = 0;
    } else {
      const int ps = pos[tok * 8 + k];
      const int c = counts[l];
      const int tl = ps >> 7;  // the route's tile: a full one, or the remainder
      const int row0 = offsets[l] + 128 * tl, lr = ps & 127, n = tl < (c >> 7) ? 128 : rem_tile<NARROW>(c & 127);
      rrow[tok * 8 + k] = row0 + lr;
      mrow[k] = (long long)row0 * 8192 + lr * 128;
      mn[k] = n;
      mlr[k] = lr;
    }
  }
  __syncthreads();  // publishes mrow / mn / mlr (threads 0..7 above) to the whole block
  const uint32_t outw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int n = mn[k];  // (written before the reduction's __syncthreads)
    if (n == 0) continue;
    const int lr = mlr[k];
    uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
    const int x = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
  }
}

}  // namespace sglang::nvfp4_grouped
