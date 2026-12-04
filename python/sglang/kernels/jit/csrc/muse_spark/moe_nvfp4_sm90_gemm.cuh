/**
 * \brief Prefill routed-expert GEMMs on the clean-room NVFP4 layout (team paldee): wgmma RS grouped GEMMs that read the
 * decode kernel's 2304 B tiles directly (1.2-2.1x faster than Marlin on the routed experts at
 * 753 - 16384 tokens on H200).
 *
 * Two persistent launches per layer, both consuming SGLang's own `moe_align_block_size(local_ids, bs, 256,
 * ignore_invalid_expert=True)` output (sorted_ids, per-block expert id, padded count). Token tile = moe block size `bs`.
 *   GEMM1 (which 1001 / 1101): gate/up, 8192 weight rows, K = 4096, SwiGLU fused in the epilogue (gate and up are rounded to
 *     BF16 first, as SGLang's silu_and_mul sees them). act = x [T, 4096] (route r reads row r / 8), out = inter [8T, 4096]
 *     indexed by route id.
 *   GEMM2 (which 1002 / 1102): down, 4096 weight rows. act = inter, out = y [8T, 4096] indexed by route id (the buffer
 *     Marlin's second call writes), so SGLang's fused post-expert norm + weighted sum runs unchanged afterwards.
 * `which` = 1000 + 100 * (MT - 1) + {1, 2}: MT = 1 -> a CTA covers 128 weight rows, token tiles bs 64 / 128; MT = 2 -> 256
 * weight rows, bs 32 / 64. 384 threads = producer warpgroup (bulk weight tiles + cp.async token gather) + 2 consumer
 * warpgroups. A consumer warp dequantizes its 16-row slice of a 64-row group in registers (the decode kernel's layout-B
 * IMAD8 decode, `dq8` below) and issues wgmma.m64nNk16 (RS form); the
 * stage-granular pipeline keeps one stage of lookahead (two register sets of A fragments).
 *
 * Differences from our standalone kernel (lean build): only the eight production instantiations
 * (diagnostic arms, clusters, bulk-B tile format, k16 pipeline, staged epilogue and the runtime dmode / dbg switches are
 * gone); the host side is a tvm-ffi wrapper; the wait timeout flag is per CTA in shared memory (a CTA only ever waits on
 * its own producer, so no CTA depends on another) and a global counter `err[0]` counts timed-out waits, so a transient
 * timeout can never poison later launches. A CTA whose flag is set writes NaN instead of its tile results (loud, never silently
 * wrong); the host polls err[0] outside graphs.
 *
 * Graph safety: no host sync, no host-dependent branch except on shapes, no allocation, fixed grid (one CTA per SM, tiles
 * are strided statically; there is NO inter-CTA wait, so co-residency is not required). The block count comes from a
 * device scalar (n_padded) the kernel reads itself.
 *
 * Memory-model notes. Not launched with PDL. Everything a predecessor kernel writes (x / inter,
 * sorted_ids, block_experts, n_padded) is read with plain loads, cp.async.cg or ld.global (ld_s32); there is no
 * `ld.global.nc`, no `__ldg`, and no `__restrict__` on those pointers (checked in the SASS: no LDG.E.CONSTANT).
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "moe_nvfp4_sm90_layout.cuh"

namespace sglang::moe_sm90_pf {

typedef __nv_bfloat16 bf16;
constexpr int HD = 4096;
constexpr int KG_BYTES = 2304;      // one 64-row group x one k-group (64 k): 2048 B codes + 256 B scales
constexpr int RG_BYTES = 147456;    // one 64-row group x full K
constexpr int NSTAGE_K = 64;        // k64 stages per GEMM (K = 4096)
constexpr int NTHR = 384;           // producer warpgroup + 2 consumer warpgroups
constexpr int CWG = 2;              // consumer warpgroups

// RGT = 64-row groups per CTA tile (CWG * MT). G: 1 = gate/up, 2 = down.
// WGS: weights in the public WGS layout (moe_nvfp4_sm90_layout.cuh): a stage slot holds 2048 B of codes per row group; the scales
// (1024 B per row group, one set per 256-K stage) go to a separate ring of SR entries, filled at every fourth stage.
template <int N, int RGT, bool WGS = false>
struct Cfg {
  static constexpr int A_STAGE = RGT * (WGS ? moe_sm90_wgs::CODES : KG_BYTES);
  static constexpr int B_STAGE = N * 128;
  static constexpr int NS_M1 = (N <= 32) ? 14 : (N <= 64) ? 12 : (N <= 128) ? 8 : (N <= 192) ? 6 : 5;
  static constexpr int NS_RAW = (200 * 1024) / (N * 128 + A_STAGE);
  static constexpr int NS_BASE = (RGT == 2) ? NS_M1 : (NS_RAW > 14 ? 14 : NS_RAW);
  // Scale ring reuse bound 4 SR >= NS + 2 (see the producer); sized from NS_BASE >= NS.
  static constexpr int SC_ENTRY = WGS ? RGT * moe_sm90_wgs::SCALES : 0;
  static constexpr int SR = WGS ? (NS_BASE + 3) / 4 + 1 : 0;
  static constexpr int NS_FIT = (220 * 1024 - 2048 - SC_ENTRY * SR) / (B_STAGE + A_STAGE);
  static constexpr int NS = NS_BASE < NS_FIT ? NS_BASE : NS_FIT;
  static constexpr int SMEM = 2048 + NS * (B_STAGE + A_STAGE) + SC_ENTRY * SR;
  static_assert(!WGS || 4 * SR >= NS + 2, "WGS scale ring too short for the stage ring");
};

__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(st) : "r"(a) : "memory");
  (void)st;
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t tx) {
  uint64_t st;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;" : "=l"(st) : "r"(a), "r"(tx) : "memory");
  (void)st;
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t a, uint32_t par) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(a), "r"(par)
      : "memory");
  return ok;
}
// Slow path of a wait. `tf` is the CTA's timeout flag (shared memory, zeroed at start), `err` the global counter of
// timed-out waits. After the first timeout every other waiter of the CTA returns at once.
__device__ __noinline__ void mbar_wait_slow(uint32_t a, uint32_t par, unsigned* tf, unsigned* err) {
  const uint64_t t0 = gtime();
  while (!mbar_try(a, par)) {
    if (*(volatile unsigned*)tf) return;
    if (gtime() - t0 > 400000000ull) {
      if (atomicOr(tf, 1u) == 0u) atomicAdd(err, 1u);
      return;
    }
  }
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par, unsigned* tf, unsigned* err) {
  if (!mbar_try(a, par)) mbar_wait_slow(a, par, tf, err);
}
__device__ __forceinline__ void bulk_ld(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(mbar)
               : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src) {  // zero fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_arrive(uint32_t mbar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mbar) : "memory");
}
// Load the compiler may not hoist out of the epilogue loops (it would keep N/4 row ids live next to the accumulators).
// A plain ld.global (never .nc): sorted_ids is written by the align kernel that precedes this launch.
__device__ __forceinline__ int ld_s32(const int* p) {
  int v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {  // K-major B, 128B swizzle, 8-row groups 1024 B apart
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int n>
__device__ __forceinline__ void fence_ops(uint32_t (&a)[n]) {
#pragma unroll
  for (int i = 0; i < n; ++i) asm volatile("" : "+r"(a[i])::"memory");
}
template <int n>
__device__ __forceinline__ void fence_ops(float (&a)[n]) {
#pragma unroll
  for (int i = 0; i < n; ++i) asm volatile("" : "+f"(a[i])::"memory");
}

// wgmma.mma_async m64nNk16, A from registers (RS), bf16 in, fp32 accumulate. Generated like prefill/pf_dev/gen.py, N = 32 / 64 / 128.
template <int N>
__device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint64_t desc, int scale_d);
template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                          uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
      "}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
template <> __device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                          uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
      "}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                          uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
      "}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}

__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  const uint32_t z = 0x80008000u;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(z));
  return d;
}
// E4M3 byte J of w (positive, normal) -> bf16x2 (s, s) with s = scale * 2^104.
template <int J>
__device__ __forceinline__ uint32_t scl(uint32_t w) {
  const uint32_t b = (J == 3) ? __umulhi(w, 256u) : __byte_perm(w, 0u, 0x4440u | J);
  return b * 0x100010u + 0x70007000u;
}
// 8 E2M1 codes (bit layout B, the IMAD8 decode of the serving decode kernel) -> the 4 A-fragment registers:
// bf16x2 = code * scale * 2^-22 (exact).
__device__ __forceinline__ void dq8(uint32_t q, uint32_t sc0, uint32_t sc1, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                    uint32_t& a3) {
  const uint32_t t = __funnelshift_l(q, q, 6);
  const uint32_t o0 = q & 0x81C081C0u;
  const uint32_t o1 = (q << 3) & 0x81C081C0u;
  const uint32_t o2 = t & 0x81C081C0u;
  const uint32_t o3 = ((t & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // 23 collision-free copies; the mask picks one.
  a0 = bmul(o0, sc0);
  a1 = bmul(o1, sc1);
  a2 = bmul(o2, sc0);
  a3 = bmul(o3, sc1);
}

// WGS: k16 step J of a DQ7 word `q` with the lane's 8 scale bytes `sv` (moe_nvfp4_sm90_layout.cuh) -> the 4 A-fragment registers,
// the same values dq8 makes from layout B (code * scale * 2^-22, exact).
template <int J>
__device__ __forceinline__ void dqw(uint32_t q, const uint2 sv, uint32_t* r) {
  constexpr int b0 = moe_sm90_wgs::sbyte(J, 0), b1 = moe_sm90_wgs::sbyte(J, 1);
  const uint32_t s0 = scl<(b0 & 3)>(b0 < 4 ? sv.x : sv.y);
  const uint32_t s1 = scl<(b1 & 3)>(b1 < 4 ? sv.x : sv.y);
  uint32_t o0, o1, o2, o3;
  moe_sm90_wgs::dq_bits(q, o0, o1, o2, o3);
  r[0] = bmul(o0, s0);
  r[1] = bmul(o1, s1);
  r[2] = bmul(o2, s0);
  r[3] = bmul(o3, s1);
}

struct Params {
  const bf16* act;           // gemm1: x [T, 4096]; gemm2: inter [R, 4096] (R = T * 8, indexed by route)
  bf16* out;                 // gemm1: inter [R, 4096]; gemm2: y [R, 4096]
  const uint8_t* wq;         // [32, RGN, RG_BYTES] layout B, or (WGS) 32 WGS copies of the same byte count
  const float* gs;           // [32] per-expert global scale
  const int* sorted_ids;     // [n_padded] route ids per token tile row, >= nroutes = padding
  const int* block_experts;  // [n_padded / N] expert of each tile (outside 0..31 = skip)
  const int* n_padded;       // device scalar
  int nroutes;
  unsigned* err;             // err[0]: number of timed-out waits (never cleared by the kernel)
};

// G = 1: gate/up GEMM (RGN = 128 row groups) with SwiGLU. G = 2: down GEMM (RGN = 64).
// MT m64 tiles per consumer warpgroup: a CTA covers 64 * CWG * MT weight rows.
// WGS: weights in the public WGS layout; then act of G = 1 must be x in KPERM3 column order (MuseSparkMoePrefillX::xperm), the
// G = 1 epilogue writes inter in KPERM3 order (the same index f) and G = 2 reads it as is (moe_nvfp4_sm90_layout.cuh).
template <int N, int G, int MT, bool WGS = false>
__global__ void __launch_bounds__(128 * (1 + CWG), 1) pf_gemm(Params p) {
  constexpr int RGT = CWG * MT;  // row groups per CTA tile
  constexpr int NS = Cfg<N, RGT, WGS>::NS;
  constexpr int B_STAGE = Cfg<N, RGT, WGS>::B_STAGE;
  constexpr int A_STAGE = Cfg<N, RGT, WGS>::A_STAGE;
  constexpr int SC_ENTRY = Cfg<N, RGT, WGS>::SC_ENTRY;
  constexpr int SR = Cfg<N, RGT, WGS>::SR;
  constexpr int RGN = (G == 1) ? 128 : 64;
  constexpr int RT = RGN / RGT;  // row tiles per expert
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t sbase = sa(smraw);
  uint8_t* sm = smraw + (((sbase + 1023u) & ~1023u) - sbase);
  uint64_t* full = reinterpret_cast<uint64_t*>(sm);
  uint64_t* empty = full + NS;
  unsigned* tf = reinterpret_cast<unsigned*>(sm + 512);  // this CTA's timeout flag (the barriers use < 256 B)
  uint8_t* bring = sm + 1024;
  uint8_t* aring = bring + NS * B_STAGE;
  uint8_t* sring = aring + NS * A_STAGE;  // WGS scale ring (empty otherwise)
  const int tid = threadIdx.x;
  unsigned* err = p.err;
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(sa(&full[i]), 129);
      mbar_init(sa(&empty[i]), 4 * CWG);
    }
    *tf = 0u;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int nblk = (*p.n_padded) / N;
  const int total_c = nblk * RT;
  const int wgi = tid >> 7;

  if (wgi == 0) {
    // ===== producer warpgroup: weight tiles (bulk copies) + token rows (cp.async gather) =====
    uint32_t it = 0;
    const int c = tid & 7, r0 = tid >> 3;
    for (int tc = blockIdx.x; tc < total_c; tc += gridDim.x) {
      const int blk = tc / RT, rt = tc - blk * RT;
      const int e = p.block_experts[blk];
      if ((unsigned)e >= 32u) continue;
      const uint8_t* wsrc = p.wq + ((size_t)e * RGN + (size_t)rt * RGT) * RG_BYTES;
      const bf16* rowp[N / 16];
#pragma unroll
      for (int m = 0; m < N / 16; ++m) {
        const int rid = p.sorted_ids[blk * N + r0 + 16 * m];
        rowp[m] = (rid < p.nroutes) ? p.act + (size_t)((G == 1) ? (rid >> 3) : rid) * HD + c * 8 : nullptr;
      }
      for (int st = 0; st < NSTAGE_K; ++st, ++it) {
        const uint32_t slot = it % NS;
        mbar_wait(sa(&empty[slot]), ((it / NS) & 1) ^ 1, tf, err);
        const uint32_t fb = sa(&full[slot]);
        if constexpr (WGS) {
          // Scale entry (it / 4) % SR is rewritten at stage it, after the wait above saw stage it - NS released. Consumers read
          // an entry at the starts of its four stages it - 4 SR .. it - 4 SR + 3 <= it - NS + 1, and a stage's release follows
          // the next stage's start (4 SR >= NS + 2).
          if (tid == 0) {
            const bool sc = (st & 3) == 0;
            mbar_expect(fb, A_STAGE + (sc ? SC_ENTRY : 0));
            const uint8_t* wexp = p.wq + (size_t)e * RGN * RG_BYTES;
            uint8_t* sdst = sring + ((it >> 2) % SR) * SC_ENTRY;
#pragma unroll
            for (int r = 0; r < RGT; ++r) {
              const int rg = rt * RGT + r;
              bulk_ld(sa(aring + slot * A_STAGE + r * moe_sm90_wgs::CODES), wexp + moe_sm90_wgs::codes_off(rg, st),
                      moe_sm90_wgs::CODES, fb);
              if (sc)
                bulk_ld(sa(sdst + r * moe_sm90_wgs::SCALES), wexp + moe_sm90_wgs::scales_off(rg, st), moe_sm90_wgs::SCALES,
                        fb);
            }
          }
        } else if (tid == 0) {
          mbar_expect(fb, A_STAGE);
#pragma unroll
          for (int r = 0; r < RGT; ++r)
            bulk_ld(sa(aring + slot * A_STAGE + r * KG_BYTES), wsrc + (size_t)r * RG_BYTES + (size_t)st * KG_BYTES,
                    KG_BYTES, fb);
        }
        const uint32_t dstB = sa(bring + slot * B_STAGE);
#pragma unroll
        for (int m = 0; m < N / 16; ++m) {
          const int row = r0 + 16 * m;
          const uint32_t dst = dstB + row * 128 + ((c ^ (row & 7)) << 4);
          if (rowp[m]) cp16(dst, rowp[m] + st * 64);
          else cp16z(dst, p.act);
        }
        cp_arrive(fb);
      }
    }
  } else {
    // ===== consumer warpgroups: dequantize A in registers, wgmma RS, epilogue =====
    const int cthr = tid - 128;
    const int wg = cthr >> 7, w = (cthr >> 5) & 3, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    float acc[MT][N / 2];
    uint32_t it = 0;
    for (int tc = blockIdx.x; tc < total_c; tc += gridDim.x) {
      const int blk = tc / RT, rt = tc - blk * RT;
      const int e = p.block_experts[blk];
      if ((unsigned)e >= 32u) continue;
      uint32_t prev = 0;
      bool first = true;
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int i = 0; i < N / 2; ++i) acc[t][i] = 0.f;
      auto release = [&](uint32_t slot) {
        __syncwarp();
        if (lane == 0) mbar_arrive(sa(&empty[slot]));
        __syncwarp();
      };
      auto wait_full = [&](uint32_t slot) {
        mbar_wait(sa(&full[slot]), (it / NS) & 1, tf, err);
        __syncwarp();  // the aligned wgmma instructions need a converged warp (lanes leave the spin loop at different times)
        fence_async();  // cp.async-written token rows (generic proxy) -> wgmma reads (async proxy)
      };
      // dequantize k16 step j of tile t of this stage into r[0..3]
      auto dequant = [&](const uint8_t* kb, const uint2 sv, int j, uint32_t* r) {
        const uint32_t qa = *reinterpret_cast<const uint32_t*>(kb + (j * 32 + lane) * 16 + w * 4);
        uint32_t s0, s1;
        if (j == 0) { s0 = scl<0>(sv.x); s1 = scl<0>(sv.y); }
        else if (j == 1) { s0 = scl<1>(sv.x); s1 = scl<1>(sv.y); }
        else if (j == 2) { s0 = scl<2>(sv.x); s1 = scl<2>(sv.y); }
        else { s0 = scl<3>(sv.x); s1 = scl<3>(sv.y); }
        dq8(qa, s0, s1, r[0], r[1], r[2], r[3]);
      };
      uint32_t A0[MT][16], A1[MT][16];
      // WGS: the lane's scales; MT 1 keeps them from the first of the four 64-K stages of a 256-K stage, MT 2 reloads them
      // every stage (holding them costs 4 registers there: spills and serialized wgmma at N = 64).
      constexpr bool HOLD = (MT == 1);
      uint2 svw[MT];
      auto step = [&](uint32_t (&A)[MT][16], uint32_t (&Ap)[MT][16], bool sc) {
        const uint32_t slot = it % NS;
        wait_full(slot);
        if constexpr (WGS) {
          if (sc || !HOLD) {
#pragma unroll
            for (int t = 0; t < MT; ++t)
              svw[t] = *reinterpret_cast<const uint2*>(sring + ((it >> 2) % SR) * SC_ENTRY + (wg * MT + t) * moe_sm90_wgs::SCALES +
                                                       moe_sm90_wgs::lane_scale_off(w, lane));
          }
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            const uint4 q = *reinterpret_cast<const uint4*>(aring + slot * A_STAGE + (wg * MT + t) * moe_sm90_wgs::CODES +
                                                            moe_sm90_wgs::lane_code_off(w, lane));
            dqw<0>(q.x, svw[t], &A[t][0]);
            dqw<1>(q.y, svw[t], &A[t][4]);
            dqw<2>(q.z, svw[t], &A[t][8]);
            dqw<3>(q.w, svw[t], &A[t][12]);
          }
        } else {
          uint2 sv[MT];
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            const uint8_t* kb = aring + slot * A_STAGE + (wg * MT + t) * KG_BYTES;
            sv[t] = *reinterpret_cast<const uint2*>(kb + 2048 + g * 32 + w * 8);
          }
#pragma unroll
          for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) dequant(aring + slot * A_STAGE + (wg * MT + t) * KG_BYTES, sv[t], j, &A[t][4 * j]);
        }
        const uint64_t desc = make_desc(sa(bring + slot * B_STAGE));
        __syncwarp();
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int t = 0; t < MT; ++t)
            wgmma_rs<N>(acc[t], A[t][4 * j], A[t][4 * j + 1], A[t][4 * j + 2], A[t][4 * j + 3], desc + 2 * j, 1);
        wg_commit();
        if (!first) {
          wg_wait<1>();
#pragma unroll
          for (int t = 0; t < MT; ++t) fence_ops(Ap[t]);
        }
        if (!first) release(prev);
        first = false;
        prev = slot;
        ++it;
      };
      if constexpr (WGS && HOLD) {
        for (int st = 0; st < NSTAGE_K; st += 4) {  // it % 4 == st % 4: every tile is 64 stages
          step(A0, A1, true);
          step(A1, A0, false);
          step(A0, A1, false);
          step(A1, A0, false);
        }
      } else {
        for (int st = 0; st < NSTAGE_K; st += 2) {
          step(A0, A1, false);
          step(A1, A0, false);
        }
      }
      wg_wait<0>();
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        fence_ops(acc[t]);
        fence_ops(A0[t]);
        fence_ops(A1[t]);
      }
      release(prev);

      // ---- epilogue ----
      // This CTA's timeout flag is set: a wait gave up, so the accumulators may hold partial sums. Write NaN instead of numbers
      // (loud, graph-safe, no host sync); the tile's inter / y rows turn NaN and so does the layer output of those tokens. The
      // host health poll reads err[0]. Healthy launches pay one smem load and a branch per tile.
      if (*(volatile unsigned*)tf) {
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
          for (int i = 0; i < N / 2; ++i) acc[t][i] = __int_as_float(0x7fc00000);
      }
      const float gsv = p.gs[e] * 4194304.0f;  // 2^22: the decode scale carries 2^-22
      const int* sid = p.sorted_ids + blk * N;
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const int rg = rt * RGT + wg * MT + t;  // this warpgroup's t-th 64-row group
        if (G == 1) {
          const int f = rg * 32 + w * 8 + g;
#pragma unroll
          for (int i = 0; i < N / 8; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int rid = ld_s32(sid + 8 * i + 2 * tq + h);
              if (rid < p.nroutes) {
                const float gt = __bfloat162float(__float2bfloat16(acc[t][4 * i + h] * gsv));
                const float up = __bfloat162float(__float2bfloat16(acc[t][4 * i + 2 + h] * gsv));
                p.out[(size_t)rid * HD + f] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              }
            }
          }
        } else {
          const int row = rg * 64 + w * 16 + g;
#pragma unroll
          for (int i = 0; i < N / 8; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int rid = ld_s32(sid + 8 * i + 2 * tq + h);
              if (rid < p.nroutes) {
                p.out[(size_t)rid * HD + row] = __float2bfloat16(acc[t][4 * i + h] * gsv);
                p.out[(size_t)rid * HD + row + 8] = __float2bfloat16(acc[t][4 * i + 2 + h] * gsv);
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace sglang::moe_sm90_pf

#ifndef MUSE_SPARK_DEVICE_ONLY

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

/**
 * \brief Host entry of the prefill expert GEMMs (one tvm-ffi module, `gemm` and `init`).
 * \tparam WGS false: layout B weights (MuseSparkMoePrefill); true: the public WGS copy (MuseSparkMoePrefillWgs, moe_nvfp4_sm90_prefill.cuh).
 */
template <bool WGS>
struct MuseSparkMoePrefillT {
  template <int N, int G, int MT>
  static void ensure_attr() {
    using Cfg = moe_sm90_pf::Cfg<N, moe_sm90_pf::CWG * MT, WGS>;
    static_assert(Cfg::SMEM <= 232448, "shared memory per CTA");
    static bool attr_set = false;  // one process per GPU (TP rank), so once per process is per device
    if (!attr_set) {
      host::RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_sm90_pf::pf_gemm<N, G, MT, WGS>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM));
      attr_set = true;
    }
  }

  template <int N, int G, int MT>
  static void launch_cfg(const moe_sm90_pf::Params& p, int grid, DLDevice device) {
    using Cfg = moe_sm90_pf::Cfg<N, moe_sm90_pf::CWG * MT, WGS>;
    ensure_attr<N, G, MT>();
    host::LaunchKernel(dim3((unsigned)grid), dim3((unsigned)moe_sm90_pf::NTHR), device, Cfg::SMEM)(
        moe_sm90_pf::pf_gemm<N, G, MT, WGS>, p);
  }

  template <int G, int MT>
  static void launch_bs(const moe_sm90_pf::Params& p, int bs, int grid, DLDevice device) {
    if constexpr (MT == 1) {
      if (bs == 64) launch_cfg<64, G, 1>(p, grid, device);
      else launch_cfg<128, G, 1>(p, grid, device);
    } else {
      if (bs == 32) launch_cfg<32, G, 2>(p, grid, device);
      else launch_cfg<64, G, 2>(p, grid, device);
    }
  }

  // Sets the dynamic shared-memory attribute of all eight kernels. Call once before the first launch (and before graph capture).
  static void init() {
    ensure_attr<64, 1, 1>();
    ensure_attr<128, 1, 1>();
    ensure_attr<32, 1, 2>();
    ensure_attr<64, 1, 2>();
    ensure_attr<64, 2, 1>();
    ensure_attr<128, 2, 1>();
    ensure_attr<32, 2, 2>();
    ensure_attr<64, 2, 2>();
  }

  /**
   * \param which          1001 / 1002 (MT 1: 128 weight rows per CTA, bs 64 / 128), 1101 / 1102 (MT 2: 256 rows, bs 32 / 64);
   *                       odd = gate/up GEMM with SwiGLU, even = down GEMM.
   * \param act            gemm1: x [T, 4096] BF16; gemm2: inter [>= 8T, 4096] BF16.
   * \param out            gemm1: inter [>= 8T, 4096] BF16; gemm2: y [>= 8T, 4096] BF16. Rows are route ids (token * 8 + slot).
   * \param wq             [32, 128 (gemm1) or 64 (gemm2), 147456] uint8, paldee layout (layout B tiles); WGS: the 32 experts'
   *                       WGS copies viewed with the same shape (same byte count), and act of gemm1 = x in KPERM3 order.
   * \param gs             [32] FP32 per-expert global scale.
   * \param sorted_ids     [S] int32 from moe_align_block_size(local_ids, bs, ..., ignore_invalid_expert=True); entries >= nroutes pad.
   * \param block_experts  [B] int32, local expert id per token tile (outside 0..31: skipped).
   * \param n_padded       [1] int32, padded route count (device scalar).
   * \param err            [>= 1] int32 counter of timed-out waits (the kernel only adds to it).
   * \param nroutes        8 * T.
   * \param bs             token tile (the block size passed to the align kernel).
   * \param grid           CTAs: the SM count.
   */
  static void gemm(
      int64_t which,
      const tvm::ffi::TensorView act,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView gs,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView block_experts,
      const tvm::ffi::TensorView n_padded,
      const tvm::ffi::TensorView err,
      int64_t nroutes,
      int64_t bs,
      int64_t grid) {
    using namespace host;
    const int64_t base = which % 100, mt = (which % 1000 >= 100) ? 2 : 1;
    RuntimeCheck(which / 1000 == 1 && (base == 1 || base == 2) && (which % 1000) / 100 <= 1, "bad `which`: ", which);
    RuntimeCheck(mt == 1 ? (bs == 64 || bs == 128) : (bs == 32 || bs == 64), "token tile ", bs, " not built for which ", which);
    const int64_t rgn = base == 1 ? 128 : 64;

    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    auto Ra = SymbolicSize{"act_rows"};
    auto Ro = SymbolicSize{"out_rows"};
    auto S = SymbolicSize{"sorted_len"};
    auto B = SymbolicSize{"blocks"};
    auto E = SymbolicSize{"err_slots"};
    TensorMatcher({Ra, moe_sm90_pf::HD}).with_dtype<bf16_t>().with_device(device_).verify(act);
    TensorMatcher({Ro, moe_sm90_pf::HD}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({32, rgn, moe_sm90_pf::RG_BYTES}).with_dtype<uint8_t>().with_device(device_).verify(wq);
    TensorMatcher({32}).with_dtype<fp32_t>().with_device(device_).verify(gs);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(block_experts);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(n_padded);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(err);
    RuntimeCheck(nroutes >= 8 && nroutes % 8 == 0, "nroutes must be 8 * tokens, got ", nroutes);
    RuntimeCheck(Ro.unwrap() >= nroutes, "out needs >= nroutes rows");
    RuntimeCheck(base == 1 ? Ra.unwrap() * 8 >= nroutes : Ra.unwrap() >= nroutes, "act has too few rows");
    RuntimeCheck(S.unwrap() >= bs && B.unwrap() >= 1 && E.unwrap() >= 1, "empty align buffers");
    RuntimeCheck(grid >= 1, "grid must be positive");
    if constexpr (WGS) {
      RuntimeCheck(((uintptr_t)wq.data_ptr() & 15) == 0 && ((uintptr_t)act.data_ptr() & 15) == 0, "16 B alignment");
    }

    moe_sm90_pf::Params p;
    p.act = static_cast<const __nv_bfloat16*>(act.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.wq = static_cast<const uint8_t*>(wq.data_ptr());
    p.gs = static_cast<const float*>(gs.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.block_experts = static_cast<const int*>(block_experts.data_ptr());
    p.n_padded = static_cast<const int*>(n_padded.data_ptr());
    p.nroutes = (int)nroutes;
    p.err = static_cast<unsigned*>(err.data_ptr());
    const DLDevice dev = device_.unwrap();
    if (base == 1) {
      if (mt == 1) launch_bs<1, 1>(p, (int)bs, (int)grid, dev);
      else launch_bs<1, 2>(p, (int)bs, (int)grid, dev);
    } else {
      if (mt == 1) launch_bs<2, 1>(p, (int)bs, (int)grid, dev);
      else launch_bs<2, 2>(p, (int)bs, (int)grid, dev);
    }
  }
};

using MuseSparkMoePrefill = MuseSparkMoePrefillT<false>;

}  // namespace sglang

#endif  // MUSE_SPARK_DEVICE_ONLY
