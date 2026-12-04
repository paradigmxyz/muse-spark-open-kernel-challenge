/**
 * \brief Routed NVFP4 experts for Muse Spark on Hopper (SM90): streaming weight kernels.
 *
 * Marlin (the SM90 default) tiles the token dimension and re-reads nothing, which is right for
 * prefill but leaves decode and verify steps (8 to 256 tokens, 60 to 400 routed pairs per rank)
 * well below HBM bandwidth. These kernels stream each expert's weights exactly as laid out by
 * `permute_experts` (fragment order, one contiguous block per tile pair and 64-k chunk) through
 * TMA bulk copies into a per-CTA shared-memory ring and dequantize in registers:
 *
 * - `route_kernel`: the (token, slot) pairs routed to each local expert, compacted active
 *   experts, and one descriptor per (expert, pair chunk) for the GEMM CTAs.
 * - `moe_ws_kernel`: warp-specialized mma.sync kernel (1 producer warp + 4 consumer warps, each
 *   consumer owns TP tile pairs of 32 weight rows and shares the staged activation rows) for
 *   chunks of 8 * NT pairs. Optional fp32 split-K accumulation, optional silu applied by the
 *   producer (SB), optional per-expert completion counters so GEMM2 CTAs start as GEMM1 finishes.
 * - `moe_wg_kernel`: wgmma kernel (1 producer warp + 1 consumer warpgroup) for chunks of NMAX
 *   pairs, the activation tile fetched by TMA 2D in sorted-pair order; NMAX = 128 is the prefill
 *   configuration (the weights are re-read once per 128 pairs).
 * - `silu_kernel`, `combine_kernel`, `gather_kernel`: glue.
 *
 * Weight block layout (per expert, `WBLK18` = 1152 bytes per (tile pair, 64-k chunk)):
 * codes of tile 0 (512 B: lane-major, 4 words = the lane's A fragments of the 4 k16 steps), codes
 * of tile 1 (512 B), E4M3 block scales of tile 0 (64 B: per row group g, rows g and g+8, steps
 * 0..3) and of tile 1 (64 B). Eight tile pairs of one chunk are one contiguous 9216-byte group:
 * [expert][tile pair / 8][chunk][tile pair % 8][block]. A tile pair is (gate tile r, up tile r +
 * RT/2) for GEMM1 and (tile 2r, tile 2r + 1) for GEMM2. The 4-bit codes have their bits scattered
 * inside each 32-bit word (`permute_experts`) so that the four bf16x2 fragment registers are one
 * mask of the word, of the word times 16, and of two rotations; code * 2^-126 times the scale
 * pattern (scale * 2^64) is exact in bf16 and the epilogue applies 2^62 * global scale.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>

namespace sglang {
namespace muse_nvfp4_moe {

using tvm::ffi::TensorView;

constexpr int KCH = 64;       // k per chunk (4 k16 steps)
constexpr int WBLK18 = 1152;  // bytes per (tile pair, chunk)
constexpr int XROW = 136;     // bf16 per staged activation row (272 B: 16B-aligned, bank-conflict free)
constexpr int WGRP = 8;       // tile pairs per contiguous chunk group
constexpr int DESC_INTS =
    132;                // descriptor ints for chunks of at most 64 pairs: [e | P | row0 | 0 | token x64 | pair x64]
constexpr int NCW = 4;  // consumer warps per ws CTA

__host__ __device__ constexpr int desc_stride(int maxp) {
  return (maxp > 64) ? 4 + 2 * maxp : DESC_INTS;
}
__host__ __device__ constexpr int desc_pair_offset(int maxp) {
  return (maxp > 64) ? 4 + maxp : 68;
}

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t imad(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void grid_dep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void grid_dep_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(av, __low2bfloat162(sv));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  const __nv_bfloat162 r = __hmul2(av, __high2bfloat162(sv));
  return *reinterpret_cast<const uint32_t*>(&r);
}
// scale word (4 E4M3 bytes, k16 steps 0..3 of one row) -> bf16x2 patterns of scale * 2^64:
// t = (step0 | step2 << 16), u = (step1 | step3 << 16)
__device__ __forceinline__ void scale_pats(uint32_t w, uint32_t& t, uint32_t& u) {
  t = imad(w & 0x00FF00FFu, 16u, 0x5C005C00u);
  u = imad(prmt(w, 0u, 0x4341u), 16u, 0x5C005C00u);
}
// multipliers of the dequant read from constant memory so that ptxas keeps them as IMAD on the
// FMA pipe (a shift by an immediate becomes SHF on the half-rate ALU pipe)
struct DqK {
  uint32_t k4, k6;
};
__constant__ uint32_t c_dqk[2] = {16u, 64u};
__device__ __forceinline__ DqK load_dqk() {
  DqK d;
  d.k4 = c_dqk[0];
  d.k6 = c_dqk[1];
  return d;
}
__device__ __forceinline__ uint32_t rotl(uint32_t v, uint32_t n) {
  uint32_t r;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(v), "r"(n));
  return r;
}
// word v (8 codes with scattered bits, see permute_experts) -> the 4 bf16x2 A-fragment registers,
// each value code * 2^-126: 5 LOP3 + 2 SHF + 2 IMAD per word
__device__ __forceinline__ void dequant_word(uint32_t v, uint32_t* a, const DqK& k) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = v & M;
  a[1] = imad(v, k.k4, 0u) & M;
  a[2] = rotl(v, 10u) & M;
  const uint32_t t = rotl(v, 14u) & 0x81808180u;
  a[3] = (imad(v, k.k6, 0u) & 0x00400040u) | t;
}
__device__ __forceinline__ void consumer_bar() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(NCW * 32) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n" ::"r"(
          smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(tmap)),
      "r"(smem_u32(bar)),
      "r"(c0),
      "r"(c1)
      : "memory");
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int NW>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(NW) : "memory");
}
__device__ __forceinline__ void pin_reg(uint32_t& r) {
  asm volatile("" : "+r"(r)::"memory");
}
__device__ __forceinline__ void pin_f(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
// K-major B tile with 128B swizzle: start address (16 B units), LBO 1, SBO 1024 B (8 rows x 128 B), layout 1
__device__ __forceinline__ uint64_t make_bdesc(const void* p) {
  uint64_t d = static_cast<uint64_t>((smem_u32(p) & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(64) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}
template <int N>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t bdesc, int scale_d);
template <>
__device__ __forceinline__ void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, "
      "0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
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
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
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
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}
template <>
__device__ __forceinline__ void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
      "%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,"
      "%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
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
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}
template <int NN>
__device__ __forceinline__ void
wg_mma_pair(float* acc0, float* acc1, const uint32_t* a0, const uint32_t* a1, uint64_t bd) {
  wgmma_rs<NN>(acc0, a0, bd, 1);
  wgmma_rs<NN>(acc1, a1, bd, 1);
}

// ---------------------------------------------------------------- router
constexpr int ROUTE_SMEM_PAIRS = 8192;  // the per-expert pair lists stay in shared memory when count * m fits
constexpr int ROUTE_THREADS = 1024;

/**
 * One CTA routes: per local expert the (token, slot) pairs sent to it (any order within an expert),
 * the active experts compacted, the exclusive prefix of their pair counts (sorted-row bases), the
 * sorted row -> token map, and one descriptor per (active expert slot, pair chunk) for the GEMM
 * CTAs: [e or -1, P, row0, 0, token row x maxp, pair x maxp]. The other CTAs zero `zero` (the
 * fp32 buffer GEMM1 accumulates into). `ready` (the per-expert completion counters) is zeroed too.
 */
__global__ void __launch_bounds__(ROUTE_THREADS) route_kernel(
    const int32_t* __restrict__ ids,
    int P,
    int lo,
    int count,
    int m,
    int topk,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ active,
    int32_t* __restrict__ nact,
    int32_t* __restrict__ desc,
    int maxp,
    int chunks,
    int zmax,
    float* __restrict__ zero,
    int64_t zcount,
    int32_t* __restrict__ srow_tok,
    int32_t* __restrict__ ready) {
  __shared__ int cnt[256];
  __shared__ int wsum[32];
  __shared__ int sact[256];
  __shared__ int spre[257];
  __shared__ int snact;
  __shared__ int ssorted[ROUTE_SMEM_PAIRS];
  // Wait first: `ids` and every buffer written below may alias the preceding kernel's. Then let
  // GEMM1 launch; it zeroes GEMM2's accumulator before its own wait, so it must only ever
  // overlap this kernel.
  grid_dep_wait();
  grid_dep_launch();
  if (zcount > 0) {
    float4* z4 = reinterpret_cast<float4*>(zero);
    const int64_t n4 = zcount / 4;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
      z4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (blockIdx.x > 0) return;
  const bool insm = static_cast<int64_t>(count) * m <= ROUTE_SMEM_PAIRS;
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    cnt[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < P; i += blockDim.x) {
    const int e = ids[i] - lo;
    if (e >= 0 && e < count) {
      const int s = atomicAdd(&cnt[e], 1);
      sorted[e * m + s] = i;
      if (insm) ssorted[e * m + s] = i;
    }
  }
  __syncthreads();
  // compaction: a block-wide exclusive scan of (cnt > 0) over count <= blockDim.x experts
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = (threadIdx.x < count) ? cnt[threadIdx.x] : 0;
  if (threadIdx.x < count) counts[threadIdx.x] = c;
  const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
  if (lane == 0) wsum[warp] = __popc(bal);
  __syncthreads();
  int base = 0;
  for (int w = 0; w < warp; ++w)
    base += wsum[w];
  if (c > 0) {
    const int pos = base + __popc(bal & ((1u << lane) - 1u));
    active[pos] = threadIdx.x;
    sact[pos] = threadIdx.x;
  }
  if (threadIdx.x == 0) {
    int tot = 0;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w)
      tot += wsum[w];
    nact[0] = tot;
    snact = tot;
  }
  __syncthreads();
  const int na = snact;
  if (na <= 32) {
    if (warp == 0) {
      const int ck = (lane < na) ? cnt[sact[lane]] : 0;
      int inc = ck;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
      }
      if (lane < na) spre[lane] = inc - ck;
      const int tot = __shfl_sync(0xffffffffu, inc, 31);
      if (lane == 0) {
        spre[na] = tot;
        nact[1] = tot;
      }
    }
  } else if (threadIdx.x == 0) {
    int acc = 0;
    for (int k = 0; k < na; ++k) {
      spre[k] = acc;
      acc += cnt[sact[k]];
    }
    spre[na] = acc;
    nact[1] = acc;
  }
  for (int i = threadIdx.x; i < zmax; i += blockDim.x)
    ready[i] = 0;
  __syncthreads();
  // one warp per (expert slot, pair chunk) descriptor; the lanes cover its maxp entries
  const int units = zmax * chunks;
  const bool tk8 = (topk == 8);
  const int dstr = desc_stride(maxp);
  const int poff = desc_pair_offset(maxp);
  const int rounds = (maxp > 64) ? maxp / 32 : 2;
  for (int u = warp; u < units; u += static_cast<int>(blockDim.x >> 5)) {
    const int zi = u / chunks, pc = u - zi * chunks;
    int32_t* dd = desc + static_cast<int64_t>(u) * dstr;
    int e = -1, pe = 0, r0 = 0;
    if (zi < na) {
      e = sact[zi];
      pe = min(cnt[e] - pc * maxp, maxp);
      r0 = spre[zi] + pc * maxp;
      if (pe <= 0) {
        e = -1;
        pe = 0;
      }
    }
    if (lane == 0) {
      dd[0] = e;
      dd[1] = pe;
      dd[2] = r0;
      dd[3] = 0;
    }
    for (int h = 0; h < rounds; ++h) {
      const int p = lane + 32 * h;
      int tok = 0, pair = 0;
      if (e >= 0 && p < pe) {
        const int idx = e * m + pc * maxp + p;
        pair = insm ? ssorted[idx] : sorted[idx];
        tok = tk8 ? (pair >> 3) : (pair / topk);
        srow_tok[r0 + p] = tok;
      }
      dd[4 + p] = tok;
      dd[poff + p] = pair;
    }
  }
}

// ---------------------------------------------------------------- warp-specialized mma.sync kernel
__host__ __device__ constexpr int ws_smem_bytes(int nt, int tp, int stages, int cps) {
  return 256 + stages * (NCW * tp * cps * WBLK18 + 8 * nt * XROW * 2) + 64;
}

/**
 * \tparam GEMM1 gate/up projection (silu(gate) * up epilogue, or fp32 gate|up sums with OUTF32)
 * \tparam NT pair blocks of 8 per chunk (chunk = 8 * NT pairs)
 * \tparam TP tile pairs per consumer warp
 * \tparam STG ring stages, CPS chunks (64 k) per stage
 * \tparam SB GEMM2 whose producer applies silu(gate) * up to the fp32 GEMM1 sums while staging B
 * \tparam OUTF32 accumulate fp32 into zbuf with atomics (split-K without partials)
 * \tparam MINB resident CTAs per SM the registers are planned for
 * \tparam DEPMODE 0 plain; 1 GEMM1 signals per-expert completion; 2 GEMM2 waits on it
 */
template <bool GEMM1, int NT, int TP, int STG, int CPS, bool SB, bool OUTF32, int MINB, int DEPMODE>
__global__ void __launch_bounds__(32 * (NCW + 1), MINB) moe_ws_kernel(
    const uint8_t* __restrict__ wi,
    const float* __restrict__ gs,
    const __nv_bfloat16* __restrict__ bmat,
    const int32_t* __restrict__ desc,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial,
    int32_t* __restrict__ ctr,
    float* __restrict__ zbuf,
    float* __restrict__ zero,
    int64_t zcount,
    int lo,
    int K,
    int N,
    int ksplit,
    int pairs_total,
    int32_t* __restrict__ ready,
    int need) {
  constexpr int MAXP = 8 * NT;
  constexpr bool DUAL = (NT * TP) <= 2;
  static_assert(!SB || (!GEMM1 && MAXP <= 32), "SB is GEMM2 with at most 32 pairs per chunk");
  constexpr int CB = NCW * TP * WBLK18;  // weight bytes per chunk (the CTA's tile pairs, one contiguous block)
  constexpr int WST = CPS * CB;          // weight bytes per stage
  static_assert(WGRP % (NCW * TP) == 0, "the CTA's tile pairs must fit one layout group");
  constexpr int XST = CPS * KCH * 2;  // activation bytes per row per stage
  static_assert(STG <= 16, "barriers live in the first 256 bytes");
  static_assert(NCW * TP <= 32, "one producer lane per tile pair");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + STG;
  uint8_t* wring = smem + 256;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(wring + STG * WST);
  int* flag = reinterpret_cast<int*>(xs + STG * MAXP * XROW);

  if (zcount > 0) {
    const int64_t ncta = static_cast<int64_t>(gridDim.x) * gridDim.y * gridDim.z;
    const int64_t cta = (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const int64_t per = (zcount / 4 + ncta - 1) / ncta;
    float4* z4 = reinterpret_cast<float4*>(zero);
    const int64_t end = min(zcount / 4, (cta + 1) * per);
    for (int64_t i = cta * per + threadIdx.x; i < end; i += 32 * (NCW + 1))
      z4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (DEPMODE == 1 && zcount > 0) __threadfence();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STG; ++s) {
      mbar_init(full + s, SB ? 2 : 1);
      mbar_init(empty + s, NCW);
    }
    fence_mbar_init();
  }
  if (DEPMODE != 2) grid_dep_wait();
  if (DEPMODE == 1) grid_dep_launch();  // GEMM2's CTAs may launch now; they gate on the counters
  const int zi = blockIdx.z / ksplit, split = blockIdx.z - zi * ksplit;
  const int32_t* d = desc + (zi * gridDim.y + blockIdx.y) * DESC_INTS;
  const int4 head = __ldg(reinterpret_cast<const int4*>(d));
  const int e = head.x;
  if (e < 0) {
    if (DEPMODE == 1 && threadIdx.x == 0) atomicAdd(ready + zi, 1);
    return;
  }
  auto signal_done = [&]() {  // consumer warps only (the producer has exited)
    if (DEPMODE == 1) {
      __threadfence();
      consumer_bar();
      if (threadIdx.x == 0) atomicAdd(ready + zi, 1);
    }
  };
  const int P = head.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int RTB = N >> (GEMM1 ? 4 : 5);
  const int KC = K / KCH;
  const int KCC = KC / ksplit;
  const int kc0 = split * KCC;
  const int nst = KCC / CPS;
  const int tp0 = blockIdx.x * (NCW * TP);
  const int64_t ge = lo + e;

  if (DEPMODE == 2 && threadIdx.x == 0) {
    while (atomicAdd(ready + zi, 0) < need)
      __nanosleep(256);
    __threadfence();
  }
  __syncthreads();

  if (warp == NCW) {  // ---------------- producer
    const uint8_t* wgb =
        wi + (((ge * (RTB / WGRP) + tp0 / WGRP) * static_cast<int64_t>(KC) + kc0) * WGRP + (tp0 % WGRP)) * WBLK18;
    const int myrow = (lane < P) ? __ldg(d + (GEMM1 ? 4 : 68) + lane) : 0;
    const int myrow2 = (MAXP > 32 && lane + 32 < P) ? __ldg(d + (GEMM1 ? 4 : 68) + lane + 32) : 0;
    const __nv_bfloat16* xrow = bmat + static_cast<int64_t>(myrow) * K + kc0 * KCH;
    const __nv_bfloat16* xrow2 = bmat + static_cast<int64_t>(myrow2) * K + kc0 * KCH;
    for (int stage = 0; stage < nst; ++stage) {
      const int slot = stage % STG;
      if (stage >= STG) mbar_wait(empty + slot, ((stage / STG) + 1) & 1);
      if (lane == 0) mbar_expect_tx(full + slot, SB ? WST : WST + P * XST);  // SB: rows written by the producer
      __syncwarp();
      if (lane < CPS)
        bulk_g2s(
            wring + slot * WST + lane * CB,
            wgb + (static_cast<int64_t>(stage) * CPS + lane) * (static_cast<int64_t>(WGRP) * WBLK18),
            CB,
            full + slot);
      if (!SB && lane < P) bulk_g2s(xs + (slot * MAXP + lane) * XROW, xrow + CPS * stage * KCH, XST, full + slot);
      if (!SB && MAXP > 32 && lane + 32 < P)
        bulk_g2s(xs + (slot * MAXP + lane + 32) * XROW, xrow2 + CPS * stage * KCH, XST, full + slot);
      if constexpr (SB) {
        // B rows of this stage: silu(gate) * up of the fp32 GEMM1 sums ([pairs, 2K]: gate then up)
        const float* zb = reinterpret_cast<const float*>(bmat);
        const int k0 = (kc0 + CPS * stage) * KCH;
        constexpr int QPR = XST / 8;  // 4-element groups per row per stage
        for (int it = lane; it < P * QPR; it += 32) {
          const int r = it / QPR, q = it - r * QPR;
          const int row = __shfl_sync(0xffffffffu, myrow, r);
          const float* zg = zb + static_cast<int64_t>(row) * (2L * K) + k0 + q * 4;
          const float4 gg = __ldcg(reinterpret_cast<const float4*>(zg));
          const float4 uu = __ldcg(reinterpret_cast<const float4*>(zg + K));
          const float r0 = gg.x / (1.f + __expf(-gg.x)) * uu.x, r1 = gg.y / (1.f + __expf(-gg.y)) * uu.y;
          const float r2 = gg.z / (1.f + __expf(-gg.z)) * uu.z, r3 = gg.w / (1.f + __expf(-gg.w)) * uu.w;
          const __nv_bfloat162 lo2 = __floats2bfloat162_rn(r0, r1), hi2 = __floats2bfloat162_rn(r2, r3);
          uint2 pk;
          pk.x = *reinterpret_cast<const uint32_t*>(&lo2);
          pk.y = *reinterpret_cast<const uint32_t*>(&hi2);
          *reinterpret_cast<uint2*>(xs + (slot * MAXP + r) * XROW + q * 4) = pk;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(full + slot);
      }
    }
    return;
  }

  // ---------------- consumers
  const int cw = warp;
  const DqK dk = load_dqk();
  float acc[TP][2][NT][4], accb[TP][2][DUAL ? NT : 1][4];
#pragma unroll
  for (int tp = 0; tp < TP; ++tp)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[tp][i][nt][q] = 0.f;
#pragma unroll
      for (int nt = 0; nt < (DUAL ? NT : 1); ++nt)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          accb[tp][i][nt][q] = 0.f;
    }

#pragma unroll 1
  for (int stage = 0; stage < nst; ++stage) {
    const int slot = stage % STG;
    mbar_wait(full + slot, (stage / STG) & 1);
    const __nv_bfloat16* xsl = xs + slot * MAXP * XROW;
#pragma unroll
    for (int c2 = 0; c2 < CPS; ++c2) {
      uint32_t w0w[TP][4], w1w[TP][4];
      uint32_t t0g[TP], u0g[TP], t0g8[TP], u0g8[TP], t1g[TP], u1g[TP], t1g8[TP], u1g8[TP];
#pragma unroll
      for (int tp = 0; tp < TP; ++tp) {
        const uint8_t* blk = wring + slot * WST + c2 * CB + (cw * TP + tp) * WBLK18;
        const uint4 w0 = *reinterpret_cast<const uint4*>(blk + lane * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(blk + 512 + lane * 16);
        const uint2 s0 = *reinterpret_cast<const uint2*>(blk + 1024 + g * 8);
        const uint2 s1 = *reinterpret_cast<const uint2*>(blk + 1088 + g * 8);
        w0w[tp][0] = w0.x;
        w0w[tp][1] = w0.y;
        w0w[tp][2] = w0.z;
        w0w[tp][3] = w0.w;
        w1w[tp][0] = w1.x;
        w1w[tp][1] = w1.y;
        w1w[tp][2] = w1.z;
        w1w[tp][3] = w1.w;
        scale_pats(s0.x, t0g[tp], u0g[tp]);
        scale_pats(s0.y, t0g8[tp], u0g8[tp]);
        scale_pats(s1.x, t1g[tp], u1g[tp]);
        scale_pats(s1.y, t1g8[tp], u1g8[tp]);
      }
      // activation fragments of this chunk: ldmatrix.x4 loads (b0, b1) of two k16 steps at once
      uint32_t bq[NT][4][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const __nv_bfloat16* pq =
              xsl + (nt * 8 + (lane & 7)) * XROW + c2 * KCH + 32 * jj + ((lane >> 3) & 1) * 8 + ((lane >> 4) & 1) * 16;
          ldsm_x4(bq[nt][2 * jj][0], bq[nt][2 * jj][1], bq[nt][2 * jj + 1][0], bq[nt][2 * jj + 1][1], pq);
        }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int tp = 0; tp < TP; ++tp) {
          uint32_t a0[4], a1[4];
          dequant_word(w0w[tp][j], a0, dk);
          dequant_word(w1w[tp][j], a1, dk);
          const uint32_t p0 = (j & 1) ? u0g[tp] : t0g[tp], p08 = (j & 1) ? u0g8[tp] : t0g8[tp];
          const uint32_t p1 = (j & 1) ? u1g[tp] : t1g[tp], p18 = (j & 1) ? u1g8[tp] : t1g8[tp];
          if (j < 2) {
            a0[0] = bmul2_lo(a0[0], p0);
            a0[1] = bmul2_lo(a0[1], p08);
            a0[2] = bmul2_lo(a0[2], p0);
            a0[3] = bmul2_lo(a0[3], p08);
            a1[0] = bmul2_lo(a1[0], p1);
            a1[1] = bmul2_lo(a1[1], p18);
            a1[2] = bmul2_lo(a1[2], p1);
            a1[3] = bmul2_lo(a1[3], p18);
          } else {
            a0[0] = bmul2_hi(a0[0], p0);
            a0[1] = bmul2_hi(a0[1], p08);
            a0[2] = bmul2_hi(a0[2], p0);
            a0[3] = bmul2_hi(a0[3], p08);
            a1[0] = bmul2_hi(a1[0], p1);
            a1[1] = bmul2_hi(a1[1], p18);
            a1[2] = bmul2_hi(a1[2], p1);
            a1[3] = bmul2_hi(a1[3], p18);
          }
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if constexpr (DUAL) {
              if (j & 1) {
                mma16816(accb[tp][0][nt], a0, bq[nt][j][0], bq[nt][j][1]);
                mma16816(accb[tp][1][nt], a1, bq[nt][j][0], bq[nt][j][1]);
              } else {
                mma16816(acc[tp][0][nt], a0, bq[nt][j][0], bq[nt][j][1]);
                mma16816(acc[tp][1][nt], a1, bq[nt][j][0], bq[nt][j][1]);
              }
            } else {
              mma16816(acc[tp][0][nt], a0, bq[nt][j][0], bq[nt][j][1]);
              mma16816(acc[tp][1][nt], a1, bq[nt][j][0], bq[nt][j][1]);
            }
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + slot);
  }
  if constexpr (DUAL) {
#pragma unroll
    for (int tp = 0; tp < TP; ++tp)
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int q = 0; q < 4; ++q)
            acc[tp][i][nt][q] += accb[tp][i][nt][q];
  }
  grid_dep_launch();

  // global scales: GEMM1 reads [expert][gate, up], GEMM2 [expert]; 2^62 undoes the 2^-126 * 2^64 of the dequant
  const float gsc_a = gs[GEMM1 ? 2 * ge : ge] * 4.611686018427388e18f;
  const float gsc_b = gs[GEMM1 ? 2 * ge + 1 : ge] * 4.611686018427388e18f;
  const int64_t NP = GEMM1 ? 2L * N : static_cast<int64_t>(N);
  auto epilogue = [&](int tp, float (&v)[2][NT][4]) {
    const int n0 = (tp0 + cw * TP + tp) * (GEMM1 ? 16 : 32);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int p = nt * 8 + 2 * t + (q & 1);
        if (p < P) {
          const int pair = __ldg(d + 68 + p);
          const int n = n0 + g + ((q >> 1) << 3);
          const float v1 = v[0][nt][q] * gsc_a, v2 = v[1][nt][q] * gsc_b;
          if (GEMM1 && OUTF32) {
            atomicAdd(zbuf + static_cast<int64_t>(pair) * NP + n, v1);
            atomicAdd(zbuf + static_cast<int64_t>(pair) * NP + N + n, v2);
          } else if (GEMM1) {
            out[static_cast<int64_t>(pair) * N + n] = __float2bfloat16(v1 / (1.f + __expf(-v1)) * v2);
          } else if (OUTF32) {
            atomicAdd(zbuf + static_cast<int64_t>(pair) * N + n, v1);
            atomicAdd(zbuf + static_cast<int64_t>(pair) * N + n + 16, v2);
          } else {
            out[static_cast<int64_t>(pair) * N + n] = __float2bfloat16(v1);
            out[static_cast<int64_t>(pair) * N + n + 16] = __float2bfloat16(v2);
          }
        }
      }
  };
  if (ksplit == 1 || OUTF32) {
#pragma unroll
    for (int tp = 0; tp < TP; ++tp)
      epilogue(tp, acc[tp]);
    signal_done();
    return;
  }
  // split-K: fp32 partials; the last CTA of this tile group sums them and runs the epilogue
  const int64_t pbase = static_cast<int64_t>(split) * pairs_total;
#pragma unroll
  for (int tp = 0; tp < TP; ++tp) {
    const int n0 = (tp0 + cw * TP + tp) * (GEMM1 ? 16 : 32);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int p = nt * 8 + 2 * t + (q & 1);
        if (p < P) {
          const int pair = __ldg(d + 68 + p);
          const int n = n0 + g + ((q >> 1) << 3);
          float* row = partial + (pbase + pair) * NP;
          row[n] = acc[tp][0][nt][q];
          row[n + (GEMM1 ? static_cast<int64_t>(N) : 16L)] = acc[tp][1][nt][q];
        }
      }
  }
  __threadfence();
  consumer_bar();
  const int cidx =
      (static_cast<int>(blockIdx.z) / ksplit * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y)) *
          static_cast<int>(gridDim.x) +
      static_cast<int>(blockIdx.x);
  if (threadIdx.x == 0) {
    const int old = atomicAdd(ctr + cidx, 1);
    const int last = (old == ksplit - 1) ? 1 : 0;
    if (last) ctr[cidx] = 0;
    *flag = last;
  }
  consumer_bar();
  if (*flag == 0) {
    signal_done();
    return;
  }
  __threadfence();
#pragma unroll
  for (int tp = 0; tp < TP; ++tp) {
    const int n0 = (tp0 + cw * TP + tp) * (GEMM1 ? 16 : 32);
    float sum[2][NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        sum[0][nt][q] = 0.f;
        sum[1][nt][q] = 0.f;
        const int p = nt * 8 + 2 * t + (q & 1);
        if (p < P) {
          const int pair = __ldg(d + 68 + p);
          const int n = n0 + g + ((q >> 1) << 3);
          for (int s = 0; s < ksplit; ++s) {
            const float* row = partial + (static_cast<int64_t>(s) * pairs_total + pair) * NP;
            sum[0][nt][q] += __ldcg(row + n);
            sum[1][nt][q] += __ldcg(row + n + (GEMM1 ? static_cast<int64_t>(N) : 16L));
          }
        }
      }
    epilogue(tp, sum);
  }
  signal_done();
}

// ---------------------------------------------------------------- wgmma kernel (chunks of NMAX pairs)
__host__ __device__ constexpr int wg_smem_bytes(int stages, int tp, int cps, int nmax) {
  return 1024 + stages * (cps * nmax * 128 + 4 * tp * cps * WBLK18) + 256 + 64;
}

/**
 * CTA = producer warp + one consumer warpgroup (4 warps, 4 * TP tile pairs). Per 64-k stage the
 * producer TMA-loads the B tile (NN activation rows in sorted-pair order, 128B-swizzled) and the
 * weight blocks; the consumers dequantize their fragments into registers and issue wgmma m64nNNk16
 * (NN = 16 / 32 / 64 / 128 by the chunk's pair count). GEMM1 writes rows in sorted-pair order.
 */
template <bool GEMM1, int STG, int TP, int CPS, int MINB, int NMAX>
__global__ void __launch_bounds__(160, MINB) moe_wg_kernel(
    const uint8_t* __restrict__ wi,
    const float* __restrict__ gs,
    const __grid_constant__ CUtensorMap tm16,
    const __grid_constant__ CUtensorMap tm32,
    const __grid_constant__ CUtensorMap tm64,
    const __grid_constant__ CUtensorMap tm128,
    const int32_t* __restrict__ desc,
    __nv_bfloat16* __restrict__ out,
    int lo,
    int K,
    int N,
    int pairs_total) {
  static_assert(NMAX == 32 || NMAX == 64 || NMAX == 128, "pairs per chunk");
  constexpr int CB = 4 * TP * WBLK18;
  constexpr int WST = CPS * CB;
  static_assert(WGRP % (4 * TP) == 0, "the CTA's tile pairs must fit one layout group");
  constexpr int BSUB = NMAX * 128;  // one 64-k B sub-tile (1024-aligned)
  constexpr int BST = CPS * BSUB;
  constexpr int DSTR = desc_stride(NMAX);
  constexpr int POFF = desc_pair_offset(NMAX);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t* bt = smem;
  uint8_t* wring = smem + STG * BST;
  uint64_t* full = reinterpret_cast<uint64_t*>(wring + STG * WST);
  uint64_t* empty = full + STG;
  static_assert(2 * STG * 8 <= 256, "barriers");
  static_assert(4 * TP <= 32, "one producer lane per tile pair");

  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STG; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 4);
    }
    fence_mbar_init();
  }
  grid_dep_wait();
  const int zi = blockIdx.z;
  const int32_t* d = desc + (zi * gridDim.y + blockIdx.y) * DSTR;
  const int4 head = __ldg(reinterpret_cast<const int4*>(d));
  const int e = head.x;
  if (e < 0) return;
  const int P = head.y, row0 = head.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int RTB = N >> (GEMM1 ? 4 : 5);
  const int KC = K / KCH;
  const int nst = KC / CPS;
  const int tp0 = blockIdx.x * (4 * TP);
  const int64_t ge = lo + e;
  const int nb = (P + 7) >> 3;
  const int NN = (nb <= 2) ? 16 : ((NMAX == 32 || nb <= 4) ? 32 : ((NMAX == 64 || nb <= 8) ? 64 : 128));

  __syncthreads();

  if (warp == 4) {  // ---------------- producer
    const uint8_t* wgb =
        wi + (((ge * (RTB / WGRP) + tp0 / WGRP) * static_cast<int64_t>(KC)) * WGRP + (tp0 % WGRP)) * WBLK18;
    for (int stage = 0; stage < nst; ++stage) {
      const int slot = stage % STG;
      if (stage >= STG) mbar_wait(empty + slot, ((stage / STG) + 1) & 1);
      if (lane == 0) {
        mbar_expect_tx(full + slot, WST + CPS * NN * 128);
#pragma unroll
        for (int c2 = 0; c2 < CPS; ++c2)
          tma_load_2d(
              bt + slot * BST + c2 * BSUB,
              (NN == 16) ? &tm16 : ((NN == 32) ? &tm32 : ((NN == 64) ? &tm64 : &tm128)),
              (stage * CPS + c2) * KCH,
              row0,
              full + slot);
      }
      __syncwarp();
      if (lane < CPS)
        bulk_g2s(
            wring + slot * WST + lane * CB,
            wgb + (static_cast<int64_t>(stage) * CPS + lane) * (static_cast<int64_t>(WGRP) * WBLK18),
            CB,
            full + slot);
    }
    return;
  }

  // ---------------- consumers: warp cw owns tile pairs tp0 + cw * TP + tp
  const int cw = warp;
  const DqK dk = load_dqk();
  float acc[TP][2][NMAX / 2];
#pragma unroll
  for (int tp = 0; tp < TP; ++tp)
#pragma unroll
    for (int i = 0; i < NMAX / 2; ++i) {
      acc[tp][0][i] = 0.f;
      acc[tp][1][i] = 0.f;
    }

#pragma unroll 1
  for (int stage = 0; stage < nst; ++stage) {
    const int slot = stage % STG;
    mbar_wait(full + slot, (stage / STG) & 1);
    uint32_t a0[CPS][TP][4][4], a1[CPS][TP][4][4];
#pragma unroll
    for (int c2 = 0; c2 < CPS; ++c2)
#pragma unroll
      for (int tp = 0; tp < TP; ++tp) {
        const uint8_t* blk = wring + slot * WST + c2 * CB + (cw * TP + tp) * WBLK18;
        const uint4 w0 = *reinterpret_cast<const uint4*>(blk + lane * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(blk + 512 + lane * 16);
        const uint2 s0 = *reinterpret_cast<const uint2*>(blk + 1024 + g * 8);
        const uint2 s1 = *reinterpret_cast<const uint2*>(blk + 1088 + g * 8);
        const uint32_t w0w[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1w[4] = {w1.x, w1.y, w1.z, w1.w};
        uint32_t t0g, u0g, t0g8, u0g8, t1g, u1g, t1g8, u1g8;
        scale_pats(s0.x, t0g, u0g);
        scale_pats(s0.y, t0g8, u0g8);
        scale_pats(s1.x, t1g, u1g);
        scale_pats(s1.y, t1g8, u1g8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* q0 = a0[c2][tp][j];
          uint32_t* q1 = a1[c2][tp][j];
          dequant_word(w0w[j], q0, dk);
          dequant_word(w1w[j], q1, dk);
          const uint32_t p0 = (j & 1) ? u0g : t0g, p08 = (j & 1) ? u0g8 : t0g8;
          const uint32_t p1 = (j & 1) ? u1g : t1g, p18 = (j & 1) ? u1g8 : t1g8;
          if (j < 2) {
            q0[0] = bmul2_lo(q0[0], p0);
            q0[1] = bmul2_lo(q0[1], p08);
            q0[2] = bmul2_lo(q0[2], p0);
            q0[3] = bmul2_lo(q0[3], p08);
            q1[0] = bmul2_lo(q1[0], p1);
            q1[1] = bmul2_lo(q1[1], p18);
            q1[2] = bmul2_lo(q1[2], p1);
            q1[3] = bmul2_lo(q1[3], p18);
          } else {
            q0[0] = bmul2_hi(q0[0], p0);
            q0[1] = bmul2_hi(q0[1], p08);
            q0[2] = bmul2_hi(q0[2], p0);
            q0[3] = bmul2_hi(q0[3], p08);
            q1[0] = bmul2_hi(q1[0], p1);
            q1[1] = bmul2_hi(q1[1], p18);
            q1[2] = bmul2_hi(q1[2], p1);
            q1[3] = bmul2_hi(q1[3], p18);
          }
        }
      }
    wg_fence();
#pragma unroll
    for (int c2 = 0; c2 < CPS; ++c2) {
      const uint64_t bdesc0 = make_bdesc(bt + slot * BST + c2 * BSUB);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint64_t bd = bdesc0 + static_cast<uint64_t>(2 * j);
#pragma unroll
        for (int tp = 0; tp < TP; ++tp) {
          if (NN == 16)
            wg_mma_pair<16>(acc[tp][0], acc[tp][1], a0[c2][tp][j], a1[c2][tp][j], bd);
          else if (NN == 32)
            wg_mma_pair<32>(acc[tp][0], acc[tp][1], a0[c2][tp][j], a1[c2][tp][j], bd);
          else if constexpr (NMAX >= 64) {
            if (NN == 64)
              wg_mma_pair<64>(acc[tp][0], acc[tp][1], a0[c2][tp][j], a1[c2][tp][j], bd);
            else if constexpr (NMAX >= 128)
              wg_mma_pair<128>(acc[tp][0], acc[tp][1], a0[c2][tp][j], a1[c2][tp][j], bd);
          }
        }
      }
    }
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int c2 = 0; c2 < CPS; ++c2)
#pragma unroll
      for (int tp = 0; tp < TP; ++tp)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            pin_reg(a0[c2][tp][j][i]);
            pin_reg(a1[c2][tp][j][i]);
          }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + slot);
  }
#pragma unroll
  for (int tp = 0; tp < TP; ++tp)
#pragma unroll
    for (int i = 0; i < NMAX / 2; ++i) {
      pin_f(acc[tp][0][i]);
      pin_f(acc[tp][1][i]);
    }
  grid_dep_launch();

  const float gsc_a = gs[GEMM1 ? 2 * ge : ge] * 4.611686018427388e18f;
  const float gsc_b = gs[GEMM1 ? 2 * ge + 1 : ge] * 4.611686018427388e18f;
#pragma unroll
  for (int tp = 0; tp < TP; ++tp) {
    const int n0 = (tp0 + cw * TP + tp) * (GEMM1 ? 16 : 32);
#pragma unroll
    for (int nt = 0; nt < NMAX / 8; ++nt) {
      if (nt >= nb) break;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int p = nt * 8 + 2 * t + (q & 1);
        if (p < P) {
          const int n = n0 + g + ((q >> 1) << 3);
          const float v1 = acc[tp][0][nt * 4 + q] * gsc_a, v2 = acc[tp][1][nt * 4 + q] * gsc_b;
          if (GEMM1) {
            out[static_cast<int64_t>(row0 + p) * N + n] = __float2bfloat16(v1 / (1.f + __expf(-v1)) * v2);
          } else {
            const int pair = __ldg(d + POFF + p);
            out[static_cast<int64_t>(pair) * N + n] = __float2bfloat16(v1);
            out[static_cast<int64_t>(pair) * N + n + 16] = __float2bfloat16(v2);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- glue kernels
// silu(gate) * up from the fp32 [pairs, 2I] GEMM1 sums
__global__ void __launch_bounds__(256) silu_kernel(const float* __restrict__ z, __nv_bfloat16* __restrict__ o, int I) {
  grid_dep_wait();
  grid_dep_launch();
  const int64_t p = blockIdx.x;
  const int h = (blockIdx.y * 256 + threadIdx.x) * 4;
  if (h >= I) return;
  const float4 g = *reinterpret_cast<const float4*>(z + p * 2 * I + h);
  const float4 u = *reinterpret_cast<const float4*>(z + p * 2 * I + I + h);
  const float r0 = g.x / (1.f + __expf(-g.x)) * u.x, r1 = g.y / (1.f + __expf(-g.y)) * u.y;
  const float r2 = g.z / (1.f + __expf(-g.z)) * u.z, r3 = g.w / (1.f + __expf(-g.w)) * u.w;
  const __nv_bfloat162 lo2 = __floats2bfloat162_rn(r0, r1), hi2 = __floats2bfloat162_rn(r2, r3);
  uint2 pk;
  pk.x = *reinterpret_cast<const uint32_t*>(&lo2);
  pk.y = *reinterpret_cast<const uint32_t*>(&hi2);
  *reinterpret_cast<uint2*>(o + p * I + h) = pk;
}

// out[t] = sum over local slots s of tw[t, s] * rmsnorm(nw * y[t * 8 + s]) (weight-first post-expert norm);
// one CTA of 1024 threads per token, thread owns h = 4 * tid + 4096 * q (NQ = H / 4096). The inputs that
// do not depend on the GEMMs are read before the grid dependency wait; all y loads are issued at once.
template <bool YF32, int NQ>
__global__ void __launch_bounds__(1024) combine_kernel(
    const void* __restrict__ yv,
    const int32_t* __restrict__ ids,
    const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ out,
    int lo,
    int count,
    float eps,
    int H) {
  constexpr int K = 8;
  __shared__ float red[32][K];
  __shared__ float coef[K];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float w[NQ][4];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const uint2 nn = __ldg(reinterpret_cast<const uint2*>(nw + 4 * tid + 4096 * q));
    const __nv_bfloat162 n0 = *reinterpret_cast<const __nv_bfloat162*>(&nn.x);
    const __nv_bfloat162 n1 = *reinterpret_cast<const __nv_bfloat162*>(&nn.y);
    w[q][0] = __bfloat162float(n0.x);
    w[q][1] = __bfloat162float(n0.y);
    w[q][2] = __bfloat162float(n1.x);
    w[q][3] = __bfloat162float(n1.y);
  }
  unsigned lmask = 0u;
#pragma unroll
  for (int s = 0; s < K; ++s) {
    const int id = __ldg(ids + t * K + s);
    lmask |= ((id >= lo) && (id < lo + count)) ? (1u << s) : 0u;
  }
  const float tws = (tid < K) ? __ldg(tw + t * K + tid) : 0.f;
  grid_dep_wait();
  grid_dep_launch();
  float v[K][NQ][4];
#pragma unroll
  for (int s = 0; s < K; ++s)
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const int64_t off = static_cast<int64_t>(t * K + s) * H + 4 * tid + 4096 * q;
      if (YF32) {
        const float4 f = __ldcg(reinterpret_cast<const float4*>(static_cast<const float*>(yv) + off));
        v[s][q][0] = f.x;
        v[s][q][1] = f.y;
        v[s][q][2] = f.z;
        v[s][q][3] = f.w;
      } else {
        const uint2 b = __ldcg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(yv) + off));
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&b.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&b.y);
        v[s][q][0] = __bfloat162float(b0.x);
        v[s][q][1] = __bfloat162float(b0.y);
        v[s][q][2] = __bfloat162float(b1.x);
        v[s][q][3] = __bfloat162float(b1.y);
      }
    }
  // rows of non-local slots hold whatever the buffer had: select them away (a multiply would keep NaNs)
  float ss[K];
#pragma unroll
  for (int s = 0; s < K; ++s) {
    const bool loc = (lmask >> s) & 1u;
    ss[s] = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = loc ? v[s][q][i] * w[q][i] : 0.f;
        v[s][q][i] = x;
        ss[s] += x * x;
      }
  }
#pragma unroll
  for (int s = 0; s < K; ++s) {
    float r = ss[s];
    r += __shfl_xor_sync(0xffffffffu, r, 16);
    r += __shfl_xor_sync(0xffffffffu, r, 8);
    r += __shfl_xor_sync(0xffffffffu, r, 4);
    r += __shfl_xor_sync(0xffffffffu, r, 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    if (lane == 0) red[warp][s] = r;
  }
  __syncthreads();
  if (tid < K) {
    float tot = 0.f;
#pragma unroll
    for (int w2 = 0; w2 < 32; ++w2)
      tot += red[w2][tid];
    coef[tid] = ((lmask >> tid) & 1u) ? tws * rsqrtf(tot / static_cast<float>(H) + eps) : 0.f;
  }
  __syncthreads();
  float acc[NQ][4];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    acc[q][0] = 0.f;
    acc[q][1] = 0.f;
    acc[q][2] = 0.f;
    acc[q][3] = 0.f;
  }
#pragma unroll
  for (int s = 0; s < K; ++s) {
    const float c = coef[s];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[q][i] += v[s][q][i] * c;
  }
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[q][0], acc[q][1]);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[q][2], acc[q][3]);
    uint2 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&o0);
    pk.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(t) * H + 4 * tid + 4096 * q) = pk;
  }
}

// x rows -> sorted-pair order (one CTA per sorted row)
__global__ void __launch_bounds__(128) gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ xg,
    const int32_t* __restrict__ srow_tok,
    const int32_t* __restrict__ nact,
    int K) {
  grid_dep_wait();
  grid_dep_launch();
  const int r = blockIdx.x;
  if (r >= nact[1]) return;
  const int tok = srow_tok[r];
  const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * K);
  uint4* dst = reinterpret_cast<uint4*>(xg + static_cast<int64_t>(r) * K);
  for (int i = threadIdx.x; i < K / 8; i += 128)
    dst[i] = src[i];
}

// ---------------------------------------------------------------- host side
inline int64_t numel(const TensorView& t) {
  int64_t n = 1;
  for (const auto& s : t.shape())
    n *= s;
  return n;
}
template <typename T>
inline T* ptr(const TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}
template <typename T>
inline T* ptr_or_null(const TensorView& t) {
  return numel(t) > 0 ? static_cast<T*>(t.data_ptr()) : nullptr;
}

// tensor map for a row-major bf16 [rows, cols] matrix: box = 64 cols x box_rows rows, 128B swizzle
typedef CUresult (*EncodeTiledFn)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);
inline CUtensorMap make_tmap_rows(const void* base, int64_t rows, int64_t cols, uint32_t box_rows) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    host::RuntimeDeviceCheck(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
    host::RuntimeCheck(p != nullptr, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  CUtensorMap tm;
  cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t gstride[1] = {static_cast<cuuint64_t>(cols * 2)};
  cuuint32_t box[2] = {64u, box_rows};
  cuuint32_t estr[2] = {1u, 1u};
  const CUresult r =
      fn(&tm,
         CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
         2,
         const_cast<void*>(base),
         gdim,
         gstride,
         box,
         estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE,
         CU_TENSOR_MAP_SWIZZLE_128B,
         CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  return tm;
}

template <typename Kernel>
inline void set_dynamic_smem(Kernel kernel, int bytes) {
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

/// \brief Routing: pair lists, active experts and GEMM descriptors for chunks of `maxp` pairs.
struct MoeRoute {
  static void
  run(const TensorView ids,
      const TensorView counts,
      const TensorView sorted,
      const TensorView active,
      const TensorView nact,
      const TensorView desc,
      const TensorView zero,
      const TensorView srow,
      const TensorView ready,
      int64_t lo,
      int64_t count,
      int64_t m,
      int64_t topk,
      int64_t maxp,
      int64_t chunks,
      int64_t zmax,
      bool pdl) {
    using namespace host;
    RuntimeCheck(count >= 1 && count <= 256, "local experts must be in [1, 256]");
    RuntimeCheck(maxp % 32 == 0 || maxp == 8 || maxp == 16, "chunk width must be 8, 16 or a multiple of 32");
    RuntimeCheck(numel(desc) >= zmax * chunks * desc_stride(static_cast<int>(maxp)), "descriptor buffer too small");
    const int64_t zcount = numel(zero);
    const int64_t nz = zcount ? std::min<int64_t>(132, (zcount / 4 + 1023) / 1024) : 1;
    LaunchKernel(dim3(static_cast<unsigned>(std::max<int64_t>(nz, 1))), dim3(ROUTE_THREADS), ids.device())
        .enable_pdl(pdl)(
            route_kernel,
            ptr<const int32_t>(ids),
            static_cast<int>(m * topk),
            static_cast<int>(lo),
            static_cast<int>(count),
            static_cast<int>(m),
            static_cast<int>(topk),
            ptr<int32_t>(counts),
            ptr<int32_t>(sorted),
            ptr<int32_t>(active),
            ptr<int32_t>(nact),
            ptr<int32_t>(desc),
            static_cast<int>(maxp),
            static_cast<int>(chunks),
            static_cast<int>(zmax),
            ptr_or_null<float>(zero),
            zcount,
            ptr<int32_t>(srow),
            ptr<int32_t>(ready));
  }
};

/// \brief One GEMM on the warp-specialized kernel; `b` holds bf16 activation rows (fp32 gate|up sums with SB).
template <bool GEMM1, int NT, int TP, int STG, int CPS, bool SB, bool OUTF32, int MINB, int DEPMODE>
struct MoeWs {
  static void
  run(const TensorView wi,
      const TensorView gs,
      const TensorView b,
      const TensorView desc,
      const TensorView out,
      const TensorView partial,
      const TensorView ctr,
      const TensorView zbuf,
      const TensorView zero,
      const TensorView ready,
      int64_t lo,
      int64_t maxc,
      int64_t K,
      int64_t N,
      int64_t topk,
      int64_t pair_chunks,
      int64_t zdim,
      int64_t ksplit,
      int64_t need,
      bool pdl) {
    using namespace host;
    constexpr int SMEM = ws_smem_bytes(NT, TP, STG, CPS);
    const int tiles = static_cast<int>(GEMM1 ? N / 16 : N / 32);
    RuntimeCheck(tiles % (NCW * TP) == 0, "tile pairs must divide by the CTA's tile pairs");
    RuntimeCheck(K % (KCH * CPS * ksplit) == 0, "K must be a multiple of the split stage size");
    RuntimeCheck(!OUTF32 || numel(zbuf) > 0, "fp32 accumulation needs zbuf");
    RuntimeCheck(ksplit == 1 || OUTF32 || numel(partial) > 0, "split-K needs the partial buffer");
    auto kernel = moe_ws_kernel<GEMM1, NT, TP, STG, CPS, SB, OUTF32, MINB, DEPMODE>;
    // The attribute is per kernel instantiation: every instantiation of run() keeps its own flag
    // (a flag keyed on the kernel's pointer type would be shared by all of them).
    static bool configured = false;
    if (!configured) {
      set_dynamic_smem(kernel, SMEM);
      configured = true;
    }
    const dim3 grid(
        static_cast<unsigned>(tiles / (NCW * TP)),
        static_cast<unsigned>(pair_chunks),
        static_cast<unsigned>(zdim * ksplit));
    LaunchKernel(grid, dim3(32 * (NCW + 1)), wi.device(), SMEM)
        .enable_pdl(pdl)(
            kernel,
            ptr<const uint8_t>(wi),
            ptr<const float>(gs),
            ptr<const __nv_bfloat16>(b),
            ptr<const int32_t>(desc),
            ptr_or_null<__nv_bfloat16>(out),
            ptr_or_null<float>(partial),
            ptr<int32_t>(ctr),
            ptr_or_null<float>(zbuf),
            ptr_or_null<float>(zero),
            numel(zero),
            static_cast<int>(lo),
            static_cast<int>(K),
            static_cast<int>(N),
            static_cast<int>(ksplit),
            static_cast<int>(maxc * topk),
            ptr<int32_t>(ready),
            static_cast<int>(need));
  }
};

/// \brief One GEMM on the wgmma kernel; `b` is a row-major bf16 [rows, K] matrix in sorted-pair order.
template <bool GEMM1, int STG, int TP, int CPS, int MINB, int NMAX>
struct MoeWg {
  static void
  run(const TensorView wi,
      const TensorView gs,
      const TensorView b,
      const TensorView desc,
      const TensorView out,
      int64_t lo,
      int64_t maxc,
      int64_t K,
      int64_t N,
      int64_t topk,
      int64_t pair_chunks,
      int64_t zdim,
      bool pdl) {
    using namespace host;
    constexpr int SMEM = wg_smem_bytes(STG, TP, CPS, NMAX);
    RuntimeCheck(b.shape().size() == 2 && b.shape()[1] == K, "activation matrix must be [rows, K]");
    const int tiles = static_cast<int>(GEMM1 ? N / 16 : N / 32);
    RuntimeCheck(tiles % (4 * TP) == 0, "tile pairs must divide by 4 * tp");
    RuntimeCheck(K % (KCH * CPS) == 0, "K must be a multiple of the stage size");
    const int64_t rows = b.shape()[0];
    const CUtensorMap tm16 = make_tmap_rows(b.data_ptr(), rows, K, 16);
    const CUtensorMap tm32 = make_tmap_rows(b.data_ptr(), rows, K, 32);
    const CUtensorMap tm64 = make_tmap_rows(b.data_ptr(), rows, K, 64);
    const CUtensorMap tm128 = make_tmap_rows(b.data_ptr(), rows, K, 128);
    auto kernel = moe_wg_kernel<GEMM1, STG, TP, CPS, MINB, NMAX>;
    static bool configured = false;
    if (!configured) {
      set_dynamic_smem(kernel, SMEM);
      configured = true;
    }
    const dim3 grid(
        static_cast<unsigned>(tiles / (4 * TP)), static_cast<unsigned>(pair_chunks), static_cast<unsigned>(zdim));
    LaunchKernel(grid, dim3(160), wi.device(), SMEM)
        .enable_pdl(pdl)(
            kernel,
            ptr<const uint8_t>(wi),
            ptr<const float>(gs),
            tm16,
            tm32,
            tm64,
            tm128,
            ptr<const int32_t>(desc),
            ptr<__nv_bfloat16>(out),
            static_cast<int>(lo),
            static_cast<int>(K),
            static_cast<int>(N),
            static_cast<int>(maxc * topk));
  }
};

/// \brief silu(gate) * up: fp32 [pairs, 2I] -> bf16 [pairs, I].
struct MoeSilu {
  static void run(const TensorView z, const TensorView inter, bool pdl) {
    using namespace host;
    const int pairs = static_cast<int>(inter.shape()[0]), I = static_cast<int>(inter.shape()[1]);
    RuntimeCheck(I % 1024 == 0, "I must be a multiple of 1024");
    LaunchKernel(dim3(static_cast<unsigned>(pairs), static_cast<unsigned>(I / 1024)), dim3(256), z.device())
        .enable_pdl(pdl)(silu_kernel, ptr<const float>(z), ptr<__nv_bfloat16>(inter), I);
  }
};

/// \brief Weighted post-expert-norm combine of the per-pair outputs (fp32 or bf16 [pairs, H]).
template <bool YF32, int NQ>
struct MoeCombine {
  static void
  run(const TensorView y,
      const TensorView ids,
      const TensorView tw,
      const TensorView nw,
      const TensorView out,
      int64_t lo,
      int64_t count,
      double eps,
      bool pdl) {
    using namespace host;
    const int m = static_cast<int>(out.shape()[0]), H = static_cast<int>(out.shape()[1]);
    RuntimeCheck(ids.shape()[1] == 8 && H == 4096 * NQ, "top_k must be 8 and H = 4096 * NQ");
    LaunchKernel(dim3(static_cast<unsigned>(m)), dim3(1024), y.device())
        .enable_pdl(pdl)(
            combine_kernel<YF32, NQ>,
            static_cast<const void*>(y.data_ptr()),
            ptr<const int32_t>(ids),
            ptr<const float>(tw),
            ptr<const __nv_bfloat16>(nw),
            ptr<__nv_bfloat16>(out),
            static_cast<int>(lo),
            static_cast<int>(count),
            static_cast<float>(eps),
            H);
  }
};

/// \brief Copy activation rows into sorted-pair order for the wgmma kernel.
struct MoeGather {
  static void run(const TensorView x, const TensorView xg, const TensorView srow, const TensorView nact, bool pdl) {
    const int rows = static_cast<int>(xg.shape()[0]), K = static_cast<int>(xg.shape()[1]);
    host::LaunchKernel(dim3(static_cast<unsigned>(rows)), dim3(128), x.device())
        .enable_pdl(pdl)(
            gather_kernel,
            ptr<const __nv_bfloat16>(x),
            ptr<__nv_bfloat16>(xg),
            ptr<const int32_t>(srow),
            ptr<const int32_t>(nact),
            K);
  }
};

}  // namespace muse_nvfp4_moe
}  // namespace sglang
