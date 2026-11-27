/**
 * \brief Muse Spark's routed experts at 8 to 32 tokens on stock's Marlin NVFP4 bank, read in place: one persistent launch writes
 * _marlin_expert_outputs' contract, one BF16 row per local route (token x top_k + slot) unscaled by the top-k weight, and the
 * local ids (-1 for another GPU's or a dropped slot).
 *
 * Stock's dtypes and rounding points: BF16 operands, FP32 accumulation, BF16 roundings where Marlin and silu_and_mul round
 * (on Marlin's subnormal grid too, bfr_stock), the activation built as silu_and_mul is. Two things differ: the FP32 summation
 * order, and where Marlin's FP32 partial sums fall under 2^-126 they sit on FP32's 2^-149 grid; these keep 24 bits. The chain:
 *   g1: s = sum over K in FP32; t = bf16(s); g = bf16(t x scale2)      (Marlin's epilogue, marlin_moe/marlin_template.h, write())
 *   act: inter = bf16(silu(g) x u) with silu_and_mul's apply_activation_f32 (elementwise/activation.cuh), built with its flags
 *        (get_activation_cuda_cflags: --use_fast_math), as the bank's scale_silu kernel is; the sums and the scale products use
 *        explicit round-to-nearest PTX, so the fast-math flags change only the activation, as they do in stock
 *   g2: y = bf16(bf16(s) x scale2)
 * The decode is the bank expansion's (marlin_bank_dequant.cuh): Marlin's bit placement, one HMUL2 by the scale code's multiplier,
 * kZeroFix taking a zero scale to 0 as Marlin does. Scale codes 1..127 (subnormal e4m3 scales after stock's x 2^7 repack) are
 * refused at load by the Python side (prepare_layer), since Marlin rounds those products to zero and this decode would not.
 * The sums are Marlin's times 2^112, apart from that subnormal grid, and the epilogue multiplies by scale2 x 2^-112 (exact
 * powers of two).
 *
 * Layout: a CTA per SM. Jobs of up to 8 routes of one local expert (heaviest first). w13 tiles (a 64-column gate block and its up
 * block over 8 K eighths) and w2 tiles (a 64-row block over 4 K quarters) are dealt round-robin, every job's w13 tiles first.
 * Warp 8 streams each unit (36,864 B: 2D tensor copies of the bank) and the job's token rows of the unit's K slice (bulk copies)
 * into a 3-slot ring; warps 0-7 decode and multiply (mma.sync m16n8k16, B by ldmatrix), each over its K slice, carrying FP32
 * accumulators across a tile's units; warp 9 sums the 8 partials of a tile in warp order and runs the epilogue. A w2 unit's copy
 * waits for its job's w13 tiles (a per-job done count). The last CTA out resets the counts.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../elementwise/activation.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>

#if SGL_CUDA_ARCH != 900
#error "muse_decode_experts: tensor copies, mbarriers and tuning are Hopper's"
#endif

namespace sglang {

namespace muse_decode_experts {

constexpr int kTopK = 8, kLocal = 32, kMaxJobs = 64, kMaxTokens = 32, kMaxRoutes = kTopK * kMaxTokens;
constexpr int kK = 4096, kUnit = 64 * 576, kCodes = 64 * 512, kSlots = 3, kCW = 8, kThreads = (kCW + 2) * 32;
constexpr int kTilesPerJob = 64;               // w13 tiles of a job; the done count's target
constexpr int kXRow = 2064, kXSlot = 8 * kXRow;  // a token row of a unit's K slice, padded so ldmatrix's rows meet no bank twice
constexpr uint32_t kMultBias = 0x70007000u, kSign = 0x80008000u, kMag = 0x01C001C0u, kCodeMask = 0x0FF00FF0u;
constexpr uint32_t kZeroFix = 0xF000F000u;  // bf16x2 (-2^97, -2^97): code 0's multiplier 2^97 becomes 0, every real one is kept
constexpr long long kWatch = 1LL << 36;          // about 35 s of spinning traps instead of hanging

struct Plan {
  int jexp[kMaxJobs], jn[kMaxJobs];
  int jrow[kMaxJobs][kTopK];    // token of (job, k); 0 past jn
  int jroute[kMaxJobs][kTopK];  // route of (job, k); -1 past jn
  int8_t lid[kMaxRoutes];       // local id of each route, -1 if not this GPU's
  int njobs;
};
constexpr int kPartBytes = 2 * kCW * 32 * 8 * 16;
constexpr int kMbarOff = kSlots * kUnit + kPartBytes + kSlots * kXSlot;
constexpr int kSmem = kMbarOff + 128 + (int)sizeof(Plan);
static_assert(kSmem <= 232448, "shared memory");

struct Params {
  CUtensorMap tm[4];  // w13 {128 int32, 32 rows}, w13 scale codes {64 B, 32}, w2 {128, 64}, w2 scale codes {64, 64}
  const uint16_t* x;  // [M, 4096] bf16
  const void* ids;    // [M, 8] int32 or int64, global ids, -1 dropped
  const int* emap;    // [256] global -> local, -1 another GPU; null: ids are local
  const uint16_t* gs13;  // [32] bf16: stock's w13_weight_scale_2
  const uint16_t* gs2;   // [32] bf16
  uint16_t* inter;    // [64 x 8, 4096] bf16 scratch
  int* done1;         // [64] zero between calls
  unsigned* fin;      // [1] zero between calls
  uint16_t* out;      // [M x 8, 4096] bf16
  int* lid_out;       // [M x 8] int32
  int M, ids64, nexp;
};

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t done;
  const long long t0 = clock64();
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"((uint32_t)__cvta_generic_to_shared(b)), "r"(parity) : "memory");
    if (done) return;
    if (clock64() - t0 >= kWatch) __trap();
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(map), "r"(c0), "r"(c1),
               "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "r"(bytes),
               "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float bfr(float v) { return bf2f(f2bf(v)); }
// Round-to-nearest with denormals kept: the module builds with --use_fast_math for the activation only.
__device__ __forceinline__ float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
// Stock rounds Marlin's sum, which is this sum times 2^-112, to BF16. Under 2^-126 there it is a subnormal on a 2^-133 grid,
// so under 2^-14 here the sum rounds (to nearest even) on a 2^-21 grid; both scalings are exact.
__device__ __forceinline__ float bfr_stock(float v) {
  return fabsf(v) < 0x1p-14f ? mul_rn(rintf(mul_rn(v, 0x1p21f)), 0x1p-21f) : bfr(v);
}
// silu_and_mul's arithmetic on a BF16 gate and up (activation.cuh's non-rounding form); one definition for the epilogue and
// for silu_mul_kernel, which the GPU test compares bit for bit with silu_and_mul.
__device__ __forceinline__ float act_mul(float gate, float up) { return apply_activation_f32<ActivationKind::kSiLU>(gate) * up; }

// The decode (Marlin's bit placement, as the bank's expansion in marlin_bank_dequant.cuh): the lane's 16 B of a unit chunk and the
// 8 scale-code bytes of its row group -> a[word][register], each word rows (r, r + 8) at k (2t, 2t + 1) and (2t + 8, 2t + 9).
__device__ __forceinline__ uint32_t hmul2_half(uint32_t a, uint32_t m, int h) {
  __nv_bfloat162 x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &m, 4);
  const __nv_bfloat162 r = __hmul2(x, h == 0 ? __low2bfloat162(y) : __high2bfloat162(y));
  uint32_t u;
  std::memcpy(&u, &r, 4);
  return u;
}
__device__ __forceinline__ uint32_t mult(uint32_t x) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(x), "n"(kCodeMask), "r"(kMultBias));
  __nv_bfloat162 m, z;
  const uint32_t zf = kZeroFix;
  std::memcpy(&m, &d, 4);
  std::memcpy(&z, &zf, 4);
  m = __hadd2(m, z);
  std::memcpy(&d, &m, 4);
  return d;
}
__device__ __forceinline__ void decode_block(const uint32_t (&q)[4], uint32_t s0, uint32_t s1, uint32_t (&a)[4][4]) {
  const uint32_t m[4] = {mult(s0 << 4), mult(s0 >> 4), mult(s1 << 4), mult(s1 >> 4)};
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint32_t v = q[w];
    a[w][0] = hmul2_half(((v << 12) & kSign) | ((v << 6) & kMag), m[w], 0);
    a[w][1] = hmul2_half(((v << 4) & kSign) | ((v >> 2) & kMag), m[w], 1);
    a[w][2] = hmul2_half(((v << 8) & kSign) | ((v << 2) & kMag), m[w], 0);
    a[w][3] = hmul2_half((v & kSign) | ((v >> 6) & kMag), m[w], 1);
  }
}

__global__ void __launch_bounds__(kThreads, 1) decode_experts_kernel(const __grid_constant__ Params A) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem;
  float4* part = reinterpret_cast<float4*>(smem + kSlots * kUnit);
  unsigned char* xsm = smem + kSlots * kUnit + kPartBytes;
  uint64_t* mb = reinterpret_cast<uint64_t*>(smem + kMbarOff);
  uint64_t* FULLB = mb;               // [3] the producer's arrival + the copies' bytes
  uint64_t* EMPTYB = mb + kSlots;     // [3] the 8 compute warps
  uint64_t* PFULL = mb + 2 * kSlots;  // [2] a partial buffer full (8 compute warps)
  uint64_t* PFREE = mb + 2 * kSlots + 2;  // [2] free again (the tile-end warp)
  Plan& P = *reinterpret_cast<Plan*>(smem + kMbarOff + 128);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, cta = blockIdx.x;
  const int M = A.M, R = kTopK * M;

  // ---- the plan: warp 0; local ids, then lane = local expert; heaviest first; jobs of up to 8 routes ----
  if (warp == 0) {
    for (int r = lane; r < R; r += 32) {
      const long long gid = A.ids64 ? static_cast<const long long*>(A.ids)[r] : static_cast<const int*>(A.ids)[r];
      int l = -1;
      if (gid >= 0 && gid < A.nexp) l = A.emap != nullptr ? A.emap[gid] : (int)gid;
      P.lid[r] = (int8_t)(l >= 0 && l < kLocal ? l : -1);
    }
    for (int j = lane; j < kMaxJobs; j += 32) {
      P.jexp[j] = 0, P.jn[j] = 0;
#pragma unroll
      for (int k = 0; k < kTopK; k++) P.jrow[j][k] = 0, P.jroute[j][k] = -1;
    }
    __syncwarp();
    int cnt = 0;
    for (int r = 0; r < R; r++) cnt += (P.lid[r] == lane);
    int rank = 0;
    for (int k = 0; k < kLocal; k++) {
      const int ck = __shfl_sync(0xffffffffu, cnt, k);
      rank += ck > cnt || (ck == cnt && k < lane);
    }
    const int nj = (cnt + kTopK - 1) / kTopK;
    int jfirst = 0;
    for (int k = 0; k < kLocal; k++) {
      const int rk = __shfl_sync(0xffffffffu, rank, k), nk = __shfl_sync(0xffffffffu, nj, k);
      jfirst += nk * (rk < rank);
    }
    int q = 0;
    for (int r = 0; r < R; r++) {
      if (P.lid[r] == lane) {
        const int j = jfirst + q / kTopK, k = q % kTopK;
        P.jrow[j][k] = r / kTopK;
        P.jroute[j][k] = r;
        q++;
      }
    }
    for (int i = 0; i < nj; i++) {
      P.jexp[jfirst + i] = lane;
      P.jn[jfirst + i] = min(kTopK, cnt - kTopK * i);
    }
    int total = nj;
    for (int o = 16; o; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
    if (lane == 0) P.njobs = total;
    if (lane < kSlots) mbar_init(FULLB + lane, 1), mbar_init(EMPTYB + lane, kCW);
    if (lane < 2) mbar_init(PFULL + lane, kCW), mbar_init(PFREE + lane, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (cta == 0)
    for (int r = tid; r < R; r += kThreads) A.lid_out[r] = P.lid[r];
  const int njobs = P.njobs;
  const int N1 = njobs * 64, N2 = njobs * 64;
  const int n1 = cta < N1 ? (N1 - 1 - cta) / G + 1 : 0, f2 = ((cta - N1) % G + G) % G, n2 = f2 < N2 ? (N2 - 1 - f2) / G + 1 : 0;
  const int myunits = 8 * n1 + 4 * n2;
  auto desc_t = [&](int u, int& ph, int& jb, int& nb, int& kp) {
    if (u < 8 * n1) {
      const int ti = cta + G * (u >> 3);
      ph = 1, jb = ti / 64, nb = ti % 64, kp = u & 7;
    } else {
      const int v = u - 8 * n1, ti = f2 + G * (v >> 2);
      ph = 2, jb = ti / 64, nb = ti % 64, kp = v & 3;
    }
  };
  // a tile's (row group j < 4, lane l) pair: the 8 partials summed in warp order from 0.0f, then stock's chain
  auto tile_pair = [&](int j, int l, int ph, int jb, int nb, const float4* pbuf) {
    const int gg = l >> 2, k0 = 2 * (l & 3), k1 = k0 + 1;
    const int e = P.jexp[jb], nt = P.jn[jb];
    float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kCW; w++) {
      const float4 a = pbuf[w * 256 + 32 * j + l];
      sa[0] = add_rn(sa[0], a.x), sa[1] = add_rn(sa[1], a.y), sa[2] = add_rn(sa[2], a.z), sa[3] = add_rn(sa[3], a.w);
      if (ph == 1) {
        const float4 b = pbuf[w * 256 + 32 * (4 + j) + l];
        sb[0] = add_rn(sb[0], b.x), sb[1] = add_rn(sb[1], b.y), sb[2] = add_rn(sb[2], b.z), sb[3] = add_rn(sb[3], b.w);
      }
    }
    const int col0 = 64 * nb + 16 * j + gg, col1 = col0 + 8;  // c: 0 (row gg, token k0), 1 (gg, k1), 2 (gg + 8, k0), 3
    if (ph == 1) {
      const float gse = mul_rn(bf2f(A.gs13[e]), 0x1p-112f);
      float r[4];
#pragma unroll
      for (int c = 0; c < 4; c++) {  // silu_and_mul's arithmetic on the BF16 gate and up: activation, then times up, then bf16
        const float gv = bfr(mul_rn(bfr_stock(sa[c]), gse)), uv = bfr(mul_rn(bfr_stock(sb[c]), gse));
        r[c] = act_mul(gv, uv);
      }
      uint16_t* o = A.inter + (size_t)(kTopK * jb) * kK;
      if (k0 < nt) o[(size_t)k0 * kK + col0] = f2bf(r[0]), o[(size_t)k0 * kK + col1] = f2bf(r[2]);
      if (k1 < nt) o[(size_t)k1 * kK + col0] = f2bf(r[1]), o[(size_t)k1 * kK + col1] = f2bf(r[3]);
      __threadfence();
    } else {
      const float gse = mul_rn(bf2f(A.gs2[e]), 0x1p-112f);
      if (k0 < nt) {
        uint16_t* o = A.out + (size_t)P.jroute[jb][k0] * kK;
        o[col0] = f2bf(mul_rn(bfr_stock(sa[0]), gse)), o[col1] = f2bf(mul_rn(bfr_stock(sa[2]), gse));
      }
      if (k1 < nt) {
        uint16_t* o = A.out + (size_t)P.jroute[jb][k1] * kK;
        o[col0] = f2bf(mul_rn(bfr_stock(sa[1]), gse)), o[col1] = f2bf(mul_rn(bfr_stock(sa[3]), gse));
      }
    }
  };

  if (warp < kCW) {
    // ================= compute warps: decode, multiply, a tile's partial to its buffer =================
    float acc[8][4];
    const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(ring) + lane * 16;
    const uint32_t cbase = (uint32_t)__cvta_generic_to_shared(ring) + kCodes + (lane >> 2) * 8;
    auto chunk4 = [&](uint32_t wb, uint32_t cb, int c, int base, uint32_t b0, uint32_t b1) {
      uint32_t q[4], s0, s1, a[4][4];
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(wb + c * 512) : "memory");
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(cb + c * 64) : "memory");
      decode_block(q, s0, s1, a);
#pragma unroll
      for (int j = 0; j < 4; j++) mma_16816(acc[base + j], a[j], b0, b1);
    };
    auto xfrag4 = [&](const unsigned char* xs, int c0, uint32_t (&d)[4]) {
      const uint32_t ad = (uint32_t)__cvta_generic_to_shared(xs + (lane & 7) * kXRow + (c0 + 8 * (lane >> 3)) * 2);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(ad));
    };
    int ptiles = 0;
#pragma unroll 1
    for (int u = 0; u < myunits; u++) {
      int ph, jb, nb, kp;
      desc_t(u, ph, jb, nb, kp);
      const int slot = u % kSlots;
      mbar_wait(FULLB + slot, (uint32_t)((u / kSlots) & 1));
      if (kp == 0) {
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
      }
      const uint32_t wb = wbase + slot * kUnit, cb = cbase + slot * kUnit;
      const unsigned char* xr = xsm + slot * kXSlot;
      if (ph == 1) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          uint32_t d[4];
          xfrag4(xr, 16 * (4 * warp + i), d);
          chunk4(wb, cb, 4 * warp + i, 0, d[0], d[1]);
          chunk4(wb, cb, 32 + 4 * warp + i, 4, d[0], d[1]);
          chunk4(wb, cb, 4 * warp + i + 1, 0, d[2], d[3]);
          chunk4(wb, cb, 32 + 4 * warp + i + 1, 4, d[2], d[3]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          uint32_t d[4];
          xfrag4(xr, 16 * (8 * warp + i), d);
          chunk4(wb, cb, 8 * warp + i, 0, d[0], d[1]);
          chunk4(wb, cb, 8 * warp + i + 1, 0, d[2], d[3]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(EMPTYB + slot);
      if (kp == (ph == 1 ? 7 : 3)) {
        const int pb = ptiles & 1;
        mbar_wait(PFREE + pb, (uint32_t)(((ptiles >> 1) & 1) ^ 1));
        float4* mine = part + pb * (kCW * 256) + warp * 256 + lane;
        if (ph == 1) {
#pragma unroll
          for (int j = 0; j < 8; j++) mine[32 * j] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        } else {
#pragma unroll
          for (int j = 0; j < 4; j++) mine[32 * j] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(PFULL + pb);
        ptiles++;
      }
    }
  } else if (warp == kCW) {
    // ================= the producer: weights by tensor copies, the job's token rows by bulk copies =================
    auto copy = [&](int u, int slot) {
      int ph, jb, nb, kp;
      desc_t(u, ph, jb, nb, kp);
      const int e = P.jexp[jb], nt = P.jn[jb];
      unsigned char* dst = ring + slot * kUnit;
      if (ph == 2) {  // the job's inter is complete (lane 0's acquire), then each lane's generic-to-async proxy fence before its copy
        if (lane == 0) {
          const long long t0 = clock64();
          while (ld_acquire(A.done1 + jb) < kTilesPerJob)
            if (clock64() - t0 >= kWatch) __trap();
        }
        __syncwarp();
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const int rowb = ph == 1 ? 1024 : 2048;
      if (lane == 0) mbar_expect_tx(FULLB + slot, (uint32_t)(kUnit + nt * rowb));
      __syncwarp();
      if (lane == 0) {
        if (ph == 2) {
          const int row = e * 256 + kp * 64;
          tma_load_2d(dst, &A.tm[2], nb * 128, row, FULLB + slot);
          tma_load_2d(dst + 32768, &A.tm[3], nb * 64, row, FULLB + slot);
        } else {
          const int row = e * 256 + kp * 32;
          tma_load_2d(dst, &A.tm[0], nb * 128, row, FULLB + slot);
          tma_load_2d(dst + 16384, &A.tm[0], (nb + 64) * 128, row, FULLB + slot);
          tma_load_2d(dst + 32768, &A.tm[1], nb * 64, row, FULLB + slot);
          tma_load_2d(dst + 34816, &A.tm[1], (nb + 64) * 64, row, FULLB + slot);
        }
      }
      if (lane < nt) {
        const uint16_t* src = ph == 1 ? A.x + (size_t)P.jrow[jb][lane] * kK + kp * 512
                                      : A.inter + (size_t)(kTopK * jb + lane) * kK + kp * 1024;
        bulk_copy(xsm + slot * kXSlot + lane * kXRow, src, (uint32_t)rowb, FULLB + slot);
      }
    };
    for (int u = 0; u < kSlots && u < myunits; u++) copy(u, u);
#pragma unroll 1
    for (int u = 0; u + kSlots < myunits; u++) {
      const int slot = u % kSlots;
      if (lane == 0) mbar_wait(EMPTYB + slot, (uint32_t)((u / kSlots) & 1));
      __syncwarp();
      copy(u + kSlots, slot);
    }
  } else {
    // ================= the tile-end warp: per tile, the reduce, the epilogue, the done release =================
    int ptiles = 0;
#pragma unroll 1
    for (int u = 0; u < myunits; u++) {
      int ph, jb, nb, kp;
      desc_t(u, ph, jb, nb, kp);
      if (kp != (ph == 1 ? 7 : 3)) continue;
      const int pb = ptiles & 1;
      mbar_wait(PFULL + pb, (uint32_t)((ptiles >> 1) & 1));
#pragma unroll 1
      for (int j = 0; j < 4; j++) tile_pair(j, lane, ph, jb, nb, part + pb * (kCW * 256));
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(PFREE + pb);
        if (ph == 1) red_release_add(A.done1 + jb, 1);  // the tile's inter rows, fenced by every lane in tile_pair
      }
      ptiles++;
    }
  }
  // ================= the last CTA out resets the job counts for the next call =================
  __syncthreads();
  if (tid == 0) {
    const unsigned old = atom_add_acq_rel(A.fin, 1u);
    if (old == (unsigned)(G - 1)) {
      for (int j = 0; j < kMaxJobs; j++) A.done1[j] = 0;
      __threadfence();
      *A.fin = 0u;
    }
  }
}

// out [N, I] = bf16(act_mul(gate, up)) for gate_up [N, 2 I]: the epilogue's activation alone, for the bitwise test.
__global__ void silu_mul_kernel(const uint16_t* gu, uint16_t* out, int64_t n, int64_t inter) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n * inter; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t r = i / inter, c = i % inter;
    out[i] = f2bf(act_mul(bf2f(gu[r * 2 * inter + c]), bf2f(gu[r * 2 * inter + inter + c])));
  }
}

}  // namespace muse_decode_experts

struct MuseDecodeExpertsSiluMul {
  static void run(tvm::ffi::TensorView gate_up, tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto I = SymbolicSize{"inter"};
    auto I2 = SymbolicSize{"gate_up"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, I2}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(gate_up);
    TensorMatcher({N, I}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    RuntimeCheck(I2.unwrap() == 2 * I.unwrap(), "gate_up must be [N, 2 I]");
    LaunchKernel(dim3(1024), dim3(256), device.unwrap())(muse_decode_experts::silu_mul_kernel,
        static_cast<const uint16_t*>(gate_up.data_ptr()), static_cast<uint16_t*>(out.data_ptr()), N.unwrap(), I.unwrap());
  }
};

struct MuseDecodeExperts {
  // out [M x 8, 4096] bf16 and lid_out [M x 8] int32, from x [M, 4096] bf16, ids [M, 8] int32 / int64, emap [256] int32 (or empty),
  // the bank w13 [32, 256, 16384] int32, w13 codes [32, 256, 8192] uint8, w13 scale_2 [32] bf16, w2 [32, 256, 8192] int32,
  // w2 codes [32, 256, 4096] uint8, w2 scale_2 [32] bf16; scratch inter [512, 4096] bf16, done1 [64] int32, fin [1] int32 (both
  // zero, kept zero by the kernel); sms CTAs.
  static void
  run(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView emap, tvm::ffi::TensorView w13, tvm::ffi::TensorView w13s,
      tvm::ffi::TensorView w13g, tvm::ffi::TensorView w2, tvm::ffi::TensorView w2s, tvm::ffi::TensorView w2g,
      tvm::ffi::TensorView inter, tvm::ffi::TensorView done1, tvm::ffi::TensorView fin, tvm::ffi::TensorView out,
      tvm::ffi::TensorView lid_out, int64_t nexp, int64_t sms) {
    using namespace host;
    namespace D = muse_decode_experts;
    auto M = SymbolicSize{"tokens"};
    auto MR = SymbolicSize{"route_rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, D::kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
    TensorMatcher({MR, D::kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
    TensorMatcher({MR}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(lid_out);
    TensorMatcher({D::kLocal, 256, 16384}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(128).verify(w13);
    TensorMatcher({D::kLocal, 256, 8192}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(128).verify(w13s);
    TensorMatcher({D::kLocal, 256, 8192}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(128).verify(w2);
    TensorMatcher({D::kLocal, 256, 4096}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(128).verify(w2s);
    TensorMatcher({D::kLocal}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(w13g);
    TensorMatcher({D::kLocal}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(w2g);
    TensorMatcher({D::kMaxJobs * D::kTopK, D::kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(inter);
    TensorMatcher({D::kMaxJobs}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(done1);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(fin);
    const int64_t m = M.unwrap();
    RuntimeCheck(m >= 1 && m <= D::kMaxTokens, "muse_decode_experts: 1 to 32 tokens, got ", m);
    RuntimeCheck(MR.unwrap() == m * D::kTopK, "out and lid_out must have tokens x 8 rows");
    RuntimeCheck(ids.ndim() == 2 && ids.size(0) == m && ids.size(1) == D::kTopK && ids.is_contiguous(), "ids must be [M, 8] contiguous");
    const bool ids64 = ids.dtype().bits == 64;
    RuntimeCheck(ids.dtype().code == kDLInt && (ids64 || ids.dtype().bits == 32), "ids must be int32 or int64");
    const bool has_map = emap.numel() > 0;
    if (has_map) TensorMatcher({nexp}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(emap);
    RuntimeCheck(sms >= 1 && sms <= 1024, "sms ", sms);

    D::Params p;
    std::memset(&p, 0, sizeof(p));
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    RuntimeCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                     q == cudaDriverEntryPointSuccess && fn != nullptr,
                 "muse_decode_experts: no cuTensorMapEncodeTiled");
    auto enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    void* base[4] = {w13.data_ptr(), w13s.data_ptr(), w2.data_ptr(), w2s.data_ptr()};
    const CUtensorMapDataType ty[4] = {CU_TENSOR_MAP_DATA_TYPE_INT32, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_INT32,
                                       CU_TENSOR_MAP_DATA_TYPE_UINT8};
    const uint64_t cols[4] = {16384, 8192, 8192, 4096}, rowb[4] = {65536, 8192, 32768, 4096};
    const uint32_t bc[4] = {128, 64, 128, 64}, br[4] = {32, 32, 64, 64};
    for (int i = 0; i < 4; i++) {
      const uint64_t dims[2] = {cols[i], (uint64_t)D::kLocal * 256};
      const uint64_t strides[1] = {rowb[i]};
      const uint32_t box[2] = {bc[i], br[i]}, es[2] = {1, 1};
      const CUresult r = enc(&p.tm[i], ty[i], 2, base[i], dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      RuntimeCheck(r == CUDA_SUCCESS, "muse_decode_experts: tensor map ", i, " failed: ", (int)r);
    }
    p.x = static_cast<const uint16_t*>(x.data_ptr());
    p.ids = ids.data_ptr();
    p.emap = has_map ? static_cast<const int*>(emap.data_ptr()) : nullptr;
    p.gs13 = static_cast<const uint16_t*>(w13g.data_ptr());
    p.gs2 = static_cast<const uint16_t*>(w2g.data_ptr());
    p.inter = static_cast<uint16_t*>(inter.data_ptr());
    p.done1 = static_cast<int*>(done1.data_ptr());
    p.fin = static_cast<unsigned*>(fin.data_ptr());
    p.out = static_cast<uint16_t*>(out.data_ptr());
    p.lid_out = static_cast<int*>(lid_out.data_ptr());
    p.M = (int)m, p.ids64 = ids64 ? 1 : 0, p.nexp = (int)nexp;
    static const bool attr_ok = [] {
      return cudaFuncSetAttribute(D::decode_experts_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, D::kSmem) == cudaSuccess;
    }();
    RuntimeCheck(attr_ok, "muse_decode_experts: shared memory opt-in failed");
    // Cooperative: every CTA resident at once, so a w2 copy's wait on other CTAs' w13 tiles cannot depend on another stream's
    // kernel leaving an SM.
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((uint32_t)sms);
    cfg.blockDim = dim3(D::kThreads);
    cfg.dynamicSmemBytes = D::kSmem;
    cfg.stream = LaunchKernel::resolve_device(device.unwrap());
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    RuntimeCheck(cudaLaunchKernelEx(&cfg, D::decode_experts_kernel, p) == cudaSuccess, "muse_decode_experts: launch failed");
  }
};

}  // namespace sglang
