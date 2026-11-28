/// \file
/// Decode-size NVFP4-weight / BF16-activation MoE experts on SM90a as ONE persistent kernel:
/// routing sort, GEMM1 (gate/up + SwiGLU) and GEMM2 (down) of every local expert.
///
/// Every CTA redoes the routing sort in shared memory. One work queue holds the GEMM1 units of all
/// experts, then their GEMM2 units; a GEMM2 unit of expert g waits until all GEMM1 units of g have
/// published their SwiGLU rows. Activations are gathered by per-row TMA. Weight layout and
/// dequantization are those of nvfp4_w4a16_moe_sm90.cuh (swap-AB); each consumer warp issues its own
/// BF16 mma.sync m16n8k16.
///
/// Numerics are those of the grouped GEMM (FP32 accumulation and global scales, gate and up rounded
/// to BF16 before SwiGLU, one rounding per output). Each output element comes from one unit with a
/// fixed k order, so results do not depend on the dynamic schedule.
///
/// Scope: H = I = 4096, top_k = 8, at most 32 local experts, at most 256 tokens per call. Rows of
/// routes whose id is outside [0, num_experts) are left untouched.
#pragma once

#include "nvfp4_w4a16_moe_sm90.cuh"

namespace sglang {

namespace nvfp4_w4a16_moe_sm90::fused {

inline constexpr int kTopK = 8;
inline constexpr int kK = 4096;  // H = I = 4096: reduction size of both GEMMs
inline constexpr int kHidden = 4096;
inline constexpr int kInter = 4096;
inline constexpr int kMaxTokens = 256;
inline constexpr int kNumKBlocks = kK / kKPerBlock;
inline constexpr int kN1Blocks = 2 * kInter / kRowsPerBlock;  // GEMM1 weight-row blocks (gate/up)
inline constexpr int kN2Blocks = kHidden / kRowsPerBlock;     // GEMM2 weight-row blocks
inline constexpr int kMaxRoutes = kMaxTokens * kTopK;
// One decoded unit in flight per CTA: tickets are taken just in time, which shortens the tail.
inline constexpr int kQueueDepth = 1;

// Two consumer warpgroups (one 64-row half of a 128-row weight block each) + one producer
// warpgroup, one 64-k weight block per stage, two CTAs per SM.
inline constexpr int kCtasPerSm = 2;
inline constexpr int kConsumerWGs = 2;
inline constexpr int kConsumerWarps = kConsumerWGs * 4;
inline constexpr int kThreads = kConsumerWGs * 128 + 128;
inline constexpr int kWarps = kThreads / 32;
inline constexpr int kWStage = kBlockBytes;

/// Ring shape: activation rows per unit (largest MMA N) and stages. An expert with more routes than
/// one unit holds is split into chunks, and every chunk streams the expert's weights again.
template <int kRows, int kStg>
struct Cfg {
  static constexpr int kRowsMax = kRows;
  static constexpr int kStages = kStg;
  static constexpr int kXTile = kRowsMax * 128;  // activation bytes per stage
  static constexpr int kOffX = 0;
  static constexpr int kOffW = kStages * kXTile;
  static constexpr int kOffBar = kOffW + kStages * kWStage;
  static constexpr int kSmem = kOffBar + 2 * kStages * 8 + 2 * kQueueDepth * 8 + 1024;
  static_assert(kNumKBlocks % (2 * kStages) == 0, "static stage ring: a unit spans an even number of ring passes");
  static_assert(kRowsMax % 8 == 0 && kRowsMax <= 64, "one producer lane per activation row and 32-row half");
};
// Measured on H100, 8-256 tokens, uniform and Zipf-skewed routing: 8 stages beat 4 and 16 at every size.
using CfgDecode = Cfg<32, 8>;
// Above kNarrowMaxTokens hot experts exceed 32 rows and take up to 64 in two passes. Measured on
// H100 with Zipf-skewed routing; neither bound is tuned finely.
using CfgWide = Cfg<64, 8>;
inline constexpr int kNarrowMaxTokens = 96;
inline constexpr int kWideMinStreams = 16;
static_assert(kMaxRoutes <= 32768, "int16 route indices");

// Global workspace, zero between launches: the last CTA to finish resets it.
inline constexpr int kWsTicket = 0;
inline constexpr int kWsDone = 1;
inline constexpr int kWsG1Done = 2;  // [kMaxExperts] completed GEMM1 units per expert
inline constexpr int kWsInts = kWsG1Done + kMaxExperts;

SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
/// Bulk copy of one weight block with an L2 cache policy. Weights are loaded evict-first so the
/// weight stream does not push the activations and SwiGLU rows, which many units re-read, out of L2.
SGL_DEVICE void bulk_g2s_evict_first(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :
      : "r"(dst),
        "l"(src),
        "r"(bytes),
        "r"(bar),
        "l"(policy)
      : "memory");
}
SGL_DEVICE int ld_acquire(const int32_t* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

/// BF16 m16n8k16 MMA, FP32 accumulate in place. Volatile like the ldmatrix and barrier asm, so a
/// stage's ring slot is only released after the MMAs that consume its ldmatrix results issued.
SGL_DEVICE void mma_bf16(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
/// wgmma m64nNk16, FP32 accumulate in place: A (64 weight rows) in the same fragments as mma.sync, B (N
/// activation rows) in shared memory; per k16 step the bits equal those of mma.sync m16n8k16.
#define SGL_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
template <int N>
SGL_DEVICE void wgmma_bf16(float* d, const uint32_t (&a)[4], uint64_t desc) {
  if constexpr (N == 32)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : SGL_D8(0), SGL_D8(8)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  else if constexpr (N == 48)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
                 : SGL_D8(0), SGL_D8(8), SGL_D8(16)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
                 : SGL_D8(0), SGL_D8(8), SGL_D8(16), SGL_D8(24)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
#undef SGL_D8

// ---- Routing + scheduler state (shared memory, identical in every CTA) ----
struct Unit {
  int u;      // global work ticket (also the end sentinel)
  int gemm2;  // 0: GEMM1 (gate/up + SwiGLU), 1: GEMM2 (down)
  int g;      // expert id
  int nu;     // 128-row weight block
  int row0;   // first sorted position
  int nrows;
  int need;  // GEMM1 units of expert g (GEMM2 dependency)
};

struct Sched {
  int32_t off[kMaxExperts + 1];        // row offsets (sorted route positions) by expert id
  int32_t ustart[2][kMaxExperts + 1];  // first unit by sorted position, per GEMM
  int32_t per[kMaxExperts];            // rows per chunk, by sorted position
  int32_t nch[kMaxExperts];            // chunks, by sorted position
  int32_t eid[kMaxExperts];            // sorted position -> expert id
  int32_t total1, total;
  Unit uq[kQueueDepth];        // decoded work-unit queue
  int16_t sorted[kMaxRoutes];  // sorted position -> route index (t * top_k + s); int16 keeps 2 CTAs/SM
};

/// Unit u -> (GEMM, expert, weight block, rows). GEMM1 units of all experts come first, then GEMM2;
/// experts are ranked by row count (largest first) and one expert's units are column-major over its
/// chunks, so chunks sharing a weight block are fetched back to back. Called by a full warp.
SGL_DEVICE Unit decode_unit(const Sched& sc, int u) {
  Unit r{};
  r.u = u;
  if (u < sc.total) {
    r.gemm2 = u >= sc.total1;
    if (r.gemm2) u -= sc.total1;
    const int32_t* us = sc.ustart[r.gemm2];
    const int e = __popc(__ballot_sync(kFullMask, us[(threadIdx.x & 31) + 1] <= u));
    r.g = sc.eid[e];
    const int local = u - us[e];
    const int nc = sc.nch[e];
    r.nu = local / nc;
    const int per = sc.per[e];
    r.row0 = sc.off[r.g] + (local - r.nu * nc) * per;
    r.nrows = min(per, sc.off[r.g + 1] - r.row0);
    r.need = nc * kN1Blocks;
  }
  return r;
}

struct Params {
  const int32_t* __restrict__ ids;  // [T * top_k]
  const uint8_t* __restrict__ w13;  // packed GEMM1 weights
  const uint8_t* __restrict__ w2;   // packed GEMM2 weights
  const float* __restrict__ gs13;   // [E, 2]
  const float* __restrict__ gs2;    // [E, 1]
  bf16_t* __restrict__ act;         // [T * top_k, I] SwiGLU rows by sorted position
  bf16_t* __restrict__ out;         // [T * top_k, H]
  int32_t* __restrict__ ws;         // workspace, zero on entry
  int32_t num_routes;
  int32_t num_experts;
};

// Consumer: one work unit with a compile-time MMA N. Every unit spans an even number of passes
// over the stage ring, so each unit starts at stage 0 with parity 0.
template <class C, int kNV, bool kGated, bool kExactScales>
SGL_DEVICE void consumer_unit(
    uint8_t* smem,
    const Sched& sc,
    uint32_t full0,
    uint32_t empty0,
    int wg,
    int t,
    int cw,
    int lane,
    float gs0,
    float gs1,
    const Params& p,
    int row0,
    int nrows,
    int nb,
    uint32_t smask) {
  constexpr int kOffX = C::kOffX, kOffW = C::kOffW, kXTile = C::kXTile, kStages = C::kStages;
  // acc[4 j .. 4 j + 3]: the m16n8 accumulator of activation rows [8 j, 8 j + 8).
  float acc[kNV / 2];
#pragma unroll
  for (int i = 0; i < kNV / 2; ++i)
    acc[i] = 0.f;

  const uint8_t* swp = smem + kOffW + t * 16 + wg * 2048;
  const uint8_t* ssp = smem + kOffW + kCodeBytes + (cw * 8 + (lane >> 2)) * 8 + wg * 256;
  // ldmatrix x4 row addresses: lane l feeds row l % 8 (activation row) of matrix l / 8 (k 8-slice);
  // the TMA wrote each 128-byte row with the 128B swizzle (16-byte chunk ^= row % 8).
  const uint32_t r8 = lane & 7, m = lane >> 3;
  const uint32_t xoff0 = smem_u32(smem + kOffX) + r8 * 128 + ((m ^ r8) << 4);        // k [0, 32)
  const uint32_t xoff1 = smem_u32(smem + kOffX) + r8 * 128 + (((m + 4) ^ r8) << 4);  // k [32, 64)
  // One stage's codes, scales and B fragments are in registers; a stage is released before the next is
  // awaited. Units of more than 16 rows multiply with wgmma (B straight from shared memory).
  constexpr bool kWgmma = kNV > 16;
  uint4 q;
  uint2 scl;
  constexpr int kNJ = kWgmma ? 1 : kNV / 8;
  // bf[j][h][0..1]: B fragment of k16 step 2 h for activation rows [8 j, 8 j + 8), [2..3]: step 2 h + 1.
  uint32_t bf[kNJ][2][4];
  auto load = [&](int s) {
    q = *reinterpret_cast<const uint4*>(swp + s * kWStage);
    scl = *reinterpret_cast<const uint2*>(ssp + s * kWStage);
#pragma unroll
    for (int j = 0; j < (kWgmma ? 0 : kNJ); ++j) {
      ldsm_x4(xoff0 + s * kXTile + j * 1024, bf[j][0]);
      ldsm_x4(xoff1 + s * kXTile + j * 1024, bf[j][1]);
    }
  };
  uint32_t a[4][4];
  auto dq = [&]() {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t qs = s == 0 ? q.x : s == 1 ? q.y : s == 2 ? q.z : q.w;
      const uint32_t w = (s < 2) ? scl.x : scl.y;
      const uint32_t S = kExactScales ? scale_exact(w, s & 1) : scale_fast(w, s & 1, smask);
      dequant(qs, S, a[s]);
    }
  };
  // Descriptor of the stage-0 activation tile (K-major, 128B swizzle, 1024 B per 8 rows); k16 step: +32 B.
  const uint64_t desc0 = ((smem_u32(smem + kOffX) & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
  auto mma = [&](int st) {
    if constexpr (kWgmma) {
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int s = 0; s < 4; ++s)
        wgmma_bf16<kNV>(acc, a[s], desc0 + st * (kXTile >> 4) + s * 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    } else {
#pragma unroll
      for (int j = 0; j < kNJ; ++j)
#pragma unroll
        for (int s = 0; s < 4; ++s)
          mma_bf16(acc + 4 * j, a[s], bf[j][s >> 1][(s & 1) * 2], bf[j][s >> 1][(s & 1) * 2 + 1]);
    }
  };
  // The stage ring is unrolled (compile-time smem offsets and barrier addresses). A stage's slot is
  // released after its MMAs.
  constexpr int kPasses = kNumKBlocks / kStages;
  mbar_wait(full0, 0);
  load(0);
#pragma unroll 1
  for (int it = 0; it < kPasses; ++it) {
    const uint32_t par = it & 1;
    const bool last = it + 1 == kPasses;
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      dq();
      mma(st);
      if (lane == 0) mbar_arrive(empty0 + st * 8);
      if (st + 1 < kStages) {
        mbar_wait(full0 + (st + 1) * 8, par);
        load(st + 1);
      } else if (!last) {
        mbar_wait(full0, par ^ 1);
        load(0);
      }
    }
  }

  // Accumulator layout and epilogue shuffle as in nvfp4_w4a16_moe_sm90.cuh: element i holds weight
  // row (cw * 16 + lane / 4 + ((i & 2) ? 8 : 0)) of the 64-row group; (i & 2) selects up.
  auto gs = [&](int i) { return (i & 2) ? gs1 : gs0; };
  const int ncol0 = nb * kRowsPerBlock + wg * 64;
  const bool ev = ((lane >> 2) & 1) == 0;
  const int c2 = (lane & 3) * 2;
  const int rp = ncol0 + cw * 16 + ((lane >> 2) & ~1);  // even weight row of the pair
#pragma unroll
  for (int j = 0; j < kNV / 8; ++j) {
    float v[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h] * gs(2 * h), v1 = acc[4 * j + 2 * h + 1] * gs(2 * h);
      const float recv = __shfl_xor_sync(kFullMask, ev ? v1 : v0, 4);
      v[h][0] = ev ? v0 : recv;
      v[h][1] = ev ? recv : v1;
    }
    const int tok = 8 * j + c2 + (ev ? 0 : 1);
    if (tok >= nrows) continue;
    if constexpr (kGated) {
      // h = 0: gate rows rp, rp + 1; h = 1: the matching up rows.
      const int col = (rp >> 4) * 8 + (rp & 7);
      const float g0 = __bfloat162float(__float2bfloat16_rn(v[0][0]));
      const float g1 = __bfloat162float(__float2bfloat16_rn(v[0][1]));
      const float u0 = __bfloat162float(__float2bfloat16_rn(v[1][0]));
      const float u1 = __bfloat162float(__float2bfloat16_rn(v[1][1]));
      *reinterpret_cast<uint32_t*>(p.act + static_cast<int64_t>(row0 + tok) * kInter + col) =
          pack_bf16(silu_mul(g0, u0), silu_mul(g1, u1));
    } else {
      bf16_t* dst = p.out + static_cast<int64_t>(sc.sorted[row0 + tok]) * kHidden + rp;
      *reinterpret_cast<uint32_t*>(dst) = pack_bf16(v[0][0], v[0][1]);
      *reinterpret_cast<uint32_t*>(dst + 8) = pack_bf16(v[1][0], v[1][1]);
    }
  }
}

/// Row count -> the smallest compile-time MMA N (an inlined compare chain, so the k loop never crosses a
/// function call). Padding rows hold stale shared memory; they only feed output columns never stored.
template <class C, int kNV, bool kGated, bool kExactScales, typename... Args>
SGL_DEVICE void dispatch_unit(int nv, const Args&... args) {
  if (nv <= kNV) {
    consumer_unit<C, kNV, kGated, kExactScales>(args...);
  } else if constexpr (kNV < C::kRowsMax) {
    dispatch_unit<C, kNV < 16 ? kNV + 8 : kNV + 16, kGated, kExactScales>(nv, args...);
  }
}

template <class C, bool kExactScales>
__global__ void __launch_bounds__(kThreads, kCtasPerSm) nvfp4_w4a16_moe_fused_kernel(
    const __grid_constant__ CUtensorMap tmap_x, const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_act8, const Params p) {
  constexpr int kRowsMax = C::kRowsMax, kStages = C::kStages, kXTile = C::kXTile;
  constexpr int kOffX = C::kOffX, kOffW = C::kOffW, kOffBar = C::kOffBar;
  // setmaxnreg.inc can only take registers released by setmaxnreg.dec in this CTA.
  constexpr int kLaunchRegs = (65536 / (kThreads * kCtasPerSm)) / 8 * 8;
  constexpr int kProdRegs = 32, kConsRegs = 104;
  static_assert((kLaunchRegs - kProdRegs) * 128 >= (kConsRegs - kLaunchRegs) * kConsumerWGs * 128, "setmaxnreg");
  extern __shared__ uint8_t smem_raw[];
  __shared__ Sched sc;

  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* smem = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t full0 = smem_u32(smem + kOffBar);
  const uint32_t empty0 = full0 + kStages * 8;
  const uint32_t qfull0 = full0 + 2 * kStages * 8;
  const uint32_t qempty0 = qfull0 + kQueueDepth * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nr = p.num_routes;
  // Routing scratch: per-warp per-expert counts, in the weight ring (untouched until the producer starts).
  auto cnt = reinterpret_cast<int32_t(*)[kMaxExperts + 1]>(smem + kOffW);

  // The first work unit's ticket is fetched now, so the atomic's latency overlaps the routing sort.
  int ticket0 = 0;
  if (warp == kConsumerWarps && lane == 0) ticket0 = atomicAdd(p.ws + kWsTicket, 1);

  // ---- routing: stable sort of the local routes by expert (deterministic, atomic-free) ----
  // Warp w owns routes [rbegin, rend); lane l holds the ids of routes rbegin + 32 i + l, one byte each
  // (255: not local), all loaded up front so the sort pays one memory latency.
  constexpr int kIdIters = (kMaxRoutes + kWarps * 32 - 1) / (kWarps * 32);
  const int per_warp = (nr + kWarps * 32 - 1) / (kWarps * 32) * 32;
  const int rbegin = warp * per_warp, rend = min(nr, rbegin + per_warp);
  uint32_t eids[(kIdIters + 3) / 4] = {};
#pragma unroll
  for (int i = 0; i < kIdIters; ++i) {
    const int r = rbegin + 32 * i + lane;
    const int e = r < rend ? p.ids[r] : -1;
    eids[i >> 2] |= (e >= 0 && e < p.num_experts ? e : 255u) << ((i & 3) * 8);
  }
  auto eid = [&](int i) { return static_cast<int>(static_cast<int8_t>(eids[i >> 2] >> ((i & 3) * 8))); };
  cnt[warp][lane] = 0;
  __syncwarp();
#pragma unroll
  for (int i = 0; i < kIdIters; ++i) {
    if (rbegin + 32 * i >= rend) break;
    const int e = eid(i);
    const uint32_t m = __match_any_sync(kFullMask, e);
    if (e >= 0 && lane == __ffs(m) - 1) cnt[warp][e] += __popc(m);
    __syncwarp();
  }
  if (tid == 32) {
    for (int i = 0; i < kStages; ++i) {
      mbar_init(full0 + i * 8, 1);
      mbar_init(empty0 + i * 8, kConsumerWarps);
    }
    for (int i = 0; i < kQueueDepth; ++i) {
      mbar_init(qfull0 + i * 8, 1);
      mbar_init(qempty0 + i * 8, kConsumerWarps + 3);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 0) {
    // lane = expert: exclusive scan over warps, then over experts.
    int run = 0;
#pragma unroll 1
    for (int w = 0; w < kWarps; ++w) {
      const int v = cnt[w][lane];
      cnt[w][lane] = run;
      run += v;
    }
    int incl = run;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(kFullMask, incl, d);
      if (lane >= d) incl += o;
    }
    sc.off[lane] = incl - run;
    if (lane == 31) sc.off[kMaxExperts] = incl;
  }
  __syncthreads();
  {
    const uint32_t lt_mask = (1u << lane) - 1;
#pragma unroll
    for (int i = 0; i < kIdIters; ++i) {
      if (rbegin + 32 * i >= rend) break;
      const int e = eid(i);
      const uint32_t m = __match_any_sync(kFullMask, e);
      if (e >= 0) sc.sorted[sc.off[e] + cnt[warp][e] + __popc(m & lt_mask)] = rbegin + 32 * i + lane;
      __syncwarp();
      if (e >= 0 && lane == __ffs(m) - 1) cnt[warp][e] += __popc(m);
      __syncwarp();
    }
  }
  if (warp == 0) {
    // One lane per expert: rows -> chunks of <= kRowsMax rows -> units; experts ranked by row
    // count (largest first, ties by id) so the biggest units are issued first.
    const int rows = sc.off[lane + 1] - sc.off[lane];
    // A unit of more than 32 rows multiplies in two passes; that only pays when the launch is bound
    // by the weight stream, i.e. it would stream at least kWideMinStreams experts with 32-row units.
    int streams = (rows + 31) / 32;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      streams += __shfl_xor_sync(kFullMask, streams, d);
    const int rmax = (kRowsMax > 32 && streams < kWideMinStreams) ? 32 : kRowsMax;
    const int nch = rows > 0 ? (rows + rmax - 1) / rmax : 0;
    const int per = nch ? (rows + nch - 1) / nch : 1;
    const int nchunks = rows > 0 ? (rows + per - 1) / per : 0;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(kFullMask, rows, j);
      rank += (rj > rows) || (rj == rows && j < lane);
    }
    sc.eid[rank] = lane;
    sc.per[rank] = per;
    sc.nch[rank] = nchunks;
    __syncwarp();
    int incl = sc.nch[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(kFullMask, incl, d);
      if (lane >= d) incl += v;
    }
    sc.ustart[0][lane + 1] = incl * kN1Blocks;
    sc.ustart[1][lane + 1] = incl * kN2Blocks;
    if (lane == 0) sc.ustart[0][0] = sc.ustart[1][0] = 0;
    if (lane == 31) {
      sc.total1 = incl * kN1Blocks;
      sc.total = incl * (kN1Blocks + kN2Blocks);
    }
  }
  // The routing scratch is overwritten by bulk copies (async proxy) from here on.
  fence_proxy_async_shared();
  __syncthreads();
  const int total = sc.total;
  int32_t* ticket = p.ws + kWsTicket;
  int32_t* g1done = p.ws + kWsG1Done;

  if (warp >= kConsumerWarps) {
    // ---------------- producer ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProdRegs) : "memory");
    // Producer warp pw issues pipeline steps it == pw (mod 4); warp 0 also fetches the work units.
    // Lane 0 issues the weight block, lane i < nrows the TMA of activation row i.
    const int pw = warp - kConsumerWarps;
    const uint32_t sx = smem_u32(smem + kOffX);
    const uint32_t sw = smem_u32(smem + kOffW);
    uint64_t evict_first;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(evict_first));
    int it = 0;
    if (pw == 0) {
      const int u = __shfl_sync(kFullMask, ticket0, 0);
      const Unit un = decode_unit(sc, u);
      if (lane == 0) {
        sc.uq[0] = un;
        mbar_arrive(qfull0);
      }
      __syncwarp();
    }
#pragma unroll 1
    for (int qi = 0;; ++qi) {
      const int slot = qi % kQueueDepth;
      if (pw != 0) mbar_wait(qfull0 + slot * 8, (qi / kQueueDepth) & 1);
      const Unit un = sc.uq[slot];
      __syncwarp();
      if (pw != 0 && lane == 0) mbar_arrive(qempty0 + slot * 8);
      if (un.u >= total) break;
      const uint8_t* src = un.gemm2
                               ? p.w2 + (static_cast<int64_t>(un.g) * kN2Blocks + un.nu) * kNumKBlocks * kBlockBytes
                               : p.w13 + (static_cast<int64_t>(un.g) * kN1Blocks + un.nu) * kNumKBlocks * kBlockBytes;
      const CUtensorMap* map = un.gemm2 ? &tmap_act : &tmap_x;
      auto src_row = [&](int i) {
        return i < un.nrows ? (un.gemm2 ? un.row0 + i : sc.sorted[un.row0 + i] / kTopK) : 0;
      };
      const int srow = src_row(lane), srow_hi = src_row(lane + 32);
      const uint32_t bytes = kWStage + un.nrows * 128;
      bool dep_ok = !un.gemm2;
      int st = (pw - it) & 3;
      it += st;
#pragma unroll 1
      for (; st < kNumKBlocks; st += 4, it += 4) {
        const int stage = it % kStages;
        const uint32_t phase = (it / kStages) & 1;
        mbar_wait(empty0 + stage * 8, phase ^ 1);
        const uint32_t fb = full0 + stage * 8;
        if (lane == 0) {
          mbar_expect_tx(fb, bytes);
          bulk_g2s_evict_first(
              sw + stage * kWStage, src + static_cast<int64_t>(st) * kBlockBytes, kBlockBytes, fb, evict_first);
        }
        if (!dep_ok) {
          // GEMM2 reads the SwiGLU rows of expert g: wait until all its GEMM1 units published them.
          // Those units hold smaller tickets, so their CTAs are running and never wait on this one.
          if (lane == 0)
            while (ld_acquire(g1done + un.g) < un.need)
              __nanosleep(128);
          __syncwarp();
          fence_proxy_async_global();
          dep_ok = true;
        }
        __syncwarp();
        // GEMM2 rows are contiguous sorted positions: one 8-row box per full group, single rows after.
        auto issue_x = [&](int r, int sr) {
          if (r >= un.nrows) return;
          const int bulk = un.nrows & ~7;
          if (un.gemm2 && (r & 7) == 0 && r < bulk)
            tma_2d(sx + stage * kXTile + r * 128, &tmap_act8, fb, st * kKPerBlock, sr);
          else if (!un.gemm2 || r >= bulk)
            tma_2d(sx + stage * kXTile + r * 128, map, fb, st * kKPerBlock, sr);
        };
        issue_x(lane, srow);
        if (kRowsMax > 32) issue_x(lane + 32, srow_hi);
      }
      int nxt = 0;
      if (pw == 0 && lane == 0) nxt = atomicAdd(ticket, 1);  // after this unit's last issue: just in time
      it += kNumKBlocks - st;  // first iteration of the next unit
      if (pw == 0) {
        nxt = __shfl_sync(kFullMask, nxt, 0);
        const Unit next = decode_unit(sc, nxt);
        const int ns = (qi + 1) % kQueueDepth;
        mbar_wait(qempty0 + ns * 8, (((qi + 1) / kQueueDepth) & 1) ^ 1);
        if (lane == 0) {
          sc.uq[ns] = next;
          mbar_arrive(qfull0 + ns * 8);
        }
        __syncwarp();
      }
    }
  } else {
    // ---------------- consumers ----------------
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsRegs) : "memory");
    const int wg = tid >> 7, t = tid & 127, cw = (tid >> 5) & 3;
    // Scale-extraction mask kept in a register (opaque to ptxas, so it is not rematerialized).
    uint32_t smask;
    asm volatile("mov.b32 %0, 0x07F007F0;" : "=r"(smask));
#pragma unroll 1
    for (int qi = 0;; ++qi) {
      const int slot = qi % kQueueDepth;
      mbar_wait(qfull0 + slot * 8, (qi / kQueueDepth) & 1);
      const Unit un = sc.uq[slot];
      __syncwarp();
      if (lane == 0) mbar_arrive(qempty0 + slot * 8);
      if (un.u >= total) break;
      const int nv = un.nrows;
      // 2^22 undoes the e2m1 * 2^-126 and scale * 2^104 encodings of the dequantized operands.
      if (!un.gemm2) {
        const float gs0 = p.gs13[un.g * 2] * 4194304.f;
        const float gs1 = p.gs13[un.g * 2 + 1] * 4194304.f;
        dispatch_unit<C, 8, true, kExactScales>(
            nv, smem, sc, full0, empty0, wg, t, cw, lane, gs0, gs1, p, un.row0, un.nrows, un.nu, smask);
        // Publish this unit's SwiGLU rows to the GEMM2 units of expert g (read by TMA: async proxy).
        fence_proxy_async_global();
        named_bar_sync(1, kConsumerWGs * 128);
        if (tid == 0) {
          __threadfence();
          atomicAdd(g1done + un.g, 1);
        }
      } else {
        const float gs0 = p.gs2[un.g] * 4194304.f;
        dispatch_unit<C, 8, false, kExactScales>(
            nv, smem, sc, full0, empty0, wg, t, cw, lane, gs0, gs0, p, un.row0, un.nrows, un.nu, smask);
      }
    }
  }
  // ---- the last CTA to finish leaves the workspace zeroed for the next launch ----
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.ws + kWsDone, 1) == static_cast<int>(gridDim.x) - 1) {
      __threadfence();
      for (int i = 0; i < kWsInts; ++i)
        p.ws[i] = 0;
    }
  }
}

}  // namespace nvfp4_w4a16_moe_sm90::fused

/// \brief Routing, GEMM1 + SwiGLU and GEMM2 of a decode-size batch in one persistent launch.
template <bool kExactScales>
struct Nvfp4W4A16MoeSm90Fused {
  /// \param x          [T, 4096] bf16 hidden states, T <= 256
  /// \param ids        [T, 8] int32 local expert ids; ids outside [0, E) are skipped
  /// \param w13, w2    repacked weights of [E, 8192, 4096] (gated) and [E, 4096, 4096] experts
  /// \param w13_gs     [E, 2] fp32 (gate, up); w2_gs [E, 1] fp32
  /// \param act        [T * 8, 4096] bf16 scratch for the SwiGLU rows
  /// \param out        [T, 8, 4096] bf16; rows of skipped routes are left untouched
  /// \param workspace  [kWsInts] int32, zero before the first launch; every launch leaves it zero.
  ///                   Launches sharing a workspace must not run concurrently.
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_gs,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_gs,
      tvm::ffi::TensorView act,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView workspace) {
    using namespace host;
    using namespace nvfp4_w4a16_moe_sm90;
    using namespace nvfp4_w4a16_moe_sm90::fused;
    auto T = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_experts"};
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({E, 2}).with_dtype<fp32_t>().with_device(device).verify(w13_gs);
    TensorMatcher({E, 1}).with_dtype<fp32_t>().with_device(device).verify(w2_gs);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({R, kInter}).with_dtype<bf16_t>().with_device(device).verify(act);
    TensorMatcher({T, kTopK, kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({kWsInts}).with_dtype<int32_t>().with_device(device).verify(workspace);
    const int64_t num_tokens = T.unwrap(), num_experts = E.unwrap();
    RuntimeCheck(R.unwrap() == num_tokens * kTopK, "act must have num_tokens * 8 rows");
    RuntimeCheck(num_tokens <= kMaxTokens, "at most ", kMaxTokens, " tokens per call");
    RuntimeCheck(num_experts >= 1 && num_experts <= kMaxExperts, "num_experts must be in [1, 32]");
    RuntimeCheck(w13.size(0) == packed_weight_bytes(num_experts, 2 * kInter, kHidden), "w13 is not [E, 8192, 4096]");
    RuntimeCheck(w2.size(0) == packed_weight_bytes(num_experts, kHidden, kInter), "w2 is not [E, 4096, 4096]");
    if (num_tokens == 0) return;

    const int64_t num_routes = num_tokens * kTopK;
    const CUtensorMap map_x = make_x_map(x.data_ptr(), num_tokens, kHidden, 1);
    const CUtensorMap map_act = make_x_map(act.data_ptr(), num_routes, kInter, 1);
    const CUtensorMap map_act8 = make_x_map(act.data_ptr(), num_routes, kInter, 8);
    const Params params{
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .w13 = static_cast<const uint8_t*>(w13.data_ptr()),
        .w2 = static_cast<const uint8_t*>(w2.data_ptr()),
        .gs13 = static_cast<const float*>(w13_gs.data_ptr()),
        .gs2 = static_cast<const float*>(w2_gs.data_ptr()),
        .act = static_cast<bf16_t*>(act.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .ws = static_cast<int32_t*>(workspace.data_ptr()),
        .num_routes = static_cast<int32_t>(num_routes),
        .num_experts = static_cast<int32_t>(num_experts),
    };
    const auto dev = device.unwrap();
    const auto num_sms = static_cast<uint32_t>(runtime::get_sm_count(dev.device_id));
    if (num_tokens <= kNarrowMaxTokens)
      launch<CfgDecode>(map_x, map_act, map_act8, params, num_sms, dev);
    else
      launch<CfgWide>(map_x, map_act, map_act8, params, num_sms, dev);
  }

 private:
  template <class C>
  static void launch(
      const CUtensorMap& map_x,
      const CUtensorMap& map_act,
      const CUtensorMap& map_act8,
      const nvfp4_w4a16_moe_sm90::fused::Params& params,
      uint32_t num_sms,
      DLDevice dev) {
    using namespace nvfp4_w4a16_moe_sm90::fused;
    constexpr auto kernel = nvfp4_w4a16_moe_fused_kernel<C, kExactScales>;
    static const bool attr_set = [] {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem));
      host::RuntimeDeviceCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
      return true;
    }();
    (void)attr_set;
    host::LaunchKernel(num_sms * kCtasPerSm, kThreads, dev, C::kSmem)(kernel, map_x, map_act, map_act8, params);
  }
};

}  // namespace sglang
