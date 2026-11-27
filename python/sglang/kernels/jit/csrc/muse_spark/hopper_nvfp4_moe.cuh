/**
 * Hopper (sm_90a) fused MoE experts for NVFP4 weights and BF16 activations (Muse Spark).
 *
 * out[t] = sum over t's local routes (e, g):  g * rmsnorm((silu(x W1[e]^T) * (x W3[e]^T)) W2[e]^T * norm_w)
 *
 * Weights are repacked by `muse_spark_hopper_nvfp4_repack.py`: FP4 codes are bit-permuted into per-thread mma fragments
 * and block scales are re-encoded bijectively as an 8-bit exponent/mantissa code, one contiguous 18432-byte block per
 * (128-row tile, 256-wide K chunk). Dequantization (bit placement plus one bf16x2 multiply by the scale) is exact.
 *
 * Each launch is ONE persistent, warp-specialized kernel (1 TMA producer warp, 8 consumer warps, 1 signal warp;
 * cp.async.bulk + mbarrier ring) that does everything:
 *   - routing in every CTA (identical result): topk ids -> per-expert route lists;
 *   - work items claimed in order from a global counter: gate/up tiles of every (expert, token group), down tiles
 *     (each waits until its expert's gate/up tiles have signalled), then finalize items (post-expert RMSNorm, routing
 *     weights, sum over the token's local routes);
 *   - consumers dequantize FP4 -> BF16 in registers and run mma.sync m16n8k16 (weights = A, routed tokens = N) or, for
 *     token groups of >= 3 tiles, wgmma m64nNk16 (A from registers, B = token image in shared memory);
 *   - SiLU(gate) * up is fused into the gate/up epilogue; the down epilogue writes FP32 rows and per-(tile, warp)
 *     partial sums of squares, so the norm is deterministic.
 * The control words reset themselves when the last CTA exits, so the launch is CUDA-graph replayable. A launch needs
 * its `ctrl` words zeroed once, and launches sharing a `ctrl` must be stream-ordered.
 *
 * Small kernel (M <= 32): per-expert route lists in shared memory; for M <= 8 the down items are 64-row half tiles.
 * Big kernel (32 < M <= big::kMaxTokens): deterministic CSR routing, experts split into balanced groups of <= kNTok
 * routes. Larger batches are the caller's loop over chunks of at most big::kMaxTokens tokens.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace hopper_moe {

constexpr int kK = 4096;                      // K of both GEMMs
constexpr int kKC = 256;                      // K per pipeline stage
constexpr int kWBytes = 16384;                // FP4 fragment bytes per stage (128 rows x 256)
constexpr int kSBytes = 2048;                 // scale bytes per stage (128 rows x 16 blocks)
constexpr int kWStage = kWBytes + kSBytes;    // one contiguous repacked block
constexpr int kXRowBytes = kKC * 2;           // one activation row chunk (bf16)
constexpr int kXRowStride = kXRowBytes + 16;  // padded: conflict-free fragment loads
constexpr int kConsumerWarps = 8;
constexpr int kThreads = (kConsumerWarps + 1) * 32;

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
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
SGL_DEVICE uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
SGL_DEVICE void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
SGL_DEVICE void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
      "%4;" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(pol)
      : "memory");
}

SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
SGL_DEVICE uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
SGL_DEVICE void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Scale byte i of w -> bf16x2 {s, s} with s = block_scale * 2^118 (bf16 bits = (code << 4) + 0x7300).
SGL_DEVICE uint32_t scale_pair(uint32_t w, uint32_t sel) {
  return prmt(w, 0u, sel) * 16u + 0x73007300u;
}

// One 32-bit word holds the A fragment of one m16n8k16 step (8 E2M1 codes). Each output is a
// bf16x2 of E2M1 * 2^-126 (the codes' 3 magnitude bits land in the exponent's low bits and the
// mantissa's top bit, so subnormal E2M1 maps to subnormal bf16); the scale multiply normalizes.
constexpr uint32_t kMagMask = 0x81C081C0u;
SGL_DEVICE void
dequant_word(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t o0 = w & kMagMask;
  const uint32_t o1 = (w << 3) & kMagMask;
  const uint32_t o2 = (w << 6) & kMagMask;
  const uint32_t o3 = ((w << 1) & 0x80008000u) | ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);
  a0 = hmul2(o0, s_lo);
  a1 = hmul2(o1, s_hi);
  a2 = hmul2(o2, s_lo);
  a3 = hmul2(o3, s_hi);
}

SGL_DEVICE float silu_f(float x) {
  return x / (1.0f + __expf(-x));
}

// ---- Small batches (M <= kNTok): one persistent launch does routing, gate/up GEMM + SiLU, down GEMM and the
// post-expert norm + weighted sum. Work items are claimed from a global counter in order: all gate/up tiles (64 per
// active expert), then all down tiles (32 per active expert, each waits for its expert's 64 gate/up tiles), then the
// finalize items (token x 512-column chunk; each waits for every down tile).
SGL_DEVICE int ld_acquire_gpu(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
SGL_DEVICE void consumer_sync() {
  asm volatile("bar.sync 1, 256;" ::: "memory");
}
// Release-ordered increment: the warp's prior writes (ordered by __syncwarp) become visible first.
SGL_DEVICE void red_release_gpu(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

struct FusedParams {
  const uint8_t* w13;
  const uint8_t* w2;
  int64_t w13_stride;
  int64_t w2_stride;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* x;  // [M, 4096]
  const int* ids;          // [M * 8]
  const float* topk_w;     // [M * 8]
  const float* pw1;        // [4096], 1 + post-norm weight
  __nv_bfloat16* inter;    // [M * 8, 4096], row = route
  float* y;                // [M * 8, 4096], row = route
  float* ssp;              // [M * 8, 256], per (down tile, warp) partial sums of squares
  __nv_bfloat16* out;      // [M, 4096]
  int* ctrl;  // [0] work counter, [1] down warp-tiles done, [2] exited CTAs, [32 + e] gate/up warp-tiles done
  int m;
  int local_start;
  int num_local;  // [1, 32]
  float eps;
};

constexpr int kG1Tiles = 64;
constexpr int kG2Tiles = 32;
constexpr int kFinChunks = 8;
constexpr int kClaimAhead = 4;                   // stages before the end of an item at which the next item is claimed
constexpr int kHWBytes = kWBytes / 2;            // half tile: FP4 fragments of 64 rows x 256
constexpr int kHStage = kHWBytes + kSBytes / 2;  // + their scales
constexpr int kFCW = kConsumerWarps;
constexpr int kSThreads = kThreads + 32;  // + the signal warp
constexpr int kSigRing = 4;

template <int kNTok>
struct FusedSmem {
  int hdr[16];
  int cnt[32];
  int act[32];
  int n_act;
  int lst[32][kNTok];
  float rs[8];
  int sig[kSigRing];                    // counter index per pending signal (-1: stop)
  alignas(8) uint64_t sdone[kSigRing];  // consumer warps arrive after their stores
  alignas(8) uint64_t sfree[kSigRing];  // the signal warp arrives once it sent the signal
};

// Hand the end-of-item release-increment of counter ctrl[x] to the signal warp: the warp's global
// stores are ordered before its mbarrier arrive (release.cta), and the signal warp's gpu-scope
// release after its wait (acquire.cta) is cumulative, so readers that acquire the counter see them.
template <int kNTok>
SGL_DEVICE void signal_item(FusedSmem<kNTok>& fs, int& nsig, int warp, int lane, int x) {
  const int slot = nsig & (kSigRing - 1);
  mbar_wait(&fs.sfree[slot], ((nsig / kSigRing) & 1) ^ 1);
  if (warp == 0 && lane == 0) fs.sig[slot] = x;
  __syncwarp();
  if (lane == 0) mbar_arrive(&fs.sdone[slot]);
  ++nsig;
}

// Consumer side of one gate/up (kMode 1) or down (kMode 2) tile: 16 K stages of 256. Each warp
// signals its own completion (fence + atomic), so the epilogue has no CTA barrier.
template <int kMode, int NT, int kNTok, int kStages>
SGL_DEVICE void fused_tile(
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    FusedSmem<kNTok>& fs,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int tile,
    int cnt,
    int& nsig) {
  constexpr int kStageBytes = kWStage + kNTok * kXRowStride;
  constexpr int kSets = NT >= 4 ? 1 : (NT >= 2 ? 2 : 4);
  const int g = lane >> 2, t = lane & 3;
  // Epilogue operands, loaded before the main loop so their latency is hidden.
  const float gsc = (kMode == 1) ? p.gs13[e] : p.gs2[e];
  float w_lo = 0.f, w_hi = 0.f;
  if (kMode == 2) {
    w_lo = p.pw1[128 * tile + 16 * warp + g];
    w_hi = p.pw1[128 * tile + 16 * warp + g + 8];
  }
  float acc[kSets][NT][4];
#pragma unroll
  for (int a = 0; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      acc[a][nt][0] = acc[a][nt][1] = acc[a][nt][2] = acc[a][nt][3] = 0.f;

#pragma unroll 1
  for (int c = 0; c < 16; ++c) {
    mbar_wait(&full[stage], phase);
    const uint8_t* sbuf = smem + stage * kStageBytes;
    const uint4* wp = reinterpret_cast<const uint4*>(sbuf + warp * 2048 + lane * 16);
    uint4 wq[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      wq[q] = wp[q * 32];
    const uint2 sc = *reinterpret_cast<const uint2*>(sbuf + kWBytes + warp * 256 + lane * 8);
    const uint8_t* xs = sbuf + kWStage + g * kXRowStride + t * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t sw = (q < 2) ? sc.x : sc.y;
      const uint32_t b0 = (q & 1) * 2;
      const uint32_t s_lo = scale_pair(sw, 0x4040u | (b0 * 0x101u));
      const uint32_t s_hi = scale_pair(sw, 0x4040u | ((b0 + 1) * 0x101u));
      uint4 xb[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint4* xp = reinterpret_cast<const uint4*>(xs + nt * 8 * kXRowStride + q * 128);
        xb[nt][0] = xp[0];
        xb[nt][1] = xp[1];
      }
      const uint32_t ws[4] = {wq[q].x, wq[q].y, wq[q].z, wq[q].w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3;
        dequant_word(ws[s], s_lo, s_hi, a0, a1, a2, a3);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4& xv = xb[nt][s >> 1];
          const uint32_t bb0 = (s & 1) ? xv.z : xv.x;
          const uint32_t bb1 = (s & 1) ? xv.w : xv.y;
          mma_bf16(acc[(q * 4 + s) % kSets][nt], a0, a1, a2, a3, bb0, bb1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[stage]);
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }
#pragma unroll
  for (int a = 1; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[0][nt][i] += acc[a][nt][i];

  const int* lst = fs.lst[e];
  if (kMode == 1) {
    const int j = 64 * tile + 8 * warp + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t;
      if (tok < cnt) {
        const float gate = acc[0][nt][0] * gsc, up = acc[0][nt][2] * gsc;
        p.inter[static_cast<int64_t>(lst[tok]) * kK + j] = __float2bfloat16(silu_f(gate) * up);
      }
      if (tok + 1 < cnt) {
        const float gate = acc[0][nt][1] * gsc, up = acc[0][nt][3] * gsc;
        p.inter[static_cast<int64_t>(lst[tok + 1]) * kK + j] = __float2bfloat16(silu_f(gate) * up);
      }
    }
    signal_item<kNTok>(fs, nsig, warp, lane, 32 + e);
  } else {
    const int n = 128 * tile + 16 * warp + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t;
      const float y0 = acc[0][nt][0] * gsc, y1 = acc[0][nt][1] * gsc;
      const float y2 = acc[0][nt][2] * gsc, y3 = acc[0][nt][3] * gsc;
      if (tok < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok]) * kK;
        yr[n] = y0;
        yr[n + 8] = y2;
      }
      if (tok + 1 < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok + 1]) * kK;
        yr[n] = y1;
        yr[n + 8] = y3;
      }
      float s0 = (y0 * w_lo) * (y0 * w_lo) + (y2 * w_hi) * (y2 * w_hi);
      float s1 = (y1 * w_lo) * (y1 * w_lo) + (y3 * w_hi) * (y3 * w_hi);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
      }
      if (g == 0) {
        if (tok < cnt) p.ssp[static_cast<int64_t>(lst[tok]) * 256 + tile * 8 + warp] = s0;
        if (tok + 1 < cnt) p.ssp[static_cast<int64_t>(lst[tok + 1]) * 256 + tile * 8 + warp] = s1;
      }
    }
    signal_item<kNTok>(fs, nsig, warp, lane, 1);
  }
}

// Half-tile variant (kHT): a work item is 64 rows of a 128-row tile. Warp w handles rows
// 16 (w & 3) .. +15 of the half tile and the K half (w >> 2) of every 256-wide stage; at the end
// the two warps of a row block swap partial sums through shared memory (pair barrier) and each
// finishes one of the two tokens it holds per 8-token tile. Halving the items halves the
// load-balance tail of small batches without any cross-CTA reduction.
SGL_DEVICE void pair_sync(int r) {
  asm volatile("bar.sync %0, 64;" ::"r"(2 + r) : "memory");
}

template <int kMode, int NT, int kNTok, int kStages, int kStageBytes>
SGL_DEVICE void fused_tile_ht(
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    FusedSmem<kNTok>& fs,
    float2* xch,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int ht,
    int cnt,
    int& nsig) {
  constexpr int kSets = NT >= 4 ? 1 : (NT >= 2 ? 2 : 4);
  constexpr int kNTm = kNTok / 8;
  const int g = lane >> 2, t = lane & 3;
  const int r = warp & 3, kh = warp >> 2;
  const float gsc = (kMode == 1) ? p.gs13[e] : p.gs2[e];
  float w_lo = 0.f, w_hi = 0.f;
  if (kMode == 2) {
    w_lo = p.pw1[64 * ht + 16 * r + g];
    w_hi = p.pw1[64 * ht + 16 * r + g + 8];
  }
  float acc[kSets][NT][4];
#pragma unroll
  for (int a = 0; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      acc[a][nt][0] = acc[a][nt][1] = acc[a][nt][2] = acc[a][nt][3] = 0.f;

#pragma unroll 1
  for (int c = 0; c < 16; ++c) {
    mbar_wait(&full[stage], phase);
    const uint8_t* sbuf = smem + stage * kStageBytes;
    const uint4* wp = reinterpret_cast<const uint4*>(sbuf + r * 2048 + lane * 16);
    uint4 wq[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      wq[i] = wp[(2 * kh + i) * 32];
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(sbuf + kHWBytes + r * 256 + lane * 8 + kh * 4);
    const uint8_t* xs = sbuf + kHStage + g * kXRowStride + t * 32 + kh * 256;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t b0 = i * 2;
      const uint32_t s_lo = scale_pair(sw, 0x4040u | (b0 * 0x101u));
      const uint32_t s_hi = scale_pair(sw, 0x4040u | ((b0 + 1) * 0x101u));
      uint4 xb[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint4* xp = reinterpret_cast<const uint4*>(xs + nt * 8 * kXRowStride + i * 128);
        xb[nt][0] = xp[0];
        xb[nt][1] = xp[1];
      }
      const uint32_t ws[4] = {wq[i].x, wq[i].y, wq[i].z, wq[i].w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3;
        dequant_word(ws[s], s_lo, s_hi, a0, a1, a2, a3);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4& xv = xb[nt][s >> 1];
          const uint32_t bb0 = (s & 1) ? xv.z : xv.x;
          const uint32_t bb1 = (s & 1) ? xv.w : xv.y;
          mma_bf16(acc[(i * 4 + s) % kSets][nt], a0, a1, a2, a3, bb0, bb1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[stage]);
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }
#pragma unroll
  for (int a = 1; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[0][nt][i] += acc[a][nt][i];

  // Keep token 8 nt + 2 t + kh (rows g and g + 8), hand the other token to the partner warp.
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
    xch[(warp * kNTm + nt) * 32 + lane] =
        kh ? make_float2(acc[0][nt][0], acc[0][nt][2]) : make_float2(acc[0][nt][1], acc[0][nt][3]);
  pair_sync(r);
  float lo[NT], hi[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const float2 o = xch[((warp ^ 4) * kNTm + nt) * 32 + lane];
    lo[nt] = (kh ? acc[0][nt][1] : acc[0][nt][0]) + o.x;
    hi[nt] = (kh ? acc[0][nt][3] : acc[0][nt][2]) + o.y;
  }
  const int* lst = fs.lst[e];
  if (kMode == 1) {
    const int j = 32 * ht + 8 * r + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t + kh;
      if (tok < cnt)
        p.inter[static_cast<int64_t>(lst[tok]) * kK + j] = __float2bfloat16(silu_f(lo[nt] * gsc) * (hi[nt] * gsc));
    }
    signal_item<kNTok>(fs, nsig, warp, lane, 32 + e);
  } else {
    const int n = 64 * ht + 16 * r + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t + kh;
      const float y0 = lo[nt] * gsc, y1 = hi[nt] * gsc;
      if (tok < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok]) * kK;
        yr[n] = y0;
        yr[n + 8] = y1;
      }
      float s0 = (y0 * w_lo) * (y0 * w_lo) + (y1 * w_hi) * (y1 * w_hi);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1)
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
      if (g == 0 && tok < cnt) p.ssp[static_cast<int64_t>(lst[tok]) * 256 + ht * 4 + r] = s0;
    }
    signal_item<kNTok>(fs, nsig, warp, lane, 1);
  }
}

// out[token, chunk of 512] = sum over local routes of w * rsqrt(mean(v^2) + eps) * v, v = y * (1 + w).
template <int kNTok>
SGL_DEVICE void fused_finalize(const FusedParams& p, FusedSmem<kNTok>& fs, int f, int n2_total, int warp, int lane) {
  const int tok = f / kFinChunks, chunk = f % kFinChunks;
  const int tid = threadIdx.x;
  if (tid == 0) {
    while (ld_acquire_gpu(&p.ctrl[1]) < n2_total)
      __nanosleep(64);
  }
  consumer_sync();
  {
    // warp k: the scale of route tok * 8 + k (fixed-order sum of its 256 partials).
    const int r = tok * 8 + warp;
    const int e = p.ids[r] - p.local_start;
    float scale = 0.f;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local)) {
      const float4* sp = reinterpret_cast<const float4*>(p.ssp + static_cast<int64_t>(r) * 256);
      const float4 u = __ldcg(sp + lane), v = __ldcg(sp + 32 + lane);
      float ss = (u.x + u.y) + (u.z + u.w) + ((v.x + v.y) + (v.z + v.w));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
      scale = p.topk_w[r] * rsqrtf(ss * (1.0f / 4096.0f) + p.eps);
    }
    if (lane == 0) fs.rs[warp] = scale;
  }
  consumer_sync();
  const int col = chunk * 512 + 2 * tid;
  const float2 nw = *reinterpret_cast<const float2*>(p.pw1 + col);
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float sc = fs.rs[k];
    if (sc != 0.f) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(p.y + static_cast<int64_t>(tok * 8 + k) * kK + col));
      a0 = fmaf(sc, v.x * nw.x, a0);
      a1 = fmaf(sc, v.y * nw.y, a1);
    }
  }
  *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<int64_t>(tok) * kK + col) = __floats2bfloat162_rn(a0, a1);
  consumer_sync();  // fs.rs is reused by the next finalize item
}

template <int kNTok, int kStages, int kMinBlocks, int kHT>
__global__ void __launch_bounds__(kSThreads, kMinBlocks) moe_fused_kernel(const __grid_constant__ FusedParams p) {
  constexpr int kNT = kNTok / 8;
  // kHT: 0 = full 128-row items, 1 = all items are 64-row half tiles, 2 = only down items are.
  constexpr int kStageBytes = (kHT == 1 ? kHStage : kWStage) + kNTok * kXRowStride;
  constexpr int kG1Items = kHT == 1 ? 2 * kG1Tiles : kG1Tiles;
  constexpr int kG2Items = kHT ? 2 * kG2Tiles : kG2Tiles;
  constexpr int kG1Shift = kHT == 1 ? 7 : 6;
  constexpr int kG2Shift = kHT ? 6 : 5;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint64_t* empty = full + kStages;
  FusedSmem<kNTok>& fs = *reinterpret_cast<FusedSmem<kNTok>*>(empty + kStages);
  // half tiles: [8 warps][kNT][32 lanes] partial sums handed to the partner warp (16-byte aligned)
  float2* xch = reinterpret_cast<float2*>((reinterpret_cast<uintptr_t>(&fs + 1) + 15) & ~static_cast<uintptr_t>(15));
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;

  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], kFCW);
    }
    for (int s = 0; s < kSigRing; ++s) {
      mbar_init(&fs.sdone[s], kFCW);
      mbar_init(&fs.sfree[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 32) fs.cnt[tid] = 0;
  __syncthreads();
  // Routing: per local expert, the routes (token * 8 + slot) that go to it. The order inside a
  // list differs between CTAs, but every buffer is indexed by route, so only the set matters.
  const int n_routes = p.m * 8;
  for (int r = tid; r < n_routes; r += kSThreads) {
    const int e = p.ids[r] - p.local_start;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local)) {
      const int s = atomicAdd(&fs.cnt[e], 1);
      fs.lst[e][s] = r;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int c = fs.cnt[lane];
    const unsigned mask = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) fs.act[__popc(mask & ((1u << lane) - 1u))] = lane;
    if (lane == 0) fs.n_act = __popc(mask);
  }
  __syncthreads();
  const int n_act = fs.n_act;
  const int n1 = n_act * kG1Items;
  const int n12 = n1 + n_act * kG2Items;
  const int total = n12 + p.m * kFinChunks;

  if (warp == kFCW + 1) {
    // ---------------- signal warp ----------------
    for (int k = 0;; ++k) {
      const int slot = k & (kSigRing - 1);
      mbar_wait(&fs.sdone[slot], (k / kSigRing) & 1);
      const int x = fs.sig[slot];
      if (x < 0) break;
      if (lane == 0) red_release_gpu(&p.ctrl[x], kFCW);
      __syncwarp();
      if (lane == 0) mbar_arrive(&fs.sfree[slot]);
    }
  } else if (warp == kFCW) {
    // ---------------- producer warp ----------------
    const uint64_t pol = policy_evict_first();
    int stage = 0;
    uint32_t phase = 0;
    int next = 0;
    if (lane == 0) next = atomicAdd(&p.ctrl[0], 1);
    while (true) {
      const int item = __shfl_sync(0xffffffffu, next, 0);
      if (item >= n12) {
        mbar_wait(&empty[stage], phase ^ 1);
        if (lane == 0) {
          fs.hdr[stage] = item < total ? item : -1;
          mbar_arrive(&full[stage]);
        }
        __syncwarp();
        // A finalize item: claim the next item only once the consumers have finished this one, so
        // early CTAs do not collect several finalize items that they would then run one by one.
        if (item < total) mbar_wait(&empty[stage], phase);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
        if (item >= total) break;
        if (lane == 0) next = atomicAdd(&p.ctrl[0], 1);
        continue;
      }
      const bool g1 = item < n1;
      const int a = g1 ? (item >> kG1Shift) : ((item - n1) >> kG2Shift);
      const int sub = g1 ? (item & (kG1Items - 1)) : ((item - n1) & (kG2Items - 1));
      const bool half_item = g1 ? (kHT == 1) : (kHT != 0);
      const int tile = half_item ? (sub >> 1) : sub;
      const int half = half_item ? (sub & 1) : 0;
      const int e = fs.act[a];
      const int cnt = fs.cnt[e];
      const int route = lane < cnt ? fs.lst[e][lane] : 0;
      const __nv_bfloat16* arow =
          g1 ? p.x + static_cast<int64_t>(route >> 3) * kK : p.inter + static_cast<int64_t>(route) * kK;
      const uint8_t* wsrc =
          (g1 ? p.w13 + e * p.w13_stride : p.w2 + e * p.w2_stride) + static_cast<int64_t>(tile) * 16 * kWStage;
      if (!g1) {
        if (lane == 0) {
          while (ld_acquire_gpu(&p.ctrl[32 + e]) < kG1Items * kFCW)
            __nanosleep(32);
        }
        __syncwarp();
        (void)ld_acquire_gpu(&p.ctrl[32 + e]);
        fence_proxy_async_global();
      }
      const int wbytes = half_item ? kHStage : kWStage;
      const uint32_t tx = wbytes + cnt * kXRowBytes;
      for (int c = 0; c < 16; ++c) {
        // Claim the next item a few stages early so the atomic's round trip is hidden.
        if (c == 16 - kClaimAhead && lane == 0) next = atomicAdd(&p.ctrl[0], 1);
        mbar_wait(&empty[stage], phase ^ 1);
        uint8_t* sbuf = smem + stage * kStageBytes;
        if (lane == 0) {
          fs.hdr[stage] = item;
          mbar_arrive_expect_tx(&full[stage], tx);
          const uint8_t* blk = wsrc + static_cast<int64_t>(c) * kWStage;
          if (half_item) {
            bulk_g2s_hint(sbuf, blk + half * kHWBytes, kHWBytes, &full[stage], pol);
            bulk_g2s_hint(sbuf + kHWBytes, blk + kWBytes + half * (kSBytes / 2), kSBytes / 2, &full[stage], pol);
          } else {
            bulk_g2s_hint(sbuf, blk, kWStage, &full[stage], pol);
          }
        }
        __syncwarp();
        if (lane < cnt) bulk_g2s(sbuf + wbytes + lane * kXRowStride, arow + c * kKC, kXRowBytes, &full[stage]);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
      }
    }
  } else {
    // ---------------- consumer warps ----------------
    int stage = 0;
    uint32_t phase = 0;
    int nsig = 0;
    while (true) {
      mbar_wait(&full[stage], phase);
      const int item = fs.hdr[stage];
      if (item < 0) {
        signal_item<kNTok>(fs, nsig, warp, lane, -1);
        break;
      }
      if (item >= n12) {
        fused_finalize<kNTok>(p, fs, item - n12, n_act * kG2Items * kFCW, warp, lane);
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[stage]);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
        continue;
      }
      const bool g1 = item < n1;
      const int a = g1 ? (item >> kG1Shift) : ((item - n1) >> kG2Shift);
      const int tile = g1 ? (item & (kG1Items - 1)) : ((item - n1) & (kG2Items - 1));
      const int e = fs.act[a];
      const int cnt = fs.cnt[e];
      const int ntiles = (cnt + 7) >> 3;
#define HT_TILE(MODE, N)                               \
  fused_tile_ht<MODE, N, kNTok, kStages, kStageBytes>( \
      p, smem, full, empty, fs, xch, stage, phase, warp, lane, e, tile, cnt, nsig)
      if (kHT == 1 && g1) {
        if (ntiles <= 1)
          HT_TILE(1, 1);
        else if (kNT >= 2 && ntiles == 2)
          HT_TILE(1, (kNT >= 2 ? 2 : 1));
        else if (kNT >= 3 && ntiles == 3)
          HT_TILE(1, (kNT >= 3 ? 3 : 1));
        else
          HT_TILE(1, kNT);
        continue;
      }
      if (kHT != 0 && !g1) {
        if (ntiles <= 1)
          HT_TILE(2, 1);
        else if (kNT >= 2 && ntiles == 2)
          HT_TILE(2, (kNT >= 2 ? 2 : 1));
        else if (kNT >= 3 && ntiles == 3)
          HT_TILE(2, (kNT >= 3 ? 3 : 1));
        else
          HT_TILE(2, kNT);
        continue;
      }
#undef HT_TILE
      if (g1) {
        if (ntiles <= 1) {
          fused_tile<1, 1, kNTok, kStages>(p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else if (kNT >= 2 && ntiles == 2) {
          fused_tile<1, (kNT >= 2 ? 2 : 1), kNTok, kStages>(
              p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else if (kNT >= 3 && ntiles == 3) {
          fused_tile<1, (kNT >= 3 ? 3 : 1), kNTok, kStages>(
              p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else {
          fused_tile<1, kNT, kNTok, kStages>(p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        }
      } else {
        if (ntiles <= 1) {
          fused_tile<2, 1, kNTok, kStages>(p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else if (kNT >= 2 && ntiles == 2) {
          fused_tile<2, (kNT >= 2 ? 2 : 1), kNTok, kStages>(
              p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else if (kNT >= 3 && ntiles == 3) {
          fused_tile<2, (kNT >= 3 ? 3 : 1), kNTok, kStages>(
              p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        } else {
          fused_tile<2, kNT, kNTok, kStages>(p, smem, full, empty, fs, stage, phase, warp, lane, e, tile, cnt, nsig);
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int prev = atomicAdd(&p.ctrl[2], 1);
    if (prev == static_cast<int>(gridDim.x) - 1) {
      p.ctrl[0] = 0;
      p.ctrl[1] = 0;
      for (int e = 0; e < 32; ++e)
        p.ctrl[32 + e] = 0;
      __threadfence();
      p.ctrl[2] = 0;
    }
  }
}

// ---- Larger batches (M > 32): like the small-batch kernel, but an expert may receive more routes than one token
// group holds, so routing builds a deterministic CSR list (routes sorted by token within each expert, identical in
// every CTA) and splits each expert's routes into balanced groups of at most kNTok. Gate/up and down items are
// (group, tile); each expert's weights are streamed once per group. Finalize items are whole tokens.
// ---- wgmma (sm_90a): A = dequantized weights from registers (same per-warp fragment layout as
// mma.sync m16n8k16), B = token image in shared memory, no-swizzle K-major canonical layout:
// 8 tokens x 8 K values per 128-byte core matrix, core (k chunk kc, token group ni) at
// (kc * NG + ni) * 128, so LBO (next K chunk) = NG * 128 and SBO (next 8 tokens) = 128.
SGL_DEVICE uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3FFF) | (static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32);
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
// Keeps registers allocated (and ordered) around asynchronous wgmma reads/writes.
SGL_DEVICE void wg_pin2(uint32_t (&a)[2][4], uint64_t (&d)[2]) {
  asm volatile(""
               : "+r"(a[0][0]),
                 "+r"(a[0][1]),
                 "+r"(a[0][2]),
                 "+r"(a[0][3]),
                 "+r"(a[1][0]),
                 "+r"(a[1][1]),
                 "+r"(a[1][2]),
                 "+r"(a[1][3]),
                 "+l"(d[0]),
                 "+l"(d[1])::"memory");
}
template <int NA>
SGL_DEVICE void wg_pin_acc(float (&d)[NA]) {
#pragma unroll
  for (int i = 0; i < NA; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}
// clang-format off
// wgmma.mma_async m64n{8 NT}k16: D[64, 8 NT] (f32) += A[64, 16] (bf16, registers) x B[16, 8 NT] (bf16, shared-memory
// descriptor). One specialization per supported token-tile count; the operand lists differ only in their length.
template <int NT>
struct WgMma;

template <>
struct WgMma<3> {
  static SGL_DEVICE void run(float (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct WgMma<4> {
  static SGL_DEVICE void run(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
        "{%16, %17, %18, %19}, %20, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct WgMma<5> {
  static SGL_DEVICE void run(float (&d)[20], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, "
        "{%20, %21, %22, %23}, %24, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct WgMma<6> {
  static SGL_DEVICE void run(float (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
        "%20, %21, %22, %23}, "
        "{%24, %25, %26, %27}, %28, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
          "+f"(d[22]), "+f"(d[23])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct WgMma<7> {
  static SGL_DEVICE void run(float (&d)[28], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
        "%20, %21, %22, %23, %24, %25, %26, %27}, "
        "{%28, %29, %30, %31}, %32, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
          "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct WgMma<8> {
  static SGL_DEVICE void run(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
        "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, 1, 1, 1, 0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
          "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
          "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
// clang-format on

// The repacked weights permute K inside each 256-wide stage: in k-step (q, s) thread t holds the
// physical K values 64 q + 16 t + 4 s + {0, 1} (logical k 2t, 2t+1) and + {2, 3} (logical k 2t+8,
// 2t+9). The token image uses the same permutation: physical K offset kk of a stage lives in core
// matrix kc = 2 (4 q + s) + (kk >> 1 & 1) at element 2 t + (kk & 1).
SGL_DEVICE int img_kc(int kk) {
  return 2 * (4 * (kk >> 6) + ((kk >> 2) & 3)) + ((kk >> 1) & 1);
}
SGL_DEVICE int img_e8(int kk) {
  return 2 * ((kk >> 4) & 3) + (kk & 1);
}

namespace big {

struct FusedParams {
  const uint8_t* w13;
  const uint8_t* w2;
  int64_t w13_stride;
  int64_t w2_stride;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* x;  // [M, 4096]
  const int* ids;          // [M * 8]
  const float* topk_w;     // [M * 8]
  const float* pw1;        // [4096], 1 + post-norm weight
  __nv_bfloat16* inter;    // [M * 8, 4096], row = route
  float* y;                // [M * 8, 4096], row = route
  float* ssp;              // [M * 8, 256], per (down tile, warp) partial sums of squares
  __nv_bfloat16* out;      // [M, 4096]
  int* ctrl;      // [0] work counter, [1] down warp-tiles done, [2] exited CTAs, [3] CTAs done with x images, [32 + e]
                  // gate/up warp-tiles done
  // [group][16 stages][kNTok / 8 * 4096]: x of each group, in the wgmma token-image layout for wgmma groups and as
  // rows of kXRowStride bytes for mma.sync groups, so every stage loads its activations with one bulk copy
  uint8_t* ximg;
  uint8_t* iimg;  // same layouts for the intermediate (written by the gate/up epilogue)
  int m;
  int local_start;
  int num_local;  // [1, 32]
  float eps;
};

constexpr int kG1Tiles = 64;
constexpr int kG2Tiles = 32;
constexpr int kFCW = kConsumerWarps;
constexpr int kFThreads = kThreads + 32;  // 8 consumer warps, the producer warp, the signal warp
constexpr int kSigRing = 4;

// End-of-item release-increments are handed from the consumer warps to the signal warp: a
// consumer warp's global stores are ordered (syncwarp, mbarrier arrive = release.cta) before the
// signal warp's wait (acquire.cta), and its gpu-scope release is cumulative, so a reader that
// acquires the counter sees them; the consumer warps never stall in MEMBAR.GPU.
struct SigRing {
  uint64_t sdone[kSigRing];  // 8 consumer-warp arrivals per signal
  uint64_t sfree[kSigRing];  // the signal warp's arrival once it has sent the signal
  int sig[kSigRing];         // counter index (-1: stop)
  int nsig[8];               // signals sent so far, per consumer warp
};
SGL_DEVICE SigRing& sig_ring() {
  __shared__ SigRing r;
  return r;
}
SGL_DEVICE void signal_item(int warp, int lane, int x) {
  SigRing& r = sig_ring();
  __syncwarp();
  if (lane == 0) {
    const int n = r.nsig[warp];
    const int slot = n & (kSigRing - 1);
    mbar_wait(&r.sfree[slot], ((n / kSigRing) & 1) ^ 1);
    if (warp == 0) r.sig[slot] = x;
    mbar_arrive(&r.sdone[slot]);
    r.nsig[warp] = n + 1;
  }
  __syncwarp();
}
constexpr int kMaxTokens = 2048;  // int16 route ids and the shared-memory routing tables
constexpr int kWgMin = 3;         // groups with at least this many 8-token tiles use wgmma

struct FusedSmem {
  int hdr[16];
  int cnt[32];   // routes per local expert
  int off[32];   // first CSR position of each expert's routes
  int ngrp[32];  // token groups per expert
  int n_grp;
  float rs[8];
};

// The shared-memory tail behind FusedSmem is sized by m: per-expert token bitmasks [32][W], the
// token groups (expert, first CSR position, count) and the CSR route list [8m] (int16).
__host__ __device__ constexpr int fused_gmax(int m, int ntok) {
  return 32 + (8 * m + ntok - 1) / ntok;
}
__host__ __device__ constexpr int fused_tail_bytes(int m, int ntok) {
  return 4 * (32 * ((m + 31) / 32) + 3 * fused_gmax(m, ntok)) + 2 * 8 * m;
}

// Consumer side of one gate/up (kMode 1) or down (kMode 2) tile of one token group: 16 K stages
// of 256. Each warp signals its own completion (fence + atomic), so the epilogue has no CTA barrier.
template <int kMode, int NT, int kNTok, int kStages>
SGL_DEVICE void fused_tile(
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int gi,
    int tile,
    int cnt,
    const int16_t* lst) {
  constexpr int kStageBytes = kWStage + kNTok * kXRowStride;
  constexpr int kSets = NT >= 4 ? 1 : (NT >= 2 ? 2 : 4);
  const int g = lane >> 2, t = lane & 3;
  // Epilogue operands, loaded before the main loop so their latency is hidden.
  const float gsc = (kMode == 1) ? p.gs13[e] : p.gs2[e];
  float w_lo = 0.f, w_hi = 0.f;
  if (kMode == 2) {
    w_lo = p.pw1[128 * tile + 16 * warp + g];
    w_hi = p.pw1[128 * tile + 16 * warp + g + 8];
  }
  float acc[kSets][NT][4];
#pragma unroll
  for (int a = 0; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      acc[a][nt][0] = acc[a][nt][1] = acc[a][nt][2] = acc[a][nt][3] = 0.f;

#pragma unroll 1
  for (int c = 0; c < 16; ++c) {
    mbar_wait(&full[stage], phase);
    const uint8_t* sbuf = smem + stage * kStageBytes;
    const uint4* wp = reinterpret_cast<const uint4*>(sbuf + warp * 2048 + lane * 16);
    uint4 wq[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      wq[q] = wp[q * 32];
    const uint2 sc = *reinterpret_cast<const uint2*>(sbuf + kWBytes + warp * 256 + lane * 8);
    const uint8_t* xs = sbuf + kWStage + g * kXRowStride + t * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t sw = (q < 2) ? sc.x : sc.y;
      const uint32_t b0 = (q & 1) * 2;
      const uint32_t s_lo = scale_pair(sw, 0x4040u | (b0 * 0x101u));
      const uint32_t s_hi = scale_pair(sw, 0x4040u | ((b0 + 1) * 0x101u));
      uint4 xb[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint4* xp = reinterpret_cast<const uint4*>(xs + nt * 8 * kXRowStride + q * 128);
        xb[nt][0] = xp[0];
        xb[nt][1] = xp[1];
      }
      const uint32_t ws[4] = {wq[q].x, wq[q].y, wq[q].z, wq[q].w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a0, a1, a2, a3;
        dequant_word(ws[s], s_lo, s_hi, a0, a1, a2, a3);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4& xv = xb[nt][s >> 1];
          const uint32_t bb0 = (s & 1) ? xv.z : xv.x;
          const uint32_t bb1 = (s & 1) ? xv.w : xv.y;
          mma_bf16(acc[(q * 4 + s) % kSets][nt], a0, a1, a2, a3, bb0, bb1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[stage]);
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }
#pragma unroll
  for (int a = 1; a < kSets; ++a)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[0][nt][i] += acc[a][nt][i];

  if (kMode == 1) {
    // The intermediate goes straight into the down items' row image: [K chunk][position][kXRowStride].
    const int j = 64 * tile + 8 * warp + g;
    constexpr int kImgStage = (kNTok / 8) * 4096;
    __nv_bfloat16* rimg = reinterpret_cast<__nv_bfloat16*>(
        p.iimg + (static_cast<int64_t>(gi) * 16 + (j >> 8)) * kImgStage) + (j & 255);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t;
      if (tok < cnt) {
        const float gate = acc[0][nt][0] * gsc, up = acc[0][nt][2] * gsc;
        rimg[tok * (kXRowStride / 2)] = __float2bfloat16(silu_f(gate) * up);
      }
      if (tok + 1 < cnt) {
        const float gate = acc[0][nt][1] * gsc, up = acc[0][nt][3] * gsc;
        rimg[(tok + 1) * (kXRowStride / 2)] = __float2bfloat16(silu_f(gate) * up);
      }
    }
    signal_item(warp, lane, 32 + e);
  } else {
    const int n = 128 * tile + 16 * warp + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t;
      const float y0 = acc[0][nt][0] * gsc, y1 = acc[0][nt][1] * gsc;
      const float y2 = acc[0][nt][2] * gsc, y3 = acc[0][nt][3] * gsc;
      if (tok < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok]) * kK;
        yr[n] = y0;
        yr[n + 8] = y2;
      }
      if (tok + 1 < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok + 1]) * kK;
        yr[n] = y1;
        yr[n + 8] = y3;
      }
      float s0 = (y0 * w_lo) * (y0 * w_lo) + (y2 * w_hi) * (y2 * w_hi);
      float s1 = (y1 * w_lo) * (y1 * w_lo) + (y3 * w_hi) * (y3 * w_hi);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
      }
      if (g == 0) {
        if (tok < cnt) p.ssp[static_cast<int64_t>(lst[tok]) * 256 + tile * 8 + warp] = s0;
        if (tok + 1 < cnt) p.ssp[static_cast<int64_t>(lst[tok + 1]) * 256 + tile * 8 + warp] = s1;
      }
    }
    signal_item(warp, lane, 1);
  }
}

// wgmma variant of fused_tile for groups with >= kWgMin token tiles: each warpgroup (warps 0-3,
// 4-7) issues m64nNk16 with its 4 warps' dequantized fragments; A registers are double
// buffered per 4-k-step batch. Down-projection epilogue as in fused_tile; the gate/up epilogue
// writes the intermediate straight into the token-image layout of the down items.
template <int kMode, int NT, int kNTok, int kStages>
SGL_DEVICE void wg_tile(
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int gi,
    int tile,
    int cnt,
    const int16_t* lst) {
  constexpr int kStageBytes = kWStage + kNTok * kXRowStride;
  constexpr int kImgStage = (kNTok / 8) * 4096;
  const int g = lane >> 2, t = lane & 3;
  const float gsc = (kMode == 1) ? p.gs13[e] : p.gs2[e];
  float w_lo = 0.f, w_hi = 0.f;
  if (kMode == 2) {
    w_lo = p.pw1[128 * tile + 16 * warp + g];
    w_hi = p.pw1[128 * tile + 16 * warp + g + 8];
  }
  float acc[4 * NT];
#pragma unroll
  for (int i = 0; i < 4 * NT; ++i)
    acc[i] = 0.f;
  const uint32_t sbase = smem_u32(smem);
  // A fragments double-buffered per 2-k-step batch; the queue is drained at the end of each stage,
  // so no wgmma is in flight across the loop back-edge and the pipeline fits the 96-register cap
  // (otherwise ptxas serializes every wgmma: C7513 / C7512).
#pragma unroll 1
  for (int c = 0; c < 16; ++c) {
    mbar_wait(&full[stage], phase);
    const uint8_t* sbuf = smem + stage * kStageBytes;
    const uint4* wp = reinterpret_cast<const uint4*>(sbuf + warp * 2048 + lane * 16);
    const uint2 sc = *reinterpret_cast<const uint2*>(sbuf + kWBytes + warp * 256 + lane * 8);
    const uint32_t img = sbase + stage * kStageBytes + kWStage;
    // Descriptor of the stage's token image; the k-steps add their offset to the 14-bit address field, which
    // cannot carry out because shared-memory addresses stay below 256 KB.
    const uint64_t d0 = wg_desc(img, NT * 128, 128);
    uint32_t a[2][2][4];
    wg_pin_acc(acc);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 w4 = wp[q * 32];
      const uint32_t sw = (q < 2) ? sc.x : sc.y;
      const uint32_t b0 = (q & 1) * 2;
      const uint32_t s_lo = scale_pair(sw, 0x4040u | (b0 * 0x101u));
      const uint32_t s_hi = scale_pair(sw, 0x4040u | ((b0 + 1) * 0x101u));
      const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t (&ab)[2][4] = a[h];
        if (q > 0) wg_wait<1>();  // the batch that last used ab (two batches back) is complete
        dequant_word(ws[2 * h], s_lo, s_hi, ab[0][0], ab[0][1], ab[0][2], ab[0][3]);
        dequant_word(ws[2 * h + 1], s_lo, s_hi, ab[1][0], ab[1][1], ab[1][2], ab[1][3]);
        uint64_t dsc[2];
        dsc[0] = d0 + static_cast<uint64_t>(((4 * q + 2 * h) * 2 * NT * 128) >> 4);
        dsc[1] = d0 + static_cast<uint64_t>(((4 * q + 2 * h + 1) * 2 * NT * 128) >> 4);
        wg_pin2(ab, dsc);
        wg_fence();
        WgMma<NT>::run(acc, ab[0], dsc[0]);
        WgMma<NT>::run(acc, ab[1], dsc[1]);
        wg_commit();
      }
    }
    wg_wait<0>();
    wg_pin_acc(acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[stage]);
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }

  if (kMode == 1) {
    const int j = 64 * tile + 8 * warp + g;  // intermediate index = K of the down projection
    uint8_t* img = p.iimg + (static_cast<int64_t>(gi) * 16 + (j >> 8)) * kImgStage;
    const int kk = j & 255;
    const int off = img_kc(kk) * NT * 128 + img_e8(kk) * 2;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * nt + 2 * t + h;
        if (tok < cnt) {
          const float gate = acc[4 * nt + h] * gsc, up = acc[4 * nt + 2 + h] * gsc;
          *reinterpret_cast<__nv_bfloat16*>(img + off + nt * 128 + (tok & 7) * 16) =
              __float2bfloat16(silu_f(gate) * up);
        }
      }
    }
    signal_item(warp, lane, 32 + e);
  } else {
    const int n = 128 * tile + 16 * warp + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = 8 * nt + 2 * t;
      const float y0 = acc[4 * nt + 0] * gsc, y1 = acc[4 * nt + 1] * gsc;
      const float y2 = acc[4 * nt + 2] * gsc, y3 = acc[4 * nt + 3] * gsc;
      if (tok < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok]) * kK;
        yr[n] = y0;
        yr[n + 8] = y2;
      }
      if (tok + 1 < cnt) {
        float* yr = p.y + static_cast<int64_t>(lst[tok + 1]) * kK;
        yr[n] = y1;
        yr[n + 8] = y3;
      }
      float s0 = (y0 * w_lo) * (y0 * w_lo) + (y2 * w_hi) * (y2 * w_hi);
      float s1 = (y1 * w_lo) * (y1 * w_lo) + (y3 * w_hi) * (y3 * w_hi);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
      }
      if (g == 0) {
        if (tok < cnt) p.ssp[static_cast<int64_t>(lst[tok]) * 256 + tile * 8 + warp] = s0;
        if (tok + 1 < cnt) p.ssp[static_cast<int64_t>(lst[tok + 1]) * 256 + tile * 8 + warp] = s1;
      }
    }
    signal_item(warp, lane, 1);
  }
}

template <int kMode, int N, int kNTok, int kStages>
SGL_DEVICE void wg_tile_dispatch(
    int ntiles,
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int gi,
    int tile,
    int cnt,
    const int16_t* lst) {
  if constexpr (N > kWgMin) {
    if (ntiles < N) {
      wg_tile_dispatch<kMode, N - 1, kNTok, kStages>(
          ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst);
      return;
    }
  }
  wg_tile<kMode, N, kNTok, kStages>(p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst);
}

// Picks the instantiation with exactly ceil(cnt / 8) token tiles, so the MMA loops carry no predicates.
template <int kMode, int N, int kNTok, int kStages>
SGL_DEVICE void fused_tile_dispatch(
    int ntiles,
    const FusedParams& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& stage,
    uint32_t& phase,
    int warp,
    int lane,
    int e,
    int gi,
    int tile,
    int cnt,
    const int16_t* lst) {
  if constexpr (N > 1) {
    if (ntiles < N) {
      fused_tile_dispatch<kMode, N - 1, kNTok, kStages>(
          ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst);
      return;
    }
  }
  fused_tile<kMode, N, kNTok, kStages>(p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst);
}

template <int kVec>
SGL_DEVICE void ld_vec(const float* src, float* dst, bool cg) {
  if constexpr (kVec == 4) {
    const float4 v = cg ? __ldcg(reinterpret_cast<const float4*>(src)) : *reinterpret_cast<const float4*>(src);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else {
    const float2 v = cg ? __ldcg(reinterpret_cast<const float2*>(src)) : *reinterpret_cast<const float2*>(src);
    dst[0] = v.x;
    dst[1] = v.y;
  }
}

// out[token, chunk] = sum over local routes of w * rsqrt(mean(v^2) + eps) * v, v = y * (1 + w).
// kFin chunks per token; each consumer thread handles 4096 / kFin / 256 columns.
template <int kFin>
SGL_DEVICE void fused_finalize(const FusedParams& p, FusedSmem& fs, int f, int n2_total, int warp, int lane) {
  constexpr int kCols = 4096 / kFin;
  constexpr int kPer = kCols / 256;
  constexpr int kVec = kPer >= 4 ? 4 : kPer;
  constexpr int kIt = kPer / kVec;
  const int tok = f / kFin, chunk = f % kFin;
  const int tid = threadIdx.x;
  if (tid == 0) {
    while (ld_acquire_gpu(&p.ctrl[1]) < n2_total)
      __nanosleep(64);
  }
  consumer_sync();
  {
    // warp k: the scale of route tok * 8 + k (fixed-order sum of its 256 partials).
    const int r = tok * 8 + warp;
    const int e = p.ids[r] - p.local_start;
    float scale = 0.f;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local)) {
      const float4* sp = reinterpret_cast<const float4*>(p.ssp + static_cast<int64_t>(r) * 256);
      const float4 u = __ldcg(sp + lane), v = __ldcg(sp + 32 + lane);
      float ss = (u.x + u.y) + (u.z + u.w) + ((v.x + v.y) + (v.z + v.w));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
      scale = p.topk_w[r] * rsqrtf(ss * (1.0f / 4096.0f) + p.eps);
    }
    if (lane == 0) fs.rs[warp] = scale;
  }
  consumer_sync();
  float nw[kPer], acc[kPer];
#pragma unroll
  for (int i = 0; i < kIt; ++i)
    ld_vec<kVec>(p.pw1 + chunk * kCols + kVec * tid + 256 * kVec * i, nw + kVec * i, false);
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float sc = fs.rs[k];
    if (sc != 0.f) {
      const float* yr = p.y + static_cast<int64_t>(tok * 8 + k) * kK + chunk * kCols + kVec * tid;
      float v[kPer];
#pragma unroll
      for (int i = 0; i < kIt; ++i)
        ld_vec<kVec>(yr + 256 * kVec * i, v + kVec * i, true);
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        acc[i] = fmaf(sc, v[i] * nw[i], acc[i]);
    }
  }
  __nv_bfloat16* orow = p.out + static_cast<int64_t>(tok) * kK + chunk * kCols + kVec * tid;
#pragma unroll
  for (int i = 0; i < kIt; ++i) {
    if constexpr (kVec == 4) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(acc[4 * i + 0], acc[4 * i + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]);
      uint2 st;
      st.x = *reinterpret_cast<uint32_t*>(&lo);
      st.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(orow + 256 * kVec * i) = st;
    } else {
      *reinterpret_cast<__nv_bfloat162*>(orow + 256 * kVec * i) = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    }
  }
  consumer_sync();  // fs.rs is reused by the next finalize item
}

template <int kNTok, int kStages, int kMinBlocks, int kFin>
__global__ void __launch_bounds__(kFThreads, kMinBlocks) moe_fused_kernel(const __grid_constant__ FusedParams p) {
  constexpr int kNT = kNTok / 8;
  constexpr int kStageBytes = kWStage + kNTok * kXRowStride;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes);
  uint64_t* empty = full + kStages;
  FusedSmem& fs = *reinterpret_cast<FusedSmem*>(empty + kStages);
  const int W = (p.m + 31) >> 5;
  const int gmax = fused_gmax(p.m, kNTok);
  uint32_t* mask = reinterpret_cast<uint32_t*>(&fs + 1);
  int* grp_e = reinterpret_cast<int*>(mask + 32 * W);
  int* grp_beg = grp_e + gmax;
  int* grp_cnt = grp_beg + gmax;
  int16_t* lst = reinterpret_cast<int16_t*>(grp_cnt + gmax);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;

  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], kFCW);
    }
    SigRing& sr = sig_ring();
    for (int s = 0; s < kSigRing; ++s) {
      mbar_init(&sr.sdone[s], kFCW);
      mbar_init(&sr.sfree[s], 1);
    }
    for (int w = 0; w < 8; ++w)
      sr.nsig[w] = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 32 * W; i += kFThreads)
    mask[i] = 0u;
  __syncthreads();
  // Routing, identical in every CTA: per local expert a bitmask of its tokens, then the routes
  // (token * 8 + slot) in CSR order, sorted by token within each expert.
  const int n_routes = p.m * 8;
  for (int r = tid; r < n_routes; r += kFThreads) {
    const int e = p.ids[r] - p.local_start;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local)) {
      const int t = r >> 3;
      atomicOr(&mask[e * W + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < W; ++w)
      c += __popc(mask[lane * W + w]);
    const int ng = (c + kNTok - 1) / kNTok;
    int ci = c, gi = ng;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ci, o);
      const int b = __shfl_up_sync(0xffffffffu, gi, o);
      if (lane >= o) {
        ci += a;
        gi += b;
      }
    }
    const int off = ci - c, g0 = gi - ng;
    fs.cnt[lane] = c;
    fs.off[lane] = off;
    fs.ngrp[lane] = ng;
    for (int j = 0; j < ng; ++j) {  // balanced split of the expert's routes into ng groups
      const int b = (j * c) / ng, en = ((j + 1) * c) / ng;
      grp_e[g0 + j] = lane;
      grp_beg[g0 + j] = off + b;
      grp_cnt[g0 + j] = en - b;
    }
    if (lane == 31) fs.n_grp = gi;
  }
  __syncthreads();
  for (int r = tid; r < n_routes; r += kFThreads) {
    const int e = p.ids[r] - p.local_start;
    if (static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local)) {
      const int t = r >> 3, wi = t >> 5;
      const uint32_t* me = mask + e * W;
      int rank = __popc(me[wi] & ((1u << (t & 31)) - 1u));
      for (int w = 0; w < wi; ++w)
        rank += __popc(me[w]);
      lst[fs.off[e] + rank] = static_cast<int16_t>(r);
    }
  }
  __syncthreads();
  const int n_grp = fs.n_grp;
  const int n1 = n_grp * kG1Tiles;
  const int n12 = n1 + n_grp * kG2Tiles;
  const int total = n12 + p.m * kFin;
  constexpr int kImgStage = (kNTok / 8) * 4096;
  // x of the wgmma groups in the token-image layout; route j of those groups goes to CTA j mod grid.
  {
    int j0 = 0;
    const int G = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
    for (int gi = 0; gi < n_grp; ++gi) {
      const int cnt = grp_cnt[gi];
      const int ng = (cnt + 7) >> 3, beg = grp_beg[gi];
      uint8_t* img = p.ximg + static_cast<int64_t>(gi) * 16 * kImgStage;
      if (cnt <= 8 * (kWgMin - 1)) {  // mma.sync groups: row image [K chunk][position][kXRowStride]
        for (int pos = ((b - j0) % G + G) % G; pos < cnt; pos += G) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(lst[beg + pos] >> 3) * kK);
          for (int u = tid; u < kK / 8; u += kFThreads)
            *reinterpret_cast<uint4*>(img + (u >> 5) * kImgStage + pos * kXRowStride + (u & 31) * 16) = __ldg(src + u);
        }
        j0 += cnt;
        continue;
      }
      for (int pos = ((b - j0) % G + G) % G; pos < cnt; pos += G) {
        const uint4* src = reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(lst[beg + pos] >> 3) * kK);
        for (int u = tid; u < kK / 8; u += kFThreads) {  // 8 consecutive K values -> 4 pairs
          const uint4 v = __ldg(src + u);
          const uint32_t w[4] = {v.x, v.y, v.z, v.w};
          uint8_t* st = img + (u >> 5) * kImgStage + (pos >> 3) * 128 + (pos & 7) * 16;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int kk = ((u & 31) << 3) + 2 * i;
            *reinterpret_cast<uint32_t*>(st + img_kc(kk) * ng * 128 + img_e8(kk) * 2) = w[i];
          }
        }
      }
      j0 += cnt;
    }
    __syncthreads();
    if (tid == 0) red_release_gpu(&p.ctrl[3], 1);
  }

  if (warp == kFCW + 1) {
    // ---------------- signal warp ----------------
    SigRing& sr = sig_ring();
    for (int k = 0;; ++k) {
      const int slot = k & (kSigRing - 1);
      mbar_wait(&sr.sdone[slot], (k / kSigRing) & 1);
      const int x = sr.sig[slot];
      if (x < 0) break;
      if (lane == 0) red_release_gpu(&p.ctrl[x], kFCW);
      __syncwarp();
      if (lane == 0) mbar_arrive(&sr.sfree[slot]);
    }
  } else if (warp == kFCW) {
    // ---------------- producer warp ----------------
    const uint64_t pol = policy_evict_first();
    int stage = 0;
    uint32_t phase = 0;
    bool ximg_ready = false;
    while (true) {
      int item = 0;
      if (lane == 0) item = atomicAdd(&p.ctrl[0], 1);
      item = __shfl_sync(0xffffffffu, item, 0);
      if (item >= n12) {
        mbar_wait(&empty[stage], phase ^ 1);
        if (lane == 0) {
          fs.hdr[stage] = item < total ? item : -1;
          mbar_arrive(&full[stage]);
        }
        __syncwarp();
        // A finalize item: claim the next item only once the consumers have finished this one.
        if (item < total) mbar_wait(&empty[stage], phase);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
        if (item >= total) break;
        continue;
      }
      const bool g1 = item < n1;
      const int gi = g1 ? (item >> 6) : ((item - n1) >> 5);
      const int tile = g1 ? (item & 63) : ((item - n1) & 31);
      const int e = grp_e[gi], beg = grp_beg[gi], cnt = grp_cnt[gi];
      const uint8_t* wsrc =
          (g1 ? p.w13 + e * p.w13_stride : p.w2 + e * p.w2_stride) + static_cast<int64_t>(tile) * 16 * kWStage;
      const int ng = (cnt + 7) >> 3;
      const bool wg = ng >= kWgMin;
      if (!g1) {
        const int need = fs.ngrp[e] * kG1Tiles * kFCW;
        if (lane == 0) {
          while (ld_acquire_gpu(&p.ctrl[32 + e]) < need)
            __nanosleep(32);
        }
        __syncwarp();
        (void)ld_acquire_gpu(&p.ctrl[32 + e]);
        fence_proxy_async_global();
      } else if (!ximg_ready) {
        if (lane == 0) {
          while (ld_acquire_gpu(&p.ctrl[3]) < static_cast<int>(gridDim.x))
            __nanosleep(32);
        }
        __syncwarp();
        (void)ld_acquire_gpu(&p.ctrl[3]);
        fence_proxy_async_global();
        ximg_ready = true;
      }
      const uint8_t* isrc = (g1 ? p.ximg : p.iimg) + static_cast<int64_t>(gi) * 16 * kImgStage;
      const uint32_t tx = kWStage + (wg ? ng * 4096 : cnt * kXRowStride);
      for (int c = 0; c < 16; ++c) {
        mbar_wait(&empty[stage], phase ^ 1);
        uint8_t* sbuf = smem + stage * kStageBytes;
        if (lane == 0) {
          fs.hdr[stage] = item;
          mbar_arrive_expect_tx(&full[stage], tx);
          bulk_g2s_hint(sbuf, wsrc + static_cast<int64_t>(c) * kWStage, kWStage, &full[stage], pol);
          bulk_g2s(sbuf + kWStage, isrc + c * kImgStage, wg ? ng * 4096 : cnt * kXRowStride, &full[stage]);
        }
        __syncwarp();
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
      }
    }
  } else {
    // ---------------- consumer warps ----------------
    int stage = 0;
    uint32_t phase = 0;
    while (true) {
      mbar_wait(&full[stage], phase);
      const int item = fs.hdr[stage];
      if (item < 0) {
        signal_item(warp, lane, -1);
        break;
      }
      if (item >= n12) {
        fused_finalize<kFin>(p, fs, item - n12, n_grp * kG2Tiles * kFCW, warp, lane);
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[stage]);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
        continue;
      }
      const bool g1 = item < n1;
      const int gi = g1 ? (item >> 6) : ((item - n1) >> 5);
      const int tile = g1 ? (item & 63) : ((item - n1) & 31);
      const int e = grp_e[gi], beg = grp_beg[gi], cnt = grp_cnt[gi];
      const int ntiles = (cnt + 7) >> 3;
      constexpr int kMma = kNT < kWgMin - 1 ? kNT : kWgMin - 1;  // mma.sync handles up to kWgMin - 1 tiles
      if (kNT >= kWgMin && ntiles >= kWgMin) {
        if (g1) {
          wg_tile_dispatch<1, (kNT >= kWgMin ? kNT : kWgMin), kNTok, kStages>(
              ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst + beg);
        } else {
          wg_tile_dispatch<2, (kNT >= kWgMin ? kNT : kWgMin), kNTok, kStages>(
              ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst + beg);
        }
      } else if (g1) {
        fused_tile_dispatch<1, kMma, kNTok, kStages>(
            ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst + beg);
      } else {
        fused_tile_dispatch<2, kMma, kNTok, kStages>(
            ntiles, p, smem, full, empty, stage, phase, warp, lane, e, gi, tile, cnt, lst + beg);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int prev = atomicAdd(&p.ctrl[2], 1);
    if (prev == static_cast<int>(gridDim.x) - 1) {
      p.ctrl[0] = 0;
      p.ctrl[1] = 0;
      p.ctrl[3] = 0;
      for (int e = 0; e < 32; ++e)
        p.ctrl[32 + e] = 0;
      __threadfence();
      p.ctrl[2] = 0;
    }
  }
}

}  // namespace big

}  // namespace hopper_moe

// ------------------------------------------------------------------------------------------------
// Host side: argument checks and launch wrappers (exported by the Python op module).
// ------------------------------------------------------------------------------------------------
namespace hopper_moe {

constexpr int kTopK = 8;
constexpr int kMaxLocalExperts = 32;
constexpr int kCtrlWords = 64;
constexpr int kMaxSmemBytes = 227 * 1024;  // opt-in dynamic shared memory limit of sm_90
// Repacked bytes of one expert: (rows / 128 tiles) x (K / 256 chunks) x kWStage.
constexpr int64_t kW13ExpertBytes = int64_t(2 * kK / 128) * (kK / kKC) * kWStage;
constexpr int64_t kW2ExpertBytes = int64_t(kK / 128) * (kK / kKC) * kWStage;

/// The tensors every fused launch reads or writes.
struct Operands {
  tvm::ffi::TensorView w13, w2, gs13, gs2, x, ids, topk_w, norm_w, inter, y, ssp, out, ctrl;
};

/// Checks dtypes, shapes, contiguity and 16-byte alignment (cp.async.bulk and 128-bit accesses);
/// returns the token count.
inline int verify_operands(const Operands& t, int64_t num_local, int64_t local_start) {
  using namespace host;
  SymbolicSize M{"num_tokens"}, E{"num_local_experts"}, R{"workspace_rows"}, RS{"scale_rows"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.x).verify(
      t.out);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(t.ids);
  TensorMatcher({M, kTopK}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(t.topk_w);
  TensorMatcher({kK}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(t.norm_w);
  TensorMatcher({E, kW13ExpertBytes})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(t.w13);
  TensorMatcher({E, kW2ExpertBytes})
      .with_dtype<uint8_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(t.w2);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(t.gs13).verify(t.gs2);
  TensorMatcher({R, kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.inter);
  TensorMatcher({R, kK}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.y);
  TensorMatcher({RS, 256}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.ssp);
  TensorMatcher({kCtrlWords}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(t.ctrl);
  const int64_t m = M.unwrap();
  CHECK_HOST(m >= 1) << "hopper nvfp4 moe: empty batch";
  CHECK_HOST(E.unwrap() == num_local && num_local >= 1 && num_local <= kMaxLocalExperts)
      << "hopper nvfp4 moe: need 1.." << kMaxLocalExperts << " local experts, got " << num_local << " (weights hold "
      << E.unwrap() << ")";
  CHECK_HOST(local_start >= 0) << "hopper nvfp4 moe: negative local expert offset " << local_start;
  CHECK_HOST(R.unwrap() >= m * kTopK && RS.unwrap() >= m * kTopK)
      << "hopper nvfp4 moe: workspace of " << R.unwrap() << " rows is too small for " << m << " tokens";
  return static_cast<int>(m);
}

template <typename P>
inline void fill_params(P& p, const Operands& t, int m, int64_t local_start, int64_t num_local, double eps) {
  p.w13 = static_cast<const uint8_t*>(t.w13.data_ptr());
  p.w2 = static_cast<const uint8_t*>(t.w2.data_ptr());
  p.w13_stride = kW13ExpertBytes;
  p.w2_stride = kW2ExpertBytes;
  p.gs13 = static_cast<const float*>(t.gs13.data_ptr());
  p.gs2 = static_cast<const float*>(t.gs2.data_ptr());
  p.x = static_cast<const __nv_bfloat16*>(t.x.data_ptr());
  p.ids = static_cast<const int*>(t.ids.data_ptr());
  p.topk_w = static_cast<const float*>(t.topk_w.data_ptr());
  p.pw1 = static_cast<const float*>(t.norm_w.data_ptr());
  p.inter = static_cast<__nv_bfloat16*>(t.inter.data_ptr());
  p.y = static_cast<float*>(t.y.data_ptr());
  p.ssp = static_cast<float*>(t.ssp.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(t.out.data_ptr());
  p.ctrl = static_cast<int*>(t.ctrl.data_ptr());
  p.m = m;
  p.local_start = static_cast<int>(local_start);
  p.num_local = static_cast<int>(num_local);
  p.eps = static_cast<float>(eps);
}

/// Raises the dynamic shared-memory limit of `kernel` once per process (before any CUDA graph capture).
template <typename K>
inline void ensure_smem_limit(K kernel, int bytes) {
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

}  // namespace hopper_moe

/**
 * \brief Single-launch MoE for up to kNTok tokens (see the small-batch kernel above).
 * \tparam kNTok      Routes per expert group (8, 16 or 32); the batch must not exceed it.
 * \tparam kStages    Depth of the weight/activation ring.
 * \tparam kMinBlocks CTAs per SM; the grid is kMinBlocks * #SMs.
 * \tparam kHT        0: 128-row items, 1: all items are 64-row half tiles, 2: only down items are.
 */
template <int kNTok, int kStages, int kMinBlocks, int kHT>
struct MuseSparkHopperMoeSmall {
  static constexpr int kStageBytes =
      (kHT == 1 ? hopper_moe::kHStage : hopper_moe::kWStage) + kNTok * hopper_moe::kXRowStride;
  static constexpr int kSmem = kStages * kStageBytes + 2 * kStages * 8 +
                               static_cast<int>(sizeof(hopper_moe::FusedSmem<kNTok>)) +
                               (kHT ? 8 * (kNTok / 8) * 32 * 8 + 16 : 0);
  static_assert(kSmem <= hopper_moe::kMaxSmemBytes, "shared memory ring does not fit");

  static void
  run(tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView topk_w,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView ssp,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ctrl,
      int64_t local_start,
      int64_t num_local,
      double eps) {
    using namespace host;
    const hopper_moe::Operands t{w13, w2, gs13, gs2, x, ids, topk_w, norm_w, inter, y, ssp, out, ctrl};
    const int m = hopper_moe::verify_operands(t, num_local, local_start);
    CHECK_HOST(m <= kNTok) << "hopper nvfp4 moe: " << m << " tokens exceed the " << kNTok << "-token group";
    auto kernel = hopper_moe::moe_fused_kernel<kNTok, kStages, kMinBlocks, kHT>;
    static const bool attr_set = (hopper_moe::ensure_smem_limit(kernel, kSmem), true);
    (void)attr_set;
    hopper_moe::FusedParams p{};
    hopper_moe::fill_params(p, t, m, local_start, num_local, eps);
    const unsigned grid = kMinBlocks * runtime::get_sm_count(x.device().device_id);
    LaunchKernel(grid, hopper_moe::kSThreads, x.device(), kSmem)(kernel, p);
  }
};

/**
 * \brief Single-launch MoE for batches above 32 tokens (see the large-batch kernel above).
 * \tparam kNTok      Routes per expert group (<= 64); groups of >= 3 token tiles use wgmma.
 * \tparam kStages    Depth of the weight/activation ring.
 * \tparam kMinBlocks CTAs per SM; the grid never exceeds what is co-resident.
 * \tparam kFin       Finalize items per token.
 */
template <int kNTok, int kStages, int kMinBlocks, int kFin>
struct MuseSparkHopperMoeBig {
  using B = hopper_moe::big::FusedSmem;
  static constexpr int kStageBytes = hopper_moe::kWStage + kNTok * hopper_moe::kXRowStride;
  static constexpr int kSmemFixed = kStages * kStageBytes + 2 * kStages * 8 + static_cast<int>(sizeof(B));

  static void
  run(tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView topk_w,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView ssp,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ctrl,
      tvm::ffi::TensorView ximg,
      tvm::ffi::TensorView iimg,
      int64_t local_start,
      int64_t num_local,
      double eps) {
    using namespace host;
    namespace big = hopper_moe::big;
    const hopper_moe::Operands t{w13, w2, gs13, gs2, x, ids, topk_w, norm_w, inter, y, ssp, out, ctrl};
    const int m = hopper_moe::verify_operands(t, num_local, local_start);
    CHECK_HOST(m <= big::kMaxTokens) << "hopper nvfp4 moe: " << m << " tokens exceed " << big::kMaxTokens;
    SymbolicSize I{"image_bytes"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({I}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(ximg).verify(
        iimg);
    CHECK_HOST(I.unwrap() >= int64_t(big::fused_gmax(m, kNTok)) * 16 * (kNTok / 8) * 4096)
        << "hopper nvfp4 moe: token-image workspace of " << I.unwrap() << " bytes is too small for " << m << " tokens";

    const int smem = kSmemFixed + big::fused_tail_bytes(m, kNTok);
    constexpr int kSmemMax = kSmemFixed + big::fused_tail_bytes(big::kMaxTokens, kNTok);
    static_assert(kSmemMax <= hopper_moe::kMaxSmemBytes, "shared memory tables do not fit");
    auto kernel = big::moe_fused_kernel<kNTok, kStages, kMinBlocks, kFin>;
    static const bool attr_set = (hopper_moe::ensure_smem_limit(kernel, kSmemMax), true);
    (void)attr_set;
    // Every CTA must be resident at once (producers wait for all CTAs to have written the token images), so never
    // launch more CTAs than fit: a large m's routing tables can push the shared memory past kMinBlocks CTAs per SM.
    int blocks_per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, big::kFThreads, smem));
    CHECK_HOST(blocks_per_sm >= 1) << "hopper nvfp4 moe: kernel does not fit on an SM (" << smem << " B shared)";
    const unsigned n_sm = runtime::get_sm_count(x.device().device_id);
    const unsigned grid = std::min<unsigned>(kMinBlocks, blocks_per_sm) * n_sm;

    big::FusedParams p{};
    hopper_moe::fill_params(p, t, m, local_start, num_local, eps);
    p.ximg = static_cast<uint8_t*>(ximg.data_ptr());
    p.iimg = static_cast<uint8_t*>(iimg.data_ptr());
    LaunchKernel(grid, big::kFThreads, x.device(), smem)(kernel, p);
  }
};

}  // namespace sglang
