// One-pass NVFP4 (W4A16) routed experts for Muse Spark on Hopper (sm_90a) under expert parallelism:
//   y[route] = bf16(h @ W2_e^T) * gs2_e,  h = SwiGLU(bf16(x[token] @ W13_e^T) * gs13_e)
// per route of a local expert e. Persistent blocks claim units from a counter: a unit is a chunk
// (up to 48 routes of an expert) x 128 output rows x all of K; W2 units wait for their chunk's W13
// units. Operands and rounding are the Marlin path's: the same BF16 weights (code x block scale),
// FP32 sums over K, BF16 global scale, the activation kernel's fast-math SwiGLU (denormals are
// kept here, flushed there). The order of the FP32 sums differs, but the route plan fixes it: the
// same routing gives the same bits.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

#include "../gemm/marlin/fp4_split.cuh"
#include "wgmma.cuh"

namespace sglang {

namespace muse_spark {

namespace nvfp4_onepass {

namespace {

constexpr int kGMax = 6;  // route groups of 8 per chunk
constexpr int kAhead = 2;  // quads of read-ahead
constexpr int kWarps = 4;  // per block; one K tile of a quad each, when fetching
constexpr int kThreads = kWarps * 32;
constexpr int kRing = kAhead + 2;  // stages in the ring
constexpr int kSlots = 8 * kGMax;  // routes per chunk
constexpr int kActLine = 128;  // a route's activations of one quad: 64 BF16
constexpr int kActStage = kSlots * kActLine;
constexpr int kCodeStage = 4096;  // a unit's quad: 4 K tiles x 2 blocks x 512 B of code words
constexpr int kWgtStage = kCodeStage + 512;  // ... and 4 K tiles x 2 blocks x 64 B of block scales
constexpr int kSmemBytes = kRing * (kActStage + kWgtStage) + 16;
constexpr int kSmemAlloc = kSmemBytes + 1024;
constexpr int kSize = 4096;  // K of W13 = N of W2 = N / 2 of W13: the only shape supported
constexpr int kKTiles = kSize / 16;  // K tiles (16 inputs) per expert
constexpr int kQuads = kSize / 64;
constexpr int kUnits13 = 2 * kSize / 128;  // units per chunk, W13
constexpr int kUnits2 = kSize / 128;  // units per chunk, W2
constexpr int kMaxExperts = 256;  // local experts supported
constexpr int kMetaHeader = 16;  // meta: [0] chunks, [1] the unit counter, then the chunks
constexpr int kSplitMax = 96;  // the last units of a pass that may be cut in two along K
constexpr int kPartInts = 8 * kThreads;  // a cut unit's FP32 sums of its first half
constexpr int kPollNs = 200;  // pause between polls of a waiting block

struct Chunk {
  int e, r0, m, pad;  // up to kSlots routes of local expert e: grouped positions [r0, r0 + m)
};

struct GemmParams {
  const uint8_t* __restrict__ w13;  // [E, K / 16, 2 * 2N] code words (Marlin order, split layout)
  const uint8_t* __restrict__ s13;  // [E, K / 16, 2N] compact block scales
  const uint8_t* __restrict__ w2;  // [E, N / 16, 2 * K]
  const uint8_t* __restrict__ s2;  // [E, N / 16, K]
  const uint16_t* __restrict__ gs13; // [E] processed BF16 global scales
  const uint16_t* __restrict__ gs2;
  const uint16_t* __restrict__ x;  // [tokens, K] BF16
  uint16_t* __restrict__ h;  // [routes, N] BF16, rows in grouped order
  uint16_t* __restrict__ y;  // [routes, K] BF16, rows at the route index (token * top_k + slot)
  int* __restrict__ meta;  // the route kernel's plan
  int max_chunks;
  int num_routes;
  int top_k;
  uint32_t scale_exponent_bit;  // kFp4ScaleExponentBit, in a register
};

SGL_DEVICE void cp_async16(void* smem_ptr, const void* glob_ptr) {
  const uint32_t smem = uint32_t(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem), "l"(glob_ptr));
}

SGL_DEVICE void cp_async4(void* smem_ptr, const void* glob_ptr) {
  const uint32_t smem = uint32_t(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem), "l"(glob_ptr));
}

template <int G, bool kW13>
SGL_DEVICE void write_out(
    const float (&acc)[2][G][4],
    const uint16_t global_scale,
    uint16_t* __restrict__ out,
    const int* __restrict__ ridx,
    const int r0,
    const int m,
    const int tg) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const nv_bfloat162 gs2 = __bfloat162bfloat162(__ushort_as_bfloat16(global_scale));
  const int tile0 = 4 * (2 * tg + (warp >> 1)) + 2 * (warp & 1);  // the warp's first 16-row tile
  if constexpr (kW13) {
    // Rows g and g + 8 of a W13 tile are the gate and up rows of one output.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = 8 * (tile0 + j) + g;
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          const int slot = 8 * gi + 2 * t + ci;
          if (slot < m) {
            nv_bfloat162 r;
            r.x = __float2bfloat16(acc[j][gi][ci]);
            r.y = __float2bfloat16(acc[j][gi][ci + 2]);
            r = __hmul2(r, gs2);
            const float gate = __bfloat162float(r.x);
            const float silu = __fdividef(gate, 1.0f + __expf(-gate));
            out[size_t(r0 + slot) * kSize + col] =
                __bfloat16_as_ushort(__float2bfloat16(silu * __bfloat162float(r.y)));
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int slot = 8 * gi + 2 * t + ci;
        if (slot < m) {
          uint16_t* orow = out + size_t(ridx[r0 + slot]) * kSize + 16 * tile0 + g;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            nv_bfloat162 r;
            r.x = __float2bfloat16(acc[j][gi][ci]);
            r.y = __float2bfloat16(acc[j][gi][ci + 2]);
            r = __hmul2(r, gs2);
            orow[16 * j] = __bfloat16_as_ushort(r.x);  // row g
            orow[16 * j + 8] = __bfloat16_as_ushort(r.y);  // row g + 8
          }
        }
      }
    }
  }
}

template <int kPieces, bool kFill>
struct QuadCopies {
  const uint8_t* wsrc;
  const uint8_t* ssrc;
  const uint8_t* asrc[kPieces];
  uint8_t* wdst;
  uint8_t* sdst;
  uint8_t* adst[kPieces];
  bool ahas[kPieces];

  SGL_DEVICE QuadCopies(
      const uint8_t* wc,
      const uint8_t* ws,
      const size_t kt_bytes,
      const size_t ks_bytes,
      const uint16_t* act,
      const bool w13,
      const int* ridx,
      const int top_k,
      const int r0,
      const int m,
      const int groups,
      const int tg,
      uint8_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3;
    uint8_t* s_wgt = smem + kRing * kActStage;
    wsrc = wc + warp * kt_bytes + size_t(tg) * 1024 + lane * 16;
    wdst = s_wgt + warp * 1024 + (lane - t + ((t + warp) & 3)) * 16;
    ssrc = ws + warp * ks_bytes + size_t(tg) * 128 + lane * 4;
    sdst = s_wgt + kCodeStage + ((((lane >> 4) * 2 + (lane & 1)) * 8 + ((lane >> 1) & 7)) * 4 + warp) * 4;
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      const int p = tid + i * kThreads;
      ahas[i] = p < 64 * groups;
      const int slot = ahas[i] || !kFill ? p >> 3 : tid >> 3, part = p & 7;
      const int sl = slot < m ? slot : 0;
      const int row = w13 ? ridx[r0 + sl] / top_k : r0 + sl;
      asrc[i] = (const uint8_t*)(act) + size_t(row) * (2 * kSize) + part * 16;
      adst[i] = smem + slot * kActLine + (part ^ (slot & 7)) * 16;
    }
  }

  SGL_DEVICE void fetch(const int c, const int st, const size_t kt_bytes, const size_t ks_bytes) const {
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      if constexpr (kFill) {
        cp_async16(adst[i] + st * kActStage, asrc[i] + c * kActLine);
      } else {
        const uint32_t to = uint32_t(__cvta_generic_to_shared(adst[i] + st * kActStage));
        cp_async16_if(to, asrc[i] + c * kActLine, ahas[i]);
      }
    }
    uint8_t* d = wdst + st * kWgtStage;
    const uint8_t* s = wsrc + c * (4 * kt_bytes);
    cp_async16(d, s);
    cp_async16(d + 512, s + 512);
    cp_async4(sdst + st * kWgtStage, ssrc + c * (4 * ks_bytes));
  }

  SGL_DEVICE void next_pass(const size_t kt_bytes, const size_t ks_bytes, const int quads = kRing) {
#pragma unroll
    for (int i = 0; i < kPieces; ++i) asrc[i] += quads * kActLine;
    wsrc += quads * (4 * kt_bytes);
    ssrc += quads * (4 * ks_bytes);
  }
};

template <bool kW13, bool kCut = false>
__device__ __noinline__ void run_unit(
    const uint8_t* __restrict__ wc,
    const uint8_t* __restrict__ ws,
    const uint16_t* __restrict__ act,
    const int* __restrict__ ridx,
    const uint16_t global_scale,
    uint16_t* __restrict__ out,
    const int r0,
    const int m,
    const int tg,
    uint8_t* smem,
    const uint32_t exponent_bit,
    const int top_k,
    const int part = 0,
    float* __restrict__ psum = nullptr,
    int* flag = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blk = warp >> 1, tp = warp & 1;  // this warp's tiles: 2 * tp and 2 * tp + 1 of block 2 * tg + blk
  // A cut unit: part 1 is the first half of K, part 2 the second half and the write-out.
  const int qa = kCut && part == 2 ? kQuads / 2 : 0, qb = kCut && part == 1 ? kQuads / 2 : kQuads;
  uint8_t* s_act = smem;
  uint8_t* s_wgt = smem + kRing * kActStage;
  constexpr size_t kt_bytes = kW13 ? 16 * kSize : 8 * kSize;  // code words of a K tile
  constexpr size_t ks_bytes = kW13 ? 2 * kSize : kSize;  // block scales of a K tile

  QuadCopies<1, false> copies(wc, ws, kt_bytes, ks_bytes, act, kW13, ridx, top_k, r0, m, 1, tg, smem);
  if constexpr (kCut) copies.next_pass(kt_bytes, ks_bytes, qa);

  float acc[2][1][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int ci = 0; ci < 4; ++ci) acc[j][0][ci] = 0.0f;
  }

  // Thread t of a row group takes K tile t in all four steps of a quad: a step's k slots hold
  // four inputs of each K tile, the same ones for A and B, so every product is formed once and
  // only the sum order changes.
  const uint8_t* cw_p[4];  // lane (g, i)'s words of this warp's two tiles: 8 of the piece's 16 bytes
#pragma unroll
  for (int i = 0; i < 4; ++i) cw_p[i] = s_wgt + t * 1024 + blk * 512 + (4 * g + ((i + t) & 3)) * 16 + tp * 8;
  const uint8_t* sc_p = s_wgt + kCodeStage + tid * 4;
  const uint8_t* b_p[2];  // pieces 2t and 2t + 1 of the route in slot g
#pragma unroll
  for (int i = 0; i < 2; ++i) b_p[i] = s_act + g * kActLine + ((2 * t + i) ^ g) * 16;

  static_assert(kQuads % kRing == 0, "the ring size must divide the quads");
#pragma unroll
  for (int q = 0; q < kAhead; ++q) {
    copies.fetch(q, q, kt_bytes, ks_bytes);
    cp_async_commit();
  }
  for (int q0 = qa; q0 < qb; q0 += kRing) {
#pragma unroll
    for (int st = 0; st < kRing; ++st) {  // quad q0 + st sits in ring stage st
      if (q0 + st + kAhead < qb) copies.fetch(st + kAhead, (st + kAhead) % kRing, kt_bytes, ks_bytes);
      cp_async_commit();
      cp_async_wait<kAhead>();
      __syncthreads();
      uint32_t pj[2];
      device::marlin::dequant_fp4_compact_scales_bf16(
          *(const uint32_t*)(sc_p + st * kWgtStage), exponent_bit, pj);
      uint32_t b[8];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        *(uint4*)(b + 4 * i) = *(const uint4*)(b_p[i] + st * kActStage);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint2 wa = *(const uint2*)(cw_p[2 * h] + st * kWgtStage);
        const uint2 wb = *(const uint2*)(cw_p[2 * h + 1] + st * kWgtStage);
        const uint32_t wj[2][2] = {{wa.x, wb.x}, {wa.y, wb.y}};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t ca[4], cb[4];
          device::marlin::dequant_fp4_split_bf16(wj[j][0], ca);
          device::marlin::dequant_fp4_split_bf16(wj[j][1], cb);
          const nv_bfloat16* sh = (const nv_bfloat16*)(&pj[j]);
          const nv_bfloat16 slo = sh[0], shi = sh[1];
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            uint32_t a[4];
            a[0] = scaled(ca[half], slo);  // row g,     k slots 2t, 2t + 1
            a[1] = scaled(ca[half + 2], shi);  // row g + 8, k slots 2t, 2t + 1
            a[2] = scaled(cb[half], slo);  // row g,     k slots 2t + 8, 2t + 9
            a[3] = scaled(cb[half + 2], shi);  // row g + 8, k slots 2t + 8, 2t + 9
            mma_m16n8k16(acc[j][0], a, b[4 * half + 2 * h], b[4 * half + 2 * h + 1]);
          }
        }
      }
    }
    copies.next_pass(kt_bytes, ks_bytes);
  }

  if constexpr (kCut) {
    float* mine = psum + 8 * tid;
    if (part == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) mine[i] = acc[i >> 2][0][i & 3];
      __syncthreads();
      if (tid == 0) {  // published after every thread's sums are stored, as a chunk's W13 units are
        int one = 1;
        asm volatile("fence.acq_rel.gpu;\n");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(flag), "r"(one));
      }
      return;
    }
    if (tid == 0) {
      int state = 0;
      while (true) {
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(flag));
        if (state > 0) break;
        __nanosleep(kPollNs);
      }
    }
    // Thread 0 saw the first half's flag; that half's sums are read behind the block's barrier.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i >> 2][0][i & 3] = mine[i] + acc[i >> 2][0][i & 3];
  }
  write_out<1, kW13>(acc, global_scale, out, ridx, r0, m, tg);
}

template <int N>
SGL_DEVICE void issue_quad(
    float (&acc)[2][kGMax][4], const uint32_t (&a)[4][2][4], const uint64_t stage_desc) {
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wgmma_rs<N>(&acc[j][0][0], a[ks][j][0], a[ks][j][1], a[ks][j][2], a[ks][j][3], stage_desc + 2 * ks);
    }
  }
}

SGL_DEVICE void run_unit_wg(
    const bool w13,
    const GemmParams& p,
    const int* __restrict__ ridx,
    const Chunk ch,
    const int tg,
    uint8_t* smem) {
  constexpr int G = kGMax;
  static_assert(kWarps == 4 && (G == 4 || G == 6), "one warpgroup; multiplies of 16, 32 and 8 * G routes");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blk = warp >> 1, tp = warp & 1;  // this warp's tiles, as in run_unit
  const int r0 = ch.r0, m = ch.m;
  uint8_t* s_act = smem;
  uint8_t* s_wgt = smem + kRing * kActStage;
  const size_t kt_bytes = w13 ? 16 * kSize : 8 * kSize;  // code words of a K tile
  const size_t ks_bytes = w13 ? 2 * kSize : kSize;  // block scales of a K tile
  const uint8_t* wc = (w13 ? p.w13 : p.w2) + ch.e * (kKTiles * kt_bytes);
  const uint8_t* ws = (w13 ? p.s13 : p.s2) + ch.e * (kKTiles * ks_bytes);
  const uint16_t* act = w13 ? p.x : p.h;

  constexpr int kPieces = (64 * G + kThreads - 1) / kThreads;
  QuadCopies<kPieces, true> copies(wc, ws, kt_bytes, ks_bytes, act, w13, ridx, p.top_k, r0, m, (m + 7) >> 3, tg, smem);

  const uint8_t* cw_p[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) cw_p[ks] = s_wgt + ks * 1024 + blk * 512 + (4 * g + ((t + ks) & 3)) * 16 + tp * 8;
  const uint8_t* sc_p = s_wgt + kCodeStage + (warp * 8 + g) * 16;
  const uint64_t desc0 = ((uint64_t)(__cvta_generic_to_shared(s_act)) >> 4) | (1ull << 16) | (64ull << 32) |
                         (1ull << 62);

  float acc[2][G][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        acc[j][gi][ci] = 0.0f;
        fence_reg(acc[j][gi][ci]);
      }
    }
  }
  uint32_t a[4][2][4] = {};  // the quad's A fragments: [step][tile of the pair]

#pragma unroll
  for (int q = 0; q < kAhead; ++q) {
    copies.fetch(q, q, kt_bytes, ks_bytes);
    cp_async_commit();
  }
  static_assert(kAhead + 2 == kRing, "the stage refilled in a quad held the quad two before it");
  for (int q0 = 0; q0 < kQuads; q0 += kRing) {
#pragma unroll
    for (int st = 0; st < kRing; ++st) {  // quad q0 + st sits in ring stage st
      if (q0 + st + kAhead < kQuads) copies.fetch(st + kAhead, (st + kAhead) % kRing, kt_bytes, ks_bytes);
      cp_async_commit();
      cp_async_wait<kAhead>();
      // The previous quad's multiplies are asynchronous: this waits for them before the barrier,
      // behind which their A registers are rewritten and their stage may be refilled.
      wgmma_wait<0>();
      __syncthreads();
      uint2 cw[4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) cw[ks] = *(const uint2*)(cw_p[ks] + st * kWgtStage);
      const uint4 sw4 = *(const uint4*)(sc_p + st * kWgtStage);
      const uint32_t sw[4] = {sw4.x, sw4.y, sw4.z, sw4.w};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          fence_reg(a[ks][0][i]);
          fence_reg(a[ks][1][i]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t pj[2];
        device::marlin::dequant_fp4_compact_scales_bf16(sw[ks], p.scale_exponent_bit, pj);
        const uint32_t wj[2] = {cw[ks].x, cw[ks].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t codes[4];
          device::marlin::dequant_fp4_split_bf16(wj[j], codes);
          const nv_bfloat16* sh = (const nv_bfloat16*)(&pj[j]);
          const nv_bfloat16 slo = sh[0], shi = sh[1];
          a[ks][j][0] = scaled(codes[0], slo);  // row g,     inputs 2t, 2t + 1
          a[ks][j][1] = scaled(codes[2], shi);  // row g + 8, inputs 2t, 2t + 1
          a[ks][j][2] = scaled(codes[1], slo);  // row g,     inputs 2t + 8, 2t + 9
          a[ks][j][3] = scaled(codes[3], shi);  // row g + 8, inputs 2t + 8, 2t + 9
        }
      }
      wgmma_fence();
      // The narrowest of the three multiplies that covers the chunk's route groups. With 3 or 5
      // groups, it reads one group that was not copied; write_out drops that group's sums.
      const uint64_t desc = desc0 + st * (kActStage / 16);
      if (m <= 16) {
        issue_quad<16>(acc, a, desc);
      } else if (m <= 32) {
        issue_quad<32>(acc, a, desc);
      } else {
        issue_quad<8 * G>(acc, a, desc);
      }
      wgmma_commit();
    }
    copies.next_pass(kt_bytes, ks_bytes);
  }
  wgmma_wait<0>();
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) fence_reg(acc[j][gi][ci]);
    }
  }
  if (w13) {
    write_out<G, true>(acc, p.gs13[ch.e], p.h, ridx, r0, m, tg);
  } else {
    write_out<G, false>(acc, p.gs2[ch.e], p.y, ridx, r0, m, tg);
  }
}

__global__ void gemm_kernel(const GemmParams __grid_constant__ p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // The ring starts on a 1024-byte boundary of the shared address space: the 128-B swizzle period.
  uint8_t* smem = smem_raw + (-uint32_t(__cvta_generic_to_shared(smem_raw)) & 1023u);
  int* s_unit = (int*)(smem + kSmemBytes - 16);
  const Chunk* chunks = (const Chunk*)(p.meta + kMetaHeader);
  const int* ridx = p.meta + kMetaHeader + 4 * p.max_chunks;
  int* done = p.meta + kMetaHeader + 4 * p.max_chunks + p.num_routes;
  const int nch = p.meta[0];
  const int n13 = nch * kUnits13;
  const int ntot = n13 + nch * kUnits2;
  constexpr size_t kExpert13 = size_t(kKTiles) * 16 * kSize;  // an expert's W13 code words, bytes
  constexpr size_t kExpert2 = size_t(kKTiles) * 8 * kSize;
  // The launch's last nsp units are claimed as two parts each, for a finer grain at its end:
  // a W2 unit of at most 8 routes is cut in two along K, any other runs whole as part 1.
  // A first half's FP32 sums go to rows of h past the local routes (two a row), which no unit uses.
  const int room = 2 * (p.num_routes - p.meta[3]);
  const int nsp = min(min(ntot, room), kSplitMax);
  int* flag = done + p.max_chunks;
  float* psum = (float*)(p.h + size_t(p.meta[3]) * kSize);
  while (true) {
    if (threadIdx.x == 0) s_unit[0] = atomicAdd(p.meta + 1, 1);
    __syncthreads();
    int u = s_unit[0], part = 0, slot = 0;
    if (u >= ntot + nsp) break;
    if (u >= ntot - nsp) {
      slot = (u - (ntot - nsp)) >> 1;
      part = 1 + ((u - (ntot - nsp)) & 1);
      u = ntot - nsp + slot;
    }
    const bool w13 = u < n13;
    const int c = w13 ? u / kUnits13 : (u - n13) / kUnits2;
    const int tg = w13 ? u % kUnits13 : (u - n13) % kUnits2;
    const Chunk ch = chunks[c];
    const bool cut = part > 0 && !w13 && ch.m <= 8;
    if (part == 2 && !cut) {
      __syncthreads();
      continue;
    }
    if (!w13) {
      device::PDLTriggerSecondary<true>();
      if (threadIdx.x == 0) {
        int state = 0;
        while (true) {  // poll with a pause, so a waiting block does not load the memory system
          asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(done + c));
          if (state >= kUnits13) break;
          __nanosleep(kPollNs);
        }
      }
      __syncthreads();
    }
    const bool mma = ch.m <= 8;
    const int e = ch.e, r0 = ch.r0, m = ch.m, k = p.top_k;
    const uint32_t eb = p.scale_exponent_bit;
    if (!mma) run_unit_wg(w13, p, ridx, ch, tg, smem);
    if (mma && w13) {
      run_unit<true>(
          p.w13 + e * kExpert13, p.s13 + e * (kExpert13 / 8), p.x, ridx, p.gs13[e], p.h, r0, m, tg, smem, eb, k);
    } else if (mma && !cut) {
      run_unit<false>(p.w2 + e * kExpert2, p.s2 + e * (kExpert2 / 8), p.h, ridx, p.gs2[e], p.y, r0, m, tg, smem, eb, k);
    } else if (mma) {
      run_unit<false, true>(
          p.w2 + e * kExpert2, p.s2 + e * (kExpert2 / 8), p.h, ridx, p.gs2[e], p.y, r0, m, tg, smem, eb, k, part,
          psum + slot * kPartInts, flag + slot);
    }
    if (w13) {
      __syncthreads();
      if (threadIdx.x == 0) {
        int one = 1;
        asm volatile("fence.acq_rel.gpu;\n");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(done + c), "r"(one));
      }
    }
    __syncthreads();
  }
}

// The plan of a forward, from its routing alone; an expert's routes are listed in route order.
__global__ void route_kernel(
    const int* __restrict__ ids,
    const int n,
    const int local_start,
    const int num_local,
    int* __restrict__ meta,
    int* __restrict__ lid,
    const int max_chunks) {
  extern __shared__ __align__(4) uint32_t mask[];
  __shared__ int cnt[kMaxExperts];
  __shared__ int off[kMaxExperts];
  const int tid = threadIdx.x, nt = blockDim.x;
  const int words = (n + 31) >> 5;
  uint16_t* before = (uint16_t*)(mask + num_local * words);
  int* ridx = meta + kMetaHeader + 4 * max_chunks;
  int* done = ridx + n;
  for (int i = tid; i < num_local * words; i += nt) mask[i] = 0;
  for (int i = tid; i < max_chunks + kSplitMax; i += nt) done[i] = 0;
  if (tid == 0) meta[1] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += nt) {
    const unsigned e = unsigned(ids[i] - local_start);
    if (e < unsigned(num_local)) atomicOr(&mask[e * words + (i >> 5)], 1u << (i & 31));
  }
  __syncthreads();
  const int lane = tid & 31;
  for (int e = tid >> 5; e < num_local; e += nt >> 5) {
    int total = 0;
    for (int w = lane; w - lane < words; w += 32) {
      const int own = w < words ? __popc(mask[e * words + w]) : 0;
      int upto = own;  // the routes in this word and the words before it of these 32
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int below = __shfl_up_sync(0xffffffffu, upto, d);
        if (lane >= d) upto += below;
      }
      if (w < words) before[e * words + w] = uint16_t(total + upto - own);
      total += __shfl_sync(0xffffffffu, upto, 31);
    }
    if (lane == 0) cnt[e] = total;
  }
  __syncthreads();
  if (tid < num_local) {
    const int c = cnt[tid];
    const int myfull = c / kSlots, myrem = c % kSlots, myg = (myrem + 7) >> 3;
    int o = 0, fb = 0, ft = 0, ahead = 0, nrem = 0, all = 0;
    for (int e = 0; e < num_local; ++e) {
      const int ce = cnt[e];
      const int fe = ce / kSlots, ge = (ce % kSlots + 7) >> 3;
      ft += fe;
      all += ce;
      if (e < tid) {
        o += ce;
        fb += fe;
      }
      if (ge > 0) ++nrem;
      if (ge > myg || (ge == myg && e < tid)) ++ahead;
    }
    Chunk* chunks = (Chunk*)(meta + kMetaHeader);
    for (int i = 0; i < myfull; ++i) chunks[fb + i] = Chunk{tid, o + i * kSlots, kSlots, 0};
    if (myrem > 0) chunks[ft + ahead] = Chunk{tid, o + myfull * kSlots, myrem, 0};
    if (tid == 0) {
      meta[0] = ft + nrem;
      meta[3] = all;  // the local routes
    }
    off[tid] = o;
  }
  __syncthreads();
  for (int i = tid; i < n; i += nt) {
    const unsigned e = unsigned(ids[i] - local_start);
    const bool local = e < unsigned(num_local);
    if (local) {
      const int w = e * words + (i >> 5);
      ridx[off[e] + before[w] + __popc(mask[w] & ((1u << (i & 31)) - 1u))] = i;
    }
    lid[i] = local ? int(e) : -1;
  }
}

}  // namespace

}  // namespace nvfp4_onepass

}  // namespace muse_spark

inline void muse_spark_nvfp4_onepass_route(
    tvm::ffi::TensorView ids,  // [n] int32: the global expert of each route (token * top_k + slot)
    tvm::ffi::TensorView meta,  // [kMetaHeader + 5 * max_chunks + n] int32
    // ... plus kSplitMax flags of cut units.
    tvm::ffi::TensorView lid,  // [n] int32
    int64_t local_start,
    int64_t num_local,
    int64_t max_chunks) {
  using namespace host;
  namespace k = muse_spark::nvfp4_onepass;

  SymbolicSize n_{"n"};
  SymbolicSize meta_{"meta"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({n_}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({meta_}).with_dtype<int32_t>().with_device(device_).verify(meta);
  TensorMatcher({n_}).with_dtype<int32_t>().with_device(device_).verify(lid);
  const int n = int(n_.unwrap());
  RuntimeCheck(num_local > 0 && num_local <= k::kMaxExperts, "unsupported local expert count ", num_local);
  RuntimeCheck(n < 65536, "too many routes for the route plan's 16-bit counts: ", n);
  RuntimeCheck(max_chunks >= n / k::kSlots + num_local, "max_chunks too small");
  RuntimeCheck(meta_.unwrap() >= k::kMetaHeader + 5 * max_chunks + n + k::kSplitMax, "meta too small");
  const int mask_bytes = int(num_local) * ((n + 31) / 32) * 6;
  int max_shared = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_.unwrap().device_id));
  RuntimeCheck(
      mask_bytes + 2 * k::kMaxExperts * int(sizeof(int)) <= max_shared,
      "the route plan of ", num_local, " local experts and ", n, " routes does not fit a block's shared memory");
  CHECK_CUDA(cudaFuncSetAttribute(k::route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, mask_bytes));
  LaunchKernel(dim3(1), 1024, device_.unwrap(), mask_bytes)(
      k::route_kernel,
      (const int*)(ids.data_ptr()),
      n,
      (int)(local_start),
      (int)(num_local),
      (int*)(meta.data_ptr()),
      (int*)(lid.data_ptr()),
      (int)(max_chunks));
}

inline void muse_spark_nvfp4_onepass_gemm(
    tvm::ffi::TensorView x,  // [tokens, K] bf16
    tvm::ffi::TensorView h,  // [n, N] bf16 scratch
    tvm::ffi::TensorView y,  // [n, K] bf16
    tvm::ffi::TensorView w13,  // [E, K / 16, 2 * 2N] int32, split layout, gate/up interleaved
    tvm::ffi::TensorView s13,  // [E, K / 16, 2N] compact block scales (bytes)
    tvm::ffi::TensorView gs13,  // [E] bf16
    tvm::ffi::TensorView w2,  // [E, N / 16, 2 * K] int32
    tvm::ffi::TensorView s2,  // [E, N / 16, K]
    tvm::ffi::TensorView gs2,  // [E] bf16
    tvm::ffi::TensorView meta,
    int64_t top_k,
    int64_t max_chunks,
    int64_t num_ctas) {
  using namespace host;
  namespace k = muse_spark::nvfp4_onepass;

  SymbolicSize tokens{"tokens"};
  SymbolicSize n_{"n"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"size"};
  SymbolicSize KT{"k_tiles"};
  SymbolicSize N13{"w13_scales"};
  SymbolicSize W13{"w13_words"};
  SymbolicSize W2{"w2_words"};
  SymbolicSize meta_{"meta"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({tokens, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({n_, K}).with_dtype<bf16_t>().with_device(device_).verify(h);
  TensorMatcher({n_, K}).with_dtype<bf16_t>().with_device(device_).verify(y);
  TensorMatcher({E, KT, W13}).with_dtype<int32_t>().with_device(device_).verify(w13);
  TensorMatcher({E, KT, N13}).with_dtype<uint8_t>().with_device(device_).verify(s13);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({E, KT, W2}).with_dtype<int32_t>().with_device(device_).verify(w2);
  TensorMatcher({E, KT, K}).with_dtype<uint8_t>().with_device(device_).verify(s2);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  TensorMatcher({meta_}).with_dtype<int32_t>().with_device(device_).verify(meta);
  RuntimeCheck(
      K.unwrap() == k::kSize && KT.unwrap() == k::kKTiles && W13.unwrap() == 4 * k::kSize &&
          N13.unwrap() == 2 * k::kSize && W2.unwrap() == 2 * k::kSize,
      "the one-pass expert kernel is built for hidden and intermediate size ", k::kSize);
  const int64_t n = n_.unwrap();
  RuntimeCheck(top_k > 0 && n == tokens.unwrap() * top_k, "h and y must hold one row per route");
  RuntimeCheck(meta_.unwrap() >= k::kMetaHeader + 5 * max_chunks + n + k::kSplitMax, "meta too small");
  RuntimeCheck(num_ctas >= 1, "bad num_ctas");
  for (const auto* t : {&x, &h, &y, &w13, &s13, &w2, &s2}) {
    RuntimeCheck(
        t->is_contiguous() && (uintptr_t)(t->data_ptr()) % 16 == 0,
        "tensors must be contiguous and 16-byte aligned");
  }

  const muse_spark::nvfp4_onepass::GemmParams params{
      .w13 = (const uint8_t*)(w13.data_ptr()),
      .s13 = (const uint8_t*)(s13.data_ptr()),
      .w2 = (const uint8_t*)(w2.data_ptr()),
      .s2 = (const uint8_t*)(s2.data_ptr()),
      .gs13 = (const uint16_t*)(gs13.data_ptr()),
      .gs2 = (const uint16_t*)(gs2.data_ptr()),
      .x = (const uint16_t*)(x.data_ptr()),
      .h = (uint16_t*)(h.data_ptr()),
      .y = (uint16_t*)(y.data_ptr()),
      .meta = (int*)(meta.data_ptr()),
      .max_chunks = int(max_chunks),
      .num_routes = int(n),
      .top_k = int(top_k),
      .scale_exponent_bit = device::marlin::kFp4ScaleExponentBit,
  };
  CHECK_CUDA(cudaFuncSetAttribute(k::gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k::kSmemAlloc));
  LaunchKernel(dim3((unsigned)(num_ctas)), k::kThreads, device_.unwrap(), k::kSmemAlloc)(
      k::gemm_kernel, params);
}

}  // namespace sglang
