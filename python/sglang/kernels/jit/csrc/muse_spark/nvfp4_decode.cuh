// Persistent NVFP4 MoE engine for decode and verify batches on Hopper.
//
// One kernel runs both GEMMs of the 32 local experts: CTAs claim work units (an expert's row tile
// and token tile) from a global counter, heaviest expert first, while one producer warp streams the
// unit's bank stages and activations through a TMA ring. A W2 unit starts once every W13 unit of
// its expert is published. Outputs are the per-slot BF16 expert rows [T * 8, H] that stock Marlin
// produces, in the same rounding domain (nvfp4_common.cuh), for the stock post-expert finalize.
//
// Two configurations: NAT (at most 64 tokens) routes inside every CTA and streams natural activation
// rows, splitting W2 into 4 k pieces whose FP32 partials the combine adds in order and rounds once;
// ATOM (up to 480 tokens)
// runs a route kernel that stages k-permuted activation atoms, with wgmma for units over 32 tokens.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "nvfp4_common.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang::muse_nvfp4::decode {

constexpr int kLocal = 32;       // local experts: one per lane in the routing scans
constexpr int kMaxSlots = 4096;  // tokens * 8 plus per-expert padding to 8
constexpr int kMeta = 160;       // ints: off[33], stoff[33], sexp[32], cnt[32], uids, pairs
constexpr int kNatMaxTokens = 64;
constexpr int kNatMaxPairs = kNatMaxTokens * kTopK;
constexpr int kNatSplits = 4;          // NAT W2 k pieces
constexpr unsigned kGateSpan = 65536;  // NAT: gate counts per call; a power of two above any grid
constexpr int kXRow = 528;             // NAT: one pair's 256 k of a stage + 16 B (banks)
constexpr int kAtom = 64;              // k per activation atom: one 128-byte row per pair
constexpr int kAtomsPerStage = kStageK / kAtom;
constexpr int kRowBlocks13 = 2 * kDim / 16;  // W13: gate and up rows of the 4096 intermediate columns
constexpr int kRowBlocks2 = kDim / 16;

// NW consumer warps (plus one TMA producer warp), each owning RB row blocks of 16 rows. A unit is
// NRB = NW * RB row blocks and up to TOK tokens; the ring takes as many stages as fit.
template <int NW, int RB, int TOKT, bool NAT>
struct Cfg {
  static constexpr int kWarps = NW, kRowBlocks = RB;
  static constexpr bool kNat = NAT;
  static constexpr int NRB = NW * RB;
  static constexpr int TOK = TOKT;
  static constexpr int THREADS = (NW + 1) * 32;
  static constexpr int XAT = TOK * 128;  // one atom of a stage's activations (1 KB-aligned)
  static constexpr int WB = NRB * kTilesPerStage * kTileBytes;
  static constexpr int SLOT = WB + (NAT ? TOK * kXRow : kAtomsPerStage * XAT);
  static constexpr int EXTRA = 2 * 16 * 8 + kMeta * 4 + (NAT ? kNatMaxPairs * 4 : 0);
  static constexpr int NST_FIT = (231424 - 1024 - EXTRA) / SLOT;  // 227 KB opt-in, 1 KB to align
  static constexpr int NST = NST_FIT > 16 ? 16 : NST_FIT;
  static constexpr int SMEM = 1024 + NST * SLOT + EXTRA;
  // NAT: W2 units are split in KSP k pieces, so the units that run after an expert's W13 drains are short.
  static constexpr int KSP = NAT ? kNatSplits : 1;
};

__device__ __forceinline__ void
mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Unit {
  int e, rt, p0, n, last, te, ks0, nks;  // ks0, nks: the unit's k stages
};
// Units run expert by expert, most-loaded expert first (sexp/stoff: experts sorted by pair count),
// then row tile, then token tile. CTAs claim them in order from a global counter, so heavy units go
// first and neighbouring units share weights through L2. off: pair offsets, cnt: pairs per expert.
__device__ __forceinline__ Unit decode_unit(int u, const int* off, const int* stoff, const int* sexp, int R, int tok) {
  const int* cnt = sexp + 32;
  int sp = 0;
  while (u >= stoff[sp + 1] * R)
    ++sp;
  const int e = sexp[sp];
  const int te = stoff[sp + 1] - stoff[sp];
  const int local = u - stoff[sp] * R;
  const int rt = local / te;
  const int tt = local - rt * te;
  Unit r;
  r.e = e;
  r.rt = rt;
  r.p0 = off[e] + tt * tok;
  r.n = min(tok, off[e] + cnt[e] - r.p0);
  r.last = tt == te - 1;
  r.te = te;
  r.ks0 = 0;
  r.nks = kNumStages;
  return r;
}
// Unit u of the whole list: W13 units first, then W2 units (KSP k pieces each, piece fastest
// within a row tile).
template <int KSP>
__device__ __forceinline__ Unit
unit_of(int u, int U13, const int* off, const int* stoff, const int* sexp, int R13, int R2, int tok) {
  if (u < U13) return decode_unit(u, off, stoff, sexp, R13, tok);
  Unit r = decode_unit(u - U13, off, stoff, sexp, R2 * KSP, tok);
  if (KSP > 1) {
    r.nks = kNumStages / KSP;
    r.ks0 = (r.rt % KSP) * r.nks;
    r.rt /= KSP;
  }
  return r;
}

// ATOM activations live atom-major, [kDim / 64][kMaxSlots][64] bf16: a pair's 64 k of one atom are
// a 128-byte row, so a unit's tokens for one atom are one contiguous run (expert offsets are
// multiples of 8, so smem row r and pair p agree mod 8). The row's 16-byte chunks are XOR-swizzled
// by p & 7 (the 128B swizzle wgmma reads) and k is stored at atom_pos to match the bank's k order.
__device__ __forceinline__ size_t act_index(int p, int k) {
  const int pos = atom_pos(k & 63);
  return (size_t)(k >> 6) * (kMaxSlots * kAtom) + (size_t)p * kAtom + (((pos >> 3) ^ (p & 7)) << 3) + (pos & 7);
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

struct GemmArgs {
  const __nv_bfloat16* global;  // [kLocal] processed global scales of this GEMM
  __nv_bfloat16* act_out;       // W13: inter (act_index layout, or [P][kDim] for NAT)
  __nv_bfloat16* out;           // W2, ATOM: [T * 8][kDim] per-slot expert rows
  const int* pair_slot;         // W2, ATOM: token * 8 + slot of each pair
  float* yw;                    // W2, NAT: [kNatSplits][kNatMaxPairs][kDim] FP32 k-piece partials
  ShiftMul mul;
};

struct FusedArgs {
  const uint8_t* w13;        // bank, kRowBlocks13 row blocks per expert
  const uint8_t* w2;         // bank, kRowBlocks2 row blocks per expert
  const __nv_bfloat16* g13;  // [kLocal]
  const __nv_bfloat16* g2;   // [kLocal]
  const __nv_bfloat16* xs;   // ATOM: routed token rows, act_index layout
  __nv_bfloat16* inter;      // act_index layout (ATOM) or [P][kDim] (NAT)
  const int* meta;           // ATOM: off[33], stoff[33], sexp[32], cnt[32] from the route kernel
  const int* pair_slot;      // ATOM: [P]
  float* yw;                 // NAT: [kNatSplits][kNatMaxPairs][kDim]; every live entry is written
  int* done;                 // [0, 32): finished W13 units per expert; [32]: gate; [33]: claims
  __nv_bfloat16* out;        // [M * 8][kDim]
  const __nv_bfloat16* x;    // NAT: hidden_states [M][kDim]
  const int* ids;            // NAT: topk_ids [M][8]
  int M;
  int local_start;
  ShiftMul mul;
};

template <int NW, int RB, int TOKT, int NT, bool W13, bool NAT>
__device__ __forceinline__ void
epilogue(float (&acc)[RB][NT][4], const Unit& un, const GemmArgs& a, int lane, int warp);

template <int NW, int RB, int TOKT, int NT, bool W13, bool NAT>
__device__ __forceinline__ void consume_unit(
    const Unit& un,
    int& s,
    const uint8_t* ring,
    uint32_t full0,
    uint32_t empty0,
    const GemmArgs& a,
    int lane,
    int warp) {
  using C = Cfg<NW, RB, TOKT, NAT>;
  constexpr int CHAINS = RB * NT;
  constexpr int NACC = CHAINS >= 4 ? 1 : (CHAINS == 1 ? 4 : 2);
  const int g = lane >> 2, t = lane & 3;
  float acc[NACC][RB][NT][4];
#pragma unroll
  for (int x = 0; x < NACC; ++x)
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[x][i][j][q] = 0.f;

  for (int ks = 0; ks < un.nks; ++ks, ++s) {
    const int slot = s % C::NST;
    mbar_wait(full0 + 8 * slot, (s / C::NST) & 1);
    const uint8_t* wst = ring + slot * C::SLOT;
    const uint32_t xst = smem_addr(wst + C::WB);
#pragma unroll
    for (int tl = 0; tl < kTilesPerStage; ++tl) {
      uint32_t b[NT][8];
      if constexpr (NAT) {
        // Lane (g, t) takes k 16t .. 16t + 15 of tile tl for pair 8j + g: 32 contiguous bytes.
        const uint8_t* xp = wst + C::WB + (lane >> 2) * kXRow + tl * 128 + (lane & 3) * 32;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(xp + j * 8 * kXRow);
          const uint4 v1 = *reinterpret_cast<const uint4*>(xp + j * 8 * kXRow + 16);
          b[j][0] = v0.x, b[j][1] = v0.y, b[j][2] = v0.z, b[j][3] = v0.w;
          b[j][4] = v1.x, b[j][5] = v1.y, b[j][6] = v1.z, b[j][7] = v1.w;
        }
      } else {
        // B fragments: row (8j + lane % 8) of atom tl, chunks lane / 8 (+ 4), swizzled.
        const uint32_t xa = xst + tl * C::XAT + (lane & 7) * 128;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          ldsm_x4(b[j], xa + j * 1024 + (((lane >> 3) ^ (lane & 7)) << 4));
          ldsm_x4(b[j] + 4, xa + j * 1024 + ((((lane >> 3) + 4) ^ (lane & 7)) << 4));
        }
      }
#pragma unroll
      for (int i = 0; i < RB; ++i) {
        const uint8_t* tp = wst + (tl * C::NRB + warp + i * NW) * kTileBytes;
        const uint4 d = *reinterpret_cast<const uint4*>(tp + lane * 16);
        const uint32_t s2 = marlin_scale_pair(*reinterpret_cast<const uint16_t*>(tp + kCodeBytes + (t * 8 + g) * 2));
        const uint32_t sg = lo2(s2), sh = hi2(s2);
        const uint32_t q[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          uint32_t af[4];
          decode_codes(q[jj], sg, sh, af, a.mul);
#pragma unroll
          for (int j = 0; j < NT; ++j)
            mma16816(acc[(jj + i) % NACC][i][j], af[0], af[1], af[2], af[3], b[j][2 * jj], b[j][2 * jj + 1]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
  }

#pragma unroll
  for (int x = 1; x < NACC; ++x)
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[0][i][j][q] = add_preserving_subnormals(acc[0][i][j][q], acc[x][i][j][q]);
  epilogue<NW, RB, TOKT, NT, W13, NAT>(acc[0], un, a, lane, warp);
}

// Unit epilogue on the FP32 accumulators of rows (g, g + 8) of each of the warp's row blocks and
// tokens 8j + 2t + h, in stock Marlin's rounding: W13 writes SiLU(gate) * up to inter, W2 its BF16
// output rows (ATOM) or its k piece's FP32 partial (NAT).
template <int NW, int RB, int TOKT, int NT, bool W13, bool NAT>
__device__ __forceinline__ void
epilogue(float (&acc)[RB][NT][4], const Unit& un, const GemmArgs& a, int lane, int warp) {
  using C = Cfg<NW, RB, TOKT, NAT>;
  const int g = lane >> 2, t = lane & 3;
  const __nv_bfloat16 gs = a.global[un.e];
#pragma unroll
  for (int i = 0; i < RB; ++i) {
    const int rb = un.rt * C::NRB + warp + i * NW;  // row block within the expert
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * j + 2 * t + h;
        if (tok >= un.n) continue;
        const float lo = acc[i][j][h], hi = acc[i][j][2 + h];
        if constexpr (W13) {
          // Gate (row g) and up (row g + 8) of inter column 8 * rb + g.
          const int jcol = 8 * rb + g;
          const size_t idx = NAT ? (size_t)(un.p0 + tok) * kDim + jcol : act_index(un.p0 + tok, jcol);
          a.act_out[idx] = marlin_swiglu(finish_marlin_domain(lo, gs), finish_marlin_domain(hi, gs));
        } else if constexpr (NAT) {
          const int piece = un.ks0 / un.nks;
          float* dst = a.yw + ((size_t)piece * kNatMaxPairs + un.p0 + tok) * kDim + 16 * rb + g;
          dst[0] = lo;
          dst[8] = hi;
        } else {
          __nv_bfloat16* dst = a.out + (size_t)a.pair_slot[un.p0 + tok] * kDim + 16 * rb + g;
          dst[0] = finish_marlin_domain(lo, gs);
          dst[8] = finish_marlin_domain(hi, gs);
        }
      }
  }
}

// The same unit with wgmma (ATOM, 64-token tiles): warpgroup w takes the m64 tiles of row blocks
// {4w + q + NW i}, A (decoded weights) from registers, B (N tokens) straight from the swizzled
// atoms. A k tile's wgmmas run while the next tile is decoded into the other buffer.
template <int NW, int RB, int TOKT, int N, bool W13>
__device__ __forceinline__ void consume_unit_wg(
    const Unit& un,
    int& s,
    const uint8_t* ring,
    uint32_t full0,
    uint32_t empty0,
    const GemmArgs& a,
    int lane,
    int warp) {
  using C = Cfg<NW, RB, TOKT, false>;
  static_assert(NW % 4 == 0 && N <= TOKT && RB == 2, "wgmma path layout; sub-tiles alternate buffers by m64 tile");
  constexpr int NT = N / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[RB][N / 2];
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int k = 0; k < N / 2; ++k)
      acc[i][k] = 0.f;
  // Sub-tile (k tile tl, m64 tile i) n decodes into buffer n % 2 while sub-tile n - 1's wgmmas run.
  uint32_t A0[4][4], A1[4][4];
  auto decode_sub = [&](const uint8_t* wst, int tl, int i, uint32_t (&A)[4][4]) {
    const uint8_t* tp = wst + (tl * C::NRB + warp + i * NW) * kTileBytes;
    const uint4 d = *reinterpret_cast<const uint4*>(tp + lane * 16);
    const uint32_t s2 = marlin_scale_pair(*reinterpret_cast<const uint16_t*>(tp + kCodeBytes + (t * 8 + g) * 2));
    const uint32_t sg = lo2(s2), sh = hi2(s2);
    decode_codes(d.x, sg, sh, A[0], a.mul);
    decode_codes(d.y, sg, sh, A[1], a.mul);
    decode_codes(d.z, sg, sh, A[2], a.mul);
    decode_codes(d.w, sg, sh, A[3], a.mul);
  };
  auto issue = [&](float* d, uint32_t xatom, uint32_t (&A)[4][4]) {
    wgmma_fence();
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
      Wg<N>::mma(d, A[jj][0], A[jj][1], A[jj][2], A[jj][3], make_desc(xatom + jj * 32), 1);
    wgmma_commit();
  };
  auto keep = [&](uint32_t (&A)[4][4]) {
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        keep_r(A[jj][r]);
  };
  for (int ks = 0; ks < kNumStages; ++ks, ++s) {
    const int slot = s % C::NST;
    mbar_wait(full0 + 8 * slot, (s / C::NST) & 1);
    const uint8_t* wst = ring + slot * C::SLOT;
    const uint32_t xst = smem_addr(wst + C::WB);
#pragma unroll
    for (int tl = 0; tl < kTilesPerStage; ++tl) {
      if (tl > 0) {
        wgmma_wait<1>();
        keep(A0);
      }
      decode_sub(wst, tl, 0, A0);
      issue(acc[0], xst + tl * C::XAT, A0);
      if (tl > 0) {
        wgmma_wait<1>();
        keep(A1);
      }
      decode_sub(wst, tl, 1, A1);
      issue(acc[1], xst + tl * C::XAT, A1);
    }
    wgmma_wait<0>();
    keep(A0);
    keep(A1);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
  }
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int k = 0; k < N / 2; ++k)
      keep_f(acc[i][k]);
  float acc4[RB][NT][4];
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q)
        acc4[i][j][q] = acc[i][4 * j + q];
  epilogue<NW, RB, TOKT, NT, W13, false>(acc4, un, a, lane, warp);
}

template <int NW, int RB, int TOKT, bool W13, bool NAT>
__device__ __forceinline__ void consume_mma(
    const Unit& un,
    int& s,
    const uint8_t* ring,
    uint32_t full0,
    uint32_t empty0,
    const GemmArgs& a,
    int lane,
    int warp) {
  const int nt = (un.n + 7) >> 3;
  if (nt == 1) {
    consume_unit<NW, RB, TOKT, 1, W13, NAT>(un, s, ring, full0, empty0, a, lane, warp);
  } else if constexpr (TOKT >= 16) {
    if (nt == 2) {
      consume_unit<NW, RB, TOKT, 2, W13, NAT>(un, s, ring, full0, empty0, a, lane, warp);
    } else if constexpr (TOKT >= 32) {
      if (nt == 3)
        consume_unit<NW, RB, TOKT, 3, W13, NAT>(un, s, ring, full0, empty0, a, lane, warp);
      else
        consume_unit<NW, RB, TOKT, 4, W13, NAT>(un, s, ring, full0, empty0, a, lane, warp);
    }
  }
}

// Units of more than 32 tokens (ATOM's 64-token tiles) take wgmma, the rest mma.sync.
template <int NW, int RB, int TOKT, bool NAT>
__device__ __forceinline__ void consume(
    bool w13,
    const Unit& un,
    int& s,
    const uint8_t* ring,
    uint32_t full0,
    uint32_t empty0,
    const GemmArgs& g13,
    const GemmArgs& g2,
    int lane,
    int warp) {
  if constexpr (!NAT && TOKT > 32) {
    if (un.n > 32) {
      if (w13)
        consume_unit_wg<NW, RB, TOKT, 64, true>(un, s, ring, full0, empty0, g13, lane, warp);
      else
        consume_unit_wg<NW, RB, TOKT, 64, false>(un, s, ring, full0, empty0, g2, lane, warp);
      return;
    }
  }
  if (w13)
    consume_mma<NW, RB, TOKT, true, NAT>(un, s, ring, full0, empty0, g13, lane, warp);
  else
    consume_mma<NW, RB, TOKT, false, NAT>(un, s, ring, full0, empty0, g2, lane, warp);
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ void fence_acquire() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

// Expert pair tables from the scan of per-warp counts: off (pair offsets, padded to multiples of
// `align`), cnt, experts by pair count descending (ties by id) and the token-tile prefix in that
// order. One warp; lane = expert, c = its pair count.
__device__ __forceinline__ void expert_tables(int c, int align, int tok, int* off, int* stoff, int* sexp, int* cnt) {
  const int lane = threadIdx.x & 31;
  const int ca = (c + align - 1) / align * align;
  int incl = ca;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  off[lane] = incl - ca;
  if (lane == 31) off[kLocal] = incl;
  cnt[lane] = c;
  int r = 0;
  for (int e = 0; e < kLocal; ++e) {
    const int ce = __shfl_sync(0xffffffffu, c, e);
    r += (ce > c) || (ce == c && e < lane);
  }
  sexp[r] = lane;
  __syncwarp();
  const int tiles = (cnt[sexp[lane]] + tok - 1) / tok;
  int ti = tiles;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, ti, o);
    if (lane >= o) ti += v;
  }
  stoff[lane] = ti - tiles;
  if (lane == 31) stoff[kLocal] = ti;
}

// NAT: every CTA ranks the (token, slot) pairs by local expert the same deterministic way (stable
// within an expert, so all CTAs agree). The scratch (per-warp counts, pair codes) is ring slot 0,
// which no copy has touched yet. Leaves the expert tables in meta_s, each pair's token in ptok_s, and
// the pairs of token blockIdx.x, compacted to the front, in meta_s[144, 152) with their slot and
// expert (slot | expert << 16) in meta_s[152, 160).
template <int TOKT>
__device__ __forceinline__ void route_cta(const FusedArgs& a, int* meta_s, int* ptok_s, int* scratch) {
  int* wcnt = scratch;            // [8 ranking warps][33]
  int* ebase = scratch + 8 * 33;  // [kLocal]
  int* code = ebase + kLocal;     // [kNatMaxPairs]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_slots = a.M * kTopK;
  if (tid < kLocal) ebase[tid] = 0;
  for (int r0 = 0; r0 < n_slots; r0 += 256) {
    const int i = r0 + tid;
    int key = kLocal;
    if (tid < 256 && i < n_slots) {
      const int e = a.ids[i] - a.local_start;
      if ((unsigned)e < (unsigned)kLocal) key = e;
    }
    if (tid < 256) wcnt[warp * 33 + lane] = 0;
    __syncthreads();
    int rank_w = 0;
    if (tid < 256) {
      const unsigned mask = __match_any_sync(0xffffffffu, key);
      rank_w = __popc(mask & ((1u << lane) - 1u));
      if (key < kLocal && rank_w == 0) wcnt[warp * 33 + key] = __popc(mask);
    }
    __syncthreads();
    if (tid < kLocal) {
      int run = ebase[tid];
      for (int w = 0; w < 8; ++w) {
        const int c = wcnt[w * 33 + tid];
        wcnt[w * 33 + tid] = run;
        run += c;
      }
      ebase[tid] = run;
    }
    __syncthreads();
    if (tid < 256 && i < n_slots) code[i] = key < kLocal ? (key | ((wcnt[warp * 33 + key] + rank_w) << 8)) : -1;
    __syncthreads();
  }
  int* off = meta_s;
  if (warp == 0) expert_tables(ebase[lane], 1, TOKT, off, meta_s + 33, meta_s + 66, meta_s + 98);
  __syncthreads();
  for (int i = tid; i < n_slots; i += blockDim.x) {
    const int c = code[i];
    const int p = c >= 0 ? off[c & 255] + (c >> 8) : -1;
    if (p >= 0) ptok_s[p] = i >> 3;
    // A token's 8 slots are 8 aligned lanes of one warp.
    const unsigned grp = (__ballot_sync(__activemask(), p >= 0) >> (lane & 24)) & 0xFFu;
    const int j = i & 7, nv = __popc(grp), rank = __popc(grp & ((1u << j) - 1u));
    if ((i >> 3) == (int)blockIdx.x) {
      if (p >= 0) meta_s[144 + rank] = p, meta_s[152 + rank] = i | ((c & 255) << 16);
      if (j >= nv) meta_s[144 + j] = -1;
    }
  }
  // The scratch was written through the generic proxy; the ring's bulk copies come next.
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
}

// NAT combine: token blockIdx.x's expert rows are the sums of their W2 k pieces in yw, added in
// piece order without flushing subnormals, then rounded once (finish_marlin_domain) into the slot row.
template <int NW>
__device__ __forceinline__ void combine_nat(const FusedArgs& a, const int* meta_s, int tid) {
  constexpr int nthr = NW * 32;
  constexpr int CQ = kDim / (4 * nthr);
  static_assert(kDim % (4 * nthr) == 0, "combine columns");
#pragma unroll 1
  for (int k = 0; k < kTopK; ++k) {
    const int pair = meta_s[144 + k];
    if (pair < 0) break;  // the token's pairs are compacted to the front
    const int code = meta_s[152 + k];
    const __nv_bfloat16 gs = a.g2[code >> 16];
    float4 v[kNatSplits][CQ];
#pragma unroll
    for (int sp = 0; sp < kNatSplits; ++sp)
#pragma unroll
      for (int q = 0; q < CQ; ++q)
        v[sp][q] =
            __ldcg(reinterpret_cast<const float4*>(a.yw + ((size_t)sp * kNatMaxPairs + pair) * kDim) + tid + q * nthr);
    __nv_bfloat16* dst = a.out + (size_t)(code & 0xFFFF) * kDim;
#pragma unroll
    for (int q = 0; q < CQ; ++q) {
      float4 y = v[0][q];
#pragma unroll
      for (int sp = 1; sp < kNatSplits; ++sp) {
        y.x = add_preserving_subnormals(y.x, v[sp][q].x);
        y.y = add_preserving_subnormals(y.y, v[sp][q].y);
        y.z = add_preserving_subnormals(y.z, v[sp][q].z);
        y.w = add_preserving_subnormals(y.w, v[sp][q].w);
      }
      const __nv_bfloat162 o0 = __halves2bfloat162(finish_marlin_domain(y.x, gs), finish_marlin_domain(y.y, gs));
      const __nv_bfloat162 o1 = __halves2bfloat162(finish_marlin_domain(y.z, gs), finish_marlin_domain(y.w, gs));
      uint2 o;
      o.x = *reinterpret_cast<const uint32_t*>(&o0);
      o.y = *reinterpret_cast<const uint32_t*>(&o1);
      *reinterpret_cast<uint2*>(dst + 4 * (tid + q * nthr)) = o;
    }
  }
}

// One persistent kernel for both GEMMs. CTAs claim units from a global counter (the producer claims
// and passes the unit id to the consumers through shared memory, ordered by the first stage's
// mbarrier). A W2 unit's activations are loaded only once all W13 units of its expert are done, so
// W2 weights stream in while W13 drains. Needs every CTA resident: the grid is one CTA per SM, and
// the kernel never triggers its dependents early, so a PDL successor cannot take an SM it waits for.
template <int NW, int RB, int TOKT, bool NAT, bool kUsePDL>
__global__ void __launch_bounds__((NW + 1) * 32, 1) fused_kernel(const __grid_constant__ FusedArgs a) {
  using C = Cfg<NW, RB, TOKT, NAT>;
  static_assert(!NAT || NW >= 8, "in-kernel routing ranks 256 slots per round with eight warps");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* ring = smem_raw + ((1024u - (smem_addr(smem_raw) & 1023u)) & 1023u);  // wgmma: 1 KB atoms
  uint64_t* bars = reinterpret_cast<uint64_t*>(ring + C::NST * C::SLOT);
  int* meta_s = reinterpret_cast<int*>(bars + 2 * C::NST);
  int* uids = meta_s + 136;    // unit id of each claimed unit, by claim sequence number mod 8
  int* ptok_s = meta_s + 160;  // NAT: token of each pair
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t full0 = smem_addr(bars), empty0 = smem_addr(bars + C::NST);
  if (tid == 0) {
    for (int i = 0; i < C::NST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  device::PDLWaitPrimary<kUsePDL>();
  int* next = a.done + kLocal + 1;
  int u_pre = 0;
  if constexpr (NAT) {
    if (warp == NW && lane == 0) u_pre = atomicAdd(next, 1);  // the first claim overlaps routing
    route_cta<TOKT>(a, meta_s, ptok_s, reinterpret_cast<int*>(ring));
  } else {
    if (tid < 130) meta_s[tid] = a.meta[tid];
  }
  __syncthreads();
  const int* off = meta_s;
  const int* stoff = meta_s + 33;
  const int* sexp = meta_s + 66;
  constexpr int R13 = kRowBlocks13 / C::NRB, R2 = kRowBlocks2 / C::NRB;  // row tiles per expert
  const int U13 = stoff[kLocal] * R13, U = U13 + stoff[kLocal] * R2 * C::KSP;
  int s = 0;
  if (warp == NW) {
    if (lane != 0) return;
    const uint64_t pol_first = policy_evict_first();
    const uint64_t pol_last = policy_evict_last();
    // The next unit is claimed two stages before this one's last and its expert's readiness peeked
    // at the last, so neither round trip leaves ring slots idle between units.
    int u = NAT ? u_pre : atomicAdd(next, 1);
    int peek = 0;
    for (int seq = 0;; ++seq) {
      const int slot0 = s % C::NST;
      if (u >= U) {
        // No more work: complete the next stage's barrier with no data and an end marker.
        uids[seq & 7] = -1;
        mbar_wait(empty0 + 8 * slot0, ((s / C::NST) & 1) ^ 1);
        mbar_arrive(full0 + 8 * slot0);
        break;
      }
      int u_next = U;
      uids[seq & 7] = u;
      const bool w13 = u < U13;
      const Unit un = unit_of<C::KSP>(u, U13, off, stoff, sexp, R13, R2, TOKT);
      const int nrb = w13 ? kRowBlocks13 : kRowBlocks2;
      const uint8_t* wsrc = (w13 ? a.w13 : a.w2) +
                            ((size_t)un.e * kNumStages * kTilesPerStage * nrb + (size_t)un.rt * C::NRB) * kTileBytes;
      const __nv_bfloat16* xsrc = (w13 ? a.xs : a.inter) + (size_t)un.p0 * kAtom;
      if (!w13) {
        const int need = R13 * un.te;
        if (peek >= need) {
          fence_acquire();  // the relaxed peek saw every W13 unit of the expert published
        } else {
          while (ld_acquire(a.done + un.e) < need)
            __nanosleep(256);
        }
        fence_proxy_async();
      }
      int peek_next = 0;
      const uint64_t wpol = un.last ? pol_first : pol_last;
      const uint32_t xbytes = un.n * (NAT ? kStageK * 2 : 128);
      const uint32_t bytes = C::WB + (NAT ? 1 : kAtomsPerStage) * xbytes;
      constexpr uint32_t kSlab = C::NRB * kTileBytes;  // one k tile of the unit's row blocks
      for (int ks = un.ks0; ks < un.ks0 + un.nks; ++ks, ++s) {
        const int slot = s % C::NST;
        mbar_wait(empty0 + 8 * slot, ((s / C::NST) & 1) ^ 1);
        const uint32_t dst = smem_addr(ring + slot * C::SLOT);
        const uint32_t bar = full0 + 8 * slot;
        mbar_expect_tx(bar, bytes);
#pragma unroll
        for (int tl = 0; tl < kTilesPerStage; ++tl)
          bulk_g2s_hint(
              dst + tl * kSlab, wsrc + ((size_t)ks * kTilesPerStage + tl) * nrb * kTileBytes, kSlab, bar, wpol);
        if constexpr (NAT) {
          // One 512-byte row per pair: W13 reads hidden_states rows directly, W2 the pairs' inter rows.
          for (int r = 0; r < un.n; ++r) {
            const __nv_bfloat16* src =
                w13 ? a.x + (size_t)ptok_s[un.p0 + r] * kDim : a.inter + (size_t)(un.p0 + r) * kDim;
            bulk_g2s_hint(dst + C::WB + r * kXRow, src + ks * kStageK, kStageK * 2, bar, pol_last);
          }
        } else {
#pragma unroll
          for (int c = 0; c < kAtomsPerStage; ++c)
            bulk_g2s_hint(
                dst + C::WB + c * C::XAT,
                xsrc + (size_t)(ks * kAtomsPerStage + c) * (kMaxSlots * kAtom),
                xbytes,
                bar,
                pol_last);
        }
        if (ks == un.ks0 + un.nks - 2) u_next = atomicAdd(next, 1);
        if (ks == un.ks0 + un.nks - 1 && u_next < U && u_next >= U13)
          peek_next = ld_relaxed(a.done + unit_of<C::KSP>(u_next, U13, off, stoff, sexp, R13, R2, TOKT).e);
      }
      peek = peek_next;
      u = u_next;
    }
    return;
  }

  GemmArgs g13, g2;
  g13.global = a.g13;
  g2.global = a.g2;
  g13.act_out = g2.act_out = a.inter;
  g13.out = g2.out = a.out;
  g13.pair_slot = g2.pair_slot = a.pair_slot;
  g13.yw = g2.yw = a.yw;
  g13.mul = g2.mul = a.mul;
  constexpr int nthr = NW * 32;
  for (int seq = 0;; ++seq) {
    mbar_wait(full0 + 8 * (s % C::NST), (s / C::NST) & 1);
    const int u = uids[seq & 7];
    if (u < 0) break;
    const bool w13 = u < U13;
    const Unit un = unit_of<C::KSP>(u, U13, off, stoff, sexp, R13, R2, TOKT);
    consume<NW, RB, TOKT, NAT>(w13, un, s, ring, full0, empty0, g13, g2, lane, warp);
    if (w13) {
      // Publish the W13 unit at once (W2 units of its expert wait on it): every thread fences its
      // own stores, then one thread bumps the expert's counter.
      __threadfence();
      asm volatile("bar.sync 15, %0;\n" ::"r"(nthr) : "memory");
      if (tid == 0) atomicAdd(a.done + un.e, 1);
    }
  }
  if constexpr (NAT) {
    __threadfence();
    asm volatile("bar.sync 15, %0;\n" ::"r"(nthr) : "memory");
    if (tid == 0) {
      // A generation gate: the CTAs of one call add kGateSpan in total after their last units (CTA 0
      // the remainder), and the counter is never reset, so this call's target follows from the value
      // the add returns; kGateSpan divides 2^32, which keeps that true across the wrap. All CTAs past
      // it means every W2 partial is in yw and no claim or readiness load is left: CTA 0 then clears
      // the claim and W13 counters for the next call.
      const unsigned add = blockIdx.x == 0 ? kGateSpan - gridDim.x + 1 : 1u;
      const unsigned old = atomicAdd(reinterpret_cast<unsigned*>(a.done + kLocal), add);
      const unsigned target = (old & ~(kGateSpan - 1)) + kGateSpan;
      while ((int)((unsigned)ld_acquire(a.done + kLocal) - target) < 0)
        __nanosleep(64);
      if (blockIdx.x == 0) {
        for (int i = 0; i < kLocal; ++i)
          a.done[i] = 0;
        a.done[kLocal + 1] = 0;
      }
    }
    asm volatile("bar.sync 15, %0;\n" ::"r"(nthr) : "memory");
    if ((int)blockIdx.x < a.M) combine_nat<NW>(a, meta_s, tid);
  }
}

// ATOM: every CTA ranks the (token, slot) pairs by local expert the same deterministic way (stable
// within an expert), then copies its share of the routed token rows into the act_index layout;
// CTA 0 writes the expert tables, each pair's slot, and resets the fused kernel's counters.
__global__ void __launch_bounds__(1024) route_kernel(
    const int* __restrict__ ids,
    const __nv_bfloat16* __restrict__ x,
    int* meta,
    int* pair_slot,
    int* done,
    __nv_bfloat16* __restrict__ xs,
    int n_slots,
    int local_start,
    int tok) {
  __shared__ int wcnt[32][kLocal + 1];
  __shared__ int ebase[kLocal];
  __shared__ int ebase_next[kLocal];
  __shared__ int tables[kMeta];
  __shared__ int code[kMaxSlots];
  __shared__ int ptok[kMaxSlots];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < kLocal) ebase[tid] = 0;
  for (int r0 = 0; r0 < n_slots; r0 += 1024) {
    const int i = r0 + tid;
    int key = kLocal;
    if (i < n_slots) {
      const int e = ids[i] - local_start;
      if ((unsigned)e < (unsigned)kLocal) key = e;
    }
    wcnt[warp][lane] = 0;
    __syncthreads();
    const unsigned mask = __match_any_sync(0xffffffffu, key);
    const int rank_w = __popc(mask & ((1u << lane) - 1u));
    if (key < kLocal && rank_w == 0) wcnt[warp][key] = __popc(mask);
    __syncthreads();
    {
      // Warp e scans expert e's per-warp counts (lane = source warp).
      const int c = wcnt[lane][warp];
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
      }
      const int base = ebase[warp];
      wcnt[lane][warp] = base + incl - c;
      __syncwarp();
      if (lane == 31) ebase_next[warp] = base + incl;
    }
    __syncthreads();
    if (tid < kLocal) ebase[tid] = ebase_next[tid];
    if (i < n_slots) code[i] = key < kLocal ? (key | ((wcnt[warp][key] + rank_w) << 8)) : -1;
    __syncthreads();
  }
  // Each expert's pairs start at a multiple of 8 (the atom swizzle phase).
  if (warp == 0) expert_tables(ebase[lane], 8, tok, tables, tables + 33, tables + 66, tables + 98);
  __syncthreads();
  const int* off_s = tables;
  const bool lead = blockIdx.x == 0;
  if (lead && tid < 130) meta[tid] = tables[tid];
  if (lead && tid <= kLocal + 1) done[tid] = 0;
  for (int i = tid; i < kMaxSlots; i += blockDim.x)
    ptok[i] = -1;
  __syncthreads();
  for (int i = tid; i < n_slots; i += blockDim.x) {
    const int c = code[i];
    const int p = c >= 0 ? off_s[c & 255] + (c >> 8) : -1;
    if (p >= 0) {
      ptok[p] = i >> 3;
      if (lead) pair_slot[p] = i;
    }
  }
  __syncthreads();
  const int P = off_s[kLocal];
  const int pb = (int)((long long)blockIdx.x * P / gridDim.x);
  const int pe = (int)((long long)(blockIdx.x + 1) * P / gridDim.x);
  // Eight consecutive k per item (one 16-byte load): k = 64 at + 16 t + 4 jj + r with t = c / 2 and
  // jj = 2 (c % 2) + {0, 1}; each (jj, r / 2) pair of values goes to stored position 16 jj + 8 (r / 2)
  // + 2t of the atom row (atom_pos).
  for (int idx = tid; idx < (pe - pb) * (kDim / 8); idx += blockDim.x) {
    const int p = pb + idx / (kDim / 8), ch = idx % (kDim / 8);
    const int tk = ptok[p];
    if (tk < 0) continue;
    const int at = ch >> 3, c = ch & 7, t = c >> 1, jj0 = 2 * (c & 1);
    const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)tk * kDim + 64 * at + 8 * c);
    uint32_t* row = reinterpret_cast<uint32_t*>(xs + (size_t)at * (kMaxSlots * kAtom) + (size_t)p * kAtom);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int chunk = 2 * (jj0 + (q >> 1)) + (q & 1);  // 16 jj + 8 rh = 8 * chunk
      row[(((chunk ^ (p & 7)) << 3) + 2 * t) >> 1] = w[q];
    }
  }
}

// Configurations measured on H200 (bs = tokens): NAT 16 warps x 256 rows, 16-token tiles won at 8
// and 32 tokens and tied at 16; ATOM 8 warps x 256 rows, 64-token tiles with wgmma above 32 tokens.
using NatCfg = Cfg<16, 1, 16, true>;
using AtomCfg = Cfg<8, 2, 64, false>;

}  // namespace sglang::muse_nvfp4::decode

namespace sglang {

/// \brief Hopper NVFP4 MoE for up to 480 tokens: per-slot BF16 expert outputs of the local experts.
/// \param x        [M, 4096] BF16 expert input (pre_expert_norm already applied).
/// \param ids      [M, 8] int32 global expert ids; ids outside this rank's experts are skipped.
/// \param w13, w2  Banks from MuseNvfp4PackBank (uint8).
/// \param g13, g2  [32] BF16 global scales from nvfp4_marlin_process_global_scale.
/// \param xs, inter [4096 * 4096] BF16 activation workspaces.
/// \param yw       [4 * 512 * 4096] FP32 workspace for the NAT W2 k-piece partials.
/// \param iws      [kMeta + kMaxSlots + 128] int32 workspace; zero before the first call.
/// \param out      [M, 8, 4096] BF16; rows of non-local slots are left unwritten.
template <bool kUsePDL>
struct MuseNvfp4DecodeMoe {
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView g13,
      tvm::ffi::TensorView g2,
      tvm::ffi::TensorView xs,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView yw,
      tvm::ffi::TensorView iws,
      tvm::ffi::TensorView out,
      int64_t local_start) {
    using namespace host;
    using namespace muse_nvfp4;
    using namespace muse_nvfp4::decode;
    SymbolicSize M{"num_tokens"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kDim}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({M, kTopK, kDim}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({kLocal * kNumStages * kTilesPerStage * kRowBlocks13 * kTileBytes})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(w13);
    TensorMatcher({kLocal * kNumStages * kTilesPerStage * kRowBlocks2 * kTileBytes})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(w2);
    TensorMatcher({kLocal}).with_dtype<bf16_t>().with_device(device_).verify(g13);
    TensorMatcher({kLocal}).with_dtype<bf16_t>().with_device(device_).verify(g2);
    TensorMatcher({kMaxSlots * kDim}).with_dtype<bf16_t>().with_device(device_).verify(xs);
    TensorMatcher({kMaxSlots * kDim}).with_dtype<bf16_t>().with_device(device_).verify(inter);
    TensorMatcher({kNatSplits * kNatMaxPairs * kDim}).with_dtype<fp32_t>().with_device(device_).verify(yw);
    TensorMatcher({kMeta + kMaxSlots + 128}).with_dtype<int32_t>().with_device(device_).verify(iws);
    const int num_tokens = static_cast<int>(M.unwrap());
    RuntimeCheck(num_tokens * kTopK + 8 * kLocal <= kMaxSlots, "too many tokens: ", num_tokens);
    if (num_tokens == 0) return;
    const DLDevice device = device_.unwrap();
    const int sm_count = static_cast<int>(runtime::get_sm_count(device.device_id));

    int* meta = static_cast<int*>(iws.data_ptr());
    FusedArgs a{};
    a.w13 = static_cast<const uint8_t*>(w13.data_ptr());
    a.w2 = static_cast<const uint8_t*>(w2.data_ptr());
    a.g13 = static_cast<const __nv_bfloat16*>(g13.data_ptr());
    a.g2 = static_cast<const __nv_bfloat16*>(g2.data_ptr());
    a.xs = static_cast<const __nv_bfloat16*>(xs.data_ptr());
    a.inter = static_cast<__nv_bfloat16*>(inter.data_ptr());
    a.meta = meta;
    a.pair_slot = meta + kMeta;
    a.yw = static_cast<float*>(yw.data_ptr());
    a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    a.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    a.ids = static_cast<const int*>(ids.data_ptr());
    a.M = num_tokens;
    a.local_start = static_cast<int>(local_start);
    a.mul = ShiftMul{64u, 4u};
    // The NAT combine gives each token its own CTA.
    if (num_tokens <= kNatMaxTokens && num_tokens <= sm_count) {
      a.done = meta + kMeta + kMaxSlots + 64;
      launch_fused<NatCfg>(a, sm_count, device);
    } else {
      a.done = meta + kMeta + kMaxSlots;
      LaunchKernel(sm_count, 1024, device)(
          route_kernel,
          a.ids,
          a.x,
          meta,
          meta + kMeta,
          a.done,
          const_cast<__nv_bfloat16*>(a.xs),
          num_tokens * kTopK,
          a.local_start,
          AtomCfg::TOK);
      launch_fused<AtomCfg>(a, sm_count, device);
    }
  }

 private:
  template <class C>
  static void launch_fused(const muse_nvfp4::decode::FusedArgs& a, int grid, DLDevice device) {
    using namespace muse_nvfp4::decode;
    constexpr auto kernel = fused_kernel<C::kWarps, C::kRowBlocks, C::TOK, C::kNat, kUsePDL>;
    static const bool attr_set = [] {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
      return true;
    }();
    (void)attr_set;
    host::LaunchKernel(grid, C::THREADS, device, C::SMEM).enable_pdl(kUsePDL)(kernel, a);
  }
};

/// \brief Packs one GEMM's experts into the engines' bank (layout in nvfp4_common.cuh).
/// \param weight  [E, N, 2048] uint8 E2M1 codes; for W13 the N rows are [gate; up].
/// \param scale   [E, N, 256] E4M3 group scales, as uint8.
/// \param lut     [256] uint8 stock Marlin scale byte of each E4M3 byte.
/// \param bank    [E * N * 2304] uint8, the same byte count as weight and scale together.
/// \param gate_up W13: interleave gate and up rows per 16-row block.
struct MuseNvfp4PackBank {
  static void
  run(tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView lut,
      tvm::ffi::TensorView bank,
      bool gate_up) {
    using namespace host;
    using namespace muse_nvfp4;
    SymbolicSize E{"num_experts"}, N{"rows"}, B{"bank_bytes"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({E, N, kDim / 2}).with_dtype<uint8_t>().with_device(device_).verify(weight);
    TensorMatcher({E, N, kDim / 16}).with_dtype<uint8_t>().with_device(device_).verify(scale);
    TensorMatcher({256}).with_dtype<uint8_t>().with_device(device_).verify(lut);
    TensorMatcher({B}).with_dtype<uint8_t>().with_device(device_).verify(bank);
    const int n = static_cast<int>(N.unwrap());
    const size_t tiles = static_cast<size_t>(E.unwrap()) * 64 * (n / 16);
    RuntimeCheck(n % 16 == 0, "rows must be a multiple of 16: ", n);
    RuntimeCheck(static_cast<size_t>(B.unwrap()) == tiles * kTileBytes, "bank bytes: ", B.unwrap());
    if (tiles == 0) return;
    const DLDevice device = device_.unwrap();
    const size_t sms = static_cast<size_t>(runtime::get_sm_count(device.device_id));
    const int grid = static_cast<int>(std::min((tiles + 7) / 8, sms * 16));
    LaunchKernel(grid, 256, device)(
        gate_up ? pack_bank_kernel<true> : pack_bank_kernel<false>,
        static_cast<const uint8_t*>(weight.data_ptr()),
        static_cast<const uint8_t*>(scale.data_ptr()),
        static_cast<const uint8_t*>(lut.data_ptr()),
        static_cast<uint8_t*>(bank.data_ptr()),
        n,
        tiles);
  }
};

}  // namespace sglang
