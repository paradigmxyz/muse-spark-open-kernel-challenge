// NVFP4 MoE prefill engine on Hopper: one persistent wgmma GEMM per expert projection.
//
// A route kernel groups the (token, slot) pairs of the local experts into rows (each expert's
// rows start at a multiple of 8), a gather copies every pair's activation into k-permuted,
// 128B-swizzled atoms [64][rcap][64], and moe_gemm_kernel runs W13 (into inter atoms, SwiGLU in
// the epilogue) then W2 (into the per-slot BF16 rows [T * 8, 4096] stock Marlin produces), both in
// stock Marlin's rounding domain (nvfp4_common.cuh).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "nvfp4_common.cuh"
#include <cstdint>
#include <utility>

namespace sglang::muse_nvfp4::prefill {

constexpr int kLocal = 32;
constexpr int kNumKBlocks = kDim / 64;
constexpr int kPlanInts = 98;    // off[33], cnt[32], tpre[33]
constexpr int kTileTable = 320;  // tiles per CTA kept in shared memory (256 suffice at T = 16384)

// moe_gemm_kernel's shape: NW consumer warpgroups of one m64 block of weight rows each, tiles of up
// to BN routes, a ring of STAGES k-blocks refilled LAG k-blocks late.
template <int NW_, int BN_, int STAGES_, int LAG_>
struct Cfg {
  static constexpr int NW = NW_, BN = BN_, STAGES = STAGES_, LAG = LAG_;
  static constexpr int BM = 64 * NW;                    // weight rows per tile
  static constexpr int W_STAGE = BM / 16 * kTileBytes;  // BM rows x 64 k of the bank
  static constexpr int X_STAGE = BN * 128;              // BN rows x 64 k, bf16, 128B-swizzled
  static constexpr int SMEM =
      1024 + STAGES * (X_STAGE + W_STAGE) + 2 * STAGES * 8 + kTileTable * 32 + (kPlanInts + 2) * 4 + 64;
};
using CfgA = Cfg<4, 128, 8, 3>;  // 256 x 128 tiles

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_wait_loop(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra.uni DONE;\n"
      "bra.uni LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

struct MoeArgs {
  const uint8_t* w;         // bank of this projection
  const __nv_bfloat16* gs;  // [kLocal] processed global scales
  const __nv_bfloat16* x;   // [kNumKBlocks][rcap][64], k-permuted and swizzled
  const int* plan;
  __nv_bfloat16* out;   // W13: inter atoms like x; W2: [T * 8][kDim] slot rows
  const int* row_slot;  // W2: token * 8 + slot of each route row
  int rcap;
};

template <int BN>
__device__ __forceinline__ void
decode(int tt, const int* s_off, const int* s_cnt, const int* s_tpre, int& e, int& row0, int& rows) {
  int lo = 0;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    if (lo + step < 32 && s_tpre[lo + step] <= tt) lo += step;
  e = lo;
  const int j = tt - s_tpre[lo];
  row0 = s_off[lo] + j * BN;
  rows = min(BN, s_cnt[lo] - j * BN);
}

// Tiles per expert: K::BM-row tiles of the (G1 ? 8192 : 4096)-row weights; row blocks per expert.
template <class K, bool G1>
struct Nf {
  static constexpr int rows = G1 ? 2 * kDim : kDim;
  static constexpr int value = rows / K::BM;
  static constexpr int row_blocks = rows / 16;
};

// One entry per tile of this CTA (tiles blockIdx.x + j * gridDim.x): expert * NF + feature tile,
// first route row, route count.
struct TileInfo {
  int chunk, row0, rows, pad;
};
// A tile's k-block 0 source offsets in bytes (bank, routes) and its route bytes per k-block.
struct LoadInfo {
  uint32_t w, x, xbytes, pad;
};

struct TileCtx {
  uint32_t sX, sW;  // shared-window addresses of the stage buffers
  uint32_t full0, empty0;
  uint32_t desc_lo;  // low word of stage 0's X descriptor
  uint32_t s_ld;     // shared-window address of the loader's table (see load_info)
  const TileInfo* s_tiles;
  const int* s_plan;
  int ntiles;  // tiles of this CTA
  bool live;   // true, but opaque to the compilers (see run_tile)
};

// Tile j of this CTA: a route tile's feature tiles run side by side, so the CTAs read its routes together.
template <class K, bool G1>
__device__ __forceinline__ TileInfo make_tile(int j, const int* s_plan) {
  constexpr int NF = Nf<K, G1>::value;
  const int idx = blockIdx.x + j * gridDim.x;
  int e, row0, rows;
  decode<K::BN>(idx / NF, s_plan, s_plan + 33, s_plan + 65, e, row0, rows);
  return TileInfo{e * NF + idx % NF, row0, rows, 0};
}

template <class K, bool G1>
__device__ __forceinline__ TileInfo tile_info(int j, const TileCtx& C) {
  if (j < kTileTable) return C.s_tiles[j];
  return make_tile<K, G1>(j, C.s_plan);
}

// The bank offset of k-block kb is (expert * 64 + kb) * row_blocks + first row block, in tiles.
template <class K, bool G1>
__device__ __forceinline__ LoadInfo make_load_info(const TileInfo& t) {
  constexpr int NF = Nf<K, G1>::value, RB = Nf<K, G1>::row_blocks;
  const uint32_t e = t.chunk / NF, ft = t.chunk % NF;
  return LoadInfo{
      (e * kNumKBlocks * RB + ft * (K::BM / 16)) * kTileBytes,
      (uint32_t)t.row0 * 128u,
      (uint32_t)((t.rows + 15) & ~15) * 128u,
      0};
}

template <class K, bool G1>
__device__ __forceinline__ LoadInfo load_info(int j, const TileCtx& C) {
  if (j >= kTileTable) return make_load_info<K, G1>(tile_info<K, G1>(j, C));
  LoadInfo v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.w), "=r"(v.x), "=r"(v.xbytes), "=r"(v.pad)
               : "r"(C.s_ld + 16 * j));
  return v;
}

// Issues the bulk copies of the CTA's n-th k-block (tile n / kNumKBlocks of its sequence). Stateless,
// so whichever warp frees a stage can refill it. The stage was last used by k-block n - STAGES; all
// consumer warps must have released it.
template <class K, bool G1>
__device__ __forceinline__ void issue_load(uint32_t n, const MoeArgs& a, const TileCtx& C) {
  const int j = (int)(n / kNumKBlocks);
  if (j >= C.ntiles) return;
  const LoadInfo L = load_info<K, G1>(j, C);
  const uint32_t kb = n % kNumKBlocks, stage = n % K::STAGES;
  mbar_wait_loop(C.empty0 + 8 * stage, ((n / K::STAGES) & 1u) ^ 1u);
  const uint32_t fb = C.full0 + 8 * stage;
  mbar_expect_tx(fb, K::W_STAGE + L.xbytes);
  bulk_g2s(C.sW + stage * K::W_STAGE, a.w + L.w + (size_t)kb * Nf<K, G1>::row_blocks * kTileBytes, K::W_STAGE, fb);
  bulk_g2s(
      C.sX + stage * K::X_STAGE, reinterpret_cast<const uint8_t*>(a.x) + L.x + (size_t)kb * a.rcap * 128, L.xbytes, fb);
}

__device__ __forceinline__ void keep_kblock(uint32_t (&A)[4][4]) {
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int r = 0; r < 4; ++r)
      keep_r(A[s][r]);
}

// Stage-specialized forms: S = n % STAGES is known at compile time (n is a multiple of kNumKBlocks
// at every tile start and kNumKBlocks % STAGES == 0), so the ring addressing folds into immediates.
template <class K, int N, int S>
__device__ __forceinline__ void issue_kblock_s(float (&acc)[K::BN / 2], const uint32_t (&A)[4][4], const TileCtx& C) {
  const uint32_t lo = C.desc_lo + S * (K::X_STAGE >> 4);
  wgmma_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint64_t desc;
    asm("mov.b64 %0, {%1, %2};\n" : "=l"(desc) : "r"(lo + 2 * s), "r"(0x40000040u));
    Wg<N>::mma(acc, A[s][0], A[s][1], A[s][2], A[s][3], desc, 1);
  }
  wgmma_commit();
}

// release_and_load for k-block m in stage S.
template <class K, bool G1, int S>
__device__ __forceinline__ void
release_and_load_s(const MoeArgs& a, const TileCtx& C, uint32_t m, int w, int t_wg, int lane) {
  static_assert(K::STAGES - K::LAG >= 3 && K::STAGES % K::NW == 0, "ring and loader rotation");
  if (lane == 0) mbar_arrive(C.empty0 + 8 * S);
  if (w == S % K::NW && t_wg == (int)((m / K::NW) % 4) * 32) issue_load<K, G1>(m + K::STAGES - K::LAG, a, C);
  __syncwarp();
}

// The A fragments of k-block n in stage S: this thread's word of each k16 step and its row block's
// scale pair, shared by the four steps (see nvfp4_common.cuh). wbase / sbase: offsets in stage 0.
template <class K, int S>
__device__ __forceinline__ void
prep_kblock_s(uint32_t (&A)[4][4], const TileCtx& C, uint32_t ph, uint32_t wbase, uint32_t sbase) {
  mbar_wait_loop(C.full0 + 8 * S, ph);
  uint4 wv;
  uint32_t sv;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
               : "r"(wbase + S * K::W_STAGE));
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(sv) : "r"(sbase + S * K::W_STAGE));
  const uint32_t s2 = marlin_scale_pair(sv);
  const uint32_t sg = lo2(s2), sh = hi2(s2);
  decode_codes(wv.x, sg, sh, A[0]);
  decode_codes(wv.y, sg, sh, A[1]);
  decode_codes(wv.z, sg, sh, A[2]);
  decode_codes(wv.w, sg, sh, A[3]);
}

// k-block n = (ring pass base) + J in stage J: issue its wgmmas from cur, then, while they run,
// release k-block n - 1 and convert n + 1 into nxt; n retires before n + 1 is issued.
template <class K, int N, int J, bool G1>
__device__ __forceinline__ void kblock_step_s(
    float (&acc)[K::BN / 2],
    uint32_t (&cur)[4][4],
    uint32_t (&nxt)[4][4],
    const MoeArgs& a,
    const TileCtx& C,
    uint32_t n,
    uint32_t ph,
    bool release_prev,
    bool has_next,
    uint32_t wbase,
    uint32_t sbase,
    int w,
    int lane,
    int t_wg) {
  constexpr int S = K::STAGES;
  issue_kblock_s<K, N, J>(acc, cur, C);
  if (release_prev) release_and_load_s<K, G1, (J + S - 1) % S>(a, C, n - 1, w, t_wg, lane);
  if (has_next) prep_kblock_s<K, (J + 1) % S>(nxt, C, J + 1 < S ? ph : ph ^ 1u, wbase, sbase);
  wgmma_wait<0>();
  keep_kblock(cur);
}

// Consumer warpgroup w owns m64 block w of the tile: row blocks 4w + q of its 16. Two fragment
// buffers alternate so each warpgroup dequantizes k-block n + 1 while its own k-block n wgmmas run.
template <class K, int N, bool G1>
__device__ __forceinline__ void run_tile(
    float (&acc)[K::BN / 2],
    const MoeArgs& a,
    const TileCtx& C,
    uint32_t& n,
    int w,
    int q,
    int lane,
    int t_wg,
    const TileInfo& t) {
  const int e = t.chunk / Nf<K, G1>::value, ft = t.chunk % Nf<K, G1>::value, row0 = t.row0, rows = t.rows;
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    acc[i] = 0.f;
  uint32_t A0[4][4], A1[4][4];
  constexpr int S = K::STAGES;
  static_assert(kNumKBlocks % S == 0 && S % 2 == 0, "a tile starts in stage 0; buffers alternate per k-block");
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t tile = C.sW + (4 * w + q) * kTileBytes;
  const uint32_t wbase = tile + lane * 16;
  const uint32_t sbase = tile + kCodeBytes + (tq * 8 + g) * 2;
  uint32_t ph = (n / S) & 1u;
  prep_kblock_s<K, 0>(A0, C, ph, wbase, sbase);
  // has_next is always a run-time test: with the conversion of k-block n + 1 in its own block,
  // ptxas keeps it above k-block n's wait (else it sinks it under the wait, and it no longer
  // overlaps the MMAs).
  auto step = [&]<int J>(std::integral_constant<int, J>, bool first, bool last) {
    if constexpr (J % 2 == 0)
      kblock_step_s<K, N, J, G1>(
          acc, A0, A1, a, C, n + J, ph, J > 0 || !first, C.live && (J < S - 1 || !last), wbase, sbase, w, lane, t_wg);
    else
      kblock_step_s<K, N, J, G1>(
          acc, A1, A0, a, C, n + J, ph, J > 0 || !first, C.live && (J < S - 1 || !last), wbase, sbase, w, lane, t_wg);
  };
  auto ring_pass = [&]<int... J>(std::integer_sequence<int, J...>, bool first, bool last) {
    (step(std::integral_constant<int, J>{}, first, last), ...);
  };
#pragma unroll 1
  for (int it = 0; it < kNumKBlocks / S; ++it, n += S, ph ^= 1u)
    ring_pass(std::make_integer_sequence<int, S>{}, it == 0, it == kNumKBlocks / S - 1);
  release_and_load_s<K, G1, S - 1>(a, C, n - 1, w, t_wg, lane);
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    keep_f(acc[i]);

  // Rows g (gate) and g + 8 (up) of row block 16 ft + 4w + q, for routes c + h.
  const __nv_bfloat16 gs = a.gs[e];
  const int rb = (K::BM / 16) * ft + 4 * w + q;
#pragma unroll
  for (int i = 0; i < N / 8; ++i) {
    const int c = 8 * i + 2 * tq;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (c + h >= rows) continue;
      const int row = row0 + c + h;
      const __nv_bfloat16 lo = finish_marlin_domain(acc[4 * i + h], gs);
      const __nv_bfloat16 hi = finish_marlin_domain(acc[4 * i + 2 + h], gs);
      if constexpr (G1) {
        const int col = 8 * rb + g, pos = atom_pos(col & 63);
        a.out[((size_t)(col >> 6) * a.rcap + row) * 64 + ((((pos >> 3) ^ (row & 7)) << 3) | (pos & 7))] =
            marlin_swiglu(lo, hi);
      } else {
        __nv_bfloat16* dst = a.out + (size_t)a.row_slot[row] * kDim + 16 * rb + g;
        dst[0] = lo;
        dst[8] = hi;
      }
    }
  }
}

// Consumer warpgroups only, no producer warpgroup: a wgmma kernel's register budget is
// 65536 / (threads rounded up to 128), and ptxas does not raise it for setmaxnreg.inc.
template <class K, bool G1>
__global__ void __launch_bounds__(128 * K::NW, 1) moe_gemm_kernel(const __grid_constant__ MoeArgs a) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  TileCtx C;
  C.sX = smem_u32(smem);
  C.sW = C.sX + K::STAGES * K::X_STAGE;
  C.desc_lo = ((C.sX & 0x3FFFFu) >> 4) | (1u << 16);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + K::STAGES * (K::X_STAGE + K::W_STAGE));
  TileInfo* s_tiles = reinterpret_cast<TileInfo*>(bars + 2 * K::STAGES);
  LoadInfo* s_ld = reinterpret_cast<LoadInfo*>(s_tiles + kTileTable);
  int* s_plan = reinterpret_cast<int*>(s_ld + kTileTable);
  C.s_ld = smem_u32(s_ld);
  C.s_tiles = s_tiles;
  C.s_plan = s_plan;
  C.full0 = smem_u32(bars);
  C.empty0 = smem_u32(bars + K::STAGES);
  if (threadIdx.x == 0) {
    for (int i = 0; i < K::STAGES; ++i) {
      mbar_init(C.full0 + 8 * i, 1);
      mbar_init(C.empty0 + 8 * i, 4 * K::NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = threadIdx.x; i < kPlanInts; i += blockDim.x)
    s_plan[i] = a.plan[i];
  __syncthreads();
  const int total = s_plan[97] * Nf<K, G1>::value;
  C.ntiles = total > (int)blockIdx.x ? (total - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  C.live = a.rcap > 0;
  for (int j = threadIdx.x; j < min(C.ntiles, kTileTable); j += blockDim.x) {
    s_tiles[j] = make_tile<K, G1>(j, s_plan);
    s_ld[j] = make_load_info<K, G1>(s_tiles[j]);
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (uint32_t i = 0; i < K::STAGES - K::LAG; ++i)
      issue_load<K, G1>(i, a, C);
  __syncwarp();
  const int w = threadIdx.x >> 7;
  const int t_wg = threadIdx.x & 127, q = t_wg >> 5, lane = threadIdx.x & 31;
  uint32_t n = 0;
  float acc[K::BN / 2];
  for (int j = 0; j < C.ntiles; ++j) {
    const TileInfo t = tile_info<K, G1>(j, C);
    static_assert(K::BN == 128, "tile widths below");
    // 32-route steps keep the unrolled kernel's code small.
    switch ((t.rows + 31) >> 5) {
      case 1:
        run_tile<K, 32, G1>(acc, a, C, n, w, q, lane, t_wg, t);
        break;
      case 2:
        run_tile<K, 64, G1>(acc, a, C, n, w, q, lane, t_wg, t);
        break;
      case 3:
        run_tile<K, 96, G1>(acc, a, C, n, w, q, lane, t_wg, t);
        break;
      default:
        run_tile<K, 128, G1>(acc, a, C, n, w, q, lane, t_wg, t);
        break;
    }
  }
}

// One thread per (token, slot): local pairs take a rank within their expert. counts[0, 32) are
// per-expert totals and counts[32] a CTA ticket, both zero on entry; the last CTA writes the plan
// (8-aligned row offsets, counts, and the prefix of bt-route tiles).
__global__ void __launch_bounds__(1024) route_kernel(
    const int* __restrict__ ids,
    int n_slots,
    int local_start,
    int* __restrict__ route,
    int* __restrict__ counts,
    int* __restrict__ plan,
    int bt) {
  __shared__ int s_cnt[kLocal];
  __shared__ int s_base[kLocal];
  __shared__ int s_last;
  if (threadIdx.x < kLocal) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  const int i = blockIdx.x * 1024 + threadIdx.x;
  int rec = -1;
  if (i < n_slots) {
    const int le = ids[i] - local_start;
    if ((unsigned)le < (unsigned)kLocal) rec = (le << 24) | atomicAdd(&s_cnt[le], 1);
  }
  __syncthreads();
  if (threadIdx.x < kLocal) {
    const int c = s_cnt[threadIdx.x];
    s_base[threadIdx.x] = c ? atomicAdd(counts + threadIdx.x, c) : 0;
  }
  __syncthreads();
  if (i < n_slots) route[i] = rec < 0 ? -1 : rec + s_base[rec >> 24];
  if (threadIdx.x == 0) {
    __threadfence();
    s_last = atomicAdd(counts + kLocal, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (s_last && threadIdx.x < 32) {
    __threadfence();
    const int lane = threadIdx.x;
    const int c = atomicAdd(counts + lane, 0);
    const int p8 = (c + 7) & ~7;
    const int nt = (c + bt - 1) / bt;
    int ip = p8, it = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ip, off), b = __shfl_up_sync(0xffffffffu, it, off);
      if (lane >= off) {
        ip += a;
        it += b;
      }
    }
    plan[lane] = ip - p8;
    plan[33 + lane] = c;
    plan[65 + lane] = it - nt;
    if (lane == 31) {
      plan[32] = ip;
      plan[97] = it;
    }
  }
}

// One warp per token: its activation row goes to each local route's row of the k-permuted,
// 128B-swizzled atoms (as decode::route_kernel stages them), and each row records its slot.
__global__ void __launch_bounds__(256) gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ route,
    const int* __restrict__ plan,
    __nv_bfloat16* __restrict__ X,
    int* __restrict__ row_slot,
    int rcap,
    int num_tokens) {
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= num_tokens) return;
  const int rec = lane < kTopK ? route[t * kTopK + lane] : -1;
  if (!__ballot_sync(0xffffffffu, rec >= 0)) return;
  int rows[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int rk = __shfl_sync(0xffffffffu, rec, k);
    rows[k] = rk < 0 ? -1 : plan[rk >> 24] + (rk & 0xFFFFFF);
  }
  if (lane < kTopK && rows[lane] >= 0) row_slot[rows[lane]] = t * kTopK + lane;
  const __nv_bfloat16* src = x + (size_t)t * kDim;
#pragma unroll 4
  for (int c = 0; c < kDim / 256; ++c) {
    // Eight consecutive k (one 16-byte load) of atom at: k = 64 at + 16 tk + 4 jj + r with
    // tk = c8 / 2 and jj = 2 (c8 % 2) + {0, 1}; each (jj, r / 2) pair goes to 16 jj + 8 (r / 2) + 2 tk.
    const int el = (c * 32 + lane) * 8, at = el >> 6, c8 = (el >> 3) & 7, tk = c8 >> 1, jj0 = 2 * (c8 & 1);
    const uint4 v = *reinterpret_cast<const uint4*>(src + el);
    const uint32_t wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const int row = rows[k];
      if (row < 0) continue;
      uint32_t* dst = reinterpret_cast<uint32_t*>(X + ((size_t)at * rcap + row) * 64);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int chunk = 2 * (jj0 + (m >> 1)) + (m & 1);
        dst[(((chunk ^ (row & 7)) << 3) + 2 * tk) >> 1] = wv[m];
      }
    }
  }
}

}  // namespace sglang::muse_nvfp4::prefill

namespace sglang {

/// \brief Hopper NVFP4 MoE for long prefill batches: per-slot BF16 expert outputs of the local experts.
/// \param x        [T, 4096] BF16 expert input (pre_expert_norm already applied).
/// \param ids      [T, 8] int32 global expert ids; ids outside this rank's experts are skipped.
/// \param w13, w2  Banks from MuseNvfp4PackBank (uint8).
/// \param g13, g2  [32] BF16 global scales from nvfp4_marlin_process_global_scale.
/// \param X, inter [64 * rcap * 64] BF16 atom workspaces, rcap >= 8 * T + 256.
/// \param route    [T * 8] int32 workspace; \param counts [33] int32, zero on entry.
/// \param plan     [98] int32 workspace; \param row_slot [rcap] int32 workspace.
/// \param out      [T, 8, 4096] BF16; rows of non-local slots are left unwritten.
struct MuseNvfp4PrefillMoe {
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView g13,
      tvm::ffi::TensorView g2,
      tvm::ffi::TensorView X,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView route,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView plan,
      tvm::ffi::TensorView row_slot,
      tvm::ffi::TensorView out,
      int64_t local_start) {
    using namespace host;
    using namespace muse_nvfp4;
    using namespace muse_nvfp4::prefill;
    using K = CfgA;
    SymbolicSize T{"num_tokens"}, R{"rcap"}, S{"slots"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kDim}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({T, kTopK, kDim}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({kLocal * kNumKBlocks * (2 * kDim / 16) * kTileBytes})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(w13);
    TensorMatcher({kLocal * kNumKBlocks * (kDim / 16) * kTileBytes})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .verify(w2);
    TensorMatcher({kLocal}).with_dtype<bf16_t>().with_device(device_).verify(g13);
    TensorMatcher({kLocal}).with_dtype<bf16_t>().with_device(device_).verify(g2);
    TensorMatcher({kNumKBlocks, R, 64}).with_dtype<bf16_t>().with_device(device_).verify(X);
    TensorMatcher({kNumKBlocks, R, 64}).with_dtype<bf16_t>().with_device(device_).verify(inter);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(route);
    TensorMatcher({kLocal + 1}).with_dtype<int32_t>().with_device(device_).verify(counts);
    TensorMatcher({kPlanInts}).with_dtype<int32_t>().with_device(device_).verify(plan);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(row_slot);
    const int num_tokens = static_cast<int>(T.unwrap()), rcap = static_cast<int>(R.unwrap());
    RuntimeCheck(S.unwrap() == num_tokens * kTopK, "route must hold T * 8 entries");
    RuntimeCheck(rcap >= num_tokens * kTopK + 256, "rcap too small: ", rcap);
    if (num_tokens == 0) return;
    const DLDevice device = device_.unwrap();
    const int grid = static_cast<int>(runtime::get_sm_count(device.device_id));
    const int n_slots = num_tokens * kTopK;
    int* plan_p = static_cast<int*>(plan.data_ptr());
    LaunchKernel((n_slots + 1023) / 1024, 1024, device)(
        route_kernel,
        static_cast<const int*>(ids.data_ptr()),
        n_slots,
        static_cast<int>(local_start),
        static_cast<int*>(route.data_ptr()),
        static_cast<int*>(counts.data_ptr()),
        plan_p,
        K::BN);
    LaunchKernel((num_tokens + 7) / 8, 256, device)(
        gather_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const int*>(route.data_ptr()),
        plan_p,
        static_cast<__nv_bfloat16*>(X.data_ptr()),
        static_cast<int*>(row_slot.data_ptr()),
        rcap,
        num_tokens);
    MoeArgs a{};
    a.plan = plan_p;
    a.rcap = rcap;
    a.row_slot = static_cast<const int*>(row_slot.data_ptr());
    a.w = static_cast<const uint8_t*>(w13.data_ptr());
    a.gs = static_cast<const __nv_bfloat16*>(g13.data_ptr());
    a.x = static_cast<const __nv_bfloat16*>(X.data_ptr());
    a.out = static_cast<__nv_bfloat16*>(inter.data_ptr());
    launch<true>(a, grid, device);
    a.w = static_cast<const uint8_t*>(w2.data_ptr());
    a.gs = static_cast<const __nv_bfloat16*>(g2.data_ptr());
    a.x = static_cast<const __nv_bfloat16*>(inter.data_ptr());
    a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    launch<false>(a, grid, device);
  }

 private:
  template <bool G1>
  static void launch(const muse_nvfp4::prefill::MoeArgs& a, int grid, DLDevice device) {
    using namespace muse_nvfp4::prefill;
    constexpr auto kernel = moe_gemm_kernel<CfgA, G1>;
    static const bool attr_set = [] {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, CfgA::SMEM));
      return true;
    }();
    (void)attr_set;
    host::LaunchKernel(grid, 128 * CfgA::NW, device, CfgA::SMEM)(kernel, a);
  }
};

}  // namespace sglang
