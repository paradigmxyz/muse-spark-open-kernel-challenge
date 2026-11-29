// Copyright vjeux (https://github.com/vjeux/okc-2026, f35a41e).
// Portions Copyright 2026 alygg77 (https://github.com/alygg77/okc-muse-spark-kernels).
// Modified by lxe, October-November 2026.
// Licensed under the Apache License, Version 2.0.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software is
// distributed on an AS IS BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
// See the License for the specific language governing permissions and limitations.

// NVFP4 (W4A16) expert GEMMs for SM90 at few rows per expert (decode and short prefill, up to 384 tokens a launch).
// moe_wgs: one persistent 576-thread CTA per SM runs gate/up, SwiGLU and down for every local route in one launch.
// 16 compute warps (4 warpgroups) decode weights in registers and run wgmma; warp 16 TMA-copies weight stages, warp
// 17 token tiles. At these sizes the time is the weight stream, so stages are cut into per-CTA ranges of equal cost
// and a unit split between CTAs adds FP32 partial sums.
// Lossless: FP32 accumulation and partial sums, Marlin's two BF16 roundings per GEMM, stock's SiLU bit for bit.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "../muse_spark/sm90_ptx.cuh"
#include "sm90_nvfp4_moe_common.cuh"
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang {

// Load-time packing (sm90_nvfp4_moe.py) is a permutation: gate / up rows interleaved per 16-row tile, columns
// permuted inside each 256-column stage, code bits at BF16 positions so that a mask yields value x 2^-126.
namespace sm90_nvfp4_moe {
using namespace sm90_nvfp4_moe_common;
using namespace muse_ptx;

constexpr uint64_t pack_costs(const int (&cost)[8]) {
  uint64_t packed = 0;
  for (int i = 0; i < 8; ++i)
    packed |= uint64_t(cost[i]) << (8 * i);
  return packed;
}
struct Params {
  const unsigned char* gate_up_weights;
  const unsigned char* down_weights;
  const float* gate_up_scale;
  const float* down_scale;
  const __nv_bfloat16* input;
  const int* local_ids;
  // Null: token-major slots. Else route slot i reads input row slot_map[i] >> 3 and writes output slot slot_map[i].
  const int* slot_map;
  // id_map[g + 1] is the local id of global expert g (-1: another rank); CTA 0 stores mapped ids for the finalize.
  const int* id_map;
  int* mapped_ids;
  __nv_bfloat16* output;
  __nv_bfloat16* gate_up_operands;
  __nv_bfloat16* down_operands;
  float* split_partials;  // FP32 partial sums of units split between CTAs
  int* split_counters;
  int* input_rows_ready;
  int* gate_up_tiles_ready;
  int tokens;
  // Always zero, read at run time so that `16 + zero` is not constant-folded (FMA pipe instead of ALU pipe).
  uint32_t zero;
};
// Partial sums of units split between CTAs stay FP32.

// Work a warpgroup finishes after the next unit's first stage. kind: 0 none, 1 gate/up unit stored (credit
// gate_up_tiles_ready), 2 split part added to the partials, 3 down split owner (waits for the other parts).
struct WgsPend {
  int kind, u, slot, nst;
};
extern __shared__ __align__(16) unsigned char wgs_smem[];
struct Program {
  static constexpr int HD = 4096, NW = 16, NT = 512, NTL = 576;
  static constexpr int SK_T = 8, FT_T = 64;
  static constexpr int EMAX = 3072, JMAX = 88;
  static constexpr int UNIT_BYTES = 36864;
  static constexpr int WGS_NS = 3, WGS_NX = 3, WGS_NT = 8, WGS_PIECE = 9216, WGS_XS = 32768;
  // Barrier indices: "full" and "empty" mbarriers of the weight (BW) and token-tile (BX) rings.
  static constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 9, WGS_SLOTS = 160, WGS_FIXW = 4096;
  static constexpr int WGS_XROWS = EMAX + 8 * JMAX;
  // Cost of one stage by token-tile count (1..8 tiles of 8), measured on H200; the stage stream is cut into per-CTA
  // ranges of equal total cost. A: gate/up, B: down.
  static constexpr unsigned long long WGS_PA = pack_costs({112, 135, 140, 158, 173, 185, 200, 207});
  static constexpr unsigned long long WGS_PB = pack_costs({100, 104, 115, 123, 132, 144, 156, 174});
  struct Smem {
    uint64_t barriers[24];
    int last_split[4];
    int gate_up_cost_prefix[JMAX + 1];
    int down_cost_prefix[JMAX + 1];
    int padded_row_prefix[JMAX + 1];
    uint32_t gate_up_cost;
    uint32_t down_cost;
    int stage_ranges[4];
    int expert_counts[64], expert_offsets[64];
    int warp_counts[NW][32];
    int job_expert[JMAX], job_begin[JMAX], job_count[JMAX];
    int large_jobs, small_jobs;
    signed char expert_ids[EMAX];
    short entries[EMAX];
  };

  static __device__ __forceinline__ void store_gate_up(__nv_bfloat16* a, __nv_bfloat16 v) {
    asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
                 "h"(*reinterpret_cast<unsigned short*>(&v)),
                 "l"(0x14F0000000000000ull)
                 : "memory");
  }

  static __device__ __forceinline__ int route_slot(const Params& p, int slot) {
    return p.slot_map ? __ldg(p.slot_map + slot) : slot;
  }

  static __device__ __forceinline__ int partition_floor(int a, int c, int G, float rG) {
    const int p = a * c;
    int q = __float2int_rz((float)p * rG);
    if (q * G > p)
      --q;
    else if ((q + 1) * G <= p)
      ++q;
    return q;
  }

  static __device__ __forceinline__ int load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
  }
  static __device__ __forceinline__ void red_release_add(int* p, int v) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
  }

  static __device__ __forceinline__ void wait_counter(const int* counter, int target) {
    while (load_acquire(counter) < target)
      __nanosleep(32);
  }

  static __device__ void group_routes(const Params& p, Smem& S) {
    const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int E = p.tokens * 8;
    const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
    const int i0 = warp * CH, i1 = min(E, i0 + CH);
    if (tid < NW * 32) S.warp_counts[tid >> 5][tid & 31] = 0;
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.local_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        if (p.id_map) {
          ev[k] = make_int4(
              __ldg(p.id_map + ev[k].x + 1),
              __ldg(p.id_map + ev[k].y + 1),
              __ldg(p.id_map + ev[k].z + 1),
              __ldg(p.id_map + ev[k].w + 1));
          if (blockIdx.x == 0) reinterpret_cast<int4*>(p.mapped_ids)[i4] = ev[k];
        }
        const int v[4] = {ev[k].x, ev[k].y, ev[k].z, ev[k].w};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < 32) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < 32) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < 32) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < 32) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.expert_ids[i4 * 4]) = c;
      }
    }
    named_bar_sync(1, NT);
    for (int base = i0; base < i1; base += 32) {
      const int i = base + lane;
      const int e = (i < i1) ? (int)S.expert_ids[i] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(peers) - 1) S.warp_counts[warp][e] += __popc(peers);
    }
    named_bar_sync(1, NT);
    if (warp == 0) {
      int c[NW];
      int tot = 0;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        c[w] = S.warp_counts[w][lane];
        tot += c[w];
      }
      int incl = tot;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
      }
      int off = incl - tot;
      S.expert_counts[lane] = tot;
      S.expert_offsets[lane] = off;
      int o2 = off;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        S.warp_counts[w][lane] = o2;
        o2 += c[w];
      }
      const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
      const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
      int fi = nfj, si = nsj;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
        if (lane >= d) {
          fi += v1;
          si += v2;
        }
      }
      const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
      int fj = fi - nfj, sj = nfTot + si - nsj;
      for (int q = 0; q < nfj; ++q) {
        S.job_expert[fj + q] = lane;
        S.job_begin[fj + q] = off + q * FT_T;
        S.job_count[fj + q] = min(FT_T, tot - q * FT_T);
      }
      if (nsj) {
        S.job_expert[sj] = lane;
        S.job_begin[sj] = off;
        S.job_count[sj] = tot;
      }
      if (lane == 0) {
        S.large_jobs = nfTot;
        S.small_jobs = nsTot;
      }
      __syncwarp();
    }
    named_bar_sync(1, NT);

    for (int base = i0; base < i1; base += 32) {
      const int i = base + lane;
      const int e = (i < i1) ? (int)S.expert_ids[i] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int q = S.warp_counts[warp][e] + __popc(peers & ((1u << lane) - 1u));
        S.entries[q] = (short)i;
      }
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) S.warp_counts[warp][e] += __popc(peers);
      __syncwarp();
    }
    named_bar_sync(1, NT);
  }

  static __device__ __forceinline__ uint64_t operand_descriptor(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
    return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
  }

  static __device__ __forceinline__ float* split_accumulators(const Params& p, int pb) {
    return p.split_partials + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
  }

  static __device__ __forceinline__ int* split_counters(const Params& p, int pb) {
    return p.split_counters + pb * WGS_SLOTS * 4;
  }

  static __device__ __forceinline__ int job_cost(int pb, int cnt) {
    return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
  }

  // Stage index gs: unit gs >> 4 (256 rows), stage gs & 15 (256 columns). Gate/up visits the range's trailing
  // split unit first, then wraps to g0; producers and compute_phase walk the same order.
  static __device__ __forceinline__ int first_stage(int pb, int g0, int g1) {
    const int ue = ((g1 - 1) >> 4) << 4;
    return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
  }

  // Warp 16: TMA copies of this CTA's weight stages into the WGS_NS-slot ring.
  static __device__ void produce_weights(const Params& p, Smem& S, unsigned char* ring) {
    asm volatile("barrier.sync 2, %0;\n" ::"n"(NTL) : "memory");
    if ((threadIdx.x & 31) != 0) return;
    int ws = 0, n = 0;
    uint32_t wph = 0;
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.stage_ranges[2 * pb], g1 = S.stage_ranges[2 * pb + 1], sp = first_stage(pb, g0, g1);
      const int ubl = pb ? 4 : 5;
      const unsigned char* base = pb ? p.down_weights : p.gate_up_weights;
#pragma unroll 1
      for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
        if (gs == g1) gs = g0;
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) mbar_wait(S.barriers + BW_E + ws, wph ^ 1);
        uint64_t* bar = S.barriers + BW_F + ws;
        const unsigned char* src = base + ((size_t)(((S.job_expert[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
        mbar_expect_tx(smem_u32(bar), UNIT_BYTES);
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            ".L2::cache_hint"
            " [%0], [%1], %2, [%3]"
            ", %4"
            ";\n" ::"r"(smem_u32(ring + ws * UNIT_BYTES)),
            "l"(src),
            "r"(UNIT_BYTES),
            "r"(smem_u32(bar)),
            "l"(0x12F0000000000000ull)
            : "memory");
        if (++ws == WGS_NS) {
          ws = 0;
          wph ^= 1;
        }
      }
    }
  }

  // Warp 17: builds the stage ranges once routing is done, then copies each token tile once published: by the
  // gather (input_rows_ready) or by gate/up (gate_up_tiles_ready: 2 units x 4 warpgroups = 8 credits).
  static __device__ void produce_operands(const Params& p, Smem& S, unsigned char* ring) {
    named_bar_sync(7, NT + 32);
    if ((threadIdx.x & 31) == 0) build_stage_ranges(p, S);
    __syncwarp();
    asm volatile("barrier.sync 2, %0;\n" ::"n"(NTL) : "memory");
    if ((threadIdx.x & 31) != 0) return;
    unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
    int xs = 0, n = 0;
    uint32_t xph = 0;
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.stage_ranges[2 * pb], g1 = S.stage_ranges[2 * pb + 1], sp = first_stage(pb, g0, g1);
      const int ubl = pb ? 4 : 5;
      const __nv_bfloat16* xsrc = pb ? p.down_operands : p.gate_up_operands;
      int curj = -1, npad = 8;
      const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
      for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
        if (gs == g1) gs = g0;
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl;
        if (n >= WGS_NX) mbar_wait(S.barriers + BX_E + xs, xph ^ 1);
        if (j != curj) {
          curj = j;

          npad = ((S.job_count[j] + 7) >> 3) << 3;
          jb = xsrc + (size_t)S.padded_row_prefix[j] * HD;
          if (!pb) {
            wait_counter(p.input_rows_ready + j, npad);
          }
        }
        if (pb) {
          wait_counter(p.gate_up_tiles_ready + j * 16 + st, 8);
        }
        uint64_t* bar = S.barriers + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        mbar_expect_tx(smem_u32(bar), bytes);
        bulk_g2s(smem_u32(xring + xs * WGS_XS), jb + (size_t)st * npad * 256, bytes, smem_u32(bar));
        if (++xs == WGS_NX) {
          xs = 0;
          xph ^= 1;
        }
      }
    }
  }

  // Copies this CTA's share of job rows into gate_up_operands as 8-token B-operand tiles.
  static __device__ void gather_inputs(const Params& p, Smem& S) {
    const int tid = threadIdx.x, nj = S.large_jobs + S.small_jobs;
    const int R = S.padded_row_prefix[nj];
    const float rG = __fdividef(1.f, (float)(gridDim.x));
    const int q0 = partition_floor(R, blockIdx.x, gridDim.x, rG),
              q1 = partition_floor(R, blockIdx.x + 1, gridDim.x, rG);
    int j = 0;

    static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
    constexpr int GB = 8;
    for (int qb = q0; qb < q1; qb += GB) {
      uint4 v[GB];
      uint4* d[GB];
#pragma unroll
      for (int k = 0; k < GB; ++k) {
        const int q = qb + k;
        d[k] = nullptr;
        if (q < q1) {
          while (S.padded_row_prefix[j + 1] <= q)
            ++j;
          const int r = q - S.padded_row_prefix[j], cnt = S.job_count[j];
          if (r < cnt) {
            const int ntt = (cnt + 7) >> 3;
            d[k] = reinterpret_cast<uint4*>(p.gate_up_operands + (size_t)S.padded_row_prefix[j] * HD) +
                   ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
            const int G = tid & 31;
            const unsigned* xs32 =
                reinterpret_cast<const unsigned*>(
                    p.input + (size_t)(route_slot(p, S.entries[S.job_begin[j] + r]) >> 3) * HD + (tid >> 5) * 256) +
                (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
#pragma unroll
      for (int k = 0; k < GB; ++k)
        if (d[k]) *d[k] = v[k];
    }
    named_bar_sync(1, NT);
    if (tid == 0) {
      int jj = 0;
      for (int q = q0; q < q1;) {
        while (S.padded_row_prefix[jj + 1] <= q)
          ++jj;
        const int e = min(q1, S.padded_row_prefix[jj + 1]);
        red_release_add(p.input_rows_ready + jj, e - q);
        q = e;
      }
    }
  }

  template <bool PB>
  static __device__ __forceinline__ void
  store_expert_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int cnt = S.job_count[j], jst = S.job_begin[j], e = S.job_expert[j];
    const float scale = PB ? p.down_scale[e] : p.gate_up_scale[e];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk >= cnt) continue;
      if constexpr (!PB) {
        const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
        const float gate = marlin_round(d4[h], scale);
        const float up = marlin_round(d4[2 + h], scale);
        auto* xb = p.down_operands + (size_t)S.padded_row_prefix[j] * HD + (col & 7);
        store_gate_up(
            xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
            __float2bfloat16_rn(silu_mul_as_stock(gate, up)));
      } else {
        const int n0 = r16 * 16 + g;
        const int slot = route_slot(p, S.entries[jst + tk]);
        p.output[(size_t)slot * HD + n0] = __float2bfloat16_rn(marlin_round(d4[h], scale));
        p.output[(size_t)slot * HD + n0 + 8] = __float2bfloat16_rn(marlin_round(d4[2 + h], scale));
      }
    }
  }

  template <bool PB>
  // Release gate/up credits only after the dependent BF16 intermediate stores are visible.
  static __device__ __forceinline__ void retire_pending(const Params& p, Smem& S, WgsPend& pd) {
    if (pd.kind == 0) return;
    const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), wg = warp >> 2, wp = warp & 3,
              wt = tid & 127;
    constexpr int UBL = PB ? 4 : 5;
    const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (pd.kind == 1) {
      if (wt == 0) red_release_add(p.gate_up_tiles_ready + j * 16 + (ub >> 1), 1);
      pd.kind = 0;
      return;
    }
    int* fc = split_counters(p, PB) + pd.slot * 4 + wg;
    // fc counts the unit's stages added to the partials (16 = complete). Down: parts add, the owner (stage 0)
    // waits for the rest and finishes; gate/up: whichever part completes 16 finishes the unit.
    if constexpr (PB) {
      if (pd.kind == 2) {
        if (wt == 0) red_release_add(fc, pd.nst);
        pd.kind = 0;
        return;
      }
      if (wt == 0) {
        wait_counter(fc, 16 - pd.nst);
      }
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      pd.kind = 0;
    } else {
      if (wt == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
        S.last_split[wg] = old + pd.nst == 16;
      }
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      const bool last = S.last_split[wg];
      pd.kind = 0;
      if (!last) return;
    }
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    auto* fb = split_accumulators(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
    const int ntt = (S.job_count[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
    for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
      float4 v[2];
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) {
          *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
          const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
          store_expert_tile<PB>(p, S, j, r16, nt0 + k, d4);
        }
    }
    if (wt == 0) *fc = 0;
    if (!PB) {
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      if (wt == 0) red_release_add(p.gate_up_tiles_ready + j * 16 + (ub >> 1), 1);
    }
  }

  template <bool PB, int NTT>
  static __device__ __forceinline__ void compute_segment(
      const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, WgsPend& pd) {
    const int tid = threadIdx.x, lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
    constexpr int UBL = PB ? 4 : 5;
    const uint32_t k16c = 16u + p.zero;
    const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
    float d[WGS_NT][4];
    constexpr int GS = 2;
    uint32_t af[2][GS][4];
    int prev = -1;
    const uint64_t xd0 = operand_descriptor(xring_s, 128, 4096);
    // A stage is two 128-row halves, each [4 quarters][2 warpgroups][4 warps][32 lanes] x 16 B of codes followed
    // by [2 warpgroups][4 warps][32 lanes] x 8 B of scales (see _pack_tile).
    const unsigned char* pc0 = ring + (wg >> 1) * (2 * WGS_PIECE);
    const int wq = (wg & 1) * 4 + wp;
    auto stage = [&](auto first) {
      constexpr bool FIRST = decltype(first)::value;
      const int ws = seq % WGS_NS, xs = seq % WGS_NX;
      mbar_wait(S.barriers + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
      const unsigned char* pc = pc0 + ws * UNIT_BYTES;
      mbar_wait(S.barriers + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
      const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
      uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wq * 32 + lane) * 16);
      uint2 scs = *reinterpret_cast<const uint2*>(pc + 16384 + (wq * 32 + lane) * 8);
#pragma unroll
      for (int lg = 0; lg < 4; ++lg) {
        const uint4 cwg = cwn;
        const uint2 scg = scs;
        if (lg < 3) {
          cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 8 + wq) * 32 + lane) * 16);
        } else if (lane == 0) {
          mbar_arrive(S.barriers + BW_E + ws);
        }
#pragma unroll
        for (int h = 0; h < 4 / GS; ++h) {
          const int ci = lg * (4 / GS) + h;
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            const int js = h * GS + jj;
            const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
            decode_scaled_word(q, js < 2 ? scg.x : scg.y, js, k16c, af[ci & 1][jj]);
          }
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            if (FIRST && ci == 0 && jj == 0)
              wgmma_rs<NTT * 8, 0>(d, af[0][0], xd);
            else
              wgmma_rs<NTT * 8>(
                  d,
                  af[ci & 1][jj],
                  xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
          }
          wg_commit();
          wg_wait<1>();
          if (ci == 0) {
            if (prev >= 0) {
              if (lane == 0) mbar_arrive(S.barriers + BX_E + prev);
              prev = -1;
            }
          }
          if (FIRST && ci == 3 && pd.kind) retire_pending<PB>(p, S, pd);
        }
      }
      prev = xs;
      ++seq;
    };
    stage(std::true_type{});
#pragma unroll 1
    for (int st = s0 + 1; st < s1; ++st)
      stage(std::false_type{});
    wg_wait<0>();
    if (lane == 0) mbar_arrive(S.barriers + BX_E + prev);

    if (slot >= 0) {
      auto* fb = split_accumulators(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
        add_partial4(fb + nt * 512, d[nt]);
      pd = WgsPend{PB && s0 == 0 ? 3 : 2, u, slot, s1 - s0};
      return;
    }
    const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      store_expert_tile<PB>(p, S, j, r16, nt, d[nt]);
    if (!PB) {
      pd = WgsPend{1, u, -1, 0};
    }
  }

  template <bool PB>
  static __device__ __forceinline__ void
  compute_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
    constexpr int UBL = PB ? 4 : 5;
    WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
    for (int gs = first_stage(PB, g0, g1), ge = g1;;) {
      if (gs >= ge) {
        const int a0 = S.stage_ranges[2 * PB], a1 = S.stage_ranges[2 * PB + 1], sp = first_stage(PB, a0, a1);
        if (ge == a1 && sp > a0) {
          gs = a0;
          ge = sp;
        } else
          break;
      }
      const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
      // A unit split between CTAs accumulates in the partial slot of the CTA whose range holds its stage 0.
      const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : split_owner(S, PB, u << 4, gridDim.x));
      const int ntt = (S.job_count[u >> UBL] + 7) >> 3;
      switch (ntt) {
        case 1:
          compute_segment<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 2:
          compute_segment<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 3:
          compute_segment<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 4:
          compute_segment<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 5:
          compute_segment<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 6:
          compute_segment<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        case 7:
          compute_segment<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
        default:
          compute_segment<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
          break;
      }
      gs += s1 - s0;
    }
    retire_pending<PB>(p, S, pd);
  }

  static __device__ __forceinline__ void build_cost_prefix(Smem& S, int nj) {
    uint32_t acc = 0, accB = 0;
    for (int j = 0; j < nj; ++j) {
      S.gate_up_cost_prefix[j] = (int)acc;
      S.down_cost_prefix[j] = (int)accB;
      acc += (uint32_t)job_cost(0, S.job_count[j]) << 9;
      accB += (uint32_t)job_cost(1, S.job_count[j]) << 8;
    }
    S.gate_up_cost_prefix[nj] = (int)acc;
    S.down_cost_prefix[nj] = (int)accB;
    S.gate_up_cost = acc;
    S.down_cost = accB;
  }

  static __device__ __forceinline__ int stage_at_cost(const Smem& S, int nj, int pb, uint32_t x) {
    const int* pre = pb ? S.down_cost_prefix : S.gate_up_cost_prefix;
    int lo = 0, hi = nj;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if ((uint32_t)pre[mid] <= x)
        lo = mid;
      else
        hi = mid;
    }
    const uint32_t cs = (uint32_t)job_cost(pb, S.job_count[lo]);
    return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
  }

  static __device__ __forceinline__ void
  partition_stages(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
    const uint32_t tot = pb ? S.down_cost : S.gate_up_cost;
    g0 = stage_at_cost(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
    g1 = c == G - 1 ? (nj << (9 - pb)) : stage_at_cost(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
  }

  static __device__ __noinline__ void build_stage_ranges(const Params& p, Smem& S) {
    const int nj = S.large_jobs + S.small_jobs;
    if (nj == 0) {
#pragma unroll
      for (int range = 0; range < 4; ++range)
        S.stage_ranges[range] = 0;
      return;
    }
    build_cost_prefix(S, nj);
    partition_stages(S, nj, 0, blockIdx.x, gridDim.x, S.stage_ranges[0], S.stage_ranges[1]);
    partition_stages(S, nj, 1, blockIdx.x, gridDim.x, S.stage_ranges[2], S.stage_ranges[3]);
  }

  static __device__ __forceinline__ int split_owner(const Smem& S, int pb, int s, int G) {
    const uint32_t tot = pb ? S.down_cost : S.gate_up_cost;

    const int j = s >> (9 - pb);
    const uint32_t xe = (uint32_t)(pb ? S.down_cost_prefix : S.gate_up_cost_prefix)[j] +
                        (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)job_cost(pb, S.job_count[j]);
    int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
    if (c > G - 1) c = G - 1;
    while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe)
      ++c;
    while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe)
      --c;
    return c;
  }
};
__global__ void __launch_bounds__(576, 1) moe_wgs(Params p) {
  using P = Program;
  using Smem = typename P::Smem;

  Smem& S = *reinterpret_cast<Smem*>(wgs_smem);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(wgs_smem + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= P::NT) {
    if (tid < P::NT + 32)
      P::produce_weights(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else
      P::produce_operands(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  for (int li = blockIdx.x * P::NT + tid; !p.slot_map && li < p.tokens * (P::HD * 2 / 128); li += gridDim.x * P::NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.input) + (size_t)li * 128));

  if (tid == 0) {
    for (int k = 0; k < P::BX_E + P::WGS_NX; ++k)
      mbar_init(S.barriers + k, k < P::BW_E ? 1 : k < P::BX_F ? P::NW : k < P::BX_E ? 1 : P::NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  P::group_routes(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(P::NT + 32) : "memory");
  if (tid < 32) {
    const int nj = S.large_jobs + S.small_jobs;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.job_count[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += t;
      }
      if (j < nj) S.padded_row_prefix[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.padded_row_prefix[nj] = carry;
  }
  named_bar_sync(1, P::NT);
  P::gather_inputs(p, S);
  // Barrier 2 joins warps 16 and 17 at different sites, so it uses the non-aligned form (.aligned needs one shared
  // instruction; compute-sanitizer synccheck flags it).
  asm volatile("barrier.sync 2, %0;\n" ::"n"(P::NTL) : "memory");
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  int seq = 0;
  P::template compute_phase<false>(p, S, ring, S.stage_ranges[0], S.stage_ranges[1], seq);
  P::template compute_phase<true>(p, S, ring, S.stage_ranges[2], S.stage_ranges[3], seq);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
// Clears the readiness counters for the next launch; a separate launch on the same stream, so it cannot race
// moe_wgs. The CTA that finishes a split unit clears its partials and counter.
__global__ void reset_workspace(Params p) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Program::JMAX) p.input_rows_ready[i] = 0;
  if (i < Program::JMAX * 16) p.gate_up_tiles_ready[i] = 0;
}

struct PackParams {
  const int* topk_ids;
  const int* id_map;
  int* mapped_ids;
  int* packed_ids;  // [tokens * 8] local ids of the local routes in token order, then -1
  int* slot_map;
  int tokens;
};

// Maps expert ids and packs the local routes to the front in token order, for the launches that take slot_map.
// One CTA: thread t owns tokens t, t + 1024, ...
__global__ void __launch_bounds__(1024, 1) pack_routes(PackParams p) {
  __shared__ int scan[1024];
  const int tid = threadIdx.x;
  int packed = 0;
  for (int first = 0; first < p.tokens; first += 1024) {
    const int token = first + tid;
    int ids[8];
    int count = 0;
    if (token < p.tokens) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ids[k] = __ldg(p.id_map + __ldg(p.topk_ids + token * 8 + k) + 1);
        p.mapped_ids[token * 8 + k] = ids[k];
        count += ids[k] >= 0;
      }
    }
    scan[tid] = count;
    __syncthreads();
    for (int step = 1; step < 1024; step <<= 1) {
      const int left = tid >= step ? scan[tid - step] : 0;
      __syncthreads();
      scan[tid] += left;
      __syncthreads();
    }
    int position = packed + scan[tid] - count;
    packed += scan[1023];
    if (token < p.tokens) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (ids[k] >= 0) {
          p.packed_ids[position] = ids[k];
          p.slot_map[position] = token * 8 + k;
          ++position;
        }
      }
    }
    __syncthreads();
  }
  for (int i = packed + tid; i < p.tokens * 8; i += 1024) {
    p.packed_ids[i] = -1;
    p.slot_map[i] = 0;
  }
}

}  // namespace sm90_nvfp4_moe

struct Sm90Nvfp4Moe {
  static void pack(
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView id_map,
      tvm::ffi::TensorView mapped_ids,
      tvm::ffi::TensorView packed_ids,
      tvm::ffi::TensorView slot_map) {
    using namespace host;
    using namespace sm90_nvfp4_moe;
    SymbolicSize T{"tokens"}, K{"topk"}, G{"id_map_entries"}, S{"slots"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device_).verify(id_map);
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(mapped_ids);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(packed_ids);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(slot_map);
    RuntimeCheck(K.unwrap() == 8 && S.unwrap() == T.unwrap() * 8, "packed_ids and slot_map need one entry per route");
    PackParams p{};
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.id_map = static_cast<const int*>(id_map.data_ptr());
    p.mapped_ids = static_cast<int*>(mapped_ids.data_ptr());
    p.packed_ids = static_cast<int*>(packed_ids.data_ptr());
    p.slot_map = static_cast<int*>(slot_map.data_ptr());
    p.tokens = static_cast<int>(T.unwrap());
    LaunchKernel(dim3(1), dim3(1024), device_.unwrap(), 0)(pack_routes, p);
  }

  static void
  run(tvm::ffi::TensorView input,  // [T, 4096] bf16
      tvm::ffi::TensorView local_ids,
      tvm::ffi::TensorView gate_up,
      tvm::ffi::TensorView down,
      tvm::ffi::TensorView gate_up_scale,  // [32] fp32 per-expert scale
      tvm::ffi::TensorView down_scale,     // [32] fp32 per-expert scale
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView partials,  // fp32 workspace, zero-initialized
      tvm::ffi::TensorView operands,  // bf16 workspace
      tvm::ffi::TensorView output,    // [T, 8, 4096] bf16
      tvm::ffi::Optional<tvm::ffi::TensorView> slot_map,
      tvm::ffi::Optional<tvm::ffi::TensorView> id_map,
      tvm::ffi::Optional<tvm::ffi::TensorView> mapped_ids) {
    using namespace host;
    using namespace sm90_nvfp4_moe;
    using P = Program;
    constexpr int64_t kMaxTokens = P::EMAX / 8;
    // Workspace sizes in elements; `workspace()` in sm90_nvfp4_moe.py allocates them.
    constexpr int64_t kSplitSlots = 2 * P::WGS_SLOTS * 4;
    constexpr int64_t kCounters = kSplitSlots + P::JMAX * 17;
    constexpr int64_t kPartials = kSplitSlots * P::WGS_FIXW;
    constexpr int64_t kOperands = int64_t(2) * P::WGS_XROWS * P::HD;

    SymbolicSize T{"tokens"}, R{"route_rows"}, H{"hidden"}, K{"topk"}, E{"experts"};
    SymbolicSize GateUp{"gate_up_bytes"}, Down{"down_bytes"}, C{"counters"}, A{"partials"}, I{"operands"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(input);
    TensorMatcher({R, K}).with_dtype<int32_t>().with_device(device_).verify(local_ids);
    TensorMatcher({GateUp}).with_dtype<uint8_t>().with_device(device_).verify(gate_up);
    TensorMatcher({Down}).with_dtype<uint8_t>().with_device(device_).verify(down);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(gate_up_scale);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(down_scale);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(counters);
    TensorMatcher({A}).with_dtype<fp32_t>().with_device(device_).verify(partials);
    TensorMatcher({I}).with_dtype<bf16_t>().with_device(device_).verify(operands);
    TensorMatcher({T, K, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    const bool mapped = slot_map.has_value();
    RuntimeCheck(H.unwrap() == P::HD && K.unwrap() == 8 && E.unwrap() == 32, "unsupported expert shape");
    RuntimeCheck(R.unwrap() > 0 && R.unwrap() <= kMaxTokens, "route rows per launch must be in 1..", kMaxTokens);
    RuntimeCheck(mapped || R.unwrap() == T.unwrap(), "local_ids must have one row per token");
    // 32 experts x (rows x (4096 columns at 4 bits + one FP8 scale per 16 columns)); gate/up has 8192 rows.
    RuntimeCheck(
        GateUp.unwrap() == 32LL * 8192 * (4096 / 2 + 4096 / 16) &&
            Down.unwrap() == 32LL * 4096 * (4096 / 2 + 4096 / 16),
        "unexpected packed bank size");
    RuntimeCheck(
        C.unwrap() >= kCounters && A.unwrap() >= kPartials && I.unwrap() >= kOperands, "workspace is too small");

    Params p{};
    p.gate_up_scale = static_cast<const float*>(gate_up_scale.data_ptr());
    p.down_scale = static_cast<const float*>(down_scale.data_ptr());
    p.gate_up_weights = static_cast<const unsigned char*>(gate_up.data_ptr());
    p.down_weights = static_cast<const unsigned char*>(down.data_ptr());
    p.input = static_cast<const __nv_bfloat16*>(input.data_ptr());
    p.local_ids = static_cast<const int*>(local_ids.data_ptr());
    p.tokens = static_cast<int>(R.unwrap());
    if (mapped) {
      SymbolicSize S{"slots"};
      TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(slot_map.value());
      RuntimeCheck(S.unwrap() == R.unwrap() * 8, "slot_map must have one entry per route slot");
      p.slot_map = static_cast<const int*>(slot_map.value().data_ptr());
    }
    if (id_map.has_value()) {
      SymbolicSize G{"id_map_entries"};
      TensorMatcher({G}).with_dtype<int32_t>().with_device(device_).verify(id_map.value());
      RuntimeCheck(mapped_ids.has_value(), "id_map needs mapped_ids");
      TensorMatcher({R, K}).with_dtype<int32_t>().with_device(device_).verify(mapped_ids.value());
      p.id_map = static_cast<const int*>(id_map.value().data_ptr());
      p.mapped_ids = static_cast<int*>(mapped_ids.value().data_ptr());
    }
    p.split_counters = static_cast<int*>(counters.data_ptr());
    p.input_rows_ready = p.split_counters + kSplitSlots;
    p.gate_up_tiles_ready = p.input_rows_ready + P::JMAX;
    p.split_partials = static_cast<float*>(partials.data_ptr());
    p.gate_up_operands = static_cast<__nv_bfloat16*>(operands.data_ptr());
    p.down_operands = p.gate_up_operands + (size_t)P::WGS_XROWS * P::HD;
    p.output = static_cast<__nv_bfloat16*>(output.data_ptr());

    constexpr size_t smem = ((sizeof(P::Smem) + 127) / 128) * 128 + P::WGS_NS * P::UNIT_BYTES + P::WGS_NX * P::WGS_XS;
    static const bool configured = [] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_wgs, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      return true;
    }();
    (void)configured;
    const DLDevice device = device_.unwrap();
    int sm_count = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.device_id));
    LaunchKernel(dim3(sm_count), dim3(576), device, smem)(moe_wgs, p);
    LaunchKernel(dim3((P::JMAX * 16 + 255) / 256), dim3(256), device, 0)(reset_workspace, p);
  }
};

}  // namespace sglang
