// Small-batch gated NVFP4 MoE on Marlin codes: Marlin + silu_and_mul numerics, other FP32 order.
// Marlin codes (relayout_words_r1_) are m16n8k16 A fragments, routes are B. Persistent CTAs claim units (an expert's
// chunk of routes x a 64-feature tile); down units wait on their chunk's gate_up units. Python gates it to SM90.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "silu_mul_like_stock.cuh"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <utility>

namespace sglang {

namespace nvfp4_moe_decode {

inline constexpr int kWarps = 8, kThreads = 32 * kWarps;
inline constexpr int kTileN = 64, kTileCodeBytes = 512, kTileScaleBytes = 64;
inline constexpr int kChunkRows = 16, kMidChunkRows = 32;
inline constexpr int kReduceBlocks = 2;
inline constexpr int kGateUpWarpsK = kWarps / 2, kDownWarpsK = kWarps, kPlanThreads = 1024, kMaxLocalExperts = 256;
inline constexpr int kMaxChunks = 511;
inline constexpr int kClaimSlots = 4;
inline constexpr int32_t kNoUnit = 0xFFFF;

SGL_DEVICE_HOST constexpr int32_t claim_tag(int position, int32_t unit) {
  return ((position & 0x7FFF) << 16) | unit;
}

inline constexpr int kReduceBytes = kWarps * kReduceBlocks * 16 * 32 * 4;
inline constexpr int kTileOutBytes = kChunkRows * 2 * kTileN * 2;
SGL_DEVICE_HOST constexpr int scale_buf_bytes(int steps) {
  return steps * kTileScaleBytes * 2;
}

SGL_DEVICE_HOST constexpr int smem_bytes(int stages, int steps) {
  return kWarps * (stages * steps * (kTileCodeBytes + kTileScaleBytes) + scale_buf_bytes(steps)) + kReduceBytes + kTileOutBytes;
}

/// Expert, first sorted row, rows, chunk << 16 | tile << 2 | pair << 1 | is_down; a pair or mid gate_up
/// unit of tile t covers gate tiles 2t, 2t + 1, a mid down unit tiles 4t .. 4t + 3.
using Unit = int4;

struct PlanParams {
  const int32_t* __restrict__ local_ids;
  int32_t* __restrict__ num_units;
  int32_t* __restrict__ next_unit;
  int32_t* __restrict__ done;
  int32_t* __restrict__ route_of_row;
  Unit* __restrict__ units;
  int32_t* __restrict__ load;
  int32_t num_routes, num_experts, gate_up_tiles, pair_min_units, down_tiles, chunk_rows;
  bool mid;
};

struct MoeParams {
  const uint8_t* __restrict__ w13;
  const uint8_t* __restrict__ s13;
  const uint16_t* __restrict__ g13;
  const uint8_t* __restrict__ w2;
  const uint8_t* __restrict__ s2;
  const uint16_t* __restrict__ g2;
  const __nv_bfloat16* __restrict__ hidden;
  __nv_bfloat16* inter;
  __nv_bfloat16* __restrict__ out;
  const int32_t* __restrict__ num_units;
  int32_t* next_unit;
  const Unit* __restrict__ units;
  const int32_t* __restrict__ route_of_row;
  int32_t* done;
  int32_t topk;
};

SGL_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <int kDstOffset, int64_t kSrcOffset>
SGL_DEVICE void cp_async_16_at(uint32_t dst, const void* src) {
  asm volatile(
      "cp.async.cg.shared.global [%0+%2], [%1+%3], 16;\n" ::"r"(dst), "l"(src), "n"(kDstOffset), "n"(kSrcOffset));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

/// Other CTAs' data; volatile keeps it below the counter wait.
template <int kOffset>
SGL_DEVICE uint32_t ld_cg_u32_at(const void* p) {
  uint32_t v;
  asm volatile("ld.global.cg.b32 %0, [%1+%2];\n" : "=r"(v) : "l"(p), "n"(kOffset));
  return v;
}

SGL_DEVICE int32_t ld_acquire(const int32_t* p) {
  int32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void red_release_add(int32_t* p, int32_t v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE __nv_bfloat162 as_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

SGL_DEVICE uint32_t as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

/// Bit-exact dequant_fp8_scales<nv_bfloat162>: bit 7 -> 14, 6..0 -> 10..4 (0x47F0); `byte_sel` sign-fills high bytes.
SGL_DEVICE uint32_t scale_bytes_to_bf16(uint32_t q, uint32_t byte_sel) {
  return (prmt(q, byte_sel) << 4) & 0x47F047F0u;
}

/// Code (s, e1, e0, m) -> BF16 bits (15, 8, 7, 6): value * 2^-126 as in Marlin; scaling is exact.
SGL_DEVICE void decode_a_fragment(uint32_t w, uint32_t scale_pair, uint32_t (&a)[4]) {
  constexpr uint32_t kKeep = 0x81C081C0u;
  const __nv_bfloat162 sp = as_bf162(scale_pair), s_lo = __low2bfloat162(sp), s_hi = __high2bfloat162(sp);
  a[0] = as_u32(__hmul2(as_bf162(w & kKeep), s_lo));
  a[1] = as_u32(__hmul2(as_bf162((w << 4) & kKeep), s_hi));
  a[2] = as_u32(__hmul2(as_bf162(__funnelshift_l(w, w, 10) & kKeep), s_lo));
  a[3] = as_u32(__hmul2(as_bf162(((w << 6) ^ (w >> 2)) & kKeep), s_hi));
}

SGL_DEVICE __nv_bfloat162 bf16_global_scale(float c0, float c1, __nv_bfloat162 gs) {
  return __hmul2(__floats2bfloat162_rn(c0, c1), gs);
}

SGL_DEVICE __nv_bfloat162 load_global_scale(const uint16_t* g, int expert) {
  const uint16_t gs_bits = __ldg(g + expert);
  return __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&gs_bits));
}

SGL_DEVICE void wait_gate_up(const int32_t* done, int arrivals) {
  while (ld_acquire(done) < arrivals)
    __nanosleep(256);
}

SGL_DEVICE void decode_stage_scales(const uint8_t* scales, uint4* scale_buf, int lane) {
  const uint2 s = reinterpret_cast<const uint2*>(scales)[lane];
  scale_buf[lane] = uint4{scale_bytes_to_bf16(s.x, 0xA280), scale_bytes_to_bf16(s.x, 0xB391),
                          scale_bytes_to_bf16(s.y, 0xA280), scale_bytes_to_bf16(s.y, 0xB391)};
  __syncwarp();
}

template <int kCn, class B>
SGL_DEVICE void mma_record(const uint8_t* stage, const uint4* scale_buf, int lane, int r, const B& b, int kb, float (*acc)[kCn][4]) {
  const int4 q = *reinterpret_cast<const int4*>(stage + r * kTileCodeBytes + lane * 16);
  const uint4 sp4 = scale_buf[r * (kTileScaleBytes / 8) + lane / 4];
  const uint32_t sp[4] = {sp4.x, sp4.y, sp4.z, sp4.w};
  const uint32_t qw[4] = {uint32_t(q.x), uint32_t(q.y), uint32_t(q.z), uint32_t(q.w)};
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    decode_a_fragment(qw[j], sp[j], a);
    for (int cn = 0; cn < kCn; ++cn)
      mma_bf16_16816(acc[j][cn], a, b[cn][kb], b[cn][kb + 1]);
  }
}

// One CTA: sort local routes by expert, cut balanced chunks (40 routes: 20 + 20), list units in claim order.
__global__ void __launch_bounds__(kPlanThreads) plan_kernel(const PlanParams __grid_constant__ p) {
  __shared__ int32_t count[kMaxLocalExperts], row_begin[kMaxLocalExperts], cursor[kMaxLocalExperts], first_chunk[kMaxLocalExperts];
  __shared__ int32_t chunk_expert[kMaxChunks], chunk_row[kMaxChunks], chunk_rows[kMaxChunks], total_chunks;
  const int tid = threadIdx.x;
  device::PDLWaitPrimary<true>();
  for (int e = tid; e < p.num_experts; e += kPlanThreads) {
    count[e] = 0;
    cursor[e] = 0;
  }
  __syncthreads();
  for (int r = tid; r < p.num_routes; r += kPlanThreads) {
    const int e = p.local_ids[r];
    if (e >= 0 && e < p.num_experts) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  for (int e = tid; p.load != nullptr && e < p.num_experts; e += kPlanThreads)
    if (count[e] > 0) atomicAdd(p.load + e, count[e]);
  if (tid < 32) {
    const int per_lane = (p.num_experts + 31) / 32, e0 = min(tid * per_lane, p.num_experts), e1 = min(e0 + per_lane, p.num_experts);
    int rows = 0, chunks = 0;
    for (int e = e0; e < e1; ++e) {
      rows += count[e];
      chunks += (count[e] + p.chunk_rows - 1) / p.chunk_rows;
    }
    int rows_before = rows, chunks_before = chunks;
    for (int d = 1; d < 32; d <<= 1) {
      const int r = __shfl_up_sync(0xffffffffu, rows_before, d), c = __shfl_up_sync(0xffffffffu, chunks_before, d);
      if (tid >= d) {
        rows_before += r;
        chunks_before += c;
      }
    }
    rows_before -= rows;
    chunks_before -= chunks;
    for (int e = e0; e < e1; ++e) {
      const int m = count[e];
      row_begin[e] = rows_before;
      first_chunk[e] = chunks_before;
      const int n = (m + p.chunk_rows - 1) / p.chunk_rows;
      int begin = rows_before;
      for (int i = 0; i < n; ++i) {
        const int rows_i = m / n + (i < m % n ? 1 : 0);
        chunk_expert[chunks_before + i] = e;
        chunk_row[chunks_before + i] = begin;
        chunk_rows[chunks_before + i] = rows_i;
        begin += rows_i;
      }
      rows_before += m;
      chunks_before += n;
    }
    if (tid == 31) total_chunks = chunks_before;
  }
  __syncthreads();
  for (int r = tid; r < p.num_routes; r += kPlanThreads) {
    const int e = p.local_ids[r];
    if (e >= 0 && e < p.num_experts) p.route_of_row[row_begin[e] + atomicAdd(&cursor[e], 1)] = r;
  }
  const int num_chunks = total_chunks;
  const bool pair = !p.mid && num_chunks * (p.gate_up_tiles / 2) >= p.pair_min_units;
  const int gate_up_units = p.gate_up_tiles / (p.mid || pair ? 2 : 1), down_units = p.down_tiles / (p.mid ? 4 : 1);
  const int tiles = gate_up_units + down_units;
  for (int i = tid; i < num_chunks * tiles; i += kPlanThreads) {
    const int c = i / tiles, tile_all = i % tiles;
    const bool is_down = tile_all >= gate_up_units;
    const int tile = is_down ? tile_all - gate_up_units : tile_all;
    const int e = chunk_expert[c], fc = first_chunk[e], nc = (count[e] + p.chunk_rows - 1) / p.chunk_rows;
    const int phase_tiles = is_down ? down_units : gate_up_units, base = is_down ? num_chunks * gate_up_units : 0;
    const int u = base + fc * phase_tiles + tile * nc + (c - fc), kind = is_down ? 1 : (pair ? 2 : 0);
    p.units[u] = Unit{e, chunk_row[c], chunk_rows[c], (c << 16) | (tile << 2) | kind};
  }
  for (int c = tid; c < num_chunks; c += kPlanThreads)
    p.done[c] = 0;
  if (tid == 0) {
    *p.num_units = num_chunks * tiles;
    *p.next_unit = 0;
  }
}

template <int kHidden_, int kInter_, int kStages_, int kSteps_>
struct Config {
  static constexpr int kHidden = kHidden_, kInter = kInter_, kStages = kStages_, kSteps = kSteps_;
  static constexpr int kGateUpTiles = kInter / kTileN, kDownTiles = kHidden / kTileN;
  static constexpr int64_t kGateUpCodeRow = 8 * 2 * int64_t{kInter}, kGateUpScaleRow = 2 * int64_t{kInter};
  static constexpr int64_t kDownCodeRow = 8 * int64_t{kHidden}, kDownScaleRow = kHidden;
  static constexpr int kGateUpWarpSteps = kHidden / 16 / kGateUpWarpsK, kDownWarpSteps = kInter / 16 / kDownWarpsK;
  static constexpr int kGateUpUnitStages = kGateUpWarpSteps / kSteps, kDownUnitStages = kDownWarpSteps / kSteps;
  static constexpr int kStageBytes = kSteps * (kTileCodeBytes + kTileScaleBytes);
  static constexpr int kSmemBytes = smem_bytes(kStages, kSteps);
  static constexpr int kGateUpArrivals = kGateUpTiles * kWarps;
  static_assert(kHidden % kTileN == 0 && kInter % (2 * kTileN) == 0, "whole tiles and tile pairs");
  static_assert(kSteps % 2 == 0 && kGateUpWarpSteps % kSteps == 0 && kDownWarpSteps % kSteps == 0, "whole stages per warp");
  static_assert(kStages >= 3, "ring");
  static_assert(kGateUpUnitStages >= kStages + 2 && kDownUnitStages >= kStages + 2, "units too short");
};

template <class C>
struct Pipeline {
  const MoeParams& p;
  uint8_t* ring;
  uint32_t ring_addr;
  volatile int32_t* claimed;
  int num_units;
  int w_unit = 0;
  bool w_done = false;
  int w_left = 0, w_slot = 0;
  bool w_down = false, w_pair = false;
  const uint8_t *w_codes = nullptr, *w_scales = nullptr;
  int r_slot = 0;

  SGL_DEVICE int unit_index(int i) const {
    int32_t tag;
    while (((tag = claimed[i % kClaimSlots]) >> 16) != (i & 0x7FFF)) {
    }
    return tag & 0xFFFF;
  }

  SGL_DEVICE void begin_weight_unit(const Unit& u) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile_index = (u.w >> 2) & 0x3FFF;
    w_down = u.w & 1;
    w_pair = u.w & 2;
    if (w_down) {
      const int64_t step0 = int64_t{u.x} * (C::kInter / 16) + warp * C::kDownWarpSteps;
      w_codes = p.w2 + step0 * C::kDownCodeRow + tile_index * kTileCodeBytes + lane * 16;
      w_scales = p.s2 + step0 * C::kDownScaleRow + tile_index * kTileN + lane * 16;
      w_left = C::kDownWarpSteps;
    } else {
      const int tile = w_pair ? 2 * tile_index + (warp & 1) : tile_index + (warp & 1) * C::kGateUpTiles;
      const int64_t step0 = int64_t{u.x} * (C::kHidden / 16) + (warp >> 1) * C::kGateUpWarpSteps;
      w_codes = p.w13 + step0 * C::kGateUpCodeRow + tile * kTileCodeBytes + lane * 16;
      w_scales = p.s13 + step0 * C::kGateUpScaleRow + tile * kTileN + lane * 16;
      w_left = (w_pair ? 2 : 1) * C::kGateUpWarpSteps;
    }
  }

  template <int64_t kCodeRow, int64_t kScaleRow, int kRecordsPerStep, int64_t kUpCodes, int64_t kUpScales>
  SGL_DEVICE void issue(uint32_t dst) {
    issue_records<kCodeRow, kScaleRow, kRecordsPerStep, kUpCodes, kUpScales>(
        dst, threadIdx.x % 32 < kTileScaleBytes / 16, std::make_integer_sequence<int, C::kSteps>{});
    w_codes += C::kSteps / kRecordsPerStep * kCodeRow;
    w_scales += C::kSteps / kRecordsPerStep * kScaleRow;
  }

  template <int64_t kCodeRow, int64_t kScaleRow, int kRecordsPerStep, int64_t kUpCodes, int64_t kUpScales, int... R>
  SGL_DEVICE void issue_records(uint32_t dst, bool scale_lane, std::integer_sequence<int, R...>) {
    (cp_async_16_at<R * kTileCodeBytes, R / kRecordsPerStep * kCodeRow + (R % kRecordsPerStep ? kUpCodes : 0)>(dst, w_codes), ...);
    if (scale_lane)
      (cp_async_16_at<C::kSteps * kTileCodeBytes + R * kTileScaleBytes,
                      R / kRecordsPerStep * kScaleRow + (R % kRecordsPerStep ? kUpScales : 0)>(dst, w_scales), ...);
  }

  SGL_DEVICE void produce() {
    if (w_left == 0 && !w_done) {
      const int index = unit_index(w_unit);
      w_done = index >= num_units;
      if (!w_done) begin_weight_unit(__ldg(&p.units[index]));
    }
    if (!w_done) {
      const uint32_t dst = ring_addr + w_slot * C::kStageBytes;
      if (w_down) {
        issue<C::kDownCodeRow, C::kDownScaleRow, 1, 0, 0>(dst);
      } else if (!w_pair) {
        issue<C::kGateUpCodeRow, C::kGateUpScaleRow, 1, 0, 0>(dst);
      } else {
        issue<C::kGateUpCodeRow, C::kGateUpScaleRow, 2, int64_t{C::kGateUpTiles} * kTileCodeBytes, int64_t{C::kGateUpTiles} * kTileN>(dst);
      }
      w_left -= C::kSteps;
      if (w_left == 0) ++w_unit;
    }
    cp_async_commit();
    w_slot = w_slot + 1 == C::kStages ? 0 : w_slot + 1;
  }

  SGL_DEVICE const uint8_t* consume() {
    cp_async_wait<C::kStages - 2>();
    __syncwarp();
    const uint8_t* stage = ring + r_slot * C::kStageBytes;
    r_slot = r_slot + 1 == C::kStages ? 0 : r_slot + 1;
    return stage;
  }
};

template <int kCn, int kStageSteps>
struct ActFragments {
  uint32_t b[kCn][2 * kStageSteps];
};

template <class C, bool kDown, bool kPair, int kCn>
struct ActLoader {
  static constexpr int kStageSteps = kPair ? C::kSteps / 2 : C::kSteps;
  using Fragments = ActFragments<kCn, kStageSteps>;
  const __nv_bfloat16* row[kCn];

  SGL_DEVICE ActLoader(const MoeParams& p, const Unit& u) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int k_off = kDown ? warp * C::kDownWarpSteps * 16 : (warp >> 1) * C::kGateUpWarpSteps * 16;
    for (int cn = 0; cn < kCn; ++cn) {
      const int r = cn * 8 + lane / 4;
      const int sorted_row = u.y + (r < u.z ? r : 0);
      if constexpr (kDown) {
        row[cn] = p.inter + int64_t{sorted_row} * C::kInter + k_off + 2 * (lane % 4);
      } else {
        row[cn] = p.hidden + int64_t{p.route_of_row[sorted_row] / p.topk} * C::kHidden + k_off + 2 * (lane % 4);
      }
    }
  }

  SGL_DEVICE void load_next(Fragments& f) {
    for (int cn = 0; cn < kCn; ++cn) {
      load_row(f.b[cn], row[cn], std::make_integer_sequence<int, 2 * kStageSteps>{});
      row[cn] += kStageSteps * 16;
    }
  }

  template <int... I>
  SGL_DEVICE static void load_row(uint32_t (&b)[2 * kStageSteps], const __nv_bfloat16* src, std::integer_sequence<int, I...>) {
    if constexpr (kDown) {
      ((b[I] = ld_cg_u32_at<I * 16>(src)), ...);
    } else {
      ((b[I] = __ldg(reinterpret_cast<const unsigned int*>(src + I * 8))), ...);
    }
  }
};

template <int kCn, int kSteps, int kRecordsPerStep, int kBlocks>
SGL_DEVICE void compute_stage(const uint8_t* stage, uint4* scale_buf, const ActFragments<kCn, kSteps / kRecordsPerStep>& f,
                              float (&acc)[kBlocks][kCn][4]) {
  static_assert(kBlocks == 4 * kRecordsPerStep, "4 feature blocks per record of a step");
  static_assert(kSteps * kTileScaleBytes == 32 * 8, "one lane per 8 scale bytes of a stage");
  const int lane = threadIdx.x % 32;
  decode_stage_scales(stage + kSteps * kTileCodeBytes, scale_buf, lane);
  for (int r = 0; r < kSteps; ++r)
    mma_record<kCn>(stage, scale_buf, lane, r, f.b, 2 * (r / kRecordsPerStep), acc + 4 * (r % kRecordsPerStep));
}

template <class C, bool kDown, bool kPair, int kCn, int kBlocks>
SGL_DEVICE void reduce_and_store(const MoeParams& p, const Unit& u, uint8_t* smem, const float (&acc)[kBlocks][kCn][4]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float* red = reinterpret_cast<float*>(smem);
  __nv_bfloat16* tile_out = reinterpret_cast<__nv_bfloat16*>(smem + kReduceBytes);
  const __nv_bfloat162 gs = load_global_scale(kDown ? p.g2 : p.g13, u.x);
  constexpr int kWarpPartial = kReduceBlocks * 16 * 32;
  constexpr int kPassBlocks = kPair ? 1 : (kCn < kReduceBlocks ? kCn : kReduceBlocks);
  static_assert(kBlocks * kPassBlocks * 4 * 32 <= kWarpPartial, "a pass fits the reduction buffer");
  constexpr int kOutN = kPair ? 2 * kTileN : kTileN;
  constexpr int kPairs = kPair ? 2 * 8 * 32 : kPassBlocks * 8 * 32;
  for (int pass = 0; pass < kCn / kPassBlocks; ++pass) {
    if (pass > 0) __syncthreads();
    for (int j = 0; j < kBlocks; ++j)
      for (int cb = 0; cb < kPassBlocks; ++cb)
        for (int i = 0; i < 4; ++i)
          red[warp * kWarpPartial + ((j * kPassBlocks + cb) * 4 + i) * 32 + lane] = acc[j][pass * kPassBlocks + cb][i];
    __syncthreads();
    for (int e = threadIdx.x; e < kPairs; e += kThreads) {
      const int l = e % 32, h = (e / 32) % 2, jc = e / 64;
      const int base = (jc * 4 + 2 * h) * 32 + l;
      const int j = jc / kPassBlocks, cb = jc % kPassBlocks;
      const int feature = j * 16 + l / 4 + 8 * h;
      const int route = (pass * kPassBlocks + cb) * 8 + 2 * (l % 4);
      if constexpr (kDown) {
        float v0 = red[base], v1 = red[base + 32];
        for (int w = 1; w < kWarps; ++w) {
          v0 += red[w * kWarpPartial + base];
          v1 += red[w * kWarpPartial + base + 32];
        }
        const __nv_bfloat162 v = bf16_global_scale(v0, v1, gs);
        tile_out[route * kOutN + feature] = __low2bfloat16(v);
        tile_out[(route + 1) * kOutN + feature] = __high2bfloat16(v);
      } else {
        const int m = kPair ? e / 256 : 0, pbase = kPair ? base % 512 : base, up = kPair ? 4 * 4 * 32 : kWarpPartial;
        const float* r0 = red + m * kWarpPartial;
        float g0 = r0[pbase], g1 = r0[pbase + 32];
        float u0 = r0[up + pbase], u1 = r0[up + pbase + 32];
        for (int w = 2; w < kWarps; w += 2) {
          g0 += r0[w * kWarpPartial + pbase];
          g1 += r0[w * kWarpPartial + pbase + 32];
          u0 += r0[w * kWarpPartial + up + pbase];
          u1 += r0[w * kWarpPartial + up + pbase + 32];
        }
        const __nv_bfloat162 gate = bf16_global_scale(g0, g1, gs), upv = bf16_global_scale(u0, u1, gs);
        const int f = kPair ? m * kTileN + feature % kTileN : feature;
        tile_out[route * kOutN + f] = __float2bfloat16_rn(silu_mul_like_stock(__low2float(gate), __low2float(upv)));
        tile_out[(route + 1) * kOutN + f] = __float2bfloat16_rn(silu_mul_like_stock(__high2float(gate), __high2float(upv)));
      }
    }
  }
  __syncthreads();
  const int tile = (u.w >> 2) & 0x3FFF;
  for (int i = threadIdx.x; i < u.z * (kOutN / 8); i += kThreads) {
    const int row = i / (kOutN / 8), piece = i % (kOutN / 8);
    const int4 v = *reinterpret_cast<const int4*>(tile_out + row * kOutN + piece * 8);
    if constexpr (kDown) {
      const int64_t route = p.route_of_row[u.y + row];
      *reinterpret_cast<int4*>(p.out + route * C::kHidden + tile * kTileN + piece * 8) = v;
    } else {
      *reinterpret_cast<int4*>(p.inter + int64_t{u.y + row} * C::kInter + tile * kOutN + piece * 8) = v;
    }
  }
  if constexpr (!kDown) {
    __syncwarp();
    if (lane == 0) red_release_add(p.done + (u.w >> 16), kPair ? 2 : 1);
  }
}

template <class C, bool kDown, bool kPair, int kCn>
SGL_DEVICE void run_unit(Pipeline<C>& pipe, const Unit& u, int position, uint8_t* epilogue_smem) {
  const MoeParams& p = pipe.p;
  using Act = ActLoader<C, kDown, kPair, kCn>;
  uint4* scale_buf =
      reinterpret_cast<uint4*>(epilogue_smem + kReduceBytes + kTileOutBytes + threadIdx.x / 32 * scale_buf_bytes(C::kSteps));
  constexpr int kRecordsPerStep = kPair ? 2 : 1, kBlocks = 4 * kRecordsPerStep;
  constexpr int kAhead = kCn * 2 * Act::kStageSteps <= 16 ? 2 : 1;
  constexpr int kUnitStages = kDown ? C::kDownUnitStages : kRecordsPerStep * C::kGateUpUnitStages;
  static_assert(kUnitStages % kAhead == 0, "whole lookahead groups");
  constexpr int kClaimStage = kUnitStages - C::kStages - 2;
  int32_t next = 0;
  if constexpr (kDown) {
    if (threadIdx.x % 32 == 0) wait_gate_up(p.done + (u.w >> 16), C::kGateUpArrivals);
    __syncwarp();
  }
  float acc[kBlocks][kCn][4] = {};
  Act act(p, u);
  typename Act::Fragments f[kAhead];
  for (int i = 0; i < kAhead; ++i)
    act.load_next(f[i]);
  for (int s = 0; s < kUnitStages; s += kAhead) {
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const uint8_t* weights = pipe.consume();
      pipe.produce();
      if (threadIdx.x == 0 && s + i == kClaimStage) next = min(atomicAdd(p.next_unit, 1), kNoUnit);
      compute_stage<kCn, C::kSteps, kRecordsPerStep, kBlocks>(weights, scale_buf, f[i], acc);
      if (threadIdx.x == 0 && s + i == kClaimStage + 1)
        pipe.claimed[(position + 1) % kClaimSlots] = claim_tag(position + 1, next);
      if (s + i + kAhead < kUnitStages) act.load_next(f[i]);
    }
  }
  reduce_and_store<C, kDown, kPair, kCn, kBlocks>(p, u, epilogue_smem, acc);
}

template <class C, bool kDown, bool kPair>
SGL_DEVICE void dispatch_rows(Pipeline<C>& pipe, const Unit& u, int position, uint8_t* epilogue_smem) {
  static_assert(kChunkRows == 16, "chunks of 1 or 2 route blocks");
  if (u.z <= 8) {
    run_unit<C, kDown, kPair, 1>(pipe, u, position, epilogue_smem);
  } else {
    run_unit<C, kDown, kPair, 2>(pipe, u, position, epilogue_smem);
  }
}

// Persistent; claims units in index order (gate_up first), so a down unit only waits for running units.
template <class C>
__global__ void __launch_bounds__(kThreads, 2) moe_kernel(const MoeParams __grid_constant__ p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int32_t claimed[kClaimSlots];
  device::PDLWaitPrimary<true>();
  if (threadIdx.x < kClaimSlots)
    claimed[threadIdx.x] = threadIdx.x == 0 ? claim_tag(0, min(atomicAdd(p.next_unit, 1), kNoUnit)) : -1;
  __syncthreads();
  const int warp = threadIdx.x / 32;
  uint8_t* const ring = smem + warp * C::kStages * C::kStageBytes;
  Pipeline<C> pipe{p, ring, smem_addr(ring) + (threadIdx.x % 32) * 16, claimed, *p.num_units};
  uint8_t* epilogue_smem = smem + kWarps * C::kStages * C::kStageBytes;
  for (int i = 0; i < C::kStages - 1; ++i)
    pipe.produce();
  for (int i = 0;; ++i) {
    const int index = pipe.unit_index(i);
    if (index >= pipe.num_units) break;
    const Unit u = __ldg(&p.units[index]);
    if (u.w & 1) {
      dispatch_rows<C, true, false>(pipe, u, i, epilogue_smem);
    } else if (u.w & 2) {
      dispatch_rows<C, false, true>(pipe, u, i, epilogue_smem);
    } else {
      dispatch_rows<C, false, false>(pipe, u, i, epilogue_smem);
    }
  }
  device::PDLTriggerSecondary<true>();
  cp_async_wait<0>();
}

inline constexpr int kMidSplitK = 2, kMidTiles = kWarps / kMidSplitK, kMidStages = 4, kMidOutN = kMidTiles * kTileN;
inline constexpr int kMidActBytes = kMidChunkRows * 64 * 2;
SGL_DEVICE_HOST constexpr int mid_stage_bytes(int steps) {
  return kWarps * steps * (kTileCodeBytes + kTileScaleBytes) + kMidSplitK * kMidActBytes;
}
SGL_DEVICE_HOST constexpr int mid_smem_bytes(int steps) {
  return kMidStages * mid_stage_bytes(steps) + kWarps * scale_buf_bytes(steps);
}

template <class C, bool kDown, int kCn>
SGL_DEVICE void run_mid_unit(const MoeParams& p, const Unit& u, uint8_t* smem) {
  static_assert(C::kSteps == 4, "a stage is 64 K: one 128-byte activation row");
  constexpr int kWarpStageBytes = C::kSteps * (kTileCodeBytes + kTileScaleBytes), kStageBytes = mid_stage_bytes(C::kSteps);
  constexpr int64_t kCodeRow = kDown ? C::kDownCodeRow : C::kGateUpCodeRow, kScaleRow = kDown ? C::kDownScaleRow : C::kGateUpScaleRow;
  constexpr int kK = kDown ? C::kInter : C::kHidden, kHalfSteps = kK / 16 / kMidSplitK, kUnitStages = kHalfSteps / C::kSteps;
  constexpr int kGateTiles = kMidTiles / 2;
  constexpr int kMidReduceBytes = kMidTiles * 4 * kCn * 4 * 32 * 4;
  static_assert(C::kDownTiles % kMidTiles == 0 && kK % (16 * kMidSplitK * C::kSteps) == 0 && kUnitStages >= kMidStages - 1,
                "whole down units, whole stages per K half, and a prologue within the unit");
  static_assert(kMidReduceBytes + kMidChunkRows * kMidOutN * 2 <= mid_smem_bytes(C::kSteps), "epilogue fits the ring");
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int t = warp % kMidTiles, half = warp / kMidTiles;
  const int group = (u.w >> 2) & 0x3FFF;
  const int tile = kDown ? group * kMidTiles + t : group * kGateTiles + t % kGateTiles + t / kGateTiles * C::kGateUpTiles;
  const int64_t step0 = int64_t{u.x} * (kK / 16) + half * kHalfSteps;
  const uint8_t* codes = (kDown ? p.w2 : p.w13) + step0 * kCodeRow + tile * kTileCodeBytes + lane * 16;
  const uint8_t* scales = (kDown ? p.s2 : p.s13) + (step0 + lane / 4) * kScaleRow + tile * kTileN + lane % 4 * 16;
  const int arow = tid % 128 / 8, achunk = tid % 8;
  const __nv_bfloat16* act[2];
  uint32_t act_dst[2], act_n[2];
  for (int i = 0; i < 2; ++i) {
    const int r = arow + 16 * i;
    act_n[i] = r < u.z ? 16 : 0;
    const int srow = u.y + (r < u.z ? r : 0);
    act[i] =
        (kDown ? p.inter + int64_t{srow} * C::kInter : p.hidden + int64_t{p.route_of_row[srow] / p.topk} * C::kHidden) +
        half * kHalfSteps * 16 + achunk * 8;
    act_dst[i] = kWarps * kWarpStageBytes + half * kMidActBytes + r * 128 + ((achunk ^ (r & 7)) << 4);
  }
  uint4* scale_buf = reinterpret_cast<uint4*>(smem + kMidStages * kStageBytes) + warp * (scale_buf_bytes(C::kSteps) / 16);
  const uint32_t ring = smem_addr(smem);
  auto load = [&](int s) {
    const uint32_t st = ring + (s % kMidStages) * kStageBytes;
    const uint32_t wdst = st + warp * kWarpStageBytes + lane * 16;
    for (int r = 0; r < C::kSteps; ++r)
      cp_async_16_at<0, 0>(wdst + r * kTileCodeBytes, codes + (s * C::kSteps + r) * kCodeRow);
    if (lane < C::kSteps * kTileScaleBytes / 16)
      cp_async_16_at<0, 0>(wdst + C::kSteps * kTileCodeBytes, scales + s * C::kSteps * kScaleRow);
    for (int i = 0; i < 2; ++i)
      if (arow + 16 * i < kCn * 8)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(st + act_dst[i]), "l"(act[i] + s * 64), "r"(act_n[i]));
  };
  if constexpr (kDown) {
    if (tid == 0) wait_gate_up(p.done + (u.w >> 16), C::kGateUpTiles / kGateTiles);
    __syncthreads();
  }
  for (int s = 0; s < kMidStages - 1; ++s) {
    load(s);
    cp_async_commit();
  }
  float acc[4][kCn][4] = {};
  for (int s = 0; s < kUnitStages; ++s) {
    cp_async_wait<kMidStages - 2>();
    asm volatile("bar.sync %0, 128;\n" ::"r"(1 + half));
    if (s + kMidStages - 1 < kUnitStages) load(s + kMidStages - 1);
    cp_async_commit();
    const uint8_t* stage = smem + (s % kMidStages) * kStageBytes + warp * kWarpStageBytes;
    const uint32_t act_st = ring + (s % kMidStages) * kStageBytes + kWarps * kWarpStageBytes + half * kMidActBytes;
    decode_stage_scales(stage + C::kSteps * kTileCodeBytes, scale_buf, lane);
#pragma unroll
    for (int r = 0; r < C::kSteps; ++r) {
      uint32_t b[kCn + 1][2];
      for (int cn = 0; cn < kCn; cn += 2) {
        const int row = (cn + lane / 16) * 8 + lane % 8;
        const uint32_t addr = act_st + row * 128 + (((2 * r + lane / 8 % 2) ^ (row & 7)) << 4);
        if (cn + 1 < kCn) {
          ldmatrix_x4(&b[cn][0], addr);
        } else {
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b[cn][0]), "=r"(b[cn][1]) : "r"(addr));
        }
      }
      mma_record<kCn>(stage, scale_buf, lane, r, b, 0, acc);
    }
  }
  cp_async_wait<0>();
  float* red = reinterpret_cast<float*>(smem);
  __nv_bfloat16* tile_out = reinterpret_cast<__nv_bfloat16*>(smem + kMidReduceBytes);
  __syncthreads();
  if (half == 1) {
    for (int j = 0; j < 4; ++j)
      for (int cn = 0; cn < kCn; ++cn)
        for (int i = 0; i < 4; ++i)
          red[((t * 4 + j) * kCn * 4 + cn * 4 + i) * 32 + lane] = acc[j][cn][i];
  }
  __syncthreads();
  if (half == 0) {
    const __nv_bfloat162 gs = load_global_scale(kDown ? p.g2 : p.g13, u.x);
    for (int j = 0; j < 4; ++j)
      for (int cn = 0; cn < kCn; ++cn)
        for (int h = 0; h < 2; ++h) {
          const float* r = red + ((t * 4 + j) * kCn * 4 + cn * 4 + 2 * h) * 32 + lane;
          const __nv_bfloat162 v = bf16_global_scale(acc[j][cn][2 * h] + r[0], acc[j][cn][2 * h + 1] + r[32], gs);
          const int col = t * kTileN + j * 16 + lane / 4 + 8 * h, route = cn * 8 + 2 * (lane % 4);
          tile_out[route * kMidOutN + col] = __low2bfloat16(v);
          tile_out[(route + 1) * kMidOutN + col] = __high2bfloat16(v);
        }
  }
  __syncthreads();
  if constexpr (kDown) {
    for (int i = tid; i < u.z * (kMidOutN / 8); i += kThreads) {
      const int row = i / (kMidOutN / 8), piece = i % (kMidOutN / 8);
      const int64_t route = p.route_of_row[u.y + row];
      *reinterpret_cast<int4*>(p.out + route * C::kHidden + group * kMidOutN + piece * 8) = *reinterpret_cast<const int4*>(tile_out + row * kMidOutN + piece * 8);
    }
  } else {
    constexpr int kGateN = kGateTiles * kTileN;
    for (int i = tid; i < u.z * (kGateN / 8); i += kThreads) {
      const int row = i / (kGateN / 8), piece = i % (kGateN / 8);
      const __nv_bfloat16* g = tile_out + row * kMidOutN + piece * 8;
      __align__(16) __nv_bfloat16 v[8];
      for (int k = 0; k < 8; ++k)
        v[k] = __float2bfloat16_rn(silu_mul_like_stock(__bfloat162float(g[k]), __bfloat162float(g[kGateN + k])));
      *reinterpret_cast<int4*>(p.inter + int64_t{u.y + row} * C::kInter + group * kGateN + piece * 8) = *reinterpret_cast<const int4*>(v);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      red_release_add(p.done + (u.w >> 16), 1);
    }
  }
}

template <class C, bool kDown>
SGL_DEVICE void dispatch_mid_rows(const MoeParams& p, const Unit& u, uint8_t* smem) {
  static_assert(kMidChunkRows == 32, "chunks of 1 to 4 route blocks");
  if (u.z <= 8) {
    run_mid_unit<C, kDown, 1>(p, u, smem);
  } else if (u.z <= 16) {
    run_mid_unit<C, kDown, 2>(p, u, smem);
  } else if (u.z <= 24) {
    run_mid_unit<C, kDown, 3>(p, u, smem);
  } else {
    run_mid_unit<C, kDown, 4>(p, u, smem);
  }
}

// Persistent; one unit per CTA at a time.
template <class C>
__global__ void __launch_bounds__(kThreads, 2) mid_kernel(const MoeParams __grid_constant__ p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int32_t claimed;
  device::PDLWaitPrimary<true>();
  const int num_units = *p.num_units;
  for (;;) {
    if (threadIdx.x == 0) claimed = atomicAdd(p.next_unit, 1);
    __syncthreads();
    const int index = claimed;
    __syncthreads();
    if (index >= num_units) break;
    const Unit u = __ldg(&p.units[index]);
    if (u.w & 1) {
      dispatch_mid_rows<C, true>(p, u, smem);
    } else {
      dispatch_mid_rows<C, false>(p, u, smem);
    }
  }
  device::PDLTriggerSecondary<true>();
}

}

template <int kHidden, int kInter, int kStages, int kSteps>
struct Nvfp4MarlinMoeDecode {
  using Config = nvfp4_moe_decode::Config<kHidden, kInter, kStages, kSteps>;
  static_assert(kInter / nvfp4_moe_decode::kTileN < (1 << 14) && kHidden / nvfp4_moe_decode::kTileN < (1 << 14), "tile index is 14 bits in a unit");
  static_assert(nvfp4_moe_decode::kMaxChunks * (Config::kGateUpTiles + Config::kDownTiles) < nvfp4_moe_decode::kNoUnit, "unit indices are 16 bits in a claim");

  static void plan(tvm::ffi::TensorView local_ids, tvm::ffi::TensorView workspace, int64_t num_experts, bool mid,
                   tvm::ffi::Optional<tvm::ffi::TensorView> load) {
    using namespace host;
    using namespace nvfp4_moe_decode;
    auto T = SymbolicSize{"num_tokens"}, topk = SymbolicSize{"topk"}, WS = SymbolicSize{"workspace"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, topk}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({WS}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(workspace);
    if (load.has_value()) TensorMatcher({num_experts}).with_dtype<int32_t>().with_device(device).verify(load.value());
    const int64_t num_routes = T.unwrap() * topk.unwrap();
    const Layout l = layout(num_routes, num_experts, mid);
    CHECK_HOST(WS.unwrap() >= l.total) << "workspace too small";
    int32_t* ws = static_cast<int32_t*>(workspace.data_ptr());
    const auto params = PlanParams{
        .local_ids = static_cast<const int32_t*>(local_ids.data_ptr()), .num_units = ws, .next_unit = ws + 1,
        .done = ws + l.done, .route_of_row = ws + l.route_of_row, .units = reinterpret_cast<Unit*>(ws + l.units),
        .load = load.has_value() ? static_cast<int32_t*>(load.value().data_ptr()) : nullptr,
        .num_routes = static_cast<int32_t>(num_routes), .num_experts = static_cast<int32_t>(num_experts),
        .gate_up_tiles = Config::kGateUpTiles,
        // H200 (2 CTAs/SM): tile pairs pay from 2 units per CTA, lose at 1.6.
        .pair_min_units = 7 * static_cast<int32_t>(runtime::get_sm_count(device.unwrap().device_id)) / 2,
        .down_tiles = Config::kDownTiles, .chunk_rows = mid ? kMidChunkRows : kChunkRows, .mid = mid};
    LaunchKernel(1, kPlanThreads, device.unwrap()).enable_pdl(true)(plan_kernel, params);
  }

  static void run(tvm::ffi::TensorView hidden_states, tvm::ffi::TensorView workspace, tvm::ffi::TensorView w13,
                  tvm::ffi::TensorView w13_scale, tvm::ffi::TensorView w13_gscale, tvm::ffi::TensorView w2,
                  tvm::ffi::TensorView w2_scale, tvm::ffi::TensorView w2_gscale, tvm::ffi::TensorView intermediate,
                  tvm::ffi::TensorView out, int64_t topk, bool mid) {
    using namespace host;
    using namespace nvfp4_moe_decode;
    auto T = SymbolicSize{"num_tokens"}, E = SymbolicSize{"num_local_experts"}, R = SymbolicSize{"num_routes"};
    auto WS = SymbolicSize{"workspace"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(hidden_states);
    TensorMatcher({WS}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(workspace);
    TensorMatcher({E, kHidden / 16, 4 * kInter}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w13);
    TensorMatcher({E, kHidden / 16, 2 * kInter}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w13_scale);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(w13_gscale).verify(w2_gscale);
    TensorMatcher({E, kInter / 16, 2 * kHidden}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E, kInter / 16, kHidden}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w2_scale);
    TensorMatcher({R, kInter}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(intermediate);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    const int64_t num_routes = R.unwrap();
    CHECK_HOST(num_routes == T.unwrap() * topk) << "intermediate/out need T * topk rows, got " << num_routes;
    const Layout l = layout(num_routes, E.unwrap(), mid);
    CHECK_HOST(WS.unwrap() >= l.total) << "workspace too small";
    if (num_routes == 0) return;
    int32_t* ws = static_cast<int32_t*>(workspace.data_ptr());
    const auto params = MoeParams{
        .w13 = static_cast<const uint8_t*>(w13.data_ptr()), .s13 = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .g13 = static_cast<const uint16_t*>(w13_gscale.data_ptr()), .w2 = static_cast<const uint8_t*>(w2.data_ptr()),
        .s2 = static_cast<const uint8_t*>(w2_scale.data_ptr()), .g2 = static_cast<const uint16_t*>(w2_gscale.data_ptr()),
        .hidden = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
        .inter = static_cast<__nv_bfloat16*>(intermediate.data_ptr()), .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .num_units = ws, .next_unit = ws + 1, .units = reinterpret_cast<const Unit*>(ws + l.units),
        .route_of_row = ws + l.route_of_row, .done = ws + l.done, .topk = static_cast<int32_t>(topk)};
    // Deadlock-free: down units wait only on gate_up units, which never wait, and claim while running.
    if (mid) {
      launch<mid_kernel<Config>, mid_smem_bytes(kSteps)>(params, l.max_units, device.unwrap());
    } else {
      launch<moe_kernel<Config>, Config::kSmemBytes>(params, l.max_units, device.unwrap());
    }
  }

  static int64_t workspace_size(int64_t num_routes, int64_t num_experts, bool mid) {
    return layout(num_routes, num_experts, mid).total;
  }

 private:
  template <auto kernel, int kSmem>
  static void launch(const nvfp4_moe_decode::MoeParams& params, int64_t max_units, DLDevice dev) {
    using namespace host;
    static const uint32_t occupancy = [] {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      return runtime::get_blocks_per_sm(kernel, nvfp4_moe_decode::kThreads, kSmem);
    }();
    CHECK_HOST(occupancy > 0) << "nvfp4 decode MoE kernel does not fit on an SM";
    const int64_t grid = std::min<int64_t>(max_units, int64_t{runtime::get_sm_count(dev.device_id)} * occupancy);
    LaunchKernel(static_cast<uint32_t>(grid), nvfp4_moe_decode::kThreads, dev, kSmem).enable_pdl(true)(kernel, params);
  }

  struct Layout {
    int64_t done, route_of_row, units, max_units, total;
  };

  static Layout layout(int64_t num_routes, int64_t num_experts, bool mid) {
    using namespace host;
    using namespace nvfp4_moe_decode;
    CHECK_HOST(num_experts > 0 && num_experts <= kMaxLocalExperts) << "at most " << kMaxLocalExperts << " local experts";
    const int64_t max_chunks = num_routes / (mid ? kMidChunkRows : kChunkRows) + std::min(num_experts, num_routes) + 1;
    CHECK_HOST(max_chunks <= kMaxChunks) << "too many routes for the decode MoE kernel: " << num_routes;
    Layout l{};
    l.done = 4;
    l.route_of_row = l.done + max_chunks;
    l.units = (l.route_of_row + num_routes + 3) / 4 * 4;
    l.max_units = max_chunks * (Config::kGateUpTiles + Config::kDownTiles);
    l.total = l.units + 4 * l.max_units;
    return l;
  }
};

}
