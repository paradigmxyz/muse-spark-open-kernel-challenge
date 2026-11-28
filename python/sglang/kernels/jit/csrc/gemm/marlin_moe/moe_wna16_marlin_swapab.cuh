#pragma once

#include <sgl_kernel/runtime.cuh>

#include <sgl_kernel/scalar_type.hpp>

#include "routed_fp4_common.cuh"

namespace sglang {

namespace device::marlin_swapab {

using namespace marlin_routed;
constexpr int kUnitTiles = 4;

constexpr int kPairs = 4, kConsumerWarps = 2 * kPairs, kProducerWarps = 2;
constexpr int kEpilogueWarps = 2, kNumThreads = (kConsumerWarps + kProducerWarps + kEpilogueWarps) * 32;
constexpr int kStageKSteps = 16, kStageChunks = kStageKSteps / 4, kStages = 3, kMaxRoutes = 32;
constexpr int kNTiles = kMaxRoutes / 8;

constexpr int kStageWBytes = kUnitTiles * kStageKSteps * kTileBytes;
constexpr int kStageSBytes = kUnitTiles * kStageKSteps * kScaleBytes, kChunkWBytes = kStageWBytes / kStageChunks;
constexpr int kChunkSBytes = kStageSBytes / kStageChunks;
constexpr int kXRowBytes = kStageKSteps * 32 + 16, kStageXBytes = kMaxRoutes * kXRowBytes;
constexpr int kStageBytes = kStageWBytes + kStageSBytes + kStageXBytes;
constexpr int kXchgBytes = 4 * kNTiles * 32 * 4 * 4, kEpiBytes = 2 * kXchgBytes, kOutRowPad = 16;
static_assert(kMaxRoutes * (4 * 16 * 2 + kOutRowPad) <= kEpiBytes);
struct EpiUnit {
  Job job;
  int slots[kMaxRoutes];
  bf16_t gscale;
};
constexpr int kSmemBytes = kStages * kStageBytes + kPairs * kEpiBytes + (2 * kStages + 2 + 2 * kPairs) * 8 +
                           (kStages + 2 + kPairs) * 4 + kPairs * int(sizeof(EpiUnit));

static_assert(kStageBytes % 128 == 0);
constexpr int kActStageK = kStageKSteps * 16, kActRowElems = kXRowBytes / 2;

struct GemmParams {
  const uint32_t* __restrict__ weight;
  const uint8_t* __restrict__ scale;
  const bf16_t* __restrict__ global_scale;
  const bf16_t* __restrict__ input;
  bf16_t* __restrict__ output;
  const int* __restrict__ route_slots;
  const Job* __restrict__ jobs;
  const int* __restrict__ num_jobs;
  uint32_t k_size, n_size, top_k, num_slots;
};

template <int kNT>
struct WarpOffsets {
  static constexpr int kWordL1 = 2 * 4 * kTileBytes, kScaleL1 = 2 * 4 * kScaleBytes;
  uint32_t word, scale, act[(kNT + 1) / 2];
  SGL_DEVICE WarpOffsets(int pair, int parity, int lane, int tile0) {
    const int tile = tile0 + pair / 2, block_pair = pair % 2;
    word = tile * 4 * kTileBytes + parity * 2 * kTileBytes + block_pair * kTileBytes + lane * 16;
    scale = kStageWBytes + tile * 4 * kScaleBytes + lane * 8 + block_pair * 4;
#pragma unroll
    for (int qp = 0; qp < (kNT + 1) / 2; ++qp) {
      const int q = 2 * qp;
      const int m = lane / 8, tile_q = q + 1 < kNT ? q + m / 2 : q;
      act[qp] = kStageWBytes + kStageSBytes + (tile_q * 8 + lane % 8) * kXRowBytes + (2 * parity + (m & 1)) * 16;
    }
  }
};

template <int kNT, int kSlots>
SGL_DEVICE void consume_stage(float (&acc)[2 * kSlots][kNT][4], const uint8_t* sbase, const WarpOffsets<kNT>& wo) {
  using WO = WarpOffsets<kNT>;
#pragma unroll
  for (int ch = 0; ch < kStageChunks; ++ch) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(sbase + wo.word + ch * kChunkWBytes);
    const uint4 v1 =
        kSlots == 2 ? *reinterpret_cast<const uint4*>(sbase + wo.word + ch * kChunkWBytes + WO::kWordL1) : v0;
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(sbase + wo.scale + ch * kChunkSBytes);
    const uint32_t q1 =
        kSlots == 2 ? *reinterpret_cast<const uint32_t*>(sbase + wo.scale + ch * kChunkSBytes + WO::kScaleL1) : q0;
    bf16x2_t fs[4];
    dequant_scale_pairs(q0, fs);
    dequant_scale_pairs(q1, fs + 2);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const int koff = (4 * ch + 2 * a) * 32;
      uint32_t b[kNT][2];
#pragma unroll
      for (int q = 0; q < kNT; q += 2) {
        uint32_t r[4];
        const uint32_t addr = smem_u32(sbase + wo.act[q / 2] + koff);
        if (q + 1 < kNT) {
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                       : "r"(addr));
          b[q + 1][0] = r[2];
          b[q + 1][1] = r[3];
        } else {
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
        }
        b[q][0] = r[0];
        b[q][1] = r[1];
      }
      const uint32_t w[4] = {a == 0 ? v0.x : v0.y, a == 0 ? v0.z : v0.w, a == 0 ? v1.x : v1.y, a == 0 ? v1.z : v1.w};
#pragma unroll
      for (int j = 0; j < 2 * kSlots; ++j) {
        uint32_t afrag[4];
        make_a_fragment(w[j], fs[j], afrag);
#pragma unroll
        for (int q = 0; q < kNT; ++q)
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
              "{%0, %1, %2, %3};"
              : "+f"(acc[j][q][0]), "+f"(acc[j][q][1]), "+f"(acc[j][q][2]), "+f"(acc[j][q][3])
              : "r"(afrag[0]), "r"(afrag[1]), "r"(afrag[2]), "r"(afrag[3]), "r"(b[q][0]), "r"(b[q][1]));
      }
    }
  }
}

struct Epilogue {
  uint8_t* buf;
  uint64_t* full;
  uint64_t* free;
  uint32_t* unit;
  EpiUnit* info;
};

template <int kNT, int kSlots>
SGL_DEVICE void consume_unit(
    uint8_t* smem,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    const Epilogue& epi,
    uint32_t unit,
    uint32_t half,
    uint32_t stages_per_unit,
    uint32_t seq,
    uint32_t& stage,
    uint32_t& phase) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, pair = warp / 2, parity = warp % 2;
  const int slot = kSlots == 1 && half == 2 ? 1 : 0;
  const WarpOffsets<kNT> wo(pair, parity, lane, 2 * slot);

  float acc[2 * kSlots][kNT][4] = {};

  auto advance = [&]() {
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  };
  for (uint32_t st = 0; st < stages_per_unit; ++st) {
    const uint32_t s0 = stage;
    mbar_wait(&full_bar[s0], phase);
    consume_stage<kNT, kSlots>(acc, smem + s0 * kStageBytes, wo);
    advance();
    release_slot(&empty_bar[s0], lane);
  }

  float* sums = reinterpret_cast<float*>(epi.buf + pair * kEpiBytes + parity * kXchgBytes);
  mbar_wait(&epi.free[pair], (seq & 1) ^ 1);
#pragma unroll
  for (int j = 0; j < 2 * kSlots; ++j)
#pragma unroll
    for (int q = 0; q < kNT; ++q)
      *reinterpret_cast<float4*>(sums + ((q * 4 + 2 * slot + j) * 32 + lane) * 4) =
          make_float4(acc[j][q][0], acc[j][q][1], acc[j][q][2], acc[j][q][3]);
}

template <bool kGemm1>
SGL_DEVICE void
finish_unit(const GemmParams& p, uint8_t* buf, int pair, int lane, const EpiUnit& info, uint32_t block, uint32_t half) {
  const Job& job = info.job;
  const int out_col = (pair / 2) * kTileRows + (pair % 2) * 32;
  const float* even = reinterpret_cast<const float*>(buf);
  const float* odd = reinterpret_cast<const float*>(buf + kXchgBytes);
  const bf16_t gscale = info.gscale;
  constexpr int kOutBlocks = kGemm1 ? 2 : 4, kOutCols = kOutBlocks * 16, kRowBytes = kOutCols * 2 + kOutRowPad;
  static_assert(8 * kRowBytes <= 4 * 32 * 16);
  uint8_t* rows = buf;
  const int tiles = (job.count + 7) / 8;
#pragma unroll 1
  for (int q = 0; q < tiles; ++q) {
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 a = *reinterpret_cast<const float4*>(even + ((q * 4 + j) * 32 + lane) * 4);
      const float4 b = *reinterpret_cast<const float4*>(odd + ((q * 4 + j) * 32 + lane) * 4);
      acc[j][0] = 0.0f + a.x + b.x;
      acc[j][1] = 0.0f + a.y + b.y;
      acc[j][2] = 0.0f + a.z + b.z;
      acc[j][3] = 0.0f + a.w + b.w;
    }
    __syncwarp();
#pragma unroll
    for (int jo = 0; jo < kOutBlocks; ++jo)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        bf16_t y;
        if constexpr (kGemm1) {
          const bf16_t g = __hmul(__float2bfloat16_rn(acc[jo][c]), gscale);
          const bf16_t u = __hmul(__float2bfloat16_rn(acc[jo + 2][c]), gscale);
          y = __float2bfloat16_rn(silu_mul(__bfloat162float(g), __bfloat162float(u)));
        } else {
          y = __hmul(__float2bfloat16_rn(acc[jo][c]), gscale);
        }
        *reinterpret_cast<bf16_t*>(rows + acc_token(lane, q, c) * kRowBytes + (jo * 16 + acc_row(lane, c)) * 2) = y;
      }
  }
  __syncwarp();
  constexpr int kChunksPerRow = kOutCols * 2 / 16;
  for (int idx = lane; idx < job.count * kChunksPerRow; idx += 32) {
    const int token = idx / kChunksPerRow, chunk = idx % kChunksPerRow;
    const uint4 v = *reinterpret_cast<const uint4*>(rows + token * kRowBytes + chunk * 16);
    bf16_t* dst;
    if constexpr (kGemm1) {
      const uint32_t col = block * (kUnitTiles / 2) * kTileRows + out_col + chunk * 8;
      dst = p.output + (size_t(col / kActStageK) * p.num_slots + job.begin + token) * kActRowElems + col % kActStageK;
    } else {
      if (half != 0 && chunk / 4 != int(half) - 1) continue;
      dst = p.output + size_t(info.slots[token]) * p.n_size + block * kUnitTiles * kTileRows + out_col +
            (chunk / 4) * (2 * kTileRows - 32) + chunk * 8;
    }
    *reinterpret_cast<uint4*>(dst) = v;
  }
  __syncwarp();  // the rows are read before the buffer is released
}

template <typename Claim>
SGL_DEVICE void produce_unit(
    const GemmParams& p,
    uint8_t* smem,
    uint64_t* empty_bar,
    uint64_t* full_bar,
    const Job& job,
    uint32_t block,
    uint32_t& stage,
    uint32_t& phase,
    const bf16_t* hidden,
    uint32_t direct,
    const int* ready,
    int ready_target,
    uint32_t* mailbox,
    uint32_t unit,
    Claim&& claim) {
  constexpr int kClaimLead = 2;
  const int producer = threadIdx.x / 32 - kConsumerWarps, lane = threadIdx.x % 32;
  // Producer 1 copies no row and arrives on no barrier, so it stays off the ring: a waiter that is no barrier's
  // participant can fall two phases behind, read the parity wrong and hold producer 0 at the unit's end forever.
  if (producer != 0) return;
  const uint32_t k_steps = p.k_size / 16, n_tiles = p.n_size / kTileRows, stages_per_unit = k_steps / kStageKSteps;
  const uint8_t* wexpert =
      reinterpret_cast<const uint8_t*>(p.weight) + size_t(job.expert) * k_steps * n_tiles * kTileBytes;
  const uint8_t* sexpert = p.scale + size_t(job.expert) * k_steps * p.n_size;
  const uint8_t* wunit = wexpert + size_t(block) * k_steps * kUnitTiles * kTileBytes;
  const uint8_t* sunit = sexpert + size_t(block) * k_steps * kUnitTiles * kScaleBytes;
  const bf16_t* rows = p.input + size_t(job.begin) * kActRowElems;
  const bf16_t* xrow = nullptr;
  for (uint32_t st = 0; st < stages_per_unit; ++st) {
    mbar_wait(&empty_bar[stage], phase ^ 1);
    __syncwarp();  // lane 0 fills alone: a lane reading the parity after the release would wait a phase too far
    uint8_t* sw = smem + stage * kStageBytes;
    uint8_t* ss = sw + kStageWBytes;
    uint8_t* sx = ss + kStageSBytes;
    const uint32_t kt0 = st * kStageKSteps, row_bytes = st < direct ? kStageKSteps * 32 : kXRowBytes;
    if (producer == 0 && lane == 0) {
      // The consumers read the unit off its first stage's slot; the arrive below releases the write.
      if (st == 0) mailbox[stage] = unit;
      mbar_arrive_expect_tx(&full_bar[stage], kStageWBytes + kStageSBytes + job.count * row_bytes);
      bulk_copy_ef(sw, wunit + size_t(kt0) * kUnitTiles * kTileBytes, kStageWBytes, &full_bar[stage]);
      bulk_copy_ef(ss, sunit + size_t(kt0) * kUnitTiles * kScaleBytes, kStageSBytes, &full_bar[stage]);
    }
    if (st == 0 && direct != 0 && lane < job.count)
      xrow = hidden + size_t(p.route_slots[job.begin + lane] / p.top_k) * p.k_size;
    // The rows are generic-proxy stores (the input's, the gather's or GEMM1's), read below by the async proxy.
    if (st < direct) {
      __syncwarp();
      if (xrow) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        bulk_copy_g2s(sx + lane * kXRowBytes, xrow + kt0 * 16, row_bytes, &full_bar[stage]);
      }
    } else if (lane == 0) {
      if (st == direct) {
        while (ld_acquire_gpu(ready) < ready_target)
          __nanosleep(64);
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");
      bulk_copy_g2s(sx, rows + size_t(st) * p.num_slots * kActRowElems, job.count * row_bytes, &full_bar[stage]);
    }
    __syncwarp();
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
    if (st + kClaimLead == stages_per_unit || (stages_per_unit < kClaimLead && st == 0)) claim();
  }
}

SGL_DEVICE void consume_unit_dispatch(
    const GemmParams& p,
    uint8_t* smem,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    const Epilogue& epi,
    const Job& job,
    uint32_t unit,
    uint32_t half,
    uint32_t seq,
    uint32_t& stage,
    uint32_t& phase) {
  const uint32_t stages_per_unit = p.k_size / 16 / kStageKSteps;
  const Job j = job;
  const int lane = threadIdx.x % 32;
  const int route_slot = lane < j.count ? p.route_slots[j.begin + lane] : 0;
  const bf16_t gscale = p.global_scale[j.expert];
  const int nt = (j.count + 7) / 8;
#define SWAPAB_UNIT(nt, slots) \
  consume_unit<nt, slots>(smem, full_bar, empty_bar, epi, unit, half, stages_per_unit, seq, stage, phase)
  if (half != 0 && j.count <= 8) {
    SWAPAB_UNIT(1, 1);
  } else if (nt <= 1) {
    SWAPAB_UNIT(1, 2);
  } else if (nt == 2) {
    SWAPAB_UNIT(2, 2);
  } else if (nt == 3) {
    SWAPAB_UNIT(3, 2);
  } else {
    SWAPAB_UNIT(4, 2);
  }
#undef SWAPAB_UNIT
  const int warp = threadIdx.x / 32, pair = warp / 2;
  if (warp % 2 == 0) {
    EpiUnit& info = epi.info[pair];
    info.slots[lane] = route_slot;
    if (lane == 0) {
      info.job = j;
      info.gscale = gscale;
      epi.unit[pair] = unit;
    }
  }
  mbar_arrive(&epi.full[pair]);
}

struct Items {
  uint32_t n1, n2, jobs, upj1, upj2, grid, whole = 0, count = 0;
  SGL_DEVICE void solve() {
    if (count != 0) return;
    const uint32_t spill = n1 % grid;
    const uint32_t late = spill != 0 ? (jobs - (n1 - spill) / upj1) * upj2 : 0;
    const uint32_t rem = n2 - (spill != 0 ? min(n2 - late, grid - spill) : 0);
    const uint32_t last = rem != 0 ? (rem - 1) % grid + 1 : grid, h = min(last, grid - last);
    whole = n1 + n2 - h;
    count = n1 + n2 + h;
  }
  SGL_DEVICE bool has(uint32_t item) {
    if (item < n1) return true;
    solve();
    return item < count;
  }
  SGL_DEVICE uint32_t unit(uint32_t item, uint32_t& half) {
    half = 0;
    if (item < n1) return item;
    solve();
    if (item < whole) return item;
    half = 1 + (item - whole) % 2;
    return whole + (item - whole) / 2;
  }
};

struct FusedParams {
  GemmParams g1, g2;
  const bf16_t* __restrict__ hidden;
  int* __restrict__ ready;
  int* __restrict__ next_unit;
  int* __restrict__ gathered;
};

template <bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads, 1) fused_kernel(const __grid_constant__ FusedParams fp) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem + kStages * kStageBytes + kPairs * kEpiBytes);
  uint64_t* empty_bar = full_bar + kStages;
  uint64_t* pub_bar = empty_bar + kStages;
  uint32_t* mailbox = reinterpret_cast<uint32_t*>(pub_bar + 2 + 2 * kPairs);
  EpiUnit* info = reinterpret_cast<EpiUnit*>(mailbox + kStages + 2 + kPairs);
  const Epilogue epi{smem + kStages * kStageBytes, pub_bar + 2, pub_bar + 2 + kPairs, mailbox + kStages + 2, info};
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full_bar[s], 1);
      mbar_init(&empty_bar[s], kConsumerWarps);
    }
    mbar_init(&pub_bar[0], kEpilogueWarps * 32);
    mbar_init(&pub_bar[1], kEpilogueWarps * 32);
    for (int g = 0; g < kPairs; ++g) {
      mbar_init(&epi.full[g], 2 * 32);
      mbar_init(&epi.free[g], 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  PDLWaitPrimary<kUsePDL>();
  const uint32_t upj1 = fp.g1.n_size / kTileRows / kUnitTiles, upj2 = fp.g2.n_size / kTileRows / kUnitTiles;
  const uint32_t num_jobs = uint32_t(*fp.g1.num_jobs), n1 = num_jobs * upj1;
  constexpr uint32_t kGatherWarps = kProducerWarps - 1 + kEpilogueWarps;
  if (threadIdx.x / 32 > kConsumerWarps) {
    const uint32_t lane = threadIdx.x % 32, share = threadIdx.x / 32 - kConsumerWarps - 1;
    uint32_t seen = 0;
    for (uint32_t j0 = 0; j0 < num_jobs; j0 += 32) {
      Job job{};
      if (j0 + lane < num_jobs) job = fp.g1.jobs[j0 + lane];
      for (uint32_t pos = blockIdx.x; pos < fp.g1.num_slots; pos += gridDim.x) {
        if (__ballot_sync(~0u, job.count > 8 && pos - uint32_t(job.begin) < uint32_t(job.count)) == 0) continue;
        if (seen++ % kGatherWarps != share) continue;
        const uint4* src =
            reinterpret_cast<const uint4*>(fp.hidden + size_t(fp.g1.route_slots[pos] / fp.g1.top_k) * fp.g1.k_size);
#pragma unroll 16
        for (uint32_t st = 0; st < fp.g1.k_size / kActStageK; ++st)
          *reinterpret_cast<uint4*>(
              const_cast<bf16_t*>(fp.g1.input) + (size_t(st) * fp.g1.num_slots + pos) * kActRowElems + lane * 8) =
              src[st * (kActStageK / 8) + lane];
      }
    }
    __syncwarp();
    if (lane == 0) {
      __threadfence();
      atomicAdd(fp.gathered, 1);
    }
  }
  Items items{n1, num_jobs * upj2, num_jobs, upj1, upj2, gridDim.x};
  uint32_t stage = 0, phase = 0;
  if (threadIdx.x / 32 >= kConsumerWarps + kProducerWarps) {
    const int e = threadIdx.x / 32 - kConsumerWarps - kProducerWarps, lane = threadIdx.x % 32;
    uint32_t gemm1_seq = 0;
    for (uint32_t seq = 0;; ++seq) {
      uint32_t unit = ~0u;
#pragma unroll 1
      for (int k = 0; k < kPairs / kEpilogueWarps; ++k) {
        const int pair = e * (kPairs / kEpilogueWarps) + k;
        mbar_wait(&epi.full[pair], seq & 1);
        const uint32_t item = epi.unit[pair];
        if (item == ~0u) return;
        const uint32_t half = item >> 30;
        unit = item & 0x3fffffffu;
        uint8_t* buf = epi.buf + pair * kEpiBytes;
        if (unit < n1) {
          finish_unit<true>(fp.g1, buf, pair, lane, epi.info[pair], unit % upj1, 0);
        } else {
          finish_unit<false>(fp.g2, buf, pair, lane, epi.info[pair], (unit - n1) % upj2, half);
        }
        mbar_arrive(&epi.free[pair]);
      }
      if (unit < n1) {
        // Publish once every epilogue warp stored: lanes arrive (release); one warp waits (acquire), fences, counts.
        uint64_t* bar = &pub_bar[gemm1_seq & 1];
        mbar_arrive(bar);
        if (e == int(gemm1_seq % kEpilogueWarps)) {
          mbar_wait(bar, (gemm1_seq >> 1) & 1);
          if (lane == 0) {
            __threadfence();
            atomicAdd(fp.ready + unit / upj1, 1);
          }
        }
        ++gemm1_seq;
      }
    }
  }
  if (threadIdx.x / 32 >= kConsumerWarps) {
    const int producer = threadIdx.x / 32 - kConsumerWarps, lane = threadIdx.x % 32;
    uint32_t* next_slot = mailbox + kStages;
    uint32_t item = blockIdx.x, claims = 0;
    while (items.has(item)) {
      auto claim = [&]() {
        if (producer == 0 && lane == 0) next_slot[claims & 1] = gridDim.x + uint32_t(atomicAdd(fp.next_unit, 1));
      };
      uint32_t half;
      const uint32_t unit = items.unit(item, half);
#define SWAPAB_PRODUCE(p, job, block, src, direct, ready, target, word) \
  produce_unit(p, smem, empty_bar, full_bar, job, block, stage, phase, src, direct, ready, target, mailbox, word, claim)
      if (unit < n1) {
        const Job& job = fp.g1.jobs[unit / upj1];
        const uint32_t direct = job.count <= 8 ? ~0u : claims == 0 ? 8 : 0;
        SWAPAB_PRODUCE(fp.g1, job, unit % upj1, fp.hidden, direct, fp.gathered, int(kGatherWarps * gridDim.x), unit);
      } else {
        const uint32_t job = (unit - n1) / upj2;
        SWAPAB_PRODUCE(
            fp.g2, fp.g2.jobs[job], (unit - n1) % upj2, nullptr, 0, fp.ready + job, int(upj1), unit | half << 30);
      }
#undef SWAPAB_PRODUCE
      asm volatile("bar.sync %0, %1;" ::"n"(2 * kPairs + 1), "n"(kProducerWarps * 32) : "memory");
      item = next_slot[claims & 1];
      ++claims;
    }
    if (producer == 0) mbar_wait(&empty_bar[stage], phase ^ 1);
    if (producer == 0 && lane == 0) {
      mailbox[stage] = ~0u;
      mbar_arrive(&full_bar[stage]);
    }
    return;
  }
  uint32_t seq = 0;
  for (;;) {
    mbar_wait(&full_bar[stage], phase);  // acquires the posted unit; consume_unit's wait then returns at once
    const uint32_t item = mailbox[stage];
    if (item == ~0u) break;
    const uint32_t half = item >> 30, unit = item & 0x3fffffffu;
    const GemmParams& g = unit < n1 ? fp.g1 : fp.g2;
    const Job& job = unit < n1 ? fp.g1.jobs[unit / upj1] : fp.g2.jobs[(unit - n1) / upj2];
    consume_unit_dispatch(g, smem, full_bar, empty_bar, epi, job, item, half, seq, stage, phase);
    ++seq;
  }
  const int pair = threadIdx.x / 64;
  mbar_wait(&epi.free[pair], (seq & 1) ^ 1);
  if (threadIdx.x % 64 == 0) epi.unit[pair] = ~0u;
  mbar_arrive(&epi.full[pair]);
  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::marlin_swapab

namespace host::marlin_swapab {

using namespace marlin_routed;

template <bool kUsePDL>
void moe(
    TV hidden,
    TV staged,
    TV act,
    TV output,
    TV w13,
    TV w13_scale,
    TV w13_global_scale,
    TV w2,
    TV w2_scale,
    TV w2_global_scale,
    TV route_slots,
    TV jobs,
    TV num_jobs,
    TV ready,
    int64_t top_k) {
  using namespace device::marlin_swapab;
  SymbolicSize E{"experts"}, T{"tokens"}, S{"slots"}, H{"hidden"}, A1{"staged_row"}, A2{"act_row"};
  SymbolicSize J{"jobs"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_cuda<bf16_t>({T, H}, device, hidden);
  verify_cuda<bf16_t>({S, A1}, device, staged);
  verify_cuda<bf16_t>({S, A2}, device, act);
  verify_cuda<bf16_t>({S, H}, device, output);
  const int64_t hidden_size = H.unwrap(), intermediate_size = w2.size(1) * 16, n1 = 2 * intermediate_size;
  CHECK_HOST(
      A1.unwrap() == hidden_size / kActStageK * kActRowElems &&
      A2.unwrap() == intermediate_size / kActStageK * kActRowElems)
      << "staged, act";
  CHECK_HOST(hidden_size % (16 * kStageKSteps) == 0 && intermediate_size % (16 * kStageKSteps) == 0)
      << "sizes % " << 16 * kStageKSteps;
  CHECK_HOST(n1 % (kTileRows * kUnitTiles * 2) == 0 && hidden_size % (kTileRows * kUnitTiles) == 0)
      << "sizes % " << kTileRows * kUnitTiles;
  verify_experts(E, hidden_size, n1, device, w13, w13_scale, w13_global_scale);
  verify_experts(E, intermediate_size, hidden_size, device, w2, w2_scale, w2_global_scale);
  verify_cuda<int>({S}, device, route_slots);
  verify_cuda<int>({J, 4}, device, jobs);
  verify_cuda<int>({1}, device, num_jobs);
  SymbolicSize R{"counters"};
  verify_cuda<int>({R}, device, ready);
  CHECK_HOST(R.unwrap() == J.unwrap() + 2) << "ready";
  auto gemm = [&](auto w, auto s, auto g, auto in, auto out, int64_t k, int64_t n) {
    return GemmParams{
        ptr<const uint32_t>(w),
        ptr<const uint8_t>(s),
        ptr<const bf16_t>(g),
        ptr<const bf16_t>(in),
        ptr<bf16_t>(out),
        ptr<const int>(route_slots),
        ptr<const Job>(jobs),
        ptr<const int>(num_jobs),
        uint32_t(k),
        uint32_t(n),
        uint32_t(top_k),
        uint32_t(S.unwrap())};
  };
  const FusedParams params{
      gemm(w13, w13_scale, w13_global_scale, staged, act, hidden_size, n1),
      gemm(w2, w2_scale, w2_global_scale, act, output, intermediate_size, hidden_size),
      ptr<const bf16_t>(hidden),
      ptr<int>(ready),
      ptr<int>(ready) + J.unwrap(),
      ptr<int>(ready) + J.unwrap() + 1};
  const auto dev = device.unwrap();
  auto kernel = fused_kernel<kUsePDL>;
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  int per_sm = 0;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kNumThreads, kSmemBytes));
  CHECK_HOST(per_sm >= 1) << "per_sm";
  const uint32_t grid = runtime::get_sm_count(dev.device_id);
  cudaLaunchAttribute attrs[2] = {
      {.id = cudaLaunchAttributeCooperative, .val = {.cooperative = 1}},
      {.id = cudaLaunchAttributeProgrammaticStreamSerialization,
       .val = {.programmaticStreamSerializationAllowed = kUsePDL}}};
  const cudaLaunchConfig_t config{grid, kNumThreads, kSmemBytes, LaunchKernel::resolve_device(dev), attrs, 2};
  CHECK_CUDA(cudaLaunchKernelEx(&config, kernel, params));
}

}  // namespace host::marlin_swapab

}  // namespace sglang
