// Routed experts at verify sizes (<= 256 tokens): one pass over each hit expert's weights, cut into equal per-SM
// shares. A job is one expert's routes (<= 128, more split evenly) padded to a wgmma width N: a power of two from
// 8, or from 32 above 64 tokens (more widths per kernel make ptxas serialize wgmma or spill at 168 registers).
// A unit is one K step of 64 of a 128-row group; CTAs take contiguous unit ranges weighted by max(64, N), gate/up
// then down. A split group is summed in FP32, in K order, by the CTA holding its first K steps. Roundings are
// kernel.cuh's (Marlin's, silu_and_mul's); only the order of the FP32 sums differs.
#pragma once

#include "kernel.cuh"

namespace sglang {

namespace device::hopper_nvfp4_moe {

constexpr int kVerifyMaxTokens = 256;
constexpr int kUnitBytes = 4608;  // 4096 B codes + 512 B scales
constexpr int kVerifySlotBytes = 45056;
constexpr int kVerifyStagingBytes = 128 * kStagedRowBytes;  // also holds a gate/up group's 128 x 128 B
constexpr int kMaxJobRoutes = 128;
// 32 local experts plus the split jobs: at most 2048 / 128.
constexpr int kMaxJobs = 48;
// A CTA's range crosses <= ~64 groups of a GEMM (2x the mean at the widest cost ratio) plus one per job.
constexpr int kMaxSegments = 128;
constexpr int kVerifySmemBytes = 3072 + kNumSlots * kVerifySlotBytes + kVerifyStagingBytes + 2 * kMaxSegments * 8;
// Odd-K-step sums of an mma.sync kernel's second consumer set: 256 threads x 8 floats a round.
constexpr int kVerifyExchangeBytes = 256 * 8 * 4;
// Offsets from the 1024-aligned base.
constexpr uint32_t kVFull = 0, kVEmpty = 32, kVStored = 64, kVSumReady = 80, kVStagingFree = 96;
constexpr uint32_t kVRouteCounts = 128, kVNumJobs = 1012, kVNumSegments = 1016, kVJobs = 1024;
constexpr uint32_t kVRing = 2048, kVStaging = kVRing + kNumSlots * kVerifySlotBytes;
constexpr uint32_t kVSegments = kVStaging + kVerifyStagingBytes;
constexpr uint32_t kVExchange = kVSegments + 2 * kMaxSegments * 8;

SGL_DEVICE constexpr int verify_width(int routes, int min_width) {
  int w = min_width;
  while (w < routes) w <<= 1;
  return w;
}
// K steps of 64 a ring slot holds at width N, with their activation lines: 8, 6, 5, 3, 2 at N 8 to 128.
SGL_DEVICE constexpr int stage_steps(int n) {
  return kVerifySlotBytes / (kUnitBytes + 128 * n) < 8 ? kVerifySlotBytes / (kUnitBytes + 128 * n) : 8;
}
// Up to this width jobs run on mma.sync m16n8k16, four consumer warpgroups (even / odd K steps: wgmma's acc /
// acc2, same bits). H200 EP8, judge routings, vs two-warpgroup wgmma: 0.88-0.89 at T 8-16, 0.96-0.97 at 24-32;
// four-warpgroup wgmma 1.04, mixed mma.sync / wgmma widths 1.19.
constexpr int kVerifyMmaMaxWidth = 32;
constexpr int verify_threads(int max_width) {
  return max_width <= kVerifyMmaMaxWidth ? 640 : 384;
}
constexpr int verify_smem_bytes(int max_width) {
  return kVerifySmemBytes + (max_width <= kVerifyMmaMaxWidth ? kVerifyExchangeBytes : 0);
}
// Up to this width: a PDL launch that builds its own job table. H200 EP8 vs plain launch: T 8/16/24/32
// 0.989/0.996/0.976/0.979, T 48/64 1.012/1.017; weight copies before the PDL wait too: 1.006.
constexpr int kVerifyPdlMaxWidth = 32;
// From 64 routes the wgmma takes about as long as the unit's weights take to stream in.
SGL_DEVICE int unit_cost(int n) {
  return n < 64 ? 64 : n;
}

struct VerifyParams {
  const uint16_t* __restrict__ g13;  // [E] global scale, BF16 bits
  const uint16_t* __restrict__ g2;
  const uint8_t* w13;  // raw bytes, for bulk copies
  const uint8_t* w13_scale;
  const uint8_t* w2;
  const uint8_t* w2_scale;
  const uint8_t* __restrict__ x_tiles;  // per job: [K step][N routes][64 values], 128 B swizzle
  uint8_t* inter_tiles;                 // the same layout over the intermediate
  __nv_bfloat16* out;                   // [routes, hidden]
  const int32_t* __restrict__ row_slot;  // route of each job row, -1 on pad rows
  const int4* __restrict__ jobs;         // {expert, first row, N, routes}
  const int32_t* __restrict__ num_jobs;
  // PDL kernels build their own job table from these.
  const int32_t* __restrict__ topk_ids;  // [num_tokens, top_k]
  const int32_t* __restrict__ map;       // [global experts] local id or -1; null when the ids are local
  int32_t num_tokens, top_k, min_width;
  int32_t* group_count;  // [jobs][inter / 64] then [jobs][hidden / 128]: K steps summed per group
  int32_t* ready;        // [jobs] gate/up groups of the job written to inter_tiles
  float* partials;       // [CTA][GEMM][first, last segment][128 * N max]
  int32_t partial_floats;
  uint32_t hidden;
  uint32_t inter;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

SGL_DEVICE void ld_matrix_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
// d[4j..4j+3] += A (warp's 16 rows x 16 K) * B (16 K x routes 8j..8j+7), in the register-A wgmma's acc registers.
template <int R>
SGL_DEVICE void mma_k16(float (&d)[R], int j, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[4 * j]), "+f"(d[4 * j + 1]), "+f"(d[4 * j + 2]), "+f"(d[4 * j + 3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif  // __CUDA_ARCH_FEAT_SM90_ALL

// P6S order (repack_nvfp4_experts_to_p6s_): a unit is 4096 B codes (16 B a lane), 512 B scales (8 B a lane).
struct P6SLayout {
  struct Lane {
    uint32_t codes, scales;
  };
  template <int S>
  SGL_DEVICE static Lane lane_of(bool, int warp, int lane) {
    return {static_cast<uint32_t>(warp * 512 + lane * 16), static_cast<uint32_t>(S * 4096 + warp * 64 + (lane >> 2) * 8)};
  }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  template <int kQ>
  struct Raw {
    uint32_t w[kQ];
    uint2 s;
  };
  template <int kQ>
  SGL_DEVICE static void load(const Lane& l, uint32_t weight, int step, int q0, Raw<kQ>& r) {
    const uint32_t at = weight + l.codes + step * 4096 + q0 * 4;
    if constexpr (kQ == 4) {
      const uint4 v = ld_shared_v4(at);
      r.w[0] = v.x, r.w[1] = v.y, r.w[2] = v.z, r.w[3] = v.w;
    } else {
      static_assert(kQ == 2);
      const uint2 v = ld_shared_v2(at);
      r.w[0] = v.x, r.w[1] = v.y;
    }
    r.s = ld_shared_v2(weight + l.scales + step * 512);
  }
  template <int kQ>
  SGL_DEVICE static void decode(const Lane&, const Raw<kQ>& r, int q0, uint32_t (&a)[kQ][4]) {
#pragma unroll
    for (int q = 0; q < kQ; ++q) p6s_fragment(r.w[q], r.s, q0 + q, a[q]);
  }
  SGL_DEVICE static void issue(
      const VerifyParams& p,
      int down,
      int expert,
      int g,
      int k,
      int steps,
      int stage_steps,
      uint32_t dst,
      uint32_t bar) {
    const size_t groups = down ? p.hidden / 128 : p.inter / 64, ksteps = (down ? p.inter : p.hidden) / 64;
    const size_t unit = (static_cast<size_t>(expert) * groups + g) * ksteps + k;
    bulk_load(dst, (down ? p.w2 : p.w13) + unit * 4096, steps * 4096, bar);
    bulk_load(dst + stage_steps * 4096, (down ? p.w2_scale : p.w13_scale) + unit * 512, steps * 512, bar);
  }
#endif
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

SGL_DEVICE int warp_inclusive_scan(int v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += u;
  }
  return v;
}

SGL_DEVICE uint32_t ld_acquire_gpu(const int32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// This CTA's segments of one GEMM: pieces of cost range [total*i/G, total*(i+1)/G) within one group, as
// {job | group << 8 | others << 24 | first << 31, first K | steps << 16}; `others`, on a split group's head
// (its K step 0), counts the later CTAs holding the rest, each in its first segment.
SGL_DEVICE void build_segments(uint32_t base, int num_jobs, int down, int groups, int steps, int lane) {
  const int units = groups * steps;
  const uint32_t G = gridDim.x, cta = blockIdx.x;
  int total = 0;
  for (int j0 = 0; j0 < num_jobs; j0 += 32) {
    const int j = j0 + lane;
    total += __reduce_add_sync(
        0xffffffffu, j < num_jobs ? units * unit_cost(static_cast<int>(ld_shared(base + kVJobs + 16 * j + 8))) : 0);
  }
  // total x G stays under 2^32: at most 48 jobs of 4096 units of cost 128 or less, on 132 SMs.
  const uint32_t ut = static_cast<uint32_t>(total);
  const int lo = static_cast<int>(ut * cta / G), hi = static_cast<int>(ut * (cta + 1) / G);
  const uint32_t list = base + kVSegments + down * kMaxSegments * 8;
  int carry = 0, out = 0;
  for (int j0 = 0; j0 < num_jobs; j0 += 32) {
    const int j = j0 + lane;
    const bool valid = j < num_jobs;
    const int w = valid ? unit_cost(static_cast<int>(ld_shared(base + kVJobs + 16 * j + 8))) : 64;
    const int cost = valid ? units * w : 0;
    const int incl = warp_inclusive_scan(cost, lane), p = carry + incl - cost;
    const int u = valid ? min(units, (max(lo - p, 0) + w - 1) / w) : 0;
    const int end = valid ? min(units, (max(hi - p, 0) + w - 1) / w) : 0;
    const int nseg = end > u ? (end - 1) / steps - u / steps + 1 : 0;
    const int seg_incl = warp_inclusive_scan(nseg, lane);
    int at = out + seg_incl - nseg;
    for (int g = u / steps; nseg > 0 && g <= (end - 1) / steps; ++g, ++at) {
      const int k = max(u, g * steps) - g * steps;
      const int count = min(end, (g + 1) * steps) - g * steps - k;
      uint32_t others = 0;
      if (k == 0 && count != steps) {
        const uint32_t x1 = static_cast<uint32_t>(p + (g * steps + steps - 1) * w);
        others = ((x1 + 1) * G + ut - 1) / ut - 1 - cta;
      }
      if (at < kMaxSegments) {
        st_shared(list + 8 * at, static_cast<uint32_t>(j | (g << 8)) | (others << 24) | (at == 0 ? 0x80000000u : 0u));
        st_shared(list + 8 * at + 4, static_cast<uint32_t>(k | (count << 16)));
      }
    }
    carry += __shfl_sync(0xffffffffu, incl, 31);
    out += __shfl_sync(0xffffffffu, seg_incl, 31);
  }
  if (lane == 0) st_shared(base + kVNumSegments + 4 * down, static_cast<uint32_t>(min(out, kMaxSegments)));
}

struct Consumer {
  uint32_t base;
  int num_jobs, consumer, warp, lane;
  bool odd;          // the second consumer set of an mma.sync kernel: odd K steps, no epilogues
  uint32_t stage;    // ring stages consumed
  int pending_job;   // gate/up groups stored but not yet published on `ready`
  int pending_count;
};

SGL_DEVICE void publish(const VerifyParams& p, Consumer& c) {
  if (c.consumer == 0 && c.pending_count > 0) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    atomicAdd(p.ready + c.pending_job, c.pending_count);
    c.pending_count = 0;
  }
}

// Gate/up rows to SiLU-and-mul, as the job's K step g of the down GEMM's activations.
template <int N>
SGL_DEVICE void gate_epilogue(
    const VerifyParams& p, Consumer& c, int j, int4 job, int g, uint32_t global_bits, const float (&acc)[N / 2]) {
  const uint32_t stg = c.base + kVStaging;
  const uint32_t global_scale = global_bits | (global_bits << 16);
  stage_gated<N>(stg, acc, global_scale, c.warp, c.lane);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (c.consumer == 0) {
    if (c.pending_job != j) {
      publish(p, c);
      c.pending_job = j;
    }
    uint8_t* dst = p.inter_tiles + static_cast<size_t>(job.y) * p.inter * 2 + static_cast<size_t>(g) * N * 128;
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(stg), "r"(N * 128)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    ++c.pending_count;
  }
}

// Down rows to BF16 as Marlin rounds them, scattered to the routes' output rows.
template <int N>
constexpr int kSlotLoads = (N * 16 + 255) / 256;  // output rows' 16 B pieces a consumer thread stores

template <int N>
SGL_DEVICE void down_epilogue(
    const VerifyParams& p,
    Consumer& c,
    int g,
    uint32_t global_bits,
    const int32_t (&slots)[kSlotLoads<N>],
    const float (&acc)[N / 2]) {
  const uint32_t stg = c.base + kVStaging;
  const uint32_t global_scale = global_bits | (global_bits << 16);
  __nv_bfloat16* out_column = p.out + g * 128;
  stage_down<N / 8, 0>(stg, acc, global_scale, c.warp, c.lane);
  consumer_sync();
#pragma unroll
  for (int s = 0; s < kSlotLoads<N>; ++s) {
    const int i = c.consumer + 256 * s, t = i >> 4, col = i & 15;
    if (i < N * 16 && slots[s] >= 0) {
      const uint4 v = ld_shared_v4(stg + t * kStagedRowBytes + col * 16);
      *reinterpret_cast<uint4*>(out_column + static_cast<size_t>(slots[s]) * p.hidden + col * 8) = v;
    }
  }
  consumer_sync();
}

// mma.sync K loop, 16 rows a warp: even K steps on the first consumer set, odd on the second (wgmma's acc2).
template <int N, class Layout>
SGL_DEVICE void mma_steps(Consumer& c, const typename Layout::Lane& lane, int down, int count, bool first,
                          float (&acc)[N / 2]) {
  constexpr int S = stage_steps(N);
  const uint32_t full = c.base + kVFull, empty = c.base + kVEmpty, ring = c.base + kVRing;
  const uint32_t row = c.lane & 7;
  // Routes a pass of B fragments covers: all of them up to 16, halves of 16 above (registers).
  constexpr int kJ = N <= 16 ? N / 8 : 2;
  struct Step {
    typename Layout::template Raw<4> w;
    uint32_t b[2][kJ][4];  // two K tiles a load, from the same swizzled lines the wgmma reads
  };
  auto load_b = [&](uint32_t slot_base, int in_stage, int j0, Step& o) {
    const uint32_t lines = slot_base + in_stage * N * 128;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int jn = 0; jn < kJ; ++jn) {
        const uint32_t chunk = 4 * h + (c.lane >> 3);
        ld_matrix_x4(lines + (8 * (j0 + jn) + row) * 128 + ((chunk ^ row) << 4), o.b[h][jn]);
      }
    }
  };
  auto load = [&](uint32_t slot_base, int in_stage, Step& o) {
    Layout::template load<4>(lane, slot_base + S * N * 128, in_stage, 0, o.w);
    load_b(slot_base, in_stage, 0, o);
  };
  auto mma_pass = [&](const uint32_t (&a)[4][4], const Step& o, int j0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int jn = 0; jn < kJ; ++jn) {
        mma_k16(acc, j0 + jn, a[q], o.b[q / 2][jn][2 * (q & 1)], o.b[q / 2][jn][2 * (q & 1) + 1]);
      }
    }
  };
  const int stages = (count + S - 1) / S;
  for (int st = 0; st < stages; ++st) {
    const uint32_t stage = c.stage + st, slot = stage & (kNumSlots - 1);
    const uint32_t slot_base = ring + slot * kVerifySlotBytes;
    const int end = min(count, (st + 1) * S) - st * S;
    // A set takes the steps of its parity in the segment (a stage of 5 steps at width 32 flips it).
    const int i0 = (c.odd ^ (st * S)) & 1;
    if (i0 < end) {
      mbar_wait(full + 8 * slot, (stage / kNumSlots) & 1);
      for (int i = i0; i < end; i += 2) {
        Step o;
        load(slot_base, i, o);
        uint32_t a[4][4];
        Layout::template decode<4>(lane, o.w, 0, a);
        mma_pass(a, o, 0);
#pragma unroll
        for (int j0 = kJ; j0 < N / 8; j0 += kJ) {
          load_b(slot_base, i, j0, o);
          mma_pass(a, o, j0);
        }
      }
    }
    // The slot's values are in registers once the MMAs that read them have issued.
    mbar_arrive(empty + 8 * slot);
  }
  c.stage += stages;
}

// K steps [k, k + count) of group g of job j, then the epilogue if this CTA holds the group or is its last contributor.
template <int N, class Layout, bool kMma, bool kPdl>
SGL_DEVICE void run_segment(
    const VerifyParams& p, Consumer& c, int down, int j, int4 job, int g, int k0, int count, int others, bool first) {
  constexpr int S = stage_steps(N);
  const int steps = static_cast<int>((down ? p.inter : p.hidden) / 64);
  const bool split = count != steps, head = split && k0 == 0;
  // The epilogue's global loads go out before the K loop, which hides their latency.
  uint32_t global_bits = 0;
  int32_t slots[kSlotLoads<N>];
  if (!(kMma && c.odd) && (!split || head)) {
    global_bits = down ? p.g2[job.x] : p.g13[job.x];
#pragma unroll
    for (int s = 0; s < kSlotLoads<N>; ++s) {
      const int i = c.consumer + 256 * s;
      // After a PDL wait, not a constant-cache load that ptxas may hoist above it.
      const int32_t* slot = p.row_slot + job.y + (i >> 4);
      slots[s] = down && i < N * 16 ? (kPdl ? __ldcg(slot) : *slot) : -1;
    }
  }
  // A head's later contributors' partials are copied into the staging area once its last bulk store has read it.
  if (head && c.consumer == 0) {
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    mbar_arrive(c.base + kVStagingFree + 8 * down);
  }
  // Fragments per commit group, two accumulator sets to break the dependency, as 168 registers allow.
  constexpr int kQ = N <= 64 ? 4 : 2;
  constexpr int kGroups = 4 / kQ;
  constexpr bool kTwo = N <= 32 && !kMma;
  const uint32_t full = c.base + kVFull, empty = c.base + kVEmpty, ring = c.base + kVRing;
  const typename Layout::Lane lane = Layout::template lane_of<S>(!down, c.warp, c.lane);
  float acc[N / 2], acc2[kTwo ? N / 2 : 1];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    acc[i] = 0.f;
    if constexpr (kTwo) acc2[i] = 0.f;
  }
  if constexpr (kMma) {
    mma_steps<N, Layout>(c, lane, down, count, first, acc);
    // Odd steps' sums go to the first set, added as the wgmma loop adds acc2, 8 a thread at a time.
    const uint32_t x = c.base + kVExchange + 4 * (c.consumer & 255);
#pragma unroll
    for (int k0 = 0; k0 < N / 2; k0 += 8) {
      constexpr int kChunk = N / 2 < 8 ? N / 2 : 8;
      if (c.odd) {
#pragma unroll
        for (int k = 0; k < kChunk; ++k) st_shared(x + 1024 * k, __float_as_uint(acc[k0 + k]));
        asm volatile("bar.arrive 2, 512;" ::: "memory");
        asm volatile("bar.sync 3, 512;" ::: "memory");
      } else {
        asm volatile("bar.sync 2, 512;" ::: "memory");
#pragma unroll
        for (int k = 0; k < kChunk; ++k) acc[k0 + k] += __uint_as_float(ld_shared(x + 1024 * k));
        asm volatile("bar.arrive 3, 512;" ::: "memory");
      }
    }
    if (c.odd) return;
  } else {
    uint32_t a[2][kQ][4];
    int pending = -1;
    auto group = [&]<int B>(int t) {
      const int i = t / kGroups, sub = t % kGroups, in_stage = i % S;
      const uint32_t slot = c.stage & (kNumSlots - 1);
      const uint32_t slot_base = ring + slot * kVerifySlotBytes;
      if (in_stage == 0 && sub == 0) {
        mbar_wait(full + 8 * slot, (c.stage / kNumSlots) & 1);
      }
      typename Layout::template Raw<kQ> raw;
      Layout::template load<kQ>(lane, slot_base + S * N * 128, in_stage, sub * kQ, raw);
      Layout::template decode<kQ>(lane, raw, sub * kQ, a[B]);
      const uint64_t descriptor = smem_desc(slot_base + in_stage * N * 128) + 2 * sub * kQ;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < kQ; ++q) {
        if constexpr (kTwo) {
          wgmma<N>(B == 1 ? acc2 : acc, a[B][q], descriptor + 2 * q);
        } else {
          wgmma<N>(acc, a[B][q], descriptor + 2 * q);
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (in_stage == 0 && sub == 0 && pending >= 0) {
        mbar_arrive(empty + 8 * pending);
        pending = -1;
      }
      if (sub == kGroups - 1 && (in_stage == S - 1 || i == count - 1)) {
        pending = static_cast<int>(slot);
        ++c.stage;
      }
    };
    const int groups = count * kGroups;
    int t = 0;
    for (; t + 1 < groups; t += 2) {
      group.template operator()<0>(t);
      group.template operator()<1>(t + 1);
    }
    if (t < groups) group.template operator()<0>(t);
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc(acc);
    if constexpr (kTwo) fence_acc(acc2);
    mbar_arrive(empty + 8 * pending);
  }
  if constexpr (kTwo) {
#pragma unroll
    for (int k = 0; k < N / 2; ++k) acc[k] += acc2[k];
  }
  if (split && !head) {
    // FP32 partials of a group's later K steps; the helper thread publishes them for the group's head.
    float* mine = p.partials + static_cast<size_t>((blockIdx.x * 2 + down) * 2) * p.partial_floats;
#pragma unroll
    for (int k = 0; k < N / 2; ++k) __stcg(mine + k * 256 + c.consumer, acc[k]);
    mbar_arrive(c.base + kVStored + 8 * down);
    return;
  }
  if (head) {
    // The head holds the first K steps so finishes last: it adds the others' partials in K order.
    mbar_wait(c.base + kVSumReady + 8 * down, 0);
    if (others == 1 && 512 * N <= kVerifyStagingBytes) {
      const uint32_t stg = c.base + kVStaging;
#pragma unroll
      for (int k = 0; k < N / 2; ++k) acc[k] += __uint_as_float(ld_shared(stg + 4 * (k * 256 + c.consumer)));
    } else {
      for (int o = 1; o <= others; ++o) {
        const float* part =
            p.partials + static_cast<size_t>(((blockIdx.x + o) * 2 + down) * 2) * p.partial_floats;
#pragma unroll
        for (int k = 0; k < N / 2; ++k) acc[k] += __ldcg(part + k * 256 + c.consumer);
      }
    }
    consumer_sync();
  }
  // The staging area is free once the last bulk store has read it.
  if (c.consumer == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  consumer_sync();
  if (down) {
    down_epilogue<N>(p, c, g, global_bits, slots, acc);
  } else {
    gate_epilogue<N>(p, c, j, job, g, global_bits, acc);
  }
}

#endif  // __CUDA_ARCH_FEAT_SM90_ALL

// Jobs of widths kMinWidth to kMaxWidth, the range the route kernel uses for the call's token count.
template <class Layout, int kMinWidth, int kMaxWidth>
__global__ void __launch_bounds__(verify_threads(kMaxWidth), 1)
    verify_kernel(const VerifyParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t base = (static_cast<uint32_t>(__cvta_generic_to_shared(raw)) + 1023) & ~1023u;
  const uint32_t full = base + kVFull, empty = base + kVEmpty;
  // The finalize after this kernel may launch now; it waits for this grid before reading the rows.
  PDLTriggerSecondary<true>();
  if (threadIdx.x == 0) {
    for (int i = 0; i < kNumSlots; ++i) {
      mbar_init(full + i * 8, 1);
      mbar_init(empty + i * 8, verify_threads(kMaxWidth) - 128);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(base + kVStored + i * 8, 256);
      mbar_init(base + kVSumReady + i * 8, 1);
      mbar_init(base + kVStagingFree + i * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;" ::: "memory");
  }
  constexpr bool kPdl = kMaxWidth <= kVerifyPdlMaxWidth;
  int num_jobs;
  if constexpr (!kPdl) {
    // The table has kMaxJobs rows whatever the job count, so both loads go out at once.
    num_jobs = *p.num_jobs;
    if (threadIdx.x < kMaxJobs) {
      const int4 jb = p.jobs[threadIdx.x];
      st_shared(base + kVJobs + 16 * threadIdx.x, jb.x);
      st_shared(base + kVJobs + 16 * threadIdx.x + 4, jb.y);
      st_shared(base + kVJobs + 16 * threadIdx.x + 8, jb.z);
      st_shared(base + kVJobs + 16 * threadIdx.x + 12, jb.w);
    }
  } else {
    // verify_route_kernel's job table, from the ids its launch waited for: nothing here waits for that kernel.
    if (threadIdx.x < kMaxLocalExperts) st_shared(base + kVRouteCounts + 4 * threadIdx.x, 0);
    __syncthreads();
    for (int r = threadIdx.x; r < p.num_tokens * p.top_k; r += blockDim.x) {
      int e = p.topk_ids[r];
      if (p.map != nullptr) e = e < 0 ? -1 : p.map[e];
      if (e >= 0) asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(base + kVRouteCounts + 4 * e) : "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int n = static_cast<int>(ld_shared(base + kVRouteCounts + 4 * threadIdx.x));
      const int parts = (n + kMaxJobRoutes - 1) / kMaxJobRoutes, q = parts > 0 ? (n + parts - 1) / parts : 0;
      int w_all = 0;
      for (int i = 0; i < parts; ++i) w_all += verify_width(min(q, n - i * q), p.min_width);
      const int rows = warp_inclusive_scan(w_all, threadIdx.x), hit = warp_inclusive_scan(parts, threadIdx.x);
      int row = rows - w_all;
      for (int i = 0; i < parts; ++i) {
        const int m = min(q, n - i * q), w = verify_width(m, p.min_width);
        const uint32_t at = base + kVJobs + 16 * (hit - parts + i);
        st_shared(at, threadIdx.x), st_shared(at + 4, row), st_shared(at + 8, w), st_shared(at + 12, m);
        row += w;
      }
      if (threadIdx.x == 31) st_shared(base + kVNumJobs, hit);
    }
  }
  __syncthreads();
  if constexpr (kPdl) num_jobs = static_cast<int>(ld_shared(base + kVNumJobs));
  const int groups_up = static_cast<int>(p.inter / 64), groups_down = static_cast<int>(p.hidden / 128);
  if (threadIdx.x < 64) {
    const int down = threadIdx.x >> 5;
    build_segments(base, num_jobs, down, down ? groups_down : groups_up,
                   static_cast<int>((down ? p.inter : p.hidden) / 64), threadIdx.x & 31);
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    // At 640 threads ptxas gives every thread 96 registers, which the mma.sync consumers fit in.
    if constexpr (verify_threads(kMaxWidth) == 384) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (threadIdx.x == 0) {
      // Loader: per stage the weights, then the job's activation lines (down: after all its gate/up groups).
      PDLWaitPrimary<kPdl>();
      uint32_t stage = 0;
      for (int down = 0; down < 2; ++down) {
        const uint32_t list = base + kVSegments + down * kMaxSegments * 8;
        const int segments = static_cast<int>(ld_shared(base + kVNumSegments + 4 * down));
        int waited = -1;
        // Down stages of a job not yet ready: weights now, activation lines wait here (at most a ring's worth).
        int deferred = 0, deferred_job = -1;
        uint32_t d_dst[kNumSlots], d_bytes[kNumSlots], d_bar[kNumSlots];
        const uint8_t* d_src[kNumSlots];
        auto flush = [&]() {
          wait_at_least(p.ready + deferred_job, groups_up);
          asm volatile("fence.proxy.async.global;" ::: "memory");
          for (int d = 0; d < deferred; ++d) bulk_load(d_dst[d], d_src[d], d_bytes[d], d_bar[d]);
          waited = deferred_job;
          deferred = 0;
        };
        for (int sg = 0; sg < segments; ++sg) {
          const uint32_t w0 = ld_shared(list + 8 * sg), w1 = ld_shared(list + 8 * sg + 4);
          const int j = w0 & 0xFF, g = (w0 >> 8) & 0xFFFF, k = w1 & 0xFFFF, count = w1 >> 16;
          const uint4 jb = ld_shared_v4(base + kVJobs + 16 * j);
          const int n = static_cast<int>(jb.z), s_max = stage_steps(n);
          const uint32_t line_bytes = n * 128;
          const uint8_t* lines = down ? p.inter_tiles + static_cast<size_t>(jb.y) * p.inter * 2
                                      : p.x_tiles + static_cast<size_t>(jb.y) * p.hidden * 2;
          for (int i = 0; i < count; i += s_max) {
            const int steps = min(s_max, count - i);
            if (deferred == kNumSlots) flush();
            const uint32_t slot = stage & (kNumSlots - 1);
            mbar_wait(empty + 8 * slot, ((stage / kNumSlots) & 1) ^ 1);
            const uint32_t dst = base + kVRing + slot * kVerifySlotBytes, bar = full + 8 * slot;
            mbar_expect(bar, steps * (kUnitBytes + line_bytes));
            Layout::issue(p, down, static_cast<int>(jb.x), g, k + i, steps, s_max, dst + s_max * line_bytes, bar);
            const uint8_t* src = lines + static_cast<size_t>(k + i) * line_bytes;
            if (!down || waited == j) {
              bulk_load(dst, src, steps * line_bytes, bar);
            } else {
              if (deferred > 0 && deferred_job != j) flush();
              deferred_job = j;
              d_dst[deferred] = dst, d_src[deferred] = src;
              d_bytes[deferred] = steps * line_bytes, d_bar[deferred] = bar;
              ++deferred;
              if (static_cast<int>(ld_acquire_gpu(p.ready + j)) >= groups_up) flush();
            }
            ++stage;
          }
        }
        if (deferred > 0) flush();
      }
    } else if (threadIdx.x == 64) {
      // The fix-up counters are zeroed by verify_route_kernel.
      PDLWaitPrimary<kPdl>();
      // Fix-up helper: publishes this CTA's partial of a split group (its first segment); for the group it heads
      // (its last segment), waits for the others' and copies them in.
      for (int down = 0; down < 2; ++down) {
        const uint32_t list = base + kVSegments + down * kMaxSegments * 8;
        const int segments = static_cast<int>(ld_shared(base + kVNumSegments + 4 * down));
        const int steps = static_cast<int>((down ? p.inter : p.hidden) / 64);
        for (int sg = 0; sg < segments; ++sg) {
          const uint32_t w0 = ld_shared(list + 8 * sg), w1 = ld_shared(list + 8 * sg + 4);
          const int j = w0 & 0xFF, g = (w0 >> 8) & 0xFFFF, others = (w0 >> 24) & 0x7F, k = w1 & 0xFFFF,
                    count = w1 >> 16;
          if (count == steps) continue;
          int32_t* counter = p.group_count + (down ? kMaxJobs * groups_up + j * groups_down : j * groups_up) + g;
          if (k != 0) {
            mbar_wait(base + kVStored + 8 * down, 0);
            __threadfence();
            asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(counter), "r"(count) : "memory");
          } else {
            const int n = static_cast<int>(ld_shared(base + kVJobs + 16 * j + 8));
            const uint32_t bytes = 512 * n, ready = base + kVSumReady + 8 * down;
            wait_at_least(counter, steps - count);
            if (others == 1 && bytes <= static_cast<uint32_t>(kVerifyStagingBytes)) {
              mbar_wait(base + kVStagingFree + 8 * down, 0);
              asm volatile("fence.proxy.async.global;" ::: "memory");
              mbar_expect(ready, bytes);
              bulk_load(base + kVStaging,
                        p.partials + static_cast<size_t>(((blockIdx.x + 1) * 2 + down) * 2) * p.partial_floats,
                        bytes, ready);
            } else {
              mbar_arrive(ready);
            }
          }
        }
      }
    }
  } else {
    if constexpr (verify_threads(kMaxWidth) == 384) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    // Epilogues read row_slot and the readiness counters, which verify_route_kernel writes.
    PDLWaitPrimary<kPdl>();
    Consumer c;
    c.base = base;
    c.num_jobs = num_jobs;
    c.consumer = threadIdx.x - 128;
    c.lane = c.consumer & 31;
    constexpr bool kMma = kMaxWidth <= kVerifyMmaMaxWidth;
    c.warp = __shfl_sync(0xffffffffu, kMma ? (c.consumer >> 5) & 7 : c.consumer >> 5, 0);
    c.odd = kMma && c.consumer >= 256;
    c.stage = 0;
    c.pending_job = -1;
    c.pending_count = 0;
    for (int down = 0; down < 2; ++down) {
      const uint32_t list = base + kVSegments + down * kMaxSegments * 8;
      const int segments = static_cast<int>(ld_shared(base + kVNumSegments + 4 * down));
      for (int sg = 0; sg < segments; ++sg) {
        const uint32_t w0 = ld_shared(list + 8 * sg), w1 = ld_shared(list + 8 * sg + 4);
        const int j = w0 & 0xFF, g = (w0 >> 8) & 0xFFFF, others = (w0 >> 24) & 0x7F, k0 = w1 & 0xFFFF,
                  count = w1 >> 16;
        const bool first = w0 >> 31;
        const uint4 v = ld_shared_v4(base + kVJobs + 16 * j);
        const int4 jb = make_int4(v.x, v.y, v.z, v.w);
        switch (jb.z) {
#define SGL_VERIFY_CASE(n)                                                         \
  case n:                                                                          \
    if constexpr (n >= kMinWidth && n <= kMaxWidth) {                              \
      run_segment<n, Layout, kMma, kPdl>(p, c, down, j, jb, g, k0, count, others, first);  \
    }                                                                              \
    break;
          SGL_VERIFY_CASE(8)
          SGL_VERIFY_CASE(16)
          SGL_VERIFY_CASE(32)
          SGL_VERIFY_CASE(64)
          SGL_VERIFY_CASE(128)
#undef SGL_VERIFY_CASE
          default:
            break;
        }
      }
      if (!down) publish(p, c);
    }
    if (c.consumer == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
#endif
}

// One CTA per token: all count routes per local expert; CTA 0 writes the job table and pad rows and zeroes the
// counters; each copies its token's row to its routes' job lines (an expert's jobs filled in route order).
// verify_kernel builds the same job table; keep the two in step.
__global__ void __launch_bounds__(256) verify_route_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ map,
    int32_t* __restrict__ local,
    uint8_t* __restrict__ x_tiles,
    int32_t* __restrict__ row_slot,
    int4* __restrict__ jobs,
    int32_t* __restrict__ num_jobs,
    int32_t* __restrict__ counters,
    uint32_t num_counters,
    uint32_t hidden,
    uint32_t top_k,
    int32_t min_width) {
  __shared__ int8_t expert_of[kVerifyMaxTokens * kMaxTopK];
  __shared__ int32_t count[kMaxLocalExperts], before[kMaxLocalExperts], row0[kMaxLocalExperts];
  __shared__ int32_t share[kMaxLocalExperts];
  __shared__ long long start[kMaxTopK];
  __shared__ int32_t width[kMaxTopK], line[kMaxTopK];
  // verify_kernel reads topk_ids before its PDL wait and this kernel's outputs after, so all are final at the trigger.
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  const uint32_t token = blockIdx.x, thread = threadIdx.x;
  const uint32_t routes = gridDim.x * top_k, mine = token * top_k;
  if (thread < kMaxLocalExperts) count[thread] = before[thread] = 0;
  __syncthreads();
  for (uint32_t r = thread; r < routes; r += blockDim.x) {
    int32_t e = topk_ids[r];
    // A negative id is a dropped route, as in _map_topk_ids_to_local_experts.
    if (map != nullptr) e = e < 0 ? -1 : map[e];
    expert_of[r] = static_cast<int8_t>(e);
    if (e >= 0) {
      atomicAdd(&count[e], 1);
      if (r < mine) atomicAdd(&before[e], 1);
    }
  }
  __syncthreads();
  if (thread < 32) {
    // Lane e: the expert's jobs of `share` routes (the last one fewer) and their rows.
    const int32_t n = count[thread];
    const int32_t parts = (n + kMaxJobRoutes - 1) / kMaxJobRoutes;
    const int32_t q = parts > 0 ? (n + parts - 1) / parts : 0;
    int32_t w_all = 0;
    for (int32_t i = 0; i < parts; ++i) w_all += verify_width(min(q, n - i * q), min_width);
    int32_t rows = w_all, hit = parts;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t up_rows = __shfl_up_sync(0xffffffffu, rows, o), up_hit = __shfl_up_sync(0xffffffffu, hit, o);
      if (static_cast<int>(thread) >= o) {
        rows += up_rows;
        hit += up_hit;
      }
    }
    row0[thread] = rows - w_all;
    share[thread] = q;
    if (blockIdx.x == 0) {
      int32_t row = rows - w_all;
      for (int32_t i = 0; i < parts; ++i) {
        const int32_t m = min(q, n - i * q), w = verify_width(m, min_width);
        jobs[hit - parts + i] = make_int4(thread, row, w, m);
        for (int32_t r = m; r < w; ++r) row_slot[row + r] = -1;
        row += w;
      }
      if (thread == 31) *num_jobs = hit;
    }
  }
  if (blockIdx.x == 0) {
    for (uint32_t i = thread; i < num_counters; i += blockDim.x) counters[i] = 0;
  }
  __syncthreads();
  if (thread < top_k) {
    const uint32_t route = mine + thread;
    const int32_t e = expert_of[route];
    if (map != nullptr) local[route] = e;
    width[thread] = 0;
    if (e >= 0) {
      int32_t at = before[e];
      for (uint32_t k = 0; k < thread; ++k) at += expert_of[mine + k] == e;
      // Earlier jobs of the expert are full (share routes each) and padded to their width.
      const int32_t q = share[e], part = at / q, n = count[e];
      int32_t row = row0[e];
      for (int32_t i = 0; i < part; ++i) row += verify_width(q, min_width);
      const int32_t in_job = at - part * q, w = verify_width(min(q, n - part * q), min_width);
      row_slot[row + in_job] = static_cast<int32_t>(route);
      start[thread] = static_cast<long long>(row) * hidden * 2 + in_job * 128;
      width[thread] = w;
      line[thread] = in_job;
    }
  }
  __syncthreads();
  copy_token_lines(x, token, hidden, top_k, x_tiles, start, width, line);
}

}  // namespace device::hopper_nvfp4_moe

}  // namespace sglang
