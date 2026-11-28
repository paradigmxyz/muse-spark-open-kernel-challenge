#include <sgl_kernel/runtime.cuh>
namespace MS6_NS {
using namespace sglang;
constexpr int kMaxNB = 8;
constexpr int kRowsPerUnit = kMaxNB * 8;
constexpr int kTwKC = 8;
constexpr int kTwConsumers = 8;
constexpr int kTwThreads = kTwConsumers * 32;
constexpr uint32_t kTwWBytes = 2 * 2 * kTwKC * 512;
constexpr uint32_t kTwSBytes = 2 * 2 * kTwKC * 64;
constexpr uint32_t kTwDecBytes = kTwKC * 8 * 8;
static_assert((kTwWBytes + kTwSBytes) % 1024 == 0 && kRowsPerUnit * kTwKC * 32 % 1024 == 0, "1 KB aligned A boxes");
constexpr int kTwMaxStages = 6;
constexpr uint32_t kTwRingBytes = 4u * (kTwWBytes + kTwSBytes + 4u * 2048u);
constexpr uint32_t kTwStoreOff = 32768;  // past the gated exchange (<= 16 KB)
constexpr uint32_t kTwSmem = 1024u + kTwRingBytes + 16u * kTwMaxStages + kTwConsumers * kTwDecBytes;
SGL_DEVICE_HOST constexpr uint32_t tw_stride(int nb) {
  return kTwWBytes + kTwSBytes + uint32_t(nb) * 2048u;
}
SGL_DEVICE_HOST constexpr int tw_stages(int cap, int nb) {
  return int(kTwRingBytes / tw_stride(nb)) < cap ? int(kTwRingBytes / tw_stride(nb)) : cap;
}
static_assert(tw_stride(1) % 1024 == 0 && tw_stages(kTwMaxStages, 8) >= 3, "ring");
static_assert(kTwStoreOff + kRowsPerUnit * (4 * 64 + 8) * 2 <= kTwRingBytes, "output tile fits the ring");
struct TwParams {
  const __nv_bfloat16* gscale;
  __nv_bfloat16* c;
  const int *offsets, *unit_info, *num_units, *slots;
  int out_grouped;
  const int* ends;
  const int64_t* push;
  int ts;
};
struct TwAMaps {
  CUtensorMap m[kMaxNB];
};
SGL_DEVICE uint32_t tw_count_slot(uint32_t a) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(a) : "memory");
  return old;
}
template <typename T = uint32_t>
SGL_DEVICE T& sm(uint32_t a) {
  extern __shared__ uint8_t tw_smem_raw[];
  return *reinterpret_cast<T*>(tw_smem_raw + (a - smem_u32(tw_smem_raw)));
}
SGL_DEVICE void tw_dec_scales(uint32_t dst, int lo, int hi) {
  sm<uint4>(dst) = uint4{e4m3_scales_bf16x2(lo << 8), e4m3_scales_bf16x2(lo), e4m3_scales_bf16x2(hi << 8),
                         e4m3_scales_bf16x2(hi)};
}
struct TwIssue {
  uint32_t base, full0, stride;
  const CUtensorMap *wmap, *smap, *amap;
  uint32_t tx;
  int c1, e, chunk;
};
SGL_DEVICE void tw_issue(const TwIssue& is, int t, int slot) {
  const uint32_t st = is.base + slot * is.stride;
  const uint32_t bar = is.full0 + 8 * slot;
  mbar_arrive_expect_tx(bar, is.tx);
  tma_load(st, is.wmap, bar, 0, is.c1, 0, t * kTwKC, is.e);
  tma_load(st + kTwWBytes, is.smap, bar, 0, is.c1, 0, t * kTwKC, is.e);
  tma_load(st + kTwWBytes + kTwSBytes, is.amap, bar, 0, is.chunk, t * (kTwKC / 4));
}
template <int NB, int J, int B, typename F>
SGL_DEVICE void store_rows(int lane, int nb, int rows, F row_ptr, const __nv_bfloat16 (&out)[J][B][4]) {
  const int g = lane / 4, q = lane % 4;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    if (b >= nb) continue;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = b * 8 + 2 * q + r;
      if (row >= rows) continue;
      __nv_bfloat16* c_row = row_ptr(row) + g;
#pragma unroll
      for (int j = 0; j < J; ++j) {
        c_row[16 * j] = out[j][b][r];
        c_row[16 * j + 8] = out[j][b][2 + r];
      }
    }
  }
}
template <int kN, int kK, bool kGated, int kStages, int NB>
SGL_DEVICE void tw_unit(const TwParams& p, const TwIssue& is, uint32_t cnt0, uint32_t dec, int warp, int lane, int e,
                        int chunk, int rows, int bx) {
  constexpr int kHalves = kGated ? 2 : 1;
  constexpr int kNSub = kGated ? 2 : 4;
  constexpr int kWarpsPerHalf = 2 * kNSub;
  constexpr int kNumStages = kK / 16 / kTwKC;
  constexpr int kNOut = kN / kHalves;
  constexpr uint32_t kAChunk = NB * 8u * 128u;
  const int half = warp / kWarpsPerHalf;
  const int wq = warp % kWarpsPerHalf;
  const int nsub = wq >> 1;
  const int jp = warp & 1;
  const int g = lane / 4;
  const int q = lane % 4;
  float acc[2][NB][4];
  for_frag<2, NB>([&](int jj, int b, int i) {
    acc[jj][b][i] = 0.f;
    cute::warpgroup_fence_operand(acc[jj][b][i]);
  });
  constexpr bool kWg = NB > 2;
  constexpr auto kAccRegs = std::make_index_sequence<NB * 4>{};
  uint32_t afrag[2][2][2][4];
  const uint32_t a_row = kTwWBytes + kTwSBytes + uint32_t(((lane & 7) + 8 * (lane >> 4)) * 128);
  uint32_t a_piece[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
    a_piece[kk] = a_row + (uint32_t((2 * kk + ((lane >> 3) & 1)) ^ (lane & 7)) << 4);
  const uint32_t w_lane = uint32_t((half * kNSub + nsub) * 512 + lane * 16 + jp * 8);
  const uint32_t s_lane =
      kTwWBytes + uint32_t(((lane >> 2) * kHalves * kNSub + half * kNSub + nsub) * 64 + (lane & 3) * 16 + jp * 4);
  const uint32_t dec_w = dec + uint32_t(((lane >> 2) * 8 + (lane & 3) * 2) * 8);
  const uint32_t dec_r = dec + uint32_t(g * 8);
  int slot = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int t = 0; t < kNumStages; ++t) {
    const uint32_t st = is.base + slot * tw_stride(NB);
    mbar_wait(is.full0 + 8 * slot, phase);
    tw_dec_scales(dec_w, int(sm(st + s_lane)), int(sm(st + s_lane + 8)));
    __syncwarp();
#pragma unroll
    for (int i = 0; i < kTwKC; ++i) {
      const uint2 wv = sm<uint2>(st + w_lane + uint32_t(i * kHalves * kNSub * 512));
      const uint2 sv = sm<uint2>(dec_r + i * 64);
      const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
      uint32_t (&af)[2][4] = afrag[(i >> 1) & 1][i & 1];
      const uint32_t wvs[2] = {wv.x, wv.y};
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        dequant_fp4_word(wvs[jj], af[jj], sp[jj]);
      }
      if constexpr (!kWg) {
        const uint32_t a_i = st + (i >> 2) * kAChunk + a_piece[i & 3];
#pragma unroll
        for (int b = 0; b + 1 < NB; b += 2) {
          uint32_t xf[4];
          ldsm_x4(xf, a_i + b * 1024);
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            mma_bf16_16816(af[jj], xf, acc[jj][b]);
            mma_bf16_16816(af[jj], xf + 2, acc[jj][b + 1]);
          }
        }
        if constexpr (NB % 2 == 1) {
          uint32_t xf[2];
          ldsm_x2(xf, a_i + (NB - 1) * 1024);
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) mma_bf16_16816(af[jj], xf, acc[jj][NB - 1]);
        }
      } else if (i & 1) {
        const uint64_t desc = gmma_desc(st + kTwWBytes + kTwSBytes + (i >> 2) * kAChunk + (i & 3) * 32);
        const uint64_t desc0 = gmma_desc(st + kTwWBytes + kTwSBytes + (i >> 2) * kAChunk + ((i - 1) & 3) * 32);
        cute::warpgroup_arrive();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) wgmma_rs<NB * 8>(&acc[jj][0][0], afrag[(i >> 1) & 1][0][jj], desc0, 1, kAccRegs);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) wgmma_rs<NB * 8>(&acc[jj][0][0], af[jj], desc, 1, kAccRegs);
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<1>();
      }
    }
    if constexpr (kWg) cute::warpgroup_wait<0>();
    __syncwarp();
    if (lane == 0 && t + kStages < kNumStages &&
        (tw_count_slot(cnt0 + 8 * slot) & (kTwConsumers - 1)) == kTwConsumers - 1) {
      cutlass::arch::fence_view_async_shared();
      tw_issue(is, t + kStages, slot);
    }
    if (++slot == kStages) {
      slot = 0;
      phase ^= 1u;
    }
  }
  if constexpr (kWg) cute::warpgroup_wait<0>();
  for_frag<2, NB>([&](int jj, int b, int i) { cute::warpgroup_fence_operand(acc[jj][b][i]); });
  const __nv_bfloat16 gs = p.gscale[e];
  __nv_bfloat16 out[2][NB][4];
  for_frag<2, NB>([&](int jj, int b, int i) { out[jj][b][i] = __hmul(__float2bfloat16_rn(acc[jj][b][i]), gs); });
  if constexpr (kGated) {
    __nv_bfloat16* xchg = &sm<__nv_bfloat16>(is.base);
    auto x = [&](int jj, int b, int i) -> __nv_bfloat16& {
      return xchg[(((wq * 2 + jj) * NB + b) * 4 + i) * 32 + lane];
    };
    bar_sync(1, kTwThreads);
    if (half == 1) for_frag<2, NB>([&](int jj, int b, int i) { x(jj, b, i) = out[jj][b][i]; });
    bar_sync(1, kTwThreads);
    if (half == 1) return;
    for_frag<2, NB>([&](int jj, int b, int i) { out[jj][b][i] = silu_mul(out[jj][b][i], x(jj, b, i)); });
  }
  auto dst_row = [&](int row) {
    const int orow = p.out_grouped ? chunk + row : p.slots[chunk + row], tok = orow >> 3, rk = p.push ? tok / p.ts : 0;
    return (p.push ? reinterpret_cast<__nv_bfloat16*>(p.push[rk]) + (int64_t(tok - rk * p.ts) * 8 + (orow & 7)) * kNOut
                   : p.c + int64_t(orow) * kNOut) + kNSub * bx * 64;
  };
  const int lc0 = nsub * 64 + 32 * jp;
  if constexpr (NB < 6) {  // short units: scattered stores
    store_rows<NB>(lane, NB, rows, [&](int row) { return dst_row(row) + lc0; }, out);
    if (p.push) __threadfence_system();
    return;
  }
  constexpr int kCols = kNSub * 64, kLd = kCols + 8;
  __nv_bfloat16* tile = &sm<__nv_bfloat16>(is.base + kTwStoreOff);
  if constexpr (!kGated) bar_sync(1, kTwThreads);  // all warps past last ring read (gated: exchange)
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        __nv_bfloat16* t = tile + (b * 8 + 2 * q + r) * kLd + lc0 + g + 16 * jj;
        t[0] = out[jj][b][r];
        t[8] = out[jj][b][2 + r];
      }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(2, kGated ? kTwThreads / 2 : kTwThreads);
  const int row = wq * 32 + lane;
  if (row < rows) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\ncp.async.bulk.commit_group;" ::"l"(
                     dst_row(row)), "r"(smem_u32(tile + row * kLd)), "r"(kCols * 2) : "memory");
    // complete (system-visible if pushed) before CTA exit: dependents read via TMA
    asm volatile("cp.async.bulk.wait_group 0;\nfence.proxy.async.global;" ::: "memory");
    if (p.push) asm volatile("fence.acq_rel.sys;" ::: "memory");
  }
}
constexpr int kSmKC = 4;
constexpr int kSmParts = 4;
constexpr int kSmNB = 2;
constexpr int kSmConsumers = 2 * kSmParts;
constexpr int kSmThreads = (kSmConsumers + 1) * 32;
constexpr int kSmNumStages = 4096 / 16 / kSmParts / kSmKC;
constexpr uint32_t kSmWBytes = kSmParts * kSmKC * 2 * 512;
constexpr uint32_t kSmSBytes = kSmParts * kSmKC * 2 * 64;
SGL_DEVICE_HOST constexpr uint32_t sm_stage_bytes(int box_rows) {
  return (kSmWBytes + kSmSBytes + 512u * uint32_t(box_rows) + 1023u) & ~1023u;
}
template <int kNB>
struct Fs {
  static constexpr int kRing = 3;
  static constexpr uint32_t kSlot = sm_stage_bytes(kNB == 1 ? 8 : 32);
  static constexpr uint32_t kRed = 2u * kSmParts * 16u * kNB * 32u * 4u, kXchg = 16u * kNB * 32u * 2u;
  static constexpr uint32_t kSmem = 1024u + kRing * kSlot + kSmConsumers * 512u + 16u * kRing + 8u;
  static_assert(kRed + kXchg <= kSlot && kSmem <= 113u * 1024u, "reduction in a slot, two CTAs per SM");
};
// caller releases the last stage's slot after the reduction
template <int kNB, int NB>
SGL_DEVICE void sm_consume(uint32_t base, uint32_t full0, uint32_t empty0, int& it, uint32_t w_lane, uint32_t s_lane,
                           uint32_t dec_w, uint32_t dec_r, const uint32_t (&a_off)[kSmNB][kSmKC], int lane,
                           float (&acc)[4][kSmNB][4]) {
  constexpr int kStages = Fs<kNB>::kRing;
  for_frag<4, kSmNB>([&](int j, int b, int i) { acc[j][b][i] = 0.f; });
#pragma unroll 1
  for (int t = 0; t < kSmNumStages; ++t, ++it) {
    const int slot = it % kStages;
    const uint32_t st = base + slot * Fs<kNB>::kSlot;
    mbar_wait(full0 + 8 * slot, uint32_t(it / kStages) & 1u);
    const uint2 raw = sm<uint2>(st + s_lane);
    tw_dec_scales(dec_w, int(raw.x), int(raw.y));
    __syncwarp();
#pragma unroll
    for (int i = 0; i < kSmKC; ++i) {
      const uint4 wq = sm<uint4>(st + w_lane + i * 1024);
      const uint4 sd = sm<uint4>(dec_r + i * 128);
      uint32_t xf[NB][2];
#pragma unroll
      for (int b = 0; b < NB; ++b) ldsm_x2(xf[b], st + (kSmWBytes + kSmSBytes) + a_off[b][i]);
      const __nv_bfloat162* fs = reinterpret_cast<const __nv_bfloat162*>(&sd);
      const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t w[4];
        dequant_fp4_word(wv[j], w, fs[j]);
#pragma unroll
        for (int b = 0; b < NB; ++b) mma_bf16_16816(w, xf[b], acc[j][b]);
      }
    }
    cutlass::arch::fence_view_async_shared();
    __syncwarp();
    if (lane == 0 && t != kSmNumStages - 1) mbar_arrive(empty0 + 8 * slot);
  }
}
template <bool kGated, int NB>
SGL_DEVICE bool sm_finish(float* red, __nv_bfloat16* xchg, int part, int col, int lane, int nb, __nv_bfloat16 gs,
                          float (&acc)[4][kSmNB][4], __nv_bfloat16 (&out)[4][kSmNB][4]) {
  constexpr int kVals = 4 * NB * 4;
  auto r = [&](int pp, int j, int b, int i) -> float& {
    return red[((col * kSmParts + pp) * kVals + (j * NB + b) * 4 + i) * 32 + lane];
  };
  auto x = [&](int j, int b, int i) -> __nv_bfloat16& { return xchg[((j * NB + b) * 4 + i) * 32 + lane]; };
  bar_sync(2, kSmConsumers * 32);
  if (part > 0) {
    for_frag<4, NB>([&](int j, int b, int i) {
      if (b < nb) r(part, j, b, i) = acc[j][b][i];
    });
  }
  bar_sync(2, kSmConsumers * 32);
  if (part != 0) return false;
#pragma unroll
  for (int pp = 1; pp < kSmParts; ++pp) {
    for_frag<4, NB>([&](int j, int b, int i) {
      if (b < nb) acc[j][b][i] += r(pp, j, b, i);
    });
  }
  for_frag<4, NB>([&](int j, int b, int i) { out[j][b][i] = __hmul(__float2bfloat16_rn(acc[j][b][i]), gs); });
  if constexpr (kGated) {
    if (col == 1) for_frag<4, NB>([&](int j, int b, int i) { x(j, b, i) = out[j][b][i]; });
    bar_sync(1, 64);
    if (col == 1) return false;
    for_frag<4, NB>([&](int j, int b, int i) { out[j][b][i] = silu_mul(out[j][b][i], x(j, b, i)); });
  }
  return true;
}
template <typename F>
SGL_DEVICE void sm_a_offsets(uint32_t (&a_off)[kSmNB][kSmKC], int part, int box_rows, int rows, int lane, F box_row) {
#pragma unroll
  for (int b = 0; b < kSmNB; ++b) {
    const int r = b * 8 + (lane & 7);
    const int line = part * box_rows + (r >= rows ? 0 : box_row(r));
#pragma unroll
    for (int i = 0; i < kSmKC; ++i)
      a_off[b][i] = uint32_t(line) * 128u + (uint32_t((2 * i + ((lane >> 3) & 1)) ^ (line & 7)) << 4);
  }
}
// Claims 2 down reads once full up releases stored act; the claim reaching 2 * full resets the counter.
// Orders async-proxy (TMA) reads of act after the acquire.
SGL_DEVICE void unit_claim(int* c, int full) {
  spin_wait([&] {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
    return v >= full;
  });
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 2;" : "=r"(old) : "l"(c) : "memory");
  if (old + 2 == 2 * full)
    asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
  else if (old < full || old + 2 > 2 * full)
    __trap();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
struct FmParams {
  const __nv_bfloat16 *gs13, *gs2;
  __nv_bfloat16 *act, *c;
  const int *offsets, *unit_info, *num_units, *slots;
  int* cnt;
  int max_units, rows_a, topk;
};
template <int kNB>
__global__ void __launch_bounds__(kSmThreads, 2)
    fsm_kernel(const FmParams __grid_constant__ p, const __grid_constant__ CUtensorMap w13m,
               const __grid_constant__ CUtensorMap s13m, const __grid_constant__ CUtensorMap xm,
               const __grid_constant__ CUtensorMap w2m, const __grid_constant__ CUtensorMap s2m,
               const __grid_constant__ CUtensorMap am) {
  constexpr int kRing = Fs<kNB>::kRing;
  static_assert(kRing >= 3, "the down A loads at t == 2 fill three ring slots");
  constexpr uint32_t kSlot = Fs<kNB>::kSlot;
  extern __shared__ uint8_t fs_smem_raw[];
  const uint32_t base = (smem_u32(fs_smem_raw) + 1023u) & ~1023u;
  const uint32_t dec0 = base + kRing * kSlot;
  const uint32_t full0 = dec0 + kSmConsumers * 512u;
  const uint32_t empty0 = full0 + 8 * kRing;
  const uint32_t qid0 = empty0 + 8 * kRing;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (warp == kSmConsumers && lane == 0)
    for (const CUtensorMap* m : {&w13m, &s13m, &xm, &w2m, &s2m, &am})
      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(m)) : "memory");
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < kRing; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, kSmConsumers);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  // Unit lists read after the wait; trigger at down items (dependents wait for completion).
  device::PDLWaitPrimary<true>();
  const int U = p.num_units[0];
  if (U > p.max_units) __trap();
  const int n_up = 64 * U, n_all = 96 * U;
  int* const tick = p.cnt + p.max_units;
  auto unit = [&](int u, int& e, int& chunk) {
    const int info = p.unit_info[u];
    e = info >> 16;
    chunk = p.offsets[e] + (info & 0xffff);
    return min(8 * kNB, p.offsets[e + 1] - chunk);
  };
  if (warp == kSmConsumers) {
    if (lane != 0) return;
    int it = 0;
    bool trig = false;
#pragma unroll 1
    for (int seq = 0;; ++seq) {
      int i = int(blockIdx.x);
      if (seq > 0) {
        asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(i) : "l"(tick) : "memory");
        i += int(gridDim.x);
      }
      if (i >= n_up && !trig) {
        trig = true;
        device::PDLTriggerSecondary<true>();  // dependents wait for completion before reading
      }
      const int slot0 = it % kRing;
      if (it >= kRing) mbar_wait(empty0 + 8 * slot0, (uint32_t(it / kRing) & 1u) ^ 1u);
      sm<int>(qid0 + 4 * (seq & 1)) = i < n_all ? i : -1;
      if (i >= n_all) {
        mbar_arrive(full0 + 8 * slot0);
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(tick + 1) : "memory");
        if (old == int(gridDim.x) - 1) {
          asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tick) : "memory");
          asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tick + 1) : "memory");
        }
        break;
      }
      const bool up = i < n_up;
      const int u = up ? i / 64 : (i - n_up) / 32, bx = up ? i % 64 : (i - n_up) % 32;
      int e, chunk;
      unit(u, e, chunk);
      const int it0 = it;
#pragma unroll 1
      for (int t = 0; t < kSmNumStages; ++t, ++it) {
        const int slot = it % kRing;
        if (t > 0 && it >= kRing) mbar_wait(empty0 + 8 * slot, (uint32_t(it / kRing) & 1u) ^ 1u);
        const uint32_t st = base + slot * kSlot, bar = full0 + 8 * slot;
        mbar_arrive_expect_tx(bar, kSmWBytes + kSmSBytes + 512u * (up ? p.rows_a : 8 * kNB));
        if (up) {
          tma_load(st, &w13m, bar, 0, bx, 0, t * kSmKC, e * kSmParts);
          tma_load(st + kSmWBytes, &s13m, bar, 0, bx, 0, t * kSmKC, e * kSmParts);
          tma_load(st + kSmWBytes + kSmSBytes, &xm, bar, t * kSmKC * 16, 0, 0);
          continue;
        }
        tma_load(st, &w2m, bar, 0, 0, bx, t * kSmKC, e * kSmParts);
        tma_load(st + kSmWBytes, &s2m, bar, 0, 0, bx, t * kSmKC, e * kSmParts);
        if (t == 2) {
          unit_claim(p.cnt + u, 64);
          for (int tt = 0; tt < 3; ++tt) {
            const int sl = (it0 + tt) % kRing;
            tma_load(base + sl * kSlot + kSmWBytes + kSmSBytes, &am, full0 + 8 * sl, tt * kSmKC * 16, chunk, 0);
          }
        } else if (t > 2) {
          tma_load(st + kSmWBytes + kSmSBytes, &am, bar, t * kSmKC * 16, chunk, 0);
        }
      }
    }
    return;
  }
  const int part = warp % kSmParts;
  const int col = warp / kSmParts;
  const uint32_t w_lane = ((part * kSmKC) * 2 + col) * 512 + lane * 16;
  const uint32_t s_lane = kSmWBytes + ((part * kSmKC + (lane >> 3)) * 2 + col) * 64 + (lane & 7) * 8;
  const uint32_t dec_w = dec0 + warp * 512 + lane * 16;
  const uint32_t dec_r = dec0 + warp * 512 + (lane / 4) * 16;
  int it = 0;
#pragma unroll 1
  for (int seq = 0;; ++seq) {
    mbar_wait(full0 + 8 * (it % kRing), uint32_t(it / kRing) & 1u);
    const int i = sm<int>(qid0 + 4 * (seq & 1));
    if (i < 0 || i >= n_up) device::PDLTriggerSecondary<true>();  // dependents wait for completion before reading
    if (i < 0) break;
    const bool up = i < n_up;
    const int u = up ? i / 64 : (i - n_up) / 32, bx = up ? i % 64 : (i - n_up) % 32;
    int e, chunk;
    const int rows = unit(u, e, chunk);
    const int nb = (rows + 7) / 8;
    uint32_t a_off[kSmNB][kSmKC];
    float acc[4][kSmNB][4];
    __nv_bfloat16 out[4][kSmNB][4];
    if (up)
      sm_a_offsets(a_off, part, p.rows_a, rows, lane, [&](int r) { return p.slots[chunk + r] / p.topk; });
    else
      sm_a_offsets(a_off, part, 8 * kNB, rows, lane, [&](int r) { return r; });
    if (kNB == 1 || nb == 1)
      sm_consume<kNB, 1>(base, full0, empty0, it, w_lane, s_lane, dec_w, dec_r, a_off, lane, acc);
    else
      sm_consume<kNB, 2>(base, full0, empty0, it, w_lane, s_lane, dec_w, dec_r, a_off, lane, acc);
    const uint32_t last = (it - 1) % kRing;
    float* red = &sm<float>(base + last * kSlot);
    __nv_bfloat16* xchg = reinterpret_cast<__nv_bfloat16*>(red + Fs<kNB>::kRed / 4);
    if (up) {
      if (sm_finish<true, kNB>(red, xchg, part, col, lane, nb, p.gs13[e], acc, out)) {
        store_rows<kNB>(lane, nb, rows, [&](int r) { return p.act + int64_t(chunk + r) * 4096 + bx * 64; }, out);
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.cnt + u) : "memory");
      }
    } else if (sm_finish<false, kNB>(red, xchg, part, col, lane, nb, p.gs2[e], acc, out)) {
      store_rows<kNB>(
          lane, nb, rows, [&](int r) { return p.c + int64_t(p.slots[chunk + r]) * 4096 + (2 * bx + col) * 64; }, out);
    }
    bar_sync(2, kSmConsumers * 32);
    cutlass::arch::fence_view_async_shared();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * last);
  }
}
// Wide MoE, one CTA per tile: the up tiles of every unit, then the down tiles. Phase 0 (decode, 33..256 tokens) runs
// both in one launch: CTA tickets in arrival order; a down tile loads its act rows once every up tile of its unit has
// stored them (per-unit counter: 32 up releases, then 16 down claims of 2 each); every up tile holds an earlier
// ticket, so it belongs to a CTA that is already resident. The CTA taking the last ticket resets the ticket counter.
// Phases 1 and 2 (prefill's cold units) are the up and the down launch; the down launch waits for the up grid.
constexpr int kTfStages = 3, kTfUp = 32, kTfDown = 16;
struct TfParams {
  TwParams up, dn;
  int* cnt;
  int max_units, phase;
};
struct TfMaps {
  CUtensorMap ws[2][2];  // [up, down][weights, scales]
  TwAMaps a[2];
};
__global__ void __launch_bounds__(kTwThreads, 2)
    twc_kernel(const TfParams __grid_constant__ p, const TfMaps __grid_constant__ m) {
  extern __shared__ uint8_t tw_smem_raw[];
  __shared__ int s_item;
  const uint32_t base = (smem_u32(tw_smem_raw) + 1023u) & ~1023u;
  const uint32_t full0 = base + kTwRingBytes;
  const uint32_t cnt0 = full0 + 8 * kTwMaxStages;
  const uint32_t dec = cnt0 + 8 * kTwMaxStages + (threadIdx.x / 32) * kTwDecBytes;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  // PDL: unit lists and x rows read only after this wait; dependents wait for completion
  device::PDLWaitPrimary<true>();
  int* const tick = p.cnt + p.max_units;
  const int U = p.up.num_units[0], n_up = kTfUp * U;
  if (threadIdx.x == 0) {
    int i = int(blockIdx.x) + (p.phase == 2 ? n_up : 0);
    // the lists never hold more units than the counters (phase 0) or the launch grid (phases 1, 2) cover
    if (p.phase == 0 ? U > p.max_units : (p.phase == 1 ? kTfUp : kTfDown) * U > int(gridDim.x)) __trap();
    if (p.phase == 0) {
      i = atomicAdd(tick, 1);
      if (i == int(gridDim.x) - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tick) : "memory");
    }
    s_item = i;
    for (int s = 0; s < kTfStages; ++s) {
      mbar_init(full0 + 8 * s, 1);
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(cnt0 + 8 * s), "r"(0u) : "memory");
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  const int i = s_item;
  if (i >= (p.phase == 1 ? n_up : (kTfUp + kTfDown) * U)) return;
  // dependents wait for completion before reading (phase 1: the down launch, which reads act after its wait)
  if (p.phase == 0 ? i >= n_up : p.phase == 1) device::PDLTriggerSecondary<true>();
  const bool up = i < n_up;
  const int j = up ? i : i - n_up, u = j / (up ? kTfUp : kTfDown), bx = j % (up ? kTfUp : kTfDown);
  const int info = p.up.unit_info[u], e = info >> 16, chunk = p.up.offsets[e] + (info & 0xffff);
  const int rows = min(kRowsPerUnit, (p.up.ends ? p.up.ends[e] : p.up.offsets[e + 1]) - chunk), nb = (rows + 7) / 8;
  if (nb < 1 || nb > kMaxNB) return;
  const int k = up ? 0 : 1;
  const TwIssue is{base, full0, tw_stride(nb), &m.ws[k][0], &m.ws[k][1], &m.a[k].m[nb - 1],
                   kTwWBytes + kTwSBytes + uint32_t(nb) * 8u * kTwKC * 32u, (up ? 2 : 4) * bx, e, chunk};
  if (threadIdx.x == 0) {
    if (!up && p.phase == 0) unit_claim(p.cnt + u, kTfUp);
    for (int s = 0; s < tw_stages(kTfStages, nb); ++s) tw_issue(is, s, s);
  }
  __syncthreads();
  // other warps' lane 0 issue later act stages: each orders its async-proxy reads after the acquire too
  if (!up && p.phase == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
#define TF_CASE(n)                                                                                             \
  case n:                                                                                                      \
    if (up)                                                                                                    \
      tw_unit<8192, 4096, true, tw_stages(kTfStages, n), n>(p.up, is, cnt0, dec, warp, lane, e, chunk, rows, bx); \
    else                                                                                                       \
      tw_unit<4096, 4096, false, tw_stages(kTfStages, n), n>(p.dn, is, cnt0, dec, warp, lane, e, chunk, rows, bx); \
    break;
  switch (nb) { TF_CASE(1) TF_CASE(2) TF_CASE(3) TF_CASE(4) TF_CASE(5) TF_CASE(6) TF_CASE(7) TF_CASE(8) }
#undef TF_CASE
  if (up && p.phase == 0) {
    asm volatile("cp.async.bulk.wait_group 0;\nfence.proxy.async.global;" ::: "memory");
    __syncthreads();  // every store of this tile is done
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.cnt + u) : "memory");
  }
}
using namespace host;
constexpr auto kU32 = CU_TENSOR_MAP_DATA_TYPE_UINT32;
constexpr auto kB16 = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
// m[0]: FP4 words (u32 units); m[1]: e4m3 scales (an eighth of the bytes)
inline void fp4_maps(CUtensorMap* m, const void* w, const void* s, cuuint64_t (&&d)[5], cuuint64_t (&&st)[4],
                     cuuint32_t (&&b)[5]) {
  tmap(m, kU32, 5, w, d, st, b, false);
  d[0] /= 8, b[0] /= 8;
  for (auto& x : st) x /= 8;
  tmap(m + 1, kU32, 5, s, d, st, b, false);
}
template <int kN, int kK, bool kGated>
inline void tw_maps(CUtensorMap* ws, TwAMaps* am, const void* w, const void* s, const void* a, uint64_t e,
                    uint64_t rows_a) {
  constexpr uint64_t kb = kK / 16, n64 = (kGated ? kN / 2 : kN) / 64, halves = kGated ? 2 : 1, nsub = kGated ? 2 : 4,
                     row_w = (kN / 64) * 512;
  fp4_maps(ws, w, s, {128, n64, halves, kb, e}, {512, n64 * 512, row_w, kb * row_w}, {128, nsub, halves, kTwKC, 1});
  for (uint32_t nb = 1; nb <= kMaxNB; ++nb)
    tmap(&am->m[nb - 1], kB16, 3, a, {64, rows_a, kK / 64}, {kK * 2, 128}, {64, 8 * nb, kTwKC / 4}, true, true);
}
inline void sm_maps(CUtensorMap* m, const void* w, const void* s, uint64_t n, bool g, uint64_t experts) {
  const uint64_t t = n / 128, kb = 4096 / 16 / kSmParts, ek = experts * kSmParts;
  if (g)
    fp4_maps(m, w, s, {128, t, 2, kb, ek}, {512, 4 * n, 8 * n, 8 * n * kb}, {128, 1, 2, kSmKC, kSmParts});
  else
    fp4_maps(m, w, s, {128, 2, t, kb, ek}, {512, 1024, 8 * n, 8 * n * kb}, {128, 2, 1, kSmKC, kSmParts});
}
}
using namespace MS6_NS;
// ends (prefill's cold lists, phases 1 + 2): per-expert end of the cold rows; push: down rows go to their token's
// rank (ts rows per rank). Expert weights and scales are checked once at setup.
void ms6_moe_wide_fused(TensorView x, TensorView w13, TensorView s13, TensorView gs13, TensorView w2, TensorView s2,
                        TensorView gs2, TensorView act, TensorView c, TensorView offsets, TensorView slots,
                        TensorView unit_info, TensorView num_units, TensorView cnt, int64_t ends, int64_t push,
                        int64_t ts) {
  SymbolicSize NS{"num_slots"}, NC{"rows_c"}, E1{"e1"}, U{"max_units"}, MU{"counters"};
  SymbolicDevice dev;
  for (TensorView* t : {&x, &act}) chk<__nv_bfloat16>(*t, {NS, 4096}, dev);
  TwParams up{dp<const __nv_bfloat16>(gs13), dp<__nv_bfloat16>(act), chk<const int>(offsets, {E1}, dev),
              chk<const int>(unit_info, {U}, dev), chk<const int>(num_units, {1}, dev),
              chk<const int>(slots, {NS}, dev), 1, reinterpret_cast<const int*>(ends), nullptr, 0};
  TwParams dn = up;
  dn.gscale = dp<const __nv_bfloat16>(gs2);
  dn.c = chk<__nv_bfloat16>(c, {NC, 4096}, dev);
  dn.out_grouped = 0;
  dn.push = reinterpret_cast<const int64_t*>(push);
  dn.ts = int(ts);
  TfParams p{up, dn, chk<int>(cnt, {MU}, dev), int(MU.unwrap()) - 2, 0};
  const uint64_t e = w13.size(0), ns = NS.unwrap();
  RuntimeCheck(!push || (ends && ts > 0), "push: prefill rows per rank");
  RuntimeCheck(E1.unwrap() == e + 1 && U.unwrap() >= (ends ? 0 : e) + ns / 64, "lists");
  RuntimeCheck(ends || p.max_units >= int(U.unwrap()), "counters");
  RuntimeCheck(uintptr_t(x.data_ptr()) % 128 == 0 && uintptr_t(act.data_ptr()) % 128 == 0, "aligned x, act");
  TfMaps m;
  tw_maps<8192, 4096, true>(m.ws[0], &m.a[0], w13.data_ptr(), s13.data_ptr(), x.data_ptr(), e, ns);
  tw_maps<4096, 4096, false>(m.ws[1], &m.a[1], w2.data_ptr(), s2.data_ptr(), act.data_ptr(), e, ns);
  set_dyn_smem(twc_kernel, int(kTwSmem));
  runtime::set_smem_carveout(twc_kernel, 100);
  if (!ends) {
    LaunchKernel(dim3((kTfUp + kTfDown) * U.unwrap()), dim3(kTwThreads), dev.unwrap(), kTwSmem)
        .enable_pdl()(twc_kernel, p, m);
    return;
  }
  // prefill's cold lists hold at most one unit per expert (cold experts have at most kRowsPerUnit rows)
  const int64_t units = std::min<int64_t>(U.unwrap(), e);
  p.phase = 1;
  LaunchKernel(dim3(kTfUp * units), dim3(kTwThreads), dev.unwrap(), kTwSmem).enable_pdl(false)(twc_kernel, p, m);
  p.phase = 2;
  LaunchKernel(dim3(kTfDown * units), dim3(kTwThreads), dev.unwrap(), kTwSmem).enable_pdl()(twc_kernel, p, m);
}
template <int kNB>
void ms6_moe_fused_small(TensorView y, TensorView w13, TensorView s13, TensorView gs13, TensorView w2, TensorView s2,
                         TensorView gs2, TensorView act, TensorView c, TensorView ints, TensorView cnt, int64_t topk) {
  SymbolicSize T{"tokens"}, NS{"num_slots"}, MU{"max_units"};
  SymbolicDevice dev;
  chk<__nv_bfloat16>(y, {T, 4096}, dev);
  const int64_t ns = T.unwrap() * topk, ne = w13.size(0);
  auto* ap = chk<__nv_bfloat16>(act, {NS, 4096}, dev);
  const int* ip = chk<const int>(ints, {2 * ns + ne + 2 + ne + ns / 16}, dev);
  const FmParams p{dp<const __nv_bfloat16>(gs13), dp<const __nv_bfloat16>(gs2), ap,
                   chk<__nv_bfloat16>(c, {NS, 4096}, dev), ip + 2 * ns, ip + 2 * ns + ne + 2, ip + 2 * ns + ne + 1,
                   ip + ns, chk<int>(cnt, {MU}, dev), int(MU.unwrap()) - 2, int(T.unwrap()), int(topk)};
  RuntimeCheck(NS.unwrap() == ns && T.unwrap() <= (kNB == 1 ? 8 : 32) && p.max_units >= ne + ns / 16, "rows, units");
  for (const TensorView* t : {&y, &act, &c})
    RuntimeCheck(uintptr_t(t->data_ptr()) % 16 == 0, "16-byte aligned");
  CUtensorMap m[6];
  sm_maps(m, w13.data_ptr(), s13.data_ptr(), 8192, true, ne);
  tmap(&m[2], kB16, 3, y.data_ptr(), {1024, uint64_t(T.unwrap()), 4}, {8192, 2048}, {64, uint32_t(T.unwrap()), 4},
       true, true);
  sm_maps(m + 3, w2.data_ptr(), s2.data_ptr(), 4096, false, ne);
  tmap(&m[5], kB16, 3, act.data_ptr(), {1024, uint64_t(ns), 4}, {8192, 2048}, {64, 8u * kNB, 4}, true, true);
  auto kernel = fsm_kernel<kNB>;
  constexpr uint32_t smem = Fs<kNB>::kSmem;
  set_dyn_smem(kernel, smem);
  RuntimeCheck(runtime::get_blocks_per_sm(kernel, kSmThreads, smem) >= 2, "small-T MoE: CTAs per SM");
  LaunchKernel(dim3(2 * runtime::get_sm_count(dev.unwrap().device_id)), dim3(kSmThreads), dev.unwrap(), smem)
      .enable_pdl()(kernel, p, m[0], m[1], m[2], m[3], m[4], m[5]);
}
