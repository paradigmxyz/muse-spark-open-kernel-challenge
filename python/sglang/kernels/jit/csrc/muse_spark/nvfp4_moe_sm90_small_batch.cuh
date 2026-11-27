#define MOE_SM90_SMALL_BATCH
#include "nvfp4_moe_sm90.cuh"

#ifdef MOE_SM90_SMALL_GEMM
#define MOE_SB_THREADS 128
namespace sglang {
// clang-format off
enum : int { kSbWarps = 4, kSbStages = 2, kSbItemTiles = 8, kSbSteps = 4 };
enum : int {
  kSbTiles = MOE_SM90_SMALL_GEMM == 0 ? 512 : 256, kSbGroups = kSbTiles / kSbItemTiles, kSbIS = kKSteps / kSbSteps, kSbN8 = kChunk / 8,
  kSbWBytes = kSbSteps * kSbItemTiles * 512, kSbSBytes = kSbSteps * kSbItemTiles * 64,
  kSbXRow = (kSbSteps * 64 + 8) * 2, kSbStageBytes = kSbWBytes + kSbSBytes + kChunk * kSbXRow
};

SGL_DEVICE void bulk_copy(u32 dst, const void* src, u32 n, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
SGL_DEVICE int ld_acquire_s32(const int* p) {
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
SGL_DEVICE void sb_sync() { asm volatile("bar.sync 1, %0;" ::"n"(MOE_SB_THREADS) : "memory"); }
SGL_DEVICE void mma_16816(float* d, const u32* a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// clang-format on

template <int N8>
SGL_DEVICE void sb_mma(float (&acc)[2][kSbN8][4], const u32* xo, u32 bars, u32 ring, int& stg, u32& ph, int w, int ln) {
  for (int s = 0; s < kSbIS; s++) {
    mbar_wait(bars + 8 * stg, ph);
    const u32 st = ring + stg * kSbStageBytes;
#pragma unroll
    for (int k = 0; k < kSbSteps; k++) {
      uint4 b[N8][2];
#pragma unroll
      for (int j = 0; j < N8; j++) {
        b[j][0] = lds_v4(st + xo[j] + 128 * k);
        b[j][1] = lds_v4(st + xo[j] + 128 * k + 16);
      }
#pragma unroll
      for (int t = 0; t < 2; t++) {
        const int tl = k * kSbItemTiles + 2 * w + t;
        const uint4 wq = lds_v4(st + tl * 512 + ln * 16);
        const u32 sc = e4m3_bf16x2(lds_u16(st + kSbWBytes + tl * 64 + ln * 2));
        const u32 qs[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          u32 a[4];
          deq_e2m1(qs[i], sc, a);
#pragma unroll
          for (int j = 0; j < N8; j++) {
            const uint4 v = b[j][i >> 1];
            mma_16816(acc[t][j], a, (i & 1) ? v.z : v.x, (i & 1) ? v.w : v.y);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (ln == 0) mbar_arrive(bars + 8 * (kSbStages + stg));
    if (++stg == kSbStages) {
      stg = 0;
      ph ^= 1;
    }
  }
}

// clang-format off
extern "C" __global__ void __launch_bounds__((kSbWarps + 1) * 32) nvfp4_moe_sm90_small_batch_gemm(
    cu4p wts, cu4p scs, cfp global_scales, cu16p act, cip pair_list, ci4p chunks, cip num_chunks,
    u16p dst, ip chunk_done, fp sum_sq, cu16p nw, ip queue, int chunk_target) {
  // clang-format on
  constexpr int kGemm = MOE_SM90_SMALL_GEMM;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ float tsums[kGemm == 1 ? kSbItemTiles : 1][kChunk];
  const int tid = threadIdx.x, ln = tid & 31, wp = tid >> 5;
  const u32 bars = (u32)__cvta_generic_to_shared(smem);
  volatile int* s_item = (volatile int*)(smem + 16 * kSbStages);
  const u32 ring = bars + 128;
  if (tid == 0) {
    for (int s = 0; s < kSbStages; s++) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * (kSbStages + s), kSbWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (kGemm == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();
  const int tot = ld_relaxed_s32(num_chunks) * kSbGroups;
  if (wp == kSbWarps) {
    u64 pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    u32 ph = 0;
    int stg = 0;
    for (int it = blockIdx.x, nxt = 0; it < tot; it = __shfl_sync(kAll, nxt, 0)) {
      const int chunk = it / kSbGroups, grp = it - chunk * kSbGroups, pc = ln >> 1, wb = (ln & 1) ? 64 : 512;
      const uint4 d = ld_relaxed_v4(chunks + chunk);
      const int n = d.z, pr = ld_relaxed_s32(pair_list + (int)d.y + ln % n);
      const u16* xs = act + (size_t)(kGemm ? pr : pr >> 3) * kKDim;
      const size_t t0 = ((size_t)d.x * kKSteps + pc) * kSbTiles + grp * kSbItemTiles;
      const u8* ws = (ln & 1) ? (const u8*)(scs + t0 * 4) : (const u8*)(wts + t0 * 32);
      const u32 wd = ((ln & 1) ? kSbWBytes : 0u) + pc * kSbItemTiles * wb;
      for (int s = 0; s < kSbIS; s++) {
        const u32 full = bars + 8 * stg, ss = ring + stg * kSbStageBytes;
        mbar_wait(bars + 8 * (kSbStages + stg), ph ^ 1);
        if (!ln) {
          s_item[stg] = it;
          mbar_expect_tx(full, kSbWBytes + kSbSBytes + n * kSbSteps * 128);
          if (s == kSbIS - 1) nxt = gridDim.x + atomicAdd(queue, 1);
        }
        __syncwarp();
        if (ln < 2 * kSbSteps)
          bulk_copy(ss + wd, ws + (size_t)s * kSbSteps * kSbTiles * wb, kSbItemTiles * wb, full, pol);
        if (kGemm == 1 && s == 0) {
          while (ld_acquire_s32(chunk_done + chunk) < chunk_target)
            __nanosleep(100);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        if (ln < n)
          bulk_copy(ss + kSbWBytes + kSbSBytes + ln * kSbXRow, xs + s * kSbSteps * 64, kSbSteps * 128, full, pol);
        if (++stg == kSbStages) {
          stg = 0;
          ph ^= 1;
        }
      }
    }
    mbar_wait(bars + 8 * (kSbStages + stg), ph ^ 1);
    if (ln == 0) {
      s_item[stg] = -1;
      mbar_arrive(bars + 8 * stg);
    }
    return;
  }
  const int g = ln >> 2, c = ln & 3;
  int stg = 0, it;
  for (u32 ph = 0; (mbar_wait(bars + 8 * stg, ph), (it = s_item[stg]) >= 0);) {
    const int chunk = it / kSbGroups, group = it - chunk * kSbGroups;
    const uint4 desc = ld_relaxed_v4(chunks + chunk);
    const int start = (int)desc.y, n = (int)desc.z;
    float acc[2][kSbN8][4] = {};
    u32 xo[kSbN8];
#pragma unroll
    for (int j = 0; j < kSbN8; j++)
      xo[j] = kSbWBytes + kSbSBytes + min(8 * j + g, n - 1) * kSbXRow + 32 * c;
    if (n <= 8)
      sb_mma<1>(acc, xo, bars, ring, stg, ph, wp, ln);
    else
      sb_mma<kSbN8>(acc, xo, bars, ring, stg, ph, wp, ln);
    const float gscale = global_scales[desc.x];
    int pairs[kSbN8][2];
#pragma unroll
    for (int j = 0; j < kSbN8; j++)
#pragma unroll
      for (int u = 0; u < 2; u++)
        pairs[j][u] = ld_relaxed_s32(pair_list + start + min(8 * j + 2 * c + u, n - 1));
    const int tile0 = group * kSbItemTiles + 2 * wp;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int j = 0; j < kSbN8; j++) {
        if constexpr (kGemm == 0) {
#pragma unroll
          for (int u = 0; u < 2; u++)
            if (8 * j + 2 * c + u < n)
              dst[(size_t)pairs[j][u] * 4096 + (tile0 + t) * 8 + g] =
                  float_to_bf16(swiglu(acc[t][j][u], acc[t][j][2 + u], gscale));
        } else {
          float sq[2] = {};
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int row = (tile0 + t) * 16 + g + 8 * (q >> 1);
            const u16 y = float_to_bf16(round_to_bf16(acc[t][j][q]) * gscale);
            if (8 * j + 2 * c + (q & 1) < n) dst[(size_t)pairs[j][q & 1] * 4096 + row] = y;
            const float z = __uint_as_float(((u32)y) << 16) * (1.f + __uint_as_float(((u32)nw[row]) << 16));
            sq[q & 1] += z * z;
          }
#pragma unroll
          for (int u = 0; u < 2; u++) {
            for (int d = 4; d <= 16; d <<= 1)
              sq[u] += __shfl_xor_sync(kAll, sq[u], d);
            if (g == 0) tsums[2 * wp + t][8 * j + 2 * c + u] = sq[u];
          }
        }
      }
    sb_sync();
    if (kGemm == 0 && wp == 0) {
      __threadfence();
      if (ln == 0) atomicAdd(chunk_done + chunk, 1);
    }
    if (kGemm == 1) {
      if (tid < n) {
        float v = 0.f;
        for (int t = 0; t < kSbItemTiles; t++)
          v += tsums[t][tid];
        sum_sq[ld_relaxed_s32(pair_list + start + tid) * MOE_SM90_GROUPS + group] = v;
      }
      sb_sync();
    }
  }
}
}  // namespace sglang
#endif
