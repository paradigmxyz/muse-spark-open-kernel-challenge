// MoE router GEMM out[T, N] = x[T, K] * w[N, K]^T, FP32 accumulation, sm90: the weight is split into BF16 hi
// (rounded) and lo (rounding error) rows; wgmma multiplies both and the kernel adds.
#pragma once

#include <sgl_kernel/runtime.cuh>

#include "sm90_common.cuh"

namespace sglang {

using tvm::ffi::TensorView;

// 64 packed weight rows (32 outputs) per CTA, 64 K columns per stage; kPitch floats per staged token.
constexpr int kWRows = 64, kKTile = 64, kRowBytes = 128, kThreads = 256, kStages = 8, kPitch = 36;

SGL_DEVICE void bar_wait(u32 bar, u32 parity) {
  asm("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
      ::"r"(bar), "r"(parity) : "memory");
}
SGL_DEVICE u64 smem_desc(u32 addr) {
  return ((addr & 0x3FFFF) >> 4) | (1 << 16) | (64ull << 32) | (1ull << 62);
}
SGL_DEVICE void tma_load(u32 dst, const CUtensorMap& map, int x, int y, u32 bar) {
  asm("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
      ::"r"(dst), "l"(&map), "r"(x), "r"(y), "r"(bar) : "memory");
}
SGL_DEVICE void cluster_sync() {
  ASM("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;");
}
#define R32 R10() R10(1) R10(2) "%30, %31"
#define MMA(N, R, AB, ...) \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n" #N \
               "k16.f32.bf16.bf16 {" R "}, " AB ", p, 1, 1, 0, 0;\n}\n" : __VA_ARGS__ : "l"(desc_a), "l"(desc_b))

// One k16 wgmma step of a kTokTile x 64 tile: A = activations, B = hi or lo weight rows, FP32 out.
template <int kTokTile>
SGL_DEVICE void wgmma_tile(float* d, u64 desc_a, u64 desc_b) {
  if (kTokTile == 64) MMA(64, R32, "%32, %33", D16(0), D16(16));
  else
    MMA(128, R32 ", %32, %33, %34, %35, %36, %37, %38, %39, " R10(4) R10(5) "%60, %61, %62, %63",
               "%64, %65", D16(0), D16(16), D16(32), D16(48));
}

// One CTA: 64 hi/lo rows x kTokTile tokens over 1 / kSplit of K; a cluster of kSplit CTAs covers K.
template <int kTokTile, int kSplit>
__global__ void __launch_bounds__(kThreads, 1) router_hilo_wgmma_kernel(
    const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap x_map, float* out, int num_tokens,
    int num_out, int k_tiles) {
  extern __shared__ __align__(1024) u8 smem_raw[];
  constexpr int kWBytes = kWRows * kRowBytes, kStageBytes = kWBytes + kTokTile * kRowBytes;
  u32 raw = saddr(smem_raw), base = (raw + 1023) & ~1023u, bars = base + kStages * kStageBytes;
  int group = blockIdx.x / kSplit, split = blockIdx.x % kSplit;
  int kt0 = split * k_tiles / kSplit, nk = (split + 1) * k_tiles / kSplit - kt0;
  int row0 = group * kWRows, tok0 = blockIdx.y * kTokTile;
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      mbar_init(bars + 8 * i, 1);
      mbar_init(bars + 8 * (kStages + i), 4);
    }
    ASM("fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;");
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < nk; ++i) {
        int st = i % kStages;
        bar_wait(bars + 8 * (kStages + st), ((i / kStages) & 1) ^ 1);
        u32 full = bars + 8 * st, kc = (kt0 + i) * kKTile;
        mbar_expect_tx(full, kStageBytes);
        tma_load(base + st * kStageBytes, w_map, kc, row0, full);
        tma_load(base + st * kStageBytes + kWBytes, x_map, kc, tok0, full);
      }
    }
    __syncwarp();
    for (int i = 0; i < 2 && kSplit > 1; ++i) cluster_sync();
    return;
  }
  float acc[kTokTile / 2] = {};
  int tid = threadIdx.x - 128, lane = threadIdx.x & 31;
  for (int i = 0; i < nk; ++i) {
    int st = i % kStages;
    bar_wait(bars + 8 * st, (i / kStages) & 1);
    wg_fence();
    u32 a = base + st * kStageBytes, b = a + kWBytes;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) wgmma_tile<kTokTile>(acc, smem_desc(a + kk), smem_desc(b + kk));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && lane == 0) mbar_arrive(bars + 8 * (kStages + (i - 1) % kStages));
  }
  wg_wait<0>();
  int warp = tid >> 5, g = (tid & 31) >> 2, q = tid & 3, col = 8 * warp + g;
  ASM("bar.sync 1, 128;");
  float* stage = (float*)(smem_raw + (base - raw));
  // acc rows r and r + 8 are hi and lo of an output: add and stage as [token][output].
  for (int j = 0; j < kTokTile / 8; ++j)
    for (int h = 0; h < 2; ++h) stage[(8 * j + 2 * q + h) * kPitch + col] = acc[4 * j + h] + acc[4 * j + h + 2];
  if (kSplit > 1) cluster_sync();
  else ASM("bar.sync 1, 128;");
  // Split-K combine: each CTA sums 1 / kSplit of the tokens over every cluster CTA's staging.
  constexpr int kTokPerSplit = kTokTile / kSplit;
#pragma unroll 1
  for (int idx = tid; idx < kTokPerSplit * 8; idx += 128) {
    int t = split * kTokPerSplit + (idx >> 3), c4 = idx & 7;
    float4 v{}, u;
    if (kSplit > 1) {
      u32 remote, local = base + (t * kPitch + 4 * c4) * 4;
      for (int src = 0; src < kSplit; ++src) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(src));
        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(remote) : "memory");
        v.x += u.x;
        v.y += u.y;
        v.z += u.z;
        v.w += u.w;
      }
    } else {
      v = *(float4*)(stage + t * kPitch + 4 * c4);
    }
    if (tok0 + t < num_tokens) *(float4*)(out + int64_t(tok0 + t) * num_out + group * 32 + 4 * c4) = v;
  }
  if (kSplit > 1) cluster_sync();
}

// FP32 router for <= 8 tokens: a block owns 2 weight rows; threads stride over K by float4.
__global__ void __launch_bounds__(512)
router_fp32_rows_kernel(float* w, float* x, float* out, int num_tokens, int k, int n) {
  constexpr int kMaxTokens = 8, kRows = 2, kAcc = 16, kBlockThreads = 512, kWarps = 16;
  int tid = threadIdx.x, row0 = blockIdx.x * kRows;
  float acc[kAcc] = {};
  for (int c = tid; c < k / 4; c += kBlockThreads) {
    float4 wv[kRows];
    for (int r = 0; r < kRows; ++r)
      wv[r] = row0 + r < n ? __ldg((float4*)(w + int64_t(row0 + r) * k) + c) : float4{};
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < num_tokens) {
        float4 xv = __ldg((float4*)(x + int64_t(t) * k) + c);
        for (int r = 0; r < kRows; ++r) {
          float& s = acc[r * kMaxTokens + t];
          for (int i = 0; i < 4; ++i) s = fmaf(((float*)&wv[r])[i], ((float*)&xv)[i], s);
        }
      }
    }
  }
  for (int i = 0; i < kAcc; ++i)
    for (int o = 16; o > 0; o >>= 1) acc[i] += __shfl_xor_sync(~0u, acc[i], o);
  __shared__ float red[kWarps][kAcc];
  if ((tid & 31) == 0)
    for (int i = 0; i < kAcc; ++i) red[tid >> 5][i] = acc[i];
  __syncthreads();
  if (tid < kAcc) {
    int r = tid / kMaxTokens, t = tid % kMaxTokens;
    if (t < num_tokens && row0 + r < n) {
      float s = 0;
      for (int wi = 0; wi < kWarps; ++wi) s += red[wi][tid];
      out[int64_t(t) * n + row0 + r] = s;
    }
  }
}

struct MuseSparkRouterHiloGemm {
  static CUtensorMap encode_map(void* base, u64 k, u64 rows, u32 box_rows) {
    CUtensorMap map;
    cuuint64_t gdim[2] = {k, rows}, gstride[1] = {k * 2};
    cuuint32_t box[2] = {kKTile, box_rows};
    tma_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, gdim, gstride, box, CU_TENSOR_MAP_SWIZZLE_128B);
    return map;
  }
  // x is [T, K], w [*, K], out [T, N]; the Python wrapper checks dtypes, layout and device.
  static auto match(TensorView x, TensorView w, TensorView out) {
    host::RuntimeCheck(x.size(1) == w.size(1), "router GEMM: x and weight widths differ");
    return std::tuple{x.size(0), x.size(1), out.size(1), x.device()};
  }
  static float* ptr(TensorView t) { return (float*)t.data_ptr(); }
  static void run_hilo(TensorView x, TensorView w_hilo, TensorView out, int64_t tok_tile, int64_t split) {
    using namespace host;
    auto [num_tokens, k, n, device] = match(x, w_hilo, out);
    CUtensorMap w_map = encode_map(w_hilo.data_ptr(), k, 2 * n, kWRows);
    auto launch = [&]<int kTokTile, int kSplit>() {
      constexpr size_t kSmemBytes = kStages * (kWRows + kTokTile) * kRowBytes + 16 * kStages + 1024;
      auto kernel = router_hilo_wgmma_kernel<kTokTile, kSplit>;
      runtime::init_per_device(device, [=] { runtime::set_max_dynamic_smem(kernel, kSmemBytes); });
      LaunchKernel launcher(dim3(2 * n / kWRows * kSplit, (num_tokens + kTokTile - 1) / kTokTile),
                             kThreads, device, kSmemBytes);
      if (kSplit > 1) launcher.enable_cluster(kSplit);
      launcher(kernel, w_map, encode_map(x.data_ptr(), k, num_tokens, kTokTile), ptr(out), int(num_tokens), int(n),
               int(k / kKTile));
    };
#define CASE(TILE, SPLIT) \
  if (tok_tile == TILE && split == SPLIT) return launch.operator()<TILE, SPLIT>();
    CASE(64, 8)
    CASE(128, 1)
    CASE(128, 2)
    CASE(128, 4)
    CASE(128, 8)
    RuntimeCheck(false, "router hi/lo GEMM: unsupported tile/split ", tok_tile, "/", split);
  }
  static void run_fp32(TensorView x, TensorView w, TensorView out) {
    auto [num_tokens, k, n, device] = match(x, w, out);
    host::LaunchKernel((n + 1) / 2, 512, device)(router_fp32_rows_kernel, ptr(w), ptr(x), ptr(out), int(num_tokens), int(k), int(n));
  }
};

}
