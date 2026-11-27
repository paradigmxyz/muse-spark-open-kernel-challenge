// x[M <= 16, K] @ w^T on sm_90a; split-K over warps and a cluster, summed in a fixed order.
// Weights stream into m16n8k16 (BF16) / m16n8k8 (TF32) A fragments in any K order, tokens are B;
// cluster CTAs split K and exchange partials over DSMEM. Python gates it to SM90 and the shapes below.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <map>
#include <mutex>
#include <tuple>

namespace sglang {

namespace hopper_skinny_gemm {

inline constexpr uint32_t kWarps = 8, kThreads = 32 * kWarps;
inline constexpr uint32_t kUnroll = 4;
inline constexpr uint32_t kMaxTokenTiles = 2, kMaxSplits = 8;
template <uint32_t kTokenTiles> inline constexpr uint32_t kTileFloats = kWarps * 8 * kTokenTiles * 16;

template <typename T> struct Traits {
  static constexpr uint32_t kVec = 16 / sizeof(T), kStepK = 4 * kVec;

  SGL_DEVICE static uint32_t tf32(uint32_t bits) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(__uint_as_float(bits)));
    return r;
  }

  SGL_DEVICE static void mma_half(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    if constexpr (sizeof(T) == 2) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(tf32(a0)), "r"(tf32(a1)), "r"(tf32(a2)), "r"(tf32(a3)), "r"(tf32(b0)), "r"(tf32(b1)));
    }
  }
};

template <class Tr> SGL_DEVICE void mma(float (&c)[4], const uint4& wa, const uint4& wb, const uint4& xv) {
  Tr::mma_half(c, wa.x, wb.x, wa.y, wb.y, xv.x, xv.y);
  Tr::mma_half(c, wa.z, wb.z, wa.w, wb.w, xv.z, xv.w);
}

struct Params {
  void* out;
  const void *x, *w;
  uint32_t m, n, k;
  uint32_t ldx;
  uint32_t warps_n;
};

template <typename T> SGL_DEVICE_HOST constexpr uint32_t x_row_stride(uint32_t k_cta) { return k_cta + Traits<T>::kVec; }

template <typename T, uint32_t kTokenTiles> SGL_DEVICE_HOST constexpr uint32_t x_smem_bytes(uint32_t k_cta) {
  return 8 * kTokenTiles * x_row_stride<T>(k_cta) * sizeof(T);
}

template <typename T, uint32_t kTokenTiles> SGL_DEVICE_HOST constexpr uint32_t smem_bytes(uint32_t k_cta) {
  return x_smem_bytes<T, kTokenTiles>(k_cta) + (2 * kWarps * 8 * kTokenTiles * 16 + kMaxSplits) * sizeof(float) + 8;
}

SGL_DEVICE uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

SGL_DEVICE uint4 load_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SGL_DEVICE void copy_async(void* dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void send(float* dst, float v, uint64_t* bar, uint32_t rank) {
  uint32_t d = smem_addr(dst), b = smem_addr(bar);
  asm volatile("mapa.shared::cluster.u32 %0, %0, %2;\nmapa.shared::cluster.u32 %1, %1, %2;" : "+r"(d), "+r"(b) : "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(d), "r"(__float_as_uint(v)), "r"(b) : "memory");
}

template <typename T, uint32_t kTokenTiles> SGL_DEVICE void finish_tile(const Params& p, float* partial, float (&acc)[kTokenTiles][4], uint32_t tile,
  uint32_t warps_k, uint32_t wn, uint32_t wk, uint32_t lane, uint32_t phase, bool last) {
  constexpr uint32_t kTokens = 8 * kTokenTiles;
  const uint32_t num_splits = gridDim.y, split = blockIdx.y, cta_rows = 16 * p.warps_n;
  const uint32_t rows_log2 = 31 - __clz(cta_rows), g = lane / 4, t = lane % 4;
  float* inbox = partial + kTileFloats<kTokenTiles>;
  auto* bar = reinterpret_cast<uint64_t*>(inbox + kTileFloats<kTokenTiles> + kMaxSplits);

  const uint32_t feature = wn * 16 + g;
  for (uint32_t j = 0; j < kTokenTiles; ++j) {
    float* base = partial + (wk * kTokens + j * 8 + 2 * t) * cta_rows + feature;
    base[0] = acc[j][0];
    base[cta_rows] = acc[j][1];
    base[8] = acc[j][2];
    base[cta_rows + 8] = acc[j][3];
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
  }
  __syncthreads();
  const uint32_t tile_elems = p.m * cta_rows;
  const uint32_t chunk = (tile_elems + num_splits - 1) / num_splits;
  for (uint32_t e = threadIdx.x; e < tile_elems; e += kThreads) {
    float sum = partial[e];
    for (uint32_t q = 1; q < warps_k; ++q) sum += partial[q * kTokens * cta_rows + e];
    const uint32_t owner = e / chunk;
    send(inbox + split * chunk + (e - owner * chunk), sum, bar, owner);
  }
  const uint32_t first = split * chunk, mine = first < tile_elems ? min(chunk, tile_elems - first) : 0;
  if (threadIdx.x == 0) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(mine * num_splits * 4) : "memory"); }
  asm volatile("{\n.reg .pred P;\nWAIT:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1;\n@!P bra WAIT;\n}"
               ::"r"(smem_addr(bar)), "r"(phase & 1) : "memory");
  auto* out = static_cast<T*>(p.out);
  for (uint32_t i = threadIdx.x; i < mine; i += kThreads) {
    float sum = inbox[i];
    for (uint32_t s = 1; s < num_splits; ++s) sum += inbox[s * chunk + i];
    const uint32_t e = first + i;
    out[static_cast<size_t>(e >> rows_log2) * p.n + tile * cta_rows + (e & (cta_rows - 1))] = static_cast<T>(sum);
  }
  if (!last) cooperative_groups::this_cluster().sync();
}

/// Persistent; a CTA stages its K slice of x once for all its tiles (rows past M zero-filled).
template <typename T, uint32_t kTokenTiles> __global__ void __launch_bounds__(kThreads) skinny_gemm_kernel(const Params p) {
  using Tr = Traits<T>;
  extern __shared__ __align__(16) uint8_t smem[];

  const uint32_t num_splits = gridDim.y, split = blockIdx.y, warps_k = kWarps / p.warps_n, cta_rows = 16 * p.warps_n;
  const uint32_t num_tiles = p.n / cta_rows, my_tiles = (num_tiles - blockIdx.x + gridDim.x - 1) / gridDim.x;
  const uint32_t k_cta = p.k / num_splits, k_warp = k_cta / warps_k, steps = k_warp / Tr::kStepK;
  const uint32_t total_steps = my_tiles * steps, x_stride = x_row_stride<T>(k_cta);
  T* xs = reinterpret_cast<T*>(smem);
  float* partial = reinterpret_cast<float*>(smem + x_smem_bytes<T, kTokenTiles>(k_cta));
  if (threadIdx.x == 0) {
    const uint32_t bar = smem_addr(partial + 2 * kTileFloats<kTokenTiles> + kMaxSplits);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" ::"r"(bar) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, wn = warp % p.warps_n, wk = warp / p.warps_n;
  const uint32_t g = lane / 4, t = lane % 4;

  const T* w_lane = static_cast<const T*>(p.w) + static_cast<size_t>(blockIdx.x * cta_rows + wn * 16 + g) * p.k + split * k_cta + wk * k_warp + t * Tr::kVec;
  const size_t tile_stride = static_cast<size_t>(gridDim.x) * cta_rows * p.k;
  const size_t hi_offset = static_cast<size_t>(8) * p.k;

  uint4 wa[2][kUnroll], wb[2][kUnroll];
  const auto load_batch = [&](uint4(&a)[kUnroll], uint4(&b)[kUnroll], uint32_t flat) {
    if (flat < total_steps) {
      const T* src = w_lane + (flat / steps) * tile_stride + (flat % steps) * Tr::kStepK;
      for (uint32_t u = 0; u < kUnroll; ++u) {
        a[u] = load_stream(src + u * Tr::kStepK);
        b[u] = load_stream(src + hi_offset + u * Tr::kStepK);
      }
    }
  };
  load_batch(wa[0], wb[0], 0);
  load_batch(wa[1], wb[1], kUnroll);

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  const uint32_t vecs_per_row = k_cta / Tr::kVec;
  for (uint32_t i = threadIdx.x; i < 8 * kTokenTiles * vecs_per_row; i += kThreads) {
    const uint32_t row = i / vecs_per_row, col = (i - row * vecs_per_row) * Tr::kVec, valid = row < p.m;
    const T* src = static_cast<const T*>(p.x) + static_cast<size_t>(valid ? row : 0) * p.ldx + split * k_cta + col;
    copy_async(xs + row * x_stride + col, src, valid ? 16 : 0);
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();

  float acc[kTokenTiles][4] = {};
  const T* x_lane = xs + g * x_stride + wk * k_warp + t * Tr::kVec;
  const auto mma_batch = [&](const uint4(&a)[kUnroll], const uint4(&b)[kUnroll], uint32_t flat) {
    const T* x_step = x_lane + (flat % steps) * Tr::kStepK;
    for (uint32_t u = 0; u < kUnroll; ++u) {
      for (uint32_t j = 0; j < kTokenTiles; ++j) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_step + j * 8 * x_stride + u * Tr::kStepK);
        mma<Tr>(acc[j], a[u], b[u], xv);
      }
    }
  };
  const auto finish_if_tile_done = [&](uint32_t next_flat) {
    if (next_flat % steps == 0) {
      const uint32_t n = next_flat / steps - 1;
      finish_tile<T, kTokenTiles>(p, partial, acc, blockIdx.x + n * gridDim.x, warps_k, wn, wk, lane, n, next_flat == total_steps);
    }
  };
  for (uint32_t flat = 0; flat < total_steps; flat += 2 * kUnroll) {
    mma_batch(wa[0], wb[0], flat);
    load_batch(wa[0], wb[0], flat + 2 * kUnroll);
    finish_if_tile_done(flat + kUnroll);
    if (flat + kUnroll < total_steps) {
      mma_batch(wa[1], wb[1], flat + kUnroll);
      load_batch(wa[1], wb[1], flat + 3 * kUnroll);
      finish_if_tile_done(flat + 2 * kUnroll);
    }
  }
}

template <typename T> struct HopperSkinnyGemm {
  static int resident_clusters(void (*kernel)(Params), uint32_t smem, uint32_t num_splits, cudaStream_t stream) {
    using namespace host;
    static std::mutex mutex;
    static std::map<std::tuple<int, void (*)(Params), uint32_t, uint32_t>, int> cache;
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    const auto key = std::make_tuple(device, kernel, smem, num_splits);
    const std::lock_guard lock(mutex);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    cudaLaunchAttribute cluster_attr;
    cluster_attr.id = cudaLaunchAttributeClusterDimension;
    cluster_attr.val.clusterDim = {1, num_splits, 1};
    cudaLaunchConfig_t query{dim3(num_splits, num_splits), dim3(kThreads), smem, stream, &cluster_attr, 1};
    int resident = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveClusters(&resident, kernel, &query));
    RuntimeCheck(resident > 0, "hopper_skinny_gemm: no cluster fits on the device");
    cache.emplace(key, resident);
    return resident;
  }

  template <uint32_t kTokenTiles> static void launch(const Params& params, uint32_t num_splits, DLDevice device) {
    using namespace host;
    auto kernel = skinny_gemm_kernel<T, kTokenTiles>;
    const uint32_t smem = smem_bytes<T, kTokenTiles>(params.k / num_splits);
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const auto stream = LaunchKernel::resolve_device(device);
    const uint32_t clusters = std::min<uint32_t>(params.n / (16 * params.warps_n), resident_clusters(kernel, smem, num_splits, stream));
    LaunchKernel(dim3(clusters, num_splits), kThreads, stream, smem).config({.use_pdl = true, .cluster_dim = dim3(1, num_splits, 1)})(kernel, params);
  }

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out, int64_t warps_n, int64_t num_splits) {
    using namespace host;
    auto M = SymbolicSize{"M"}, N = SymbolicSize{"N"}, K = SymbolicSize{"K"}, ldx = SymbolicSize{"ldx"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_strides({ldx, 1}).with_dtype<T>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<T>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_dtype<T>().with_device(device).verify(out);

    const uint32_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap(), wn = warps_n, splits = num_splits;
    RuntimeCheck(m >= 1 && m <= 8 * kMaxTokenTiles, "M must be in [1, 16], got ", m);
    RuntimeCheck(wn == 1 || wn == 2 || wn == 4 || wn == 8, "warps_n must be 1, 2, 4 or 8");
    RuntimeCheck(splits >= 1 && splits <= kMaxSplits, "num_splits must be in [1, 8]");
    RuntimeCheck(n % (16 * wn) == 0, "N must be a multiple of 16 * warps_n");
    RuntimeCheck(k % (splits * (kWarps / wn) * Traits<T>::kStepK * kUnroll) == 0, "K does not split evenly");
    RuntimeCheck(ldx.unwrap() % Traits<T>::kVec == 0, "x rows must be 16-byte aligned");

    const Params params{out.data_ptr(), x.data_ptr(), w.data_ptr(), m, n, k, static_cast<uint32_t>(ldx.unwrap()), wn};
    const auto dev = device.unwrap();
    if (m <= 8) return launch<1>(params, splits, dev);
    return launch<2>(params, splits, dev);
  }
};

}

}
