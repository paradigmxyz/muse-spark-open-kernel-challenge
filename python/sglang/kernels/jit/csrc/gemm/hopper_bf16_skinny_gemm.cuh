#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cooperative_groups.h>
#include <cstdint>
namespace sglang {
namespace device::skinny_gemm {
inline constexpr int kWarps = 8;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTileRows = 16;
inline constexpr int kStepK = 32;
SGL_DEVICE void cp_async_16(void* dst, const void* src) {
  const auto dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_s), "l"(src) : "memory");
}
SGL_DEVICE void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
}
template <int kSteps, int kSplit, bool kUsePDL>
__global__ void __launch_bounds__(device::skinny_gemm::kThreads, 2) hopper_bf16_skinny_gemm_kernel(
    bf16_t* __restrict__ out, const bf16_t* x, const bf16_t* w, int m, int n) {
  using namespace device;
  using namespace device::skinny_gemm;
  constexpr int kWarpK = kSteps * kStepK;
  constexpr int K = kWarpK * kWarps * kSplit;
  constexpr int kEntries = 4 * 32;
  __shared__ float reduce[kWarps * kEntries];
  __shared__ float partial[kEntries];
  extern __shared__ uint4 w_s[];
  const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
  const int g = lane / 4, tq = lane % 4;
  const int rank = kSplit > 1 ? static_cast<int>(cooperative_groups::this_cluster().block_rank()) : 0;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x / kSplit) * kTileRows;
  const int64_t k_lane = static_cast<int64_t>(rank) * (K / kSplit) + warp * kWarpK + 8 * tq;
  const bf16_t* w_lo = w + (row0 + g) * K + k_lane;
  const bf16_t* w_hi = w_lo + 8 * static_cast<int64_t>(K);
  uint4* const w_lane = w_s + warp * kSteps * 64 + lane;
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    cp_async_16(w_lane + s * 64, w_lo + s * kStepK);
    cp_async_16(w_lane + s * 64 + 32, w_hi + s * kStepK);
  }
  PDLWaitPrimary<kUsePDL>();
  asm volatile("cp.async.wait_all;" ::: "memory");
  float acc[4] = {};
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint4 wa = w_lane[s * 64], wb = w_lane[s * 64 + 32];
    uint4 xv = make_uint4(0, 0, 0, 0);
    if (g < m) xv = __ldcg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(g) * K + k_lane + s * kStepK));
    mma_bf16(acc, wa.x, wb.x, wa.y, wb.y, xv.x, xv.y);
    mma_bf16(acc, wa.z, wb.z, wa.w, wb.w, xv.z, xv.w);
  }
  PDLTriggerSecondary<kUsePDL>();
#pragma unroll
  for (int q = 0; q < 4; ++q)
    reduce[warp * kEntries + q * 32 + lane] = acc[q];
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < kEntries; i += kThreads) {
    float sum = reduce[i];
#pragma unroll
    for (int wi = 1; wi < kWarps; ++wi)
      sum += reduce[wi * kEntries + i];
    partial[i] = sum;
  }
  if constexpr (kSplit > 1) {
    cooperative_groups::this_cluster().sync();
  } else {
    __syncthreads();
  }
  for (int i = rank + static_cast<int>(threadIdx.x) * kSplit; i < kEntries; i += kThreads * kSplit) {
    const int q = i / 32, l = i % 32;
    const int token = 2 * (l % 4) + q % 2;
    if (token >= m) continue;
    float sum = partial[i];
    if constexpr (kSplit > 1) {
      auto cluster = cooperative_groups::this_cluster();
      sum = cluster.map_shared_rank(partial, 0)[i];
#pragma unroll
      for (int r = 1; r < kSplit; ++r)
        sum += cluster.map_shared_rank(partial, r)[i];
    }
    const int64_t row = row0 + l / 4 + 8 * (q / 2);
    out[static_cast<int64_t>(token) * n + row] = cast<bf16_t>(sum);
  }
  if constexpr (kSplit > 1) {
    cooperative_groups::this_cluster().sync();
  }
}
template <int kSteps, int kSplit, bool kUsePDL>
struct HopperBf16SkinnyGemmKernel {
  static constexpr int64_t K = int64_t{kSteps} * device::skinny_gemm::kStepK * device::skinny_gemm::kWarps * kSplit;
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"out_features"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto m = static_cast<int>(M.unwrap());
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(m >= 1 && m <= 8, "skinny GEMM: too many rows for this tile count");
    RuntimeCheck(n % device::skinny_gemm::kTileRows == 0, "skinny GEMM: N must be a multiple of 16");
    const auto grid = static_cast<uint32_t>(n / device::skinny_gemm::kTileRows * kSplit);
    constexpr auto kernel = hopper_bf16_skinny_gemm_kernel<kSteps, kSplit, kUsePDL>;
    constexpr std::size_t kSmem = sizeof(uint4) * 64 * kSteps * device::skinny_gemm::kWarps;
    [[maybe_unused]] static const bool configured = [kernel] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int{kSmem}));
      return true;
    }();
    const std::optional<dim3> cluster = kSplit > 1 ? std::optional<dim3>(dim3(kSplit, 1, 1)) : std::nullopt;
    LaunchKernel(grid, device::skinny_gemm::kThreads, device.unwrap(), kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(kernel, static_cast<bf16_t*>(out.data_ptr()),
            static_cast<const bf16_t*>(x.data_ptr()), static_cast<const bf16_t*>(w.data_ptr()), m, n);
  }
};
}
