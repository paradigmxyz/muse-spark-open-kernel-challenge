#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

using namespace device;

// Small-M GEMM for Hopper decode and speculative verify: y[M, N] = x[M, K] @ w[N, K]^T,
// M <= 8 * kTiles (<= 32), a weight-streaming shape where cuBLAS adds a split-K
// reduction kernel per GEMM.
//
// Operands are swapped: a 16-row weight slice is the A operand of mma.m16n8k16 (bf16)
// or m16n8k8 (tf32), 8 tokens the B operand. K is permuted identically for both
// operands inside every 32-element (bf16) / 16-element (fp32) chunk, so each lane uses
// a 16-byte load of a weight row and of an activation row directly as fragments.
//
// A CTA (4 warps) covers 16 output rows and kCtaK of K; a cluster of K / kCtaK CTAs
// covers all of K. Warps, then CTAs (through distributed shared memory), are summed in
// a fixed order, so results are deterministic. Weights are loaded before the PDL wait
// (nothing upstream writes them), activations after it (see load_after_wait).

namespace small_m_gemm {

constexpr uint32_t kWarps = 4;
constexpr uint32_t kThreads = kWarps * 32;
constexpr uint32_t kRowsPerCta = 16;

SGL_DEVICE uint4 load_stream(const void* ptr) {
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

// Activations are written by the kernel this one may overlap under PDL. ptxas may hoist
// a non-coherent load (__ldg, or ld.global.nc from a const __restrict__ pointer) above
// griddepcontrol.wait; a volatile coherent load stays after it.
SGL_DEVICE uint4 load_after_wait(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

SGL_DEVICE void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE uint32_t to_tf32(uint32_t bits) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(out) : "f"(__uint_as_float(bits)));
  return out;
}

SGL_DEVICE void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename T>
struct Traits;

template <>
struct Traits<bf16_t> {
  static constexpr uint32_t kStepK = 32;  // 4 lanes x 8 bf16; two m16n8k16 per step
};

template <>
struct Traits<float> {
  static constexpr uint32_t kStepK = 16;  // 4 lanes x 4 fp32; two m16n8k8 per step
};

template <typename T, bool kRoundTf32>
SGL_DEVICE void step_mma(float (&acc)[4], const uint4& wa, const uint4& wb, const uint4& xv) {
  if constexpr (std::is_same_v<T, bf16_t>) {
    // Lane (g, c) holds K positions 8c..8c+7 for weight rows g, g + 8 and token g. Block 0
    // takes {0,1 | 2,3}, block 1 {4,5 | 6,7}, as the fragment's logical k pairs
    // {2c, 2c+1 | 2c+8, 2c+9}; A and B use the same map.
    mma_bf16(acc, wa.x, wb.x, wa.y, wb.y, xv.x, xv.y);
    mma_bf16(acc, wa.z, wb.z, wa.w, wb.w, xv.z, xv.w);
  } else {
    // Lane (g, c) holds positions 4c..4c+3: block 0 takes {0 | 1} as logical {c | c+4},
    // block 1 takes {2 | 3}.
    auto cv = [](uint32_t v) { return kRoundTf32 ? to_tf32(v) : v; };
    mma_tf32(acc, cv(wa.x), cv(wb.x), cv(wa.y), cv(wb.y), cv(xv.x), cv(xv.y));
    mma_tf32(acc, cv(wa.z), cv(wb.z), cv(wa.w), cv(wb.w), cv(xv.z), cv(xv.w));
  }
}

template <typename T>
SGL_DEVICE void store_out(T* y, uint32_t index, float v) {
  if constexpr (std::is_same_v<T, bf16_t>) {
    y[index] = cast<bf16_t>(v);
  } else {
    y[index] = v;
  }
}

template <typename T, uint32_t kTiles, uint32_t kSteps, bool kRoundTf32, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) small_m_gemm_kernel(
    T* __restrict__ y,
    const T* x,
    const T* __restrict__ w,
    const uint32_t m,
    const uint32_t n,
    const uint32_t k,
    const uint32_t split) {
  constexpr uint32_t kStepK = Traits<T>::kStepK;
  constexpr uint32_t kElems = 16 / sizeof(T);
  constexpr uint32_t kWarpK = kSteps * kStepK;
  constexpr uint32_t kCtaK = kWarps * kWarpK;
  __shared__ float partial[kWarps][kTiles][32][4];

  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t g = lane / 4;
  const uint32_t c = lane % 4;
  const uint32_t rank = blockIdx.x % split;
  const uint32_t n0 = (blockIdx.x / split) * kRowsPerCta;
  const uint32_t k0 = rank * kCtaK + warp * kWarpK + c * kElems;

  PDLTriggerSecondary<kUsePDL>();
  const T* wa_ptr = w + static_cast<size_t>(n0 + g) * k + k0;
  const T* wb_ptr = wa_ptr + static_cast<size_t>(8) * k;
  uint4 wa[kSteps], wb[kSteps];
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
    wa[s] = load_stream(wa_ptr + s * kStepK);
    wb[s] = load_stream(wb_ptr + s * kStepK);
  }
  PDLWaitPrimary<kUsePDL>();

  float acc[kTiles][4];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  }
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      const uint32_t token = t * 8 + g;
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (token < m) {
        xv = load_after_wait(x + static_cast<size_t>(token) * k + k0 + s * kStepK);
      }
      step_mma<T, kRoundTf32>(acc[t], wa[s], wb[s], xv);
    }
  }

#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      partial[warp][t][lane][i] = acc[t][i];
    }
  }
  __syncthreads();
  // Warp w sums tile t == w (mod kWarps) over the CTA's warps, in warp order.
  for (uint32_t t = warp; t < kTiles; t += kWarps) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      float v = partial[0][t][lane][i];
#pragma unroll
      for (uint32_t q = 1; q < kWarps; ++q) {
        v += partial[q][t][lane][i];
      }
      partial[0][t][lane][i] = v;
    }
  }

  namespace cg = cooperative_groups;
  if (split > 1) {
    cg::this_cluster().sync();
  } else {
    __syncthreads();
  }
  if (rank == 0) {
    auto cluster = cg::this_cluster();
    for (uint32_t t = warp; t < kTiles; t += kWarps) {
      float v[4];
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v[i] = partial[0][t][lane][i];
      }
      for (uint32_t r = 1; r < split; ++r) {
        const float* remote = cluster.map_shared_rank(&partial[0][t][lane][0], r);
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
          v[i] += remote[i];
        }
      }
      // C fragment: rows g / g + 8, tokens 2c / 2c + 1 of the tile.
      const uint32_t token = t * 8 + 2 * c;
      const uint32_t row = n0 + g;
      if (token < m) {
        store_out(y, token * n + row, v[0]);
        store_out(y, token * n + row + 8, v[2]);
      }
      if (token + 1 < m) {
        store_out(y, (token + 1) * n + row, v[1]);
        store_out(y, (token + 1) * n + row + 8, v[3]);
      }
    }
  }
  if (split > 1) {
    // Keep this CTA's shared memory alive until rank 0 has read it.
    cg::this_cluster().sync();
  }
}

}  // namespace small_m_gemm

template <typename T, uint32_t kTiles, uint32_t kSteps, bool kRoundTf32, bool kUsePDL>
struct HopperSmallMGemm {
  static constexpr uint32_t kCtaK =
      small_m_gemm::kWarps * kSteps * small_m_gemm::Traits<T>::kStepK;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView y) {
    using namespace host;

    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"M"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<T>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<T>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_dtype<T>().with_device(device).verify(y);

    const auto m = static_cast<uint32_t>(M.unwrap());
    const auto n = static_cast<uint32_t>(N.unwrap());
    const auto k = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(m >= 1 && m <= 8 * kTiles, "small-M GEMM: M out of range for this kernel");
    RuntimeCheck(n % small_m_gemm::kRowsPerCta == 0, "small-M GEMM: N must be a multiple of 16");
    RuntimeCheck(k % kCtaK == 0 && k / kCtaK <= 8, "small-M GEMM: K must split into <= 8 CTA slices");
    const uint32_t split = k / kCtaK;
    const uint32_t blocks = n / small_m_gemm::kRowsPerCta * split;

    auto kernel = small_m_gemm::small_m_gemm_kernel<T, kTiles, kSteps, kRoundTf32, kUsePDL>;
    auto launch = LaunchKernel(blocks, small_m_gemm::kThreads, device.unwrap());
    launch.enable_pdl(kUsePDL);
    if (split > 1) {
      launch.enable_cluster(dim3(split, 1, 1));
    }
    launch(
        kernel,
        static_cast<T*>(y.data_ptr()),
        static_cast<const T*>(x.data_ptr()),
        static_cast<const T*>(w.data_ptr()),
        m,
        n,
        k,
        split);
  }
};

}  // namespace sglang
