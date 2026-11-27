// Skinny bf16 GEMM for <= 16 tokens: out[M, N] = x[M, K] @ w[N, K]^T (see ops/gemm/muse_spark_skinny_gemm.py).
// A CTA owns R = 8 RT weight rows over full K; warp q owns k in [q KW, q KW + KW). Operands load straight into mma
// registers; fp32 accumulation in k order, warp partials summed in warp order via smem, one bf16 rounding (fixed order).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#define UNROLL _Pragma("unroll")

namespace sglang {

namespace muse_skinny_gemm {

constexpr int kMaxTokens = 16;

// read-only 16 B loads; the weight skips L1
SGL_DEVICE uint4 ld_w(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SGL_DEVICE uint4 ld_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SGL_DEVICE void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int K, int NW, int RT>
__global__ void __launch_bounds__(NW * 32, 1)
skinny_gemm_kernel(const bf16_t* __restrict__ w, const bf16_t* __restrict__ x, bf16_t* __restrict__ out, int M, int N) {
  constexpr int KW = K / NW, P = KW / 32, R = 8 * RT;
  extern __shared__ float smem[];
  float (*red)[kMaxTokens][R] = reinterpret_cast<float (*)[kMaxTokens][R]>(smem);
  const int lane = threadIdx.x & 31, q = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * R;
  const bf16_t* wp = w + static_cast<int64_t>(r0 + g) * K + q * KW + 8 * t;
  uint4 b[RT][P];
  UNROLL for (int j = 0; j < RT; ++j) {
    UNROLL for (int p = 0; p < P; ++p) b[j][p] = ld_w(wp + static_cast<int64_t>(j) * 8 * K + 32 * p);
  }
  for (int t0 = 0; t0 < M; t0 += 16) {
    const int ta = t0 + g, tb = ta + 8;  // token rows of this thread's A fragments; rows >= M are zero
    const bf16_t* xp = x + static_cast<int64_t>(ta) * K + q * KW + 8 * t;
    uint4 a0[P], a1[P];
    UNROLL for (int p = 0; p < P; ++p) a0[p] = ta < M ? ld_x(xp + 32 * p) : make_uint4(0, 0, 0, 0);
    UNROLL for (int p = 0; p < P; ++p) a1[p] = tb < M ? ld_x(xp + static_cast<int64_t>(8) * K + 32 * p) : make_uint4(0, 0, 0, 0);
    UNROLL for (int j = 0; j < RT; ++j) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      UNROLL for (int p = 0; p < P; ++p) {
        mma(d, a0[p].x, a1[p].x, a0[p].y, a1[p].y, b[j][p].x, b[j][p].y);
        mma(d, a0[p].z, a1[p].z, a0[p].w, a1[p].w, b[j][p].z, b[j][p].w);
      }
      red[q][ta][j * 8 + 2 * t] = d[0];
      red[q][ta][j * 8 + 2 * t + 1] = d[1];
      red[q][tb][j * 8 + 2 * t] = d[2];
      red[q][tb][j * 8 + 2 * t + 1] = d[3];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * R; i += NW * 32) {
    const int tok = i / R, row = i % R;
    float s = 0.f;
    UNROLL for (int j = 0; j < NW; ++j) s += red[j][tok][row];
    out[static_cast<int64_t>(tok) * N + r0 + row] = static_cast<bf16_t>(s);
  }
}

}  // namespace muse_skinny_gemm

template <int K, int NW, int RT>
struct MuseSparkSkinnyGemm {
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
    using namespace host;
    static_assert(K % (NW * 32) == 0 && NW <= 32);
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"n"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap());
    CHECK_HOST(m >= 1 && m <= muse_skinny_gemm::kMaxTokens && n % (8 * RT) == 0) << m << " " << n;
    CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0);
    constexpr auto kernel = muse_skinny_gemm::skinny_gemm_kernel<K, NW, RT>;
    constexpr int smem = NW * muse_skinny_gemm::kMaxTokens * 8 * RT * 4;
    static const bool attr_set = [] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)attr_set;
    LaunchKernel(dim3(n / (8 * RT)), dim3(NW * 32), device.unwrap(), smem)(
        kernel, static_cast<const bf16_t*>(w.data_ptr()), static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()), m, n);
  }
};

}  // namespace sglang
