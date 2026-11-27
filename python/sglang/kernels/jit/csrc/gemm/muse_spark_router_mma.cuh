// Router logits for 9 to 32 tokens on Hopper: out[M, 256] = x[M, 8192] @ (hi + lo)^T in one launch.
// This kernel forms the same BF16 products on the tensor cores (mma.sync m16n8k16, FP32
// accumulation) and adds them in another order: per 16 K the lo product then the hi product into
// one accumulator, the warps of a CTA in warp order, the K-split CTAs of a cluster in rank order.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#define RM_K 8192
#define RM_N 256
#define RM_KCH 256

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define RM_SM90 1
#else
#define RM_SM90 0
#endif

namespace rm {

__device__ __forceinline__ uint4 ld_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ld_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t pick(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// One 32-k chunk of one 16-row weight tile against one 8-row activation tile: per k16 half, lo then hi.
// w[0], w[1]: hi rows g, g + 8; w[2], w[3]: lo rows g, g + 8 (16 bytes each, k = 8 t .. 8 t + 7).
__device__ __forceinline__ void chunk_mma(float* acc, const uint4* w, const uint4& xb) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t b0 = pick(xb, 2 * h), b1 = pick(xb, 2 * h + 1);
    mma16816(acc, pick(w[2], 2 * h), pick(w[3], 2 * h), pick(w[2], 2 * h + 1), pick(w[3], 2 * h + 1), b0, b1);
    mma16816(acc, pick(w[0], 2 * h), pick(w[1], 2 * h), pick(w[0], 2 * h + 1), pick(w[1], 2 * h + 1), b0, b1);
  }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

#if RM_SM90
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa_shared(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" ::"r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void mbar_init1(uint32_t bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "RM_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra.uni RM_DONE;\n"
      "bra.uni RM_WAIT;\n"
      "RM_DONE:\n"
      "}\n" ::"r"(bar), "r"(parity) : "memory");
}
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1)
#define RM_ST_ASYNC 1
__device__ __forceinline__ void st_async_f32(uint32_t addr, float v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               ::"r"(addr), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
}
#else
#define RM_ST_ASYNC 0
#endif
#endif

template <int MT, int RT, int KW, int NW, int RED, int MINB>
struct SmallCfg {
  static constexpr int THREADS = NW * 32;
  static constexpr int CH = KW / 32;
  static constexpr int KC = NW * KW;
  static constexpr int S = RM_K / KC;
  static constexpr int ROWS = 16 * RT;
  static constexpr int G = RM_N / ROWS;
  static constexpr int E = ROWS * 8 * MT;
  static constexpr int ES = E / S;
  static constexpr int GRID = G * S;
  static constexpr int PER = (E + THREADS - 1) / THREADS;
  static_assert(KW % 32 == 0 && RM_K % KC == 0, "K must split evenly");
  static_assert(E % S == 0, "reduce-scatter must split evenly");
  static_assert((RED != 0 && RED != 3) || S <= 16, "cluster size at most 16");
};

template <int MT, int RT, int KW, int NW, int RED, int MINB, int OPT>
__global__ void __launch_bounds__(NW * 32, MINB)
small_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ y,
             float* __restrict__ part, unsigned* __restrict__ sync, int M, long long sxm) {
  using C = SmallCfg<MT, RT, KW, NW, RED, MINB>;
#if !RM_SM90
  if constexpr (RED == 0 || RED == 3) {
    __trap();
    return;
  }
#elif !RM_ST_ASYNC
  if constexpr (RED == 3) {
    __trap();
    return;
  }
#endif
  __shared__ __align__(16) float red[NW * C::E];
  __shared__ __align__(16) float land[(RED == 0 || RED == 3) ? C::E : 1];
  __shared__ __align__(8) unsigned long long mbar;
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g4 = lane >> 2, t4 = lane & 3;
  const int s = blockIdx.x % C::S, grp = blockIdx.x / C::S;
#if RM_SM90
  if constexpr (RED == 0) cluster_arrive_relaxed();
  if constexpr (RED == 3) {
    if (tid == 0) mbar_init1(smem_u32(&mbar));
    __syncthreads();
    cluster_arrive_release();
  }
#endif
  const int kc0 = s * (NW * C::CH) + warp * C::CH;
  uint4 w[RT][C::CH][4];
  uint4 xv[MT][C::CH];
  auto load_w = [&]() {
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int c = 0; c < C::CH; ++c)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          w[rt][c][q] = ld_w(wp + ((static_cast<size_t>((grp * RT + rt) * RM_KCH + kc0 + c) * 4 + q) * 32 + lane));
  };
  auto load_x = [&]() {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int row = j * 8 + g4;
      const bool ok = row < M;
      const __nv_bfloat16* xr = x + (ok ? static_cast<long long>(row) * sxm : 0LL) + kc0 * 32 + t4 * 8;
#pragma unroll
      for (int c = 0; c < C::CH; ++c) xv[j][c] = ok ? ld_x(xr + c * 32) : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  load_w();
  load_x();
  float acc[RT][MT][4];
#pragma unroll
  for (int rt = 0; rt < RT; ++rt)
#pragma unroll
    for (int j = 0; j < MT; ++j) acc[rt][j][0] = acc[rt][j][1] = acc[rt][j][2] = acc[rt][j][3] = 0.0f;
#pragma unroll
  for (int c = 0; c < C::CH; ++c)
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int j = 0; j < MT; ++j) chunk_mma(acc[rt][j], w[rt][c], xv[j][c]);

  float* rw = red + warp * C::E;
#pragma unroll
  for (int rt = 0; rt < RT; ++rt)
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        rw[(8 * j + 2 * t4 + (i & 1)) * C::ROWS + rt * 16 + g4 + 8 * (i >> 1)] = acc[rt][j][i];
  __syncthreads();
  float v[C::PER];
#pragma unroll
  for (int p = 0; p < C::PER; ++p) {
    const int e = tid + p * C::THREADS;
    float a = 0.0f;
    if (e < C::E) {
#pragma unroll
      for (int w2 = 0; w2 < NW; ++w2) a += red[w2 * C::E + e];
    }
    v[p] = a;
  }
  auto store = [&](int e, float a) {
    const int mloc = e / C::ROWS, nloc = e - mloc * C::ROWS;
    if (mloc < M) y[static_cast<size_t>(mloc) * RM_N + grp * C::ROWS + nloc] = a;
  };
  if constexpr (RED == 3) {
#if RM_SM90 && RM_ST_ASYNC
    const uint32_t mb = smem_u32(&mbar);
    if (tid == 0) mbar_expect_tx(mb, C::S * C::ES * 4);
    cluster_wait_acquire();
    const uint32_t lbase = smem_u32(land);
#pragma unroll
    for (int p = 0; p < C::PER; ++p) {
      const int e = tid + p * C::THREADS;
      if (e < C::E) {
        const int owner = e / C::ES, el = e - owner * C::ES;
        st_async_f32(mapa_shared(lbase + (s * C::ES + el) * 4, owner), v[p], mapa_shared(mb, owner));
      }
    }
    mbar_wait_cluster(mb, 0);
    for (int el = tid; el < C::ES; el += C::THREADS) {
      float a = 0.0f;
#pragma unroll
      for (int r = 0; r < C::S; ++r) a += land[r * C::ES + el];
      store(s * C::ES + el, a);
    }
#endif
  } else if constexpr (RED == 0) {
#if RM_SM90
    cluster_wait_acquire();
    const uint32_t lbase = smem_u32(land);
#pragma unroll
    for (int p = 0; p < C::PER; ++p) {
      const int e = tid + p * C::THREADS;
      if (e < C::E) {
        const int owner = e / C::ES, el = e - owner * C::ES;
        st_cluster_f32(mapa_shared(lbase + (s * C::ES + el) * 4, owner), v[p]);
      }
    }
    cluster_arrive_release();
    cluster_wait_acquire();
    for (int el = tid; el < C::ES; el += C::THREADS) {
      float a = 0.0f;
#pragma unroll
      for (int r = 0; r < C::S; ++r) a += land[r * C::ES + el];
      store(s * C::ES + el, a);
    }
#endif
  }
}

}  // namespace rm

namespace sglang {

// One rm::small_kernel instance; M is at most 8 * MT.
template <int MT, int RT, int KW, int NW, int RED, int MINB>
inline void muse_spark_router_mma(tvm::ffi::TensorView wp, tvm::ffi::TensorView x, tvm::ffi::TensorView out) {
  using namespace host;
  using C = rm::SmallCfg<MT, RT, KW, NW, RED, MINB>;
  static_assert(RED == 0 || RED == 3, "only the cluster reductions are kept");
#if !((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
  static_assert(RED != 3, "the st.async reduction needs nvcc 12.1 or newer");
#endif

  SymbolicSize M = {"num_tokens"};
  SymbolicSize K = {"hidden_size"};
  SymbolicSize N = {"num_experts"};
  SymbolicSize W = {"packed_weight"};
  K.set_value(RM_K);
  N.set_value(RM_N);
  W.set_value(2 * RM_N * RM_K);
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({W}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(wp);
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
  const auto m = static_cast<int>(M.unwrap());
  RuntimeCheck(m >= 1 && m <= 8 * MT, "num_tokens must be in [1, ", 8 * MT, "]");

  constexpr auto kernel = rm::small_kernel<MT, RT, KW, NW, RED, MINB, 0>;
  [[maybe_unused]] static const bool configured = [kernel] {
    if constexpr (C::S > 8) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    return true;
  }();
  LaunchKernel(C::GRID, C::THREADS, device_.unwrap())
      .config({.cluster_dim = dim3(C::S, 1, 1)})(
          kernel,
          static_cast<const uint4*>(wp.data_ptr()),
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<float*>(out.data_ptr()),
          static_cast<float*>(nullptr),
          static_cast<unsigned*>(nullptr),
          m,
          static_cast<long long>(RM_K));
}

}  // namespace sglang
