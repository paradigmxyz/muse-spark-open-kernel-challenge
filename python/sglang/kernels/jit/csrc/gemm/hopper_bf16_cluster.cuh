#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace hopper_bf16_cluster {

// Derived from the audited kernel-autoresearch trial c0001 (November 13, 2026).
// One cluster computes 16 output columns for up to 8 rows. Each CTA owns a
// 2048-wide K slice; FP32 partials are combined through distributed shared memory.
__device__ __forceinline__ uint4 load_weight(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// x is the predecessor's output: a coherent load, which ptxas keeps behind the dependency wait.
__device__ __forceinline__ uint4 load_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void mma(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int K>
__global__ void __launch_bounds__(256, 1) kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, bf16_t* __restrict__ out, int m, int n) {
  constexpr int CL = K / 2048;
  __shared__ float red[8][128];
  __shared__ float part[128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  unsigned rank = 0;
  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int n0 = (blockIdx.x / CL) * 16;
  const int kb = rank * 2048 + warp * 256 + t * 8;
  const bf16_t* w0 = w + (n0 + g) * K + kb;
  const bf16_t* w1 = w0 + 8 * K;
  const bf16_t* xp = x + (g < m ? g : m - 1) * K + kb;
  const unsigned xm = g < m ? 0xffffffffu : 0u;
  uint4 a[8], b[8], xv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = load_weight(w0 + i * 32);
    b[i] = load_weight(w1 + i * 32);
  }
  // x is the predecessor's output; the weights are constant. Half of them land before the wait, during the
  // predecessor's tail, and the rest stream in with x after it (all of them before it would put x's latency on top
  // whenever the predecessor triggers late). ptxas hoists a bare griddepcontrol.wait above independent loads, so the
  // wait is predicated on that half's data; m >= 1, so it always runs.
  unsigned dep = static_cast<unsigned>(m);
#pragma unroll
  for (int i = 0; i < 4; ++i) dep |= a[i].x | b[i].x;
  if (dep != 0u) device::PDLWaitPrimary<true>();
#pragma unroll
  for (int i = 0; i < 8; ++i) xv[i] = load_x(xp + i * 32);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    mma(c, a[i].x, b[i].x, a[i].y, b[i].y, xv[i].x & xm, xv[i].y & xm);
    mma(c, a[i].z, b[i].z, a[i].w, b[i].w, xv[i].z & xm, xv[i].w & xm);
  }
  red[warp][g * 8 + 2 * t] = c[0];
  red[warp][g * 8 + 2 * t + 1] = c[1];
  red[warp][(g + 8) * 8 + 2 * t] = c[2];
  red[warp][(g + 8) * 8 + 2 * t + 1] = c[3];
  __syncthreads();
  // Every warp of this CTA has consumed x; dependents wait for `out` themselves.
  device::PDLTriggerSecondary<true>();
  if (tid < 128) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[i][tid];
    part[tid] = s;
  }
  if constexpr (CL == 1) {
    if (tid < 128 && (tid & 7) < m) out[(tid & 7) * n + n0 + (tid >> 3)] = device::cast<bf16_t>(part[tid]);
  } else {
    cluster_sync();
    if (tid < 128 && tid % CL == rank) {
      const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&part[tid]));
      float s = 0.f;
#pragma unroll
      for (int r = 0; r < CL; ++r) {
        unsigned peer;
        float v;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(addr), "r"(r));
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(peer) : "memory");
        s += v;
      }
      if ((tid & 7) < m) out[(tid & 7) * n + n0 + (tid >> 3)] = device::cast<bf16_t>(s);
    }
    // Peers must remain alive until every distributed shared-memory read finishes.
    cluster_sync();
  }
}

}  // namespace hopper_bf16_cluster

template <int K>
struct HopperBf16ClusterKernel {
  static_assert(K == 2048 || K == 4096 || K == 8192 || K == 16384);

  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
    using namespace host;
    auto m = SymbolicSize{"M"};
    auto n = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({m, K}).with_strides({K, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({n, K}).with_strides({K, 1}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({m, n}).with_strides({n, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int rows = m.unwrap(), cols = n.unwrap();
    RuntimeCheck(rows >= 1 && rows <= 8 && cols > 0 && cols <= 2048 && cols % 16 == 0,
                 "Clustered BF16 GEMM requires 1 <= M <= 8 and N <= 2048 divisible by 16");
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                 "Clustered BF16 GEMM inputs must be 16-byte aligned");
    constexpr int CL = K / 2048;
    auto launch = LaunchKernel((cols / 16) * CL, 256, device.unwrap());
    launch.config({.use_pdl = true});
    if constexpr (CL > 1) launch.config({.cluster_dim = dim3(CL, 1, 1)});
    launch(hopper_bf16_cluster::kernel<K>, static_cast<const bf16_t*>(x.data_ptr()),
           static_cast<const bf16_t*>(w.data_ptr()), static_cast<bf16_t*>(out.data_ptr()), rows, cols);
  }
};

}  // namespace sglang
