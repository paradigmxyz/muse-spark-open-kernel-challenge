#include <sgl_kernel/tensor.h>
#include <sgl_kernel/impl/norm.cuh>
using tvm::ffi::TensorView;
namespace MS8_PC_NS {
using namespace sglang;
using namespace sglang::host;
constexpr int kWorld = 8, kThreads = 512, kDeadline = 120;
struct PeerBases {
  uint8_t* p[kWorld];
};
SGL_DEVICE void wait_eq(const uint32_t* p, uint32_t e) {
  spin_wait([&] {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v == e;
  }, kDeadline);
}
template <typename I, typename F>
SGL_DEVICE void grid_copy(const uint4* src, I vecs, F st) {
  copy16(src, vecs, I(blockIdx.x) * kThreads + I(threadIdx.x), I(gridDim.x) * kThreads, st);
}
__global__ void __launch_bounds__(kThreads) ag_kernel(const uint4* src, uint8_t* mc, int64_t byte_off, int64_t vecs) {
  mc_copy(src, mc + byte_off, vecs, int64_t(blockIdx.x) * kThreads + threadIdx.x, int64_t(gridDim.x) * kThreads);
}
constexpr int kRsChunk = 4096, kRsStages = 4, kRsSmem = kRsStages * kWorld * kRsChunk;
__global__ void __launch_bounds__(kRsChunk / 16) rs_kernel(uint4* dst, const __grid_constant__ PeerBases src,
                                                          int64_t row0, int64_t rows, int row_bytes) {
  extern __shared__ __align__(128) uint8_t stage[];
  __shared__ __align__(8) uint64_t bar[kRsStages];
  int per_row = row_bytes / kRsChunk, tid = threadIdx.x;
  int64_t items = rows * per_row, mine = items > blockIdx.x ? (items - 1 - blockIdx.x) / gridDim.x + 1 : 0;
  auto chunk = [&](int64_t k) {
    int64_t c = blockIdx.x + k * gridDim.x;
    return c / per_row * row_bytes + c % per_row * kRsChunk;
  };
  auto issue = [&](int64_t k) {
    uint32_t b = smem_u32(&bar[k % kRsStages]);
    mbar_arrive_expect_tx(b, kWorld * kRsChunk);
    for (int w = 0; w < kWorld; ++w)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                       smem_u32(stage + (k % kRsStages * kWorld + w) * kRsChunk)),
                   "l"(src.p[w] + row0 * row_bytes + chunk(k)), "r"(kRsChunk), "r"(b) : "memory");
  };
  if (tid == 0) {
    for (int s = 0; s < kRsStages; ++s) mbar_init(smem_u32(&bar[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async;" ::: "memory");
    for (int64_t k = 0; k < kRsStages && k < mine; ++k) issue(k);
  }
  __syncthreads();
  for (int64_t k = 0; k < mine; ++k) {
    int s = int(k % kRsStages);
    mbar_wait(smem_u32(&bar[s]), uint32_t(k / kRsStages) & 1u, kDeadline);
    float a[8] = {};
    for (int w = 0; w < kWorld; ++w) {
      uint4 v = ldv<uint4>(stage + (s * kWorld + w) * kRsChunk + tid * 16);
      uint32_t q[4] = {v.x, v.y, v.z, v.w};
      for (int i = 0; i < 4; ++i) {
        a[2 * i] += __uint_as_float(q[i] << 16);
        a[2 * i + 1] += __uint_as_float(q[i] & 0xffff0000u);
      }
    }
    uint32_t o[4];
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
      o[i] = ldv<uint32_t>(&h);
    }
    dst[chunk(k) / 16 + tid] = make_uint4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (tid == 0 && k + kRsStages < mine) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue(k + kRsStages);
    }
  }
  __threadfence_system();
}
__global__ void __launch_bounds__(32) barrier_kernel(uint32_t* flags_local, uint32_t* flags_mc, uint32_t* epoch,
                                                     int rank) {
  int lane = threadIdx.x;
  __shared__ uint32_t s_e;
  if (lane == 0) {
    s_e = *epoch + 1u;
    __threadfence_system();
    asm volatile("multimem.st.release.sys.global.b32 [%0], %1;" ::"l"(flags_mc + (s_e & 1u) * kWorld + rank), "r"(s_e)
                 : "memory");
  }
  __syncwarp();
  uint32_t e = s_e;
  if (lane < kWorld) wait_eq(flags_local + (e & 1u) * kWorld + lane, e);
  __syncwarp();
  if (lane == 0) *epoch = e;
}
__global__ void ce_bump_kernel(uint32_t* epoch) { *epoch = *epoch + 1u; }
__global__ void __launch_bounds__(kThreads) a2a_kernel(const uint4* src, const __grid_constant__ PeerBases dst,
                                                       int64_t vecs, int row_vecs, int rank, int slots) {
  for (int k = kWorld - slots; k < kWorld; ++k) {
    int q = (rank + k) % kWorld;
    uint4* d = reinterpret_cast<uint4*>(dst.p[q]) + (slots == kWorld ? rank : kWorld - 1 - k) * row_vecs;
    grid_copy(src + q * vecs, int(vecs),
              [&](int j, uint4 v) { d[int64_t(j / row_vecs) * slots * row_vecs + j % row_vecs] = v; });
  }
  __threadfence_system();
}
__global__ void __launch_bounds__(kThreads) push_kernel(const uint4* src, const __grid_constant__ PeerBases dst,
                                                        const __grid_constant__ PeerBases flag, const uint32_t* epoch,
                                                        uint32_t* count, int64_t vecs, int rank) {
  uint32_t e = *epoch;
  for (int k = 1; k < kWorld; ++k) {
    int p = (rank + k) % kWorld;
    grid_copy(src, vecs, [d = reinterpret_cast<uint4*>(dst.p[p])](int64_t i, uint4 v) { d[i] = v; });
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      if (atomicAdd(count + p, 1u) == e * gridDim.x - 1u) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flag.p[p]), "r"(e) : "memory");
      }
    }
  }
}
__global__ void ce_wait_kernel(const uint32_t* epoch, const uint32_t* flag) { wait_eq(flag, *epoch); }
// sum of two fp32 K-slices rounded to bf16, then stock's RMSNorm
constexpr int kPreN = 4096, kPreThreads = kPreN / 8;
__global__ void __launch_bounds__(kPreThreads) pre_norm_kernel(const float* part, const bf16_t* w, float eps,
                                                               bf16_t* out, int64_t rows) {
  using V = device::norm::StorageType<bf16_t, kPreN>;
  __shared__ float red[device::norm::kSmemBufferSize];
  const int64_t off = blockIdx.x * int64_t(kPreN) + threadIdx.x * 8;
  V x, wv;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float4 a = ldv<float4>(part + off + 4 * i), b = ldv<float4>(part + rows * kPreN + off + 4 * i);
    x[2 * i] = device::cast<bf16x2_t>(fp32x2_t{__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)});
    x[2 * i + 1] = device::cast<bf16x2_t>(fp32x2_t{__fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)});
  }
  wv.load(w + threadIdx.x * 8);
  device::norm::apply_norm_cta<kPreN>(x, wv, eps, red).store(out + off);
}
// peers, epochs, flags, rank checked at setup
inline bool bf16_aligned(TensorView x) { return x.is_contiguous() && x.dtype().bits == 16 && al16(x.data_ptr()); }
// part [2, rows, 4096] fp32, out [rows, 4096] bf16
inline void pre_norm(TensorView part, TensorView w, double eps, TensorView out) {
  LaunchKernel(out.size(0), kPreThreads, out.device())(pre_norm_kernel, dp<const float>(part), dp<const bf16_t>(w),
                                                       float(eps), dp<bf16_t>(out), out.size(0));
}
inline void all_gather(TensorView local, int64_t mc_base, int64_t row0, int64_t n, int64_t grid) {
  RuntimeCheck(local.dim() == 2 && local.size(1) == n && bf16_aligned(local) && n % 8 == 0, "all_gather: bad arguments");
  if (local.size(0) == 0) return;
  LaunchKernel(grid, kThreads, local.device())(ag_kernel, dp<const uint4>(local), Addr{mc_base}, row0 * n * 2,
                                               local.size(0) * n / 8);
}
inline void barrier(TensorView epoch, int64_t flags_local, int64_t flags_mc, int64_t rank) {
  LaunchKernel(1, 32, epoch.device())(barrier_kernel, Addr{flags_local}, Addr{flags_mc}, dp<uint32_t>(epoch),
                                      int(rank));
}
inline void reduce_scatter(TensorView out, TensorView bases, int64_t row0, int64_t n, int64_t grid) {
  RuntimeCheck(out.dim() == 2 && out.size(1) == n && bf16_aligned(out) && n * 2 % kRsChunk == 0,
               "out: [rows, n] bf16");
  if (out.size(0) == 0) return;
  set_dyn_smem(rs_kernel, kRsSmem);
  LaunchKernel(grid, kRsChunk / 16, out.device(), kRsSmem)(rs_kernel, dp<uint4>(out), *dp<const PeerBases>(bases),
                                                           row0, out.size(0), int(n * 2));
}
inline void push_rows(TensorView x, TensorView bases, int64_t off, TensorView flags, TensorView epoch,
                      TensorView count, int64_t rank, int64_t grid) {
  RuntimeCheck(bf16_aligned(x) && x.numel() % 8 == 0, "push_rows args");
  PeerBases f = *dp<const PeerBases>(flags), d = *dp<const PeerBases>(bases);
  for (int w = 0; w < kWorld; ++w) d.p[w] += off;
  LaunchKernel(int(grid), kThreads, x.device())(push_kernel, dp<const uint4>(x), d, f,
                                                dp<const uint32_t>(epoch), dp<uint32_t>(count),
                                                int64_t(x.numel() / 8), int(rank));
}
inline void a2a_rows(TensorView x, TensorView bases, int64_t rank, int64_t grid, int64_t slots) {
  RuntimeCheck(bf16_aligned(x) && x.dim() == 2 && x.size(1) % 8 == 0 && x.size(0) % kWorld == 0, "a2a_rows args");
  LaunchKernel(int(grid), kThreads, x.device())(a2a_kernel, dp<const uint4>(x), *dp<const PeerBases>(bases),
                                                int64_t(x.numel() / 8 / kWorld), int(x.size(1) / 8), int(rank),
                                                int(slots));
}
inline void ce_bump(TensorView epoch) {
  LaunchKernel(1, 1, epoch.device())(ce_bump_kernel, dp<uint32_t>(epoch));
}
inline void ce_wait(TensorView epoch, int64_t flag) {
  LaunchKernel(1, 1, epoch.device())(ce_wait_kernel, dp<const uint32_t>(epoch), Addr{flag});
}
}
