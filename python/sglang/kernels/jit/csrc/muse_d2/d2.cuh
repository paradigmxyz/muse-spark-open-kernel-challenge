#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdexcept>
namespace md2 {
#define MD2_DEVI __device__ __forceinline__
constexpr int SMEM_MAX = 227 * 1024, OLD = 72;
constexpr long long WATCHDOG_NS = 200000000LL;
struct Params {
  __nv_bfloat16* out;
  int* err;
  int m, ldo, stages, flags;
};
template <int N, int KC, int NS>
struct Cfg {
  static constexpr int WB = KC * 8192, SB = WB + N * KC * 128, OST = N * OLD * 2;
  static constexpr int SMEM = 1024 + NS * SB + OST + 256;
};
MD2_DEVI uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
MD2_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(c) : "memory"); }
MD2_DEVI void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(b)) : "memory"); }
MD2_DEVI void mbar_expect_tx(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(n) : "memory");
}
MD2_DEVI bool mbar_try(uint64_t* b, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(sa(b)), "r"(ph) : "memory");
  return ok != 0;
}
MD2_DEVI uint64_t gns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
MD2_DEVI void wait(uint64_t* b, uint32_t ph, int* ab, int* err) {
  if (mbar_try(b, ph)) return;
  const uint64_t t0 = gns();
  while (!mbar_try(b, ph)) {
    if (*reinterpret_cast<volatile int*>(ab)) return;
    if ((long long)(gns() - t0) > WATCHDOG_NS) { *reinterpret_cast<volatile int*>(ab) = 1; atomicExch(err, 1); return; }
  }
}
MD2_DEVI void tma3(uint32_t dst, const CUtensorMap* t, int c1, int c2, uint64_t* b) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(t)), "r"(0), "r"(c1), "r"(c2), "r"(sa(b)) : "memory");
}
MD2_DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int NJ> MD2_DEVI void fence_acc(float (&d)[NJ][4]) {
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(d[j][i]) :: "memory");
}
MD2_DEVI uint64_t desc_sw128(uint32_t s) { return (uint64_t)((s & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
template <int N> MD2_DEVI void wgmma_ss(float (&d)[N / 8][4], uint64_t a, uint64_t b);
template <> MD2_DEVI void wgmma_ss<8>(float (&d)[1][4], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
      : "l"(a), "l"(b), "r"(1));
}
template <> MD2_DEVI void wgmma_ss<16>(float (&d)[2][4], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
      : "l"(a), "l"(b), "r"(1));
}
template <> MD2_DEVI void wgmma_ss<32>(float (&d)[4][4], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
      : "l"(a), "l"(b), "r"(1));
}
template <> MD2_DEVI void wgmma_ss<64>(float (&d)[8][4], uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
        "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
        "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
        "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
      : "l"(a), "l"(b), "r"(1));
}
template <int N, int KC, int NS, int NA>
__global__ void __launch_bounds__(160, 1) d2_gemm(const __grid_constant__ Params p, const __grid_constant__ CUtensorMap tmw,
                                                  const __grid_constant__ CUtensorMap tmx) {
  using C = Cfg<N, KC, NS>;
  constexpr int NJ = N / 8;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (sa(smem_raw) & 1023u)) & 1023u);
  __nv_bfloat16* ost = reinterpret_cast<__nv_bfloat16*>(smem + NS * C::SB);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NS * C::SB + C::OST);
  uint64_t* empty = full + NS;
  int* abort_f = reinterpret_cast<int*>(empty + NS);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 64;
  const uint32_t ring = sa(smem);
  if (p.flags & 1) asm volatile("griddepcontrol.launch_dependents;" :::);
  const int pre = p.stages < NS ? p.stages : NS;
  if (warp == 4 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmw)) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmx)) : "memory");
    for (int i = 0; i < NS; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 4); }
    abort_f[0] = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < pre; ++i) {
      mbar_expect_tx(&full[i], C::SB);
      tma3(ring + i * C::SB, &tmw, row, i * KC, &full[i]);
    }
  }
  __syncthreads();
  if (warp == 4) {
    if (lane != 0) return;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < pre; ++i) tma3(ring + i * C::SB + C::WB, &tmx, 0, i * KC, &full[i]);
    for (int i = pre; i < p.stages; ++i) {
      const int slot = i % NS;
      wait(&empty[slot], ((i / NS) & 1) ^ 1, abort_f, p.err);
      mbar_expect_tx(&full[slot], C::SB);
      tma3(ring + slot * C::SB, &tmw, row, i * KC, &full[slot]);
      tma3(ring + slot * C::SB + C::WB, &tmx, 0, i * KC, &full[slot]);
    }
    return;
  }
  float acc[NA][NJ][4];
#pragma unroll
  for (int u = 0; u < NA; ++u)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[u][j][i] = 0.0f;
  int prev = -1;
  for (int s = 0; s < p.stages; ++s) {
    const int slot = s % NS;
    wait(&full[slot], (s / NS) & 1, abort_f, p.err);
    const uint32_t wb = ring + slot * C::SB, xb = wb + C::WB;
#pragma unroll
    for (int u = 0; u < NA; ++u) fence_acc<NJ>(acc[u]);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int c = 0; c < KC; ++c)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_ss<N>(acc[(c * 4 + kk) % NA], desc_sw128(wb + c * 8192 + kk * 32), desc_sw128(xb + c * N * 128 + kk * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int u = 0; u < NA; ++u) fence_acc<NJ>(acc[u]);
    if (prev >= 0 && lane == 0) mbar_arrive(&empty[prev]);
    prev = slot;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int u = 0; u < NA; ++u) fence_acc<NJ>(acc[u]);
#pragma unroll
  for (int u = 1; u < NA; ++u)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[0][j][i] += acc[u][j][i];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int tid = threadIdx.x, r0 = 16 * warp + (lane >> 2), tq = lane & 3;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c0 = 8 * j + 2 * tq;
    ost[c0 * OLD + r0] = __float2bfloat16_rn(acc[0][j][0]);
    ost[(c0 + 1) * OLD + r0] = __float2bfloat16_rn(acc[0][j][1]);
    ost[c0 * OLD + r0 + 8] = __float2bfloat16_rn(acc[0][j][2]);
    ost[(c0 + 1) * OLD + r0 + 8] = __float2bfloat16_rn(acc[0][j][3]);
  }
  bar_sync(1, 128);
  for (int v = tid; v < (p.m < N ? p.m : N) * 8; v += 128) {
    const int t = v >> 3, c = v & 7;
    *reinterpret_cast<uint4*>(p.out + (size_t)t * p.ldo + row + c * 8) = *reinterpret_cast<const uint4*>(ost + t * OLD + c * 8);
  }
}
typedef CUresult (*encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline encode_t encode_fn() {
  static encode_t f = nullptr;
  if (!f) {
    void* q = nullptr;
    cudaDriverEntryPointQueryResult r;
#if CUDART_VERSION >= 12050
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r);
#else
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &q, cudaEnableDefault, &r);
#endif
    if (q == nullptr) throw std::runtime_error("d2: cuTensorMapEncodeTiled not found");
    f = reinterpret_cast<encode_t>(q);
  }
  return f;
}
inline bool make_map(CUtensorMap* tm, const void* base, int rows, int k, int ld, int box_rows, int kc) {
  const cuuint32_t es[3] = {1, 1, 1}, box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)kc};
  const cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(k / 64)}, strides[2] = {(cuuint64_t)ld * 2, 128};
  return encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
template <int N, int KC, int NS, int NA>
inline int launch(const Params& p, const void* w, const void* x, int n, int k, int ldx, bool pdl, cudaStream_t st) {
  using C = Cfg<N, KC, NS>;
  static_assert(C::SMEM <= SMEM_MAX, "d2: stage ring too large");
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(d2_gemm<N, KC, NS, NA>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) return 2;
    attr = true;
  }
  CUtensorMap tw, tx;
  if (!make_map(&tw, w, n, k, k, 64, KC) || !make_map(&tx, x, p.m, k, ldx, N, KC)) return 3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(n / 64));
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, d2_gemm<N, KC, NS, NA>, p, tw, tx) == cudaSuccess ? 0 : 4;
}
#ifndef MD2_CONFIGS
#define MD2_CONFIGS(X) X(8, 2, 12, 4) X(16, 2, 11, 4) X(32, 4, 4, 4) X(64, 2, 6, 2)
#endif
inline int run(const void* w, const void* x, void* out, void* err, int m, int n, int k, int ldx, int N, int KC, int NS, int NA, int flags,
               bool pdl, cudaStream_t st) {
  if (m < 1 || m > N || n % 64 || k % (64 * KC) || ldx % 8) return 1;
  Params p;
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.err = reinterpret_cast<int*>(err);
  p.m = m;
  p.ldo = n;
  p.stages = k / (64 * KC);
  p.flags = flags;
#define MD2_CASE(nn, kc, ns, na) \
  if (N == nn && KC == kc && NS == ns && NA == na) return launch<nn, kc, ns, na>(p, w, x, n, k, ldx, pdl, st);
  MD2_CONFIGS(MD2_CASE)
#undef MD2_CASE
  return 5;
}
}
