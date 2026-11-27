
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/mbarrier.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <cute/arch/mma_sm90.hpp>

#include <cooperative_groups.h>

namespace sglang::decode_gemm {
using namespace device;
using namespace device::ptx;

template <int TN, int KG = 1>
struct Cfg {
  static constexpr int B = 8192 + TN * 128, S = 220 * 1024 / B / KG * KG, M = S * B + 1024;
};

template <int N, class B = cute::bfloat16_t>
using Atom = decltype(cute::SM90::GMMA::ss_op_selector<B, B, float, cute::Shape<cute::_64, cute::Int<N>, cute::_16>>());

struct Params {
  void *y, *y2;
  int m, kb, xr, t1;
  uint8_t* gp_mc;
  const uint32_t* gp_counter;
  uint32_t gp_half, gp_rank;
};

SGL_DEVICE uint64_t desc(uint32_t a) {
  return (a & 0x3FFFF) >> 4 | 1ull << 16 | 64ull << 32 | 1ull << 62;
}

template <class O, int... I>
SGL_DEVICE void gmma(uint64_t a, uint64_t b, float* d, std::integer_sequence<int, I...>) {
  O::fma(a, b, d[I]...);
}

template <int TN, int KG>
__global__ __launch_bounds__(KG * 128 + 128, 1) void decode_gemm_kernel(
    const __grid_constant__ CUtensorMap wm,
    const __grid_constant__ CUtensorMap xm,
    const __grid_constant__ Params p,
    const __grid_constant__ CUtensorMap wm2) {
  using C = Cfg<TN, KG>;
  extern __shared__ uint8_t raw[];
  __shared__ __align__(8) uint64_t full[C::S], empty[C::S];
  uint8_t* smem = (uint8_t*)(((uintptr_t)raw + 1023) & ~uintptr_t{1023});
  uint32_t base = __cvta_generic_to_shared(smem);
  bool hi = blockIdx.x >= p.t1;
  const CUtensorMap* w_map = hi ? &wm2 : &wm;
  int tid = threadIdx.x, wg = tid / 128, ns = gridDim.y, sp = blockIdx.y, r0 = (blockIdx.x - hi * p.t1) * 64;
  int kb0 = sp * p.kb / ns, steps = (sp + 1) * p.kb / ns - kb0;
  auto at = [&](int s) { return base + s * C::B; };
  uint32_t tx = 8192 + p.xr * 128;

  if (tid == 0) {
    for (int s = 0; s < C::S; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == KG * 128 || tid == KG * 128 + 32) {  // producers: w ahead of the PDL wait, then x
    bool w = tid == KG * 128;
    asm volatile("prefetch.tensormap [%0];" ::"l"(w ? w_map : &xm) : "memory");
    if (!w) PDLWaitPrimary<true>();
    for (int j = 0; j < steps; ++j) {
      int s = j % C::S;
      if (j >= C::S) mbar_wait_parity(&empty[s], (j / C::S - 1) & 1);
      // x may land before w's expect_tx: the pending arrival keeps the phase open.
      if (w) mbar_arrive_expect_tx(&full[s], tx);
      asm volatile(
          "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
          "[%4];" ::"r"(at(s) + (w ? 0 : 8192)),
          "l"(w ? w_map : &xm),
          "r"((kb0 + j) * 64),
          "r"(w ? r0 : 0),
          "r"(to_shared(&full[s]))
          : "memory");
    }
  }
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  float acc[TN / 2];
  auto fence = [&] {
#pragma unroll
    for (int i = 0; i < TN / 2; ++i)
      cute::warpgroup_fence_operand(acc[i]);
  };
  if (wg < KG) {
#pragma unroll
    for (int i = 0; i < TN / 2; ++i)
      acc[i] = 0.0f;
    for (int j = wg; j < steps; j += KG) {
      int s = j % C::S;
      mbar_wait_parity(&full[s], (j / C::S) & 1);
      fence();
      cute::warpgroup_arrive();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        gmma<Atom<TN>>(
            desc(at(s) + kk * 32), desc(at(s) + 8192 + kk * 32), acc, std::make_integer_sequence<int, TN / 2>{});
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<1>();
      fence();
      if (j >= KG && j - KG + C::S < steps && tid % 128 == 0) mbar_arrive(&empty[(j - KG) % C::S]);
    }
    cute::warpgroup_wait<0>();
    fence();
  }
  __syncthreads();
  float* part = (float*)smem;
  if (wg < KG) {
#pragma unroll
    for (int i = 0; i < TN / 2; ++i)
      part[(wg * TN + i / 4 * 8 + tid % 4 * 2 + i % 2) * 68 + tid / 32 % 4 * 16 + tid % 32 / 4 + (i & 2) * 4] = acc[i];
  }
  auto cl = cooperative_groups::this_cluster();
  cl.sync();
  int per = (p.m + ns - 1) / ns, t0 = sp * per, n = (min(p.m, t0 + per) - t0) * 16, ldy = p.t1 * 64;
  // every counter of the plane holds the same phase between push-plane ops (the gather after this GEMM waits on it)
  const uint32_t gp_half = p.gp_mc ? (*p.gp_counter & 1) * p.gp_half : 0;
  for (int q = tid; q < n; q += KG * 128 + 128) {
    int t = t0 + q / 16, r = q % 16 * 4;
    float4 sum{};
    for (int s = 0; s < ns; ++s)
      for (int g = 0; g < KG; ++g) {
        float4 v = *(float4*)&cl.map_shared_rank(part, s)[(g * TN + t) * 68 + r];
        sum.x += v.x, sum.y += v.y, sum.z += v.z, sum.w += v.w;
      }
    bf16_t* out = (bf16_t*)p.y + t * ldy + r0 + r;
    if (hi) {
      *(float4*)((float*)p.y2 + t * ldy + r0 + r) = sum;
    } else {
      __nv_bfloat162 h[2] = {__floats2bfloat162_rn(sum.x, sum.y), __floats2bfloat162_rn(sum.z, sum.w)};
      *(uint2*)out = *(uint2*)h;
      if (p.gp_mc) {
        uint32_t v[2] = {*(uint32_t*)&h[0], *(uint32_t*)&h[1]};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if ((v[j] & 0xffffu) == 0) v[j] |= 0x8000u;
          if ((v[j] >> 16) == 0) v[j] |= 0x80000000u;
        }
        uint8_t* dst = p.gp_mc + gp_half + ((uint32_t(p.gp_rank) * p.m + t) * ldy + r0 + r) * sizeof(bf16_t);
        asm volatile("multimem.st.weak.global.v2.f32 [%0], {%1, %2};" ::"l"(dst),
                     "f"(__uint_as_float(v[0])),
                     "f"(__uint_as_float(v[1]))
                     : "memory");
      }
    }
  }
  cl.sync();
}

}  // namespace sglang::decode_gemm

namespace sglang {

struct DecodeGemmSm90 {
  using TV = tvm::ffi::TensorView;
  using Ref = tvm::ffi::Optional<host::distributed::CommunicatorRef>;
  template <int V>
  using Int = std::integral_constant<int, V>;
  static CUtensorMap map(TV t, int64_t rows, int64_t cols, uint32_t box) {
    CUtensorMap m{};
    const cuuint64_t dims[2] = {cuuint64_t(cols), cuuint64_t(rows)}, strides[1] = {cuuint64_t(t.stride(0) * 2)};
    const cuuint32_t boxes[2] = {64, box}, unit[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        &m,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        t.data_ptr(),
        dims,
        strides,
        boxes,
        unit,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(res == CUDA_SUCCESS, "TMA map ", int(res));
    return m;
  }

  static void run(TV x, TV w, TV y, TV w2, TV y2, int64_t ns, int64_t kg, Ref ref) {
    const int64_t m = x.size(0), n = w.size(0), k = x.size(1);
    const bool pair = w2.data_ptr() != w.data_ptr();
    const auto wm = map(w, n, k, 64), wm2 = pair ? map(w2, n, k, 64) : wm;
    auto p = decode_gemm::Params{y.data_ptr(), y2.data_ptr(), int(m), int(k / 64), 0, int(n / 64)};
    if (ref.has_value()) {
      const auto& push = ref.value().get()->get_push_obj();
      host::RuntimeCheck(push.mc_workspace && m * n * push.world_size * 2 <= push.slot_bytes, "push slot");
      p.gp_mc = push.mc_workspace, p.gp_counter = (const uint32_t*)push.counter;
      p.gp_half = push.slot_bytes * push.world_size, p.gp_rank = push.rank;
    }
    const auto go = [&](auto tile, auto groups) {
      constexpr int TN = decltype(tile)::value, KG = decltype(groups)::value, smem = decode_gemm::Cfg<TN, KG>::M;
      constexpr auto kernel = decode_gemm::decode_gemm_kernel<TN, KG>;
      static const bool once = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == 0;
      host::RuntimeCheck(once, "smem");
      p.xr = (p.m + 7) / 8 * 8 < TN ? (p.m + 7) / 8 * 8 : TN;
      host::LaunchKernel(dim3((n << pair) / 64, ns), KG * 128 + 128, x.device(), smem)
          .config({.use_pdl = true, .cluster_dim = dim3(1, ns, 1)})(kernel, wm, map(x, m, k, p.xr), p, wm2);
    };
    if (kg == 2 && m <= 64)  // two k groups: 32 / 64-row tiles only
      return m <= 32 ? go(Int<32>{}, Int<2>{}) : go(Int<64>{}, Int<2>{});
    [&]<int... T>(std::integer_sequence<int, T...>) {
      ((m <= T && (go(Int<T>{}, Int<1>{}), true)) || ...);
    }(std::integer_sequence<int, 32, 64, 128, 192, 256>{});
  }
};

}  // namespace sglang
