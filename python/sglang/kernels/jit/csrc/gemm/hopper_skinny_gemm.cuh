#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cuda.h>
#include <cstdint>

namespace sglang {

using namespace device;

// out[m, n] = x[m, K] @ w[n, K]^T, bf16, m <= 64, SM90, streamed like moe/muse_spark_w4a16_moe.cuh: warp 8 fills a ring
// with tensor-map boxes (8 / kR lines of 64 K x 16 kR rows of w, + x), the first w boxes before the PDL wait; warps 0-7
// mma.sync (FP32 accumulation). A cluster of kS CTAs splits K; partials sum in a fixed order (DSMEM).
template <int kMT, int kR, int kS, int kNS, bool kUsePDL>
__global__ void __launch_bounds__(288) hopper_skinny_gemm_kernel(
    const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap, bf16_t* out, int m, int n,
    int nk) {
  constexpr int kKB = 8 / kR, kWB = 16384, kST = kWB + kMT * kKB * 128;
  static_assert(kNS * kST >= 512 * kMT);
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = __cvta_generic_to_shared(smem_raw), ring = (raw + 1023) & ~1023u;  // 128B swizzle: 1 KB aligned
  float* red = reinterpret_cast<float*>(smem_raw + (ring - raw));  // [warp][token][16 rows], over the drained ring
  const uint32_t full = ring + kNS * kST, empty = full + 8 * kNS;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, s = blockIdx.y, n0 = blockIdx.x * 16 * kR;
  const int s0 = s * (nk / kKB) / kS, cnt = (s + 1) * (nk / kKB) / kS - s0;
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];" ::"l"(&wmap), "l"(&xmap));
    for (int i = 0; i < kNS; ++i)
      asm volatile("mbarrier.init.shared.b64 [%0], 1;\n mbarrier.init.shared.b64 [%1], 8;" ::"r"(full + 8 * i),
                   "r"(empty + 8 * i));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto wait = [](uint32_t bar, int ph) {
    asm volatile("{.reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra W_%=;}" ::"r"(bar), "r"(ph) : "memory");
  };
  if (warp == 8) {
    auto load = [&](int i, bool w) {
      const uint32_t sl = i % kNS, bar = full + 8 * sl;
      if (w) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "n"(kST) : "memory");
      asm volatile(
          "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
          " [%0], [%1, {0, %2, %3}], [%4], %5;" ::"r"(ring + sl * kST + (w ? 0 : kWB)),
          "l"(w ? &wmap : &xmap), "r"(w ? n0 : 0), "r"((s0 + i) * kKB), "r"(bar),
          "l"(w ? 0x12F0000000000000ull : 0x1000000000000000ull)  // evict-first weights
          : "memory");
    };
    for (int i = 0; lane == 0 && i < min(kNS, cnt); ++i) load(i, true);
    PDLWaitPrimary<kUsePDL>();
    for (int i = 0; lane == 0 && i < cnt; ++i) {
      if (i >= kNS) wait(empty + 8 * (i % kNS), (i / kNS - 1) & 1), load(i, true);
      load(i, false);
    }
  } else {  // no PDL wait: out is written after a barrier behind warp 8's
    auto ldsm = [](uint32_t (&r)[4], uint32_t a) {
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                   : "r"(a));
    };
    const int kw = warp / kR, al = kw * 16 * kR + warp % kR * 16 + (lane & 7) + (lane & 8);
    float acc[kMT / 8][4] = {};
    for (int i = 0; i < cnt; ++i) {
      const uint32_t ws = ring + i % kNS * kST;
      wait(full + 8 * (i % kNS), i / kNS & 1);
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t a[2][4], b[4];
        for (int h = 0; h < 2; ++h) ldsm(a[h], ws + al * 128 + ((4 * kp + 2 * h + lane / 16 ^ al & 7) << 4));
#pragma unroll
        for (int nt = 0; nt < kMT / 8; ++nt) {
          const int xl = kw * kMT + nt * 8 + (lane & 7);
          ldsm(b, ws + kWB + xl * 128 + ((4 * kp + lane / 8 ^ xl & 7) << 4));
          for (int h = 0; h < 2; ++h)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(a[h][0]), "r"(a[h][1]), "r"(a[h][2]), "r"(a[h][3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
        }
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(empty + 8 * (i % kNS)) : "memory");
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");  // every consumer is done with the ring
    for (int nt = 0; nt < kMT / 8; ++nt)
      for (int i = 0; i < 4; ++i)
        red[(warp * kMT + nt * 8 + lane % 4 * 2 + i % 2) * 16 + lane / 4 + i / 2 * 8] = acc[nt][i];
  }
  PDLTriggerSecondary<kUsePDL>();
  namespace cg = cooperative_groups;
  if constexpr (kS > 1) cg::this_cluster().sync();
  else __syncthreads();
  for (int e = s * 288 + threadIdx.x; e < 16 * kR * m; e += kS * 288) {
    const int tok = e / (16 * kR), rl = e % (16 * kR);
    float sum = 0.0f;
    for (int q = 0; q < kS; ++q) {
      const float* rq = red;
      if constexpr (kS > 1) rq = cg::this_cluster().map_shared_rank(red, q);
      for (int i = 0; i < kKB; ++i) sum += rq[((i * kR + rl / 16) * kMT + tok) * 16 + rl % 16];
    }
    out[tok * int64_t(n) + n0 + rl] = cast<bf16_t>(sum);
  }
  if constexpr (kS > 1) cg::this_cluster().sync();
}

template <int kMT, int kR, int kS, int kNS, bool kUsePDL>
struct HopperSkinnyGemm {
  static constexpr int kSmem = 1024 + kNS * (16384 + kMT * 1024 / kR + 16);

  static CUtensorMap map(const void* p, int64_t rows, int64_t k, int64_t ld, uint32_t box_rows) {
    CUtensorMap m;
    const cuuint64_t dim[3] = {64, cuuint64_t(rows), cuuint64_t(k / 64)}, stride[2] = {cuuint64_t(ld * 2), 128};
    const cuuint32_t box[3] = {64, box_rows, 8 / kR}, es[3] = {1, 1, 1};
    host::RuntimeCheck(!cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dim,
        stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled failed");
    return m;
  }

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    auto kernel = hopper_skinny_gemm_kernel<kMT, kR, kS, kNS, kUsePDL>;
    static const auto once = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    host::RuntimeDeviceCheck(once);
    const int m = x.size(0), n = w.size(0), k = w.size(1);
    host::LaunchKernel(dim3(n / (16 * kR), kS), 288, x.device(), kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = kS > 1 ? std::optional<dim3>(dim3(1, kS, 1)) : std::nullopt})(
            kernel, map(w.data_ptr(), n, k, k, 16 * kR), map(x.data_ptr(), m, k, x.stride(0), kMT),
            static_cast<bf16_t*>(out.data_ptr()), m, n, k / 64);
  }
};

}  // namespace sglang
