// Decode-sized BF16 projections on Hopper (SM90): out[M, N] = x[M, K] @ W[N, K]^T for M <= 32, on the weight as given
// (row-major, no repack; a row slice of a larger matrix works as is). Each CTA owns R = 8 NT weight rows over the
// whole K; a producer warp streams 64-wide K units of x (exactly M rows) and of those rows with 3-D TMA boxes (128B
// swizzle) into a ring, WSK consumer warps split each stage's units, run mma.m16n8k16 with x as A and W as B (ldmatrix
// from the swizzled row-major tile) and sum their fp32 partials in shared memory. Under PDL the first weight stages are
// issued before griddepcontrol.wait.
#pragma once

#include "../muse_spark/sm90_common.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace {
namespace skinny_bf16 {

#define SKB_DEVI __device__ __forceinline__

template <int NT, int WSK, int MT>
struct Geo {
  static constexpr int R = 8 * NT, TOKR = 16 * MT;
  static constexpr int XB = WSK * TOKR * 128, WB = WSK * R * 128, SST = XB + WB;  // one 64-k unit per warp per stage
  static constexpr int RED = WSK * TOKR * R * 4;
  static constexpr int NS0 = (200 * 1024 - RED) / SST;
  static constexpr int NSTAGE = NS0 > 7 ? 7 : (NS0 < 2 ? 2 : NS0);
  static constexpr int SMEM = 1024 + NSTAGE * SST + 16 * NSTAGE + 128 + RED;
  static_assert((R * 128) % 1024 == 0 && SMEM <= 227 * 1024, "skinny BF16 geometry");
};

SKB_DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
SKB_DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SKB_DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SKB_DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nSKB_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra SKB_W_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
SKB_DEVI void tma3(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
SKB_DEVI void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
SKB_DEVI void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// wmap: W as {64, N, K/64} (strides K*2, 128), box {64, R, WSK}; xmap: x as {64, M, K/64}, box {64, M, WSK}.
// out rows are ldo elements apart. pre: weight stages issued before griddepcontrol.wait (a no-op without PDL).
template <int NT, int WSK, int MT>
__global__ void __launch_bounds__((WSK + 1) * 32, 1)
skinny_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
              __nv_bfloat16* __restrict__ out, int M, int K, int ldo, int pre) {
  using G = Geo<NT, WSK, MT>;
  extern __shared__ unsigned char smem_raw[];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint32_t sraw = smem_u32(smem_raw), sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + G::NSTAGE * G::SST, empty0 = full0 + 8 * G::NSTAGE, zrow = full0 + 16 * G::NSTAGE;
  float* red = reinterpret_cast<float*>(gbase + G::NSTAGE * G::SST + 16 * G::NSTAGE + 128);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * G::R, nst = K / (WSK * 64);
  if (tid < 32) reinterpret_cast<float*>(gbase + G::NSTAGE * G::SST + 16 * G::NSTAGE)[tid] = 0.f;  // zero row
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int i = 0; i < G::NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, WSK);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == WSK) {
    if (lane == 0) {
      const uint32_t tx = (uint32_t)(WSK * M * 128 + G::WB);  // x is packed: exactly M rows per unit
      const int p = pre < G::NSTAGE ? (pre < nst ? pre : nst) : (G::NSTAGE < nst ? G::NSTAGE : nst);
      for (int s = 0; s < p; ++s) {  // weights do not depend on the previous kernel
        mbar_expect_tx(full0 + 8 * s, tx);
        tma3(sbase + s * G::SST + G::XB, &wmap, full0 + 8 * s, 0, n0, s * WSK);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int s = 0; s < p; ++s) tma3(sbase + s * G::SST, &xmap, full0 + 8 * s, 0, 0, s * WSK);
      for (int s = p; s < nst; ++s) {
        const int slot = s % G::NSTAGE;
        if (s >= G::NSTAGE) mbar_wait(empty0 + 8 * slot, ((s / G::NSTAGE) - 1) & 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the slot's ldmatrix reads before the refill
        const uint32_t dst = sbase + slot * G::SST, bar = full0 + 8 * slot;
        mbar_expect_tx(bar, tx);
        tma3(dst, &xmap, bar, 0, 0, s * WSK);
        tma3(dst + G::XB, &wmap, bar, 0, n0, s * WSK);
      }
    }
  } else {
    float acc[MT][NT][4] = {};
    // ldmatrix rows: x (A) token (lane & 7) + 8 ((lane >> 3) & 1), k chunk lane >> 4; W (B) row lane & 7, chunk lane >> 3.
    // A 128B-swizzled row r keeps 16-byte chunk c at c ^ (r & 7); x rows count from the stage start (packed units).
    const int xr = (lane & 7) + 8 * ((lane >> 3) & 1), xc = lane >> 4, wr = lane & 7, wc = lane >> 3;
    for (int s = 0; s < nst; ++s) {
      const int slot = s % G::NSTAGE;
      mbar_wait(full0 + 8 * slot, (s / G::NSTAGE) & 1);
      const uint32_t xt = sbase + slot * G::SST + warp * M * 128;
      const uint32_t wt = sbase + slot * G::SST + G::XB + warp * G::R * 128;
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int r = nt * 8 + wr;
          ldsm4(b[nt], wt + r * 128 + (((4 * kp + wc) ^ (r & 7)) << 4));
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            const int tr = mt * 16 + xr, gr = warp * M + tr;
            ldsm4(a, tr < M ? xt + tr * 128 + (((4 * kp + 2 * h + xc) ^ (gr & 7)) << 4) : zrow);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma16816(acc[mt][nt], a, b[nt][2 * h], b[nt][2 * h + 1]);
          }
        }
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty0 + 8 * slot) : "memory");
    }
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          red[(warp * G::TOKR + mt * 16 + g + 8 * (i >> 1)) * G::R + nt * 8 + 2 * t + (i & 1)] = acc[mt][nt][i];
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // out may be read by the previous kernel
  for (int i = tid; i < M * G::R; i += (WSK + 1) * 32) {
    const int tok = i / G::R, col = i - tok * G::R;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WSK; ++w) v += red[(w * G::TOKR + tok) * G::R + col];
    out[(size_t)tok * ldo + n0 + col] = __float2bfloat16_rn(v);
  }
}

}  // namespace skinny_bf16
}  // namespace

// ---------------------------------------------------------------------------------------------
// Host side (tvm-ffi)
// ---------------------------------------------------------------------------------------------
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <map>
#include <mutex>
#include <tuple>

namespace sglang {
namespace {

namespace skinny_bf16_host {

using tvm::ffi::TensorView;

// [rows, K] bf16 as {64, rows, K/64} with strides {K * 2, 128}: one box = `units` 64-wide K units of box_rows rows.
inline CUtensorMap map3(const void* p, int rows, int k, int box_rows, int units) {
  const cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(k / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)k * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)units};
  return encode_tensor_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims, strides, box,
                           CU_TENSOR_MAP_SWIZZLE_128B);
}

// One map per (weight pointer, rows, box): weights live for the whole run, encoded on first use.
inline const CUtensorMap& weight_map(const void* p, int n, int k, int box_rows, int units) {
  static std::mutex mutex;
  static std::map<std::tuple<const void*, int, int, int, int>, CUtensorMap> maps;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_tuple(p, n, k, box_rows, units);
  auto it = maps.find(key);
  if (it == maps.end()) it = maps.emplace(key, map3(p, n, k, box_rows, units)).first;
  return it->second;
}

template <int NT, int WSK, int MT>
inline void launch(const void* x, const void* w, void* out, int m, int n, int k, int ldo, int pre, DLDevice dev) {
  using G = skinny_bf16::Geo<NT, WSK, MT>;
  static std::once_flag attr_once;
  std::call_once(attr_once, [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(skinny_bf16::skinny_kernel<NT, WSK, MT>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
  });
  CHECK_HOST(n % G::R == 0 && k % (WSK * 64) == 0 && m <= G::TOKR) << "skinny BF16: config does not fit the shape";
  const CUtensorMap xmap = map3(x, m, k, m, WSK);
  host::LaunchKernel(n / G::R, (WSK + 1) * 32, dev, G::SMEM).enable_pdl(pre > 0)(
      skinny_bf16::skinny_kernel<NT, WSK, MT>, weight_map(w, n, k, G::R, WSK), xmap, static_cast<__nv_bfloat16*>(out),
      m, k, ldo, pre);
}

// The instantiated geometries (NT rows / 8, WSK warps, MT token groups of 16), indexed by `cfg`.
inline void dispatch(int cfg, const void* x, const void* w, void* out, int m, int n, int k, int ldo, int pre, DLDevice dev) {
  switch (cfg) {
    case 0: return launch<3, 4, 1>(x, w, out, m, n, k, ldo, pre, dev);  // 24 rows / CTA, 4 K warps, M <= 16
    case 1: return launch<3, 4, 2>(x, w, out, m, n, k, ldo, pre, dev);  // M <= 32
    case 2: return launch<1, 8, 1>(x, w, out, m, n, k, ldo, pre, dev);  // 8 rows / CTA, 8 K warps, M <= 16
    case 3: return launch<1, 8, 2>(x, w, out, m, n, k, ldo, pre, dev);  // M <= 32
    case 4: return launch<2, 8, 1>(x, w, out, m, n, k, ldo, pre, dev);  // 16 rows / CTA, 8 K warps, M <= 16
    case 5: return launch<2, 4, 2>(x, w, out, m, n, k, ldo, pre, dev);  // 16 rows / CTA, 4 K warps, M <= 32
    default: CHECK_HOST(false) << "skinny BF16: unknown config " << cfg;
  }
}

}  // namespace skinny_bf16_host

struct MuseSm90SkinnyBf16 {
  using TensorView = tvm::ffi::TensorView;

  /// \brief out[M, N] = x[M, K] @ w[N, K]^T in BF16 with FP32 accumulation, M <= 32 (<= 16 for an MT = 1 config).
  /// \param x bf16 [M, K] contiguous; \param w bf16 [N, K] contiguous rows (e.g. a row slice of a larger weight)
  /// \param out bf16 [M, N] with unit column stride and any row stride (e.g. a column slice of a gathered output)
  /// \param cfg geometry index (see dispatch); \param pre weight stages issued before the PDL wait (0: launch without PDL)
  static void run(TensorView x, TensorView w, TensorView out, int64_t cfg, int64_t pre) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"out_features"};
    auto K = SymbolicSize{"in_features"};
    auto LDO = SymbolicSize{"out_row_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_strides({LDO, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0)
        << "skinny BF16: operands must be 16 B aligned";
    const int m = (int)M.unwrap();
    const int ldo = m > 1 ? (int)LDO.unwrap() : (int)N.unwrap();
    skinny_bf16_host::dispatch((int)cfg, x.data_ptr(), w.data_ptr(), out.data_ptr(), m, (int)N.unwrap(), (int)K.unwrap(), ldo,
                               (int)pre, device.unwrap());
  }
};

}  // namespace
}  // namespace sglang
