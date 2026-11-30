/// \file bf16_small_proj.cuh
/// \brief out[m, n] = x[m, k] . w[n, k] and FP32 hi + lo sums of a second weight for up to 32 BF16 rows on
/// SM90, both weights read once in one launch: BF16 operands, FP32 sums, one rounding, a fixed order, no
/// workspace. CTA (r, b) streams 16 * kW weight rows over K slice r of a cluster through a TMA ring; kKW warps
/// share a 16-row tile (mma.m16n8k16 costs a warp ~45 cycles: the kernel wants every warp of the GPU). Every
/// 64-wide K unit is a fresh chain added in FP32; then warps in order, then cluster ranks on rank 0 (DSMEM).
/// Row-band weight streaming as in the public muse_bf16_proj kernels of vjeux / alygg77 / adamleex
/// (Apache-2.0); no code and no re-packed weight copy is taken from them.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cuda.h>

#include <optional>

namespace sglang::small_proj {

using namespace device;

struct Params {
  bf16_t* out;  // [m, n0]
  float* out2;  // [m, n1 / 2]
  int64_t ldo, ldo2;
  uint32_t m, n0, n1, k, cl, stages;
};

template <bool kOnce>  // the weight is read once: mark it first to leave L2
SGL_DEVICE void tma_3d(uint32_t dst, const CUtensorMap* map, int32_t c1, int32_t c2, uint64_t* bar) {
  if constexpr (kOnce) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {0, %2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c1), "r"(c2), "r"(ptx::to_shared(bar)), "l"(pol)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0, %2, %3}], [%4];" ::"r"(
            dst), "l"(map), "r"(c1), "r"(c2), "r"(ptx::to_shared(bar))
        : "memory");
  }
}

SGL_DEVICE uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

SGL_DEVICE void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <uint32_t kW, uint32_t kKW, uint32_t kKU, uint32_t kNT, bool kUsePDL>
__global__ void __launch_bounds__((kW * kKW + 1) * 32, 1) small_proj_kernel(
    const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap wmap2,
    const __grid_constant__ CUtensorMap xmap, const Params p) {
  constexpr uint32_t kRows = kW * 16, kPitch = kKU * 128, kUPW = kKU / kKW;  // stage row bytes, K units per warp
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, tq = lane % 4;
  const uint32_t tile = warp / kKW, kw = warp % kKW;  // warp kW * kKW is the producer
  const uint32_t rank = blockIdx.x, kc = p.k / p.cl, steps = kc / (64 * kKU), b0 = (p.n0 + kRows - 1) / kRows;
  const bool second = blockIdx.y >= b0;
  const uint32_t row0 = (blockIdx.y - (second ? b0 : 0)) * kRows;
  const uint32_t wbytes = kRows * kPitch, sbytes = wbytes + p.m * kPitch, ring = ptx::to_shared(smem);
  const uint32_t pre = min(steps, p.stages);
  float* recv = reinterpret_cast<float*>(smem + p.stages * sbytes);  // rank 0: [cl - 1][kW][kNT][lane][4]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + p.stages * sbytes + (p.cl - 1) * kW * kNT * 512);
  uint64_t* empty = full + p.stages;
  const CUtensorMap* wm = second ? &wmap2 : &wmap;
  const int32_t u0 = rank * kc / 64;
  auto issue = [&](uint32_t it, bool w, bool x) {
    const uint32_t s = it % p.stages;
    if (w) ptx::mbar_arrive_expect_tx(&full[s], sbytes), tma_3d<true>(ring + s * sbytes, wm, u0 + it * kKU, row0, &full[s]);
    if (x) tma_3d<false>(ring + s * sbytes + wbytes, &xmap, u0 + it * kKU, 0, &full[s]);
  };
  if (threadIdx.x == 0) {
    for (uint32_t s = 0; s < p.stages; ++s) ptx::mbar_init(&full[s], 1), ptx::mbar_init(&empty[s], kW * kKW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    issue(0, true, false);  // the first weight stage does not wait for the previous kernel
  }
  __syncthreads();
  if (p.cl > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // DSMEM is written later

  float acc[kNT][4] = {};
  if (tile == kW && lane == 0) {
    // Producer. x comes from the previous kernel; a stage x is issued before later weight copies.
    PDLWaitPrimary<kUsePDL>();
    for (uint32_t it = 0; it < steps; ++it) {
      if (it >= pre) ptx::mbar_wait_parity(&empty[it % p.stages], (it / p.stages - 1) & 1u);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // after the consumers generic reads
      issue(it, it, true);
    }
  } else if (tile < kW) {
    // Lane (g, t) loads 16 bytes of w rows g, g + 8 at K offsets 8t, 32 + 8t of a 64-wide unit and x
    // at the same K (a dot product K order is free). x rows past m repeat row m - 1.
    const uint32_t ko = 16 * tq + kw * kUPW * 128, wo = (tile * 16 + g) * kPitch + ko;
    for (uint32_t it = 0; it < steps; ++it) {
      const uint32_t s = it % p.stages, base = ring + s * sbytes;
      ptx::mbar_wait_parity(&full[s], (it / p.stages) & 1u);
#pragma unroll
      for (uint32_t u = 0; u < kUPW; ++u) {
        const uint32_t wa = base + wo + u * 128;
        const uint4 w0 = lds128(wa), w1 = lds128(wa + 64), w2 = lds128(wa + 8 * kPitch), w3 = lds128(wa + 8 * kPitch + 64);
#pragma unroll
        for (uint32_t t = 0; t < kNT; ++t) {
          const uint32_t xo = base + wbytes + min(t * 8 + g, p.m - 1) * kPitch + ko + u * 128;
          const uint4 xa = lds128(xo), xb = lds128(xo + 64);
          float ch[4] = {};
          mma(ch, w0.x, w2.x, w0.y, w2.y, xa.x, xa.y);
          mma(ch, w0.z, w2.z, w0.w, w2.w, xa.z, xa.w);
          mma(ch, w1.x, w3.x, w1.y, w3.y, xb.x, xb.y);
          mma(ch, w1.z, w3.z, w1.w, w3.w, xb.z, xb.w);
          for (uint32_t c = 0; c < 4; ++c) acc[t][c] += ch[c];
        }
      }
      __syncwarp();
      if (lane == 0) ptx::mbar_arrive(&empty[s]);
    }
  }
  // No early trigger: a kernel behind a stream fork (the routing) starts at the trigger, not at our stores.
  PDLWaitPrimary<kUsePDL>();  // our stores must follow the previous kernel reads
  if constexpr (kKW > 1) {
    float* part = reinterpret_cast<float*>(smem);  // [kKW - 1][kW][kNT][lane][4] over the drained ring
    __syncthreads();
    if (tile < kW && kw)
#pragma unroll
      for (uint32_t t = 0; t < kNT; ++t)
        for (uint32_t c = 0; c < 4; ++c) part[(((kw - 1) * kW + tile) * kNT + t) * 128 + lane * 4 + c] = acc[t][c];
    __syncthreads();
    if (tile < kW && !kw)
      for (uint32_t q = 0; q + 1 < kKW; ++q)
#pragma unroll
        for (uint32_t t = 0; t < kNT; ++t)
          for (uint32_t c = 0; c < 4; ++c) acc[t][c] += part[((q * kW + tile) * kNT + t) * 128 + lane * 4 + c];
  }
  const bool owner = tile < kW && !kw;  // these warps hold the CTA sums
  if (p.cl > 1) {
    auto cluster = cooperative_groups::this_cluster();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (rank && owner) {
      float* dst = cluster.map_shared_rank(recv, 0) + ((rank - 1) * kW + tile) * kNT * 128 + lane * 4;
#pragma unroll
      for (uint32_t t = 0; t < kNT; ++t)
        for (uint32_t c = 0; c < 4; ++c) dst[t * 128 + c] = acc[t][c];
    }
    cluster.sync();
    if (rank) return;
    if (owner)
      for (uint32_t q = 0; q + 1 < p.cl; ++q)
#pragma unroll
        for (uint32_t t = 0; t < kNT; ++t)
          for (uint32_t c = 0; c < 4; ++c) acc[t][c] += recv[((q * kW + tile) * kNT + t) * 128 + lane * 4 + c];
  }
  if (!owner) return;
  const uint32_t tile0 = row0 + tile * 16;
#pragma unroll
  for (uint32_t t = 0; t < kNT; ++t)
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t tok = t * 8 + 2 * tq + (c & 1), r = tile0 + g + 8 * (c >> 1);
      if (tok >= p.m) continue;
      if (!second) {
        if (r < p.n0) p.out[tok * p.ldo + r] = __float2bfloat16_rn(acc[t][c]);
      } else if (c < 2 && tile0 < p.n1) {
        p.out2[tok * p.ldo2 + tile0 / 2 + g] = acc[t][c] + acc[t][c + 2];
      }
    }
}

// A [box_rows][kunits][64] box of a row-major matrix: each row's K run lands contiguously.
inline CUtensorMap make_map(void* base, uint64_t cols, uint64_t rows, uint64_t ld, uint32_t box_rows, uint32_t kunits) {
  CUtensorMap map{};
  uint64_t dim[3] = {64, cols / 64, rows}, stride[2] = {128, ld * 2};
  uint32_t box[3] = {64, kunits, box_rows}, one[3] = {1, 1, 1};
  host::RuntimeCheck(
      cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dim, stride, box, one,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
      "cuTensorMapEncodeTiled failed");
  return map;
}

template <uint32_t kW, uint32_t kKW, uint32_t kKU, uint32_t kNT, bool kUsePDL>
struct SmallProjKernel {
  static void run2(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView w2, tvm::ffi::TensorView out,
                   tvm::ffi::TensorView out2, int64_t cl, int64_t stages) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto M = SymbolicSize{"m"}, N = SymbolicSize{"n"}, N2 = SymbolicSize{"n2"}, E = SymbolicSize{"e"}, K = SymbolicSize{"k"}, LDX = SymbolicSize{"ldx"};
    TensorMatcher({M, K}).with_strides({LDX, 1}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({N, K}).with_strides({K, 1}).with_dtype<bf16_t>().with_device(dev).verify(w);
    TensorMatcher({N2, K}).with_strides({K, 1}).with_dtype<bf16_t>().with_device(dev).verify(w2);
    TensorMatcher({M, N}).with_strides({N, 1}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({M, E}).with_strides({E, 1}).with_dtype<float>().with_device(dev).verify(out2);
    const Params p{static_cast<bf16_t*>(out.data_ptr()), static_cast<float*>(out2.data_ptr()), N.unwrap(), E.unwrap(),
                   uint32_t(M.unwrap()), uint32_t(N.unwrap()), uint32_t(N2.unwrap()), uint32_t(K.unwrap()), uint32_t(cl),
                   uint32_t(stages)};
    constexpr uint32_t kRows = kW * 16;
    const uint32_t sbytes = (kRows + p.m) * kKU * 128, smem = p.stages * (sbytes + 16) + (p.cl - 1) * kW * kNT * 512;
    RuntimeCheck(p.m >= 1 && p.m <= kNT * 8 && p.n0 % kRows == 0 && p.n1 % 16 == 0 && p.n1 == 2 * E.unwrap(), "bad rows");
    RuntimeCheck(p.cl >= 1 && p.cl <= 4 && p.k % (p.cl * kKU * 64) == 0 && kKU % kKW == 0, "bad K split");
    RuntimeCheck(LDX.unwrap() % 8 == 0 && (uintptr_t(x.data_ptr()) | uintptr_t(w.data_ptr()) | uintptr_t(w2.data_ptr())) % 16 == 0, "unaligned");
    RuntimeCheck(p.stages >= 1 && smem <= 227 * 1024 && (kKW - 1) * kW * kNT * 512 <= p.stages * sbytes, "shared memory");
    auto kernel = small_proj_kernel<kW, kKW, kKU, kNT, kUsePDL>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    LaunchKernel(dim3(p.cl, (p.n0 + p.n1) / kRows), dim3((kW * kKW + 1) * 32), dev.unwrap(), smem)
        .config({.use_pdl = kUsePDL, .cluster_dim = p.cl > 1 ? std::optional<dim3>(dim3(p.cl, 1, 1)) : std::nullopt})(
            kernel, make_map(w.data_ptr(), p.k, p.n0, p.k, kRows, kKU), make_map(w2.data_ptr(), p.k, p.n1, p.k, kRows, kKU),
            make_map(x.data_ptr(), p.k, p.m, LDX.unwrap(), p.m, kKU), p);
  }
};

}  // namespace sglang::small_proj
