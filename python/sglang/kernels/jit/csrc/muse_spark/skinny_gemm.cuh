/**
 * \brief Weight-streaming projections for small token counts on SM90 (MuseSpark dense projections).
 *
 * kMode 0 (BF16):   out[M, N] bf16 = x[M, K] bf16 @ w[N, K]^T, FP32 accumulation, one bf16 rounding of the
 *                   FP32 sum (the rounding point of cuBLAS).
 * kMode 1 (TF32):   out[M, N] fp32 = tf32(x) @ tf32(w)^T: both operands rounded to TF32 (nearest even, as
 *                   cuBLAS rounds them with TF32 matmuls allowed), FP32 accumulation.
 * kMode 2 (SPLIT2): out[M, N] fp32 = (x @ hi^T) + (x @ lo^T) for bf16 x and the bf16 hi/lo split of an FP32
 *                   weight: each product summed in FP32 on its own, then one FP32 add (stock's rounding).
 *
 * The weight is the operand that matters (M <= 32): each warp owns 16 weight rows (mode 2: 8 rows of hi in
 * the upper half of the tile, the same 8 rows of lo in the lower half) and streams them from global memory
 * straight into mma.sync A fragments. The K order inside each fragment is permuted so a thread's fragment
 * is one contiguous 16-byte load; the tokens use the same permutation (a dot product does not depend on
 * the order of its terms). The CTA's [M, kb] slice of x is staged in shared memory once. Weight loads for
 * the first two stages are issued before the PDL wait. K is split over gridDim.y CTAs; FP32 partials go to
 * a workspace and the last CTA of each row block (an atomic ticket that this CTA resets, so CUDA graphs
 * can replay) sums them in a fixed order: the result is deterministic.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {
namespace skinny {

template <int kMode, int kWarps>
struct Traits {
  static constexpr int kThreads = kWarps * 32;
  static constexpr bool kTf32 = kMode == 1;
  static constexpr int kBytes = kTf32 ? 4 : 2;              // weight / x element size
  static constexpr int kVecK = 16 / kBytes;                 // K per 16-byte vector
  static constexpr int kRowsPerWarp = kMode == 2 ? 8 : 16;  // output rows per warp
  static constexpr int kRowsPerCta = kWarps * kRowsPerWarp;
  static constexpr bool kOutF32 = kMode != 0;
  static constexpr int kPartCols = kMode == 2 ? 2 : 1;  // partial planes per output column (hi, lo)
};

struct Params {
  const void* __restrict__ w;      // [N, K]
  const void* __restrict__ w2;     // [N, K], mode 2 only (lo)
  const void* __restrict__ x;      // [M, K]
  void* __restrict__ out;          // [M, N]
  float* __restrict__ partials;    // [nsplit, M, planes * N]
  unsigned* __restrict__ tickets;  // [N / rows per CTA]
  int m, n, k, kb;
};

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t tf32_rn(uint32_t bits) {
  uint32_t r;
  asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(r) : "f"(__uint_as_float(bits)));
  return r;
}

// A 16-byte weight vector from tile rows g and g+8 and a 16-byte x vector of token row g cover 32 (bf16)
// or 16 (fp32) K: two mma steps. Fragment slots (2t, 2t+1, 2t+8, 2t+9) / (t, t+4) hold elements 0-3 / 0-1
// of the thread's vectors in the first step and elements 4-7 / 2-3 in the second.
template <bool kTf32>
__device__ __forceinline__ void mma_vec(float* c, uint4 wa, uint4 wb, uint4 xb) {
  if constexpr (kTf32) {
    mma_tf32(c, tf32_rn(wa.x), tf32_rn(wb.x), tf32_rn(wa.y), tf32_rn(wb.y), tf32_rn(xb.x), tf32_rn(xb.y));
    mma_tf32(c, tf32_rn(wa.z), tf32_rn(wb.z), tf32_rn(wa.w), tf32_rn(wb.w), tf32_rn(xb.z), tf32_rn(xb.w));
  } else {
    mma_bf16(c, wa.x, wb.x, wa.y, wb.y, xb.x, xb.y);
    mma_bf16(c, wa.z, wb.z, wa.w, wb.w, xb.z, xb.w);
  }
}

// kGroups: tokens in groups of 8 (M <= 8 * kGroups). kVecs: 16-byte vectors per row per stage.
template <int kMode, int kWarps, int kGroups, int kVecs, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32) skinny_kernel(const __grid_constant__ Params p) {
  using Tr = Traits<kMode, kWarps>;
  constexpr int kThreads = Tr::kThreads;
  constexpr int kStageK = 4 * Tr::kVecK * kVecs;  // K per stage: 4 threads x vec x kVecs
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int row0 = blockIdx.x * Tr::kRowsPerCta + warp * Tr::kRowsPerWarp;  // first output row of the warp
  const int k0 = blockIdx.y * p.kb;
  const int nstage = p.kb / kStageK;
  const int xstride = p.kb * Tr::kBytes + 16;  // bytes; the pad spreads token rows over banks
  const size_t rowbytes = (size_t)p.k * Tr::kBytes;

  const uint8_t* wr0 = static_cast<const uint8_t*>(p.w) + (row0 + g) * rowbytes;
  const uint8_t* wr1 = kMode == 2 ? static_cast<const uint8_t*>(p.w2) + (row0 + g) * rowbytes  // lo, same row
                                  : wr0 + 8 * rowbytes;
  wr0 += (size_t)k0 * Tr::kBytes + t * 16;
  wr1 += (size_t)k0 * Tr::kBytes + t * 16;

  uint4 wa[2][kVecs], wb[2][kVecs];
  auto load_w = [&](int buf, int s) {
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      const size_t off = ((size_t)s * kStageK + v * 4 * Tr::kVecK) * Tr::kBytes;
      wa[buf][v] = ldg_stream(wr0 + off);
      wb[buf][v] = ldg_stream(wr1 + off);
    }
  };
  load_w(0, 0);
  if (nstage > 1) load_w(1, 1);

  device::PDLWaitPrimary<kUsePDL>();

  // x slice [m][kb] -> shared memory with cp.async (every copy in flight at once), rows m.. zero
  {
    const uint8_t* xg = static_cast<const uint8_t*>(p.x) + (size_t)k0 * Tr::kBytes;
    const int vec_per_row = p.kb * Tr::kBytes / 16;
    const int total = kGroups * 8 * vec_per_row;
    for (int i = threadIdx.x; i < total; i += kThreads) {
      const int r = i / vec_per_row, c = i - r * vec_per_row;
      uint8_t* dst = smem + r * xstride + c * 16;
      if (r < p.m) {
        const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sdst), "l"(xg + (size_t)r * rowbytes + c * 16));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
  }
  __syncthreads();

  float acc[kGroups][4];
#pragma unroll
  for (int gi = 0; gi < kGroups; ++gi)
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[gi][q] = 0.f;

  auto compute = [&](int buf, int s) {
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      const int kk = (s * kStageK + v * 4 * Tr::kVecK) * Tr::kBytes + t * 16;
#pragma unroll
      for (int gi = 0; gi < kGroups; ++gi) {
        const uint4 xb = *reinterpret_cast<const uint4*>(smem + (gi * 8 + g) * xstride + kk);
        mma_vec<Tr::kTf32>(acc[gi], wa[buf][v], wb[buf][v], xb);
      }
    }
  };
  for (int s = 0; s < nstage; s += 2) {
    compute(0, s);
    if (s + 2 < nstage) load_w(0, s + 2);
    if (s + 1 < nstage) {
      compute(1, s + 1);
      if (s + 3 < nstage) load_w(1, s + 3);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();

  // Accumulators: c0 = (tile row g, token 2t), c1 = (g, 2t+1), c2/c3 = tile row g+8.
  // Modes 0/1: tile rows are output rows row0+g and row0+g+8. Mode 2: both are output row row0+g (hi, lo).
  const int nsplit = gridDim.y;
  auto store = [&](int tok, int row, float v) {
    if constexpr (Tr::kOutF32) {
      static_cast<float*>(p.out)[(size_t)tok * p.n + row] = v;
    } else {
      static_cast<__nv_bfloat16*>(p.out)[(size_t)tok * p.n + row] = __float2bfloat16_rn(v);
    }
  };
  if (nsplit == 1) {
#pragma unroll
    for (int gi = 0; gi < kGroups; ++gi)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int tok = gi * 8 + 2 * t + q;
        if (tok >= p.m) continue;
        if constexpr (kMode == 2) {
          store(tok, row0 + g, acc[gi][q] + acc[gi][q + 2]);
        } else {
          store(tok, row0 + g, acc[gi][q]);
          store(tok, row0 + g + 8, acc[gi][q + 2]);
        }
      }
    return;
  }
  const int pcols = Tr::kPartCols * p.n;  // partial row width: mode 2 keeps hi in [0, n) and lo in [n, 2n)
  float* part = p.partials + (size_t)blockIdx.y * p.m * pcols;
#pragma unroll
  for (int gi = 0; gi < kGroups; ++gi)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int tok = gi * 8 + 2 * t + (q & 1);
      if (tok >= p.m) continue;
      const int col = kMode == 2 ? row0 + g + (q >= 2 ? p.n : 0) : row0 + g + (q >= 2 ? 8 : 0);
      __stcg(part + (size_t)tok * pcols + col, acc[gi][q]);
    }
  __threadfence();
  __syncthreads();
  __shared__ unsigned last;
  if (threadIdx.x == 0) {
    const unsigned prev = atomicAdd(p.tickets + blockIdx.x, 1u);
    last = (prev == (unsigned)nsplit - 1);
    if (last) p.tickets[blockIdx.x] = 0;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();

  // Fixed summation order over the splits; four consecutive output rows per item; each thread issues its
  // item's split loads in batches of 8 before adding them in order.
  const int r0 = blockIdx.x * Tr::kRowsPerCta;
  constexpr int kQuads = Tr::kRowsPerCta / 4;
  const size_t step = (size_t)p.m * pcols / 4;
  auto sum_splits = [&](const float4* src) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int sp0 = 0; sp0 < nsplit; sp0 += 8) {
      float4 v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (sp0 + j < nsplit) v[j] = __ldcg(src + (size_t)(sp0 + j) * step);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (sp0 + j < nsplit) {
          s.x += v[j].x;
          s.y += v[j].y;
          s.z += v[j].z;
          s.w += v[j].w;
        }
    }
    return s;
  };
  for (int i = threadIdx.x; i < p.m * kQuads; i += kThreads) {
    const int tok = i / kQuads, row = r0 + 4 * (i - tok * kQuads);
    const float* base = p.partials + (size_t)tok * pcols + row;
    float4 s = sum_splits(reinterpret_cast<const float4*>(base));
    if constexpr (kMode == 2) {
      const float4 lo = sum_splits(reinterpret_cast<const float4*>(base + p.n));
      s = make_float4(s.x + lo.x, s.y + lo.y, s.z + lo.z, s.w + lo.w);
    }
    if constexpr (Tr::kOutF32) {
      *reinterpret_cast<float4*>(static_cast<float*>(p.out) + (size_t)tok * p.n + row) = s;
    } else {
      __nv_bfloat162* dst =
          reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(p.out) + (size_t)tok * p.n + row);
      dst[0] = __floats2bfloat162_rn(s.x, s.y);
      dst[1] = __floats2bfloat162_rn(s.z, s.w);
    }
  }
}

}  // namespace skinny

template <int kMode, int kWarps, int kGroups, int kVecs, bool kUsePDL>
struct MuseSparkSkinnyGemm {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::Optional<tvm::ffi::TensorView> w2,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView workspace,
      int64_t nsplit) {
    using namespace host;
    using Tr = skinny::Traits<kMode, kWarps>;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto W = SymbolicSize{"workspace"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    if constexpr (kMode == 1) {
      TensorMatcher({M, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
      TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    } else {
      TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
      TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
    }
    if constexpr (kMode == 2) {
      RuntimeCheck(w2.has_value(), "split mode needs the lo weight");
      TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w2.value());
    }
    if constexpr (Tr::kOutF32) {
      TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    } else {
      TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
    }
    TensorMatcher({W}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
    const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
    constexpr int kStageK = 4 * Tr::kVecK * kVecs;
    RuntimeCheck(m >= 1 && m <= 8 * kGroups, "num_tokens out of range for this instance");
    RuntimeCheck(n % Tr::kRowsPerCta == 0, "n must be a multiple of ", Tr::kRowsPerCta);
    RuntimeCheck(nsplit >= 1 && k % (nsplit * kStageK) == 0, "k must split into whole stages");
    const int row_blocks = n / Tr::kRowsPerCta;
    const int ticket_words = (row_blocks + 3) / 4 * 4;  // keeps the partials 16-byte aligned
    const int64_t need = (nsplit > 1 ? nsplit * (int64_t)m * Tr::kPartCols * n : 0) + ticket_words;
    RuntimeCheck(W.unwrap() >= need, "workspace too small");
    auto* ws = static_cast<float*>(workspace.data_ptr());
    const int kb = k / static_cast<int>(nsplit);
    const auto params = skinny::Params{
        .w = w.data_ptr(),
        .w2 = kMode == 2 ? w2.value().data_ptr() : nullptr,
        .x = x.data_ptr(),
        .out = out.data_ptr(),
        .partials = ws + ticket_words,
        .tickets = reinterpret_cast<unsigned*>(ws),
        .m = m,
        .n = n,
        .k = k,
        .kb = kb,
    };
    const size_t smem = (size_t)kGroups * 8 * (kb * Tr::kBytes + 16);
    constexpr auto kernel = skinny::skinny_kernel<kMode, kWarps, kGroups, kVecs, kUsePDL>;
    if (smem > 48 * 1024) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    }
    LaunchKernel(dim3(row_blocks, static_cast<unsigned>(nsplit)), Tr::kThreads, device_.unwrap(), smem)
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
