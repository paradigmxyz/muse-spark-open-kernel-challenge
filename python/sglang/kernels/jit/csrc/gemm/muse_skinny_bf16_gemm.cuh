/**
 * \brief Skinny bf16 GEMM for decode-sized token counts: y[M, N] = x[M, K] @ w[N, K]^T.
 *
 * x: [M, K] bf16, 1 <= M <= kMaxTokens (32). w: [N, K] bf16 (nn.Linear layout), N a multiple of 8 (a
 * partial last column tile is masked). y: [M, N] bf16, or fp32 with kF32Out (the lm_head's output dtype).
 *
 * The weight goes through a per-thread cp.async ring whose first kPrefetch chunks are issued before
 * the PDL wait (ptxas hoists griddepcontrol.wait above plain loads, not above cp.async). k is permuted
 * inside each 32-wide chunk, identically for w and x. Split-K: the kSplits CTAs of a column tile form
 * one cluster and rank 0 adds their fp32 tiles in split order with one bf16 rounding.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {

struct MuseSkinnyGemmParams {
  const __nv_bfloat16* __restrict__ x;
  const __nv_bfloat16* __restrict__ w;
  void* __restrict__ y;
  int m;
  int n;
  int k;
  int early_trig;
};

__device__ __forceinline__ void muse_skinny_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void muse_skinny_mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t muse_tf32_rne(float v) {
  const uint32_t b = __float_as_uint(v);
  return (b + 0xFFFu + ((b >> 13) & 1u)) & 0xFFFFE000u;
}

__device__ __forceinline__ void muse_skinny_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

template <bool kF32Out>
__device__ __forceinline__ void muse_skinny_store(const MuseSkinnyGemmParams& p, int64_t i, float v) {
  if constexpr (kF32Out) {
    static_cast<float*>(p.y)[i] = v;
  } else {
    static_cast<__nv_bfloat16*>(p.y)[i] = __float2bfloat16_rn(v);
  }
}

// kWK > 1: kWK warps share each 16-row group, warp k-group kg taking chunks [kg kCW, (kg + 1) kCW) of the slice;
template <int kRows, int kKSlice, int kPrefetch, int kSplits, bool kUsePDL, bool kF32Out, int kWK = 1, bool kSplit2 = false,
          bool kTF32 = false>
__global__ void __launch_bounds__(kRows * 2 * kWK) muse_skinny_bf16_gemm_kernel(const __grid_constant__ MuseSkinnyGemmParams p) {
  using namespace device;
  constexpr bool kF32W = kSplit2 || kTF32;
  constexpr int kXB = kTF32 ? 4 : 2;  // x element bytes
  constexpr int kThreads = kRows * 2 * kWK, kChunks = kKSlice / 32 / kWK, kXRow = kKSlice * kXB, kRG = kRows / 16;
  static_assert(kWK >= 1 && (kKSlice / 32) % kWK == 0, "k-groups split the slice's chunks evenly");
  constexpr int kPlanes = kF32W ? 4 : 2;
  constexpr int kSlot = kPlanes * kThreads * 16;
  static_assert(!kF32W || (kF32Out && !(kSplit2 && kTF32)), "the FP32-weight routers write FP32 logits");
  static_assert(kRows % 16 == 0 && kKSlice % 32 == 0 && kPrefetch >= 1 && kPrefetch <= kChunks);
  static_assert(kSplits >= 1 && kSplits <= 8, "one portable cluster per column tile");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* const x_s = smem + kPrefetch * kSlot;

  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int warp = kWK > 1 ? wid % kRG : wid, kg = kWK > 1 ? wid / kRG : 0;  // row group, k-group
  const int n_tile = blockIdx.x, split = blockIdx.y;
  const int row = n_tile * kRows + warp * 16 + g;
  const int64_t k0 = static_cast<int64_t>(split) * kKSlice;
  // Rows past N (last tile) read row N - 1 and store nothing; N % 8 == 0 keeps rows g and g + 8 together.
  const bool live = row < p.n;
  const int row_r = live ? row : p.n - 8;

  // Rows g and g + 8 of the warp's 16, 8 consecutive k per chunk. Each thread reads back
  const int64_t kw0 = k0 + kg * kChunks * 32;  // this warp's first k
  // 8 consecutive k per thread per chunk: 16 B of BF16, or 32 B of FP32 (kSplit2).
  constexpr int kEB = kF32W ? 4 : 2, kVPC = 32 * kEB / 16;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(p.w);
  const uint4* w0 = reinterpret_cast<const uint4*>(wb + (static_cast<int64_t>(row_r) * p.k + kw0 + 8 * t) * kEB);
  const uint4* w1 = reinterpret_cast<const uint4*>(wb + (static_cast<int64_t>(live && row + 8 < p.n ? row + 8 : row_r) * p.k + kw0 + 8 * t) * kEB);
  const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t ring = smem_u32 + threadIdx.x * 16;
  auto issue = [&](int c) {
    if (c < kChunks) {
      const uint32_t dst = ring + (c % kPrefetch) * kSlot;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(w0 + c * kVPC));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + kThreads * 16), "l"(w1 + c * kVPC));
      if constexpr (kF32W) {  // the second 16 B of each row's 8 FP32
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 2 * kThreads * 16), "l"(w0 + c * kVPC + 1));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 3 * kThreads * 16), "l"(w1 + c * kVPC + 1));
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
#pragma unroll
  for (int c = 0; c < kPrefetch; ++c)
    issue(c);

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kUsePDL)
    asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %0, 0;\n @q griddepcontrol.launch_dependents;\n}\n" ::"r"(p.early_trig) : "memory");

  // x as one cp.async group (a load-store loop serializes M / 4 round trips); src-size 0 zero-fills past M.
  const int M = p.m, tiles = (M + 7) / 8;
  const uint32_t x_s_u32 = smem_u32 + kPrefetch * kSlot;
  constexpr int kXV = kXRow / 16;
  for (int i = threadIdx.x; i < tiles * 8 * kXV; i += kThreads) {
    const int tok = i / kXV, v = i % kXV;
    const uint32_t dst = x_s_u32 + tok * kXRow + ((v ^ ((tok & 1) << (kTF32 ? 0 : 2))) << 4);
    const __nv_bfloat16* src = p.x + (static_cast<int64_t>(tok < M ? tok : 0) * p.k + k0) * (kXB / 2) + v * 8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(tok < M ? 16 : 0));
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.f;

  const int xsw = (g & 1) << 6;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPrefetch - 1) : "memory");  // chunk c landed
    const uint8_t* slot = smem + (c % kPrefetch) * kSlot + threadIdx.x * 16;
    if constexpr (kTF32) {
      float wa[8], wb[8], xa[8];
      *reinterpret_cast<float4*>(wa) = *reinterpret_cast<const float4*>(slot);
      *reinterpret_cast<float4*>(wb) = *reinterpret_cast<const float4*>(slot + kThreads * 16);
      *reinterpret_cast<float4*>(wa + 4) = *reinterpret_cast<const float4*>(slot + 2 * kThreads * 16);
      *reinterpret_cast<float4*>(wb + 4) = *reinterpret_cast<const float4*>(slot + 3 * kThreads * 16);
      const uint8_t* xr = x_s + g * kXRow + (kg * kChunks + c) * 128 + t * 32;
      *reinterpret_cast<float4*>(xa) = *reinterpret_cast<const float4*>(xr + ((g & 1) << 4));
      *reinterpret_cast<float4*>(xa + 4) = *reinterpret_cast<const float4*>(xr + (16 ^ ((g & 1) << 4)));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        muse_skinny_mma_tf32(acc[0], muse_tf32_rne(wa[2 * j]), muse_tf32_rne(wb[2 * j]), muse_tf32_rne(wa[2 * j + 1]),
                             muse_tf32_rne(wb[2 * j + 1]), muse_tf32_rne(xa[2 * j]), muse_tf32_rne(xa[2 * j + 1]));
      issue(c + kPrefetch);
      continue;
    }
    uint4 a = *reinterpret_cast<const uint4*>(slot), b = *reinterpret_cast<const uint4*>(slot + kThreads * 16);
    uint4 al = {}, bl = {};  // kSplit2: the lo halves
    if constexpr (kSplit2) {
      const float4 a0 = *reinterpret_cast<const float4*>(slot), b0 = *reinterpret_cast<const float4*>(slot + kThreads * 16);
      const float4 a1 = *reinterpret_cast<const float4*>(slot + 2 * kThreads * 16);
      const float4 b1 = *reinterpret_cast<const float4*>(slot + 3 * kThreads * 16);
      auto split = [](float u, float v, uint32_t& hi, uint32_t& lo) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(u, v);
        const __nv_bfloat162 l = __floats2bfloat162_rn(u - __low2float(h), v - __high2float(h));
        hi = *reinterpret_cast<const uint32_t*>(&h);
        lo = *reinterpret_cast<const uint32_t*>(&l);
      };
      split(a0.x, a0.y, a.x, al.x); split(a0.z, a0.w, a.y, al.y); split(a1.x, a1.y, a.z, al.z); split(a1.z, a1.w, a.w, al.w);
      split(b0.x, b0.y, b.x, bl.x); split(b0.z, b0.w, b.y, bl.y); split(b1.x, b1.y, b.z, bl.z); split(b1.z, b1.w, b.w, bl.w);
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      if (nt < tiles) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_s + (nt * 8 + g) * kXRow + (((kg * kChunks + c) * 64) ^ xsw) + t * 16);
        muse_skinny_mma(acc[nt], a.x, b.x, a.y, b.y, xv.x, xv.y);
        muse_skinny_mma(acc[nt], a.z, b.z, a.w, b.w, xv.z, xv.w);
        if constexpr (kSplit2) {
          muse_skinny_mma(acc[nt], al.x, bl.x, al.y, bl.y, xv.x, xv.y);
          muse_skinny_mma(acc[nt], al.z, bl.z, al.w, bl.w, xv.z, xv.w);
        }
      }
    }
    issue(c + kPrefetch);  // after the slot's reads are consumed
  }

  // Dependents may launch now; their griddepcontrol.wait still covers the y stores below (PTX ISA).
  PDLTriggerSecondary<kUsePDL>();

  if constexpr (kWK > 1) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    auto at = [&](int q, int nt, int j) { return red + (((q * 16 + nt * 4 + j) * kRG + warp) * 32 + lane); };
    if (kg > 0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (nt < tiles) *at(kg - 1, nt, j) = acc[nt][j];
    }
    __syncthreads();
    if (kg == 0) {
#pragma unroll 1
      for (int q = 0; q < kWK - 1; ++q)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            if (nt < tiles) acc[nt][j] += *at(q, nt, j);
    }
  }

  // acc[nt]: [0], [1] row `row`, tokens 8 nt + 2 t, + 1; [2], [3] row `row + 8`.
  if constexpr (kSplits == 1) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int tok = nt * 8 + 2 * t;
      const bool live8 = row + 8 < p.n;
      if (kg != 0) break;
      if (tok < M && live) {
        muse_skinny_store<kF32Out>(p, static_cast<int64_t>(tok) * p.n + row, acc[nt][0]);
        if (live8) muse_skinny_store<kF32Out>(p, static_cast<int64_t>(tok) * p.n + row + 8, acc[nt][2]);
      }
      if (tok + 1 < M && live) {
        muse_skinny_store<kF32Out>(p, static_cast<int64_t>(tok + 1) * p.n + row, acc[nt][1]);
        if (live8) muse_skinny_store<kF32Out>(p, static_cast<int64_t>(tok + 1) * p.n + row + 8, acc[nt][3]);
      }
    }
  } else {
    // Barrier 1: rank 0's ring and x are free. Push fp32 tiles into rank 0 as [split][tok][kRows]; barrier 2 publishes.
    muse_skinny_cluster_sync();
    uint32_t buf;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(buf) : "r"(smem_u32), "r"(0));
    const int r = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int tok = nt * 8 + 2 * t;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (kg == 0 && tok + j < M) {
          const uint32_t dst = buf + ((split * M + tok + j) * kRows + r) * 4;
          asm volatile("st.shared::cluster.f32 [%0], %1;\n" ::"r"(dst), "f"(acc[nt][j]));
          asm volatile("st.shared::cluster.f32 [%0], %1;\n" ::"r"(dst + 32), "f"(acc[nt][2 + j]));
        }
      }
    }
    muse_skinny_cluster_sync();
    if (split != 0) return;

    // Fixed summation order keeps the result deterministic.
    const float* part = reinterpret_cast<const float*>(smem);
    for (int i = threadIdx.x; i < M * (kRows / 4); i += kThreads) {
      const int tok = i / (kRows / 4), r4 = i % (kRows / 4) * 4;
      if (n_tile * kRows + r4 >= p.n) continue;
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int sp = 0; sp < kSplits; ++sp) {
        const float4 v = *reinterpret_cast<const float4*>(part + (sp * M + tok) * kRows + r4);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
      const int64_t o = static_cast<int64_t>(tok) * p.n + n_tile * kRows + r4;
      if constexpr (kF32Out) {
        *reinterpret_cast<float4*>(static_cast<float*>(p.y) + o) = s;
      } else {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p.y) + o) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      }
    }
  }
}

template <int kRows, int kKSlice, int kPrefetch, int kSplits, bool kUsePDL, bool kF32Out = false, int kWK = 1, bool kSplit2 = false,
          bool kTF32 = false>
struct MuseSkinnyBf16Gemm {
  static constexpr int kMaxTokens = 32, kThreads = kRows * 2 * kWK;
  static constexpr int kRingBytes = kPrefetch * (kSplit2 || kTF32 ? 4 : 2) * kThreads * 16;
  static_assert(kWK == 1 || (kWK - 1) * 16 * kThreads / kWK * 4 <= kRingBytes, "k-group partials fit the ring");
  static constexpr int kSmemMax = kRingBytes + kMaxTokens * kKSlice * 2;
  static_assert(kSplits * kMaxTokens * kRows * 4 <= kSmemMax, "split-K partials must fit rank 0's shared memory");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView y, int64_t early_trig) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"in_features"};
    auto N = SymbolicSize{"out_features"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    if constexpr (kTF32) {
      TensorMatcher({M, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
    } else {
      TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    }
    if constexpr (kSplit2 || kTF32) {
      TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    } else {
      TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
    }
    if constexpr (kF32Out) {
      TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device_).verify(y);
    } else {
      TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(y);
    }

    const auto m = static_cast<int>(M.unwrap());
    const auto k = static_cast<int>(K.unwrap());
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(m >= 1 && m <= (kTF32 ? 8 : kMaxTokens), "num_tokens out of range");
    RuntimeCheck(k == kKSlice * kSplits, "in_features must be ", kKSlice * kSplits);
    RuntimeCheck(n % 8 == 0 && n >= 8, "out_features must be a multiple of 8");

    const auto params = MuseSkinnyGemmParams{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
        .y = y.data_ptr(),
        .m = m,
        .n = n,
        .k = k,
        .early_trig = static_cast<int>(early_trig),
    };
    auto kernel = muse_skinny_bf16_gemm_kernel<kRows, kKSlice, kPrefetch, kSplits, kUsePDL, kF32Out, kWK, kSplit2, kTF32>;
    static const bool attrs_set = [&] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemMax));
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      return true;
    }();
    (void)attrs_set;
    // x takes only the 8-token tiles it fills, so fewer tokens leave room for more CTAs per SM.
    const int smem = kRingBytes + (m + 7) / 8 * 8 * kKSlice * (kTF32 ? 4 : 2);
    LaunchKernel(dim3((n + kRows - 1) / kRows, kSplits), kThreads, device_.unwrap(), smem)
        .config({.use_pdl = kUsePDL, .cluster_dim = kSplits > 1 ? std::optional<dim3>(dim3(1, kSplits, 1)) : std::nullopt})(
            kernel, params);
  }
};

}  // namespace sglang
