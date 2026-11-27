/**
 * \brief Row-wise RMSNorm with optional FP32 stream output, or two fused boundary norms.
 * The decoder applies post-norm, gated residual and pre-norm. The model head fuses embedding and layer 0 input norms.
 * The Python selector requires widths divisible by 1024 and at most 16384. Other widths use its norm fallback.
 *
 * Rows stay in registers across reductions. Cluster CTAs exchange FP32 partials through DSMEM and sum in rank order
 * so each gets the same result. BF16 roundings match norm_residual.cuh and PyTorch's norm.
 *
 * PDL lets a successor launch after the first reduction reads the producer's output. It waits for this kernel's writes.
 * A late trigger keeps the dependent pooler from occupying SMs early while the side-stream MoE router waits.
 */
#pragma once

// clang-format off
#include <climits>

#include "norm_residual.cuh"
// clang-format on

namespace sglang::rms_rows {

using TV = tvm::ffi::TensorView;
using OptTV = tvm::ffi::Optional<TV>;

struct Params {
  const void* __restrict__ x, * __restrict__ stream, * __restrict__ post_w, * __restrict__ pre_w;
  const void* __restrict__ alpha, * __restrict__ beta;
  void* __restrict__ out, * __restrict__ new_stream, * __restrict__ router, * __restrict__ tap;
  int64_t tap_stride;
  float post_eps, pre_eps;
  bool two, late;
};

// Separate slots avoid a barrier to reuse storage between row reductions.
template <int kCluster, int kThreads>
struct RowSum {
  static constexpr int kW = kThreads / device::kWarpThreads;
  struct Slot {
    float wsum[kW];
    alignas(16) float part[kCluster][4];
    alignas(8) uint64_t bar;
  } s[2];

  SGL_DEVICE void init() {
    if constexpr (kCluster > 1) {
      if (threadIdx.x == 0) {
        for (auto& sl : s) {
          device::ptx::mbar_init(&sl.bar, 1);
          device::ptx::mbar_arrive_expect_tx(&sl.bar, (kCluster - 1) * sizeof(float4));
        }
        device::ptx::publish_cluster_barriers();
      }
      device::ptx::cluster_arrive_relaxed();
    }
  }

  template <int kIdx>
  SGL_DEVICE float sum(float v, int rank) {
    auto& sl = s[kIdx];
    if constexpr (kCluster == 1) {
      return device::cta::reduce_sum<kThreads>(v, sl.wsum);
    } else {
      if constexpr (kIdx == 0) device::ptx::cluster_wait();  // every peer's barrier is initialized
      v = device::warp::reduce_sum(v);
      if (threadIdx.x % device::kWarpThreads == 0) sl.wsum[threadIdx.x / device::kWarpThreads] = v;
      __syncthreads();
      float cta = 0.0f, total = 0.0f;
#pragma unroll
      for (int w = 0; w < kW; ++w)
        cta += sl.wsum[w];
      if (threadIdx.x < kCluster && threadIdx.x != rank)
        device::ptx::st_async_remote4(&sl.part[rank][0], cta, 0.0f, 0.0f, 0.0f, &sl.bar, threadIdx.x);
      device::ptx::mbar_wait_parity_acquire_cluster(&sl.bar);
#pragma unroll
      for (int r = 0; r < kCluster; ++r)
        total += r == rank ? cta : sl.part[r][0];
      return total;
    }
  }
};

// kRes applies the channel-wise residual gate. kScale rounds post_w * x to BF16 before RMSNorm, as PyTorch does.
// kPreBf16 rounds pre-norm input and output to BF16. Template flags avoid per-element branches for mid-size batches.
template <
    int64_t kHidden,
    int kThreads,
    int kCluster,
    bool kUsePDL,
    bool kPrefetch,
    bool kRes,
    bool kScale,
    bool kPreBf16>
__global__ void __launch_bounds__(kThreads, !kPrefetch && kThreads == 512 ? 2 : 1)
    row_norm_kernel(const __grid_constant__ Params p) {
  using namespace device;
  using namespace device::norm_residual;
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  constexpr int kRowThreads = kThreads * kCluster, kPacks = kHidden / (kRowThreads * kVec), kRP = kRes ? kPacks : 1;
  static_assert(kCluster == 1 || kCluster == 2 || kCluster == 4 || kCluster == 8);
  static_assert(kThreads % kWarpThreads == 0 && kHidden % (kRowThreads * kVec) == 0);

  const int rank = static_cast<int>(blockIdx.x) % kCluster, row = static_cast<int>(blockIdx.x) / kCluster;
  const int64_t base = static_cast<int64_t>(row) * kHidden;
  const auto* pre_w = static_cast<const bf16_t*>(p.pre_w);
  auto* new_s = static_cast<fp32_t*>(p.new_stream);
  const auto at = [&](int i) { return rank * kThreads + static_cast<int>(threadIdx.x) + i * kRowThreads; };

  __shared__ RowSum<kCluster, kThreads> red;
  red.init();

  // Branches between packs serialize loads. Only weights are safe to prefetch while the producer writes activations.
  // Streaming gate and pre-norm weights by pack allows two 512-thread CTAs per SM at larger batches.
  BF16Vec wv[kPacks];
  F32Vec av[kRP][kFParts], bv[kRP][kFParts];
  const auto load_w = [&] {
    if (pre_w) {
#pragma unroll
      for (int i = 0; i < kPacks; ++i)
        wv[i].load(pre_w, at(i));
    }
  };
  const auto load_gate = [&](int i) {
#pragma unroll
    for (int j = 0; j < kFParts; ++j) {
      av[i][j].load(p.alpha, at(i) * kFParts + j);
      bv[i][j].load(p.beta, at(i) * kFParts + j);
    }
  };
  if constexpr (kPrefetch) {
    load_w();
    if constexpr (kRes) {
#pragma unroll
      for (int i = 0; i < kPacks; ++i)
        load_gate(i);
    }
  }
  PDLWaitPrimary<kUsePDL>();

  fp32x2_t v[kPacks][kPairs];
  F32Vec sv[kRP][kFParts];
  BF16Vec xv[kPacks], pw[kPacks];
#pragma unroll
  for (int i = 0; i < kPacks; ++i)
    xv[i].load(static_cast<const bf16_t*>(p.x) + base, at(i));
  if constexpr (kRes) {
#pragma unroll
    for (int i = 0; i < kPacks * kFParts; ++i)
      sv[i / kFParts][i % kFParts].load(
          static_cast<const fp32_t*>(p.stream) + base, at(i / kFParts) * kFParts + i % kFParts);
  }
  if constexpr (kScale) {
#pragma unroll
    for (int i = 0; i < kPacks; ++i)
      pw[i].load(p.post_w, at(i));
  }
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kPacks; ++i) {
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      auto f = cast<fp32x2_t>(xv[i][q]);
      if constexpr (kScale) {
        const auto w = cast<fp32x2_t>(pw[i][q]);
        f.x *= w.x;
        f.y *= w.y;
        f = round_bf16(f);
      }
      v[i][q] = f;
      sq = fmaf(f.x, f.x, sq);
      sq = fmaf(f.y, f.y, sq);
    }
  }
  if (!p.two && new_s) {
#pragma unroll
    for (int i = 0; i < kPacks * kFParts; ++i) {
      F32Vec f;
#pragma unroll
      for (int l = 0; l < kFPairs; ++l)
        f[l] = v[i / kFParts][i % kFParts * kFPairs + l];
      f.store(new_s + base, at(i / kFParts) * kFParts + i % kFParts);
    }
  }
  float rstd = math::rsqrt(red.template sum<0>(sq, rank) / static_cast<float>(kHidden) + p.post_eps);
  if (!p.late) PDLTriggerSecondary<kUsePDL>();

  if (p.two) {
    auto* tap = p.tap ? static_cast<bf16_t*>(p.tap) + static_cast<int64_t>(row) * p.tap_stride : nullptr;
    sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kPacks; ++i) {
      if constexpr (kRes && !kPrefetch) load_gate(i);
      F32Vec nv[kFParts];
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const int h = q / kFPairs, l = q % kFPairs;
        fp32x2_t nb = v[i][q];
        nb.x *= rstd;
        nb.y *= rstd;
        nb = round_bf16(nb);  // The post-norm returns BF16.
        fp32x2_t ns = nb;
        if constexpr (kRes) {
          const fp32x2_t s = sv[i][h][l], a = av[i][h][l], b = bv[i][h][l];
          ns.x = a.x * s.x + b.x * nb.x;
          ns.y = a.y * s.y + b.y * nb.y;
        }
        nv[h][l] = ns;
        const fp32x2_t pv = kPreBf16 ? round_bf16(ns) : ns;
        v[i][q] = pv;
        sq = fmaf(pv.x, pv.x, sq);
        sq = fmaf(pv.y, pv.y, sq);
      }
      if (new_s) {
#pragma unroll
        for (int j = 0; j < kFParts; ++j)
          nv[j].store(new_s + base, at(i) * kFParts + j);
      }
      if (tap) {
        BF16Vec t;
#pragma unroll
        for (int q = 0; q < kPairs; ++q)
          t[q] = cast<bf16x2_t>(nv[q / kFPairs][q % kFPairs]);
        t.store(tap, at(i));
      }
    }
    rstd = math::rsqrt(red.template sum<1>(sq, rank) / static_cast<float>(kHidden) + p.pre_eps);
  }

  auto* router = static_cast<fp32_t*>(p.router);
#pragma unroll
  for (int i = 0; i < kPacks; ++i) {
    if (!kPrefetch && pre_w) wv[i].load(pre_w, at(i));
    BF16Vec ov;
    F32Vec rv[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      fp32x2_t f = v[i][q];
      f.x *= rstd;
      f.y *= rstd;
      if (pre_w) {
        const auto w = cast<fp32x2_t>(wv[i][q]);
        f.x *= w.x;
        f.y *= w.y;
      }
      if constexpr (kPreBf16) f = round_bf16(f);
      ov[q] = cast<bf16x2_t>(f);
      rv[q / kFPairs][q % kFPairs] = f;
    }
    ov.store(static_cast<bf16_t*>(p.out) + base, at(i));
    if (router) {
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        rv[j].store(router + base, at(i) * kFParts + j);
    }
  }
  if (p.late) PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHidden, int kThreads, int kCluster, bool kUsePDL, bool kPrefetch>
struct RowNorm {
  template <typename T>
  static void* chk(const OptTV& t, int64_t m, DLDevice dev, bool required = false) {
    host::RuntimeCheck(t.has_value() || !required, "missing operand");
    if (!t.has_value()) return nullptr;
    const TV& v = t.value();
    host::RuntimeCheck(
        (m < 0 ? v.dim() == 1 : v.dim() == 2 && v.size(0) == m) && v.size(v.dim() - 1) == kHidden &&
            v.is_contiguous() && v.dtype() == host::details::DLDataTypeTrait<T>::value &&
            v.device().device_type == kDLCUDA && v.device().device_id == dev.device_id,
        "invalid operand");
    return v.data_ptr();
  }

  template <bool kRes, bool kScale = false, bool kPreBf16 = false>
  static void launch(const Params& p, int64_t m, DLDevice dev) {
    host::RuntimeCheck(m >= 0 && m * kCluster <= INT_MAX, "rows overflow");
    if (m == 0) return;
    host::LaunchKernel l(static_cast<int>(m * kCluster), kThreads, dev);
    l.enable_pdl(kUsePDL);
    if constexpr (kCluster > 1) l.enable_cluster(dim3(kCluster, 1, 1));
    l(row_norm_kernel<kHidden, kThreads, kCluster, kUsePDL, kPrefetch, kRes, kScale, kPreBf16>, p);
  }

  // Without stream this is the model head. The post-norm is unweighted unless post_w scales its input.
  // Optional outputs are new_stream, tap and (with stream) router. late defers the dependent launch to the end.
  static void boundary(
      const TV x,
      const OptTV stream,
      const TV out,
      const OptTV new_stream,
      const OptTV router,
      const OptTV tap,
      const OptTV post_w,
      const OptTV pre_w,
      const OptTV alpha,
      const OptTV beta,
      double post_eps,
      double pre_eps,
      bool scale,
      bool pre_bf16,
      bool late) {
    const auto dev = x.device();
    host::RuntimeCheck(x.dim() == 2, "invalid input");
    const int64_t m = x.size(0);
    const bool res = stream.has_value();
    host::RuntimeCheck(
        scale == post_w.has_value() &&
            (res ? scale || !pre_bf16 : !(scale || pre_bf16 || router.has_value() || alpha.has_value())),
        "unsupported boundary");
    Params p{
        chk<bf16_t>(x, m, dev, true),
        chk<fp32_t>(stream, m, dev),
        chk<bf16_t>(post_w, -1, dev),
        chk<bf16_t>(pre_w, -1, dev),
        chk<fp32_t>(alpha, -1, dev, res),
        chk<fp32_t>(beta, -1, dev, res),
        chk<bf16_t>(out, m, dev, true),
        chk<fp32_t>(new_stream, m, dev),
        chk<fp32_t>(router, m, dev),
        nullptr,
        0,
        static_cast<float>(post_eps),
        static_cast<float>(pre_eps),
        true,
        late};
    if (tap.has_value()) {  // A packed tap buffer can have a row stride.
      const TV& t = tap.value();
      p.tap = t.data_ptr();
      p.tap_stride = m <= 1 ? kHidden : t.stride(0);
      host::RuntimeCheck(
          t.dim() == 2 && t.size(0) == m && t.size(1) == kHidden && (m <= 1 || t.stride(1) == 1) &&
              p.tap_stride >= kHidden && p.tap_stride % device::norm_residual::kVec == 0 &&
              reinterpret_cast<uintptr_t>(p.tap) % 16 == 0 &&
              t.dtype() == host::details::DLDataTypeTrait<bf16_t>::value && t.device().device_type == kDLCUDA &&
              t.device().device_id == dev.device_id,
          "invalid tap");
    }
    if (!res) return launch<false>(p, m, dev);
    !scale ? launch<true>(p, m, dev) : pre_bf16 ? launch<true, true, true>(p, m, dev) : launch<true, true>(p, m, dev);
  }

  static void rmsnorm(const TV x, const OptTV w, const TV out, const OptTV stream_out, double eps) {
    const auto dev = x.device();
    host::RuntimeCheck(x.dim() == 2, "invalid input");
    const int64_t m = x.size(0);
    const auto e = static_cast<float>(eps);
    const Params p{
        chk<bf16_t>(x, m, dev, true),
        nullptr,
        nullptr,
        chk<bf16_t>(w, -1, dev),
        nullptr,
        nullptr,
        chk<bf16_t>(out, m, dev, true),
        chk<fp32_t>(stream_out, m, dev),
        nullptr,
        nullptr,
        0,
        e,
        e,
        false,
        false};
    launch<false>(p, m, dev);
  }
};

}  // namespace sglang::rms_rows
