#include <cooperative_groups.h>
namespace MS2_NS {
using namespace sglang;
using namespace host;
namespace cg = cooperative_groups;
constexpr int kD = 64, kQHeads = 16, kKvHeads = 2, kStoreHeads = kQHeads + 2 * kKvHeads, kStoreWarps = 8,
              kStoreWideT = 256, kQkvK = 8192, kQkvHeads = 36, kQkvC = 8, kQkvChunk = 128,
              kQkvChunks = kQkvK / kQkvC / kQkvChunk, kQkvWBytes = kD * kQkvChunk * 2, kQkvPartLd = kD + 2;
SGL_DEVICE float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
SGL_DEVICE float stock_head_sumsq(float r0, float r1, int order) {
  float s = __fadd_rn(__fmul_rn(r0, r0), __fmul_rn(r1, r1));
  if (order >= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
  if (order >= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
  for (int off = 16; off > 0; off >>= 1) {
    if (off >= (1 << order)) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
  }
  return s;
}
struct StoreParams {
  const __nv_bfloat16* qkv;
  int64_t ld;
  const int64_t* positions;
  const float* cos_sin;
  uint8_t *k_cache, *v_cache;
  const int64_t* loc;
  uint8_t* q_out;
  int num_tokens;
  float eps;
  int norm_order;
};
template <int H>
SGL_DEVICE void store_heads(const StoreParams& p, int t, int h0, int lane, const __nv_bfloat162 (&b)[H]) {
  const int64_t slot = h0 + H > kQHeads ? p.loc[t] : 0;
  float cosv = 1.f, sinv = 0.f;
  if (h0 < kQHeads + kKvHeads && p.cos_sin != nullptr) {
    const float* cs = p.cos_sin + p.positions[t] * kD;
    cosv = cs[lane];
    sinv = cs[kD / 2 + lane];
  }
#pragma unroll
  for (int j = 0; j < H; ++j) {
    const int head = h0 + j;
    const float r0 = __low2float(b[j]), r1 = __high2float(b[j]);
    if (head >= kQHeads + kKvHeads) {
      if (slot != 0) {
        stv<uint16_t>(p.v_cache + slot * (kKvHeads * kD) + (head - kQHeads - kKvHeads) * kD + 2 * lane,
                      uint16_t(e4m3x2(r0, r1)));
      }
      continue;
    }
    float var, rstd;
    asm("div.full.f32 %0, %1, %2;" : "=f"(var) : "f"(stock_head_sumsq(r0, r1, p.norm_order)), "f"(64.f));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(__fadd_rn(var, p.eps)));
    float y0 = __fmul_rn(r0, rstd), y1 = __fmul_rn(r1, rstd);
    if (p.cos_sin != nullptr) {
      const float xe = bf16_round(y0), xo = bf16_round(y1);
      y0 = __fmaf_rn(xe, cosv, -__fmul_rn(xo, sinv));
      y1 = __fmaf_rn(xo, cosv, __fmul_rn(xe, sinv));
    }
    const uint16_t q8 = uint16_t(e4m3x2(bf16_round(y0), bf16_round(y1)));
    if (head < kQHeads) {
      stv<uint16_t>(p.q_out + (int64_t(t) * kQHeads + head) * kD + 2 * lane, q8);
    } else if (slot != 0) {
      stv<uint16_t>(p.k_cache + slot * (kKvHeads * kD) + (head - kQHeads) * kD + 2 * lane, q8);
    }
  }
}
template <int H>
__global__ void __launch_bounds__(kStoreWarps * 32) qk_store_kernel(const __grid_constant__ StoreParams p) {
  static_assert(kStoreHeads % H == 0, "head groups");
  constexpr int G = kStoreHeads / H;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int item = blockIdx.x * kStoreWarps + warp;
  if (item >= p.num_tokens * G) return;
  const int t = item / G, h0 = item % G * H;
  const __nv_bfloat16* row = p.qkv + int64_t(t) * p.ld + h0 * kD + 2 * lane;
  __nv_bfloat162 b[H];
#pragma unroll
  for (int j = 0; j < H; ++j) b[j] = ldv<__nv_bfloat162>(row + j * kD);
  store_heads<H>(p, t, h0, lane, b);
}
// sums fp32 K-slice products in slice order, rounds once, then stores heads as qk_store does
__global__ void __launch_bounds__(kStoreWarps * 32) qk_part_kernel(const __grid_constant__ StoreParams p,
                                                                   const float* part, int splits, __nv_bfloat16* qkv) {
  const int lane = threadIdx.x & 31, item = blockIdx.x * kStoreWarps + (threadIdx.x >> 5);
  if (item >= p.num_tokens * kQkvHeads) return;
  const int t = item / kQkvHeads, head = item % kQkvHeads;
  const int64_t off = int64_t(item) * kD + 2 * lane, stride = int64_t(p.num_tokens) * kQkvHeads * kD;
  float2 a = ldv<float2>(part + off);
  for (int s = 1; s < splits; ++s) {
    const float2 b = ldv<float2>(part + s * stride + off);
    a = make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
  }
  const __nv_bfloat162 b[1] = {__floats2bfloat162_rn(a.x, a.y)};
  stv<__nv_bfloat162>(qkv + off, b[0]);
  if (head < kStoreHeads) store_heads<1>(p, t, head, lane, b);
}
template <int kNT>
struct QkvRing {
  static constexpr int kStages = kNT == 1 ? 4 : 3;
  static constexpr int kStage = kQkvWBytes + kNT * 8 * kQkvChunk * 2;
  static constexpr int kSmem = kStages * kStage;
};
static_assert(kQkvChunks >= 4 && 32 * kQkvPartLd * 4 <= QkvRing<1>::kSmem, "ring and reduction scratch");
struct QkvParams {
  StoreParams st;
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  __nv_bfloat16* qkv;
};
SGL_DEVICE uint32_t qkv_swz(int row, int chunk) {
  return uint32_t(row * kQkvChunk * 2 + ((chunk ^ (row & 7)) << 4));
}
template <int kNT>
__global__ void __launch_bounds__(256, 3) qkv_store_kernel(const __grid_constant__ QkvParams p) {
  constexpr int kStages = QkvRing<kNT>::kStages, kStage = QkvRing<kNT>::kStage;
  extern __shared__ __align__(128) uint8_t qkv_smem[];
  cg::cluster_group cluster = cg::this_cluster();
  const int c = int(cluster.block_rank());
  const int head = blockIdx.x / kQkvC;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = p.st.num_tokens;
  const uint32_t base = smem_u32(qkv_smem);
  const int k0 = c * (kQkvK / kQkvC);
  const __nv_bfloat16* wh = p.w + int64_t(head) * kD * kQkvK + k0;
  auto load_w = [&](int j) {
    const uint32_t st = base + (j % kStages) * kStage;
    for (int i = threadIdx.x; i < kD * 16; i += 256)
      cp_async16(st + qkv_swz(i >> 4, i & 15), wh + int64_t(i >> 4) * kQkvK + j * kQkvChunk + (i & 15) * 8, 0);
  };
  auto load_x = [&](int j) {
    const uint32_t st = base + (j % kStages) * kStage + kQkvWBytes;
    for (int i = threadIdx.x; i < kNT * 8 * 16; i += 256) {
      const int t = i >> 4;
      cp_async16(st + qkv_swz(t, i & 15), p.x + int64_t(min(t, T - 1)) * kQkvK + k0 + j * kQkvChunk + (i & 15) * 8,
                 t < T ? 0 : -1);
    }
  };
  for (int j = 0; j < kStages; ++j) load_w(j);
  device::PDLWaitPrimary<true>();
  // Early trigger: dependents wait for grid completion before reading.
  device::PDLTriggerSecondary<true>();
  for (int j = 0; j < kStages; ++j) load_x(j);
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int mt = warp & 3, kh = warp >> 2;
  float acc[kNT][4] = {};
  for (int j = 0; j < kQkvChunks; ++j) {
    asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 2));
    __syncthreads();
    if (j >= 1 && j - 1 + kStages < kQkvChunks) {
      load_w(j - 1 + kStages);
      load_x(j - 1 + kStages);
    }
    asm volatile("cp.async.commit_group;");
    const uint32_t st = base + (j % kStages) * kStage;
    for (int ks = 0; ks < 4; ++ks) {
      const int kc = kh * 8 + ks * 2;
      uint32_t a[4];
      ldsm_x4(a, st + qkv_swz(mt * 16 + (lane & 15), kc + (lane >> 4)));
      for (int n = 0; n < kNT; ++n) {
        uint32_t b[2];
        ldsm_x2(b, st + kQkvWBytes + qkv_swz(n * 8 + (lane & 7), kc + ((lane >> 3) & 1)));
        mma_bf16_16816(a, b, acc[n]);
      }
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float* part = reinterpret_cast<float*>(qkv_smem);
  const int g = lane >> 2, q = lane & 3;
  for (int h = 0; h < 2; ++h) {
    if (kh == h) {
      for (int n = 0; n < kNT; ++n)
        for (int i = 0; i < 4; ++i) {
          float* dst = part + (n * 8 + 2 * q + (i & 1)) * kQkvPartLd + mt * 16 + g + (i >> 1) * 8;
          *dst = h == 0 ? acc[n][i] : *dst + acc[n][i];
        }
    }
    __syncthreads();
  }
  cluster.sync();
  const int t = c + kQkvC * warp;
  if (t < T) {
    float r0 = 0.f, r1 = 0.f;
    for (int r = 0; r < kQkvC; ++r) {
      const float2 v = reinterpret_cast<const float2*>(cluster.map_shared_rank(part, r) + t * kQkvPartLd)[lane];
      r0 += v.x;
      r1 += v.y;
    }
    const __nv_bfloat162 b[1] = {__floats2bfloat162_rn(r0, r1)};
    stv<__nv_bfloat162>(p.qkv + int64_t(t) * kQkvHeads * kD + head * kD + 2 * lane, b[0]);
    if (head < kStoreHeads) store_heads<1>(p.st, t, head, lane, b);
  }
  cluster.sync();
}
// operands checked on the Python side (setup; per call with fallback to stock)
inline StoreParams store_params(TensorView t, TensorView positions, TensorView cos_sin, TensorView k_cache,
                                TensorView v_cache, TensorView loc, TensorView q_out, double eps) {
  // stock's qk-norm reduction order for its row count
  const int tokens = int(t.size(0)), rows = tokens * (kQHeads + kKvHeads);
  return StoreParams{nullptr, 0, dp<const int64_t>(positions), cos_sin.size(0) ? dp<const float>(cos_sin) : nullptr,
                     dp<uint8_t>(k_cache), dp<uint8_t>(v_cache), dp<const int64_t>(loc), dp<uint8_t>(q_out), tokens,
                     float(eps), rows < 1024 ? 0 : rows < 8192 ? 1 : 2};
}
// part: fp32 K-slices [splits, T, 36 * 64], summed into qkv first
inline void store(TensorView qkv, TensorView positions, TensorView cos_sin, TensorView k_cache, TensorView v_cache,
                  TensorView loc, TensorView q_out, double eps, tvm::ffi::Optional<TensorView> part) {
  auto p = store_params(qkv, positions, cos_sin, k_cache, v_cache, loc, q_out, eps);
  if (part.has_value()) {
    const int items = p.num_tokens * kQkvHeads;
    LaunchKernel(dim3((items + kStoreWarps - 1) / kStoreWarps), kStoreWarps * 32, qkv.device())(
        qk_part_kernel, p, dp<const float>(part.value()), int(part.value().size(0)), dp<__nv_bfloat16>(qkv));
    return;
  }
  RuntimeCheck(uintptr_t(qkv.data_ptr()) % 4 == 0, "qkv: 4-byte aligned rows");
  p.qkv = dp<const __nv_bfloat16>(qkv);
  p.ld = qkv.stride(0);
  const bool wide = p.num_tokens > kStoreWideT;
  const int items = p.num_tokens * (wide ? kStoreHeads / 5 : kStoreHeads);
  LaunchKernel(dim3((items + kStoreWarps - 1) / kStoreWarps), kStoreWarps * 32, qkv.device())(
      wide ? qk_store_kernel<5> : qk_store_kernel<1>, p);
}
template <int kNT>
void qkv_launch(const QkvParams& p, DLDevice dev) {
  auto kernel = qkv_store_kernel<kNT>;
  set_dyn_smem(kernel, QkvRing<kNT>::kSmem);
  LaunchKernel(kQkvHeads * kQkvC, 256, dev, QkvRing<kNT>::kSmem)
    .config({.use_pdl = true, .cluster_dim = dim3(kQkvC, 1, 1)})(kernel, p);
}
inline void qkv_store(TensorView x, TensorView w, TensorView positions, TensorView cos_sin, TensorView k_cache,
                      TensorView v_cache, TensorView loc, TensorView q_out, TensorView qkv, double eps) {
  const QkvParams p{store_params(x, positions, cos_sin, k_cache, v_cache, loc, q_out, eps), dp<const __nv_bfloat16>(x),
                    dp<const __nv_bfloat16>(w), dp<__nv_bfloat16>(qkv)};
  switch ((p.st.num_tokens + 7) / 8) {
    case 1: return qkv_launch<1>(p, x.device());
    case 2: return qkv_launch<2>(p, x.device());
    case 3: return qkv_launch<3>(p, x.device());
    default: return qkv_launch<4>(p, x.device());
  }
}
}
