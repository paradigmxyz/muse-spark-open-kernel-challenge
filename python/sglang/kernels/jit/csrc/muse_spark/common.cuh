#include <cudaTypedefs.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/warp.cuh>
using tvm::ffi::TensorView;
SGL_DEVICE uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
template <typename K>
inline void set_dyn_smem(K kernel, int smem) {
  ::sglang::host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}
template <typename T, typename V>
inline T* dp(const V& t) { return static_cast<T*>(t.data_ptr()); }
template <typename T>
inline T* chk(TensorView t, std::initializer_list<sglang::host::details::SizeRef> shape,
              sglang::host::SymbolicDevice& d) {
  sglang::host::TensorMatcher(shape).with_dtype<std::remove_const_t<T>>().with_device(d).verify(t);
  return dp<T>(t);
}
template <typename... P>
inline bool al16(const P*... p) { return ((uintptr_t(p) % 16 == 0) && ...); }
template <typename T, typename P>
SGL_DEVICE T ldv(const P* p) { return *reinterpret_cast<const T*>(p); }
template <typename T, typename P>
SGL_DEVICE void stv(P* p, T v) { *reinterpret_cast<T*>(p) = v; }
SGL_DEVICE uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
SGL_DEVICE void mc_store_16B(void* mc, const uint4& v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mc), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w) : "memory");
}
// mbarrier arrive/wait with a memory clobber, which stock sgl_kernel/mbarrier.cuh lacks
SGL_DEVICE void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(bar), "r"(bytes)
               : "memory");
}
SGL_DEVICE bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
// traps after sec s so a hang surfaces as an error
template <typename F>
SGL_DEVICE void spin_wait(F&& done, int sec = 60) {
  if (done()) return;
  const uint64_t deadline = globaltimer() + sec * 1000000000ull;
  while (!done()) {
    if (globaltimer() > deadline) __trap();
  }
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity, int sec = 60) {
  spin_wait([&] { return mbar_try_wait(bar, parity); }, sec);
}
SGL_DEVICE void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
SGL_DEVICE void ldsm_x4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
SGL_DEVICE void ldsm_x2(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
SGL_DEVICE void mma_bf16_16816(const uint32_t* a, const uint32_t* b, float* c) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
// layout 1 = 128B swizzle, 2 = 64B
SGL_DEVICE uint64_t gmma_desc(uint32_t a, uint32_t sbo = 1024, uint32_t layout = 1) {
  return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (uint64_t((sbo >> 4) & 0x3FFF) << 32) | (uint64_t(layout) << 62);
}
SGL_DEVICE uint32_t e4m3x2(float lo, float hi) {
  return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
// fp32, one bf16 rounding: the PTX --use_fast_math emits for stock's act_and_mul (ftz mul, ex2, add, div, mul)
SGL_DEVICE __nv_bfloat16 silu_mul(__nv_bfloat16 gate, __nv_bfloat16 up) {
  const float x = __bfloat162float(gate);
  const float y = __bfloat162float(up);
  float t, e, d, r, o;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(o) : "f"(y), "f"(r));
  return __float2bfloat16_rn(o);
}
#if defined(MS3_NS) || defined(MS6_NS)
#ifdef MS6_NS
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/arch/mma_sm90.hpp>
#include <cutlass/arch/barrier.h>
// swz = 128B swizzle; L2 fetch granularity (TMA L2_256B) unless l2_128
inline void tmap(CUtensorMap* m, CUtensorMapDataType dt, int rank, const void* ptr, const cuuint64_t (&dims)[5],
                 const cuuint64_t (&strides)[4], const cuuint32_t (&box)[5], bool swz, bool l2_128 = false) {
  static const auto enc = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint32_t estr[5] = {1, 1, 1, 1, 1};
  const int r = enc == nullptr ? -1 : int(enc(m, dt, rank, const_cast<void*>(ptr), dims, strides, box, estr,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B
                                              : CU_TENSOR_MAP_SWIZZLE_NONE, l2_128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                              : CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  sglang::host::RuntimeCheck(r == 0, "cuTensorMapEncodeTiled failed: ", r);
}
#define W4_TMA(n, c)                                                                                                   \
  asm volatile("cp.async.bulk.tensor." #n "d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {" c      \
               "}], [%2];" ::"r"(dst), "l"(map), "r"(bar), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4])      \
               : "memory")
template <typename... C>
SGL_DEVICE void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, C... c) {
  const int x[] = {c..., 0, 0, 0};
  if constexpr (sizeof...(C) == 2)
    W4_TMA(2, "%3, %4");
  else if constexpr (sizeof...(C) == 3)
    W4_TMA(3, "%3, %4, %5");
  else
    W4_TMA(5, "%3, %4, %5, %6, %7");
}
// d[I]: this thread's N / 2 fp32 accumulators
template <int N, size_t... I>
SGL_DEVICE void wgmma_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d, std::index_sequence<I...>) {
  using namespace cute;
  using Op = decltype(SM90::GMMA::rs_op_selector<bfloat16_t, bfloat16_t, float, Shape<_64, Int<N>, _16>>());
  Op::fma(a[0], a[1], a[2], a[3], desc, d[I]..., SM90::GMMA::ScaleOut(scale_d));
}
template <int J, int B, int I = 4, typename F>
SGL_DEVICE void for_frag(F&& f) {
#pragma unroll
  for (int j = 0; j < J; ++j)
#pragma unroll
    for (int b = 0; b < B; ++b)
#pragma unroll
      for (int i = 0; i < I; ++i) f(j, b, i);
}
// -> m16n8k16 A registers, times s.x (rows 0-7) and s.y (rows 8-15)
SGL_DEVICE void dequant_fp4_word(uint32_t q, uint32_t* a, __nv_bfloat162 s) {
  constexpr uint32_t kC = 0x88008800u, kM = 0x81C081C0u;
  const uint32_t u = q << 2;
  uint32_t w, w2;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(w) : "r"(u << 6), "r"(u), "n"(kC));
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(w2) : "r"(q), "r"(q >> 6), "n"(kC));
  a[0] = (w << 4) & kM;
  a[2] = w & kM;
  a[1] = (w2 << 4) & kM;
  a[3] = w2 & kM;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(a);
  const __nv_bfloat162 s0 = __bfloat162bfloat162(s.x), s1 = __bfloat162bfloat162(s.y);
  h[0] = __hmul2(h[0], s0);
  h[2] = __hmul2(h[2], s0);
  h[1] = __hmul2(h[1], s1);
  h[3] = __hmul2(h[3], s1);
}
// e4m3 scales in bytes 1 and 3 of q
SGL_DEVICE uint32_t e4m3_scales_bf16x2(int q) { return ((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4); }
#endif
struct Addr {
  int64_t a;
  template <typename T>
  operator T*() const { return reinterpret_cast<T*>(a); }
};
// zero-fills when slot < 0
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int slot) {
  asm volatile("{\n.reg .pred p;\nsetp.lt.s32 p, %2, 0;\ncp.async.cg.shared.global [%0], [%1], 16, p;\n}\n"
               ::"r"(dst), "l"(src), "r"(slot) : "memory");
}
// four loads in flight
template <typename I, typename F>
SGL_DEVICE void copy16(const uint4* src, I vecs, I i, I stride, F st) {
  for (; i + 3 * stride < vecs; i += 4 * stride) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = src[i + u * stride];
#pragma unroll
    for (int u = 0; u < 4; ++u) st(i + u * stride, v[u]);
  }
  for (; i < vecs; i += stride) st(i, src[i]);
}
SGL_DEVICE void mc_copy(const uint4* src, uint8_t* mc, int64_t vecs, int64_t i, int64_t stride) {
  copy16(src, vecs, i, stride, [&](int64_t j, uint4 v) { mc_store_16B(mc + j * 16, v); });
  __threadfence_system();
}
