#pragma once
#include <sgl_kernel/atomic.cuh>
#include <sgl_kernel/warp.cuh>
#include "ptx.cuh"
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
namespace muse_moe {
using namespace muse_ptx;
using sglang::device::atomic::ptx::load_acquire_s32;
using sglang::device::atomic::ptx::red_release_add_s32;
using sglang::device::warp::inclusive_sum;
using sglang::device::warp::reduce_sum;
constexpr int HD = MUSE_HIDDEN_SIZE;
constexpr int TOP_K = MUSE_TOP_K;
constexpr int LOCAL_EXPERTS = MUSE_LOCAL_EXPERTS;
static_assert(LOCAL_EXPERTS == 32, "the kernels give one warp lane per local expert");
constexpr int kSpareJobs = 8;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr uint32_t SCALE_BIAS8 = 0x5C005C00u;
constexpr int STRIP_CODES = 2048;
constexpr int STRIP_SC = MUSE_PACKED_SCALES ? 192 : 256;
constexpr int STRIP_BYTES = STRIP_CODES + STRIP_SC;
constexpr int PIECE_BYTES = 4 * STRIP_BYTES;
constexpr int UNIT_BYTES = 4 * PIECE_BYTES;
constexpr int K_CHUNKS = HD / 256;
constexpr int UNIT_STRIPS = 16;
constexpr int CTA_BARRIER = 1;
constexpr int JOIN_BARRIER = 2;
__host__ __device__ constexpr uint32_t scale_bias(int base) {
 return MUSE_PACKED_SCALES ? (0x5C00u + (uint32_t)base * 16u) * 0x10001u : SCALE_BIAS8;
}
__host__ __device__ constexpr bool scale_base_fits(int64_t base) {
 return MUSE_PACKED_SCALES ? (base >= 0 && base <= MUSE_SCALE_BYTE_MAX) : base < 0;
}
__device__ __forceinline__ int local_expert(int expert, int base, int nloc) {
 const int e = expert - base;
 return (unsigned)e < (unsigned)nloc ? e : -1;
}
__device__ __forceinline__ int uniform_warp_index(int tid) {
 return __shfl_sync(~0u, tid >> 5, 0);
}
__device__ __forceinline__ void spin_ge(const int* p, int target, unsigned ns) {
 wait_until([&] { return load_acquire_s32(p) >= target; }, [&](uint32_t) { __nanosleep(ns); });
}
template <typename T>
__device__ __forceinline__ T opaque(T x) {
 if constexpr (std::is_pointer_v<T>) {
  return reinterpret_cast<T>(opaque(reinterpret_cast<uintptr_t>(x)));
 } else if constexpr (sizeof(T) == 8) {
  asm volatile("" : "+l"(x));
 } else {
  asm volatile("" : "+r"(x));
 }
 return x;
}
__device__ __forceinline__ void mbar_expect(uint32_t bar_s, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar_s), "r"(bytes) : "memory");
}
constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ull;
constexpr uint64_t L2_EVICT_LAST = 0x14F0000000000000ull;
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar_s) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
        "l"(src),
        "r"(bytes),
        "r"(bar_s)
        : "memory");
}
__device__ __forceinline__ void
bulk_load_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar_s, uint64_t policy) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
   :
   : "r"(dst), "l"(src), "r"(bytes), "r"(bar_s), "l"(policy)
   : "memory");
}
__device__ __forceinline__ int atom_acq_rel_add(int* p, int v) {
 int old;
 asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
 return old;
}
__device__ __forceinline__ void proxy_async_global() {
 asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
__device__ __forceinline__ void st_keep_b32(void* a, uint32_t v) {
 asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "r"(v), "l"(L2_EVICT_LAST) : "memory");
}
template <bool KEEP = true>
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
 if constexpr (KEEP)
  st_keep_b32(a, __float_as_uint(v));
 else
  *a = v;
}
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
 const int p = a * c;
 int q = __float2int_rz((float)p * rG);
 if (q * G > p)
  --q;
 else if ((q + 1) * G <= p)
  ++q;
 return q;
}
__device__ __forceinline__ __nv_bfloat162 bdup_lo(uint32_t b) {
 return __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&b));
}
__device__ __forceinline__ __nv_bfloat162 bdup_hi(uint32_t b) {
 return __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&b));
}
__device__ __forceinline__ uint32_t bmul2_pair(uint32_t a, __nv_bfloat162 scale) {
 __nv_bfloat162 r = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&a), scale, __float2bfloat162_rn(0.f));
 return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dq_pair(uint32_t q0, uint32_t q1, uint32_t (&u0)[4], uint32_t (&u1)[4]) {
 constexpr uint32_t M = MUSE_CODE_BITS_MASK;
 const uint32_t p = __byte_perm(q0, q1, 0x6341u);
 u0[0] = q0 & M;
 u0[1] = (q0 << 6) & M;
 u0[2] = __funnelshift_l(q0, q0, 12) & M;
 asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(u0[3]) : "r"(q0 << 2), "r"(p), "n"(M));
 u1[0] = q1 & M;
 u1[1] = (q1 << 4) & M;
 u1[2] = __funnelshift_l(q1, q1, 10) & M;
 asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(u1[3]) : "r"(__funnelshift_l(q1, q1, 14)), "r"(p), "n"(M));
}
__device__ __forceinline__ uint32_t scale6_pair(uint32_t a, uint32_t b, int index) {
 if (index == 0) return a & 0x003F003Fu;
 if (index == 1) return (a >> 6) & 0x003F003Fu;
 const uint32_t high = __byte_perm(b, 0u, 0x4140u);
 if (index == 2) return ((a >> 12) & 0x000F000Fu) | ((high << 4) & 0x00300030u);
 return (high >> 2) & 0x003F003Fu;
}
__device__ __forceinline__ uint2 lane_scale_words(uint32_t scales, int lane) {
#if MUSE_PACKED_SCALES
 return make_uint2(lds_b32(scales + lane * 4), lds_h16(scales + 128 + lane * 2));
#else
 return lds_u2(scales + lane * 8);
#endif
}
__device__ __forceinline__ uint32_t lane_scale(uint2 s, int js, uint32_t bias, uint32_t k16) {
#if MUSE_PACKED_SCALES
 return scale6_pair(s.x, s.y, js) * k16 + bias;
#else
 return __byte_perm((js & 2) ? s.y : s.x, 0u, (js & 1) ? 0x4342u : 0x4140u) * k16 + bias;
#endif
}
__device__ __forceinline__ void
strip_scales(uint32_t strip, int lane, uint32_t bias, uint32_t k16, uint32_t (&sgp)[4]) {
 const uint2 s = lane_scale_words(strip + STRIP_CODES, lane);
#pragma unroll
 for (int js = 0; js < 4; ++js)
  sgp[js] = lane_scale(s, js, bias, k16);
}
__device__ __forceinline__ void scale_afrag(const uint32_t (&r)[4], uint32_t sgp, uint32_t (&a)[4]) {
 const __nv_bfloat162 lo = bdup_lo(sgp), hi = bdup_hi(sgp);
 a[0] = bmul2_pair(r[0], lo);
 a[1] = bmul2_pair(r[1], hi);
 a[2] = bmul2_pair(r[2], lo);
 a[3] = bmul2_pair(r[3], hi);
}
__device__ __forceinline__ void strip_afrag(uint4 q, const uint32_t (&sgp)[4], uint32_t (&a)[4][4]) {
 uint32_t r[4][4];
 dq_pair(q.x, q.y, r[0], r[1]);
 dq_pair(q.z, q.w, r[2], r[3]);
#pragma unroll
 for (int js = 0; js < 4; ++js)
  scale_afrag(r[js], sgp[js], a[js]);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
 return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
     ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ float silu_mul(float gate, float up) {
 return gate / (1.f + expf(-gate)) * up;
}
__device__ __forceinline__ float slot_sum_squares(const float* red, int lane, bool live) {
 static_assert(TOP_K == 8, "lane & 7 is the slot");
 return reduce_sum<8, 32>(live ? (red[lane] + red[lane + 32]) + (red[lane + 64] + red[lane + 96]) : 0.f);
}
__device__ __forceinline__ int gate_column(int position) {
 const int s = (position >> 4) & 15, c = position & 15;
 return (position & ~255) | (16 * (4 * ((c >> 1) & 3) + (s & 3)) + 4 * (s >> 2) + ((c & 1) | ((c >> 3) << 1)));
}
__device__ __forceinline__ size_t strip_offset(int expert, int strips, int strip, int kc) {
 const int unit = expert * (strips / UNIT_STRIPS) + (strip >> 4);
 return ((size_t)(unit * K_CHUNKS + kc) * 4 + ((strip >> 2) & 3)) * PIECE_BYTES + (size_t)(strip & 3) * STRIP_BYTES;
}
template <typename T>
__host__ __device__ constexpr size_t smem_header_bytes() {
 return ((sizeof(T) + 127) / 128) * 128;
}
template <int THREADS>
__device__ __forceinline__ void prefetch_rows_l2(const __nv_bfloat16* x, int rows) {
 for (int li = blockIdx.x * THREADS + threadIdx.x; li < rows * (HD * 2 / 128); li += gridDim.x * THREADS)
  prefetch_global_l2(reinterpret_cast<const char*>(x) + (size_t)li * 128);
}
constexpr int GEN_COUNTER = 3;
constexpr int ARRIVE_COUNTERS = 4;
constexpr int INDEX_HEADER_INTS = 8;
__device__ __forceinline__ int read_generation(const int* ctr) {
 return *reinterpret_cast<volatile const int*>(ctr + GEN_COUNTER);
}
__device__ __forceinline__ void clear_next_generation(int* ctr, int gen) {
 if (blockIdx.x == 0) ctr[ARRIVE_COUNTERS + ((gen + 1) & 1)] = 0;
}
__device__ __forceinline__ void grid_arrive(int* ctr, int gen, bool wait, unsigned sleep_ns) {
 int* arrived = ctr + ARRIVE_COUNTERS + (gen & 1);
 __threadfence();
 const int old = atomicAdd(arrived, 1);
 if (old == (int)gridDim.x - 1) atomicAdd(ctr + GEN_COUNTER, 1);
 if (wait) spin_ge(arrived, (int)gridDim.x, sleep_ns);
}
struct MoeCommonParams {
 const float* gs13;
 const float* gs2;
 const __nv_bfloat16* normw;
 const unsigned char* w13;
 const unsigned char* w2;
 const __nv_bfloat16* x;
 const int* topk_ids;
 const float* topk_w;
 int M, nloc, ebase;
 float eps;
 uint32_t scale_bias;
 int* ctr;
 int* done13;
 float* ybuf;
 __nv_bfloat16* out;
};
}
}
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/tuple.h>
namespace sglang {
namespace {
using TensorView = tvm::ffi::TensorView;
struct MoeScratch {
 int64_t ints, floats, bf16s;
 tvm::ffi::Tuple<int64_t, int64_t, int64_t> tuple() const {
  return tvm::ffi::Tuple<int64_t, int64_t, int64_t>(ints, floats, bf16s);
 }
 void verify(TensorView i, TensorView f, TensorView b) const {
  using namespace host;
  CHECK_HOST(i.size(0) >= ints) << "index scratch is too small";
  CHECK_HOST(f.size(0) >= floats) << "float scratch is too small";
  CHECK_HOST(b.size(0) >= bf16s) << "bf16 scratch is too small";
 }
};
struct MuseMoeCall {
 int64_t num_tokens;
 DLDevice device;
};
inline MuseMoeCall verify_moe_call(
  TensorView x,
  TensorView out,
  TensorView topk_ids,
  TensorView topk_weights,
  int64_t max_tokens,
  int64_t num_local_experts,
  int64_t scale_base) {
 using namespace host;
 using muse_moe::HD;
 using muse_moe::TOP_K;
 auto M = SymbolicSize{"num_tokens"};
 auto device = SymbolicDevice{};
 device.set_options<kDLCUDA>();
 TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(device).verify(x);
 TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(device).verify(out);
 TensorMatcher({M, TOP_K}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
 TensorMatcher({M, TOP_K}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
 const int64_t num_tokens = M.unwrap();
 CHECK_HOST(num_tokens >= 1 && num_tokens <= max_tokens) << "num_tokens is outside the kernel range";
 CHECK_HOST(num_local_experts >= 1 && num_local_experts <= muse_moe::LOCAL_EXPERTS) << "too many local experts";
 CHECK_HOST(muse_moe::scale_base_fits(scale_base)) << "scale base does not match this build";
 return {num_tokens, device.unwrap()};
}
struct MoeRunArgs {
 TensorView w13_scale, w2_scale, norm_weight, w13, w2;
 TensorView ints, floats, bf16s, x, topk_ids, topk_weights, out;
 double eps;
 int64_t num_local_experts, expert_base, scale_base, grid;
 MuseMoeCall call;
};
template <typename T>
inline T ptr(TensorView t) {
 return static_cast<T>(t.data_ptr());
}
inline void init_moe_params(muse_moe::MoeCommonParams& p, const MoeRunArgs& a) {
 p.gs13 = ptr<const float*>(a.w13_scale);
 p.gs2 = ptr<const float*>(a.w2_scale);
 p.normw = ptr<const bf16_t*>(a.norm_weight);
 p.w13 = ptr<const unsigned char*>(a.w13);
 p.w2 = ptr<const unsigned char*>(a.w2);
 p.x = ptr<const bf16_t*>(a.x);
 p.topk_ids = ptr<const int*>(a.topk_ids);
 p.topk_w = ptr<const float*>(a.topk_weights);
 p.M = static_cast<int>(a.call.num_tokens);
 p.nloc = static_cast<int>(a.num_local_experts);
 p.ebase = static_cast<int>(a.expert_base);
 p.eps = static_cast<float>(a.eps);
 p.scale_bias = muse_moe::scale_bias(static_cast<int>(a.scale_base));
 p.ctr = ptr<int*>(a.ints);
 p.ybuf = ptr<float*>(a.floats);
 p.out = ptr<bf16_t*>(a.out);
}
template <typename Impl, int MaxTokens>
struct MuseMoeEntry {
 static auto scratch() -> tvm::ffi::Tuple<int64_t, int64_t, int64_t> {
  return Impl::sizes().tuple();
 }
 static void run(
   TensorView w13_scale,
   TensorView w2_scale,
   TensorView norm_weight,
   TensorView w13,
   TensorView w2,
   TensorView ints,
   TensorView floats,
   TensorView bf16s,
   TensorView x,
   TensorView topk_ids,
   TensorView topk_weights,
   TensorView out,
   double eps,
   int64_t num_local_experts,
   int64_t expert_base,
   int64_t scale_base,
   int64_t grid) {
  const MuseMoeCall call =
    verify_moe_call(x, out, topk_ids, topk_weights, MaxTokens, num_local_experts, scale_base);
  Impl::sizes().verify(ints, floats, bf16s);
  Impl::launch({
    w13_scale, w2_scale, norm_weight, w13, w2, ints, floats, bf16s,
    x, topk_ids, topk_weights, out, eps, num_local_experts, expert_base, scale_base, grid, call,
  });
 }
};
}
}
