// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit
// f35a41e, muse_prefill_layer.py), licensed under the Apache License 2.0. F1
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
__device__ __forceinline__ void pdl_enter() {
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 asm volatile("griddepcontrol.wait;" ::: "memory");
}
namespace okc_moe {
constexpr int KS = 64;
constexpr int WBLK = 4608;
DEVI uint32_t smem_u32(const void *p) {
 return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
DEVI void mbar_init(uint32_t bar, uint32_t count) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count)
  : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
 asm volatile("{\n.reg .pred P1;\nWAIT_%=:\n"
  "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
  "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
  "r"(parity)
  : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
 uint64_t state;
 asm volatile("mbarrier.arrive.shared.b64 %0, [%1];"
  : "=l"(state)
  : "r"(bar)
  : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar),
  "r"(bytes)
  : "memory");
}
DEVI void prefetch_l2(const void *src, uint32_t bytes) {
 asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src),
  "r"(bytes)
  : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void *src, uint32_t bytes,
 uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
  "bytes [%0], [%1], %2, [%3];" ::"r"(dst),
  "l"(src), "r"(bytes), "r"(bar)
  : "memory");
}
DEVI void bulk_s2g(void *dst, uint32_t src, uint32_t bytes) {
 asm volatile(
  "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst),
  "r"(src), "r"(bytes)
  : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() {
 asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> DEVI void wg_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
DEVI void named_bar_sync(int id, int n) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
DEVI float stock_bf16(float x) {
 return __bfloat162float(__float2bfloat16_rn(x));
}
#ifndef OKC_MOE_SILU_APPROX
#define OKC_MOE_SILU_APPROX 0
#endif
DEVI float silu_fast(float x) {
#if OKC_MOE_SILU_APPROX
 float e, r;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
 asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
 return x * r;
#else
 return x / (1.f + expf(-x));
#endif
}
#ifndef OKC_MOE_SILU_LUT
#define OKC_MOE_SILU_LUT 1
#endif
__device__ float okc_silu_lut[65536];
__global__ void okc_silu_lut_init() {
 const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
 okc_silu_lut[i] = silu_fast(__uint_as_float(i << 16));
}
DEVI float silu_bf16(float g) {
#if OKC_MOE_SILU_LUT
 return __ldg(&okc_silu_lut[__float_as_uint(g) >> 16]);
#else
 return silu_fast(g);
#endif
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
 uint64_t d = 0;
 d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
 d |= (uint64_t)1 << 16;
 d |= (uint64_t)(1024 >> 4) << 32;
 d |= (uint64_t)1 << 62;
 return d;
}
template <int N>
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc,
 int scale_d);
template <>
DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc,
 int scale_d) {
 asm volatile(
  "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, "
  "%4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, "
  "%19}, %20, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
  "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
  "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc,
 int scale_d) {
 asm volatile(
  "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, "
  "%4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
  "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, "
  "%33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
  "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
  "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
  "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
  "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
  "+f"(d[31])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc,
 int scale_d) {
 asm volatile(
  "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, "
  "%4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
  "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, "
  "%33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
  "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
  "%61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
  "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
  "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
  "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
  "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
  "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
  "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
  "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]),
  "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
  "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
  "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
  "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
template <>
DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc,
 int scale_d) {
 asm volatile(
  "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, "
  "%4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, "
  "%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, "
  "%33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
  "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, "
  "%61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, "
  "%75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, "
  "%89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, "
  "%102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, "
  "%114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, "
  "%126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
  "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
  "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
  "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
  "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
  "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
  "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
  "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]),
  "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
  "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
  "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
  "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
  "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
  "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
  "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
  "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
  "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]),
  "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
  "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]),
  "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]),
  "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]),
  "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
  "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]),
  "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]),
  "+f"(d[126]), "+f"(d[127])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
DEVI uint32_t bf162_u32(__nv_bfloat162 v) {
 return *reinterpret_cast<uint32_t *>(&v);
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) {
 return *reinterpret_cast<__nv_bfloat162 *>(&v);
}
DEVI uint32_t scale_pair(uint32_t s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 uint32_t h2;
 asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n"
  : "=r"(h2)
  : "r"(s2));
 const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
 const __nv_bfloat162 pair =
  __floats2bfloat162_rn(f.x * 0x1p119f, f.y * 0x1p119f);
 return *reinterpret_cast<const uint32_t *>(&pair);
#endif
}
DEVI uint32_t scale_pair_sel(uint32_t w, int hi) {
 return scale_pair((w >> (16 * hi)) & 0xFFFF);
}
DEVI uint32_t opaque_zero() {
 uint32_t z;
 asm volatile("mov.u32 %0, 0;" : "=r"(z));
 return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4],
 uint32_t m16 = 16u, uint32_t m64 = 64u) {
 const __nv_bfloat162 s = u32_bf162(sb);
 const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
 constexpr uint32_t M = 0x81C081C0u;
 const uint32_t r0 = q & M;
 const uint32_t r1 = (q * m16) & M;
 const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
 const uint32_t r3 =
  ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
 a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
 a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
 a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
 a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}
struct Args {
 const uint8_t *wrep;
 const uint8_t *xt;
 const int4 *tiles;
 const int *ntiles;
 const float *gscale;
 uint8_t *out;
 int NT;
 int *counter;
 uint32_t mul16,
  mul64;
};
#ifndef OKC_MOE_SILU_OFFLOAD
#define OKC_MOE_SILU_OFFLOAD 1
#endif
#ifndef OKC_MOE_NSLOT
#define OKC_MOE_NSLOT (OKC_MOE_SILU_OFFLOAD ? 3 : 4)
#endif
constexpr int SLOT = 43008;
constexpr int NSLOT = OKC_MOE_NSLOT;
constexpr int STG_BYTES = 45056;
constexpr int SILU_STG = 128 * 272;
constexpr int SILU_GU = 256 * 256;
static_assert(1024 + NSLOT * SLOT +
 (OKC_MOE_SILU_OFFLOAD ? SILU_STG + SILU_GU : STG_BYTES) +
 1023 <=
 227 * 1024,
 "fused MoE shared memory exceeds 227 KiB");
#define MOE_KPS32 4
#define MOE_KPS64 2
#define MOE_KPS128 2
#define MOE_GROUP4_MAX \
 128
DEVI int kps_for(int n) {
 return n >= 160 ? 1
  : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128));
}
static_assert(MOE_KPS32 * (32 * 128 + WBLK) <= SLOT && 64 % MOE_KPS32 == 0,
 "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * (64 * 128 + WBLK) <= SLOT && 64 % MOE_KPS64 == 0,
 "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * (128 * 128 + WBLK) <= SLOT && 64 % MOE_KPS128 == 0,
 "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + WBLK <= SLOT, "N=256 stage does not fit a ring slot");
DEVI void enqueue_out(volatile long long *pubq, void *dst, int *done, int kind,
 int amount) {
 volatile int *cnt = reinterpret_cast<volatile int *>(pubq) - 3;
 const int n = *cnt;
 volatile long long *e = pubq + 4 * (n & 7);
 e[0] = (long long)dst;
 e[1] = (long long)done;
 reinterpret_cast<volatile int *>(e)[4] = kind;
 reinterpret_cast<volatile int *>(e)[5] = amount;
 *cnt = n + 1;
 asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(
   smem_u32((const void *)(pubq - 2))),
  "r"(n + 1)
  : "memory");
}
DEVI void wait_staging_free(volatile long long *pubq) {
 const int n = *(reinterpret_cast<volatile int *>(pubq) - 3);
 const uint32_t a = smem_u32(
  (const void *)(reinterpret_cast<volatile int *>(pubq) - 2));
 while (true) {
  int f;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
   : "=r"(f)
   : "r"(a)
   : "memory");
  if (f >= n)
   break;
 }
}
DEVI volatile int *silu_ctl(volatile long long *pubq) {
 return reinterpret_cast<volatile int *>(pubq) - 32;
}
DEVI int ld_acquire_s(volatile int *p) {
 int v;
 asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
  : "=r"(v)
  : "r"(smem_u32((const void *)p))
  : "memory");
 return v;
}
DEVI void st_release_s(volatile int *p, int v) {
 asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(
   smem_u32((const void *)p)),
  "r"(v)
  : "memory");
}
DEVI void silu_wait_idle(volatile long long *pubq) {
 volatile int *c = silu_ctl(pubq);
 const int n = c[0];
 while (ld_acquire_s(c + 1) < n) {
 }
}
DEVI uint32_t silu_mul_bf16x2(uint32_t g, uint32_t u) {
 const float h0 = silu_bf16(__uint_as_float(g << 16)) *
  __uint_as_float(u << 16);
 const float h1 = silu_bf16(__uint_as_float(g & 0xffff0000u)) *
  __uint_as_float(u & 0xffff0000u);
 return bf162_u32(__floats2bfloat162_rn(h0, h1));
}
DEVI void silu_worker(volatile long long *pubq, uint8_t *stg) {
 volatile int *c = silu_ctl(pubq);
 const uint8_t *gu = stg + SILU_STG;
 const int it = threadIdx.x & 63;
 for (int seen = 0;; ++seen) {
  while (ld_acquire_s(c) <= seen) {
   if (ld_acquire_s(c + 2))
    return;
   __nanosleep(64);
  }
  const int bytes = c[8];
  void *dst = (void *)*reinterpret_cast<volatile long long *>(c + 4);
  int *done = (int *)*reinterpret_cast<volatile long long *>(c + 6);
  if (it == 0)
   wait_staging_free(pubq);
  named_bar_sync(2, 64);
  for (int o = it * 16; o < bytes; o += 64 * 16) {
   const uint4 g = *reinterpret_cast<const uint4 *>(gu + o);
   const uint4 u = *reinterpret_cast<const uint4 *>(gu + bytes + o);
   uint4 h;
   h.x = silu_mul_bf16x2(g.x, u.x);
   h.y = silu_mul_bf16x2(g.y, u.y);
   h.z = silu_mul_bf16x2(g.z, u.z);
   h.w = silu_mul_bf16x2(g.w, u.w);
   *reinterpret_cast<uint4 *>(stg + o) = h;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_bar_sync(2, 64);
  if (it == 0) {
   enqueue_out(pubq, dst, done, 0, bytes);
   st_release_s(c + 1, seen + 1);
  }
 }
}
#define MOE_CB 128
#define MOE_FUSED_THREADS 384
template <int N, int CB = 128>
DEVI void consumer_item(const Args &p, uint8_t *ring, uint8_t *stg,
 uint32_t bars, int &slot, uint32_t &ph, int e, int row0,
 int ntile, bool GATED, int *done = nullptr,
 volatile long long *pubq = nullptr) {
#define MOE_IMAD_MAXN \
  64
 const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
 const uint32_t m16 =
  N <= MOE_IMAD_MAXN ? p.mul16 : 16u + zz_;
 const uint32_t m64 =
  N <= MOE_IMAD_MAXN ? p.mul64 : 64u + zz_;
 constexpr int KPS =
  N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
 constexpr int XB = N * 128;
 const int ctid = threadIdx.x - CB;
 const int wg = ctid >> 7;
 const int w = (ctid >> 5) & 3;
 const int lane = ctid & 31;
 const int g = lane >> 2, t = lane & 3;
 constexpr bool GROUP4 = N <= MOE_GROUP4_MAX;
 constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
 float acc[128];
 float acc2[128];
 float acc3[128], acc4[128];
#pragma unroll
 for (int i = 0; i < N / 2; ++i)
  acc[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i)
  acc2[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i)
  acc3[i] = 0.f;
#pragma unroll
 for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i)
  acc4[i] = 0.f;
 uint32_t afrag[GROUP4 ? 8 : 2][4];
 int prev = -1;
 const int woff = ((wg * 4 + w) * 32 + lane) * 16,
  soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
 mbar_wait(bars + 8 * slot, ph);
 uint4 nwq =
  *reinterpret_cast<const uint4 *>(ring + slot * SLOT + KPS * XB + woff);
 uint2 nsc =
  *reinterpret_cast<const uint2 *>(ring + slot * SLOT + KPS * XB + soff);
 for (int it = 0; it < KS / KPS; ++it) {
  uint8_t *st = ring + slot * SLOT;
  const uint8_t *wbase = st + KPS * XB + woff;
  const uint8_t *sbase = st + KPS * XB + soff;
  const uint64_t dbase = desc_sw128(smem_u32(st));
  if (it > 0) {
   mbar_wait(bars + 8 * slot, ph);
   nwq = *reinterpret_cast<const uint4 *>(wbase);
   nsc = *reinterpret_cast<const uint2 *>(sbase);
  }
#pragma unroll
  for (int kk = 0; kk < KPS; ++kk) {
   const uint4 wq = nwq;
   const uint2 sc = nsc;
   if (kk + 1 < KPS) {
    nwq = *reinterpret_cast<const uint4 *>(wbase + (kk + 1) * WBLK);
    nsc = *reinterpret_cast<const uint2 *>(sbase + (kk + 1) * WBLK);
   }
   const uint64_t desc = dbase + (uint64_t)((kk * XB) >> 4);
   if constexpr (GROUP4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0   ? wq.x
      : j == 1 ? wq.y
      : j == 2 ? wq.z
      : wq.w;
     const uint32_t sw =
      j < 2 ? sc.x : sc.y;
     convert8(q, scale_pair_sel(sw, j & 1),
      afrag[(kk & 1) * 4 + j], m16, m64);
    }
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
     wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2)
       : ((j & 1) ? acc3 : acc))
      : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
      afrag[(kk & 1) * 4 + j], desc + 2 * j,
      1);
    wg_commit();
    wg_wait<1>();
    if (kk == 0 && prev >= 0)
     mbar_arrive(bars + 8 * NSLOT + 8 * prev);
   } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0   ? wq.x
      : j == 1 ? wq.y
      : j == 2 ? wq.z
      : wq.w;
     const uint32_t sw =
      j < 2 ? sc.x : sc.y;
     convert8(q, scale_pair_sel(sw, j & 1), afrag[j & 1], m16, m64);
     wg_fence();
     wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
     wg_commit();
     wg_wait<1>();
     if (kk == 0 && j == 0 && prev >= 0)
      mbar_arrive(bars + 8 * NSLOT + 8 * prev);
    }
   }
  }
  prev = slot;
  if (++slot == NSLOT) {
   slot = 0;
   ph ^= 1;
  }
 }
 wg_wait<0>();
 mbar_arrive(bars + 8 * NSLOT + 8 * prev);
 if constexpr (NACC > 3) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
 } else if constexpr (NACC > 2) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc[i] = (acc[i] + acc2[i]) + acc3[i];
 } else if constexpr (NACC > 1) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc[i] += acc2[i];
 }
 const float cs = p.gscale[e] * 128.f;
 if (pubq && ctid == 0) {
  if (OKC_MOE_SILU_OFFLOAD)
   silu_wait_idle(pubq);
  if (!OKC_MOE_SILU_OFFLOAD || !GATED)
   wait_staging_free(pubq);
 }
 named_bar_sync(
  1, 256);
 if (OKC_MOE_SILU_OFFLOAD && GATED && pubq) {
  const int q = wg * 4 + w;
  uint8_t *gu = stg + SILU_STG;
#pragma unroll
  for (int j4 = 0; j4 < N / 32; ++j4) {
   uint32_t rg[4], ru[4];
#pragma unroll
   for (int u = 0; u < 4; ++u) {
    const int jj = 4 * j4 + u;
    rg[u] = bf162_u32(
     __floats2bfloat162_rn(acc[4 * jj] * cs, acc[4 * jj + 1] * cs));
    ru[u] = bf162_u32(
     __floats2bfloat162_rn(acc[4 * jj + 2] * cs, acc[4 * jj + 3] * cs));
   }
   const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
   const uint32_t addr = smem_u32(gu + tokr * 128 + ((q ^ rr) << 4));
   asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, "
    "%2, %3, %4};" ::"r"(addr),
    "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3])
    : "memory");
   asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, "
    "%2, %3, %4};" ::"r"(addr + N * 128),
    "r"(ru[0]), "r"(ru[1]), "r"(ru[2]), "r"(ru[3])
    : "memory");
  }
  named_bar_sync(1, 256);
  if (ctid == 0) {
   volatile int *c = silu_ctl(pubq);
   *reinterpret_cast<volatile long long *>(c + 4) =
    (long long)(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
   *reinterpret_cast<volatile long long *>(c + 6) = (long long)done;
   c[8] = N * 128;
   st_release_s(c, c[0] + 1);
  }
 } else if (GATED) {
  const int q = wg * 4 + w;
#pragma unroll
  for (int j4 = 0; j4 < N / 32; ++j4) {
   uint32_t r[4];
#pragma unroll
   for (int u = 0; u < 4; ++u) {
    const int jj = 4 * j4 + u;
    const float h0 = silu_bf16(stock_bf16(acc[4 * jj] * cs)) *
     stock_bf16(acc[4 * jj + 2] * cs);
    const float h1 = silu_bf16(stock_bf16(acc[4 * jj + 1] * cs)) *
     stock_bf16(acc[4 * jj + 3] * cs);
    r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
   }
   const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
   const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
   asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, "
    "%2, %3, %4};" ::"r"(addr),
    "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
    : "memory");
  }
  if (pubq) {
   asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
   named_bar_sync(1, 256);
   if (ctid == 0)
    enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128,
     done, 0, N * 128);
  } else {
   named_bar_sync(1, 256);
   uint4 *dst = reinterpret_cast<uint4 *>(p.out + (size_t)row0 * 8192 +
    (size_t)ntile * N * 128);
   const uint4 *src = reinterpret_cast<const uint4 *>(stg);
   for (int i = ctid; i < N * 8; i += 256)
    dst[i] = src[i];
   if (done) {
    __threadfence();
    named_bar_sync(1, 256);
    if (ctid == 0)
     atomicAdd(done, 1);
   }
  }
 } else {
  const int c0 = (wg * 4 + w) * 16 + g;
  auto gemm2_half = [&]<int half, int NJ>() {
   if (half)
    named_bar_sync(
     1, 256);
   if constexpr (NJ >= 2) {
#pragma unroll
    for (int j2 = 0; j2 < NJ / 2; ++j2) {
     uint32_t r[4];
#pragma unroll
     for (int u = 0; u < 2; ++u) {
      const int ai = 4 * (2 * j2 + u + half * 16);
      r[2 * u] = bf162_u32(
       __floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
      r[2 * u + 1] = bf162_u32(
       __floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
     }
     const int m = lane >> 3, rr = lane & 7;
     const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
     const uint32_t addr =
      smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
     asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], "
      "{%1, %2, %3, %4};" ::"r"(addr),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
      : "memory");
    }
   } else {
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
     for (int b = 0; b < 2; ++b) {
      const int tl = 8 * jj + 2 * t + b;
      const int ai = 4 * (jj + half * 16) + b;
      __nv_bfloat16 *r =
       reinterpret_cast<__nv_bfloat16 *>(stg + tl * 272);
      r[c0] = __float2bfloat16_rn(acc[ai] * cs);
      r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
     }
    }
   }
   constexpr int ntok = 8 * NJ;
   if (pubq && half == (N > 128 ? 1 : 0)) {
    named_bar_sync(1, 256);
    if (ctid == 0)
     enqueue_out(
      pubq,
      p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2,
      done, 1, ntok);
   } else {
    named_bar_sync(1, 256);
    for (int i = ctid; i < ntok * 16; i += 256) {
     const int tl = i >> 4, c = i & 15;
     *reinterpret_cast<uint4 *>(
      p.out +
      ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 +
      c * 16) =
      *reinterpret_cast<const uint4 *>(stg + tl * 272 + c * 16);
    }
   }
  };
  gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
  if constexpr (N > 128)
   gemm2_half.template operator()<1, (N - 128) / 8>();
 }
}
struct FusedArgs {
 Args g1, g2;
 int *done;
 int flags;
};
template <bool SKIP_EMPTY = false>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1)
moe_fused_persistent(FusedArgs fa) {
 pdl_enter();
 if constexpr (SKIP_EMPTY) {
  if (*fa.g1.ntiles == 0) return;
 }
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 const uint32_t raw = smem_u32(smem_raw);
 const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
 uint8_t *base = smem_raw + pad;
 const uint32_t bars = smem_u32(base);
 const uint32_t ibar = bars + 16 * NSLOT;
 volatile int *iring = reinterpret_cast<volatile int *>(base + 512);
 uint8_t *ring = base + 1024;
 uint8_t *stg = ring + NSLOT * SLOT;
 volatile long long *pubq = reinterpret_cast<volatile long long *>(base + 256);
 if (threadIdx.x == 0) {
  *reinterpret_cast<volatile int *>(base + 240) = 0;
  *reinterpret_cast<volatile int *>(base + 244) = 0;
  *reinterpret_cast<volatile int *>(base + 248) = 0;
  if (OKC_MOE_SILU_OFFLOAD) {
   volatile int *c = silu_ctl(reinterpret_cast<volatile long long *>(base + 256));
   c[0] = 0;
   c[1] = 0;
   c[2] = 0;
  }
  for (int s = 0; s < NSLOT; ++s) {
   mbar_init(bars + 8 * s, 1);
   mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);
  }
  for (int k = 0; k < 2; ++k) {
   mbar_init(ibar + 8 * k, 1);
   mbar_init(ibar + 16 + 8 * k, 256);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 const int nt = *fa.g1.ntiles;
 const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
 int slot = 0;
 uint32_t ph = 0;
 if (threadIdx.x < 128) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  if (threadIdx.x == 0) {
   int k = 0;
   uint32_t iph = 0;
   while (true) {
    mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
    const int item = atomicAdd(fa.g1.counter, 1);
    iring[k] = item;
    mbar_arrive(ibar + 8 * k);
    if (item >= nitems)
     break;
    const bool second = item >= n1;
    const Args &p = second ? fa.g2 : fa.g1;
    const int it2 = second ? item - n1 : item;
    const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
    const int4 ti = p.tiles[tile];
    const int e = ti.x, row0 = ti.y, n = ti.z;
    if (second) {
     const int need = fa.g1.NT;
     int v;
     while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];"
       : "=r"(v)
       : "l"(fa.done + tile)
       : "memory");
      if (v >= need)
       break;
      __nanosleep(64);
     }
     asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    const int kps = kps_for(n);
    const uint32_t xb = n * 128;
    const uint8_t *wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
    const uint8_t *xsrc = p.xt + (size_t)row0 * 8192;
    prefetch_l2(wsrc, kps * WBLK);
    for (int it = 0; it < KS / kps; ++it) {
     if (it + 1 < KS / kps)
      prefetch_l2(wsrc + (size_t)(it + 1) * kps * WBLK,
       kps * WBLK);
     mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
     const uint32_t full = bars + 8 * slot;
     const bool lx = !(fa.flags & 1) || it < NSLOT,
      lw = !(fa.flags & 2) || it < NSLOT;
     mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * WBLK : 0) +
      (!lx && !lw ? 16 : 0));
     const uint32_t dst = smem_u32(ring + slot * SLOT);
     if (lx)
      bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
     if (lw)
      bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK,
       full);
     if (!lx && !lw)
      bulk_g2s(dst, xsrc, 16, full);
     if (++slot == NSLOT) {
      slot = 0;
      ph ^= 1;
     }
    }
    k ^= 1;
    if (k == 0)
     iph ^= 1;
   }
  } else if (OKC_MOE_SILU_OFFLOAD && threadIdx.x >= 64) {
   silu_worker(pubq, stg);
  } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
   const int lane = threadIdx.x - 32;
   const uint32_t stg_s = smem_u32(stg);
   int seen = 0;
   while (true) {
    int r = 0;
    asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
     : "=r"(r)
     : "r"(smem_u32(base + 240))
     : "memory");
    r = __shfl_sync(
     0xffffffffu, r,
     0);
    const int avail = r < 0 ? -r - 1 : r;
    while (seen < avail) {
     volatile long long *e = pubq + 4 * (seen & 7);
     uint8_t *dst = reinterpret_cast<uint8_t *>(e[0]);
     int *d = reinterpret_cast<int *>(e[1]);
     const int kind = reinterpret_cast<volatile int *>(e)[4],
      amount = reinterpret_cast<volatile int *>(e)[5];
     if (kind ==
      0) {
      if (lane == 0) {
       bulk_s2g(dst, stg_s, amount);
       asm volatile("cp.async.bulk.commit_group;" ::: "memory");
       asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
     } else {
      for (int i = lane; i < amount * 16; i += 32) {
       const int tl = i >> 4, c = i & 15;
       *reinterpret_cast<uint4 *>(dst + (size_t)tl * 8192 + c * 16) =
        *reinterpret_cast<const uint4 *>(stg + tl * 272 + c * 16);
      }
     }
     __syncwarp();
     asm volatile(
      "st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)),
      "r"(seen + 1)
      : "memory");
     if (lane == 0) {
      if (d) {
       if (kind ==
        0) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
       }
       asm volatile("fence.acq_rel.gpu;" ::: "memory");
       atomicAdd(d, 1);
      }
     }
     ++seen;
    }
    if (r < 0)
     break;
    __nanosleep(64);
   }
   asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
 } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  int k = 0;
  uint32_t iph = 0;
  volatile long long *pq = pubq;
  while (true) {
   mbar_wait(ibar + 8 * k, iph);
   const int item = iring[k];
   named_bar_sync(1, 256);
   mbar_arrive(ibar + 16 + 8 * k);
   if (item >= nitems) {
    if (threadIdx.x == MOE_CB) {
     if (OKC_MOE_SILU_OFFLOAD) {
      silu_wait_idle(pq);
      st_release_s(silu_ctl(pq) + 2, 1);
     }
     const int pubn = *reinterpret_cast<volatile int *>(base + 244);
     asm volatile(
      "st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)),
      "r"(-(pubn + 1))
      : "memory");
    }
    break;
   }
   k ^= 1;
   if (k == 0)
    iph ^= 1;
   const bool first = item < n1;
   const Args &p = first ? fa.g1 : fa.g2;
   const int it2 = first ? item : item - n1;
   const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
   const int4 ti = p.tiles[tile];
   int *dn = first ? fa.done + tile : nullptr;
   switch (ti.z) {
    case 32:
    consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y,
     ntile, first, dn, pq);
    break;
    case 64:
    consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y,
     ntile, first, dn, pq);
    break;
    case 128:
    consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y,
     ntile, first, dn, pq);
    break;
    default:
    consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y,
     ntile, first, dn, pq);
    break;
   }
  }
 }
}
DEVI int rem_tile(int r) {
 if (r == 0)
  return 0;
 if (r <= 32)
  return 32;
 if (r <= 64)
  return 64;
 return r <= 128 ? 128 : 256;
}
#define MOE_SPLIT_REM 1
DEVI void rem_tiles(int r, int &na, int &nb) {
 if (MOE_SPLIT_REM && r > 128 && r <= 192) {
  na = 128;
  nb = rem_tile(r - 128);
 } else {
  na = rem_tile(r);
  nb = 0;
 }
}
DEVI void plan_warp(const int *__restrict__ counts, int *__restrict__ offsets,
 int4 *__restrict__ tiles, int *__restrict__ ntiles,
 int *__restrict__ rows_per_expert, int order, int e) {
 const int c = counts[e];
 const int full = c >> 8, r = c & 255;
 int nr, nb;
 rem_tiles(r, nr, nb);
 const int rows = full * 256 + nr + nb;
 const int nt = full + (nr > 0) + (nb > 0);
 int cnt[10];
 cnt[0] = rows;
#pragma unroll
 for (int k = 0; k < 8; ++k)
  cnt[1 + k] =
  (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
 cnt[9] = nt;
 int incl[10];
#pragma unroll
 for (int k = 0; k < 10; ++k) {
  int v = cnt[k];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
   const int a2 = __shfl_up_sync(0xffffffffu, v, o);
   if (e >= o)
    v += a2;
  }
  incl[k] = v;
 }
 int tot[10];
#pragma unroll
 for (int k = 0; k < 10; ++k)
  tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
 const int r0 = incl[0] - rows;
 offsets[e] = r0;
 rows_per_expert[e] = rows;
 if (e == 31)
  *ntiles = tot[9];
 if (order == 0) {
  const int t0 = incl[9] - nt;
  for (int i = 0; i < full; ++i)
   tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr)
   tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  if (nb)
   tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
  return;
 }
 int cbase[8];
 {
  int acc = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   cbase[k] = (k == 6) ? 0 : acc;
   acc = (k == 5) ? 0 : acc + tot[1 + k];
  }
 }
 const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6],
  S = tot[7] + tot[8];
 auto pos_big = [&](int k) -> int {
  if (order == 1 || B == 0)
   return k;
  return k + min(S, (4 * k * S) / (5 * B));
 };
 auto pos_small = [&](int j) -> int {
  if (order == 1)
   return B + j;
  if (B == 0)
   return j;
  const int lim = (4 * S) / 5;
  const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
  return j + bb;
 };
 const int p256 = cbase[0] + incl[1] - cnt[1];
 for (int i = 0; i < full; ++i)
  tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
 if (nr == 256)
  tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
 for (int k = 1; k < 6; ++k)
  if (nr == 256 - 32 * k)
   tiles[pos_big(cbase[k] + incl[1 + k] - 1)] =
  make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
 if (nr == 64)
  tiles[pos_small(cbase[6] + incl[7] - 1)] =
  make_int4(e, r0 + 256 * full, 64, r);
 if (nr == 32)
  tiles[pos_small(cbase[7] + incl[8] - 1)] =
  make_int4(e, r0 + 256 * full, 32, r);
 if (nb == 64)
  tiles[pos_small(cbase[6] + incl[7] - 1)] =
  make_int4(e, r0 + 256 * full + nr, 64, r - nr);
 if (nb == 32)
  tiles[pos_small(cbase[7] + incl[8] - 1)] =
  make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}
template <typename Id>
__global__ void moe_routes_init_kernel(
 const Id* ids, const int* emap, int* lid, int* pos, int* counts, int routes) {
 __shared__ int count[32];
 const int tid = threadIdx.x;
 if (tid < 32) count[tid] = 0;
 __syncthreads();
 for (int i = tid; i < routes; i += blockDim.x) {
  const int gid = (int)ids[i];
  const int local = gid >= 0 ? emap[gid] : -1;
  const int rank = local >= 0 ? atomicAdd(count + local, 1) : 0;
  lid[i] = local;
  pos[i] = rank;
 }
 __syncthreads();
 if (tid < 32) counts[tid] = count[tid];
}
#define MOE_GATHER_MINB 1
#define MOE_PADFILL_PARTS \
 8
DEVI void moe_gather_body(
 const __nv_bfloat16 *__restrict__ p,
 const int *__restrict__ lid, const int *__restrict__ pos,
 const int *__restrict__ counts,
 uint8_t *__restrict__ xt, int *__restrict__ rrow, int T, int tok,
 int *__restrict__ offsets_out, int4 *__restrict__ tiles,
 int *__restrict__ ntiles, int *__restrict__ rows_out,
 int order, int *__restrict__ counters = nullptr, int ncounters = 0) {
 const int tid = threadIdx.x;
 if (counters != nullptr)
  for (int i = blockIdx.x * blockDim.x + tid; i < ncounters;
   i += gridDim.x * blockDim.x)
  counters[i] = 0;
 __shared__ int off_s[32];
 if (tid < 32) {
  const int c = counts[tid];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, nr, nb);
  const int rows = full * 256 + nr + nb;
  int v = rows;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
   const int a2 = __shfl_up_sync(0xffffffffu, v, o);
   if (tid >= o)
    v += a2;
  }
  off_s[tid] = v - rows;
  if (tok == 0)
   plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
 }
 const int *offsets = off_s;
 if (tok >= T) {
  __syncthreads();
  const int idx = tok - T, e = idx / MOE_PADFILL_PARTS,
   part = idx % MOE_PADFILL_PARTS;
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  rem_tiles(r, nr, nb);
#pragma unroll
  for (int q = 0; q < 2; ++q) {
   const int n = q ? nb : nr;
   if (n == 0)
    continue;
   const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
   const int used = q ? r - nr : (r < nr ? r : nr);
   for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
    for (int i = tid; i < 64 * 8; i += 256) {
     const int stg = i >> 3, ch = i & 7;
     *reinterpret_cast<uint4 *>(xt + (size_t)r0 * 8192 +
      (size_t)stg * n * 128 + lr * 128 +
      ch * 16) = make_uint4(0, 0, 0, 0);
    }
   }
  }
  return;
 }
 const uint4 *src =
  reinterpret_cast<const uint4 *>(p + (size_t)tok * 4096 + tid * 16);
 uint4 v0 = src[0], v1 = src[1];
 __shared__ long long mrow[8];
 __shared__ int mn[8], mlr[8];
 __syncwarp();
 if (tid < 8) {
  const int k = tid;
  const int l = lid[tok * 8 + k];
  if (l < 0) {
   rrow[tok * 8 + k] = -1;
   mn[k] = 0;
  } else {
   const int ps = pos[tok * 8 + k];
   const int c = counts[l];
   const int full = c >> 8, r = c & 255;
   int nr, nb;
   rem_tiles(r, nr, nb);
   const int tl = ps >> 8;
   int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
   if (tl >= full && nb && lr >= nr) {
    row0 += nr;
    lr -= nr;
    n = nb;
   }
   rrow[tok * 8 + k] = row0 + lr;
   mrow[k] = (long long)row0 * 8192 + lr * 128;
   mn[k] = n;
   mlr[k] = lr;
  }
 }
 uint32_t outw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
 __syncthreads();
 const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  const int n = mn[k];
  if (n == 0)
   continue;
  const int lr = mlr[k];
  uint8_t *rowp = xt + mrow[k] + (size_t)stg * n * 128;
  const int x = lr & 7;
  *reinterpret_cast<uint4 *>(rowp + ((ch0 ^ x) << 4)) =
   make_uint4(outw[0], outw[1], outw[2], outw[3]);
  *reinterpret_cast<uint4 *>(rowp + (((ch0 + 1) ^ x) << 4)) =
   make_uint4(outw[4], outw[5], outw[6], outw[7]);
 }
}
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(
 const __nv_bfloat16* p, const int* lid, const int* pos,
 const int* counts, uint8_t* xt, int* rrow, int T,
 int* offsets, int4* tiles, int* nt,
 int* rows, int order, int* counters,
 int ncounters) {
 pdl_enter();
 moe_gather_body(p, lid, pos, counts, xt, rrow, T, blockIdx.x,
  offsets, tiles, nt, rows, order,
  counters, ncounters);
}
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_shadow_gather_kernel(
 const __nv_bfloat16* p, const int* lid, const int* pos, const int* counts,
 uint8_t* xt, int* rrow, int T, int* offsets, int4* tiles, int* nt, int* rows,
 int order, const int* slots) {
 pdl_enter();
 if (slots[0] < 0) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *nt = 0;
  return;
 }
 for (int tok = blockIdx.x; tok < T + 32 * MOE_PADFILL_PARTS; tok += gridDim.x) {
  moe_gather_body(p, lid, pos, counts, xt, rrow, T, tok,
   offsets, tiles, nt, rows, order);
  __syncthreads();
 }
}
}
