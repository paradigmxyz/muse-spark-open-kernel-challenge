// Muse Spark NVFP4 routed experts, large-T prefill path on SM90 (patch 07; team AkshitPareek, Open Kernel Challenge 2026).
//
// Third-party code, used under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0): everything from
// the "Grouped NVFP4 x BF16 expert GEMM" comment down to the end of namespace okc_moe, and the okc_launch / k_moe_*
// launchers after it, is vjeux's prefill-layer MoE (https://github.com/vjeux/okc-2026, muse_prefill_layer.py v116s,
// Copyright (c) vjeux), modified by team AkshitPareek only as follows (all marked "okc7"): every spin wait is bounded
// (trap past the limit), the gather skips the pre-expert RMSNorm when its weight pointer is null, and the launchers of
// unused kernels are left out. Namespace okc7 at the end (deterministic route, weight repack, torch bindings) is ours.
//
// The repack turns the OKC MoE's one lossless NVFP4 copy (moe_fused.py _wgs_copy: WGS stages, KPERM K order, DQ8 bit
// layout) into vjeux's layout ([E][N/128][64 k-stages][4096 code bytes | 512 scale bytes], DQ7 bit layout) for the
// experts a call touches, every call, into a reused buffer: a permutation of codes and scale bytes, so exact.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#define OKC_PDL 1
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
#ifndef OKC7_SPIN_NS
#define OKC7_SPIN_NS 4000000000ull
#endif
#ifndef OKC7_MBAR_TRIES
#define OKC7_MBAR_TRIES 16777216u
#endif
__device__ __forceinline__ unsigned long long okc7_now() {
unsigned long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
__device__ __forceinline__ void okc7_spin_check(unsigned long long t0) {
if (okc7_now() - t0 > OKC7_SPIN_NS) __trap();
}
#ifndef OKC_PDL
#define OKC_PDL 0
#endif
__device__ __forceinline__ void pdl_enter() {
#if OKC_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
#ifndef MOE_PROXY_FENCE
#define MOE_PROXY_FENCE 0
#endif
#ifndef MOE_SYNCWARP_RELEASE
#define MOE_SYNCWARP_RELEASE 0
#endif
#ifndef MOE_ALLLANE_RELEASE
#define MOE_ALLLANE_RELEASE 1
#endif
#define REL_LANES (MOE_ALLLANE_RELEASE ? 32 : 1)
namespace okc_moe {
constexpr int KS = 64;
constexpr int WBLK = 4608;
#ifndef OKC7_L02
#define OKC7_L02 0
#endif
#ifndef OKC7_PROBE_DQ7
#define OKC7_PROBE_DQ7 0
#endif
#ifndef OKC7_PROBE_1CP
#define OKC7_PROBE_1CP 0
#endif
constexpr int L2_A = 9216, L2_STAGE = 4 * L2_A, L2_NUB = 16 * L2_STAGE;
#define OKC7_WSLOT(k) (OKC7_L02 ? (k) * 4096 + 2048 : (k) * WBLK)
#define OKC7_WSTR (OKC7_L02 ? 2048 : WBLK)
#define OKC7_SSTR (OKC7_L02 ? 0 : WBLK)
constexpr int MAX_STAGES = 24;
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory"); }
DEVI float4 g1p4(const __nv_bfloat16* g) {
const uint2 v = __ldg(reinterpret_cast<const uint2*>(g));
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 C1;\nmov.u32 C1, 0;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
"@P1 bra DONE_%=;\nadd.u32 C1, C1, 1;\nsetp.lt.u32 P1, C1, %2;\n@P1 bra WAIT_%=;\ntrap;\nDONE_%=:\n}\n" ::"r"(bar),
"r"(parity), "n"(OKC7_MBAR_TRIES)
: "memory");
#else
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 C1;\nmov.u32 C1, 0;\nWAIT_%=:\n"
"mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\n"
"@P1 bra DONE_%=;\nadd.u32 C1, C1, 1;\nsetp.lt.u32 P1, C1, 0x40000000;\n@P1 bra WAIT_%=;\ntrap;\nDONE_%=:\n}\n" ::"r"(bar),
"r"(parity)
: "memory");
#endif
}
DEVI void mbar_arrive(uint32_t bar) {
uint64_t state;
asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
#ifndef MOE_L2PF
#define MOE_L2PF 1
#endif
#ifndef MOE_L2PF_ALL
#define MOE_L2PF_ALL 1
#endif
DEVI void prefetch_l2(const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}
DEVI void rel_sync() {
#if MOE_SYNCWARP_RELEASE
__syncwarp();
#endif
}
DEVI void slot_proxy_fence() {
#if MOE_PROXY_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
"l"(src), "r"(bytes), "r"(bar)
: "memory");
}
DEVI void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
#endif
DEVI void keep_alive(const uint32_t (&a)[4]) {
asm volatile("" ::"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
}
DEVI void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI float silu_fast(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
return 0.5f * x * (1.f + t);
#else
return x / (1.f + __expf(-x));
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
DEVI void wgmma_rs(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d);
template <> DEVI void wgmma_rs<32>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<64>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<128>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29,"
" %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67},"
" %68, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
"+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29,"
" %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67,"
" %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104,"
" %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
"+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
"+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
"+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]),
"+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
"+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
"+f"(d[125]), "+f"(d[126]), "+f"(d[127])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<96>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<160>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
"wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29,"
" %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67,"
" %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
"+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
"+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<192>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
"wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29,"
" %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67,"
" %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
"+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
"+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
"+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
template <> DEVI void wgmma_rs<224>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
"wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29,"
" %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67,"
" %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104,"
" %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
"+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]),
"+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
"+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
"+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),
"+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]),
"+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
#endif
}
#ifndef MOE_XPF256
#define MOE_XPF256 0
#endif
#ifndef MOE_XPFSMALL
#define MOE_XPFSMALL 0
#endif
#ifndef MOE_FINE_TILES
#define MOE_FINE_TILES 1
#endif
#ifndef MOE_FINE_MASK
#define MOE_FINE_MASK 6
#endif
DEVI uint32_t bf162_u32(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
"{%0, %1, %2, %3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI __nv_bfloat162 u32_bf162(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI uint32_t scale_pair(uint32_t s2) {
#if MOE_FAST_SCALE
return __byte_perm(s2, 0u, 0x4140) * 16u + 0x77807780u;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t h2;
asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
return ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
#else
uint32_t r = 0;
#pragma unroll
for (int i = 0; i < 2; ++i) {
uint32_t b = (s2 >> (8 * i)) & 0xFF;
uint32_t e = (b >> 3) & 15, m = b & 7;
float v = e ? __uint_as_float(((b & 0x7F) << 20) + (120u << 23)) : (float)m * 0.001953125f;
v *= 6.646139978924579e+35f;
__nv_bfloat16 h = __float2bfloat16_rn(v);
r |= (uint32_t)(*reinterpret_cast<uint16_t*>(&h)) << (16 * i);
}
return r;
#endif
}
DEVI uint32_t scale_pair_sel(uint32_t w, int hi, uint32_t m16 = 16u) {
#if MOE_FAST_SCALE
return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
return scale_pair((w >> (16 * hi)) & 0xFFFF);
#endif
}
#ifndef MOE_DQ7
#define MOE_DQ7 1
#endif
DEVI uint32_t opaque_zero() {
uint32_t z;
asm volatile("mov.u32 %0, 0;" : "=r"(z));
return z;
}
DEVI void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16 = 16u, uint32_t m64 = 64u) {
const __nv_bfloat162 s = u32_bf162(sb);
const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
constexpr uint32_t M = 0x81C081C0u;
#if OKC7_L02 && !OKC7_PROBE_DQ7  // moe_fused's DQ8 bit layout (after lee101/openkernels, Apache-2.0): 7 ALU + 1 IMAD per 8 weights
const uint32_t r0 = q & M;
const uint32_t r1 = __funnelshift_l(q, q, 10) & M;
const uint32_t r2 = __funnelshift_l(q, q, 13) & M;
const uint32_t r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
(void)m16; (void)m64;
#elif MOE_DQ7
const uint32_t r0 = q & M;
const uint32_t r1 = (q * m16) & M;
const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
#else
const uint32_t r0 = q & M;
const uint32_t r1 = __funnelshift_r(q, q, 6) & M;
const uint32_t r2 = __funnelshift_r(q, q, 10) & M;
const uint32_t r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
template <int N>
DEVI void mma_sm80(float (&d)[128], const uint32_t (&a)[4], const uint8_t* xs, int j, int lane) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int jj = 0; jj < N / 8; ++jj) {
const int tok = jj * 8 + g;
const uint8_t* row = xs + tok * 128;
uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t);
uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t);
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(d[4 * jj]), "+f"(d[4 * jj + 1]), "+f"(d[4 * jj + 2]), "+f"(d[4 * jj + 3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
}
#endif
struct Args {
const uint8_t* wrep;
const uint8_t* xt;
const int4* tiles;
const int* ntiles;
const float* gscale;
uint8_t* out;
int NT;
int smem_bytes;
int* counter;
int flags;
uint32_t mul16, mul64;
};
#ifndef MOE_OPAQUE_MUL
#define MOE_OPAQUE_MUL 1
#endif
template <int N, bool GATED>
DEVI void consumer_tile(const Args& p, uint8_t* ring, uint32_t bars, int stride, int nst, int e, int row0,
int ntile, int* done = nullptr) {
const uint32_t zz_ = opaque_zero(), m16 = 16u + zz_, m64 = 64u + zz_;
const int ctid = threadIdx.x - 128;
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0
#endif
const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
const int lane = ctid & 31;
const int g = lane >> 2, t = lane & 3;
float acc[128];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t afrag[2][4];
int s = 0, prev_s = 0;
uint32_t ph = 0;
for (int ks = 0; ks < KS; ++ks) {
mbar_wait(bars + 8 * s, ph);
uint8_t* st = ring + s * stride;
const uint4 wq = *reinterpret_cast<const uint4*>(st + N * 128 + ((wg * 4 + w) * 32 + lane) * 16);
const uint2 sc = *reinterpret_cast<const uint2*>(st + N * 128 + 4096 + ((wg * 4 + w) * 8 + g) * 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
const uint64_t desc = desc_sw128(smem_u32(st));
#endif
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
const uint32_t sw = j < 2 ? sc.x : sc.y;
convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
wg_fence();
wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
wg_commit();
wg_wait<1>();
#else
mma_sm80<N>(acc, afrag[j & 1], st, j, lane);
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (ks > 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * prev_s); }
#else
__syncwarp();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * MAX_STAGES + 8 * s);
#endif
prev_s = s;
if (++s == nst) { s = 0; ph ^= 1; }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
wg_wait<0>();
#endif
const float cs = p.gscale[e] * 128.f;
named_bar_sync(1, 256);
uint8_t* stg = ring;
if constexpr (GATED) {
const int q = wg * 4 + w;
#pragma unroll
for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;
const float h = silu_fast(gt) * up;
const int tok = 8 * jj + 2 * t + b;
*reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);
}
}
named_bar_sync(1, 256);
uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
const uint4* src = reinterpret_cast<const uint4*>(stg);
for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
if (done) {
__threadfence();
named_bar_sync(1, 256);
if (ctid == 0) atomicAdd(done, 1);
}
} else {
const int c0 = (wg * 4 + w) * 16 + g;
#pragma unroll
for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int tok = 8 * jj + 2 * t + b;
__nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tok * 272);
r[c0] = __float2bfloat16_rn(acc[4 * jj + b] * cs);
r[c0 + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + b] * cs);
}
}
named_bar_sync(1, 256);
for (int i = ctid; i < N * 16; i += 256) {
const int tok = i >> 4, c = i & 15;
*reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + tok) * 4096 + ntile * 128) * 2 + c * 16) =
*reinterpret_cast<const uint4*>(stg + tok * 272 + c * 16);
}
}
}
template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(Args p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t raw = smem_u32(smem_raw);
const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
uint8_t* base = smem_raw + pad;
const uint32_t bars = smem_u32(base);
uint8_t* ring = base + 1024;
const int ring_bytes = p.smem_bytes - 1024 - (int)pad;
const int ntile = blockIdx.x;
const int ntiles = *p.ntiles;
if (threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
#endif
for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
const int stride = (n * 128 + WBLK + 1023) & ~1023;
int nst = ring_bytes / stride;
nst = nst > MAX_STAGES ? MAX_STAGES : nst;
if (threadIdx.x == 0) {
for (int s = 0; s < nst; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
mbar_init(bars + 8 * s, 1);
#else
mbar_init(bars + 8 * s, 128);
#endif
mbar_init(bars + 8 * MAX_STAGES + 8 * s, 8 * REL_LANES);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__syncthreads();
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
const uint32_t xbytes = n * 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (threadIdx.x == 0) {
for (int ks = 0; ks < KS; ++ks) {
const int s = ks % nst;
const uint32_t ph = (ks / nst) & 1;
mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
slot_proxy_fence();
const uint32_t full = bars + 8 * s;
mbar_expect_tx(full, xbytes + WBLK);
const uint32_t dst = smem_u32(ring + s * stride);
bulk_g2s(dst, xsrc + (size_t)ks * xbytes, xbytes, full);
bulk_g2s(dst + xbytes, wsrc + (size_t)ks * WBLK, WBLK, full);
}
}
#else
const int nchunk = (xbytes + WBLK) / 16;
for (int ks = 0; ks < KS; ++ks) {
const int s = ks % nst;
const uint32_t ph = (ks / nst) & 1;
mbar_wait(bars + 8 * MAX_STAGES + 8 * s, ph ^ 1);
const uint32_t dst = smem_u32(ring + s * stride);
for (int i = threadIdx.x; i < nchunk; i += 128) {
const uint8_t* src = i * 16 < (int)xbytes ? xsrc + (size_t)ks * xbytes + i * 16
: wsrc + (size_t)ks * WBLK + (i * 16 - xbytes);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * s) : "memory");
}
asm volatile("cp.async.wait_all;" ::: "memory");
#endif
__syncthreads();
if (threadIdx.x == 0) {
for (int s = 0; s < nst; ++s) {
mbar_inval(bars + 8 * s);
mbar_inval(bars + 8 * MAX_STAGES + 8 * s);
}
}
__syncthreads();
}
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
for (int tile = blockIdx.y; tile < ntiles; tile += gridDim.y) {
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
const int stride = (n * 128 + WBLK + 1023) & ~1023;
int nst = ring_bytes / stride;
nst = nst > MAX_STAGES ? MAX_STAGES : nst;
__syncthreads();
switch (n) {
case 32: consumer_tile<32, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
case 64: consumer_tile<64, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
case 128: consumer_tile<128, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
case 96: consumer_tile<96, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 2
case 160: consumer_tile<160, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 4
case 192: consumer_tile<192, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#if MOE_FINE_MASK & 8
case 224: consumer_tile<224, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
#endif
#endif
default: consumer_tile<256, GATED>(p, ring, bars, stride, nst, e, row0, ntile); break;
}
__syncthreads();
__syncthreads();
}
}
}
constexpr int SLOT = 43008;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
constexpr int NSLOT = 2;
#else
constexpr int NSLOT = 4;
#endif
constexpr int STG_BYTES = 45056;
#ifndef MOE_KPS32
#define MOE_KPS32 4
#endif
#ifndef MOE_KPS64
#define MOE_KPS64 2
#endif
#ifndef MOE_KPS128
#define MOE_KPS128 2
#endif
#ifndef MOE_GROUP4_MAX
#define MOE_GROUP4_MAX 128
#endif
DEVI int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? MOE_KPS32 : (n <= 64 ? MOE_KPS64 : MOE_KPS128)); }
static_assert(MOE_KPS32 * 32 * 128 + OKC7_WSLOT(MOE_KPS32) <= SLOT && 64 % MOE_KPS32 == 0, "MOE_KPS32: stage does not fit a ring slot");
static_assert(MOE_KPS64 * 64 * 128 + OKC7_WSLOT(MOE_KPS64) <= SLOT && 64 % MOE_KPS64 == 0, "MOE_KPS64: stage does not fit a ring slot");
static_assert(MOE_KPS128 * 128 * 128 + OKC7_WSLOT(MOE_KPS128) <= SLOT && 64 % MOE_KPS128 == 0, "MOE_KPS128: stage does not fit a ring slot");
static_assert(256 * 128 + OKC7_WSLOT(1) <= SLOT, "N=256 stage does not fit a ring slot");
DEVI void enqueue_out(volatile long long* pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
volatile int* cnt = reinterpret_cast<volatile int*>(pubq) - 3;
const int n = *cnt;
volatile long long* e = pubq + 4 * (n & 7);
e[0] = (long long)dst;
e[1] = (long long)done;
reinterpret_cast<volatile int*>(e)[4] = kind;
reinterpret_cast<volatile int*>(e)[5] = amount;
reinterpret_cast<volatile int*>(e)[6] = row0;
reinterpret_cast<volatile int*>(e)[7] = nreal;
*cnt = n + 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(pubq - 2))), "r"(n + 1) : "memory");
#endif
}
DEVI void wait_staging_free(volatile long long* pubq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
const int n = *(reinterpret_cast<volatile int*>(pubq) - 3);
const uint32_t a = smem_u32((const void*)(reinterpret_cast<volatile int*>(pubq) - 2));
const unsigned long long t0 = okc7_now();
while (true) {
int f;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(f) : "r"(a) : "memory");
if (f >= n) break;
okc7_spin_check(t0);
}
#endif
}
#ifndef MOE_CONS_FIRST
#define MOE_CONS_FIRST 0
#endif
#define MOE_CB (MOE_CONS_FIRST ? 0 : 128)
#define MOE_PB (MOE_CONS_FIRST ? 256 : 0)
#define MOE_FUSED_THREADS (MOE_CONS_FIRST ? 320 : 384)
template <int N, int CB = 128>
DEVI void consumer_item(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
int e, int row0, int ntile, bool GATED, int* done = nullptr, unsigned long long* t_mid = nullptr,
volatile long long* pubq = nullptr, int nreal = 256) {
#ifndef MOE_IMAD_MAXN
#define MOE_IMAD_MAXN 64
#endif
const uint32_t zz_ = N <= MOE_IMAD_MAXN ? opaque_zero() : 0u;
const uint32_t m16 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul16 : 16u + zz_;
const uint32_t m64 = (N <= MOE_IMAD_MAXN && MOE_OPAQUE_MUL) ? p.mul64 : 64u + zz_;
constexpr int KPS = N >= 160 ? 1 : (N <= 32 ? MOE_KPS32 : (N <= 64 ? MOE_KPS64 : MOE_KPS128));
constexpr int XB = N * 128;
const int ctid = threadIdx.x - CB;
#ifndef MOE_UNIFORM_WG
#define MOE_UNIFORM_WG 0
#endif
const int wg = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, ctid >> 7, 0) : ctid >> 7;
const int w = MOE_UNIFORM_WG ? __shfl_sync(0xffffffffu, (ctid >> 5) & 3, 0) : (ctid >> 5) & 3;
const int lane = ctid & 31;
const int g = lane >> 2, t = lane & 3;
#ifndef MOE_G4_96
#define MOE_G4_96 0
#endif
constexpr bool GROUP4 = N <= MOE_GROUP4_MAX && (N != 96 || MOE_G4_96);
#ifndef MOE_NACC2
#define MOE_NACC2 1
#endif
#ifndef MOE_NACC4
#define MOE_NACC4 1
#endif
#ifndef MOE_NACC4_MAXN
#define MOE_NACC4_MAXN 32
#endif
#ifndef MOE_TRI
#define MOE_TRI 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MOE_TRI_ARCH 1
#else
#define MOE_TRI_ARCH 0
#endif
constexpr bool TRI = MOE_TRI && MOE_TRI_ARCH && MOE_NACC2 && GROUP4 && N == 32 && KPS == 4;
constexpr int NACC = TRI ? 3 : ((GROUP4 && MOE_NACC2) ? ((MOE_NACC4 && N <= MOE_NACC4_MAXN) ? 4 : 2) : 1);
float acc[128];
float acc2[128];
float acc3[128], acc4[128];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 1 ? N / 2 : 0); ++i) acc2[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 2 ? N / 2 : 0); ++i) acc3[i] = 0.f;
#pragma unroll
for (int i = 0; i < (NACC > 3 ? N / 2 : 0); ++i) acc4[i] = 0.f;
#ifndef MOE_SMALL_WAIT
#define MOE_SMALL_WAIT 1
#endif
constexpr bool DEEP = GROUP4 && N == 32 && KPS == 4 && MOE_SMALL_WAIT > 1;
#ifndef MOE_MMA32
#define MOE_MMA32 0
#endif
constexpr bool MMA32 = MOE_MMA32 && GROUP4 && !DEEP && N == 32;
const int nblk = MMA32 ? min(4, max(1, (nreal + 7) >> 3)) : 4;
constexpr int AFB = DEEP ? 4 : 2;
uint32_t afrag[GROUP4 ? 4 * AFB : 2][4];
int prev = -1;
#if OKC7_L02
const int woff = wg * (KPS * 2048) + (w * 32 + lane) * 16, soff = KPS * 4096 + wg * 1024 + ((w * 8 + g) * 4 + t) * 8;
#else
const int woff = ((wg * 4 + w) * 32 + lane) * 16, soff = 4096 + ((wg * 4 + w) * 8 + g) * 8;
#endif
mbar_wait(bars + 8 * slot, ph);
uint4 nwq = *reinterpret_cast<const uint4*>(ring + slot * SLOT + KPS * XB + woff);
uint2 nsc = *reinterpret_cast<const uint2*>(ring + slot * SLOT + KPS * XB + soff);
constexpr bool XPF = N >= 160 ? MOE_XPF256 : MOE_XPFSMALL;
if constexpr (TRI) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t af3[3][4][4];
auto stage = [&]<int P>(int it) {
uint8_t* st = ring + slot * SLOT;
if (it > 0) {
mbar_wait(bars + 8 * slot, ph);
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + woff);
if (!OKC7_L02 || ((it * KPS) & 3) == 0) nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + soff);
}
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const int b = (P + kk) % 3;
const uint4 wq = nwq;
const uint2 sc = nsc;
if (kk + 1 < 4) {
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * OKC7_WSTR + woff);
if (!OKC7_L02) nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * OKC7_SSTR + soff);
}
const uint64_t desc = desc_sw128(smem_u32(st + kk * XB));
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
const uint32_t sw = j < 2 ? sc.x : sc.y;
convert8(q, scale_pair_sel(sw, j & 1, m16), af3[b][j], m16, m64);
}
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgmma_rs<N>(b == 0 ? acc : (b == 1 ? acc2 : acc3), af3[b][j], desc + 2 * j, 1);
wg_commit();
wg_wait<2>();
if (kk == 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
}
prev = slot;
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
};
for (int it = 0; it < KS / KPS; ++it) {
const int ph3 = (it * 4) % 3;
if (ph3 == 0) stage.template operator()<0>(it);
else if (ph3 == 1) stage.template operator()<1>(it);
else stage.template operator()<2>(it);
}
wg_wait<0>();
rel_sync();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
#endif
} else {
#ifndef MOE_HOIST
#define MOE_HOIST 1
#endif
for (int it = 0; it < KS / KPS; ++it) {
uint8_t* st = ring + slot * SLOT;
const uint8_t* wbase = st + KPS * XB + woff;
const uint8_t* sbase = st + KPS * XB + soff;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
const uint64_t dbase = desc_sw128(smem_u32(st));
#endif
if (!XPF && it > 0) {
mbar_wait(bars + 8 * slot, ph);
nwq = *reinterpret_cast<const uint4*>(wbase);
if (!OKC7_L02 || ((it * KPS) & 3) == 0) nsc = *reinterpret_cast<const uint2*>(sbase);
}
#pragma unroll
for (int kk = 0; kk < KPS; ++kk) {
const uint4 wq = nwq;
const uint2 sc = nsc;
if (kk + 1 < KPS) {
#ifdef MOE_DBG_NOLDS
if (false) {
#else
if (MOE_HOIST) {
#endif
nwq = *reinterpret_cast<const uint4*>(wbase + (kk + 1) * OKC7_WSTR);
if (!OKC7_L02) nsc = *reinterpret_cast<const uint2*>(sbase + (kk + 1) * OKC7_SSTR);
} else {
nwq = *reinterpret_cast<const uint4*>(st + KPS * XB + (kk + 1) * OKC7_WSTR + woff);
if (!OKC7_L02) nsc = *reinterpret_cast<const uint2*>(st + KPS * XB + (kk + 1) * OKC7_SSTR + soff);
}
} else if (XPF && it + 1 < KS / KPS) {
const int ns = slot + 1 == NSLOT ? 0 : slot + 1;
mbar_wait(bars + 8 * ns, slot + 1 == NSLOT ? ph ^ 1 : ph);
nwq = *reinterpret_cast<const uint4*>(ring + ns * SLOT + KPS * XB + woff);
if (!OKC7_L02 || (((it + 1) * KPS) & 3) == 0) nsc = *reinterpret_cast<const uint2*>(ring + ns * SLOT + KPS * XB + soff);
}
uint8_t* xs = st + kk * XB;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
const uint64_t desc = MOE_HOIST ? dbase + (uint64_t)((kk * XB) >> 4) : desc_sw128(smem_u32(xs));
#endif
if constexpr (GROUP4) {
#ifdef MOE_DBG_NOCONV
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
uint32_t* af = afrag[(DEEP ? kk : (kk & 1)) * 4 + j];
af[0] = q; af[1] = q ^ sc.x; af[2] = q ^ sc.y; af[3] = q + 1;
}
#else
#pragma unroll
for (int j = 0; j < 4; ++j) {
#ifdef MOE_DBG_NOLDS
const uint32_t q = (j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w) ^ (uint32_t)(kk * 0x01010101);
#else
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
#endif
const uint32_t sw = j < 2 ? sc.x : sc.y;
#ifdef MOE_DBG_CONSTSCALE
(void)sw;
convert8(q, 0x77807780u + (uint32_t)(kk * 4 + j), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#else
convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[(DEEP ? kk : (kk & 1)) * 4 + j], m16, m64);
#endif
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (MMA32) {
const uint32_t xbase = smem_u32(st + kk * XB);
#pragma unroll
for (int j = 0; j < 4; ++j) {
float* ca = (NACC > 1 && (j & 1)) ? acc2 : acc;
#pragma unroll
for (int q2 = 0; q2 < 2; ++q2) {
if (2 * q2 < nblk) {
const int mrow = 8 * (2 * q2 + (lane >> 4)) + (lane & 7);
const int chunk = (2 * j + ((lane >> 3) & 1)) ^ (lane & 7);
uint32_t bfr[4];
ldsm_x4(bfr, xbase + mrow * 128 + (chunk << 4));
mma16816(ca + 8 * q2, afrag[(kk & 1) * 4 + j], bfr[0], bfr[1]);
if (2 * q2 + 1 < nblk) mma16816(ca + 8 * q2 + 4, afrag[(kk & 1) * 4 + j], bfr[2], bfr[3]);
}
}
}
if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
} else {
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j)
wgmma_rs<N>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
: ((NACC > 1 && (kk & 1)) ? acc2 : acc),
afrag[(DEEP ? kk : (kk & 1)) * 4 + j], desc + 2 * j, 1);
wg_commit();
if constexpr (DEEP) {
wg_wait<MOE_SMALL_WAIT>();
if (kk == MOE_SMALL_WAIT - 1 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
} else {
wg_wait<1>();
if (kk == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
}
}
#else
#pragma unroll
for (int j = 0; j < 4; ++j) mma_sm80<N>((NACC > 1 && (kk & 1)) ? acc2 : acc, afrag[(kk & 1) * 4 + j], xs, j, lane);
#endif
} else {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
const uint32_t sw = j < 2 ? sc.x : sc.y;
convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
wg_fence();
wgmma_rs<N>(acc, afrag[j & 1], desc + 2 * j, 1);
wg_commit();
wg_wait<1>();
if (kk == 0 && j == 0 && prev >= 0) { rel_sync(); if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
#else
mma_sm80<N>(acc, afrag[j & 1], xs, j, lane);
#endif
}
}
}
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
__syncwarp();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * slot);
#endif
prev = slot;
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
wg_wait<0>();
rel_sync();
if (MOE_ALLLANE_RELEASE || lane == 0) mbar_arrive(bars + 8 * NSLOT + 8 * prev);
#endif
}
if (t_mid) {
unsigned long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
*t_mid = t;
}
if constexpr (NACC > 3) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
} else if constexpr (NACC > 2) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = (acc[i] + acc2[i]) + acc3[i];
} else if constexpr (NACC > 1) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] += acc2[i];
}
const float cs = p.gscale[e] * 128.f;
if (pubq && ctid == 0) wait_staging_free(pubq);
named_bar_sync(1, 256);
if (GATED) {
const int q = wg * 4 + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll
for (int j4 = 0; j4 < N / 32; ++j4) {
uint32_t r[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int jj = 4 * j4 + u;
const float h0 = silu_fast(acc[4 * jj] * cs) * (acc[4 * jj + 2] * cs);
const float h1 = silu_fast(acc[4 * jj + 1] * cs) * (acc[4 * jj + 3] * cs);
r[u] = bf162_u32(__floats2bfloat162_rn(h0, h1));
}
const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
const uint32_t addr = smem_u32(stg + tokr * 128 + ((q ^ rr) << 4));
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
"r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
#else
#pragma unroll
for (int jj = 0; jj < N / 8; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float gt = acc[4 * jj + b] * cs, up = acc[4 * jj + 2 + b] * cs;
const float h = silu_fast(gt) * up;
const int tok = 8 * jj + 2 * t + b;
*reinterpret_cast<__nv_bfloat16*>(stg + tok * 128 + ((q ^ (tok & 7)) << 4) + g * 2) = __float2bfloat16_rn(h);
}
}
#endif
if (pubq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
named_bar_sync(1, 256);
if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
} else {
named_bar_sync(1, 256);
uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128);
const uint4* src = reinterpret_cast<const uint4*>(stg);
for (int i = ctid; i < N * 8; i += 256) dst[i] = src[i];
if (done) {
__threadfence();
named_bar_sync(1, 256);
if (ctid == 0) atomicAdd(done, 1);
}
}
} else {
const int c0 = (wg * 4 + w) * 16 + g;
auto gemm2_half = [&]<int half, int NJ>() {
if (half) named_bar_sync(1, 256);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (NJ >= 2) {
#pragma unroll
for (int j2 = 0; j2 < NJ / 2; ++j2) {
uint32_t r[4];
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int ai = 4 * (2 * j2 + u + half * 16);
r[2 * u] = bf162_u32(__floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs));
r[2 * u + 1] = bf162_u32(__floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs));
}
const int m = lane >> 3, rr = lane & 7;
const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
const uint32_t addr = smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r[0]),
"r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
} else {
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int tl = 8 * jj + 2 * t + b;
const int ai = 4 * (jj + half * 16) + b;
__nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
r[c0] = __float2bfloat16_rn(acc[ai] * cs);
r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
}
}
}
#else
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int tl = 8 * jj + 2 * t + b;
const int ai = 4 * (jj + half * 16) + b;
__nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stg + tl * 272);
r[c0] = __float2bfloat16_rn(acc[ai] * cs);
r[c0 + 8] = __float2bfloat16_rn(acc[ai + 2] * cs);
}
}
#endif
constexpr int ntok = 8 * NJ;
if (pubq && half == (N > 128 ? 1 : 0)) {
named_bar_sync(1, 256);
if (ctid == 0)
enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2, done, 1, ntok, row0, nreal);
} else {
named_bar_sync(1, 256);
for (int i = ctid; i < ntok * 16; i += 256) {
const int tl = i >> 4, c = i & 15;
*reinterpret_cast<uint4*>(p.out + ((size_t)(row0 + half * 128 + tl) * 4096 + ntile * 128) * 2 + c * 16) =
*reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
}
}
};
gemm2_half.template operator()<0, (N > 128 ? 16 : N / 8)>();
if constexpr (N > 128) gemm2_half.template operator()<1, (N - 128) / 8>();
}
}
template <bool GATED>
__global__ void __launch_bounds__(384, 1) moe_gemm_persistent(Args p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t raw = smem_u32(smem_raw);
const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
uint8_t* base = smem_raw + pad;
const uint32_t bars = smem_u32(base);
const uint32_t ibar = bars + 16 * NSLOT;
volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
uint8_t* ring = base + 1024;
uint8_t* stg = ring + NSLOT * SLOT;
const int nitems = *p.ntiles * p.NT;
if (threadIdx.x == 0) {
for (int s = 0; s < NSLOT; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
mbar_init(bars + 8 * s, 1);
#else
mbar_init(bars + 8 * s, 128);
#endif
mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
}
for (int k = 0; k < 2; ++k) {
mbar_init(ibar + 8 * k, 1);
mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__syncthreads();
int slot = 0;
uint32_t ph = 0;
if (threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (threadIdx.x == 0) {
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
const int item = atomicAdd(p.counter, 1);
iring[k] = item;
mbar_arrive(ibar + 8 * k);
if (item >= nitems) break;
const int tile = item / p.NT, ntile = item - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
const int kps = kps_for(n);
const uint32_t xb = n * 128;
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
for (int it = 0; it < KS / kps; ++it) {
mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
slot_proxy_fence();
const uint32_t full = bars + 8 * slot;
mbar_expect_tx(full, kps * (xb + WBLK));
const uint32_t dst = smem_u32(ring + slot * SLOT);
bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
k ^= 1;
if (k == 0) iph ^= 1;
}
}
#else
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
if (threadIdx.x == 0) iring[k] = atomicAdd(p.counter, 1);
named_bar_sync(3, 128);
const int item = iring[k];
named_bar_sync(3, 128);
if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
if (item >= nitems) break;
const int tile = item / p.NT, ntile = item - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
const int kps = kps_for(n);
const int xb = n * 128;
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
for (int it = 0; it < KS / kps; ++it) {
mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
const uint32_t dst = smem_u32(ring + slot * SLOT);
const int nx = kps * xb / 16, nw = kps * WBLK / 16;
for (int i = threadIdx.x; i < nx + nw; i += 128) {
const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
k ^= 1;
if (k == 0) iph ^= 1;
}
asm volatile("cp.async.wait_all;" ::: "memory");
#endif
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 8 * k, iph);
const int item = iring[k];
named_bar_sync(1, 256);
if (MOE_ALLLANE_RELEASE || threadIdx.x == 128) mbar_arrive(ibar + 16 + 8 * k);
if (item >= nitems) break;
k ^= 1;
if (k == 0) iph ^= 1;
const int tile = item / p.NT, ntile = item - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
switch (n) {
case 32: consumer_item<32>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
case 64: consumer_item<64>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
case 128: consumer_item<128>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
case 96: consumer_item<96>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 2
case 160: consumer_item<160>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 4
case 192: consumer_item<192>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#if MOE_FINE_MASK & 8
case 224: consumer_item<224>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
#endif
#endif
default: consumer_item<256>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED); break;
}
}
}
}
struct FusedArgs {
Args g1, g2;
int* done;
unsigned long long* dbg;
int flags;
int* cit;
int* qctl;
int* tok_left;
int* cq;
const int* row_tok;
const int* rrow; const int* lid; const float* topw; const __nv_bfloat16* pw;
__nv_bfloat16* out;
int T;
};
#ifndef MOE_FINE_NOINLINE
#define MOE_FINE_NOINLINE 0
#endif
template <int N>
__noinline__ __device__ void consumer_item_ni(const Args& p, uint8_t* ring, uint8_t* stg, uint32_t bars, int& slot, uint32_t& ph,
int e, int row0, int ntile, bool GATED, int* done, unsigned long long* t_mid,
volatile long long* pubq, int nreal = 256) {
consumer_item<N>(p, ring, stg, bars, slot, ph, e, row0, ntile, GATED, done, t_mid, pubq, nreal);
}
#ifndef MOE_CIT
#define MOE_CIT 0
#endif
#ifndef CIT_BACKOFF_NS
#define CIT_BACKOFF_NS 500
#endif
#ifndef CIT_SPIN_NS
#define CIT_SPIN_NS 200000000ull
#endif
__noinline__ __device__ void cit_release(const int* row_tok, int* tok_left, int* qctl, int* cq, int r0, int nreal, int lane) {
int t[8], prev[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int lr = lane + 32 * u;
t[u] = lr < nreal ? row_tok[r0 + lr] : -1;
}
#pragma unroll
for (int u = 0; u < 8; ++u) prev[u] = t[u] >= 0 ? atomicAdd(tok_left + t[u], -1) : 0;
bool any = false;
#pragma unroll
for (int u = 0; u < 8; ++u) any |= prev[u] == 1;
if (any) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
for (int u = 0; u < 8; ++u) {
if (prev[u] == 1) {
const int i = atomicAdd(qctl + 1, 1);
asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(t[u] + 1) : "memory");
}
}
}
}
DEVI uint4 ldcg16(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
DEVI void cit_combine_token(const FusedArgs& fa, int tok, const float (&g)[16], float (*red)[8], int ctid) {
const int lane = ctid & 31, warp = ctid >> 5;
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
int b = 0;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int l = fa.lid[tok * 8 + k];
if (l >= 0) {
const int row = fa.rrow[tok * 8 + k];
const float wt = fa.topw[tok * 8 + k];
const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)row * 4096 + ctid * 16;
const uint4 v0 = ldcg16(src), v1 = ldcg16(src + 8);
const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
float x[16];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
x[2 * i] = f.x * g[2 * i]; x[2 * i + 1] = f.y * g[2 * i + 1];
x[8 + 2 * i] = q.x * g[8 + 2 * i]; x[8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
}
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[b][warp] = ss;
named_bar_sync(1, 256);
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += red[b][w];
const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wt;
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] += x[i] * sc;
b ^= 1;
}
}
uint4 o0, o1;
__nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
__nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
for (int i = 0; i < 4; ++i) {
b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
}
uint4* dst = reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + ctid * 16);
dst[0] = o0;
dst[1] = o1;
}
DEVI void cit_combine(const FusedArgs& fa, int ctid, uint8_t* base) {
volatile int* slot = reinterpret_cast<volatile int*>(base + 768);
const int lane = ctid & 31, warp = ctid >> 5;
if (lane == 0) slot[warp] = 0;
named_bar_sync(1, 256);
if (warp == 0) {
if (lane == 0) {
unsigned long long t0, now;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
bool done = false;
while (!done) {
bool idle = true;
for (int w = 1; w < 8 && !done; ++w) {
if (slot[w] != 0) continue;
int head, tail;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(head) : "l"(fa.qctl) : "memory");
if (head >= fa.T) { done = true; break; }
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(tail) : "l"(fa.qctl + 1) : "memory");
if (tail <= head) break;
const int idx = atomicAdd(fa.qctl, 1);
if (idx >= fa.T) { done = true; break; }
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.cq + idx) : "memory");
if (v != 0) break;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
__nanosleep(100);
}
if (v != 0)
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32((const void*)(slot + w))), "r"(v) : "memory");
idle = false;
}
if (done) break;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
if (now - t0 > CIT_SPIN_NS) { atomicExch(fa.qctl + 2, 1); break; }
if (idle) __nanosleep(CIT_BACKOFF_NS);
}
for (int w = 1; w < 8; ++w) {
while (slot[w] != 0) __nanosleep(64);
slot[w] = -1;
}
}
__syncwarp();
return;
}
while (true) {
int v = 0;
if (lane == 0) {
while (true) {
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(smem_u32((const void*)(slot + warp))) : "memory");
if (v != 0) break;
__nanosleep(32);
}
}
v = __shfl_sync(0xffffffffu, v, 0);
if (v < 0) break;
__syncwarp();
const int tok = v - 1;
int rows[8], nl = 0;
float wts[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int l = fa.lid[tok * 8 + k];
rows[k] = -1;
wts[k] = 0.f;
if (l >= 0) {
rows[k] = fa.rrow[tok * 8 + k];
wts[k] = fa.topw[tok * 8 + k];
++nl;
}
}
float sc[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
sc[k] = 0.f;
if (rows[k] >= 0) {
const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8;
uint4 q[16];
#pragma unroll
for (int j = 0; j < 16; ++j) asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q[j].x), "=r"(q[j].y), "=r"(q[j].z), "=r"(q[j].w) : "l"(src + 256 * j) : "memory");
float ss = 0.f;
#pragma unroll
for (int j = 0; j < 16; ++j) {
const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q[j]);
const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h[i]);
const float a = f.x * gv[2 * i], b = f.y * gv[2 * i + 1];
ss += a * a + b * b;
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
sc[k] = rsqrtf(ss / 4096.f + 1e-8f) * wts[k];
}
}
(void)nl;
#pragma unroll 4
for (int j = 0; j < 16; ++j) {
const float4 g0 = g1p4(fa.pw + lane * 8 + 256 * j), g1 = g1p4(fa.pw + lane * 8 + 256 * j + 4);
const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rows[k] >= 0) {
uint4 q;
asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
: "l"(reinterpret_cast<const __nv_bfloat16*>(fa.g2.out) + (size_t)rows[k] * 4096 + lane * 8 + 256 * j) : "memory");
const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h[i]);
acc[2 * i] += (f.x * gv[2 * i]) * sc[k];
acc[2 * i + 1] += (f.y * gv[2 * i + 1]) * sc[k];
}
}
}
uint4 o;
__nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
*reinterpret_cast<uint4*>(fa.out + (size_t)tok * 4096 + lane * 8 + 256 * j) = o;
}
__syncwarp();
if (lane == 0) slot[warp] = 0;
}
}
template <int FINE>
#ifndef MOE_EARLY_INIT
#define MOE_EARLY_INIT 0
#endif
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(FusedArgs fa) {
if constexpr (!MOE_EARLY_INIT) pdl_enter();
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t raw = smem_u32(smem_raw);
const uint32_t pad = ((raw + 1023) & ~1023u) - raw;
uint8_t* base = smem_raw + pad;
const uint32_t bars = smem_u32(base);
const uint32_t ibar = bars + 16 * NSLOT;
volatile int* iring = reinterpret_cast<volatile int*>(base + 512);
uint8_t* ring = base + 1024;
uint8_t* stg = ring + NSLOT * SLOT;
volatile long long* pubq = reinterpret_cast<volatile long long*>(base + 256);
if (threadIdx.x == 0) {
*reinterpret_cast<volatile int*>(base + 240) = 0;
*reinterpret_cast<volatile int*>(base + 244) = 0;
*reinterpret_cast<volatile int*>(base + 248) = 0;
for (int s = 0; s < NSLOT; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
mbar_init(bars + 8 * s, 1);
#else
mbar_init(bars + 8 * s, 128);
#endif
mbar_init(bars + 8 * NSLOT + 8 * s, 8 * REL_LANES);
}
for (int k = 0; k < 2; ++k) {
mbar_init(ibar + 8 * k, 1);
mbar_init(ibar + 16 + 8 * k, MOE_ALLLANE_RELEASE ? 256 : 1);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__syncthreads();
if constexpr (MOE_EARLY_INIT) pdl_enter();
const int nt = *fa.g1.ntiles;
const int n1 = nt * fa.g1.NT, nitems = n1 + nt * fa.g2.NT;
int slot = 0;
uint32_t ph = 0;
if (MOE_CONS_FIRST ? threadIdx.x >= 256 : threadIdx.x < 128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
if (threadIdx.x == MOE_PB) {
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
const int item = atomicAdd(fa.g1.counter, 1);
iring[k] = item;
mbar_arrive(ibar + 8 * k);
if (item >= nitems) break;
const bool second = item >= n1;
const Args& p = second ? fa.g2 : fa.g1;
const int it2 = second ? item - n1 : item;
const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
if (second) {
const int need = fa.g1.NT;
int v;
const unsigned long long t0 = okc7_now();
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
if (v >= need) break;
__nanosleep(64);
okc7_spin_check(t0);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
}
const int kps = kps_for(n);
const uint32_t xb = n * 128;
#if OKC7_L02
const uint8_t* wsrc = p.wrep + (size_t)e * p.NT * 128 * 2304 + (size_t)(ntile >> 1) * L2_NUB + (ntile & 1) * 2 * L2_A;
#else
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
#endif
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
const bool pf = MOE_L2PF > 0 && (MOE_L2PF_ALL || kps >= 2);
if (pf) {
#if OKC7_L02
prefetch_l2(wsrc, kps * 2048);
#else
for (int j = 0; j < MOE_L2PF && j < KS / kps; ++j) prefetch_l2(wsrc + (size_t)j * kps * WBLK, kps * WBLK);
#endif
}
for (int it = 0; it < KS / kps; ++it) {
#if OKC7_L02
const uint8_t* wstage = wsrc + (size_t)((it * kps) >> 2) * L2_STAGE;
const uint8_t* wc = wstage + ((it * kps) & 3) * 2048;
if (pf && it + 1 < KS / kps) prefetch_l2(wsrc + (size_t)(((it + 1) * kps) >> 2) * L2_STAGE + (((it + 1) * kps) & 3) * 2048, kps * 2048);
#else
if (pf && it + MOE_L2PF < KS / kps) prefetch_l2(wsrc + (size_t)(it + MOE_L2PF) * kps * WBLK, kps * WBLK);
#endif
mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
slot_proxy_fence();
const uint32_t full = bars + 8 * slot;
const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
#if OKC7_L02
const int wbytes = OKC7_PROBE_1CP ? OKC7_WSLOT(kps) : kps * 4096 + ((((it * kps) & 3) == 0) ? 2048 : 0);
#else
const int wbytes = OKC7_WSLOT(kps);
#endif
mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? wbytes : 0) + (!lx && !lw ? 16 : 0));
const uint32_t dst = smem_u32(ring + slot * SLOT);
if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
#if OKC7_L02
const bool sc_here = ((it * kps) & 3) == 0;
if (lw && OKC7_PROBE_1CP) bulk_g2s(dst + kps * xb, wc, OKC7_WSLOT(kps), full);
else if (lw) {
const uint8_t* ws = wstage + 8192;
bulk_g2s(dst + kps * xb, wc, kps * 2048, full);
bulk_g2s(dst + kps * xb + kps * 2048, wc + L2_A, kps * 2048, full);
if (sc_here) {
bulk_g2s(dst + kps * xb + kps * 4096, ws, 1024, full);
bulk_g2s(dst + kps * xb + kps * 4096 + 1024, ws + L2_A, 1024, full);
}
}
#else
if (lw) bulk_g2s(dst + kps * xb, wsrc + (size_t)it * kps * WBLK, kps * WBLK, full);
#endif
if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
k ^= 1;
if (k == 0) iph ^= 1;
}
} else if (threadIdx.x >= MOE_PB + 32 && threadIdx.x < MOE_PB + 64) {
const int lane = threadIdx.x - (MOE_PB + 32);
const uint32_t stg_s = smem_u32(stg);
int seen = 0;
const unsigned long long t0 = okc7_now();
while (true) {
int r = 0;
#if MOE_ALLLANE_RELEASE
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
r = __shfl_sync(0xffffffffu, r, 0);
#else
if (lane == 0) asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(r) : "r"(smem_u32(base + 240)) : "memory");
r = __shfl_sync(0xffffffffu, r, 0);
#endif
const int avail = r < 0 ? -r - 1 : r;
while (seen < avail) {
volatile long long* e = pubq + 4 * (seen & 7);
uint8_t* dst = reinterpret_cast<uint8_t*>(e[0]);
int* d = reinterpret_cast<int*>(e[1]);
const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
if (kind == 0) {
if (lane == 0) {
bulk_s2g(dst, stg_s, amount);
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
} else {
for (int i = lane; i < amount * 16; i += 32) {
const int tl = i >> 4, c = i & 15;
*reinterpret_cast<uint4*>(dst + (size_t)tl * 8192 + c * 16) = *reinterpret_cast<const uint4*>(stg + tl * 272 + c * 16);
}
}
__syncwarp();
#if MOE_ALLLANE_RELEASE
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
int old = -1;
if (lane == 0) {
#if !MOE_ALLLANE_RELEASE
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 248)), "r"(seen + 1) : "memory");
#endif
if (d) {
if (kind == 0) {
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
old = atomicAdd(d, 1);
}
}
if (MOE_CIT && kind == 1 && d != nullptr) {
old = __shfl_sync(0xffffffffu, old, 0);
__syncwarp();
if (old == fa.g2.NT - 1) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
cit_release(fa.row_tok, fa.tok_left, fa.qctl, fa.cq, reinterpret_cast<volatile int*>(e)[6],
reinterpret_cast<volatile int*>(e)[7], lane);
}
}
++seen;
}
if (r < 0) break;
__nanosleep(64);
okc7_spin_check(t0);
}
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
#else
int k = 0;
uint32_t iph = 0;
while (true) {
mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
if (threadIdx.x == 0) iring[k] = atomicAdd(fa.g1.counter, 1);
named_bar_sync(3, 128);
const int item = iring[k];
named_bar_sync(3, 128);
if (threadIdx.x == 0) mbar_arrive(ibar + 8 * k);
if (item >= nitems) break;
const bool second = item >= n1;
const Args& p = second ? fa.g2 : fa.g1;
const int it2 = second ? item - n1 : item;
const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
const int4 ti = p.tiles[tile];
const int e = ti.x, row0 = ti.y, n = ti.z;
if (second) {
if (threadIdx.x == 0) {
const unsigned long long t0 = okc7_now();
while (atomicAdd(fa.done + tile, 0) < fa.g1.NT) { __nanosleep(64); okc7_spin_check(t0); }
__threadfence();
}
named_bar_sync(3, 128);
}
const int kps = kps_for(n);
const int xb = n * 128;
const uint8_t* wsrc = p.wrep + ((size_t)(e * p.NT + ntile) * KS) * WBLK;
const uint8_t* xsrc = p.xt + (size_t)row0 * 8192;
for (int it = 0; it < KS / kps; ++it) {
mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
const uint32_t dst = smem_u32(ring + slot * SLOT);
const int nx = kps * xb / 16, nw = kps * WBLK / 16;
for (int i = threadIdx.x; i < nx + nw; i += 128) {
const uint8_t* src = i < nx ? xsrc + (size_t)it * kps * xb + i * 16 : wsrc + (size_t)it * kps * WBLK + (i - nx) * 16;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + i * 16), "l"(src) : "memory");
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bars + 8 * slot) : "memory");
if (++slot == NSLOT) { slot = 0; ph ^= 1; }
}
k ^= 1;
if (k == 0) iph ^= 1;
}
asm volatile("cp.async.wait_all;" ::: "memory");
#endif
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (!MOE_CONS_FIRST) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
#endif
int k = 0;
uint32_t iph = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
volatile long long* pq = pubq;
#else
volatile long long* pq = nullptr;
#endif
while (true) {
mbar_wait(ibar + 8 * k, iph);
const int item = iring[k];
named_bar_sync(1, 256);
if (MOE_ALLLANE_RELEASE || threadIdx.x == MOE_CB) mbar_arrive(ibar + 16 + 8 * k);
if (item >= nitems) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (threadIdx.x == MOE_CB) {
const int pubn = *reinterpret_cast<volatile int*>(base + 244);
asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(base + 240)), "r"(-(pubn + 1)) : "memory");
}
#endif
#ifndef CIT_DBG_NOCOMBINE
#define CIT_DBG_NOCOMBINE 0
#endif
if (MOE_CIT && fa.cit != nullptr && !CIT_DBG_NOCOMBINE) cit_combine(fa, threadIdx.x - MOE_CB, base);
break;
}
k ^= 1;
if (k == 0) iph ^= 1;
unsigned long long t_start = 0;
if (fa.dbg && threadIdx.x == MOE_CB) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
const bool first = item < n1;
const Args& p = first ? fa.g1 : fa.g2;
const int it2 = first ? item : item - n1;
const int tile = it2 / p.NT, ntile = it2 - tile * p.NT;
const int4 ti = p.tiles[tile];
int* dn = first ? fa.done + tile : ((MOE_CIT && fa.cit != nullptr) ? fa.cit + tile : nullptr);
unsigned long long t_mid = 0;
unsigned long long* tm = (fa.dbg && threadIdx.x == MOE_CB) ? &t_mid : nullptr;
switch (ti.z) {
case 32: consumer_item<32, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
case 64: consumer_item<64, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#ifndef MOE_ONLY_SMALL
case 128: consumer_item<128, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#if MOE_FINE_TILES
#if MOE_FINE_MASK & 1
case 96:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<96>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<96, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
#endif
#if MOE_FINE_MASK & 2
case 160:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<160>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<160, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
#endif
#if MOE_FINE_MASK & 4
case 192:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<192>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<192, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
#endif
#if MOE_FINE_MASK & 8
case 224:
if constexpr (FINE != 0) {
if constexpr (MOE_FINE_NOINLINE) consumer_item_ni<224>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
else consumer_item<224, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w);
}
break;
#endif
#endif
default: consumer_item<256, MOE_CB>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, tm, pq, ti.w); break;
#endif
}
if (fa.dbg && threadIdx.x == MOE_CB) {
unsigned long long t_end;
unsigned int smid;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
fa.dbg[(size_t)item * 4 + 0] = t_start;
fa.dbg[(size_t)item * 4 + 1] = t_end;
fa.dbg[(size_t)item * 4 + 2] = smid | ((unsigned long long)(t_mid - t_start) << 16);
fa.dbg[(size_t)item * 4 + 3] = blockIdx.x;
}
}
}
}
DEVI int rem_tile(int r, int fine) {
if (r == 0) return 0;
if (r <= 32) return 32;
if (r <= 64) return 64;
#if MOE_FINE_TILES
if (!fine) return r <= 128 ? 128 : 256;
if ((MOE_FINE_MASK & 1) && r <= 96) return 96;
if (r <= 128) return 128;
if ((MOE_FINE_MASK & 2) && r <= 160) return 160;
if ((MOE_FINE_MASK & 4) && r <= 192) return 192;
if ((MOE_FINE_MASK & 8) && r <= 224) return 224;
return 256;
#else
return r <= 128 ? 128 : 256;
#endif
}
#ifndef MOE_SPLIT_REM
#define MOE_SPLIT_REM 1
#endif
DEVI void rem_tiles(int r, int fine, int& na, int& nb) {
if (MOE_SPLIT_REM && !fine && r > 128 && r <= 192) {
na = 128;
nb = rem_tile(r - 128, 0);
} else {
na = rem_tile(r, fine);
nb = 0;
}
}
DEVI void plan_warp(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order, int e) {
const int fine = order >> 8;
order &= 255;
const int c = counts[e];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
const int rows = full * 256 + nr + nb;
const int nt = full + (nr > 0) + (nb > 0);
int cnt[10];
cnt[0] = rows;
#pragma unroll
for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
cnt[9] = nt;
int incl[10];
#pragma unroll
for (int k = 0; k < 10; ++k) {
int v = cnt[k];
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int a2 = __shfl_up_sync(0xffffffffu, v, o);
if (e >= o) v += a2;
}
incl[k] = v;
}
int tot[10];
#pragma unroll
for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
const int r0 = incl[0] - rows;
offsets[e] = r0;
rows_per_expert[e] = rows;
if (e == 31) *ntiles = tot[9];
if (order == 0) {
const int t0 = incl[9] - nt;
for (int i = 0; i < full; ++i) tiles[t0 + i] = make_int4(e, r0 + 256 * i, 256, 256);
if (nr) tiles[t0 + full] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
if (nb) tiles[t0 + full + 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
return;
}
int cbase[8];
{
int acc = 0;
#pragma unroll
for (int k = 0; k < 8; ++k) { cbase[k] = (k == 6) ? 0 : acc; acc = (k == 5) ? 0 : acc + tot[1 + k]; }
}
const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
auto pos_big = [&](int k) -> int {
if (order == 1 || B == 0) return k;
return k + min(S, (4 * k * S) / (5 * B));
};
auto pos_small = [&](int j) -> int {
if (order == 1) return B + j;
if (B == 0) return j;
const int lim = (4 * S) / 5;
const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
return j + bb;
};
const int p256 = cbase[0] + incl[1] - cnt[1];
for (int i = 0; i < full; ++i) tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
for (int k = 1; k < 6; ++k)
if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}
__global__ void moe_plan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int4* __restrict__ tiles,
int* __restrict__ ntiles, int* __restrict__ rows_per_expert, int order) {
pdl_enter();
plan_warp(counts, offsets, tiles, ntiles, rows_per_expert, order, threadIdx.x);
}
#ifndef MOE_GATHER_MINB
#define MOE_GATHER_MINB 1
#endif
#ifndef MOE_PADFILL_PARTS
#define MOE_PADFILL_PARTS 8
#endif
template <bool PLAN>
__global__ void __launch_bounds__(256, MOE_GATHER_MINB) moe_gather_kernel(const __nv_bfloat16* __restrict__ p,
const __nv_bfloat16* __restrict__ gw, const int* __restrict__ lid,
const int* __restrict__ pos, const int* __restrict__ offsets_in,
const int* __restrict__ counts, uint8_t* __restrict__ xt,
int* __restrict__ rrow, int T, int* __restrict__ offsets_out = nullptr,
int4* __restrict__ tiles = nullptr, int* __restrict__ ntiles = nullptr,
int* __restrict__ rows_out = nullptr, int order = 0,
int* __restrict__ row_tok = nullptr, int* __restrict__ cq = nullptr,
int* __restrict__ qtail = nullptr) {
#ifndef MOE_GATHER_GPRE
#define MOE_GATHER_GPRE 0
#endif
#if MOE_GATHER_GPRE
float4 gpre[4];
#pragma unroll
for (int i = 0; i < 4; ++i) gpre[i] = g1p4(gw + threadIdx.x * 16 + 4 * i);
#endif
pdl_enter();
const int tok = blockIdx.x;
const int tid = threadIdx.x;
const int fine = order >> 8;
__shared__ float red[8];
__shared__ int off_s[32];
const int* offsets = offsets_in;
if constexpr (PLAN) {
if (tid < 32) {
const int c = counts[tid];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
const int rows = full * 256 + nr + nb;
int v = rows;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int a2 = __shfl_up_sync(0xffffffffu, v, o);
if (tid >= o) v += a2;
}
off_s[tid] = v - rows;
if (blockIdx.x == 0) plan_warp(counts, offsets_out, tiles, ntiles, rows_out, order, tid);
}
offsets = off_s;
}
if (tok >= T) {
if constexpr (PLAN) __syncthreads();
const int idx = tok - T, e = idx / MOE_PADFILL_PARTS, part = idx % MOE_PADFILL_PARTS;
const int c = counts[e];
const int full = c >> 8, r = c & 255;
int nr, nb;
rem_tiles(r, fine, nr, nb);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const int n = q ? nb : nr;
if (n == 0) continue;
const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
const int used = q ? r - nr : (r < nr ? r : nr);
for (int lr = used + part; lr < n; lr += MOE_PADFILL_PARTS) {
for (int i = tid; i < 64 * 8; i += 256) {
const int stg = i >> 3, ch = i & 7;
*reinterpret_cast<uint4*>(xt + (size_t)r0 * 8192 + (size_t)stg * n * 128 + lr * 128 + ch * 16) =
make_uint4(0, 0, 0, 0);
}
}
}
return;
}
const uint4* src = reinterpret_cast<const uint4*>(p + (size_t)tok * 4096 + tid * 16);
uint4 v0 = src[0], v1 = src[1];
__shared__ long long mrow[8];
__shared__ int mn[8], mlr[8];
if constexpr (PLAN) __syncwarp();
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
rem_tiles(r, fine, nr, nb);
const int tl = ps >> 8;
int row0 = offsets[l] + 256 * tl, lr = ps & 255, n = tl < full ? 256 : nr;
if (tl >= full && nb && lr >= nr) {
row0 += nr;
lr -= nr;
n = nb;
}
rrow[tok * 8 + k] = row0 + lr;
if (row_tok != nullptr) row_tok[row0 + lr] = tok;
mrow[k] = (long long)row0 * 8192 + lr * 128;
mn[k] = n;
mlr[k] = lr;
}
if (cq != nullptr) {
const unsigned lm = __ballot_sync(0xffu, l >= 0);
if (k == 0 && lm == 0) {
const int i = atomicAdd(qtail, 1);
asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(cq + i), "r"(tok + 1) : "memory");
}
}
}
float f[16];
const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
for (int i = 0; i < 4; ++i) {
float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
f[2 * i] = a.x; f[2 * i + 1] = a.y; f[8 + 2 * i] = b.x; f[8 + 2 * i + 1] = b.y;
}
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += f[i] * f[i];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if ((tid & 31) == 0) red[tid >> 5] = ss;
__syncthreads();
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i];
const float rr = gw != nullptr ? rsqrtf(tot / 4096.f + 1e-5f) : 1.f;
uint32_t outw[8];
#pragma unroll
for (int i = 0; i < 4; ++i) {
#if MOE_GATHER_GPRE
const float4 gg = gpre[i];
#else
const float4 gg = gw != nullptr ? g1p4(gw + tid * 16 + 4 * i) : make_float4(1.f, 1.f, 1.f, 1.f);
#endif
__nv_bfloat162 a = __floats2bfloat162_rn(f[4 * i] * rr * gg.x, f[4 * i + 1] * rr * gg.y);
__nv_bfloat162 b = __floats2bfloat162_rn(f[4 * i + 2] * rr * gg.z, f[4 * i + 3] * rr * gg.w);
outw[2 * i] = bf162_u32(a);
outw[2 * i + 1] = bf162_u32(b);
}
#if OKC7_L02
const int S4 = (tid >> 4) * 4, tq = (tid >> 2) & 3, jq = tid & 3;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int n = mn[k];
if (n == 0) continue;
const int lr = mlr[k];
const int x = lr & 7;
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
uint8_t* rowp = xt + mrow[k] + (size_t)(S4 + lg) * n * 128 + tq * 4;
#pragma unroll
for (int ih = 0; ih < 2; ++ih) *reinterpret_cast<uint32_t*>(rowp + (((jq * 2 + ih) ^ x) << 4)) = outw[2 * lg + ih];
}
}
#else
const int stg = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int n = mn[k];
if (n == 0) continue;
const int lr = mlr[k];
uint8_t* rowp = xt + mrow[k] + (size_t)stg * n * 128;
const int x = lr & 7;
*reinterpret_cast<uint4*>(rowp + ((ch0 ^ x) << 4)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
*reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ x) << 4)) = make_uint4(outw[4], outw[5], outw[6], outw[7]);
}
#endif
}
#ifndef ROUTE_WARPS
#define ROUTE_WARPS 16
#endif
__global__ void __launch_bounds__(ROUTE_WARPS * 32) moe_route_kernel(const float* __restrict__ logits,
const float* __restrict__ bias,
const int* __restrict__ lstart, int* __restrict__ ids,
float* __restrict__ wout, int* __restrict__ lid,
int* __restrict__ pos, int* __restrict__ cnt, int T,
int* __restrict__ tok_left = nullptr, int* __restrict__ cq = nullptr) {
pdl_enter();
__shared__ int s_cnt[32], s_base[32];
const int t = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
__syncthreads();
int e_mine = 0, loc = 0, lpos = 0;
bool local = false;
float w_mine = 0.f;
if (t < T) {
const float* lg = logits + (size_t)t * 512;
float sv[8], bv[8];
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int e = lane + 32 * j;
const float x = (lg[e] + lg[256 + e]) * 0.1767766952966369f;
sv[j] = 1.f / (1.f + expf(-x));
bv[j] = sv[j] + bias[e];
}
int sel_e[8];
float sel_s[8];
#ifndef ROUTE_REDUX
#define ROUTE_REDUX 1
#endif
#pragma unroll
for (int k = 0; k < 8; ++k) {
float bvv = bv[0];
int be = lane;
#pragma unroll
for (int j = 1; j < 8; ++j) {
if (bv[j] > bvv) { bvv = bv[j]; be = lane + 32 * j; }
}
#if ROUTE_REDUX
{
const uint32_t u = __float_as_uint(bvv);
const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)be : 0xffffffffu);
}
#else
#pragma unroll
for (int off = 16; off > 0; off >>= 1) {
const float ov = __shfl_xor_sync(0xffffffffu, bvv, off);
const int oe = __shfl_xor_sync(0xffffffffu, be, off);
if (ov > bvv || (ov == bvv && oe < be)) { bvv = ov; be = oe; }
}
#endif
float mys = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j == (be >> 5)) mys = sv[j];
}
sel_s[k] = __shfl_sync(0xffffffffu, mys, be & 31);
sel_e[k] = be;
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (lane + 32 * j == be) bv[j] = -INFINITY;
}
}
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sum += sel_s[k];
e_mine = sel_e[0];
float sk = sel_s[0];
#pragma unroll
for (int k = 1; k < 8; ++k) {
if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
}
w_mine = sk / (sum + 1e-15f);
loc = (e_mine - *lstart + 256) % 256;
local = lane < 8 && loc < 32;
if (local) lpos = atomicAdd(&s_cnt[loc], 1);
}
__syncthreads();
if (threadIdx.x < 32) {
const int c = s_cnt[threadIdx.x];
s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
}
__syncthreads();
if (t < T && tok_left != nullptr) {
const unsigned lm = __ballot_sync(0xffffffffu, local);
if (lane == 0) {
tok_left[t] = __popc(lm);
cq[t] = 0;
}
}
if (t < T && lane < 8) {
ids[t * 8 + lane] = e_mine;
wout[t * 8 + lane] = w_mine;
lid[t * 8 + lane] = local ? loc : -1;
pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
}
}
__global__ void __launch_bounds__(256) moe_combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow,
const int* __restrict__ lid, const float* __restrict__ topw,
const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out) {
pdl_enter();
const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
__shared__ float red[4][8];
int rows[8];
float wts[8];
int nl = 0;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int l = lid[tok * 8 + k];
if (l >= 0) {
rows[nl] = rrow[tok * 8 + k];
wts[nl] = topw[tok * 8 + k];
++nl;
}
}
float g[16];
{
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 q = g1p4(pw + tid * 16 + 4 * i);
g[4 * i] = q.x; g[4 * i + 1] = q.y; g[4 * i + 2] = q.z; g[4 * i + 3] = q.w;
}
}
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#ifndef COMB_GROUP
#define COMB_GROUP 2
#endif
for (int k0 = 0; k0 < nl; k0 += COMB_GROUP) {
float x[COMB_GROUP][16];
float ss[COMB_GROUP];
#pragma unroll
for (int u = 0; u < COMB_GROUP; ++u) {
ss[u] = 0.f;
if (k0 + u < nl) {
const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)rows[k0 + u] * 4096 + tid * 16);
const uint4 v0 = src[0], v1 = src[1];
const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h0[i]), q = __bfloat1622float2(h1[i]);
x[u][2 * i] = f.x * g[2 * i]; x[u][2 * i + 1] = f.y * g[2 * i + 1];
x[u][8 + 2 * i] = q.x * g[8 + 2 * i]; x[u][8 + 2 * i + 1] = q.y * g[8 + 2 * i + 1];
}
#pragma unroll
for (int i = 0; i < 16; ++i) ss[u] += x[u][i] * x[u][i];
} else {
#pragma unroll
for (int i = 0; i < 16; ++i) x[u][i] = 0.f;
}
}
#pragma unroll
for (int u = 0; u < COMB_GROUP; ++u) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
}
if (k0) __syncthreads();
if (lane == 0) {
#pragma unroll
for (int u = 0; u < COMB_GROUP; ++u) red[u][warp] = ss[u];
}
__syncthreads();
#pragma unroll
for (int u = 0; u < COMB_GROUP; ++u) {
if (k0 + u < nl) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += red[u][w];
const float sc = rsqrtf(tot / 4096.f + 1e-8f) * wts[k0 + u];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] += x[u][i] * sc;
}
}
}
uint4 o0, o1;
__nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
__nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
for (int i = 0; i < 4; ++i) {
b0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
b1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 16);
dst[0] = o0;
dst[1] = o1;
}
}
#include <cuda_runtime.h>
using namespace okc_moe;
#ifndef OKC_PDL
#define OKC_PDL 0
#endif
template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
#if OKC_PDL
cudaLaunchConfig_t cfg = {};
cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
#else
k<<<g, b, smem, st>>>(((KArgs)args)...);
#endif
}
#ifndef MOE_PADFILL
#define MOE_PADFILL 1
#endif
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
int* row_tok, int* cq, int* qtail) {
okc_launch(moe_gather_kernel<true>, dim3(T + (MOE_PADFILL ? 32 * MOE_PADFILL_PARTS : 0)), dim3(256), 0, st, (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
}
void k_moe_combine(const void* y, const int* rrow, const int* lid, const float* topw, const void* pw, void* out, int T,
cudaStream_t st) {
okc_launch(moe_combine_kernel, dim3(T), dim3(256), 0, st, (const __nv_bfloat16*)y, rrow, lid, topw, (const __nv_bfloat16*)pw, (__nv_bfloat16*)out);
}
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale, void* out,
int NT, int smem, int* counter) {
Args a;
a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0; a.mul16 = 16u; a.mul64 = 64u;
return a;
}
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg, int flags,
cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
const int* lid, const float* topw, const void* pw, void* out, int T) {
FusedArgs fa;
fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;
fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;
fa.dbg = (unsigned long long*)dbg;
fa.flags = flags;
fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);
fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);
fa.g1.flags = flags;
fa.g2.flags = flags;
fa.done = done;
if ((fa.flags >> 8) & 1)
okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
else
okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
namespace okc7 {
constexpr int SRC_STAGE = 36864;
constexpr int SRC_NUB = 16 * SRC_STAGE;
constexpr int VJ_BLK = 4608;
constexpr int NLOCAL = 32;
DEVI uint32_t rp_00(uint32_t s) { return (s & 0x81c081c0u) | (__funnelshift_l(s, s, 6) & 0x081c081cu); }
DEVI uint32_t rp_01(uint32_t s) { return (__funnelshift_l(s, s, 4) & 0x02030203u) | (__funnelshift_l(s, s, 22) & 0x70207020u) | (__funnelshift_l(s, s, 28) & 0x04000400u); }
DEVI uint32_t rp_10(uint32_t s) { return (__funnelshift_l(s, s, 3) & 0x00180018u) | (__funnelshift_l(s, s, 8) & 0x08000800u) | (__funnelshift_l(s, s, 13) & 0x81c081c0u) | (__funnelshift_l(s, s, 30) & 0x00040004u); }
DEVI uint32_t rp_11(uint32_t s) { return (__funnelshift_l(s, s, 1) & 0x00020002u) | (__funnelshift_l(s, s, 3) & 0x70207020u) | (__funnelshift_l(s, s, 6) & 0x02000200u) | (__funnelshift_l(s, s, 25) & 0x04000400u) | (__funnelshift_l(s, s, 28) & 0x00010001u); }
__constant__ uint32_t RP_R[2][2][5] = {{{0, 6, 0, 0, 0}, {4, 22, 28, 0, 0}}, {{3, 8, 13, 30, 0}, {1, 3, 6, 25, 28}}};
__constant__ uint32_t RP_M[2][2][5] = {{{0x81c081c0u, 0x081c081cu, 0x00000000u, 0x00000000u, 0x00000000u}, {0x02030203u, 0x70207020u, 0x04000400u, 0x00000000u, 0x00000000u}}, {{0x00180018u, 0x08000800u, 0x81c081c0u, 0x00040004u, 0x00000000u}, {0x00020002u, 0x70207020u, 0x02000200u, 0x04000400u, 0x00010001u}}};
DEVI int kinv(int k) {
const int lg = (k >> 2) & 3, j = (k >> 4) & 3, t = (k >> 6) & 3, i = k & 3;
return ((lg * 4 + j) << 4) | (t << 1) | (i & 1) | ((i >> 1) << 3);
}
template <bool GATED>
__global__ void __launch_bounds__(256, 3) repack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
const int* __restrict__ inv_rows, const int* __restrict__ cnt) {
constexpr int R = GATED ? 8192 : 4096;
constexpr int NT = R / 128;
extern __shared__ __align__(16) uint8_t sm[];
const int e = blockIdx.y;
if (cnt != nullptr && cnt[e] == 0) return;
const int G = blockIdx.x >> 4, c = blockIdx.x & 15;
const int tid = threadIdx.x;
const uint8_t* s_e = src + (size_t)e * R * 2304;
constexpr int V = SRC_STAGE / 16;
const uint4* g0 = reinterpret_cast<const uint4*>(s_e + (size_t)(2 * G) * SRC_NUB + (size_t)c * SRC_STAGE);
const uint4* g1 = reinterpret_cast<const uint4*>(s_e + (size_t)(2 * G + 1) * SRC_NUB + (size_t)c * SRC_STAGE);
uint4* s4 = reinterpret_cast<uint4*>(sm);
#pragma unroll 3
for (int i = tid; i < V; i += 256) {
const uint4 a = __ldg(g0 + i), b = __ldg(g1 + i);
s4[i] = a;
s4[V + i] = b;
}
__syncthreads();
const uint32_t* sw = reinterpret_cast<const uint32_t*>(sm);
uint32_t* d_e = reinterpret_cast<uint32_t*>(dst + (size_t)e * NT * 64 * VJ_BLK);
auto row_words = [&](int n0) {
const int rl = (GATED ? __ldg(inv_rows + n0) : n0) - 512 * G;
return (rl >> 8) * 9216 + ((rl >> 6) & 3) * 2304 + ((rl >> 4) & 3) * 128 + (rl & 7) * 16;
};
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
const int widx = tid + 256 * sl;
const int j = widx & 3, t = (widx >> 2) & 3, g = (widx >> 4) & 7, q = widx >> 7;
const int lh = t & 1;
uint32_t rr0[5], mm0[5], rr1[5], mm1[5];
#pragma unroll
for (int u = 0; u < 5; ++u) {
rr0[u] = lh ? RP_R[1][0][u] : RP_R[0][0][u];
mm0[u] = lh ? RP_M[1][0][u] : RP_M[0][0][u];
rr1[u] = lh ? RP_R[1][1][u] : RP_R[0][1][u];
mm1[u] = lh ? RP_M[1][1][u] : RP_M[0][1][u];
}
const int kb0 = (t >> 1) * 512 + j, kb1 = kb0 + 1024;
#pragma unroll
for (int ntl = 0; ntl < 4; ++ntl) {
const int nt = 4 * G + ntl;
const int rw = row_words(GATED ? 64 * nt + 8 * q + g : nt * 128 + q * 16 + g);
#pragma unroll
for (int ksl = 0; ksl < 4; ++ksl) {
const uint32_t s0 = sw[rw + kb0 + ksl * 4], s1 = sw[rw + kb1 + ksl * 4];
uint32_t w = 0;
#pragma unroll
for (int u = 0; u < 5; ++u) w |= (__funnelshift_l(s0, s0, rr0[u]) & mm0[u]) | (__funnelshift_l(s1, s1, rr1[u]) & mm1[u]);
d_e[(size_t)(nt * 64 + 4 * c + ksl) * (VJ_BLK / 4) + widx] = w;
}
}
}
{
const int i = tid & 127, half_blk = tid >> 7;
const int q = i >> 4, g = (i >> 1) & 7;
#pragma unroll
for (int ntl = 0; ntl < 4; ++ntl) {
const int nt = 4 * G + ntl;
const int rl = (GATED ? __ldg(inv_rows + 64 * nt + 8 * q + g) : nt * 128 + q * 16 + g) - 512 * G;
const int base = (rl >> 8) * SRC_STAGE + ((rl >> 6) & 3) * 9216 + 8192 + (((rl >> 4) & 3) * 8 + (rl & 7)) * 32 + 4 * (i & 1);
#pragma unroll
for (int m = 0; m < 2; ++m) {
const int ksl = half_blk + 2 * m;
d_e[(size_t)(nt * 64 + 4 * c + ksl) * (VJ_BLK / 4) + 1024 + i] = sw[(base + ksl * 8) >> 2];
}
}
}
}
__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ ids, const int* __restrict__ ls, int T,
int* __restrict__ lid, int* __restrict__ pos, int* __restrict__ cnt,
int* __restrict__ zero, int nzero) {
const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int lo = __ldg(ls);
__shared__ int wsum[32];
for (int i = e * 1024 + tid; i < nzero; i += NLOCAL * 1024) zero[i] = 0;
int running = 0;
for (int t0 = 0; t0 < T; t0 += 1024) {
const int t = t0 + tid;
int hit = -1;
if (t < T) {
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int l = __ldg(ids + (size_t)t * 8 + k) - lo;
if (l == e) hit = k;
if (e == 0 && (l < 0 || l >= NLOCAL)) {
lid[(size_t)t * 8 + k] = -1;
pos[(size_t)t * 8 + k] = 0;
}
}
}
const unsigned m = __ballot_sync(0xffffffffu, hit >= 0);
if (lane == 0) wsum[warp] = __popc(m);
__syncthreads();
if (warp == 0) {
int v = wsum[lane];
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, v, o);
if (lane >= o) v += u;
}
wsum[lane] = v;
}
__syncthreads();
if (hit >= 0) {
const int p = running + (warp ? wsum[warp - 1] : 0) + __popc(m & ((1u << lane) - 1u));
lid[(size_t)t * 8 + hit] = e;
pos[(size_t)t * 8 + hit] = p;
}
running += wsum[31];
__syncthreads();
}
if (tid == 0) cnt[e] = running;
}
}
static cudaStream_t okc7_stream() { return at::cuda::getCurrentCUDAStream(); }
void vj_init(int64_t smem) {
k_moe_init((int)smem);
cudaFuncSetAttribute(okc7::repack_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * okc7::SRC_STAGE);
cudaFuncSetAttribute(okc7::repack_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * okc7::SRC_STAGE);
}
void vj_route(torch::Tensor ids, torch::Tensor ls, torch::Tensor lid, torch::Tensor pos, torch::Tensor zb) {
const int T = (int)ids.size(0);
TORCH_CHECK(ids.is_contiguous() && ids.size(1) == 8 && ids.scalar_type() == torch::kInt32);
okc7::route_kernel<<<okc7::NLOCAL, 1024, 0, okc7_stream()>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), T,
lid.data_ptr<int>(), pos.data_ptr<int>(), zb.data_ptr<int>(), zb.data_ptr<int>() + okc7::NLOCAL,
(int)zb.numel() - okc7::NLOCAL);
}
void vj_repack(torch::Tensor w13, torch::Tensor w2, torch::Tensor inv13, torch::Tensor cnt, torch::Tensor w13r,
torch::Tensor w2r) {
TORCH_CHECK(w13.numel() == (int64_t)okc7::NLOCAL * 8192 * 2304 && w2.numel() == (int64_t)okc7::NLOCAL * 4096 * 2304);
TORCH_CHECK(w13r.numel() >= (int64_t)okc7::NLOCAL * 64 * 64 * okc7::VJ_BLK && w2r.numel() >= (int64_t)okc7::NLOCAL * 32 * 64 * okc7::VJ_BLK);
const int* c = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
okc7::repack_kernel<true><<<dim3(16 * 16, okc7::NLOCAL), 256, 2 * okc7::SRC_STAGE, okc7_stream()>>>(
w13.data_ptr<uint8_t>(), w13r.data_ptr<uint8_t>(), inv13.data_ptr<int>(), c);
okc7::repack_kernel<false><<<dim3(8 * 16, okc7::NLOCAL), 256, 2 * okc7::SRC_STAGE, okc7_stream()>>>(
w2.data_ptr<uint8_t>(), w2r.data_ptr<uint8_t>(), nullptr, c);
}
void vj_gather_plan(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts, torch::Tensor xt,
torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
torch::Tensor rows, int64_t order) {
k_moe_gather_plan(x.data_ptr(), nullptr, lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(),
rows.data_ptr<int>(), (int)order, (int)x.size(0), okc7_stream(), nullptr, nullptr, nullptr);
}
void vj_fused(torch::Tensor w13r, torch::Tensor w2r, torch::Tensor xt, torch::Tensor inter, torch::Tensor y,
torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas,
int64_t smem, torch::Tensor zb, int64_t flags, torch::Tensor rrow, torch::Tensor lid) {
int* z = zb.data_ptr<int>() + okc7::NLOCAL;
k_moe_fused(w13r.data_ptr(), w2r.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem, z, z + 1,
nullptr, (int)flags, okc7_stream(), nullptr, nullptr, nullptr, nullptr, nullptr, rrow.data_ptr<int>(),
lid.data_ptr<int>(), nullptr, nullptr, nullptr, (int)rrow.size(0));
}
void vj_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw,
torch::Tensor out) {
k_moe_combine(y.data_ptr(), rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(),
out.data_ptr(), (int)out.size(0), okc7_stream());
}
