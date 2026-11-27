#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
// vx: routed experts (NVFP4 W4A16 SwiGLU MoE + post-expert RMSNorm combine) for Hopper (booth-algo, 2026, written
// from scratch). One persistent CTA per SM (4 consumer warpgroups + a producer warpgroup) pulls phase-A units, phase-B
// units and token combines from a global queue; per-job counters replace grid barriers.
// Credits: the s4 code precode and its decode (dq4), the 6-bit block-scale fields (SC6) and their 8-view tiling are
// George Wu's (GeorgeWu1204; the WGS weight-piece layout is from github.com/vjeux/okc-2026, Apache-2.0). vx streams its
// own unit copies, K-permuted (one scale pair per 4 code words).
#include <cuda_bf16.h>
#include <stdint.h>
#include <optional>
#include <tvm/ffi/extra/stl.h>
#define VX_PSLEEP 2000
#define VX_REGS 112
#define VX_PREGS 32
#define VX_NGF 2
// VX_MMAX: tokens per call (256: decode / verify / short prefill). Larger values build the prefill instance: route
// -> slot in global scratch, slot -> job from the per-expert job stride, whole-K phase B (y stored once as BF16).
#ifndef VX_MMAX
#define VX_MMAX 256
#endif
#if VX_MMAX > 256
#define VX_LARGE 1
#define VX_NS vx_large
#define VX_KERNEL vx_moe_large
#define VX_BLT 0
#else
#define VX_LARGE 0
#define VX_NS vx
#define VX_KERNEL vx_moe
#define VX_BLT 8
#endif
namespace VX_NS {
constexpr int HD = 4096;
constexpr int NCW = 16, NC = NCW * 32, NTL = NC + 128;
constexpr int PIECE = 8960, STAGE = 4 * PIECE;
constexpr int NSW = 3;   // weight ring stages
constexpr int NMAX = 64;  // tokens per job
constexpr int XSLOT = NMAX * 512;
constexpr int NSX = 3;   // x ring stages: the x ring advances with the weight ring
constexpr int MMAX = VX_MMAX, RMAX = MMAX * 8;
constexpr int JMAX = 32 + RMAX / NMAX + 16;
#if VX_LARGE
// jobs: at most RMAX / NMAX full jobs plus one partial job per expert; one bit each in the producer's job masks
constexpr int NJW = (RMAX / NMAX + 32 + 31) / 32;
static_assert(32 * NJW <= JMAX && JMAX <= 32767, "job indices are 16-bit");
static_assert(3 * RMAX <= NSX * XSLOT, "plan A's per-route scratch lives in the idle x ring");
using job_t = short;
#else
using job_t = unsigned char;
#endif
constexpr int NIQ = 4;
constexpr int NRL = 16;
constexpr int C_CLAIM = 0, C_EXIT = 2, C_SOR = 4, C_DA = 16, C_DB = 16 + JMAX, C_DG = 16 + 2 * JMAX, C_DZ = 16 + 3 * JMAX, C_N = 16 + 4 * JMAX;
constexpr int C_PAR = 2 * C_N, C_TOT = 2 * C_N + 1;  // two alternating sets + the parity word
constexpr int DA_FULL = 32 * 4, DB_FULL = 16 * 16;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr unsigned FULL = 0xffffffffu;
struct Params {
	const unsigned char* wA; const unsigned char* wB;
	const float* gsA; const float* gsB;
	const __nv_bfloat16* normw;
	const __nv_bfloat16* x; const int* ids; const float* tw;
	__nv_bfloat16* xg; __nv_bfloat16* inter; float* ybuf;
	int* ctr;
	__nv_bfloat16* out;
	int M, lo, nloc, zero;  // expert ids lo .. lo + nloc - 1 are local (gsA / gsB / weights by local index)
	float eps;
	// optional RMS norm of x applied as rows are gathered (F.rms_norm's arithmetic); null: x is already normalized
	const __nv_bfloat16* pre_w;
	float pre_eps;
#if VX_LARGE
	int* rslot;  // [RMAX] route -> slot (-1: not local); CTA b writes the routes i with i % gridDim.x == b
#endif
};
struct Smem {
	alignas(1024) unsigned char ring[NSW * STAGE];
	alignas(1024) unsigned char xring[NSX * XSLOT];
	uint64_t wF[NSW], wE[NSW], xE[NSX], iqF[NIQ], iqE[NIQ], tordy, rlF[NRL], rlE[NRL], gdl, go;
	int rl[NRL];
	int iq[NIQ];
	int nJ, nA, nC, nItems, nCbig;
	int cnt[32], off[33], ejf[32], enj[32];
	float gsa[32], gsb[32];
	int wc[NCW][32];
	int jE[JMAX], jS[JMAX], jN[JMAX], jX[JMAX];
	job_t bord[JMAX], bpos[JMAX];  // phase B job order and its inverse
	int ordx[32], lptn[32];  // expert at each order position; jobs ahead of each count rank
#if VX_LARGE
	int eb8[32];             // each expert's job stride (rows), for slot -> job
	uint32_t okb[3][NJW];    // the x producer's job masks (gathered, phase A done, unused)
	short tkey[MMAX];        // combine sort key per token
#else
	short sor[RMAX];
	short tos[RMAX];
	unsigned char sjob[RMAX];
#endif
	short tord[MMAX];
	short gl[RMAX / 32 + 64];
	int ngl;
	int* ctrp;  // this launch's counter set
	int par;
	int xb[33], npe[32];  // x-tile row bases (exclusive prefix of npe), padded counts
	float red[4][4];
	float red2[2][2][8];  // combine: [pair][route of the two][warp of the pair]
	float gss[NCW - 1][4];  // pre-norm: per gather warp, each in-flight row's sum of squares
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// producer-side wait with a suspend-time hint: a waiting producer sleeps instead of taking the consumers' issue slots
__device__ __forceinline__ void mbar_wait_p(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity), "n"(VX_PSLEEP) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// weights: L2 evict-first (streamed once); x / inter tiles: default policy (re-read by every unit of the job)
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void bulk_x(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// K-permuted copies: original bf16 pair op (0..31) of a 64-K chunk -> its logical pair (the host's _vx_perm inverted)
__device__ __forceinline__ int pk_lp(int op) { return 8 * ((op & 7) >> 1) + (op >> 3) + 4 * (op & 1); }
// original column / k (0..4095) -> logical
__device__ __forceinline__ int pk_col(int col) {
	const int o = col & 63;
	return (col & ~63) + 2 * pk_lp(o >> 1) + (o & 1);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
	int v;
	asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void red_add_f32(float* a, float v) {
	asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void wg_bar(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory"); }
__device__ __forceinline__ void cons_bar() { asm volatile("bar.sync 5, %0;\n" ::"n"(NC) : "memory"); }
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
// George Wu's s4 precode: one 32-bit word holds 8 E2M1 codes placed so that rotations / shifts and one mask put each
// pair at the bf16 exponent LSBs + mantissa MSB (value x 2^-126, exact)
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	r0 = __funnelshift_r(q, q, 2) & M;
	r1 = __funnelshift_r(q, q, 6) & M;
	r2 = (q * 16u) & M;
	r3 = (q ^ (q * 256u)) & M;
}
template <int NTT> struct MMA;
template <> struct MMA<1> {
	static __device__ __forceinline__ void mma0(float (&d)[1][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
							: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[1][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
							: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<2> {
	static __device__ __forceinline__ void mma0(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
							: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[2][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
							: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<3> {
	static __device__ __forceinline__ void mma0(float (&d)[3][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
							: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[3][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
							: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<4> {
	static __device__ __forceinline__ void mma0(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
							: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[4][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
							: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<5> {
	static __device__ __forceinline__ void mma0(float (&d)[5][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
							: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[5][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
							: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<6> {
	static __device__ __forceinline__ void mma0(float (&d)[6][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
        "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
        "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
        "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[6][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
        "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
        "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
        "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<7> {
	static __device__ __forceinline__ void mma0(float (&d)[7][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
        "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
        "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
        "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) :
        "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[7][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
        "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
        "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
        "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) :
        "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct MMA<8> {
	static __device__ __forceinline__ void mma0(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
        "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
        "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
        "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]),
        "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
        "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
        "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
        "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
        "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};

// ---- plan (every CTA, redundantly)
__device__ __forceinline__ void gather_eg2(const Params& p, Smem& S);
// plan A (16 consumer warps rank the routes): per-expert counts and slot offsets, experts in count order, jobs (<= NMAX
// tokens, at multiples of 8 rows), row offsets, item counts; warps 1..15 gather x rows while warp 0 plans the jobs
__device__ __forceinline__ void plan_a(const Params& p, Smem& S) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if VX_LARGE
	constexpr int RPT = 8;  // route ids in flight per pass
#else
	constexpr int RPT = RMAX / NC;
#endif
	const int M = p.M, R = M * 8;
	if (warp < NCW) {
		S.wc[warp][lane] = 0;
		__syncwarp();
		const int CH = ((R + NC - 1) / NC) * 32;
		const int i0 = warp * CH, i1 = min(R, i0 + CH);
#if VX_LARGE
#pragma unroll 1
		for (int i0p = i0; i0p < i1; i0p += 32 * RPT) {
#else
		{
			const int i0p = i0;
#endif
		// load all route ids first: the rank loop's __syncwarp would space them one L2 round trip apart
		int idv[RPT];
#pragma unroll
		for (int it = 0; it < RPT; ++it) {
			const int i = i0p + 32 * it + lane;
			idv[it] = i < i1 ? __ldg(p.ids + i) : 0;
		}
#pragma unroll
		for (int it = 0; it < RPT; ++it) {
			const int b = i0p + 32 * it;
			if (b < i1) {
				const int i = b + lane;
				int e = 32;
				if (i < i1) {
					const int v = idv[it] - p.lo;
					if ((unsigned)v < (unsigned)p.nloc) {
						e = v;
						if (i % (int)gridDim.x == (int)blockIdx.x) S.gl[atomicAdd(&S.ngl, 1)] = (short)i;
					}
				}
				const unsigned m = __match_any_sync(FULL, e);
				const int rk = __popc(m & ((1u << lane) - 1u));
				int base = 0;
				if (e < 32) base = S.wc[warp][e];
				__syncwarp();
				if (e < 32 && rk == 0) S.wc[warp][e] = base + __popc(m);
				__syncwarp();
				if (i < i1) {   // scratch in the idle x ring: expert and rank, read by the gather and plan B
					S.xring[i] = (unsigned char)e;
					reinterpret_cast<short*>(S.xring + RMAX)[i] = (short)(base + rk);
				}
			}
		}
		}
	}
	__syncthreads();
	if (warp == 1) {  // the global scales off warp 0's serial planning path
		S.gsa[lane] = lane < p.nloc ? __ldg(p.gsA + lane) * TWO62 : 0.f;
		S.gsb[lane] = lane < p.nloc ? __ldg(p.gsB + lane) * TWO62 : 0.f;
	}
	if (warp == 0) {
		int c = 0;
		for (int w = 0; w < NCW; ++w) { const int x = S.wc[w][lane]; S.wc[w][lane] = c; c += x; }
		S.cnt[lane] = c;
		{  // row offsets and x-tile bases for the gather (the job pass recomputes S.off)
			int incl = c, c8 = (c + 7) & ~7, inc8 = c8;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int t = __shfl_up_sync(FULL, incl, d), t8 = __shfl_up_sync(FULL, inc8, d);
				if (lane >= d) { incl += t; inc8 += t8; }
			}
			S.off[lane] = incl - c;
			if (lane == 31) { S.off[32] = incl; S.xb[32] = inc8; }
			S.xb[lane] = inc8 - c8;
			S.npe[lane] = c8;
		}
	}
	if (warp == 0) asm volatile("bar.arrive 7, %0;\n" ::"n"(NC) : "memory");
	else if (warp < NCW) {
		asm volatile("bar.sync 7, %0;\n" ::"n"(NC) : "memory");
		gather_eg2(p, S);
	}
	if (warp == 0) {
		const int c = S.cnt[lane];
		int incl = c;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, incl, d); if (lane >= d) incl += t; }
		S.off[lane] = incl - c;
		if (lane == 31) S.off[32] = incl;
		int rank = 0;
#pragma unroll 8
		for (int k = 0; k < 32; ++k) { const int ck = __shfl_sync(FULL, c, k); rank += (ck > c) || (ck == c && k < lane); }
		const int nj = c == 0 ? 0 : (c + NMAX - 1) / NMAX;
		// job order: hottest, coldest, 2nd hottest, ... so tensor-heavy and DRAM-heavy units always run together
		const int nT = __popc(__ballot_sync(FULL, c > 0));
		const int want = lane < nT ? ((lane & 1) ? nT - 1 - (lane >> 1) : (lane >> 1)) : lane;
		// want is a permutation of 0..31 (position -> count rank); invert it through smem, then rank -> expert
		S.lptn[want] = lane;  // position of rank `want` (scratch)
		__syncwarp();
		const int mypos = S.lptn[rank];  // this expert's order position
		__syncwarp();
		S.ordx[mypos] = lane;
		__syncwarp();
		const int er = S.ordx[lane];
		const int njr = __shfl_sync(FULL, nj, er);
		int jin = njr;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, jin, d); if (lane >= d) jin += t; }
		const int jf = jin - njr;
		S.ejf[er] = jf; S.enj[er] = njr;
		const int ce = __shfl_sync(FULL, c, er), offe = __shfl_sync(FULL, incl - c, er);
		if (njr > 0) {  // jobs at multiples of 8 rows: each job's x tile is one contiguous piece of the expert tile
			const int b8 = ((ce + njr - 1) / njr + 7) & ~7;
#if VX_LARGE
			S.eb8[er] = b8;
#endif
			for (int q = 0; q < njr; ++q) {
				S.jE[jf + q] = er; S.jN[jf + q] = min(b8, ce - q * b8); S.jS[jf + q] = offe + q * b8;
			}
		}
		__syncwarp();
		const int nJ = __shfl_sync(FULL, jin, 31);
		__syncwarp();
		{  // phase B longest first = experts in count-rank order, each expert's jobs (A positions ejf .. +enj) consecutive
			const int myjf = S.ejf[lane], mynj = c == 0 ? 0 : S.enj[lane];
			S.lptn[rank] = mynj;
			__syncwarp();
			int x = S.lptn[lane], xi = x;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, xi, d); if (lane >= d) xi += t; }
			__syncwarp();
			S.lptn[lane] = xi - x;  // jobs ahead of count rank `lane`
			__syncwarp();
			const int b0 = S.lptn[rank];
			for (int q = 0; q < mynj; ++q) { S.bord[b0 + q] = (job_t)(myjf + q); S.bpos[myjf + q] = (job_t)(b0 + q); }
			__syncwarp();
		}
		int carry = 0;
		for (int j0 = 0; j0 < nJ; j0 += 32) {
			const int j = j0 + lane;
			const int np = j < nJ ? ((S.jN[j] + 7) & ~7) : 0;
			int x = np;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, x, d); if (lane >= d) x += t; }
			if (j < nJ) S.jX[j] = carry + x - np;
			carry += __shfl_sync(FULL, x, 31);
		}
		// items: A units, B units (16 stages; the last VX_BLT jobs in 4-stage pieces for the tail), combines
		if (lane == 0) {
			const int nCsmall = nJ < VX_BLT ? nJ : VX_BLT, nCbig = nJ - nCsmall;
			S.nJ = nJ; S.nCbig = nCbig;
			S.nA = 32 * nJ + 16 * nCbig + 64 * nCsmall; S.nC = (M + 1) >> 1;
			S.nItems = S.nA + S.nC;
		}
	}
	__syncthreads();
}
// plan B (consumer warps): route -> slot, slot -> token, slot -> job from plan A's scratch (each warp maps the routes
// it ranked: base S.wc[warp][e]); the x producer starts after plan B, as it overwrites the scratch
__device__ __forceinline__ void plan_b(const Params& p, Smem& S) {
	const int tid = threadIdx.x;
	const int R = p.M * 8;
	const int CH = ((R + NC - 1) / NC) * 32;
	const short* rk = reinterpret_cast<const short*>(S.xring + RMAX);
	const int warp = tid >> 5, lane = tid & 31;
	const int i0 = warp * CH, i1 = min(R, i0 + CH);
#if VX_LARGE
	// this CTA's share of the global route -> slot table
	const int G = gridDim.x, b = blockIdx.x;
	for (int i = i0 + lane; i < i1; i += 32) {
		if (i % G != b) continue;
		const int e = S.xring[i];
		p.rslot[i] = e < 32 ? S.off[e] + S.wc[warp][e] + rk[i] : -1;
	}
#else
	for (int i = i0 + lane; i < i1; i += 32) {
		const int e = S.xring[i];
		if (e < 32) {
			const int slot = S.off[e] + S.wc[warp][e] + rk[i];
			S.sor[i] = (short)slot; S.tos[slot] = (short)(i >> 3);
		} else {
			S.sor[i] = (short)-1;
		}
	}
	const int nJ = S.nJ;
	for (int jj = warp; jj < nJ; jj += NCW) {
		const int a = S.jS[jj], n = S.jN[jj];
		for (int q = lane; q < n; q += 32) S.sjob[a + q] = (unsigned char)jj;
	}
#endif
}
#if VX_LARGE
// slot -> job: the expert owning the slot (largest e with off[e] <= slot), then its job of stride eb8[e]
__device__ __forceinline__ int slot_job(const Smem& S, int slot) {
	int e = 0;
#pragma unroll
	for (int step = 16; step; step >>= 1)
		if (e + step < 32 && S.off[e + step] <= slot) e += step;
	return S.ejf[e] + (slot - S.off[e]) / S.eb8[e];
}
// every CTA's share of rslot is written (each CTA releases C_SOR after its plan B)
__device__ __forceinline__ void wait_rslot(const Smem& S) {
	while (ld_acquire(S.ctrp + C_SOR) < (int)gridDim.x) __nanosleep(128);
}
#endif
// combine order (one warp, after plan B): tokens by the latest B job they wait for, no local route first; stable,
// because every CTA must compute the same order (combine item c is tokens tord[2c], tord[2c + 1])
__device__ __forceinline__ void plan_tord(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	const int M = p.M, nJ = S.nJ;
	int* kc = &S.wc[0][0];
	for (int i = lane; i < nJ + 2; i += 32) kc[i] = 0;
	__syncwarp();
#if VX_LARGE
	static_assert(JMAX + 2 <= NCW * 32, "combine keys are counted in S.wc");
	wait_rslot(S);
	// pass 1: each token's key (1 + its latest B job position; 0 = no local route) and the key counts
#pragma unroll 1
	for (int t0 = 0; t0 < M; t0 += 32) {
		const int t = t0 + lane;
		int k = -1;
		if (t < M) {
			int sl[8];
#pragma unroll
			for (int r = 0; r < 8; ++r) sl[r] = ld_relaxed(p.rslot + t * 8 + r);
#pragma unroll
			for (int r = 0; r < 8; ++r)
				if (sl[r] >= 0) k = max(k, (int)S.bpos[slot_job(S, sl[r])]);
			S.tkey[t] = (short)(k + 1);
		}
		const int key = t < M ? k + 1 : nJ + 1;
		const unsigned m = __match_any_sync(FULL, key);
		const int base = kc[key];
		__syncwarp();
		if (__popc(m & ((1u << lane) - 1u)) == 0) kc[key] = base + __popc(m);
		__syncwarp();
	}
	int carry = 0;
	for (int k0 = 0; k0 <= nJ; k0 += 32) {
		const int k = k0 + lane;
		const int c = k <= nJ ? kc[k] : 0;
		int x = c;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, x, d); if (lane >= d) x += t; }
		__syncwarp();
		if (k <= nJ) kc[k] = carry + x - c;
		carry += __shfl_sync(FULL, x, 31);
		__syncwarp();
	}
	// pass 2: stable placement in token order
#pragma unroll 1
	for (int t0 = 0; t0 < M; t0 += 32) {
		const int t = t0 + lane;
		const int key = t < M ? (int)S.tkey[t] : nJ + 1;
		const unsigned m = __match_any_sync(FULL, key);
		const int base = kc[key];
		__syncwarp();
		if (__popc(m & ((1u << lane) - 1u)) == 0) kc[key] = base + __popc(m);
		__syncwarp();
		if (t < M) S.tord[base + __popc(m & ((1u << lane) - 1u))] = (short)t;
	}
#else
	constexpr int TPL = (MMAX + 31) / 32;
	int tk[TPL], trk[TPL];
#pragma unroll
	for (int it = 0; it < TPL; ++it) {
		const int t = it * 32 + lane;
		int k = -1;
		if (t < M) {
#pragma unroll
			for (int r = 0; r < 8; ++r) {
				const int s = S.sor[t * 8 + r];
				if (s >= 0) k = max(k, (int)S.bpos[S.sjob[s]]);
			}
		}
		const int key = t < M ? k + 1 : nJ + 1;
		const unsigned m = __match_any_sync(FULL, key);
		const int rk = __popc(m & ((1u << lane) - 1u));
		const int base = kc[key];
		__syncwarp();
		if (rk == 0) kc[key] = base + __popc(m);
		__syncwarp();
		tk[it] = key; trk[it] = base + rk;
	}
	int carry = 0;
	for (int k0 = 0; k0 <= nJ; k0 += 32) {
		const int k = k0 + lane;
		const int c = k <= nJ ? kc[k] : 0;
		int x = c;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, x, d); if (lane >= d) x += t; }
		__syncwarp();
		if (k <= nJ) kc[k] = carry + x - c;
		carry += __shfl_sync(FULL, x, 31);
		__syncwarp();
	}
#pragma unroll
	for (int it = 0; it < TPL; ++it) {
		const int t = it * 32 + lane;
		if (t < M) S.tord[kc[tk[it]] + trk[it]] = (short)t;
	}
#endif
}
// ---- x gather (a slice of the rows per CTA)
// warps 1..15 (480 threads: 16-B pieces t and t + 480 of each row) store this CTA's rows into their experts' x tiles
// (row = expert base + route rank), each piece as 4 bf16 pairs at K-permuted positions; warp 1 then releases counters
__device__ __forceinline__ void gather_eg2(const Params& p, Smem& S) {
	const int t = threadIdx.x - 32;
	const int ng = S.ngl, CH = ((p.M * 8 + NC - 1) / NC) * 32;
	const short* rks = reinterpret_cast<const short*>(S.xring + RMAX);
	auto store = [&](int k, int pc, const uint4 v) {
		const int i = S.gl[k], e = S.xring[i], n = S.wc[i / CH][e] + rks[i], np = S.npe[e];
		uint32_t* b = reinterpret_cast<uint32_t*>(p.xg + (size_t)S.xb[e] * HD + (size_t)(pc >> 5) * np * 256 + (n >> 3) * 2048 +
																							 (n & 7) * 8);
		const int lgb = ((pc >> 3) & 3) * 8, opb = 4 * (pc & 7);
		const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
		for (int m = 0; m < 4; ++m) {
			const int lp = pk_lp(opb + m);
			b[((lgb + (lp >> 2)) * 64 + 2 * (lp & 3)) >> 1] = vv[m];
		}
	};
	const bool two = t < 512 - 480;
	// pre-norm weights of this thread's pieces
#if VX_LARGE
	constexpr bool norm = false;  // prefill normalizes before the call
#else
	const bool norm = p.pre_w != nullptr;
#endif
	uint4 wa = make_uint4(0, 0, 0, 0), wb = make_uint4(0, 0, 0, 0);
	if (norm) {
		wa = __ldg(reinterpret_cast<const uint4*>(p.pre_w) + t);
		if (two) wb = __ldg(reinterpret_cast<const uint4*>(p.pre_w) + t + 480);
	}
	auto sumsq = [](const uint4 v) {
		const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
		float s = 0.f;
#pragma unroll
		for (int m = 0; m < 4; ++m) { const float2 f = __bfloat1622float2(h[m]); s = fmaf(f.x, f.x, s); s = fmaf(f.y, f.y, s); }
		return s;
	};
	auto scale = [](const uint4 v, const uint4 w, float r) {
		const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
		const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&w);
		uint4 o;
		__nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
		for (int m = 0; m < 4; ++m) {
			const float2 f = __bfloat1622float2(h[m]), gw = __bfloat1622float2(g[m]);
			oh[m] = __floats2bfloat162_rn((f.x * r) * gw.x, (f.y * r) * gw.y);
		}
		return o;
	};
#pragma unroll 1
	for (int k0 = 0; k0 < ng; k0 += 4) {  // up to 4 rows' loads in flight per thread
		uint4 a[4], b2[4];
#pragma unroll
		for (int q = 0; q < 4; ++q)
			if (k0 + q < ng) {
				const uint4* row = reinterpret_cast<const uint4*>(p.x + (size_t)(S.gl[k0 + q] >> 3) * HD);
				a[q] = __ldg(row + t);
				if (two) b2[q] = __ldg(row + t + 480);
			}
		if (norm) {  // each row's mean square over all 512 pieces: warp sums, then the 15 warps in a fixed order
			const int gw = t >> 5, gl = t & 31;
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				float ss = 0.f;
				if (k0 + q < ng) ss = sumsq(a[q]) + (two ? sumsq(b2[q]) : 0.f);
#pragma unroll
				for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
				if (gl == 0) S.gss[gw][q] = ss;
			}
			asm volatile("bar.sync 8, %0;\n" ::"n"(NC - 32) : "memory");
#pragma unroll
			for (int q = 0; q < 4; ++q) {
				if (k0 + q >= ng) continue;
				float ss = 0.f;
#pragma unroll
				for (int w = 0; w < NCW - 1; ++w) ss += S.gss[w][q];
				const float r = rsqrtf(ss * (1.f / HD) + p.pre_eps);
				a[q] = scale(a[q], wa, r);
				if (two) b2[q] = scale(b2[q], wb, r);
			}
			asm volatile("bar.sync 8, %0;\n" ::"n"(NC - 32) : "memory");  // gss is reused by the next rows
		}
#pragma unroll
		for (int q = 0; q < 4; ++q)
			if (k0 + q < ng) {
				store(k0 + q, t, a[q]);
				if (two) store(k0 + q, t + 480, b2[q]);
			}
	}
	asm volatile("bar.sync 8, %0;\n" ::"n"(NC - 32) : "memory");
	if (t < 32) {
		asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
		for (int k = t; k < ng; k += 32)
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(S.ctrp + C_DG + S.xring[S.gl[k]]) : "memory");
	}
}
// A / B item `it` (< S.nA) -> phase (0 = A, 1 = B), job, unit, first stage, stages
__device__ __forceinline__ void decode(const Smem& S, int it, int& isB, int& j, int& u, int& s0, int& nst) {
	const int nJ = S.nJ;
	if (it < 32 * nJ) { isB = 0; j = it >> 5; u = it & 31; s0 = 0; nst = 16; return; }
	const int b = it - 32 * nJ, nCbig = S.nCbig;
	isB = 1;
	if (b < 16 * nCbig) { j = b >> 4; u = b & 15; s0 = 0; nst = 16; }
	else { const int x = b - 16 * nCbig; j = nCbig + (x >> 6); u = x & 15; s0 = 4 * ((x >> 4) & 3); nst = 4; }
	j = S.bord[j];  // the B job's position -> job
}
__device__ __forceinline__ int map_item(const Smem& S, int it) { return it < S.nA ? it : -1 - (it - S.nA); }
// ---- producers
__device__ __forceinline__ void wproducer(const Params& p, Smem& S) {
	const int G = gridDim.x;
	const int nItems = S.nItems;
	int it = blockIdx.x, k = 0, ws = 0, wn = 0;
	uint32_t wph = 0;
	bool trig = false;
	for (;;) {
		const int qs = k % NIQ;
		if (k >= NIQ) mbar_wait_p(&S.iqE[qs], ((k / NIQ) & 1) ^ 1);
		S.iq[qs] = it;
		mbar_arrive(&S.iqF[qs]);
		++k;
		if (it >= nItems) break;
		const int nxt = G + atomicAdd(S.ctrp + C_CLAIM, 1);
		if (!trig && nxt >= S.nA && p.M <= 128) {  // no weight item left: let the dependent stream its weights
			asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
			trig = true;
		}
		const int mi = map_item(S, it);
		if (mi >= 0) {
			const unsigned char* src;
			int nst;
			int isB, j, u, s0;
			decode(S, mi, isB, j, u, s0, nst);
			if (!isB) src = p.wA + ((size_t)(S.jE[j] * 32 + u) * 16) * STAGE;
			else src = p.wB + ((size_t)(S.jE[j] * 16 + u) * 16 + s0) * STAGE;
			for (int s = 0; s < nst; ++s) {
				if (wn >= NSW) mbar_wait_p(&S.wE[ws], wph ^ 1);
				if (k == 1 && s == 2) mbar_wait_p(&S.go, 0);  // first item: rest of the ring after its first x tile
				mbar_expect(&S.wF[ws], STAGE);
				bulk_w(S.ring + ws * STAGE, src + (size_t)s * STAGE, STAGE, &S.wF[ws]);
				++wn;
				if (++ws == NSW) { ws = 0; wph ^= 1; }
			}
		}
		it = nxt;
	}
}
// waits (whole warp) until job j's expert is gathered; marks every job seen complete, so one gpu-scope fence covers many
__device__ __forceinline__ void need_x(const Params& p, const Smem& S, int j, uint32_t (&ok)[JMAX / 32]) {
	if ((ok[j >> 5] >> (j & 31)) & 1u) return;
	const int lane = threadIdx.x & 31, nJ = S.nJ;
	for (;;) {
		uint32_t sat[JMAX / 32];
#pragma unroll
		for (int m = 0; m < JMAX / 32; ++m) {
			const int jj = 32 * m + lane;
			bool s = false;
			if (jj < nJ) s = ld_relaxed(S.ctrp + C_DG + S.jE[jj]) >= S.cnt[S.jE[jj]];
			sat[m] = __ballot_sync(FULL, s);
		}
		if ((sat[j >> 5] >> (j & 31)) & 1u) {
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m)
				if ((sat[m] >> lane) & 1u) (void)ld_acquire(S.ctrp + C_DG + S.jE[32 * m + lane]);
			__syncwarp();
			fence_proxy_async();
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m) ok[m] |= sat[m];
			return;
		}
		__nanosleep(64);
	}
}
// the same for a phase-B item: job j's ybuf rows zeroed (C_DZ) and its phase A done (C_DA), one fence for both
__device__ __forceinline__ void need_b(const Params& p, const Smem& S, int j, uint32_t (&zok)[JMAX / 32], uint32_t (&aok)[JMAX / 32]) {
	const bool zd = (zok[j >> 5] >> (j & 31)) & 1u, ad = (aok[j >> 5] >> (j & 31)) & 1u;
	if (zd && ad) return;
	const int lane = threadIdx.x & 31, nJ = S.nJ;
	for (;;) {
		uint32_t sz[JMAX / 32], sa[JMAX / 32];
#pragma unroll
		for (int m = 0; m < JMAX / 32; ++m) {
			const int jj = 32 * m + lane;
			bool z = false, a = false;
			if (jj < nJ) {
				z = ld_relaxed(S.ctrp + C_DZ + jj) >= S.jN[jj];
				a = ld_relaxed(S.ctrp + C_DA + jj) >= DA_FULL;
			}
			sz[m] = __ballot_sync(FULL, z);
			sa[m] = __ballot_sync(FULL, a);
		}
		if (((sz[j >> 5] >> (j & 31)) & 1u) && ((sa[j >> 5] >> (j & 31)) & 1u)) {
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m) {
				if ((sz[m] >> lane) & 1u) (void)ld_acquire(S.ctrp + C_DZ + 32 * m + lane);
				if ((sa[m] >> lane) & 1u) (void)ld_acquire(S.ctrp + C_DA + 32 * m + lane);
			}
			__syncwarp();
			fence_proxy_async();
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m) { zok[m] |= sz[m]; aok[m] |= sa[m]; }
			return;
		}
		__nanosleep(64);
	}
}
#if VX_LARGE
// need_x / need_b of the large instance, masks in shared memory: okb[0] gathered, okb[1] phase A done, okb[2] found
// complete by the last poll. Phase B needs no zeroed rows (y is stored, not added).
template <int kWhich>
__device__ __forceinline__ void need_l(Smem& S, int j) {
	uint32_t* ok = S.okb[kWhich];
	if ((ok[j >> 5] >> (j & 31)) & 1u) return;
	const int lane = threadIdx.x & 31, nJ = S.nJ;
	auto counter = [&](int jj) { return kWhich == 0 ? S.ctrp + C_DG + S.jE[jj] : S.ctrp + C_DA + jj; };
	auto target = [&](int jj) { return kWhich == 0 ? S.cnt[S.jE[jj]] : DA_FULL; };
	for (;;) {
#pragma unroll 1
		for (int m = 0; 32 * m < nJ; ++m) {
			const int jj = 32 * m + lane;
			bool s = false;
			if (jj < nJ && !((ok[m] >> lane) & 1u)) s = ld_relaxed(counter(jj)) >= target(jj);
			const uint32_t sat = __ballot_sync(FULL, s);
			if (lane == 0) S.okb[2][m] = sat;
		}
		__syncwarp();
		if ((S.okb[2][j >> 5] >> (j & 31)) & 1u) {
#pragma unroll 1
			for (int m = 0; 32 * m < nJ; ++m)
				if ((S.okb[2][m] >> lane) & 1u) (void)ld_acquire(counter(32 * m + lane));
			__syncwarp();
			fence_proxy_async();
			if (lane == 0)
				for (int m = 0; 32 * m < nJ; ++m) ok[m] |= S.okb[2][m];
			__syncwarp();
			return;
		}
		__nanosleep(64);
	}
}
#endif
// each item's x tiles (A: the job's rows in its expert's tile; B: its inter rows), one bulk copy per stage on its wF
__device__ __forceinline__ void xproducer(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	mbar_wait_p(&S.gdl, 0);
	const int nItems = S.nItems;
	int k = 0, xs = 0, xn = 0;
	uint32_t xph = 0;
#if VX_LARGE
	for (int m = lane; m < NJW; m += 32) { S.okb[0][m] = 0u; S.okb[1][m] = 0u; }
	__syncwarp();
#else
	uint32_t gok[JMAX / 32] = {}, aok[JMAX / 32] = {}, zok[JMAX / 32] = {};
#endif
	for (;;) {
		const int qs = k % NIQ;
		mbar_wait_p(&S.iqF[qs], (k / NIQ) & 1);
		const int it = __shfl_sync(FULL, S.iq[qs], 0);
		++k;
		const int mi = it < nItems ? map_item(S, it) : -1;
		if (mi < 0) {
			if (lane == 0) mbar_arrive(&S.iqE[qs]);
			if (it >= nItems) break;
			continue;
		}
		int isB, j, u, s0, nst;
		decode(S, mi, isB, j, u, s0, nst);
		const __nv_bfloat16* src;
		if (!isB) {
#if VX_LARGE
			need_l<0>(S, j);
#else
			need_x(p, S, j, gok);
#endif
			src = p.xg;
		} else {
#if VX_LARGE
			need_l<1>(S, j);
#else
			need_b(p, S, j, zok, aok);
#endif
			src = p.inter;
		}
		const int np = (S.jN[j] + 7) & ~7;
		size_t xstride = (size_t)np * 256;
		if (!isB) {  // job rows in its expert's tile (8-row aligned); stage stride = padded expert rows
			const int e = S.jE[j];
			src += (size_t)S.xb[e] * HD + (size_t)((S.jS[j] - S.off[e]) >> 3) * 2048;
			xstride = (size_t)S.npe[e] * 256;
		} else {
			src += (size_t)S.jX[j] * HD;
		}
		const uint32_t bytes = (uint32_t)np * 512u;
		for (int s = 0; s < nst; ++s) {
			if (xn >= NSX) mbar_wait_p(&S.xE[xs], xph ^ 1);
			if (lane == 0) {
				mbar_expect(&S.wF[xs], bytes);
				bulk_x(S.xring + xs * XSLOT, src + (size_t)(s0 + s) * xstride, bytes, &S.wF[xs]);
				if (k == 1 && s == 0) mbar_arrive(&S.go);
			}
			++xn;
			if (++xs == NSX) { xs = 0; xph ^= 1; }
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.iqE[qs]);
	}
}
// ---- consumers
// consumer state: per-thread constants (warp-uniform ones via shfl, so descriptors stay in uniform registers), ring positions
struct Cons {
	int lane, warp, wg, wp, g, wt;
	const unsigned char* pc0;
	uint64_t xd0;  // x descriptor base (core matrices)
	int ws, xprev, rs;
	uint32_t wph, rph, scb;
};
// one 256-K stage: per 64-K code group lg, dequantize 4 code words (4 k16 steps) into A fragments, then 4 RS-wgmmas as
// one commit group; one group stays in flight behind the next group's dequant
template <int NTT, bool FIRST>
__device__ __forceinline__ void stage(Smem& S, Cons& c, float (&d)[NTT][4]) {
	// SC6 bias in a register (opaque via p.zero), so (view & mask) | bias is one LOP3 (an immediate bias costs two)
	const uint32_t scb = c.scb;
	const int lane = c.lane, wp = c.wp, g = c.g;
	const int wsu = c.ws;
	const uint32_t wphu = c.wph;
	mbar_wait(&S.wF[wsu], wphu);  // the stage's weights and its x tile
	const unsigned char* pc = c.pc0 + wsu * STAGE;
	const int xsl = wsu;
	const uint32_t xlo0 = (uint32_t)c.xd0 + (uint32_t)(xsl * (XSLOT >> 4));
	const uint32_t xlo = __shfl_sync(FULL, xlo0, 0);
	const uint64_t xd = ((uint64_t)(uint32_t)(c.xd0 >> 32) << 32) | xlo;
	uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
	// the lane pair's 3-word SC6 triple; lane parity picks views lg / lg + 4 of George's tiling
	const uint32_t* ptr3 = reinterpret_cast<const uint32_t*>(pc + 8192 + ((wp * 8 + g) * 2 + ((lane & 3) >> 1)) * 12);
	const uint32_t ta = ptr3[0], tb = ptr3[1], tc = ptr3[2];
	const bool podd = lane & 1;
	uint32_t af[2][4][4];
#pragma unroll
	for (int lg = 0; lg < 4; ++lg) {
		const uint4 cwg = cwn;
		const uint32_t svk = lg == 0 ? (podd ? tc >> 4 : ta * 16u)
											 : lg == 1 ? (podd ? __funnelshift_r(tc, tc, 10) : ta >> 2)
											 : lg == 2 ? (podd ? __byte_perm(ta, tb, 0x7341u) : tb * 4u)
											 :           (podd ? __byte_perm(tc, tb, 0x6250u) : tb >> 6);
		const uint32_t sgk = (svk & 0x03F003F0u) | scb;  // rows g / g + 8, this chunk's block (all 4 words)
		if (lg < 3) cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
		else if (lane == 0) mbar_arrive(&S.wE[wsu]);
#pragma unroll
		for (int js = 0; js < 4; ++js) {
			const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
			uint32_t r0, r1, r2, r3;
			dq4(q, r0, r1, r2, r3);
			af[lg % 2][js][0] = bmul2l(r0, sgk); af[lg % 2][js][1] = bmul2h(r1, sgk);
			af[lg % 2][js][2] = bmul2l(r2, sgk); af[lg % 2][js][3] = bmul2h(r3, sgk);
		}
		wg_fence();
#pragma unroll
		for (int js = 0; js < 4; ++js) {
			const uint64_t dk = xd + (uint64_t)((lg * 4 + js) * 16);  // k16 step: core-matrix layout, +256 B per step
			if (FIRST && lg == 0 && js == 0)
				MMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], dk);
			else
				MMA<NTT>::mma(d, af[lg % 2][js][0], af[lg % 2][js][1], af[lg % 2][js][2], af[lg % 2][js][3], dk);
		}
		wg_commit();
		wg_wait<VX_NGF - 1>();
		// the previous stage's x slot is free once its last group retired: after this stage's group NGF - 2
		if (lg == VX_NGF - 2 && c.xprev >= 0) {
			if (lane == 0) mbar_arrive(&S.xE[c.xprev]);
			c.xprev = -1;
		}
	}
	c.xprev = xsl;
	if (++c.ws == NSW) { c.ws = 0; c.wph ^= 1u; }
}
template <int NTT>
__device__ __forceinline__ void run_stages(Smem& S, Cons& c, int nst, float (&d)[NTT][4]) {
	stage<NTT, true>(S, c, d);
#pragma unroll 1
	for (int s = 1; s < nst; ++s) stage<NTT, false>(S, c, d);
	wg_wait<0>();
	if (c.lane == 0) mbar_arrive(&S.xE[c.xprev]);
	c.xprev = -1;
}
// counter releases go to the releaser warp: a gpu-scope release in a consumer warp would wait for all its in-flight
// stores and stall the warpgroup
__device__ __forceinline__ void post_release(Smem& S, Cons& c, int idx, int amount) {
	wg_bar(c.wg);
	if (c.wt == 0) {
		mbar_wait(&S.rlE[c.rs], c.rph ^ 1u);
		S.rl[c.rs] = idx | (amount << 16);
		mbar_arrive(&S.rlF[c.rs]);
	}
	if (++c.rs == NRL) { c.rs = 0; c.rph ^= 1u; }
}
// releases in batches: all posted entries, one gpu-scope fence, then relaxed adds
__device__ __forceinline__ void releaser(const Params& p, Smem& S) {
	int rs = 0;
	uint32_t rph = 0u;
	bool done = false;
	while (!done) {
		mbar_wait_p(&S.rlF[rs], rph);
		int n = 1;
		{
			int r2 = rs + 1;
			uint32_t p2 = rph;
			if (r2 == NRL) { r2 = 0; p2 ^= 1u; }
			while (n < NRL && mbar_test(&S.rlF[r2], p2)) {
				++n;
				if (++r2 == NRL) { r2 = 0; p2 ^= 1u; }
			}
		}
		asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
		for (int k = 0; k < n; ++k) {
			const int v = S.rl[rs];
			if (v < 0) {
				done = true;
			} else {
				asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(S.ctrp + (v & 0xFFFF)), "r"(v >> 16) : "memory");
			}
			mbar_arrive(&S.rlE[rs]);
			if (++rs == NRL) { rs = 0; rph ^= 1u; }
		}
	}
}
// phase-A unit u of job j: 128 gate + 128 up rows (interleaved 8-row groups) x 4096 K; SwiGLU into the job's inter
// tile (phase B's x layout, K-permuted)
template <int NTT>
__device__ __forceinline__ void epi_a(const Params& p, Smem& S, Cons& c, int j, int u, const float (&d)[NTT][4]) {
	const int lane = c.lane, wg = c.wg, wp = c.wp, g = c.g;
	const int N = S.jN[j], np = (N + 7) & ~7;
	const float epa = S.gsa[S.jE[j]];
	const int col0 = 128 * u + 32 * wg + 8 * wp + g, col = pk_col(col0);
	__nv_bfloat16* ib = p.inter + (size_t)S.jX[j] * HD + (size_t)(col >> 8) * np * 256 + ((col & 255) >> 3) * 64 + (col & 7);
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int n = nt * 8 + 2 * (lane & 3) + h;
			if (n < N) {
				// Match Marlin's BF16 GEMM1 output before SwiGLU.
                const float gt = __bfloat162float(__float2bfloat16_rn(d[nt][h] * epa));
                const float up = __bfloat162float(__float2bfloat16_rn(d[nt][2 + h] * epa));
				const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
				ib[(n >> 3) * 2048 + (n & 7) * 8] = __float2bfloat16_rn(v);
			}
		}
	}
	post_release(S, c, C_DA + j, 4);
}
// phase-B piece of W2 unit r of job j (nst stages from its first): red.add into the job's ybuf rows (fp32)
template <int NTT>
__device__ __forceinline__ void epi_b(const Params& p, Smem& S, Cons& c, int j, int r, int nst, const float (&d)[NTT][4]) {
	const int lane = c.lane, wg = c.wg, wp = c.wp, g = c.g;
	const int N = S.jN[j], slot0 = S.jS[j];
	const float epb = S.gsb[S.jE[j]];
	const int n0 = 256 * r + 64 * wg + 16 * wp + g;
#if VX_LARGE
	// whole-K unit: the combine's input, rounded once as the 256-token combine rounds its sum
	__nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)slot0 * HD + n0;
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int n = nt * 8 + 2 * (lane & 3) + h;
			if (n < N) {
				yb[(size_t)n * HD] = __float2bfloat16_rn(d[nt][h] * epb);
				yb[(size_t)n * HD + 8] = __float2bfloat16_rn(d[nt][2 + h] * epb);
			}
		}
	}
#else
	float* yb = p.ybuf + (size_t)slot0 * HD + n0;
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int n = nt * 8 + 2 * (lane & 3) + h;
			if (n < N) {
				red_add_f32(yb + (size_t)n * HD, d[nt][h] * epb);
				red_add_f32(yb + (size_t)n * HD + 8, d[nt][2 + h] * epb);
			}
		}
	}
#endif
	post_release(S, c, C_DB + j, nst);
}
// one work item: the stage loop (one copy per NTT for both phases keeps the hot code small), then the epilogue
template <int NTT>
__device__ __forceinline__ void item(const Params& p, Smem& S, Cons& c, int isB, int j, int u, int nst) {
	float d[NTT][4];
	run_stages<NTT>(S, c, nst, d);
	if (isB) epi_b<NTT>(p, S, c, j, u, nst, d);
	else epi_a<NTT>(p, S, c, j, u, d);
}
// combine item c: tokens tord[2c], tord[2c + 1], one per warpgroup pair.
// out = (1 + w) * sum_k g_k r_k y_k, r_k = rsqrt(mean((y_k (1 + w))^2) + eps)
// end marker for the releaser (all four warpgroups arrive, so it fires after every earlier release)
__device__ __forceinline__ void end_marker(Smem& S, Cons& c) {
	if (c.wt == 0) {
		mbar_wait(&S.rlE[c.rs], c.rph ^ 1u);
		S.rl[c.rs] = -1;
		mbar_arrive(&S.rlF[c.rs]);
	}
}
__device__ __forceinline__ void combine(const Params& p, Smem& S, int c) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pr = warp >> 3, pw = warp & 7, pt = tid & 255;
    const int ti = c * 2 + pr;
    if (ti >= p.M) return;
    const int t = S.tord[ti];
    unsigned live;
#if VX_LARGE
    // rslot was complete before tordy (plan_tord waited for it)
    const int myslot = ld_relaxed(p.rslot + t * 8 + (lane & 7));
#endif
    {
#if VX_LARGE
        const int slot = myslot;
        bool done = slot < 0;
        const int* ready = S.ctrp + C_DB + (done ? 0 : slot_job(S, slot));
#else
        const int slot = S.sor[t * 8 + (lane & 7)];
        bool done = slot < 0;
        const int* ready = S.ctrp + C_DB + (done ? 0 : S.sjob[slot]);
#endif
        for (;;) {
            if (!done) done = ld_acquire(ready) >= DB_FULL;
            if (__all_sync(FULL, done)) break;
            __nanosleep(64);
        }
        live = __ballot_sync(FULL, slot >= 0) & 0xffu;
    }
    float weights[16], acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        weights[m] = __bfloat162float(p.normw[pt + 256 * m]);
        acc[m] = 0.f;
    }
    while (live) {
        const int k = __ffs(live) - 1;
        live &= live - 1u;
#if VX_LARGE
        const int slot = __shfl_sync(FULL, myslot, k);
        const float route = p.tw[t * 8 + k];
        const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)slot * HD;
#else
        const int slot = S.sor[t * 8 + k];
        const float route = p.tw[t * 8 + k];
        const float* row = p.ybuf + (size_t)slot * HD;
#endif
        float y[16], sum = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
#if VX_LARGE
            const float rounded = __bfloat162float(__ldcg(row + pt + 256 * m));
#else
            const float rounded = __bfloat162float(__float2bfloat16_rn(__ldcg(row + pt + 256 * m)));
#endif
            y[m] = __fmul_rn(rounded, weights[m]);
            sum = __fadd_rn(sum, __fmul_rn(y[m], y[m]));
        }
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor_sync(FULL, sum, offset);
        if (lane == 0) S.red2[pr][0][pw] = sum;
        asm volatile("bar.sync %0, 256;\n" :: "r"(9 + pr) : "memory");
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += S.red2[pr][0][w];
        asm volatile("bar.sync %0, 256;\n" :: "r"(9 + pr) : "memory");
        const float inv = rsqrtf(total * (1.f / HD) + p.eps);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const float product = __fmul_rn(__fmul_rn(y[m], inv), route);
            acc[m] = __fadd_rn(acc[m], product);
        }
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) p.out[(size_t)t * HD + pt + 256 * m] = __float2bfloat16_rn(acc[m]);
}
__device__ __forceinline__ void consumer(const Params& p, Smem& S) {
	Cons c;
	c.lane = threadIdx.x & 31;
	c.warp = __shfl_sync(FULL, (int)threadIdx.x >> 5, 0);
	c.wg = c.warp >> 2; c.wp = c.warp & 3; c.g = c.lane >> 2; c.wt = threadIdx.x & 127;
	c.pc0 = S.ring + c.wg * PIECE;
	c.xd0 = wg_desc(smem_u32(S.xring), 128, 4096);
	c.ws = 0; c.xprev = -1; c.wph = 0u; c.rs = 0; c.rph = 0u;
	c.scb = 0x60006000u + ((uint32_t)p.zero & (uint32_t)c.lane);
	const int nA = S.nA, nItems = S.nItems;
	bool tok = false;
	int qs = 0;
	uint32_t qph = 0u;
#pragma unroll 1
	for (;;) {
		mbar_wait(&S.iqF[qs], qph);
		const int it = __shfl_sync(FULL, S.iq[qs], 0);
		__syncwarp();
		if (c.lane == 0) mbar_arrive(&S.iqE[qs]);
		if (++qs == NIQ) { qs = 0; qph ^= 1u; }
		// M > 128: trigger at the first combine / end item (an earlier trigger lets the dependent's weights slow vx's tail)
		if (it >= nA && !tok && threadIdx.x == 0 && p.M > 128) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
		if (it >= nItems) break;
		const int mi = map_item(S, it);
		if (mi >= 0) {
			int j, a, b, nst, s0;
			decode(S, mi, b, j, a, s0, nst);
			const int ntt = __shfl_sync(FULL, (S.jN[j] + 7) >> 3, 0);
#define VX_CASE(n) case n: item<n>(p, S, c, b, j, a, nst); break;
			switch (ntt) {
				VX_CASE(1) VX_CASE(2) VX_CASE(3) VX_CASE(4) VX_CASE(5) VX_CASE(6) VX_CASE(7) VX_CASE(8)
				default: break;
			}
#undef VX_CASE
		} else {
			if (!tok) {
				end_marker(S, c);  // combines post no releases: the releaser may finish now
				mbar_wait(&S.tordy, 0); tok = true;
			}
			combine(p, S, -1 - mi);
		}
	}
	if (!tok) end_marker(S, c);
}
}  // namespace VX_NS
extern "C" __global__ void __launch_bounds__(VX_NS::NTL, 1) VX_KERNEL(const __grid_constant__ VX_NS::Params p) {
	using namespace VX_NS;
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	const int tid = threadIdx.x, warp = __shfl_sync(FULL, tid >> 5, 0), lane = tid & 31;
	if (tid == 0) {
		// wF: the stage's weight copy + its x tile (two expect-tx arrivals)
		for (int i = 0; i < NSW; ++i) { mbar_init(&S.wF[i], 2); mbar_init(&S.wE[i], NCW); }
		for (int i = 0; i < NSX; ++i) mbar_init(&S.xE[i], NCW);
		for (int i = 0; i < NIQ; ++i) { mbar_init(&S.iqF[i], 1); mbar_init(&S.iqE[i], NCW + 1); }
		mbar_init(&S.tordy, 1);
		mbar_init(&S.gdl, 1);
		mbar_init(&S.go, 1);
		S.ngl = 0;
		{  // parity word of the previous (complete) launch; the started count is ordered after it by its address
			const int par = ld_relaxed(p.ctr + C_PAR);
			S.par = par; S.ctrp = p.ctr + par * C_N;
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + par * C_N + C_EXIT) : "memory");
		}
		for (int i = 0; i < NRL; ++i) { mbar_init(&S.rlF[i], 4); mbar_init(&S.rlE[i], 1); }
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	plan_a(p, S);
	// registers: the producer warpgroup gives most of its share to the consumers (their stage loops spill at 96); the two
	// role branches never rejoin (each ends with its own barrier-0 arrival), so ptxas allocates each with its own limit
	if (warp < NCW) {
		plan_b(p, S);
		asm volatile("bar.arrive 6, %0;\n" ::"n"(NC + 32) : "memory");
		cons_bar();
#if VX_LARGE
		if (tid == 0) {  // this CTA's share of rslot is written
			asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(S.ctrp + C_SOR) : "memory");
		}
#endif
		if (tid == 0) mbar_arrive(&S.gdl);  // plan B is done with the scratch: the x producer may start
		asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(VX_REGS));
		consumer(p, S);
		__syncwarp();
		asm volatile("bar.sync 0, %0;\n" ::"n"(NTL) : "memory");
		if (tid == 0) {
			asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
		}
	} else {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(VX_PREGS));
		if (warp == NCW) {
			if (lane == 0) wproducer(p, S);
		} else if (warp == NCW + 1) {
			xproducer(p, S);
		} else if (warp == NCW + 3) {
			if (lane == 0) releaser(p, S);
		} else {
			asm volatile("bar.sync 6, %0;\n" ::"n"(NC + 32) : "memory");
			plan_tord(p, S);
			__syncwarp();
			if (lane == 0) mbar_arrive(&S.tordy);
#if !VX_LARGE
			// zero the ybuf rows of this CTA's gathered slots (phase B red.adds into them)
			const int ng = S.ngl;
			for (int k = 0; k < ng; ++k) {
				float4* y = reinterpret_cast<float4*>(p.ybuf + (size_t)S.sor[S.gl[k]] * HD);
				for (int i = lane; i < HD / 4; i += 32) y[i] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			__syncwarp();
			for (int k = lane; k < ng; k += 32) red_release(S.ctrp + C_DZ + S.sjob[S.sor[S.gl[k]]], 1);
#endif
			if (blockIdx.x == 0) {  // zero the previous launch's set; flip the parity once every CTA has read it
				int* const prev = p.ctr + (S.par ^ 1) * C_N;
				for (int i = lane; i < C_N; i += 32) prev[i] = 0;
				if (lane == 0) {
					while (ld_relaxed(S.ctrp + C_EXIT) < (int)gridDim.x) __nanosleep(256);
					p.ctr[C_PAR] = S.par ^ 1;
				}
			}
		}
		__syncwarp();
		asm volatile("bar.sync 0, %0;\n" ::"n"(NTL) : "memory");
	}
}


namespace sglang {
#if VX_LARGE
#define VX_HOST_INIT muse_hopper_experts_large_init
#define VX_HOST_RUN muse_hopper_experts_large
#else
#define VX_HOST_INIT muse_hopper_experts_init
#define VX_HOST_RUN muse_hopper_experts
#endif
void VX_HOST_INIT() {
    auto error = cudaFuncSetAttribute(VX_KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(VX_NS::Smem));
    TVM_FFI_ICHECK(error == cudaSuccess) << cudaGetErrorString(error);
}

void VX_HOST_RUN(
    tvm::ffi::TensorView w_a, tvm::ffi::TensorView w_b,
    tvm::ffi::TensorView gs_a, tvm::ffi::TensorView gs_b,
    tvm::ffi::TensorView norm, tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids, tvm::ffi::TensorView scores,
    tvm::ffi::TensorView gathered, tvm::ffi::TensorView intermediate,
    tvm::ffi::TensorView partial, tvm::ffi::TensorView counters,
    tvm::ffi::TensorView out,
#if VX_LARGE
    tvm::ffi::TensorView route_slots,
#endif
    std::optional<tvm::ffi::TensorView> pre_norm_weight, double pre_norm_eps,
    int64_t local_experts, int64_t first_expert, int64_t grid, double eps) {
#if VX_LARGE
    // scratch for the worst case of every route local: gathered rows padded per expert, intermediate rows padded per
    // job, one BF16 y row and one table entry per route
    TVM_FFI_ICHECK(x.size(0) >= 1 && x.size(0) <= VX_NS::MMAX) << "tokens per call: 1.." << VX_NS::MMAX;
    TVM_FFI_ICHECK(grid >= 32) << "the per-CTA route share needs at least 32 CTAs";
    TVM_FFI_ICHECK(gathered.size(0) >= VX_NS::RMAX + 32 * 8) << "gathered scratch too small";
    TVM_FFI_ICHECK(intermediate.size(0) >= VX_NS::RMAX + 8 * VX_NS::JMAX) << "intermediate scratch too small";
    TVM_FFI_ICHECK(partial.size(0) >= VX_NS::RMAX && partial.dtype().bits == 16) << "y scratch: BF16 [RMAX, 4096]";
    TVM_FFI_ICHECK(counters.size(0) >= VX_NS::C_TOT && route_slots.size(0) >= VX_NS::RMAX) << "table scratch too small";
#endif
    const VX_NS::Params p{
        static_cast<const unsigned char*>(w_a.data_ptr()),
        static_cast<const unsigned char*>(w_b.data_ptr()),
        static_cast<const float*>(gs_a.data_ptr()), static_cast<const float*>(gs_b.data_ptr()),
        static_cast<const __nv_bfloat16*>(norm.data_ptr()),
        static_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<const int*>(ids.data_ptr()),
        static_cast<const float*>(scores.data_ptr()),
        static_cast<__nv_bfloat16*>(gathered.data_ptr()),
        static_cast<__nv_bfloat16*>(intermediate.data_ptr()),
        static_cast<float*>(partial.data_ptr()), static_cast<int*>(counters.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int>(x.size(0)), static_cast<int>(first_expert), static_cast<int>(local_experts), 0,
        static_cast<float>(eps),
        pre_norm_weight.has_value() ? static_cast<const __nv_bfloat16*>(pre_norm_weight.value().data_ptr()) : nullptr,
        static_cast<float>(pre_norm_eps)
#if VX_LARGE
        , static_cast<int*>(route_slots.data_ptr())
#endif
    };
    host::LaunchKernel(grid, VX_NS::NTL, x.device(), sizeof(VX_NS::Smem))(VX_KERNEL, p);
}
}  // namespace sglang
