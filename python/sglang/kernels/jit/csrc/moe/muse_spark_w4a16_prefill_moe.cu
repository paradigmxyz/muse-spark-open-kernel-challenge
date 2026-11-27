// Large-batch (prefill) W4A16 MoE for Muse Spark's NVFP4 routed experts on SM90 (Hopper).
//
// Reads the expert weights in the tile layout of the streaming kernel (muse_spark_w4a16_stream_moe.cu; the
// tiles are made once at load time by muse_spark_w4a16_stream_moe.repack), so no second copy of the weights
// exists. For each route r = (token t, local expert e, top-k weight g):
//   h = x[t] @ W13[e]^T;  inter = silu(h_gate) * h_up (BF16);  y = inter @ W2[e]^T (FP32 accumulation, BF16)
//   out[t] = sum_r g * rmsnorm(y * norm_weight)                      (the post-expert norm, eps 1e-8)
// The NVFP4 weights are dequantized exactly into BF16 in registers (numerics: muse_spark_w4a16_prefill_moe.py).
//
// Routes are grouped by expert into tiles of up to 128. One GEMM item is 256 weight rows (16 tiles) x one
// route tile x the whole K: two consumer warpgroups run wgmma m64nNk16 with the weights as the register A
// operand and the activations as the shared-memory B operand, fed by a TMA producer warp through a 4-stage
// ring. One persistent launch runs every gate/up item and then every down item; a down item starts as soon
// as all gate/up items of its route tile have stored their SwiGLU output. Activations, SwiGLU outputs and
// expert outputs live in 64-K planes ([plane][slot][128 B]): a stage's activations are one bulk copy.
//
// Launches per call: route (slots per expert), scatter (activations into expert order), gemm, combine.
// Counters are reset by the launches themselves, so consecutive calls need no host work.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int HD = 4096;  // expert input and intermediate size
constexpr int NLE = 32;  // local experts
constexpr int TOPK = 8;
constexpr int W13_TILES = 512;  // weight tiles per expert (16 rows each)
constexpr int W2_TILES = 256;
#ifndef MUSE_SC6
#define MUSE_SC6 0  // 6-bit block scales (see lane_scales)
#endif
constexpr int SCW = MUSE_SC6 ? 384 : 512;  // tile block-scale bytes per 512-K slice
constexpr int TILE = 32768 + 8 * SCW;  // tile bytes: codes, then block scales
constexpr int BN = 128;  // routes per GEMM item
constexpr int NKB = HD / 64;  // 64-K stages per item
constexpr int STAGES = 4;  // NKB / STAGES cycles per item: even, so items start at parity 0
constexpr int XS_BYTES = BN * 128;  // activations per stage: 128 routes x 64 K, 128B-swizzled rows
constexpr int WC_BYTES = 16 * 512;  // weight codes per stage: 16 tiles x 64 K
constexpr int STAGE_BYTES = XS_BYTES + WC_BYTES;
constexpr int SC_BYTES = 16 * 512;  // block scales of one 512-K slice of the 16 tiles
constexpr int OFF_SC = STAGES * STAGE_BYTES;  // two scale buffers (slices alternate)
constexpr int OFF_EPI = OFF_SC + 2 * SC_BYTES;  // epilogue staging: 128 routes x 256 features BF16
constexpr int EPI_BYTES = BN * 512;
constexpr int OFF_SSQ = OFF_EPI + EPI_BYTES;  // [2 warpgroups][4 warps][BN] partial sums of squares
constexpr int OFF_BAR = OFF_SSQ + 2 * 4 * BN * 4;  // full[STAGES], empty[STAGES]
constexpr int OFF_META = OFF_BAR + 2 * STAGES * 8;
constexpr int META_INTS = 256;
constexpr int OFF_ITEM = OFF_META + META_INTS * 4;
constexpr int SMEM_BYTES = OFF_ITEM + 16 + 1024;  // + alignment of the dynamic smem base to 1024 B

// meta (int32): written by the route kernel's last CTA, read by every later launch of the call
constexpr int M_CNT = 0;  // [32] routes per local expert
constexpr int M_SEG = 32;  // [32] first slot of each expert (8-aligned segments)
constexpr int M_TILES = 64;  // [32] route tiles per expert
constexpr int M_TBASE = 96;  // [32] first route tile of each expert (index into the done counters)
constexpr int M_PRE1 = 128;  // [33] gate/up item prefix over experts in schedule order (most routes first)
constexpr int M_PRE2 = 161;  // [33] down item prefix
constexpr int M_ORD = 194;  // [32] expert of each schedule position
constexpr int M_NTILE = 226;  // route tiles of this call
// counters (int32, zero between calls): [0, 32) routes per expert, [32] finished route CTAs, [33] GEMM items handed out
constexpr int C_DONE = 32, C_ITEM = 33;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t n) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t parity) {
	uint32_t ok;
	asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
							 : "=r"(ok) : "r"(su32(b)), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) { while (!mbar_try(b, parity)) {} }
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
							 :: "r"(su32(dst)), "l"(map), "r"(x), "r"(y), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t n, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, const void* src, uint32_t n) {
	asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(su32(src)), "r"(n) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait1() { asm volatile("cp.async.bulk.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
__device__ __forceinline__ void sts16(uint32_t a, __nv_bfloat16 v) {
	asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(__bfloat16_as_ushort(v)));
}
__device__ __forceinline__ void sts32f(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v)); }
__device__ __forceinline__ float lds32f(uint32_t a) {
	float v;
	asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
	return v;
}
template <int R> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// wgmma B descriptor: K-major rows of 128 B, 128B swizzle, 8-row groups 1024 B apart
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

#define D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define D16(i) D4(i), D4(i + 4), D4(i + 8), D4(i + 12)
#define WG_HEAD(P) "{\n.reg .pred p;\nsetp.ne.b32 p, %" #P ", 0;\n"
#define WG_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(1)
// D (+)= A (registers) x B (shared memory); m64nNk16, BF16 inputs, FP32 accumulators
__device__ __forceinline__ void wgmma_n32(float* d, const uint32_t* a, uint64_t desc) {
	asm volatile(WG_HEAD(21)
							 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
							 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
							 "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
							 : D16(0) : WG_IN);
}
__device__ __forceinline__ void wgmma_n64(float* d, const uint32_t* a, uint64_t desc) {
	asm volatile(WG_HEAD(37)
							 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
							 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
							 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
							 "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
							 : D16(0), D16(16) : WG_IN);
}
__device__ __forceinline__ void wgmma_n96(float* d, const uint32_t* a, uint64_t desc) {
	asm volatile(WG_HEAD(53)
							 "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
							 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
							 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
							 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, "
							 "{%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
							 : D16(0), D16(16), D16(32) : WG_IN);
}
__device__ __forceinline__ void wgmma_n128(float* d, const uint32_t* a, uint64_t desc) {
	asm volatile(WG_HEAD(69)
							 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
							 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
							 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
							 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
							 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
							 "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
							 : D16(0), D16(16), D16(32), D16(48) : WG_IN);
}
template <int N> __device__ __forceinline__ void wgmma(float* d, const uint32_t* a, uint64_t desc) {
	if constexpr (N == 32) wgmma_n32(d, a, desc);
	else if constexpr (N == 64) wgmma_n64(d, a, desc);
	else if constexpr (N == 96) wgmma_n96(d, a, desc);
	else wgmma_n128(d, a, desc);
}

// Weight decode, as in the streaming kernel: a tile word holds 8 E2M1 codes of one lane for one k16 step,
// placed so that a shift and a mask give the raw BF16 bits of (row g: k, k+1 | row g+8: k, k+1) pairs; one
// BF16 multiply by the block scale (re-encoded 8-bit form, exact) completes the A fragment. Values carry a
// 2^-7 factor that the epilogue folds into the global scale.
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
	uint32_t d;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
	return d;
}
// A lane's 16 block scales of a 512-K slice as 4 words (kk pairs); with MUSE_SC6 the bytes are (b - 0x50) << 2, rebuilt
// from 3 words as in the streaming kernel.
__device__ __forceinline__ uint4 lane_scales(uint32_t s, int lane) {
#if MUSE_SC6
	uint32_t x, y, z, m = 0x03030303u;
	asm volatile("ld.shared.u32 %0, [%3];\nld.shared.u32 %1, [%3 + 128];\nld.shared.u32 %2, [%3 + 256];"
							 : "=r"(x), "=r"(y), "=r"(z) : "r"(s + lane * 4));
	return make_uint4(x & ~m, y & ~m, z & ~m, ((x & m) << 2) | ((y & m) << 4) | ((z & m) << 6));
#else
	return lds128(s + lane * 16);
#endif
}
__device__ __forceinline__ void scale_pair(uint32_t sw, int odd, uint32_t& sg, uint32_t& sg8) {
	const uint32_t pr = MUSE_SC6 ? __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 4u + 0x7B807B80u
															 : __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 16u + 0x76807680u;
	asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }" : "=r"(sg), "=r"(sg8) : "r"(pr));
}
__device__ __forceinline__ void dec4(uint32_t x, uint32_t sg, uint32_t sg8, uint32_t* a) {
	const uint32_t r0 = x & 0x81C081C0u, r1 = (x << 4) & 0x81C081C0u, r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
	const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
	a[0] = bmul(r0, sg); a[1] = bmul(r1, sg8); a[2] = bmul(r2, sg); a[3] = bmul(r3, sg8);
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// The tiles' K order inside each 64-K block: logical k = 16 t + 4 jj + q sits at MMA position
// 16 jj + 8 (q >> 1) + 2 t + (q & 1), so activations are stored in that order (the "P layout").
__device__ __forceinline__ int ppos(int k) {
	const int t = k >> 4, jj = (k >> 2) & 3, q = k & 3;
	return (jj << 4) | ((q >> 1) << 3) | (t << 1) | (q & 1);
}

struct GemmArgs {
	const float* gs13;  // [32] global scales
	const float* gs2;  // [32]
	const float* nw;  // [4096] post-expert norm weight (FP32)
	uint8_t* inter;  // [64 planes][S][128 B]: SwiGLU output, P layout, 16-B chunks swizzled by slot & 7
	const uint8_t* xs;  // [64 planes][S][128 B]: activations, P layout, 16-B chunks swizzled by slot & 7
	__nv_bfloat16* y;  // [64 planes][S][64 features]: down output (shares the activation buffer)
	float* ss;  // [S][32] partial sums of squares of y * nw, per 128 features
	const int* meta;
	int* cnt;
	int* done;  // [tiles] gate/up stores finished per route tile (64 = all)
	long long plane;  // S * 128 bytes
};
struct __align__(64) GemmMaps { CUtensorMap w13, w2; };

struct Item { int e, rb, slot0, nvalid, tile; };
// Items of one GEMM run expert by expert in schedule order; within an expert, row block major so that the
// CTAs working on one weight block at the same time share its DRAM read.
__device__ __forceinline__ Item decode_item(const int* sm, int item, bool down) {
	const int* pre = sm + (down ? M_PRE2 : M_PRE1);
	int k = 0;
#pragma unroll
	for (int s = 16; s > 0; s >>= 1)
		if (k + s < NLE && pre[k + s] <= item) k += s;
	Item it;
	it.e = sm[M_ORD + k];
	const int local = item - pre[k], tiles = sm[M_TILES + it.e];
	it.rb = local / tiles;
	const int tt = local - it.rb * tiles;
	it.slot0 = sm[M_SEG + it.e] + tt * BN;
	it.nvalid = min(BN, sm[M_CNT + it.e] - tt * BN);
	it.tile = sm[M_TBASE + it.e] + tt;
	return it;
}
__device__ __forceinline__ int item_cols(int nvalid) { return nvalid <= 32 ? 32 : nvalid <= 64 ? 64 : nvalid <= 96 ? 96 : 128; }

// Consumer main loop: this warpgroup's two m64 blocks (tiles 8 cw + 4 j + q, j = 0, 1) x N routes x 4096 K.
template <int N>
__device__ __forceinline__ void mainloop(uint8_t* smem, uint64_t* full, uint64_t* empty, int cw, int ctid, float (&acc)[2][N / 2]) {
	const int q = ctid >> 5, lane = ctid & 31;
	const uint32_t sbase = su32(smem);
	const uint32_t coff = XS_BYTES + (8 * cw + q) * 512 + lane * 16;  // + 2048 for j = 1
	const uint32_t sct = sbase + OFF_SC + (8 * cw + q) * 512;
	const uint64_t dbase = make_desc(sbase);
#pragma unroll
	for (int i = 0; i < N / 2; ++i) { acc[0][i] = 0.f; acc[1][i] = 0.f; }
	uint32_t A[2][2][4];  // A fragments of the k16 step in flight and the next one
	uint4 sc0, sc1;
#pragma unroll 1
	for (int w = 0; w < 8; ++w) {  // 512-K slices
#pragma unroll
		for (int i = 0; i < 8; ++i) {  // 64-K stages: stage i & 3, parity i >> 2
			const int st = i & 3;
			mbar_wait(&full[st], i >> 2);
			const uint32_t so = sbase + st * STAGE_BYTES;
			const uint4 c0 = lds128(so + coff), c1 = lds128(so + coff + 2048);
			if (i == 0) {
				sc0 = lane_scales(sct + (w & 1) * SC_BYTES, lane);
				sc1 = lane_scales(sct + (w & 1) * SC_BYTES + 2048, lane);
			}
			uint32_t sg0, sg80, sg1, sg81;
			scale_pair(word(sc0, i >> 1), i & 1, sg0, sg80);
			scale_pair(word(sc1, i >> 1), i & 1, sg1, sg81);
#pragma unroll
			for (int s = 0; s < 4; ++s) {  // k16 steps
				uint32_t (&a)[2][4] = A[s & 1];
				dec4(word(c0, s), sg0, sg80, a[0]);
				dec4(word(c1, s), sg1, sg81, a[1]);
				wg_fence();
				const uint64_t desc = dbase + (uint64_t)((st * STAGE_BYTES + s * 32) >> 4);
				wgmma<N>(acc[0], a[0], desc);
				wgmma<N>(acc[1], a[1], desc);
				wg_commit();
				wg_wait<1>();
				// the previous stage's last wgmma has completed: hand its slot back to the producer
				if (s == 0 && (w | i) != 0 && lane == 0) mbar_arrive(&empty[(st + STAGES - 1) % STAGES]);
			}
		}
	}
	wg_wait<0>();
	if (lane == 0) mbar_arrive(&empty[STAGES - 1]);
#pragma unroll
	for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[0][i]), "+f"(acc[1][i]) :: "memory");
}

__device__ __forceinline__ void signal_done(int* done, int& pend) {
	if (pend >= 0) {
		bulk_wait0();
		__threadfence();
		red_release_add(done + pend, 1);
		pend = -1;
	}
}

// Gate/up epilogue: silu(gate) * up of this warpgroup's 64 features -> one inter plane (P layout).
template <int N>
__device__ __forceinline__ void epilogue_gate_up(const GemmArgs& P, uint8_t* smem, const Item& it, int cw, int ctid,
																								 const float (&acc)[2][N / 2], int& pend) {
	const int q = ctid >> 5, lane = ctid & 31, g = lane >> 2, t = lane & 3;
	const float gs = __ldg(P.gs13 + it.e) * 128.f;
	uint8_t* stage = smem + OFF_EPI + cw * (BN * 128);
	const uint32_t sa = su32(stage);
	if (ctid == 0) bulk_wait_read0();  // the previous item's store has read the staging area
	named_bar(1 + cw, 128);
#pragma unroll
	for (int j = 0; j < 2; ++j) {
		const int p = ppos(32 * j + 8 * q + g);  // feature 64 (2 rb + cw) + 32 j + 8 q + g: rows g (gate), g + 8 (up)
#pragma unroll
		for (int i = 0; i < N / 8; ++i)
#pragma unroll
			for (int b = 0; b < 2; ++b) {
				const float gate = acc[j][4 * i + b] * gs, up = acc[j][4 * i + 2 + b] * gs;
				const int n = 8 * i + 2 * t + b;
				sts16(sa + n * 128 + ((((p >> 3) ^ (n & 7))) << 4) + (p & 7) * 2, __float2bfloat16(gate / (1.f + __expf(-gate)) * up));
			}
	}
	fence_async_smem();
	named_bar(1 + cw, 128);
	if (ctid == 0) {
		bulk_s2g(P.inter + (long long)(2 * it.rb + cw) * P.plane + (long long)it.slot0 * 128, stage, it.nvalid * 128);
		bulk_commit();
		if (pend >= 0) {  // the previous store (one group older) has completed: count it for its route tile
			bulk_wait1();
			__threadfence();
			red_release_add(P.done + pend, 1);
		}
		pend = it.tile;
	}
}

// Down epilogue: both warpgroups stage y (BF16) of their 128 features x N routes, the per-route sums of squares
// of y * nw over them, then copy the valid rows out.
template <int N>
__device__ __forceinline__ void epilogue_down(const GemmArgs& P, uint8_t* smem, const Item& it, int cw, int ctid,
																							const float (&acc)[2][N / 2]) {
	const int q = ctid >> 5, lane = ctid & 31, g = lane >> 2, t = lane & 3;
	const float gs = __ldg(P.gs2 + it.e) * 128.f;
	const uint32_t sa = su32(smem + OFF_EPI), ssq = su32(smem + OFF_SSQ);
	named_bar(3, 256);  // the previous item's copy-out has read the staging area
	float part[N / 4];
#pragma unroll
	for (int i = 0; i < N / 4; ++i) part[i] = 0.f;
#pragma unroll
	for (int j = 0; j < 2; ++j)
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int fc = 128 * cw + 64 * j + 16 * q + g + 8 * h;  // tile rows g (h = 0) and g + 8 (h = 1)
			const float nwv = __ldg(P.nw + 256 * it.rb + fc);
#pragma unroll
			for (int i = 0; i < N / 8; ++i)
#pragma unroll
				for (int b = 0; b < 2; ++b) {
					const float y = acc[j][4 * i + 2 * h + b] * gs, z = y * nwv;
					part[2 * i + b] = fmaf(z, z, part[2 * i + b]);
					const int n = 8 * i + 2 * t + b;
					sts16(sa + n * 512 + (((fc >> 3) ^ (n & 7)) << 4) + (fc & 7) * 2, __float2bfloat16(y));
				}
		}
#pragma unroll
	for (int i = 0; i < N / 4; ++i) {
		float v = part[i];
		v += __shfl_xor_sync(0xffffffffu, v, 4);
		v += __shfl_xor_sync(0xffffffffu, v, 8);
		v += __shfl_xor_sync(0xffffffffu, v, 16);
		part[i] = v;
	}
	if (g == 0) {
#pragma unroll
		for (int i = 0; i < N / 8; ++i) {
			sts32f(ssq + ((cw * 4 + q) * BN + 8 * i + 2 * t) * 4, part[2 * i]);
			sts32f(ssq + ((cw * 4 + q) * BN + 8 * i + 2 * t + 1) * 4, part[2 * i + 1]);
		}
	}
	named_bar(3, 256);
	const int tid = cw * 128 + ctid;
	for (int idx = tid; idx < it.nvalid * 32; idx += 256) {
		const int n = idx >> 5, c = idx & 31;
		const uint4 v = lds128(sa + n * 512 + ((c ^ (n & 7)) << 4));
		*reinterpret_cast<uint4*>(P.y + (4 * it.rb + (c >> 3)) * P.plane / 2 + (long long)(it.slot0 + n) * 64 + 8 * (c & 7)) = v;
	}
	if (tid < 2 * it.nvalid) {
		const int n = tid >> 1, h = tid & 1;
		float tot = 0.f;
#pragma unroll
		for (int w = 0; w < 4; ++w) tot += lds32f(ssq + ((h * 4 + w) * BN + n) * 4);
		P.ss[(long long)(it.slot0 + n) * 32 + 2 * it.rb + h] = tot;
	}
}

template <int N, bool DOWN>
__device__ __forceinline__ void consume(const GemmArgs& P, uint8_t* smem, uint64_t* full, uint64_t* empty, const Item& it,
																				int cw, int ctid, int& pend) {
	float acc[2][N / 2];
	mainloop<N>(smem, full, empty, cw, ctid, acc);
	if constexpr (DOWN) epilogue_down<N>(P, smem, it, cw, ctid, acc);
	else epilogue_gate_up<N>(P, smem, it, cw, ctid, acc, pend);
}

__global__ void __launch_bounds__(384, 1) gemm_kernel(const GemmArgs P, const __grid_constant__ GemmMaps T) {
	extern __shared__ uint8_t smem_raw[];
	uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
	uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
	uint64_t* empty = full + STAGES;
	int* sm = reinterpret_cast<int*>(smem + OFF_META);
	volatile int* item_slot = reinterpret_cast<volatile int*>(smem + OFF_ITEM);
	const int tid = threadIdx.x, wg = tid >> 7;
	for (int i = tid; i < META_INTS; i += 384) sm[i] = P.meta[i];
	if (tid == 0) {
		for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	const int total1 = sm[M_PRE1 + NLE], total = total1 + sm[M_PRE2 + NLE];
	if (wg == 0) {
		setmaxnreg_dec<40>();
		if (tid == 0) {  // producer: weight codes and scales (TMA), activations (bulk copies of xs or inter planes)
			int next = blockIdx.x;  // the first item is static, later ones come from the counter
			for (;;) {
				const int item = next;
				if (item >= total) {  // end: a plain arrival completes full[0]'s next phase with item -1
					mbar_wait(&empty[0], 1);
					*item_slot = -1;
					mbar_arrive(&full[0]);
					break;
				}
				const bool down = item >= total1;
				const Item it = decode_item(sm, down ? item - total1 : item, down);
				if (down) {  // all 64 gate/up stores of this route tile
					while (ld_acquire(P.done + it.tile) < 64) __nanosleep(128);
					fence_async_global();
				}
				const int rows = item_cols(it.nvalid);
				const CUtensorMap* wmap = down ? &T.w2 : &T.w13;
				const int tile0 = it.e * (down ? W2_TILES : W13_TILES) + it.rb * 16;
				for (int kb = 0; kb < NKB; ++kb) {
					const int st = kb & (STAGES - 1);
					mbar_wait(&empty[st], ((kb / STAGES) & 1) ^ 1);
					if (kb == 0) *item_slot = item;
					if (kb == NKB - 16) next = (int)gridDim.x + atomicAdd(P.cnt + C_ITEM, 1);
					const bool slice = (kb & 7) == 0;
					mbar_expect(&full[st], WC_BYTES + rows * 128 + (slice ? SC_BYTES : 0));
					uint8_t* stage = smem + st * STAGE_BYTES;
					tma2d(stage + XS_BYTES, wmap, kb * 64, tile0, &full[st]);
					// the slice's SCW scale bytes per tile (a 512-B box: with 6-bit scales it runs on into the next slice's)
					if (slice) tma2d(smem + OFF_SC + ((kb >> 3) & 1) * SC_BYTES, wmap, 4096 + (kb >> 3) * (SCW / 8), tile0, &full[st]);
					if (down) {
						bulk_g2s(stage, P.inter + (long long)kb * P.plane + (long long)it.slot0 * 128, rows * 128, &full[st]);
					} else {
						bulk_g2s(stage, P.xs + (long long)kb * P.plane + (long long)it.slot0 * 128, rows * 128, &full[st]);
					}
				}
			}
		}
	} else {
		setmaxnreg_inc<232>();
		const int cw = wg - 1, ctid = tid & 127;
		int pend = -1;  // thread 0 of each warpgroup: route tile of a gate/up store not yet counted as done
		for (;;) {
			// never block on the next item while holding a done signal: the producer may wait for it
			if (ctid == 0 && pend >= 0 && !mbar_try(&full[0], 0)) signal_done(P.done, pend);
			mbar_wait(&full[0], 0);  // every item starts at stage 0, parity 0
			const int item = *item_slot;
			if (item < 0) break;
			const bool down = item >= total1;
			if (down && ctid == 0) signal_done(P.done, pend);
			const Item it = decode_item(sm, down ? item - total1 : item, down);
			const int n = item_cols(it.nvalid);
			if (!down) {
				if (n == 32) consume<32, false>(P, smem, full, empty, it, cw, ctid, pend);
				else if (n == 64) consume<64, false>(P, smem, full, empty, it, cw, ctid, pend);
				else if (n == 96) consume<96, false>(P, smem, full, empty, it, cw, ctid, pend);
				else consume<128, false>(P, smem, full, empty, it, cw, ctid, pend);
			} else {
				if (n == 32) consume<32, true>(P, smem, full, empty, it, cw, ctid, pend);
				else if (n == 64) consume<64, true>(P, smem, full, empty, it, cw, ctid, pend);
				else if (n == 96) consume<96, true>(P, smem, full, empty, it, cw, ctid, pend);
				else consume<128, true>(P, smem, full, empty, it, cw, ctid, pend);
			}
		}
		if (ctid == 0) { signal_done(P.done, pend); bulk_wait0(); }
	}
}

// Slots: each local route gets an offset within its expert (per-CTA ranks + one global atomic per CTA and
// expert). The last CTA lays out the expert segments and the item schedule (meta), zeroes this call's done
// counters and resets the counters for the next call. Slot of a route = meta[M_SEG + e] + offset.
__global__ void __launch_bounds__(256) route_kernel(const int* __restrict__ ids, int n, int lo, int* __restrict__ off_of,
																										int* __restrict__ cnt, int* __restrict__ meta, int* __restrict__ done) {
	__shared__ int scnt[NLE], sbase[NLE], sord[NLE];
	__shared__ int last, ntile;
	const int tid = threadIdx.x, lane = tid & 31;
	if (tid < NLE) scnt[tid] = 0;
	__syncthreads();
	const int i = blockIdx.x * 256 + tid;
	int e = NLE;
	if (i < n) {
		const unsigned u = (unsigned)(ids[i] - lo);
		if (u < (unsigned)NLE) e = (int)u;
	}
	const unsigned m = __match_any_sync(0xffffffffu, e);
	const int leader = __ffs(m) - 1;
	int r0 = 0;
	if (lane == leader && e < NLE) r0 = atomicAdd(&scnt[e], __popc(m));
	const int rank = __shfl_sync(0xffffffffu, r0, leader) + __popc(m & ((1u << lane) - 1u));
	__syncthreads();
	if (tid < NLE) sbase[tid] = scnt[tid] ? atomicAdd(&cnt[tid], scnt[tid]) : 0;
	__syncthreads();
	if (i < n) off_of[i] = e < NLE ? sbase[e] + rank : -1;
	__threadfence();
	__syncthreads();
	if (tid == 0) last = atomicAdd(&cnt[C_DONE], 1) == (int)gridDim.x - 1;
	__syncthreads();
	if (!last) return;
	__threadfence();
	if (tid < NLE) scnt[tid] = atomicExch(&cnt[tid], 0);
	__syncthreads();
	if (tid < NLE) {
		const int c = scnt[tid], tiles = (c + BN - 1) / BN, seg = (c + 7) & ~7;
		int r = 0;  // schedule order: most routes first, ties by expert id
		for (int j = 0; j < NLE; ++j) r += (scnt[j] > c) || (scnt[j] == c && j < tid);
		sord[r] = tid;
		int segi = seg, tbi = tiles;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, segi, o), b = __shfl_up_sync(0xffffffffu, tbi, o);
			if (lane >= o) { segi += a; tbi += b; }
		}
		meta[M_CNT + tid] = c;
		meta[M_SEG + tid] = segi - seg;
		meta[M_TILES + tid] = tiles;
		meta[M_TBASE + tid] = tbi - tiles;
		if (tid == NLE - 1) { meta[M_NTILE] = tbi; ntile = tbi; }
	}
	__syncthreads();
	if (tid < NLE) {
		const int eq = sord[tid], tq = (scnt[eq] + BN - 1) / BN;
		int a1 = tq * 32, a2 = tq * 16;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			const int b1 = __shfl_up_sync(0xffffffffu, a1, o), b2 = __shfl_up_sync(0xffffffffu, a2, o);
			if (lane >= o) { a1 += b1; a2 += b2; }
		}
		meta[M_PRE1 + tid] = a1 - tq * 32;
		meta[M_PRE2 + tid] = a2 - tq * 16;
		meta[M_ORD + tid] = eq;
		if (tid == NLE - 1) { meta[M_PRE1 + NLE] = a1; meta[M_PRE2 + NLE] = a2; }
	}
	__syncthreads();
	for (int j = tid; j < ntile; j += 256) done[j] = 0;
	if (tid == 0) { cnt[C_DONE] = 0; cnt[C_ITEM] = 0; }
}

// Activations into expert order: one warp per token. In the P layout, 16-B chunk c of a 64-K block holds words
// c, c + 8, c + 16, c + 24 of the block's 32 words; lane l builds chunk l & 7 of blocks 4 i + (l >> 3), so both
// the loads (32-B runs) and the stores (a slot's 128 B in each of four planes) are coalesced.
__global__ void __launch_bounds__(256) scatter_kernel(const __nv_bfloat16* __restrict__ x, long long ldx, const int* __restrict__ ids,
																											const int* __restrict__ off_of, const int* __restrict__ meta, int lo, int M,
																											uint8_t* __restrict__ xs, long long plane) {
	const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5);
	if (t >= M) return;
	int slot = -1;
	if (lane < TOPK) {
		const int off = off_of[t * TOPK + lane];
		if (off >= 0) slot = meta[M_SEG + ids[t * TOPK + lane] - lo] + off;
	}
	if (__ballot_sync(0xffffffffu, slot >= 0) == 0) return;  // no local route: the row is not read
	const int c = lane & 7, b0 = lane >> 3;
	const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (long long)t * ldx) + 32 * b0 + c;
	uint4 pk[16];
#pragma unroll
	for (int i = 0; i < 16; ++i)
		pk[i] = make_uint4(__ldg(src + 128 * i), __ldg(src + 128 * i + 8), __ldg(src + 128 * i + 16), __ldg(src + 128 * i + 24));
#pragma unroll 1
	for (int k = 0; k < TOPK; ++k) {
		const int s = __shfl_sync(0xffffffffu, slot, k);
		if (s < 0) continue;
		uint8_t* dst = xs + b0 * plane + (long long)s * 128 + ((c ^ (s & 7)) << 4);
#pragma unroll
		for (int i = 0; i < 16; ++i) *reinterpret_cast<uint4*>(dst + 4 * i * plane) = pk[i];
	}
}

// out[t] = nw * sum_k g[t, k] * rsqrt(mean((y nw)^2) + 1e-8) * y[slot]; warp k resolves route k first.
__global__ void __launch_bounds__(256) combine_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ ss,
																											const int* __restrict__ ids, const int* __restrict__ off_of,
																											const int* __restrict__ meta, const float* __restrict__ tw,
																											const float* __restrict__ nw, int lo, __nv_bfloat16* __restrict__ out,
																											long long plane) {
	__shared__ int sl[TOPK];
	__shared__ float rk[TOPK];
	const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
	{
		const int off = off_of[t * TOPK + w];
		const int s = off >= 0 ? meta[M_SEG + ids[t * TOPK + w] - lo] + off : -1;
		float v = s >= 0 ? ss[(long long)s * 32 + lane] : 0.f;
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
		if (lane == 0) { sl[w] = s; rk[w] = s >= 0 ? tw[t * TOPK + w] * rsqrtf(v / (float)HD + 1e-8f) : 0.f; }
	}
	__syncthreads();
	float acc[16];
#pragma unroll
	for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
	for (int k = 0; k < TOPK; ++k) {
		const int s = sl[k];
		if (s < 0) continue;
		const float r = rk[k];
		const uint4* src = reinterpret_cast<const uint4*>(y + (tid >> 2) * plane / 2 + (long long)s * 64 + 16 * (tid & 3));
		const uint4 v[2] = {src[0], src[1]};
		const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(v);
#pragma unroll
		for (int i = 0; i < 16; ++i) acc[i] = fmaf(r, __bfloat162float(hv[i]), acc[i]);
	}
	const float4* np = reinterpret_cast<const float4*>(nw + 16 * tid);
	uint4 o[2];
	__nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(o);
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		const float4 f = np[i];
		ov[4 * i] = __float2bfloat16(acc[4 * i] * f.x);
		ov[4 * i + 1] = __float2bfloat16(acc[4 * i + 1] * f.y);
		ov[4 * i + 2] = __float2bfloat16(acc[4 * i + 2] * f.z);
		ov[4 * i + 3] = __float2bfloat16(acc[4 * i + 3] * f.w);
	}
	uint4* dst = reinterpret_cast<uint4*>(out + (long long)t * HD) + 2 * tid;
	dst[0] = o[0];
	dst[1] = o[1];
}

PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
int g_num_sms = 0;

void encode(CUtensorMap* map, CUtensorMapDataType type, void* base, uint64_t inner, uint64_t rows, uint64_t row_bytes,
						uint32_t box_inner, uint32_t box_rows, CUtensorMapSwizzle swizzle) {
	if (g_encode == nullptr) {
		cudaDriverEntryPointQueryResult q;
		void* fn = nullptr;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
		TORCH_CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "prefill moe: no cuTensorMapEncodeTiled");
		g_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
	}
	cuuint64_t dims[2] = {inner, rows};
	cuuint64_t strides[1] = {row_bytes};
	cuuint32_t box[2] = {box_inner, box_rows};
	cuuint32_t es[2] = {1, 1};
	const CUresult r = g_encode(map, type, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
															CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "prefill moe: tensor map encode failed ", (int)r);
}

}  // namespace

// x [M, 4096] BF16 (pre-expert-normed), ids [M, 8] int32 global expert ids, tw [M, 8] FP32, w13p / w2p the
// streaming tiles, xs [S, 4096] BF16 (used as 64 planes of S x 128 B), inter [64 * S * 128] uint8, ss [S, 32] FP32 with S >= 8 M + 384,
// off_of [M, 8] int32, done [>= 8 M / 128 + 32] int32, meta [256] int32, cnt [64] int32 (zero before the first
// call), out [M, 4096] BF16.
void prefill_moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p,
										 torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, int64_t lo, torch::Tensor xs,
										 torch::Tensor inter, torch::Tensor ss, torch::Tensor off_of, torch::Tensor done,
										 torch::Tensor meta, torch::Tensor cnt, torch::Tensor out) {
	const int M = (int)x.size(0);
	const long long S = xs.size(0);
	TORCH_CHECK(x.size(1) == HD && x.stride(1) == 1 && ids.size(1) == TOPK && S >= 8LL * M + 384, "prefill moe: bad shapes");
	TORCH_CHECK(inter.numel() >= 64 * S * 128 && ss.numel() >= S * 32 && done.numel() >= (8LL * M + BN - 1) / BN + NLE,
							"prefill moe: scratch too small");
	if (M == 0) return;
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	if (g_num_sms == 0) {
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
		cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
	}
	const int n = M * TOPK;
	route_kernel<<<(n + 255) / 256, 256, 0, stream>>>(ids.data_ptr<int>(), n, (int)lo, off_of.data_ptr<int>(),
																										cnt.data_ptr<int>(), meta.data_ptr<int>(), done.data_ptr<int>());
	auto* xsp = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
	scatter_kernel<<<(M + 7) / 8, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0),
																									ids.data_ptr<int>(), off_of.data_ptr<int>(), meta.data_ptr<int>(),
																									(int)lo, M, reinterpret_cast<uint8_t*>(xsp), S * 128);
	GemmMaps maps;
	TORCH_CHECK(w13p.size(2) == TILE && w2p.size(2) == TILE, "prefill moe: tile size does not match the build");
	encode(&maps.w13, CU_TENSOR_MAP_DATA_TYPE_INT64, w13p.data_ptr(), TILE / 8, w13p.size(0) * W13_TILES, TILE, 64, 16,
				 CU_TENSOR_MAP_SWIZZLE_NONE);
	encode(&maps.w2, CU_TENSOR_MAP_DATA_TYPE_INT64, w2p.data_ptr(), TILE / 8, w2p.size(0) * W2_TILES, TILE, 64, 16,
				 CU_TENSOR_MAP_SWIZZLE_NONE);
	GemmArgs a;
	a.gs13 = gs13.data_ptr<float>(); a.gs2 = gs2.data_ptr<float>(); a.nw = nw.data_ptr<float>();
	a.inter = inter.data_ptr<uint8_t>(); a.xs = reinterpret_cast<const uint8_t*>(xsp); a.y = xsp; a.ss = ss.data_ptr<float>();
	a.meta = meta.data_ptr<int>(); a.cnt = cnt.data_ptr<int>(); a.done = done.data_ptr<int>();
	a.plane = S * 128;
	gemm_kernel<<<g_num_sms, 384, SMEM_BYTES, stream>>>(a, maps);
	combine_kernel<<<M, 256, 0, stream>>>(xsp, ss.data_ptr<float>(), ids.data_ptr<int>(), off_of.data_ptr<int>(),
																				meta.data_ptr<int>(), tw.data_ptr<float>(), nw.data_ptr<float>(), (int)lo,
																				reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), S * 128);
	const cudaError_t err = cudaGetLastError();
	TORCH_CHECK(err == cudaSuccess, "prefill moe launch failed: ", cudaGetErrorString(err));
}
