// Weight-streaming W4A16 MoE for NVFP4 routed experts on SM90 (Hopper).
//
// Computes, for each token t and each of its routes (e, g) to an expert held on this rank:
//   h = x[t] @ W13[e]^T; inter = silu(h_gate) * h_up (BF16); y = inter @ W2[e]^T (FP32 accumulate)
//   out[t] += g * rmsnorm(y * norm_weight)                     (the post-expert norm, eps 1e-8)
// with the NVFP4 weights dequantized in registers (lossless E2M1 x E4M3 block scales x FP32 global
// scale). Small batches (M < 64 tokens) run the D2 kernel, larger ones the GD kernel; both stream the
// repacked weight tiles through a TMA ring and are CUDA-graph capturable (no host syncs, self-cleaning
// counters). Weights are repacked once at load time by muse_spark_w4a16_stream_moe.py.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

#define NCW 8
#ifndef MUSE_SC6
#define MUSE_SC6 0  // 6-bit block scales (see lane_scales)
#endif
#define CODEB 32768  // tile: 16 rows x 4096 K of codes, then the block scales
#define SCW (MUSE_SC6 ? 384 : 512)  // block-scale bytes of one 512-K slice of a tile
#define TILE (CODEB + 8 * SCW)
#define NST 5
#define HD 4096

struct Prm {
	const __nv_bfloat16* x; const int* ids; const float* tw;
	const uint8_t* w13p; const uint8_t* w2p; const float* gs13; const float* gs2; const float* nw1;
	__nv_bfloat16* inter; float* z; float* ss; int* cnt; __nv_bfloat16* out;
	unsigned long long* zl; unsigned long long* ssl;  // D2: tagged z [R][HD], tagged per-(route, w2 tile) sums of squares [R][256]
	int M, lo, MW, TH;
	uint32_t m20;
};

// P layout of a 64-wide k group: physical k = 64kk + 16t + 4jj + q sits at 64kk + 16jj + 8(q>>1) + 2t + (q&1), so that
// the 16 logical k of mma step jj are contiguous (the wgmma B operand) while matching the A fragments of the repack.
__device__ __forceinline__ int ppos(int f) {
	const int kk = f >> 6, t = (f >> 4) & 3, jj = (f >> 2) & 3, q = f & 3;
	return (kk << 6) | (jj << 4) | ((q >> 1) << 3) | (t << 1) | (q & 1);
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t ph) {
	uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) { while (!mbar_try(b, ph)); }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t n, uint64_t* b) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(b)) : "memory"); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx64(unsigned long long* p, unsigned long long v) { asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_rlx64(const unsigned long long* p) { unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void ld_rlx64x2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
	asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory"); }
__device__ __forceinline__ unsigned long long llw(float v, uint32_t tag) { return ((unsigned long long)tag << 32) | __float_as_uint(v); }
__device__ __forceinline__ void red_rel_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// A lane's 16 block scales of one 512-K slice of a tile (rows g, g+8 of 64-K groups kk = 0..7, kk-major) as 4 words, one per
// kk pair, each byte the canonical 8-bit scale b. MUSE_SC6: the bytes are v << 2 with v = b - 0x50 (every scale of the layer
// is 0 or has b in 0x50..0x8E, checked at repack); 3 words per lane hold v << 2 of kk pairs 0..2, their low 2 bits the three
// 2-bit pieces of v of kk pair 3.
__device__ __forceinline__ uint4 lane_scales(const uint8_t* s, int lane) {
#if MUSE_SC6
	const uint32_t* p = (const uint32_t*)s + lane;
	const uint32_t x = p[0], y = p[32], z = p[64], m = 0x03030303u;
	return make_uint4(x & ~m, y & ~m, z & ~m, ((x & m) << 2) | ((y & m) << 4) | ((z & m) << 6));
#else
	return *((const uint4*)s + lane);
#endif
}
// The 2 words of 256-K half h of the slice (kk pairs 2h, 2h + 1).
__device__ __forceinline__ uint2 lane_scales_half(const uint8_t* s, int lane, int h) {
#if MUSE_SC6
	const uint4 v = lane_scales(s, lane);
	return h ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
#else
	return *((const uint2*)(s + h * 8) + 2 * lane);
#endif
}
__device__ __forceinline__ void scale_pair(uint32_t sw, int odd, uint32_t& sg, uint32_t& sg8) {
	// (row g scale, row g+8 scale) as one bf16x2 (BF16 bits b * 16 + 0x7680); the replicated halves fold into the HMUL2 operands
	const uint32_t pr = MUSE_SC6 ? __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 4u + 0x7B807B80u
															 : __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 16u + 0x76807680u;
	asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }" : "=r"(sg), "=r"(sg8) : "r"(pr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// One word of a lane's codes (8 E2M1 values of rows g, g+8) times the block scales -> the 4 A-fragment words of an mma step.
__device__ __forceinline__ void dec4(uint32_t x, uint32_t sg, uint32_t sg8, uint32_t* a) {
	const uint32_t r0 = x & 0x81C081C0u, r1 = (x << 4) & 0x81C081C0u, r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
	const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
	a[0] = bmul(r0, sg); a[1] = bmul(r1, sg8); a[2] = bmul(r2, sg); a[3] = bmul(r3, sg8);
}

// One 16-row x 512-K slice of a tile for this warp: 8 groups x 4 mma steps, NT n8 token tiles.
template <int NT, int NTMAX>
__device__ __forceinline__ void tile_compute(const uint8_t* st, int w, int lane, const uint32_t (&B)[NTMAX][8][4][2], float (&acc)[NTMAX][4], uint32_t m20) {
	const uint4* cw = (const uint4*)(st + w * 4096) + lane;
	const uint4 sc = lane_scales(st + CODEB + w * SCW, lane);
	float cc[NT][2][4];
#pragma unroll
	for (int n = 0; n < NT; n++)
#pragma unroll
		for (int h = 0; h < 2; h++) cc[n][h][0] = cc[n][h][1] = cc[n][h][2] = cc[n][h][3] = 0.f;
#pragma unroll
	for (int kk = 0; kk < 8; kk++) {
		const uint4 q = cw[kk * 32];
		const uint32_t sw = (kk < 2) ? sc.x : (kk < 4) ? sc.y : (kk < 6) ? sc.z : sc.w;
		uint32_t sg, sg8;
		scale_pair(sw, kk & 1, sg, sg8);
		const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
		for (int jj = 0; jj < 4; jj++) {
			uint32_t a[4];
			dec4(qa[jj], sg, sg8, a);
#pragma unroll
			for (int n = 0; n < NT; n++) mma16816(cc[n][jj & 1], a[0], a[1], a[2], a[3], B[n][kk][jj][0], B[n][kk][jj][1]);
		}
	}
#pragma unroll
	for (int n = 0; n < NT; n++)
#pragma unroll
		for (int i = 0; i < 4; i++) acc[n][i] = cc[n][0][i] + cc[n][1][i];
}

// Item cursor: per phase, touched experts in index order; per expert, passes (token chunks) outer, tiles inner.
struct Cur { int k, r, p, R, P; };
__device__ __forceinline__ void cur_init(Cur& c, int R, int start, const int* cc, const int* s_eid, const int* s_pass) {
	c.R = R; int k = 0; while (start >= cc[k + 1]) k++;
	c.k = k; c.P = s_pass[s_eid[k]]; const int loc = start - cc[k]; c.p = loc / R; c.r = loc - c.p * R;
}
__device__ __forceinline__ void cur_next(Cur& c, const int* s_eid, const int* s_pass) {
	if (++c.r == c.R) { c.r = 0; if (++c.p == c.P) { c.p = 0; c.k++; c.P = s_pass[s_eid[c.k]]; } }
}

__device__ __forceinline__ void wgmma_rs2_16(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {
	asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %14, 0;\nmov.b64 dd, {%12, %13};\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, dd, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "r"(dhi), "r"(acc));
}
__device__ __forceinline__ void wgmma_rs2_32(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {
	asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %22, 0;\nmov.b64 dd, {%20, %21};\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, dd, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "r"(dhi), "r"(acc));
}
__device__ __forceinline__ void wgmma_rs2_64(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {
	asm volatile("{\n.reg .pred p;\n.reg .b64 dd;\nsetp.ne.b32 p, %38, 0;\nmov.b64 dd, {%36, %37};\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dd, p, 1, 1, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
			"+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "r"(dhi), "r"(acc));
}

// ==== G kernel: experts with T > TH. wgmma m64nNk16, A = dequantized weights (registers), B = activations (smem) ====
#define G_NCW 16
#define G_NWS 4  // weight ring slots
#define G_NBS 4  // activation ring slots (16 KB; an NB64 stage takes a pair)
#define G_WST (16 * (2048 + SCW))  // weights per stage: 16 tiles x (2 KB codes + the scale row of the 512-K slice) = 256 rows x 256 K
#define G_BST 16384  // activation slot: up to 32 routes x 256 K bf16 (P layout core matrices)
#define G_BBAR 1984  // smem offset of the activation barriers bfull[4], bempty[4]
#define G_RING 2048
#define G_SMEM (G_RING + G_NWS * G_WST + G_NBS * G_BST)

__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void tma2dh(void* dst, const CUtensorMap* tm, int x, int y, uint64_t* bar, uint64_t p) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
							 :: "r"(su32(dst)), "l"(tm), "r"(x), "r"(y), "r"(su32(bar)), "l"(p) : "memory");
}
__device__ __forceinline__ void bulkh(void* dst, const void* src, uint32_t n, uint64_t* b, uint64_t p) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(b)), "l"(p) : "memory");
}
// D2 weight tiles: L2 evict_first
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t n, uint64_t* b) { bulkh(dst, src, n, b, pol_first()); }
#define G_SSQ G_SMEM  // [64] floats after the rings: per-route sums of squares of the current w2 item

struct GPrm {
	const __nv_bfloat16* x; const int* ids;
	const float* gs13; const float* gs2; const float* nw1;
	__nv_bfloat16* xg; __nv_bfloat16* gin; float* z; float* ss; int* cnt;  // xg, gin: G route slots, core-matrix tiled P layout
	int M, lo, MW, TH;
};
// tiled offset (bf16 elements) of (G route slot gr, P position pos): [gr/8][pos/8][gr%8][pos%8]
__device__ __forceinline__ size_t toff(int gr, int pos) { return ((size_t)((gr >> 3) * 512 + (pos >> 3)) << 6) + ((gr & 7) << 3) + (pos & 7); }
struct __align__(64) GMaps { CUtensorMap w13c, w13s, w2c, w2s; };

template <int NB> __device__ __forceinline__ void wg_rs2(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {
	if (NB == 16) wgmma_rs2_16(d, a, dlo, dhi, acc); else if (NB == 32) wgmma_rs2_32(d, a, dlo, dhi, acc); else wgmma_rs2_64(d, a, dlo, dhi, acc);
}
__device__ __forceinline__ void keep4(const uint32_t* a) { asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory"); }

// Item context passed to the epilogue
struct GItem { int ph, e, rb, k, np, rbase, gbase; };

// One 256-row x 256-K stage in activation slot BS (compile-time, so the B descriptors are uniform: no R2UR per wgmma).
// This warp owns tile ta (16 rows) = rows 16*(ta%4).. of m64 tile ta/4 of its warpgroup.
template <int NB, int BS, int H>
__device__ __forceinline__ void g_stage(uint8_t* wring, uint8_t* bring, uint64_t* bars, int ws, uint32_t wpar, uint32_t bpar, int ta, int lane, float* dA) {
	uint64_t* wfull = bars; uint64_t* wempty = bars + G_NWS;
	uint64_t* bfull = (uint64_t*)((uint8_t*)bars + G_BBAR); uint64_t* bempty = bfull + G_NBS;
	mbar_wait(wfull + ws, wpar);
	mbar_wait(bfull + BS, bpar);
	const uint8_t* st = wring + ws * G_WST;
	const uint4* ca = (const uint4*)(st + ta * 2048) + lane;
	const uint2 sa = lane_scales_half(st + 32768 + ta * SCW, lane, H);  // stage half H == stage & 1
	const uint32_t bbase = su32(bring + BS * G_BST);
	// B descriptor [route group][kg][8 routes][8 k]: K-adjacent 128 B (low word), N-adjacent 4 KB (high word, 256);
	// + (offset >> 4) never carries (< 228 KB)
	const uint32_t dlo0 = ((bbase >> 4) & 0x3FFFu) | (8u << 16);
	uint4 qv[4];
#pragma unroll
	for (int kk = 0; kk < 4; kk++) qv[kk] = ca[kk * 32];
	asm volatile("" :: "r"(qv[0].x), "r"(qv[0].w), "r"(qv[1].x), "r"(qv[1].w), "r"(qv[2].x), "r"(qv[2].w), "r"(qv[3].x), "r"(qv[3].w), "r"(sa.x), "r"(sa.y) : "memory");
	asm volatile("" :: "r"(qv[0].y), "r"(qv[0].z), "r"(qv[1].y), "r"(qv[1].z), "r"(qv[2].y), "r"(qv[2].z), "r"(qv[3].y), "r"(qv[3].z) : "memory");
	mbar_arrive(wempty + ws);  // the stage's codes and scales are in registers: the weight slot can be refilled
#pragma unroll
	for (int kk = 0; kk < 4; kk++) {
		uint32_t Q[4][4];
		const uint4 qa = qv[kk];
		const uint32_t wa = kk < 2 ? sa.x : sa.y;
		uint32_t sga, sg8a;
		scale_pair(wa, kk & 1, sga, sg8a);
		const uint32_t xa[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
		for (int jj = 0; jj < 4; jj++) dec4(xa[jj], sga, sg8a, Q[jj]);
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
		for (int jj = 0; jj < 4; jj++) wg_rs2<NB>(dA, Q[jj], dlo0 + (uint32_t)(8 * kk + 2 * jj) * 8u, 256u, 1);
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
		asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
		for (int jj = 0; jj < 4; jj++) keep4(Q[jj]);
	}
	mbar_arrive(bempty + BS);  // every consumer thread arrives (no divergence)
	if (NB > 32) mbar_arrive(bempty + BS + 1);
}

// One item: 256 rows (16 tiles) x 4096 K (16 stages, slots 0,1,0,1,...), NB routes, then its epilogue.
template <int NB>
__device__ __forceinline__ void g_item(const GPrm& P, uint8_t* wring, uint8_t* bring, uint64_t* bars, int ta, int lane, const GItem& it) {
	float dA[NB / 2];
#pragma unroll
	for (int i = 0; i < NB / 2; i++) dA[i] = 0.f;
	// stage 4q+r: weight slot r (used 4x per item). NB <= 32: activation slot r (4x per item, parity q & 1); NB64: activation
	// pair 2 (stage & 1) (8x per item, parity (stage >> 1) & 1). Every barrier sees an even number of phases per item.
	if (NB <= 32) {
		for (int u = 0; u < 4; u++) {
			g_stage<NB, 0, 0>(wring, bring, bars, 0, u & 1, u & 1, ta, lane, dA);
			g_stage<NB, 1, 1>(wring, bring, bars, 1, u & 1, u & 1, ta, lane, dA);
			g_stage<NB, 2, 0>(wring, bring, bars, 2, u & 1, u & 1, ta, lane, dA);
			g_stage<NB, 3, 1>(wring, bring, bars, 3, u & 1, u & 1, ta, lane, dA);
		}
	} else {
		for (int u = 0; u < 8; u++) {
			g_stage<NB, 0, 0>(wring, bring, bars, (2 * u) & 3, (u >> 1) & 1, u & 1, ta, lane, dA);
			g_stage<NB, 2, 1>(wring, bring, bars, (2 * u + 1) & 3, (u >> 1) & 1, u & 1, ta, lane, dA);
		}
	}
#pragma unroll
	for (int i = 0; i < NB / 2; i++) asm volatile("" : "+f"(dA[i]) :: "memory");
	// ---- epilogue: D fragment n8 chunk ii: [4ii],[4ii+1] = row g, routes 8ii+2t, +1; [4ii+2],[4ii+3] = row g+8 ----
	const int g = lane >> 2, t = lane & 3, np = it.np;
	float* const s_ssq = (float*)((uint8_t*)bars + G_SSQ);
	if (it.ph == 0) {
		const float gsc = __ldg(P.gs13 + it.e) * 128.f;
		const int pa = ppos(8 * (it.rb * 16 + ta) + g);
#pragma unroll
		for (int ii = 0; ii < NB / 8; ii++)
#pragma unroll
			for (int h = 0; h < 2; h++) {
				const int j = 8 * ii + 2 * t + h;
				if (j < np) {
					const float gt = dA[4 * ii + h] * gsc, up = dA[4 * ii + 2 + h] * gsc;
					P.gin[toff(it.gbase + j, pa)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
				}
			}
	} else {
		const float gsc = __ldg(P.gs2 + it.e) * 128.f;
		const int na = 16 * (it.rb * 16 + ta) + g;
		const float wa0 = __ldg(P.nw1 + na) * gsc, wa1 = __ldg(P.nw1 + na + 8) * gsc;
		float sqv[NB / 4];
#pragma unroll
		for (int ii = 0; ii < NB / 8; ii++)
#pragma unroll
			for (int h = 0; h < 2; h++) {
				const int j = 8 * ii + 2 * t + h;
				const bool valid = j < np;
				const float z0 = dA[4 * ii + h] * wa0, z1 = dA[4 * ii + 2 + h] * wa1;
				if (valid) { float* zr = P.z + (size_t)(it.rbase + j) * HD; zr[na] = z0; zr[na + 8] = z1; }
				sqv[2 * ii + h] = valid ? z0 * z0 + z1 * z1 : 0.f;
			}
		// butterfly over lane bits 4, 3, 2 (= g bits 2, 1, 0): each round keeps the half of the values selected by this lane's bit
		constexpr int V = NB / 4;
		const bool b2 = lane & 16, b1 = lane & 8, b0 = lane & 4;
#pragma unroll
		for (int k = 0; k < V / 2; k++) {
			const float r = __shfl_xor_sync(0xffffffffu, b2 ? sqv[k] : sqv[k + V / 2], 16);
			sqv[k] = (b2 ? sqv[k + V / 2] : sqv[k]) + r;
		}
#pragma unroll
		for (int k = 0; k < V / 4; k++) {
			const float r = __shfl_xor_sync(0xffffffffu, b1 ? sqv[k] : sqv[k + V / 4], 8);
			sqv[k] = (b1 ? sqv[k + V / 4] : sqv[k]) + r;
		}
		if (V >= 8) {
#pragma unroll
			for (int k = 0; k < V / 8; k++) {
				const float r = __shfl_xor_sync(0xffffffffu, b0 ? sqv[k] : sqv[k + V / 8], 4);
				sqv[k] = (b0 ? sqv[k + V / 8] : sqv[k]) + r;
			}
			// kept: i = (8 b2 + 4 b1 + 2 b0) * V / 16 + k, k < V / 8  (V = 16: i = 2 g + k; V = 8: i = g)
#pragma unroll
			for (int k = 0; k < V / 8; k++) {
				const int i = g * (V / 8) + k, jr = 8 * (i >> 1) + 2 * t + (i & 1);
				if (jr < np) atomicAdd(s_ssq + jr, sqv[k]);
			}
		} else {
			sqv[0] += __shfl_xor_sync(0xffffffffu, sqv[0], 4);
			const int i = g >> 1, jr = 8 * (i >> 1) + 2 * t + (i & 1);  // V = 4: i = 2 b2 + b1
			if (!b0 && jr < np) atomicAdd(s_ssq + jr, sqv[0]);
		}
		asm volatile("bar.sync 1, 512;" ::: "memory");  // every consumer warp's shared adds are in
		if (ta == 0) {
			if (lane < np) { atomicAdd(P.ss + it.rbase + lane, s_ssq[lane]); s_ssq[lane] = 0.f; }
			if (lane + 32 < np) { atomicAdd(P.ss + it.rbase + lane + 32, s_ssq[lane + 32]); s_ssq[lane + 32] = 0.f; }
		}
	}
}

// ==== GD kernel (M >= 64): one launch with per-CTA roles. CTAs [0, nG) run the G program (wgmma, experts with
// more than TH tokens), CTAs [nG, G) the D program (mma.sync, the other experts); nG comes from a cost model of the routing,
// so both groups finish together. Then one grid barrier and the combine. 576 threads: 16 consumer warps + 2 role warps. ====
#define OPC_KD 2  // D weight tiles in flight per SM (5 = the whole ring)
#define OPC_KG 2  // G weight stages in flight per SM (4 = the whole ring)
#define GD_NTH 608  // + publisher warp 18 (G); idle in the D role
#define D16 16  // D role consumer warps, each owns a 256-K slice of every tile
#define GD_TOK (2048 + NST * TILE)  // token lists [8M] uint16 (both roles; G is done with it before its B ring fills)
#define GC_G 0  // counter regions: [0..31] G w13 items per expert, [32] G gather
#define GC_D 64  // [64..95] D w13 tiles per expert
#define GC_BAR 96
#define GC_END 97
#define GC_GQ 98  // G items handed out so far (dynamic, every CTA in G mode grabs)

#define OPC_GT 2  // K5 == 2: tasks in flight per warp
#define OPC_CG 12  // cost model: G start cost in D-tile units
#define OPC_CD 9  // cost model: D start cost in D-tile units
struct GDPrm { Prm d; GPrm g; int* rt; int* cnt; };

// One 16-row x 256-K quarter of a D tile for warp w (256-K half of the 512-K slice w/2): 4 groups x 4 mma steps.
__device__ __forceinline__ void tile_compute16(const uint8_t* st, int w, int lane, const uint32_t (&B)[4][4][2], float (&acc)[4]) {
	const uint4* cw = (const uint4*)(st + (w >> 1) * 4096 + (w & 1) * 2048) + lane;
	const uint2 sc = lane_scales_half(st + CODEB + (w >> 1) * SCW, lane, w & 1);
	float cc[2][4];
#pragma unroll
	for (int h = 0; h < 2; h++) cc[h][0] = cc[h][1] = cc[h][2] = cc[h][3] = 0.f;
#pragma unroll
	for (int kk = 0; kk < 4; kk++) {
		const uint4 q = cw[kk * 32];
		const uint32_t sw = (kk < 2) ? sc.x : sc.y;
		uint32_t sg, sg8;
		scale_pair(sw, kk & 1, sg, sg8);
		const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
		for (int jj = 0; jj < 4; jj++) {
			uint32_t a[4];
			dec4(qa[jj], sg, sg8, a);
			mma16816(cc[jj & 1], a[0], a[1], a[2], a[3], B[kk][jj][0], B[kk][jj][1]);
		}
	}
#pragma unroll
	for (int i = 0; i < 4; i++) acc[i] = cc[0][i] + cc[1][i];
}

__global__ void __launch_bounds__(GD_NTH, 1) gd_kernel(const GDPrm Q, const __grid_constant__ GMaps T) {
	const Prm& P = Q.d;
	const GPrm& PG = Q.g;
	int* const cnt = Q.cnt;
	extern __shared__ __align__(1024) uint8_t smem[];
	uint64_t* gbars = (uint64_t*)smem;  // G: wfull[4] wempty[4] bfull[2] bempty[2]
	uint64_t* dfull = gbars + 12;  // D: full[NST] empty[NST] (released by the epilogue) done[NST] go
	uint64_t* dempty = dfull + NST;
	uint64_t* ddone = dempty + NST;
	uint64_t* go = ddone + NST;
	uint64_t* qfull = go + 1;  // G item queue [2]: filled by the weight producer
	uint64_t* qempty = qfull + 2;  // [2]: read by the 16 consumer warps and the activation producer
	uint64_t* pfull = (uint64_t*)(smem + 1920);  // publisher mailbox [2]: 16 consumer warps arrive after a w13 item's stores
	uint64_t* pempty = pfull + 2;  // [2]: the publisher took the entry
	int* s_pub = (int*)(smem + 1952);  // [2]: expert of the finished w13 item, -1 = end
	int* s_cnt = (int*)(smem + 256);
	int* s_off = s_cnt + 32;
	int* s_pass = s_off + 32;  // D: passes of 8 tokens
	int* s_eid = s_pass + 32;  // 33 D experts
	int* s_c1 = s_eid + 33;  // 33 D w13 tile prefix
	int* s_c2 = s_c1 + 33;  // 33 D w2 tile prefix
	int* s_geid = s_c2 + 33;  // 33 G experts
	int* s_gp = s_geid + 33;  // 33 G passes of 64 routes
	int* s_gc1 = s_gp + 33;  // 33 G w13 item prefix
	int* s_gc2 = s_gc1 + 33;  // 33 G w2 item prefix
	int* s_gr = s_gc2 + 33;  // 33 G route prefix
	int* s_gb = s_gr + 33;  // 33 G 8-aligned route slot base
	int* s_misc = s_gb + 33;  // [0]=nG CTAs [1]=ngx experts [2]=ndx experts [3]=N1 [4]=N2 [5]=NR [6]=last [7]=RG
	uint8_t* body = smem + 2048;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int M = P.M, MW = P.MW, G = gridDim.x;
	uint32_t* s_mask = (uint32_t*)body;  // routing scratch (prologue only)
	int* s_pre = (int*)(s_mask + 32 * MW);
	uint16_t* s_tok = (uint16_t*)(smem + GD_TOK);

	int4 pa, pb;  // the ids of this thread's first token: requested before the init / zeroing / first barrier
	if (tid < M) { pa = __ldg((const int4*)(P.ids + tid * 8)); pb = __ldg((const int4*)(P.ids + tid * 8) + 1); }
	// ---- prologue: routing tables (every CTA builds the same ones) ----
	if (tid == 0) {
		for (int s = 0; s < G_NWS; s++) { mbar_init(gbars + s, 1); mbar_init(gbars + G_NWS + s, G_NCW * 32); }
		for (int s = 0; s < G_NBS; s++) { mbar_init((uint64_t*)(smem + G_BBAR) + s, 1); mbar_init((uint64_t*)(smem + G_BBAR) + G_NBS + s, G_NCW * 32); }
		for (int s = 0; s < NST; s++) { mbar_init(dfull + s, 1); mbar_init(dempty + s, 1); mbar_init(ddone + s, D16); }
		mbar_init(go, D16);
		for (int s = 0; s < 2; s++) { mbar_init(qfull + s, 1); mbar_init(qempty + s, G_NCW + 1); mbar_init(pfull + s, G_NCW); mbar_init(pempty + s, 1); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	for (int i = tid; i < 32 * MW; i += GD_NTH) s_mask[i] = 0;
	if (tid < 64) ((float*)(smem + G_SSQ))[tid] = 0.f;
	__syncthreads();
	for (int t = tid; t < M; t += GD_NTH) {
		int4 a, b;
		if (t == tid) { a = pa; b = pb; } else { a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1); }
		const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
		for (int s = 0; s < 8; s++) {
			const unsigned e = (unsigned)(v[s] - P.lo);
			if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
		}
	}
	__syncthreads();
	if (warp == 0) {
		int c;
		if (MW == 4) {
			const uint4 x = *(const uint4*)(s_mask + lane * 4);
			const int p0 = __popc(x.x), p1 = __popc(x.y), p2 = __popc(x.z), p3 = __popc(x.w);
			*(int4*)(s_pre + lane * 4) = make_int4(0, p0, p0 + p1, p0 + p1 + p2);
			c = p0 + p1 + p2 + p3;
		} else if (MW == 8) {
			const uint4 x = *(const uint4*)(s_mask + lane * 8), y = *(const uint4*)(s_mask + lane * 8 + 4);
			const int p0 = __popc(x.x), p1 = __popc(x.y), p2 = __popc(x.z), p3 = __popc(x.w), p4 = __popc(y.x), p5 = __popc(y.y), p6 = __popc(y.z), p7 = __popc(y.w);
			const int a1 = p0, a2 = a1 + p1, a3 = a2 + p2, a4 = a3 + p3, a5 = a4 + p4, a6 = a5 + p5, a7 = a6 + p6;
			*(int4*)(s_pre + lane * 8) = make_int4(0, a1, a2, a3);
			*(int4*)(s_pre + lane * 8 + 4) = make_int4(a4, a5, a6, a7);
			c = a7 + p7;
		} else {
			int run = 0;
			for (int w = 0; w < MW; w++) { s_pre[lane * MW + w] = run; run += __popc(s_mask[lane * MW + w]); }
			c = run;
		}
		const bool gx = c > P.TH, dx = c > 0 && !gx;
		const int ps = dx ? (c + 7) / 8 : 0, gp = gx ? (c + 63) / 64 : 0;
		const int cg = gx ? c : 0, cbk = gx ? ((c + 7) & ~7) : 0;
		int gcost = 0;  // G cost of this expert in D-tile units (closed form of the per-pass sum)
		if (gx) { const int q_ = (c - 1) >> 6, rm = ((c - 1) & 63) + 1; gcost = 48 * (31 * q_ + (rm <= 16 ? 18 : (rm <= 32 ? 21 : 31))); }
		int off = c, psi = ps, gpi = gp, gri = cg, gbi = cbk;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int o0 = __shfl_up_sync(0xffffffffu, off, d), o1 = __shfl_up_sync(0xffffffffu, psi, d), o2 = __shfl_up_sync(0xffffffffu, gpi, d);
			const int o3 = __shfl_up_sync(0xffffffffu, gri, d), o4 = __shfl_up_sync(0xffffffffu, gbi, d);
			if (lane >= d) { off += o0; psi += o1; gpi += o2; gri += o3; gbi += o4; }
		}
#pragma unroll
		for (int d = 16; d > 0; d >>= 1) gcost += __shfl_xor_sync(0xffffffffu, gcost, d);
		const unsigned dbal = __ballot_sync(0xffffffffu, dx), gbal = __ballot_sync(0xffffffffu, gx);
		uint32_t gtm = 0;  // G lanes with a strictly larger key (count, then lower lane) = experts ranked before this one
		{
			const uint32_t key = gx ? (((uint32_t)c << 5) | (31u - (uint32_t)lane)) : 0u;
			uint32_t eq = 0xffffffffu;
#pragma unroll
			for (int b = 17; b >= 0; b--) {
				const uint32_t Bm = __ballot_sync(0xffffffffu, (key >> b) & 1u);
				if ((key >> b) & 1u) eq &= Bm; else { gtm |= eq & Bm; eq &= ~Bm; }
			}
		}
		const int rk = __popc(gtm & gbal);
		const int nd = __popc(dbal), ng = __popc(gbal);
		const int PS = __shfl_sync(0xffffffffu, psi, 31), GP = __shfl_sync(0xffffffffu, gpi, 31);
		const int N1 = PS * 512, N2 = PS * 256, NR = __shfl_sync(0xffffffffu, off, 31);
		const int NG1 = GP * 32, NG2 = GP * 16, RG = __shfl_sync(0xffffffffu, gri, 31);
		s_cnt[lane] = c; s_off[lane] = off - c; s_pass[lane] = ps;
		const int kd = __popc(dbal & ((1u << lane) - 1));
		if (dx) { s_eid[kd] = lane; s_c1[kd] = (psi - ps) * 512; s_c2[kd] = (psi - ps) * 256; }
		if (gx) { s_geid[rk] = lane; s_gp[rk] = gp; s_gr[rk] = c; }  // rank order (raw counts; replaced by their prefix below)
		__syncwarp();
		int GBT;
		{
			const int rgp = lane < ng ? s_gp[lane] : 0, rc = lane < ng ? s_gr[lane] : 0, rcb = (rc + 7) & ~7;
			int sgp = rgp, sc = rc, scb = rcb;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int u0 = __shfl_up_sync(0xffffffffu, sgp, d), u1 = __shfl_up_sync(0xffffffffu, sc, d), u2 = __shfl_up_sync(0xffffffffu, scb, d);
				if (lane >= d) { sgp += u0; sc += u1; scb += u2; }
			}
			if (lane < ng) { const int eg = sgp - rgp; s_gc1[lane] = eg * 32; s_gc2[lane] = eg * 16; s_gr[lane] = sc - rc; s_gb[lane] = scb - rcb; }
			GBT = __shfl_sync(0xffffffffu, scb, 31);
		}
		// role split: minimise max(G group time, D group time) in D-tile units (fixed start costs ~10 and ~4);
		// lane l evaluates n = l + 1, l + 33, ...; ties go to the smallest n (as a serial scan with a strict <)
		int nG = 0;
		if (ng > 0 && nd == 0) nG = G;
		else if (ng > 0) {
			const int NI = NG1 + NG2;
			const float ic = (float)gcost / (float)NI;
			float best = 1e30f;
			int bn = 0x7fffffff;
#pragma unroll
			for (int k5 = 0; k5 < 5; k5++) {
				const int n = lane + 1 + 32 * k5;
				if (n < G) {
					const float tg = (float)OPC_CG + (float)NI / (float)n * ic, td = (float)OPC_CD + 1.04f * (float)(N1 + N2) / (float)(G - n);
					const float tm = fmaxf(tg, td);
					if (tm < best) { best = tm; bn = n; }
				}
			}
			for (int n = lane + 161; n < G; n += 32) {
				const float tg = (float)OPC_CG + (float)NI / (float)n * ic, td = (float)OPC_CD + 1.04f * (float)(N1 + N2) / (float)(G - n);
				const float tm = fmaxf(tg, td);
				if (tm < best) { best = tm; bn = n; }
			}
#pragma unroll
			for (int dd = 16; dd > 0; dd >>= 1) {
				const float ob = __shfl_xor_sync(0xffffffffu, best, dd);
				const int on = __shfl_xor_sync(0xffffffffu, bn, dd);
				if (ob < best || (ob == best && on < bn)) { best = ob; bn = on; }
			}
			nG = bn == 0x7fffffff ? 0 : bn;
		}
		if (lane == 0) {
			s_c1[nd] = N1; s_c2[nd] = N2; s_eid[nd] = 0;
			s_gc1[ng] = NG1; s_gc2[ng] = NG2; s_gr[ng] = RG; s_geid[ng] = 0; s_gp[ng] = 1; s_gb[ng] = GBT;
			s_misc[0] = nG; s_misc[1] = ng; s_misc[2] = nd; s_misc[3] = N1; s_misc[4] = N2; s_misc[5] = NR; s_misc[6] = 0; s_misc[10] = 0; s_misc[7] = RG;
		}
	}
	__syncthreads();
	const int nG = s_misc[0];
	// token lists and route indices: every thread builds the entries of its own token(s) (position = expert offset + words before + bits below)
	for (int t = tid; t < M; t += GD_NTH) {
		int4 a, b;
		if (t == tid) { a = pa; b = pb; } else { a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1); }
		const int vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
		const int wd = t >> 5;
		const uint32_t lowm = (1u << (t & 31)) - 1u;
		const bool mine = (t % G) == (int)blockIdx.x;
#pragma unroll
		for (int s = 0; s < 8; s++) {
			const unsigned e = (unsigned)(vv[s] - P.lo);
			int pos = -1;
			if (e < 32u) { pos = s_off[e] + s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & lowm); s_tok[pos] = (uint16_t)t; }
			if (mine) Q.rt[t * 8 + s] = pos;
		}
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the scratch / token lists lie where TMA data lands later
	__syncthreads();

	if ((int)blockIdx.x >= nG) {
		// ==== D role ====
		const int cI = blockIdx.x - nG, nC = G - nG;
		uint8_t* ring = body;
		const int N1 = s_misc[3], N2 = s_misc[4];
		const int b1 = (int)(((long long)N1 * cI) / nC), e1 = (int)(((long long)N1 * (cI + 1)) / nC);
		const int b2 = (int)(((long long)N2 * cI) / nC), e2 = (int)(((long long)N2 * (cI + 1)) / nC);
		if (warp == D16) {
			// ---- producer ----
			if (lane == 0) {
				if (b1 < e1 || b2 < e2) mbar_wait(go, 0);
				int s = 0, jt = 0; uint32_t par = 0;
				for (int ph = 0; ph < 2; ph++) {
					const int b = ph ? b2 : b1, en = ph ? e2 : e1;
					if (b >= en) continue;
					Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
					const uint8_t* wb = ph ? P.w2p : P.w13p;
					for (int i = b; i < en; i++, jt++) {
						const int e = s_eid[c.k];
						if (OPC_KD < NST && jt >= OPC_KD) {  // tile jt - KD has landed: at most KD tiles requested and not yet in smem
							const int jo = jt - OPC_KD;
							while (!mbar_try(dfull + jo % NST, (jo / NST) & 1)) __nanosleep(20);
						}
						mbar_wait(dempty + s, par ^ 1);
						mbar_expect(dfull + s, TILE);
						bulkh(ring + s * TILE, wb + ((size_t)(e) * c.R + c.r) * TILE, TILE, dfull + s, pol_first());
						if (++s == NST) { s = 0; par ^= 1; }
						cur_next(c, s_eid, s_pass);
					}
				}
			}
		} else if (warp < D16) {
			// ---- consumers: warp w owns the 256-K slice w of every tile ----
			const int w = warp, g = lane >> 2, t = lane & 3;
			uint32_t B[4][4][2];
			int curE = -1, curP = -1, curPh = -1;
			int j = 0, s = 0; uint32_t par = 0;
			for (int ph = 0; ph < 2; ph++) {
				const int b = ph ? b2 : b1, en = ph ? e2 : e1;
				if (b >= en) continue;
				Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
				for (int i = b; i < en; i++, j++) {
					const int e = s_eid[c.k], p = c.p;
					if (e != curE || p != curP || ph != curPh) {
						const int Te = s_cnt[e];
						if (ph == 1) {
							if (lane == 0) { while (ld_acq(cnt + GC_D + e) < 512 * s_pass[e]) __nanosleep(64); }
							__syncwarp();
						}
						const int tp = min(8, Te - p * 8);
						const bool valid = g < tp;
						const int route = s_off[e] + p * 8 + g;
						const __nv_bfloat16* row = ph == 0 ? P.x + (size_t)(valid ? s_tok[route] : 0) * HD : P.inter + (size_t)route * HD;
#pragma unroll
						for (int kk = 0; kk < 4; kk++) {
							uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
							if (valid) {
								const uint4* pp = (const uint4*)(row + 256 * w + 64 * kk + 16 * t);
								if (ph == 0) { v0 = __ldg(pp); v1 = __ldg(pp + 1); } else { v0 = __ldcg(pp); v1 = __ldcg(pp + 1); }
							}
							B[kk][0][0] = v0.x; B[kk][0][1] = v0.y;
							B[kk][1][0] = v0.z; B[kk][1][1] = v0.w;
							B[kk][2][0] = v1.x; B[kk][2][1] = v1.y;
							B[kk][3][0] = v1.z; B[kk][3][1] = v1.w;
						}
						curE = e; curP = p; curPh = ph;
						if (j == 0) {
							uint32_t dep = 0;
#pragma unroll
							for (int kk = 0; kk < 4; kk++) dep |= B[kk][0][0] | B[kk][3][1];
							asm volatile("" :: "r"(dep));
							__syncwarp();
							if (lane == 0) { mbar_arrive(go); }
						}
					}
					mbar_wait(dfull + s, par);
					float acc[4];
					tile_compute16(ring + s * TILE, w, lane, B, acc);
					// the partial goes over this warp's own (consumed) codes in the slot; the epilogue releases the slot
					*((float4*)(ring + s * TILE + (w >> 1) * 4096 + (w & 1) * 2048) + lane) = make_float4(acc[0], acc[1], acc[2], acc[3]);
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the TMA refill of this slot comes later
					__syncwarp();
					if (lane == 0) mbar_arrive(ddone + s);
					if (++s == NST) { s = 0; par ^= 1; }
					cur_next(c, s_eid, s_pass);
				}
			}
		} else if (warp == D16 + 1) {
			// ---- epilogue warp: 16-way reduction, SwiGLU -> inter (w13) or z + sum of squares (w2) ----
			const int g = lane >> 2, t = lane & 3;
			int j = 0, pendE = -1, pend = 0, es = 0;
			uint32_t epar = 0;
			for (int ph = 0; ph < 2; ph++) {
				const int b = ph ? b2 : b1, en = ph ? e2 : e1;
				if (b >= en) continue;
				Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
				for (int i = b; i < en; i++, j++) {
					const int e = s_eid[c.k], p = c.p, r = c.r;
					const int tp = min(8, s_cnt[e] - p * 8);
					const float gsc = __ldg((ph == 0 ? P.gs13 : P.gs2) + e) * 128.f;
					float nwa = 0.f, nwb = 0.f;
					if (ph == 1) { nwa = __ldg(P.nw1 + 16 * r + g); nwb = __ldg(P.nw1 + 16 * r + g + 8); }
					mbar_wait(ddone + es, epar);
					float cv[4] = {0.f, 0.f, 0.f, 0.f};
					const uint8_t* rst = ring + es * TILE;
#pragma unroll
					for (int w = 0; w < D16; w++) {
						const float4 v = *((const float4*)(rst + (w >> 1) * 4096 + (w & 1) * 2048) + lane);
						cv[0] += v.x; cv[1] += v.y; cv[2] += v.z; cv[3] += v.w;
					}
					asm volatile("" :: "f"(cv[0]), "f"(cv[1]), "f"(cv[2]), "f"(cv[3]) : "memory");  // reads done before the release
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					__syncwarp();
					if (lane == 0) mbar_arrive(dempty + es);
					if (++es == NST) { es = 0; epar ^= 1; }
					const int rbase = s_off[e] + p * 8;
					if (ph == 0) {
						if (e != pendE) {
							if (pend) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(cnt + GC_D + pendE, pend); }
							pendE = e; pend = 0;
						}
#pragma unroll
						for (int h = 0; h < 2; h++) {
							const int jl = 2 * t + h;
							if (jl < tp) {
								const float gt = cv[h] * gsc, up = cv[2 + h] * gsc;
								P.inter[(size_t)(rbase + jl) * HD + 8 * r + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
							}
						}
						pend++;
						if (i + 1 == en) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(cnt + GC_D + pendE, pend); pend = 0; pendE = -1; }
					} else {
						const int n0 = 16 * r + g, n1 = n0 + 8;
						const float w0 = nwa * gsc, w1 = nwb * gsc;
#pragma unroll
						for (int h = 0; h < 2; h++) {
							const int jl = 2 * t + h;
							const bool valid = jl < tp;
							const float z0 = cv[h] * w0, z1 = cv[2 + h] * w1;
							if (valid) { float* zr = P.z + (size_t)(rbase + jl) * HD; zr[n0] = z0; zr[n1] = z1; }
							float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
							sq += __shfl_xor_sync(0xffffffffu, sq, 4);
							sq += __shfl_xor_sync(0xffffffffu, sq, 8);
							sq += __shfl_xor_sync(0xffffffffu, sq, 16);
							if (g == 0 && valid) atomicAdd(P.ss + rbase + jl, sq);
						}
					}
					cur_next(c, s_eid, s_pass);
				}
			}
			__threadfence();
		}
		__syncthreads();  // this CTA's D work is done: it joins the G items
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the D areas become the G rings
	}
	{
		// ==== G program (every CTA: G-role CTAs from the start, D-role CTAs after their D work) ====
		const int cI = blockIdx.x, nC = nG, ng = s_misc[1];
		uint8_t* wring = body;
		uint8_t* bring = wring + G_NWS * G_WST;
		const int N1g = s_gc1[ng], NI = ng > 0 ? N1g + s_gc2[ng] : 0;
		auto gitem = [&](int idx, int& k1, int& k2, GItem& it) {
			int k, loc;
			if (idx < N1g) { while (idx >= s_gc1[k1 + 1]) k1++; k = k1; loc = idx - s_gc1[k1]; it.ph = 0; }
			else { const int i2 = idx - N1g; while (i2 >= s_gc2[k2 + 1]) k2++; k = k2; loc = i2 - s_gc2[k2]; it.ph = 1; }
			const int Pk = s_gp[k];
			it.k = k; it.e = s_geid[k]; it.rb = loc / Pk;
			const int pp = loc - it.rb * Pk;
			it.np = min(64, s_cnt[it.e] - 64 * pp);
			it.rbase = s_off[it.e] + 64 * pp; it.gbase = s_gb[k] + 64 * pp;
			return pp;
		};
		if (cI < nC) {
			{  // coalesced gather: tasks = (group of 8 route slots, k-chunk octet) = 1 KB; a warp's lanes are (route slot, k-chunk): 4 full 128-B lines per store
				const int NGR = s_gb[ng] >> 3;
				const int T = NGR * 64;
				const int t0 = (int)(((long long)T * cI) / nC), t1 = (int)(((long long)T * (cI + 1)) / nC);
				const int wsl = warp, NW = GD_NTH >> 5;
				const int r8 = lane & 7, kc = lane >> 3;
				for (int tb = t0 + wsl; tb < t1; tb += NW * OPC_GT) {
					uint4 vq[OPC_GT][2];
					size_t dq[OPC_GT][2];
					bool okq[OPC_GT];
#pragma unroll
					for (int u = 0; u < OPC_GT; u++) {
						const int tau = tb + u * NW;
						okq[u] = false;
						if (tau < t1) {  // warp-uniform
							const int g = tau >> 6, kk = tau & 63;
							const int k = __popc(__ballot_sync(0xffffffffu, lane < ng && 8 * g >= s_gb[lane])) - 1;
							const int e = s_geid[k];
							const int jj0 = 8 * g + r8 - s_gb[k];
							if (jj0 < s_cnt[e]) {
								okq[u] = true;
								const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[s_off[e] + jj0] * HD);
#pragma unroll
								for (int i = 0; i < 2; i++) {
									const int q = 8 * kk + 4 * i + kc, base = 32 * kk + 4 * i + kc;
									vq[u][i].x = __ldg(xr + base); vq[u][i].y = __ldg(xr + base + 8); vq[u][i].z = __ldg(xr + base + 16); vq[u][i].w = __ldg(xr + base + 24);
									dq[u][i] = toff(8 * g + r8, 8 * q);
								}
							}
						}
					}
#pragma unroll
					for (int u = 0; u < OPC_GT; u++) if (okq[u]) { *(uint4*)(PG.xg + dq[u][0]) = vq[u][0]; *(uint4*)(PG.xg + dq[u][1]) = vq[u][1]; }
				}
			}
			asm volatile("fence.proxy.async.global;" ::: "memory");
			__threadfence();
			__syncthreads();
			if (tid == 0) { atomicAdd(cnt + GC_G + 32, 1); }
		}
		if (warp == G_NCW) {
			if (lane == 0 && NI > 0) {
				uint64_t* wfull = gbars; uint64_t* wempty = gbars + G_NWS;
				int k1 = 0, k2 = 0, gs = 0;
				for (int n = 0;; n++) {
					while (!mbar_try(qempty + (n & 1), ((n >> 1) & 1) ^ 1)) __nanosleep(32);
					const int idx = atomicAdd(cnt + GC_GQ, 1);  // items are handed out dynamically
					s_misc[8 + (n & 1)] = idx < NI ? idx : -1;
					mbar_arrive(qfull + (n & 1));
					if (idx >= NI) break;
					GItem it;
					gitem(idx, k1, k2, it);
					const int tile0 = (it.e) * (it.ph ? 256 : 512) + it.rb * 16;
					const CUtensorMap* mc = it.ph ? &T.w2c : &T.w13c;
					const CUtensorMap* ms = it.ph ? &T.w2s : &T.w13s;
					for (int c = 0; c < 16; c++, gs++) {
						const int ws = c & 3;
						if (OPC_KG < G_NWS && gs >= OPC_KG) {  // stage gs - KG has landed
							const int go_ = gs - OPC_KG;
							while (!mbar_try(wfull + (go_ & 3), (go_ >> 2) & 1)) __nanosleep(20);
						}
						while (!mbar_try(wempty + ws, ((c >> 2) & 1) ^ 1)) __nanosleep(32);
						uint8_t* st = wring + ws * G_WST;
						mbar_expect(wfull + ws, G_WST);
						tma2dh(st, mc, (c >> 1) * 512 + (c & 1) * 256, tile0, wfull + ws, pol_first());
						tma2dh(st + 32768, ms, CODEB / 8 + (c >> 1) * (SCW / 8), tile0, wfull + ws, pol_first());
					}
				}
			}
		} else if (warp == G_NCW + 1) {
			if (lane == 0 && NI > 0) {
				uint64_t* bfull = (uint64_t*)(smem + G_BBAR); uint64_t* bempty = bfull + G_NBS;
				int k1 = 0, k2 = 0, waited = -1;
				bool gathered = false;
				for (int n = 0;; n++) {
					mbar_wait(qfull + (n & 1), (n >> 1) & 1);
					const int idx = s_misc[8 + (n & 1)];
					mbar_arrive(qempty + (n & 1));
					if (idx < 0) break;
					if (!gathered) {
						while (ld_acq(cnt + GC_G + 32) < nC) __nanosleep(64);
						asm volatile("fence.proxy.async.global;" ::: "memory");
						gathered = true;
					}
					GItem it;
					const int p = gitem(idx, k1, k2, it);
					const int e = it.e, nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
					if (it.ph == 1 && waited != e) {
						while (ld_acq(cnt + GC_G + e) < 32 * s_gp[it.k]) __nanosleep(64);
						asm volatile("fence.proxy.async.global;" ::: "memory");
						waited = e;
					}
					const __nv_bfloat16* bsrc = (it.ph ? PG.gin : PG.xg) + toff(s_gb[it.k] + 64 * p, 0);
					for (int c = 0; c < 16; c++) {
						const int bs = nb <= 32 ? (c & 3) : ((2 * c) & 3), bp = (nb <= 32 ? (c >> 2) : (c >> 1)) & 1;
						while (!mbar_try(bempty + bs, bp ^ 1)) __nanosleep(32);
						if (nb > 32) while (!mbar_try(bempty + bs + 1, bp ^ 1)) __nanosleep(32);
						uint8_t* bst = bring + bs * G_BST;
						mbar_expect(bfull + bs, nb * 512);
						for (int rg = 0; rg < (nb >> 3); rg++) bulk_g2s(bst + rg * 4096, bsrc + (size_t)rg * 512 * 64 + 32 * c * 64, 4096, bfull + bs);
					}
				}
			}
		} else if (warp < G_NCW && NI > 0) {
			const int ta = warp;
			int k1 = 0, k2 = 0, pj = 0;
			for (int n = 0;; n++) {
				mbar_wait(qfull + (n & 1), (n >> 1) & 1);
				const int idx = s_misc[8 + (n & 1)];
				__syncwarp();
				if (lane == 0) mbar_arrive(qempty + (n & 1));
				if (idx < 0) {
					if (lane == 0) {
						mbar_wait(pempty + (pj & 1), ((pj >> 1) & 1) ^ 1);
						if (warp == 0) s_pub[pj & 1] = -1;
						mbar_arrive(pfull + (pj & 1));
					}
					break;
				}
				GItem it;
				gitem(idx, k1, k2, it);
				const int nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
				if (nb == 16) g_item<16>(PG, wring, bring, gbars, ta, lane, it);
				else if (nb == 32) g_item<32>(PG, wring, bring, gbars, ta, lane, it);
				else g_item<64>(PG, wring, bring, gbars, ta, lane, it);
				if (it.ph == 0) {
					__syncwarp();
					if (lane == 0) {
						mbar_wait(pempty + (pj & 1), ((pj >> 1) & 1) ^ 1);
						if (warp == 0) s_pub[pj & 1] = it.e;
						mbar_arrive(pfull + (pj & 1));
					}
					pj++;
				}
			}
		} else if (warp == G_NCW + 2 && NI > 0) {
			// ---- publisher: a w13 item's gin rows become visible GPU-wide, then its expert's counter goes up ----
			if (lane == 0) {
				for (int j = 0;; j++) {
					while (!mbar_try(pfull + (j & 1), (j >> 1) & 1)) __nanosleep(20);
					const int e = s_pub[j & 1];
					mbar_arrive(pempty + (j & 1));
					if (e < 0) break;
					__threadfence();
					atomicAdd(cnt + GC_G + e, 1);
				}
			}
		}
	}
	// ---- grid barrier, then combine: out[t] = sum_r g_r * z_r * rsqrt(ss_r / H + eps) ----
	__threadfence();  // every thread's z / ss / route-table writes are visible GPU-wide before this CTA arrives
	__syncthreads();
	if (tid == 0) {
		__threadfence();
		atomicAdd(cnt + GC_BAR, 1);
		while (ld_acq(cnt + GC_BAR) < G) __nanosleep(32);
	}
	__syncthreads();
	{
		constexpr int NGRP = GD_NTH / 64;
		const int grp = tid >> 6, gl = tid & 63;
		const int nitems = M * 16;
		for (int it = blockIdx.x * NGRP + grp; grp < NGRP && it < nitems; it += G * NGRP) {
			const int tk = it >> 4, col = (it & 15) * 256 + gl * 4;
			const int4 ia = __ldcg((const int4*)(Q.rt + tk * 8)), ib = __ldcg((const int4*)(Q.rt + tk * 8) + 1);
			const float4 fa = __ldg((const float4*)(P.tw + tk * 8)), fb = __ldg((const float4*)(P.tw + tk * 8) + 1);
			const int rt[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
			const float fv[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
			float ssv[8];
			float4 zv[8];
#pragma unroll
			for (int s = 0; s < 8; s++) {
				ssv[s] = 0.f; zv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (rt[s] >= 0) { ssv[s] = __ldcg(P.ss + rt[s]); zv[s] = __ldcg((const float4*)(P.z + (size_t)rt[s] * HD + col)); }
			}
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
			for (int s = 0; s < 8; s++) {
				if (rt[s] >= 0) {
					const float f = fv[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
					a.x += f * zv[s].x; a.y += f * zv[s].y; a.z += f * zv[s].z; a.w += f * zv[s].w;
				}
			}
			__nv_bfloat162 o0 = __floats2bfloat162_rn(a.x, a.y), o1 = __floats2bfloat162_rn(a.z, a.w);
			uint2 pk; pk.x = *(uint32_t*)&o0; pk.y = *(uint32_t*)&o1;
			*(uint2*)(P.out + (size_t)tk * HD + col) = pk;
		}
	}
	__syncthreads();
	if (tid == 0) { __threadfence(); const int old = atomicAdd(cnt + GC_END, 1); s_misc[6] = (old == G - 1); }
	__syncthreads();
	if (s_misc[6]) {
		if (tid < 128) cnt[tid] = 0;
		for (int r = tid; r < s_misc[5]; r += GD_NTH) P.ss[r] = 0.f;
	}
}

// ==== D2 kernel (M < 64): one persistent CTA per SM ====
// Work = groups (expert e, pass p of 8 tokens), 512 w13 tiles + 256 w2 tiles each. Order per CTA (static contiguous share
// of each section): [w13 of groups A][w13 of groups B][w2 of A][w2 of B], A = the first half of the groups, so a CTA reaches
// the w2 tiles of a group long after every CTA finished that group's w13 tiles: w2 never waits in practice.
// Warps: 0-7 consumers (512-K slice each, activations in registers), 8 weight producer (TMA ring of 4 x 36 KB),
// 9 epilogue (reduces the 8 partials the consumers leave in the ring slot, then releases the slot),
// 10 activation producer (stages the 8 token rows of the next run in smem; w2 runs wait on the group's w13 counter there).
#define D2_RING 2944
#define D2_ROW 8208  // staged token row (8 KB + 16 B: conflict-free 16-B lane reads)
// ring depth per mode: slot count NSTM, smem = control + NSTM tiles + 8 staged token rows + NSTM partial sets
#define D2_SMEM_N(n) (D2_RING + (n) * TILE + 8 * D2_ROW + (n) * NCW * 32 * 16)
#define D2_NST_M0 3
#define D2_NST_M1 4
#define D2_NST_M2 4
#define D2_NEPI 2  // epilogue warps
#define D2_NTH (32 * (NCW + 2 + D2_NEPI))
// weight tiles in flight per SM: before a tile goes into slot s, the tile infl_ ring positions back must have landed (an unused slot
// passes at once by the parity rule): fewer bytes in flight = shorter DRAM / L2 queues for the dependency traffic
#define INFL_WAIT() do { if (infl_ < NSTM) { const int sb_ = (int)((unsigned)(s + NSTM - infl_) % (unsigned)NSTM); mbar_wait(full + sb_, s >= infl_ ? par : par ^ 1); } } while (0)  // counters: [0..127] w13 tiles done per group, [128] grid barrier, [129] end

// Cursor over this CTA's 4 section ranges; (g, r) are kept incrementally (no division per item).
struct D2Cur { int k, i, en, g, r, sh; };
struct D2Item { int g, ph, r; };
__device__ __forceinline__ void d2_sec(D2Cur& c, const int* rg, int gA) {
	while (c.k < 4) {
		c.i = rg[2 * c.k]; c.en = rg[2 * c.k + 1];
		if (c.i < c.en) { c.sh = c.k < 2 ? 9 : 8; c.g = ((c.k & 1) ? gA : 0) + (c.i >> c.sh); c.r = c.i & ((1 << c.sh) - 1); return; }
		c.k++;
	}
}
__device__ __forceinline__ void d2_first(D2Cur& c, const int* rg, int gA) { c.k = 0; d2_sec(c, rg, gA); }
__device__ __forceinline__ void d2_next(D2Cur& c, const int* rg, int gA) {
	if (++c.i < c.en) { if (++c.r == (1 << c.sh)) { c.r = 0; c.g++; } return; }
	c.k++; d2_sec(c, rg, gA);
}
__device__ __forceinline__ D2Item d2_item(const D2Cur& c, int) {
	D2Item it; it.g = c.g; it.ph = c.k >= 2; it.r = c.r; return it;
}

__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t ph) {
	uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory"); return ok; }
template <int MODE>
__global__ void __launch_bounds__(D2_NTH, 1) d2_kernel(const Prm P) {
	extern __shared__ __align__(1024) uint8_t smem[];
	constexpr int NSTM = MODE == 0 ? D2_NST_M0 : (MODE == 1 ? D2_NST_M1 : D2_NST_M2);  // ring slots of this mode
	uint64_t* full = (uint64_t*)smem;
	uint64_t* empty = full + NSTM;
	uint64_t* done = empty + NSTM;
	uint64_t* bfull = done + NSTM;
	uint64_t* bempty = bfull + 1;
	uint64_t* rfree = bempty + 1;  // [NSTM] the epilogue has read the partials of the slot's last use
	constexpr bool DYN = MODE == 1;  // mode 1 (M > 8): all w2 tiles dynamic; mode 2 (M <= 8): the w2 B section dynamic
	uint64_t* tready = rfree + NSTM;  // dynamic modes: routing tables and the counter-set pick are complete
	int* s_cnt = (int*)(smem + 256);  // [32]
	int* s_off = s_cnt + 32;  // [32]
	int* s_ge = s_off + 32;  // [97] group -> expert
	int* s_gp = s_ge + 97;  // [97] group -> pass
	int* s_misc = s_gp + 97;  // [0] NG [1] gA [2] NR [3] last, [4..11] section ranges of this CTA
	uint32_t* s_mask = (uint32_t*)(smem + 1344);  // [32][MW], MW <= 2
	int* s_pre = (int*)(smem + 1600);  // [32][MW]
	uint16_t* s_tok = (uint16_t*)(smem + 1856);  // [8M] <= 504
	uint8_t* ring = smem + D2_RING;
	uint8_t* stg = smem + (D2_RING + NSTM * TILE);
	float4* red = (float4*)(smem + (D2_RING + NSTM * TILE + 8 * D2_ROW));
	int* cnt = P.cnt;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int M = P.M, MW = P.MW, G = gridDim.x;
	int ticket = 0;  // this CTA's start ticket: call index = ticket / G (cnt[500] only grows, by G per call)
	const bool fastw = M <= 8;  // every active expert is a single group: the weight producer schedules itself from the ids
	int fid0 = -1, fid1 = -1;
	if (fastw && warp == NCW) {
		if (2 * lane < 8 * M) fid0 = __ldg(P.ids + 2 * lane) - P.lo;
		if (2 * lane + 1 < 8 * M) fid1 = __ldg(P.ids + 2 * lane + 1) - P.lo;
	}
	constexpr int TKT = MODE == 1 ? 32 * (NCW + 1) : 0;  // mode 1: the ticket thread is warp 9 lane 0 (the consumers skip the role setup)
	constexpr int NSET = D2_NTH - 32 * (NCW + 1);  // mode 1: threads of the role setup (warps 9-11)
	if (tid == TKT) ticket = atomicAdd(P.cnt + 500, 1);
	int4 sia = make_int4(0, 0, 0, 0), sib = sia;  // mode 1: this scan thread's ids, loaded at entry (the loads overlap the setup)
	if (MODE == 1 && tid < M) { sia = __ldg((const int4*)(P.ids + tid * 8)); sib = __ldg((const int4*)(P.ids + tid * 8) + 1); }
	int pf_n = 0;  // mode 1: first-run tiles the weight producer issued before the tables barrier
	{
		const unsigned nline = (unsigned)M * (HD * 2 / 128);  // 128-B lines of x (M < 64: < 4096)
		for (unsigned l = blockIdx.x + (unsigned)G * tid; l < nline; l += (unsigned)G * D2_NTH)  // strided: no division at entry
			asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)P.x + (size_t)l * 128));
	}

	if (tid == 0) {
		for (int s = 0; s < NSTM; s++) { mbar_init(full + s, 1); mbar_init(empty + s, NCW); mbar_init(done + s, NCW); mbar_init(rfree + s, 1); }
		mbar_init(bfull, 1); mbar_init(bempty, NCW);
		if (MODE >= 1) mbar_init(tready, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	for (int i = tid; i < 32 * MW; i += D2_NTH) s_mask[i] = 0;
	__syncthreads();
	int cp = 0;  // this call's counter set (known to the weight producer warp only from the combine on)
	if (fastw && warp == NCW) {
		// ---- weight producer, M <= 8: schedule from the ids (same sections, groups and token order as the tables) ----
		uint32_t m = 0;
		if ((unsigned)fid0 < 32u) m |= 1u << fid0;
		if ((unsigned)fid1 < 32u) m |= 1u << fid1;
		const uint32_t act = __reduce_or_sync(0xffffffffu, m);
		const int NG = __popc(act), gA = (NG + 1) >> 1;
		const int infl_ = (MODE == 2 || NG == 2) ? 2 : NSTM;  // tight slack for the last w2 group (2 groups; dynamic tail): 2 in flight
		const bool fdyn = MODE == 2 && (NG - gA) * 256 >= G;  // as the scan decides it
		int* fr = (int*)(smem + 2048);  // [0..7] section bounds, [8..39] group -> expert (this warp only; s_tok needs < 128 B here)
		if (lane < 8) {
			const int k = lane >> 1;
			const unsigned Sk = (unsigned)((k & 1) ? NG - gA : gA) * (k < 2 ? 512u : 256u);
			fr[lane] = (fdyn && k == 3) ? 0 : (int)((Sk * (blockIdx.x + (lane & 1))) / (unsigned)G);
		}
		if (lane < NG) {
			uint32_t a = act;
			for (int q = 0; q < lane; q++) a &= a - 1;
			fr[8 + lane] = __ffs(a) - 1;
		}
		__syncwarp();
		D2Cur c; d2_first(c, fr, gA);
		uint32_t tmask = 0;
		if (c.k < 2) {  // first run is a w13 run: the tokens of its expert, in increasing order (as the token lists)
			const int e = fr[8 + d2_item(c, gA).g];
			uint32_t tb = 0;
			if (fid0 == e) tb |= 1u << ((2 * lane) >> 3);
			if (fid1 == e) tb |= 1u << ((2 * lane + 1) >> 3);
			tmask = __reduce_or_sync(0xffffffffu, tb);
		}
		if (lane == 0) {
			if (c.k < 2) {
				mbar_expect(bfull, __popc(tmask) * 8192);
				int jl = 0;
				for (uint32_t b = tmask; b; b &= b - 1, jl++) bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(__ffs(b) - 1) * HD, 8192, bfull);
			}
			int s = 0; uint32_t par = 0;
			int nrun = 0, lastg = -1, lastph = -1;
			for (; c.k < 4; d2_next(c, fr, gA)) {
				const D2Item it = d2_item(c, gA);
				if (MODE == 2 && (it.g != lastg || it.ph != lastph)) { lastg = it.g; lastph = it.ph; nrun++; }
				const int e = fr[8 + it.g];
				INFL_WAIT(); mbar_wait(rfree + s, par ^ 1);
				mbar_expect(full + s, TILE);
				bulk_w(ring + s * TILE, (it.ph ? P.w2p : P.w13p) + ((size_t)(e) * (it.ph ? 256 : 512) + it.r) * TILE, TILE, full + s);
				if (++s == NSTM) { s = 0; par ^= 1; }
			}
			if (fdyn) {
				// ---- mode 2 dynamic tail: the w2 tiles of groups B one at a time (consecutive grabs mostly share a group) ----
				mbar_wait(tready, 0);  // shared tables and the counter-set pick are complete
				const int cpw = s_misc[13] * 240, T0 = gA * 256, NT = (NG - gA) * 256;
				int* s_meta = (int*)(smem + 2928);
				int v = atomicAdd(cnt + cpw + 230, 1), curg = -1;
				while (v < NT) {
					const int vn = atomicAdd(cnt + cpw + 230, 1);  // the next grab is in flight while this tile is issued
					const int t0 = T0 + v, g2 = t0 >> 8, r = t0 & 255, e = s_ge[g2];
					if (g2 != curg) {  // new run: stage the group's inter rows once its w13 tiles are done everywhere
						curg = g2;
						const int p = s_gp[g2], tp = min(8, s_cnt[e] - 8 * p);
						while (!mbar_try(bempty, (nrun & 1) ^ 1)) __nanosleep(32);
						while (ld_acq(cnt + cpw + g2) < 512) __nanosleep(64);
						asm volatile("fence.proxy.async.global;" ::: "memory");
						mbar_expect(bfull, tp * 8192);
						const int route0 = s_off[e] + 8 * p;
						for (int jl = 0; jl < tp; jl++) bulk_g2s(stg + jl * D2_ROW, P.inter + (size_t)(route0 + jl) * HD, 8192, bfull);
						nrun++;
					}
					INFL_WAIT(); mbar_wait(rfree + s, par ^ 1);
					s_meta[s] = g2 | (r << 8) | (1 << 16);  // group, tile, one tile left in its chunk
					mbar_expect(full + s, TILE);
					bulk_w(ring + s * TILE, P.w2p + ((size_t)(e) * 256 + r) * TILE, TILE, full + s);
					if (++s == NSTM) { s = 0; par ^= 1; }
					v = vn;
				}
				for (int q = 0; q < 2; q++) {  // two end marks, one for each epilogue warp
					mbar_wait(rfree + s, par ^ 1);
					s_meta[s] = -1;
					mbar_arrive(full + s);
					if (++s == NSTM) { s = 0; par ^= 1; }
				}
			}
		}
	} else {
	for (int t = tid; t < M; t += D2_NTH) {
		const int4 a = MODE == 1 ? sia : __ldg((const int4*)(P.ids + t * 8)), b = MODE == 1 ? sib : __ldg((const int4*)(P.ids + t * 8) + 1);
		const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
		for (int s = 0; s < 8; s++) {
			const unsigned e = (unsigned)(v[s] - P.lo);
			if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
		}
	}
	if (fastw) asm volatile("bar.sync 1, %0;" :: "n"(D2_NTH - 32) : "memory"); else __syncthreads();
	if (warp == 0) {
		int c = 0;
		for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
		const int ps = (c + 7) >> 3;
		int off = c, gb = ps;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int o = __shfl_up_sync(0xffffffffu, off, d), a1 = __shfl_up_sync(0xffffffffu, gb, d);
			if (lane >= d) { off += o; gb += a1; }
		}
		s_cnt[lane] = c; s_off[lane] = off - c;
		((uint16_t*)(smem + 2864))[lane] = (uint16_t)(gb - ps);  // first group of this expert
		for (int p = 0; p < ps; p++) { s_ge[gb - ps + p] = lane; s_gp[gb - ps + p] = p; }
		const int NG = __shfl_sync(0xffffffffu, gb, 31), NR = __shfl_sync(0xffffffffu, off, 31);
		{
			const int gA = (NG + 1) >> 1;
			const bool dyn = (DYN && NG * 64 >= 3 * G) || (MODE == 2 && (NG - gA) * 256 >= G);  // mode 1: all w2 tiles; mode 2: w2 B
			if (lane == 0) { s_misc[0] = NG; s_misc[1] = gA; s_misc[2] = NR; s_misc[3] = 0; s_misc[12] = dyn; }
			// the 8 section bounds of this CTA, one division per lane (was 8 dependent divisions on lane 0)
			if (lane < 8) {
				const int k = lane >> 1;
				const unsigned Sk = (unsigned)((k & 1) ? NG - gA : gA) * (k < 2 ? 512u : 256u);
				s_misc[4 + lane] = (dyn && (DYN ? k >= 2 : k == 3)) ? 0 : (int)((Sk * (blockIdx.x + (lane & 1))) / (unsigned)G);
			}
		}
	}
	if (MODE == 1 && warp == NCW) {
		// ---- mode 1 fast start: the first run from the scan masks (as warp 0 numbers the groups), issued before the tables ----
		int c = 0;
		for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
		const int ps = (c + 7) >> 3;  // passes of expert lane: 0..8
		const uint32_t le = 0xffffffffu >> (31 - lane);
		const uint32_t q0 = __ballot_sync(0xffffffffu, ps & 1), q1 = __ballot_sync(0xffffffffu, ps & 2);
		const uint32_t q2 = __ballot_sync(0xffffffffu, ps & 4), q3 = __ballot_sync(0xffffffffu, ps & 8);
		const int incl = __popc(q0 & le) + 2 * __popc(q1 & le) + 4 * __popc(q2 & le) + 8 * __popc(q3 & le);  // groups of experts <= lane
		const int NG = __popc(q0) + 2 * __popc(q1) + 4 * __popc(q2) + 8 * __popc(q3);
		const unsigned S0 = (unsigned)((NG + 1) >> 1) * 512u;  // section 0: w13 tiles of groups A
		const int i0 = (int)((S0 * blockIdx.x) / (unsigned)G), i1 = (int)((S0 * (blockIdx.x + 1)) / (unsigned)G);
		if (i0 < i1) {  // always when NG > 0 (at least 512 / G tiles per CTA)
			const int g0 = i0 >> 9;
			const int e0 = __ffs(__ballot_sync(0xffffffffu, incl > g0)) - 1;
			const int p0 = g0 - __shfl_sync(0xffffffffu, incl - ps, e0);
			const int tp = min(8, __shfl_sync(0xffffffffu, c, e0) - 8 * p0);
			const int nf = min(NSTM, min(i1, (g0 + 1) << 9) - i0);  // tiles of the first run that fit the ring
			if (lane == 0) {
				const uint8_t* wb = P.w13p + ((size_t)(e0) * 512 + (i0 & 511)) * TILE;
				mbar_expect(full, TILE);
				bulk_w(ring, wb, TILE, full);  // the first weight tile before the token rows: its latency is the longer one
				mbar_expect(bfull, tp * 8192);
				int rk = 8 * p0, jl = 0;
				for (int wd = 0; wd < MW && jl < tp; wd++) {
					uint32_t bits = s_mask[e0 * MW + wd];
					const int pc = __popc(bits);
					if (rk >= pc) { rk -= pc; continue; }
					for (int q = 0; q < rk; q++) bits &= bits - 1;
					rk = 0;
					while (bits && jl < tp) {
						const int bb = __ffs(bits) - 1; bits &= bits - 1;
						bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(32 * wd + bb) * HD, 8192, bfull);
						jl++;
					}
				}
				for (int q = 1; q < nf; q++) {  // fresh slots: their rfree waits pass at once
					mbar_expect(full + q, TILE);
					bulk_w(ring + q * TILE, wb + (size_t)q * TILE, TILE, full + q);
				}
			}
			pf_n = nf;
		}
	}
	if (fastw) asm volatile("bar.sync 1, %0;" :: "n"(D2_NTH - 32) : "memory"); else __syncthreads();
	if (warp == NCW) {
		// the weight producer starts right after the scan: it needs only the section ranges and the group -> expert table
		const int gA = s_misc[1];
		const int* rg = s_misc + 4;
		// ---- weight producer: tiles in sequence order, never waits on other CTAs ----
		if (lane == 0) {
			D2Cur c; d2_first(c, rg, gA);
			if (c.k < 2 && (MODE != 1 || pf_n == 0)) {  // first run is a w13 run: stage its token rows (from the expert's mask) before the weight burst
				const D2Item it0 = d2_item(c, gA);
				const int e = s_ge[it0.g], p = s_gp[it0.g];
				const int tp = min(8, s_cnt[e] - 8 * p);
				mbar_expect(bfull, tp * 8192);
				int rk = 8 * p, jl = 0;
				for (int wd = 0; wd < MW && jl < tp; wd++) {
					uint32_t bits = s_mask[e * MW + wd];
					const int pc = __popc(bits);
					if (rk >= pc) { rk -= pc; continue; }
					for (int q = 0; q < rk; q++) bits &= bits - 1;
					rk = 0;
					while (bits && jl < tp) {
						const int b = __ffs(bits) - 1; bits &= bits - 1;
						bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(32 * wd + b) * HD, 8192, bfull);
						jl++;
					}
				}
			}
			int s = 0; uint32_t par = 0;
			int nrun = 0, lastg = -1, lastph = -1;  // runs (staging uses) of the static part, as the consumers count them
			for (; c.k < 4; d2_next(c, rg, gA)) {
				const D2Item it = d2_item(c, gA);
				if (DYN && (it.g != lastg || it.ph != lastph)) { lastg = it.g; lastph = it.ph; nrun++; }
				if (MODE == 1 && pf_n > 0) { pf_n--; if (++s == NSTM) { s = 0; par ^= 1; } continue; }  // issued by the fast start
				const int e = s_ge[it.g];
				mbar_wait(rfree + s, par ^ 1);  // the epilogue has read this slot's last partials: every consumer is done with it
				mbar_expect(full + s, TILE);
				bulk_w(ring + s * TILE, (it.ph ? P.w2p : P.w13p) + ((size_t)(e) * (it.ph ? 256 : 512) + it.r) * TILE, TILE, full + s);
				if (++s == NSTM) { s = 0; par ^= 1; }
			}
			if (DYN && s_misc[12]) {
				// ---- dynamic w2 tail: 4-tile chunks of one group, w2 A groups first ----
				mbar_wait(tready, 0);  // the counter-set pick (s_misc[13]) is published with the tables-ready barrier
				// tiles [0, T - TL) in 4-tile chunks, the last TL (about 2 per CTA) one by one: the end granularity is one tile
				const int cpw = s_misc[13] * 240, T = s_misc[0] * 256;
				const int TL = min(2 * G, T / 2) & ~3, NB4 = (T - TL) >> 2, NCH = NB4 + TL;
				int* s_meta = (int*)(smem + 2928);
				int v = atomicAdd(cnt + cpw + 230, 1), curg = -1;
				while (v < NCH) {
					const int vn = atomicAdd(cnt + cpw + 230, 1);  // the next grab is in flight while this chunk is issued
					const int t0 = v < NB4 ? 4 * v : (T - TL) + (v - NB4), csz = v < NB4 ? 4 : 1;
					const int g = t0 >> 8, r0 = t0 & 255, e = s_ge[g];
					if (g != curg) {  // new run: stage the group's inter rows once its w13 tiles are done everywhere
						curg = g;
						const int p = s_gp[g], tp = min(8, s_cnt[e] - 8 * p);
						while (!mbar_try(bempty, (nrun & 1) ^ 1)) __nanosleep(32);
						while (ld_acq(cnt + cpw + g) < 512) __nanosleep(64);
						asm volatile("fence.proxy.async.global;" ::: "memory");
						mbar_expect(bfull, tp * 8192);
						const int route0 = s_off[e] + 8 * p;
						for (int jl = 0; jl < tp; jl++) bulk_g2s(stg + jl * D2_ROW, P.inter + (size_t)(route0 + jl) * HD, 8192, bfull);
						nrun++;
					}
					for (int r = r0; r < r0 + csz; r++) {
						mbar_wait(rfree + s, par ^ 1);
						s_meta[s] = g | (r << 8) | ((r0 + csz - r) << 16);  // group, tile, tiles left in the chunk (consumers: after full[s], epilogue: after done[s])
						mbar_expect(full + s, TILE);
						bulk_w(ring + s * TILE, P.w2p + ((size_t)(e) * 256 + r) * TILE, TILE, full + s);
						if (++s == NSTM) { s = 0; par ^= 1; }
					}
					v = vn;
				}
				for (int q = 0; q < 2; q++) {  // two end marks, one for each epilogue warp
					mbar_wait(rfree + s, par ^ 1);
					s_meta[s] = -1;
					mbar_arrive(full + s);
					if (++s == NSTM) { s = 0; par ^= 1; }
				}
			}
		}
	} else {
	if (MODE != 1 || warp > NCW) {  // mode 1: the consumers go straight to their loop (they need only the tables)
	{
		const int ti = MODE == 1 ? tid - 32 * (NCW + 1) : (tid < 32 * NCW ? tid : tid - 32);  // threads without the weight producer warp
		for (int i = ti; i < 32 * MW; i += (MODE == 1 ? NSET : D2_NTH - 32)) {
			const int e = i / MW, w = i - e * MW;
			uint32_t bits = s_mask[i];
			if (!bits) continue;
			int base = s_off[e];
			for (int u = 0; u < w; u++) base += __popc(s_mask[e * MW + u]);
			s_pre[i] = base;
			while (bits) { const int b = __ffs(bits) - 1; s_tok[base++] = (uint16_t)(32 * w + b); bits &= bits - 1; }
		}
	}
	if (tid == TKT) { s_misc[13] = (ticket / G) & 1; *(int*)(smem + 160) = ticket / G + 1; }  // smem + 160: the call tag
	asm volatile("bar.sync 1, %0;" :: "n"(MODE == 1 ? NSET : D2_NTH - 32) : "memory");
	if (MODE >= 1 && tid == TKT) mbar_arrive(tready);
	cp = s_misc[13] * 240;  // this call's counter set: [cp + g] w13 tiles of group g, [cp + 120 + g] w2 tiles
	if (blockIdx.x == 0)  // the other set, for the next call (not the producer warp)
		for (int i = MODE == 1 ? tid - 32 * (NCW + 1) : tid; i < 240; i += (MODE == 1 ? NSET : D2_NTH)) cnt[240 - cp + i] = 0;
	}
	const int gA = s_misc[1];
	const int* rg = s_misc + 4;

	if (warp == NCW + 2) {
		// ---- activation producer: one staging per run (group, phase); w2 runs wait for the group's w13 tiles here ----
		if (lane == 0) {
			D2Cur c; d2_first(c, rg, gA);
			int curG = -1, curPh = -1, n = 0;
			for (; c.k < 4; d2_next(c, rg, gA)) {
				const D2Item it = d2_item(c, gA);
				if (it.g == curG && it.ph == curPh) continue;
				curG = it.g; curPh = it.ph;
				if (n == 0 && c.k < 2) { n++; continue; }  // staged by the weight producer before its first tile
				const int e = s_ge[it.g], p = s_gp[it.g];
				const int tp = min(8, s_cnt[e] - 8 * p);
				while (!mbar_try(bempty, (n & 1) ^ 1)) __nanosleep(32);
				if (it.ph == 1) {
					while (ld_acq(cnt + cp + it.g) < 512) __nanosleep(64);
					asm volatile("fence.proxy.async.global;" ::: "memory");
				}
				mbar_expect(bfull, tp * 8192);
				const int route0 = s_off[e] + 8 * p;
				for (int jl = 0; jl < tp; jl++) {
					const __nv_bfloat16* src = it.ph ? P.inter + (size_t)(route0 + jl) * HD : P.x + (size_t)s_tok[route0 + jl] * HD;
					bulk_g2s(stg + jl * D2_ROW, src, 8192, bfull);
				}
				n++;
			}
		}
	} else if (warp < NCW) {
		// ---- consumers ----
		const int w = warp, g = lane >> 2, t = lane & 3;
		uint32_t B[1][8][4][2];
		int curG = -1, curPh = -1, n = 0, s = 0;
		uint32_t par = 0;
		bool rdy = false;
		if constexpr (MODE == 2) {
		D2Cur c; d2_first(c, rg, gA);
		const bool dynm = s_misc[12] != 0;
		const int* s_meta = (const int*)(smem + 2928);
		int ends = 0;
		for (;;) {
			int ig, iph;
			if (c.k < 4) {  // static sections
				const D2Item it = d2_item(c, gA);
				ig = it.g; iph = it.ph;
				d2_next(c, rg, gA);
			} else {  // dynamic tail: tiles as the weight producer grabbed them (slot tags), until two end marks
				if (!dynm || ends == 2) break;
				if (!rdy) mbar_wait(full + s, par);
				rdy = true;
				const int mv = s_meta[s];
				if (mv < 0) {  // end mark: hand it to this slot's epilogue warp
					__syncwarp();
					if (lane == 0) mbar_arrive(done + s);
					ends++;
					rdy = false;
					if (++s == NSTM) { s = 0; par ^= 1; }
					continue;
				}
				ig = mv & 255; iph = 1;
			}
			if (ig != curG || iph != curPh) {
				curG = ig; curPh = iph;
				const int e = s_ge[ig], p = s_gp[ig];
				const int tp = min(8, s_cnt[e] - 8 * p);
				mbar_wait(bfull, n & 1);
				const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
				const bool valid = g < tp;
#pragma unroll
				for (int kk = 0; kk < 8; kk++) {
					uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
					if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
					B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
					B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
					B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
					B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
				}
				uint32_t dep = 0;
#pragma unroll
				for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
				asm volatile("" :: "r"(dep) : "memory");  // staging read before its release
				__syncwarp();
				if (lane == 0) mbar_arrive(bempty);
				n++;
			}
			if (!rdy) mbar_wait(full + s, par);  // also implies the slot's partial set is free (the producer waited for rfree)
			const int sn = s + 1 == NSTM ? 0 : s + 1;
			rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);  // next slot, tested while this tile computes
			float acc[1][4];
			tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
			red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
			__syncwarp();
			if (lane == 0) mbar_arrive(done + s);
			if (++s == NSTM) { s = 0; par ^= 1; }
		}
		} else {
		D2Cur c; d2_first(c, rg, gA);
		for (; c.k < 4; d2_next(c, rg, gA)) {
			const D2Item it = d2_item(c, gA);
			if (it.g != curG || it.ph != curPh) {
				curG = it.g; curPh = it.ph;
				const int e = s_ge[it.g], p = s_gp[it.g];
				const int tp = min(8, s_cnt[e] - 8 * p);
				mbar_wait(bfull, n & 1);
				const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
				const bool valid = g < tp;
#pragma unroll
				for (int kk = 0; kk < 8; kk++) {
					uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
					if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
					B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
					B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
					B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
					B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
				}
				uint32_t dep = 0;
#pragma unroll
				for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
				asm volatile("" :: "r"(dep) : "memory");  // staging read before its release
				__syncwarp();
				if (lane == 0) mbar_arrive(bempty);
				n++;
			}
			if (!rdy) mbar_wait(full + s, par);  // also implies the slot's partial set is free (the producer waited for rfree)
			const int sn = s + 1 == NSTM ? 0 : s + 1;
			rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);  // next slot, tested while this tile computes
			float acc[1][4];
			tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
			red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
			__syncwarp();
			if (lane == 0) mbar_arrive(done + s);
			if (++s == NSTM) { s = 0; par ^= 1; }
		}
		if (DYN && s_misc[12]) {
			// ---- dynamic w2 tail: tiles as the weight producer grabbed them (slot metadata), until two end marks ----
			const int* s_meta = (const int*)(smem + 2928);
			for (int ends = 0; ends < 2;) {
				if (!rdy) mbar_wait(full + s, par);
				const int mv = s_meta[s];
				if (mv < 0) {  // end mark: hand it to this slot's epilogue warp
					__syncwarp();
					if (lane == 0) mbar_arrive(done + s);
					ends++;
					rdy = false;
					if (++s == NSTM) { s = 0; par ^= 1; }
					continue;
				}
				const int g2 = mv & 255;
				if (g2 != curG || curPh != 1) {
					curG = g2; curPh = 1;
					const int e = s_ge[g2], p = s_gp[g2];
					const int tp = min(8, s_cnt[e] - 8 * p);
					mbar_wait(bfull, n & 1);
					const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
					const bool valid = g < tp;
#pragma unroll
					for (int kk = 0; kk < 8; kk++) {
						uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
						if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
						B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
						B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
						B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
						B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
					}
					uint32_t dep = 0;
#pragma unroll
					for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
					asm volatile("" :: "r"(dep) : "memory");  // staging read before its release
					__syncwarp();
					if (lane == 0) mbar_arrive(bempty);
					n++;
				}
				const int sn = s + 1 == NSTM ? 0 : s + 1;
				rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);
				float acc[1][4];
				tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
				red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
				__syncwarp();
				if (lane == 0) mbar_arrive(done + s);
				if (++s == NSTM) { s = 0; par ^= 1; }
			}
		}
		}
	} else {
		// ---- epilogue warps: item idx goes to warp idx % D2_NEPI (slot idx % 4 has a single owner) ----
		const int ei = warp == NCW + 1 ? 0 : warp - (NCW + 2);
		const int g = lane >> 2, t = lane & 3;
		int pend = 0, idx = 0;
		const uint32_t lltag = *(const int*)(smem + 160);
		// The 8 consumer partials of ring slot es -> this lane's 4 sums; the slot's partial set is then free.
		auto reduce_slot = [&](int es, float* cv) {
			cv[0] = cv[1] = cv[2] = cv[3] = 0.f;
#pragma unroll
			for (int w = 0; w < NCW; w++) {
				const float4 v = red[(es * NCW + w) * 32 + lane];
				cv[0] += v.x; cv[1] += v.y; cv[2] += v.z; cv[3] += v.w;
			}
			asm volatile("" :: "f"(cv[0]), "f"(cv[1]), "f"(cv[2]), "f"(cv[3]) : "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(rfree + es);
		};
		// w2 tile r of a run (rows rbase .. + tp, norm weight x global scale w0 / w1): tagged z and sum-of-squares words.
		auto store_w2 = [&](const float* cv, int r, int tp, int rbase, float w0, float w1) {
			const int n0 = 16 * r + g, n1 = n0 + 8;
#pragma unroll
			for (int h = 0; h < 2; h++) {
				const int jl = 2 * t + h;
				const bool valid = jl < tp;
				const float z0 = cv[h] * w0, z1 = cv[2 + h] * w1;
				if (valid) { unsigned long long* zr = P.zl + (size_t)(rbase + jl) * HD; st_rlx64(zr + n0, llw(z0, lltag)); st_rlx64(zr + n1, llw(z1, lltag)); }
				float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
				sq += __shfl_xor_sync(0xffffffffu, sq, 4);
				sq += __shfl_xor_sync(0xffffffffu, sq, 8);
				sq += __shfl_xor_sync(0xffffffffu, sq, 16);
				if (g == 0 && valid) st_rlx64(P.ssl + (size_t)(rbase + jl) * 256 + r, llw(sq, lltag));
			}
		};
		D2Cur c; d2_first(c, rg, gA);
		for (; c.k < 4; d2_next(c, rg, gA), idx++) {
			if ((idx % D2_NEPI) != ei) continue;
			const int es = (int)((unsigned)idx % (unsigned)NSTM);
			const uint32_t epar = ((unsigned)idx / (unsigned)NSTM) & 1u;
			const D2Item it = d2_item(c, gA);
			const int e = s_ge[it.g], p = s_gp[it.g], r = it.r;
			const int tp = min(8, s_cnt[e] - 8 * p);
			const float gsc = __ldg((it.ph == 0 ? P.gs13 : P.gs2) + e) * 128.f;
			float nwa = 0.f, nwb = 0.f;
			if (it.ph == 1) { nwa = __ldg(P.nw1 + 16 * r + g); nwb = __ldg(P.nw1 + 16 * r + g + 8); }
			mbar_wait(done + es, epar);
			float cv[4];
			reduce_slot(es, cv);
			const int rbase = s_off[e] + 8 * p;
			if (it.ph == 0) {
#pragma unroll
				for (int h = 0; h < 2; h++) {
					const int jl = 2 * t + h;
					if (jl < tp) {
						const float gt = cv[h] * gsc, up = cv[2 + h] * gsc;
						P.inter[(size_t)(rbase + jl) * HD + 8 * r + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
					}
				}
				pend++;
				// publish this warp's w13 tiles of the run once it has no further item in it (items left in the run: rem)
				const int rem = min(c.en - c.i, (1 << c.sh) - c.r);
				if (rem <= D2_NEPI) { __syncwarp(); if (lane == 0) red_rel_add(cnt + cp + it.g, pend); pend = 0; }
			} else {
				store_w2(cv, r, tp, rbase, nwa * gsc, nwb * gsc);
			}
		}
		if (MODE >= 1 && s_misc[12]) {
			// ---- dynamic w2 tail: tile identity from the slot metadata; publish per chunk ----
			const int* s_meta = (const int*)(smem + 2928);
			for (;; idx++) {
				if ((idx % D2_NEPI) != ei) continue;
				const int es = (int)((unsigned)idx % (unsigned)NSTM);
				const uint32_t epar = ((unsigned)idx / (unsigned)NSTM) & 1u;
				mbar_wait(done + es, epar);
				const int mv = s_meta[es];
				if (mv < 0) break;
				const int g2 = mv & 255, r = (mv >> 8) & 255;
				float cv[4];
				reduce_slot(es, cv);
				const int e = s_ge[g2], p = s_gp[g2];
				const int tp = min(8, s_cnt[e] - 8 * p);
				const float gsc = __ldg(P.gs2 + e) * 128.f;
				const float nwa = __ldg(P.nw1 + 16 * r + g), nwb = __ldg(P.nw1 + 16 * r + g + 8);
				const int rbase = s_off[e] + 8 * p;
				store_w2(cv, r, tp, rbase, nwa * gsc, nwb * gsc);
			}
		}
	}
	}
	}
	// ---- combine: out[t] = sum_r g_r * z_r * rsqrt(ss_r / H + eps) from tagged words; token-blocked, 16 CTAs per token ----
	__syncthreads();
	{
		const uint32_t tag = *(const int*)(smem + 160);
		float* s_f = (float*)(smem + 192);  // [8] factor per slot of the token (0: not local)
		const int tk = (int)(((unsigned)blockIdx.x * (unsigned)M) / (unsigned)G);  // this CTA's token; >= 2 CTAs per token (M < 64)
		const int c0 = (tk * G + M - 1) / M, c1 = ((tk + 1) * G + M - 1) / M;
		const int nb = min(c1 - c0, 16), jb = blockIdx.x - c0;  // the first 16 CTAs of the token's range combine it
		if (jb >= nb) return;
		const int ca = ((HD * jb) / nb) & ~7, cb = jb == nb - 1 ? HD : ((HD * (jb + 1)) / nb) & ~7;
		const int4 ia = __ldg((const int4*)(P.ids + tk * 8)), ib = __ldg((const int4*)(P.ids + tk * 8) + 1);
		const int iv[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
		int rt[8];
		const int wd = tk >> 5;
		const uint32_t lowm = (1u << (tk & 31)) - 1u;
#pragma unroll
		for (int q = 0; q < 8; q++) {
			const unsigned e = (unsigned)(iv[q] - P.lo);
			rt[q] = e < 32u ? s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & lowm) : -1;
		}
		// column threads: the first column pair's z words of every local route, all loads in flight before the ss poll
		const int col0 = ca + 2 * tid;
		unsigned long long zw[8][2];
#pragma unroll
		for (int q = 0; q < 8; q++) {
			zw[q][0] = zw[q][1] = 0ull;
			if (rt[q] >= 0 && col0 < cb) ld_rlx64x2(P.zl + (size_t)rt[q] * HD + col0, zw[q][0], zw[q][1]);
		}
		if (warp < 8) {  // warp q: slot q's factor from the 256 tagged per-tile sums of squares of its route
			int rq = -1;
#pragma unroll
			for (int q = 0; q < 8; q++) if (q == warp) rq = rt[q];
			float f = 0.f;
			if (rq >= 0) {
				const unsigned long long* base = P.ssl + (size_t)rq * 256 + lane;
				float v[8];
				uint32_t need = 0xFFu;
				for (;;) {
					unsigned long long w[8];
#pragma unroll
					for (int i = 0; i < 8; i++) if (need & (1u << i)) w[i] = ld_rlx64(base + 32 * i);
#pragma unroll
					for (int i = 0; i < 8; i++)
						if ((need & (1u << i)) && (uint32_t)(w[i] >> 32) == tag) { v[i] = __uint_as_float((uint32_t)w[i]); need &= ~(1u << i); }
					if (__all_sync(0xffffffffu, need == 0)) break;
					__nanosleep(64);
				}
				float sm = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
				sm += __shfl_xor_sync(0xffffffffu, sm, 16);
				sm += __shfl_xor_sync(0xffffffffu, sm, 8);
				sm += __shfl_xor_sync(0xffffffffu, sm, 4);
				sm += __shfl_xor_sync(0xffffffffu, sm, 2);
				sm += __shfl_xor_sync(0xffffffffu, sm, 1);
				f = __ldg(P.tw + tk * 8 + warp) * rsqrtf(sm * (1.f / HD) + 1e-8f);
			}
			if (lane == 0) s_f[warp] = f;
		}
		// first pair: re-poll stale z words (usually none: a tile's z stores precede its sum-of-squares word)
		if (col0 < cb) {
#pragma unroll
			for (int q = 0; q < 8; q++) {
				if (rt[q] >= 0) {
					const unsigned long long* zp = P.zl + (size_t)rt[q] * HD + col0;
					while ((uint32_t)(zw[q][0] >> 32) != tag || (uint32_t)(zw[q][1] >> 32) != tag) { __nanosleep(64); ld_rlx64x2(zp, zw[q][0], zw[q][1]); }
				}
			}
		}
		__syncthreads();
		float fq[8];
#pragma unroll
		for (int q = 0; q < 8; q++) fq[q] = s_f[q];
		for (int col = col0; col < cb; col += 2 * D2_NTH) {
			if (col != col0) {  // later pairs (M > ~5): the words are final by now, still checked
#pragma unroll
				for (int q = 0; q < 8; q++) {
					zw[q][0] = zw[q][1] = 0ull;
					if (rt[q] >= 0) ld_rlx64x2(P.zl + (size_t)rt[q] * HD + col, zw[q][0], zw[q][1]);
				}
#pragma unroll
				for (int q = 0; q < 8; q++) {
					if (rt[q] >= 0) {
						const unsigned long long* zp = P.zl + (size_t)rt[q] * HD + col;
						while ((uint32_t)(zw[q][0] >> 32) != tag || (uint32_t)(zw[q][1] >> 32) != tag) { __nanosleep(64); ld_rlx64x2(zp, zw[q][0], zw[q][1]); }
					}
				}
			}
			float o0 = 0.f, o1 = 0.f;
#pragma unroll
			for (int q = 0; q < 8; q++)
				if (rt[q] >= 0) { o0 += fq[q] * __uint_as_float((uint32_t)zw[q][0]); o1 += fq[q] * __uint_as_float((uint32_t)zw[q][1]); }
			*(__nv_bfloat162*)(P.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(o0, o1);
		}
	}
}

static int g_nsm = 0;
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static void get_enc() {
	if (g_enc) return;
	cudaDriverEntryPointQueryResult q;
	void* fn = nullptr;
	cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
	TORCH_CHECK(fn && q == cudaDriverEntryPointSuccess, "moe: no cuTensorMapEncodeTiled");
	g_enc = (PFN_cuTensorMapEncodeTiled_v12000)fn;
}
static void mk_w(CUtensorMap* tm, void* base, uint64_t tiles, uint32_t boxx) {
	cuuint64_t dims[2] = {TILE / 8, tiles}; cuuint64_t strides[1] = {TILE}; cuuint32_t box[2] = {boxx, 16}; cuuint32_t es[2] = {1, 1};
	CUresult r = g_enc(tm, CU_TENSOR_MAP_DATA_TYPE_INT64, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
										 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "moe: weight tensor map failed ", (int)r);
}
// One launch: the GD kernel (per-CTA G / D roles) when th is a real token threshold (M >= 64), else the D2 kernel.
void moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13,
						 torch::Tensor gs2, torch::Tensor nw1, torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor cnt,
						 torch::Tensor out, int64_t lo, int64_t th, torch::Tensor xg, torch::Tensor cntg, torch::Tensor rt,
						 torch::Tensor zl, torch::Tensor ssl) {
	Prm p;
	p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
	p.w13p = w13p.data_ptr<uint8_t>(); p.w2p = w2p.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
	p.nw1 = nw1.data_ptr<float>(); p.inter = (__nv_bfloat16*)inter.data_ptr(); p.z = z.data_ptr<float>(); p.ss = ss.data_ptr<float>();
	p.cnt = cnt.data_ptr<int>(); p.out = (__nv_bfloat16*)out.data_ptr();
	p.zl = (unsigned long long*)zl.data_ptr(); p.ssl = (unsigned long long*)ssl.data_ptr();
	p.M = (int)x.size(0); p.lo = (int)lo; p.MW = (p.M + 31) / 32; p.m20 = 1u << 20; p.TH = (int)th;
	if (!g_nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev); }
	auto st = at::cuda::getCurrentCUDAStream();
	if (th < 1000000) {  // per-CTA roles: G (experts with more than th tokens) and D
		get_enc();
		GDPrm q;
		q.d = p;
		q.g.x = p.x; q.g.ids = p.ids; q.g.gs13 = p.gs13; q.g.gs2 = p.gs2; q.g.nw1 = p.nw1;
		q.g.xg = (__nv_bfloat16*)xg.data_ptr(); q.g.gin = (__nv_bfloat16*)xg.data_ptr() + (size_t)(xg.size(0) / 2) * HD; q.g.z = p.z; q.g.ss = p.ss;
		q.g.cnt = cntg.data_ptr<int>(); q.g.M = p.M; q.g.lo = p.lo; q.g.MW = p.MW; q.g.TH = p.TH;
		q.rt = rt.data_ptr<int>(); q.cnt = cntg.data_ptr<int>();
		GMaps maps;
		const uint64_t E = w13p.size(0);
		mk_w(&maps.w13c, w13p.data_ptr(), E * 512, 256); mk_w(&maps.w13s, w13p.data_ptr(), E * 512, SCW / 8);
		mk_w(&maps.w2c, w2p.data_ptr(), E * 256, 256); mk_w(&maps.w2s, w2p.data_ptr(), E * 256, SCW / 8);
		const size_t dsm = GD_TOK + ((16 * p.M + 15) / 16) * 16;
		const size_t gdsm = dsm > (size_t)(G_SSQ + 256) ? dsm : (size_t)(G_SSQ + 256);
		TORCH_CHECK(gdsm <= 232448 && 2 * 32 * p.MW * 4 <= G_NWS * G_WST, "moe: M too large for smem (GD)");
		cudaFuncSetAttribute(gd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
		gd_kernel<<<g_nsm, GD_NTH, gdsm, st>>>(q, maps);
		const cudaError_t err = cudaGetLastError();
		TORCH_CHECK(err == cudaSuccess, "moe gd launch failed: ", cudaGetErrorString(err));
		return;
	}
	TORCH_CHECK(p.M < 64, "moe: D2 path needs M < 64");
	if (p.M > 8) {  // dynamic w2 tail possible (decided per call from the routing); M <= 8: the static kernel
		cudaFuncSetAttribute(d2_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M1));
		d2_kernel<1><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M1), st>>>(p);
	} else if (p.M >= 4) {  // 4 <= M <= 8: the w2 B section goes out dynamically
		cudaFuncSetAttribute(d2_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M2));
		d2_kernel<2><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M2), st>>>(p);
	} else {  // M <= 3: the static kernel (too few w2 B tiles per CTA to balance)
		cudaFuncSetAttribute(d2_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M0));
		d2_kernel<0><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M0), st>>>(p);
	}
	const cudaError_t err = cudaGetLastError();
	TORCH_CHECK(err == cudaSuccess, "moe d2 launch failed: ", cudaGetErrorString(err));
}
