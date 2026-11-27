// Prefill attention of the Muse Spark full-attention layers on Hopper (SM90a): FP8 E4M3 queries and KV cache, page size 1,
// 16 query / 2 kv heads per rank, head dim 64, causal. It returns what FA3 (flash_attn_with_kvcache, one split) returns for
// these calls, with FA3's grid, block order and operations: 192-row tiles (24 tokens x 8 heads, PackGQA) over 160-key blocks
// aligned at key 0, newest block first. Per block: S = Q.K^T (two k32 E4M3 wgmmas into FP32), causal mask (-inf), block
// row max joined with the running max m, row sum and O scaled by exp2((m_old - m) * sl2), P = exp2(s * sl2 - fma(m, sl2,
// -8)) added to the thread's row sum in column order, P rounded to nearest E4M3 in FA3's register order, O += P.V (five k32
// E4M3 wgmmas into FP32). At the end the row sums are added over the quad (xor 2, 1) and O * (1 / sum) is rounded to BF16.
// FA3's compiler fuses row_sum *= scale with the block's first row-sum add into one FFMA; so does this kernel. K and V^T
// come from blocks gathered from the paged cache (kv_blocks_kernel); scalings by exp2(0) = 1 (no row max of a warp moved)
// are skipped. Window (FA3 local): blocks start at n_offset = max(0, cached keys + 24 m - win); block 0 masks keys left of it.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define NCW 3                // consumer warpgroups of 64 rows
#define TOK 24               // tokens per CTA
#define BN 160               // keys per block
#define BLK (BN * 64)        // bytes of a K block [160][64] and of a V^T block [5 k32 chunks][64 dims][32 keys]
#define STAGES 6
#define Q_OFF (STAGES * 2 * BLK)
#define BAR_OFF (Q_OFF + NCW * 4096)
#define SMEM_BYTES (BAR_OFF + 2048)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
	asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
							 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(smem_u32(dst)), "l"(src), "n"(BLK), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id) { asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id) { asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {  // round to nearest, a in the low byte
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
// K-major smem descriptors: 64-B rows, 64B swizzle (Q, K) and 32-B rows, 32B swizzle (V^T chunks)
__device__ __forceinline__ uint64_t desc(uint32_t a, uint32_t sbo, uint64_t mode) {
	return (uint64_t)((a & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(sbo >> 4) << 32) | (mode << 62);
}

#define F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define F16(i) F4(i), F4(i + 4), F4(i + 8), F4(i + 12)
// S(64x160, f32) (+)= Q(64x32 e4m3, smem) . K(32x160 e4m3, smem)
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 {"
			"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
			"%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,"
			"%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,"
			"%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
			"}, %80, %81, p, 1, 1;\n}\n"
			: F16(0), F16(16), F16(32), F16(48), F16(64)
			: "l"(da), "l"(db), "r"(scale_d));
}
// O(64x64, f32) += P(64x32 e4m3, registers) . V^T chunk (32x64 e4m3, smem)
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t db) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
			"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
			: F16(0), F16(16)
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

struct Args {
	const uint8_t* q;    // [T][16][64]
	uint8_t *kb, *vb, *kz, *vz;  // gathered K, V^T (Var)
	const int* cu_q;     // [B + 1]
	const int* seq;      // [B] keys per request (cached + new)
	__nv_bfloat16* out;  // [T][16][64]
	int batch, spad, win, stot;  // win: FA3 window_size_left (0: none)
	float sl2;
};

// Keys o.. of request b, kv head h at slots rs.. (len) of K array k (64B-swizzled rows) and V^T array v (32B swizzle, sigma
// order). n_offset = P - win + 24 m: range v < 4 (from P - win + 8 v) holds m's blocks for v = 3 m % 4; range 4: from key 0.
struct Var { int o; long long rs; int len; uint8_t *k, *v; };
__device__ __forceinline__ Var var(const Args& a, int b, int h, int v) {
	const int L = a.cu_q[b + 1] - a.cu_q[b], P = a.seq[b] - L, wz = (a.win + 183) / 160 * 160;
	if (!a.win) return {0, (2LL * b + h) * a.spad, a.seq[b], a.kb, a.vb};
	if (v == 4) return {0, (long long)(h * a.batch + b) * wz, P < a.win ? wz : 0, a.kz, a.vz};
	return {P - a.win + 8 * v, (long long)h * a.stot + a.cu_q[b] + (long long)b * (wz + 160), L + wz, v ? nullptr : a.kb,
					a.vb + (long long)v * 2 * a.stot * 64};
}

// Thread layout of the S accumulator: S[4 nt + e] = (row lo, column 8 nt + 2 t4 + e), S[4 nt + 2 + e] = (row hi, same
// column); rows lo / hi = (token i_lo / i_lo + 1, head g). The P fragment of k32 step c holds, at k = 4 t4 + j, the key
// sigma(4 t4 + j) of the step (2 t4, 2 t4 + 1, 8 + 2 t4, 9 + 2 t4), as FA3's permute_Cregs_fp8 does; V^T matches.
__global__ void __launch_bounds__(128 * (NCW + 1), 1) attn_kernel(const Args args) {
	extern __shared__ uint8_t smem_raw[];
	uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
	uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_OFF);
	uint64_t* empty = full + STAGES;
	const int tid = threadIdx.x, wg = tid >> 7, h = blockIdx.x & 1;
	// CTA pair -> (request b, 24-token m-block): requests in order, a request's m-blocks newest (longest) first
	int b = 0, i = blockIdx.x >> 1, q0, L;
	for (;; ++b) {
		if (b == args.batch) return;  // the grid is an upper bound
		q0 = args.cu_q[b];
		L = args.cu_q[b + 1] - q0;
		if (i < (L + TOK - 1) / TOK) break;
		i -= (L + TOK - 1) / TOK;
	}
	const int mb = (L + TOK - 1) / TOK - 1 - i, SK = args.seq[b], P = SK - L, win = args.win;
	const int noff = win ? max(0, P + TOK * mb - win) : 0, R = P - noff;  // FA3 n_offset; R: key of token 0, from n_offset
	const int nmax = min((SK - noff + BN - 1) / BN, (TOK * (mb + 1) + R + BN - 1) / BN);  // FA3 n_block_max; blocks nmax-1 .. 0
	if (tid == 0) {
		for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if (wg == 0) {  // producer: one thread bulk-copies the K and V^T blocks into a ring
		asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
		if (tid == 0) {
			const int z = win && P + TOK * mb < win;
			const Var kv = var(args, b, h, 4 * z), vv = var(args, b, h, z ? 4 : 3 * mb & 3);
			const uint8_t *kp = kv.k + (kv.rs + noff - kv.o) * 64, *vp = vv.v + (vv.rs + noff - vv.o) * 64;
			for (int n = nmax - 1, st = 0, ph = 0; n >= 0; --n) {
				mbar_wait(&empty[st], ph ^ 1);
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&full[st])), "n"(2 * BLK) : "memory");
				bulk_g2s(smem + st * 2 * BLK, kp + (long long)n * BLK, &full[st]);
				bulk_g2s(smem + st * 2 * BLK + BLK, vp + (long long)n * BLK, &full[st]);
				if (++st == STAGES) { st = 0; ph ^= 1; }
			}
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
	const int cw = wg - 1, ctid = tid & 127, lane = ctid & 31, g = lane >> 2, t4 = lane & 3;
	uint8_t* qs = smem + Q_OFF + cw * 4096;
	{  // the warpgroup's 64 Q rows (row r = token 8 cw + r / 8, head 8 h + r % 8), 64B swizzle, zeros past the last token
		const int r = ctid >> 1, hf = ctid & 1, tok = TOK * mb + 8 * cw + (r >> 3);
		uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = v0;
		if (tok < L) {
			const uint4* src = reinterpret_cast<const uint4*>(args.q + ((long long)(q0 + tok) * 16 + 8 * h + (r & 7)) * 64 + hf * 32);
			v0 = src[0];
			v1 = src[1];
		}
		*reinterpret_cast<uint4*>(qs + r * 64 + (((2 * hf) ^ ((r >> 1) & 3)) << 4)) = v0;
		*reinterpret_cast<uint4*>(qs + r * 64 + (((2 * hf + 1) ^ ((r >> 1) & 3)) << 4)) = v1;
	}
	asm volatile("fence.proxy.async.shared::cta;\nbar.sync %0, 128;" :: "r"(4 + cw) : "memory");
	const float sl2 = args.sl2;
	// row lo sees keys lim_lo - win (window) .. lim_lo from n_offset, row hi + 1
	const int i_lo = TOK * mb + 8 * cw + 2 * (ctid >> 5), lim_lo = R + i_lo;
	const int mask_from = (R + TOK * mb + 8 * cw + 1) / BN;  // blocks >= this one have keys past a row's limit
	const uint64_t dq = desc(smem_u32(qs), 512, 2), dk = desc(smem_u32(smem), 512, 2), dv = desc(smem_u32(smem) + BLK, 256, 3);
	float O[32], S[80];
#pragma unroll
	for (int k = 0; k < 32; ++k) O[k] = 0.f;
	uint32_t PA[5][4];
	float mx_lo = -INFINITY, mx_hi = -INFINITY, l_lo = 0.f, l_hi = 0.f, sc_lo = 1.f, sc_hi = 1.f;
	bool moved = false;
#define SOFF(X) ((uint64_t)((X) * (2 * BLK >> 4)))
#define QK(X) { wg_fence(); wgmma_qk(S, dq, dk + SOFF(X), 0); wgmma_qk(S, dq + 2, dk + SOFF(X) + 2, 1); wg_commit(); }
#define PV(X) { _Pragma("unroll") for (int c = 0; c < 5; ++c) wgmma_pv(O, PA[c], dv + SOFF(X) + c * 128); wg_commit(); }
	auto mask = [&](int n) {  // FA3 causal / local mask: -inf past the row's last key and before its window
		const int lo = lim_lo - n * BN - 2 * t4, ll = win ? lo - win : -BN;
#pragma unroll
		for (int k = 0; k < 40; ++k) {
			const int c = 8 * (k >> 1) + (k & 1);
			if (c > lo || c < ll) S[4 * (k >> 1) + (k & 1)] = -INFINITY;
			if (c > lo + 1 || c < ll + 1) S[4 * (k >> 1) + 2 + (k & 1)] = -INFINITY;
		}
	};
	// FA3 max_get_scale + online_softmax: running max, scaled row sums, P in place, row sums in column order
	auto softmax = [&](bool first) {
		float a0 = fmaxf(S[0], S[1]), a1 = fmaxf(S[4], S[5]), b0 = fmaxf(S[2], S[3]), b1 = fmaxf(S[6], S[7]);
#pragma unroll
		for (int nt = 2; nt < 20; nt += 2) {
			a0 = fmaxf(a0, fmaxf(S[4 * nt], S[4 * nt + 1])); a1 = fmaxf(a1, fmaxf(S[4 * nt + 4], S[4 * nt + 5]));
			b0 = fmaxf(b0, fmaxf(S[4 * nt + 2], S[4 * nt + 3])); b1 = fmaxf(b1, fmaxf(S[4 * nt + 6], S[4 * nt + 7]));
		}
		float tl = fmaxf(a0, a1), th = fmaxf(b0, b1);
		tl = fmaxf(tl, __shfl_xor_sync(~0u, tl, 2)); tl = fmaxf(tl, __shfl_xor_sync(~0u, tl, 1));
		th = fmaxf(th, __shfl_xor_sync(~0u, th, 2)); th = fmaxf(th, __shfl_xor_sync(~0u, th, 1));
		const float nl = fmaxf(mx_lo, tl), nh = fmaxf(mx_hi, th);
		moved = !first && __any_sync(~0u, nl != mx_lo || nh != mx_hi);
		if (moved) {
			sc_lo = ex2((mx_lo - (nl == -INFINITY ? 0.f : nl)) * sl2);
			sc_hi = ex2((mx_hi - (nh == -INFINITY ? 0.f : nh)) * sl2);
		}
		mx_lo = nl; mx_hi = nh;
		const float ms_lo = nl == -INFINITY ? 0.f : __fmaf_rn(nl, sl2, -8.f), ms_hi = nh == -INFINITY ? 0.f : __fmaf_rn(nh, sl2, -8.f);
#pragma unroll
		for (int nt = 0; nt < 20; ++nt) {
			S[4 * nt] = ex2(__fmaf_rn(S[4 * nt], sl2, -ms_lo));
			S[4 * nt + 1] = ex2(__fmaf_rn(S[4 * nt + 1], sl2, -ms_lo));
			S[4 * nt + 2] = ex2(__fmaf_rn(S[4 * nt + 2], sl2, -ms_hi));
			S[4 * nt + 3] = ex2(__fmaf_rn(S[4 * nt + 3], sl2, -ms_hi));
			// FA3's row_sum *= scale and the first += of the block compile to one FFMA (scale 1 when no row max moved)
			l_lo = nt ? __fadd_rn(l_lo, S[4 * nt]) : first ? S[0] : __fmaf_rn(moved ? sc_lo : 1.f, l_lo, S[0]);
			l_hi = nt ? __fadd_rn(l_hi, S[4 * nt + 2]) : first ? S[2] : __fmaf_rn(moved ? sc_hi : 1.f, l_hi, S[2]);
			l_lo = __fadd_rn(l_lo, S[4 * nt + 1]); l_hi = __fadd_rn(l_hi, S[4 * nt + 3]);
		}
	};
	auto rescale_pack = [&]() {
		if (moved) {
#pragma unroll
			for (int k = 0; k < 32; k += 4) { O[k] *= sc_lo; O[k + 1] *= sc_lo; O[k + 2] *= sc_hi; O[k + 3] *= sc_hi; }
		}
#pragma unroll
		for (int c = 0; c < 5; ++c) {
			const float* q = S + 16 * c;
			PA[c][0] = e4m3x4(q[0], q[1], q[4], q[5]); PA[c][1] = e4m3x4(q[2], q[3], q[6], q[7]);
			PA[c][2] = e4m3x4(q[8], q[9], q[12], q[13]); PA[c][3] = e4m3x4(q[10], q[11], q[14], q[15]);
		}
	};
	// warpgroups take turns issuing wgmmas (named barriers 8 + cw); the newest block first, then Q.K^T(n) with P.V(n + 1)
	int st = 0, prev = 0, n = nmax - 1;
	uint32_t ph = 0;
	if (cw == NCW - 1) bar_arrive(8);
	mbar_wait(&full[st], ph);
	bar_sync(8 + cw);
	QK(st)
	bar_arrive(8 + (cw + 1) % NCW);
	wg_wait<0>();
	mask(n);
	softmax(true);
	rescale_pack();
	for (--n; n >= 0; --n) {
		prev = st;
		if (++st == STAGES) { st = 0; ph ^= 1; }
		mbar_wait(&full[st], ph);
		bar_sync(8 + cw);
		QK(st)
		PV(prev)
		bar_arrive(8 + (cw + 1) % NCW);
		wg_wait<1>();
		if (n >= mask_from || (win && !n)) mask(n);
		softmax(false);
		wg_wait<0>();
		if (ctid == 0) mbar_arrive(&empty[prev]);
		rescale_pack();
	}
	bar_sync(8 + cw);
	wg_fence();
	PV(st)
	if (cw < NCW - 1) bar_arrive(9 + cw);
	wg_wait<0>();
	// FA3 finalize: quad sum (xor 2, 1), O * (1 / sum), BF16
	l_lo += __shfl_xor_sync(~0u, l_lo, 2); l_lo += __shfl_xor_sync(~0u, l_lo, 1);
	l_hi += __shfl_xor_sync(~0u, l_hi, 2); l_hi += __shfl_xor_sync(~0u, l_hi, 1);
	const float inv[2] = {(l_lo == 0.f || l_lo != l_lo) ? 0.f : rcp(l_lo), (l_hi == 0.f || l_hi != l_hi) ? 0.f : rcp(l_hi)};
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		if (i_lo + r < L) {
			__nv_bfloat16* dst = args.out + ((long long)(q0 + i_lo + r) * 16 + 8 * h + g) * 64;
#pragma unroll
			for (int nt = 0; nt < 8; ++nt)
				*reinterpret_cast<__nv_bfloat162*>(dst + 8 * nt + 2 * t4) = __floats2bfloat162_rn(O[4 * nt + 2 * r] * inv[r], O[4 * nt + 2 * r + 1] * inv[r]);
		}
	}
}

__constant__ int c_sigma[32] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
																16, 17, 24, 25, 18, 19, 26, 27, 20, 21, 28, 29, 22, 23, 30, 31};
// One CTA per (160 keys, request x kv head, Var range): K rows -> 64B-swizzled block; V -> V^T k32 chunks, keys in sigma
// order, 32B swizzle. Keys the request does not attend are zero.
__global__ void __launch_bounds__(BN) kv_blocks_kernel(const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
		const int* __restrict__ pt, int width, const Args a) {
	__shared__ __align__(16) uint8_t vs[BN][80];
	const int n = blockIdx.x, b = blockIdx.y >> 1, t = threadIdx.x;
	const Var r = var(a, b, blockIdx.y & 1, blockIdx.z);
	if (n * BN >= r.len) return;
	const int SK = a.seq[b], kk = r.o + n * BN + t, lo = a.win ? max(0, SK - a.cu_q[b + 1] + a.cu_q[b] - a.win) : 0;
	const long long s = r.rs + n * BN;
	uint4 kr[4] = {}, vr[4] = {};
	if (lo <= kk && kk < SK) {
		const long long row = pt[(long long)b * width + kk] * 128LL + (blockIdx.y & 1) * 64;
#pragma unroll
		for (int c = 0; c < 4; ++c) { kr[c] = reinterpret_cast<const uint4*>(kc + row)[c]; vr[c] = reinterpret_cast<const uint4*>(vc + row)[c]; }
	}
#pragma unroll
	for (int c = 0; c < 4; ++c) {
		if (r.k) *reinterpret_cast<uint4*>(r.k + (s + t) * 64 + ((c ^ ((t >> 1) & 3)) << 4)) = kr[c];
		*reinterpret_cast<uint4*>(&vs[t][16 * c]) = vr[c];
	}
	__syncthreads();
	for (int p = t; p < 640; p += BN) {  // 16-B piece (chunk c, dim d, half j): keys sigma(16 j ..) of chunk c at dim d
		const int c = p >> 7, d = (p >> 1) & 63, j = p & 1;
		uint32_t w[4] = {};
#pragma unroll
		for (int e = 0; e < 16; ++e) w[e >> 2] |= (uint32_t)vs[32 * c + c_sigma[16 * j + e]][d] << (8 * (e & 3));
		*reinterpret_cast<uint4*>(r.v + s * 64 + c * 2048 + d * 32 + ((j ^ ((d >> 2) & 1)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
	}
}

// q e4m3 [T, 16, 64]; k_cache / v_cache e4m3 [rows, 128]; page_table int32 [B, width]; cache_seqlens int32 [B];
// cu_seqlens_q int32 [B + 1]; out bf16 [T, 16, 64]; win: FA3's window_size_left (0: none); scale_log2: FA3's softmax_scale_log2.
void muse_prefill_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
														torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q, torch::Tensor out, int64_t win,
														double scale_log2) {
	const int B = (int)cache_seqlens.numel(), T = (int)q.size(0), spad = (int)(page_table.size(1) + BN - 1) / BN * BN;
	const int wz = ((int)win + 183) / BN * BN, stot = T + B * (wz + BN);
	const int64_t half = win ? 2LL * stot * 64 : 2LL * B * spad * 64, zb = 2LL * B * wz * 64;
	TORCH_CHECK(win >= 0 && page_table.is_contiguous() && q.is_contiguous() && out.is_contiguous() && q.size(1) == 16 &&
							q.size(2) == 64, "muse_prefill_attention");
	auto blocks = torch::empty({win ? 5 * half + 2 * zb : 2 * half}, q.options().dtype(torch::kUInt8));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	static bool init = false;
	if (!init) init = cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) == cudaSuccess;
	uint8_t* kb = blocks.data_ptr<uint8_t>();
	const Args a{reinterpret_cast<const uint8_t*>(q.data_ptr()), kb, kb + half, kb + 5 * half, kb + 5 * half + zb,
							 cu_seqlens_q.data_ptr<int>(), cache_seqlens.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
							 B, spad, (int)win, stot, (float)scale_log2};
	kv_blocks_kernel<<<dim3((unsigned)(win ? (T + wz + BN - 1) / BN : spad / BN), (unsigned)(B * 2), win ? 5 : 1), BN, 0, stream>>>(
			reinterpret_cast<const uint8_t*>(k_cache.data_ptr()), reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
			page_table.data_ptr<int>(), (int)page_table.size(1), a);
	const int items = (T + TOK - 1) / TOK + B;  // >= the sum over requests of ceil(new tokens / 24)
	attn_kernel<<<(unsigned)(items * 2), 128 * (NCW + 1), SMEM_BYTES, stream>>>(a);
}
