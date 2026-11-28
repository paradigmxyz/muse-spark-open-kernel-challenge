#include "bank_check.cuh"
#include <type_traits>

namespace sglang::small_m_experts {

constexpr int K = 4096, KG = 32;
constexpr int NMAX = 32;
constexpr int BST = NMAX * 256, CST = 8192, SCST = 1024, WBYTES = CST + SCST, SST = BST + WBYTES;
constexpr int S = 4;
constexpr int HMAX = 64;
constexpr int DOWN_KS = 2;

struct Chunk {
	int e, start, cnt, pad;
};

struct __align__(64) GP {
	TmaMap mq, ms;
	const bf16_t* gs;
	const Chunk* chunks;
	const int* nchunks;
	const int* tok;
	const bf16_t* b;
	bf16_t* out;
	float* y32;
	int gated;
};

SGL_DEVICE void store_y32(const GP& p, const Chunk& c, int n, int tq, int i, int col, float v) {
	int r = n * 8 + tq * 2 + (i & 1);
	if (r < c.cnt) p.y32[(size_t)(c.start + r) * (2 * K) + col + (i >> 1) * 8] = v;
}
SGL_DEVICE void store_act(const GP& p, const Chunk& c, int n, int tq, int i, int col, float gsv, float gv, float uv) {
	int r = n * 8 + tq * 2 + (i & 1);
	if (r < c.cnt) {
		float gt = bfr(bfr(gv) * gsv), up = bfr(bfr(uv) * gsv);
		p.out[(size_t)(c.start + r) * K + col + (i >> 1) * 8] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
	}
}

SGL_DEVICE void advance_slot(int& s, u32& ph, int step = 1) {
	s += step;
	if (s == S) {
		s = 0;
		ph ^= 1u;
	}
}

#if SMALL_M_SM90
SGL_DEVICE void lpd_tma(u32 lead, u32 dst, const GP& p, int ca, int cb, int row, u32 fb, u64 pol) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.u32 p, %0, 0;\n"
			"@p mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%7], %9;\n"
			"@p " FP4_TMA_OP(5) " [%1], [%2, {%10, %10, %4, %5, %6}], [%7], %8;\n"
			"@p " FP4_TMA_OP(4) " [%11], [%3, {%10, %4, %5, %6}], [%7], %8;\n}\n" ::"r"(lead),
			"r"(dst),
			"l"(&p.mq),
			"l"(&p.ms),
			"r"(ca),
			"r"(cb),
			"r"(row),
			"r"(fb),
			"l"(pol),
			"n"(WBYTES),
			"r"(0),
			"r"(dst + CST)
			: "memory");
}
#endif

template <int NT>
SGL_DEVICE void consume(const GP& p, const Chunk& c, int tile, int kn, int& s, u32& ph, u8* sma, u32 sb, u32 bar,
		int warp, int lane, u32 cof, u32 sof, u32 bo0, u32 bo1) {
	int g = lane >> 2, tq = lane & 3;
	float acc[4][NT][4];
#pragma unroll
	for (int r = 0; r < 4; ++r)
#pragma unroll
		for (int n = 0; n < NT; ++n)
#pragma unroll
			for (int i = 0; i < 4; ++i)
				acc[r][n][i] = 0.f;
#pragma unroll 1
	for (int kg = 0; kg < kn; ++kg) {
		if (kg) mbar_wait(bar + s * 8, ph);
		const u8* st = sma + s * SST;
		u32 bst = sb + s * SST;
		u32 spk[4];
		const uint2 sk = *reinterpret_cast<const uint2*>(st + sof + tq * 128);
		for (int rg = 0; rg < 4; ++rg)
			spk[rg] = scp(rg < 2 ? sk.x : sk.y, (rg & 1) ? 0x4341u : 0x4240u);
		for (int jq = 0; jq < 2; ++jq) {
			u32 B[NT][4];
			for (int n = 0; n < NT; ++n)
				ldsm_x4(B[n], bst + n * 1024 + (jq ? bo1 : bo0));
			for (int jj = 0; jj < 2; ++jj) {
				int j = 2 * jq + jj;
				uint4 cw = *(const uint4*)(st + cof + j * 1024);
				u32 W[4] = {cw.x, cw.y, cw.z, cw.w};
				for (int rg = 0; rg < 4; ++rg) {
					u32 A[4];
					dec4(W[rg], spk[rg], A);
					for (int n = 0; n < NT; ++n)
						mma16816(acc[rg][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
				}
			}
		}
		if (kg + 1 < kn) {
			__syncwarp();
			if (lane == 0) mbar_arrive(bar + (S + s) * 8);
			advance_slot(s, ph);
		}
	}
	float gsv = __bfloat162float(p.gs[c.e]);
	asm volatile("bar.sync 1, 128;\n" ::: "memory");
	float* buf = (float*)(sma + s * SST);
#pragma unroll
	for (int n = 0; n < NT; ++n) {
		float* rb = buf + (n & 1) * 2048;
		for (int rg = 0; rg < 4; ++rg)
			*(float4*)(rb + (rg * 4 + warp) * 128 + lane * 4) =
					make_float4(acc[rg][n][0], acc[rg][n][1], acc[rg][n][2], acc[rg][n][3]);
		asm volatile("bar.sync 1, 128;\n" ::: "memory");
		auto at = [&](int i) { return *(const float4*)(rb + i * 128 + lane * 4); };
		if (p.gated) {
			float4 g0 = at(warp * 4), u0 = at(warp * 4 + 1), g1 = at(warp * 4 + 2), u1 = at(warp * 4 + 3);
			float gv[4] = {g0.x + g1.x, g0.y + g1.y, g0.z + g1.z, g0.w + g1.w};
			float uv[4] = {u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w};
			for (int i = 0; i < 4; ++i)
				store_act(p, c, n, tq, i, tile * 64 + warp * 16 + g, gsv, gv[i], uv[i]);
		} else {
			int u = warp & 1;
			for (int q = 0; q < 2; ++q) {
				int rg = 2 * (warp >> 1) + q;
				float4 a = at(rg * 4 + u), b = at(rg * 4 + u + 2);
				float v[4] = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
				int col = (2 * tile + u) * 64 + rg * 16 + g;
				for (int i = 0; i < 4; ++i)
					store_y32(p, c, n, tq, i, col, v[i]);
			}
		}
	}
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	__syncwarp();
	if (lane == 0) mbar_arrive(bar + (S + s) * 8);
	advance_slot(s, ph);
}

template <int NT>
SGL_DEVICE void consume_hot(const GP& p, const Chunk& c, int tile, int kn, int& s, u32& ph, const u8* sma, u32 sb,
		u32 bar, int warp, int lane, u32 lq0) {
	constexpr int NP = 8 * NT;
	static_assert(NP * 256 + WBYTES <= 2 * SST);
	static_assert(S % 2 == 0);
	int g = lane >> 2, tq = lane & 3;
	float acc[2][4 * NT] = {};
	for (int u = 0; u < 2; ++u)
		for (int i = 0; i < 4 * NT; ++i)
			asm volatile("" : "+f"(acc[u][i]));
	bool waited = true;
	if (s & 1) {
		__syncwarp();
		if (lane == 0) mbar_arrive(bar + (S + s) * 8);
		advance_slot(s, ph);
		waited = false;
	}
	u32 cw0 = lq0 + 4u * warp, cw1 = 512u + (lq0 ^ 64u) + 4u * warp;
	u32 sw0 = CST + g * 8 + 4 * (warp >> 1);
	u32 sel = (warp & 1) ? 0x4341u : 0x4240u;
#pragma unroll 1
	for (int kg = 0; kg < kn; ++kg) {
		if (!waited) mbar_wait(bar + s * 8, ph);
		waited = false;
		mbar_wait(bar + (s + 1) * 8, ph);
#if SMALL_M_SM90
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
		u32 bst = sb + s * SST;
		const u8* wst = sma + s * SST + NP * 256;
		u32 h0 = 0u, h1 = 0u;
		for (int j = 0; j < 8; ++j) {
			u32 w0 = *(const u32*)(wst + j * 1024 + cw0);
			u32 w1 = *(const u32*)(wst + j * 1024 + cw1);
			if ((j & 3) == 0) {
				const int js = (j & 4) + tq;
				h0 = scp(*(const u32*)(wst + sw0 + js * 128), sel);
				h1 = scp(*(const u32*)(wst + sw0 + js * 128 + 64), sel);
			}
			u32 A[2][4];
			dec4(w0, h0, A[0]);
			dec4(w1, h1, A[1]);
			u64 d = wg_desc(bst + (j >> 2) * (NP * 128) + (j & 3) * 32);
			wg_fence();
			wg_mma<8 * NT, true>(acc[0], A[0], d);
			wg_mma<8 * NT, true>(acc[1], A[1], d);
			wg_commit();
			wg_wait<1>();
		}
		wg_wait<0>();
		__syncwarp();
		if (lane == 0) {
			mbar_arrive(bar + (S + s) * 8);
			mbar_arrive(bar + (S + s + 1) * 8);
		}
		advance_slot(s, ph, 2);
	}
	for (int u = 0; u < 2; ++u)
		for (int i = 0; i < 4 * NT; ++i)
			asm volatile("" : "+f"(acc[u][i]));
	float gsv = __bfloat162float(p.gs[c.e]);
	if (p.gated) {
		for (int n = 0; n < NT; ++n) {
			for (int i = 0; i < 4; ++i)
				store_act(p, c, n, tq, i, tile * 64 + warp * 16 + g, gsv, acc[0][4 * n + i], acc[1][4 * n + i]);
		}
	} else {
		for (int u = 0; u < 2; ++u) {
			int col = (2 * tile + u) * 64 + warp * 16 + g;
			for (int n = 0; n < NT; ++n) {
				for (int i = 0; i < 4; ++i)
					store_y32(p, c, n, tq, i, col, acc[u][4 * n + i]);
			}
		}
	}
}

SGL_DEVICE void build_chunks(int expert, int c, int hot_t, int* cur, Chunk* chunks, int* nchunks, int cold_cap = NMAX) {
	int hp = c > hot_t ? (c + HMAX - 1) / HMAX : 0;
	int nc = c > hot_t ? 0 : (c + cold_cap - 1) / cold_cap;
	int off = c, hoff = hp, coff = nc;
	for (int d = 1; d < 32; d <<= 1) {
		int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, hoff, d),
				e = __shfl_up_sync(0xffffffffu, coff, d);
		if (expert >= d) {
			off += a;
			hoff += b;
			coff += e;
		}
	}
	int nhot = __shfl_sync(0xffffffffu, hoff, 31), ncold = __shfl_sync(0xffffffffu, coff, 31);
	off -= c;
	hoff -= hp;
	coff -= nc;
	cur[expert] = off;
	for (int i = 0; i < hp; ++i) {
		int q = c / hp, rem = c % hp;
		chunks[hoff + i] = {expert, off + i * q + min(i, rem), q + (i < rem ? 1 : 0), 1};
	}
	for (int i = 0; i < nc; ++i)
		chunks[nhot + coff + i] = {expert, off + i * cold_cap, min(cold_cap, c - i * cold_cap), 0};
	if (expert == 0) {
		nchunks[0] = nhot + ncold;
		nchunks[1] = nhot;
	}
}

SGL_DEVICE bool xperm_part(const uint4* x, uint4* xp, int vecs) {
	if (blockIdx.x == 0) return false;
	for (int v = (blockIdx.x - 1) * blockDim.x + threadIdx.x; v < vecs; v += (gridDim.x - 1) * blockDim.x)
		muse_spark_fp4::kperm_vec(reinterpret_cast<const u32*>(x), xp, v);
	return true;
}
inline int xperm_ctas(int M, int threads) {
	int n = (M * 512 + threads - 1) / threads;
	return n < 128 ? n : 128;
}

template <bool kTrigger, int kRows = 0>
__global__ void __launch_bounds__(1024) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
		int* tok, int* pos, int* counters, int ncounters, int hot_t, const uint4* x, uint4* xp) {
	if constexpr (kTrigger) pdl_trigger();
	if (xperm_part(x, xp, R * 64)) return;
	__shared__ int cnt[32], cur[32];
	int tid = threadIdx.x;
	if (tid < 32) cnt[tid] = 0;
	if (tid < ncounters) counters[tid] = 0;
	__syncthreads();
	for (int r = tid; r < R; r += 1024) {
		int e = ids[r] - lo;
		if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
	}
	__syncthreads();
	if (tid < 32) build_chunks(tid, cnt[tid], hot_t, cur, chunks, nchunks, kRows ? kRows : NMAX);
	__syncthreads();
	for (int r = tid; r < R; r += 1024) {
		int e = ids[r] - lo;
		if ((unsigned)e < 32u) {
			int pp = atomicAdd(&cur[e], 1);
			tok[pp] = r >> 3;
			pos[r] = pp;
		} else {
			pos[r] = -1;
		}
	}
}

constexpr int hs_smem() {
	return S * SST + 16 * S + 1024;
}

inline void make_maps(View wq, View ws, bool gated, TmaMap* mq, TmaMap* ms) {
	cuuint64_t rows = (cuuint64_t)wq.shape()[0] * wq.shape()[1];
	CUtensorMapDataType u32 = CU_TENSOR_MAP_DATA_TYPE_UINT32, u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
	CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B;
	if (gated) {
		encode(
				mq, u32, wq.data_ptr(), {{32, 0, 32}, {4, 128, 4}, {64, 512, 1}, {2, 32768, 2}, {rows, 65536, 8}}, "codes", sw);
		encode(ms, u8, ws.data_ptr(), {{64, 0, 64}, {64, 64, 1}, {2, 4096, 2}, {rows, 8192, 8}}, "scales");
	} else {
		encode(
				mq, u32, wq.data_ptr(), {{32, 0, 32}, {4, 128, 4}, {2, 512, 2}, {32, 1024, 1}, {rows, 32768, 8}}, "codes", sw);
		encode(ms, u8, ws.data_ptr(), {{64, 0, 64}, {2, 64, 2}, {32, 128, 1}, {rows, 4096, 8}}, "scales");
	}
}
constexpr int READY_INTS = 128;
constexpr u32 WAIT_POLLS = 1u << 20;
constexpr u32 WAIT_POLLS_MAX = 1u << 26;
constexpr u64 WAIT_NS = 5000000000ull;

template <int NJ, typename RowOf>
SGL_DEVICE void tok_rows_view(int lane, int cnt, RowOf row_of, const bf16_t* b, int k0, u32 sb, const u8* (&rq)[NJ],
		bool (&live)[NJ], u32& e0, u32& e1) {
	constexpr int JL = NJ == 2 ? 0 : NJ / 2;
	int rr = lane >> 3, cc = lane & 7;
	for (int j = 0; j < NJ; ++j) {
		int n = rr + 4 * j;
		live[j] = j < JL || n < cnt;
		int row = live[j] ? row_of(n) : 0;
		rq[j] = (const u8*)b + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
	}
	u32 d = (u32)((cc ^ rr) << 4);
	e0 = sb + rr * 128 + d;
	e1 = sb + rr * 128 + (d ^ 64u);
}

template <int NJ>
SGL_DEVICE void tok_rows_stage(
		u32 e0, u32 e1, const u8* const (&rq)[NJ], const bool (&live)[NJ], const bool (&guard)[NJ], int so) {
	for (int j = 0; j < NJ; ++j) {
		if (guard[j]) {
			u32 d = ((j & 1) ? e1 : e0) + j * 512;
			cpa16z(d, rq[j] + so, live[j]);
			cpa16z(d + NMAX * 128, rq[j] + so + 128, live[j]);
		}
	}
}

template <int NJ>
SGL_DEVICE int tok_rows_check(const bf16_t* src, int cnt, u8* img, u32 sb, int lane) {
	const u8* rq[NJ];
	bool live[NJ], guard[NJ];
	u32 e0, e1;
	tok_rows_view<NJ>(lane, cnt, [](int n) { return NMAX - 1 - n; }, src, 0, sb, rq, live, e0, e1);
	int nt8 = NJ * 4;
	int bad = 0;
#pragma unroll 1
	for (int pass = 0; pass < 2; ++pass) {
		for (int j = 0; j < NJ; ++j)
			guard[j] = live[j] || pass == 0;
		tok_rows_stage<NJ>(e0, e1, rq, live, guard, pass * S * 256);
		asm volatile("cp.async.wait_all;\n" ::: "memory");
		__syncwarp();
		const u8* s8 = (const u8*)src;
		for (int i = lane; i < BST; i += 32) {
			int h = i / (NMAX * 128), n = (i % (NMAX * 128)) / 128, c = ((i % 128) / 16) ^ (n & 7);
			u8 want = n < cnt   ? s8[(size_t)(NMAX - 1 - n) * (K * 2) + pass * S * 256 + h * 128 + c * 16 + i % 16]
								: n < nt8 ? 0
													: 0xA5;
			bad += img[i] != want;
		}
		__syncwarp();
	}
	return bad;
}

__global__ void __launch_bounds__(32) tok_rows_check_kernel(const bf16_t* src, int* bad) {
	__shared__ __align__(1024) u8 img[BST];
	int lane = threadIdx.x, cnt = blockIdx.x + 1;
	for (int i = lane; i < BST; i += 32)
		img[i] = 0xA5;
	__syncwarp();
	u32 sb = su32(img);
	int n = cnt <= 8    ? tok_rows_check<2>(src, cnt, img, sb, lane)
					: cnt <= 16 ? tok_rows_check<4>(src, cnt, img, sb, lane)
											: tok_rows_check<8>(src, cnt, img, sb, lane);
	if (n) atomicAdd(bad, n);
}

__global__ void tok_rows_fill_kernel(u8* src, int n) {
	for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
		src[i] = (u8)((i >> 13) * 37 + (i & 8191) * 11 + 5);
}

inline int tok_rows_self_test() {
	constexpr int kBytes = NMAX * K * 2;
	u8* src = nullptr;
	host::RuntimeDeviceCheck(cudaMalloc(&src, kBytes));
	int host_bad = muse_spark_fp4::device_check_count<int>([src](int* bad) {
		tok_rows_fill_kernel<<<64, 256>>>(src, kBytes);
		tok_rows_check_kernel<<<NMAX, 32>>>((const bf16_t*)src, bad);
	});
	host::RuntimeDeviceCheck(cudaFree(src));
	return host_bad;
}

struct __align__(64) FP {
	GP g[2];
	int* ticket;
	int* ready;
};

template <bool G>
struct Gemm {
	static constexpr bool gated = G;
	static constexpr int index = G ? 0 : 1;
};

template <bool G>
SGL_DEVICE void gemm_view(int it, int& ci, int& tile, int& k0, int& kn) {
	constexpr int tg = G ? 64 : 32;
	int ks = G ? 1 : DOWN_KS;
	kn = KG / ks;
	tile = it % tg;
	int rest = it / tg;
	k0 = (rest % ks) * kn;
	ci = rest / ks;
}

SGL_DEVICE void release_ready(const FP& P, int ci) {
	asm volatile("bar.sync 1, 128;\n" ::: "memory");
	if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(P.ready + ci) : "memory");
}

__device__ __forceinline__ void wait_ready(const FP& P, int ci) {
	u64 t0 = globaltimer_ns();
	for (u32 n = 1; ld_acquire(P.ready + ci) < 64; ++n) {
		__nanosleep(128);
		if (n >= WAIT_POLLS && (globaltimer_ns() - t0 >= WAIT_NS || n >= WAIT_POLLS_MAX)) {
			__trap();
			__builtin_unreachable();
		}
	}
}

template <int MINB, int kRows = 0>
__global__ void __launch_bounds__(160, MINB) hs_fused_kernel(const __grid_constant__ FP P) {
	static_assert(kRows == 0 || kRows == 8 || kRows == 16 || kRows == 32);
#if SMALL_M_SM90
	pdl_trigger();
	extern __shared__ __align__(1024) u8 sm[];
	__shared__ int slot_item[S];
	u32 s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
	u8* sma = sm + (sb - s0);
	u32 bar = sb + S * SST;
	int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	if (threadIdx.x == 0) {
		for (int i = 0; i < S; ++i) {
			mbar_init(bar + i * 8, 32);
			mbar_init(bar + (S + i) * 8, 4);
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	}
	__syncthreads();
	pdl_wait();
	int nch = P.g[0].nchunks[0];
	int n0 = nch * 64;
	int nitems = n0 + nch * 32 * DOWN_KS;
	int s = 0;
	u32 ph = 0;
	if (warp == 4) {
		u64 pol = evict_first_policy();
		int r = lane & 7, qq = lane >> 3;
		u32 dA = (u32)((qq ^ r) << 4);
		auto produce = [&](auto g, int item, int it) {
			constexpr bool G = decltype(g)::gated;
			const GP& p = P.g[decltype(g)::index];
			int ci, tile, k0, kn;
			gemm_view<G>(it, ci, tile, k0, kn);
			Chunk c = p.chunks[ci];
			if (kRows == 0 && c.pad) {
				int np = c.cnt > 48 ? 64 : 48;
				const u8* hp[8];
				for (int i = 0; i < 8; ++i) {
					int n = r + 8 * i;
					int row = n < c.cnt ? (G ? p.tok[c.start + n] : c.start + n) : 0;
					hp[i] = (const u8*)p.b + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
				}
				int ca = G ? tile : 0, cb = G ? 0 : tile;
				int row0 = c.e * 256 + k0 * 8;
				u32 h1 = (u32)np * 128u, wo = (u32)np * 256u;
				bool first = true;
				if (s & 1) {
					mbar_wait(bar + (S + s) * 8, ph ^ 1u);
					if (lane == 0) slot_item[s] = item;
					first = false;
					mbar_arrive(bar + s * 8);
					advance_slot(s, ph);
				}
				u32 pend_full = 0u;
#pragma unroll 1
				for (int kg = 0; kg < kn; ++kg) {
					if (pend_full) {
						u32 next_free = __shfl_sync(0xffffffffu, mbar_test_pair(bar + (S + s) * 8, ph ^ 1u), 0);
						if (!next_free) {
							cpa_release<0, true>(pend_full);
							pend_full = 0u;
						}
					}
					mbar_wait(bar + (S + s) * 8, ph ^ 1u);
					mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
					if (first && lane == 0) slot_item[s] = item;
					first = false;
					u32 st = sb + s * SST, fb = bar + s * 8;
					if (lane == 0) {
						mbar_expect(fb, WBYTES);
						tma5d(st + wo, &p.mq, 0, 0, ca, cb, row0 + kg * 8, fb, pol);
						tma4d(st + wo + CST, &p.ms, 0, ca, cb, row0 + kg * 8, fb, pol);
					}
					u32 a0 = st + r * 128 + dA, a1 = st + r * 128 + (dA ^ 64u);
					for (int i = 0; i < 8; ++i) {
						if (r + 8 * i < c.cnt) {
							cpa16(a0 + i * 1024, hp[i]);
							cpa16(a1 + i * 1024, hp[i] + 64);
							cpa16(a0 + h1 + i * 1024, hp[i] + 128);
							cpa16(a1 + h1 + i * 1024, hp[i] + 192);
						}
						hp[i] += 256;
					}
					cpa_commit();
					if (pend_full) cpa_release<1, true>(pend_full);
					pend_full = fb;
					mbar_arrive(fb + 8);
					advance_slot(s, ph, 2);
				}
				if (pend_full) cpa_release<0, true>(pend_full);
				return;
			}
			int ca = G ? tile : 0, cb = G ? 0 : tile;
			int row0 = c.e * 256 + k0 * 8;
			auto cold = [&](auto nj) {
				constexpr int NJ = decltype(nj)::value;
				const u8* rq[NJ];
				bool live[NJ];
				u32 e0, e1;
				tok_rows_view<NJ>(
						lane, c.cnt, [&](int n) { return G ? p.tok[c.start + n] : c.start + n; }, p.b, k0, sb, rq, live, e0, e1);
				u32 lead = lpd_elect();
				if (lane == 0) slot_item[0] = item;
				int row = row0;
#pragma unroll 1
				for (int kg = 0; kg < kn; kg += S) {
					bool guard[NJ];
					for (int j = 0; j < NJ; ++j)
						guard[j] = live[j] || kg == 0;
#pragma unroll
					for (int cs = 0; cs < S; ++cs) {
						lpd_wait(bar + (S + cs) * 8, ph ^ 1u);
						u32 fb = bar + cs * 8;
						lpd_tma(lead, sb + cs * SST + BST, p, ca, cb, row + cs * 8, fb, pol);
						tok_rows_stage<NJ>(e0 + cs * SST, e1 + cs * SST, rq, live, guard, cs * 256);
						cpa_commit();
						if (cs > 0)
							cpa_release<1, false>(bar + (cs - 1) * 8);
						else if (kg > 0)
							cpa_release<1, false>(bar + (S - 1) * 8);
					}
					for (int j = 0; j < NJ; ++j)
						rq[j] += S * 256;
					row += S * 8;
					ph ^= 1u;
				}
				cpa_release<0, false>(bar + (S - 1) * 8);
			};
			if (c.cnt <= 8 || kRows == 8)
				cold(std::integral_constant<int, 2>{});
			else if (c.cnt <= 16 || kRows == 16)
				cold(std::integral_constant<int, 4>{});
			else
				cold(std::integral_constant<int, 8>{});
			return;
		};
		bool work = true;
		if constexpr (kRows != 0) {
			int grid = (int)gridDim.x, nsm = grid / MINB, half = (nsm + 1) / 2;
			int waves = (n0 + grid - 1) / grid;
			if (waves >= 1 && waves <= 2 && nch <= 32 && nsm >= 1) {
				int fill = (n0 + waves - 1) / waves, up = (fill + half - 1) / half * half, g = up > nsm ? up : nsm;
				if (g < grid) {
					u32 smid;
					asm volatile("mov.u32 %0, %%smid;\n" : "=r"(smid));
					int sh = 8 * (int)(smid & 3u);
					int rank = 0;
					if (lane == 0) rank = atomicAdd(P.ready + 64 + (int)((smid >> 2) & 63u), 1 << sh);
					rank = (__shfl_sync(0xffffffffu, rank, 0) >> sh) & 255;
					work = rank < g / nsm + ((int)smid < g % nsm ? 1 : 0);
				}
			}
		}
#pragma unroll 1
		for (;;) {
			int item = 0;
			if (lane == 0) item = work ? atomicAdd(P.ticket, 1) : nitems;
			item = __shfl_sync(0xffffffffu, item, 0);
			if (item >= nitems) {
				mbar_wait(bar + (S + s) * 8, ph ^ 1u);
				if (lane == 0) slot_item[s] = -1;
				mbar_arrive(bar + s * 8);
				break;
			}
			if (item < n0) {
				produce(Gemm<true>{}, item, item);
				continue;
			}
			int ci, tile, k0, kn;
			gemm_view<false>(item - n0, ci, tile, k0, kn);
			int need = __shfl_sync(0xffffffffu, lane == 0 ? (int)(ld_acquire(P.ready + ci) < 64) : 0, 0);
			if (need && lane == 0) wait_ready(P, ci);
			__syncwarp();
			produce(Gemm<false>{}, item, item - n0);
		}
		asm volatile("cp.async.wait_all;\n" ::: "memory");
		return;
	}
	auto consume_item = [&](auto g, int it) {
		constexpr bool G = decltype(g)::gated;
		const GP& pg = P.g[decltype(g)::index];
		GP q;
		q.gs = pg.gs;
		q.out = pg.out;
		q.gated = G ? 1 : 0;
		int ci, tile, k0, kn;
		gemm_view<G>(it, ci, tile, k0, kn);
		q.y32 = pg.y32 + (k0 ? K : 0);
		Chunk c = pg.chunks[ci];
		u32 ln, tx;
		asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(ln));
		asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(tx));
		int wp = (int)(tx >> 5);
		u32 lq0 = (ln >> 3) * 128u + (((ln & 7u) ^ (ln >> 3)) << 4);
		if (kRows == 0 && c.pad) {
			if (c.cnt > 48)
				consume_hot<8>(q, c, tile, kn, s, ph, sma, sb, bar, wp, (int)ln, lq0);
			else
				consume_hot<6>(q, c, tile, kn, s, ph, sma, sb, bar, wp, (int)ln, lq0);
		} else {
			int u = wp & 1, kp = wp >> 1, gq = (int)(ln >> 2);
			u32 rr = ln & 7u, l3 = (ln >> 3) & 3u;
			u32 bof = kp * (NMAX * 128);
			u32 bo0 = bof + rr * 128 + ((l3 ^ rr) << 4), bo1 = bof + rr * 128 + (((l3 | 4) ^ rr) << 4);
			u32 cof = BST + kp * 4096 + (u ? 512u + (lq0 ^ 64u) : lq0);
			u32 sof = BST + CST + kp * 512 + u * 64 + gq * 8;
			int nt = (c.cnt + 7) >> 3;
#define FP4_CONSUME(NT) consume<NT>(q, c, tile, kn, s, ph, sma, sb, bar, wp, (int)ln, cof, sof, bo0, bo1)
			if (nt <= 1 || kRows == 8)
				FP4_CONSUME(1);
			else if (nt <= 2 || kRows == 16)
				FP4_CONSUME(2);
			else
				FP4_CONSUME(4);
#undef FP4_CONSUME
		}
		return ci;
	};
	int item;
#pragma unroll 1
	for (;;) {
		mbar_wait(bar + s * 8, ph);
		item = *(volatile int*)&slot_item[s];
		if (item < 0 || item >= n0) break;
		int ci = consume_item(Gemm<true>{}, item);
		release_ready(P, ci);
	}
#pragma unroll 1
	while (item >= 0) {
		consume_item(Gemm<false>{}, item - n0);
		mbar_wait(bar + s * 8, ph);
		item = *(volatile int*)&slot_item[s];
	}
#endif
}

// Token m, FP32: out = the sum over its local slots, in slot order, of topk_w * rmsnorm(y * norm_w) (norm_w = 1 + w,
// eps 1e-8), y as Marlin's (its two K halves' FP32 terms added first); W2's 32 global scales (weights) before a PDL
// wait, after it the token's reads together.
__global__ void __launch_bounds__(512, 2) fin_slots_kernel(const float* y32, const int* pos, const float* tw,
		const bf16_t* nw, bf16_t* out, const int* ids, int lo, const bf16_t* gs2) {
	__shared__ float red[2][4][16];
	__shared__ int sp[8];
	__shared__ float sg[8], sw[8];
	__shared__ int sn;
	int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	float wv[8], acc[8] = {};
	{
		uint4 raw = *(const uint4*)(nw + tid * 8);
		const bf16_t* h = (const bf16_t*)&raw;
		for (int i = 0; i < 8; ++i)
			wv[i] = __bfloat162float(h[i]);
	}
	float g0 = warp == 0 ? __bfloat162float(gs2[lane]) : 0.f;
	pdl_wait();
	if (warp == 0) {
		int pp = -1, gi = 0;
		float w = 0.f;
		if (lane < 8) {
			pp = pos[m * 8 + lane];
			int e = ids[m * 8 + lane];
			w = tw[m * 8 + lane];
			if (pp >= 0) gi = e - lo;
		}
		float g = __shfl_sync(0xffffffffu, g0, gi);
		unsigned act = __ballot_sync(0xffffffffu, pp >= 0);
		if (pp >= 0) {
			int k = __popc(act & ((1u << lane) - 1u));
			sp[k] = pp;
			sg[k] = g;
			sw[k] = w;
		}
		if (lane == 0) sn = __popc(act);
	}
	__syncthreads();
	int n = sn;
#pragma unroll 1
	for (int k0 = 0; k0 < n; k0 += 4) {
		float v[4][8];
		int b = (k0 >> 2) & 1;
		for (int q = 0; q < 4; ++q) {
			if (k0 + q < n) {
				const float* yr = y32 + (size_t)sp[k0 + q] * (2 * K) + tid * 8;
				float4 a = *(const float4*)yr, c = *(const float4*)(yr + 4);
				float4 a1 = *(const float4*)(yr + K), c1 = *(const float4*)(yr + K + 4);
				float f[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
				float f1[8] = {a1.x, a1.y, a1.z, a1.w, c1.x, c1.y, c1.z, c1.w};
				float g = sg[k0 + q];
				float ss = 0.f;
				for (int i = 0; i < 8; ++i)
					v[q][i] = bfr(bfr(__fadd_rn(f[i], f1[i])) * g);
				for (int i = 0; i < 8; ++i) {
					v[q][i] *= wv[i];
					ss += v[q][i] * v[q][i];
				}
				for (int o = 16; o > 0; o >>= 1)
					ss += __shfl_xor_sync(0xffffffffu, ss, o);
				if (lane == 0) red[b][q][warp] = ss;
			}
		}
		__syncthreads();
		for (int q = 0; q < 4; ++q) {
			if (k0 + q < n) {
				float tot = 0.f;
				for (int i = 0; i < 16; ++i)
					tot += red[b][q][i];
				float rs = rsqrtf(tot / (float)K + 1e-8f), w = sw[k0 + q];
				for (int i = 0; i < 8; ++i)
					acc[i] += v[q][i] * rs * w;
			}
		}
	}
	uint4 o;
	bf16_t* oh = (bf16_t*)&o;
	for (int i = 0; i < 8; ++i)
		oh[i] = __float2bfloat16_rn(acc[i]);
	*(uint4*)(out + (size_t)m * K + tid * 8) = o;
}

}  // namespace sglang::small_m_experts

namespace sglang {

template <int kRows>
struct MuseSparkSmallMExpertsFusedRows {
	static constexpr auto kernel = small_m_experts::hs_fused_kernel<3, kRows>;
	static inline int grid = 0;

	static i64 setup() {
		using namespace small_m_experts;
		encode_fn();
		host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, hs_smem()));
		int occ = 0, dev = 0, sms = 0;
		host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 160, hs_smem()));
		host::RuntimeDeviceCheck(cudaGetDevice(&dev));
		host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
		grid = sms * occ;
		int bad = tok_rows_self_test();
		if (bad) return -bad;
		return occ;
	}

	static void run(View x, View ids, View tw, View w13, View w13s, View gs13, View w2, View w2s, View gs2, View nw,
			View chunks, View nch, View tok, View pos, View inter, View y32, View out, View xp, View state, i64 lo,
			i64 hot_t) {
		using namespace small_m_experts;
		host::RuntimeCheck(grid > 0, "call setup first");
		DLDevice device = x.device();
		const int M = static_cast<int>(x.shape()[0]), R = M * 8;
		host::RuntimeCheck(state.shape()[0] >= 2 + READY_INTS, "state");
		host::RuntimeCheck(y32.numel() >= (i64)R * 2 * K, "y32");
		host::RuntimeCheck(kRows == 0 || (hot_t >= R && hot_t <= INT32_MAX), "rows requires a cold call");
		host::RuntimeCheck(
				kRows == 0 || (M >= 1 && M <= 256 && (kRows == 32 || M <= (kRows == 16 ? 32 : kRows))), "rows M out of range");
		int* stp = data_ptr<int>(state);
		uint4* xq = static_cast<uint4*>(xp.data_ptr());
		host::LaunchKernel(1 + xperm_ctas(M, 1024), 1024, device)(route2_kernel<true, kRows>, data_ptr<const int>(ids), R,
				(int)lo, data_ptr<Chunk>(chunks), data_ptr<int>(nch), data_ptr<int>(tok), data_ptr<int>(pos), stp,
				2 + READY_INTS, (int)hot_t, (const uint4*)x.data_ptr(), xq);
		FP P{};
		for (int h = 0; h < 2; ++h) {
			GP& p = P.g[h];
			p.chunks = data_ptr<const Chunk>(chunks);
			p.nchunks = data_ptr<const int>(nch);
			p.tok = data_ptr<const int>(tok);
			p.y32 = data_ptr<float>(y32);
			make_maps(h == 0 ? w13 : w2, h == 0 ? w13s : w2s, h == 0, &p.mq, &p.ms);
			p.gs = (const bf16_t*)((h == 0 ? gs13 : gs2).data_ptr());
			p.b = (const bf16_t*)((h == 0 ? xp : inter).data_ptr());
			p.out = data_ptr<bf16_t>(inter);
		}
		P.ticket = stp;
		P.ready = stp + 2;
		host::LaunchKernel(grid, 160, device, hs_smem()).enable_pdl(true)(kernel, P);
		host::LaunchKernel(M, 512, device)
				.enable_pdl(true)(fin_slots_kernel, data_ptr<const float>(y32), data_ptr<const int>(pos),
						data_ptr<const float>(tw), data_ptr<const bf16_t>(nw), data_ptr<bf16_t>(out), data_ptr<const int>(ids),
						(int)lo, data_ptr<const bf16_t>(gs2));
	}
};
using MuseSparkSmallMExpertsFused = MuseSparkSmallMExpertsFusedRows<0>;

}  // namespace sglang
