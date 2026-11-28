#define MRG2_MT 6
#include <sgl_kernel/runtime.cuh>
#include <cute/arch/mma_sm90.hpp>
#include <cutlass/arch/barrier.h>
#include "../moe/w4a16_sm90_helpers.cuh"
#define NEG_INF __int_as_float(0xff800000)
#define FP8_PSC 8.0f
#define WPAD 128
#define HKV 2
#define HQ 16
namespace {
using namespace sglang::w4a16_sm90;
struct OP {
	const uint16_t* qkv;
	const uint8_t* q8;
	const int* seq_lens;
	const int* page_table;
	uint8_t* kcache;
	uint8_t* vcache;
	float* part_o;
	float2* part_ml;
	uint16_t* out;
	int B, Gp, pt_stride, qkv_stride;
	float sm_scale;
	int win;
	int wfix;
	int early;
	int qreg;
};
SGL_DEVICE int fdiv_exact(long long num, int den) {
	int q = (int)((float)num * __frcp_rn((float)den));
	long long r = num - (long long)q * den;
	for (int k = 0; k < 2; ++k) {
		if (r < 0) {
			--q;
			r += den;
		} else if (r >= den) {
			++q;
			r -= den;
		}
	}
	return q;
}
SGL_DEVICE int split_start(int bb, int pre, float e, float rcp_total) { return bb + (int)(((float)pre * rcp_total) * e); }
SGL_DEVICE void cp_async16(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE uint64_t mad_wide(uint32_t a, uint32_t b, uint64_t c) {
	uint64_t d;
	asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d) : "r"(a), "r"(b), "l"(c));
	return d;
}
SGL_DEVICE uint32_t pack_e4m3x2(float x0, float x1) {
	unsigned short d;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(x1), "f"(x0));
	return (uint32_t)d;
}
SGL_DEVICE void cp_async4(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory"); }
SGL_DEVICE uint64_t make_desc_sw64(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512u >> 4) << 32) | ((uint64_t)2 << 62);
}
SGL_DEVICE void ldsm_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
SGL_DEVICE void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
SGL_DEVICE uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
	return d;
}
SGL_DEVICE void vt_transpose(uint32_t vraw, uint32_t vt, int w, int lane) {
	const uint32_t la = vraw + lane * 64 + ((w ^ ((lane >> 1) & 3)) << 4);
	uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
	ldsm_x4_trans(la, r0, r1, r2, r3);
	ldsm_x4_trans(la + 2048, r4, r5, r6, r7);
#define PRMT_AB(i, x, y) const uint32_t wA##i = prmt32(x, y, 0x6420u), wB##i = prmt32(x, y, 0x7531u)
	PRMT_AB(0, r0, r1);
	PRMT_AB(1, r2, r3);
	PRMT_AB(2, r4, r5);
	PRMT_AB(3, r6, r7);
	const int q = lane >> 3, i = lane & 7;
	const uint32_t rowa = vt + (16 * w + 8 * (q & 1) + i) * 64;
	stsm_x4(rowa + (((q >> 1) ^ (i >> 1)) << 4), wA0, wB0, wA1, wB1);
	stsm_x4(rowa + ((((q >> 1) + 2) ^ (i >> 1)) << 4), wA2, wB2, wA3, wB3);
}
struct Deal {
	int W;
	int w4[4], pre4[4];
};
SGL_DEVICE void deal_prep(Deal& d, const int* seq_lens, int B, int lane, int clip) {
	int tot = 0;
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		d.w4[j] = (4 * lane + j < B) ? min(seq_lens[4 * lane + j], clip) + WPAD : 0;
		tot += d.w4[j];
	}
	d.W = __reduce_add_sync(0xffffffffu, tot);
	int inc = tot;
	for (int o2 = 1; o2 < 32; o2 <<= 1) {
		const int t2 = __shfl_up_sync(0xffffffffu, inc, o2);
		if (lane >= o2) inc += t2;
	}
	d.pre4[0] = inc - tot;
	for (int j = 1; j < 4; ++j) d.pre4[j] = d.pre4[j - 1] + d.w4[j - 1];
}
SGL_DEVICE int deal_get(const int (&x4)[4], int idx) {
	const int jj = idx & 3;
	const int v = jj == 0 ? x4[0] : jj == 1 ? x4[1] : jj == 2 ? x4[2] : x4[3];
	return __shfl_sync(0xffffffffu, v, idx >> 2);
}
template <int V>
using IC = std::integral_constant<int, V>;
namespace occ2 {
constexpr int NSTG = 4;
constexpr int PR = 8;
constexpr int STG = 8192;
constexpr int OFF_V16 = NSTG * STG;
constexpr int VTB = 4096;
constexpr int NVT = 3;
constexpr int VTSD = NVT * VTB;
constexpr int OFF_Q = OFF_V16 + VTSD;
constexpr int OFF_PGS = OFF_Q + 4096;
constexpr int OFF_SEG = OFF_PGS + PR * 256;
constexpr int SMEM = OFF_SEG + 32;
}  // namespace occ2
template <bool WIN>
__global__ void __launch_bounds__(128, 4) occ_kernel2(const OP p) {
	using namespace occ2;
	extern __shared__ __align__(1024) uint8_t smem[];
	const int tid = threadIdx.x, lane = tid & 31;
	const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0), ltid = tid & 127, w = (tid >> 5) & 3;
	const int B = p.B;
	uint8_t* v16 = smem + OFF_V16 + wg * VTSD;
	if (!p.early && tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	const int h = blockIdx.x & 1;
	volatile int* const sgi = (volatile int*)(smem + OFF_SEG);
	const uint32_t rstr32 = HKV * 64;
	constexpr int L = 8;
	uint8_t* qt = smem + OFF_Q + wg * 4096;
	int* pgs = (int*)(smem + OFF_PGS);
	const uint32_t ring_u = smem_u32(smem), v16_u = smem_u32(v16), q_u = smem_u32(qt), pgs_u = smem_u32(pgs);
	const int rr_l = tid >> 2, c8 = 4 * h + (tid & 3);
	const uint32_t ldoff = rr_l * 64 + (((c8 & 3) ^ ((rr_l >> 1) & 3)) << 4);
	const int g = lane >> 2, cqd = lane & 3;
	const uint64_t kb64 = (uint64_t)(p.kcache + c8 * 16);
	const uint64_t vb64 = (uint64_t)(p.vcache + c8 * 16);
	{
		Deal d;
		deal_prep(d, p.seq_lens, B, lane, WIN ? p.win + L : 0x7fffffff);
		const int pair = (int)blockIdx.x >> 1;
		const int e0 = d.w4[0], e1 = e0 + d.w4[1], e2 = e1 + d.w4[2], etot = e2 + d.w4[3];
		const int excl = d.pre4[0];
		const float E = (float)(p.Gp - B), rcpW = __frcp_rn((float)d.W);
		int c = 0;
		{
			const int pj[3] = {excl + e0, excl + e1, excl + e2};
			for (int j = 0; j < 3; ++j) {
				const int bb = 4 * lane + j + 1;
				c += (bb < B && split_start(bb, pj[j], E, rcpW) <= pair) ? 1 : 0;
			}
		}
		const int bb3 = 4 * lane + 4;
		const bool full = bb3 < B && split_start(bb3, excl + etot, E, rcpW) <= pair;
		const int Lc = __popc(__ballot_sync(0xffffffffu, full));
		int pre_b = excl + (c == 0 ? 0 : c == 1 ? e0 : c == 2 ? e1 : e2);
		int wsel = c == 0 ? d.w4[0] : c == 1 ? d.w4[1] : c == 2 ? d.w4[2] : d.w4[3];
		const int b = 4 * Lc + __shfl_sync(0xffffffffu, c, Lc);
		pre_b = __shfl_sync(0xffffffffu, pre_b, Lc);
		wsel = __shfl_sync(0xffffffffu, wsel, Lc);
		const int len = wsel - WPAD;
		const int k0b = split_start(b, pre_b, E, rcpW);
		const int k1b = (b + 1 == B) ? p.Gp : split_start(b + 1, pre_b + wsel, E, rcpW);
		const int s = pair - k0b, S = k1b - k0b;
		const int lenx = (WIN && p.wfix > 0) ? len + max(0, p.seq_lens[b] - L - p.win) % p.wfix : len;
		const int st = p.wfix > 0 ? min(lenx, s * p.wfix) : fdiv_exact((long long)s * len, S);
		const int en = p.wfix > 0 ? (s + 1 == S ? lenx : min(lenx, (s + 1) * p.wfix)) : fdiv_exact((long long)(s + 1) * len, S);
		if (tid == 0) {
			sgi[0] = b;
			sgi[1] = st;
			sgi[2] = en - st;
			sgi[3] = lenx;
			sgi[4] = p.seq_lens[b];
		}
	}
	__syncthreads();
	{
		const int b = sgi[0], start = sgi[1], n = sgi[2], ncut = sgi[3] - L;
		const int nt = (n + 63) >> 6;
		const int lenf = sgi[4] - L, lo0 = WIN ? max(0, lenf - p.win) : 0, lo = (WIN && p.wfix > 0) ? lo0 - lo0 % p.wfix : lo0, edge = lenf - p.win - lo;
		const bool edge_on = WIN && n > 0 && start < edge + L - 1;
		const int d0 = lo0 - lo;
		const int* ptb = p.page_table + (size_t)b * p.pt_stride + lo;
		const int last_tok = (start + n > 0) ? start + n - 1 : 0;
		auto fetch_entries2 = [&](int tile0) {
			const int tile = tile0 + (tid >> 6);
			int tok = start + 64 * tile + (tid & 63);
			tok = tok < last_tok ? tok : last_tok;
			tok = tok < d0 ? d0 : tok;
			cp_async4(pgs_u + (tile % PR) * 256 + (tid & 63) * 4, ptb + tok);
		};
		if (nt > 0 && tid < 128) {
			for (int k = 0; k < NSTG - 1; ++k) fetch_entries2(2 * k);
		}
		cp_commit();
		auto issue_tile = [&](int u) {
			const int slot = u % NSTG;
			if (u < nt) {
				const int* e = pgs + (u % PR) * 64;
				const uint32_t sb = ring_u + slot * STG + ldoff;
				for (int i = 0; i < 2; ++i) {
					const size_t row = (size_t)e[rr_l + 32 * i];
					cp_async16(sb + 2048 * i, p.kcache + row * rstr32 + c8 * 16);
					cp_async16(sb + 4096 + 2048 * i, p.vcache + row * rstr32 + c8 * 16);
				}
			}
		};
		cp_wait<0>();
		cutlass::arch::fence_view_async_shared();
		__syncthreads();
		int pre_tiles = 0;
		while (pre_tiles < NSTG - 1 && min(start + 64 * pre_tiles + 63, last_tok) < ncut) ++pre_tiles;
		auto pdl_wait = [&]() {
			asm volatile("griddepcontrol.wait;\n" ::: "memory");
			if (p.early && tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
		};
#pragma unroll
		for (int u = 0; u < NSTG - 1; ++u) {
			if (u == pre_tiles) pdl_wait();
			issue_tile(u);
			cp_commit();
		}
		if (pre_tiles == NSTG - 1) pdl_wait();
		uint32_t qa[2][4];
		if (p.qreg) {
			const uint32_t qr0 = 16 * w + g, qr1 = qr0 + 8;
			auto ldq = [&](uint32_t r, int ch) {
				const uint32_t* src = (const uint32_t*)(p.q8 + ((size_t)(b * L + (r >> 3)) * HQ + h * 8 + (r & 7)) * 64 + ch * 16 + 4 * cqd);
				uint32_t v;
				asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(src) : "memory");
				return v;
			};
			for (int ks = 0; ks < 2; ++ks) {
				qa[ks][0] = ldq(qr0, 2 * ks);
				qa[ks][1] = ldq(qr1, 2 * ks);
				qa[ks][2] = ldq(qr0, 2 * ks + 1);
				qa[ks][3] = ldq(qr1, 2 * ks + 1);
			}
		} else {
			const int m = ltid >> 1, half = ltid & 1;
			const uint4* src = (const uint4*)(p.q8 + ((size_t)(b * L + (m >> 3)) * HQ + h * 8 + (m & 7)) * 64 + half * 32);
			for (int u = 0; u < 2; ++u) {
				const int ch = 2 * half + u;
				*(uint4*)(qt + m * 64 + ((ch ^ ((m >> 1) & 3)) << 4)) = src[u];
			}
			__syncthreads();
			const uint32_t qr0 = 16 * w + g, qr1 = qr0 + 8;
			auto ldq = [&](uint32_t r, int ch) { return lds32(q_u + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4) + 4 * cqd); };
			for (int ks = 0; ks < 2; ++ks) {
				qa[ks][0] = ldq(qr0, 2 * ks);
				qa[ks][1] = ldq(qr1, 2 * ks);
				qa[ks][2] = ldq(qr0, 2 * ks + 1);
				qa[ks][3] = ldq(qr1, 2 * ks + 1);
			}
		}
		const float sc = p.sm_scale * 1.4426950408889634f;
		const uint32_t use_v0 = ring_u + 4096 + wg * 4096;
		const uint32_t ld_k0 = ring_u + ldoff;
		const uint64_t kd0 = make_desc_sw64(ring_u + wg * 4096);
		const uint32_t ent_rd0 = pgs_u + rr_l * 4;
		const uint32_t ent_wr0 = pgs_u + tid * 4;
		uint32_t tokrun = (uint32_t)(start + tid + 64 * (2 * (NSTG - 1)));
		const uint64_t ptb64 = (uint64_t)ptb;
		float o[32];
		float lsA = 0.f, lsB = 0.f;
		for (int i = 0; i < 32; ++i) o[i] = 0.f;
		float mA = NEG_INF, mB = NEG_INF;
		float ngAf = __int_as_float(0x7f800000), ngBf = ngAf;
		float s[32];
		uint32_t pq[2][4];
		uint32_t vtc = 0;
		uint64_t kb = kb64, vb = vb64;
		asm volatile("" : "+l"(kb), "+l"(vb));
		auto body = [&](const int t, auto phase, auto slot) {
			constexpr int PH = decltype(phase)::value;
			constexpr int SLC = decltype(slot)::value;
			uint32_t e0p = 0, e1p = 0;
			if constexpr (PH == 3) {
				const uint32_t ent_pre = ent_rd0 + (((((uint32_t)t) + (NSTG - 1)) & (PR - 1)) << 8);
				e0p = lds32(ent_pre);
				e1p = lds32(ent_pre + 128);
			}
			__syncthreads();
			const uint32_t tu = (uint32_t)t;
			const uint32_t tm = SLC >= 0 ? (uint32_t)SLC : (tu % (uint32_t)NSTG);
			const uint32_t ld_k = ld_k0 + ((tm + (uint32_t)(NSTG - 1)) % (uint32_t)NSTG) * (uint32_t)STG;
			const uint64_t kd_run = kd0 + ((uint64_t)tm << 9);
			const uint32_t ent_rd = ent_rd0 + (((tu + (NSTG - 1)) & (PR - 1)) << 8);
			const uint32_t ent_wr = ent_wr0 + (((tu + 2 * (NSTG - 1)) & (PR - 1)) << 8);
			cute::warpgroup_arrive();
			wgmma_e4m3_n64(s, qa[0], kd_run, 0);
			wgmma_e4m3_n64(s, qa[1], kd_run + 2, 1);
			cute::warpgroup_commit_batch();
			{
				const int u = t + (NSTG - 1);
				if (PH == 3 || u < nt) {
					uint32_t e0 = e0p, e1 = e1p;
					if constexpr (PH != 3) {
						e0 = lds32(ent_rd);
						e1 = lds32(ent_rd + 128);
					}
					const uint32_t ldk = ld_k;
					cp_async16(ldk, (const void*)mad_wide(e0, rstr32, kb));
					cp_async16(ldk + 2048, (const void*)mad_wide(e1, rstr32, kb));
					cp_async16(ldk + 4096, (const void*)mad_wide(e0, rstr32, vb));
					cp_async16(ldk + 4096 + 2048, (const void*)mad_wide(e1, rstr32, vb));
				} else if constexpr (PH == 0) {
					issue_tile(u);
				}
			}
			if (nt > 0) {
				if (tid < 64) {
					const uint32_t tok = max(min(tokrun, (uint32_t)last_tok), (uint32_t)d0);
					cp_async4(ent_wr, (const void*)mad_wide(tok, 4u, ptb64));
				}
			}
			cp_commit();
			const int nvalid = (PH == 3) ? 64 : min(64, n - 64 * t);
			const int k0 = start + 64 * t;
			const uint32_t vt_nx = (vtc + (uint32_t)VTB >= (uint32_t)(NVT * VTB)) ? 0u : vtc + (uint32_t)VTB;
			cute::warpgroup_wait<0>();
#pragma unroll
			for (int q = 0; q < 32; ++q) asm volatile("" : "+f"(o[q])::"memory");
#pragma unroll
			for (int j = 0; j < 2; ++j)
#pragma unroll
				for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(pq[j][q])::"memory");
#pragma unroll
			for (int q = 0; q < 32; ++q) asm volatile("" : "+f"(s[q])::"memory");
			if constexpr (PH == 0)
				if (nvalid < 64 || k0 + 63 > ncut || (edge_on && k0 < edge + L)) {
					const int lo_k = (edge_on && k0 < edge + L) ? edge : -64;
					for (int j = 0; j < 8; ++j)
						for (int hh = 0; hh < 2; ++hh) {
							const int tk0 = 8 * j + 2 * cqd, r = 2 * w + hh;
							if (tk0 >= nvalid || k0 + tk0 > ncut + r || k0 + tk0 < lo_k + r) s[4 * j + 2 * hh] = NEG_INF;
							if (tk0 + 1 >= nvalid || k0 + tk0 + 1 > ncut + r || k0 + tk0 + 1 < lo_k + r) s[4 * j + 2 * hh + 1] = NEG_INF;
						}
				}
			float mxA, mxB;
			{
				float pa_[8], pb_[8];
				for (int j = 0; j < 8; ++j) {
					pa_[j] = fmaxf(s[4 * j], s[4 * j + 1]);
					pb_[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
				}
				auto mx8 = [](const float (&x)[8]) { return fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))); };
				mxA = mx8(pa_);
				mxB = mx8(pb_);
			}
			const bool upd = __any_sync(0xffffffffu, mxA > mA || mxB > mB);
			if (upd) {
				mA = fmaxf(mA, quad_max(mxA));
				mB = fmaxf(mB, quad_max(mxB));
				const float ngAnf = fmaf(-mA, sc, FP8_PSC), ngBnf = fmaf(-mB, sc, FP8_PSC);
				const float alA = (ngAnf == ngAf) ? 1.f : ex2f(ngAnf - ngAf), alB = (ngBnf == ngBf) ? 1.f : ex2f(ngBnf - ngBf);
				ngAf = ngAnf;
				ngBf = ngBnf;
				for (int q = 0; q < 32; ++q) o[q] *= (q & 2) ? alB : alA;
				lsA *= alA;
				lsB *= alB;
			}
			{
				auto pk = [&](int half, int blk, int hh) -> uint32_t {
					const int j0 = 2 * (2 * half + blk), j1 = j0 + 1;
					float ng = hh ? ngBf : ngAf;
					if constexpr (PH == 0) ng = (ng == __int_as_float(0x7f800000)) ? 0.f : ng;
					const float x0 = fmaf(s[4 * j0 + 2 * hh], sc, ng), x1 = fmaf(s[4 * j0 + 2 * hh + 1], sc, ng);
					const float x2 = fmaf(s[4 * j1 + 2 * hh], sc, ng), x3 = fmaf(s[4 * j1 + 2 * hh + 1], sc, ng);
					const float p0 = ex2f(x0), p1 = ex2f(x1), p2 = ex2f(x2), p3 = ex2f(x3);
					if (hh)
						lsB += (p0 + p1) + (p2 + p3);
					else
						lsA += (p0 + p1) + (p2 + p3);
					return pack_e4m3x2(p0, p1) | (pack_e4m3x2(p2, p3) << 16);
				};
				const uint64_t vdc = make_desc_sw64(v16_u + vtc);
				for (int i = 0; i < 4; ++i) pq[0][i] = pk(0, i >> 1, i & 1);
				cute::warpgroup_arrive();
				wgmma_e4m3_n64(o, pq[0], vdc, 1);
				vt_transpose(use_v0 + (((tm + 1u) % (uint32_t)NSTG) * (uint32_t)STG), v16_u + vt_nx, w, lane);
				for (int i = 0; i < 4; ++i) pq[1][i] = pk(1, i >> 1, i & 1);
				cute::warpgroup_arrive();
				wgmma_e4m3_n64(o, pq[1], vdc + 2, 1);
				cute::warpgroup_commit_batch();
				cp_wait<NSTG - 3>();
				cutlass::arch::fence_view_async_shared();
			}
			vtc = vt_nx;
			tokrun += 64u;
		};
		{
			cp_wait<NSTG - 2>();
			cutlass::arch::fence_view_async_shared();
			__syncthreads();
			vt_transpose(use_v0, v16_u, w, lane);
		}
		cp_wait<NSTG - 3>();
		cutlass::arch::fence_view_async_shared();
		int t_it = 0;
		{
			const int tP = edge_on ? 0 : max(0, min(n >> 6, nt - NSTG));
			for (; t_it + NSTG <= tP; t_it += NSTG) {
				body(t_it, IC<3>(), IC<0>());
				body(t_it + 1, IC<3>(), IC<1>());
				body(t_it + 2, IC<3>(), IC<2>());
				body(t_it + 3, IC<3>(), IC<3>());
			}
			for (; t_it < tP; ++t_it) body(t_it, IC<3>(), IC<-1>());
			for (; t_it < nt; ++t_it) body(t_it, IC<0>(), IC<-1>());
		}
		cute::warpgroup_wait<0>();
		for (int q = 0; q < 32; ++q) asm volatile("" : "+f"(o[q])::"memory");
		{
			const float lA = quad_sum(lsA), lB = quad_sum(lsB);
			const size_t slot = blockIdx.x;
			float2* pml = p.part_ml + slot * 64;
			const int ridA = w * 16 + g, ridB = ridA + 8;
			{
				cp_wait<0>();
				const float iA = (lA > 0.f) ? __frcp_rn(lA) : 0.f, iB = (lB > 0.f) ? __frcp_rn(lB) : 0.f;
				float* po = p.part_o + slot * 64 * 64;
				for (int i = 0; i < 4; ++i) {
					*(float4*)(po + ridA * 64 + 16 * i + 4 * cqd) = make_float4(o[8 * i + 0] * iA, o[8 * i + 4] * iA, o[8 * i + 1] * iA, o[8 * i + 5] * iA);
					*(float4*)(po + ridB * 64 + 16 * i + 4 * cqd) = make_float4(o[8 * i + 2] * iB, o[8 * i + 6] * iB, o[8 * i + 3] * iB, o[8 * i + 7] * iB);
				}
			}
			if (cqd == 0) {
				pml[ridA] = make_float2(-ngAf, lA);
				pml[ridB] = make_float2(-ngBf, lB);
			}
		}
	}
}
constexpr int WPB = 4;
template <int MT2, int MNB, bool WARM = true, bool PF = false, bool GATED = true>
__global__ void __launch_bounds__(WPB * 32, MNB) occ_merge2(const OP p) {
	__shared__ int red_k[2];
	const int tid = threadIdx.x, w = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31, dg = lane & 7, cl = lane >> 3;
	if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int row_g = blockIdx.x * WPB + w;
	const int rid = row_g & 63;
	const int bh = row_g >> 6;
	const int h = bh % HKV, b = bh / HKV;
	const uint16_t* gp = p.qkv + ((size_t)b * 8 + (rid >> 3)) * p.qkv_stride + (size_t)(HQ + 2 * HKV) * 64 + (h * 8 + (rid & 7)) * 64 + 8 * dg;
	uint32_t gq;
	if constexpr (GATED) asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(gq) : "l"(gp + 4 * (cl & 1) + 2 * (cl >> 1)));
	int nch = 1;
	const float2* pm0 = p.part_ml;
	const float4* po0 = reinterpret_cast<const float4*>(p.part_o);
	float sg0 = 0.f, sg1 = 0.f;
#pragma unroll 1
	for (int ph = (WARM && blockIdx.x < 128) ? 0 : 1; ph < 2; ++ph) {
		const bool live = (ph == 1);
		if (live) {
			{
				const int bb0 = ((int)(blockIdx.x * WPB) >> 6) / HKV;
				if (w == 0) {
					Deal d;
					deal_prep(d, p.seq_lens, p.B, lane, p.win > 0 ? p.win + 8 : 0x7fffffff);
					const int pre = deal_get(d.pre4, bb0), ww = deal_get(d.w4, bb0);
					if (lane == 0) {
						const float E = (float)(p.Gp - p.B), rcpW = __frcp_rn((float)d.W);
						red_k[0] = split_start(bb0, pre, E, rcpW);
						red_k[1] = (bb0 + 1 == p.B) ? p.Gp - red_k[0] : split_start(bb0 + 1, pre + ww, E, rcpW) - red_k[0];
					}
				}
				__syncthreads();
			}
			nch = red_k[1];
			{
				const size_t b0e = ((size_t)red_k[0] * HKV + h) * 64 + rid;
				pm0 = p.part_ml + b0e;
				po0 = reinterpret_cast<const float4*>(p.part_o + b0e * 64 + 8 * dg);
			}
			if constexpr (GATED) {
				sg0 = 1.0f / (1.0f + expf(-__uint_as_float((gq & 0xffffu) << 16)));
				sg1 = 1.0f / (1.0f + expf(-__uint_as_float((gq >> 16) << 16)));
			}
			asm volatile("griddepcontrol.wait;\n" ::: "memory");
		}
		float M = NEG_INF, l = 0.f;
		float acc[8];
		for (int k = 0; k < 8; ++k) acc[k] = 0.f;
		float2 mlv[MT2];
		float4 ra[MT2], rb[MT2];
		float2 mlv2[PF ? MT2 : 1];
		float4 ra2[PF ? MT2 : 1], rb2[PF ? MT2 : 1];
		auto load_chunk = [&](int c0, auto& ml_, auto& ra_, auto& rb_) {
			const int remc = live ? nch - c0 - cl : -1;
			const float2* pmb = pm0 + (size_t)(c0 + cl) * 128;
			const float4* pob = po0 + (size_t)(c0 + cl) * 2048;
			const float2 dflt = live ? make_float2(NEG_INF, 0.f) : make_float2(0.f, 1.f);
#pragma unroll
			for (int i = 0; i < MT2; ++i) {
				ml_[i] = dflt;
				ra_[i] = rb_[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (4 * i >= remc) continue;
				const size_t off = (size_t)i * 512;
				ml_[i] = __ldcg(pmb + off);
				ra_[i] = __ldcg(pob + off * 16);
				rb_[i] = __ldcg(pob + off * 16 + 1);
			}
		};
		if constexpr (PF) load_chunk(0, mlv2, ra2, rb2);
		for (int c0 = 0; c0 < nch; c0 += 4 * MT2) {
			if constexpr (PF) {
#pragma unroll
				for (int i = 0; i < MT2; ++i) {
					mlv[i] = mlv2[i];
					ra[i] = ra2[i];
					rb[i] = rb2[i];
				}
				if (c0 + 4 * MT2 < nch) load_chunk(c0 + 4 * MT2, mlv2, ra2, rb2);
			} else {
				load_chunk(c0, mlv, ra, rb);
			}
			float mb = mlv[0].x;
			for (int i = 1; i < MT2; ++i) mb = fmaxf(mb, mlv[i].x);
			mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8));
			mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 16));
			const float Mn = fmaxf(M, mb);
			if (c0 > 0 && M != NEG_INF) {
				const float sc = ex2f(M - Mn);
				for (int k = 0; k < 8; ++k) acc[k] *= sc;
				l *= sc;
			}
			M = Mn;
			for (int i = 0; i < MT2; ++i) {
				const float2 ml = mlv[i];
				const float wt = ml.y > 0.f ? ex2f(ml.x - Mn) * ml.y : 0.f;
				const float rv[8] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w, rb[i].x, rb[i].y, rb[i].z, rb[i].w};
				for (int k = 0; k < 8; ++k) acc[k] = fmaf(wt, rv[k], acc[k]);
				l += wt;
			}
		}
		{
			const bool b0 = (cl & 1) != 0, b1 = (cl >> 1) != 0;
			l += __shfl_xor_sync(0xffffffffu, l, 8);
			l += __shfl_xor_sync(0xffffffffu, l, 16);
			float w4[4];
			for (int k = 0; k < 4; ++k) {
				const float snd = b0 ? acc[k] : acc[k + 4];
				const float kp = b0 ? acc[k + 4] : acc[k];
				w4[k] = kp + __shfl_xor_sync(0xffffffffu, snd, 8);
			}
			float x2[2];
			for (int k = 0; k < 2; ++k) {
				const float snd = b1 ? w4[k] : w4[k + 2];
				const float kp = b1 ? w4[k + 2] : w4[k];
				x2[k] = kp + __shfl_xor_sync(0xffffffffu, snd, 16);
			}
			const float inv = __frcp_rn(l);
			const float a0 = x2[0] * inv, a1 = x2[1] * inv;
			uint32_t ov;
			if constexpr (GATED) {
				float ss = fmaf(a1, a1, a0 * a0);
				for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
				const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
				ov = pk_bf16(a0 * rs * sg0, a1 * rs * sg1);
			} else {
				ov = pk_bf16(a0, a1);
			}
			const size_t token = (size_t)b * 8 + (rid >> 3);
			if (live) *reinterpret_cast<uint32_t*>(p.out + (token * HQ + (h * 8 + (rid & 7))) * 64 + 8 * dg + 4 * (int)b0 + 2 * (int)b1) = ov;
		}
	}
}
}  // namespace
namespace sglang {
template <auto K>
void launch_main(host::runtime::details::MaybeDevice device, cudaStream_t stream, const OP& p) {
	using namespace host;
	runtime::init_per_device<runtime::details::Tag<K>>(device, [] {
		runtime::set_max_dynamic_smem(K, 232448);
		runtime::set_smem_carveout(K, 100);
	});
	const int sms = int(runtime::get_sm_count(device.device_id)), ctas = 2 * p.Gp, even = (ctas + sms - 1) / sms;
	LaunchKernel(dim3(ctas), dim3(128), stream, even < 4 ? 233472 / (even + 1) - 1008 : occ2::SMEM).enable_pdl(true)(K, p);
}
struct MuseSparkVerifyAttention {
	using TV = const tvm::ffi::TensorView;
	template <typename T>
	static T* ptr(TV t) {
		return static_cast<T*>(t.data_ptr());
	}
	static void run(TV qkv, TV q8, TV seq_lens, TV page_table, TV k_cache, TV v_cache, TV out, TV part_o, TV part_ml, int64_t gp, int64_t window, double sm_scale,
	  int64_t wfix, int64_t early, int64_t gated) {
		using namespace host;
		const int B = int(seq_lens.size(0)), Gp = int(gp);
		const cudaStream_t stream = LaunchKernel::resolve_device(qkv.device());
		const OP p{ptr<const uint16_t>(qkv), ptr<const uint8_t>(q8), ptr<const int>(seq_lens), ptr<const int>(page_table), ptr<uint8_t>(k_cache),
		  ptr<uint8_t>(v_cache), ptr<float>(part_o), ptr<float2>(part_ml), ptr<uint16_t>(out), B, Gp, int(page_table.stride(0)), int(qkv.stride(0)),
		  float(sm_scale), int(window), int(wfix), int(early), Gp <= int(runtime::get_sm_count(qkv.device().device_id)) ? 1 : 0};
		(window ? launch_main<occ_kernel2<true>> : launch_main<occ_kernel2<false>>)(qkv.device(), stream, p);
		LaunchKernel merge(dim3((unsigned)(B * HKV * 64) / WPB), dim3(WPB * 32), stream);
		merge.enable_pdl(true);
		const bool warm = !(window && B >= 16);
		if (!gated)
			merge((Gp + B - 1) / B <= 12 ? occ_merge2<4, 8, true, false, false> : occ_merge2<MRG2_MT, 2, true, true, false>, p);
		else if ((Gp + B - 1) / B <= 12)
			merge(warm ? occ_merge2<4, 8> : occ_merge2<4, 8, false>, p);
		else
			merge(B >= 2 ? occ_merge2<MRG2_MT, 2, true, true> : occ_merge2<MRG2_MT, 6>, p);
	}
};
}  // namespace sglang
