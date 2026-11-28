#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <cuda_bf16.h>
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include "w4a16_sm90_helpers.cuh"
namespace sglang::muse_moe_w4a16 {
using namespace w4a16_sm90;
constexpr int NCONS = 8;
constexpr int NWARPS = 12;
constexpr int NTHREADS = NWARPS * 32;
constexpr int A_STAGE = 18432;
constexpr int QD = 2;
constexpr int SQN = 4;
constexpr size_t SMEM_MAX = 232448;
constexpr int CTR_TICKET = 0;
constexpr int CTR_EXIT = 1;
constexpr int CTR_DONE1 = 64;
constexpr int CTR_DONE2 = 64 + 512;
constexpr int CTR_N = 64 + 1024;
SGL_DEVICE float bf16rg(float v) { return __bfloat162float(__float2bfloat16(v)); }
template <int MMAXC_, int NB_, bool HELP_ = false>
struct Cfg {
	static constexpr bool HELP = HELP_;
	static constexpr int U = 8, NS = 4 * U, NC1 = 256 / U, NC2 = 128 / U, BPITCH = 256 + 16, AS = A_STAGE;
	static constexpr int GCAP = 32, GCSH = 5, GW = 64, GWSH = 6, SSF = 2, FB = 1, FS = 2, FSH = 1;
	static constexpr int NB = NB_, MMAXC = MMAXC_, NCH = MMAXC_ / 32, PMAX = MMAXC_ * 8;
	static constexpr int BSLOT = ((GCAP * BPITCH + 127) / 128) * 128, NSS = NS / SSF, ASZ = AS * SSF, BSZ = BSLOT * SSF;
};
struct Params {
	const __nv_bfloat16* x;
	const int *ids, *emap;
	const float* gw;
	const uint8_t *w13, *w2;
	const float *gs13, *gs2, *pn1;
	__nv_bfloat16 *inter, *z;
	float* sq;
	__nv_bfloat16* out;
	int* ctr;
	int M, ne;
	float eps;
	device::distributed::PushWorkSpace<8> ws;
	uint32_t rank;
	int push_mode;
};
struct HelpParams : Params {
	const int* help;
	int* help_out;
	const uint8_t *rw13, *rw2;
	const float *rgs13, *rgs2;
	int me, nw, hs;
};
template <class C>
using ParamsOf = std::conditional_t<C::HELP, HelpParams, Params>;
template <bool H, bool W = false>
struct HelpSrc {};
template <>
struct HelpSrc<true> {
	float gs[2][32];
	int8_t src[32];
};
template <>
struct HelpSrc<true, true> : HelpSrc<true> {
	const int* ids;
};
template <class C>
struct Route : HelpSrc<C::HELP, (C::MMAXC > 512)> {
	uint32_t bal[C::NCH][32];
	int base[C::NCH][32];
	uint32_t mask[C::MMAXC];
	int cnt[32], pbase[32], ng[32], vbase[36], eord[32], svb[36];
	uint16_t tok[C::PMAX];
	float coef[8];
	int s_first, s_last, fo_ready;
	uint8_t rko[32];
	int ftbl[36];
	int8_t esl[256];
};
constexpr int HELP_A = 5530, HELP_B = 157;
constexpr int HELP_TILE_ROWS = 96, HELP_TA = 4823, HELP_TB = 9, HELP_TT = 1126;
struct HelpScratch {
	int cnt[256];
	unsigned tp[8];
	unsigned used;
	int8_t own[256];
};
template <class C>
SGL_DEVICE int slot_of(const Params& p, const Route<C>& R, int id) {
	return p.emap == nullptr ? id : (unsigned)id >= (unsigned)p.ne ? -1 : p.ne <= 256 ? R.esl[id] : __ldg(p.emap + id);
}
template <class C>
SGL_DEVICE float gs_of(const Params& p, const Route<C>& R, bool g2, int e) {
	if constexpr (C::HELP) return R.gs[g2][e];
	return g2 ? p.gs2[e] : p.gs13[e];
}
struct HelpPre {
	int own;
	int ee0, ee1;
	float g13, g2;
	float r13, r2;
};
SGL_DEVICE HelpPre help_preload(const HelpParams& p, int tid) {
	HelpPre q{-1, -1, -1, 0.f, 0.f, 0.f, 0.f};
	if (tid < p.ne) q.own = __ldg(p.help + tid);
	if (tid < 32) {
		const int nj = p.nw * p.hs;
		q.ee0 = tid < nj ? __ldg(p.help + 2 * p.ne + tid) : -1;
		q.ee1 = tid + 32 < nj ? __ldg(p.help + 2 * p.ne + tid + 32) : -1;
		q.g13 = __ldg(p.gs13 + tid);
		q.g2 = __ldg(p.gs2 + tid);
		if (tid < p.hs) q.r13 = __ldg(p.rgs13 + tid), q.r2 = __ldg(p.rgs2 + tid);
	}
	return q;
}
template <class C>
__device__ __noinline__ void help_plan(int* help_out, int M, int ne, int nw, int hs, int me, Route<C>* Rp, uint4 ids0, uint4 ids1, int q_own, int q_ee0,
  int q_ee1, float q_g13, float q_g2, float q_r13, float q_r2) {
	const HelpPre q{q_own, q_ee0, q_ee1, q_g13, q_g2, q_r13, q_r2};
	const bool tl = M >= HELP_TILE_ROWS;
	const int ha = tl ? HELP_TA : HELP_A, hb = tl ? HELP_TB : HELP_B, ht = tl ? HELP_TT : 0;
	Route<C>& R = *Rp;
	HelpScratch& h = *reinterpret_cast<HelpScratch*>(R.tok);
	const int tid = threadIdx.x, lane = tid & 31, t0 = (tid >> 5) * 32 + lane;
	if (tid < ne) h.cnt[tid] = 0, h.own[tid] = (int8_t)q.own;
	if (tid < 32) R.src[tid] = -1;
	if (tid < 8) h.tp[tid] = 0;
	if (tid == 0) h.used = 0;
	__syncthreads();
	if (tid < NCONS * 32 && t0 < M) {
		for (const uint32_t v : {ids0.x, ids0.y, ids0.z, ids0.w, ids1.x, ids1.y, ids1.z, ids1.w})
			if (v < (unsigned)ne) atomicAdd(&h.cnt[v], 1);
		if constexpr (C::MMAXC > 512)
			for (int t = t0 + NCONS * 32; t < M; t += NCONS * 32) {
				const uint4 a = *reinterpret_cast<const uint4*>(R.ids + t * 8), b = *reinterpret_cast<const uint4*>(R.ids + t * 8 + 4);
				for (const uint32_t v : {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w})
					if (v < (unsigned)ne) atomicAdd(&h.cnt[v], 1);
			}
	}
	__syncthreads();
	if (tid < NCONS * 32) {
		const int e = tid, c = e < ne ? h.cnt[e] : 0;
		const int o = h.own[e & 255], sl = R.esl[e & 255];
		if (c > 0 && (unsigned)o < (unsigned)nw) atomicAdd(&h.tp[o], (unsigned)(ha + hb * c + ht * ((c + 7) >> 3)) << 9 | 1u);
		const unsigned u = __reduce_or_sync(~0u, c > 0 && sl >= 0 ? 1u << sl : 0u);
		if (lane == 0 && u) atomicOr(&h.used, u);
	}
	__syncthreads();
	if (tid < 32) {
		const unsigned tp = lane < 8 ? h.tp[lane] : 0u;
		int tr = (int)(tp >> 9);
		const unsigned used = h.used;
		const int e0 = (unsigned)q.ee0 < (unsigned)ne ? q.ee0 : -1, e1 = (unsigned)q.ee1 < (unsigned)ne ? q.ee1 : -1;
		const int h0 = lane / hs, h1 = (lane + 32) / hs;
		const int c0 = h.cnt[e0 & 255], c1 = h.cnt[e1 & 255], ow0 = h.own[e0 & 255], ow1 = h.own[e1 & 255];
		const unsigned hp0 = h.tp[h0 & 7], hp1 = h.tp[h1 & 7];
		const int o0 = e0 >= 0 && c0 > 0 ? ow0 : -1, o1 = e1 >= 0 && c1 > 0 ? ow1 : -1;
		const int w0 = o0 >= 0 ? ha + hb * c0 + ht * ((c0 + 7) >> 3) : 0, w1 = o1 >= 0 ? ha + hb * c1 + ht * ((c1 + 7) >> 3) : 0;
		int th0 = (int)(hp0 >> 9), f0 = 32 - (int)(hp0 & 511u), th1 = (int)(hp1 >> 9), f1 = 32 - (int)(hp1 & 511u);
		bool mv0 = false, mv1 = false;
		for (int it = 0; it < 32; ++it) {
			const unsigned kb = __reduce_max_sync(~0u, lane < nw ? (unsigned)tr << 3 | (7 - lane) : 0u);
			const int rb = 7 - (int)(kb & 7), tb = (int)(kb >> 3);
			const int g0 = !mv0 && o0 == rb && h0 != rb && f0 > 0 ? tb - max(tb - w0, th0 + w0) : 0;
			const int g1 = !mv1 && o1 == rb && h1 != rb && f1 > 0 ? tb - max(tb - w1, th1 + w1) : 0;
			const unsigned key = max(g0 > 0 ? (unsigned)g0 << 6 | (63 - lane) : 0u, g1 > 0 ? (unsigned)g1 << 6 | (31 - lane) : 0u);
			const unsigned kg = __reduce_max_sync(~0u, key);
			if (kg == 0) break;
			const int jw = 63 - (int)(kg & 63);
			const unsigned wh = __shfl_sync(~0u, jw >= 32 ? (unsigned)w1 << 3 | (unsigned)h1 : (unsigned)w0 << 3 | (unsigned)h0, jw & 31);
			const int ww = (int)(wh >> 3), hw = (int)(wh & 7);
			tr += (lane == hw ? ww : 0) - (lane == rb ? ww : 0);
			th0 += (h0 == hw ? ww : 0) - (h0 == rb ? ww : 0), f0 -= h0 == hw ? 1 : 0;
			th1 += (h1 == hw ? ww : 0) - (h1 == rb ? ww : 0), f1 -= h1 == hw ? 1 : 0;
			if (lane == (jw & 31)) (jw >= 32 ? mv1 : mv0) = true;
		}
		const unsigned long long mm = (unsigned long long)__ballot_sync(~0u, mv0) | (unsigned long long)__ballot_sync(~0u, mv1) << 32;
		const unsigned long long mine = (hs >= 64 ? ~0ull : ((1ull << hs) - 1) << (me * hs)) & mm;
		const unsigned f = ~used;
		const int j0 = lane, j1 = lane + 32;
		const int s0 = mv0 && h0 == me ? (int)__fns(f, 0, __popcll(mine & ((1ull << j0) - 1)) + 1) : -1;
		const int s1 = mv1 && h1 == me ? (int)__fns(f, 0, __popcll(mine & ((1ull << j1) - 1)) + 1) : -1;
		if (mv0) R.esl[e0] = s0;
		if (mv1) R.esl[e1] = s1;
		if (s0 >= 0) R.src[s0] = j0 - me * hs;
		if (s1 >= 0) R.src[s1] = j1 - me * hs;
		__syncwarp();
		const int j = R.src[lane];
		const float r13 = __shfl_sync(~0u, q.r13, j & 31), r2 = __shfl_sync(~0u, q.r2, j & 31);
		R.gs[0][lane] = j >= 0 ? r13 : q.g13;
		R.gs[1][lane] = j >= 0 ? r2 : q.g2;
	}
	__syncthreads();
	if (blockIdx.x == 0) {
		if (tid < ne) help_out[tid] = R.esl[tid];
		if (tid < 32) help_out[ne + tid] = R.src[tid];
	}
}
template <class C>
struct Lay {
	static constexpr size_t route = (sizeof(Route<C>) + 127) & ~(size_t)127, off_bar = route, off_bring = off_bar + 768;
	static constexpr size_t bpad = 1024, apad = 1024, off_aring = off_bring + bpad + (size_t)C::NB * C::BSZ + apad;
	static constexpr int NA_RAW = (int)((SMEM_MAX - off_aring) / C::ASZ);
	static constexpr int NA = NA_RAW > C::NB ? C::NB : NA_RAW;
	static_assert(NA == C::NB, "the A and B rings share their slot barriers");
	static constexpr size_t total = off_aring + (size_t)NA * C::ASZ;
};
struct Item {
	int type, e, c, ve, ntok, pair0, tok;
};
SGL_DEVICE void cp_async16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory"); }
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
	asm volatile(
	  "{\n"
	  " .reg .pred P1;\n"
	  "LAB_WAIT:\n"
	  " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
	  " @!P1 bra LAB_WAIT;\n"
	  "}\n" ::"r"(bar),
	  "r"(parity)
	  : "memory");
}
SGL_DEVICE void bar_cons() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
SGL_DEVICE int ld_acquire_cta(const int* p) {
	int v;
	asm volatile("ld.acquire.cta.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
SGL_DEVICE uint32_t lds_volatile_u32(const int* p) {
	uint32_t v;
	asm volatile("ld.volatile.shared.b32 %0, [%1];\n" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)));
	return v;
}
SGL_DEVICE void spin_ge(const int* p, int target) {
	while (ld_acquire(p) < target) {}
}
SGL_DEVICE void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
SGL_DEVICE uint32_t scale_mul_lo(uint32_t W) { return __byte_perm(W, 0u, 0x4240) * 16u + 0x73007300u; }
SGL_DEVICE uint32_t scale_mul_hi(uint32_t W) { return __byte_perm(W, 0u, 0x4341) * 16u + 0x73007300u; }
SGL_DEVICE void lds_words4(const unsigned char* p, uint32_t (&w)[4]) {
	const uint4 v = *reinterpret_cast<const uint4*>(p);
	w[0] = v.x;
	w[1] = v.y;
	w[2] = v.z;
	w[3] = v.w;
}
SGL_DEVICE uint32_t gdesc_lo(uint32_t saddr) { return ((saddr & 0x3FFFFu) >> 4) | (1u << 16); }
constexpr uint32_t GDESC_HI = 64u | (1u << 30);
template <class C>
SGL_DEVICE int grp_sh(int cnt) {
	return cnt > C::GCAP ? C::GWSH : C::GCSH;
}
constexpr int NB_TBL = 2;
constexpr int NB_SCAT = 3;
constexpr int NB_RANK = 4;
SGL_DEVICE void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
template <class C>
__device__ void route_ballots(const Params& p, Route<C>& R, const uint4 ids0, const uint4 ids1) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int M = p.M;
	const int nch = (M + 31) >> 5;
	if (warp >= NCONS) return;
	for (int ch = warp; ch < nch; ch += NCONS) {
		const int t = ch * 32 + lane;
		uint32_t mask = 0;
		if (t < M) {
			const uint4 a = ch == warp ? ids0 : *reinterpret_cast<const uint4*>(p.ids + t * 8),
			            b = ch == warp ? ids1 : *reinterpret_cast<const uint4*>(p.ids + t * 8 + 4);
			const int idv[8] = {(int)a.x, (int)a.y, (int)a.z, (int)a.w, (int)b.x, (int)b.y, (int)b.z, (int)b.w};
			for (int s = 0; s < 8; ++s) {
				const int id = slot_of(p, R, idv[s]);
				if ((unsigned)id < 32u) mask |= 1u << id;
			}
			R.mask[t] = mask;
		}
		uint32_t x = mask;
		for (int j = 16; j >= 1; j >>= 1) {
			const uint32_t m = 0xFFFFFFFFu / ((1u << j) + 1);
			const uint32_t t = __shfl_xor_sync(0xffffffffu, x, j);
			x = (lane & j) ? ((x & ~m) | ((t & ~m) >> j)) : ((x & m) | ((t & m) << j));
		}
		R.bal[ch][lane] = x;
	}
}
struct HeadRegs {
	int cnt, ng, vb, pb, sv, nve;
};
template <class C>
__device__ void head_tables(Route<C>& R, int nch, HeadRegs& H) {
	const int lane = threadIdx.x & 31;
	uint32_t b[C::NCH];
	for (int ch = 0; ch < C::NCH; ++ch) b[ch] = (ch < nch) ? R.bal[ch][lane] : 0u;
	int run = 0;
	for (int ch = 0; ch < C::NCH; ++ch) {
		if (ch < nch) R.base[ch][lane] = run;
		run += __popc(b[ch]);
	}
	const int cnt = run;
	const int sh = grp_sh<C>(cnt);
	const int ng = (cnt + (1 << sh) - 1) >> sh;
	int v = cnt, vg = ng;
	for (int o = 1; o < 32; o <<= 1) {
		const int a = __shfl_up_sync(0xffffffffu, v, o);
		const int bb = __shfl_up_sync(0xffffffffu, vg, o);
		if (lane >= o) {
			v += a;
			vg += bb;
		}
	}
	const int pb = v - cnt, vb = vg - ng;
	const int nve = __shfl_sync(0xffffffffu, vg, 31);
	R.cnt[lane] = cnt;
	R.ng[lane] = ng;
	R.pbase[lane] = pb;
	R.vbase[lane] = vb;
	__syncwarp();
	nb_arrive(NB_TBL, 32 * ((nch < NCONS ? nch : NCONS) + 2));
	int sv;
	{
		const int full = cnt >> sh, rem = cnt - (full << sh);
		const int cost = full * (1 << (sh - 3)) + ((rem + 7) >> 3);
		int rank = 0;
		sv = 0;
#pragma unroll 1
		for (int k0 = 0; k0 < 32; k0 += 8) {
			for (int kk = 0; kk < 8; ++kk) {
				const int k = k0 + kk;
				const int ck = __shfl_sync(0xffffffffu, cost, k);
				const int nk = __shfl_sync(0xffffffffu, ng, k);
				const bool ahead = (ck > cost) || (ck == cost && k < lane);
				rank += ahead;
				sv += ahead ? nk : 0;
			}
		}
		R.eord[rank] = lane;
		R.rko[lane] = (uint8_t)rank;
		R.svb[rank] = sv;
	}
	if (lane == 31) {
		R.vbase[32] = vg;
		R.svb[32] = vg;
	}
	H.cnt = cnt;
	H.ng = ng;
	H.vb = vb;
	H.pb = pb;
	H.sv = sv;
	H.nve = nve;
	__syncwarp();
	nb_arrive(NB_RANK, 64);
}
template <class C>
SGL_DEVICE void set_group(Item& it, int cnt, int pb, int g) {
	const int sh = grp_sh<C>(cnt);
	const int left = cnt - (g << sh);
	it.ntok = left < (1 << sh) ? left : (1 << sh);
	it.pair0 = pb + (g << sh);
}
template <class C>
SGL_DEVICE bool decode_first_reg(const HeadRegs& H, int tau, Item& it) {
	if (tau >= C::NC1 * H.nve) return false;
	const int lo_t = C::NC1 * H.sv, hi_t = lo_t + C::NC1 * H.ng;
	const uint32_t m = __ballot_sync(0xffffffffu, H.ng > 0 && lo_t <= tau && tau < hi_t);
	const int e = __ffs(m) - 1;
	const int sv = __shfl_sync(0xffffffffu, H.sv, e), ng = __shfl_sync(0xffffffffu, H.ng, e), cnt = __shfl_sync(0xffffffffu, H.cnt, e);
	const int vb = __shfl_sync(0xffffffffu, H.vb, e), pb = __shfl_sync(0xffffffffu, H.pb, e);
	const int rem2 = tau - C::NC1 * sv;
	const int c = rem2 / ng;
	const int g = rem2 - c * ng;
	it.type = 0;
	it.e = e;
	it.c = c;
	it.ve = vb + g;
	it.tok = 0;
	set_group<C>(it, cnt, pb, g);
	return true;
}
template <class C>
__device__ void route_scatter(const Params& p, Route<C>& R) {
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int M = p.M;
	const int nch = (M + 31) >> 5;
	const int nchw = nch < NCONS ? nch : NCONS;
	if (warp >= nchw) return;
	named_barrier(NB_TBL, 32 * (nchw + 2));
	for (int ch = warp; ch < nch; ch += NCONS) {
		const int t = ch * 32 + lane;
		if (t >= M) continue;
		uint32_t m = R.mask[t];
		while (m) {
			const int e = __ffs(m) - 1;
			m &= m - 1;
			const int pos = R.base[ch][e] + __popc(R.bal[ch][e] & ((1u << lane) - 1u));
			R.tok[R.pbase[e] + pos] = (uint16_t)t;
		}
	}
	nb_arrive(NB_SCAT, 32 * (nchw + 3));
}
template <class C>
SGL_DEVICE void decode_item(const Route<C>& R, int tau, Item& it) {
	const int NVE = R.vbase[32];
	const int T1 = C::NC1 * NVE, T2 = C::NC2 * NVE;
	if (tau >= T1 + T2) {
		it.type = 2;
		it.tok = tau - T1 - T2;
		it.ntok = it.tok & (C::FS - 1);
		it.tok >>= C::FSH;
		while (ld_acquire_cta(&R.fo_ready) == 0) {}
		it.tok = reinterpret_cast<const uint16_t*>(R.mask)[it.tok];
		return;
	}
	int NC, rem;
	if (tau < T1) {
		it.type = 0;
		NC = C::NC1;
		rem = tau;
	} else {
		it.type = 1;
		NC = C::NC2;
		rem = tau - T1;
	}
	int lo = 0, hi = 31;
	while (lo < hi) {
		const int mid = (lo + hi + 1) >> 1;
		if (NC * R.svb[mid] <= rem)
			lo = mid;
		else
			hi = mid - 1;
	}
	const int e = R.eord[lo];
	const int rem2 = rem - NC * R.svb[lo];
	const int ng = R.ng[e];
	const int c = rem2 / ng;
	const int g = rem2 - c * ng;
	it.e = e;
	it.c = c;
	it.ve = R.vbase[e] + g;
	set_group<C>(it, R.cnt[e], R.pbase[e], g);
}
template <class C, int NT, bool ER = false>
SGL_DEVICE void compute_stage(const unsigned char* sa, const unsigned char* sb, int warp, int lane, float (&acc)[2][NT][4], uint32_t ebar = 0) {
	static_assert(!ER || NT * 8 <= C::GCAP, "early slot release: narrow items");
	const unsigned char* sA = sa + warp * 2304;
	const unsigned char* scp = sA + 2048 + (lane >> 2) * 16 + (lane & 3) * 4;
	const uint32_t W0 = *reinterpret_cast<const uint32_t*>(scp);
	const uint32_t W1 = *reinterpret_cast<const uint32_t*>(scp + 128);
	const int BPX = C::BPITCH;
	const uint32_t bbase = smem_u32(sb) + (lane & 7) * BPX + (lane >> 3) * 16;
	uint32_t aw[2][2][4];
	uint32_t b[2][2][NT][4];
	if constexpr (ER) {
		for (int q = 0; q < 2; ++q)
			for (int s = 0; s < 2; ++s) lds_words4(sA + q * 1024 + s * 512 + lane * 16, aw[q][s]);
		for (int q = 0; q < 2; ++q)
			for (int jp = 0; jp < 2; ++jp)
				for (int t = 0; t < NT; ++t) ldsm_x4(b[q][jp][t], bbase + t * 8 * BPX + (q * 4 + jp * 2) * 32);
		__syncwarp();
		if (lane == 0) mbar_arrive(ebar);
	}
	uint32_t mine[4];
	mine[0] = scale_mul_lo(W0);
	mine[1] = scale_mul_hi(W0);
	mine[2] = scale_mul_lo(W1);
	mine[3] = scale_mul_hi(W1);
	for (int q = 0; q < 2; ++q) {
		if constexpr (!ER)
			for (int s = 0; s < 2; ++s) lds_words4(sA + q * 1024 + s * 512 + lane * 16, aw[q][s]);
		uint32_t got[2][4];
		for (int jp = 0; jp < 2; ++jp)
			for (int k = 0; k < 4; ++k) got[jp][k] = __shfl_sync(0xffffffffu, mine[k], 2 * q + jp, 4);
		for (int jp = 0; jp < 2; ++jp) {
			if constexpr (!ER)
				for (int t = 0; t < NT; ++t) ldsm_x4(b[q][jp][t], bbase + t * 8 * BPX + (q * 4 + jp * 2) * 32);
			for (int h = 0; h < 2; ++h) {
				const int jj = jp * 2 + h;
				for (int s = 0; s < 2; ++s) {
					uint32_t a[4];
					dequant_fragment(aw[q][s][jj], got[jp][s * 2 + h], a);
					for (int t = 0; t < NT; ++t) {
						float (&d)[4] = acc[s][t];
						cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
						  d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[q][jp][t][h * 2], b[q][jp][t][h * 2 + 1], d[0], d[1], d[2], d[3]);
					}
				}
			}
		}
	}
}
struct Ring {
	uint32_t fullA, emptyA;
	unsigned char* aring;
	unsigned char* bring;
	int slotA, phA;
};
struct Bars {
	uint32_t qfull, qempty, sigfull, sigempty;
	volatile int* qdesc;
	volatile int* sig;
};
SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void prefetch_l2(const void* ptr, uint32_t bytes) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(ptr), "r"(bytes) : "memory"); }
SGL_DEVICE uint64_t pol_evict_first() {
	uint64_t p;
	asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
	return p;
}
SGL_DEVICE void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(dst), "l"(src), "r"(bytes),
	  "r"(bar), "l"(pol)
	  : "memory");
}
SGL_DEVICE void unpack_item(int d0, int d1, int d2, int d3, Item& it) {
	it.type = d0 & 3;
	it.e = (d0 >> 2) & 31;
	it.ntok = (d0 >> 8) & 255;
	it.c = d1;
	it.tok = d1;
	it.ve = d2;
	it.pair0 = d3;
}
SGL_DEVICE void red_release_add(int* p) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(1) : "memory"); }
template <class C>
SGL_DEVICE void push_signal(const Bars& bs, int idx, int u, int lane, uint32_t seq) {
	const uint32_t slot = seq & (SQN - 1), par = (seq / SQN) & 1;
	if (u == 0 && lane == 0) {
		mbar_wait(bs.sigempty + 8 * slot, par ^ 1);
		bs.sig[slot] = idx;
	}
	__syncwarp();
	if (lane == 0) mbar_arrive(bs.sigfull + 8 * slot);
}
template <int NT>
SGL_DEVICE void acc_fence2(float (&a0)[NT][4], float (&a1)[NT][4]) {
	for (int t = 0; t < NT; ++t)
		for (int c = 0; c < 4; ++c) {
			asm volatile("" : "+f"(a0[t][c])::"memory");
			asm volatile("" : "+f"(a1[t][c])::"memory");
		}
}
template <class C, int NT>
SGL_DEVICE void kloop_wg(Ring& rg, float (&acc0)[NT][4], float (&acc1)[NT][4], int warp, int lane) {
	constexpr int NA = Lay<C>::NA;
	acc_fence2<NT>(acc0, acc1);
#pragma unroll 1
	for (int st = 0; st < C::NS; ++st) {
		mbar_wait(rg.fullA + 8 * rg.slotA, rg.phA);
		cutlass::arch::fence_view_async_shared();
		const int cur = __shfl_sync(0xffffffffu, rg.slotA, 0);
		const unsigned char* sA = rg.aring + cur * C::ASZ + warp * 2304;
		const uint32_t dl0 = gdesc_lo(smem_u32(rg.aring + cur * C::ASZ + A_STAGE));
		const uint32_t dl1 = gdesc_lo(smem_u32(rg.bring + cur * C::BSZ));
		if (++rg.slotA == NA) {
			rg.slotA = 0;
			rg.phA ^= 1;
		}
		uint32_t mine[4];
		{
			const unsigned char* scp = sA + 2048 + (lane >> 2) * 16 + (lane & 3) * 4;
			const uint32_t W0 = *reinterpret_cast<const uint32_t*>(scp);
			const uint32_t W1 = *reinterpret_cast<const uint32_t*>(scp + 128);
			mine[0] = scale_mul_lo(W0);
			mine[1] = scale_mul_hi(W0);
			mine[2] = scale_mul_lo(W1);
			mine[3] = scale_mul_hi(W1);
		}
#pragma unroll
		for (int q = 0; q < 2; ++q) {
			uint32_t aw[2][4];
			for (int s = 0; s < 2; ++s) lds_words4(sA + q * 1024 + s * 512 + lane * 16, aw[s]);
			uint32_t ab[2][2][2][4];
			for (int jp = 0; jp < 2; ++jp) {
				uint32_t mp[2][2];
				for (int s = 0; s < 2; ++s) {
					mp[s][0] = __shfl_sync(0xffffffffu, mine[s * 2], 2 * q + jp, 4);
					mp[s][1] = __shfl_sync(0xffffffffu, mine[s * 2 + 1], 2 * q + jp, 4);
				}
				for (int h = 0; h < 2; ++h) {
					const int jj = jp * 2 + h;
					for (int s = 0; s < 2; ++s) dequant_fragment(aw[s][jj], mp[s][h], ab[jp][h][s]);
				}
			}
			cute::warpgroup_arrive();
			for (int jp = 0; jp < 2; ++jp)
				for (int h = 0; h < 2; ++h) {
					const uint32_t dlo = (q ? dl1 : dl0) + (uint32_t)(((jp * 2 + h) * 32) >> 4);
					const uint32_t (&x)[4] = ab[jp][h][0], (&y)[4] = ab[jp][h][1];
					wgmma_rs<8 * NT>(acc0, x, uint64_t{GDESC_HI} << 32 | dlo);
					wgmma_rs<8 * NT>(acc1, y, uint64_t{GDESC_HI} << 32 | dlo);
				}
			cute::warpgroup_commit_batch();
		}
		cute::warpgroup_wait<0>();
		__syncwarp();
		if (lane == 0) mbar_arrive(rg.emptyA + 8 * cur);
	}
	acc_fence2<NT>(acc0, acc1);
}
template <class C, int NTL, int N>
SGL_DEVICE void epi_gemm1(const Params& p, const Item& it, const float (&acc)[2][N][4], int tb, float gsc, int u, int lane) {
	constexpr int U = C::U;
	const int ntok = it.ntok;
	for (int tl = 0; tl < NTL; ++tl) {
		for (int half = 0; half < 2; ++half) {
			for (int cb = 0; cb < 2; ++cb) {
				const float gate = bf16rg(bf16rg(acc[0][tl][half * 2 + cb]) * gsc);
				const float up = bf16rg(bf16rg(acc[1][tl][half * 2 + cb]) * gsc);
				const float v = silu_mul(gate, up);
				const int col = (tb + tl) * 8 + 2 * (lane & 3) + cb;
				const int ch = it.c * (16 * U) + u * 16 + (lane >> 2) + half * 8;
				if (col < ntok) p.inter[(size_t)(it.pair0 + col) * 4096 + ch] = __float2bfloat16(v);
			}
		}
	}
}
template <class C, int NTL, int N>
SGL_DEVICE void epi_gemm2(const Params& p, const Item& it, const float (&acc)[2][N][4], int tb, float gsc, const float (&w1v)[4], int u, int lane) {
	constexpr int U = C::U;
	const int ntok = it.ntok;
	float colsq[NTL][2];
	for (int tl = 0; tl < NTL; ++tl) {
		colsq[tl][0] = 0.f;
		colsq[tl][1] = 0.f;
	}
	for (int s = 0; s < 2; ++s) {
		for (int half = 0; half < 2; ++half) {
			const int row = it.c * (32 * U) + u * 32 + s * 16 + (lane >> 2) + half * 8;
			const float w1 = w1v[s * 2 + half];
			for (int tl = 0; tl < NTL; ++tl) {
				for (int cb = 0; cb < 2; ++cb) {
					const float yr_ = bf16rg(bf16rg(acc[s][tl][half * 2 + cb]) * gsc);
					const float v = yr_ * w1;
					const int col = (tb + tl) * 8 + 2 * (lane & 3) + cb;
					if (col < ntok) p.z[(size_t)(it.pair0 + col) * 4096 + row] = __float2bfloat16(yr_);
					colsq[tl][cb] += v * v;
				}
			}
		}
	}
	for (int tl = 0; tl < NTL; ++tl) {
		for (int cb = 0; cb < 2; ++cb) {
			float x = colsq[tl][cb];
			x += __shfl_xor_sync(0xffffffffu, x, 4);
			x += __shfl_xor_sync(0xffffffffu, x, 8);
			x += __shfl_xor_sync(0xffffffffu, x, 16);
			const int col = (tb + tl) * 8 + 2 * lane + cb;
			if (lane < 4 && col < ntok) p.sq[(size_t)(it.pair0 + col) * 128 + it.c * U + u] = x;
		}
	}
}
template <int NT>
SGL_DEVICE float (&slab_prefix(float (&a)[16][4])) [NT][4] { return *reinterpret_cast<float (*)[NT][4]>(&a[0][0]); } template <class C>
                                                   SGL_DEVICE
  float item_scales(const Params& p, const Route<C>& R, const Item& it, bool G2, int u, int lane, float (&w1v)[4]) {
	constexpr int U = C::U;
	float gsc = 0.f;
	if (!G2) {
		gsc = gs_of<C>(p, R, false, it.e);
	} else {
		gsc = gs_of<C>(p, R, true, it.e);
		for (int s = 0; s < 2; ++s)
			for (int half = 0; half < 2; ++half) w1v[s * 2 + half] = p.pn1[it.c * (32 * U) + u * 32 + s * 16 + (lane >> 2) + half * 8];
	}
	return gsc;
}
template <class C>
__device__ void consume_wide(const Params& p, const Route<C>& R, const Item& it, Ring& rg, const Bars& bs, uint32_t itemseq) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int u = warp;
	const bool G2 = (it.type == 1);
	float w1v[4] = {0.f, 0.f, 0.f, 0.f};
	float gsc = item_scales<C>(p, R, it, G2, u, lane, w1v);
	float acc[2][16][4] = {};
	const int ntok = it.ntok;
	if (ntok > 56)
		kloop_wg<C, 8>(rg, slab_prefix<8>(acc[0]), slab_prefix<8>(acc[1]), warp, lane);
	else if (ntok > 48)
		kloop_wg<C, 7>(rg, slab_prefix<7>(acc[0]), slab_prefix<7>(acc[1]), warp, lane);
	else if (ntok > 40)
		kloop_wg<C, 6>(rg, slab_prefix<6>(acc[0]), slab_prefix<6>(acc[1]), warp, lane);
	else
		kloop_wg<C, 5>(rg, slab_prefix<5>(acc[0]), slab_prefix<5>(acc[1]), warp, lane);
	gsc *= 256.f;
	const int ntiles = (ntok + 7) >> 3;
	const auto tiles = [&](auto epi) {
#pragma unroll 1
		for (int tb = 0; tb < ntiles; tb += 4) {
			epi(tb);
			for (int t = 0; t < 12; ++t)
				for (int s = 0; s < 2; ++s)
					for (int c = 0; c < 4; ++c) acc[s][t][c] = acc[s][t + 4][c];
		}
	};
	if (!G2)
		tiles([&](int tb) { epi_gemm1<C, 4>(p, it, acc, tb, gsc, u, lane); });
	else
		tiles([&](int tb) { epi_gemm2<C, 4>(p, it, acc, tb, gsc, w1v, u, lane); });
	push_signal<C>(bs, (G2 ? CTR_DONE2 : CTR_DONE1) + it.ve, u, lane, itemseq);
}
template <class C, int NT>
__device__ void consume_gemm(const Params& p, Route<C>& R, const Item& it, Ring& rg, const Bars& bs, uint32_t itemseq) {
	const bool G2 = it.type == 1;
	constexpr int NA = Lay<C>::NA;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int u = warp;
	float w1v[4] = {0.f, 0.f, 0.f, 0.f};
	float gsc = item_scales<C>(p, R, it, G2, u, lane, w1v);
	float acc[2][NT][4] = {};
	const unsigned char* aring_k = reinterpret_cast<const unsigned char*>(__cvta_shared_to_generic((size_t)lds_volatile_u32(&R.s_first)));
	const unsigned char* bring_k = reinterpret_cast<const unsigned char*>(__cvta_shared_to_generic((size_t)lds_volatile_u32(&R.s_last)));
	for (int st = 0; st < C::NSS; ++st) {
		mbar_wait(rg.fullA + 8 * rg.slotA, rg.phA);
		const int sB = rg.slotA;
		constexpr bool useER = NT >= 3;
#pragma unroll
		for (int sub = 0; sub < (useER ? C::SSF - 1 : C::SSF); ++sub)
			compute_stage<C, NT>(aring_k + rg.slotA * C::ASZ + sub * C::AS, bring_k + sB * C::BSZ + sub * C::BSLOT, warp, lane, acc);
		if constexpr (useER) {
			compute_stage<C, NT, true>(
			  aring_k + rg.slotA * C::ASZ + (C::SSF - 1) * C::AS, bring_k + sB * C::BSZ + (C::SSF - 1) * C::BSLOT, warp, lane, acc, rg.emptyA + 8 * rg.slotA);
		} else {
			__syncwarp();
			if (lane == 0) mbar_arrive(rg.emptyA + 8 * rg.slotA);
		}
		if (++rg.slotA == NA) {
			rg.slotA = 0;
			rg.phA ^= 1;
		}
	}
	gsc *= 256.f;
	if (!G2)
		epi_gemm1<C, NT>(p, it, acc, 0, gsc, u, lane);
	else
		epi_gemm2<C, NT>(p, it, acc, 0, gsc, w1v, u, lane);
	push_signal<C>(bs, (G2 ? CTR_DONE2 : CTR_DONE1) + it.ve, u, lane, itemseq);
}
template <int NW>
SGL_DEVICE void ld_words(const uint32_t* ptr, uint32_t (&w)[NW]) {
	static_assert(NW == 4, "one 16-byte access");
	const uint4 v = __ldcg(reinterpret_cast<const uint4*>(ptr));
	w[0] = v.x;
	w[1] = v.y;
	w[2] = v.z;
	w[3] = v.w;
}
template <int NW>
SGL_DEVICE void st_words(uint32_t* ptr, const uint32_t (&w)[NW]) {
	*reinterpret_cast<uint4*>(ptr) = make_uint4(w[0], w[1], w[2], w[3]);
}
SGL_DEVICE void reset_counters(const Params& p, int lane) {
	for (int i = lane * 4; i < CTR_N; i += 128) *reinterpret_cast<int4*>(p.ctr + i) = make_int4(0, 0, 0, 0);
	if (lane == 0) p.ctr[CTR_TICKET] = (int)gridDim.x;
}
SGL_DEVICE void take_exit_ticket(const Params& p, const Bars* bsp, uint32_t nq, int& exit_prev) {
	const uint32_t qs = nq & (QD - 1);
	if (mbar_try_wait(bsp->qfull + 8 * qs, (nq / QD) & 1) && bsp->qdesc[qs * 4 + 0] < 0) exit_prev = atomicAdd(p.ctr + CTR_EXIT, 1);
}
SGL_DEVICE void publish_exit(const Params& p, int exit_prev, int lane, volatile int* cta_exit) {
	const int pv = __shfl_sync(0xffffffffu, exit_prev, 0);
	if (pv == (int)gridDim.x - 1) reset_counters(p, lane);
	if (lane == 0 && pv >= 0) cta_exit[1] = (pv == (int)gridDim.x - 1) ? (int)gridDim.x : pv;
}
template <class C>
__device__ void finalize_item(const Params& p, Route<C>& R, int t, int sl, volatile int* cta_exit, const Bars* bsp, uint32_t nq) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	int pairs[8];
	int ves[8];
	float wts[8];
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		const int e = slot_of(p, R, p.ids[t * 8 + s]);
		if ((unsigned)e < 32u) {
			const int ch = t >> 5;
			const int pos = R.base[ch][e] + __popc(R.bal[ch][e] & ((1u << (t & 31)) - 1u));
			pairs[s] = R.pbase[e] + pos;
			ves[s] = R.vbase[e] + (pos >> grp_sh<C>(R.cnt[e]));
			wts[s] = p.gw[t * 8 + s];
		} else {
			pairs[s] = -1;
			ves[s] = 0;
			wts[s] = 0.f;
		}
	}
	int my_pair = -1, my_ve = 0;
	float my_w = 0.f;
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		if (s == warp) {
			my_pair = pairs[s];
			my_ve = ves[s];
			my_w = wts[s];
		}
	}
	constexpr int NW = 8 / C::FS;
	const int w0 = sl * (2048 / C::FS) + tid * NW;
	float pw[2 * NW];
	for (int k = 0; k < 2 * NW; ++k) pw[k] = p.pn1[2 * w0 + k];
	if (my_pair >= 0) spin_ge(p.ctr + CTR_DONE2 + my_ve, C::NC2);
	bar_cons();
	int exit_prev = -1;
	if (tid == 0) take_exit_ticket(p, bsp, nq, exit_prev);
	uint32_t zw[8][NW];
	for (int s = 0; s < 8; ++s)
		if (pairs[s] >= 0) ld_words<NW>(reinterpret_cast<const uint32_t*>(p.z) + (size_t)pairs[s] * 2048 + w0, zw[s]);
	if (my_pair >= 0) {
		float v = 0.f;
		for (int i = 0; i < 4; ++i) v += __ldcg(p.sq + (size_t)my_pair * 128 + lane + 32 * i);
		for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
		if (lane == 0) R.coef[warp] = my_w * rsqrtf(v * (1.f / 4096.f) + p.eps);
	}
	bar_cons();
	float av[2 * NW];
	for (int k = 0; k < 2 * NW; ++k) av[k] = 0.f;
	for (int s = 0; s < 8; ++s) {
		if (pairs[s] >= 0) {
			const float cf = R.coef[s];
			for (int k = 0; k < NW; ++k) {
				const __nv_bfloat162 zb = *reinterpret_cast<const __nv_bfloat162*>(&zw[s][k]);
				const float2 f = __bfloat1622float2(zb);
				av[2 * k] += cf * (f.x * pw[2 * k]);
				av[2 * k + 1] += cf * (f.y * pw[2 * k + 1]);
			}
		}
	}
	uint32_t ow[NW];
	for (int k = 0; k < NW; ++k) {
		const __nv_bfloat162 ob = __floats2bfloat162_rn(av[2 * k], av[2 * k + 1]);
		ow[k] = *reinterpret_cast<const uint32_t*>(&ob);
	}
	if (C::MMAXC > 512 || p.push_mode == 0) {
		st_words<NW>(reinterpret_cast<uint32_t*>(p.out) + (size_t)t * 2048 + w0, ow);
	} else {
		const uint32_t vid = t * 512 + (w0 >> 2), chunk_vecs = p.M * 64, dst = p.push_mode == 2 ? vid / chunk_vecs : 8;
		const size_t slot = p.rank * p.ws.slot_bytes + (p.ws.counter[0].get() & 1u) * size_t{p.ws.slot_bytes} * 8;
		device::AlignedVector<bf16x2_t, 4> v = *reinterpret_cast<const device::AlignedVector<bf16x2_t, 4>*>(ow);
		device::distributed::LamportTrait<bf16_t, 8, 4>::clear_pos_zero(v.data());
		if (dst == p.rank)
			st_words<NW>(reinterpret_cast<uint32_t*>(p.out) + (size_t)t * 2048 + w0, ow);
		else if (dst < 8)
			device::ptx::st_relaxed_16B(v, p.ws.workspaces[dst] + slot, vid - dst * chunk_vecs);
		else if (p.ws.mc_workspace != nullptr)
			device::ptx::st_multimem_16B(v, p.ws.mc_workspace + slot, vid);
		else
			for (uint32_t i = 0; i < 8; ++i) device::ptx::st_relaxed_16B(v, p.ws.workspaces[i] + slot, vid);
	}
	if (warp == 0) publish_exit(p, exit_prev, lane, cta_exit);
	bar_cons();
}
template <class C>
__device__ void consumer_main(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, volatile int* cta_exit) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int u = warp;
	uint32_t seqQ = 0, itemseq = 0;
	for (;;) {
		const uint32_t qs = seqQ & (QD - 1);
		mbar_wait(bs.qfull + 8 * qs, (seqQ / QD) & 1);
		const int d0 = bs.qdesc[qs * 4 + 0], d1 = bs.qdesc[qs * 4 + 1], d2 = bs.qdesc[qs * 4 + 2], d3 = bs.qdesc[qs * 4 + 3];
		__syncwarp();
		if (lane == 0) mbar_arrive(bs.qempty + 8 * qs);
		++seqQ;
		if (d0 < 0) break;
		Item it;
		unpack_item(d0, d1, d2, d3, it);
		if (it.type == 2) {
			finalize_item<C>(p, R, it.tok, it.ntok, cta_exit, &bs, seqQ);
		} else if (it.ntok > C::GCAP) {
			consume_wide<C>(p, R, it, rg, bs, itemseq);
			++itemseq;
		} else {
			if (it.ntok > 8 && it.ntok <= 16)
				consume_gemm<C, 2>(p, R, it, rg, bs, itemseq);
			else if (it.ntok > 16 && it.ntok <= 24)
				consume_gemm<C, 3>(p, R, it, rg, bs, itemseq);
			else if (it.ntok > 24)
				consume_gemm<C, 4>(p, R, it, rg, bs, itemseq);
			else
				consume_gemm<C, 1>(p, R, it, rg, bs, itemseq);
			++itemseq;
		}
	}
	push_signal<C>(bs, -1, u, lane, itemseq);
	bar_cons();
	if (warp == 0) {
		int prev = -1;
		if (lane == 0) prev = (cta_exit[1] >= 0) ? (int)cta_exit[1] : atomicAdd(p.ctr + CTR_EXIT, 1);
		prev = __shfl_sync(0xffffffffu, prev, 0);
		if (prev == (int)gridDim.x - 1) reset_counters(p, lane);
	}
}
template <class C>
__device__ void build_fin_order(const Params& p, Route<C>& R) {
	const int lane = threadIdx.x & 31;
	const int M = p.M;
	const int nch = (M + 31) >> 5;
	constexpr int NCHM = C::MMAXC / 32;
	uint16_t* fo = reinterpret_cast<uint16_t*>(R.mask);
	int* tbl = R.ftbl;
	int key[NCHM];
	for (int ch = 0; ch < NCHM; ++ch) {
		int k = 32;
		const int t = ch * 32 + lane;
		if (ch < nch && t < M) {
			uint32_t m = R.mask[t];
			k = 0;
			while (m) {
				const int e = __ffs(m) - 1;
				m &= m - 1;
				k = max(k, (int)R.rko[e]);
			}
		}
		key[ch] = k;
	}
	__syncwarp();
	tbl[lane] = 0;
	if (lane == 0) tbl[32] = 0;
	__syncwarp();
	for (int ch = 0; ch < NCHM; ++ch) {
		if (ch >= nch) continue;
		const int k = key[ch];
		const uint32_t mm = __match_any_sync(0xffffffffu, k);
		if (k < 32 && lane == __ffs(mm) - 1) atomicAdd(&tbl[k], __popc(mm));
	}
	__syncwarp();
	const int v = tbl[lane];
	int run = v;
	for (int o = 1; o < 32; o <<= 1) {
		const int a = __shfl_up_sync(0xffffffffu, run, o);
		if (lane >= o) run += a;
	}
	__syncwarp();
	tbl[lane] = run - v;
	__syncwarp();
#pragma unroll
	for (int ch = 0; ch < NCHM; ++ch) {
		if (ch >= nch) continue;
		const int k = key[ch];
		const uint32_t mm = __match_any_sync(0xffffffffu, k);
		const int leader = __ffs(mm) - 1;
		int base = 0;
		if (lane == leader && k < 32) base = atomicAdd(&tbl[k], __popc(mm));
		base = __shfl_sync(0xffffffffu, base, leader);
		if (k < 32) fo[base + __popc(mm & ((1u << lane) - 1u))] = (uint16_t)(ch * 32 + lane);
	}
	__syncwarp();
	if (lane == 0) asm volatile("st.release.cta.b32 [%0], %1;\n" ::"l"(&R.fo_ready), "r"(1) : "memory");
}
template <class C>
__device__ void signal_warp(const Params& p, Route<C>& R, const Bars& bs) {
	const int lane = threadIdx.x & 31;
	build_fin_order<C>(p, R);
	uint32_t seq = 0;
	for (;;) {
		const uint32_t slot = seq & (SQN - 1);
		mbar_wait(bs.sigfull + 8 * slot, (seq / SQN) & 1);
		const int idx = bs.sig[slot];
		__syncwarp();
		if (idx < 0) break;
		if (lane == 0) {
			mbar_arrive(bs.sigempty + 8 * slot);
			red_release_add(p.ctr + idx);
		}
		++seq;
	}
}
template <class C>
__device__ void a_producer(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, int total, int tfirst, bool pre, const Item& itpre, int* tkp) {
	constexpr int NA = Lay<C>::NA;
	const int lane = threadIdx.x & 31;
	uint32_t seqQ = 0;
	int slot = 0, ph = 0;
	const uint64_t polW = pol_evict_first();
	int ticket = __shfl_sync(0xffffffffu, tfirst, 0);
	for (;;) {
		const uint32_t qs = seqQ & (QD - 1);
		mbar_wait(bs.qempty + 8 * qs, ((seqQ / QD) & 1) ^ 1);
		const bool live = ticket < total;
		Item it = {};
		int d0 = -1, d1 = 0, d2 = 0, d3 = 0;
		if (live) {
			if (seqQ == 0 && pre)
				it = itpre;
			else
				decode_item<C>(R, ticket, it);
			d0 = it.type | (it.e << 2) | (it.ntok << 8);
			d1 = it.type == 2 ? it.tok : it.c;
			d2 = it.ve;
			d3 = it.pair0;
		}
		if (lane == 0) {
			bs.qdesc[qs * 4 + 0] = d0;
			bs.qdesc[qs * 4 + 1] = d1;
			bs.qdesc[qs * 4 + 2] = d2;
			bs.qdesc[qs * 4 + 3] = d3;
			mbar_arrive(bs.qfull + 8 * qs);
		}
		++seqQ;
		if (!live) break;
		int tdraw = 0;
		if (it.type == 2) {
			if (lane == 0) tdraw = atomicAdd(tkp, 1) - (int)gridDim.x;
		} else {
			const uint8_t* WB = it.type == 1 ? p.w2 : p.w13;
			int e = it.e;
			if constexpr (C::HELP)
				if (R.src[e] >= 0) {
					const HelpParams& h = static_cast<const HelpParams&>(p);
					WB = it.type == 1 ? h.rw2 : h.rw13, e = R.src[e];
				}
			const uint8_t* Wb = WB + ((size_t)(e * (it.type == 1 ? C::NC2 : C::NC1) + it.c) * C::NS) * C::AS;
			if (it.ntok > C::GCAP) {
				for (int st = 0; st < C::NS; ++st) {
					if (st == C::NS - 1 && lane == 0) tdraw = atomicAdd(tkp, 1) - (int)gridDim.x;
					if (seqQ == 1 && st >= C::FB && st < NA) mbar_wait(rg.fullA + 8 * (st - C::FB), 0u);
					mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
					if (lane == 0) {
						const uint32_t bar = rg.fullA + 8 * slot;
						const uint32_t dst = smem_u32(rg.aring + slot * C::ASZ);
						mbar_expect_tx(bar, A_STAGE);
						bulk_g2s_hint(dst, Wb + (size_t)st * A_STAGE, A_STAGE, bar, polW);
					}
					if (++slot == NA) {
						slot = 0;
						ph ^= 1;
					}
				}
			} else {
				for (int st = 0; st < C::NSS; ++st) {
					if (st == (C::NS - 9) / C::SSF && lane == 0) tdraw = atomicAdd(tkp, 1) - (int)gridDim.x;
					if (seqQ == 1 && st >= C::FB && st < NA) mbar_wait(rg.fullA + 8 * (st - C::FB), 0u);
					mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
					if (lane == 0) {
						const uint32_t bar = rg.fullA + 8 * slot;
						const uint32_t dst = smem_u32(rg.aring + slot * C::ASZ);
						mbar_expect_tx(bar, C::ASZ);
						bulk_g2s_hint(dst, Wb + (size_t)st * C::ASZ, C::ASZ, bar, polW);
					}
					if (++slot == NA) {
						slot = 0;
						ph ^= 1;
					}
				}
			}
		}
		ticket = __shfl_sync(0xffffffffu, tdraw, 0);
	}
}
template <class C>
SGL_DEVICE void b_item_wide(const Params& p, const Route<C>& R, Ring& rg, const Item& it, int bw, int lane, int& slot, int& ph) {
	static_assert(C::SSF == 2, "wide B producer");
	constexpr int NI = C::GW / 4;
	const int c0 = 2 * bw + (lane >> 4);
	const uint32_t pc = (uint32_t)(lane & 15);
	const char* sbase = reinterpret_cast<const char*>(it.type == 1 ? p.inter : p.x) + pc * 16u;
	const bool g2 = it.type == 1;
	const int r0 = it.pair0 + c0;
	const uint16_t* tk = R.tok + r0;
	const int nrows_i = (it.ntok - c0 + 3) >> 2;
	const uint32_t d0 = (uint32_t)c0 * 128u;
	const uint32_t xo0 = ((pc & 7u) ^ (uint32_t)c0) << 4, xo1 = ((pc & 7u) ^ ((uint32_t)c0 + 4u)) << 4;
	const bool hi = pc >= 8u;
	uint32_t rowoff[NI];
	for (int i = 0; i < NI; ++i) rowoff[i] = (i < nrows_i) ? (g2 ? (uint32_t)(r0 + 4 * i) : (uint32_t)tk[4 * i]) * 8192u : 0u;
	for (int st = 0; st < C::NS; ++st) {
		mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
		const uint32_t dst = (hi ? smem_u32(rg.bring + slot * C::BSZ) : smem_u32(rg.aring + slot * C::ASZ + A_STAGE)) + d0;
		const uint32_t dst0 = dst + xo0, dst1 = dst + xo1;
		for (int i = 0; i < NI; ++i) {
			if (i < nrows_i) cp_async16(((i & 1) ? dst1 : dst0) + (uint32_t)(512 * i), sbase + (rowoff[i] + (uint32_t)(st * 256)));
		}
		cp_async_mbar_arrive(rg.fullA + 8 * slot);
		if (++slot == C::NB) {
			slot = 0;
			ph ^= 1;
		}
	}
}
template <class C>
__device__ void b_producer(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, int bw) {
	constexpr int PPR = 16;
	const int lane = threadIdx.x & 31;
	uint32_t seqQ = 0;
	int slot = 0, ph = 0;
	for (;;) {
		const uint32_t qs = seqQ & (QD - 1);
		mbar_wait(bs.qfull + 8 * qs, (seqQ / QD) & 1);
		const int d0 = bs.qdesc[qs * 4 + 0], d1 = bs.qdesc[qs * 4 + 1], d2 = bs.qdesc[qs * 4 + 2], d3 = bs.qdesc[qs * 4 + 3];
		__syncwarp();
		if (lane == 0) mbar_arrive(bs.qempty + 8 * qs);
		++seqQ;
		if (d0 < 0) break;
		Item it;
		unpack_item(d0, d1, d2, d3, it);
		if (it.type == 2) continue;
		if (it.type == 1) spin_ge(p.ctr + CTR_DONE1 + it.ve, C::NC1);
		if (it.ntok > C::GCAP) {
			b_item_wide<C>(p, R, rg, it, bw, lane, slot, ph);
			continue;
		}
		const int npieces = it.ntok * PPR;
		constexpr int NI = (C::GCAP * PPR + 63) / 64;
		const __nv_bfloat16* rp[NI];
		uint32_t dofs[NI];
		for (int i = 0; i < NI; ++i) {
			const int idx = bw * 32 + lane + 64 * i;
			rp[i] = p.x;
			dofs[i] = 0;
			if (idx >= npieces) continue;
			const int r = idx / PPR, pc = idx & (PPR - 1);
			rp[i] = (it.type == 1 ? p.inter + (size_t)(it.pair0 + r) * 4096 : p.x + (size_t)R.tok[it.pair0 + r] * 4096) + pc * 8;
			dofs[i] = (uint32_t)(r * C::BPITCH + pc * 16);
		}
		const int niter = (npieces - (bw * 32 + lane) + 63) >> 6;
		const uint32_t dbase = smem_u32(rg.bring);
		uint32_t dd[NI];
		for (int i = 0; i < NI; ++i) dd[i] = dbase + dofs[i];
		if constexpr (C::NSS % (2 * C::NB) == 0) {
#pragma unroll 1
			for (int st0 = 0; st0 < C::NSS; st0 += C::NB) {
				const uint32_t phs = (uint32_t)((st0 / C::NB) & 1);
#pragma unroll
				for (int j = 0; j < C::NB; ++j) {
					mbar_wait(rg.emptyA + 8 * j, phs ^ 1u);
					for (int sub = 0; sub < C::SSF; ++sub) {
						for (int i = 0; i < NI; ++i)
							if (i < niter) cp_async16(dd[i] + (uint32_t)(j * C::BSZ + sub * C::BSLOT), rp[i] + (j * C::SSF + sub) * 128);
					}
					cp_async_mbar_arrive(rg.fullA + 8 * j);
				}
				for (int i = 0; i < NI; ++i) rp[i] += C::NB * C::SSF * 128;
			}
		} else {
#pragma unroll 1
			for (int st = 0; st < C::NSS; ++st) {
				mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
				for (int sub = 0; sub < C::SSF; ++sub) {
					for (int i = 0; i < NI; ++i)
						if (i < niter) cp_async16(dd[i] + (uint32_t)(slot * C::BSZ + sub * C::BSLOT), rp[i] + (st * C::SSF + sub) * 128);
				}
				cp_async_mbar_arrive(rg.fullA + 8 * slot);
				if (++slot == C::NB) {
					slot = 0;
					ph ^= 1;
				}
			}
		}
	}
}
template <class C>
SGL_DEVICE void run_producer_warp(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, int warp, int tfirst) {
	const int nch = (p.M + 31) >> 5;
	const int nchw = nch < NCONS ? nch : NCONS;
	if (warp == NCONS) {
		Item itpre = {};
		HeadRegs H;
		head_tables<C>(R, nch, H);
		const int total = (C::NC1 + C::NC2) * H.nve + p.M * C::FS;
		const bool pre = decode_first_reg<C>(H, __shfl_sync(0xffffffffu, tfirst, 0), itpre);
		a_producer<C>(p, R, rg, bs, total, tfirst, pre, itpre, p.ctr + CTR_TICKET);
	} else if (warp == NCONS + 1) {
		named_barrier(NB_TBL, 32 * (nchw + 2));
		named_barrier(NB_SCAT, 32 * (nchw + 3));
		named_barrier(NB_RANK, 64);
		signal_warp<C>(p, R, bs);
	} else {
		named_barrier(NB_SCAT, 32 * (nchw + 3));
		b_producer<C>(p, R, rg, bs, warp - (NCONS + 2));
	}
}
template <class C>
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(ParamsOf<C> p) {
	extern __shared__ __align__(128) unsigned char smem_raw[];
	typedef Lay<C> L;
	Route<C>& R = *reinterpret_cast<Route<C>*>(smem_raw);
	uint64_t* bars = reinterpret_cast<uint64_t*>(smem_raw + L::off_bar);
	const uint32_t b0 = smem_u32(bars);
	Ring rg;
	rg.fullA = b0;
	rg.emptyA = b0 + 16 * 8;
	Bars bs;
	bs.qfull = b0 + 48 * 8;
	bs.qempty = b0 + 50 * 8;
	bs.sigfull = b0 + 68 * 8;
	bs.sigempty = b0 + 72 * 8;
	bs.qdesc = reinterpret_cast<volatile int*>(bars + 76);
	bs.sig = reinterpret_cast<volatile int*>(bars + 80);
	volatile int* const cta_exit = reinterpret_cast<volatile int*>(bars + 84);
	const uint32_t braw = smem_u32(smem_raw) + (uint32_t)L::off_bring;
	rg.bring = smem_raw + L::off_bring + (((braw + 1023u) & ~1023u) - braw);
	const uint32_t araw = smem_u32(smem_raw) + (uint32_t)(L::off_aring - L::apad);
	rg.aring = smem_raw + (L::off_aring - L::apad) + (((araw + 1023u) & ~1023u) - araw);
	rg.slotA = 0;
	rg.phA = 0;
	const int tid = threadIdx.x, warp = tid >> 5;
	HelpPre hq{};
	if constexpr (C::HELP) hq = help_preload(p, tid);
	uint4 ids0 = make_uint4(0u, 0u, 0u, 0u), ids1 = ids0;
	{
		const int t0 = warp * 32 + (tid & 31);
		if (t0 < p.M && warp < NCONS) {
			ids0 = *reinterpret_cast<const uint4*>(p.ids + t0 * 8);
			ids1 = *reinterpret_cast<const uint4*>(p.ids + t0 * 8 + 4);
		}
	}
	if (p.emap != nullptr && p.ne <= 256 && tid < p.ne) {
		const int v = __ldg(p.emap + tid);
		R.esl[tid] = (unsigned)v < 32u ? v : -1;
	}
	int tfirst = 0;
	if (tid == NCONS * 32) tfirst = atomicAdd(p.ctr + CTR_TICKET, 1) - (int)gridDim.x;
	if (tid == NCONS * 32)
		for (int r = (int)blockIdx.x; r < p.M; r += (int)gridDim.x) prefetch_l2(p.x + (size_t)r * 4096, 8192);
	if (tid == (NCONS + 1) * 32) {
		for (int i = 0; i < L::NA; ++i) {
			mbar_init(rg.fullA + 8 * i, 65);
			mbar_init(rg.emptyA + 8 * i, NCONS);
		}
		for (int i = 0; i < QD; ++i) {
			mbar_init(bs.qfull + 8 * i, 1);
			mbar_init(bs.qempty + 8 * i, NCONS + 2);
		}
		cta_exit[0] = 0;
		cta_exit[1] = -1;
		for (int i = 0; i < SQN; ++i) {
			mbar_init(bs.sigfull + 8 * i, C::U);
			mbar_init(bs.sigempty + 8 * i, 1);
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	if (tid == 0) {
		R.s_first = (int)smem_u32(rg.aring);
		R.s_last = (int)smem_u32(rg.bring);
		if constexpr (C::HELP && C::MMAXC > 512) R.ids = p.ids;
	}
	__syncthreads();
	if (tid == 0) R.fo_ready = 0;
	if constexpr (C::HELP) help_plan<C>(p.help_out, p.M, p.ne, p.nw, p.hs, p.me, &R, ids0, ids1, hq.own, hq.ee0, hq.ee1, hq.g13, hq.g2, hq.r13, hq.r2);
	route_ballots<C>(p, R, ids0, ids1);
	__syncthreads();
	if (warp < NCONS) {
		cutlass::arch::warpgroup_reg_alloc<208>();
		route_scatter<C>(p, R);
		consumer_main<C>(p, R, rg, bs, cta_exit);
	} else {
		cutlass::arch::warpgroup_reg_dealloc<80>();
		run_producer_warp<C>(p, R, rg, bs, warp, tfirst);
	}
}
using CfgBig = Cfg<384, 4>;
using CfgWide = Cfg<1024, 3>;
using CfgBigH = Cfg<384, 4, true>;
using CfgWideH = Cfg<1024, 3, true>;
using namespace host;
struct Api {
	template <class T>
	static T* ptr(const tvm::ffi::TensorView& t) {
		return static_cast<T*>(t.data_ptr());
	}
	static void prepare_kernels() {
		const auto allow = []<class C>(C) {
			RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Lay<C>::total)));
		};
		allow(CfgBig{}), allow(CfgWide{}), allow(CfgBigH{}), allow(CfgWideH{});
	}
	using TV = tvm::ffi::TensorView;
	static void run(tvm::ffi::Optional<host::distributed::CommunicatorRef> comm, TV x, TV ids, TV emap, TV gw, TV w13, TV w2, TV gs13, TV gs2, TV pn1,
	  tvm::ffi::Optional<TV> help, TV help_out, TV rw13, TV rw2, TV rgs13, TV rgs2, int64_t me, int64_t nw, int64_t hs, TV inter, TV z, TV sq, TV ctr, TV out,
	  double eps, int64_t num_ctas, int64_t push_mode) {
		static_assert(sizeof(HelpScratch) <= sizeof(Route<CfgBigH>::tok), "help scratch");
		const int64_t m = x.size(0);
		HelpParams p{};
		p.x = ptr<const __nv_bfloat16>(x), p.ids = ptr<const int>(ids), p.emap = ptr<const int>(emap), p.ne = static_cast<int>(emap.size(0));
		p.gw = ptr<const float>(gw), p.w13 = ptr<const uint8_t>(w13), p.w2 = ptr<const uint8_t>(w2);
		p.gs13 = ptr<const float>(gs13), p.gs2 = ptr<const float>(gs2), p.pn1 = ptr<const float>(pn1);
		p.help = help.has_value() ? ptr<const int>(help.value()) : nullptr, p.help_out = ptr<int>(help_out);
		p.rw13 = ptr<const uint8_t>(rw13), p.rw2 = ptr<const uint8_t>(rw2), p.rgs13 = ptr<const float>(rgs13), p.rgs2 = ptr<const float>(rgs2);
		p.me = static_cast<int>(me), p.nw = static_cast<int>(nw), p.hs = static_cast<int>(hs);
		p.inter = ptr<__nv_bfloat16>(inter), p.z = ptr<__nv_bfloat16>(z), p.sq = ptr<float>(sq);
		p.out = ptr<__nv_bfloat16>(out), p.ctr = ptr<int>(ctr), p.M = static_cast<int>(m), p.eps = static_cast<float>(eps);
		if (push_mode != 0) {
			const auto& push = comm.value()->get_push_obj();
			p.ws = push.get_workspace<8>(m * (push_mode == 2 ? 2048 : 8192));
			p.rank = push.rank, p.push_mode = static_cast<int>(push_mode);
		}
		const auto launch = [&]<class C>(C, const ParamsOf<C>& a) {
			LaunchKernel(dim3(static_cast<unsigned>(num_ctas)), dim3(NTHREADS), x.device(), Lay<C>::total)(moe_kernel<C>, a);
		};
		if (p.help != nullptr)
			m <= NCONS * 32 ? launch(CfgBigH{}, p) : launch(CfgWideH{}, p);
		else
			m <= CfgBig::MMAXC ? launch(CfgBig{}, p) : launch(CfgWide{}, p);
	}
};
}  // namespace sglang::muse_moe_w4a16
