// Hopper (sm_90a) NVFP4 routed experts with BF16 activations, up to 1,024 tokens in one launch.
#include <sgl_kernel/tensor.h>
#include <tvm/ffi/optional.h>
#include <cuda_bf16.h>
#include "w4a16_sm90_helpers.cuh"
namespace sglang::muse_moe_w4a16 {
using namespace w4a16_sm90;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
#define SD SGL_DEVICE
#define DV __device__
#define AV asm volatile
constexpr int NCONS = 8, NWARPS = 12, NTHREADS = 384, A_STAGE = 18432, QD = 2, SQN = 4;
constexpr int CTR_TK = 0, CTR_EX = 1, CTR_D1 = 64, CTR_D2 = 576, CTR_N = 1088;
constexpr int HELP_A = 5530, HELP_B = 157, NB_TBL = 2, NB_SCAT = 3, NB_RANK = 4;
constexpr size_t SMEM_MAX = 232448;
constexpr u32 GDESC_HI = 64u | (1u << 30);
#ifndef SGL_MUSE_P7_PAIR_PLAN
#define SGL_MUSE_P7_PAIR_PLAN 1
#endif
constexpr bool kPairPlan = SGL_MUSE_P7_PAIR_PLAN != 0;
SD float bf16rg(float v) { return __bfloat162float(__float2bfloat16(v)); }
template <class T> SD T sfl(T v, int s, int w = 32) { return __shfl_sync(~0u, v, s, w); }
template <class T> SD T sfx(T v, int m) { return __shfl_xor_sync(~0u, v, m); }
template <class T> SD T sfu(T v, u32 d) { return __shfl_up_sync(~0u, v, d); }
template <int MMAXC_, int NB_, bool HELP_ = false> struct Cfg {
	static constexpr bool HELP = HELP_;
	static constexpr int U = 8, NS = 4 * U, NC1 = 256 / U, NC2 = 128 / U, BPITCH = 272, AS = A_STAGE;
	static constexpr int GCAP = 32, GCSH = 5, GW = 64, GWSH = 6, SSF = 2, FB = 1, FS = 2, FSH = 1;
	static constexpr int NB = NB_, MMAXC = MMAXC_, NCH = MMAXC_ / 32, PMAX = MMAXC_ * 8;
	static constexpr int BSLOT = ((GCAP * BPITCH + 127) / 128) * 128, NSS = NS / SSF, ASZ = AS * SSF, BSZ = BSLOT * SSF;
};
struct Params {
	const bf16* x;
	const int *ids, *emap;
	const float* gw;
	const u8 *w13, *w2;
	const float *gs13, *gs2, *pn1;
	bf16 *inter, *z;
	float* sq;
	bf16* out;
	int *ctr, M, ne;
	float eps;
};
struct HelpParams : Params {
	const int* help;
	int* help_out;
	const u8 *rw13, *rw2;
	const float *rgs13, *rgs2;
	int me, nw, hs;
};
template <class C> using ParamsOf = std::conditional_t<C::HELP, HelpParams, Params>;
template <bool H, bool W = false> struct HelpSrc {};
template <> struct HelpSrc<true> { float gs[2][32]; int8_t src[32]; };
template <> struct HelpSrc<true, true> : HelpSrc<true> { const int* ids; };
template <class C> struct Route : HelpSrc<C::HELP, (C::MMAXC > 512)> {
	u32 bal[C::NCH][32];
	int base[C::NCH][32];
	u32 mask[C::MMAXC];
	int cnt[32], pbase[32], ng[32], vbase[36], eord[32], svb[36];
	u16 tok[C::PMAX];
	float coef[8];
	int s_first, s_last, fo_ready;
	u8 rko[32];
	int ftbl[36];
	int8_t esl[256];
};
struct HelpScratch { int cnt[256], t[8], fr[8]; unsigned used; int8_t own[256]; };
template <class C> SD int slot_of(const Params& p, const Route<C>& R, int id) {
	return !p.emap ? id : (unsigned)id >= (unsigned)p.ne ? -1 : p.ne <= 256 ? R.esl[id] : __ldg(p.emap + id);
}
template <class C> SD float gs_of(const Params& p, const Route<C>& R, bool g2, int e) {
	if constexpr (C::HELP) return R.gs[g2][e];
	return g2 ? p.gs2[e] : p.gs13[e];
}
template <class C> DV __noinline__ void help_plan(const int* help, int* help_out, const float* gs13, const float* gs2,
		const float* rgs13, const float* rgs2, int M, int ne, int nw, int hs, int me, Route<C>* Rp, uint4 ids0, uint4 ids1) {
	Route<C>& R = *Rp;
	HelpScratch& h = *(HelpScratch*)R.tok;
	int tid = threadIdx.x, lane = tid & 31, t0 = (tid >> 5) * 32 + lane, own = -1, e = -1;
	if (tid < ne) own = __ldg(help + tid), h.cnt[tid] = 0, h.own[tid] = (int8_t)own;
	if (tid < nw * hs) e = __ldg(help + 2 * ne + tid), e = (unsigned)e < (unsigned)ne ? e : -1;
	if (tid < 32) R.src[tid] = -1;
	if (tid < 8) h.t[tid] = 0, h.fr[tid] = 32;
	if (tid == 0) h.used = 0;
	__syncthreads();
	if (tid < NCONS * 32 && t0 < M) {
		for (u32 v : {ids0.x, ids0.y, ids0.z, ids0.w, ids1.x, ids1.y, ids1.z, ids1.w})
			if (v < (unsigned)ne) atomicAdd(&h.cnt[v], 1);
		if constexpr (C::MMAXC > 512)
			for (int t = t0 + NCONS * 32; t < M; t += NCONS * 32) {
				uint4 a = *(const uint4*)(R.ids + t * 8), b = *(const uint4*)(R.ids + t * 8 + 4);
				for (u32 v : {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w})
					if (v < (unsigned)ne) atomicAdd(&h.cnt[v], 1);
			}
	}
	__syncthreads();
	if (tid < ne && h.cnt[tid] > 0) {
		if ((unsigned)own < (unsigned)nw) atomicAdd(&h.t[own], HELP_A + HELP_B * h.cnt[tid]), atomicSub(&h.fr[own], 1);
		if (R.esl[tid] >= 0) atomicOr(&h.used, 1u << R.esl[tid]);
	}
	__syncthreads();
	if (tid < 32) {
		int hr = lane / hs, o = e >= 0 && h.cnt[e] > 0 ? h.own[e] : -1, w = o >= 0 ? HELP_A + HELP_B * h.cnt[e] : 0;
		bool mv = false;
		for (int it = 0; it < 32; ++it) {
			unsigned kb = __reduce_max_sync(~0u, lane < nw ? (unsigned)h.t[lane] << 3 | (7 - lane) : 0u);
			int rb = 7 - (int)(kb & 7), tb = (int)(kb >> 3);
			unsigned key;
			if constexpr (kPairPlan) {
				int to = o >= 0 ? h.t[o] : 0, th = o >= 0 ? h.t[hr] : 0, nm = max(to - w, th + w);
				int g = !mv && o >= 0 && hr != o && h.fr[hr] > 0 && nm < to && th + w <= tb ? to - nm : 0;
				key = g > 0 ? (unsigned)(o == rb) << 31 | (unsigned)min(g, (1 << 26) - 1) << 5 | (31 - lane) : 0u;
			} else {
				int g = !mv && o == rb && hr != rb && h.fr[hr] > 0 ? tb - max(tb - w, h.t[hr] + w) : 0;
				key = g > 0 ? (unsigned)g << 5 | (31 - lane) : 0u;
			}
			unsigned kg = __reduce_max_sync(~0u, key);
			if (kg == 0) break;
			if (lane == 31 - (int)(kg & 31)) h.t[o] -= w, h.t[hr] += w, h.fr[hr] -= 1, mv = true;
			__syncwarp();
		}
		unsigned mm = __ballot_sync(~0u, mv), f = ~h.used;
		int slot = -1;
		for (int j = me * hs; j < (me + 1) * hs; ++j)
			if (mm >> j & 1) { if (j == lane) slot = __ffs(f) - 1; f &= f - 1; }
		if (mv) R.esl[e] = slot;
		if (slot >= 0) R.src[slot] = lane - me * hs;
	}
	__syncthreads();
	if (tid < 32) {
		int j = R.src[tid];
		R.gs[0][tid] = j >= 0 ? rgs13[j] : gs13[tid]; R.gs[1][tid] = j >= 0 ? rgs2[j] : gs2[tid];
	}
	if (blockIdx.x == 0) {
		if (tid < ne) help_out[tid] = R.esl[tid];
		if (tid < 32) help_out[ne + tid] = R.src[tid];
	}
}
template <class C> struct Lay {
	static constexpr size_t route = (sizeof(Route<C>) + 127) & ~(size_t)127, off_bar = route, off_bring = off_bar + 768;
	static constexpr size_t bpad = 1024, apad = 1024, off_aring = off_bring + bpad + (size_t)C::NB * C::BSZ + apad;
	static constexpr int NA_RAW = (int)((SMEM_MAX - off_aring) / C::ASZ), NA = NA_RAW > C::NB ? C::NB : NA_RAW;
	static_assert(NA == C::NB, "A/B rings");
	static constexpr size_t total = off_aring + (size_t)NA * C::ASZ;
};
struct Item { int type, e, c, ve, ntok, pair0, tok; };
struct HeadRegs { int cnt, ng, vb, pb, sv, nve; };
struct Ring { u32 fullA, emptyA; u8 *aring, *bring; int slotA, phA; };
struct Bars { u32 qfull, qempty, sigfull, sigempty; volatile int *qdesc, *sig; };
SD void cp16(u32 dst, const void* src) {
	AV("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
SD void mbar_wait(u32 bar, u32 par) {
	AV("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LAB_WAIT;\n}\n"
		 ::"r"(bar), "r"(par) : "memory");
}
SD void bar_cons() { AV("bar.sync 1, 256;\n" ::: "memory"); }
SD void nb_arrive(int id, int n) { AV("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
SD void spin_ge(const int* p, int target) {
	int v;
	do { AV("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); } while (v < target);
}
SD const u8* lds_sptr(const int* p) {
	u32 v;
	AV("ld.volatile.shared.b32 %0, [%1];\n" : "=r"(v) : "r"((u32)__cvta_generic_to_shared(p)));
	return (const u8*)__cvta_shared_to_generic((size_t)v);
}
SD void ldsm_x4(u32 (&r)[4], u32 addr) {
	AV("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
		 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
SD void mma16816(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SD void unpack_sc(u32 W0, u32 W1, u32 (&m)[4]) {
	m[0] = __byte_perm(W0, 0u, 0x4240) * 16u + 0x73007300u; m[1] = __byte_perm(W0, 0u, 0x4341) * 16u + 0x73007300u;
	m[2] = __byte_perm(W1, 0u, 0x4240) * 16u + 0x73007300u; m[3] = __byte_perm(W1, 0u, 0x4341) * 16u + 0x73007300u;
}
SD void lds4(const u8* p, u32 (&w)[4]) { uint4 v = *(const uint4*)p; w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
SD u32 gdesc_lo(u32 saddr) { return ((saddr & 0x3FFFFu) >> 4) | (1u << 16); }
#define WG_L20 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19"
#define WG_L24 WG_L20 ", %20, %21, %22, %23"
#define WG_L28 WG_L24 ", %24, %25, %26, %27"
#define WG_L32 WG_L28 ", %28, %29, %30, %31"
#define WG_A(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
#define WG_A5 WG_A(0), WG_A(1), WG_A(2), WG_A(3), WG_A(4)
#define WG_A6 WG_A5, WG_A(5)
#define WG_A7 WG_A6, WG_A(6)
#define WG_A8 WG_A7, WG_A(7)
#define WG_RS(N, L, A, a, b, c, e, f, g, h) \
	AV("{\n.reg .pred p;\n.reg .b64 dd;\nmov.b64 dd, {%" #f ", %" #g "};\nsetp.ne.b32 p, %" #h \
		 ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" L "}, {%" #a ", %" #b ", %" #c \
		 ", %" #e "}, dd, p, 1, 1, 0;\n}\n" : A : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(dlo), "r"(dhi), "r"(1))
template <int NT> SD void wgmma_rs(float (&d)[NT][4], u32 x0, u32 x1, u32 x2, u32 x3, u32 dlo, u32 dhi) {
	if constexpr (NT == 5) WG_RS(40, WG_L20, WG_A5, 20, 21, 22, 23, 24, 25, 26);
	if constexpr (NT == 6) WG_RS(48, WG_L24, WG_A6, 24, 25, 26, 27, 28, 29, 30);
	if constexpr (NT == 7) WG_RS(56, WG_L28, WG_A7, 28, 29, 30, 31, 32, 33, 34);
	if constexpr (NT == 8) WG_RS(64, WG_L32, WG_A8, 32, 33, 34, 35, 36, 37, 38);
}
template <class C> SD int grp_sh(int cnt) { return cnt > C::GCAP ? C::GWSH : C::GCSH; }
template <class C> DV void route_ballots(const Params& p, Route<C>& R, const uint4 ids0, const uint4 ids1) {
	int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, M = p.M, nch = (M + 31) >> 5;
	if (warp >= NCONS) return;
	for (int ch = warp; ch < nch; ch += NCONS) {
		int t = ch * 32 + lane;
		u32 mask = 0;
		if (t < M) {
			uint4 a = ch == warp ? ids0 : *(const uint4*)(p.ids + t * 8);
			uint4 b = ch == warp ? ids1 : *(const uint4*)(p.ids + t * 8 + 4);
			int idv[8] = {(int)a.x, (int)a.y, (int)a.z, (int)a.w, (int)b.x, (int)b.y, (int)b.z, (int)b.w};
			for (int s = 0; s < 8; ++s) { int id = slot_of(p, R, idv[s]); if ((unsigned)id < 32u) mask |= 1u << id; }
			R.mask[t] = mask;
		}
		u32 x = mask;
		for (int j = 16; j >= 1; j >>= 1) {
			u32 m = ~0u / ((1u << j) + 1), y = sfx(x, j);
			x = (lane & j) ? ((x & ~m) | ((y & ~m) >> j)) : ((x & m) | ((y & m) << j));
		}
		R.bal[ch][lane] = x;
	}
}
template <class C> DV void head_tables(Route<C>& R, int nch, HeadRegs& H) {
	int lane = threadIdx.x & 31, run = 0;
	u32 b[C::NCH];
	for (int ch = 0; ch < C::NCH; ++ch) b[ch] = ch < nch ? R.bal[ch][lane] : 0u;
	for (int ch = 0; ch < C::NCH; ++ch) { if (ch < nch) R.base[ch][lane] = run; run += __popc(b[ch]); }
	int cnt = run, sh = grp_sh<C>(cnt), ng = (cnt + (1 << sh) - 1) >> sh, v = cnt, vg = ng;
	for (int o = 1; o < 32; o <<= 1) {
		int a = sfu(v, o), bb = sfu(vg, o);
		if (lane >= o) v += a, vg += bb;
	}
	int pb = v - cnt, vb = vg - ng, nve = sfl(vg, 31);
	R.cnt[lane] = cnt; R.ng[lane] = ng; R.pbase[lane] = pb; R.vbase[lane] = vb;
	__syncwarp();
	nb_arrive(NB_TBL, 32 * ((nch < NCONS ? nch : NCONS) + 2));
	int full = cnt >> sh, rem = cnt - (full << sh), cost = full * (1 << (sh - 3)) + ((rem + 7) >> 3), rank = 0, sv = 0;
#pragma unroll 1
	for (int k0 = 0; k0 < 32; k0 += 8)
		for (int kk = 0; kk < 8; ++kk) {
			int k = k0 + kk, ck = sfl(cost, k), nk = sfl(ng, k);
			bool ahead = ck > cost || (ck == cost && k < lane);
			rank += ahead; sv += ahead ? nk : 0;
		}
	R.eord[rank] = lane; R.rko[lane] = (u8)rank; R.svb[rank] = sv;
	if (lane == 31) R.vbase[32] = vg, R.svb[32] = vg;
	H = {cnt, ng, vb, pb, sv, nve};
	__syncwarp();
	nb_arrive(NB_RANK, 64);
}
template <class C> SD void set_group(Item& it, int cnt, int pb, int g) {
	int sh = grp_sh<C>(cnt), left = cnt - (g << sh);
	it.ntok = left < (1 << sh) ? left : (1 << sh); it.pair0 = pb + (g << sh);
}
template <class C> SD bool decode_first_reg(const HeadRegs& H, int tau, Item& it) {
	if (tau >= C::NC1 * H.nve) return false;
	int lo_t = C::NC1 * H.sv, hi_t = lo_t + C::NC1 * H.ng;
	int e = __ffs(__ballot_sync(~0u, H.ng > 0 && lo_t <= tau && tau < hi_t)) - 1;
	int sv = sfl(H.sv, e), ng = sfl(H.ng, e), cnt = sfl(H.cnt, e), vb = sfl(H.vb, e), pb = sfl(H.pb, e);
	int rem2 = tau - C::NC1 * sv, c = rem2 / ng, g = rem2 - c * ng;
	it = {0, e, c, vb + g, 0, 0, 0};
	set_group<C>(it, cnt, pb, g);
	return true;
}
template <class C> DV void route_scatter(const Params& p, Route<C>& R) {
	int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, M = p.M, nch = (M + 31) >> 5, nchw = nch < NCONS ? nch : NCONS;
	if (warp >= nchw) return;
	named_barrier(NB_TBL, 32 * (nchw + 2));
	for (int ch = warp; ch < nch; ch += NCONS) {
		int t = ch * 32 + lane;
		if (t >= M) continue;
		for (u32 m = R.mask[t]; m; m &= m - 1) {
			int e = __ffs(m) - 1;
			R.tok[R.pbase[e] + R.base[ch][e] + __popc(R.bal[ch][e] & ((1u << lane) - 1u))] = (u16)t;
		}
	}
	nb_arrive(NB_SCAT, 32 * (nchw + 3));
}
template <class C> SD void decode_item(const Route<C>& R, int tau, Item& it) {
	int NVE = R.vbase[32], T1 = C::NC1 * NVE, T2 = C::NC2 * NVE;
	if (tau >= T1 + T2) {
		it.type = 2; it.tok = tau - T1 - T2; it.ntok = it.tok & (C::FS - 1); it.tok >>= C::FSH;
		int rdy;
		do { AV("ld.acquire.cta.b32 %0, [%1];\n" : "=r"(rdy) : "l"(&R.fo_ready) : "memory"); } while (!rdy);
		it.tok = ((const u16*)R.mask)[it.tok];
		return;
	}
	int NC = tau < T1 ? (it.type = 0, C::NC1) : (it.type = 1, C::NC2), rem = tau < T1 ? tau : tau - T1, lo = 0, hi = 31;
	while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (NC * R.svb[mid] <= rem) lo = mid; else hi = mid - 1; }
	int e = R.eord[lo], rem2 = rem - NC * R.svb[lo], ng = R.ng[e], c = rem2 / ng, g = rem2 - c * ng;
	it.e = e; it.c = c; it.ve = R.vbase[e] + g;
	set_group<C>(it, R.cnt[e], R.pbase[e], g);
}
template <class C, int NT, bool ER = false>
SD void compute_stage(const u8* sa, const u8* sb, int warp, int lane, float (&acc)[2][NT][4], u32 ebar = 0) {
	static_assert(!ER || NT * 8 <= C::GCAP, "narrow ER");
	const u8 *sA = sa + warp * 2304, *scp = sA + 2048 + (lane >> 2) * 16 + (lane & 3) * 4;
	u32 W0 = *(const u32*)scp, W1 = *(const u32*)(scp + 128);
	u32 bbase = smem_u32(sb) + (lane & 7) * C::BPITCH + (lane >> 3) * 16, aw[2][2][4], b[2][2][NT][4], mine[4];
	if constexpr (ER) {
		for (int q = 0; q < 2; ++q)
			for (int s = 0; s < 2; ++s) lds4(sA + q * 1024 + s * 512 + lane * 16, aw[q][s]);
		for (int q = 0; q < 2; ++q)
			for (int jp = 0; jp < 2; ++jp)
				for (int t = 0; t < NT; ++t) ldsm_x4(b[q][jp][t], bbase + t * 8 * C::BPITCH + (q * 4 + jp * 2) * 32);
		__syncwarp();
		if (lane == 0) mbar_arrive(ebar);
	}
	unpack_sc(W0, W1, mine);
	for (int q = 0; q < 2; ++q) {
		if constexpr (!ER)
			for (int s = 0; s < 2; ++s) lds4(sA + q * 1024 + s * 512 + lane * 16, aw[q][s]);
		u32 got[2][4];
		for (int jp = 0; jp < 2; ++jp)
			for (int k = 0; k < 4; ++k) got[jp][k] = sfl(mine[k], 2 * q + jp, 4);
		for (int jp = 0; jp < 2; ++jp) {
			if constexpr (!ER)
				for (int t = 0; t < NT; ++t) ldsm_x4(b[q][jp][t], bbase + t * 8 * C::BPITCH + (q * 4 + jp * 2) * 32);
			for (int h = 0; h < 2; ++h)
				for (int s = 0; s < 2; ++s) {
					u32 a[4];
					dequant_fragment(aw[q][s][jp * 2 + h], got[jp][s * 2 + h], a);
					for (int t = 0; t < NT; ++t)
						mma16816(acc[s][t], a[0], a[1], a[2], a[3], b[q][jp][t][h * 2], b[q][jp][t][h * 2 + 1]);
				}
		}
	}
}
SD bool pop_q(const Bars& bs, u32& seqQ, int lane, Item& it) {
	u32 qs = seqQ & (QD - 1);
	mbar_wait(bs.qfull + 8 * qs, (seqQ / QD) & 1);
	int d0 = bs.qdesc[qs * 4], d1 = bs.qdesc[qs * 4 + 1], d2 = bs.qdesc[qs * 4 + 2], d3 = bs.qdesc[qs * 4 + 3];
	__syncwarp();
	if (lane == 0) mbar_arrive(bs.qempty + 8 * qs);
	++seqQ;
	if (d0 < 0) return false;
	it = {d0 & 3, (d0 >> 2) & 31, d1, d2, (d0 >> 8) & 255, d3, d1};
	return true;
}
template <class C> SD void push_sig(const Bars& bs, int idx, int u, int lane, u32 seq) {
	u32 slot = seq & (SQN - 1), par = (seq / SQN) & 1;
	if (u == 0 && lane == 0) { mbar_wait(bs.sigempty + 8 * slot, par ^ 1); bs.sig[slot] = idx; }
	__syncwarp();
	if (lane == 0) mbar_arrive(bs.sigfull + 8 * slot);
}
template <int NT> SD void acc_fence2(float (&a0)[NT][4], float (&a1)[NT][4]) {
	for (int t = 0; t < NT; ++t)
		for (int c = 0; c < 4; ++c) { AV("" : "+f"(a0[t][c])::"memory"); AV("" : "+f"(a1[t][c])::"memory"); }
}
template <class C, int NT> SD void kloop_wg(Ring& rg, float (&acc0)[NT][4], float (&acc1)[NT][4], int warp, int lane) {
	constexpr int NA = Lay<C>::NA;
	acc_fence2<NT>(acc0, acc1);
#pragma unroll 1
	for (int st = 0; st < C::NS; ++st) {
		mbar_wait(rg.fullA + 8 * rg.slotA, rg.phA);
		fence_proxy_async();
		int cur = sfl(rg.slotA, 0);
		const u8 *sA = rg.aring + cur * C::ASZ + warp * 2304, *scp = sA + 2048 + (lane >> 2) * 16 + (lane & 3) * 4;
		u32 dl0 = gdesc_lo(smem_u32(rg.aring + cur * C::ASZ + A_STAGE)), dl1 = gdesc_lo(smem_u32(rg.bring + cur * C::BSZ));
		if (++rg.slotA == NA) rg.slotA = 0, rg.phA ^= 1;
		u32 mine[4];
		unpack_sc(*(const u32*)scp, *(const u32*)(scp + 128), mine);
#pragma unroll
		for (int q = 0; q < 2; ++q) {
			u32 aw[2][4], ab[2][2][2][4];
			for (int s = 0; s < 2; ++s) lds4(sA + q * 1024 + s * 512 + lane * 16, aw[s]);
			for (int jp = 0; jp < 2; ++jp) {
				u32 mp[2][2];
				for (int s = 0; s < 2; ++s) {
					mp[s][0] = sfl(mine[s * 2], 2 * q + jp, 4); mp[s][1] = sfl(mine[s * 2 + 1], 2 * q + jp, 4);
				}
				for (int h = 0; h < 2; ++h)
					for (int s = 0; s < 2; ++s) dequant_fragment(aw[s][jp * 2 + h], mp[s][h], ab[jp][h][s]);
			}
			wgmma_fence();
			for (int jp = 0; jp < 2; ++jp)
				for (int h = 0; h < 2; ++h) {
					u32 dlo = (q ? dl1 : dl0) + (u32)(((jp * 2 + h) * 32) >> 4);
					const u32 (&x)[4] = ab[jp][h][0], (&y)[4] = ab[jp][h][1];
					wgmma_rs<NT>(acc0, x[0], x[1], x[2], x[3], dlo, GDESC_HI);
					wgmma_rs<NT>(acc1, y[0], y[1], y[2], y[3], dlo, GDESC_HI);
				}
			wgmma_commit();
		}
		wgmma_wait<0>();
		__syncwarp();
		if (lane == 0) mbar_arrive(rg.emptyA + 8 * cur);
	}
	acc_fence2<NT>(acc0, acc1);
}
template <class C, int NTL, int N>
SD void epi1(const Params& p, const Item& it, const float (&acc)[2][N][4], int tb, float gsc, int u, int lane) {
	for (int tl = 0; tl < NTL; ++tl)
		for (int half = 0; half < 2; ++half)
			for (int cb = 0; cb < 2; ++cb) {
				float gate = bf16rg(bf16rg(acc[0][tl][half * 2 + cb]) * gsc), up = bf16rg(bf16rg(acc[1][tl][half * 2 + cb]) * gsc);
				int col = (tb + tl) * 8 + 2 * (lane & 3) + cb, ch = it.c * (16 * C::U) + u * 16 + (lane >> 2) + half * 8;
				if (col < it.ntok) p.inter[(size_t)(it.pair0 + col) * 4096 + ch] = __float2bfloat16(silu_mul(gate, up));
			}
}
template <class C, int NTL, int N>
SD void epi2(const Params& p, const Item& it, const float (&acc)[2][N][4], int tb, float gsc,
		const float (&w1v)[4], int u, int lane) {
	float colsq[NTL][2] = {};
	for (int s = 0; s < 2; ++s)
		for (int half = 0; half < 2; ++half) {
			int row = it.c * (32 * C::U) + u * 32 + s * 16 + (lane >> 2) + half * 8;
			float w1 = w1v[s * 2 + half];
			for (int tl = 0; tl < NTL; ++tl)
				for (int cb = 0; cb < 2; ++cb) {
					float yr = bf16rg(bf16rg(acc[s][tl][half * 2 + cb]) * gsc), v = yr * w1;
					int col = (tb + tl) * 8 + 2 * (lane & 3) + cb;
					if (col < it.ntok) p.z[(size_t)(it.pair0 + col) * 4096 + row] = __float2bfloat16(yr);
					colsq[tl][cb] += v * v;
				}
		}
	for (int tl = 0; tl < NTL; ++tl)
		for (int cb = 0; cb < 2; ++cb) {
			float x = colsq[tl][cb];
			x += sfx(x, 4); x += sfx(x, 8); x += sfx(x, 16);
			int col = (tb + tl) * 8 + 2 * lane + cb;
			if (lane < 4 && col < it.ntok) p.sq[(size_t)(it.pair0 + col) * 128 + it.c * C::U + u] = x;
		}
}
template <class C>
SD float init_epi(const Params& p, const Route<C>& R, const Item& it, bool G2, int u, int lane, float (&w1v)[4]) {
	if (!G2) return gs_of<C>(p, R, false, it.e);
	for (int s = 0; s < 2; ++s)
		for (int half = 0; half < 2; ++half)
			w1v[s * 2 + half] = p.pn1[it.c * (32 * C::U) + u * 32 + s * 16 + (lane >> 2) + half * 8];
	return gs_of<C>(p, R, true, it.e);
}
SD void shift_acc(float (&acc)[2][16][4]) {
	for (int t = 0; t < 12; ++t)
		for (int s = 0; s < 2; ++s)
			for (int c = 0; c < 4; ++c) acc[s][t][c] = acc[s][t + 4][c];
}
template <int NT> SD float (&slab(float (&a)[16][4]))[NT][4] { return *(float (*)[NT][4])(&a[0][0]); }
template <class C>
DV void consume_wide(const Params& p, const Route<C>& R, const Item& it, Ring& rg, const Bars& bs, u32 itemseq) {
	int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ntok = it.ntok;
	bool G2 = it.type == 1;
	float w1v[4] = {}, gsc = init_epi<C>(p, R, it, G2, warp, lane, w1v), acc[2][16][4] = {};
	if (ntok > 56) kloop_wg<C, 8>(rg, slab<8>(acc[0]), slab<8>(acc[1]), warp, lane);
	else if (ntok > 48) kloop_wg<C, 7>(rg, slab<7>(acc[0]), slab<7>(acc[1]), warp, lane);
	else if (ntok > 40) kloop_wg<C, 6>(rg, slab<6>(acc[0]), slab<6>(acc[1]), warp, lane);
	else kloop_wg<C, 5>(rg, slab<5>(acc[0]), slab<5>(acc[1]), warp, lane);
	gsc *= 256.f;
	int ntiles = (ntok + 7) >> 3;
	if (!G2) {
#pragma unroll 1
		for (int tb = 0; tb < ntiles; tb += 4) { epi1<C, 4>(p, it, acc, tb, gsc, warp, lane); shift_acc(acc); }
	} else {
#pragma unroll 1
		for (int tb = 0; tb < ntiles; tb += 4) { epi2<C, 4>(p, it, acc, tb, gsc, w1v, warp, lane); shift_acc(acc); }
	}
	push_sig<C>(bs, (G2 ? CTR_D2 : CTR_D1) + it.ve, warp, lane, itemseq);
}
template <class C, int NT>
DV void consume_gemm(const Params& p, Route<C>& R, const Item& it, Ring& rg, const Bars& bs, u32 itemseq) {
	constexpr int NA = Lay<C>::NA;
	constexpr bool useER = NT >= 3;
	int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	bool G2 = it.type == 1;
	float w1v[4] = {}, gsc = init_epi<C>(p, R, it, G2, warp, lane, w1v), acc[2][NT][4] = {};
	const u8 *ak = lds_sptr(&R.s_first), *bk = lds_sptr(&R.s_last);
	for (int st = 0; st < C::NSS; ++st) {
		mbar_wait(rg.fullA + 8 * rg.slotA, rg.phA);
		int sB = rg.slotA;
#pragma unroll
		for (int sub = 0; sub < (useER ? C::SSF - 1 : C::SSF); ++sub)
			compute_stage<C, NT>(ak + rg.slotA * C::ASZ + sub * C::AS, bk + sB * C::BSZ + sub * C::BSLOT, warp, lane, acc);
		if constexpr (useER)
			compute_stage<C, NT, true>(ak + rg.slotA * C::ASZ + (C::SSF - 1) * C::AS,
					bk + sB * C::BSZ + (C::SSF - 1) * C::BSLOT, warp, lane, acc, rg.emptyA + 8 * rg.slotA);
		else {
			__syncwarp();
			if (lane == 0) mbar_arrive(rg.emptyA + 8 * rg.slotA);
		}
		if (++rg.slotA == NA) rg.slotA = 0, rg.phA ^= 1;
	}
	gsc *= 256.f;
	if (!G2) epi1<C, NT>(p, it, acc, 0, gsc, warp, lane);
	else epi2<C, NT>(p, it, acc, 0, gsc, w1v, warp, lane);
	push_sig<C>(bs, (G2 ? CTR_D2 : CTR_D1) + it.ve, warp, lane, itemseq);
}
SD void rst_ctr(const Params& p, int lane) {
	for (int i = lane * 4; i < CTR_N; i += 128) *(int4*)(p.ctr + i) = make_int4(0, 0, 0, 0);
	if (lane == 0) p.ctr[CTR_TK] = (int)gridDim.x;
}
template <class C>
DV void finalize_item(const Params& p, Route<C>& R, int t, int sl, volatile int* cta_exit, const Bars* bsp, u32 nq) {
	int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, pairs[8], ves[8], mp = -1, mv = 0;
	float wts[8], mw = 0.f;
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		int e = slot_of(p, R, p.ids[t * 8 + s]);
		if ((unsigned)e < 32u) {
			int ch = t >> 5, pos = R.base[ch][e] + __popc(R.bal[ch][e] & ((1u << (t & 31)) - 1u));
			pairs[s] = R.pbase[e] + pos; ves[s] = R.vbase[e] + (pos >> grp_sh<C>(R.cnt[e])); wts[s] = p.gw[t * 8 + s];
		} else { pairs[s] = -1; ves[s] = 0; wts[s] = 0.f; }
	}
#pragma unroll
	for (int s = 0; s < 8; ++s) if (s == warp) mp = pairs[s], mv = ves[s], mw = wts[s];
	constexpr int NW = 8 / C::FS;
	int w0 = sl * (2048 / C::FS) + tid * NW, ex_prev = -1;
	float pw[2 * NW], av[2 * NW] = {};
	for (int k = 0; k < 2 * NW; ++k) pw[k] = p.pn1[2 * w0 + k];
	if (mp >= 0) spin_ge(p.ctr + CTR_D2 + mv, C::NC2);
	bar_cons();
	if (tid == 0) {
		u32 qs = nq & (QD - 1);
		if (mbar_try_wait(bsp->qfull + 8 * qs, (nq / QD) & 1) && bsp->qdesc[qs * 4] < 0)
			ex_prev = atomicAdd(p.ctr + CTR_EX, 1);
	}
	u32 zw[8][NW], ow[NW];
	for (int s = 0; s < 8; ++s)
		if (pairs[s] >= 0) {
			uint4 v = __ldcg((const uint4*)((const u32*)p.z + (size_t)pairs[s] * 2048 + w0));
			zw[s][0] = v.x; zw[s][1] = v.y; zw[s][2] = v.z; zw[s][3] = v.w;
		}
	if (mp >= 0) {
		float v = 0.f;
		for (int i = 0; i < 4; ++i) v += __ldcg(p.sq + (size_t)mp * 128 + lane + 32 * i);
		for (int o = 16; o > 0; o >>= 1) v += sfx(v, o);
		if (lane == 0) R.coef[warp] = mw * rsqrtf(v * (1.f / 4096.f) + p.eps);
	}
	bar_cons();
	for (int s = 0; s < 8; ++s)
		if (pairs[s] >= 0) {
			float cf = R.coef[s];
			for (int k = 0; k < NW; ++k) {
				float2 f = __bfloat1622float2(*(const bf162*)&zw[s][k]);
				av[2 * k] += cf * (f.x * pw[2 * k]); av[2 * k + 1] += cf * (f.y * pw[2 * k + 1]);
			}
		}
	for (int k = 0; k < NW; ++k) {
		bf162 ob = __floats2bfloat162_rn(av[2 * k], av[2 * k + 1]);
		ow[k] = *(const u32*)&ob;
	}
	*(uint4*)((u32*)p.out + (size_t)t * 2048 + w0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
	if (warp == 0) {
		int pv = sfl(ex_prev, 0);
		if (pv == (int)gridDim.x - 1) rst_ctr(p, lane);
		if (lane == 0 && pv >= 0) cta_exit[1] = pv == (int)gridDim.x - 1 ? (int)gridDim.x : pv;
	}
	bar_cons();
}
template <class C>
DV void consumer_main(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, volatile int* cta_exit) {
	int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	u32 seqQ = 0, itemseq = 0;
	Item it;
	while (pop_q(bs, seqQ, lane, it)) {
		if (it.type == 2) finalize_item<C>(p, R, it.tok, it.ntok, cta_exit, &bs, seqQ);
		else if (it.ntok > C::GCAP) consume_wide<C>(p, R, it, rg, bs, itemseq++);
		else {
			if (it.ntok > 8 && it.ntok <= 16) consume_gemm<C, 2>(p, R, it, rg, bs, itemseq);
			else if (it.ntok > 16 && it.ntok <= 24) consume_gemm<C, 3>(p, R, it, rg, bs, itemseq);
			else if (it.ntok > 24) consume_gemm<C, 4>(p, R, it, rg, bs, itemseq);
			else consume_gemm<C, 1>(p, R, it, rg, bs, itemseq);
			++itemseq;
		}
	}
	push_sig<C>(bs, -1, warp, lane, itemseq);
	bar_cons();
	if (warp == 0) {
		int prev = lane == 0 ? (cta_exit[1] >= 0 ? (int)cta_exit[1] : atomicAdd(p.ctr + CTR_EX, 1)) : -1;
		if (sfl(prev, 0) == (int)gridDim.x - 1) rst_ctr(p, lane);
	}
}
template <class C> DV void build_fin_order(const Params& p, Route<C>& R) {
	constexpr int NCHM = C::MMAXC / 32;
	int lane = threadIdx.x & 31, M = p.M, nch = (M + 31) >> 5, *tbl = R.ftbl, key[NCHM];
	u16* fo = (u16*)R.mask;
	for (int ch = 0; ch < NCHM; ++ch) {
		int k = 32, t = ch * 32 + lane;
		if (ch < nch && t < M) { u32 m = R.mask[t]; for (k = 0; m; m &= m - 1) k = max(k, (int)R.rko[__ffs(m) - 1]); }
		key[ch] = k;
	}
	__syncwarp();
	tbl[lane] = 0;
	if (lane == 0) tbl[32] = 0;
	__syncwarp();
	for (int ch = 0; ch < NCHM; ++ch) {
		if (ch >= nch) continue;
		int k = key[ch];
		u32 mm = __match_any_sync(~0u, k);
		if (k < 32 && lane == __ffs(mm) - 1) atomicAdd(&tbl[k], __popc(mm));
	}
	__syncwarp();
	int v = tbl[lane], run = v;
	for (int o = 1; o < 32; o <<= 1) { int a = sfu(run, o); if (lane >= o) run += a; }
	__syncwarp();
	tbl[lane] = run - v;
	__syncwarp();
#pragma unroll
	for (int ch = 0; ch < NCHM; ++ch) {
		if (ch >= nch) continue;
		int k = key[ch], base = 0;
		u32 mm = __match_any_sync(~0u, k);
		int leader = __ffs(mm) - 1;
		if (lane == leader && k < 32) base = atomicAdd(&tbl[k], __popc(mm));
		base = sfl(base, leader);
		if (k < 32) fo[base + __popc(mm & ((1u << lane) - 1u))] = (u16)(ch * 32 + lane);
	}
	__syncwarp();
	if (lane == 0) AV("st.release.cta.b32 [%0], %1;\n" ::"l"(&R.fo_ready), "r"(1) : "memory");
}
template <class C> DV void signal_warp(const Params& p, Route<C>& R, const Bars& bs) {
	int lane = threadIdx.x & 31;
	build_fin_order<C>(p, R);
	for (u32 seq = 0;; ++seq) {
		u32 slot = seq & (SQN - 1);
		mbar_wait(bs.sigfull + 8 * slot, (seq / SQN) & 1);
		int idx = bs.sig[slot];
		__syncwarp();
		if (idx < 0) break;
		if (lane == 0) {
			mbar_arrive(bs.sigempty + 8 * slot);
			AV("red.release.gpu.global.add.u32 [%0], %1;\n" ::"l"(p.ctr + idx), "r"(1) : "memory");
		}
	}
}
template <class C, int NST, int BYTES, int DRAW>
SD void a_stages(Ring& rg, const u8* Wb, u64 polW, u32 seqQ, int lane, int* tkp, int& slot, int& ph, int& tdraw) {
	constexpr int NA = Lay<C>::NA;
	for (int st = 0; st < NST; ++st) {
		if (st == DRAW && lane == 0) tdraw = atomicAdd(tkp, 1) - (int)gridDim.x;
		if (seqQ == 1 && st >= C::FB && st < NA) mbar_wait(rg.fullA + 8 * (st - C::FB), 0u);
		mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
		if (lane == 0) {
			u32 bar = rg.fullA + 8 * slot, dst = smem_u32(rg.aring + slot * C::ASZ);
			AV("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
				 ::"r"(bar), "r"((u32)BYTES) : "memory");
			AV("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
				 ::"r"(dst), "l"(Wb + (size_t)st * BYTES), "r"((u32)BYTES), "r"(bar), "l"(polW) : "memory");
		}
		if (++slot == NA) slot = 0, ph ^= 1;
	}
}
template <class C> DV void a_producer(const Params& p, Route<C>& R, Ring& rg, const Bars& bs,
		int total, int tfirst, bool pre, const Item& itpre, int* tkp) {
	int lane = threadIdx.x & 31, slot = 0, ph = 0, ticket = sfl(tfirst, 0);
	u32 seqQ = 0;
	u64 polW;
	AV("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polW));
	for (;;) {
		u32 qs = seqQ & (QD - 1);
		mbar_wait(bs.qempty + 8 * qs, ((seqQ / QD) & 1) ^ 1);
		bool live = ticket < total;
		Item it = {};
		int d0 = -1, d1 = 0, d2 = 0, d3 = 0;
		if (live) {
			if (seqQ == 0 && pre) it = itpre; else decode_item<C>(R, ticket, it);
			d0 = it.type | (it.e << 2) | (it.ntok << 8); d1 = it.type == 2 ? it.tok : it.c; d2 = it.ve; d3 = it.pair0;
		}
		if (lane == 0) {
			bs.qdesc[qs * 4] = d0; bs.qdesc[qs * 4 + 1] = d1; bs.qdesc[qs * 4 + 2] = d2; bs.qdesc[qs * 4 + 3] = d3;
			mbar_arrive(bs.qfull + 8 * qs);
		}
		++seqQ;
		if (!live) break;
		int tdraw = 0;
		if (it.type == 2) {
			if (lane == 0) tdraw = atomicAdd(tkp, 1) - (int)gridDim.x;
		} else {
			const u8* WB = it.type == 1 ? p.w2 : p.w13;
			int e = it.e;
			if constexpr (C::HELP)
				if (R.src[e] >= 0) {
					const HelpParams& h = static_cast<const HelpParams&>(p);
					WB = it.type == 1 ? h.rw2 : h.rw13, e = R.src[e];
				}
			const u8* Wb = WB + ((size_t)(e * (it.type == 1 ? C::NC2 : C::NC1) + it.c) * C::NS) * C::AS;
			if (it.ntok > C::GCAP) a_stages<C, C::NS, A_STAGE, C::NS - 1>(rg, Wb, polW, seqQ, lane, tkp, slot, ph, tdraw);
			else a_stages<C, C::NSS, C::ASZ, (C::NS - 9) / C::SSF>(rg, Wb, polW, seqQ, lane, tkp, slot, ph, tdraw);
		}
		ticket = sfl(tdraw, 0);
	}
}
template <class C>
SD void b_wide(const Params& p, const Route<C>& R, Ring& rg, const Item& it, int bw, int lane, int& slot, int& ph) {
	static_assert(C::SSF == 2, "wide B");
	constexpr int NI = C::GW / 4;
	int c0 = 2 * bw + (lane >> 4), r0 = it.pair0 + c0, nr = (it.ntok - c0 + 3) >> 2;
	u32 pc = (u32)(lane & 15), d0 = (u32)c0 * 128u, xo0 = ((pc & 7u) ^ (u32)c0) << 4;
	u32 xo1 = ((pc & 7u) ^ ((u32)c0 + 4u)) << 4, rowoff[NI];
	bool g2 = it.type == 1, hi = pc >= 8u;
	const char* sb = (const char*)(g2 ? p.inter : p.x) + pc * 16u;
	const u16* tk = R.tok + r0;
	for (int i = 0; i < NI; ++i) rowoff[i] = i < nr ? (g2 ? (u32)(r0 + 4 * i) : (u32)tk[4 * i]) * 8192u : 0u;
	for (int st = 0; st < C::NS; ++st) {
		mbar_wait(rg.emptyA + 8 * slot, ph ^ 1);
		u32 dst = (hi ? smem_u32(rg.bring + slot * C::BSZ) : smem_u32(rg.aring + slot * C::ASZ + A_STAGE)) + d0;
		u32 dst0 = dst + xo0, dst1 = dst + xo1;
		for (int i = 0; i < NI; ++i)
			if (i < nr) cp16(((i & 1) ? dst1 : dst0) + (u32)(512 * i), sb + (rowoff[i] + (u32)(st * 256)));
		cp_async_mbar_arrive(rg.fullA + 8 * slot);
		if (++slot == C::NB) slot = 0, ph ^= 1;
	}
}
template <class C> DV void b_producer(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, int bw) {
	constexpr int PPR = 16, NI = (C::GCAP * PPR + 63) / 64;
	static_assert(C::NSS % (2 * C::NB) == 0 && C::NS % (2 * C::NB) == 0, "whole laps");
	int lane = threadIdx.x & 31, slot = 0, ph = 0;
	u32 seqQ = 0;
	Item it;
	while (pop_q(bs, seqQ, lane, it)) {
		if (it.type == 2) continue;
		if (it.type == 1) spin_ge(p.ctr + CTR_D1 + it.ve, C::NC1);
		if (it.ntok > C::GCAP) { b_wide<C>(p, R, rg, it, bw, lane, slot, ph); continue; }
		int npieces = it.ntok * PPR, niter = (npieces - (bw * 32 + lane) + 63) >> 6;
		const bf16* rp[NI];
		u32 dofs[NI], dbase = smem_u32(rg.bring), dd[NI];
		for (int i = 0; i < NI; ++i) {
			int idx = bw * 32 + lane + 64 * i;
			rp[i] = p.x; dofs[i] = 0;
			if (idx < npieces) {
				int r = idx / PPR, pc = idx & (PPR - 1);
				size_t rrow = it.type == 1 ? (size_t)(it.pair0 + r) : (size_t)R.tok[it.pair0 + r];
				rp[i] = (it.type == 1 ? p.inter : p.x) + rrow * 4096 + pc * 8;
				dofs[i] = (u32)(r * C::BPITCH + pc * 16);
			}
			dd[i] = dbase + dofs[i];
		}
#pragma unroll 1
		for (int st0 = 0; st0 < C::NSS; st0 += C::NB) {
			u32 phs = (u32)((st0 / C::NB) & 1);
#pragma unroll
			for (int j = 0; j < C::NB; ++j) {
				mbar_wait(rg.emptyA + 8 * j, phs ^ 1u);
				for (int sub = 0; sub < C::SSF; ++sub)
					for (int i = 0; i < NI; ++i)
						if (i < niter) cp16(dd[i] + (u32)(j * C::BSZ + sub * C::BSLOT), rp[i] + (j * C::SSF + sub) * 128);
				cp_async_mbar_arrive(rg.fullA + 8 * j);
			}
			for (int i = 0; i < NI; ++i) rp[i] += C::NB * C::SSF * 128;
		}
	}
}
template <class C>
SD void run_producer_warp(const Params& p, Route<C>& R, Ring& rg, const Bars& bs, int warp, int tfirst) {
	int nch = (p.M + 31) >> 5, nchw = nch < NCONS ? nch : NCONS;
	if (warp == NCONS) {
		Item itpre = {};
		HeadRegs H;
		head_tables<C>(R, nch, H);
		int total = (C::NC1 + C::NC2) * H.nve + p.M * C::FS;
		bool pre = decode_first_reg<C>(H, sfl(tfirst, 0), itpre);
		a_producer<C>(p, R, rg, bs, total, tfirst, pre, itpre, p.ctr + CTR_TK);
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
template <class C> __global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(ParamsOf<C> p) {
	extern __shared__ __align__(128) u8 smem_raw[];
	using L = Lay<C>;
	Route<C>& R = *(Route<C>*)smem_raw;
	u64* bars = (u64*)(smem_raw + L::off_bar);
	u32 b0 = smem_u32(bars), braw = smem_u32(smem_raw) + (u32)L::off_bring;
	u32 araw = smem_u32(smem_raw) + (u32)(L::off_aring - L::apad);
	Ring rg{b0, b0 + 16 * 8, smem_raw + (L::off_aring - L::apad) + (((araw + 1023u) & ~1023u) - araw),
			smem_raw + L::off_bring + (((braw + 1023u) & ~1023u) - braw), 0, 0};
	Bars bs{b0 + 48 * 8, b0 + 50 * 8, b0 + 68 * 8, b0 + 72 * 8, (volatile int*)(bars + 76), (volatile int*)(bars + 80)};
	volatile int* cta_exit = (volatile int*)(bars + 84);
	int tid = threadIdx.x, warp = tid >> 5, t0 = warp * 32 + (tid & 31), tfirst = 0;
	uint4 ids0 = make_uint4(0u, 0u, 0u, 0u), ids1 = ids0;
	if (t0 < p.M && warp < NCONS) ids0 = *(const uint4*)(p.ids + t0 * 8), ids1 = *(const uint4*)(p.ids + t0 * 8 + 4);
	if (p.emap && p.ne <= 256 && tid < p.ne) { int v = __ldg(p.emap + tid); R.esl[tid] = (unsigned)v < 32u ? v : -1; }
	if (tid == NCONS * 32) {
		tfirst = atomicAdd(p.ctr + CTR_TK, 1) - (int)gridDim.x;
		for (int r = (int)blockIdx.x; r < p.M; r += (int)gridDim.x)
			AV("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p.x + (size_t)r * 4096), "r"(8192u) : "memory");
	}
	if (tid == (NCONS + 1) * 32) {
		for (int i = 0; i < L::NA; ++i) { mbar_init(rg.fullA + 8 * i, 65); mbar_init(rg.emptyA + 8 * i, NCONS); }
		for (int i = 0; i < QD; ++i) { mbar_init(bs.qfull + 8 * i, 1); mbar_init(bs.qempty + 8 * i, NCONS + 2); }
		cta_exit[0] = 0; cta_exit[1] = -1;
		for (int i = 0; i < SQN; ++i) { mbar_init(bs.sigfull + 8 * i, C::U); mbar_init(bs.sigempty + 8 * i, 1); }
		AV("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	if (tid == 0) {
		R.s_first = (int)smem_u32(rg.aring); R.s_last = (int)smem_u32(rg.bring);
		if constexpr (C::HELP && C::MMAXC > 512) R.ids = p.ids;
	}
	__syncthreads();
	if (tid == 0) R.fo_ready = 0;
	if constexpr (C::HELP)
		help_plan<C>(p.help, p.help_out, p.gs13, p.gs2, p.rgs13, p.rgs2, p.M, p.ne, p.nw, p.hs, p.me, &R, ids0, ids1);
	route_ballots<C>(p, R, ids0, ids1);
	__syncthreads();
	if (warp < NCONS) {
		AV("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
		route_scatter<C>(p, R);
		consumer_main<C>(p, R, rg, bs, cta_exit);
	} else {
		AV("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
		run_producer_warp<C>(p, R, rg, bs, warp, tfirst);
	}
}
using CfgBig = Cfg<384, 4>;
using CfgHot = Cfg<512, 2>;
using CfgWide = Cfg<1024, 2>;
using CfgBigH = Cfg<384, 4, true>;
using CfgWideH = Cfg<1024, 2, true>;
#undef WG_RS
#undef WG_A8
#undef WG_A7
#undef WG_A6
#undef WG_A5
#undef WG_A
#undef WG_L32
#undef WG_L28
#undef WG_L24
#undef WG_L20
#undef AV
#undef DV
#undef SD
}
namespace sglang {
struct MuseSparkMoeW4A16Sm90 {
	using TV = tvm::ffi::TensorView;
	template <class T> static T* ptr(const TV& t) { return (T*)t.data_ptr(); }
	template <class M, class... V>
	static void vfy(M&& m, V... v) { (static_cast<const host::TensorMatcher&&>(m).verify(v), ...); }
	template <class T, class... V>
	static void mc(host::SymbolicDevice& d, std::initializer_list<host::details::SizeRef> s, V... v) {
		vfy(host::TensorMatcher(s).template with_dtype<T>().with_device(d), v...);
	}
	template <class T, class... V> static void ms(host::SymbolicDevice& d, std::initializer_list<host::details::SizeRef> s,
			std::initializer_list<host::details::SizeRef> st, V... v) {
		vfy(host::TensorMatcher(s).with_strides(st).template with_dtype<T>().with_device(d), v...);
	}
	static void prepare_kernels() {
		using namespace muse_moe_w4a16;
		auto allow = []<class C>(C) {
			host::RuntimeDeviceCheck(
					cudaFuncSetAttribute(moe_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<C>::total));
		};
		allow(CfgBig{}); allow(CfgHot{}); allow(CfgWide{}); allow(CfgBigH{}); allow(CfgWideH{});
	}
	static void run(TV x, TV ids, tvm::ffi::Optional<TV> emap, TV gw, TV w13, TV w2, TV gs13, TV gs2, TV pn1,
			tvm::ffi::Optional<TV> help, TV help_out, TV rw13, TV rw2, TV rgs13, TV rgs2, int64_t me, int64_t nw, int64_t hs,
			TV inter, TV z, TV sq, TV ctr, TV out, double eps, int64_t num_ctas) {
		using namespace host;
		using namespace muse_moe_w4a16;
		SymbolicDevice dev{};
		dev.set_options<kDLCUDA>();
		SymbolicSize M{"tokens"}, P{"scratch_rows"}, Q{"sq_rows"}, C{"counters"};
		ms<bf16_t>(dev, {M, 4096}, {4096, 1}, x, out);
		ms<int32_t>(dev, {M, 8}, {8, 1}, ids);
		ms<float>(dev, {M, 8}, {8, 1}, gw);
		mc<u8>(dev, {32, 32, 32, 8, 2304}, w13);
		mc<u8>(dev, {32, 16, 32, 8, 2304}, w2);
		mc<float>(dev, {32}, gs13, gs2);
		mc<float>(dev, {4096}, pn1);
		ms<bf16_t>(dev, {P, 4096}, {4096, 1}, inter, z);
		ms<float>(dev, {Q, 128}, {128, 1}, sq);
		mc<int32_t>(dev, {C}, ctr);
		int64_t m = M.unwrap();
		RuntimeCheck(m >= 1 && m <= CfgWide::MMAXC && P.unwrap() >= 8 * m && Q.unwrap() >= 8 * m && C.unwrap() >= CTR_N
				&& (uintptr_t)ids.data_ptr() % 16 == 0, "bad moe args");
		static_assert(sizeof(HelpScratch) <= sizeof(Route<CfgBigH>::tok), "help scratch");
		HelpParams p{};
		static_cast<Params&>(p) = {ptr<const bf16>(x), ptr<const int>(ids), nullptr, ptr<const float>(gw), ptr<const u8>(w13),
				ptr<const u8>(w2), ptr<const float>(gs13), ptr<const float>(gs2), ptr<const float>(pn1), ptr<bf16>(inter),
				ptr<bf16>(z), ptr<float>(sq), ptr<bf16>(out), ptr<int>(ctr), (int)m, 0, (float)eps};
		if (emap.has_value()) {
			SymbolicSize E{"experts"};
			ms<int32_t>(dev, {E}, {1}, emap.value());
			p.emap = ptr<const int>(emap.value()); p.ne = (int)E.unwrap();
		}
		if (help.has_value()) {
			SymbolicSize J{"replicas"};
			ms<int32_t>(dev, {2 * p.ne + nw * hs}, {1}, help.value());
			ms<int32_t>(dev, {p.ne + 32}, {1}, help_out);
			mc<u8>(dev, {J, 32, 32, 8, 2304}, rw13);
			mc<u8>(dev, {J, 16, 32, 8, 2304}, rw2);
			mc<float>(dev, {J}, rgs13, rgs2);
			RuntimeCheck(p.emap && p.ne <= 256 && nw <= 8 && hs >= 1 && nw * hs <= 32 && me >= 0 && me < nw && J.unwrap() == hs,
					"bad EP help");
			p.help = ptr<const int>(help.value()); p.help_out = ptr<int>(help_out);
			p.rw13 = ptr<const u8>(rw13); p.rw2 = ptr<const u8>(rw2);
			p.rgs13 = ptr<const float>(rgs13); p.rgs2 = ptr<const float>(rgs2);
			p.me = (int)me; p.nw = (int)nw; p.hs = (int)hs;
		}
		dim3 grid((unsigned)num_ctas);
		auto launch = [&]<class K>(K, const ParamsOf<K>& a) {
			LaunchKernel(grid, dim3(NTHREADS), dev.unwrap(), Lay<K>::total)(moe_kernel<K>, a);
		};
		if (p.help && m <= NCONS * 32) launch(CfgBigH{}, p);
		else if (p.help) launch(CfgWideH{}, p);
		else if (m <= CfgBig::MMAXC) launch(CfgBig{}, p);
		else if (m <= CfgHot::MMAXC) launch(CfgHot{}, p);
		else launch(CfgWide{}, p);
	}
};
}
