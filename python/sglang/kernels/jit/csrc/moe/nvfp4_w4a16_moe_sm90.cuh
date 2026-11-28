// Hopper prefill MoE expert GEMM, NVFP4 weights x BF16 activations: out^T = W x X^T per expert on wgmma
#include <tvm/ffi/container/tensor.h>
#include "w4a16_sm90_helpers.cuh"
namespace sglang::nvfp4_moe_sm90 {
using namespace w4a16_sm90;
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t;
using i32 = int32_t; using i64 = int64_t; using bf16 = __nv_bfloat16;
#define AV asm volatile
constexpr int TN = 256, BR = 64, MR = 256, SK = 64, TB = MR * SK * 2, WB = 4096, SB = 512, UB = 2304, CU = 8;
struct Params {
	const bf16* x; const i32* w; const float* gs; const i32* sid; i32* eid; const i32 *tl, *nt; bf16* out;
	i64 ldx, ldo; int k, nc, nv, tk; const i32* we; const float* gse; int ne; const i64* op; int orw; float oinv;
	const i32* rdy;
};
SGL_DEVICE void cpa16(u32 d, const void* s, bool v) {
	AV("cp.async.cg.shared.global [%0],[%1],16,%2;\n" ::"r"(d), "l"(s), "r"(v ? 16 : 0));
}
SGL_DEVICE void cpa8(u32 d, const void* s) { AV("cp.async.ca.shared.global [%0],[%1],8;\n" ::"r"(d), "l"(s)); }
SGL_DEVICE void cpa4(u32 d, const void* s) { AV("cp.async.ca.shared.global [%0],[%1],4;\n" ::"r"(d), "l"(s)); }
SGL_DEVICE void cpac() { AV("cp.async.commit_group;\n" ::: "memory"); }
SGL_DEVICE void cpaw0() { AV("cp.async.wait_group 0;\n" ::: "memory"); }
SGL_DEVICE void cpawa() { AV("cp.async.wait_all;\n" ::: "memory"); }
SGL_DEVICE void bulk_copy(u32 d, const void* s, u32 b, u32 bar) {
	AV("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0],%1;\n" ::"r"(bar), "r"(b) : "memory");
	AV("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];\n"
		 ::"r"(d), "l"(s), "r"(b), "r"(bar) : "memory");
}
SGL_DEVICE u64 gtns() { u64 t; AV("mov.u64 %0,%%globaltimer;\n" : "=l"(t)); return t; }
constexpr u64 WT = 10000000000ull;
SGL_DEVICE void mwait(u32 b, u32 p) {
	if (mbar_try_wait(b, p)) return;
	u64 s = gtns(); while (!mbar_try_wait(b, p)) if (gtns() - s > WT) __trap();
}
template <u32 R> SGL_DEVICE void rinc() { AV("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R)); }
template <u32 R> SGL_DEVICE void rdec() { AV("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R)); }
template <int N> SGL_DEVICE void fence_regs(float (&d)[N]) {
	for (int i = 0; i < N; ++i) AV("" : "+f"(d[i])::"memory");
}
SGL_DEVICE void fence_regs(u32 (&a)[4]) { for (int i = 0; i < 4; ++i) AV("" : "+r"(a[i])::"memory"); }
SGL_DEVICE u64 sdesc(u32 a) { return u64((a & 0x3FFFF) >> 4) | (u64(1) << 16) | (u64(64) << 32) | (u64(1) << 62); }
template <int N> SGL_DEVICE void wgmma_rs(float (&d)[N / 2], const u32 (&a)[4], u64 db);
#define D4(i) "+f"(d[i]),"+f"(d[i+1]),"+f"(d[i+2]),"+f"(d[i+3])
#define D8(i) D4(i),D4(i+4)
#define D32(i) D8(i),D8(i+8),D8(i+16),D8(i+24)
#define WA "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db)
#define P10(t) "%" #t "0,%" #t "1,%" #t "2,%" #t "3,%" #t "4,%" #t "5,%" #t "6,%" #t "7,%" #t "8,%" #t "9,"
#define P30 P10() P10(1) P10(2)
#define P60 P30 P10(3) P10(4) P10(5)
#define P90 P60 P10(6) P10(7) P10(8)
#define WGR(N, R, A, ...) template <> SGL_DEVICE void wgmma_rs<N>(float (&d)[N / 2], const u32 (&a)[4], u64 db) { \
	AV("{\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" R "}," A ",1,1,1,0;\n}\n" : __VA_ARGS__ : WA); }
WGR(16, "%0,%1,%2,%3,%4,%5,%6,%7", "{%8,%9,%10,%11},%12", D8(0))
WGR(32, P10() "%10,%11,%12,%13,%14,%15", "{%16,%17,%18,%19},%20", D8(0), D8(8))
WGR(64, P30 "%30,%31", "{%32,%33,%34,%35},%36", D32(0))
WGR(128, P60 "%60,%61,%62,%63", "{%64,%65,%66,%67},%68", D32(0), D32(32))
WGR(192, P90 "%90,%91,%92,%93,%94,%95", "{%96,%97,%98,%99},%100", D32(0), D32(32), D32(64))
WGR(256, P90 P10(9) P10(10) P10(11) "%120,%121,%122,%123,%124,%125,%126,%127", "{%128,%129,%130,%131},%132",
		D32(0), D32(32), D32(64), D32(96))
#undef D4
#undef D8
#undef D32
#undef WA
#undef P10
#undef P30
#undef P60
#undef P90
#undef WGR
SGL_DEVICE u32 lds1(u32 a) { u32 v; AV("ld.shared.u32 %0,[%1];\n" : "=r"(v) : "r"(a)); return v; }
SGL_DEVICE void stmatrix_x4_trans(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
	AV("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0],{%1,%2,%3,%4};\n"
		 ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
SGL_DEVICE uint4 lds4(u32 a) {
	uint4 v;
	AV("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
	return v;
}
SGL_DEVICE u32 spair(u32 f, u32 s) { return __byte_perm(f, 0, s) * 16u + 0x73807380u; }
SGL_DEVICE uint2 lds2(u32 a) {
	uint2 v; AV("ld.shared.v2.u32 {%0,%1},[%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
SGL_DEVICE u32 lcon(u32 v) { return __shfl_sync(~0u, v, threadIdx.x & 31); }
SGL_DEVICE u32 pk2(float l, float h) { __nv_bfloat162 v = __floats2bfloat162_rn(l, h); return *(const u32*)&v; }
SGL_DEVICE float lof(u32 v) { return __uint_as_float(v << 16); }
SGL_DEVICE float hif(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
template <bool S> __host__ __device__ constexpr int estr() { return S ? 144 : 272; }
SGL_DEVICE void hpub(const Params& p, int r0) { __threadfence(); atomicAdd(p.eid + r0 / BR, 1 << 16); }
SGL_DEVICE void handoff_wait(const Params& p, int r0) {
	const i32* c = p.eid + r0 / BR; int need = p.k / SK, v; u64 s = gtns();
	AV("ld.acquire.gpu.global.b32 %0,[%1];\n" : "=r"(v) : "l"(c) : "memory"); while ((v >> 16) < need) {
		if (gtns() - s > WT) __trap();
		__nanosleep(64); AV("ld.acquire.gpu.global.b32 %0,[%1];\n" : "=r"(v) : "l"(c) : "memory"); }
}
SGL_DEVICE void gather_wait(const Params& p, int r0, int rows) {
	int need = (r0 + rows + BR - 1) / BR, v; u64 s = gtns();
	AV("ld.acquire.gpu.global.b32 %0,[%1];\n" : "=r"(v) : "l"(p.rdy) : "memory"); while (v < need) {
		if (gtns() - s > WT) __trap();
		__nanosleep(64); AV("ld.acquire.gpu.global.b32 %0,[%1];\n" : "=r"(v) : "l"(p.rdy) : "memory"); }
}
template <int C> SGL_DEVICE void csync() { named_barrier(C == MR ? 1 : 1 + 2 * ((threadIdx.x - 128) >> 8), TN); }
template <int R, bool S, int C>
SGL_DEVICE void epilogue(const Params& p, u8* epi, int* rts, float (&acc)[R / 2], int ct, int r0, int ex, int ft) {
	constexpr int J = R / 8, K = estr<S>();
	int cwg = ct >> 7, wp = (ct >> 5) & 3, ln = ct & 31, m = ln >> 3, rt = ct < R ? p.sid[r0 + ct] : 0;
	float g = (ex < p.ne ? p.gs[ex] : p.gse[ex - p.ne]) * 0x1p7f; u32 gs = pk2(g, g);
	u32 sa = smem_u32(epi) + (S ? cwg * C * K : 0) + ((m >> 1) * 8 + (ln & 7)) * K +
					 ((S ? 0 : 64 * cwg) + 16 * wp + 8 * (m & 1)) * 2; csync<C>();
	if (S && C != MR && ct == 0 && rts[C + 1] > 0) hpub(p, rts[C]);
	if (ct < R) rts[ct] = rt;
	if (ct == 0) { rts[C] = r0; rts[C + 1] = R; rts[C + 2] = ft; }
	for (int j = 0; j < J; j += 2) {
		u32 v[4]; for (int e = 0; e < 4; ++e) { int i = 4 * j + 2 * e; v[e] = bf16x2_mul(pk2(acc[i], acc[i + 1]), gs); }
		stmatrix_x4_trans(sa + j * 8 * K, v[0], v[1], v[2], v[3]); } csync<C>();
}
template <bool S, int C> __host__ __device__ constexpr int schk() { return C * (S ? 8 : 16) / TN; }
template <bool S, int C, bool D = false>
SGL_DEVICE void store_staged(const Params& p, const u8* epi, const int* rts, int ct, int q) {
	constexpr int K = S ? 8 : 16, ST = estr<S>(); int i = ct + q * TN, r = i / K, c = i % K; if (r >= rts[C + 1]) return;
	int r0 = rts[C], ft = rts[C + 2], rt = rts[r]; if (rt >= p.nv) return; u32 ea = smem_u32(epi); if constexpr (S) {
		uint4 g = lds4(ea + r * ST + c * 16), u = lds4(ea + (C + r) * ST + c * 16);
		u32 gt[4] = {g.x, g.y, g.z, g.w}, up[4] = {u.x, u.y, u.z, u.w}, y[4];
		for (int e = 0; e < 4; ++e) y[e] = pk2(silu_mul(lof(gt[e]), lof(up[e])), silu_mul(hif(gt[e]), hif(up[e])));
		*(uint4*)(p.out + i64(r0 + r) * p.ldo + 64 * ft + c * 8) = make_uint4(y[0], y[1], y[2], y[3]); } else {
		bf16* o = p.out; int dr = rt; if (D && p.op != nullptr) {
			int ow = __float2int_rz((float(rt) + 0.5f) * p.oinv); o = (bf16*)p.op[ow]; dr = rt - ow * p.orw; }
		*(uint4*)(o + i64(dr) * p.ldo + 128 * ft + c * 8) = lds4(ea + r * ST + c * 16); }
}
constexpr int WTN = 384, SWR = 128, SR = 24, SCR = 216, LR = 168, PR = 56, CR = 224, LT = 640, LNR = 32, LCR = 104;
constexpr int STG = 4, EB = 2 * MR * estr<true>(), LEB = 2 * LNR * estr<true>(), NW = MR + 8, NB = 2 * NW * 4;
template <bool S, int W> constexpr bool SWG = S && W < 2;
constexpr int SMB = STG * (TB + WB + SB) + EB + (MR + 4) * 4 + NB + (2 * STG + 4) * 8 + 1024;
struct WsSmem { u8* t; u32* w; u8 *s, *e; int* r; u32 f, m, tr, sg; };
struct Tile { int r0, n, e, f; };
template <int W> SGL_DEVICE int2 unit_tile(const Params& p, int u, int ft) {
	int f = W == 2 ? ft / 2 : ft; return make_int2((W == 2 ? p.nt[1] : 0) + u / f, (W == 2 ? 2 : 1) * (u % f));
}
constexpr u32 NOR = ~0u, WHI = 2 * 64 * 128, PB = WB + SB, LB = 2 * LNR * 128, CS = CU * UB;
constexpr int WR = 64;
template <int R> constexpr int KP = R <= WR ? 2 : 1;
SGL_DEVICE u32 nunit(const WsSmem& sm, int b) { return sm.f - NB + b * NW * 4; }
SGL_DEVICE void sts2(u32 a, u32 x, u32 y) {
	AV("st.shared.v2.u32 [%0],{%1,%2};\n" ::"r"(a), "r"(x), "r"(y) : "memory");
}
SGL_DEVICE void sts1(u32 a, u32 x) { AV("st.shared.u32 [%0],%1;\n" ::"r"(a), "r"(x) : "memory"); }
template <int W> SGL_DEVICE void funit(const Params& p, const WsSmem& sm, int u, int b, int st) {
	u32 nx = nunit(sm, b); int r = 2 * threadIdx.x; if (st == 0) {
		if (threadIdx.x == 0) cpa4(nx + (MR + 4) * 4, p.tl + unit_tile<W>(p, u, p.nc / 128).x);
		cpac(); return; } cpaw0(); if (st == 1) named_barrier(2, 128);
	int inf = lds1(nx + (MR + 4) * 4), r0 = (inf & 0xFFFFF) * BR, rs = (inf >> 20) * (BR / 2);
	if (W == 2 && rs == 0) rs = LNR / 2;
	if (st == 1) {
		if (r < rs) cpa8(nx + r * 4, p.sid + r0 + r);
		if (threadIdx.x == 0) cpa4(nx + (MR + 2) * 4, p.eid + (inf & 0xFFFFF));
		cpac(); return; } if (r < rs) { uint2 q = lds2(nx + r * 4); int rt[2] = {int(q.x), int(q.y)}; u32 o[2];
		for (int e = 0; e < 2; ++e) {
			int xr = p.tk <= 0 ? r0 + r + e : p.tk & (p.tk - 1) ? rt[e] / p.tk : rt[e] >> (__ffs(p.tk) - 1);
			o[e] = rt[e] < p.nv ? u32(xr * p.ldx * 2) : NOR; } sts2(nx + r * 4, o[0], o[1]); } if (threadIdx.x == 0) {
		sts2(nx + MR * 4, r0, rs); sts1(nx + (MR + 3) * 4, unit_tile<W>(p, u, p.nc / 128).y); mbar_arrive(sm.tr + 8 * b); }
}
template <int W> SGL_DEVICE void fnext(const Params& p, const WsSmem& sm, int u, int us, u32 it, int ks) {
	if ((ks != 1 && ks != 5 && ks != 9) || u + gridDim.x >= us) return;
	funit<W>(p, sm, u + gridDim.x, (it / (p.k / SK) + 1) & 1, ks / 4);
}
SGL_DEVICE Tile ptile(u32 nx) {
	uint4 t = lds4(nx + MR * 4); return Tile{int(t.x), int(t.y), int(t.z & 0xFFFF), int(t.w)};
}
template <int RI> SGL_DEVICE u32 roffs(u32 nx, int r0, u32 (&o)[RI]) {
	u32 v = 0; for (int i = 0; i < RI; ++i) {
		u32 x = lds1(nx + (r0 + 16 * i) * 4); o[i] = x != NOR ? x : 0u; v |= u32(x != NOR) << i; } return v;
}
template <int R, int W>
SGL_DEVICE void produce_tile(const Params& p, const WsSmem& sm, const Tile& t, int u, int us, u32& it) {
	constexpr int RI = R / 16, P = KP<R>; int pt = threadIdx.x, ks_n = p.k / SK, c = pt & 7, r0 = pt >> 3;
	u32 off[RI], val = roffs<RI>(nunit(sm, it / ks_n & 1), r0, off);
	bool ex = t.e >= p.ne; i64 e = ex ? t.e - p.ne : t.e, cb = i64(p.k / 128) * CU * UB;
	const u8* blk = (const u8*)(ex ? p.we : p.w) + e * (i64(p.nc) * p.k / 16 * 9) + (t.f >> 1) * cb + 4 * (t.f & 1) * UB;
	const u8 *w0 = blk + (pt >> 6) * UB + (pt & 63) * 16;
	const u8 *s0 = blk + (pt >> 4) * UB + 2048 + ((pt >> 3) & 1) * 128 + (pt & 7) * 16;
	u32 wd = smem_u32(sm.w) + pt * 16, sd = smem_u32(sm.s) + (pt & 63) * 8;
	u32 td = smem_u32(sm.t) + r0 * 128 + ((c ^ (r0 & 7)) << 4), hi = smem_u32(sm.t) + WHI;
	const char* xb = (const char*)(p.x + c * 8); for (int ks = 0; ks < ks_n / P; ++ks, ++it) {
		u32 s = it % STG; mwait(sm.m + 8 * s, ((it / STG) & 1) ^ 1); if (W == 2) {
			if (pt == 0) bulk_copy(smem_u32(sm.t) + s * TB + LB, blk + ks * CS, CS, sm.f + 8 * s);
		} else { for (int q = 0; q < P; ++q) {
				int kb = P == 2 ? ks * P / 2 + q / 2 : ks >> 1, kh = P == 2 ? q & 1 : ks & 1; i64 wo = kb * (CU * UB) + kh * 1024;
				u32 w = q ? hi + s * TB + (q - 1) * PB + pt * 16 : wd + s * WB;
				cpa16(w, w0 + wo, true); cpa16(w + 2048, w0 + wo + 2 * UB, true); } if (pt < 64) for (int q = 0; q < P; ++q) {
				int kb = P == 2 ? ks * P / 2 + q / 2 : ks >> 1, kh = P == 2 ? q & 1 : ks & 1;
				cpa8(q ? hi + s * TB + (q - 1) * PB + WB + (pt & 63) * 8 : sd + s * SB, s0 + kb * (CU * UB) + kh * 8); } }
		u32 dst = td + s * TB; for (int i = 0; i < RI; ++i)
			for (int q = 0; q < P; ++q) cpa16(dst + q * R * 128 + i * 2048, xb + q * SK * 2 + off[i], (val >> i) & 1u);
		cp_async_mbar_arrive(sm.f + 8 * s); xb += P * SK * 2; fnext<W>(p, sm, u, us, it, ks); } it += ks_n - ks_n / P;
}
template <int R, bool H> SGL_DEVICE void wgmma_tile(float (&acc)[R / 2], const u32 (&a)[4], u64 d) {
	if constexpr (H && R == 256) {
		wgmma_rs<128>(*(float(*)[64])&acc[0], a, d); wgmma_rs<128>(*(float(*)[64])&acc[64], a, d + 1024);
	} else wgmma_rs<R>(acc, a, d);
}
template <int R, bool S, int W, bool D>
SGL_DEVICE void consume_tile(const Params& p, const WsSmem& sm, const Tile& t, u32& it, bool last) {
	constexpr int A = R / 2, C = W == 2 ? LNR : MR, Q = R == 192 ? 2 : 1, ST = schk<S, C>();
	constexpr bool SW = SWG<S, W>;
	int ct = W == 2 ? (threadIdx.x - 128) & (TN - 1) : threadIdx.x - 128, pr = W == 2 ? (threadIdx.x - 128) / TN : 0;
	u8* epi = sm.e + pr * LEB; int* rts = sm.r + pr * (LNR + 4);
	int cwg = ct >> 7, wp = (ct >> 5) & 3, ln = ct & 31, ks_n = p.k / SK, ix = S ? 2 * wp + cwg : 4 * cwg + wp;
	u32 w0 = lcon(smem_u32(sm.w) + ix * 512 + ln * 16), s0 = lcon(smem_u32(sm.s) + ix * 64 + (ln >> 2) * 8);
	u32 thi = smem_u32(sm.t) + WHI + ix * 512 + ln * 16, wsc = WB - (ix * 512 + ln * 16) + ix * 64 + (ln >> 2) * 8;
	u32 ln0 = smem_u32(sm.t) + LB + (4 * pr + (ix >> 1)) * UB; u32 lw = W == 2 ? lcon(ln0 + (ix & 1) * 512 + ln * 16) : 0;
	u32 ls = W == 2 ? lcon(ln0 + 2048 + (ix & 1) * 128 + (ln >> 2) * 16) : 0;
	u64 d0 = sdesc(smem_u32(sm.t)); float acc[A]; for (int i = 0; i < A; ++i) acc[i] = 0.0f;
	u32 a[2 * Q][4], ag[2][4][4]; [[maybe_unused]] u32 uj = it / ks_n;
	auto st = [&](int q) { if constexpr (!SW) store_staged<S, C, D>(p, epi, rts, ct, q); };
	auto stg = [&](u32 s, u32 par, bool rel, int q) { mwait(sm.f + 8 * s, par); fence_proxy_async();
		uint4 w4 = lds4(w0 + s * WB); uint2 s2 = lds2(s0 + s * SB); u64 d = d0 + s * (TB >> 4);
		u32 wd[4] = {w4.x, w4.y, w4.z, w4.w}, sc[4] = {s2.x, s2.x, s2.y, s2.y};
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
			u32(&ak)[4] = a[kk % (2 * Q)]; dequant_fragment(wd[kk], spair(sc[kk], kk & 1 ? 0x4341u : 0x4240u), ak);
			fence_regs(ak); fence_regs(acc); wgmma_fence(); wgmma_tile<R, SW>(acc, ak, d + kk * 2); wgmma_commit();
			if (kk == 1 && q < ST) st(q);
			wgmma_wait<Q>(); fence_regs(acc); if (kk == Q - 1 && rel) mbar_arrive(sm.m + 8 * ((s + STG - 1) % STG)); } };
	auto wstg = [&](u32 s, u32 par, bool rel, int q) { constexpr int P = KP<R>;
		mwait(sm.f + 8 * s, par); fence_proxy_async();
		u32 hi = thi + s * TB, wd[4 * P], sc[4 * P]; u64 d = d0 + s * (TB >> 4); for (int h = 0; h < P; ++h) {
			uint4 w4 = lds4(W == 2 ? lw + s * TB + h * 1024 : h ? hi + (h - 1) * PB : w0 + s * WB);
			wd[4 * h] = w4.x; wd[4 * h + 1] = w4.y; wd[4 * h + 2] = w4.z; wd[4 * h + 3] = w4.w; } for (int h = 0; h < P; ++h) {
			uint2 s2 = lds2(W == 2 ? ls + s * TB + h * 8 : h ? hi + (h - 1) * PB + wsc : s0 + s * SB);
			sc[4 * h] = sc[4 * h + 1] = s2.x; sc[4 * h + 2] = sc[4 * h + 3] = s2.y; }
#pragma unroll
		for (int h = 0; h < P; ++h) {
			for (int kk = 0; kk < 4; ++kk) {
				dequant_fragment(wd[4 * h + kk], spair(sc[4 * h + kk], kk & 1 ? 0x4341u : 0x4240u), ag[h & 1][kk]);
				fence_regs(ag[h & 1][kk]); } fence_regs(acc); wgmma_fence();
			for (int kk = 0; kk < 4; ++kk) wgmma_rs<R>(acc, ag[h & 1][kk], d + h * (R * 8) + kk * 2);
			wgmma_commit(); if (h == 0 && q < ST) st(q); wgmma_wait<1>(); fence_regs(acc);
			if (h == 0 && rel) mbar_arrive(sm.m + 8 * ((s + STG - 1) % STG));
		} }; for (int ks = 0; ks < ks_n / KP<R>; ks += STG, it += STG) { u32 par = (it / STG) & 1;
#pragma unroll
		for (int s = 0; s < STG; ++s)
			if constexpr (R <= WR) wstg(s, par, ks + s > 0, ks + s); else stg(s, par, ks + s > 0, ks + s);
	} wgmma_wait<0>(); fence_regs(acc); mbar_arrive(sm.m + 8 * ((it - 1) % STG)); it += ks_n - ks_n / KP<R>;
	if constexpr (SW) mwait(sm.sg + 8, uj & 1);
	epilogue<R, S, C>(p, epi, rts, acc, ct, t.r0, t.e, t.f + pr); if constexpr (SW) if (ct == 0) mbar_arrive(sm.sg);
	if (last) {
		for (int q = 0; q < ST; ++q) st(q);
		if (S && !SW) { csync<C>(); if (ct == 0) hpub(p, t.r0); }
	}
}
template <bool P, bool S, int W, bool D = false> __device__ void unit_loop(const Params& p, const WsSmem& sm) {
	int ft = p.nc / 128, us = W == 2 ? (p.nt[0] - p.nt[1]) * (ft / 2) : p.nt[0] * ft, ks_n = p.k / SK; u32 it = 0;
	if constexpr (P) if (blockIdx.x < us) for (int s = 0; s < 3; ++s) funit<W>(p, sm, blockIdx.x, 0, s);
	for (int u = blockIdx.x; u < us; u += gridDim.x) {
		int j = it / ks_n; u32 cur = nunit(sm, j & 1); Tile t; if constexpr (P) { named_barrier(2, 128); t = ptile(cur);
			if (!S) { if (threadIdx.x == 0) handoff_wait(p, t.r0); named_barrier(2, 128); }
			else if constexpr (D) { if (threadIdx.x == 0) gather_wait(p, t.r0, t.n); named_barrier(2, 128); }
		} else { mwait(sm.tr + 8 * (j & 1), (j >> 1) & 1); t = ptile(cur); }
#define TC(R) if constexpr (!P) { consume_tile<R, S, W, D>(p, sm, t, it, u + gridDim.x >= us); } \
	else { produce_tile<R, W>(p, sm, t, u, us, it); } break
		switch (W == 2 ? LNR : t.n) { case 256: TC(256); case 192: TC(192); case 128: TC(128);
			default: if constexpr (W == 2) { if (t.n == LNR / 2) { TC(LNR / 2); } TC(LNR); } else { TC(64); } }
#undef TC
	} if constexpr (P) cpawa();
}
template <int W> __device__ void store_loop(const Params& p, const WsSmem& sm) {
	int us = p.nt[0] * (p.nc / 128), s = threadIdx.x - 128 - TN; constexpr int ST = schk<true, MR>();
	if (s == 0) mbar_arrive(sm.sg + 8);
	for (int u = blockIdx.x, j = 0; u < us; u += gridDim.x, ++j) {
		mwait(sm.sg, j & 1);
		for (int q = 0; q < 2 * ST; ++q) store_staged<true, MR>(p, sm.e, sm.r, s + (q & 1) * 128, q >> 1);
		named_barrier(3, 128); if (s == 0) { hpub(p, sm.r[MR]); mbar_arrive(sm.sg + 8); } }
}
template <bool S, int W, bool D = false> __global__ void __launch_bounds__(W == 2 ? LT : SWG<S, W> ? WTN + 128 : WTN, 1)
moe_gemm_kernel(const Params __grid_constant__ p) {
	extern __shared__ u8 sraw[]; u8* b = (u8*)((uintptr_t(sraw) + 1023) & ~uintptr_t(1023)); WsSmem sm;
	sm.t = b; sm.w = (u32*)(b + STG * TB); sm.s = b + STG * (TB + WB); sm.e = sm.s + STG * SB; sm.r = (int*)(sm.e + EB);
	sm.f = smem_u32(sm.r + MR + 4) + NB; sm.m = sm.f + 8 * STG; sm.tr = sm.m + 8 * STG; sm.sg = sm.tr + 16;
	if (threadIdx.x == 0) {
		for (int s = 0; s < STG; ++s) { mbar_init(sm.f + 8 * s, 128); mbar_init(sm.m + 8 * s, W == 2 ? 2 * TN : TN); }
		mbar_init(sm.tr, 1); mbar_init(sm.tr + 8, 1); mbar_init(sm.sg, 1); mbar_init(sm.sg + 8, 1);
		sm.r[W == 2 ? LNR + 1 : MR + 1] = 0; if (W == 2) sm.r[2 * LNR + 5] = 0; }
	__syncthreads(); device::PDLTriggerSecondary<W == 1>(); if (W == 2 && S) device::PDLTriggerSecondary<true>();
	if (threadIdx.x < 128) { rdec<PR>(); unit_loop<true, S, W, D>(p, sm); }
	else if (SWG<S, W> && threadIdx.x >= 128 + TN) { if constexpr (SWG<S, W>) { rdec<SR>(); store_loop<W>(p, sm); } }
	else { rinc<W == 2 ? LCR : SWG<S, W> ? SCR : CR>(); unit_loop<false, S, W, D>(p, sm); }
	if (!S) device::PDLWaitPrimary<true>();
}
constexpr int AT = 512, AW = AT / 32;
SGL_DEVICE int route_expert(const i32* ids, int i, int n, int ne) {
	int e = i < n ? ids[i] : -1; return e >= 0 && e < ne ? e : -1;
}
template <bool P = false> SGL_DEVICE void cwr(const i32* ids, int n, int ne, int pw, int* cnt, i32* sid = nullptr) {
	if constexpr (!P) { for (int i = threadIdx.x; i < ne * AW; i += AT) cnt[i] = 0; __syncthreads(); }
	int wp = threadIdx.x / 32, ln = threadIdx.x % 32, f0 = (blockIdx.x * AW + wp) * pw;
	for (int i = f0; i < f0 + pw; i += 32) {
		int e = route_expert(ids, i + ln, n, ne); u32 sm = __match_any_sync(~0u, e);
		if constexpr (P) { if (e >= 0) sid[cnt[e * AW + wp] + __popc(sm & ((1u << ln) - 1))] = i + ln; __syncwarp(); }
		if (e >= 0 && ln == __ffs(sm) - 1) cnt[e * AW + wp] += __popc(sm);
		__syncwarp(); }
}
__global__ void __launch_bounds__(AT)
count_routes_kernel(const i32* __restrict__ ids, int n, int ne, int pw, i32* __restrict__ cc) {
	extern __shared__ int cnt[]; cwr(ids, n, ne, pw, cnt); __syncthreads(); for (int e = threadIdx.x; e < ne; e += AT) {
		int s = 0; for (int w = 0; w < AW; ++w) s += cnt[e * AW + w]; cc[e * gridDim.x + blockIdx.x] = s; }
}
SGL_DEVICE bool slast(int n, int nb) { return nb > 1 && nb % 4 == 1 && n <= (nb - 1) * BR + BR / 2; }
__global__ void __launch_bounds__(AT) sort_routes_kernel(
		const i32* __restrict__ ids, int n, int ne, int pw, const i32* __restrict__ cc,
		i32* __restrict__ sid, i32* __restrict__ eid, i32* __restrict__ tl, i32* __restrict__ nt) {
	extern __shared__ int cnt[];
	int *rts = cnt + ne * AW, *st = rts + ne, *b0 = st + ne, *t0 = b0 + ne + 1, *tln = t0 + ne;
	int wp = threadIdx.x / 32, ln = threadIdx.x % 32; cwr(ids, n, ne, pw, cnt); for (int e = wp; e < ne; e += AW) {
		int tot = 0, bef = 0; for (int c = ln; c < int(gridDim.x); c += 32) {
			int v = cc[e * gridDim.x + c]; tot += v; bef += c < int(blockIdx.x) ? v : 0; }
		tot = __reduce_add_sync(~0u, tot); bef = __reduce_add_sync(~0u, bef); if (ln == 0) { rts[e] = tot; st[e] = bef; } }
	__syncthreads(); if (wp == 0) { int bb = 0, tb = 0; for (int e0 = 0; e0 < ne; e0 += 32) {
			int e = e0 + ln, nb = e < ne ? (rts[e] + BR - 1) / BR : 0, ntl = (nb + 3) / 4, sb = nb, stl = ntl;
			for (int d = 1; d < 32; d <<= 1) {
				int ub = __shfl_up_sync(~0u, sb, d), ut = __shfl_up_sync(~0u, stl, d);
				sb += ln >= d ? ub : 0; stl += ln >= d ? ut : 0; }
			if (e < ne) { st[e] += (bb + sb - nb) * BR; b0[e] = bb + sb - nb; t0[e] = tb + stl - ntl; }
			bb += __shfl_sync(~0u, sb, 31); tb += __shfl_sync(~0u, stl, 31); } int bef = 0; for (int c = 0; c < 5; ++c) {
			for (int e0 = 0; e0 < ne; e0 += 32) {
				int e = e0 + ln, v = e < ne ? rts[e] : 0, nb = (v + BR - 1) / BR;
				int k = v == 0 ? -1 : v <= BR / 2 ? 4 : nb >= 4 ? 0 : 4 - nb; bool lp = slast(v, nb);
				int ntl = k == c ? (nb + 3) / 4 - lp : c == 4 && lp, stl = ntl;
				for (int d = 1; d < 32; d <<= 1) { int ut = __shfl_up_sync(~0u, stl, d); stl += ln >= d ? ut : 0; }
				if (k == c) t0[e] = bef + stl - ntl;
				if (c == 4 && lp) tln[e] = bef + stl - ntl;
				bef += __shfl_sync(~0u, stl, 31); } if (c == 3 && ln == 0 && blockIdx.x == 0) nt[1] = bef; }
		if (ln == 0) { b0[ne] = bb; if (blockIdx.x == 0) nt[0] = tb; }
	} __syncthreads(); for (int e = threadIdx.x; e < ne; e += AT) {
		int r = st[e]; for (int w = 0; w < AW; ++w) { int v = cnt[e * AW + w]; cnt[e * AW + w] = r; r += v; } }
	__syncthreads(); cwr<true>(ids, n, ne, pw, cnt, sid); for (int e = blockIdx.x; e < ne; e += gridDim.x) {
		int bg = b0[e], nb = b0[e + 1] - bg, ntl = (nb + 3) / 4;
		for (int r = bg * BR + rts[e] + threadIdx.x; r < (bg + nb) * BR; r += AT) sid[r] = n;
		for (int b = threadIdx.x; b < nb; b += AT) eid[bg + b] = e;
		bool lp = slast(rts[e], nb); int mt = ntl - lp, bs = mt ? (nb - lp) / mt : 0, lg = mt ? (nb - lp) % mt : 0;
		for (int t = threadIdx.x; t < mt; t += AT)
			tl[t0[e] + t] = (bg + t * bs + min(t, lg)) | ((rts[e] <= BR / 2 ? (rts[e] > BR / 4) : 2 * (bs + (t < lg))) << 20);
		if (lp && threadIdx.x == 0) tl[tln[e]] = (bg + nb - 1) | ((rts[e] - (nb - 1) * BR > BR / 4) << 20);
	}
}
#undef AV
}
namespace sglang {
struct Nvfp4W4A16MoeSm90 {
	using TV = const tvm::ffi::TensorView;
	template <class T> static T* ptr(TV& t) { return static_cast<T*>(t.data_ptr()); }
	static void prepare_kernels() { using namespace host; using namespace nvfp4_moe_sm90;
		for (auto k : {moe_gemm_kernel<1, 1>, moe_gemm_kernel<0, 1>, moe_gemm_kernel<1, 2>, moe_gemm_kernel<0, 2>,
									 moe_gemm_kernel<0, 1, 1>, moe_gemm_kernel<0, 2, 1>, moe_gemm_kernel<1, 1, 1>, moe_gemm_kernel<1, 2, 1>}) {
			cudaFuncAttributes a{}; RuntimeDeviceCheck(cudaFuncGetAttributes(&a, k));
			RuntimeCheck(a.numRegs == (a.maxThreadsPerBlock == LT ? 96 : a.maxThreadsPerBlock > WTN ? SWR : LR));
			RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMB)); } }
	static void sort_routes(TV ids, TV sid, TV eid, TV tl, TV nt, TV cc, int64_t ne) {
		using namespace host; using namespace nvfp4_moe_sm90;
		i64 r = ids.numel(), c = cc.numel() / (ne > 0 ? ne : 1), w = c * AW, pw = ((r + w - 1) / (w ? w : 1) + 31) / 32 * 32;
		RuntimeCheck(ids.device().device_type == kDLCUDA && ne > 0 && ne <= 512 && r < (1LL << 30));
		RuntimeCheck(c > 0 && c * ne == cc.numel() && nt.numel() == 2);
		RuntimeCheck(sid.numel() >= r + ne * (BR - 1) && eid.numel() * BR >= sid.numel() && tl.numel() == eid.numel());
		std::size_t sm = std::size_t(ne * AW * 4); LaunchKernel(dim3(c), dim3(AT), ids.device(), sm)(
				count_routes_kernel, ptr<const i32>(ids), int(r), int(ne), int(pw), ptr<i32>(cc));
		LaunchKernel(dim3(c), dim3(AT), ids.device(), sm + (5 * ne + 1) * 4)(
				sort_routes_kernel, ptr<const i32>(ids), int(r), int(ne), int(pw), ptr<const i32>(cc),
				ptr<i32>(sid), ptr<i32>(eid), ptr<i32>(tl), ptr<i32>(nt)); }
	static void gemm(TV x, TV w, TV gs, TV we, TV gse, TV sid, TV eid, TV tl, TV nt, TV out,
									 int64_t nv, int64_t tk, bool sw, TV op, int64_t orw, int64_t nc) {
		body<false>(x, w, gs, we, gse, sid, eid, tl, nt, out, nv, tk, sw, op, orw, nc); }
	static void gemm_pulled(TV x, TV w, TV gs, TV we, TV gse, TV sid, TV eid, TV tl, TV nt, TV out,
													int64_t nv, int64_t tk, TV rdy, int64_t nc) {
		body<true>(x, w, gs, we, gse, sid, eid, tl, nt, out, nv, tk, true, rdy, 0, nc); }
 private:
	template <bool P> static void body(TV x, TV w, TV gs, TV we, TV gse, TV sid, TV eid, TV tl, TV nt, TV out,
									 int64_t nv, int64_t tk, bool sw, TV op, int64_t orw, int64_t ncta) {
		using namespace host; using namespace nvfp4_moe_sm90;
		RuntimeCheck(x.device().device_type == kDLCUDA && x.ndim() == 2 && out.ndim() == 2 && w.ndim() == 2);
		RuntimeCheck(we.ndim() == 2); int k = int(x.size(1)), nc = int(sw ? 2 * out.size(1) : out.size(1));
		RuntimeCheck(k % 4096 == 0 && nc % 256 == 0 && w.size(1) == i64(nc) * k / 16 * 9 && we.size(1) == w.size(1));
		RuntimeCheck(w.size(0) == gs.numel() && we.size(0) == gse.numel() && eid.numel() == tl.numel() && nt.numel() == 2);
		RuntimeCheck(x.stride(1) == 1 && out.stride(1) == 1 && x.stride(0) % 8 == 0 && out.stride(0) % 8 == 0);
		RuntimeCheck(x.size(0) * x.stride(0) * 2 < (1LL << 32) && eid.numel() * BR >= sid.numel());
		RuntimeCheck((tk > 0 ? x.size(0) * tk == nv : x.size(0) == sid.numel()) && (sw ? tk > 0 : tk == 0));
		if constexpr (P) RuntimeCheck(out.size(0) == sid.numel() && op.numel() >= 1);
		else RuntimeCheck(out.size(0) == (sw ? sid.numel() : orw > 0 ? orw : nv) &&
											(orw == 0 || (!sw && orw * op.numel() >= nv && orw < (1 << 19) && nv < (1 << 20))));
		Params p{ptr<const bf16>(x), ptr<const i32>(w), ptr<const float>(gs), ptr<const i32>(sid), ptr<i32>(eid),
						 ptr<const i32>(tl), ptr<const i32>(nt), ptr<bf16>(out), x.stride(0), out.stride(0), k, nc, int(nv), int(tk),
						 ptr<const i32>(we), ptr<const float>(gse), int(w.size(0)), P || orw <= 0 ? nullptr : ptr<const i64>(op),
						 P ? 0 : int(orw), !P && orw > 0 ? 1.0f / float(orw) : 0.0f, P ? ptr<const i32>(op) : nullptr};
		dim3 g{unsigned(ncta)}; Params big = p; ++big.nt; if constexpr (P) {
			LaunchKernel(g, dim3(WTN + 128), x.device(), SMB)(moe_gemm_kernel<1, 1, 1>, big);
			LaunchKernel(g, dim3(LT), x.device(), SMB).enable_pdl()(moe_gemm_kernel<1, 2, 1>, p); } else {
			bool ow = p.op != nullptr; LaunchKernel(g, dim3(sw ? WTN + 128 : WTN), x.device(), SMB).enable_pdl(!sw)(
					sw ? moe_gemm_kernel<1, 1> : (ow ? moe_gemm_kernel<0, 1, 1> : moe_gemm_kernel<0, 1>), big);
			LaunchKernel(g, dim3(LT), x.device(), SMB).enable_pdl()(
					sw ? moe_gemm_kernel<1, 2> : (ow ? moe_gemm_kernel<0, 2, 1> : moe_gemm_kernel<0, 2>), p); } }
};
}
