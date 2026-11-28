// Muse Spark verify attention (Hopper): split-KV over a page-size-1 FP8 cache, then RMSNorm * sigmoid(gate).
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include "../moe/w4a16_sm90_helpers.cuh"
#define NEG_INF __int_as_float(0xff800000)
#define AV asm volatile
namespace {
using namespace sglang::w4a16_sm90;
using u32 = uint32_t;
using u64 = uint64_t;
struct OP {
	const uint16_t* qkv; const uint8_t* q8; const int *sl, *pt; uint8_t *kc, *vc; float* po; float2* pm; uint16_t* out;
	int B, Gp, pts, qs; float scl; int win, wfix; const uint8_t* tb; const int8_t* td;
};
constexpr int NSTG = 4, PR = 8, STG = 8192, VTB = 4096, NVT = 3, OFF_V16 = NSTG * STG, OFF_Q = OFF_V16 + NVT * VTB,
	OFF_PGS = OFF_Q + 4096, OFF_SEG = OFF_PGS + PR * 256, SMEM = OFF_SEG + 32, WPAD = 128, L = 8;
SGL_DEVICE void cp16(u32 d, const void* s) { AV("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory"); }
SGL_DEVICE void cp4(u32 d, const void* s) { AV("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(s) : "memory"); }
SGL_DEVICE void cp_commit() { AV("cp.async.commit_group;" ::: "memory"); }
template <int N> SGL_DEVICE void cp_wait() { AV("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
SGL_DEVICE float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
SGL_DEVICE u64 mad_wide(u32 a, u32 b, u64 c) { u64 d; asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d) : "r"(a), "r"(b), "l"(c)); return d; }
SGL_DEVICE u32 lds32(u32 a) { u32 v; AV("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
SGL_DEVICE u32 e4m3x2(float x, float y) { unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(y), "f"(x)); return d; }
SGL_DEVICE u32 prmt(u32 a, u32 b, u32 c) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
SGL_DEVICE u64 desc64(u32 a) { return (u64)((a & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)(512u >> 4) << 32) | ((u64)2 << 62); }
SGL_DEVICE float sx(float v, int o) { return __shfl_xor_sync(~0u, v, o); }
SGL_DEVICE float qmax(float x) { x = fmaxf(x, sx(x, 1)); return fmaxf(x, sx(x, 2)); }
SGL_DEVICE void vtrans(u32 vraw, u32 vt, int w, int lane) {
	u32 la = vraw + lane * 64 + ((w ^ ((lane >> 1) & 3)) << 4), r[8], a[4], b[4];
	for (int j = 0; j < 2; ++j)
		AV("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
			 : "=r"(r[4 * j]), "=r"(r[4 * j + 1]), "=r"(r[4 * j + 2]), "=r"(r[4 * j + 3]) : "r"(la + 2048 * j) : "memory");
	for (int j = 0; j < 4; ++j) a[j] = prmt(r[2 * j], r[2 * j + 1], 0x6420u), b[j] = prmt(r[2 * j], r[2 * j + 1], 0x7531u);
	int q = lane >> 3, i = lane & 7;
	u32 ra = vt + (16 * w + 8 * (q & 1) + i) * 64;
	for (int j = 0; j < 2; ++j)
		AV("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(ra + ((((q >> 1) + 2 * j) ^ (i >> 1)) << 4)),
			 "r"(a[2 * j]), "r"(b[2 * j]), "r"(a[2 * j + 1]), "r"(b[2 * j + 1]) : "memory");
}
struct Deal {
	int W, w4[4], pre4[4];
	float E, rcpW;
	SGL_DEVICE Deal(const OP& p, int lane) {
		int clip = p.win > 0 ? p.win + 8 : 0x7fffffff, tot = 0;
#pragma unroll
		for (int j = 0; j < 4; ++j) w4[j] = (4 * lane + j < p.B) ? min(p.sl[4 * lane + j], clip) + WPAD : 0, tot += w4[j];
		W = __reduce_add_sync(~0u, tot);
		int inc = tot;
		for (int o2 = 1; o2 < 32; o2 <<= 1) { int t2 = __shfl_up_sync(~0u, inc, o2); if (lane >= o2) inc += t2; }
		pre4[0] = inc - tot;
		for (int j = 1; j < 4; ++j) pre4[j] = pre4[j - 1] + w4[j - 1];
		E = (float)(p.Gp - p.B), rcpW = __frcp_rn((float)W);
	}
	SGL_DEVICE int get(const int (&x4)[4], int idx) {
		int jj = idx & 3;
		return __shfl_sync(~0u, jj == 0 ? x4[0] : jj == 1 ? x4[1] : jj == 2 ? x4[2] : x4[3], idx >> 2);
	}
	SGL_DEVICE int st(int bb, int pre) { return bb + (int)(((float)pre * rcpW) * E); }
	SGL_DEVICE int3 range(const OP& p, int bb) {
		int pre = get(pre4, bb), w = get(w4, bb), k0 = st(bb, pre);
		return make_int3(k0, (bb + 1 == p.B) ? p.Gp : st(bb + 1, pre + w), w);
	}
};
#define D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define D8(i) D4(i), D4(i + 4)
SGL_DEVICE void mma32(float* d, const u32 (&a)[4], u64 db, int scale_d) {
	AV("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %37, 0;\n\twgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
		 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
		 "30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n\t}"
		 : D8(0), D8(8), D8(16), D8(24) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
#undef D8
#undef D4
template <int V> using IC = std::integral_constant<int, V>;
template <bool WIN> __global__ void __launch_bounds__(128, 4) occ_kernel2(const OP p) {
	extern __shared__ __align__(1024) uint8_t smem[];
	int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, h = blockIdx.x & 1;
	if (tid == 0) AV("griddepcontrol.launch_dependents;\n" ::: "memory");
	volatile int* sgi = (volatile int*)(smem + OFF_SEG);
	uint8_t* qt = smem + OFF_Q;
	int* pgs = (int*)(smem + OFF_PGS);
	u32 ru = smem_u32(smem), vu = smem_u32(smem + OFF_V16), q_u = smem_u32(qt), gu = smem_u32(pgs);
	int rr_l = tid >> 2, c8 = 4 * h + (tid & 3), g = lane >> 2, cqd = lane & 3;
	u32 ldoff = rr_l * 64 + (((c8 & 3) ^ ((rr_l >> 1) & 3)) << 4);
	{
		Deal d(p, lane);
		int pair = blockIdx.x >> 1, c = 0;
		for (int j = 1; j < 4; ++j) c += (4 * lane + j < p.B && d.st(4 * lane + j, d.pre4[j]) <= pair) ? 1 : 0;
		int Lc = __popc(__ballot_sync(~0u, 4 * lane + 4 < p.B && d.st(4 * lane + 4, d.pre4[3] + d.w4[3]) <= pair));
		int b = 4 * Lc + __shfl_sync(~0u, c, Lc);
		int3 r = d.range(p, b);
		int len = r.z - WPAD, s = pair - r.x, S = r.y - r.x, lenx = (WIN && p.wfix > 0) ? len + max(0, p.sl[b] - L - p.win) % p.wfix : len;
		int st = p.wfix > 0 ? min(lenx, s * p.wfix) : (int)((long long)s * len / S);
		int en = p.wfix > 0 ? (s + 1 == S ? lenx : min(lenx, (s + 1) * p.wfix)) : (int)((long long)(s + 1) * len / S);
		if (tid == 0) sgi[0] = b, sgi[1] = st, sgi[2] = en - st, sgi[3] = lenx, sgi[4] = p.sl[b];
	}
	__syncthreads();
	int b = sgi[0], start = sgi[1], n = sgi[2], ncut = sgi[3] - L, nt = (n + 63) >> 6;
	int lenf = sgi[4] - L, lo0 = WIN ? max(0, lenf - p.win) : 0, lo = (WIN && p.wfix > 0) ? lo0 - lo0 % p.wfix : lo0,
			edge = lenf - p.win - lo, d0 = lo0 - lo, lt = (start + n > 0) ? start + n - 1 : 0;
	bool eon = WIN && n > 0 && start < edge + L - 1;
	const int* ptb = p.pt + (size_t)b * p.pts + lo;
	if (nt > 0)
		for (int k = 0; k < NSTG - 1; ++k) {
			int tile = 2 * k + (tid >> 6), tok = start + 64 * tile + (tid & 63);
			tok = tok < lt ? tok : lt;
			cp4(gu + (tile % PR) * 256 + (tid & 63) * 4, ptb + (tok < d0 ? d0 : tok));
		}
	cp_commit();
	AV("griddepcontrol.wait;\n" ::: "memory");
	{
		int m = tid >> 1, half = tid & 1;
		const uint4* src = (const uint4*)(p.q8 + ((size_t)(b * L + (m >> 3)) * 16 + h * 8 + (m & 7)) * 64 + half * 32);
		for (int u = 0; u < 2; ++u) *(uint4*)(qt + m * 64 + (((2 * half + u) ^ ((m >> 1) & 3)) << 4)) = src[u];
	}
	cp_wait<0>();
	fence_proxy_async();
	__syncthreads();
#pragma unroll
	for (int u = 0; u < NSTG - 1; ++u) {
		if (u < nt)
			for (int i = 0; i < 2; ++i) {
				size_t row = (size_t)pgs[(u % PR) * 64 + rr_l + 32 * i];
				u32 sb = ru + (u % NSTG) * STG + ldoff + 2048 * i;
				cp16(sb, p.kc + row * 128 + c8 * 16), cp16(sb + 4096, p.vc + row * 128 + c8 * 16);
			}
		cp_commit();
	}
	u32 qa[2][4];
	{
		u32 qr0 = 16 * w + g, qr1 = qr0 + 8;
		auto ldq = [&](u32 r, int ch) { return lds32(q_u + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4) + 4 * cqd); };
		for (int ks = 0; ks < 2; ++ks)
			qa[ks][0] = ldq(qr0, 2 * ks), qa[ks][1] = ldq(qr1, 2 * ks), qa[ks][2] = ldq(qr0, 2 * ks + 1), qa[ks][3] = ldq(qr1, 2 * ks + 1);
	}
	float sc = p.scl * 1.4426950408889634f;
	u32 uv0 = ru + 4096, lk0 = ru + ldoff, er0 = gu + rr_l * 4, ew0 = gu + tid * 4;
	u64 kd0 = desc64(ru), pt64 = (u64)ptb;
	u32 tkr = (u32)(start + tid + 64 * (2 * (NSTG - 1))), pq[2][4], vtc = 0;
	float o[32], s[32], lsA = 0.f, lsB = 0.f, mA = NEG_INF, mB = NEG_INF, ngAf = __int_as_float(0x7f800000), ngBf = ngAf;
	for (int i = 0; i < 32; ++i) o[i] = 0.f;
	u64 kb = (u64)(p.kc + c8 * 16), vb = (u64)(p.vc + c8 * 16);
	AV("" : "+l"(kb), "+l"(vb));
	auto body = [&](int t, auto phase, auto slot) {
		constexpr int PH = decltype(phase)::value, SLC = decltype(slot)::value;
		u32 e0 = 0, e1 = 0;
		if constexpr (PH == 3) {
			u32 ep = er0 + ((((u32)t + (NSTG - 1)) & (PR - 1)) << 8);
			e0 = lds32(ep), e1 = lds32(ep + 128);
		}
		__syncthreads();
		u32 tu = t, tm = SLC >= 0 ? (u32)SLC : tu % NSTG, lk = lk0 + ((tm + (NSTG - 1)) % NSTG) * STG;
		u64 kdr = kd0 + (u64)tm * (STG >> 4);
		u32 er = er0 + (((tu + (NSTG - 1)) & (PR - 1)) << 8);
		wgmma_fence();
		mma32(s, qa[0], kdr, 0);
		mma32(s, qa[1], kdr + 2, 1);
		wgmma_commit();
		int u = t + (NSTG - 1);
		if (PH == 3 || u < nt) {
			if constexpr (PH != 3) e0 = lds32(er), e1 = lds32(er + 128);
			for (int j = 0; j < 4; ++j) cp16(lk + 2048 * j, (const void*)mad_wide(j & 1 ? e1 : e0, 128u, j & 2 ? vb : kb));
		}
		if (nt > 0 && tid < 64)
			cp4(ew0 + (((tu + 2 * (NSTG - 1)) & (PR - 1)) << 8), (const void*)mad_wide(max(min(tkr, (u32)lt), (u32)d0), 4u, pt64));
		cp_commit();
		int nv = (PH == 3) ? 64 : min(64, n - 64 * t), k0 = start + 64 * t;
		u32 vnx = (vtc + VTB >= NVT * VTB) ? 0u : vtc + VTB;
		wgmma_wait<0>();
#pragma unroll
		for (int q = 0; q < 32; ++q) AV("" : "+f"(o[q])::"memory");
#pragma unroll
		for (int q = 0; q < 8; ++q) AV("" : "+r"(pq[q >> 2][q & 3])::"memory");
#pragma unroll
		for (int q = 0; q < 32; ++q) AV("" : "+f"(s[q])::"memory");
		if constexpr (PH == 0)
			if (nv < 64 || k0 + 63 > ncut || (eon && k0 < edge + L)) {
				int lo_k = (eon && k0 < edge + L) ? edge : -64;
				for (int j = 0; j < 8; ++j)
					for (int e = 0; e < 4; ++e) {
						int tk = 8 * j + 2 * cqd + (e & 1), r = 8 * b + 2 * w + (e >> 1), x = k0 + tk - ncut;
						if (tk >= nv || (x < 0 ? k0 + tk < lo_k + p.td[r] : x > 7 || !(p.tb[r] >> x & 1))) s[4 * j + e] = NEG_INF;
					}
			}
		float pa[8], pb[8];
		for (int j = 0; j < 8; ++j) pa[j] = fmaxf(s[4 * j], s[4 * j + 1]), pb[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
		auto mx8 = [](const float (&x)[8]) { return fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))); };
		float mxA = mx8(pa), mxB = mx8(pb);
		if (__any_sync(~0u, mxA > mA || mxB > mB)) {
			mA = fmaxf(mA, qmax(mxA)), mB = fmaxf(mB, qmax(mxB));
			float ngAnf = fmaf(-mA, sc, 8.0f), ngBnf = fmaf(-mB, sc, 8.0f);
			float alA = (ngAnf == ngAf) ? 1.f : ex2f(ngAnf - ngAf), alB = (ngBnf == ngBf) ? 1.f : ex2f(ngBnf - ngBf);
			ngAf = ngAnf, ngBf = ngBnf;
			for (int q = 0; q < 32; ++q) o[q] *= (q & 2) ? alB : alA;
			lsA *= alA, lsB *= alB;
		}
		auto pk = [&](int half, int blk, int hh) -> u32 {
			int j0 = 2 * (2 * half + blk), j1 = j0 + 1;
			float ng = hh ? ngBf : ngAf;
			if constexpr (PH == 0) ng = (ng == __int_as_float(0x7f800000)) ? 0.f : ng;
			float x0 = fmaf(s[4 * j0 + 2 * hh], sc, ng), x1 = fmaf(s[4 * j0 + 2 * hh + 1], sc, ng);
			float x2 = fmaf(s[4 * j1 + 2 * hh], sc, ng), x3 = fmaf(s[4 * j1 + 2 * hh + 1], sc, ng);
			float p0 = ex2f(x0), p1 = ex2f(x1), p2 = ex2f(x2), p3 = ex2f(x3);
			(hh ? lsB : lsA) += (p0 + p1) + (p2 + p3);
			return e4m3x2(p0, p1) | (e4m3x2(p2, p3) << 16);
		};
		u64 vdc = desc64(vu + vtc);
		for (int i = 0; i < 4; ++i) pq[0][i] = pk(0, i >> 1, i & 1);
		wgmma_fence();
		mma32(o, pq[0], vdc, 1);
		vtrans(uv0 + ((tm + 1u) % NSTG) * STG, vu + vnx, w, lane);
		for (int i = 0; i < 4; ++i) pq[1][i] = pk(1, i >> 1, i & 1);
		wgmma_fence();
		mma32(o, pq[1], vdc + 2, 1);
		wgmma_commit();
		cp_wait<NSTG - 3>();
		fence_proxy_async();
		vtc = vnx, tkr += 64u;
	};
	cp_wait<NSTG - 2>();
	fence_proxy_async();
	__syncthreads();
	vtrans(uv0, vu, w, lane);
	cp_wait<NSTG - 3>();
	fence_proxy_async();
	int t = 0, tP = eon ? 0 : max(0, min(n >> 6, nt - NSTG));
	for (; t + NSTG <= tP; t += NSTG)
		body(t, IC<3>(), IC<0>()), body(t + 1, IC<3>(), IC<1>()), body(t + 2, IC<3>(), IC<2>()), body(t + 3, IC<3>(), IC<3>());
	for (; t < tP; ++t) body(t, IC<3>(), IC<-1>());
	for (; t < nt; ++t) body(t, IC<0>(), IC<-1>());
	wgmma_wait<0>();
	for (int q = 0; q < 32; ++q) AV("" : "+f"(o[q])::"memory");
	for (int x = 1; x < 4; x <<= 1) lsA += sx(lsA, x), lsB += sx(lsB, x);
	size_t slot = (size_t)(blockIdx.x >> 1) * 2 + h;
	int ridA = w * 16 + g, ridB = ridA + 8;
	cp_wait<0>();
	float iA = (lsA > 0.f) ? __frcp_rn(lsA) : 0.f, iB = (lsB > 0.f) ? __frcp_rn(lsB) : 0.f, *pd = p.po + slot * 64 * 64 + 4 * cqd;
	for (int i = 0; i < 4; ++i) {
		*(float4*)(pd + ridA * 64 + 16 * i) = make_float4(o[8 * i + 0] * iA, o[8 * i + 4] * iA, o[8 * i + 1] * iA, o[8 * i + 5] * iA);
		*(float4*)(pd + ridB * 64 + 16 * i) = make_float4(o[8 * i + 2] * iB, o[8 * i + 6] * iB, o[8 * i + 3] * iB, o[8 * i + 7] * iB);
	}
	if (cqd == 0) p.pm[slot * 64 + ridA] = make_float2(-ngAf, lsA), p.pm[slot * 64 + ridB] = make_float2(-ngBf, lsB);
}
template <int MT2, int MNB> __global__ void __launch_bounds__(128, MNB) occ_merge2(const OP p) {
	__shared__ int red_k[2];
	int tid = threadIdx.x, w = __shfl_sync(~0u, tid >> 5, 0), lane = tid & 31, dg = lane & 7, cl = lane >> 3;
	if (tid == 0) AV("griddepcontrol.launch_dependents;" ::: "memory");
	int row_g = blockIdx.x * 4 + w, rid = row_g & 63, bh = row_g >> 6, h = bh % 2, b = bh / 2, nch = 1;
	const uint16_t* gp = p.qkv + ((size_t)b * 8 + (rid >> 3)) * p.qs + (size_t)(16 + 2 * 2) * 64 + (h * 8 + (rid & 7)) * 64 + 8 * dg;
	u32 gq;
	AV("ld.global.nc.b32 %0, [%1];" : "=r"(gq) : "l"(gp + 4 * (cl & 1) + 2 * (cl >> 1)));
	const float2* pm0 = p.pm;
	const float4* po0 = (const float4*)(p.po);
	float sg0 = 0.f, sg1 = 0.f;
#pragma unroll 1
	for (int ph = (MT2 == 6 && blockIdx.x < 128) ? 0 : 1; ph < 2; ++ph) {
		bool live = (ph == 1);
		if (live) {
			if (w == 0) {
				Deal d(p, lane);
				int3 r = d.range(p, ((int)(blockIdx.x * 4) >> 6) / 2);
				if (lane == 0) red_k[0] = r.x, red_k[1] = r.y - r.x;
			}
			__syncthreads();
			nch = red_k[1];
			size_t b0e = ((size_t)red_k[0] * 2 + h) * 64 + rid;
			pm0 = p.pm + b0e;
			po0 = (const float4*)(p.po + b0e * 64 + 8 * dg);
			sg0 = 1.0f / (1.0f + expf(-__uint_as_float((gq & 0xffffu) << 16)));
			sg1 = 1.0f / (1.0f + expf(-__uint_as_float((gq >> 16) << 16)));
			AV("griddepcontrol.wait;\n" ::: "memory");
		}
		float M = NEG_INF, l = 0.f, acc[8];
		for (int k = 0; k < 8; ++k) acc[k] = 0.f;
		for (int c0 = 0; c0 < nch; c0 += 4 * MT2) {
			float2 mlv[MT2];
			float4 ra[MT2], rb[MT2];
			int remc = live ? nch - c0 - cl : -1;
			const float2* pmb = pm0 + (size_t)(c0 + cl) * 128;
			const float4* pob = po0 + (size_t)(c0 + cl) * 2048;
			float2 dflt = live ? make_float2(NEG_INF, 0.f) : make_float2(0.f, 1.f);
			for (int i = 0; i < MT2; ++i) {
				mlv[i] = dflt;
				ra[i] = rb[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (4 * i >= remc) continue;
				size_t off = (size_t)i * 512;
				mlv[i] = __ldcs(pmb + off), ra[i] = __ldcs(pob + off * 16), rb[i] = __ldcs(pob + off * 16 + 1);
			}
			float mb = mlv[0].x;
			for (int i = 1; i < MT2; ++i) mb = fmaxf(mb, mlv[i].x);
			mb = fmaxf(mb, sx(mb, 8));
			mb = fmaxf(mb, sx(mb, 16));
			float Mn = fmaxf(M, mb);
			if (c0 > 0 && M != NEG_INF) {
				float sc = ex2f(M - Mn);
				for (int k = 0; k < 8; ++k) acc[k] *= sc;
				l *= sc;
			}
			M = Mn;
			for (int i = 0; i < MT2; ++i) {
				float2 ml = mlv[i];
				float wt = ml.y > 0.f ? ex2f(ml.x - Mn) * ml.y : 0.f, rv[8] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w, rb[i].x, rb[i].y, rb[i].z, rb[i].w};
				for (int k = 0; k < 8; ++k) acc[k] = fmaf(wt, rv[k], acc[k]);
				l += wt;
			}
		}
		bool b0 = (cl & 1) != 0, b1 = (cl >> 1) != 0;
		l += sx(l, 8);
		l += sx(l, 16);
		float w4[4], x2[2];
		for (int k = 0; k < 4; ++k) w4[k] = (b0 ? acc[k + 4] : acc[k]) + sx(b0 ? acc[k] : acc[k + 4], 8);
		for (int k = 0; k < 2; ++k) x2[k] = (b1 ? w4[k + 2] : w4[k]) + sx(b1 ? w4[k] : w4[k + 2], 16);
		float inv = __frcp_rn(l), a0 = x2[0] * inv, a1 = x2[1] * inv, ss = fmaf(a1, a1, a0 * a0);
		for (int o = 16; o > 0; o >>= 1) ss += sx(ss, o);
		float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f), y0 = a0 * rs * sg0, y1 = a1 * rs * sg1;
		u32 ov;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(ov) : "f"(y1), "f"(y0));
		size_t token = (size_t)b * 8 + (rid >> 3);
		if (live) *(u32*)(p.out + (token * 16 + (h * 8 + (rid & 7))) * 64 + 8 * dg + 4 * (int)b0 + 2 * (int)b1) = ov;
	}
}
}
namespace sglang {
template <auto K> void launch_main(int dev, int Gp, cudaStream_t stream, const OP& p) {
	using namespace host;
	constexpr int SM_SMEM = 233472;
	runtime::init_per_device<runtime::details::Tag<K>>(dev, [] {
		runtime::set_max_dynamic_smem(K, SM_SMEM - 1024);
		runtime::set_smem_carveout(K, 100);
	});
	int ctas = Gp * 2, sms = runtime::get_sm_count(dev), even = (ctas + sms - 1) / sms, spread = SM_SMEM / (even + 1) - 1008;
	LaunchKernel(dim3(ctas), dim3(128), stream, even < 4 && spread > SMEM ? spread : SMEM).enable_pdl(true)(K, p);
}
struct MuseSparkVerifyAttention {
	using TV = const tvm::ffi::TensorView;
	template <class T> static T* ptr(TV& t) { return static_cast<T*>(t.data_ptr()); }
	static void run(TV qkv, TV q8, TV sl, TV pt, TV kc, TV vc, TV out, TV po, TV pm, int64_t gp, int64_t window, double scl, int64_t wfix, TV tb, TV td) {
		using namespace host;
		int B = sl.size(0), Gp = gp;
		RuntimeCheck(qkv.size(0) == B * 8 && q8.size(0) == B * 8 && out.size(0) == B * 8, "tokens");
		RuntimeCheck(pt.stride(1) == 1 && kc.stride(0) == 128 && vc.stride(0) == 128, "layout");
		RuntimeCheck(po.numel() >= (int64_t)2 * Gp * 64 * 64 && B <= 128 && Gp >= B, "plan");
		cudaStream_t stream = LaunchKernel::resolve_device(qkv.device());
		OP p{ptr<const uint16_t>(qkv), ptr<const uint8_t>(q8), ptr<const int>(sl), ptr<const int>(pt), ptr<uint8_t>(kc), ptr<uint8_t>(vc),
				 ptr<float>(po), ptr<float2>(pm), ptr<uint16_t>(out), B, Gp, (int)pt.stride(0), (int)qkv.stride(0), (float)scl, (int)window, (int)wfix,
				 ptr<const uint8_t>(tb), ptr<const int8_t>(td)};
		(window ? launch_main<occ_kernel2<true>> : launch_main<occ_kernel2<false>>)(qkv.device().device_id, Gp, stream, p);
		LaunchKernel(dim3(B * 32), dim3(128), stream).enable_pdl(true)((Gp + B - 1) / B <= 12 ? occ_merge2<4, 8> : occ_merge2<6, 6>, p);
	}
};
}
