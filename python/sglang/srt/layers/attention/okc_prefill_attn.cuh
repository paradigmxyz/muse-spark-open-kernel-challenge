// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2026 gauravjain14 / OKC kernel-contest team
// SPDX-License-Identifier: Apache-2.0
// Source: gauravjain14/muse-okc-submissions, muse_prefill_layer 10_moe_wide_narrow_split_riders/build.py,
// ATT_EXPQ_CACHE_CUDA_SRC with the kv patches (ov_att, ov_t), module mod_sk_vote, ATT_DEFINES.
// Changes: preprocessor branches resolved for that build; QK-norm/RoPE/KV-store kernels dropped (SGLang's
// path writes the cache and quantizes the query); full layers, page size 1, stream-K table always on;
// SGLang's unscaled FP8 query (the score scale is applied in the softmax); raw attention output (SGLang's
// o-norm x gate runs after); the prefix length is a scalar (one request per launch); each key tile's PV product
// is added to O in FP32 instead of accumulating all tiles in the tensor core (precision over long contexts).
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
typedef unsigned char u8;
#define DEVI __device__ __forceinline__
#define ATT_NS 8
#define ATT_CW 3
#define ATT_QB (8 * ATT_CW)
#define ATT_CREG 160
#define ATT_SK_BETA 12
#define ATT_RESC_TRIG 0.75f
DEVI u32 smem_addr(const void* p) {
u32 r;
asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
return r;
}
DEVI void mbar_init(u32 bar, u32 count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait(u32 bar, u32 parity) {
asm volatile("{ .reg .pred P1; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"
:: "r"(bar), "r"(parity) : "memory");
}
DEVI u32 mbar_test(u32 bar, u32 parity) {
u32 ok;
asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
DEVI void mbar_wait_unless(u32 bar, u32 parity, u32 ready) {
asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %2, 0; @P1 bra DONE_%=; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @P1 bra DONE_%=; bra WAIT_%=; DONE_%=: }"
:: "r"(bar), "r"(parity), "r"(ready) : "memory");
}
DEVI void mbar_arrive_if(u32 bar, int pred) {
asm volatile("{ .reg .pred P1; setp.ne.b32 P1, %1, 0; @P1 mbarrier.arrive.shared::cta.b64 _, [%0]; }"
:: "r"(bar), "r"(pred) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEVI u64 desc_k(u32 saddr) {
return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(512 >> 4) << 32) | ((u64)2 << 62);
}
DEVI u64 desc_v(u32 saddr) {
return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void wgmma_qk_h(u32 (&h)[16][2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, %36, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
" {%32,%33,%34,%35}, %37, p, 1, 1; }"
: "+r"(h[0][0]), "+r"(h[0][1]), "+r"(h[1][0]), "+r"(h[1][1]), "+r"(h[2][0]), "+r"(h[2][1]), "+r"(h[3][0]), "+r"(h[3][1]),
"+r"(h[4][0]), "+r"(h[4][1]), "+r"(h[5][0]), "+r"(h[5][1]), "+r"(h[6][0]), "+r"(h[6][1]), "+r"(h[7][0]), "+r"(h[7][1]),
"+r"(h[8][0]), "+r"(h[8][1]), "+r"(h[9][0]), "+r"(h[9][1]), "+r"(h[10][0]), "+r"(h[10][1]), "+r"(h[11][0]), "+r"(h[11][1]),
"+r"(h[12][0]), "+r"(h[12][1]), "+r"(h[13][0]), "+r"(h[13][1]), "+r"(h[14][0]), "+r"(h[14][1]), "+r"(h[15][0]), "+r"(h[15][1])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(accumulate), "l"(desc));
}
DEVI void wgmma_pv(float (&o)[9][4], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, int accumulate) {
asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
" {%36,%37,%38,%39}, %40, p, 1, 1; }"
: "+f"(o[0][0]), "+f"(o[0][1]), "+f"(o[0][2]), "+f"(o[0][3]), "+f"(o[1][0]), "+f"(o[1][1]), "+f"(o[1][2]), "+f"(o[1][3]),
"+f"(o[2][0]), "+f"(o[2][1]), "+f"(o[2][2]), "+f"(o[2][3]), "+f"(o[3][0]), "+f"(o[3][1]), "+f"(o[3][2]), "+f"(o[3][3]),
"+f"(o[4][0]), "+f"(o[4][1]), "+f"(o[4][2]), "+f"(o[4][3]), "+f"(o[5][0]), "+f"(o[5][1]), "+f"(o[5][2]), "+f"(o[5][3]),
"+f"(o[6][0]), "+f"(o[6][1]), "+f"(o[6][2]), "+f"(o[6][3]), "+f"(o[7][0]), "+f"(o[7][1]), "+f"(o[7][2]), "+f"(o[7][3]),
"+f"(o[8][0]), "+f"(o[8][1]), "+f"(o[8][2]), "+f"(o[8][3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(accumulate));
}
DEVI u32 h2max(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI u32 h2fma(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI u32 prmt_b(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI u32 f2_to_h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI float h_to_f(u16 h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
DEVI float h2_hi_f(u32 a) { return h_to_f((u16)(a >> 16)); }
DEVI float h2_lo_f(u32 a) { return h_to_f((u16)(a & 0xFFFF)); }
DEVI u32 pack_bf16(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
template <int NA> DEVI void pin(float (&a)[NA][4]) {
#pragma unroll
for (int i = 0; i < NA; ++i)
#pragma unroll
for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(a[i][j]) :: "memory");
}
DEVI float ex2_mufu(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
struct Params {
const u8* q8;
const u8* k_cache;
const u8* v_cache;
const int* page_table;
u8* kp;
u8* vp;
int* ctab;
u16* out;
float* pslot;
int* sktab;
int B, L, L0, nta, nqb, max_pages, agrid;
float qscale;
};
DEVI int qb_of(int i, int nqb) { return (i & 1) ? nqb - 1 - (i >> 1) : (i >> 1); }
extern "C" __global__ void __launch_bounds__(256) kv_pack(Params p) {
__shared__ u32 vsw[128 * 17];
const int tid = threadIdx.x;
if ((int)blockIdx.x < p.B) {
const int b = blockIdx.x;
const int L0 = p.L0;
__shared__ int part[256];
int carry = 0;
for (int q0 = 0; q0 < p.nqb; q0 += 256) {
const int qi = q0 + tid;
int n = 0;
if (qi < p.nqb) {
const int qb = qb_of(qi, p.nqb);
n = (L0 + min(qb * ATT_QB + ATT_QB, p.L) + 127) / 128;
}
part[tid] = n;
__syncthreads();
for (int o = 1; o < 256; o <<= 1) {
int v = tid >= o ? part[tid - o] : 0;
__syncthreads();
part[tid] += v;
__syncthreads();
}
if (qi < p.nqb) { p.ctab[b * (p.nqb + 1) + qi + 1] = carry + part[tid]; if (qi + 1 < 128 * 17) vsw[qi + 1] = (u32)(carry + part[tid]); }
carry += part[255];
__syncthreads();
}
if (tid == 0) p.ctab[b * (p.nqb + 1)] = 0;
if (tid == 0) vsw[0] = 0u;
__syncthreads();
const int G = p.agrid, nq = p.nqb;
const int* cs = reinterpret_cast<const int*>(vsw);
const int wh = cs[nq];
const long long C = 2LL * wh + (long long)ATT_SK_BETA * 2 * nq;
int* tb = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb);
for (int k = tid; k <= G; k += 256) {
int s = 0;
if (k >= G) s = 2 * wh;
else if (k > 0) {
const long long T = (C * k + G - 1) / G;
int lo = 0, hi = 2 * nq - 1;
while (lo < hi) {
const int mid = (lo + hi) >> 1;
const int mh = mid >= nq;
const int X1 = mh * wh + cs[mid - mh * nq + 1];
if ((long long)X1 - 1 + (long long)ATT_SK_BETA * mid >= T) hi = mid;
else lo = mid + 1;
}
const int lh = lo >= nq;
const int X0 = lh * wh + cs[lo - lh * nq];
s = (int)min((long long)(2 * wh), max((long long)X0, T - (long long)ATT_SK_BETA * lo));
}
tb[k] = s;
}
for (int u = tid; u < 2 * nq; u += 256) {
const int hh = u >= nq, qq = u - hh * nq;
const int X0 = hh * wh + cs[qq], X1 = hh * wh + cs[qq + 1];
const int c0 = (int)(((long long)X0 + (long long)ATT_SK_BETA * u) * G / C), c1 = (int)(((long long)X1 - 1 + (long long)ATT_SK_BETA * u) * G / C);
const int fl = (X0 > 0 && (int)(((long long)X0 - 1 + (long long)ATT_SK_BETA * (u - 1)) * G / C) == c0) ? 1 : 0;
tb[G + 1 + 3 * u] = c0;
tb[G + 1 + 3 * u + 1] = c1;
tb[G + 1 + 3 * u + 2] = fl;
}
return;
}
const int bx_ = (int)blockIdx.x - p.B; const int tile = bx_ % p.nta, h = (bx_ / p.nta) & 1, b = bx_ / (2 * p.nta);
const int total = p.L0 + p.L;
const int k0 = tile * 128;
u8* kd = p.kp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;
u8* vd = p.vp + ((size_t)(b * 2 + h) * p.nta + tile) * 8192;
if (k0 >= total) return;
{
int pg[2];
bool ok[2];
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int pos = k0 + ((tid + 256 * r) >> 2);
ok[r] = pos < total;
pg[r] = ok[r] ? __ldg(p.page_table + b * p.max_pages + pos) : 0;
}
uint4 kv[2], vv[2];
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int u = tid + 256 * r, c = u & 3;
kv[r] = vv[r] = make_uint4(0, 0, 0, 0);
if (ok[r]) {
const long long rowi = (long long)pg[r];
kv[r] = __ldg(reinterpret_cast<const uint4*>(p.k_cache + rowi * 128 + h * 64 + c * 16));
vv[r] = __ldg(reinterpret_cast<const uint4*>(p.v_cache + rowi * 128 + h * 64 + c * 16));
}
}
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int u = tid + 256 * r, kk = u >> 2, c = u & 3;
*reinterpret_cast<uint4*>(kd + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4)) = kv[r];
u32* vrow = vsw + kk * 17 + c * 4;
vrow[0] = vv[r].x; vrow[1] = vv[r].y; vrow[2] = vv[r].z; vrow[3] = vv[r].w;
}
}
__syncthreads();
if (tid < 128) {
const int w = tid & 15, un = tid >> 4;
u32 x[16];
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] = vsw[(16 * un + e) * 17 + w];
u32 o[4][4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const u32 t0 = prmt_b(x[2 * q], x[2 * q + 1], 0x5140), t1 = prmt_b(x[2 * q], x[2 * q + 1], 0x7362);
const u32 t2 = prmt_b(x[2 * q + 8], x[2 * q + 9], 0x5140), t3 = prmt_b(x[2 * q + 8], x[2 * q + 9], 0x7362);
o[0][q] = prmt_b(t0, t2, 0x5410); o[1][q] = prmt_b(t0, t2, 0x7632);
o[2][q] = prmt_b(t1, t3, 0x5410); o[3][q] = prmt_b(t1, t3, 0x7632);
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int d = 4 * w + j;
*reinterpret_cast<uint4*>(vd + d * 128 + ((un ^ (d & 7)) << 4)) = make_uint4(o[j][0], o[j][1], o[j][2], o[j][3]);
}
}
}
struct Seg { int b, h, qb, qi, t0, n, full; };
DEVI void seg_at(const Params& p, int b, int x, int e, Seg& sg) {
const int* ct = p.ctab + b * (p.nqb + 1);
const int wh = ct[p.nqb];
sg.b = b;
sg.h = x >= wh;
const int xr = x - sg.h * wh;
int lo = 0, hi = p.nqb;
while (hi - lo > 1) {
const int mid = (lo + hi) >> 1;
if (ct[mid] <= xr) lo = mid; else hi = mid;
}
sg.qb = qb_of(lo, p.nqb);
sg.qi = lo;
const int u = xr - ct[lo], nt = ct[lo + 1] - ct[lo];
sg.t0 = u;
sg.n = min(e - x, nt - u);
sg.full = (u == 0 && sg.n == nt);
}
template <class F> DEVI void for_segments(const Params& p, int cta, int G, F&& f) {
for (int b = 0; b < p.B; ++b) {
const int* tb_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb);
const int s = tb_[cta], e = tb_[cta + 1];
for (int x = s; x < e;) {
Seg sg;
seg_at(p, b, x, e, sg);
x += sg.n;
f(sg);
}
}
}
__device__ __noinline__ void comb_block(const float* __restrict__ pslot, u16* __restrict__ out,
int G, int nqb, int L, int b, int h, int qi, int c, int c0, int c1, int first_kind) {
const int lt = threadIdx.x & 127, warp = lt >> 5, lane = lt & 31, g = lane >> 2, tq = lane & 3;
float o[8][4], la = 0.f, lb = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
for (int k = c0; k <= c1; ++k) {
const int kind = (k == c0 && first_kind) ? 1 : 0;
const float* sk = pslot + ((((size_t)b * G + k) * 2 + kind) * ATT_CW + c) * (128 * 34);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(sk) + j * 128 + lt);
o[j][0] += v.x; o[j][1] += v.y; o[j][2] += v.z; o[j][3] += v.w;
}
const float2 l2 = __ldcg(reinterpret_cast<const float2*>(sk + 8 * 128 * 4) + lt);
la += l2.x; lb += l2.y;
}
const int qb = qb_of(qi, nqb);
const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;
const int ia = qb * ATT_QB + tok_a, ib = qb * ATT_QB + tok_b;
const bool va = ia < L, vb = ib < L;
const int hg = h * 8 + g;
const float ra = 1.f / la, rb = 1.f / lb;
u16* oua = out + (size_t)(b * L + ia) * 1024 + hg * 64;
u16* oub = out + (size_t)(b * L + ib) * 1024 + hg * 64;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = j * 8 + 2 * tq;
if (va) *reinterpret_cast<u32*>(oua + d) = pack_bf16(o[j][0] * ra, o[j][1] * ra);
if (vb) *reinterpret_cast<u32*>(oub + d) = pack_bf16(o[j][2] * rb, o[j][3] * rb);
}
}
extern "C" __global__ void __launch_bounds__(128 * (1 + ATT_CW), 1) attn_fwd(Params p) {
extern __shared__ __align__(1024) u8 smem[];
const u32 sbase = smem_addr(smem);
const u32 bars = sbase + ATT_NS * 18432;
const int tid = threadIdx.x, wg = tid >> 7, lt = tid & 127;
if (tid == 0) {
for (int s = 0; s < ATT_NS; ++s) {
mbar_init(bars + 16 * s, 1);
mbar_init(bars + 16 * s + 8, ATT_CW);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
for (int i = tid; i < ATT_NS * 256; i += blockDim.x)
reinterpret_cast<u32*>(smem + (i >> 8) * 18432 + 16384)[i & 255] = 0x38383838u;
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int G = gridDim.x, cta = blockIdx.x;
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
if (tid != 0) return;
int it = 0;
for_segments(p, cta, G, [&](const Seg& sg) {
for (int j = 0; j < sg.n; ++j, ++it) {
const int st = it % ATT_NS;
mbar_wait(bars + 16 * st + 8, ((it / ATT_NS) & 1) ^ 1);
const u32 full = bars + 16 * st;
mbar_arrive_tx(full, 16384);
const size_t tix = (size_t)(sg.b * 2 + sg.h) * p.nta + sg.t0 + j;
bulk_g2s(sbase + st * 18432, p.kp + tix * 8192, 8192, full);
bulk_g2s(sbase + st * 18432 + 8192, p.vp + tix * 8192, 8192, full);
}
});
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(ATT_CREG) : "memory");
const int c = wg - 1, warp = lt >> 5, lane = lt & 31;
const int g = lane >> 2, tq = lane & 3;
const u64 dk0 = desc_k(sbase), dv0 = desc_v(sbase + 8192);
const int tok_a = c * 8 + 2 * warp, tok_b = tok_a + 1;
const u32 c8 = f2_to_h2(8.f * p.qscale, 8.f * p.qscale);
const float qs = h2_lo_f(c8) * 0.125f;
int it = 0;
for_segments(p, cta, G, [&](const Seg& sg) {
const int b = sg.b;
const int L0 = p.L0;
const int ia = sg.qb * ATT_QB + tok_a, ib = sg.qb * ATT_QB + tok_b;
const bool va = ia < p.L, vb = ib < p.L;
const int pa = L0 + ia, pb = L0 + ib;
const int hg = sg.h * 8 + g;
const int* kp_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb) + G + 1 + 3 * (sg.h * p.nqb + sg.qi);
const int kpf_ = (cta == kp_[0] && kp_[2]) ? 1 : 0;
u32 qa[2][4];
{
const u8* ra = p.q8 + ((size_t)(b * p.L + ia) * 16 + hg) * 64;
const u8* rb = p.q8 + ((size_t)(b * p.L + ib) * 16 + hg) * 64;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
qa[ks][0] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 4 * tq) : 0u;
qa[ks][1] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 4 * tq) : 0u;
qa[ks][2] = va ? *reinterpret_cast<const u32*>(ra + 32 * ks + 16 + 4 * tq) : 0u;
qa[ks][3] = vb ? *reinterpret_cast<const u32*>(rb + 32 * ks + 16 + 4 * tq) : 0u;
}
}
float o[9][4], ot[9][4];
#pragma unroll
for (int j = 0; j < 9; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = ot[j][0] = ot[j][1] = ot[j][2] = ot[j][3] = 0.f;
float la = 0.f, lb = 0.f;
float ma = -1e30f, mb = -1e30f;
u32 expq_bias_a, expq_bias_b;
float rescale_threshold_a, rescale_threshold_b;
auto refresh_expq_bias = [&]() {
const float ca = 1080.f - 8.f * fminf(fmaxf(ma, -1000.f), 1000.f), cb = 1080.f - 8.f * fminf(fmaxf(mb, -1000.f), 1000.f);
expq_bias_a = f2_to_h2(ca, ca); expq_bias_b = f2_to_h2(cb, cb);
rescale_threshold_a = ma + (8.f + ATT_RESC_TRIG); rescale_threshold_b = mb + (8.f + ATT_RESC_TRIG);
};
refresh_expq_bias();
float sca = 1.f, scb = 1.f;
bool resc = false;
const int tfirst = sg.t0;
const int it0 = it, n = sg.n;
it += n;
const int pmin = L0 + sg.qb * ATT_QB;
const int kvt_jm = ((pmin + 1) >> 7) - tfirst;
u32 pf[4][4];
auto issue_pv = [&](int jt) {
const u64 dv = dv0 + (u64)(((u32)(it0 + jt) % ATT_NS) * (18432 >> 4));
#pragma unroll
for (int kc = 0; kc < 4; ++kc)
wgmma_pv(ot, pf[kc][0], pf[kc][1], pf[kc][2], pf[kc][3], dv + 2 * kc, kc > 0);
wg_commit();
};
auto add_ot = [&]() {
#pragma unroll
for (int j = 0; j < 9; ++j) { o[j][0] += ot[j][0]; o[j][1] += ot[j][1]; o[j][2] += ot[j][2]; o[j][3] += ot[j][3]; }
};
u32 kva_rdy = 0u;
auto kva_probe = [&](int jt) {
const u32 itj = (u32)(it0 + jt);
kva_rdy = jt < n ? mbar_test(bars + 16 * (itj % ATT_NS), (itj / ATT_NS) & 1) : 0u;
};
auto issue_qk_h = [&](u32 (&hs)[16][2], int jt) {
const u32 itj = (u32)(it0 + jt), st = itj % ATT_NS;
mbar_wait_unless(bars + 16 * st, (itj / ATT_NS) & 1, kva_rdy);
kva_rdy = 0u;
const u64 dk = dk0 + (u64)(st * (18432 >> 4));
wg_fence();
wgmma_qk_h(hs, qa[0][0], qa[0][1], qa[0][2], qa[0][3], dk, 0);
wgmma_qk_h(hs, qa[1][0], qa[1][1], qa[1][2], qa[1][3], dk + 2, 1);
wg_commit();
};
auto softmax_h = [&](u32 (&hs)[16][2], int jt, const bool first_zero = false) {
const int k0 = (tfirst + jt) * 128;
if (jt >= kvt_jm) {
#pragma unroll
for (int n8 = 0; n8 < 16; ++n8) {
const int kc = k0 + n8 * 8 + 2 * tq;
const u32 m0 = (kc <= pa ? 0x0000FFFFu : 0u) | (kc + 1 <= pa ? 0xFFFF0000u : 0u);
const u32 m1 = (kc <= pb ? 0x0000FFFFu : 0u) | (kc + 1 <= pb ? 0xFFFF0000u : 0u);
hs[n8][0] = (hs[n8][0] & m0) | (0xFC00FC00u & ~m0);
hs[n8][1] = (hs[n8][1] & m1) | (0xFC00FC00u & ~m1);
}
}
{
u32 xa[4], xb[4];
#pragma unroll
for (int k = 0; k < 4; ++k) { xa[k] = hs[k][0]; xb[k] = hs[k][1]; }
#pragma unroll
for (int n8 = 4; n8 < 16; ++n8) { xa[n8 & 3] = h2max(xa[n8 & 3], hs[n8][0]); xb[n8 & 3] = h2max(xb[n8 & 3], hs[n8][1]); }
const u32 pa2 = h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])), pb2 = h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3]));
float ta = fmaxf(h2_lo_f(pa2), h2_hi_f(pa2)) * qs, tb = fmaxf(h2_lo_f(pb2), h2_hi_f(pb2)) * qs;
resc = __any_sync(0xffffffff, ta > rescale_threshold_a || tb > rescale_threshold_b);
if (resc) {
ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 1)); ta = fmaxf(ta, __shfl_xor_sync(0xffffffff, ta, 2));
tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 1)); tb = fmaxf(tb, __shfl_xor_sync(0xffffffff, tb, 2));
const bool na = ta > rescale_threshold_a, nb = tb > rescale_threshold_b;
float ma2 = na ? ta - 8.f : ma, mb2 = nb ? tb - 8.f : mb;
ma2 = rintf(ma2 * 8.f) * 0.125f; mb2 = rintf(mb2 * 8.f) * 0.125f;
if (!first_zero) { sca = ex2_mufu(ma - ma2); scb = ex2_mufu(mb - mb2); }
ma = ma2; mb = mb2;
refresh_expq_bias();
}
}
{
const u32 cha = expq_bias_a, chb = expq_bias_b;
#pragma unroll
for (int n8 = 0; n8 < 16; ++n8) {
hs[n8][0] = h2max(h2fma(hs[n8][0], c8, cha), 0x64006400u);
hs[n8][1] = h2max(h2fma(hs[n8][1], c8, chb), 0x64006400u);
}
}
};
auto to_p_h = [&](u32 (&hs)[16][2]) {
#pragma unroll
for (int kc = 0; kc < 4; ++kc) {
pf[kc][0] = prmt_b(hs[4 * kc][0], hs[4 * kc + 1][0], 0x6420);
pf[kc][1] = prmt_b(hs[4 * kc][1], hs[4 * kc + 1][1], 0x6420);
pf[kc][2] = prmt_b(hs[4 * kc + 2][0], hs[4 * kc + 3][0], 0x6420);
pf[kc][3] = prmt_b(hs[4 * kc + 2][1], hs[4 * kc + 3][1], 0x6420);
}
};
auto pin_h = [&](u32 (&hs)[16][2]) {
#pragma unroll
for (int i = 0; i < 16; ++i) { asm volatile("" : "+r"(hs[i][0]) :: "memory"); asm volatile("" : "+r"(hs[i][1]) :: "memory"); }
};
auto pin_p = [&]() {
#pragma unroll
for (int i = 0; i < 4; ++i)
#pragma unroll
for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(pf[i][k]) :: "memory");
};
auto rescale_o = [&]() {
if (resc) {
#pragma unroll
for (int j = 0; j < 9; ++j) { o[j][0] *= sca; o[j][1] *= sca; o[j][2] *= scb; o[j][3] *= scb; }
resc = false;
}
};
{
u32 hs[16][2];
issue_qk_h(hs, 0);
wg_wait<0>();
pin_h(hs);
softmax_h(hs, 0, true);
resc = false;
kva_probe(1);
to_p_h(hs);
for (int j = 1; j < n; ++j) {
issue_qk_h(hs, j);
wg_fence();
issue_pv(j - 1);
wg_wait<1>();
pin_h(hs);
softmax_h(hs, j);
wg_wait<0>();
pin(ot);
pin_p();
mbar_arrive_if(bars + 16 * ((u32)(it0 + j - 1) % ATT_NS) + 8, lt == 0);
kva_probe(j + 1);
add_ot();
rescale_o();
to_p_h(hs);
}
wg_fence();
issue_pv(n - 1);
wg_wait<0>();
pin(ot);
pin_p();
mbar_arrive_if(bars + 16 * ((u32)(it0 + n - 1) % ATT_NS) + 8, lt == 0);
add_ot();
}
la = o[8][0]; lb = o[8][2];
if (!sg.full) {
const float fa = ex2_mufu(ma), fb = ex2_mufu(mb);
#pragma unroll
for (int j = 0; j < 8; ++j) { o[j][0] *= fa; o[j][1] *= fa; o[j][2] *= fb; o[j][3] *= fb; }
la *= fa; lb *= fb;
float* sl = p.pslot + ((((size_t)b * G + blockIdx.x) * 2 + kpf_) * ATT_CW + c) * (128 * 34);
#pragma unroll
for (int j = 0; j < 8; ++j) __stcg(reinterpret_cast<float4*>(sl) + j * 128 + lt, make_float4(o[j][0], o[j][1], o[j][2], o[j][3]));
__stcg(reinterpret_cast<float2*>(sl + 8 * 128 * 4) + lt, make_float2(la, lb));
} else {
const float ra = 1.f / la, rb = 1.f / lb;
u16* oua = p.out + (size_t)(b * p.L + ia) * 1024 + hg * 64;
u16* oub = p.out + (size_t)(b * p.L + ib) * 1024 + hg * 64;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = j * 8 + 2 * tq;
if (va) *reinterpret_cast<u32*>(oua + d) = pack_bf16(o[j][0] * ra, o[j][1] * ra);
if (vb) *reinterpret_cast<u32*>(oub + d) = pack_bf16(o[j][2] * rb, o[j][3] * rb);
}
}
});
}
extern "C" __global__ void __launch_bounds__(128) attn_comb(Params p) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int c = blockIdx.x % ATT_CW, r = blockIdx.x / ATT_CW;
const int qi = r % p.nqb, h = (r / p.nqb) & 1, b = r / (2 * p.nqb);
if (b >= p.B) return;
const int G = p.agrid;
const int* ctb = p.ctab + b * (p.nqb + 1);
if (ctb[qi + 1] <= ctb[qi]) return;
const int* tu_ = p.sktab + (size_t)b * (G + 1 + 6 * p.nqb) + G + 1 + 3 * (h * p.nqb + qi);
const int c0 = tu_[0], c1 = tu_[1];
if (c0 == c1) return;
asm volatile("griddepcontrol.wait;" ::: "memory");
comb_block(p.pslot, p.out, G, p.nqb, p.L, b, h, qi, c, c0, c1, tu_[2]);
}
// SPDX-SnippetEnd
