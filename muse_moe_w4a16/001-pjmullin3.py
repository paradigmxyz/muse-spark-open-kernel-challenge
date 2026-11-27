# okc: problem=muse_moe_w4a16
# kernel built by pj at uc berkeley - looking for internships! https://www.linkedin.com/in/pjmullin/
"""muse_moe_w4a16: see the layer section at the end."""

# ====================================================================================================
# component ms_s17 (prefix ms_)
# ====================================================================================================
''
import torch

TILE = 36864
D = 4096
SENT = 0x7FC07FC0                                                                             

_CORE_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace moet1x4 {
#ifndef R4_INFL
#define R4_INFL 3
#endif
#ifndef R4_NSLOT
#define R4_NSLOT 8
#endif
#ifndef R4_PFD
#define R4_PFD 0
#endif
#ifndef R4_EARLY
#define R4_EARLY 1
#endif
#ifndef R4_WARM
#define R4_WARM 0
#endif
#ifndef R4_INFL0
#define R4_INFL0 3
#endif
#ifndef R4_SKIPMATH
#define R4_SKIPMATH 0
#endif
#ifndef R4_EXP_NOCOMB
#define R4_EXP_NOCOMB 0
#endif
#ifndef R4_COMB4
#define R4_COMB4 0
#endif
#ifndef R4_DYN
#define R4_DYN 0
#endif
#ifndef R4_TL
#define R4_TL 0
#endif
#ifndef R4_NOLOAD
#define R4_NOLOAD 0
#endif
#ifndef R4_CV2
#define R4_CV2 1
#endif
#ifndef R4_NORST
#define R4_NORST 1
#endif
#ifndef R4_PIN
#define R4_PIN 1
#endif
#ifndef R4_HQ
#define R4_HQ 8
#endif
#ifndef R4_PRED
#define R4_PRED 0
#endif
#ifndef R4_ASLEEP
#define R4_ASLEEP 64
#endif
#ifndef R4_D2
#define R4_D2 1
#endif
#ifndef R4_CV3
#define R4_CV3 1
#endif
#ifndef R4_BSM
#define R4_BSM 0
#endif
#ifndef R4_CV4
#define R4_CV4 1
#endif
#ifndef R4_PCOMB
#define R4_PCOMB 0
#endif
#ifndef R4_INFL2
#define R4_INFL2 3
#endif
#ifndef R4_RSLEEP
#define R4_RSLEEP 256
#endif
#ifndef R4_PREPOLL
#define R4_PREPOLL 1
#endif
#ifndef R4_CAB
#define R4_CAB 1
#endif
#ifndef R4_POLL
#define R4_POLL 1
#endif
#ifndef R4_CP
#define R4_CP 1
#endif
#ifndef T1X_W2P
#define T1X_W2P 1
#endif
#ifndef T1X_W13P
#define T1X_W13P 1
#endif
#ifndef R4_ETEST
#define R4_ETEST 1
#endif
#ifndef R4_ABL
#define R4_ABL 0
#endif
#ifndef R4_DBG
#define R4_DBG 0
#endif
constexpr int NCW = 16;
constexpr int WPROD = 16, APROD = 17, EPIW = 18, RSTW = 19;
constexpr int THREADS = (R4_NORST ? 19 : 20) * 32;
constexpr int TILE = 36864, GBB = 576;
constexpr int STG = TILE / 2;
constexpr int NSLOT = R4_NSLOT;
constexpr int NE = 32, D = 4096, MAXT = 4, MAXR = MAXT * 8;
constexpr int NROW = 4;
template <bool ONE> __device__ __forceinline__ constexpr int hq() { return ONE ? R4_HQ : 2; }
static_assert(R4_HQ >= 2 && R4_HQ <= 8 && (R4_HQ & (R4_HQ - 1)) == 0, "hand-off depth");
constexpr int XROW = 8192 + 64;
constexpr int SMEM_TOTAL = 227 * 1024;
constexpr uint32_t SENT = 0x7FC07FC0u;
constexpr int IWORDS = MAXR * D / 2;
struct Args {
const unsigned long long* eflag;
const int* ids;
const int* local_start;
int T, prenorm;
const float* tw;
const __nv_bfloat16* x;
const uint8_t* w13;
const uint8_t* w2;
const float* gs13;
const float* gs2;
const float* pen;
const float* prew;
uint32_t* inter;
unsigned long long* arrive;
__nv_bfloat16* out;
unsigned long long* tl;
unsigned long long* ybuf;
};
struct Plan {
int nact, nr;
int act[NE];
int ne[NE], roff[NE + 1];
signed char rof[NE][MAXT];
signed char tokr[MAXT][8];
float rw[MAXR];
float tot[MAXR];
float red[NCW][MAXT];
float gs13[NE], gs2[NE], pen[32];
int epi_e;
int par;
unsigned epoch;
};
struct Smem {
uint64_t full[NSLOT], empty[NSLOT];
uint64_t rfull[8], rempty[8];
uint64_t xbar, abar, planbar;
uint64_t rowfill[NROW * 2], rowfree[NROW];
int tileu[16];
Plan pl;
};
constexpr int OFF_SMEM = 0;
constexpr int OFF_RED = 2048;
constexpr int OFF_TAB = OFF_RED + 2 * NCW * 32 * 16;
constexpr int TAB_BYTES = R4_CV2 ? NCW * 4 * 96 * 4 : NCW * 2 * 2 * 64 * 4;
constexpr int OFF_YRES = OFF_TAB + TAB_BYTES;
constexpr int OFF_ROWS = OFF_YRES + MAXR * 32 * 4;
constexpr int OFF_RING = (OFF_ROWS + NROW * XROW + 1023) & ~1023;
static_assert(sizeof(Smem) <= OFF_RED, "Smem header");
static_assert(OFF_RED + MAXT * XROW <= OFF_ROWS, "x scratch (red .. yres) holds MAXT converted rows");
static_assert(OFF_RING + NSLOT * STG <= SMEM_TOTAL, "shared memory");
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint64_t* b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(smem_u32(b)), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(smem_u32(b)), "r"(ph) : "memory");
return ok != 0;
}
constexpr long long WD = R4_DBG ? (1ll << 28) : (1ll << 32);
__device__ __forceinline__ bool wd_fire(long long t0, int site, long long x, long long y) {
if (clock64() - t0 <= WD) return false;
__trap();
return true;
}
__device__ __noinline__ void mbar_wait_slow(uint64_t* b, int ph) {
const long long t0 = clock64();
while (!mbar_try(b, ph))
if (wd_fire(t0, 1, (long long)smem_u32(b), ph)) return;
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int ph) { if (!mbar_try(b, ph)) mbar_wait_slow(b, ph); }
__device__ __forceinline__ void tma_load(void* dst, const void* src, int bytes, uint64_t* b) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t policy_evict_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void tma_load_ef(void* dst, const void* src, int bytes, uint64_t* b, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory"); }
__device__ __forceinline__ void prefetch_l2(const void* src, int bytes, uint64_t pol) {
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory"); }
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
unsigned long long v; asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_relaxed64(unsigned long long* p, unsigned long long v) {
asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ void st_relaxed32(uint32_t* p, uint32_t v) {
asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_relaxed64(const unsigned long long* p) {
unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ld_relaxed_v4(const void* p) {
uint4 v; asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v; }
__device__ __forceinline__ void ld_relaxed_v2(const unsigned long long* p, unsigned long long& x, unsigned long long& y) {
asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];" : "=l"(x), "=l"(y) : "l"(p) : "memory"); }
__device__ __forceinline__ int ld_cg_i(const int* p) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TLS(i) do { } while (0)
#define TLP(p, i) do { } while (0)
__device__ __forceinline__ void mma0(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f)); }
__device__ __forceinline__ void dq(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
const uint32_t M = 0x81C081C0u;
r0 = w & M;
r1 = (w << 3) & M;
r2 = (w << 6) & M;
uint64_t pr;
asm("mul.wide.u32 %0, %1, %2;" : "=l"(pr) : "r"(w & 0x6C006C00u), "r"(0x42000010u));
r3 = ((uint32_t)pr | (uint32_t)(pr >> 32)) & M;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
__nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ int bperm(int k) {
const int G = k >> 6, kk = k & 63, j = kk >> 4, t = (kk >> 2) & 3, b = (kk >> 1) & 1, e2 = k & 1;
const int h = G >> 5, w = (G & 31) >> 1, gb = G & 1;
const int reg = (gb * 4 + j) * 2 + b;
return h * 2048 + ((w * 4 + t) * 16 + reg) * 2 + e2;
}
__device__ __forceinline__ unsigned expert_mask(const Args& a, int lane) {
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < a.T * 8;
const int id = ok ? ld_cg_i(a.ids + lane) : 0;
const int le = (id - ls) & 255;
return __reduce_or_sync(0xffffffffu, (ok && le < NE) ? (1u << le) : 0u);
}
__device__ void plan_build(Plan& pl, const Args& a) {
const int lane = threadIdx.x & 31, T = a.T;
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < T * 8;
const int id = ok ? ld_cg_i(a.ids + lane) : 0;
const float w = ok ? ld_cg_f(a.tw + lane) : 0.f;
unsigned long long arr0 = 0;
if (lane == 0) arr0 = ld_acquire64(a.arrive);
const int le = (id - ls) & 255;
const bool loc = ok && le < NE;
const int t = lane >> 3;
unsigned tm = 0;
#pragma unroll 1
for (int i = 0; i < MAXT * 8; i++) {
const int lei = __shfl_sync(0xffffffffu, loc ? le : -1, i);
if (lei == lane) tm |= 1u << (i >> 3);
}
const unsigned act = __ballot_sync(0xffffffffu, tm != 0);
const int ai = __popc(act & ((1u << lane) - 1));
const int n = __popc(tm);
int incl = n;
#pragma unroll 1
for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
if (tm) {
pl.act[ai] = lane; pl.ne[ai] = n; pl.roff[ai] = incl - n;
int r = incl - n;
#pragma unroll 1
for (int tt = 0; tt < MAXT; tt++) {
if ((tm >> tt) & 1) pl.rof[ai][tt] = (signed char)(r++);
else pl.rof[ai][tt] = -1;
}
}
const int nact = __popc(act), nr = __shfl_sync(0xffffffffu, incl, 31);
__syncwarp();
{
float ws = w;
if (__builtin_expect(__popc(__ballot_sync(0xffffffffu, loc)) != nr, 0)) {   // a token lists one local expert in several slots: row weight = their sum
ws = 0.f;
#pragma unroll 1
for (int j = 0; j < 8; j++) {
const int lj = __shfl_sync(0xffffffffu, loc ? le : -1, (t << 3) | j);
const float wj = __shfl_sync(0xffffffffu, w, (t << 3) | j);
if (loc && lj == le) ws += wj;
}
}
if (loc) {
const int aj = __popc(act & ((1u << le) - 1));
pl.rw[pl.rof[aj][t]] = ws;
}
}
{
const int tt = lane >> 3, s = lane & 7;
int found = -1, cntr = 0;
for (int k = 0; k < nact; k++) {
const int r = pl.rof[k][tt];
if (tt < T && r >= 0) { if (cntr == s) found = r; cntr++; }
}
pl.tokr[tt][s] = (signed char)found;
}
if (lane == 0) {
pl.nact = nact; pl.nr = nr; pl.roff[nact] = nr;
const unsigned long long G = gridDim.x;
pl.par = (int)((arr0 / G) & 1ull);
pl.epoch = (unsigned)(arr0 / G) + 1u;
pl.epi_e = 0;
}
__syncwarp();
}
__device__ void produce(const Args& a, Smem& S, uint8_t* ring, unsigned em, int par) {
const int c = blockIdx.x, G = gridDim.x, nact = __popc(em);
const int n13 = nact * 512;
const uint64_t pol = policy_evict_first();
int q = 0;
auto issue = [&](const uint8_t* src, int infl = R4_INFL) {
const int slot = q % NSLOT, k = q / NSLOT;
if (k > 0) mbar_wait(&S.empty[slot], (k - 1) & 1);
if (q >= infl) mbar_wait(&S.full[(q - infl) % NSLOT], ((q - infl) / NSLOT) & 1);
else if (q >= R4_INFL0) mbar_wait(&S.full[0], 0);
mbar_expect(&S.full[slot], STG);
tma_load_ef(ring + (size_t)slot * STG, src, STG, &S.full[slot], pol);
q++;
};
unsigned rem = em;
int cur = 0, e = __ffs(rem) - 1;
for (int u = c; u < n13; u += G) {
const int ai = u >> 9;
while (cur < ai) { rem &= rem - 1; e = __ffs(rem) - 1; cur++; }
const uint8_t* src = a.w13 + ((size_t)e * 512 + (u & 511)) * TILE;
issue(src);
issue(src + STG);
}
if (c < D / 32) {
for (unsigned r2 = em; r2; r2 &= r2 - 1) {
const int e2 = __ffs(r2) - 1;
const uint8_t* src = a.w2 + ((size_t)e2 * 256 + 2 * c) * TILE;
issue(src, R4_INFL2);
issue(src + TILE, R4_INFL2);
issue(src + STG, R4_INFL2);
issue(src + TILE + STG, R4_INFL2);
}
}
}
struct Prof { long long wait = 0, math = 0, hand = 0; };
__device__ __forceinline__ void load_b_half(uint32_t (&bx)[32], const uint8_t* rows, int s0, int nrows, int h, int warp, int lane,
bool rep = false) {
const int g = rep ? 0 : lane >> 2, t = lane & 3;
if (g < nrows) {
const uint4* p = reinterpret_cast<const uint4*>(rows + ((s0 + g) % NROW) * XROW + h * 4096 + (warp * 4 + t) * 64);
#pragma unroll
for (int i = 0; i < 4; i++) { const uint4 v = p[i]; bx[16 * h + 4 * i] = v.x; bx[16 * h + 4 * i + 1] = v.y; bx[16 * h + 4 * i + 2] = v.z; bx[16 * h + 4 * i + 3] = v.w; }
} else {
#pragma unroll
for (int i = 0; i < 16; i++) bx[16 * h + i] = 0u;
}
}
__device__ __forceinline__ uint4 lds_v4(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ float4 lds_f4_pred(uint32_t a, uint32_t p) {
float4 v;
asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %4, 0;\n@q ld.shared.v4.f32 {%0,%1,%2,%3}, [%5];\n}"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(p), "r"(a));
return v;
}
__device__ __forceinline__ uint4 lds_v4_pred(uint32_t a, uint32_t p) {
uint4 v;
asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %4, 0;\n@q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(p), "r"(a));
return v;
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t opq(uint32_t v) { uint32_t r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v)); return r; }
__device__ __forceinline__ float scale_f(uint32_t x, uint32_t c30) {
uint32_t r; asm("lop3.b32 %0, %1, 0x0FF00000, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(c30)); return __uint_as_float(r); }
__device__ __forceinline__ void mma_acc(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) {
uint32_t v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v)); }
__device__ __forceinline__ uint32_t sc_f32(uint32_t y) {
uint32_t d; asm("mad.lo.u32 %0, %1, 1048576, 805306368;" : "=r"(d) : "r"(y)); return d; }
__device__ __forceinline__ void warp_sync() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }
__device__ __forceinline__ bool mbar_try_a(uint32_t b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ bool mbar_test_a(uint32_t b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __noinline__ void mbar_wait_slow_a(uint32_t b, int ph) {
const long long t0 = clock64();
while (!mbar_try_a(b, ph))
if (wd_fire(t0, 8, (long long)b, ph)) return;
}
__device__ __forceinline__ void mbar_wait_a(uint32_t b, int ph) { if (!mbar_try_a(b, ph)) mbar_wait_slow_a(b, ph); }
constexpr int TROW = 12;
constexpr int TGB = 8 * TROW;
struct CA {
uint32_t code;
uint32_t sc;
uint32_t tw;
uint32_t tr;
uint32_t fb, eb;
uint32_t pred;
uint32_t bcur;
uint32_t bpred;
uint32_t sc4;
uint32_t tq;
uint32_t scw;
};
template <bool ONE, int H>
__device__ __forceinline__ void stage_v2(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float (&acc)[4]) {
const uint32_t c = ca.code + so, sa = ca.sc + so;
uint4 A[2];
uint32_t y[2][2];
A[0] = lds_v4(c);
if (!(R4_ABL & 1)) { y[0][0] = lds_u8(sa); y[0][1] = lds_u8(sa + 1); y[1][0] = lds_u8(sa + GBB); y[1][1] = lds_u8(sa + GBB + 1); }
A[1] = lds_v4(c + GBB);
uint32_t bb[16];
if constexpr (ONE && R4_BSM) {
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint4 v = lds_v4(ca.bcur + H * 4096 + 16 * i);
bb[4 * i] = v.x; bb[4 * i + 1] = v.y; bb[4 * i + 2] = v.z; bb[4 * i + 3] = v.w;
}
} else {
#pragma unroll
for (int i = 0; i < 16; i++) bb[i] = bx[16 * H + i];
}
const uint32_t tw = ca.tw + H * 2 * TGB * 4, tr = ca.tr + H * 2 * TGB * 4;
if (!(R4_ABL & 1)) {
#pragma unroll
for (int gb = 0; gb < 2; gb++) {
sts_u32(tw + gb * TGB * 4, sc_f32(y[gb][0]));
sts_u32(tw + gb * TGB * 4 + 8, sc_f32(y[gb][1]));
}
warp_sync();
}
#pragma unroll
for (int gb = 0; gb < 2; gb++) {
float4 S0 = make_float4(1.f, 1.f, 1.f, 1.f), S1 = S0;
if (!(R4_ABL & 1)) {
if (ONE && R4_PRED) {
S0 = lds_f4_pred(tr + gb * TGB * 4, ca.pred); S1 = lds_f4_pred(tr + gb * TGB * 4 + 16, ca.pred);
} else {
S0 = lds_f4(tr + gb * TGB * 4); S1 = lds_f4(tr + gb * TGB * 4 + 16);
}
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint32_t w = j == 0 ? A[gb].x : j == 1 ? A[gb].y : j == 2 ? A[gb].z : A[gb].w;
const float slo = j == 0 ? S0.x : j == 1 ? S0.z : j == 2 ? S1.x : S1.z;
const float shi = j == 0 ? S0.y : j == 1 ? S0.w : j == 2 ? S1.y : S1.w;
uint32_t q0, q1, q2, q3;
if (R4_ABL & 2) { q0 = w; q1 = w; q2 = w; q3 = w; }
else dq(w, q0, q1, q2, q3);
const int reg = (gb * 4 + j) * 2;
float d[4];
mma0(d, q0, q1, q2, q3, bb[reg], bb[reg + 1]);
acc[0] = fmaf(slo, d[0], acc[0]);
acc[2] = fmaf(shi, d[2], acc[2]);
if (!ONE) { acc[1] = fmaf(slo, d[1], acc[1]); acc[3] = fmaf(shi, d[3], acc[3]); }
}
}
}
template <int H>
__device__ __forceinline__ void stage_cp(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {
const uint32_t c = ca.code + so;
const uint4 A0 = lds_v4(c);
const uint32_t sw = lds_u32(ca.scw + so);
const uint4 A1 = lds_v4(c + GBB);
float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f}, d2[4] = {0.f, 0.f, 0.f, 0.f}, d3[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int J = 0; J < 8; J++) {
const uint4& A = J < 4 ? A0 : A1;
const int j = J & 3;
const uint32_t w = j == 0 ? A.x : j == 1 ? A.y : j == 2 ? A.z : A.w;
uint32_t q0, q1, q2, q3;
dq(w, q0, q1, q2, q3);
float (&dc)[4] = j == 0 ? d0 : j == 1 ? d1 : j == 2 ? d2 : d3;
mma_acc(dc, q0, q1, q2, q3, bx[16 * H + 2 * J], bx[16 * H + 2 * J + 1]);
}
const uint32_t c30 = opq(0x30000000u);
const float s0 = scale_f(sw << 20, c30), s1 = scale_f(sw << 12, c30), s2 = scale_f(sw << 4, c30), s3 = scale_f(sw >> 4, c30);
acc0 = fmaf(s1, d1[1] + d3[1], fmaf(s0, d0[0] + d2[0], acc0));
acc2 = fmaf(s3, d1[3] + d3[3], fmaf(s2, d0[2] + d2[2], acc2));
}
__device__ __forceinline__ void load_b_half_cp(uint32_t (&bx)[32], const uint8_t* slot, int h, int warp, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint2 v = *reinterpret_cast<const uint2*>(slot + h * 4096 + (warp * 4 + t) * 64 + 8 * g);
#pragma unroll
for (int J = 0; J < 8; J++) { bx[16 * h + 2 * J] = opq(J == g ? v.x : 0u); bx[16 * h + 2 * J + 1] = opq(J == g ? v.y : 0u); }
}
template <int H>
__device__ __forceinline__ void stage_t1(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {
stage_cp<H>(ca, so, bx, acc0, acc2);
}
__device__ __forceinline__ uint2 ld_inter_cp(const uint32_t* row, int h, int warp, int lane) {
const uint32_t* p = row + h * 1024 + (warp * 4 + (lane & 3)) * 16 + 2 * (lane >> 2);
uint2 v;
asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ bool cp_ready(uint2 v) { return __all_sync(0xffffffffu, v.x != SENT && v.y != SENT); }
__device__ __forceinline__ uint2 poll_inter_cp(uint2 v, const uint32_t* row, int h, int warp, int lane) {
if (cp_ready(v)) return v;
const long long t0 = clock64();
while (true) {
v = ld_inter_cp(row, h, warp, lane);
if (cp_ready(v)) return v;
if (wd_fire(t0, 9, h, lane)) return v;
__nanosleep(32);
}
}
__device__ __forceinline__ void set_b_cp(uint32_t (&bx)[32], uint2 v, int h, int lane) {
const int g = lane >> 2;
#pragma unroll
for (int J = 0; J < 8; J++) { bx[16 * h + 2 * J] = opq(J == g ? v.x : 0u); bx[16 * h + 2 * J + 1] = opq(J == g ? v.y : 0u); }
}
template <bool ONE>
__device__ __forceinline__ void hand_v2(Smem& S, uint8_t* red, const float (&acc)[4], int& qt, int warp, int lane) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
if (qt >= HQ && !mbar_test(&S.rempty[b], ((qt / HQ) - 1) & 1)) mbar_wait(&S.rempty[b], ((qt / HQ) - 1) & 1);
float4* rb = reinterpret_cast<float4*>(red) + (b * NCW + warp) * 32;
if (ONE) {
if ((lane & 3) == 0) reinterpret_cast<float2*>(red)[(b * NCW + warp) * 8 + (lane >> 2)] = make_float2(acc[0], acc[2]);
} else {
rb[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
__syncwarp();
if (lane == 0) mbar_arrive(&S.rfull[b]);
qt++;
}
template <bool ONE>
__device__ __forceinline__ void consume_w13_v2(Smem& S, const CA& ca, uint8_t* red, const uint32_t (&bx)[32], int ntiles,
int& qt, int warp, int lane, unsigned long long* tlp) {
bool rdy = false;
int k = 0, ph = 0;
for (int i = 0; i < ntiles; i++) {
float acc[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t so = (uint32_t)k * (2 * STG), f0 = ca.fb + 16 * k, e0 = ca.eb + 16 * k;
if (!rdy) mbar_wait_a(f0, ph);
rdy = mbar_test_a(f0 + 8, ph);
if (!R4_SKIPMATH) stage_v2<ONE, 0>(ca, so, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(e0);
if (!rdy) mbar_wait_a(f0 + 8, ph);
const int k1 = (k + 1) & 3, ph1 = ph ^ (k == 3 ? 1 : 0);
rdy = mbar_test_a(ca.fb + 16 * k1, ph1);
if (!R4_SKIPMATH) stage_v2<ONE, 1>(ca, so + STG, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(e0 + 8);
hand_v2<ONE>(S, red, acc, qt, warp, lane);
k = k1; ph = ph1;
}
}
template <bool ONE, int H>
__device__ __forceinline__ void w2stage_v2(const CA& ca, const uint32_t (&bx)[32], float (&acc)[4], int& q, int lane,
long long* wacc = nullptr, bool ready = false) {
const int slot = q & (NSLOT - 1), ph = (q / NSLOT) & 1;
if (!ready) mbar_wait_a(ca.fb + 8 * slot, ph);
if constexpr (ONE) { if (!R4_SKIPMATH) stage_t1<H>(ca, (uint32_t)slot * STG, bx, acc[0], acc[2]); }
else
if (!R4_SKIPMATH) stage_v2<ONE, H>(ca, (uint32_t)slot * STG, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(ca.eb + 8 * slot);
q++;
}
static_assert(!R4_COMB4, "consumer v3 has no combiner-CTA path");
static_assert(!(R4_CV4 && R4_BSM), "R4_CV4 needs the B registers");
__device__ __forceinline__ void sts_v4f(uint32_t a, float4 v) {
asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); }
struct HA { uint32_t red, rf, re; };
__device__ __forceinline__ void hand_pair(const HA& ha, int qp, float4 v, int lane) {
constexpr int HQ = R4_HQ;
const int b = qp & (HQ - 1);
if (qp >= HQ && !mbar_test_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1)) mbar_wait_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1);
if ((lane & 3) == 0) sts_v4f(ha.red + b * (NCW * 8 * 16), v);
warp_sync();
if (lane == 0) mbar_arrive_a(ha.rf + 8 * b);
}
struct PF { const uint32_t* row0; uint2 v0, v1; bool have; };
__device__ __forceinline__ void consume_w13_v3(const CA& ca, const HA& ha, const uint32_t (&bx)[32], int ntiles, int lane,
unsigned long long* tlp, PF& pf, bool use_pf, uint64_t* planbar,
const unsigned* parp, int warp) {
float p0 = 0.f, p2 = 0.f;
bool r0 = false;
for (int i = 0; i < ntiles; i++) {
const int k = i & 3, ph = (i >> 2) & 1;
const uint32_t so = (uint32_t)k * (2 * STG), f0 = ca.fb + 16 * k, e0 = ca.eb + 16 * k;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
if (use_pf && i == ntiles - 1 && mbar_test(planbar, 0)) {
pf.row0 = pf.row0 + (size_t)(*reinterpret_cast<const volatile unsigned*>(parp)) * IWORDS;
pf.v0 = ld_inter_cp(pf.row0, 0, warp, lane); pf.v1 = ld_inter_cp(pf.row0, 1, warp, lane); pf.have = true;
}
if (!(R4_ETEST && R4_CV4 && r0)) mbar_wait_a(f0, ph);
const bool r1 = R4_ETEST && mbar_test_a(f0 + 8, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, acc[0], acc[2]);
if (!r1) mbar_wait_a(f0 + 8, ph);
{
const int k1 = (k + 1) & 3, ph1 = ph ^ (k == 3 ? 1 : 0);
r0 = R4_ETEST && i + 1 < ntiles && mbar_test_a(ca.fb + 16 * k1, ph1);
}
if (!R4_SKIPMATH) stage_t1<1>(ca, so + STG, bx, acc[0], acc[2]);
warp_sync();
if (lane == 0) { mbar_arrive_a(e0); mbar_arrive_a(e0 + 8); }
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], o); acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], o);
}
if (i & 1) hand_pair(ha, i >> 1, make_float4(p0, p2, acc[0], acc[2]), lane);
else if (i == ntiles - 1) hand_pair(ha, i >> 1, make_float4(acc[0], acc[2], 0.f, 0.f), lane);
else { p0 = acc[0]; p2 = acc[2]; }
}
}
static_assert(!T1X_W13P || (R4_ETEST && R4_CV4 && !R4_DYN), "T1X_W13P assumes the early-test protocol and static tiles");
__device__ __forceinline__ void hand_pair_t(const HA& ha, uint32_t adr, int qp, float v, int lane) {
constexpr int HQ = R4_HQ;
const int b = qp & (HQ - 1);
if (qp >= HQ && !mbar_test_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1)) mbar_wait_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1);
asm volatile("st.shared.f32 [%0], %1;" :: "r"(adr + b * (NCW * 8 * 16)), "f"(v));
warp_sync();
if (lane == 0) mbar_arrive_a(ha.rf + 8 * b);
}
__device__ __forceinline__ void consume_w13_p(const CA& ca, const HA& ha, const uint32_t (&bx)[32], int ntiles, int lane,
PF& pf, bool use_pf, uint64_t* planbar, const unsigned* parp, int warp,
uint32_t redb) {
bool r0 = false;
auto prefetch = [&]() {
if (mbar_test(planbar, 0)) {
pf.row0 = pf.row0 + (size_t)(*reinterpret_cast<const volatile unsigned*>(parp)) * IWORDS;
pf.v0 = ld_inter_cp(pf.row0, 0, warp, lane); pf.v1 = ld_inter_cp(pf.row0, 1, warp, lane); pf.have = true;
}
};
for (int p = 0; 2 * p < ntiles; p++) {
const int hb = p & 1, ph = (p >> 1) & 1;
const uint32_t so = (uint32_t)hb * (4 * STG), fa = ca.fb + 32 * hb, ea = ca.eb + 32 * hb;
float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;
{
if (2 * p + 2 >= ntiles && 2 * p + 1 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa, ph);
const bool r1 = mbar_test_a(fa + 8, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
if (!r1) mbar_wait_a(fa + 8, ph);
r0 = 2 * p + 1 < ntiles && mbar_test_a(fa + 16, ph);
if (!R4_SKIPMATH) stage_t1<1>(ca, so + STG, bx, a0, a2);
warp_sync();
if (lane == 0) { mbar_arrive_a(ea); mbar_arrive_a(ea + 8); }
}
if (2 * p + 1 < ntiles) {
if (2 * p + 2 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa + 16, ph);
const bool r1 = mbar_test_a(fa + 24, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so + 2 * STG, bx, b0, b2);
if (!r1) mbar_wait_a(fa + 24, ph);
r0 = 2 * p + 2 < ntiles && mbar_test_a(ca.fb + 32 * (hb ^ 1), ph ^ hb);
if (!R4_SKIPMATH) stage_t1<1>(ca, so + 3 * STG, bx, b0, b2);
warp_sync();
if (lane == 0) { mbar_arrive_a(ea + 16); mbar_arrive_a(ea + 24); }
}
const uint32_t tx = threadIdx.x;
const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;
const float k0 = o1 ? a2 : a0, k1 = o1 ? b2 : b0, s0 = o1 ? a0 : a2, s1 = o1 ? b0 : b2;
const float u0 = k0 + __shfl_xor_sync(0xffffffffu, s0, 1), u1 = k1 + __shfl_xor_sync(0xffffffffu, s1, 1);
const float k = o2 ? u1 : u0, s = o2 ? u0 : u1;
hand_pair_t(ha, redb + 4 * tx, p, k + __shfl_xor_sync(0xffffffffu, s, 2), lane);
}
}
static_assert(!T1X_W2P || (T1X_W13P && R4_POLL && R4_CP && NSLOT == 8), "T1X_W2P builds on T1X_W13P / R4_POLL / R4_CP");
__device__ __forceinline__ void set_b_m(uint32_t (&bx)[32], uint2 v, const uint32_t (&mk)[8]) {
#pragma unroll
for (int J = 0; J < 8; J++) { bx[2 * J] = opq(v.x & mk[J]); bx[2 * J + 1] = opq(v.y & mk[J]); }
}
template <int H>
__device__ __forceinline__ void w2_half(const CA& ca, uint32_t (&bx)[32], const uint32_t (&mk)[8], uint32_t qq,
const uint32_t* row, uint2 pv, bool have, float& a0, float& a2, float& b0,
float& b2, int lane, int warp) {
const uint32_t qh = qq + 2u * H, s = qh & (NSLOT - 1), ph = (qh / NSLOT) & 1u;
const uint32_t fs = ca.fb + 8u * s, es = ca.eb + 8u * s, so = s * (uint32_t)STG;
const bool r0 = mbar_test_a(fs, (int)ph), r1 = mbar_test_a(fs + 8u, (int)ph);
uint2 v = have ? pv : ld_inter_cp(row, H, warp, lane);
v = poll_inter_cp(v, row, H, warp, lane);
set_b_m(bx, v, mk);
if (!r0) mbar_wait_a(fs, (int)ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so + STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
__device__ __forceinline__ void consume_w2_p(const Args& a, const Plan& pl, const CA& ca, const HA& ha, uint32_t (&bx)[32],
int q0, int nt13, const PF& pf, int lane, int warp, uint32_t redb) {
const int nact = pl.nact;
const uint32_t* ib = a.inter + (size_t)pl.par * IWORDS;
uint32_t mk[8];
#pragma unroll
for (int J = 0; J < 8; J++) mk[J] = opq((lane >> 2) == J ? 0xffffffffu : 0u);
uint2 pn0 = pf.v0, pn1 = pf.v1;
bool have = pf.have;
uint32_t qq = (uint32_t)q0;
int qp = (nt13 + 1) >> 1;
for (int ai = 0; ai < nact; ai++, qp++, qq += 4u) {
const uint32_t* row = ib + (size_t)pl.roff[ai] * (D / 2);
float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;
w2_half<0>(ca, bx, mk, qq, row, pn0, have, a0, a2, b0, b2, lane, warp);
{
const uint32_t qh = qq + 2u, s = qh & (NSLOT - 1), ph = (qh / NSLOT) & 1u;
const uint32_t fs = ca.fb + 8u * s, es = ca.eb + 8u * s, so = s * (uint32_t)STG;
const bool r0 = mbar_test_a(fs, (int)ph), r1 = mbar_test_a(fs + 8u, (int)ph);
uint2 v = have ? pn1 : ld_inter_cp(row, 1, warp, lane);
v = poll_inter_cp(v, row, 1, warp, lane);
set_b_m(bx, v, mk);
have = ai + 1 < nact;
if (have) {
const uint32_t* rn = ib + (size_t)pl.roff[ai + 1] * (D / 2);
pn0 = ld_inter_cp(rn, 0, warp, lane); pn1 = ld_inter_cp(rn, 1, warp, lane);
}
if (!r0) mbar_wait_a(fs, (int)ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so + STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
const uint32_t tx = threadIdx.x;
const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;
const float k0 = o1 ? a2 : a0, k1 = o1 ? b2 : b0, s0 = o1 ? a0 : a2, s1 = o1 ? b0 : b2;
const float u0 = k0 + __shfl_xor_sync(0xffffffffu, s0, 1), u1 = k1 + __shfl_xor_sync(0xffffffffu, s1, 1);
const float k = o2 ? u1 : u0, sv = o2 ? u0 : u1;
hand_pair_t(ha, redb + 4 * tx, qp, k + __shfl_xor_sync(0xffffffffu, sv, 2), lane);
}
}
template <bool ONE>
__device__ __forceinline__ void prep_x(Plan& pl, const Args& a, const uint8_t* xs, uint8_t* xd, const float (&pw)[8],
const int (&off)[4]) {
constexpr int NR = ONE ? 1 : MAXT;
const int tid = threadIdx.x, T = ONE ? 1 : a.T;
const float X = 18446744073709551616.0f;
float f[NR][8];
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
const uint4 v = *reinterpret_cast<const uint4*>(xs + r * XROW + tid * 16);
const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
for (int q = 0; q < 4; q++) { const float2 x2 = __bfloat1622float2(hp[q]); f[r][2 * q] = x2.x; f[r][2 * q + 1] = x2.y; }
}
}
if (a.prenorm) {
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
float s2 = 0.f;
#pragma unroll
for (int q = 0; q < 8; q++) s2 = fmaf(f[r][q], f[r][q], s2);
#pragma unroll
for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
if ((tid & 31) == 0) pl.red[tid >> 5][r] = s2;
}
}
bar_sync(1, NCW * 32);
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < NCW; w++) tot += pl.red[w][r];
const float rr = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
for (int q = 0; q < 8; q++) f[r][q] = bf16r(f[r][q] * rr * pw[q]);
}
}
}
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
#pragma unroll
for (int q = 0; q < 4; q++)
*reinterpret_cast<uint32_t*>(xd + r * XROW + off[q]) = pack_bf2(f[r][2 * q] * X, f[r][2 * q + 1] * X);
}
}
bar_sync(1, NCW * 32);
}
template <bool ONE>
__device__ void epilogue(const Args& a, Smem& S, uint8_t* red, float* yres) {
Plan& pl = S.pl;
const int lane = threadIdx.x & 31, c = blockIdx.x, G = gridDim.x, T = a.T, nact = pl.nact;
const float X = 18446744073709551616.0f;
uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
int qt = 0;
const int n13 = nact * 512;
for (int u = c; u < n13; u += G, qt++) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
mbar_wait(&S.rfull[b], (qt / HQ) & 1);
const int ai = u >> 9, ti = u & 511;
const float gs = pl.gs13[pl.act[ai]];
if (ONE) {
const int g = lane & 7, qq = lane >> 3;
const float2* rb = reinterpret_cast<const float2*>(red) + b * NCW * 8;
float2 v = make_float2(0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float2 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 8); v.y += __shfl_xor_sync(0xffffffffu, v.y, 8);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 16); v.y += __shfl_xor_sync(0xffffffffu, v.y, 16);
const float gt = v.x * gs, up = v.y * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 1);
if (qq == 0 && (g & 1) == 0)
st_relaxed32(inter + (size_t)pl.rof[ai][0] * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
} else {
const float4* rb = reinterpret_cast<const float4*>(red) + b * NCW * 32;
float4 v = rb[lane];
#pragma unroll
for (int w = 1; w < NCW; w++) { const float4 p = rb[w * 32 + lane]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int tok = 2 * t + hh;
const float gt = (hh ? v.y : v.x) * gs, up = (hh ? v.w : v.z) * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 4);
if (tok < T && (g & 1) == 0) {
const int r = pl.rof[ai][tok];
if (r >= 0) st_relaxed32(inter + (size_t)r * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
}
}
}
if (!R4_DYN && (u + G >= n13 || ((u + G) >> 8) != (u >> 8))) {
__syncwarp();
if (lane == 0) {
*reinterpret_cast<volatile int*>(&pl.epi_e) = (u >> 8) + 1;
}
}
}
if (c >= D / 32) return;
for (int ai = 0; ai < nact; ai++) {
const int r0 = pl.roff[ai], ne = pl.ne[ai];
const float gs = pl.gs2[pl.act[ai]];
float cs[2] = {0.f, 0.f};
for (int r = 0; r < 2; r++, qt++) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
mbar_wait(&S.rfull[b], (qt / HQ) & 1);
if (ONE) {
const int g = lane & 7, qq = lane >> 3;
const float2* rb = reinterpret_cast<const float2*>(red) + b * NCW * 8;
float2 v = make_float2(0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float2 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 8); v.y += __shfl_xor_sync(0xffffffffu, v.y, 8);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 16); v.y += __shfl_xor_sync(0xffffffffu, v.y, 16);
const float y0 = bf16r(v.x * gs * pl.pen[16 * r + g]), y1 = bf16r(v.y * gs * pl.pen[16 * r + g + 8]);
if (qq == 0) {
yres[r0 * 32 + 16 * r + g] = y0; yres[r0 * 32 + 16 * r + g + 8] = y1;
if (R4_COMB4) {
const unsigned long long tg = (unsigned long long)pl.epoch << 32;
unsigned long long* yb = a.ybuf + (size_t)r0 * D + 32 * c + 16 * r + g;
st_relaxed64(yb, tg | __float_as_uint(y0));
st_relaxed64(yb + 8, tg | __float_as_uint(y1));
}
}
cs[0] += qq == 0 ? y0 * y0 + y1 * y1 : 0.f;
} else {
const float4* rb = reinterpret_cast<const float4*>(red) + b * NCW * 32;
float4 v = rb[lane];
#pragma unroll
for (int w = 1; w < NCW; w++) { const float4 p = rb[w * 32 + lane]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
const int g = lane >> 2, t = lane & 3;
const float p0 = pl.pen[16 * r + g], p1 = pl.pen[16 * r + g + 8];
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int col = 2 * t + hh;
const float y0 = bf16r((hh ? v.y : v.x) * gs * p0), y1 = bf16r((hh ? v.w : v.z) * gs * p1);
if (col < ne) {
yres[(r0 + col) * 32 + 16 * r + g] = y0;
yres[(r0 + col) * 32 + 16 * r + g + 8] = y1;
cs[hh] += y0 * y0 + y1 * y1;
}
}
}
}
if (ONE) {
float s = cs[0];
#pragma unroll
for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
if (lane == 0) st_relaxed64(a.arrive + 2 + c * 32 + r0, ((unsigned long long)pl.epoch << 32) | __float_as_uint(s));
} else {
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
float s = cs[hh];
s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8); s += __shfl_xor_sync(0xffffffffu, s, 16);
const int col = 2 * (lane & 3) + hh;
if (lane < 4 && col < ne)
st_relaxed64(a.arrive + 2 + c * 32 + r0 + col, ((unsigned long long)pl.epoch << 32) | __float_as_uint(s));
}
}
}
}
__device__ __noinline__ float route_total(const Args& a, const Plan& pl, int r, int lane) {
const unsigned long long* part = a.arrive + 2;
unsigned long long v[4], w[4];
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
__nanosleep(200);
#pragma unroll
for (int k = 0; k < 4; k++) w[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
const long long t0 = clock64();
while (true) {
bool okv = true, okw = true;
#pragma unroll
for (int k = 0; k < 4; k++) okv &= (unsigned)(v[k] >> 32) == pl.epoch;
if (__all_sync(0xffffffffu, okv)) break;
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
#pragma unroll
for (int k = 0; k < 4; k++) okw &= (unsigned)(w[k] >> 32) == pl.epoch;
if (__all_sync(0xffffffffu, okw)) {
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = w[k];
break;
}
#pragma unroll
for (int k = 0; k < 4; k++) w[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
if (wd_fire(t0, 4, r, lane)) break;
}
float sum = __uint_as_float((unsigned)v[0]) + __uint_as_float((unsigned)v[1]) +
__uint_as_float((unsigned)v[2]) + __uint_as_float((unsigned)v[3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
return rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
}
__device__ __forceinline__ void combine_one3(const Args& a, Plan& pl, const float* yres, int lane, int npre) {
const int nr = pl.nr;
float acc = 0.f;
for (int r = 0; r < nr; r++) {
const float t = r < npre ? pl.tot[r] : route_total(a, pl, r, lane);
acc += pl.rw[r] * t * yres[r * 32 + lane];
}
a.out[(size_t)blockIdx.x * 32 + lane] = __float2bfloat16(acc);
}
__device__ int epilogue_one3(const Args& a, Smem& S, uint8_t* red, float* yres) {
Plan& pl = S.pl;
constexpr int HQ = R4_HQ;
const int lane = threadIdx.x & 31, c = blockIdx.x, G = gridDim.x, nact = pl.nact;
const int g = lane & 7, qq = lane >> 3;
const float X = 18446744073709551616.0f;
uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
const float4* rbase = reinterpret_cast<const float4*>(red);
int qp = 0;
auto take = [&](int qpi) -> float4 {
const int b = qpi & (HQ - 1);
mbar_wait(&S.rfull[b], (qpi / HQ) & 1);
const float4* rb = rbase + b * NCW * 8;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float4 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
#pragma unroll
for (int o = 8; o <= 16; o <<= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
return v;
};
const int n13 = nact * 512;
float4 vp = make_float4(0.f, 0.f, 0.f, 0.f);
int j = 0;
for (int u = c; u < n13; u += G, j++) {
if ((j & 1) == 0) vp = take(qp++);
const int ai = u >> 9, ti = u & 511;
const float gs = pl.gs13[pl.act[ai]];
const float gt = ((j & 1) ? vp.z : vp.x) * gs, up = ((j & 1) ? vp.w : vp.y) * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 1);
if (qq == 0 && (g & 1) == 0)
st_relaxed32(inter + (size_t)pl.rof[ai][0] * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
if (u + G >= n13 || ((u + G) >> 8) != (u >> 8)) {
__syncwarp();
if (lane == 0) {
*reinterpret_cast<volatile int*>(&pl.epi_e) = (u >> 8) + 1;
}
}
}
if (c >= D / 32) return 0;
int npre = 0;
for (int ai = 0; ai < nact; ai++) {
const int r0 = pl.roff[ai];
const float gs = pl.gs2[pl.act[ai]];
const float4 v = take(qp++);
float cs = 0.f;
#pragma unroll
for (int r = 0; r < 2; r++) {
const float vx = r ? v.z : v.x, vy = r ? v.w : v.y;
const float y0 = bf16r(vx * gs * pl.pen[16 * r + g]), y1 = bf16r(vy * gs * pl.pen[16 * r + g + 8]);
if (qq == 0) { yres[r0 * 32 + 16 * r + g] = y0; yres[r0 * 32 + 16 * r + g + 8] = y1; }
cs += qq == 0 ? y0 * y0 + y1 * y1 : 0.f;
}
#pragma unroll
for (int o = 16; o; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
if (lane == 0) st_relaxed64(a.arrive + 2 + c * 32 + r0, ((unsigned long long)pl.epoch << 32) | __float_as_uint(cs));
if (R4_PREPOLL && ai == nact - 2) {
for (int r = 0; r <= r0; r++) {
const float t = route_total(a, pl, r, lane);
if (lane == 0) pl.tot[r] = t;
}
__syncwarp();
npre = r0 + 1;
}
}
return npre;
}
__device__ void fetch_rows(const Args& a, Smem& S, uint8_t* rows) {
Plan& pl = S.pl;
const int lane = threadIdx.x & 31;
const uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
int k0 = 0, aph = 0;
for (int ai = 0; ai < pl.nact; ai++) {
const int ne = pl.ne[ai], r0 = pl.roff[ai];
for (int h = 0; h < 2; h++) {
{
const long long t0 = clock64();
while (*reinterpret_cast<volatile int*>(&pl.epi_e) <= 2 * ai + h) {
__nanosleep(R4_ASLEEP);
if (wd_fire(t0, 2, ai, h)) break;
}
}
for (int g = 0; g < ne; g++) {
const int k = k0 + g, s = k % NROW;
if (h == 0) mbar_wait(&S.rowfree[s], (k / NROW) & 1);
uint8_t* dst = rows + s * XROW + h * 4096;
const long long t0 = clock64();
int tries = 0;
while (true) {
if (lane == 0) {
mbar_expect(&S.abar, 4096);
tma_load(dst, inter + (size_t)(r0 + g) * (D / 2) + h * 1024, 4096, &S.abar);
}
mbar_wait(&S.abar, aph);
aph ^= 1;
bool bad = false;
#pragma unroll
for (int i = 0; i < 8; i++) {
const uint4 v = *reinterpret_cast<const uint4*>(dst + (lane * 8 + i) * 16);
bad |= (v.x == SENT) | (v.y == SENT) | (v.z == SENT) | (v.w == SENT);
}
if (!__any_sync(0xffffffffu, bad)) break;
if (wd_fire(t0, 3, ai, tries)) break;
tries++;
__nanosleep(R4_RSLEEP);
}
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfill[s * 2 + h]);
}
}
k0 += ne;
}
}
template <bool ONE>
__global__ void __launch_bounds__(THREADS, 1) moe_t1x4_kernel(Args a) {
extern __shared__ __align__(1024) uint8_t smem[];
asm volatile("griddepcontrol.launch_dependents;");
Smem& S = *reinterpret_cast<Smem*>(smem + OFF_SMEM);
Plan& pl = S.pl;
uint8_t* red = smem + OFF_RED;
float* tab = reinterpret_cast<float*>(smem + OFF_TAB);
float* yres = reinterpret_cast<float*>(smem + OFF_YRES);
uint8_t* rows = smem + OFF_ROWS;
uint8_t* ring = smem + OFF_RING;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int c = blockIdx.x;
if (tid == 0) {
for (int s = 0; s < NSLOT; s++) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCW); }
for (int b = 0; b < 8; b++) { mbar_init(&S.rfull[b], NCW); mbar_init(&S.rempty[b], 1); }
mbar_init(&S.xbar, 1); mbar_init(&S.abar, 1); mbar_init(&S.planbar, 1);
for (int s = 0; s < NROW; s++) { mbar_init(&S.rowfill[2 * s], 1); mbar_init(&S.rowfill[2 * s + 1], 1); mbar_init(&S.rowfree[s], NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
float pw[8];
int xoff[4];
#pragma unroll
for (int q = 0; q < 4; q++) xoff[q] = bperm(8 * tid + 2 * q) * 2;
if (warp < NCW) {
if (a.prenorm) {
const float4 p0 = __ldg(reinterpret_cast<const float4*>(a.prew) + 2 * tid);
const float4 p1 = __ldg(reinterpret_cast<const float4*>(a.prew) + 2 * tid + 1);
pw[0] = p0.x; pw[1] = p0.y; pw[2] = p0.z; pw[3] = p0.w; pw[4] = p1.x; pw[5] = p1.y; pw[6] = p1.z; pw[7] = p1.w;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) pw[i] = 1.f;
}
}
float cg13 = 0.f, cg2 = 0.f, cpen = 0.f;
if (warp == EPIW) {
cg13 = __ldg(a.gs13 + lane);
cg2 = __ldg(a.gs2 + lane);
cpen = c < D / 32 ? __ldg(a.pen + 32 * c + lane) : 0.f;
}
__syncthreads();
if (warp == EPIW) { pl.gs13[lane] = cg13; pl.gs2[lane] = cg2; pl.pen[lane] = cpen; }
const bool early = warp == WPROD && a.eflag != nullptr;
if (!early) asm volatile("griddepcontrol.wait;" ::: "memory");
const int T = a.T;
if (warp == WPROD) {
unsigned em;
if (early) {
const unsigned call = (unsigned)(ld_relaxed64(a.arrive) / gridDim.x);
unsigned m = 0u;
if (lane < T) {
const long long t0 = clock64();
while (true) {
const unsigned long long v = ld_acquire64(a.eflag + lane);
if ((unsigned)(v >> 32) == call) { m = (unsigned)v; break; }
__nanosleep(32);
if (wd_fire(t0, 5, lane, (long long)v)) break;
}
}
em = __reduce_or_sync(0xffffffffu, m);
} else {
em = expert_mask(a, lane);
}
int par = 0;
if (R4_DYN && lane == 0) par = (int)((ld_acquire64(a.arrive) / gridDim.x) & 1ull);
if (lane == 0) {
produce(a, S, ring, em, par);
}
__syncwarp();
mbar_wait(&S.planbar, 0);
{
uint4* nb = reinterpret_cast<uint4*>(a.inter + (size_t)(pl.par ^ 1) * IWORDS);
const uint4 s4 = make_uint4(SENT, SENT, SENT, SENT);
for (int i = c * 32 + lane; i < IWORDS / 4; i += gridDim.x * 32) nb[i] = s4;
if (c == 0 && lane == 0) a.arrive[2 + 128 * 32 + (pl.par ^ 1)] = 0ull;
}
} else if (warp < NCW) {
const unsigned em = expert_mask(a, lane);
uint32_t bx[32];
mbar_wait(&S.xbar, 0);
constexpr bool BSM1 = ONE && R4_CV2 && R4_BSM;
prep_x<ONE>(pl, a, rows, BSM1 ? rows + XROW : red, pw, xoff);
if constexpr (!BSM1) {
if constexpr (ONE && R4_CV2 && R4_CV3 && R4_CV4) { load_b_half_cp(bx, red, 0, warp, lane); load_b_half_cp(bx, red, 1, warp, lane); }
else
{
load_b_half(bx, red, 0, T, 0, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
load_b_half(bx, red, 0, T, 1, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
}
}
if constexpr (!ONE) bar_sync(1, NCW * 32);
__syncwarp();
if (lane == 0)
for (int s = 0; s < NROW; s++)
if (!BSM1 || s != 1) mbar_arrive(&S.rowfree[s]);
float* tbw = tab + warp * (R4_CV2 ? 4 * 96 : 256);
int q = 0, qt = 0;
unsigned long long* tlp = (tid == 0) ? a.tl : nullptr;
const int n13 = __popc(em) * 512;
const int nt13 = n13 > c ? (n13 - 1 - c) / gridDim.x + 1 : 0;
Prof pf;
static_assert(NSLOT == 8 && !R4_DYN, "consumer v2: 8 ring slots, static tiles");
CA ca;
{
const int g = lane >> 2;
ca.code = smem_u32(ring) + 2 * warp * GBB + 16 * lane;
ca.sc = smem_u32(ring) + 2 * warp * GBB + 512 + 2 * lane;
ca.tw = smem_u32(tbw) + 4 * (TROW * g + 4 * ((lane >> 1) & 1) + (lane & 1));
ca.tr = smem_u32(tbw) + 4 * TROW * g;
ca.fb = smem_u32(&S.full[0]);
ca.eb = smem_u32(&S.empty[0]);
ca.pred = (lane & 3) == 0;
ca.bcur = smem_u32(rows) + XROW + (warp * 4 + (lane & 3)) * 64;
ca.bpred = lane < 4;
ca.tq = lane & 3;
ca.sc4 = smem_u32(ring) + 2 * warp * GBB + 512 + 8 * g + 4 * ((lane & 3) >> 1) + (lane & 1);
ca.scw = smem_u32(ring) + 2 * warp * GBB + ((lane & 3) >> 1) * GBB + 512 + 8 * g + 4 * (lane & 1);
asm volatile("mov.u32 %0, %0;" : "+r"(ca.code)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.sc));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.tw)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.tr));
}
HA ha;
ha.red = smem_u32(red) + (warp * 8 + (lane >> 2)) * 16;
ha.rf = smem_u32(&S.rfull[0]);
ha.re = smem_u32(&S.rempty[0]);
PF pfx{a.inter, make_uint2(0u, 0u), make_uint2(0u, 0u), false};
#if T1X_W13P
if constexpr (ONE) consume_w13_p(ca, ha, bx, nt13, lane, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp, smem_u32(red));
#else
if constexpr (ONE) consume_w13_v3(ca, ha, bx, nt13, lane, tlp, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp);
#endif
else consume_w13_v2<ONE>(S, ca, red, bx, nt13, qt, warp, lane, tlp);
q = 2 * nt13;
long long* wfp = nullptr;
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[1]);
}
#if T1X_W2P
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
consume_w2_p(a, pl, ca, ha, bx, q, nt13, pfx, lane, warp, smem_u32(red));
} else
#else
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
const int nact = pl.nact;
const uint32_t* ib = a.inter + (size_t)pl.par * IWORDS;
uint2 pn0 = pfx.v0, pn1 = pfx.v1;
bool have = pfx.have;
for (int ai = 0; ai < nact; ai++) {
const uint32_t* row = ib + (size_t)pl.roff[ai] * (D / 2);
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
bool sr[4];
#pragma unroll
for (int i = 0; i < 4; i++) sr[i] = mbar_test_a(ca.fb + 8 * ((q + i) & (NSLOT - 1)), ((q + i) / NSLOT) & 1);
uint2 v0 = have ? pn0 : ld_inter_cp(row, 0, warp, lane);
v0 = poll_inter_cp(v0, row, 0, warp, lane);
set_b_cp(bx, v0, 0, lane);
w2stage_v2<ONE, 0>(ca, bx, acc0, q, lane, wfp, sr[0]);
w2stage_v2<ONE, 0>(ca, bx, acc1, q, lane, wfp, sr[1]);
uint2 v1 = have ? pn1 : ld_inter_cp(row, 1, warp, lane);
v1 = poll_inter_cp(v1, row, 1, warp, lane);
set_b_cp(bx, v1, 1, lane);
have = ai + 1 < nact;
if (have) {
const uint32_t* rn = ib + (size_t)pl.roff[ai + 1] * (D / 2);
pn0 = ld_inter_cp(rn, 0, warp, lane); pn1 = ld_inter_cp(rn, 1, warp, lane);
}
w2stage_v2<ONE, 1>(ca, bx, acc0, q, lane, wfp, sr[2]);
w2stage_v2<ONE, 1>(ca, bx, acc1, q, lane, wfp, sr[3]);
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc0[0] += __shfl_xor_sync(0xffffffffu, acc0[0], o); acc0[2] += __shfl_xor_sync(0xffffffffu, acc0[2], o);
acc1[0] += __shfl_xor_sync(0xffffffffu, acc1[0], o); acc1[2] += __shfl_xor_sync(0xffffffffu, acc1[2], o);
}
hand_pair(ha, ((nt13 + 1) >> 1) + ai, make_float4(acc0[0], acc0[2], acc1[0], acc1[2]), lane);
}
} else
#endif
if (c < D / 32) {
mbar_wait(&S.planbar, 0);
const int nact = pl.nact;
int kc = 0;
for (int ai = 0; ai < nact; ai++) {
const int ne = pl.ne[ai];
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
bool rowr[2] = {false, false}, sr[4] = {false, false, false, false};
if constexpr (ONE && R4_CV4 && R4_ETEST) {
rowr[0] = mbar_test(&S.rowfill[(kc % NROW) * 2], (kc / NROW) & 1);
rowr[1] = mbar_test(&S.rowfill[(kc % NROW) * 2 + 1], (kc / NROW) & 1);
#pragma unroll
for (int i = 0; i < 4; i++) sr[i] = mbar_test_a(ca.fb + 8 * ((q + i) & (NSLOT - 1)), ((q + i) / NSLOT) & 1);
}
#pragma unroll
for (int h = 0; h < 2; h++) {
if (ONE && R4_CV4 && R4_ETEST) {
if (!rowr[h]) mbar_wait(&S.rowfill[(kc % NROW) * 2 + h], (kc / NROW) & 1);
} else
for (int g = 0; g < ne; g++) mbar_wait(&S.rowfill[((kc + g) % NROW) * 2 + h], ((kc + g) / NROW) & 1);
if constexpr (BSM1) {
ca.bcur = smem_u32(rows) + (kc % NROW) * XROW + (warp * 4 + (lane & 3)) * 64;
} else
{
if constexpr (ONE && R4_CV2 && R4_CV3 && R4_CV4) load_b_half_cp(bx, rows + (kc % NROW) * XROW, h, warp, lane);
else
load_b_half(bx, rows, kc, ne, h, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
if (h == 1) {
__syncwarp();
if (lane == 0)
for (int g = 0; g < ne; g++) mbar_arrive(&S.rowfree[(kc + g) % NROW]);
}
}
if (h == 0) {
w2stage_v2<ONE, 0>(ca, bx, acc0, q, lane, wfp, sr[0]);
w2stage_v2<ONE, 0>(ca, bx, acc1, q, lane, wfp, sr[1]);
} else {
w2stage_v2<ONE, 1>(ca, bx, acc0, q, lane, wfp, sr[2]);
if (!(ONE && R4_CV3)) hand_v2<ONE>(S, red, acc0, qt, warp, lane);
w2stage_v2<ONE, 1>(ca, bx, acc1, q, lane, wfp, sr[3]);
}
}
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[kc % NROW]);
}
kc += ne;
if constexpr (ONE) {
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc0[0] += __shfl_xor_sync(0xffffffffu, acc0[0], o); acc0[2] += __shfl_xor_sync(0xffffffffu, acc0[2], o);
acc1[0] += __shfl_xor_sync(0xffffffffu, acc1[0], o); acc1[2] += __shfl_xor_sync(0xffffffffu, acc1[2], o);
}
hand_pair(ha, ((nt13 + 1) >> 1) + ai, make_float4(acc0[0], acc0[2], acc1[0], acc1[2]), lane);
}
else hand_v2<ONE>(S, red, acc1, qt, warp, lane);
}
}
} else if (warp == APROD) {
if (lane == 0) {
mbar_expect(&S.xbar, T * D * 2);
for (int r = 0; r < T; r++) tma_load(rows + r * XROW, a.x + (size_t)r * D, D * 2, &S.xbar);
}
mbar_wait(&S.planbar, 0);
if (c < D / 32 && !(ONE && R4_CP && R4_POLL)) fetch_rows(a, S, rows);
} else if (warp == EPIW) {
plan_build(pl, a);
__syncwarp();
if (lane == 0) mbar_arrive(&S.planbar);
int npre = 0;
if constexpr (ONE) npre = epilogue_one3(a, S, red, yres);
else epilogue<ONE>(a, S, red, yres);
if constexpr (ONE) {
if (c < D / 32 && !R4_EXP_NOCOMB) combine_one3(a, pl, yres, lane, npre);
__syncwarp();
if (lane == 0) {
asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(a.arrive) : "memory");
}
}
} else if (!R4_NORST && warp == RSTW) {
mbar_wait(&S.planbar, 0);
uint4* nb = reinterpret_cast<uint4*>(a.inter + (size_t)(pl.par ^ 1) * IWORDS);
const uint4 s4 = make_uint4(SENT, SENT, SENT, SENT);
for (int i = c * 32 + lane; i < IWORDS / 4; i += gridDim.x * 32) nb[i] = s4;
if (c == 0 && lane == 0) a.arrive[2 + 128 * 32 + (pl.par ^ 1)] = 0ull;
}
if constexpr (ONE) return;
__syncthreads();
if (c < D / 32) {
const int nr = pl.nr;
const unsigned long long* part = a.arrive + 2;
for (int r = warp; r < nr; r += THREADS / 32) {
unsigned long long v[4];
bool ok[4];
#pragma unroll
for (int k = 0; k < 4; k++) { v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r); ok[k] = (unsigned)(v[k] >> 32) == pl.epoch; }
const long long t0 = clock64();
while (!(ok[0] && ok[1] && ok[2] && ok[3])) {
#pragma unroll
for (int k = 0; k < 4; k++)
if (!ok[k]) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
#pragma unroll
for (int k = 0; k < 4; k++) ok[k] = (unsigned)(v[k] >> 32) == pl.epoch;
if (wd_fire(t0, 4, r, lane)) break;
}
float sum = __uint_as_float((unsigned)v[0]) + __uint_as_float((unsigned)v[1]) +
__uint_as_float((unsigned)v[2]) + __uint_as_float((unsigned)v[3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
if (lane == 0) pl.tot[r] = rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
}
__syncthreads();
const int d0 = c * 32;
for (int it = tid; it < T * 32; it += THREADS) {
const int t = it >> 5, d = it & 31;
float acc = 0.f;
#pragma unroll
for (int s = 0; s < 8; s++) {
const int rr = pl.tokr[t][s];
if (rr >= 0) acc += pl.rw[rr] * pl.tot[rr] * yres[rr * 32 + d];
}
a.out[(size_t)t * D + d0 + d] = __float2bfloat16(acc);
}
}
if (tid == 0) asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(a.arrive) : "memory");
}
}
// ---- r11_bs1: bs1 (T == 1) variant of moe_t1x4, knobs: R4_IDE=1 R4_INFL0=4 R4_PEEL=1 R4_ROLLW=1
#undef R4_IDE
#define R4_IDE 1
#undef R4_INFL0
#define R4_INFL0 4
#undef R4_PEEL
#define R4_PEEL 1
#undef R4_ROLLW
#define R4_ROLLW 1
#undef R4_STAG
#define R4_STAG 600
#undef R4_INFL
#define R4_INFL 5
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace moet1x4v {
#ifndef R4_INFL
#define R4_INFL 3
#endif
#ifndef R4_NSLOT
#define R4_NSLOT 8
#endif
#ifndef R4_PFD
#define R4_PFD 0
#endif
#ifndef R4_EARLY
#define R4_EARLY 1
#endif
#ifndef R4_WARM
#define R4_WARM 0
#endif
#ifndef R4_INFL0
#define R4_INFL0 3
#endif
#ifndef R4_SKIPMATH
#define R4_SKIPMATH 0
#endif
#ifndef R4_EXP_NOCOMB
#define R4_EXP_NOCOMB 0
#endif
#ifndef R4_COMB4
#define R4_COMB4 0
#endif
#ifndef R4_DYN
#define R4_DYN 0
#endif
#ifndef R4_TL
#define R4_TL 0
#endif
#ifndef R4_NOLOAD
#define R4_NOLOAD 0
#endif
#ifndef R4_CV2
#define R4_CV2 1
#endif
#ifndef R4_NORST
#define R4_NORST 1
#endif
#ifndef R4_PIN
#define R4_PIN 1
#endif
#ifndef R4_HQ
#define R4_HQ 8
#endif
#ifndef R4_PRED
#define R4_PRED 0
#endif
#ifndef R4_ASLEEP
#define R4_ASLEEP 64
#endif
#ifndef R4_D2
#define R4_D2 1
#endif
#ifndef R4_CV3
#define R4_CV3 1
#endif
#ifndef R4_BSM
#define R4_BSM 0
#endif
#ifndef R4_CV4
#define R4_CV4 1
#endif
#ifndef R4_PCOMB
#define R4_PCOMB 0
#endif
#ifndef R4_INFL2
#define R4_INFL2 3
#endif
#ifndef R4_RSLEEP
#define R4_RSLEEP 256
#endif
#ifndef R4_PREPOLL
#define R4_PREPOLL 1
#endif
#ifndef R4_CAB
#define R4_CAB 1
#endif
#ifndef R4_POLL
#define R4_POLL 1
#endif
#ifndef R4_CP
#define R4_CP 1
#endif
#ifndef T1X_W2P
#define T1X_W2P 1
#endif
#ifndef T1X_W13P
#define T1X_W13P 1
#endif
#ifndef R4_ETEST
#define R4_ETEST 1
#endif
#ifndef R4_ABL
#define R4_ABL 0
#endif
#ifndef R4_DBG
#define R4_DBG 0
#endif
#ifndef R4_TLX
#define R4_TLX 0
#endif
#ifndef R4_KSLOW
#define R4_KSLOW 0
#endif
#ifndef R4_PFPOL
#define R4_PFPOL 0
#endif
#ifndef R4_IDE
#define R4_IDE 0
#endif
#ifndef R4_TSPL
#define R4_TSPL 1
#endif
#ifndef R4_ROLLW
#define R4_ROLLW 0
#endif
#ifndef R4_L2HIT
#define R4_L2HIT 0
#endif
#ifndef R4_PEEL
#define R4_PEEL 0
#endif
#ifndef R4_PEARLY
#define R4_PEARLY 0
#endif
#ifndef R4_TOP
#define R4_TOP 0
#endif
#ifndef R4_EPI2
#define R4_EPI2 0
#endif
#ifndef R4_CPAR
#define R4_CPAR 0
#endif
#ifndef R4_RANK
#define R4_RANK 0
#endif
#ifndef R4_CLQ
#define R4_CLQ 8
#endif
#ifndef R4_RFREE
#define R4_RFREE 1
#endif
#ifndef R4_STAG
#define R4_STAG 0
#endif
constexpr int NCW = 16;
constexpr int WPROD = 16, APROD = 17, EPIW = 18, RSTW = 19;
constexpr int THREADS = (R4_NORST ? 19 : 20) * 32;
constexpr int TILE = 36864, GBB = 576;
constexpr int STG = TILE / 2;
constexpr int NSLOT = R4_NSLOT;
constexpr int NE = 32, D = 4096, MAXT = 4, MAXR = MAXT * 8;
constexpr int NROW = 4;
template <bool ONE> __device__ __forceinline__ constexpr int hq() { return ONE ? R4_HQ : 2; }
static_assert(R4_HQ >= 2 && R4_HQ <= 8 && (R4_HQ & (R4_HQ - 1)) == 0, "hand-off depth");
constexpr int XROW = 8192 + 64;
constexpr int SMEM_TOTAL = 227 * 1024;
constexpr uint32_t SENT = 0x7FC07FC0u;
constexpr int IWORDS = MAXR * D / 2;
struct Args {
const unsigned long long* eflag;
const int* ids;
const int* local_start;
int T, prenorm;
const float* tw;
const __nv_bfloat16* x;
const uint8_t* w13;
const uint8_t* w2;
const float* gs13;
const float* gs2;
const float* pen;
const float* prew;
uint32_t* inter;
unsigned long long* arrive;
__nv_bfloat16* out;
unsigned long long* tl;
unsigned long long* ybuf;
};
struct Plan {
int nact, nr;
int act[NE];
int ne[NE], roff[NE + 1];
signed char rof[NE][MAXT];
signed char tokr[MAXT][8];
float rw[MAXR];
float tot[MAXR];
float red[NCW][MAXT];
float gs13[NE], gs2[NE], pen[32];
int epi_e;
int par;
unsigned epoch;
};
struct Smem {
uint64_t full[NSLOT], empty[NSLOT], fullh[NSLOT];
uint64_t rfull[8], rempty[8];
uint64_t xbar, abar, planbar;
uint64_t rowfill[NROW * 2], rowfree[NROW];
int tileu[16];
Plan pl;
};
constexpr int OFF_SMEM = 0;
constexpr int OFF_RED = 2048;
constexpr int OFF_TAB = OFF_RED + 2 * NCW * 32 * 16;
constexpr int TAB_BYTES = R4_CV2 ? NCW * 4 * 96 * 4 : NCW * 2 * 2 * 64 * 4;
constexpr int OFF_YRES = OFF_TAB + TAB_BYTES;
constexpr int OFF_ROWS = OFF_YRES + MAXR * 32 * 4;
constexpr int OFF_RING = (OFF_ROWS + NROW * XROW + 1023) & ~1023;
static_assert(sizeof(Smem) <= OFF_RED, "Smem header");
static_assert(OFF_RED + MAXT * XROW <= OFF_ROWS, "x scratch (red .. yres) holds MAXT converted rows");
static_assert(OFF_RING + NSLOT * STG <= SMEM_TOTAL, "shared memory");
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint64_t* b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(smem_u32(b)), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(smem_u32(b)), "r"(ph) : "memory");
return ok != 0;
}
constexpr long long WD = R4_DBG ? (1ll << 28) : (1ll << 32);
__device__ __forceinline__ bool wd_fire(long long t0, int site, long long x, long long y) {
if (clock64() - t0 <= WD) return false;
__trap();
return true;
}
__device__ __noinline__ void mbar_wait_slow(uint64_t* b, int ph) {
const long long t0 = clock64();
while (!mbar_try(b, ph))
if (wd_fire(t0, 1, (long long)smem_u32(b), ph)) return;
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int ph) { if (!mbar_try(b, ph)) mbar_wait_slow(b, ph); }
__device__ __forceinline__ void tma_load(void* dst, const void* src, int bytes, uint64_t* b) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t policy_evict_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void tma_load_ef(void* dst, const void* src, int bytes, uint64_t* b, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory"); }
__device__ __forceinline__ void prefetch_l2(const void* src, int bytes, uint64_t pol) {
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory"); }
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
unsigned long long v; asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_relaxed64(unsigned long long* p, unsigned long long v) {
asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ void st_relaxed32(uint32_t* p, uint32_t v) {
asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_relaxed64(const unsigned long long* p) {
unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ld_relaxed_v4(const void* p) {
uint4 v; asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v; }
__device__ __forceinline__ void ld_relaxed_v2(const unsigned long long* p, unsigned long long& x, unsigned long long& y) {
asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];" : "=l"(x), "=l"(y) : "l"(p) : "memory"); }
__device__ __forceinline__ int ld_cg_i(const int* p) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TLS(i) do { } while (0)
#if R4_TLX
#define TLX(p, k) do { if (p) (p)[k] = gtime(); } while (0)
#define TLC(p, k) do { if (p) (p)[k] = (unsigned long long)clock64(); } while (0)
#else
#define TLX(p, k) do { } while (0)
#define TLC(p, k) do { } while (0)
#endif
#define TLP(p, i) do { } while (0)
__device__ __forceinline__ void mma0(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f)); }
__device__ __forceinline__ void dq(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
const uint32_t M = 0x81C081C0u;
r0 = w & M;
r1 = (w << 3) & M;
r2 = (w << 6) & M;
r3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & M;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
__nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ int bperm(int k) {
const int G = k >> 6, kk = k & 63, j = kk >> 4, t = (kk >> 2) & 3, b = (kk >> 1) & 1, e2 = k & 1;
const int h = G >> 5, w = (G & 31) >> 1, gb = G & 1;
const int reg = (gb * 4 + j) * 2 + b;
return h * 2048 + ((w * 4 + t) * 16 + reg) * 2 + e2;
}
__device__ __forceinline__ unsigned expert_mask(const Args& a, int lane) {
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < a.T * 8;
const int id = ok ? ld_cg_i(a.ids + lane) : 0;
const int le = (id - ls) & 255;
return __reduce_or_sync(0xffffffffu, (ok && le < NE) ? (1u << le) : 0u);
}
__device__ void plan_build(Plan& pl, const Args& a) {
const int lane = threadIdx.x & 31, T = a.T;
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < T * 8;
const int id = ok ? ld_cg_i(a.ids + lane) : 0;
const float w = ok ? ld_cg_f(a.tw + lane) : 0.f;
unsigned long long arr0 = 0;
if (lane == 0) arr0 = ld_acquire64(a.arrive);
const int le = (id - ls) & 255;
const bool loc = ok && le < NE;
const int t = lane >> 3;
unsigned tm = 0;
#pragma unroll 1
for (int i = 0; i < MAXT * 8; i++) {
const int lei = __shfl_sync(0xffffffffu, loc ? le : -1, i);
if (lei == lane) tm |= 1u << (i >> 3);
}
const unsigned act = __ballot_sync(0xffffffffu, tm != 0);
const int ai = __popc(act & ((1u << lane) - 1));
const int n = __popc(tm);
int incl = n;
#pragma unroll 1
for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
if (tm) {
pl.act[ai] = lane; pl.ne[ai] = n; pl.roff[ai] = incl - n;
int r = incl - n;
#pragma unroll 1
for (int tt = 0; tt < MAXT; tt++) {
if ((tm >> tt) & 1) pl.rof[ai][tt] = (signed char)(r++);
else pl.rof[ai][tt] = -1;
}
}
const int nact = __popc(act), nr = __shfl_sync(0xffffffffu, incl, 31);
__syncwarp();
{
float ws = w;
if (__builtin_expect(__popc(__ballot_sync(0xffffffffu, loc)) != nr, 0)) {   // a token lists one local expert in several slots: row weight = their sum
ws = 0.f;
#pragma unroll 1
for (int j = 0; j < 8; j++) {
const int lj = __shfl_sync(0xffffffffu, loc ? le : -1, (t << 3) | j);
const float wj = __shfl_sync(0xffffffffu, w, (t << 3) | j);
if (loc && lj == le) ws += wj;
}
}
if (loc) {
const int aj = __popc(act & ((1u << le) - 1));
pl.rw[pl.rof[aj][t]] = ws;
}
}
{
const int tt = lane >> 3, s = lane & 7;
int found = -1, cntr = 0;
for (int k = 0; k < nact; k++) {
const int r = pl.rof[k][tt];
if (tt < T && r >= 0) { if (cntr == s) found = r; cntr++; }
}
pl.tokr[tt][s] = (signed char)found;
}
if (lane == 0) {
pl.nact = nact; pl.nr = nr; pl.roff[nact] = nr;
const unsigned long long G = gridDim.x;
pl.par = (int)((arr0 / G) & 1ull);
pl.epoch = (unsigned)(arr0 / G) + 1u;
pl.epi_e = 0;
}
__syncwarp();
}
#if R4_PFD
__device__ __forceinline__ int pf_nth(unsigned m, int n) {
#pragma unroll 1
for (int i = 0; i < n; i++) m &= m - 1;
return __ffs(m) - 1;
}
__device__ __forceinline__ const uint8_t* pf_src(const Args& a, unsigned em, int c, int G, int nt13, int k) {
if (k < 2 * nt13) {
const int u = c + (k >> 1) * G;
return a.w13 + ((size_t)pf_nth(em, u >> 9) * 512 + (u & 511)) * TILE + (k & 1) * STG;
}
const int k2 = k - 2 * nt13, j = k2 & 3;
return a.w2 + ((size_t)pf_nth(em, k2 >> 2) * 256 + 2 * c) * TILE + ((j & 1) ? TILE : 0) + ((j & 2) ? STG : 0);
}
#endif
__device__ void produce(const Args& a, Smem& S, uint8_t* ring, unsigned em, int par, int qtop = 0) {
const int c = blockIdx.x, G = gridDim.x, nact = __popc(em);
const int n13 = nact * 512;
const uint64_t pol = policy_evict_first();
int q = 0;
#if R4_TLX
unsigned long long* tlb = a.tl ? a.tl + (size_t)c * 128 : nullptr;
#endif
#if R4_PFD
const int pnt13 = n13 > c ? (n13 - 1 - c) / G + 1 : 0;
const int pnst = 2 * pnt13 + (c < D / 32 ? 4 * nact : 0);
#if R4_PFPOL == 1
const uint64_t ppol = policy_evict_first();
#elif R4_PFPOL == 2
const uint64_t ppol = policy_evict_last();
#endif
#endif
auto issue = [&](const uint8_t* src, int infl = R4_INFL) {
const int slot = q % NSLOT, k = q / NSLOT;
if (k > 0) mbar_wait(&S.empty[slot], (k - 1) & 1);
if (q >= infl) mbar_wait(&S.fullh[(q - infl) % NSLOT], ((q - infl) / NSLOT) & 1);
else if (q >= R4_INFL0) mbar_wait(&S.fullh[0], 0);
#if R4_TLX
if (q == R4_INFL0) TLX(tlb, 5);
#endif
#if R4_L2HIT
src = a.w13 + (size_t)c * TILE + (q & 1) * STG;
#endif
static_assert(R4_TSPL == 1, "tsplit");
#if R4_TSPL > 1
mbar_expect(&S.full[slot], STG);
#pragma unroll
for (int h = 0; h < R4_TSPL; h++)
tma_load_ef(ring + (size_t)slot * STG + h * (STG / R4_TSPL), src + h * (STG / R4_TSPL), STG / R4_TSPL, &S.full[slot], pol);
#else
mbar_expect(&S.full[slot], STG / 2);
mbar_expect(&S.fullh[slot], STG / 2);
tma_load_ef(ring + (size_t)slot * STG, src, STG / 2, &S.full[slot], pol);
tma_load_ef(ring + (size_t)slot * STG + STG / 2, src + STG / 2, STG / 2, &S.fullh[slot], pol);
#endif
#if R4_TLX
if (q == 0) TLX(tlb, 4);
#endif
#if R4_PFD
if (q >= R4_INFL0) {
#pragma unroll 1
for (int k2 = (q == R4_INFL0 ? q + R4_INFL : q + R4_PFD); k2 <= q + R4_PFD && k2 < pnst; k2++) {
#if R4_PFPOL
prefetch_l2(pf_src(a, em, c, G, pnt13, k2), STG, ppol);
#else
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pf_src(a, em, c, G, pnt13, k2)), "r"(STG) : "memory");
#endif
}
}
#endif
q++;
};
unsigned rem = em;
int cur = 0, e = __ffs(rem) - 1;
#if R4_TOP
int pskip = qtop;
q = qtop;
#elif R4_PEEL
int pskip = 0;
if (R4_RANK ? (n13 / G) > 0 : c < n13) {
const uint8_t* p0 = a.w13 + ((size_t)e * 512 + c) * TILE;
mbar_expect(&S.full[0], STG / 2);
mbar_expect(&S.fullh[0], STG / 2);
tma_load_ef(ring, p0, STG / 2, &S.full[0], pol);
tma_load_ef(ring + STG / 2, p0 + STG / 2, STG / 2, &S.fullh[0], pol);
#if R4_TLX
TLX(tlb, 4);
#endif
q = 1; pskip = 1;
#if R4_STAG
{ const long long ts_ = clock64(); while (clock64() - ts_ < (long long)R4_STAG) { } }
#endif
if (R4_INFL0 > 1) {
mbar_expect(&S.full[1], STG / 2);
mbar_expect(&S.fullh[1], STG / 2);
tma_load_ef(ring + STG, p0 + STG, STG / 2, &S.full[1], pol);
tma_load_ef(ring + STG + STG / 2, p0 + STG + STG / 2, STG / 2, &S.fullh[1], pol);
q = 2; pskip = 2;
}
if (R4_INFL0 > 2 && (R4_RANK ? (n13 / G) > 1 : c + G < n13) && ((c + G) >> 9) == 0) {
mbar_expect(&S.full[2], STG / 2);
mbar_expect(&S.fullh[2], STG / 2);
tma_load_ef(ring + 2 * STG, (a.w13 + ((size_t)e * 512 + c + G) * TILE), STG / 2, &S.full[2], pol);
tma_load_ef(ring + 2 * STG + STG / 2, (a.w13 + ((size_t)e * 512 + c + G) * TILE) + STG / 2, STG / 2, &S.fullh[2], pol);
q = 3; pskip = 3;
}
}
#endif
#if R4_RANK
const int nsta = n13 / G, nE = n13 - nsta * G;
const int nfree = G > D / 32 ? G - D / 32 : 0;
const int nF = min(R4_RFREE * nfree, nE);
const bool w2c = c < D / 32;
const bool needc = w2c && nE > nF;
const int cq = max(R4_INFL0, min(R4_CLQ, 2 * nsta - 2));
unsigned long long rk = 0ull;
bool claimed = false;
for (int k = 0; k < nsta; k++) {
const int u = c + k * G;
const int ai = u >> 9;
#pragma unroll 1
while (cur < ai) { rem &= rem - 1; e = __ffs(rem) - 1; cur++; }
const uint8_t* src = a.w13 + ((size_t)e * 512 + (u & 511)) * TILE;
if (pskip > 0) pskip--; else issue(src);
if (pskip > 0) pskip--; else issue(src + STG);
if (needc && !claimed && q >= cq) {
mbar_wait(&S.planbar, 0);
rk = atomicAdd(a.arrive + 2 + 128 * 32 + S.pl.par, 1ull);
claimed = true;
#if R4_TLX
TLX(tlb, 123);
#endif
}
}
int xs0 = -1, xs1 = -1;
if (!w2c) {
const int i0 = c - D / 32, i1 = c - D / 32 + nfree;
if (i0 < nF) xs0 = i0;
if (R4_RFREE > 1 && i1 < nF) xs1 = i1;
} else if (needc) {
if (!claimed) { mbar_wait(&S.planbar, 0); rk = atomicAdd(a.arrive + 2 + 128 * 32 + S.pl.par, 1ull); }
const int i0 = nF + (int)rk;
if (i0 < nE) xs0 = i0;
#if R4_TLX
TLX(tlb, 124);
tlb ? (void)(tlb[125] = rk + 1ull) : (void)0;
#endif
}
const int nx = (xs0 >= 0) + (xs1 >= 0);
if (xs0 >= 0) *reinterpret_cast<volatile int*>(&S.tileu[2]) = nsta * G + xs0;
if (xs1 >= 0) *reinterpret_cast<volatile int*>(&S.tileu[3]) = nsta * G + xs1;
__threadfence_block();
*reinterpret_cast<volatile int*>(&S.tileu[14]) = nsta + nx;
__threadfence_block();
*reinterpret_cast<volatile int*>(&S.tileu[15]) = 1;
for (int k2 = 0; k2 < nx; k2++) {
const int u = nsta * G + (k2 ? xs1 : xs0);
const int ai = u >> 9;
#pragma unroll 1
while (cur < ai) { rem &= rem - 1; e = __ffs(rem) - 1; cur++; }
const uint8_t* src = a.w13 + ((size_t)e * 512 + (u & 511)) * TILE;
issue(src);
issue(src + STG);
}
#else
for (int u = c; u < n13; u += G) {
const int ai = u >> 9;
#if R4_ROLLW
#pragma unroll 1
#endif
while (cur < ai) { rem &= rem - 1; e = __ffs(rem) - 1; cur++; }
const uint8_t* src = a.w13 + ((size_t)e * 512 + (u & 511)) * TILE;
#if R4_PEEL || R4_TOP
if (pskip > 0) pskip--; else
#endif
issue(src);
#if R4_PEEL || R4_TOP
if (pskip > 0) pskip--; else
#endif
issue(src + STG);
}
#endif
#if R4_TLX
TLX(tlb, 113);
#endif
if (c < D / 32) {
for (unsigned r2 = em; r2; r2 &= r2 - 1) {
const int e2 = __ffs(r2) - 1;
const uint8_t* src = a.w2 + ((size_t)e2 * 256 + 2 * c) * TILE;
issue(src, R4_INFL2);
#if R4_TLX
if (r2 == em) TLX(tlb, 112);
#endif
issue(src + TILE, R4_INFL2);
issue(src + STG, R4_INFL2);
issue(src + TILE + STG, R4_INFL2);
}
}
#if R4_TLX
TLX(tlb, 6);
#endif
}
#if R4_RANK
__device__ __noinline__ int rank_count(const Smem& S) {
const long long t0 = clock64();
while (__shfl_sync(0xffffffffu, *reinterpret_cast<const volatile int*>(&S.tileu[15]), 0) == 0) {
__nanosleep(32);
if (wd_fire(t0, 11, 0, 0)) break;
}
__threadfence_block();
return __shfl_sync(0xffffffffu, *reinterpret_cast<const volatile int*>(&S.tileu[14]), 0);
}
__device__ __forceinline__ int rank_tile(const Smem& S, int i) {
return __shfl_sync(0xffffffffu, *reinterpret_cast<const volatile int*>(&S.tileu[2 + i]), 0); }
#endif
struct Prof { long long wait = 0, math = 0, hand = 0; };
__device__ __forceinline__ void load_b_half(uint32_t (&bx)[32], const uint8_t* rows, int s0, int nrows, int h, int warp, int lane,
bool rep = false) {
const int g = rep ? 0 : lane >> 2, t = lane & 3;
if (g < nrows) {
const uint4* p = reinterpret_cast<const uint4*>(rows + ((s0 + g) % NROW) * XROW + h * 4096 + (warp * 4 + t) * 64);
#pragma unroll
for (int i = 0; i < 4; i++) { const uint4 v = p[i]; bx[16 * h + 4 * i] = v.x; bx[16 * h + 4 * i + 1] = v.y; bx[16 * h + 4 * i + 2] = v.z; bx[16 * h + 4 * i + 3] = v.w; }
} else {
#pragma unroll
for (int i = 0; i < 16; i++) bx[16 * h + i] = 0u;
}
}
__device__ __forceinline__ uint4 lds_v4(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
return v;
}
__device__ __forceinline__ float4 lds_f4_pred(uint32_t a, uint32_t p) {
float4 v;
asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %4, 0;\n@q ld.shared.v4.f32 {%0,%1,%2,%3}, [%5];\n}"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(p), "r"(a));
return v;
}
__device__ __forceinline__ uint4 lds_v4_pred(uint32_t a, uint32_t p) {
uint4 v;
asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %4, 0;\n@q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(p), "r"(a));
return v;
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t opq(uint32_t v) { uint32_t r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(v)); return r; }
__device__ __forceinline__ float scale_f(uint32_t x, uint32_t c30) {
uint32_t r; asm("lop3.b32 %0, %1, 0x0FF00000, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(c30)); return __uint_as_float(r); }
__device__ __forceinline__ void mma_acc(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) {
uint32_t v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v)); }
__device__ __forceinline__ uint32_t sc_f32(uint32_t y) {
uint32_t d; asm("mad.lo.u32 %0, %1, 1048576, 805306368;" : "=r"(d) : "r"(y)); return d; }
__device__ __forceinline__ void warp_sync() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }
__device__ __forceinline__ bool mbar_try_a(uint32_t b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ bool mbar_test_a(uint32_t b, int ph) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __noinline__ void mbar_wait_slow_a(uint32_t b, int ph) {
const long long t0 = clock64();
while (!mbar_try_a(b, ph))
if (wd_fire(t0, 8, (long long)b, ph)) return;
}
__device__ __forceinline__ void mbar_wait_a(uint32_t b, int ph) { if (!mbar_try_a(b, ph)) mbar_wait_slow_a(b, ph); }
constexpr int TROW = 12;
constexpr int TGB = 8 * TROW;
struct CA {
uint32_t code;
uint32_t sc;
uint32_t tw;
uint32_t tr;
uint32_t fb, eb;
uint32_t pred;
uint32_t bcur;
uint32_t bpred;
uint32_t sc4;
uint32_t tq;
uint32_t scw;
};
template <bool ONE, int H>
__device__ __forceinline__ void stage_v2(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float (&acc)[4]) {
const uint32_t c = ca.code + so, sa = ca.sc + so;
uint4 A[2];
uint32_t y[2][2];
A[0] = lds_v4(c);
if (!(R4_ABL & 1)) { y[0][0] = lds_u8(sa); y[0][1] = lds_u8(sa + 1); y[1][0] = lds_u8(sa + GBB); y[1][1] = lds_u8(sa + GBB + 1); }
A[1] = lds_v4(c + GBB);
uint32_t bb[16];
if constexpr (ONE && R4_BSM) {
#pragma unroll
for (int i = 0; i < 4; i++) {
const uint4 v = lds_v4(ca.bcur + H * 4096 + 16 * i);
bb[4 * i] = v.x; bb[4 * i + 1] = v.y; bb[4 * i + 2] = v.z; bb[4 * i + 3] = v.w;
}
} else {
#pragma unroll
for (int i = 0; i < 16; i++) bb[i] = bx[16 * H + i];
}
const uint32_t tw = ca.tw + H * 2 * TGB * 4, tr = ca.tr + H * 2 * TGB * 4;
if (!(R4_ABL & 1)) {
#pragma unroll
for (int gb = 0; gb < 2; gb++) {
sts_u32(tw + gb * TGB * 4, sc_f32(y[gb][0]));
sts_u32(tw + gb * TGB * 4 + 8, sc_f32(y[gb][1]));
}
warp_sync();
}
#pragma unroll
for (int gb = 0; gb < 2; gb++) {
float4 S0 = make_float4(1.f, 1.f, 1.f, 1.f), S1 = S0;
if (!(R4_ABL & 1)) {
if (ONE && R4_PRED) {
S0 = lds_f4_pred(tr + gb * TGB * 4, ca.pred); S1 = lds_f4_pred(tr + gb * TGB * 4 + 16, ca.pred);
} else {
S0 = lds_f4(tr + gb * TGB * 4); S1 = lds_f4(tr + gb * TGB * 4 + 16);
}
}
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint32_t w = j == 0 ? A[gb].x : j == 1 ? A[gb].y : j == 2 ? A[gb].z : A[gb].w;
const float slo = j == 0 ? S0.x : j == 1 ? S0.z : j == 2 ? S1.x : S1.z;
const float shi = j == 0 ? S0.y : j == 1 ? S0.w : j == 2 ? S1.y : S1.w;
uint32_t q0, q1, q2, q3;
if (R4_ABL & 2) { q0 = w; q1 = w; q2 = w; q3 = w; }
else dq(w, q0, q1, q2, q3);
const int reg = (gb * 4 + j) * 2;
float d[4];
mma0(d, q0, q1, q2, q3, bb[reg], bb[reg + 1]);
acc[0] = fmaf(slo, d[0], acc[0]);
acc[2] = fmaf(shi, d[2], acc[2]);
if (!ONE) { acc[1] = fmaf(slo, d[1], acc[1]); acc[3] = fmaf(shi, d[3], acc[3]); }
}
}
}
#ifndef M8_NODQ
#define M8_NODQ 0
#endif
#if M8_NODQ
#define M8_DQ(w, a, b, c, d) do { a = (w); b = (w); c = (w); d = (w); } while (0)
#else
#define M8_DQ(w, a, b, c, d) dq(w, a, b, c, d)
#endif
template <int H>
__device__ __forceinline__ void stage_cp(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {
const uint32_t c = ca.code + so;
const uint4 A0 = lds_v4(c);
const uint32_t sw = lds_u32(ca.scw + so);
const uint4 A1 = lds_v4(c + GBB);
float de[4] = {0.f, 0.f, 0.f, 0.f}, dd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int J = 0; J < 8; J++) {
const uint4& A = J < 4 ? A0 : A1;
const int j = J & 3;
const uint32_t w = j == 0 ? A.x : j == 1 ? A.y : j == 2 ? A.z : A.w;
uint32_t q0, q1, q2, q3;
M8_DQ(w, q0, q1, q2, q3);
float (&dc)[4] = (J & 1) ? dd : de;
mma_acc(dc, q0, q1, q2, q3, bx[16 * H + 2 * J], bx[16 * H + 2 * J + 1]);
}
const uint32_t c30 = opq(0x30000000u);
const float s0 = scale_f(sw << 20, c30), s1 = scale_f(sw << 12, c30), s2 = scale_f(sw << 4, c30), s3 = scale_f(sw >> 4, c30);
acc0 = fmaf(s1, dd[1], fmaf(s0, de[0], acc0));
acc2 = fmaf(s3, dd[3], fmaf(s2, de[2], acc2));
}
__device__ __forceinline__ void load_b_half_cp(uint32_t (&bx)[32], const uint8_t* slot, int h, int warp, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint2 v = *reinterpret_cast<const uint2*>(slot + h * 4096 + (warp * 4 + t) * 64 + 8 * g);
#pragma unroll
for (int J = 0; J < 8; J++) { bx[16 * h + 2 * J] = opq(J == g ? v.x : 0u); bx[16 * h + 2 * J + 1] = opq(J == g ? v.y : 0u); }
}
template <int H>
__device__ __forceinline__ void stage_t1(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {
stage_cp<H>(ca, so, bx, acc0, acc2);
}
__device__ __forceinline__ uint2 ld_inter_cp(const uint32_t* row, int h, int warp, int lane) {
const uint32_t* p = row + h * 1024 + (warp * 4 + (lane & 3)) * 16 + 2 * (lane >> 2);
uint2 v;
asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ bool cp_ready(uint2 v) { return __all_sync(0xffffffffu, v.x != SENT && v.y != SENT); }
__device__ __forceinline__ uint2 poll_inter_cp(uint2 v, const uint32_t* row, int h, int warp, int lane) {
if (cp_ready(v)) return v;
const long long t0 = clock64();
while (true) {
v = ld_inter_cp(row, h, warp, lane);
if (cp_ready(v)) return v;
if (wd_fire(t0, 9, h, lane)) return v;
}
}
__device__ __forceinline__ void set_b_cp(uint32_t (&bx)[32], uint2 v, int h, int lane) {
const int g = lane >> 2;
#pragma unroll
for (int J = 0; J < 8; J++) { bx[16 * h + 2 * J] = opq(J == g ? v.x : 0u); bx[16 * h + 2 * J + 1] = opq(J == g ? v.y : 0u); }
}
template <bool ONE>
__device__ __forceinline__ void hand_v2(Smem& S, uint8_t* red, const float (&acc)[4], int& qt, int warp, int lane) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
if (qt >= HQ && !mbar_test(&S.rempty[b], ((qt / HQ) - 1) & 1)) mbar_wait(&S.rempty[b], ((qt / HQ) - 1) & 1);
float4* rb = reinterpret_cast<float4*>(red) + (b * NCW + warp) * 32;
if (ONE) {
if ((lane & 3) == 0) reinterpret_cast<float2*>(red)[(b * NCW + warp) * 8 + (lane >> 2)] = make_float2(acc[0], acc[2]);
} else {
rb[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
__syncwarp();
if (lane == 0) mbar_arrive(&S.rfull[b]);
qt++;
}
template <bool ONE>
__device__ __forceinline__ void consume_w13_v2(Smem& S, const CA& ca, uint8_t* red, const uint32_t (&bx)[32], int ntiles,
int& qt, int warp, int lane, unsigned long long* tlp) {
bool rdy = false;
int k = 0, ph = 0;
for (int i = 0; i < ntiles; i++) {
float acc[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t so = (uint32_t)k * (2 * STG), f0 = ca.fb + 16 * k, e0 = ca.eb + 16 * k;
if (!rdy) mbar_wait_a(f0, ph);
rdy = mbar_test_a(f0 + 8, ph);
if (!R4_SKIPMATH) stage_v2<ONE, 0>(ca, so, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(e0);
if (!rdy) mbar_wait_a(f0 + 8, ph);
const int k1 = (k + 1) & 3, ph1 = ph ^ (k == 3 ? 1 : 0);
rdy = mbar_test_a(ca.fb + 16 * k1, ph1);
if (!R4_SKIPMATH) stage_v2<ONE, 1>(ca, so + STG, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(e0 + 8);
hand_v2<ONE>(S, red, acc, qt, warp, lane);
k = k1; ph = ph1;
}
}
template <bool ONE, int H>
__device__ __forceinline__ void w2stage_v2(const CA& ca, const uint32_t (&bx)[32], float (&acc)[4], int& q, int lane,
long long* wacc = nullptr, bool ready = false) {
const int slot = q & (NSLOT - 1), ph = (q / NSLOT) & 1;
if (!ready) mbar_wait_a(ca.fb + 8 * slot, ph);
if constexpr (ONE) { if (!R4_SKIPMATH) stage_t1<H>(ca, (uint32_t)slot * STG, bx, acc[0], acc[2]); }
else
if (!R4_SKIPMATH) stage_v2<ONE, H>(ca, (uint32_t)slot * STG, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(ca.eb + 8 * slot);
q++;
}
static_assert(!R4_COMB4, "consumer v3 has no combiner-CTA path");
static_assert(!(R4_CV4 && R4_BSM), "R4_CV4 needs the B registers");
__device__ __forceinline__ void sts_v4f(uint32_t a, float4 v) {
asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); }
struct HA { uint32_t red, rf, re; };
__device__ __forceinline__ void hand_pair(const HA& ha, int qp, float4 v, int lane) {
constexpr int HQ = R4_HQ;
const int b = qp & (HQ - 1);
if (qp >= HQ && !mbar_test_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1)) mbar_wait_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1);
if ((lane & 3) == 0) sts_v4f(ha.red + b * (NCW * 8 * 16), v);
warp_sync();
if (lane == 0) mbar_arrive_a(ha.rf + 8 * b);
}
struct PF { const uint32_t* row0; uint2 v0, v1; bool have; };
__device__ __forceinline__ void consume_w13_v3(const CA& ca, const HA& ha, const uint32_t (&bx)[32], int ntiles, int lane,
unsigned long long* tlp, PF& pf, bool use_pf, uint64_t* planbar,
const unsigned* parp, int warp) {
float p0 = 0.f, p2 = 0.f;
bool r0 = false;
for (int i = 0; i < ntiles; i++) {
const int k = i & 3, ph = (i >> 2) & 1;
const uint32_t so = (uint32_t)k * (2 * STG), f0 = ca.fb + 16 * k, e0 = ca.eb + 16 * k;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
if (use_pf && i == ntiles - 1 && mbar_test(planbar, 0)) {
pf.row0 = pf.row0 + (size_t)(*reinterpret_cast<const volatile unsigned*>(parp)) * IWORDS;
pf.v0 = ld_inter_cp(pf.row0, 0, warp, lane); pf.v1 = ld_inter_cp(pf.row0, 1, warp, lane); pf.have = true;
}
if (!(R4_ETEST && R4_CV4 && r0)) mbar_wait_a(f0, ph);
const bool r1 = R4_ETEST && mbar_test_a(f0 + 8, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, acc[0], acc[2]);
if (!r1) mbar_wait_a(f0 + 8, ph);
{
const int k1 = (k + 1) & 3, ph1 = ph ^ (k == 3 ? 1 : 0);
r0 = R4_ETEST && i + 1 < ntiles && mbar_test_a(ca.fb + 16 * k1, ph1);
}
if (!R4_SKIPMATH) stage_t1<1>(ca, so + STG, bx, acc[0], acc[2]);
warp_sync();
if (lane == 0) { mbar_arrive_a(e0); mbar_arrive_a(e0 + 8); }
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], o); acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], o);
}
if (i & 1) hand_pair(ha, i >> 1, make_float4(p0, p2, acc[0], acc[2]), lane);
else if (i == ntiles - 1) hand_pair(ha, i >> 1, make_float4(acc[0], acc[2], 0.f, 0.f), lane);
else { p0 = acc[0]; p2 = acc[2]; }
}
}
static_assert(!T1X_W13P || (R4_ETEST && R4_CV4 && !R4_DYN), "T1X_W13P assumes the early-test protocol and static tiles");
__device__ __forceinline__ void hand_pair_t(const HA& ha, uint32_t adr, int qp, float v, int lane) {
constexpr int HQ = R4_HQ;
const int b = qp & (HQ - 1);
if (qp >= HQ && !mbar_test_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1)) mbar_wait_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1);
asm volatile("st.shared.f32 [%0], %1;" :: "r"(adr + b * (NCW * 8 * 16)), "f"(v));
warp_sync();
if (lane == 0) mbar_arrive_a(ha.rf + 8 * b);
}
__device__ __forceinline__ int consume_w13_p(const CA& ca, const HA& ha, const uint32_t (&bx)[32], int ntiles, int lane,
PF& pf, bool use_pf, uint64_t* planbar, const unsigned* parp, int warp,
uint32_t redb, unsigned long long* tls = nullptr, const Smem* Sr = nullptr) {
bool r0 = false;
#if R4_RANK
bool known = false;
#endif
auto prefetch = [&]() {
if (mbar_test(planbar, 0)) {
pf.row0 = pf.row0 + (size_t)(*reinterpret_cast<const volatile unsigned*>(parp)) * IWORDS;
pf.v0 = ld_inter_cp(pf.row0, 0, warp, lane); pf.v1 = ld_inter_cp(pf.row0, 1, warp, lane); pf.have = true;
}
};
for (int p = 0; 2 * p < ntiles; p++) {
#if R4_RANK
if (!known && 2 * p + 2 >= ntiles) { ntiles = rank_count(*Sr); known = true; if (2 * p >= ntiles) break; }
#endif
const int hb = p & 1, ph = (p >> 1) & 1;
const uint32_t so = (uint32_t)hb * (4 * STG), fa = ca.fb + 32 * hb, ea = ca.eb + 32 * hb;
float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;
{
if (2 * p + 2 >= ntiles && 2 * p + 1 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa, ph);
#if R4_TLX
if (p == 0) TLX(tls, 31);
TLX(tls, 32 + 4 * p);
#endif
const bool r1 = mbar_test_a(fa + 8, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(ea);
if (!r1) mbar_wait_a(fa + 8, ph);
#if R4_TLX
TLX(tls, 33 + 4 * p);
#endif
r0 = 2 * p + 1 < ntiles && mbar_test_a(fa + 16, ph);
if (!R4_SKIPMATH) stage_t1<1>(ca, so + STG, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(ea + 8);
}
if (2 * p + 1 < ntiles) {
if (2 * p + 2 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa + 16, ph);
#if R4_TLX
TLX(tls, 34 + 4 * p);
#endif
const bool r1 = mbar_test_a(fa + 24, ph);
if (!R4_SKIPMATH) stage_t1<0>(ca, so + 2 * STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(ea + 16);
if (!r1) mbar_wait_a(fa + 24, ph);
#if R4_TLX
TLX(tls, 35 + 4 * p);
#endif
r0 = 2 * p + 2 < ntiles && mbar_test_a(ca.fb + 32 * (hb ^ 1), ph ^ hb);
if (!R4_SKIPMATH) stage_t1<1>(ca, so + 3 * STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(ea + 24);
}
const uint32_t tx = threadIdx.x;
const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;
const float k0 = o1 ? a2 : a0, k1 = o1 ? b2 : b0, s0 = o1 ? a0 : a2, s1 = o1 ? b0 : b2;
const float u0 = k0 + __shfl_xor_sync(0xffffffffu, s0, 1), u1 = k1 + __shfl_xor_sync(0xffffffffu, s1, 1);
const float k = o2 ? u1 : u0, s = o2 ? u0 : u1;
hand_pair_t(ha, redb + 4 * tx, p, k + __shfl_xor_sync(0xffffffffu, s, 2), lane);
}
return ntiles;
}
static_assert(!T1X_W2P || (T1X_W13P && R4_POLL && R4_CP && NSLOT == 8), "T1X_W2P builds on T1X_W13P / R4_POLL / R4_CP");
__device__ __forceinline__ void set_b_m(uint32_t (&bx)[32], uint2 v, const uint32_t (&mk)[8]) {
#pragma unroll
for (int J = 0; J < 8; J++) { bx[2 * J] = opq(v.x & mk[J]); bx[2 * J + 1] = opq(v.y & mk[J]); }
}
template <int H>
__device__ __forceinline__ void w2_half(const CA& ca, uint32_t (&bx)[32], const uint32_t (&mk)[8], uint32_t qq,
const uint32_t* row, uint2 pv, bool have, float& a0, float& a2, float& b0,
float& b2, int lane, int warp, unsigned long long* tls = nullptr, int tai = 0) {
const uint32_t qh = qq + 2u * H, s = qh & (NSLOT - 1), ph = (qh / NSLOT) & 1u;
const uint32_t fs = ca.fb + 8u * s, es = ca.eb + 8u * s, so = s * (uint32_t)STG;
const bool r0 = mbar_test_a(fs, (int)ph), r1 = mbar_test_a(fs + 8u, (int)ph);
uint2 v = have ? pv : ld_inter_cp(row, H, warp, lane);
v = poll_inter_cp(v, row, H, warp, lane);
#if R4_TLX
if (tai < 16) TLX(tls, 96 + tai);
#endif
set_b_m(bx, v, mk);
if (!r0) mbar_wait_a(fs, (int)ph);
#if R4_TLX
if (qh < 64) TLX(tls, 32 + qh);
#endif
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
#if R4_TLX
if (qh + 1 < 64) TLX(tls, 33 + qh);
#endif
if (!R4_SKIPMATH) stage_t1<0>(ca, so + STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
__device__ __forceinline__ void consume_w2_p(const Args& a, const Plan& pl, const CA& ca, const HA& ha, uint32_t (&bx)[32],
int q0, int nt13, const PF& pf, int lane, int warp, uint32_t redb, unsigned long long* tls = nullptr) {
const int nact = pl.nact;
const uint32_t* ib = a.inter + (size_t)pl.par * IWORDS;
uint32_t mk[8];
#pragma unroll
for (int J = 0; J < 8; J++) mk[J] = opq((lane >> 2) == J ? 0xffffffffu : 0u);
uint2 pn0 = pf.v0, pn1 = pf.v1;
bool have = pf.have;
uint32_t qq = (uint32_t)q0;
int qp = (nt13 + 1) >> 1;
for (int ai = 0; ai < nact; ai++, qp++, qq += 4u) {
const uint32_t* row = ib + (size_t)pl.roff[ai] * (D / 2);
float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;
w2_half<0>(ca, bx, mk, qq, row, pn0, have, a0, a2, b0, b2, lane, warp, tls, ai);
{
const uint32_t qh = qq + 2u, s = qh & (NSLOT - 1), ph = (qh / NSLOT) & 1u;
const uint32_t fs = ca.fb + 8u * s, es = ca.eb + 8u * s, so = s * (uint32_t)STG;
const bool r0 = mbar_test_a(fs, (int)ph), r1 = mbar_test_a(fs + 8u, (int)ph);
uint2 v = have ? pn1 : ld_inter_cp(row, 1, warp, lane);
v = poll_inter_cp(v, row, 1, warp, lane);
set_b_m(bx, v, mk);
have = ai + 1 < nact;
if (have) {
const uint32_t* rn = ib + (size_t)pl.roff[ai + 1] * (D / 2);
pn0 = ld_inter_cp(rn, 0, warp, lane); pn1 = ld_inter_cp(rn, 1, warp, lane);
}
if (!r0) mbar_wait_a(fs, (int)ph);
#if R4_TLX
if (qh < 64) TLX(tls, 32 + qh);
#endif
if (!R4_SKIPMATH) stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
#if R4_TLX
if (qh + 1 < 64) TLX(tls, 33 + qh);
#endif
if (!R4_SKIPMATH) stage_t1<0>(ca, so + STG, bx, b0, b2);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
const uint32_t tx = threadIdx.x;
const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;
const float k0 = o1 ? a2 : a0, k1 = o1 ? b2 : b0, s0 = o1 ? a0 : a2, s1 = o1 ? b0 : b2;
const float u0 = k0 + __shfl_xor_sync(0xffffffffu, s0, 1), u1 = k1 + __shfl_xor_sync(0xffffffffu, s1, 1);
const float k = o2 ? u1 : u0, sv = o2 ? u0 : u1;
hand_pair_t(ha, redb + 4 * tx, qp, k + __shfl_xor_sync(0xffffffffu, sv, 2), lane);
}
}
template <bool ONE>
__device__ __forceinline__ void prep_x(Plan& pl, const Args& a, const uint8_t* xs, uint8_t* xd, const float (&pw)[8],
const int (&off)[4]) {
constexpr int NR = ONE ? 1 : MAXT;
const int tid = threadIdx.x, T = ONE ? 1 : a.T;
const float X = 18446744073709551616.0f;
float f[NR][8];
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
const uint4 v = *reinterpret_cast<const uint4*>(xs + r * XROW + tid * 16);
const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
for (int q = 0; q < 4; q++) { const float2 x2 = __bfloat1622float2(hp[q]); f[r][2 * q] = x2.x; f[r][2 * q + 1] = x2.y; }
}
}
if (a.prenorm) {
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
float s2 = 0.f;
#pragma unroll
for (int q = 0; q < 8; q++) s2 = fmaf(f[r][q], f[r][q], s2);
#pragma unroll
for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
if ((tid & 31) == 0) pl.red[tid >> 5][r] = s2;
}
}
bar_sync(1, NCW * 32);
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < NCW; w++) tot += pl.red[w][r];
const float rr = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
#pragma unroll
for (int q = 0; q < 8; q++) f[r][q] = bf16r(f[r][q] * rr * pw[q]);
}
}
}
#pragma unroll
for (int r = 0; r < NR; r++) {
if (r < T) {
#pragma unroll
for (int q = 0; q < 4; q++)
*reinterpret_cast<uint32_t*>(xd + r * XROW + off[q]) = pack_bf2(f[r][2 * q] * X, f[r][2 * q + 1] * X);
}
}
bar_sync(1, NCW * 32);
}
template <bool ONE>
__device__ void epilogue(const Args& a, Smem& S, uint8_t* red, float* yres) {
Plan& pl = S.pl;
const int lane = threadIdx.x & 31, c = blockIdx.x, G = gridDim.x, T = a.T, nact = pl.nact;
const float X = 18446744073709551616.0f;
uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
int qt = 0;
const int n13 = nact * 512;
for (int u = c; u < n13; u += G, qt++) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
mbar_wait(&S.rfull[b], (qt / HQ) & 1);
const int ai = u >> 9, ti = u & 511;
const float gs = pl.gs13[pl.act[ai]];
if (ONE) {
const int g = lane & 7, qq = lane >> 3;
const float2* rb = reinterpret_cast<const float2*>(red) + b * NCW * 8;
float2 v = make_float2(0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float2 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 8); v.y += __shfl_xor_sync(0xffffffffu, v.y, 8);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 16); v.y += __shfl_xor_sync(0xffffffffu, v.y, 16);
const float gt = v.x * gs, up = v.y * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 1);
if (qq == 0 && (g & 1) == 0)
st_relaxed32(inter + (size_t)pl.rof[ai][0] * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
} else {
const float4* rb = reinterpret_cast<const float4*>(red) + b * NCW * 32;
float4 v = rb[lane];
#pragma unroll
for (int w = 1; w < NCW; w++) { const float4 p = rb[w * 32 + lane]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int tok = 2 * t + hh;
const float gt = (hh ? v.y : v.x) * gs, up = (hh ? v.w : v.z) * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 4);
if (tok < T && (g & 1) == 0) {
const int r = pl.rof[ai][tok];
if (r >= 0) st_relaxed32(inter + (size_t)r * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
}
}
}
if (!R4_DYN && (u + G >= n13 || ((u + G) >> 8) != (u >> 8))) {
__syncwarp();
if (lane == 0) {
*reinterpret_cast<volatile int*>(&pl.epi_e) = (u >> 8) + 1;
}
}
}
if (c >= D / 32) return;
for (int ai = 0; ai < nact; ai++) {
const int r0 = pl.roff[ai], ne = pl.ne[ai];
const float gs = pl.gs2[pl.act[ai]];
float cs[2] = {0.f, 0.f};
for (int r = 0; r < 2; r++, qt++) {
constexpr int HQ = hq<ONE>();
const int b = qt & (HQ - 1);
mbar_wait(&S.rfull[b], (qt / HQ) & 1);
if (ONE) {
const int g = lane & 7, qq = lane >> 3;
const float2* rb = reinterpret_cast<const float2*>(red) + b * NCW * 8;
float2 v = make_float2(0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float2 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 8); v.y += __shfl_xor_sync(0xffffffffu, v.y, 8);
v.x += __shfl_xor_sync(0xffffffffu, v.x, 16); v.y += __shfl_xor_sync(0xffffffffu, v.y, 16);
const float y0 = bf16r(v.x * gs * pl.pen[16 * r + g]), y1 = bf16r(v.y * gs * pl.pen[16 * r + g + 8]);
if (qq == 0) {
yres[r0 * 32 + 16 * r + g] = y0; yres[r0 * 32 + 16 * r + g + 8] = y1;
if (R4_COMB4) {
const unsigned long long tg = (unsigned long long)pl.epoch << 32;
unsigned long long* yb = a.ybuf + (size_t)r0 * D + 32 * c + 16 * r + g;
st_relaxed64(yb, tg | __float_as_uint(y0));
st_relaxed64(yb + 8, tg | __float_as_uint(y1));
}
}
cs[0] += qq == 0 ? y0 * y0 + y1 * y1 : 0.f;
} else {
const float4* rb = reinterpret_cast<const float4*>(red) + b * NCW * 32;
float4 v = rb[lane];
#pragma unroll
for (int w = 1; w < NCW; w++) { const float4 p = rb[w * 32 + lane]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
const int g = lane >> 2, t = lane & 3;
const float p0 = pl.pen[16 * r + g], p1 = pl.pen[16 * r + g + 8];
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
const int col = 2 * t + hh;
const float y0 = bf16r((hh ? v.y : v.x) * gs * p0), y1 = bf16r((hh ? v.w : v.z) * gs * p1);
if (col < ne) {
yres[(r0 + col) * 32 + 16 * r + g] = y0;
yres[(r0 + col) * 32 + 16 * r + g + 8] = y1;
cs[hh] += y0 * y0 + y1 * y1;
}
}
}
}
if (ONE) {
float s = cs[0];
#pragma unroll
for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
if (lane == 0) st_relaxed64(a.arrive + 2 + c * 32 + r0, ((unsigned long long)pl.epoch << 32) | __float_as_uint(s));
} else {
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
float s = cs[hh];
s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8); s += __shfl_xor_sync(0xffffffffu, s, 16);
const int col = 2 * (lane & 3) + hh;
if (lane < 4 && col < ne)
st_relaxed64(a.arrive + 2 + c * 32 + r0 + col, ((unsigned long long)pl.epoch << 32) | __float_as_uint(s));
}
}
}
}
__device__ __noinline__ float route_total(const Args& a, const Plan& pl, int r, int lane) {
const unsigned long long* part = a.arrive + 2;
unsigned long long v[4];
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
const long long t0 = clock64();
while (true) {
bool okv = true;
#pragma unroll
for (int k = 0; k < 4; k++) okv &= (unsigned)(v[k] >> 32) == pl.epoch;
if (__all_sync(0xffffffffu, okv)) break;
#pragma unroll
for (int k = 0; k < 4; k++) if ((unsigned)(v[k] >> 32) != pl.epoch) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
if (wd_fire(t0, 4, r, lane)) break;
}
float sum = __uint_as_float((unsigned)v[0]) + __uint_as_float((unsigned)v[1]) +
__uint_as_float((unsigned)v[2]) + __uint_as_float((unsigned)v[3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
return rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
}
__device__ __forceinline__ const unsigned long long* padd_(const unsigned long long* p, int off) {
unsigned long long r; asm volatile("add.s64 %0, %1, %2;" : "=l"(r) : "l"(p), "l"((long long)off * 8)); return reinterpret_cast<const unsigned long long*>(r); }
__device__ __noinline__ void route_total2(const Args& a, const Plan& pl, int lane, float& t0r, float& t1r) {
const unsigned long long* pb = a.arrive + 2 + lane * 32;
const unsigned ep = pl.epoch;
unsigned long long v[2][4];
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) v[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
}
const long long t0 = clock64();
while (true) {
bool okv = true;
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) okv &= (unsigned)(v[q][k] >> 32) == ep;
}
if (__all_sync(0xffffffffu, okv)) break;
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) if ((unsigned)(v[q][k] >> 32) != ep) v[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
}
if (wd_fire(t0, 4, 2, lane)) break;
}
float tt[2];
#pragma unroll
for (int q = 0; q < 2; q++) {
float sum = __uint_as_float((unsigned)v[q][0]) + __uint_as_float((unsigned)v[q][1]) +
__uint_as_float((unsigned)v[q][2]) + __uint_as_float((unsigned)v[q][3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
tt[q] = rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
}
t0r = tt[0]; t1r = tt[1];
}
__device__ __forceinline__ void combine_one3(const Args& a, Plan& pl, const float* yres, int lane, int npre) {
const int nr = pl.nr;
float acc = 0.f;
#if R4_CPAR
{
const unsigned long long* part = a.arrive + 2;
const unsigned ep = pl.epoch;
#pragma unroll 1
for (int rb = npre; rb < nr; rb += 4) {
unsigned long long v[4][4];
#pragma unroll
for (int q = 0; q < 4; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) v[q][k] = (rb + q < nr) ? ld_relaxed64(part + (lane + 32 * k) * 32 + rb + q) : ((unsigned long long)ep << 32);
}
const long long t0 = clock64();
while (true) {
bool ok = true;
#pragma unroll
for (int q = 0; q < 4; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) ok &= (unsigned)(v[q][k] >> 32) == ep;
}
if (__all_sync(0xffffffffu, ok)) break;
#pragma unroll
for (int q = 0; q < 4; q++) {
#pragma unroll
for (int k = 0; k < 4; k++)
if (rb + q < nr && (unsigned)(v[q][k] >> 32) != ep) v[q][k] = ld_relaxed64(part + (lane + 32 * k) * 32 + rb + q);
}
if (wd_fire(t0, 4, rb, lane)) break;
}
#pragma unroll
for (int q = 0; q < 4; q++) {
if (rb + q < nr) {
float sum = __uint_as_float((unsigned)v[q][0]) + __uint_as_float((unsigned)v[q][1]) +
__uint_as_float((unsigned)v[q][2]) + __uint_as_float((unsigned)v[q][3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
const float t = rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
if (lane == 0) pl.tot[rb + q] = t;
}
}
}
__syncwarp();
}
for (int r = 0; r < nr; r++) acc += pl.rw[r] * pl.tot[r] * yres[r * 32 + lane];
#else
for (int r = 0; r < nr; r++) {
const float t = r < npre ? pl.tot[r] : route_total(a, pl, r, lane);
acc += pl.rw[r] * t * yres[r * 32 + lane];
}
#endif
#if R4_KSLOW
{ const long long k0 = clock64(); while (clock64() - k0 < R4_KSLOW) { } }
#endif
if (blockIdx.x < D / 32) a.out[(size_t)blockIdx.x * 32 + lane] = __float2bfloat16(acc);
#if R4_TLX
if (lane == 0) TLX(a.tl ? a.tl + (size_t)blockIdx.x * 128 : nullptr, 27);
#endif
}
#if R4_EPI2
__device__ void epi13_odd(const Args& a, Smem& S, uint8_t* red) {
Plan& pl = S.pl;
constexpr int HQ = R4_HQ;
const int lane = threadIdx.x & 31, c = blockIdx.x, G = gridDim.x, nact = pl.nact;
const int g = lane & 7, qq = lane >> 3;
const float X = 18446744073709551616.0f;
uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
const float4* rbase = reinterpret_cast<const float4*>(red);
const int n13 = nact * 512;
float4 vp = make_float4(0.f, 0.f, 0.f, 0.f);
int j = 0;
for (int u = c; u < n13; u += G, j++) {
const int p = j >> 1;
if ((p & 1) == 0) continue;
if ((j & 1) == 0) {
const int b = p & (HQ - 1);
mbar_wait(&S.rfull[b], (p / HQ) & 1);
const float4* rb = rbase + b * NCW * 8;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float4 q4 = rb[w * 8 + g]; v.x += q4.x; v.y += q4.y; v.z += q4.z; v.w += q4.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
#pragma unroll
for (int o = 8; o <= 16; o <<= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
vp = v;
}
const int ai = u >> 9, ti = u & 511;
const float gs = pl.gs13[pl.act[ai]];
const float gt = ((j & 1) ? vp.z : vp.x) * gs, up = ((j & 1) ? vp.w : vp.y) * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 1);
if (qq == 0 && (g & 1) == 0)
st_relaxed32(inter + (size_t)pl.rof[ai][0] * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
#if R4_TLX
if (lane == 0 && ai < 8 && (u + G >= n13 || ((u + G) >> 9) != ai)) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 17 + ai);
#endif
}
}
#endif
__device__ int epilogue_one3(const Args& a, Smem& S, uint8_t* red, float* yres) {
Plan& pl = S.pl;
constexpr int HQ = R4_HQ;
const int lane = threadIdx.x & 31, c = blockIdx.x, G = gridDim.x, nact = pl.nact;
const int g = lane & 7, qq = lane >> 3;
const float X = 18446744073709551616.0f;
uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
const float4* rbase = reinterpret_cast<const float4*>(red);
int qp = 0;
auto take = [&](int qpi) -> float4 {
const int b = qpi & (HQ - 1);
mbar_wait(&S.rfull[b], (qpi / HQ) & 1);
const float4* rb = rbase + b * NCW * 8;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = qq; w < NCW; w += 4) { const float4 p = rb[w * 8 + g]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
__syncwarp();
if (lane == 0) mbar_arrive(&S.rempty[b]);
#pragma unroll
for (int o = 8; o <= 16; o <<= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
return v;
};
const int n13 = nact * 512;
float4 vp = make_float4(0.f, 0.f, 0.f, 0.f);
int j = 0;
#if R4_RANK
const int nsta_e = n13 / G;
int ntot_e = nsta_e;
bool known_e = false;
for (int u = c; ; j++) {
if (j >= nsta_e) { if (!known_e) { ntot_e = rank_count(S); known_e = true; } if (j >= ntot_e) break; u = rank_tile(S, j - nsta_e); }
else u = c + j * G;
#else
for (int u = c; u < n13; u += G, j++) {
#endif
#if R4_EPI2
if (((j >> 1) & 1) != 0) { if ((j & 1) == 0) qp++; continue; }
#endif
if ((j & 1) == 0) vp = take(qp++);
const int ai = u >> 9, ti = u & 511;
const float gs = pl.gs13[pl.act[ai]];
const float gt = ((j & 1) ? vp.z : vp.x) * gs, up = ((j & 1) ? vp.w : vp.y) * gs;
const float iv = gt / (1.f + __expf(-gt)) * up * X;
const float iv1 = __shfl_down_sync(0xffffffffu, iv, 1);
if (qq == 0 && (g & 1) == 0)
st_relaxed32(inter + (size_t)pl.rof[ai][0] * (D / 2) + (bperm(8 * ti + g) >> 1), pack_bf2(iv, iv1));
if (u + G >= n13 || ((u + G) >> 8) != (u >> 8)) {
__syncwarp();
if (lane == 0) {
*reinterpret_cast<volatile int*>(&pl.epi_e) = (u >> 8) + 1;
}
}
#if R4_TLX
if (lane == 0 && ai < 8 && (R4_RANK || u + G >= n13 || ((u + G) >> 9) != ai)) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 17 + ai);
#endif
#if !R4_RANK
}
#else
}
#endif
#if R4_TLX
if (lane == 0) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 16);
#endif
if (c >= D / 32) return 0;
int npre = 0;
const float pn00 = pl.pen[g], pn01 = pl.pen[g + 8], pn10 = pl.pen[16 + g], pn11 = pl.pen[24 + g];
for (int ai = 0; ai < nact; ai++) {
const int r0 = pl.roff[ai];
const float gs = pl.gs2[pl.act[ai]];
const float4 v = take(qp++);
#if R4_TLX
if (lane == 0 && ai < 4) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 114 + ai);
#endif
float cs = 0.f;
#pragma unroll
for (int r = 0; r < 2; r++) {
const float vx = r ? v.z : v.x, vy = r ? v.w : v.y;
const float y0 = bf16r(vx * gs * (r ? pn10 : pn00)), y1 = bf16r(vy * gs * (r ? pn11 : pn01));
if (qq == 0) { yres[r0 * 32 + 16 * r + g] = y0; yres[r0 * 32 + 16 * r + g + 8] = y1; }
cs += qq == 0 ? y0 * y0 + y1 * y1 : 0.f;
}
#pragma unroll
for (int o = 4; o; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
if (lane == 0) st_relaxed64(a.arrive + 2 + c * 32 + r0, ((unsigned long long)pl.epoch << 32) | __float_as_uint(cs));
#if R4_TLX
if (lane == 0 && ai < 4) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 118 + ai);
#endif
if (R4_PREPOLL && ai == nact - 2) {
#if R4_TLX
if (lane == 0) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 122);
#endif
if (r0 == 1) {
float t0_, t1_;
route_total2(a, pl, lane, t0_, t1_);
if (lane == 0) { pl.tot[0] = t0_; pl.tot[1] = t1_; }
} else
for (int r = 0; r <= r0; r++) {
const float t = route_total(a, pl, r, lane);
if (lane == 0) pl.tot[r] = t;
}
__syncwarp();
npre = r0 + 1;
#if R4_TLX
if (lane == 0) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 26);
#endif
}
}
#if R4_TLX
if (lane == 0) TLX(a.tl ? a.tl + (size_t)c * 128 : nullptr, 25);
#endif
return npre;
}
__device__ void fetch_rows(const Args& a, Smem& S, uint8_t* rows) {
Plan& pl = S.pl;
const int lane = threadIdx.x & 31;
const uint32_t* inter = a.inter + (size_t)pl.par * IWORDS;
int k0 = 0, aph = 0;
for (int ai = 0; ai < pl.nact; ai++) {
const int ne = pl.ne[ai], r0 = pl.roff[ai];
for (int h = 0; h < 2; h++) {
{
const long long t0 = clock64();
while (*reinterpret_cast<volatile int*>(&pl.epi_e) <= 2 * ai + h) {
__nanosleep(R4_ASLEEP);
if (wd_fire(t0, 2, ai, h)) break;
}
}
for (int g = 0; g < ne; g++) {
const int k = k0 + g, s = k % NROW;
if (h == 0) mbar_wait(&S.rowfree[s], (k / NROW) & 1);
uint8_t* dst = rows + s * XROW + h * 4096;
const long long t0 = clock64();
int tries = 0;
while (true) {
if (lane == 0) {
mbar_expect(&S.abar, 4096);
tma_load(dst, inter + (size_t)(r0 + g) * (D / 2) + h * 1024, 4096, &S.abar);
}
mbar_wait(&S.abar, aph);
aph ^= 1;
bool bad = false;
#pragma unroll
for (int i = 0; i < 8; i++) {
const uint4 v = *reinterpret_cast<const uint4*>(dst + (lane * 8 + i) * 16);
bad |= (v.x == SENT) | (v.y == SENT) | (v.z == SENT) | (v.w == SENT);
}
if (!__any_sync(0xffffffffu, bad)) break;
if (wd_fire(t0, 3, ai, tries)) break;
tries++;
__nanosleep(R4_RSLEEP);
}
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfill[s * 2 + h]);
}
}
k0 += ne;
}
}
template <bool ONE>
__global__ void __launch_bounds__(THREADS, 1) moe_t1x4_kernel(Args a) {
extern __shared__ __align__(1024) uint8_t smem[];
asm volatile("griddepcontrol.launch_dependents;");
Smem& S = *reinterpret_cast<Smem*>(smem + OFF_SMEM);
Plan& pl = S.pl;
uint8_t* red = smem + OFF_RED;
float* tab = reinterpret_cast<float*>(smem + OFF_TAB);
float* yres = reinterpret_cast<float*>(smem + OFF_YRES);
uint8_t* rows = smem + OFF_ROWS;
uint8_t* ring = smem + OFF_RING;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int c = blockIdx.x;
#if R4_TLX
unsigned long long* tlb = a.tl ? a.tl + (size_t)c * 128 : nullptr;
if (tid == 0) { TLX(tlb, 0); TLC(tlb, 1); }
#endif
#if R4_TOP
unsigned top_em = 0u;
int top_q = 0;
if (ONE && warp == WPROD) {
if (a.eflag == nullptr) asm volatile("griddepcontrol.wait;" ::: "memory");
const int t_ls = ld_cg_i(a.local_start);
const int t_id = lane < a.T * 8 ? ld_cg_i(a.ids + lane) : 0;
if (lane == 0) {
for (int s = 0; s < NSLOT; s++) { mbar_init(&S.full[s], 1); mbar_init(&S.fullh[s], 1); mbar_init(&S.empty[s], NCW); }
mbar_init(&S.planbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncwarp();
asm volatile("bar.arrive 2, %0;" :: "n"(THREADS) : "memory");
{
const int le = (t_id - t_ls) & 255;
top_em = __reduce_or_sync(0xffffffffu, (lane < a.T * 8 && le < NE) ? (1u << le) : 0u);
}
#if R4_TLX
if (lane == 0) TLX(tlb, 3);
#endif
const int n13t = __popc(top_em) * 512;
const int Gt = (int)gridDim.x;
const bool third = R4_INFL0 > 2 && c + Gt < n13t && ((c + Gt) >> 9) == 0;
if (c < n13t) {
if (lane == 0) {
const int e0 = __ffs(top_em) - 1;
const uint64_t pol = policy_evict_first();
const uint8_t* p0 = a.w13 + ((size_t)e0 * 512 + c) * TILE;
mbar_expect(&S.full[0], STG / 2);
mbar_expect(&S.fullh[0], STG / 2);
tma_load_ef(ring, p0, STG / 2, &S.full[0], pol);
tma_load_ef(ring + STG / 2, p0 + STG / 2, STG / 2, &S.fullh[0], pol);
#if R4_TLX
TLX(tlb, 4);
#endif
if (R4_INFL0 > 1) {
mbar_expect(&S.full[1], STG);
tma_load_ef(ring + STG, p0 + STG, STG, &S.full[1], pol);
}
if (third) {
mbar_expect(&S.full[2], STG);
tma_load_ef(ring + 2 * STG, a.w13 + ((size_t)e0 * 512 + c + Gt) * TILE, STG, &S.full[2], pol);
}
}
top_q = third ? 3 : (R4_INFL0 > 1 ? 2 : 1);
}
}
#endif
#if R4_IDE
int ide_ls = 0, ide_id = 0;
if (warp == WPROD && a.eflag == nullptr && !(R4_TOP && ONE)) {
asm volatile("griddepcontrol.wait;" ::: "memory");
ide_ls = ld_cg_i(a.local_start);
ide_id = lane < a.T * 8 ? ld_cg_i(a.ids + lane) : 0;
}
#endif
#if R4_PEARLY && !R4_TOP
if (ONE && warp == WPROD && lane == 0) {
for (int s = 0; s < NSLOT; s++) { mbar_init(&S.full[s], 1); mbar_init(&S.fullh[s], 1); mbar_init(&S.empty[s], NCW); }
mbar_init(&S.planbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#endif
if (tid == 0) {
#if R4_PEARLY || R4_TOP
if (!ONE)
#endif
for (int s = 0; s < NSLOT; s++) { mbar_init(&S.full[s], 1); mbar_init(&S.fullh[s], 1); mbar_init(&S.empty[s], NCW); }
for (int b = 0; b < 8; b++) { mbar_init(&S.rfull[b], NCW); mbar_init(&S.rempty[b], 1); }
mbar_init(&S.xbar, 1); mbar_init(&S.abar, 1);
#if R4_RANK
S.tileu[14] = 0; S.tileu[15] = 0;
#endif
#if R4_PEARLY || R4_TOP
if (!ONE)
#endif
mbar_init(&S.planbar, 1);
for (int s = 0; s < NROW; s++) { mbar_init(&S.rowfill[2 * s], 1); mbar_init(&S.rowfill[2 * s + 1], 1); mbar_init(&S.rowfree[s], NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
float pw[8];
int xoff[4];
#pragma unroll
for (int q = 0; q < 4; q++) xoff[q] = bperm(8 * tid + 2 * q) * 2;
if (warp < NCW) {
if (a.prenorm) {
const float4 p0 = __ldg(reinterpret_cast<const float4*>(a.prew) + 2 * tid);
const float4 p1 = __ldg(reinterpret_cast<const float4*>(a.prew) + 2 * tid + 1);
pw[0] = p0.x; pw[1] = p0.y; pw[2] = p0.z; pw[3] = p0.w; pw[4] = p1.x; pw[5] = p1.y; pw[6] = p1.z; pw[7] = p1.w;
} else {
#pragma unroll
for (int i = 0; i < 8; i++) pw[i] = 1.f;
}
}
float cg13 = 0.f, cg2 = 0.f, cpen = 0.f;
if (warp == EPIW) {
cg13 = __ldg(a.gs13 + lane);
cg2 = __ldg(a.gs2 + lane);
cpen = c < D / 32 ? __ldg(a.pen + 32 * c + lane) : 0.f;
}
#if R4_PEARLY || R4_TOP
if (ONE && warp == WPROD) { if (!R4_TOP) { __syncwarp(); asm volatile("bar.arrive 2, %0;" :: "n"(THREADS) : "memory"); } }
else if (ONE) asm volatile("bar.sync 2, %0;" :: "n"(THREADS) : "memory");
else __syncthreads();
#else
__syncthreads();
#endif
if (warp == EPIW) { pl.gs13[lane] = cg13; pl.gs2[lane] = cg2; pl.pen[lane] = cpen; }
const bool early = warp == WPROD && a.eflag != nullptr;
if (!early && !((R4_IDE || (R4_TOP && ONE)) && warp == WPROD)) asm volatile("griddepcontrol.wait;" ::: "memory");
const int T = a.T;
if (warp == WPROD) {
unsigned em;
if (early) {
const unsigned call = (unsigned)(ld_relaxed64(a.arrive) / gridDim.x);
unsigned m = 0u;
if (lane < T) {
const long long t0 = clock64();
while (true) {
const unsigned long long v = ld_acquire64(a.eflag + lane);
if ((unsigned)(v >> 32) == call) { m = (unsigned)v; break; }
__nanosleep(32);
if (wd_fire(t0, 5, lane, (long long)v)) break;
}
}
em = __reduce_or_sync(0xffffffffu, m);
} else {
#if R4_TOP
if (ONE) em = top_em; else
#endif
#if R4_IDE
{
#if R4_TLX
if (lane == 0) TLX(tlb, 2);
#endif
const int le = (ide_id - ide_ls) & 255;
em = __reduce_or_sync(0xffffffffu, (lane < T * 8 && le < NE) ? (1u << le) : 0u);
}
#else
#if R4_TLX
if (lane == 0) TLX(tlb, 2);
#endif
em = expert_mask(a, lane);
#endif
}
#if R4_TLX
if (lane == 0 && !(R4_TOP && ONE)) TLX(tlb, 3);
#endif
int par = 0;
if (R4_DYN && lane == 0) par = (int)((ld_acquire64(a.arrive) / gridDim.x) & 1ull);
if (lane == 0) {
produce(a, S, ring, em, par
#if R4_TOP
, ONE ? top_q : 0
#endif
);
}
__syncwarp();
mbar_wait(&S.planbar, 0);
{
uint4* nb = reinterpret_cast<uint4*>(a.inter + (size_t)(pl.par ^ 1) * IWORDS);
const uint4 s4 = make_uint4(SENT, SENT, SENT, SENT);
for (int i = c * 32 + lane; i < IWORDS / 4; i += gridDim.x * 32) nb[i] = s4;
if (c == 0 && lane == 0) a.arrive[2 + 128 * 32 + (pl.par ^ 1)] = 0ull;
}
} else if (warp < NCW) {
const unsigned em = expert_mask(a, lane);
#if R4_TLX
unsigned long long* tlc = (tlb && lane == 0 && (warp == 0 || warp == NCW - 1)) ? tlb : nullptr;
if (warp == 0) TLX(tlc, 7);
#endif
uint32_t bx[32];
mbar_wait(&S.xbar, 0);
#if R4_TLX
if (warp == 0) TLX(tlc, 8);
#endif
constexpr bool BSM1 = ONE && R4_CV2 && R4_BSM;
prep_x<ONE>(pl, a, rows, BSM1 ? rows + XROW : red, pw, xoff);
if constexpr (!BSM1) {
if constexpr (ONE && R4_CV2 && R4_CV3 && R4_CV4) { load_b_half_cp(bx, red, 0, warp, lane); load_b_half_cp(bx, red, 1, warp, lane); }
else
{
load_b_half(bx, red, 0, T, 0, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
load_b_half(bx, red, 0, T, 1, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
}
}
bar_sync(1, NCW * 32);
__syncwarp();
if (lane == 0)
for (int s = 0; s < NROW; s++)
if (!BSM1 || s != 1) mbar_arrive(&S.rowfree[s]);
float* tbw = tab + warp * (R4_CV2 ? 4 * 96 : 256);
int q = 0, qt = 0;
unsigned long long* tlp = (tid == 0) ? a.tl : nullptr;
const int n13 = __popc(em) * 512;
#if R4_RANK
int nt13 = ONE ? n13 / (int)gridDim.x : (n13 > c ? (n13 - 1 - c) / gridDim.x + 1 : 0);
#else
const int nt13 = n13 > c ? (n13 - 1 - c) / gridDim.x + 1 : 0;
#endif
Prof pf;
static_assert(NSLOT == 8 && !R4_DYN, "consumer v2: 8 ring slots, static tiles");
CA ca;
{
const int g = lane >> 2;
ca.code = smem_u32(ring) + 2 * warp * GBB + 16 * lane;
ca.sc = smem_u32(ring) + 2 * warp * GBB + 512 + 2 * lane;
ca.tw = smem_u32(tbw) + 4 * (TROW * g + 4 * ((lane >> 1) & 1) + (lane & 1));
ca.tr = smem_u32(tbw) + 4 * TROW * g;
ca.fb = warp < NCW / 2 ? smem_u32(&S.full[0]) : smem_u32(&S.fullh[0]);
ca.eb = smem_u32(&S.empty[0]);
ca.pred = (lane & 3) == 0;
ca.bcur = smem_u32(rows) + XROW + (warp * 4 + (lane & 3)) * 64;
ca.bpred = lane < 4;
ca.tq = lane & 3;
ca.sc4 = smem_u32(ring) + 2 * warp * GBB + 512 + 8 * g + 4 * ((lane & 3) >> 1) + (lane & 1);
ca.scw = smem_u32(ring) + 2 * warp * GBB + ((lane & 3) >> 1) * GBB + 512 + 8 * g + 4 * (lane & 1);
asm volatile("mov.u32 %0, %0;" : "+r"(ca.code)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.sc));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.tw)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.tr));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.scw));
}
HA ha;
ha.red = smem_u32(red) + (warp * 8 + (lane >> 2)) * 16;
ha.rf = smem_u32(&S.rfull[0]);
ha.re = smem_u32(&S.rempty[0]);
PF pfx{a.inter, make_uint2(0u, 0u), make_uint2(0u, 0u), false};
#if R4_TLX
if (warp == 0) TLX(tlc, 9);
unsigned long long* tls0 = warp == 0 ? tlc : nullptr;
#else
unsigned long long* tls0 = nullptr;
#endif
#if T1X_W13P
#if R4_RANK
if constexpr (ONE) nt13 = consume_w13_p(ca, ha, bx, nt13, lane, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp, smem_u32(red), tls0, &S);
#else
if constexpr (ONE) consume_w13_p(ca, ha, bx, nt13, lane, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp, smem_u32(red), tls0);
#endif
#if R4_TLX
if (ONE) TLX(tlc, warp == 0 ? 10 : 13);
#endif
#else
if constexpr (ONE) consume_w13_v3(ca, ha, bx, nt13, lane, tlp, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp);
#endif
else consume_w13_v2<ONE>(S, ca, red, bx, nt13, qt, warp, lane, tlp);
q = 2 * nt13;
long long* wfp = nullptr;
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[1]);
}
#if T1X_W2P
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
#if R4_TLX
if (warp == 0) TLX(tlc, 11);
#endif
consume_w2_p(a, pl, ca, ha, bx, q, nt13, pfx, lane, warp, smem_u32(red), tls0);
#if R4_TLX
TLX(tlc, warp == 0 ? 12 : 14);
#endif
} else
#else
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
const int nact = pl.nact;
const uint32_t* ib = a.inter + (size_t)pl.par * IWORDS;
uint2 pn0 = pfx.v0, pn1 = pfx.v1;
bool have = pfx.have;
for (int ai = 0; ai < nact; ai++) {
const uint32_t* row = ib + (size_t)pl.roff[ai] * (D / 2);
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
bool sr[4];
#pragma unroll
for (int i = 0; i < 4; i++) sr[i] = mbar_test_a(ca.fb + 8 * ((q + i) & (NSLOT - 1)), ((q + i) / NSLOT) & 1);
uint2 v0 = have ? pn0 : ld_inter_cp(row, 0, warp, lane);
v0 = poll_inter_cp(v0, row, 0, warp, lane);
set_b_cp(bx, v0, 0, lane);
w2stage_v2<ONE, 0>(ca, bx, acc0, q, lane, wfp, sr[0]);
w2stage_v2<ONE, 0>(ca, bx, acc1, q, lane, wfp, sr[1]);
uint2 v1 = have ? pn1 : ld_inter_cp(row, 1, warp, lane);
v1 = poll_inter_cp(v1, row, 1, warp, lane);
set_b_cp(bx, v1, 1, lane);
have = ai + 1 < nact;
if (have) {
const uint32_t* rn = ib + (size_t)pl.roff[ai + 1] * (D / 2);
pn0 = ld_inter_cp(rn, 0, warp, lane); pn1 = ld_inter_cp(rn, 1, warp, lane);
}
w2stage_v2<ONE, 1>(ca, bx, acc0, q, lane, wfp, sr[2]);
w2stage_v2<ONE, 1>(ca, bx, acc1, q, lane, wfp, sr[3]);
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc0[0] += __shfl_xor_sync(0xffffffffu, acc0[0], o); acc0[2] += __shfl_xor_sync(0xffffffffu, acc0[2], o);
acc1[0] += __shfl_xor_sync(0xffffffffu, acc1[0], o); acc1[2] += __shfl_xor_sync(0xffffffffu, acc1[2], o);
}
hand_pair(ha, ((nt13 + 1) >> 1) + ai, make_float4(acc0[0], acc0[2], acc1[0], acc1[2]), lane);
}
} else
#endif
if (c < D / 32) {
mbar_wait(&S.planbar, 0);
const int nact = pl.nact;
int kc = 0;
for (int ai = 0; ai < nact; ai++) {
const int ne = pl.ne[ai];
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
bool rowr[2] = {false, false}, sr[4] = {false, false, false, false};
if constexpr (ONE && R4_CV4 && R4_ETEST) {
rowr[0] = mbar_test(&S.rowfill[(kc % NROW) * 2], (kc / NROW) & 1);
rowr[1] = mbar_test(&S.rowfill[(kc % NROW) * 2 + 1], (kc / NROW) & 1);
#pragma unroll
for (int i = 0; i < 4; i++) sr[i] = mbar_test_a(ca.fb + 8 * ((q + i) & (NSLOT - 1)), ((q + i) / NSLOT) & 1);
}
#pragma unroll
for (int h = 0; h < 2; h++) {
if (ONE && R4_CV4 && R4_ETEST) {
if (!rowr[h]) mbar_wait(&S.rowfill[(kc % NROW) * 2 + h], (kc / NROW) & 1);
} else
for (int g = 0; g < ne; g++) mbar_wait(&S.rowfill[((kc + g) % NROW) * 2 + h], ((kc + g) / NROW) & 1);
if constexpr (BSM1) {
ca.bcur = smem_u32(rows) + (kc % NROW) * XROW + (warp * 4 + (lane & 3)) * 64;
} else
{
if constexpr (ONE && R4_CV2 && R4_CV3 && R4_CV4) load_b_half_cp(bx, rows + (kc % NROW) * XROW, h, warp, lane);
else
load_b_half(bx, rows, kc, ne, h, warp, lane, ONE && R4_CV2 && R4_CV3 && R4_CV4);
if (h == 1) {
__syncwarp();
if (lane == 0)
for (int g = 0; g < ne; g++) mbar_arrive(&S.rowfree[(kc + g) % NROW]);
}
}
if (h == 0) {
w2stage_v2<ONE, 0>(ca, bx, acc0, q, lane, wfp, sr[0]);
w2stage_v2<ONE, 0>(ca, bx, acc1, q, lane, wfp, sr[1]);
} else {
w2stage_v2<ONE, 1>(ca, bx, acc0, q, lane, wfp, sr[2]);
if (!(ONE && R4_CV3)) hand_v2<ONE>(S, red, acc0, qt, warp, lane);
w2stage_v2<ONE, 1>(ca, bx, acc1, q, lane, wfp, sr[3]);
}
}
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[kc % NROW]);
}
kc += ne;
if constexpr (ONE) {
#pragma unroll
for (int o = 1; o <= 2; o <<= 1) {
acc0[0] += __shfl_xor_sync(0xffffffffu, acc0[0], o); acc0[2] += __shfl_xor_sync(0xffffffffu, acc0[2], o);
acc1[0] += __shfl_xor_sync(0xffffffffu, acc1[0], o); acc1[2] += __shfl_xor_sync(0xffffffffu, acc1[2], o);
}
hand_pair(ha, ((nt13 + 1) >> 1) + ai, make_float4(acc0[0], acc0[2], acc1[0], acc1[2]), lane);
}
else hand_v2<ONE>(S, red, acc1, qt, warp, lane);
}
}
} else if (warp == APROD) {
if (lane == 0) {
mbar_expect(&S.xbar, T * D * 2);
for (int r = 0; r < T; r++) tma_load(rows + r * XROW, a.x + (size_t)r * D, D * 2, &S.xbar);
#if R4_TLX
TLX(tlb, 30);
#endif
}
mbar_wait(&S.planbar, 0);
#if R4_EPI2
if (ONE) epi13_odd(a, S, red);
#endif
if (c < D / 32 && !(ONE && R4_CP && R4_POLL)) fetch_rows(a, S, rows);
} else if (warp == EPIW) {
plan_build(pl, a);
__syncwarp();
if (lane == 0) mbar_arrive(&S.planbar);
#if R4_TLX
if (lane == 0) TLX(tlb, 15);
#endif
int npre = 0;
if constexpr (ONE) npre = epilogue_one3(a, S, red, yres);
else epilogue<ONE>(a, S, red, yres);
if constexpr (ONE) {
if (!R4_EXP_NOCOMB) combine_one3(a, pl, yres, lane, c < D / 32 ? npre : pl.nr);
__syncwarp();
if (lane == 0) {
asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(a.arrive) : "memory");
#if R4_TLX
TLX(tlb, 28); TLC(tlb, 29);
#endif
}
}
} else if (!R4_NORST && warp == RSTW) {
mbar_wait(&S.planbar, 0);
uint4* nb = reinterpret_cast<uint4*>(a.inter + (size_t)(pl.par ^ 1) * IWORDS);
const uint4 s4 = make_uint4(SENT, SENT, SENT, SENT);
for (int i = c * 32 + lane; i < IWORDS / 4; i += gridDim.x * 32) nb[i] = s4;
if (c == 0 && lane == 0) a.arrive[2 + 128 * 32 + (pl.par ^ 1)] = 0ull;
}
if constexpr (ONE) return;
__syncthreads();
if (c < D / 32) {
const int nr = pl.nr;
const unsigned long long* part = a.arrive + 2;
for (int r = warp; r < nr; r += THREADS / 32) {
unsigned long long v[4];
bool ok[4];
#pragma unroll
for (int k = 0; k < 4; k++) { v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r); ok[k] = (unsigned)(v[k] >> 32) == pl.epoch; }
const long long t0 = clock64();
while (!(ok[0] && ok[1] && ok[2] && ok[3])) {
#pragma unroll
for (int k = 0; k < 4; k++)
if (!ok[k]) v[k] = ld_relaxed64(part + (lane + 32 * k) * 32 + r);
#pragma unroll
for (int k = 0; k < 4; k++) ok[k] = (unsigned)(v[k] >> 32) == pl.epoch;
if (wd_fire(t0, 4, r, lane)) break;
}
float sum = __uint_as_float((unsigned)v[0]) + __uint_as_float((unsigned)v[1]) +
__uint_as_float((unsigned)v[2]) + __uint_as_float((unsigned)v[3]);
#pragma unroll
for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
if (lane == 0) pl.tot[r] = rsqrtf(sum * (1.f / 4096.f) + 1e-8f);
}
__syncthreads();
const int d0 = c * 32;
for (int it = tid; it < T * 32; it += THREADS) {
const int t = it >> 5, d = it & 31;
float acc = 0.f;
#pragma unroll
for (int s = 0; s < 8; s++) {
const int rr = pl.tokr[t][s];
if (rr >= 0) acc += pl.rw[rr] * pl.tot[rr] * yres[rr * 32 + d];
}
a.out[(size_t)t * D + d0 + d] = __float2bfloat16(acc);
}
}
if (tid == 0) asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(a.arrive) : "memory");
}
}
static_assert(sizeof(moet1x4v::Args) == sizeof(moet1x4::Args), "Args layouts");
extern "C" int moe_t1x4_launch(const moet1x4::Args* hp, int grid, cudaStream_t stream, int pdl) {
static bool init = false;
if (!init) {
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4::moe_t1x4_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4::moe_t1x4_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4::SMEM_TOTAL);
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(moet1x4::THREADS);
cfg.dynamicSmemBytes = moet1x4::SMEM_TOTAL;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
if (hp->T == 1) return (int)cudaLaunchKernelEx(&cfg, moet1x4v::moe_t1x4_kernel<true>, *reinterpret_cast<const moet1x4v::Args*>(hp));
return (int)cudaLaunchKernelEx(&cfg, moet1x4::moe_t1x4_kernel<false>, *hp);
}
'''


# ---- ms-b x (moex lane ms-b): MS bs1 (moet1x4v) r12-style scale codec: runtime edits of _CORE_SRC (moet1x4v only) ----
_MSB_SRC0 = _CORE_SRC   # MS source before the ms-b edits: fallback module when the codec prep fails
_MSB_LATE = 1
_MSB_CTAG = ''


def _msb_rep(s, old, new, cnt=1):
    if s.count(old) != cnt:
        raise ValueError("ms-b source edit: %d x %r" % (s.count(old), old[:70]))
    return s.replace(old, new)


def _msb_seg(s, a, b, fn):
    i = s.index(a)
    j = s.index(b, i)
    return s[:i] + fn(s[i:j]) + s[j:]


def _msb_patch(src):
    head, sep, tail = src.partition("namespace moet1x4v {")
    if not sep:
        raise ValueError("ms-b: namespace moet1x4v not found")
    R = _msb_rep
    tail = R(tail, "constexpr int STG = TILE / 2;\n",
             "constexpr int STG = TILE / 2;\n"
             "constexpr int MSB_HCP1 = 8192 + 8 * 44, MSB_SWX = 128, MSB_SWY = 44;   // ms-b: stage-1 half copy; X / Y bytes per warp\n"
             "static_assert(!R4_TOP && !R4_PFD && !R4_L2HIT && R4_TSPL == 1 && !R4_RANK, \"ms-b: copy sizes patched for this config only\");\n"
             + _MSB_CTAG)
    # producer: stage-1 copies (second K half of every tile) carry 8,544 B per half
    tail = R(tail, "auto issue = [&](const uint8_t* src, int infl = R4_INFL) {",
             "auto issue = [&](const uint8_t* src, int infl = R4_INFL, int hcp = STG / 2) {")
    tail = R(tail, "mbar_expect(&S.full[slot], STG / 2);\nmbar_expect(&S.fullh[slot], STG / 2);\n"
             "tma_load_ef(ring + (size_t)slot * STG, src, STG / 2, &S.full[slot], pol);\n"
             "tma_load_ef(ring + (size_t)slot * STG + STG / 2, src + STG / 2, STG / 2, &S.fullh[slot], pol);",
             "mbar_expect(&S.full[slot], hcp);\nmbar_expect(&S.fullh[slot], hcp);\n"
             "tma_load_ef(ring + (size_t)slot * STG, src, hcp, &S.full[slot], pol);\n"
             "tma_load_ef(ring + (size_t)slot * STG + STG / 2, src + STG / 2, hcp, &S.fullh[slot], pol);")
    tail = R(tail, "issue(src + STG);", "issue(src + STG, R4_INFL, MSB_HCP1);", 3)
    tail = R(tail, "issue(src + STG, R4_INFL2);", "issue(src + STG, R4_INFL2, MSB_HCP1);")
    tail = R(tail, "issue(src + TILE + STG, R4_INFL2);", "issue(src + TILE + STG, R4_INFL2, MSB_HCP1);")
    tail = R(tail, "mbar_expect(&S.full[1], STG / 2);\nmbar_expect(&S.fullh[1], STG / 2);\n"
             "tma_load_ef(ring + STG, p0 + STG, STG / 2, &S.full[1], pol);\n"
             "tma_load_ef(ring + STG + STG / 2, p0 + STG + STG / 2, STG / 2, &S.fullh[1], pol);",
             "mbar_expect(&S.full[1], MSB_HCP1);\nmbar_expect(&S.fullh[1], MSB_HCP1);\n"
             "tma_load_ef(ring + STG, p0 + STG, MSB_HCP1, &S.full[1], pol);\n"
             "tma_load_ef(ring + STG + STG / 2, p0 + STG + STG / 2, MSB_HCP1, &S.fullh[1], pol);")
    # decode helpers + CA registers
    tail = R(tail, "__device__ __forceinline__ float scale_f(uint32_t x, uint32_t c30) {",
             "__device__ __forceinline__ float scale_m6(uint32_t x, uint32_t c) {   // ms-b: 6-bit field at bits 20..25\n"
             "uint32_t r; asm(\"lop3.b32 %0, %1, 0x03F00000, %2, 0xEA;\" : \"=r\"(r) : \"r\"(x), \"r\"(c)); return __uint_as_float(r); }\n"
             "__device__ __forceinline__ uint32_t lop3_pair(uint32_t x, uint32_t c) {   // ms-b: two bf16 scales (bits 4..9, 20..25)\n"
             "uint32_t r; asm(\"lop3.b32 %0, %1, 0x03F003F0, %2, 0xEA;\" : \"=r\"(r) : \"r\"(x), \"r\"(c)); return r; }\n"
             "__device__ __forceinline__ float scale_f(uint32_t x, uint32_t c30) {")
    tail = R(tail, "uint32_t scw;\n};", "uint32_t scw;\nuint32_t scy, ysh, yc, c6, c5;\n};")
    # stage_cpx<H, SS>: codec stage (SS 0: X word, kept in xw; SS 1: Y word + xw); S46's stage_cp stays for dead paths
    i0 = tail.index("template <int H>\n__device__ __forceinline__ void stage_cp(")
    i1 = tail.index("acc2 = fmaf(s3, dd[3], fmaf(s2, de[2], acc2));\n}\n", i0) + len("acc2 = fmaf(s3, dd[3], fmaf(s2, de[2], acc2));\n}\n")
    cp = tail[i0:i1]
    cp = R(cp, "template <int H>\n__device__ __forceinline__ void stage_cp(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {",
           "template <int H, int SS>\n__device__ __forceinline__ void stage_cpx(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2, uint32_t& xw) {")
    cp = R(cp, "const uint32_t sw = lds_u32(ca.scw + so);", "const uint32_t sw = lds_u32((SS ? ca.scy : ca.scw) + so);")
    cp = R(cp, "const uint4 A1 = lds_v4(c + GBB);", "const uint4 A1 = lds_v4(c + 512);")
    cp = R(cp, "const uint32_t c30 = opq(0x30000000u);\n"
           "const float s0 = scale_f(sw << 20, c30), s1 = scale_f(sw << 12, c30), s2 = scale_f(sw << 4, c30), s3 = scale_f(sw >> 4, c30);",
           "float s0, s1, s2, s3;\n"
           "if constexpr (SS == 0) {\n"
           "xw = sw;\n"
           "s0 = scale_m6(sw << 20, ca.c6); s1 = scale_m6(sw << 14, ca.c5); s2 = scale_m6(sw << 9, ca.c5); s3 = scale_m6(sw << 4, ca.c6);\n"
           "} else {\n"
           "const uint32_t pr = lop3_pair(__funnelshift_r(sw, sw, ca.ysh), ca.yc);\n"
           "s0 = __uint_as_float(pr << 16); s3 = __uint_as_float(pr & 0xFFFF0000u);\n"
           "s1 = scale_m6(xw >> 2, ca.c5); s2 = scale_m6(xw >> 7, ca.c5);\n"
           "}")
    tail = R(tail, "template <int H>\n__device__ __forceinline__ void stage_t1(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {\n"
             "stage_cp<H>(ca, so, bx, acc0, acc2);\n}\n",
             "template <int H>\n__device__ __forceinline__ void stage_t1(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2) {\n"
             "stage_cp<H>(ca, so, bx, acc0, acc2);\n}\n" + cp +
             "template <int H, int SS>\n__device__ __forceinline__ void stage_t1x(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2, uint32_t& xw) {\n"
             "stage_cpx<H, SS>(ca, so, bx, acc0, acc2, xw);\n}\n")

    def w13(s):
        s = R(s, "float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;", "float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;\nuint32_t xa = 0u, xb = 0u;")
        s = R(s, "stage_t1<0>(ca, so, bx, a0, a2);", "stage_t1x<0, 0>(ca, so, bx, a0, a2, xa);")
        s = R(s, "stage_t1<1>(ca, so + STG, bx, a0, a2);", "stage_t1x<1, 1>(ca, so + STG, bx, a0, a2, xa);")
        s = R(s, "stage_t1<0>(ca, so + 2 * STG, bx, b0, b2);", "stage_t1x<0, 0>(ca, so + 2 * STG, bx, b0, b2, xb);")
        s = R(s, "stage_t1<1>(ca, so + 3 * STG, bx, b0, b2);", "stage_t1x<1, 1>(ca, so + 3 * STG, bx, b0, b2, xb);")
        s = R(s, "const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;",
              "const bool o1 = ((tx ^ (tx >> 2)) & 1u) != 0, o2 = (tx & 2u) != 0;   // ms-b: odd g holds (up, gate)")
        return s

    def w2h(s):
        s = R(s, "float& b2, int lane, int warp, unsigned long long* tls = nullptr, int tai = 0) {",
              "float& b2, uint32_t& xa, uint32_t& xb, int lane, int warp, unsigned long long* tls = nullptr, int tai = 0) {")
        s = R(s, "stage_t1<0>(ca, so, bx, a0, a2);", "stage_t1x<0, H>(ca, so, bx, a0, a2, xa);")
        s = R(s, "stage_t1<0>(ca, so + STG, bx, b0, b2);", "stage_t1x<0, H>(ca, so + STG, bx, b0, b2, xb);")
        return s

    def w2p(s):
        s = R(s, "float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;", "float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;\nuint32_t xa = 0u, xb = 0u;")
        s = R(s, "w2_half<0>(ca, bx, mk, qq, row, pn0, have, a0, a2, b0, b2, lane, warp, tls, ai);",
              "w2_half<0>(ca, bx, mk, qq, row, pn0, have, a0, a2, b0, b2, xa, xb, lane, warp, tls, ai);")
        s = R(s, "stage_t1<0>(ca, so, bx, a0, a2);", "stage_t1x<0, 1>(ca, so, bx, a0, a2, xa);")
        s = R(s, "stage_t1<0>(ca, so + STG, bx, b0, b2);", "stage_t1x<0, 1>(ca, so + STG, bx, b0, b2, xb);")
        return s
    tail = _msb_seg(tail, "__device__ __forceinline__ int consume_w13_p(", "static_assert(!T1X_W2P", w13)
    tail = _msb_seg(tail, "__device__ __forceinline__ void w2_half(", "__device__ __forceinline__ void consume_w2_p(", w2h)
    tail = _msb_seg(tail, "__device__ __forceinline__ void consume_w2_p(", "__device__ __forceinline__ void prep_x(", w2p)
    # consumer addresses / per-lane Y template
    tail = R(tail, "ca.code = smem_u32(ring) + 2 * warp * GBB + 16 * lane;",
             "ca.code = smem_u32(ring) + (warp >> 3) * (STG / 2) + (warp & 7) * 1024 + 16 * lane;")
    tail = R(tail, "ca.scw = smem_u32(ring) + 2 * warp * GBB + ((lane & 3) >> 1) * GBB + 512 + 8 * g + 4 * (lane & 1);",
             "ca.scw = smem_u32(ring) + (warp >> 3) * (STG / 2) + 8192 + (warp & 7) * MSB_SWX + 4 * lane;\n"
             "{\n"
             "const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane % 3 : (lane == 30 ? 0 : 2);\n"
             "ca.scy = smem_u32(ring) + (warp >> 3) * (STG / 2) + 8192 + (warp & 7) * MSB_SWY + 4 * yj;\n"
             "ca.ysh = yt == 0 ? 28u : (yt == 1 ? 1u : 6u);\n"
             "ca.yc = yt == 2 ? 0x38003800u : 0x3A003A00u;\n"
             "}\n"
             "ca.c6 = 0x38000000u; ca.c5 = 0x3A000000u;")
    tail = R(tail, 'asm volatile("mov.u32 %0, %0;" : "+r"(ca.scw));',
             'asm volatile("mov.u32 %0, %0;" : "+r"(ca.scw));\n'
             'asm volatile("mov.u32 %0, %0;" : "+r"(ca.scy)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.ysh)); '
             'asm volatile("mov.u32 %0, %0;" : "+r"(ca.yc)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.c6)); '
             'asm volatile("mov.u32 %0, %0;" : "+r"(ca.c5));')
    return head + sep + tail


_CORE_SRC = _msb_patch(_CORE_SRC)

# ====================================================================================================
# ms2 (moex lane ms2): MS T == 1 w2 consumer bookkeeping cut, arm a (readable template; exact-text anchor)
# ====================================================================================================
_MS2_ARM = "a"

_MS2_W2 = """#if MS2_KC == 2
__device__ uint32_t ms2_kc[2] = {0x38000000u, 0x3A000000u};   // = CA c6 / c5 (scale_m6 exponent bases), never written
#endif
__device__ __forceinline__ uint2 ms2_ld2(const uint32_t* p) {
uint2 v;
asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ uint2 ms2_poll(uint2 v, const uint32_t* p, int h, int lane) {
if (cp_ready(v)) return v;
const long long t0 = clock64();
while (true) {
v = ms2_ld2(p);
if (cp_ready(v)) return v;
if (wd_fire(t0, 9, h, lane)) return v;
}
}
__device__ __forceinline__ void set_b_m(uint32_t (&bx)[32], uint2 v, const uint32_t (&mk)[8]) {
#pragma unroll
#if MS2_IM
for (int J = 0; J < 8; J++) { bx[2 * J] = opq(v.x * mk[J]); bx[2 * J + 1] = opq(v.y * mk[J]); }   // mk[J] in {0, 1}
#else
for (int J = 0; J < 8; J++) { bx[2 * J] = opq(v.x & mk[J]); bx[2 * J + 1] = opq(v.y & mk[J]); }
#endif
}
template <int H>
__device__ __forceinline__ void ms2_half(const CA& ca, uint32_t (&bx)[32], const uint32_t (&mk)[8], uint32_t bo, int ph,
uint2& pv, bool have, const uint32_t* rl, float& a0, float& a2, float& b0, float& b2,
uint32_t& xa, uint32_t& xb, int lane) {
// one half (2 ring stages = slots bo / 8 and bo / 8 + 1, same parity) of a w2 route; S50 w2_half with carried slot state
const uint32_t fs = ca.fb + bo, es = ca.eb + bo, so = bo * (uint32_t)(STG / 8);
const bool r0 = mbar_test_a(fs, ph), r1 = mbar_test_a(fs + 8u, ph);
#if !MS2_PH
if (!have) pv = ms2_ld2(rl + 1024 * H);
#endif
pv = ms2_poll(pv, rl + 1024 * H, H, lane);
set_b_m(bx, pv, mk);
if (!r0) mbar_wait_a(fs, ph);
if (!R4_SKIPMATH) stage_t1x<0, H>(ca, so, bx, a0, a2, xa);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, ph);
if (!R4_SKIPMATH) stage_t1x<0, H>(ca, so + STG, bx, b0, b2, xb);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
__device__ __forceinline__ void consume_w2_p(const Args& a, const Plan& pl, const CA& ca, const HA& ha, uint32_t (&bx)[32],
int q0, int nt13, const PF& pf, int lane, int warp, uint32_t redb, unsigned long long* tls = nullptr) {
static_assert(NSLOT == 8 && STG % 8 == 0, "ms2: route = 4 stages of an 8-slot ring");
const int nact = pl.nact;
// per-lane base of the inter rows (S50 ld_inter_cp offset); row r half h = lb + r * (D / 2) + h * 1024
const uint32_t* lb = a.inter + (size_t)pl.par * IWORDS + (warp * 4 + (lane & 3)) * 16 + 2 * (lane >> 2);
#if MS2_LP
asm volatile("" : "+l"(lb));
#endif
#if MS2_KC == 2
CA cb = ca;
cb.c6 = ms2_kc[0]; cb.c5 = ms2_kc[1];
#elif MS2_KC
CA cb = ca;
cb.c5 = __shfl_sync(0xffffffffu, ca.c5, 0); cb.c6 = __shfl_sync(0xffffffffu, ca.c6, 0);
#else
const CA& cb = ca;
#endif
uint32_t mk[8];
#pragma unroll
#if MS2_IM
for (int J = 0; J < 8; J++) mk[J] = opq((lane >> 2) == J ? 1u : 0u);
#else
for (int J = 0; J < 8; J++) mk[J] = opq((lane >> 2) == J ? 0xffffffffu : 0u);
#endif
uint2 pn0 = pf.v0, pn1 = pf.v1;
bool have = pf.have;
// ring state of the route's two halves: stage counter qq (half 0) and qq + 2 (half 1); slot byte offset 8 * (q & 7),
// parity (q / 8) & 1. qq advances by 4 per route: slot ^= 4, parity flips iff the slot had bit 2 set.
uint32_t bo0 = 8u * ((uint32_t)q0 & 7u);
int ph0 = (q0 >> 3) & 1;
#if MS2_B
#else
uint32_t bo1 = 8u * (((uint32_t)q0 + 2u) & 7u);
int ph1 = ((q0 + 2) >> 3) & 1;
#endif
int qp = (nt13 + 1) >> 1;
const uint32_t* rl = lb + (size_t)pl.roff[0] * (D / 2);
#if MS2_PH
if (!have && nact > 0) { pn0 = ms2_ld2(rl); pn1 = ms2_ld2(rl + 1024); }
#endif
for (int ai = 0; ai < nact; ai++, qp++) {
#if MS2_B
const uint32_t bo1 = (bo0 + 16u) & 63u;
const int ph1 = ph0 ^ (int)((bo0 + 16u) >> 6);
#endif
float a0 = 0.f, a2 = 0.f, b0 = 0.f, b2 = 0.f;
uint32_t xa = 0u, xb = 0u;
ms2_half<0>(cb, bx, mk, bo0, ph0, pn0, have, rl, a0, a2, b0, b2, xa, xb, lane);
{
const uint32_t fs = cb.fb + bo1, es = cb.eb + bo1, so = bo1 * (uint32_t)(STG / 8);
const bool r0 = mbar_test_a(fs, ph1), r1 = mbar_test_a(fs + 8u, ph1);
#if !MS2_PH
if (!have) pn1 = ms2_ld2(rl + 1024);
#endif
pn1 = ms2_poll(pn1, rl + 1024, 1, lane);
set_b_m(bx, pn1, mk);
have = ai + 1 < nact;
if (have) {
rl = lb + (size_t)pl.roff[ai + 1] * (D / 2);
pn0 = ms2_ld2(rl); pn1 = ms2_ld2(rl + 1024);
}
if (!r0) mbar_wait_a(fs, ph1);
if (!R4_SKIPMATH) stage_t1x<0, 1>(cb, so, bx, a0, a2, xa);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, ph1);
if (!R4_SKIPMATH) stage_t1x<0, 1>(cb, so + STG, bx, b0, b2, xb);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
ph0 ^= (int)(bo0 >> 5); bo0 ^= 32u;
#if !MS2_B
ph1 ^= (int)(bo1 >> 5); bo1 ^= 32u;
#endif
const uint32_t tx = threadIdx.x;
const bool o1 = (tx & 1u) != 0, o2 = (tx & 2u) != 0;
const float k0 = o1 ? a2 : a0, k1 = o1 ? b2 : b0, s0 = o1 ? a0 : a2, s1 = o1 ? b0 : b2;
const float u0 = k0 + __shfl_xor_sync(0xffffffffu, s0, 1), u1 = k1 + __shfl_xor_sync(0xffffffffu, s1, 1);
const float k = o2 ? u1 : u0, sv = o2 ? u0 : u1;
hand_pair_t(ha, redb + 4 * tx, qp, k + __shfl_xor_sync(0xffffffffu, sv, 2), lane);
}
}
"""


def _ms2_patch(src):
    k = src.index("// ---- r11_bs1:")
    h, t = src[:k], src[k:]
    a0 = "template <int H>\n__device__ __forceinline__ void w2_half("
    b0 = "template <bool ONE>\n__device__ __forceinline__ void prep_x("
    if t.count(a0) != 1 or t.count(b0) != 1:
        raise AssertionError("ms2 anchors")
    a, b = t.index(a0), t.index(b0)
    s0 = "__device__ __forceinline__ void set_b_m("
    if t.count(s0) != 1 or not (a - 400 < t.index(s0) < a):
        raise AssertionError("ms2 set_b_m anchor")
    sb = t.index(s0)
    old = t[sb:b]
    if __import__("hashlib").sha256(old.encode()).hexdigest()[:16] != "f567d89781f689d3":
        raise AssertionError("ms2: w2 block is not S50's")
    pcs = _MS2_ARM.split(",")
    defs = "#define MS2_B %d\n#define MS2_LP %d\n#define MS2_KC %d\n#define MS2_PH %d\n" % ("b" in pcs, "lp" in pcs, 2 if "dc" in pcs else int("kc" in pcs), "ph" in pcs) + "#define MS2_IM %d\n" % ("im" in pcs)
    t = t[:sb] + defs + _MS2_W2 + t[b:]
    return h + t + ""


_CORE_SRC = _ms2_patch(_CORE_SRC)


# cx_msx: transpose only the epoch-tagged MS norm-exchange scratch.
# Mapping is bijective on 128 CTA indices x 32 route indices. Epoch and
# sum arithmetic are unchanged. All T>=2 paths and the codec fallback stay original.
def _cx_msx_patch(src):
    head, sep, tail = src.partition("namespace moet1x4v {")
    assert sep and "namespace moet1x4v {" not in tail
    def R(old, new, count):
        nonlocal tail
        assert tail.count(old) == count, (tail.count(old), count, old)
        tail = tail.replace(old, new)
    tile = 1
    if tile != 1:
        helper = ("\n__device__ __forceinline__ int cx_msx_idx(int c, int r) { "
                  "return (c / %d) * (%d * 32) + r * %d + c %% %d; }\n" % (tile, tile, tile, tile))
        tail = helper + tail
        R("c * 32 + r0 + col", "cx_msx_idx(c, r0 + col)", 1)
        R("c * 32 + r0", "cx_msx_idx(c, r0)", 2)
        R("(lane + 32 * k) * 32 + rb + q", "cx_msx_idx(lane + 32 * k, rb + q)", 2)
        R("(lane + 32 * k) * 32 + r", "cx_msx_idx(lane + 32 * k, r)", 4)
        R("a.arrive + 2 + lane * 32", "a.arrive + 2", 1)
        R("padd_(pb, k * 1024 + q)", "pb + cx_msx_idx(lane + 32 * k, q)", 2)
    if True:
        if tile != 1:
            R("int cx_msx_idx(int c, int r)", "unsigned cx_msx_idx(unsigned c, unsigned r)", 1)
        i = tail.index("__device__ __noinline__ float route_total(")
        j = tail.index("__device__ __forceinline__ const unsigned long long* padd_", i)
        part = tail[i:j]
        assert part.count("pl.epoch") == 2
        part = part.replace("pl.epoch", "cx_epoch")
        part = part.replace("const unsigned long long* part = a.arrive + 2;", "const unsigned cx_epoch = pl.epoch;\nconst unsigned long long* part = a.arrive + 2;")
        if tile == 1:
            assert part.count("part + (lane + 32 * k) * 32 + r") == 2
            part = part.replace("part + (lane + 32 * k) * 32 + r", "part + (unsigned)((lane + 32 * k) * 32 + r)")
        tail = tail[:i] + part + tail[j:]
    if 0:
        R("#define R4_KSLOW 0", "#define R4_KSLOW 0", 1)
    if False:
        i = tail.index("__device__ __noinline__ float route_total(")
        j = tail.index("__device__ __forceinline__ const unsigned long long* padd_", i)
        part = tail[i:j]
        assert part.count("if (__all_sync(0xffffffffu, okv)) break;") == 1
        part = part.replace("if (__all_sync(0xffffffffu, okv)) break;", "if (okv) break;")
        part = part.replace("float sum =", "__syncwarp();\nfloat sum =")
        tail = tail[:i] + part + tail[j:]
    if 0:
        anchor = "if (lane == 0) st_relaxed64(a.arrive + 2 + " + ("cx_msx_idx(c, r0)" if tile != 1 else "c * 32 + r0") + ", ((unsigned long long)pl.epoch << 32) | __float_as_uint(cs));"
        R(anchor, "if (c == 127 && ai == nact - 1) { const unsigned long long start = clock64(); while (clock64() - start < 0) { asm volatile(\"\" ::: \"memory\"); } }\n" + anchor, 1)
    if False:
        i = tail.index("__device__ __noinline__ float route_total(")
        j = tail.index("__device__ __forceinline__ const unsigned long long* padd_", i)
        part = tail[i:j]
        assert part.count("while (true)") == 1
        tail = tail[:i] + part.replace("while (true)", "while (false) /* INCORRECT POSITIVE CONTROL */") + tail[j:]
    if True:
        R("__device__ __noinline__ float route_total(", "__device__ __forceinline__ float route_total(", 1)
    if False:
        R("__device__ __noinline__ void route_total2(", "__device__ __forceinline__ void route_total2(", 1)
    if False:
        R("ld_relaxed64(padd_(pb, k * 1024 + q))", "ld_relaxed64(pb + (unsigned)(k * 1024 + q))", 2)
    tail += "\n// cx_msx build tag: decoder_inline\n"
    return head + sep + tail

_CORE_SRC = _cx_msx_patch(_CORE_SRC)

# cx_msdq exact word decode: dq7
def _cx_msdq_patch(src):
    head, sep, tail = src.partition("namespace moet1x4v {")
    assert sep
    old = r'''const uint32_t M = 0x81C081C0u;
r0 = w & M;
r1 = (w << 3) & M;
r2 = (w << 6) & M;
r3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & M;'''
    new = r'''const uint32_t M = 0x81C081C0u;
const uint32_t v = __funnelshift_l(w, w, 3);
uint32_t t1, t2;
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));
r0 = w & M;
r1 = v & M;
r2 = t1 * 0x80000020u;
r3 = __funnelshift_l(t2, t2, 11);'''
    assert tail.count(old) == 1
    return head + sep + tail.replace(old, new) + '\n// cx_msdq dq7 \n'
_CORE_SRC = _cx_msdq_patch(_CORE_SRC)

_BIND = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
extern "C" int moe_t1x4_launch(const moet1x4::Args* hp, int grid, cudaStream_t stream, int pdl);
void moe_t1x4_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pen,
                torch::Tensor x, torch::Tensor prew, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls,
                torch::Tensor inter, torch::Tensor arrive, torch::Tensor out, int64_t grid, int64_t pdl, int64_t prenorm,
                torch::Tensor eflag) {
  moet1x4::Args a{};
  a.w13 = w13.data_ptr<uint8_t>(); a.w2 = w2.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>(); a.gs2 = gs2.data_ptr<float>(); a.pen = pen.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); a.prew = prew.data_ptr<float>();
  a.ids = ids.data_ptr<int>(); a.tw = tw.data_ptr<float>(); a.local_start = ls.data_ptr<int>();
  a.inter = reinterpret_cast<uint32_t*>(inter.data_ptr<int>());
  a.arrive = reinterpret_cast<unsigned long long*>(arrive.data_ptr<int64_t>());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.tl = nullptr;
  a.ybuf = nullptr;
  a.eflag = eflag.numel() > 0 ? reinterpret_cast<const unsigned long long*>(eflag.data_ptr<int64_t>()) : nullptr;
  a.T = (int)x.size(0); a.prenorm = (int)prenorm;
  TORCH_CHECK(a.T >= 1 && a.T <= 4, "moe_t1x_r4 handles 1..4 tokens");
  TORCH_CHECK(grid >= 128, "moe_t1x_r4 needs >= 128 CTAs (CTA c owns output dims 32c .. 32c + 31)");
  int err = moe_t1x4_launch(&a, (int)grid, c10::cuda::getCurrentCUDAStream(), (int)pdl);
  TORCH_CHECK(err == 0, "moe_t1x_r4 launch failed: ", err);
}
"""
_CPP = ("void moe_t1x4_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pen, "
        "torch::Tensor x, torch::Tensor prew, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls, torch::Tensor inter, "
        "torch::Tensor arrive, torch::Tensor out, int64_t grid, int64_t pdl, int64_t prenorm, torch::Tensor eflag);")

_MODS = {}
MAX_T = 4


def _load():
    if "t1x4" not in _MODS:
        from torch.utils.cpp_extension import load_inline
        _MODS["t1x4"] = load_inline("okc_ms17_t1x_" + __import__("hashlib").sha256((_CORE_SRC + _BIND).encode()).hexdigest()[:16], cpp_sources=_CPP, cuda_sources=_CORE_SRC + _BIND,
                                  functions=["moe_t1x4_run"], extra_cflags=["-O3", "-std=c++20"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                     "--use_fast_math", "-DR4_INFL=4", "-Xptxas", "--register-usage-level=0"], verbose=False)
    return _MODS["t1x4"]


                                                                                    
                                                                                                       
                                                                                                                 
                                                                                                                  
_D2 = {0: ((6, 7, 8, 15), (22, 23, 24, 31)), 1: ((3, 4, 5, 12), (19, 20, 21, 28)), 2: ((0, 1, 2, 9), (16, 17, 18, 25)),
       3: ((13, 14, 10, 11), (29, 30, 26, 27))}


def _src_table(layout):
    tab = {}
    for h in range(2):
        for q in range(4):
            o = h + 2 * (q // 2)
            hh = q % 2
            for bit in range(4):
                p = (15 if bit == 3 else 6 + bit) + 16 * hh                                     
                if layout == "d2":
                    src = _D2[o][hh][bit]
                elif o == 0:
                    src = p
                elif o == 1:
                    src = (p + 4) % 32
                elif o == 2:
                    src = p - 6
                else:
                    src = p - 2 if (p % 16) in (6, 7, 15) else (p + 6) % 32
                tab[(h, q, bit)] = src
    assert sorted(tab.values()) == list(range(32))
    return tab


_SRC = {k: _src_table(k) for k in ("r3", "d2")}


def _codes(packed):
    p = packed.view(torch.uint8)
    return torch.stack((p & 15, p >> 4), dim=-1).flatten(-2)


def _scale_codes(sf):
    ''
    v = sf.float()
    neg = v < 0
    a = v.abs()
    zero = (a == 0) | ~torch.isfinite(a)
    m, ex = torch.frexp(torch.where(zero, torch.ones_like(a), a))
    E = ex.to(torch.int32) - 1
    M = ((2 * m - 1) * 8).round().to(torch.int32)
    y = ((E + 16) << 3) | M
    assert int(y.max()) < 256 and int(y[~zero].min()) > 7
    y = torch.where(zero, torch.zeros_like(y), y)
    return y.to(torch.uint8), neg, zero


_LUT = {}


def _lut(dev, layout):
    ''
    if (dev, layout) not in _LUT:
        lut = torch.zeros((8, 16), dtype=torch.int64)
        for h in range(2):
            for q in range(4):
                for code in range(16):
                    v = 0
                    for bit in range(4):
                        if (code >> bit) & 1:
                            v |= 1 << _SRC[layout][(h, q, bit)]
                    lut[h * 4 + q, code] = v
        _LUT[(dev, layout)] = lut.flatten().to(dev)
    return _LUT[(dev, layout)]


def _repack(packed, sf, rows, layout):
    ''
    tiles = rows.shape[0]
    dev = packed.device
    c = _codes(packed[rows.flatten()]).view(tiles, 16, 256, 16)                     
    y, neg, zero = _scale_codes(sf[rows.flatten()])
    y, neg, zero = y.view(tiles, 16, 256), neg.view(tiles, 16, 256), zero.view(tiles, 16, 256)
    c = torch.where(zero[..., None], torch.zeros_like(c), c)
    c = torch.where(neg[..., None], c ^ 8, c)
                                                                   
    c = c.view(tiles, 2, 8, 64, 4, 4, 4).permute(0, 3, 4, 2, 5, 1, 6).reshape(tiles, 64, 4, 8, 4, 8)
    slot = torch.arange(8, device=dev, dtype=torch.int64) * 16
    word = _lut(dev, layout)[c.to(torch.int64) + slot].sum(-1)                                                    
    word = word.permute(0, 1, 3, 4, 2).contiguous()                          
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    codes = word.view(torch.uint8).view(tiles, 64, 512)
                                                     
    ys = y.view(tiles, 2, 8, 64, 2, 2).permute(0, 3, 2, 4, 1, 5).contiguous().view(tiles, 64, 64)
    return torch.cat((codes, ys), dim=-1).contiguous().view(tiles, TILE)


def repack_experts(w13, w13_sf, w2, w2_sf, experts, layout="d2"):
    ''
    dev = w13.device
    i = torch.arange(512, device=dev)
    g8 = torch.arange(8, device=dev)
    rows13 = torch.cat(((8 * i)[:, None] + g8, (4096 + 8 * i)[:, None] + g8), dim=1)             
    rows2 = (16 * torch.arange(256, device=dev))[:, None] + torch.arange(16, device=dev)
    o13 = torch.empty((len(experts), 512, TILE), dtype=torch.uint8, device=dev)
    o2 = torch.empty((len(experts), 256, TILE), dtype=torch.uint8, device=dev)
    for k, e in enumerate(experts):
        o13[k] = _repack(w13[e], w13_sf[e], rows13, layout)
        o2[k] = _repack(w2[e], w2_sf[e], rows2, layout)
    return o13, o2


def prep(weights):
    ''
    dev = weights["w13"].device
    w13, w2 = repack_experts(weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"], list(range(32)))
    st = make_state(w13, w2, weights["w13_gs"], weights["w2_gs"], weights["post_expert_norm"], dev,
                    pre_norm=weights.get("pre_expert_norm"))
    torch.cuda.synchronize()
    return st


def make_state(w13, w2, gs13, gs2, post_norm, dev, pre_norm=None):
    st = {
        "w13": w13, "w2": w2,
        "gs13": (gs13.float()[:32] * 2.0 ** 77).contiguous(), "gs2": (gs2.float()[:32] * 2.0 ** 77).contiguous(),
        "pen": (1.0 + post_norm.float()).contiguous(),
        "prew": (1.0 + pre_norm.float()).contiguous() if pre_norm is not None else torch.ones(D, device=dev),
                                                                                                                      
        "r4_inter": torch.full((2 * 32 * D // 2,), SENT, dtype=torch.int32, device=dev),
                                                                                                                             
        "r4_arrive": torch.zeros((2 + 128 * 32 + 2,), dtype=torch.int64, device=dev),
                                                                                                        
        "eflag": torch.full((MAX_T,), -1, dtype=torch.int64, device=dev),
        "noef": torch.empty((0,), dtype=torch.int64, device=dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "pdl": 1,
    }
    _load()
    return st


def _run(x, ids, tw, local_start, st, prenorm, eflag=None):
    T = x.shape[0]
    if not 1 <= T <= MAX_T:
        raise ValueError(f"moe_t1x_r4 handles 1..{MAX_T} tokens (got {T})")
    out = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    _load().moe_t1x4_run(st["w13"], st["w2"], st["gs13"], st["gs2"], st["pen"], x.contiguous(), st["prew"],
                       ids.contiguous(), tw.contiguous(), local_start, st["r4_inter"], st["r4_arrive"], out,
                       st["grid"], st["pdl"], prenorm, eflag if eflag is not None else st["noef"])
    return out


def moe(xm, ids, tw, local_start, st, eflag=None):
    ''
    return _run(xm, ids, tw, local_start, st, 0, eflag)


def moe_p(p, ids, tw, local_start, st, eflag=None):
    ''
    return _run(p, ids, tw, local_start, st, 1, eflag)


# ====================================================================================================
# component moe_big_w4r (prefix mb_)
# ====================================================================================================
''
import hashlib
import os

import torch
from torch.utils.cpp_extension import load_inline

mb_D = 4096
NLOC = 32
BZ = 22                                                                         
GS_FIX = 2.0 ** (29 - BZ)
GSC_FIX = GS_FIX * 2.0 ** 7   # r12 bytes: codec scale exponent field = s24's - 7
NVAR = (8, 16, 24)
MAXR = 2304                                                  
MSK = 0x81C081C0
                                                                               
POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
    (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
    (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
    (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
}
IMAD_P, IMAD_K = 0x001B001B, (1 << 3) + (1 << 8) + (1 << 14)

MODE = 0                                                                                                           
DEFS = ""                                                                                                                                   
FLAGS_ADD = 0                                    

CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 4
#endif
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_CONS
#define MBG_CONS 0
#endif
#ifndef MBG_TKREL
#define MBG_TKREL 1
#endif
#ifndef MBG_EPF
#define MBG_EPF 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
#ifndef N1_FC
#define N1_FC 1
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 8;
constexpr int XSLOT = 16384;
#ifndef MBG_XST
#define MBG_XST 2
#endif
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int NLOC = 32;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_FK = OFF_LOC + MAXR;
constexpr int OFF_CNTW = OFF_FK + MAXR * 2;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_BAR = OFF_ITEM + IR * IRW * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W2RL = (size_t)NLOC * 16 * 16 * SSTR;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) { return 8 * (nb + 1); }
__host__ __device__ constexpr int kx_of(int np) { return np <= 8 ? 16 : (np <= 16 ? 8 : 4); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ int ld_sh_u16(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(addr)); return (int)v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma0f(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf_lo(uint32_t r) {
uint32_t d; asm("mul.lo.u32 %0, %1, 65536;" : "=r"(d) : "r"(r)); return __uint_as_float(d);
}
__device__ __forceinline__ float bf_hi(uint32_t r) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x3F800000u)); return __uint_as_float(d);
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t hm64(uint32_t a) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x5F805F80u)); return r;
}
__device__ __forceinline__ uint4 hmul64(uint4 v) { return make_uint4(hm64(v.x), hm64(v.y), hm64(v.z), hm64(v.w)); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void mma_k64f(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t R0, uint32_t R1, const uint4 (&bhh)[2][N / 8]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy);
struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs,
uint32_t fka, const float (&pw)[4]) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
float sq[N / 4];
#pragma unroll
for (int i = 0; i < N / 4; ++i) sq[i] = 0.f;
int fr[N / 4];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
fr[2 * j] = tok < n ? ld_sh_u16(fka + 2 * (slot0 + tok)) : 0;
fr[2 * j + 1] = tok + 1 < n ? ld_sh_u16(fka + 2 * (slot0 + tok + 1)) : 0;
}
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const float p0 = pw[2 * b], p1 = pw[2 * b + 1];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (tok + h < n) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
sq[2 * j + h] += f0 * f0 + f1 * f1;
}
}
}
}
#pragma unroll
for (int i = 0; i < N / 4; ++i) {
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 4);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 8);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 16);
}
if (g == 0) {
const int u = mg * 8 + cw * 4 + wl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) p.ssq[(size_t)fr[2 * j] * 128 + u] = sq[2 * j];
if (tok + 1 < n) p.ssq[(size_t)fr[2 * j + 1] * 128 + u] = sq[2 * j + 1];
}
}
}
}
#if MBG_CONS == 1
template <int N>
__device__ __forceinline__ void mma_k64_rev(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int h = 1 - hh;
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
const int u = 1 - uu, s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#endif
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
{
const int g = lane >> 2, t = lane & 3;
uint4 fa[2][N / 8], fb[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
fa[h][i] = ld_sh_u4(xb + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
fb[h][i] = ld_sh_u4(xb + xhalf + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
}
mma_k64f<N>(acc0, acc1, qa0, qa1, R0a, R1a, fa);
mma_k64f<N>(acc0, acc1, qb0, qb1, R0b, R1b, fb);
}
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}

__device__ __forceinline__ void mma_cp(float (&d0)[4], float (&d1)[4], const uint4 q0, const uint4 q1, const uint4 (&f)[2]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq_raw(w0[s]), A1 = dq_raw(w1[s]);
const uint32_t b0 = u ? f[h].z : f[h].x, b1 = u ? f[h].w : f[h].y;
if (s == 0) { mma0f(d0, A0, b0, b1); mma0f(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
}
__device__ __forceinline__ void cons_stage_cp(float (&ac)[8], uint4 (&fa)[2], uint4 (&fb)[2], uint32_t wb, uint32_t xb,
uint32_t xhalf, bool pa, bool pb, uint32_t bo0, uint32_t bo1, uint32_t offx,
uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x58005800u), R1a = lop3_m6(cx << 4, 0x5A005A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x5A005A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
if (pa) { fa[0] = ld_sh_u4(xb + bo0); fa[1] = ld_sh_u4(xb + bo1); }
if (pb) { fb[0] = ld_sh_u4(xb + xhalf + bo0); fb[1] = ld_sh_u4(xb + xhalf + bo1); }
float da0[4], da1[4], db0[4], db1[4];
mma_cp(da0, da1, qa0, qa1, fa);
mma_cp(db0, db1, qb0, qb1, fb);
const float s0al = bf_lo(R0a), s0ah = bf_hi(R0a), s1al = bf_lo(R1a), s1ah = bf_hi(R1a);
const float s0bl = bf_lo(R0b), s0bh = bf_hi(R0b), s1bl = bf_lo(R1b), s1bh = bf_hi(R1b);
ac[0] = fmaf(s0bl, db0[0], fmaf(s0al, da0[0], ac[0]));
ac[1] = fmaf(s0bl, db0[1], fmaf(s0al, da0[1], ac[1]));
ac[2] = fmaf(s0bh, db0[2], fmaf(s0ah, da0[2], ac[2]));
ac[3] = fmaf(s0bh, db0[3], fmaf(s0ah, da0[3], ac[3]));
ac[4] = fmaf(s1bl, db1[0], fmaf(s1al, da1[0], ac[4]));
ac[5] = fmaf(s1bl, db1[1], fmaf(s1al, da1[1], ac[5]));
ac[6] = fmaf(s1bh, db1[2], fmaf(s1ah, da1[2], ac[6]));
ac[7] = fmaf(s1bh, db1[3], fmaf(s1ah, da1[3], ac[7]));
}
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
const int g = lane >> 2, t = lane & 3, tp = rec[4];
const bool pa = tp == 1 ? g == 2 * t : (g >> 1) == t;
const bool pb = tp == 1 ? g == 2 * t + 1 : (g >> 1) == t;
const int tau = tp == 1 ? 0 : (g & 1);
const uint32_t bo0 = (uint32_t)(tau * 128 + (((2 * t) ^ tau) << 4));
const uint32_t bo1 = (uint32_t)(tau * 128 + (((2 * t + 1) ^ tau) << 4));
float ac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) ac[i] = 0.f;
uint4 fa[2], fb[2];
#pragma unroll
for (int h = 0; h < 2; ++h) { fa[h] = make_uint4(0u, 0u, 0u, 0u); fb[h] = make_uint4(0u, 0u, 0u, 0u); }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x58005800u : 0x5A005A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(ac, fa, fb, wbase + rg.ws * WBYTES, xb, xhalf, pa, pb, bo0, bo1, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
float acc0[4], acc1[4];
acc0[0] = tp == 1 ? ac[0] + ac[1] : ac[0]; acc0[1] = ac[1];
acc0[2] = tp == 1 ? ac[2] + ac[3] : ac[2]; acc0[3] = ac[3];
acc1[0] = tp == 1 ? ac[4] + ac[5] : ac[4]; acc1[1] = ac[5];
acc1[2] = tp == 1 ? ac[6] + ac[7] : ac[6]; acc1[3] = ac[7];
#pragma unroll
for (int f = 0; f < 4; ++f) {
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 1); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 1);
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 2); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 2);
}
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
if (rec[0] == 1) {
const float gu = gs * 18446744073709551616.0f;
const int cw = ug >> 2, wl = ug & 3, n = rec[4];
if (t == 0) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (rec[2] * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)rec[3] * 4096 + col;
dst[0] = __float2bfloat16_rn(silu_mul(gs * a[0], gu * a[2]));
if (n > 1) dst[4096] = __float2bfloat16_rn(silu_mul(gs * a[1], gu * a[3]));
}
}
} else {
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}
}
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int slot0,
int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = 16, NP = 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* r0 = p.xm + (size_t)toks[slot0] * 4096 + c * 8;
const __nv_bfloat16* r1 = p.xm + (size_t)toks[slot0 + (n > 1 ? 1 : 0)] * 4096 + c * 8;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
uint4 v[4];
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) v[m] = ld_cg_u4((j ? r1 : r0) + (kb0 + kbl) * 64);
}
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) st_sh_u4(dst0 + (uint32_t)((kbl * NP + j) * 128 + ((c ^ j) << 4)), hmul64(v[m]));
}
mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
#if MBG_FCF
__device__ __forceinline__ void fused_combine(const Params& p, uint32_t sbase, int cwi, int lane, int tot2) {
const int NQ = p.T * 16, G = (int)gridDim.x, wi = cwi & 7;
const bool worker = cwi < 8;
const uint32_t rsm = sbase + OFF_XCH + (uint32_t)wi * 32;
const int q0 = wi * G + (int)blockIdx.x;
const int ls = ld_cg_s32(p.lstart);
float pw[8];
bool lok = false;
float twk = 0.f;
if (q0 < NQ) {
const int t = q0 >> 4;
if (worker) {
const int c0 = (q0 & 15) * 256 + lane * 8;
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
} else {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
}
#if MBG_TL2
if (p.dbg && worker && lane == 0 && q0 < NQ && (q0 & 15) == 0) p.dbg[132 * 128 + (q0 >> 4) * 4] = gtimer();
#endif
if (cwi == 0 && lane == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 34) < (unsigned)tot2) { __nanosleep(128); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(2, NCW * 32);
#pragma unroll 1
for (int base = 0; base < NQ; base += 8 * G) {
const int q = base + q0;
const bool has = q < NQ;
const int t = q >> 4, c0 = (q & 15) * 256 + lane * 8;
uint4 u[8];
if (worker) {
if (has) {
if (base) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const __nv_bfloat16* yr = p.y + (size_t)(t * 8) * 4096 + c0;
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ld_cg_u4(yr + k * 4096);
}
} else if (has) {
if (base) {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
const float* qp = p.ssq + (size_t)(t * 8 + (lane >> 2)) * 128 + (lane & 3) * 32;
uint4 qv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) qv[i] = ld_cg_u4(qp + 4 * i);
float qs = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i)
qs += (__uint_as_float(qv[i].x) + __uint_as_float(qv[i].y)) + (__uint_as_float(qv[i].z) + __uint_as_float(qv[i].w));
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
if ((lane & 3) == 0) st_sh_f32(rsm + (lane >> 2) * 4, lok ? rsqrtf(qs * (1.f / 4096.f) + 1e-8f) * twk : 0.f);
}
named_sync(2, NCW * 32);
if (worker && has) {
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = ld_sh_f32(rsm + k * 4);
const bool lk = r != 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
named_sync(2, NCW * 32);
}
}
#endif
__device__ __forceinline__ void bulk_pf(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __noinline__ void early_pf(const uint8_t* w13, const __nv_bfloat16* xm, int T, int epf, const int* cnt, int* scr,
int lane) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
scr[gt + __popc(eq & ((1u << lane) - 1u))] = lane;
__syncwarp();
const int er = scr[lane];
__syncwarp();
const int ntr = (__shfl_sync(FULL, c, er) + NMAX - 1) / NMAX;
int s = 32 * ntr;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, s, d); if (lane >= d) s += yv; }
const int cur = (int)blockIdx.x;
const int r = __popc(__ballot_sync(FULL, s <= cur));
const int rr = r < 32 ? r : 31;
const int e = __shfl_sync(FULL, er, rr), ntl = __shfl_sync(FULL, ntr, rr);
const int lo = cur - __shfl_sync(FULL, s - 32 * ntr, rr);
if (r < 32 && ntl > 0 && lane < (epf & 7)) {
const int mg = ntl == 1 ? lo : lo / ntl;
bulk_pf(w13 + (((size_t)e * 32 + mg) * 16 + (size_t)lane) * SSTR, SBLK);
}
if ((epf & 8) && lane == 31 && cur < T) bulk_pf(xm + (size_t)cur * 4096, 8192);
}
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
#if MBG_TKREL
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
#else
__threadfence();
if (lane < n) atomicAdd(tokc + toks[slot0 + lane], (unsigned)u);
#endif
}
#if N1_FC
__device__ __noinline__ void n1_reader3(const __nv_bfloat16* y, const float* ssq, const int* ids, const int* lstart, const float* tw,
const float* postw, __nv_bfloat16* out, unsigned* tokc, unsigned long long* dbg, int t, uint32_t rsm,
int cwi, int lane, int dry) {
const unsigned FULL = 0xffffffffu;
const int ls = ld_cg_s32(lstart);
const int idl = lane < 8 ? ld_cg_s32(ids + t * 8 + lane) : 0;
const float twl = lane < 8 ? ld_cg_f32(tw + t * 8 + lane) : 0.f;
const unsigned lm = __ballot_sync(FULL, lane < 8 && ((idl - ls) & 255) < 32);
const int R = __popc(lm);
const int c0 = cwi * 256 + lane * 8;
const float4 pa = __ldg(reinterpret_cast<const float4*>(postw + c0)), pb = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
rsm += dry ? 0u : 64u;
int ks = 8;
if (cwi < R) {
unsigned m = lm;
for (int i = 0; i < cwi; ++i) m &= m - 1u;
ks = __ffs(m) - 1;
}
uint4 v[8];
#pragma unroll
for (int k = 0; k < 8; ++k) v[k] = make_uint4(0u, 0u, 0u, 0u);
unsigned pend = lm;
const long long tq = clock64();
while (pend) {
bool rdy = false;
if (lane < 8 && ((pend >> lane) & 1u)) rdy = dry || ld_acquire(tokc + t * 8 + lane) >= 128u;
const unsigned nm = __ballot_sync(FULL, rdy);
__syncwarp();
if (nm) {
#pragma unroll
for (int k = 0; k < 8; ++k) if ((nm >> k) & 1u) v[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
if ((nm >> ks) & 1u) {
const float twk = __shfl_sync(FULL, twl, ks);
const uint4 qv = ld_cg_u4(ssq + (size_t)(t * 8 + ks) * 128 + lane * 4);
const float S = (__uint_as_float(qv.x) + __uint_as_float(qv.y)) + (__uint_as_float(qv.z) + __uint_as_float(qv.w));
const float b1 = __shfl_down_sync(FULL, S, 1), b2 = __shfl_down_sync(FULL, S, 2), b3 = __shfl_down_sync(FULL, S, 3);
float Q = ((S + b1) + b2) + b3;
Q += __shfl_xor_sync(FULL, Q, 4);
Q += __shfl_xor_sync(FULL, Q, 8);
Q += __shfl_xor_sync(FULL, Q, 16);
if (lane == 0) st_sh_f32(rsm + 4 * ks, rsqrtf(Q * (1.f / 4096.f) + 1e-8f) * twk);
}
pend &= ~nm;
} else {
__nanosleep(32);
if (clock64() - tq > (1ll << 31)) __trap();
}
}
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0 && !dry) dbg[132 * 128 + t * 4 + 1] = gtimer();
#else
(void)dbg;
#endif
named_sync(7, NCW * 32);
if (cwi == 0 && lane < 8 && ((lm >> lane) & 1u) && !dry) tokc[t * 8 + lane] = 0u;
const float pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if ((lm >> k) & 1u) {
const float r = ld_sh_f32(rsm + 4 * k);
const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
a[2 * i] = __fadd_rn(a[2 * i], __fmul_rn(__fmul_rn(__uint_as_float(w[i] << 16), pw[2 * i]), r));
a[2 * i + 1] = __fadd_rn(a[2 * i + 1], __fmul_rn(__fmul_rn(__uint_as_float(w[i] & 0xFFFF0000u), pw[2 * i + 1]), r));
}
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
if (!dry) *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
#endif
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
uint16_t* fkk = reinterpret_cast<uint16_t*>(sm + OFF_FK);
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
#if MBG_TLBW
if (tid >= 128 && tid < 128 + MBG_TLBW) {
const int G = (int)gridDim.x;
constexpr int P13 = (NLOC * 32 * KBN * CHUNK) >> 21, P2 = (NLOC * 16 * KBN * CHUNK) >> 21;
for (int pg = (int)blockIdx.x + G * (tid - 128); pg < P13 + P2; pg += G * MBG_TLBW) {
const uint8_t* a = pg < P13 ? p.w13 + ((size_t)pg << 21) : p.w2 + ((size_t)(pg - P13) << 21);
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
__syncthreads();
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
__syncthreads();
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
#if MBG_TL5
long long k0 = clock64();
#endif
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (c + nt - 1) / nt;
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (c + p.nmax2 - 1) / p.nmax2;
const int tc2 = nt2 <= 1 ? c : (c + nt2 - 1) / nt2;
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
#if MBG_TL5
long long k3 = clock64();
#endif
const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.head2) {
int f2 = 16 * ntr2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, f2, d); if (lane >= d) f2 += y2; }
int h2 = p.head2;
if (h2 < 0) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = m % g16;
h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0;
if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128);   // moe2 tail rule (pod sweep)
}
if (f2 <= __shfl_sync(FULL, f2, 31) - h2) r2 = 0;
}
i2 = (16 * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = (16 * ntr2) << r2;
s2 = i2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = 0; uint32_t wph = 0;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 1;
} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
const int r = __popc(__ballot_sync(FULL, s2 <= i2c));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = i2c - __shfl_sync(FULL, s2 - i2, r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 2;
}
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n; rec[5] = (n - 1) >> 3;
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
if (ph) {
const uint8_t* src = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TL3
if (p.dbg && it < 30) reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4)[4] = (uint32_t)(gtimer() - tentry);
#endif
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS;
for (int st = 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
#if MBG_MODE & 8
mbar_arrive(B_WF + 8 * ws); (void)src; (void)polw;
#else
mbar_expect_tx(B_WF + 8 * ws, SBLK);
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * SSTR, SBLK, B_WF + 8 * ws, polw);
(void)U; (void)KPS;
#endif
if (++ws == WST) { ws = 0; wph ^= 1; }
}
}
}
__syncwarp();
if (!ph) break;
}
return;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
#if MBG_EPF
if (p.epf) early_pf(p.w13, p.xm, p.T, p.epf, cnt, reinterpret_cast<int*>(sm + OFF_XCH), lane);
#endif
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, fkk, slot0, nit, 8 >> rl, lane);
#if MBG_FCF
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(ph == 1 ? p.ctrl + 2 + e : p.ctrl + 34, ph == 1 ? (unsigned)(8 >> rl) : 1u); }
#else
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
#endif
}
named_sync(5, NCW * 32 + 32);
return;
}
if (warp < 4) {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 2 + e) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
if (ph == 1 && n <= 2) { gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); continue; }
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
#if !(MBG_MODE & 4)
int kbl = 0, j = j0;
while (j >= n && kbl < KX) { j -= n; ++kbl; }
while (kbl < KX) {
const __nv_bfloat16* row = ph == 1 ? p.xm + (size_t)toks[slot0 + j] * 4096 : p.act + (size_t)(slot0 + j) * 4096;
cp_async16(dst0 + (kbl * np + j) * 128 + ((c ^ (j & 7)) << 4), row + (kb0 + kbl) * 64 + c * 8);
j += NGT / 8;
while (j >= n && kbl < KX) { j -= n; ++kbl; }
}
#endif
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
switch (rec[5]) {
case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
#if MBG_FCF
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#else
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#endif
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_FCF
fused_combine(p, sbase, cwi, lane, base2[32]);
#endif
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if N1_FC
cntw[0] = (int)prev;
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#if N1_FC
named_sync(7, NCW * 32);
for (int t = cntw[0]; t < p.T; t += (int)gridDim.x) {
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 1);
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 0);
}
#endif
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const int ls = ld_cg_s32(lstart);
int id[8];
float w[8];
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k);
u[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
}
float qs;
{
const float* q = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const uint4 q0 = ld_cg_u4(q), q1 = ld_cg_u4(q + 4), q2 = ld_cg_u4(q + 8), q3 = ld_cg_u4(q + 12);
qs = ((__uint_as_float(q0.x) + __uint_as_float(q0.y)) + (__uint_as_float(q0.z) + __uint_as_float(q0.w))) +
((__uint_as_float(q1.x) + __uint_as_float(q1.y)) + (__uint_as_float(q1.z) + __uint_as_float(q1.w))) +
((__uint_as_float(q2.x) + __uint_as_float(q2.y)) + (__uint_as_float(q2.z) + __uint_as_float(q2.w))) +
((__uint_as_float(q3.x) + __uint_as_float(q3.y)) + (__uint_as_float(q3.z) + __uint_as_float(q3.w)));
}
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
if ((tid & 7) == 0) red[tid >> 3] = qs;
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const bool lk = ((id[k] - ls) & 255) < 32;
const float r = lk ? rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
__global__ void __launch_bounds__(128, 16) moe_combine_tk(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned* tokc, int T, unsigned long long* dbg) {
extern __shared__ __align__(16) float tk_sm[];
float* red = tk_sm;
float (*stw)[8] = reinterpret_cast<float (*)[8]>(tk_sm + 8);
unsigned* smask = reinterpret_cast<unsigned*>(tk_sm + 24);
unsigned* stg = reinterpret_cast<unsigned*>(tk_sm + 26);
int* ssel = reinterpret_cast<int*>(tk_sm + 28);
const int tid = threadIdx.x, NU = T * 8, G = (int)gridDim.x;
const int c0 = ((int)blockIdx.x & 7) * 512 + tid * 4;
#if MBG_TL2
if (tid == 0 && dbg) {
unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
dbg[132 * 128 + 4 * 300 + blockIdx.x] = gtimer(); dbg[132 * 128 + 4 * 300 + 128 + blockIdx.x] = sm;
}
#endif
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + c0));
if (tid < 32) {
const int ls = ld_cg_s32(lstart);
const int k = tid & 7, uk = (int)blockIdx.x + (tid >> 3) * G;
const bool val = tid < 16 && uk < NU;
const int id = val ? ld_cg_s32(ids + (uk >> 3) * 8 + k) : 0;
const bool lk = val && ((id - ls) & 255) < 32;
if (val) stw[tid >> 3][k] = ld_cg_f32(tw + (uk >> 3) * 8 + k);
const unsigned bm = __ballot_sync(0xffffffffu, lk);
if (tid == 0) {
smask[0] = bm & 0xFFu; smask[1] = (bm >> 8) & 0xFFu;
stg[0] = 128u * __popc(bm & 0xFFu); stg[1] = 128u * __popc(bm & 0xFF00u);
}
}
int pend = ((int)blockIdx.x < NU ? 1 : 0) | ((int)blockIdx.x + G < NU ? 2 : 0);
while (pend) {
if (tid == 0) {
const long long t0 = clock64();
int sel = -1;
const unsigned tg0 = stg[0], tg1 = stg[1];
for (;;) {
if ((pend & 1) && (tg0 == 0u || ld_acquire(tokc + ((int)blockIdx.x >> 3)) >= tg0)) { sel = 0; break; }
if ((pend & 2) && (tg1 == 0u || ld_acquire(tokc + (((int)blockIdx.x + G) >> 3)) >= tg1)) { sel = 1; break; }
__nanosleep(32);
if (clock64() - t0 > (1ll << 31)) __trap();
}
*ssel = sel;
}
__syncthreads();
const int ks = *ssel;
pend &= ~(1 << ks);
const int t = ((int)blockIdx.x + ks * G) >> 3;
const unsigned lm = smask[ks];
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
unsigned old = 0u;
if (tid == 0) old = atomicAdd(tokc + 512 + t, 1u);
int kl[4];
{
unsigned m = lm;
#pragma unroll
for (int j = 0; j < 4; ++j) { kl[j] = m ? __ffs(m) - 1 : 8; m &= m - 1u; }
}
uint2 v[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
if (kl[j] < 8) v[j] = ld_cg_u2(y + (size_t)(t * 8 + kl[j]) * 4096 + c0);
{
const int k = tid >> 4, h = tid & 1;
float sa = 0.f, sb = 0.f;
if ((lm >> k) & 1u) {
const float* q = ssq + (size_t)(t * 8 + k) * 128 + ((tid >> 1) & 7) * 16 + h * 8;
const uint4 qa = ld_cg_u4(q), qb = ld_cg_u4(q + 4);
sa = (__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w));
sb = (__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w));
}
const float s2 = __shfl_down_sync(0xffffffffu, sa, 1), s3 = __shfl_down_sync(0xffffffffu, sb, 1);
float qs = ((sa + sb) + s2) + s3;
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
qs += __shfl_xor_sync(0xffffffffu, qs, 8);
if ((tid & 15) == 0) red[k] = qs;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (kl[j] < 8) {
const float r = rsqrtf(red[kl[j]] * (1.f / 4096.f) + 1e-8f) * stw[ks][kl[j]];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y & 0xFFFF0000u), pw.w), r));
}
}
for (unsigned m = __popc(lm) > 4 ? lm & ~((2u << kl[3]) - 1u) : 0u; m; m &= m - 1u) {
const int k = __ffs(m) - 1;
const uint2 w = ld_cg_u2(y + (size_t)(t * 8 + k) * 4096 + c0);
const float r = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * stw[ks][k];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(w.x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(w.y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), pw.w), r));
}
__nv_bfloat162 h0 = __floats2bfloat162_rn(a0, a1), h1 = __floats2bfloat162_rn(a2, a3);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + c0) =
make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
if (tid == 0 && old == 7u) { tokc[t] = 0u; tokc[512 + t] = 0u; }
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
__syncthreads();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
cudaFuncSetAttribute(moe_combine_tk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.postw = postw.data_ptr<float>(); p.ssq = ssq.data_ptr<float>();
p.tw = tw.data_ptr<float>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.T = (int)xm.size(0);
const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = 8;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
#if N1_FC
TORCH_CHECK(tk && !(flags & 2), "n1 fc: token-ready combine required");
#endif
cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
#if N1_FC
return;
#endif
#if MBG_FCF
return;
#else
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
if (tk) {
c2.gridDim = dim3((unsigned)(p.T * 8 <= 128 ? p.T * 8 : 128)); c2.blockDim = dim3(128); c2.dynamicSmemBytes = 128;
c2.numAttrs = 1;
cudaLaunchKernelEx(&c2, moe_combine_tk, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), p.tokc, p.T, p.dbg);
return;
}
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr);
#endif
}
'''

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        src = CUDA_SRC
        h = hashlib.sha256((src + str(MODE) + DEFS).encode()).hexdigest()[:16]
        _EXT = load_inline(
            name="okc_r12b_mbc_" + h,
            cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
                        "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
                        "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
                        "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
                        "torch::Tensor ssq, torch::Tensor tokc);",
            cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                               f"-DMBG_MODE={MODE}"] + [f"-D{d}" for d in DEFS.split(",") if d],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _EXT


                                                                                           

def _check_tables():
    ''
    import random
    rnd = random.Random(1)
    for _ in range(200):
        w = rnd.getrandbits(32)
        rot = lambda x, s: ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF              
        outs = [w & MSK, rot(w, 10) & MSK, rot(w, 13) & MSK, (((w & IMAD_P) * IMAD_K) & 0xFFFFFFFF) & MSK]
        for P in range(4):
            for L in range(2):
                tgt = (6 + 16 * L, 7 + 16 * L, 8 + 16 * L, 15 + 16 * L)
                for bit in range(4):
                    assert ((outs[P] >> tgt[bit]) & 1) == ((w >> POS[(P, L)][bit]) & 1)
        used = sorted(b for v in POS.values() for b in v)
        assert used == list(range(32))


def _encode(wq, sf, row_perm):
    ''
    R = wq.shape[0]
    dev = wq.device
    if row_perm is not None:
        wq = wq[row_perm]
        sf = sf[row_perm]
    codes = torch.stack((wq & 15, wq >> 4), -1).view(R, 256, 16)
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    neg, zero = v < 0, v == 0
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = ex - 1
    M3f = (m * 2 - 1) * 8
    M3 = M3f.round().to(torch.int32)
    if not torch.equal(M3.float(), M3f) or int(E.min()) + BZ < 0 or int(E.max()) + BZ > 31:
        raise ValueError("scale outside the E5M3 re-encoding")
    sb = (((E + BZ) << 3) | M3).to(torch.uint8)                                             
    MG = R // 256
    C = codes.view(MG, 2, 2, 4, 2, 8, 64, 4, 4, 2, 2)                                                  
    C = C.permute(0, 6, 1, 3, 2, 5, 7, 8, 9, 4, 10).contiguous()                                            
    C = C.view(MG, 64, 8, 2, 32, 4, 4, 2).to(torch.int64)                                           
    words = torch.zeros(C.shape[:6], dtype=torch.int64, device=dev)
    for P in range(4):
        for L in range(2):
            x = C[..., P, L]
            for bit, pos in enumerate(POS[(P, L)]):
                words |= ((x >> bit) & 1) << pos
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    fp4 = words.contiguous().view(MG, 64, 8, 256).view(torch.uint8)                                  
    S = sb.view(MG, 2, 2, 4, 2, 8, 64, 4)                                                 
    S = S.permute(0, 6, 1, 3, 5, 7, 4, 2).contiguous().view(MG, 64, 8, 128)                                
    return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)


_SSTR = 36864   # r12 bytes: global stage stride
_Y2 = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31)   # r12 bytes: lanes whose Y template is the 6-bit one


def _em(sf):
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    zero = v == 0
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = (ex - 1).to(torch.int32)
    M = ((m * 2 - 1) * 8).round().to(torch.int32)
    E = torch.where(zero, torch.full_like(E, 5), E)
    M = torch.where(zero, torch.zeros_like(M), M)
    return E, M


def _plan_perm(sf13, sf2):
    """r12 bytes: block permutation sigma (256 blocks of 16 intermediate indices) + within-block tau so that every
    scale outside E5..E8 lands in a 6-bit slot: w13 (rl 0 only): unit a (hidden chunk bit 1 = 0) -> slot R0a (r2 = 0),
    unit b -> R1b (r2 = 1, lane 4g + t in _Y2); w2 (any rl): r2(o) = 0 -> R0a = unit a for rl 0,1,2 (block bits 3,4,5
    = 0), r2(o) = 1 -> R1b = unit b for every rl (bits 3,4,5 = 1) and lane 4 g(o) + (block & 3) in _Y2.
    Returns pinv[4096] (position -> original intermediate index) or None (identity), raises if impossible."""
    E13, _ = _em(sf13)
    E2, _ = _em(sf2)
    for E in (E13, E2):
        if int(E.min()) < 1 or int(E.max()) > 8:
            raise ValueError("scale exponent outside E1..E8: codec not applicable")
    bad13 = ((E13 < 5).nonzero().tolist())   # [row (0..8191 original), hidden block k]
    bad2 = ((E2 < 5).nonzero().tolist())     # [out row o, intermediate block kappa]
    if not bad13 and not bad2:
        return None
    y2 = set(_Y2)
    allowed = {}   # kappa -> set of beta
    need_g = {}    # original intermediate index i -> set of allowed g (low 3 bits of its position)
    allb = set(range(256))
    for row, k in bad13:
        i = row % 4096
        kap = i >> 4
        unit_b = ((k // 4) >> 1) & 1
        t = k % 4
        if unit_b == 0:
            s = {b for b in allb if ((b >> 1) & 1) == 0}
            gs = set(range(8))
        else:
            s = {b for b in allb if ((b >> 1) & 1) == 1}
            gs = {g for g in range(8) if 4 * g + t in y2}
        allowed[kap] = allowed.get(kap, allb) & s
        need_g[i] = need_g.get(i, set(range(8))) & gs
    for o, kap in bad2:
        r2 = (o >> 6) & 1
        g = o & 7
        if r2 == 0:
            s = {b for b in allb if ((b >> 3) & 7) == 0}
        else:
            s = {b for b in allb if ((b >> 3) & 7) == 7 and (4 * g + (b & 3)) in y2}
        allowed[kap] = allowed.get(kap, allb) & s
    sigma = {}
    used = set()
    for kap in sorted(allowed, key=lambda q: len(allowed[q])):
        cand = sorted(allowed[kap] - used)
        if not cand:
            raise ValueError("codec: escape placement failed")
        sigma[kap] = cand[0]
        used.add(cand[0])
    free = [b for b in range(256) if b not in used]
    fi = 0
    for kap in range(256):
        if kap not in sigma:
            sigma[kap] = free[fi]
            fi += 1
    pinv = [0] * 4096
    for kap in range(256):
        beta = sigma[kap]
        idx = [kap * 16 + q for q in range(16)]
        pos = list(range(16))
        tau = {}
        for i in sorted([i for i in idx if i in need_g], key=lambda i: len(need_g[i])):
            c = [q for q in pos if (q & 7) in need_g[i]]
            if not c:
                raise ValueError("codec: in-block placement failed")
            tau[i] = c[0]
            pos.remove(c[0])
        for i in idx:
            if i not in tau:
                tau[i] = pos.pop(0)
        for i in idx:
            pinv[beta * 16 + tau[i]] = i
    assert sorted(pinv) == list(range(4096))
    return pinv


def _codes_for(E, M, six):
    if six:
        ok = (E >= 1) & (E <= 8)
        c = ((E - 1) << 3) | M
    else:
        ok = (E >= 5) & (E <= 8)
        c = ((E - 5) << 3) | M
    if not bool(ok.all()):
        raise ValueError("codec: scale outside its slot window")
    return c.to(torch.int64)


def _codec_blocks(enc, E, M, rl):
    """enc: s24 _encode output [MG, 64, 9216]; E/M: [MG, 64, 8, 32, 4] (chunk, unit row, lane, byte r4*2+r2).
    Returns [MG, 16 stages (part-major), SBLK] uint8 for item size rl."""
    MG = enc.shape[0]
    dev = enc.device
    fp4 = enc.view(MG, 64, 8, 1152)[..., :1024]
    U, KPS = 8 >> rl, 4 << rl
    P, NST = 1 << rl, 16 >> rl
    us = torch.arange(32, device=dev)
    part = torch.arange(P, device=dev)[:, None, None]
    st = torch.arange(NST, device=dev)[None, :, None]
    chunk = st * KPS + (us // U)[None, None, :]          # [P, NST, 32]
    urow = part * U + (us % U)[None, None, :]
    chunk = chunk.expand(P, NST, 32).reshape(-1)
    urow = urow.expand(P, NST, 32).reshape(-1)
    f = fp4[:, chunk, urow].reshape(MG, P * NST, 32 * 1024)
    Es = E[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)   # [MG, S, stage unit, lane, byte]
    Ms = M[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)
    Ea, Ma = Es[:, :, :16], Ms[:, :, :16]                    # unit a of warp w = stage unit w
    Eb, Mb = Es[:, :, 16:], Ms[:, :, 16:]                    # unit b = stage unit w + 16
    # X: t0 = R1a (bytes 1, 3 of unit a), t1 = R0b (bytes 0, 2 of unit b), t2 = R0a (bytes 0, 2 of unit a, 6-bit)
    t0l, t0h = _codes_for(Ea[..., 1], Ma[..., 1], False), _codes_for(Ea[..., 3], Ma[..., 3], False)
    t1l, t1h = _codes_for(Eb[..., 0], Mb[..., 0], False), _codes_for(Eb[..., 2], Mb[..., 2], False)
    t2l, t2h = _codes_for(Ea[..., 0], Ma[..., 0], True), _codes_for(Ea[..., 2], Ma[..., 2], True)
    X = t0l | (t0h << 16) | (t1l << 5) | (t1h << 21) | (t2l << 10) | (t2h << 26)   # [MG, S, 16 warps, 32 lanes]
    # Y: lane L -> word yj(L), template yt(L), content = R1b (bytes 1, 3 of unit b)
    Y = torch.zeros(X.shape[:3] + (11,), dtype=torch.int64, device=dev)
    for L in range(32):
        yj = L // 3 if L < 30 else 10
        yt = L - 3 * yj if L < 30 else (0 if L == 30 else 2)
        six = yt == 2
        cl = _codes_for(Eb[..., L, 1], Mb[..., L, 1], six)
        ch = _codes_for(Eb[..., L, 3], Mb[..., L, 3], six)
        Y[..., yj] |= (cl << (5 * yt)) | (ch << (16 + 5 * yt))
    W = torch.cat((X, Y), dim=-1)                                                   # [MG, S, 16, 43]
    W = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).contiguous().view(torch.uint8)
    pad = torch.zeros((MG, P * NST, _SSTR - 35520), dtype=torch.uint8, device=dev)
    return torch.cat((f, W.reshape(MG, P * NST, 16 * 172), pad), dim=-1).contiguous()     # [MG, S, _SSTR]


def _em_units(sf, row_perm):
    """E/M of the block scales arranged like s24's per-unit scale bytes: [MG, 64, 8, 32, 4]."""
    if row_perm is not None:
        sf = sf[row_perm]
    E, M = _em(sf)
    R = E.shape[0]
    MG = R // 256
    def arr(t):
        return t.view(MG, 2, 2, 4, 2, 8, 64, 4).permute(0, 6, 1, 3, 5, 7, 4, 2).contiguous().view(MG, 64, 8, 32, 4)
    return arr(E), arr(M)


def _permute_w2(w2, sf2, pinv):
    """w2 [4096 rows, 2048 B] / sf2 [4096, 256]: K (intermediate) dim reordered: new column p = old column pinv[p]."""
    pv = torch.tensor(pinv, device=w2.device, dtype=torch.int64)
    c = torch.stack((w2 & 15, w2 >> 4), -1).view(w2.shape[0], 4096)[:, pv]
    w2n = (c[:, 0::2] | (c[:, 1::2] << 4)).to(torch.uint8).contiguous()
    sfn = sf2.view(torch.uint8)[:, pv.view(256, 16)[:, 0] // 16].contiguous().view(sf2.dtype)
    return w2n, sfn


def mb_prep_codec(weights, perm13):
    """r12 bytes: codec layouts. w13c [NLOC, 32, 16, SBLK]; w2c [3 (rl), NLOC, 16, 16, SBLK]."""
    dev = weights["w13"].device
    w13c = torch.empty((NLOC, 32, 16, _SSTR), dtype=torch.uint8, device=dev)
    w2c = torch.empty((3, NLOC, 16, 16, _SSTR), dtype=torch.uint8, device=dev)
    nesc = 0
    for e in range(NLOC):
        w13, sf13, w2, sf2 = weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
        pinv = _plan_perm(sf13, sf2)
        p13 = perm13
        if pinv is not None:
            nesc += 1
            pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
            ip = perm13 % 4096                       # position's natural intermediate index
            p13 = torch.where(perm13 >= 4096, 4096 + pv[ip], pv[ip])
            w2, sf2 = _permute_w2(w2, sf2, pinv)
        enc13 = _encode(w13, sf13, p13)
        E13, M13 = _em_units(sf13, p13)
        w13c[e] = _codec_blocks(enc13, E13, M13, 0)
        enc2 = _encode(w2, sf2, None)
        E2, M2 = _em_units(sf2, None)
        for rl in range(3):
            w2c[rl, e] = _codec_blocks(enc2, E2, M2, rl).view(16, 16, _SSTR)
    return w13c, w2c, nesc



def _cps_rotl32(x, r):
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _dqx_cols():
    """dqX xor layout (lane dqX, moex 11-02). MB/MG decode a stored word w into the four A-fragment registers
        p0 = w & M, p1 = (w << 4) & M, p2 = ((w << 6) ^ v) & M, p3 = ((w << 6) ^ (v << 2)) & M,   v = rotr(w, 6),
    M = 0x81C081C0: 1 SHF.R.W + 3 IMAD.SHL + 4 LOP3 per word (the dq6 shift layout took 1 SHF + 3 IMAD + 5 LOP3).
    That decode is GF(2)-linear and invertible, and so is the rotation-layout decode (its IMAD is carry-free), so the
    repack PHI = decode^-1 o rotation-decode is a linear bijection of the 32 bits of a word. Returns PHI(1 << b)."""
    M, F = 0x81C081C0, 0xFFFFFFFF

    def rotl(x, r):
        r %= 32
        return ((x << r) | (x >> (32 - r))) & F if r else x

    def dqx(w):
        v, s6 = rotl(w, 26), (w << 6) & F
        return (w & M, (w << 4) & M, (s6 ^ v) & M, (s6 ^ ((v << 2) & F)) & M)

    def dqr(x):
        return (x & M, rotl(x, 10) & M, rotl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M)

    pos = [i for i in range(32) if M >> i & 1]

    def vec(regs):   # the 32 decoded bits (4 registers x the 8 positions of M) as one integer
        return sum(((r >> i) & 1) << (8 * k + j) for k, r in enumerate(regs) for j, i in enumerate(pos))

    basis = {}   # Gaussian elimination: pivot bit -> (decoded vector, stored word)
    for b in range(32):
        v, s = vec(dqx(1 << b)), 1 << b
        while v and (v.bit_length() - 1) in basis:
            pv, ps = basis[v.bit_length() - 1]
            v, s = v ^ pv, s ^ ps
        assert v, "dqX decode is not invertible"
        basis[v.bit_length() - 1] = (v, s)

    def solve(t):
        s = 0
        while t:
            pv, ps = basis[t.bit_length() - 1]
            t, s = t ^ pv, s ^ ps
        return s

    cols = [solve(vec(dqr(1 << b))) for b in range(32)]
    for x in (0x12345678, 0x9ABCDEF0, 0xFFFFFFFF, 0x0F1E2D3C, 0x80000001):
        w = 0
        for b in range(32):
            if x >> b & 1:
                w ^= cols[b]
        assert dqx(w) == dqr(x), "dqX repack check"
    return cols


_DQX_LUT = {}


def _dqx_lut(dev):
    """PHI as two 65536-entry tables (PHI is linear: PHI(x) = PHI(x & 0xFFFF) ^ PHI(x & 0xFFFF0000))."""
    t = _DQX_LUT.get(str(dev))
    if t is None:
        cols = _dqx_cols()
        i = torch.arange(65536, dtype=torch.int64, device=dev)
        lo = torch.zeros(65536, dtype=torch.int64, device=dev)
        hi = torch.zeros(65536, dtype=torch.int64, device=dev)
        for b in range(16):
            bit = (i >> b) & 1
            lo ^= bit * cols[b]
            hi ^= bit * cols[16 + b]
        t = _DQX_LUT[str(dev)] = (lo, hi)
    return t



def _dqxk_cols():
    """K31 (lane w6_k31, moex 11-02): MB/MG decode the dqX xor layout (see _dqx_cols) with the left shift(s) s6+s4+v2
    written as multiplies by the carry-free constant K = 2^s + 2^31 (x * K mod 2^32 == (x << s) ^ ((x & 1) << 31) for
    every x: only bit 31 changes and its carry leaves the word), so the decode stays GF(2)-linear and invertible, and
    ptxas cannot lower the multiply to SHF.L on the INT pipe: it stays one IMAD (FMA pipe). Bit 31 is in M, so the
    extra term is live. The MB/MG copies store PHI_K(x) = decodeK^-1(rotation-decode(x)) (a lossless linear bijection
    of the 32 bits of a word; A fragments bit-identical); SG1 keeps PHI (_dqx_cols). Returns PHI_K(1 << b)."""
    M, F = 0x81C081C0, 0xFFFFFFFF
    K6, K4, K2 = 0x80000040, 0x80000010, 0x80000004   # multipliers of w (<< 6), w (<< 4), v (<< 2) in the MB/MG dq / dq_raw

    def rotl(x, r):
        r %= 32
        return ((x << r) | (x >> (32 - r))) & F if r else x

    def dqk(w):
        v, s6 = rotl(w, 26), (w * K6) & F
        return (w & M, ((w * K4) & F) & M, (s6 ^ v) & M, (s6 ^ ((v * K2) & F)) & M)

    def dqr(x):
        return (x & M, rotl(x, 10) & M, rotl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M)

    pos = [i for i in range(32) if M >> i & 1]

    def vec(regs):   # the 32 decoded bits (4 registers x the 8 positions of M) as one integer
        return sum(((r >> i) & 1) << (8 * k + j) for k, r in enumerate(regs) for j, i in enumerate(pos))

    basis = {}   # Gaussian elimination: pivot bit -> (decoded vector, stored word)
    for b in range(32):
        v, s = vec(dqk(1 << b)), 1 << b
        while v and (v.bit_length() - 1) in basis:
            pv, ps = basis[v.bit_length() - 1]
            v, s = v ^ pv, s ^ ps
        assert v, "K31 decode is not invertible"
        basis[v.bit_length() - 1] = (v, s)

    def solve(t):
        s = 0
        while t:
            pv, ps = basis[t.bit_length() - 1]
            t, s = t ^ pv, s ^ ps
        return s

    cols = [solve(vec(dqr(1 << b))) for b in range(32)]
    for x in (0x12345678, 0x9ABCDEF0, 0xFFFFFFFF, 0x0F1E2D3C, 0x80000001, 0x7FFFFFFE, 0x00000001):
        w = 0
        for b in range(32):
            if x >> b & 1:
                w ^= cols[b]
        assert dqk(w) == dqr(x), "K31 repack check"
    return cols


_DQXK_LUT = {}


def _dqxk_lut(dev):
    """PHI_K as two 65536-entry tables (PHI_K is linear: PHI_K(x) = PHI_K(x & 0xFFFF) ^ PHI_K(x & 0xFFFF0000))."""
    t = _DQXK_LUT.get(str(dev))
    if t is None:
        cols = _dqxk_cols()
        i = torch.arange(65536, dtype=torch.int64, device=dev)
        lo = torch.zeros(65536, dtype=torch.int64, device=dev)
        hi = torch.zeros(65536, dtype=torch.int64, device=dev)
        for b in range(16):
            bit = (i >> b) & 1
            lo ^= bit * cols[b]
            hi ^= bit * cols[16 + b]
        t = _DQXK_LUT[str(dev)] = (lo, hi)
    return t



def _cps_dq6_words(w, k31=False):
    """MB/MG repack (lossless): every 32-bit codec weight word x goes from the rotation layout (dq p1 = rotl(x,10),
    p2 = rotl(x,13), p3 = (x & 0x1B001B) * 16648) to the dqX xor layout PHI(x) (see _dqx_cols), so the kernels'
    A fragments are bit-identical. w: uint8 view [..., 32768] (the words of each stage; codes follow).
    k31=True (the MB/MG copies, _cps_dq6_copy): PHI_K instead (_dqxk_cols); SG1's in-place repack keeps PHI."""
    x = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    lo, hi = (_dqxk_lut if k31 else _dqx_lut)(x.device)   # dqX: xor layout (linear bijection, per 16-bit half)
    y = lo[x & 0xFFFF] ^ hi[x >> 16]
    y = torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32)
    w.copy_(y.view(torch.uint8).view(w.shape))


def _cps_dq6_copy(t):
    """MB/MG-only repacked copy of a codec block tensor ([..., 16 stages, _SSTR]); the original (rotation layout) stays
    for any other reader (s32+: the SG1 narrow codec shares mb_'s w13c / w2c)."""
    c = t.clone()
    v = c.view(-1, c.shape[-2], c.shape[-1])
    for i in range(v.shape[0]):
        _cps_dq6_words(v[i, :, :32768], k31=True)
    return c


def mb_prep(weights):
    _check_tables()
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    perm13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
    w13 = torch.empty((NLOC, 32, 64, 9216), dtype=torch.uint8, device=dev)
    w2 = torch.empty((NLOC, 16, 64, 9216), dtype=torch.uint8, device=dev)
    for e in range(NLOC):
        w13[e] = _encode(weights["w13"][e], weights["w13_sf"][e], perm13)
        w2[e] = _encode(weights["w2"][e], weights["w2_sf"][e], None)
    try:   # s25: any codec failure (exponent window, escape placement, ...) -> exact s24 path for MB / MG
        w13c, w2c, nesc = mb_prep_codec(weights, perm13)
        codec = {"w13c": w13c, "w2c": w2c, "w13c6": _cps_dq6_copy(w13c), "w2c6": _cps_dq6_copy(w2c), "nesc": nesc, "codec": True}
    except Exception as e:  # noqa: BLE001
        print("codec prep failed (%s: %s): MB/MG run s24's kernels" % (type(e).__name__, str(e)[:120]))
        codec = {"nesc": -1, "codec": False}
        w13c = w2c = None
        torch.cuda.empty_cache()
    st = {
        "w13": w13, "w2": w2, **codec,
        "gs13": (weights["w13_gs"].float() * GS_FIX).contiguous(),
        "gs2": (weights["w2_gs"].float() * GS_FIX).contiguous(),
        "gs13c": (weights["w13_gs"].float() * GSC_FIX).contiguous(),
        "gs2c": (weights["w2_gs"].float() * GSC_FIX).contiguous(),
        "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "act": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
        "slot_of": torch.empty((MAXR,), dtype=torch.int32, device=dev),
        "ssq": torch.zeros((MAXR * 128,), dtype=torch.float32, device=dev),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=dev),
        "tokc": torch.zeros((1024,), dtype=torch.int32, device=dev),                                              
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    _ext()
    if not st["codec"] and not _m14w_c8_prep(st):
        _s24f_build()   # s25: compile s24's MB / MG modules in prepare, never in a timed call
    torch.cuda.synchronize()
    return st


_NODBG = {}


def _nodbg(dev):
    t = _NODBG.get(dev)
    if t is None:
        t = _NODBG[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
    return t


def mb_moe(xm, ids, tw, local_start, st, flags=1, dbg=None):
    T = xm.shape[0]
    assert T * 8 <= MAXR
    out = torch.empty((T, mb_D), dtype=torch.bfloat16, device=xm.device)
    ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
    tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    if st["codec"]:
        ext, a13, a2, g13, g2 = _ext(), st["w13c6"], st["w2c6"], st["gs13c"], st["gs2c"]
    elif st.get("c8"):   # m14w c8: codec kernels on 8-bit-scale codec-layout blocks (s24 scale fix)
        ext, a13, a2, g13, g2 = _m14w_ext_mb(), st["w13c86"], st["w2c86"], st["gs13"], st["gs2"]
    else:
        ext, a13, a2, g13, g2 = _s24f_mb_ext(), st["w13"], st["w2"], st["gs13"], st["gs2"]
    ext.run(a13, a2, g13, g2, xm.contiguous(), ids, ls, tw, st["postw"],
               st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | FLAGS_ADD,
               dbg if dbg is not None else _nodbg(xm.device), st["ssq"], st["tokc"])
    return out


# ====================================================================================================
# component mg_udv (prefix mg_)
# ====================================================================================================
''
import hashlib
import os

import torch
from torch.utils.cpp_extension import load_inline

mg_D = 4096
mg_NLOC = 32
mg_BZ = 22                                                                         
mg_GS_FIX = 2.0 ** (29 - mg_BZ)
mg_NVAR = (8, 16, 24)
mg_MAXR = 2304                                                  
mg_MSK = 0x81C081C0
                                                                               
mg_POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
    (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
    (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
    (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
}
mg_IMAD_P, mg_IMAD_K = 0x001B001B, (1 << 3) + (1 << 8) + (1 << 14)

mg_MODE = 0                                                                                                           
mg_DEFS = ""                                                                                                                                   
mg_FLAGS_ADD = 12582912                                    
mg_FLAGS_ADD_W = 8388608  # T 9..32: early first-item TMA depth 2 instead of 3 (judge bs32 -0.34 / -0.41 us; T <= 8 keeps 3)

mg_CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 4
#endif
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_CONS
#define MBG_CONS 0
#endif
#ifndef MBG_TKREL
#define MBG_TKREL 1
#endif
#ifndef MBG_EPF
#define MBG_EPF 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
#ifndef N1_FC
#define N1_FC 1
#endif
#ifndef MBG_INFL
#define MBG_INFL 2
#endif
#ifndef MBG_TAILK
#define MBG_TAILK 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 16;
constexpr int XSLOT = 16384;
#ifndef MBG_XST
#define MBG_XST 2
#endif
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int NLOC = 32;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_FK = OFF_LOC + MAXR;
constexpr int OFF_CNTW = OFF_FK + MAXR * 2;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_BAR = OFF_ITEM + IR * IRW * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W2RL = (size_t)NLOC * 16 * 16 * SSTR;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) { return 8 * (nb + 1); }
__host__ __device__ constexpr int kx_of(int np) { return np <= 8 ? 16 : (np <= 16 ? 8 : 4); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
// w8_cpfast wp: consumer wait as one PTX try_wait loop (block-local labels, CUTLASS ClusterBarrier::wait form) with the
// same suspend hint: no C++-level branch around a call, so no convergence block per wait.
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ int ld_sh_u16(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(addr)); return (int)v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma0f(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf_lo(uint32_t r) {
uint32_t d; asm("mul.lo.u32 %0, %1, 65536;" : "=r"(d) : "r"(r)); return __uint_as_float(d);
}
__device__ __forceinline__ float bf_hi(uint32_t r) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x3F800000u)); return __uint_as_float(d);
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t hm64(uint32_t a) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x5F805F80u)); return r;
}
__device__ __forceinline__ uint4 hmul64(uint4 v) { return make_uint4(hm64(v.x), hm64(v.y), hm64(v.z), hm64(v.w)); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t R0, uint32_t R1, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
uint4 bhh[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) bhh[h][i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy);
struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs,
uint32_t fka, const float (&pw)[4]) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
const __nv_bfloat16 r0 = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2])), r1 = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));   // w6_kg bf
if (tok < n) dst[(size_t)tok * 4096] = r0;
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = r1;
}
}
} else {
float sq[N / 4];
#pragma unroll
for (int i = 0; i < N / 4; ++i) sq[i] = 0.f;
int fr[N / 4];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
fr[2 * j] = tok < n ? ld_sh_u16(fka + 2 * (slot0 + tok)) : 0;
fr[2 * j + 1] = tok + 1 < n ? ld_sh_u16(fka + 2 * (slot0 + tok + 1)) : 0;
}
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const float p0 = pw[2 * b], p1 = pw[2 * b + 1];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const bool ok = tok + h < n;   // w6_kg bf: branch-free block (predicated stores; +0.0f to sq >= +0 is exact)
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
if (ok) { dst[0] = v0; dst[8] = v1; }
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
const float s2 = f0 * f0 + f1 * f1;
sq[2 * j + h] += ok ? s2 : 0.f;
}
}
}
#pragma unroll
for (int i = 0; i < N / 4; ++i) {
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 4);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 8);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 16);
}
if (g == 0) {
const int u = mg * 8 + cw * 4 + wl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) p.ssq[(size_t)fr[2 * j] * 128 + u] = sq[2 * j];
if (tok + 1 < n) p.ssq[(size_t)fr[2 * j + 1] * 128 + u] = sq[2 * j + 1];
}
}
}
}
#if MBG_CONS == 1
template <int N>
__device__ __forceinline__ void mma_k64_rev(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int h = 1 - hh;
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
const int u = 1 - uu, s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#endif
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
#if MBG_CONS == 1
#error "r12 bytes codec: MBG_CONS == 1 unsupported"
#endif
mma_k64<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}

__device__ __forceinline__ void mma_cp(float (&d0)[4], float (&d1)[4], const uint4 q0, const uint4 q1, const uint4 (&f)[2]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq_raw(w0[s]), A1 = dq_raw(w1[s]);
const uint32_t b0 = u ? f[h].z : f[h].x, b1 = u ? f[h].w : f[h].y;
if (s == 0) { mma0f(d0, A0, b0, b1); mma0f(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
}
__device__ __forceinline__ void cons_stage_cp(float (&ac)[8], uint4 (&fa)[2], uint4 (&fb)[2], uint32_t wb, uint32_t xb,
uint32_t xhalf, bool pa, bool pb, uint32_t bo0, uint32_t bo1, uint32_t offx,
uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x58005800u), R1a = lop3_m6(cx << 4, 0x5A005A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x5A005A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
if (pa) { fa[0] = ld_sh_u4(xb + bo0); fa[1] = ld_sh_u4(xb + bo1); }
if (pb) { fb[0] = ld_sh_u4(xb + xhalf + bo0); fb[1] = ld_sh_u4(xb + xhalf + bo1); }
float da0[4], da1[4], db0[4], db1[4];
mma_cp(da0, da1, qa0, qa1, fa);
mma_cp(db0, db1, qb0, qb1, fb);
const float s0al = bf_lo(R0a), s0ah = bf_hi(R0a), s1al = bf_lo(R1a), s1ah = bf_hi(R1a);
const float s0bl = bf_lo(R0b), s0bh = bf_hi(R0b), s1bl = bf_lo(R1b), s1bh = bf_hi(R1b);
ac[0] = fmaf(s0bl, db0[0], fmaf(s0al, da0[0], ac[0]));
ac[1] = fmaf(s0bl, db0[1], fmaf(s0al, da0[1], ac[1]));
ac[2] = fmaf(s0bh, db0[2], fmaf(s0ah, da0[2], ac[2]));
ac[3] = fmaf(s0bh, db0[3], fmaf(s0ah, da0[3], ac[3]));
ac[4] = fmaf(s1bl, db1[0], fmaf(s1al, da1[0], ac[4]));
ac[5] = fmaf(s1bl, db1[1], fmaf(s1al, da1[1], ac[5]));
ac[6] = fmaf(s1bh, db1[2], fmaf(s1ah, da1[2], ac[6]));
ac[7] = fmaf(s1bh, db1[3], fmaf(s1ah, da1[3], ac[7]));
}
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
const int g = lane >> 2, t = lane & 3, tp = rec[4];
const bool pa = tp == 1 ? g == 2 * t : (g >> 1) == t;
const bool pb = tp == 1 ? g == 2 * t + 1 : (g >> 1) == t;
const int tau = tp == 1 ? 0 : (g & 1);
const uint32_t bo0 = (uint32_t)(tau * 128 + (((2 * t) ^ tau) << 4));
const uint32_t bo1 = (uint32_t)(tau * 128 + (((2 * t + 1) ^ tau) << 4));
float ac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) ac[i] = 0.f;
uint4 fa[2], fb[2];
#pragma unroll
for (int h = 0; h < 2; ++h) { fa[h] = make_uint4(0u, 0u, 0u, 0u); fb[h] = make_uint4(0u, 0u, 0u, 0u); }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x58005800u : 0x5A005A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(ac, fa, fb, wbase + rg.ws * WBYTES, xb, xhalf, pa, pb, bo0, bo1, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
float acc0[4], acc1[4];
acc0[0] = tp == 1 ? ac[0] + ac[1] : ac[0]; acc0[1] = ac[1];
acc0[2] = tp == 1 ? ac[2] + ac[3] : ac[2]; acc0[3] = ac[3];
acc1[0] = tp == 1 ? ac[4] + ac[5] : ac[4]; acc1[1] = ac[5];
acc1[2] = tp == 1 ? ac[6] + ac[7] : ac[6]; acc1[3] = ac[7];
// w7_kgpar cpR: LANE-PARALLEL cp item end. After the quad shuffles all four t-lanes of a quad hold the same sums, so lane t
// finishes block bq = t >> 1, token hq = t & 1 (rows g, g + 8) instead of lane t == 0 doing all four (b, token) pairs:
// 2 partial loads per k-group (was 8), one y block / one silu (was four). Same values, same adds in the same order.
// cpS: quad REDUCE-SCATTER instead of the full xor-1 / xor-2 butterfly on all 8 values (16 -> 6 SHFL per warp): lane t
// keeps (bq, hq); every kept value is own + partner at both levels, exactly as in the butterfly.
const int bq = t >> 1, hq = t & 1;
float u[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float* a = (i >> 1) ? acc1 : acc0;
const int r = 2 * (i & 1);
u[i] = (hq ? a[r + 1] : a[r]) + __shfl_xor_sync(0xffffffffu, hq ? a[r] : a[r + 1], 1);
}
float vg = (bq ? u[2] : u[0]) + __shfl_xor_sync(0xffffffffu, bq ? u[0] : u[2], 2);
float v8 = (bq ? u[3] : u[1]) + __shfl_xor_sync(0xffffffffu, bq ? u[1] : u[3], 2);
const uint32_t xc = sbase + OFF_XCH;
// cpRh: the item-end operands (record fields, gs, fr) are read before the k-group barrier (kg0 only).
int ug = 0, n = 0, mgx = 0, s0x = 0, fr = 0;
bool w13 = false;
float gs = 0.f;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
st_sh_f32(a, vg); st_sh_f32(a + 128, v8);
} else {
ug = ((rec[7] >> 4) & 15) + uo; n = rec[4]; mgx = rec[2]; s0x = rec[3]; w13 = rec[0] == 1;
if (hq < n && !w13) fr = ld_sh_u16(sbase + OFF_FK + 2 * (s0x + hq));
gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((w13 ? 0 : 32) + rec[1]));
}
named_sync(2, NCW * 32);
if (kg == 0) {
{
const uint32_t KST = (uint32_t)(U * N * 128);
uint32_t a = xc + (uint32_t)(uo * N * 32 + lane) * 4;
vg += ld_sh_f32(a); v8 += ld_sh_f32(a + 128);   // k = 1 (NKG >= 2)
#pragma unroll 1
for (int k = 2; k < NKG; k += 2) {   // NKG - 1 is odd: pairs k, k + 1; same adds in the same order
a += KST;
const float x0 = ld_sh_f32(a), x1 = ld_sh_f32(a + 128), y0 = ld_sh_f32(a + KST), y1 = ld_sh_f32(a + KST + 128);
vg += x0; v8 += x1;
vg += y0; v8 += y1;
a += KST;
}
}
const int cw = ug >> 2, wl = ug & 3;
const bool ok = hq < n;
if (w13) {
const float gu = gs * 18446744073709551616.0f;
if (ok) p.act[(size_t)(s0x + hq) * 4096 + (mgx * 4 + 2 * cw + bq) * 32 + wl * 8 + g] = __float2bfloat16_rn(silu_mul(gs * vg, gu * v8));
} else {
float sq = 0.f;
if (ok) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * vg), v1 = __float2bfloat16_rn(gs * v8);
__nv_bfloat16* dst = p.y + (size_t)fr * 4096 + (mgx * 4 + 2 * cw + bq) * 64 + wl * 16 + g;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * (bq ? pw[2] : pw[0]), f1 = __bfloat162float(v1) * (bq ? pw[3] : pw[1]);
sq += f0 * f0 + f1 * f1;
}
sq += __shfl_xor_sync(0xffffffffu, sq, 2);   // b pair (lanes t, t ^ 2 = same token): (0 + s0) + s1 == s0 + s1
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
if (g == 0 && bq == 0 && ok) p.ssq[(size_t)fr * 128 + mgx * 8 + cw * 4 + wl] = sq;
}
}
}
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int slot0,
int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = 16, NP = 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* r0 = p.xm + (size_t)toks[slot0] * 4096 + c * 8;
const __nv_bfloat16* r1 = p.xm + (size_t)toks[slot0 + (n > 1 ? 1 : 0)] * 4096 + c * 8;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
uint4 v[4];
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) v[m] = ld_cg_u4((j ? r1 : r0) + (kb0 + kbl) * 64);
}
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) st_sh_u4(dst0 + (uint32_t)((kbl * NP + j) * 128 + ((c ^ j) << 4)), hmul64(v[m]));
}
mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
#if MBG_FCF
__device__ __forceinline__ void fused_combine(const Params& p, uint32_t sbase, int cwi, int lane, int tot2) {
const int NQ = p.T * 16, G = (int)gridDim.x, wi = cwi & 7;
const bool worker = cwi < 8;
const uint32_t rsm = sbase + OFF_XCH + (uint32_t)wi * 32;
const int q0 = wi * G + (int)blockIdx.x;
const int ls = ld_cg_s32(p.lstart);
float pw[8];
bool lok = false;
float twk = 0.f;
if (q0 < NQ) {
const int t = q0 >> 4;
if (worker) {
const int c0 = (q0 & 15) * 256 + lane * 8;
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
} else {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
}
#if MBG_TL2
if (p.dbg && worker && lane == 0 && q0 < NQ && (q0 & 15) == 0) p.dbg[132 * 128 + (q0 >> 4) * 4] = gtimer();
#endif
if (cwi == 0 && lane == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 34) < (unsigned)tot2) { __nanosleep(128); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(2, NCW * 32);
#pragma unroll 1
for (int base = 0; base < NQ; base += 8 * G) {
const int q = base + q0;
const bool has = q < NQ;
const int t = q >> 4, c0 = (q & 15) * 256 + lane * 8;
uint4 u[8];
if (worker) {
if (has) {
if (base) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const __nv_bfloat16* yr = p.y + (size_t)(t * 8) * 4096 + c0;
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ld_cg_u4(yr + k * 4096);
}
} else if (has) {
if (base) {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
const float* qp = p.ssq + (size_t)(t * 8 + (lane >> 2)) * 128 + (lane & 3) * 32;
uint4 qv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) qv[i] = ld_cg_u4(qp + 4 * i);
float qs = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i)
qs += (__uint_as_float(qv[i].x) + __uint_as_float(qv[i].y)) + (__uint_as_float(qv[i].z) + __uint_as_float(qv[i].w));
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
if ((lane & 3) == 0) st_sh_f32(rsm + (lane >> 2) * 4, lok ? rsqrtf(qs * (1.f / 4096.f) + 1e-8f) * twk : 0.f);
}
named_sync(2, NCW * 32);
if (worker && has) {
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = ld_sh_f32(rsm + k * 4);
const bool lk = r != 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
named_sync(2, NCW * 32);
}
}
#endif
__device__ __forceinline__ void bulk_pf(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __noinline__ void early_pf(const uint8_t* w13, const __nv_bfloat16* xm, int T, int epf, const int* cnt, int* scr,
int lane) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
scr[gt + __popc(eq & ((1u << lane) - 1u))] = lane;
__syncwarp();
const int er = scr[lane];
__syncwarp();
const int ntr = (__shfl_sync(FULL, c, er) + NMAX - 1) / NMAX;
int s = 32 * ntr;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, s, d); if (lane >= d) s += yv; }
const int cur = (int)blockIdx.x;
const int r = __popc(__ballot_sync(FULL, s <= cur));
const int rr = r < 32 ? r : 31;
const int e = __shfl_sync(FULL, er, rr), ntl = __shfl_sync(FULL, ntr, rr);
const int lo = cur - __shfl_sync(FULL, s - 32 * ntr, rr);
if (r < 32 && ntl > 0 && lane < (epf & 7)) {
const int mg = ntl == 1 ? lo : lo / ntl;
bulk_pf(w13 + (((size_t)e * 32 + mg) * 16 + (size_t)lane) * SSTR, SBLK);
}
if ((epf & 8) && lane == 31 && cur < T) bulk_pf(xm + (size_t)cur * 4096, 8192);
}
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
#if MBG_TKREL
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
#else
__threadfence();
if (lane < n) atomicAdd(tokc + toks[slot0 + lane], (unsigned)u);
#endif
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void gcopy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
gcopy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_rp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int ph,
int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT + sw;
gcopy<NP, KX, NR, 0>(dst0, rp, act);
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = (ring >> 8) & 1u;
const int nf0r = (int)((ring >> 16) & 0xffu);
const bool icap = ((ring >> 24) & 1u) == 0u;   // mem H1: <= MBG_INFL stages in flight; ring bit 24 (item 0, tail) = full ring
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS - nf0r;
src += (size_t)nf0r * SSTR;
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (int q = 0; q < NST / WST; ++q) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (icap) { const int k = (s + WST - MBG_INFL) % WST; mbar_wait_lean(B_WF + 8 * k, k < s ? wph : wph ^ 1); }
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)s * SSTR, SBLK, B_WF + 8 * s, polw);
}
__syncwarp();
}
src += (size_t)WST * SSTR;
wph ^= 1;
}
return (uint32_t)ws | (wph << 8);
}
for (int st = 0; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (icap) { const int k = ws >= MBG_INFL ? ws - MBG_INFL : ws + WST - MBG_INFL; mbar_wait_lean(B_WF + 8 * k, k < ws ? wph : wph ^ 1); }
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * ws, SBLK);
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * SSTR, SBLK, B_WF + 8 * ws, polw);
(void)U; (void)KPS; (void)uoff;
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
return (uint32_t)ws | (wph << 8);
}
#if N1_FC
__device__ __noinline__ void n1_reader3(const __nv_bfloat16* y, const float* ssq, const int* ids, const int* lstart, const float* tw,
const float* postw, __nv_bfloat16* out, unsigned* tokc, unsigned long long* dbg, int t, uint32_t rsm,
int cwi, int lane, int dry) {
const unsigned FULL = 0xffffffffu;
const int ls = ld_cg_s32(lstart);
const int idl = lane < 8 ? ld_cg_s32(ids + t * 8 + lane) : 0;
const float twl = lane < 8 ? ld_cg_f32(tw + t * 8 + lane) : 0.f;
const unsigned lm = __ballot_sync(FULL, lane < 8 && ((idl - ls) & 255) < 32);
const int R = __popc(lm);
const int c0 = cwi * 256 + lane * 8;
const float4 pa = __ldg(reinterpret_cast<const float4*>(postw + c0)), pb = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
rsm += dry ? 0u : 64u;
int ks = 8;
if (cwi < R) {
unsigned m = lm;
for (int i = 0; i < cwi; ++i) m &= m - 1u;
ks = __ffs(m) - 1;
}
uint4 v[8];
#pragma unroll
for (int k = 0; k < 8; ++k) v[k] = make_uint4(0u, 0u, 0u, 0u);
unsigned pend = lm;
const long long tq = clock64();
while (pend) {
bool rdy = false;
if (lane < 8 && ((pend >> lane) & 1u)) rdy = dry || ld_acquire(tokc + t * 8 + lane) >= 128u;
const unsigned nm = __ballot_sync(FULL, rdy);
__syncwarp();
if (nm) {
#pragma unroll
for (int k = 0; k < 8; ++k) if ((nm >> k) & 1u) v[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
if ((nm >> ks) & 1u) {
const float twk = __shfl_sync(FULL, twl, ks);
const uint4 qv = ld_cg_u4(ssq + (size_t)(t * 8 + ks) * 128 + lane * 4);
const float S = (__uint_as_float(qv.x) + __uint_as_float(qv.y)) + (__uint_as_float(qv.z) + __uint_as_float(qv.w));
const float b1 = __shfl_down_sync(FULL, S, 1), b2 = __shfl_down_sync(FULL, S, 2), b3 = __shfl_down_sync(FULL, S, 3);
float Q = ((S + b1) + b2) + b3;
Q += __shfl_xor_sync(FULL, Q, 4);
Q += __shfl_xor_sync(FULL, Q, 8);
Q += __shfl_xor_sync(FULL, Q, 16);
if (lane == 0) st_sh_f32(rsm + 4 * ks, rsqrtf(Q * (1.f / 4096.f) + 1e-8f) * twk);
}
pend &= ~nm;
} else {
__nanosleep(32);
if (clock64() - tq > (1ll << 31)) __trap();
}
}
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0 && !dry) dbg[132 * 128 + t * 4 + 1] = gtimer();
#else
(void)dbg;
#endif
named_sync(7, NCW * 32);
if (cwi == 0 && lane < 8 && ((lm >> lane) & 1u) && !dry) tokc[t * 8 + lane] = 0u;
const float pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if ((lm >> k) & 1u) {
const float r = ld_sh_f32(rsm + 4 * k);
const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
a[2 * i] = __fadd_rn(a[2 * i], __fmul_rn(__fmul_rn(__uint_as_float(w[i] << 16), pw[2 * i]), r));
a[2 * i + 1] = __fadd_rn(a[2 * i + 1], __fmul_rn(__fmul_rn(__uint_as_float(w[i] & 0xFFFF0000u), pw[2 * i + 1]), r));
}
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
if (!dry) *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
#endif
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
uint16_t* fkk = reinterpret_cast<uint16_t*>(sm + OFF_FK);
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
#if MBG_TLBW
if (tid >= 128 && tid < 128 + MBG_TLBW) {
const int G = (int)gridDim.x;
constexpr int P13 = (NLOC * 32 * KBN * CHUNK) >> 21, P2 = (NLOC * 16 * KBN * CHUNK) >> 21;
for (int pg = (int)blockIdx.x + G * (tid - 128); pg < P13 + P2; pg += G * MBG_TLBW) {
const uint8_t* a = pg < P13 ? p.w13 + ((size_t)pg << 21) : p.w2 + ((size_t)(pg - P13) << 21);
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
__syncthreads();
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
__syncthreads();
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
#if MBG_TL5
long long k0 = clock64();
#endif
const int c = cnt[lane];
int nf0 = 0;
if (p.epf) {
int key = c > 0 ? ((c << 5) | (31 - lane)) : 0, km = 0;
const int b = (int)blockIdx.x, rr = b >> 5, nf = p.epf < WST ? p.epf : WST;
const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 5;
#pragma unroll
for (int i = 0; i < 5; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0) {
nf0 = nf;
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
if (lane == 0) {
for (int s = 0; s < nf; ++s) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, fsrc + (size_t)s * SSTR, SBLK, B_WF + 8 * s, pol_first());
}
}
}
}
__syncwarp();
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (int)((unsigned)(c + nt - 1) / (unsigned)nt);
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (int)((unsigned)(c + p.nmax2 - 1) / (unsigned)p.nmax2);
const int tc2 = nt2 <= 1 ? c : (int)((unsigned)(c + nt2 - 1) / (unsigned)nt2);
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
#if MBG_TL5
long long k3 = clock64();
#endif
const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.head2) {
int f2 = 16 * ntr2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, f2, d); if (lane >= d) f2 += y2; }
int h2 = p.head2;
if (h2 < 0) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = (int)((unsigned)m % (unsigned)g16);
h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)
if (p.T <= 8) { h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0; if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128); }   // c6mg mg8: MB's T<=8 rule
}
const int f2t = __shfl_sync(FULL, f2, 31);
if (f2 <= f2t - h2) r2 = 0;
if (p.head2 < 0 && p.T > 8 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters
}
i2 = (16 * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = (16 * ntr2) << r2;
s2 = i2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = 0; uint32_t wph = 0;
ws = nf0;
int pcur = 0;   // mg-b clb
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (pcur >= tot1 + tot2 - 264) { mbar_wait_lean(B_WE + 8 * ws, wph ^ 1); }   // mg-b clb: claim later near the queue end
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
pcur = cur;
const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 1;
} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
const int r = __popc(__ballot_sync(FULL, s2 <= i2c));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = i2c - __shfl_sync(FULL, s2 - i2, r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 2;
}
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(smem_u32(rec)), "r"(ph), "r"(e), "r"(mg), "r"(oe + tok0) : "memory");
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(smem_u32(rec + 4)), "r"(n), "r"((n - 1) >> 3), "r"(256 * nte), "r"(rl | (uoff << 4)) : "memory");
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const uint8_t* srcw = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TAILK > 0
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8) | ((uint32_t)(it == 0 ? nf0 : 0) << 16) | ((it == 0 || pcur >= tot1 + tot2 - MBG_TAILK) ? (1u << 24) : 0u));   // mem H2: item 0 + last MBG_TAILK queue items keep the full ring
#else
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8) | ((uint32_t)(it == 0 ? nf0 : 0) << 16) | ((it == 0 || (ph == 1 && p.T > 16)) ? (1u << 24) : 0u));   // mem H1h: T <= 16 caps every item after item 0; T > 16 caps only w2 items (w13 keeps the full ring)
#endif
ws = (int)(st2 & 0xff); wph = st2 >> 8;
}
__syncwarp();
if (!ph) break;
}
return;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
#if MBG_EPF
if (p.epf) early_pf(p.w13, p.xm, p.T, p.epf, cnt, reinterpret_cast<int*>(sm + OFF_XCH), lane);
#endif
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, fkk, slot0, nit, 8 >> rl, lane);
#if MBG_FCF
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(ph == 1 ? p.ctrl + 2 + e : p.ctrl + 34, ph == 1 ? (unsigned)(8 >> rl) : 1u); }
#else
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
#endif
}
named_sync(5, NCW * 32 + 32);
return;
}
if (warp < 4) {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 2 + e) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
switch (rec[5]) {
case 0: if (ph == 1 && n <= 2) gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); else gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: __trap();
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
switch (rec[5]) {
case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
#if MBG_FCF
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#else
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#endif
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_FCF
fused_combine(p, sbase, cwi, lane, base2[32]);
#endif
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if N1_FC
cntw[0] = (int)prev;
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#if N1_FC
named_sync(7, NCW * 32);
for (int t = cntw[0]; t < p.T; t += (int)gridDim.x) {
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 1);
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 0);
}
#endif
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const int ls = ld_cg_s32(lstart);
int id[8];
float w[8];
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k);
u[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
}
float qs;
{
const float* q = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const uint4 q0 = ld_cg_u4(q), q1 = ld_cg_u4(q + 4), q2 = ld_cg_u4(q + 8), q3 = ld_cg_u4(q + 12);
qs = ((__uint_as_float(q0.x) + __uint_as_float(q0.y)) + (__uint_as_float(q0.z) + __uint_as_float(q0.w))) +
((__uint_as_float(q1.x) + __uint_as_float(q1.y)) + (__uint_as_float(q1.z) + __uint_as_float(q1.w))) +
((__uint_as_float(q2.x) + __uint_as_float(q2.y)) + (__uint_as_float(q2.z) + __uint_as_float(q2.w))) +
((__uint_as_float(q3.x) + __uint_as_float(q3.y)) + (__uint_as_float(q3.z) + __uint_as_float(q3.w)));
}
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
if ((tid & 7) == 0) red[tid >> 3] = qs;
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const bool lk = ((id[k] - ls) & 255) < 32;
const float r = lk ? rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
__global__ void __launch_bounds__(128, 16) moe_combine_tk(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned* tokc, int T, unsigned long long* dbg) {
extern __shared__ __align__(16) float tk_sm[];
float* red = tk_sm;
float (*stw)[8] = reinterpret_cast<float (*)[8]>(tk_sm + 8);
unsigned* smask = reinterpret_cast<unsigned*>(tk_sm + 24);
unsigned* stg = reinterpret_cast<unsigned*>(tk_sm + 26);
int* ssel = reinterpret_cast<int*>(tk_sm + 28);
const int tid = threadIdx.x, NU = T * 8, G = (int)gridDim.x;
const int c0 = ((int)blockIdx.x & 7) * 512 + tid * 4;
#if MBG_TL2
if (tid == 0 && dbg) {
unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
dbg[132 * 128 + 4 * 300 + blockIdx.x] = gtimer(); dbg[132 * 128 + 4 * 300 + 128 + blockIdx.x] = sm;
}
#endif
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + c0));
if (tid < 32) {
const int ls = ld_cg_s32(lstart);
const int k = tid & 7, uk = (int)blockIdx.x + (tid >> 3) * G;
const bool val = tid < 16 && uk < NU;
const int id = val ? ld_cg_s32(ids + (uk >> 3) * 8 + k) : 0;
const bool lk = val && ((id - ls) & 255) < 32;
if (val) stw[tid >> 3][k] = ld_cg_f32(tw + (uk >> 3) * 8 + k);
const unsigned bm = __ballot_sync(0xffffffffu, lk);
if (tid == 0) {
smask[0] = bm & 0xFFu; smask[1] = (bm >> 8) & 0xFFu;
stg[0] = 128u * __popc(bm & 0xFFu); stg[1] = 128u * __popc(bm & 0xFF00u);
}
}
int pend = ((int)blockIdx.x < NU ? 1 : 0) | ((int)blockIdx.x + G < NU ? 2 : 0);
while (pend) {
if (tid == 0) {
const long long t0 = clock64();
int sel = -1;
const unsigned tg0 = stg[0], tg1 = stg[1];
for (;;) {
if ((pend & 1) && (tg0 == 0u || ld_acquire(tokc + ((int)blockIdx.x >> 3)) >= tg0)) { sel = 0; break; }
if ((pend & 2) && (tg1 == 0u || ld_acquire(tokc + (((int)blockIdx.x + G) >> 3)) >= tg1)) { sel = 1; break; }
__nanosleep(32);
if (clock64() - t0 > (1ll << 31)) __trap();
}
*ssel = sel;
}
__syncthreads();
const int ks = *ssel;
pend &= ~(1 << ks);
const int t = ((int)blockIdx.x + ks * G) >> 3;
const unsigned lm = smask[ks];
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
unsigned old = 0u;
if (tid == 0) old = atomicAdd(tokc + 512 + t, 1u);
int kl[4];
{
unsigned m = lm;
#pragma unroll
for (int j = 0; j < 4; ++j) { kl[j] = m ? __ffs(m) - 1 : 8; m &= m - 1u; }
}
uint2 v[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
if (kl[j] < 8) v[j] = ld_cg_u2(y + (size_t)(t * 8 + kl[j]) * 4096 + c0);
{
const int k = tid >> 4, h = tid & 1;
float sa = 0.f, sb = 0.f;
if ((lm >> k) & 1u) {
const float* q = ssq + (size_t)(t * 8 + k) * 128 + ((tid >> 1) & 7) * 16 + h * 8;
const uint4 qa = ld_cg_u4(q), qb = ld_cg_u4(q + 4);
sa = (__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w));
sb = (__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w));
}
const float s2 = __shfl_down_sync(0xffffffffu, sa, 1), s3 = __shfl_down_sync(0xffffffffu, sb, 1);
float qs = ((sa + sb) + s2) + s3;
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
qs += __shfl_xor_sync(0xffffffffu, qs, 8);
if ((tid & 15) == 0) red[k] = qs;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (kl[j] < 8) {
const float r = rsqrtf(red[kl[j]] * (1.f / 4096.f) + 1e-8f) * stw[ks][kl[j]];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y & 0xFFFF0000u), pw.w), r));
}
}
for (unsigned m = __popc(lm) > 4 ? lm & ~((2u << kl[3]) - 1u) : 0u; m; m &= m - 1u) {
const int k = __ffs(m) - 1;
const uint2 w = ld_cg_u2(y + (size_t)(t * 8 + k) * 4096 + c0);
const float r = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * stw[ks][k];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(w.x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(w.y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), pw.w), r));
}
__nv_bfloat162 h0 = __floats2bfloat162_rn(a0, a1), h1 = __floats2bfloat162_rn(a2, a3);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + c0) =
make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
if (tid == 0 && old == 7u) { tokc[t] = 0u; tokc[512 + t] = 0u; }
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
__syncthreads();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
cudaFuncSetAttribute(moe_combine_tk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.postw = postw.data_ptr<float>(); p.ssq = ssq.data_ptr<float>();
p.tw = tw.data_ptr<float>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.T = (int)xm.size(0);
const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = 16;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
#if N1_FC
TORCH_CHECK(tk && !(flags & 2), "n1 fc: token-ready combine required");
#endif
cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
#if N1_FC
return;
#endif
#if MBG_FCF
return;
#else
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
if (tk) {
c2.gridDim = dim3((unsigned)(p.T * 8 <= 128 ? p.T * 8 : 128)); c2.blockDim = dim3(128); c2.dynamicSmemBytes = 128;
c2.numAttrs = 1;
cudaLaunchKernelEx(&c2, moe_combine_tk, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), p.tokc, p.T, p.dbg);
return;
}
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr);
#endif
}
'''
mg_CUDA_SRC_T8 = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 4
#endif
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_CONS
#define MBG_CONS 0
#endif
#ifndef MBG_TKREL
#define MBG_TKREL 1
#endif
#ifndef MBG_EPF
#define MBG_EPF 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
#ifndef N1_FC
#define N1_FC 1
#endif
#ifndef MBG_INFL
#define MBG_INFL 2
#endif
#ifndef MBG_TAILK
#define MBG_TAILK 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 16;
constexpr int XSLOT = 16384;
#ifndef MBG_XST
#define MBG_XST 2
#endif
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int NLOC = 32;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_FK = OFF_LOC + MAXR;
constexpr int OFF_CNTW = OFF_FK + MAXR * 2;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_BAR = OFF_ITEM + IR * IRW * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W2RL = (size_t)NLOC * 16 * 16 * SSTR;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) { return 8 * (nb + 1); }
__host__ __device__ constexpr int kx_of(int np) { return np <= 8 ? 16 : (np <= 16 ? 8 : 4); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
// w8_cpfast wp: consumer wait as one PTX try_wait loop (block-local labels, CUTLASS ClusterBarrier::wait form) with the
// same suspend hint: no C++-level branch around a call, so no convergence block per wait.
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ int ld_sh_u16(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(addr)); return (int)v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;   // dqX xor layout; K31 s6+s4+v2: x * (2^s + 2^31) == (x << s) ^ ((x & 1) << 31) stays IMAD (no SHF.L)
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma0f(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf_lo(uint32_t r) {
uint32_t d; asm("mul.lo.u32 %0, %1, 65536;" : "=r"(d) : "r"(r)); return __uint_as_float(d);
}
__device__ __forceinline__ float bf_hi(uint32_t r) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x3F800000u)); return __uint_as_float(d);
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t hm64(uint32_t a) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x5F805F80u)); return r;
}
__device__ __forceinline__ uint4 hmul64(uint4 v) { return make_uint4(hm64(v.x), hm64(v.y), hm64(v.z), hm64(v.w)); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t R0, uint32_t R1, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
uint4 bhh[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) bhh[h][i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy);
struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs,
uint32_t fka, const float (&pw)[4]) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
float sq[N / 4];
#pragma unroll
for (int i = 0; i < N / 4; ++i) sq[i] = 0.f;
int fr[N / 4];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
fr[2 * j] = tok < n ? ld_sh_u16(fka + 2 * (slot0 + tok)) : 0;
fr[2 * j + 1] = tok + 1 < n ? ld_sh_u16(fka + 2 * (slot0 + tok + 1)) : 0;
}
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const float p0 = pw[2 * b], p1 = pw[2 * b + 1];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (tok + h < n) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
sq[2 * j + h] += f0 * f0 + f1 * f1;
}
}
}
}
#pragma unroll
for (int i = 0; i < N / 4; ++i) {
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 4);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 8);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 16);
}
if (g == 0) {
const int u = mg * 8 + cw * 4 + wl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) p.ssq[(size_t)fr[2 * j] * 128 + u] = sq[2 * j];
if (tok + 1 < n) p.ssq[(size_t)fr[2 * j + 1] * 128 + u] = sq[2 * j + 1];
}
}
}
}
#if MBG_CONS == 1
template <int N>
__device__ __forceinline__ void mma_k64_rev(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int h = 1 - hh;
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
const int u = 1 - uu, s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#endif
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
#if MBG_CONS == 1
#error "r12 bytes codec: MBG_CONS == 1 unsupported"
#endif
mma_k64<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}

__device__ __forceinline__ void mma_cp(float (&d0)[4], float (&d1)[4], const uint4 q0, const uint4 q1, const uint4 (&f)[2]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq_raw(w0[s]), A1 = dq_raw(w1[s]);
const uint32_t b0 = u ? f[h].z : f[h].x, b1 = u ? f[h].w : f[h].y;
if (s == 0) { mma0f(d0, A0, b0, b1); mma0f(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
}
__device__ __forceinline__ void cons_stage_cp(float (&ac)[8], uint4 (&fa)[2], uint4 (&fb)[2], uint32_t wb, uint32_t xb,
uint32_t xhalf, bool pa, bool pb, uint32_t bo0, uint32_t bo1, uint32_t offx,
uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x58005800u), R1a = lop3_m6(cx << 4, 0x5A005A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x5A005A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
if (pa) { fa[0] = ld_sh_u4(xb + bo0); fa[1] = ld_sh_u4(xb + bo1); }
if (pb) { fb[0] = ld_sh_u4(xb + xhalf + bo0); fb[1] = ld_sh_u4(xb + xhalf + bo1); }
float da0[4], da1[4], db0[4], db1[4];
mma_cp(da0, da1, qa0, qa1, fa);
mma_cp(db0, db1, qb0, qb1, fb);
const float s0al = bf_lo(R0a), s0ah = bf_hi(R0a), s1al = bf_lo(R1a), s1ah = bf_hi(R1a);
const float s0bl = bf_lo(R0b), s0bh = bf_hi(R0b), s1bl = bf_lo(R1b), s1bh = bf_hi(R1b);
ac[0] = fmaf(s0bl, db0[0], fmaf(s0al, da0[0], ac[0]));
ac[1] = fmaf(s0bl, db0[1], fmaf(s0al, da0[1], ac[1]));
ac[2] = fmaf(s0bh, db0[2], fmaf(s0ah, da0[2], ac[2]));
ac[3] = fmaf(s0bh, db0[3], fmaf(s0ah, da0[3], ac[3]));
ac[4] = fmaf(s1bl, db1[0], fmaf(s1al, da1[0], ac[4]));
ac[5] = fmaf(s1bl, db1[1], fmaf(s1al, da1[1], ac[5]));
ac[6] = fmaf(s1bh, db1[2], fmaf(s1ah, da1[2], ac[6]));
ac[7] = fmaf(s1bh, db1[3], fmaf(s1ah, da1[3], ac[7]));
}
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
const int g = lane >> 2, t = lane & 3, tp = rec[4];
const bool pa = tp == 1 ? g == 2 * t : (g >> 1) == t;
const bool pb = tp == 1 ? g == 2 * t + 1 : (g >> 1) == t;
const int tau = tp == 1 ? 0 : (g & 1);
const uint32_t bo0 = (uint32_t)(tau * 128 + (((2 * t) ^ tau) << 4));
const uint32_t bo1 = (uint32_t)(tau * 128 + (((2 * t + 1) ^ tau) << 4));
float ac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) ac[i] = 0.f;
uint4 fa[2], fb[2];
#pragma unroll
for (int h = 0; h < 2; ++h) { fa[h] = make_uint4(0u, 0u, 0u, 0u); fb[h] = make_uint4(0u, 0u, 0u, 0u); }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x58005800u : 0x5A005A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(ac, fa, fb, wbase + rg.ws * WBYTES, xb, xhalf, pa, pb, bo0, bo1, offx, offy, sy, cyc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
float acc0[4], acc1[4];
acc0[0] = tp == 1 ? ac[0] + ac[1] : ac[0]; acc0[1] = ac[1];
acc0[2] = tp == 1 ? ac[2] + ac[3] : ac[2]; acc0[3] = ac[3];
acc1[0] = tp == 1 ? ac[4] + ac[5] : ac[4]; acc1[1] = ac[5];
acc1[2] = tp == 1 ? ac[6] + ac[7] : ac[6]; acc1[3] = ac[7];
// w7_kgpar cpR: LANE-PARALLEL cp item end. After the quad shuffles all four t-lanes of a quad hold the same sums, so lane t
// finishes block bq = t >> 1, token hq = t & 1 (rows g, g + 8) instead of lane t == 0 doing all four (b, token) pairs:
// 2 partial loads per k-group (was 8), one y block / one silu (was four). Same values, same adds in the same order.
// cpS: quad REDUCE-SCATTER instead of the full xor-1 / xor-2 butterfly on all 8 values (16 -> 6 SHFL per warp): lane t
// keeps (bq, hq); every kept value is own + partner at both levels, exactly as in the butterfly.
const int bq = t >> 1, hq = t & 1;
float u[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float* a = (i >> 1) ? acc1 : acc0;
const int r = 2 * (i & 1);
u[i] = (hq ? a[r + 1] : a[r]) + __shfl_xor_sync(0xffffffffu, hq ? a[r] : a[r + 1], 1);
}
float vg = (bq ? u[2] : u[0]) + __shfl_xor_sync(0xffffffffu, bq ? u[0] : u[2], 2);
float v8 = (bq ? u[3] : u[1]) + __shfl_xor_sync(0xffffffffu, bq ? u[1] : u[3], 2);
const uint32_t xc = sbase + OFF_XCH;
// cpRh: the item-end operands (record fields, gs, fr) are read before the k-group barrier (kg0 only).
int ug = 0, n = 0, mgx = 0, s0x = 0, fr = 0;
bool w13 = false;
float gs = 0.f;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
st_sh_f32(a, vg); st_sh_f32(a + 128, v8);
} else {
ug = ((rec[7] >> 4) & 15) + uo; n = rec[4]; mgx = rec[2]; s0x = rec[3]; w13 = rec[0] == 1;
if (hq < n && !w13) fr = ld_sh_u16(sbase + OFF_FK + 2 * (s0x + hq));
gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((w13 ? 0 : 32) + rec[1]));
}
named_sync(2, NCW * 32);
if (kg == 0) {
{
const uint32_t KST = (uint32_t)(U * N * 128);
uint32_t a = xc + (uint32_t)(uo * N * 32 + lane) * 4;
vg += ld_sh_f32(a); v8 += ld_sh_f32(a + 128);   // k = 1 (NKG >= 2)
#pragma unroll 1
for (int k = 2; k < NKG; k += 2) {   // NKG - 1 is odd: pairs k, k + 1; same adds in the same order
a += KST;
const float x0 = ld_sh_f32(a), x1 = ld_sh_f32(a + 128), y0 = ld_sh_f32(a + KST), y1 = ld_sh_f32(a + KST + 128);
vg += x0; v8 += x1;
vg += y0; v8 += y1;
a += KST;
}
}
const int cw = ug >> 2, wl = ug & 3;
const bool ok = hq < n;
if (w13) {
const float gu = gs * 18446744073709551616.0f;
if (ok) p.act[(size_t)(s0x + hq) * 4096 + (mgx * 4 + 2 * cw + bq) * 32 + wl * 8 + g] = __float2bfloat16_rn(silu_mul(gs * vg, gu * v8));
} else {
float sq = 0.f;
if (ok) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * vg), v1 = __float2bfloat16_rn(gs * v8);
__nv_bfloat16* dst = p.y + (size_t)fr * 4096 + (mgx * 4 + 2 * cw + bq) * 64 + wl * 16 + g;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * (bq ? pw[2] : pw[0]), f1 = __bfloat162float(v1) * (bq ? pw[3] : pw[1]);
sq += f0 * f0 + f1 * f1;
}
sq += __shfl_xor_sync(0xffffffffu, sq, 2);   // b pair (lanes t, t ^ 2 = same token): (0 + s0) + s1 == s0 + s1
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
if (g == 0 && bq == 0 && ok) p.ssq[(size_t)fr * 128 + mgx * 8 + cw * 4 + wl] = sq;
}
}
}
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int slot0,
int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = 16, NP = 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* r0 = p.xm + (size_t)toks[slot0] * 4096 + c * 8;
const __nv_bfloat16* r1 = p.xm + (size_t)toks[slot0 + (n > 1 ? 1 : 0)] * 4096 + c * 8;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
uint4 v[4];
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) v[m] = ld_cg_u4((j ? r1 : r0) + (kb0 + kbl) * 64);
}
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) st_sh_u4(dst0 + (uint32_t)((kbl * NP + j) * 128 + ((c ^ j) << 4)), hmul64(v[m]));
}
mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
#if MBG_FCF
__device__ __forceinline__ void fused_combine(const Params& p, uint32_t sbase, int cwi, int lane, int tot2) {
const int NQ = p.T * 16, G = (int)gridDim.x, wi = cwi & 7;
const bool worker = cwi < 8;
const uint32_t rsm = sbase + OFF_XCH + (uint32_t)wi * 32;
const int q0 = wi * G + (int)blockIdx.x;
const int ls = ld_cg_s32(p.lstart);
float pw[8];
bool lok = false;
float twk = 0.f;
if (q0 < NQ) {
const int t = q0 >> 4;
if (worker) {
const int c0 = (q0 & 15) * 256 + lane * 8;
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
} else {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
}
#if MBG_TL2
if (p.dbg && worker && lane == 0 && q0 < NQ && (q0 & 15) == 0) p.dbg[132 * 128 + (q0 >> 4) * 4] = gtimer();
#endif
if (cwi == 0 && lane == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 34) < (unsigned)tot2) { __nanosleep(128); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(2, NCW * 32);
#pragma unroll 1
for (int base = 0; base < NQ; base += 8 * G) {
const int q = base + q0;
const bool has = q < NQ;
const int t = q >> 4, c0 = (q & 15) * 256 + lane * 8;
uint4 u[8];
if (worker) {
if (has) {
if (base) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const __nv_bfloat16* yr = p.y + (size_t)(t * 8) * 4096 + c0;
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ld_cg_u4(yr + k * 4096);
}
} else if (has) {
if (base) {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
const float* qp = p.ssq + (size_t)(t * 8 + (lane >> 2)) * 128 + (lane & 3) * 32;
uint4 qv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) qv[i] = ld_cg_u4(qp + 4 * i);
float qs = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i)
qs += (__uint_as_float(qv[i].x) + __uint_as_float(qv[i].y)) + (__uint_as_float(qv[i].z) + __uint_as_float(qv[i].w));
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
if ((lane & 3) == 0) st_sh_f32(rsm + (lane >> 2) * 4, lok ? rsqrtf(qs * (1.f / 4096.f) + 1e-8f) * twk : 0.f);
}
named_sync(2, NCW * 32);
if (worker && has) {
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = ld_sh_f32(rsm + k * 4);
const bool lk = r != 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
named_sync(2, NCW * 32);
}
}
#endif
__device__ __forceinline__ void bulk_pf(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __noinline__ void early_pf(const uint8_t* w13, const __nv_bfloat16* xm, int T, int epf, const int* cnt, int* scr,
int lane) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
scr[gt + __popc(eq & ((1u << lane) - 1u))] = lane;
__syncwarp();
const int er = scr[lane];
__syncwarp();
const int ntr = (__shfl_sync(FULL, c, er) + NMAX - 1) / NMAX;
int s = 32 * ntr;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, s, d); if (lane >= d) s += yv; }
const int cur = (int)blockIdx.x;
const int r = __popc(__ballot_sync(FULL, s <= cur));
const int rr = r < 32 ? r : 31;
const int e = __shfl_sync(FULL, er, rr), ntl = __shfl_sync(FULL, ntr, rr);
const int lo = cur - __shfl_sync(FULL, s - 32 * ntr, rr);
if (r < 32 && ntl > 0 && lane < (epf & 7)) {
const int mg = ntl == 1 ? lo : lo / ntl;
bulk_pf(w13 + (((size_t)e * 32 + mg) * 16 + (size_t)lane) * SSTR, SBLK);
}
if ((epf & 8) && lane == 31 && cur < T) bulk_pf(xm + (size_t)cur * 4096, 8192);
}
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
#if MBG_TKREL
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
#else
__threadfence();
if (lane < n) atomicAdd(tokc + toks[slot0 + lane], (unsigned)u);
#endif
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void gcopy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
gcopy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_rp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int ph,
int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT + sw;
gcopy<NP, KX, NR, 0>(dst0, rp, act);
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = (ring >> 8) & 1u;
const int nf0r = (int)((ring >> 16) & 0xffu);
const bool icap = ((ring >> 24) & 1u) == 0u;   // mem H1: <= MBG_INFL stages in flight; ring bit 24 (item 0, tail) = full ring
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS - nf0r;
src += (size_t)nf0r * SSTR;
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (int q = 0; q < NST / WST; ++q) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (icap) { const int k = (s + WST - MBG_INFL) % WST; mbar_wait_lean(B_WF + 8 * k, k < s ? wph : wph ^ 1); }
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)s * SSTR, SBLK, B_WF + 8 * s, polw);
}
__syncwarp();
}
src += (size_t)WST * SSTR;
wph ^= 1;
}
return (uint32_t)ws | (wph << 8);
}
for (int st = 0; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (icap) { const int k = ws >= MBG_INFL ? ws - MBG_INFL : ws + WST - MBG_INFL; mbar_wait_lean(B_WF + 8 * k, k < ws ? wph : wph ^ 1); }
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * ws, SBLK);
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * SSTR, SBLK, B_WF + 8 * ws, polw);
(void)U; (void)KPS; (void)uoff;
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
return (uint32_t)ws | (wph << 8);
}
#if N1_FC
__device__ __noinline__ void n1_reader3(const __nv_bfloat16* y, const float* ssq, const int* ids, const int* lstart, const float* tw,
const float* postw, __nv_bfloat16* out, unsigned* tokc, unsigned long long* dbg, int t, uint32_t rsm,
int cwi, int lane, int dry) {
const unsigned FULL = 0xffffffffu;
const int ls = ld_cg_s32(lstart);
const int idl = lane < 8 ? ld_cg_s32(ids + t * 8 + lane) : 0;
const float twl = lane < 8 ? ld_cg_f32(tw + t * 8 + lane) : 0.f;
const unsigned lm = __ballot_sync(FULL, lane < 8 && ((idl - ls) & 255) < 32);
const int R = __popc(lm);
const int c0 = cwi * 256 + lane * 8;
const float4 pa = __ldg(reinterpret_cast<const float4*>(postw + c0)), pb = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
rsm += dry ? 0u : 64u;
int ks = 8;
if (cwi < R) {
unsigned m = lm;
for (int i = 0; i < cwi; ++i) m &= m - 1u;
ks = __ffs(m) - 1;
}
uint4 v[8];
#pragma unroll
for (int k = 0; k < 8; ++k) v[k] = make_uint4(0u, 0u, 0u, 0u);
unsigned pend = lm;
const long long tq = clock64();
while (pend) {
bool rdy = false;
if (lane < 8 && ((pend >> lane) & 1u)) rdy = dry || ld_acquire(tokc + t * 8 + lane) >= 128u;
const unsigned nm = __ballot_sync(FULL, rdy);
__syncwarp();
if (nm) {
#pragma unroll
for (int k = 0; k < 8; ++k) if ((nm >> k) & 1u) v[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
if ((nm >> ks) & 1u) {
const float twk = __shfl_sync(FULL, twl, ks);
const uint4 qv = ld_cg_u4(ssq + (size_t)(t * 8 + ks) * 128 + lane * 4);
const float S = (__uint_as_float(qv.x) + __uint_as_float(qv.y)) + (__uint_as_float(qv.z) + __uint_as_float(qv.w));
const float b1 = __shfl_down_sync(FULL, S, 1), b2 = __shfl_down_sync(FULL, S, 2), b3 = __shfl_down_sync(FULL, S, 3);
float Q = ((S + b1) + b2) + b3;
Q += __shfl_xor_sync(FULL, Q, 4);
Q += __shfl_xor_sync(FULL, Q, 8);
Q += __shfl_xor_sync(FULL, Q, 16);
if (lane == 0) st_sh_f32(rsm + 4 * ks, rsqrtf(Q * (1.f / 4096.f) + 1e-8f) * twk);
}
pend &= ~nm;
} else {
__nanosleep(32);
if (clock64() - tq > (1ll << 31)) __trap();
}
}
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0 && !dry) dbg[132 * 128 + t * 4 + 1] = gtimer();
#else
(void)dbg;
#endif
named_sync(7, NCW * 32);
if (cwi == 0 && lane < 8 && ((lm >> lane) & 1u) && !dry) tokc[t * 8 + lane] = 0u;
const float pw[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if ((lm >> k) & 1u) {
const float r = ld_sh_f32(rsm + 4 * k);
const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
a[2 * i] = __fadd_rn(a[2 * i], __fmul_rn(__fmul_rn(__uint_as_float(w[i] << 16), pw[2 * i]), r));
a[2 * i + 1] = __fadd_rn(a[2 * i + 1], __fmul_rn(__fmul_rn(__uint_as_float(w[i] & 0xFFFF0000u), pw[2 * i + 1]), r));
}
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
if (!dry) *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (dbg && cwi == 0 && lane == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
#endif
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
uint16_t* fkk = reinterpret_cast<uint16_t*>(sm + OFF_FK);
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
#if MBG_TLBW
if (tid >= 128 && tid < 128 + MBG_TLBW) {
const int G = (int)gridDim.x;
constexpr int P13 = (NLOC * 32 * KBN * CHUNK) >> 21, P2 = (NLOC * 16 * KBN * CHUNK) >> 21;
for (int pg = (int)blockIdx.x + G * (tid - 128); pg < P13 + P2; pg += G * MBG_TLBW) {
const uint8_t* a = pg < P13 ? p.w13 + ((size_t)pg << 21) : p.w2 + ((size_t)(pg - P13) << 21);
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
__syncthreads();
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
__syncthreads();
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
#if MBG_TL5
long long k0 = clock64();
#endif
const int c = cnt[lane];
int nf0 = 0;
if (p.epf) {
int key = c > 0 ? ((c << 5) | (31 - lane)) : 0, km = 0;
const int b = (int)blockIdx.x, rr = b >> 5, nf = p.epf < WST ? p.epf : WST;
const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 5;
#pragma unroll
for (int i = 0; i < 5; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0) {
nf0 = nf;
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
if (lane == 0) {
for (int s = 0; s < nf; ++s) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, fsrc + (size_t)s * SSTR, SBLK, B_WF + 8 * s, pol_first());
}
}
}
}
__syncwarp();
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (int)((unsigned)(c + nt - 1) / (unsigned)nt);
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (int)((unsigned)(c + p.nmax2 - 1) / (unsigned)p.nmax2);
const int tc2 = nt2 <= 1 ? c : (int)((unsigned)(c + nt2 - 1) / (unsigned)nt2);
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
#if MBG_TL5
long long k3 = clock64();
#endif
const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2, qn8 = 0;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.head2) {
int f2 = 16 * ntr2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, f2, d); if (lane >= d) f2 += y2; }
int h2 = p.head2;
if (h2 < 0) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = (int)((unsigned)m % (unsigned)g16);
h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)
if (p.T <= 8) { h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0; if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128); }   // c6mg mg8: MB's T<=8 rule
{ const int nx = __popc(__ballot_sync(FULL, c > 0)); const int tb = (int)((0x0050556002660000ull >> (4 * (nx < 15 ? nx : 15))) & 15ull); if (tb & 3) h2 = (tb & 3) == 1 ? 64 : 4000; qn8 = 16 * (tb >> 2); }   // mg-b t8tab: n-aware w2 tail split
}
const int f2t = __shfl_sync(FULL, f2, 31);
if (f2 <= f2t - h2) r2 = 0;
if (p.head2 < 0 && p.T > 8 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters
if (tcr2 > 0 && tcr2 <= 8 && f2 > f2t - qn8) r2 = 2;   // mg-b t8tab quarters
}
i2 = (16 * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = (16 * ntr2) << r2;
s2 = i2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = 0; uint32_t wph = 0;
ws = nf0;
int pcur = 0;   // mg-b clb
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (pcur >= tot1 + tot2 - 264) { mbar_wait_lean(B_WE + 8 * ws, wph ^ 1); }   // mg-b clb: claim later near the queue end
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
pcur = cur;
const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 1;
} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
const int r = __popc(__ballot_sync(FULL, s2 <= i2c));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = i2c - __shfl_sync(FULL, s2 - i2, r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 2;
}
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n; rec[5] = (n - 1) >> 3;
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const uint8_t* srcw = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TAILK > 0
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8) | ((uint32_t)(it == 0 ? nf0 : 0) << 16) | ((it == 0 || pcur >= tot1 + tot2 - MBG_TAILK) ? (1u << 24) : 0u));   // mem H2: item 0 + last MBG_TAILK queue items keep the full ring
#else
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8) | ((uint32_t)(it == 0 ? nf0 : 0) << 16) | ((it == 0 || (ph == 1 && p.T > 16)) ? (1u << 24) : 0u));   // mem H1h: T <= 16 caps every item after item 0; T > 16 caps only w2 items (w13 keeps the full ring)
#endif
ws = (int)(st2 & 0xff); wph = st2 >> 8;
}
__syncwarp();
if (!ph) break;
}
return;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
#if MBG_EPF
if (p.epf) early_pf(p.w13, p.xm, p.T, p.epf, cnt, reinterpret_cast<int*>(sm + OFF_XCH), lane);
#endif
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, fkk, slot0, nit, 8 >> rl, lane);
#if MBG_FCF
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(ph == 1 ? p.ctrl + 2 + e : p.ctrl + 34, ph == 1 ? (unsigned)(8 >> rl) : 1u); }
#else
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
#endif
}
named_sync(5, NCW * 32 + 32);
return;
}
if (warp < 4) {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 2 + e) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
switch (rec[5]) {
case 0: if (ph == 1 && n <= 2) gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); else gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: __trap();
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
switch (rec[5]) {
case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
#if MBG_FCF
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#else
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#endif
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_FCF
fused_combine(p, sbase, cwi, lane, base2[32]);
#endif
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if N1_FC
cntw[0] = (int)prev;
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#if N1_FC
named_sync(7, NCW * 32);
for (int t = cntw[0]; t < p.T; t += (int)gridDim.x) {
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 1);
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 0);
}
#endif
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const int ls = ld_cg_s32(lstart);
int id[8];
float w[8];
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k);
u[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
}
float qs;
{
const float* q = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const uint4 q0 = ld_cg_u4(q), q1 = ld_cg_u4(q + 4), q2 = ld_cg_u4(q + 8), q3 = ld_cg_u4(q + 12);
qs = ((__uint_as_float(q0.x) + __uint_as_float(q0.y)) + (__uint_as_float(q0.z) + __uint_as_float(q0.w))) +
((__uint_as_float(q1.x) + __uint_as_float(q1.y)) + (__uint_as_float(q1.z) + __uint_as_float(q1.w))) +
((__uint_as_float(q2.x) + __uint_as_float(q2.y)) + (__uint_as_float(q2.z) + __uint_as_float(q2.w))) +
((__uint_as_float(q3.x) + __uint_as_float(q3.y)) + (__uint_as_float(q3.z) + __uint_as_float(q3.w)));
}
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
if ((tid & 7) == 0) red[tid >> 3] = qs;
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const bool lk = ((id[k] - ls) & 255) < 32;
const float r = lk ? rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
__global__ void __launch_bounds__(128, 16) moe_combine_tk(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned* tokc, int T, unsigned long long* dbg) {
extern __shared__ __align__(16) float tk_sm[];
float* red = tk_sm;
float (*stw)[8] = reinterpret_cast<float (*)[8]>(tk_sm + 8);
unsigned* smask = reinterpret_cast<unsigned*>(tk_sm + 24);
unsigned* stg = reinterpret_cast<unsigned*>(tk_sm + 26);
int* ssel = reinterpret_cast<int*>(tk_sm + 28);
const int tid = threadIdx.x, NU = T * 8, G = (int)gridDim.x;
const int c0 = ((int)blockIdx.x & 7) * 512 + tid * 4;
#if MBG_TL2
if (tid == 0 && dbg) {
unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
dbg[132 * 128 + 4 * 300 + blockIdx.x] = gtimer(); dbg[132 * 128 + 4 * 300 + 128 + blockIdx.x] = sm;
}
#endif
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + c0));
if (tid < 32) {
const int ls = ld_cg_s32(lstart);
const int k = tid & 7, uk = (int)blockIdx.x + (tid >> 3) * G;
const bool val = tid < 16 && uk < NU;
const int id = val ? ld_cg_s32(ids + (uk >> 3) * 8 + k) : 0;
const bool lk = val && ((id - ls) & 255) < 32;
if (val) stw[tid >> 3][k] = ld_cg_f32(tw + (uk >> 3) * 8 + k);
const unsigned bm = __ballot_sync(0xffffffffu, lk);
if (tid == 0) {
smask[0] = bm & 0xFFu; smask[1] = (bm >> 8) & 0xFFu;
stg[0] = 128u * __popc(bm & 0xFFu); stg[1] = 128u * __popc(bm & 0xFF00u);
}
}
int pend = ((int)blockIdx.x < NU ? 1 : 0) | ((int)blockIdx.x + G < NU ? 2 : 0);
while (pend) {
if (tid == 0) {
const long long t0 = clock64();
int sel = -1;
const unsigned tg0 = stg[0], tg1 = stg[1];
for (;;) {
if ((pend & 1) && (tg0 == 0u || ld_acquire(tokc + ((int)blockIdx.x >> 3)) >= tg0)) { sel = 0; break; }
if ((pend & 2) && (tg1 == 0u || ld_acquire(tokc + (((int)blockIdx.x + G) >> 3)) >= tg1)) { sel = 1; break; }
__nanosleep(32);
if (clock64() - t0 > (1ll << 31)) __trap();
}
*ssel = sel;
}
__syncthreads();
const int ks = *ssel;
pend &= ~(1 << ks);
const int t = ((int)blockIdx.x + ks * G) >> 3;
const unsigned lm = smask[ks];
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
unsigned old = 0u;
if (tid == 0) old = atomicAdd(tokc + 512 + t, 1u);
int kl[4];
{
unsigned m = lm;
#pragma unroll
for (int j = 0; j < 4; ++j) { kl[j] = m ? __ffs(m) - 1 : 8; m &= m - 1u; }
}
uint2 v[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
if (kl[j] < 8) v[j] = ld_cg_u2(y + (size_t)(t * 8 + kl[j]) * 4096 + c0);
{
const int k = tid >> 4, h = tid & 1;
float sa = 0.f, sb = 0.f;
if ((lm >> k) & 1u) {
const float* q = ssq + (size_t)(t * 8 + k) * 128 + ((tid >> 1) & 7) * 16 + h * 8;
const uint4 qa = ld_cg_u4(q), qb = ld_cg_u4(q + 4);
sa = (__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w));
sb = (__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w));
}
const float s2 = __shfl_down_sync(0xffffffffu, sa, 1), s3 = __shfl_down_sync(0xffffffffu, sb, 1);
float qs = ((sa + sb) + s2) + s3;
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
qs += __shfl_xor_sync(0xffffffffu, qs, 8);
if ((tid & 15) == 0) red[k] = qs;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (kl[j] < 8) {
const float r = rsqrtf(red[kl[j]] * (1.f / 4096.f) + 1e-8f) * stw[ks][kl[j]];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y & 0xFFFF0000u), pw.w), r));
}
}
for (unsigned m = __popc(lm) > 4 ? lm & ~((2u << kl[3]) - 1u) : 0u; m; m &= m - 1u) {
const int k = __ffs(m) - 1;
const uint2 w = ld_cg_u2(y + (size_t)(t * 8 + k) * 4096 + c0);
const float r = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * stw[ks][k];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(w.x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(w.y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), pw.w), r));
}
__nv_bfloat162 h0 = __floats2bfloat162_rn(a0, a1), h1 = __floats2bfloat162_rn(a2, a3);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + c0) =
make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
if (tid == 0 && old == 7u) { tokc[t] = 0u; tokc[512 + t] = 0u; }
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
__syncthreads();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
cudaFuncSetAttribute(moe_combine_tk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.postw = postw.data_ptr<float>(); p.ssq = ssq.data_ptr<float>();
p.tw = tw.data_ptr<float>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.T = (int)xm.size(0);
const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = 16;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
#if N1_FC
TORCH_CHECK(tk && !(flags & 2), "n1 fc: token-ready combine required");
#endif
cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
#if N1_FC
return;
#endif
#if MBG_FCF
return;
#else
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
if (tk) {
c2.gridDim = dim3((unsigned)(p.T * 8 <= 128 ? p.T * 8 : 128)); c2.blockDim = dim3(128); c2.dynamicSmemBytes = 128;
c2.numAttrs = 1;
cudaLaunchKernelEx(&c2, moe_combine_tk, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), p.tokc, p.T, p.dbg);
return;
}
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr);
#endif
}
'''

mg_EXT = None


def mg_ext():
    global mg_EXT
    if mg_EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        src = mg_CUDA_SRC_T8
        h = hashlib.sha256((src + str(mg_MODE) + mg_DEFS).encode()).hexdigest()[:16]
        mg_EXT = load_inline(
            name="okc_r12b_mgc_" + h,
            cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
                        "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
                        "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
                        "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
                        "torch::Tensor ssq, torch::Tensor tokc);",
            cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                               f"-DMBG_MODE={mg_MODE}"] + [f"-D{d}" for d in mg_DEFS.split(",") if d],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return mg_EXT


# c6mg msplit: per-T-range MG modules (T<=8: this file's MG source; T>8: s36c's original MG source, = module
# okc_r12b_mgc_9dcf8d9f89812015 / hot T>16: + c6mg ffx), all built in prepare.
_C6MG_MG8_LINE = "if (p.T <= 8) { h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0; if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128); }   // c6mg mg8: MB's T<=8 rule\n"
_C6MG_FFX_OLD = r'''const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 5;
#pragma unroll
for (int i = 0; i < 5; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0) {
nf0 = nf;
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
'''
_C6MG_FFX_NEW = r'''int fe = -1, fmg = 0, fbase = 0;   // c6mg ffx: first item for any nt (count-ranked, 32 * nt items per expert)
(void)rr;
#pragma unroll
for (int i = 0; i < 5; ++i) {
km = __reduce_max_sync(FULL, key);
const int ci = km >> 5, nti = (ci + NMAX - 1) / NMAX;
if (km > 0 && b < fbase + 32 * nti) { const int lo = b - fbase; fe = 31 - (km & 31); fmg = nti == 1 ? lo : lo / nti; break; }
fbase += 32 * nti;
if (lane == 31 - (km & 31)) key = 0;
}
if (fe >= 0) {
nf0 = nf;
const uint8_t* fsrc = p.w13 + ((size_t)fe * 32 + fmg) * 16 * SSTR;
'''
_C6MG_EXT = {}


def _c6mg_src(kind):
    src = mg_CUDA_SRC
    if kind == "t8":
        return src
    assert src.count(_C6MG_MG8_LINE) == 1
    src = src.replace(_C6MG_MG8_LINE, "").replace("if (p.head2 < 0 && p.T > 8 && tcr2", "if (p.head2 < 0 && tcr2")
    if kind == "hot":
        assert src.count(_C6MG_FFX_OLD) == 1
        src = src.replace(_C6MG_FFX_OLD, _C6MG_FFX_NEW)
    return src


def _c6mg_ext(kind):
    e = _C6MG_EXT.get(kind)
    if e is None:
        if kind == "t8":
            e = mg_ext()
        else:
            src = _c6mg_src(kind)   # arch env: set by mg_ext() above (kind "t8" is always built first)
            h = hashlib.sha256((src + str(mg_MODE) + mg_DEFS).encode()).hexdigest()[:16]
            e = load_inline(
                name="okc_r12b_mgc_" + h,
                cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
                            "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
                            "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
                            "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
                            "torch::Tensor ssq, torch::Tensor tokc);",
                cuda_sources=src, functions=["run"],
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                   f"-DMBG_MODE={mg_MODE}"] + [f"-D{d}" for d in mg_DEFS.split(",") if d],
                extra_cflags=["-O3", "-std=c++20"], verbose=False)
        _C6MG_EXT[kind] = e
    return e


def _c6mg_kind(T):
    return "t8" if T <= 8 else ("hot" if T > 16 else "lo")


def _c6mg_build():
    for k in ("t8", "lo", "hot"):   # "t8" first: mg_ext() sets the arch env for the others
        _c6mg_ext(k)


                                                                                           

def mg_check_tables():
    ''
    import random
    rnd = random.Random(1)
    for _ in range(200):
        w = rnd.getrandbits(32)
        rot = lambda x, s: ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF              
        outs = [w & mg_MSK, rot(w, 10) & mg_MSK, rot(w, 13) & mg_MSK, (((w & mg_IMAD_P) * mg_IMAD_K) & 0xFFFFFFFF) & mg_MSK]
        for P in range(4):
            for L in range(2):
                tgt = (6 + 16 * L, 7 + 16 * L, 8 + 16 * L, 15 + 16 * L)
                for bit in range(4):
                    assert ((outs[P] >> tgt[bit]) & 1) == ((w >> mg_POS[(P, L)][bit]) & 1)
        used = sorted(b for v in mg_POS.values() for b in v)
        assert used == list(range(32))


def mg_encode(wq, sf, row_perm):
    ''
    R = wq.shape[0]
    dev = wq.device
    if row_perm is not None:
        wq = wq[row_perm]
        sf = sf[row_perm]
    codes = torch.stack((wq & 15, wq >> 4), -1).view(R, 256, 16)
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    neg, zero = v < 0, v == 0
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = ex - 1
    M3f = (m * 2 - 1) * 8
    M3 = M3f.round().to(torch.int32)
    if not torch.equal(M3.float(), M3f) or int(E.min()) + mg_BZ < 0 or int(E.max()) + mg_BZ > 31:
        raise ValueError("scale outside the E5M3 re-encoding")
    sb = (((E + mg_BZ) << 3) | M3).to(torch.uint8)                                             
    MG = R // 256
    C = codes.view(MG, 2, 2, 4, 2, 8, 64, 4, 4, 2, 2)                                                  
    C = C.permute(0, 6, 1, 3, 2, 5, 7, 8, 9, 4, 10).contiguous()                                            
    C = C.view(MG, 64, 8, 2, 32, 4, 4, 2).to(torch.int64)                                           
    words = torch.zeros(C.shape[:6], dtype=torch.int64, device=dev)
    for P in range(4):
        for L in range(2):
            x = C[..., P, L]
            for bit, pos in enumerate(mg_POS[(P, L)]):
                words |= ((x >> bit) & 1) << pos
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    fp4 = words.contiguous().view(MG, 64, 8, 256).view(torch.uint8)                                  
    S = sb.view(MG, 2, 2, 4, 2, 8, 64, 4)                                                 
    S = S.permute(0, 6, 1, 3, 5, 7, 4, 2).contiguous().view(MG, 64, 8, 128)                                
    return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)


def mg_prep(weights):
    mg_check_tables()
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    perm13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
    w13 = torch.empty((mg_NLOC, 32, 64, 9216), dtype=torch.uint8, device=dev)
    w2 = torch.empty((mg_NLOC, 16, 64, 9216), dtype=torch.uint8, device=dev)
    for e in range(mg_NLOC):
        w13[e] = mg_encode(weights["w13"][e], weights["w13_sf"][e], perm13)
        w2[e] = mg_encode(weights["w2"][e], weights["w2_sf"][e], None)
    st = {
        "w13": w13, "w2": w2,
        "gs13": (weights["w13_gs"].float() * mg_GS_FIX).contiguous(),
        "gs2": (weights["w2_gs"].float() * mg_GS_FIX).contiguous(),
        "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "act": torch.empty((mg_MAXR, mg_D), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((mg_MAXR, mg_D), dtype=torch.bfloat16, device=dev),
        "slot_of": torch.empty((mg_MAXR,), dtype=torch.int32, device=dev),
        "ssq": torch.zeros((mg_MAXR * 128,), dtype=torch.float32, device=dev),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=dev),
        "tokc": torch.zeros((1024,), dtype=torch.int32, device=dev),                                              
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    mg_ext()
    torch.cuda.synchronize()
    return st


mg_NODBG = {}


def mg_nodbg(dev):
    t = mg_NODBG.get(dev)
    if t is None:
        t = mg_NODBG[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
    return t


def mg_moe(xm, ids, tw, local_start, st, flags=1, dbg=None):
    T = xm.shape[0]
    assert T * 8 <= mg_MAXR
    out = torch.empty((T, mg_D), dtype=torch.bfloat16, device=xm.device)
    ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
    tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    if st["codec"]:
        ext, a13, a2, g13, g2 = _c6mg_ext(_c6mg_kind(T)), st["w13c6"], st["w2c6"], st["gs13c"], st["gs2c"]
    elif st.get("c8"):   # m14w c8
        ext, a13, a2, g13, g2 = _m14w_ext_mg(), st["w13c86"], st["w2c86"], st["gs13"], st["gs2"]
    else:
        ext, a13, a2, g13, g2 = _s24f_mg_ext(), st["w13"], st["w2"], st["gs13"], st["gs2"]
    ext.run(a13, a2, g13, g2, xm.contiguous(), ids, ls, tw, st["postw"],
               st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | (mg_FLAGS_ADD if T <= 8 else mg_FLAGS_ADD_W),
               dbg if dbg is not None else mg_nodbg(xm.device), st["ssq"], st["tokc"])
    return out


# ====================================================================================================
# component mc_l101_16 (prefix mc_)
# ====================================================================================================
''
import hashlib
import os

import torch
from torch.utils.cpp_extension import load_inline

mc_D = 4096
mc_NLOC = 32
mc_BZ = 22                                                                         
mc_GS_FIX = 2.0 ** (29 - mc_BZ)
mc_NVAR = (8, 16, 24, 16, 24, 32, 48, 64)
mc_MAXR = 2304                                                  
mc_MSK = 0x81C081C0
                                                                               
mc_POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
    (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
    (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
    (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
}
mc_IMAD_P, mc_IMAD_K = 0x001B001B, (1 << 3) + (1 << 8) + (1 << 14)

NW = 48                                                                                                              
WGN = (16, 24, 32, 48, 64)                                                                                         
HOTMIN = 8                                                                                             

mc_MODE = 0                                                                                                           
mc_DEFS = ""                                                                                                       
mc_FLAGS_ADD = 4294967296                                    


def _wg_asm(n):
    ''
    h = n // 2
    dl = ", ".join(f"%{i}" for i in range(h))
    al = ", ".join(f"%{h + i}" for i in range(4))
    cd = ", ".join(f'"+f"(d[{i}])' for i in range(h))
    return (f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float (&d)[{h}], const uint4& a, uint64_t db) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{h + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {{{al}}}, %{h + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {cd}\n"
            f'    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));\n}}\n')


mc_CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 3
#endif
#ifndef MBG_WGD
#define MBG_WGD 1
#endif
#ifndef MBG_WIDEG
#define MBG_WIDEG 16
#endif
#ifndef MBG_SG1
#define MBG_SG1 4
#endif
#ifndef MBG_SG2
#define MBG_SG2 2
#endif
#ifndef MBG_WGW
#define MBG_WGW 0
#endif
#ifndef MBG_WGU
#define MBG_WGU 1
#endif
#ifndef MBG_WGG
#define MBG_WGG 1
#endif
#ifndef MBG_TL7
#define MBG_TL7 0
#endif
#ifndef MBG_TL4
#define MBG_TL4 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 24;
constexpr int XSLOT = 16384;
constexpr int XST = 4;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_CNTW = OFF_LOC + MAXR;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_PST = OFF_ITEM + IR * IRW * 4;
constexpr int NPST = 17;
constexpr int OFF_SLOT = OFF_PST + NPST * 32 * 4;
constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;
constexpr int CW2 = 34;
constexpr int CTOK = 70;
#ifndef MBG_EPOCH
#define MBG_EPOCH 1
#endif
#ifndef MBG_CLAIM
#define MBG_CLAIM 1
#endif
#ifndef MBG_TWH
#define MBG_TWH 1
#endif
constexpr int CSET = 72;
constexpr int CEPO = 2 * CSET;
#if MBG_EPOCH
#define MBG_CTL (p.ctrl + reinterpret_cast<const int*>(sm + OFF_CMB)[65])
#else
#define MBG_CTL (p.ctrl)
#endif
constexpr int OFF_BAR = OFF_CMB + (32 + 32 + 4 + 128 + 8) * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) {
return nb < 3 ? 8 * (nb + 1) : (nb == 3 ? 16 : (nb == 4 ? 24 : (nb == 5 ? 32 : (nb == 6 ? 48 : 64))));
}
__host__ __device__ constexpr int kx_of(int np) {
return np <= 8 ? 16 : (np <= 16 ? 8 : (np <= 32 ? 4 : (np <= 64 ? 2 : 1)));
}
__host__ __device__ constexpr int wg_bucket(int n) { return n <= 16 ? 3 : (n <= 24 ? 4 : (n <= 32 ? 5 : 6)); }
constexpr int NW = 48;
#ifndef MBG_H64
#define MBG_H64 1
#endif
#ifndef MBG_SG3
#define MBG_SG3 4
#endif
constexpr int NWX = 64;
__host__ __device__ constexpr bool half64(int c) { return MBG_H64 && (c + 63) / 64 < (c + NW - 1) / NW; }
#ifndef MBG_MIXT
#define MBG_MIXT 128
#endif
#ifndef MBG_MRG
#define MBG_MRG 2
#endif
__device__ __forceinline__ void decode_mix(int cur, int sph, int spl, int i1, int i2, bool hq, int er, int er1, int ntr, int ntr2,
int r2, int lane, int& ph, int& e, int& mg, int& tt, int& rl, int& uoff) {
const unsigned FULL = 0xffffffffu;
const int th = __shfl_sync(FULL, sph, 31), tl = __shfl_sync(FULL, spl, 31);
const int t1h = th & 0xFFFF, t1l = tl & 0xFFFF, NH = t1h + (th >> 16), NL = t1l + (tl >> 16), NT = NH + NL;
ph = 0; e = 0; mg = 0; tt = 0; rl = 0; uoff = 0;
if (cur >= NT) return;
const int pend = NT - min(NL, MBG_MRG * (int)gridDim.x);
bool hv = false;
int k = cur - NH;
if (cur < pend) {
const int hp = cur * NH / pend;
hv = (cur + 1) * NH / pend > hp;
k = hv ? hp : cur - hp;
}
const int sp = hv ? sph : spl, t1 = hv ? t1h : t1l;
const bool mine = hq == hv;
if (k < t1) {
const int sq = sp & 0xFFFF;
const int r = __popc(__ballot_sync(FULL, sq <= k));
e = __shfl_sync(FULL, er1, r);
const int lo = k - __shfl_sync(FULL, sq - (mine ? i1 : 0), r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 1;
} else {
const int k2 = k - t1, sq = sp >> 16;
const int r = __popc(__ballot_sync(FULL, sq <= k2));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = k2 - __shfl_sync(FULL, sq - (mine ? i2 : 0), r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 2;
}
}
constexpr int WGCH2 = 2 * CHUNK;
#ifndef MBG_REGP
#define MBG_REGP 64
#endif
#ifndef MBG_REGC
#define MBG_REGC 104
#endif
constexpr int REGP = MBG_REGP, REGC = MBG_REGC;
constexpr int WGU = MBG_WGU;
static_assert((96 - REGP) * 128 >= (REGC - 96) * 512, "register split");
constexpr int WGCH = 2304;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_add_u32(unsigned* p, unsigned v) {
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
uint2 v; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr)); return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint4& a, uint64_t db);
@@WGMMA@@
template <int N> __device__ __forceinline__ void wgmma_x(float (&d)[N / 2], const uint4& a, uint64_t db) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ (uint32_t)db) & 0x00800000u);
#else
wgmma_rs<N>(d, a, db);
#endif
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
struct Params {
const uint8_t* w13; const uint8_t* w2;
const uint8_t* w13w; const uint8_t* w2w;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* tw; const float* postw; __nv_bfloat16* out;
int fused;
int T;
int halfw2;
int fine;
int nmax2;
int hotmin;
int fewx;
int ilv;
int mix;
int tailh;
int tailq;
unsigned long long* dbg;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) {
dst[(size_t)tok * 4096] = __float2bfloat16_rn(gs * a[4 * j]);
dst[(size_t)tok * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 2]);
}
if (tok + 1 < n) {
dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(gs * a[4 * j + 1]);
dst[(size_t)(tok + 1) * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 3]);
}
}
}
}
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
mma_k64<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
template <int N>
__device__ __forceinline__ void epilogue1(const Params& p, int phase, int mg, int slot0, int n, int mb, int wl, int lane,
const float (&a)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
const int col = (mg * 4 + mb) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
asm volatile("" ::: "memory");
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
} else {
const int o = (mg * 4 + mb) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) {
dst[(size_t)tok * 4096] = __float2bfloat16_rn(gs * a[4 * j]);
dst[(size_t)tok * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 2]);
}
if (tok + 1 < n) {
dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(gs * a[4 * j + 1]);
dst[(size_t)(tok + 1) * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 3]);
}
}
}
}
template <int N, int SG>
__device__ __forceinline__ void run_wg2(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint32_t xbase = sbase + OFF_X;
#if MBG_TL4
long long tw0 = 0, tw1 = 0, tl0 = clock64();
#endif
#pragma unroll 1
for (int st = 0; st < KBN / 2; ++st) {
#if MBG_TL4
long long ta = clock64();
#endif
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL4
tw0 += clock64() - ta;
#endif
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll 1
for (int j = 0; j < 2; ++j) {
const int kx = (2 * st + j) & (KX - 1);
if (kx == 0) {
#if MBG_TL4
long long tb = clock64();
#endif
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
#if MBG_TL4
tw1 += clock64() - tb;
#endif
}
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint2 c0 = ld_sh_u2(sofs + wo), c1 = ld_sh_u2(sofs + wo + CHUNK);
const uint64_t d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
const uint32_t cw0[2] = {c0.x, c0.y}, cw1[2] = {c1.x, c1.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
const uint32_t r1 = (sl & 1) ? lop3_or_and(cw1[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw1[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<N>(acc0, A0[u], d + 2 * (s0 + u)); wgmma_x<N>(acc1, A1[u], d + 2 * (s0 + u));
}
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
#if MBG_TL4
long long tl1 = clock64();
#endif
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], 2 * rec[2], rec[3], rec[4], mb, wl, lane, acc0, gs);
epilogue1<N>(p, rec[0], 2 * rec[2] + 1, rec[3], rec[4], mb, wl, lane, acc1, gs);
#if MBG_TL4
if (p.dbg && lane == 0 && (cwi == 0 || cwi == 12)) {
unsigned long long* q = p.dbg + 132 * 128 + 256 + (size_t)blockIdx.x * 16 + (cwi ? 8 : 0);
q[0] += 1; q[1] += tl1 - tl0; q[2] += tw0; q[3] += tw1; q[4] += clock64() - tl1;
}
#endif
}
template <int N, int SG>
__device__ __forceinline__ void run_wg1(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint32_t xbase = sbase + OFF_X;
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll 1
for (int j = 0; j < 4; ++j) {
const int kx = (4 * st + j) & (KX - 1);
if (kx == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<N>(acc, A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int N, int SGP>
__device__ __forceinline__ void run_wg1p(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
constexpr int GPJ = 4 / SGP;
constexpr int NG = 4 * GPJ;
static_assert(KX == 1 || KX == 2, "pg: x slot spans 1 or 2 k64 chunks");
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint32_t xbase = sbase + OFF_X;
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
uint4 A[2][SGP];
uint32_t w0[4], cw0[2];
uint64_t d = 0;
bool relp = false;
int rel = 0, relg = 0;
#pragma unroll
for (int gi = 0; gi < NG; ++gi) {
const int j = gi / GPJ, s0 = (gi % GPJ) * SGP;
const int kx = j & (KX - 1);
if (s0 == 0) {
if (kx == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; cw0[0] = c0.x; cw0[1] = c0.y;
d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
}
if (gi >= 2) {
wg_wait<1>();
if (relp && gi >= relg) {
if (lane == 0) mbar_arrive(B_XE + 8 * rel);
relp = false;
}
}
#pragma unroll
for (int u = 0; u < SGP; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A[gi & 1][u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SGP; ++u) wgmma_x<N>(acc, A[gi & 1][u], d + 2 * (s0 + u));
wg_commit();
if (s0 + SGP == 4 && kx == KX - 1) {
rel = rg.xs; relg = gi + 2; relp = true;
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
wg_wait<0>();
if (relp && lane == 0) mbar_arrive(B_XE + 8 * rel);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void tg_copy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
if (a[i]) asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128) : "memory");
tg_copy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_t(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
#if !(MBG_MODE & 4)
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#endif
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
int* order1 = cnt + 336;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL7
unsigned long long* tl7 = p.dbg ? p.dbg + 132 * 128 + 512 + (size_t)blockIdx.x * 32 : nullptr;
if (tid == 0 && tl7) tl7[0] = gtimer();
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); mbar_init(B_IE + 8 * (IR + i), 1); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
float gsv = 0.f;
if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
#if MBG_EPOCH
const unsigned epo = tid == 0 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;
#endif
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
if (tid >= 64 && tid < 128) reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[tid - 64] = gsv;
#if MBG_EPOCH
if (tid == 0) {
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
#endif
__syncthreads();
#if MBG_EPOCH
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
const unsigned FULL = 0xffffffffu;
int* pst = reinterpret_cast<int*>(sm + OFF_PST);
if (warp == 0) {
int c, offe, nt, tc, nt2, tc2, er, er1, ntr, ntr2, i1, s1 = 0, s2 = 0, r2 = 0, i2 = 0;
#if MBG_TL5
long long k0 = clock64();
#endif
c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
{
const int E = __popc(__ballot_sync(FULL, c > 0));
int pos1 = rank;
if (p.ilv && rank < E) pos1 = rank < (E + 1) / 2 ? 2 * rank : 2 * (E - 1 - rank) + 1;
order1[pos1] = lane;
}
const int hm = __popc(__ballot_sync(FULL, c > 0)) <= p.fewx ? max(p.hotmin, 16) : p.hotmin;
cnt[368] = hm;
const bool hot = c > hm;
nt = hot ? (half64(c) ? (c + 63) / 64 : (c + NW - 1) / NW) : (c + NMAX - 1) / NMAX;
tc = nt <= 1 ? c : (c + nt - 1) / nt;
ntile[lane] = nt;
tch[lane] = tc;
nt2 = hot ? nt : (c + p.nmax2 - 1) / p.nmax2;
tc2 = nt2 <= 1 ? c : (c + nt2 - 1) / nt2;
{
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
cm[lane] = 128 * nt2;
cm[32 + lane] = 0;
}
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
er = order[lane];
er1 = order1[lane];
ntr = __shfl_sync(FULL, nt, er1);
ntr2 = __shfl_sync(FULL, nt2, er);
const int tcr2 = __shfl_sync(FULL, tc2, er);
const bool hotr = __shfl_sync(FULL, c, er) > hm;
#if MBG_TL5
long long k3 = clock64();
#endif
const int c1r = __shfl_sync(FULL, c, er1), cr = __shfl_sync(FULL, c, er);
const bool hot1r = c1r > hm;
i1 = (hot1r && !half64(c1r) ? 16 : 32) * ntr;
{
const int Ea = __popc(__ballot_sync(FULL, c > 0));
if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - p.tailq) ? 2 : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - p.tailq - p.tailh) ? 1 : 0);
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
const int sp = (i2 << 16) | i1;
const bool hq = p.mix && hotr;
s1 = hq ? sp : 0; s2 = hq ? 0 : sp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int y1 = __shfl_up_sync(FULL, s1, d), y2 = __shfl_up_sync(FULL, s2, d);
if (lane >= d) { s1 += y1; s2 += y2; }
}
}
{
int* q = pst + lane;
q[0] = c; q[32] = offe; q[64] = nt; q[96] = tc; q[128] = nt2; q[160] = tc2; q[192] = er; q[224] = ntr;
q[256] = ntr2; q[288] = i1; q[320] = s1; q[352] = s2; q[384] = r2; q[416] = i2; q[448] = er1;
q[512] = (p.mix && hotr) ? 1 : 0;
}
{
const int cur = (int)blockIdx.x;
int ph, e, mg, tt, rl, uoff;
decode_mix(cur, s1, s2, i1, i2, p.mix && hotr, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
const bool wide = ce > hm;
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? 7 : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF);
}
int pre = 0;
if (ph) {
const bool hot = ce > hm, h64 = hot && half64(ce);
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
pre = min(WST, NST);
#if !(MBG_MODE & 8)
if (lane == 0) {
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? p.w13w + ((size_t)e * 16 + gw) * KBN * WGCH2 : p.w2w + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK : p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK);
const uint64_t polw = nte2 > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pre; ++st) {
mbar_expect_tx(B_WF + 8 * st, WBYTES);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * st, polw);
} else if (rl == 0) {
bulk_g2s(sbase + OFF_W + st * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * st, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * st, polw);
}
}
}
#else
pre = 0;
#endif
}
pst[480 + lane] = pre;
}
__syncwarp();
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
} else {
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); }
if (f < f1) {
reinterpret_cast<int16_t*>(sm + OFF_SLOT)[f] = (int16_t)slot;
if (blockIdx.x == 0) p.slot_of[f] = slot;
}
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
}
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGP));
if (warp == 0) {
const int* q = pst + lane;
const int c = q[0], offe = q[32], nt = q[64], tc = q[96], nt2 = q[128], tc2 = q[160], er = q[192], ntr = q[224];
const int ntr2 = q[256], i1 = q[288], s1 = q[320], s2 = q[352], r2 = q[384], i2 = q[416], er1 = q[448];
const bool hq = q[512] != 0;
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
const int pre0 = q[480];
int ws = pre0 == WST ? 0 : pre0; uint32_t wph = pre0 == WST ? 1u : 0u;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(MBG_CTL, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph, e, mg, tt, rl, uoff;
decode_mix(cur, s1, s2, i1, i2, hq, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items + sl * IRW;
if (it) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool wide = ce > *reinterpret_cast<volatile int*>(cnt + 368);
const bool h64 = wide && half64(ce);
rec[5] = h64 ? 7 : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const int* rec = items + sl * IRW;
{
const bool hot = rec[5] >= 3;
const bool h64 = rec[5] == 7;
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? p.w13w + ((size_t)e * 16 + gw) * KBN * WGCH2 : p.w2w + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK : p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK);
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TL3
if (p.dbg && it < 30) reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4)[4] = (uint32_t)(gtimer() - tentry);
#endif
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
#if !(MBG_MODE & 8)
if (!h64 && rl == 0) {
int st = it == 0 ? pre0 : 0;
const uint8_t* sp = src + (size_t)st * WBYTES;
for (; st < NST && ws != 0; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * s, WBYTES); bulk_g2s(sbase + OFF_W + s * WBYTES, sp + (size_t)s * WBYTES, WBYTES, B_WF + 8 * s, polw); }
__syncwarp();
}
sp += (size_t)WST * WBYTES;
wph ^= 1;
}
for (; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else
#endif
if (lane == 0)
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
#if MBG_MODE & 8
mbar_arrive(B_WF + 8 * ws); (void)src; (void)polw;
#else
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * ws, polw);
} else if (rl == 0) {
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * ws, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
#endif
if (++ws == WST) { ws = 0; wph ^= 1; }
}
ws = __shfl_sync(FULL, ws, 0); wph = __shfl_sync(FULL, wph, 0);
}
}
__syncwarp();
if (!ph) break;
}
} else if (warp == CWARP) {
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], units = (items[sl * IRW + 7] >> 8) & 255;
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(MBG_CTL + (ph == 1 ? 2 : CW2) + e), "r"((unsigned)units) : "memory");
#if MBG_TL7
if (tl7) { if (ph == 2) tl7[2] = gtimer(); else tl7[1] = gtimer(); }
#endif
}
}
named_sync(5, NCW * 32 + 32);
} else {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
const unsigned* cw13 = MBG_CTL + 2 + e;
while (ld_acquire(cw13) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
(void)KX; (void)np;
switch (rec[5]) {
case 0: gather_t<8>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 1: case 3: gather_t<16>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 2: case 4: gather_t<24>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 5: gather_t<32>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 6: gather_t<48>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
default: gather_t<64>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
uint32_t sbi;
asm volatile("mov.u32 %0, %1;" : "=r"(sbi) : "r"(sbase));
switch (rec[5]) {
case 0: run_item<8>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 2: run_item<24>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 3: run_wg2<16, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 4: run_wg2<24, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 5: run_wg2<32, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 6: run_wg2<48, MBG_SG2>(p, rec, rg, sbi, bar, cwi, lane); break;
default: run_wg1p<64, 2>(p, rec, rg, sbi, bar, cwi, lane); break;
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_TL7
if (tl7 && tid == 128) tl7[3] = gtimer();
#endif
if (p.fused) {
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
int* need2 = cm; int* done = cm + 32; int* tcl = cm + 64;
float* red = reinterpret_cast<float*>(cm + 68);
[[maybe_unused]] float* twv = reinterpret_cast<float*>(cm + 196);
const int16_t* slot_s = reinterpret_cast<const int16_t*>(sm + OFF_SLOT);
const int ctid = tid - 128, cw = ctid >> 5, c0 = ctid * 8;
float pw[8];
{
const float4 a = *reinterpret_cast<const float4*>(p.postw + c0), b = *reinterpret_cast<const float4*>(p.postw + c0 + 4);
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
if (ctid == 0) *tcl = (int)atomicAdd(MBG_CTL + CTOK, 1u);
named_sync(6, NCW * 32);
int t = *tcl;
#if MBG_TL7
int kt7 = 0;
#endif
while (t < T) {
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) { tl7[8 + 4 * kt7] = gtimer(); tl7[8 + 4 * kt7 + 3] = (unsigned long long)t; }
#endif
named_sync(6, NCW * 32);
unsigned nxt = 0u;
#if MBG_CLAIM == 0
constexpr bool ahead = true;
#elif MBG_CLAIM == 1
constexpr bool ahead = false;
#else
const bool ahead = t + (int)gridDim.x < T;
#endif
if (ctid == 0 && ahead) *tcl = (int)atomicAdd(MBG_CTL + CTOK, 1u);
if (ctid < 8) {
#if MBG_TWH
const float w = ld_cg_f32(p.tw + t * 8 + ctid);
#endif
const int e = loc[t * 8 + ctid];
if (e < 32 && !done[e]) {
const long long t0 = clock64();
const unsigned* cw2 = MBG_CTL + CW2 + e;
while (ld_acquire(cw2) < (unsigned)need2[e]) {
__nanosleep(128);
if (clock64() - t0 > (1ll << 31)) __trap();
}
done[e] = 1;
}
#if MBG_TWH
twv[ctid] = w;
#endif
}
named_sync(6, NCW * 32);
if (!ahead && ctid == 0) nxt = atomicAdd(MBG_CTL + CTOK, 1u);
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 1] = gtimer();
#endif
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int sk = slot_s[t * 8 + k];
u[k] = sk >= 0 ? ld_cg_u4(p.y + (size_t)sk * 4096 + c0) : make_uint4(0, 0, 0, 0);
}
float ss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i], v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1];
a += v0 * v0 + v1 * v1;
}
ss[k] = a;
}
#pragma unroll
for (int dd = 16; dd; dd >>= 1)
#pragma unroll
for (int k = 0; k < 8; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], dd);
if (lane < 8) {
float v = ss[0];
#pragma unroll
for (int k = 1; k < 8; ++k) v = lane == k ? ss[k] : v;
if (!ahead && ctid == 0) *tcl = (int)nxt;
red[cw * 8 + lane] = v;
}
named_sync(6, NCW * 32);
if (ctid < 8) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < NCW; ++i) tot += red[i * 8 + ctid];
#if MBG_TWH
red[ctid] = slot_s[t * 8 + ctid] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * twv[ctid] : 0.f;
#else
red[ctid] = slot_s[t * 8 + ctid] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * ld_cg_f32(p.tw + t * 8 + ctid) : 0.f;
#endif
}
named_sync(6, NCW * 32);
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = red[k];
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
acc[2 * i] += __uint_as_float(uu[i] << 16) * pw[2 * i] * r;
acc[2 * i + 1] += __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 2] = gtimer();
++kt7;
#endif
if (!ahead) {
named_sync(6, NCW * 32);
}
t = *tcl;
}
}
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
#if MBG_TL7
if (tl7 && tid == 128) tl7[4] = gtimer();
#endif
#if !MBG_EPOCH
if (tid == 128) {
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if MBG_TL7
if (tl7) tl7[5] = gtimer();
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) { p.ctrl[2 + e] = 0u; p.ctrl[CW2 + e] = 0u; }
p.ctrl[CTOK] = 0u;
p.ctrl[1] = 0u;
__threadfence();
#if MBG_TL7
if (tl7) tl7[6] = gtimer();
#endif
}
}
#endif
#endif
}
__global__ void __launch_bounds__(256) moe_combine(const __nv_bfloat16* y, const int* slot_of, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned long long* dbg) {
__shared__ float red[8][8];
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 16, wp = tid >> 5, ln = tid & 31;
float pw[16];
{
const float4* pp = reinterpret_cast<const float4*>(postw + c0);
#pragma unroll
for (int i = 0; i < 4; ++i) { const float4 v = pp[i]; pw[4 * i] = v.x; pw[4 * i + 1] = v.y; pw[4 * i + 2] = v.z; pw[4 * i + 3] = v.w; }
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 1] = gtimer();
#endif
int sl[8];
float w[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { sl[k] = ld_cg_s32(slot_of + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k); }
uint4 u[8][2];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (sl[k] >= 0) {
const __nv_bfloat16* src = y + (size_t)sl[k] * 4096 + c0;
u[k][0] = ld_cg_u4(src); u[k][1] = ld_cg_u4(src + 8);
} else {
u[k][0] = make_uint4(0, 0, 0, 0); u[k][1] = make_uint4(0, 0, 0, 0);
}
}
float ss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i], v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1];
a += v0 * v0 + v1 * v1;
}
ss[k] = a;
}
#pragma unroll
for (int d = 16; d; d >>= 1)
#pragma unroll
for (int k = 0; k < 8; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], d);
if (ln < 8) {
float v = ss[0];
#pragma unroll
for (int k = 1; k < 8; ++k) v = ln == k ? ss[k] : v;
red[wp][ln] = v;
}
__syncthreads();
float r[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i][k];
r[k] = sl[k] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
}
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
acc[2 * i] += __uint_as_float(uu[i] << 16) * pw[2 * i] * r[k];
acc[2 * i + 1] += __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r[k];
}
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0);
dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 2] = gtimer();
#endif
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor gs13,
torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw,
torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl,
torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.w13w = w13w.data_ptr<uint8_t>(); p.w2w = w2w.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.tw = tw.data_ptr<float>(); p.postw = postw.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.fused = (flags & 1024) ? 0 : 1;
p.T = (int)xm.size(0);
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) ? 32 : 16) ? 1 : 0);
p.fine = 0;
p.nmax2 = (flags & 64) ? 16 : 24;
p.hotmin = (int)hotmin;
p.fewx = (flags & 4096) ? -1 : 16;
p.mix = p.T > MBG_MIXT ? 1 : 0;
p.tailh = (int)((flags >> 32) & 63);
p.tailq = (int)((flags >> 38) & 63);
p.ilv = p.mix ? 0 : ((flags & 512) ? 1 : 0);
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&cfg, moe_main, p);
if ((flags & 2) || p.fused) return;
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T); c2.blockDim = dim3(256); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&c2, moe_combine, (const __nv_bfloat16*)p.y, (const int*)p.slot_of, (const float*)tw.data_ptr<float>(),
(const float*)postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
MBG_TL2 ? p.dbg : (unsigned long long*)nullptr);
}
'''

mc_EXT = None


def cuda_source():
    return mc_CUDA_SRC.replace("@@WGMMA@@", "".join(_wg_asm(n) for n in WGN))


def mc_ext():
    global mc_EXT
    if mc_EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        src = cuda_source()
        h = hashlib.sha256((src + str(mc_MODE) + mc_DEFS).encode()).hexdigest()[:16]
        mc_EXT = load_inline(
            name="okc_mb7_mc_l101_16_" + h,
            cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, "
                        "torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, "
                        "torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act, "
                        "torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, "
                        "int64_t flags, int64_t hotmin, torch::Tensor dbg);",
            cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                               f"-DMBG_MODE={mc_MODE}"] + [f"-D{d}" for d in mc_DEFS.split(",") if d],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return mc_EXT


                                                                                           

def mc_check_tables():
    ''
    import random
    rnd = random.Random(1)
    for _ in range(200):
        w = rnd.getrandbits(32)
        rot = lambda x, s: ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF              
        outs = [w & mc_MSK, rot(w, 10) & mc_MSK, rot(w, 13) & mc_MSK, (((w & mc_IMAD_P) * mc_IMAD_K) & 0xFFFFFFFF) & mc_MSK]
        for P in range(4):
            for L in range(2):
                tgt = (6 + 16 * L, 7 + 16 * L, 8 + 16 * L, 15 + 16 * L)
                for bit in range(4):
                    assert ((outs[P] >> tgt[bit]) & 1) == ((w >> mc_POS[(P, L)][bit]) & 1)
        used = sorted(b for v in mc_POS.values() for b in v)
        assert used == list(range(32))


def _codes_scales(wq, sf, row_perm):
    ''
    R = wq.shape[0]
    if row_perm is not None:
        wq = wq[row_perm]
        sf = sf[row_perm]
    codes = torch.stack((wq & 15, wq >> 4), -1).view(R, 256, 16)
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    neg, zero = v < 0, v == 0
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = ex - 1
    M3f = (m * 2 - 1) * 8
    M3 = M3f.round().to(torch.int32)
    if not torch.equal(M3.float(), M3f) or int(E.min()) + mc_BZ < 0 or int(E.max()) + mc_BZ > 31:
        raise ValueError("scale outside the E5M3 re-encoding")
    sb = (((E + mc_BZ) << 3) | M3).to(torch.uint8)                                             
    return codes, sb


def _pack_words(C):
    ''
    words = torch.zeros(C.shape[:-2], dtype=torch.int64, device=C.device)
    for P in range(4):
        for L in range(2):
            x = C[..., P, L]
            for bit, pos in enumerate(mc_POS[(P, L)]):
                words |= ((x >> bit) & 1) << pos
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def mc_encode(wq, sf, row_perm):
    ''
    R = wq.shape[0]
    codes, sb = _codes_scales(wq, sf, row_perm)
    MG = R // 256
    C = codes.view(MG, 2, 2, 4, 2, 8, 64, 4, 4, 2, 2)                                                  
    C = C.permute(0, 6, 1, 3, 2, 5, 7, 8, 9, 4, 10).contiguous()                                            
    C = C.view(MG, 64, 8, 2, 32, 4, 4, 2).to(torch.int64)                                           
    words = _pack_words(C)
    fp4 = words.contiguous().view(MG, 64, 8, 256).view(torch.uint8)                                  
    S = sb.view(MG, 2, 2, 4, 2, 8, 64, 4)                                                 
    S = S.permute(0, 6, 1, 3, 5, 7, 4, 2).contiguous().view(MG, 64, 8, 128)                                
    return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)


def _encode_wg(wq, sf, row_perm):
    ''
    R = wq.shape[0]
    codes, sb = _codes_scales(wq, sf, row_perm)
    MG = R // 256
    C = codes.view(MG, 4, 4, 2, 8, 64, 4, 2, 4, 2)                                                  
    C = C.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).contiguous()                                         
    C = C.view(MG, 64, 4, 4, 32, 4, 4, 2).to(torch.int64)                                          
    words = _pack_words(C)
    fp4 = words.contiguous().view(MG, 64, 4, 512).view(torch.uint8)                                  
    S = sb.view(MG, 4, 4, 2, 8, 64, 2, 2)                                                 
    S = S.permute(0, 5, 1, 2, 4, 6, 3, 7).contiguous().view(MG, 64, 4, 256)                                  
    return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)


def mc_prep(weights):
    mc_check_tables()
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    perm13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
    w13 = torch.empty((mc_NLOC, 32, 64, 9216), dtype=torch.uint8, device=dev)
    w2 = torch.empty((mc_NLOC, 16, 64, 9216), dtype=torch.uint8, device=dev)
    w13w = torch.empty((mc_NLOC, 16, 64, 2 * 9216), dtype=torch.uint8, device=dev)                                    
    w2w = torch.empty((mc_NLOC, 8, 64, 2 * 9216), dtype=torch.uint8, device=dev)
    for e in range(mc_NLOC):
        w13[e] = mc_encode(weights["w13"][e], weights["w13_sf"][e], perm13)
        w2[e] = mc_encode(weights["w2"][e], weights["w2_sf"][e], None)
        w13w[e] = _encode_wg(weights["w13"][e], weights["w13_sf"][e], perm13).view(16, 2, 64, 9216).transpose(1, 2).reshape(16, 64, 2 * 9216)
        w2w[e] = _encode_wg(weights["w2"][e], weights["w2_sf"][e], None).view(8, 2, 64, 9216).transpose(1, 2).reshape(8, 64, 2 * 9216)
    st = {
        "w13": w13, "w2": w2, "w13w": w13w, "w2w": w2w,
        "gs13": (weights["w13_gs"].float() * mc_GS_FIX).contiguous(),
        "gs2": (weights["w2_gs"].float() * mc_GS_FIX).contiguous(),
        "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "act": torch.empty((mc_MAXR, mc_D), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((mc_MAXR, mc_D), dtype=torch.bfloat16, device=dev),
        "slot_of": torch.empty((mc_MAXR,), dtype=torch.int32, device=dev),
        "ctrl": torch.zeros((1024 + 288 * 2048,), dtype=torch.int32, device=dev),                                           
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    mc_ext()
    torch.cuda.synchronize()
    return st


mc_NODBG = {}


def mc_nodbg(dev):
    t = mc_NODBG.get(dev)
    if t is None:
        t = mc_NODBG[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
    return t


def mc_moe(xm, ids, tw, local_start, st, flags=1 | 512, dbg=None, hotmin=None):
                                                                                                       
    T = xm.shape[0]
    assert T * 8 <= mc_MAXR
    out = torch.empty((T, mc_D), dtype=torch.bfloat16, device=xm.device)
    ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
    tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    mc_ext().run(st["w13"], st["w2"], st["w13w"], st["w2w"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw,
               st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | mc_FLAGS_ADD,
               HOTMIN if hotmin is None else hotmin, dbg if dbg is not None else mc_nodbg(xm.device))
    return out


# ====================================================================================================
# layer
# ====================================================================================================
"""Routed experts (muse_moe_w4a16): NVFP4 W4A16 local-expert MoE on one H200, two kernels behind one entry.

With sharding ep8 this GPU holds experts 0..31 (reference LOCAL["ep8"] = (0, 32); the busiest-GPU ranking rotates the
expert ids so that range is the busy one), so prepare() repacks those 32 experts losslessly for both kernels:
- bs <= 32: moe_small, one cooperative launch: device-side schedule, stream-K weight streaming over the routed experts'
  rows, NVFP4 decoded in registers into mma.sync, w13 -> silu(g)*u -> w2 -> post-expert RMSNorm -> weighted sum.
- bs 8..128: moe_big, one persistent warp-specialized launch: work items (expert, 256-row group, token tile), hot
  experts first, RS-mode wgmma for many-token items and mma.sync for few-token ones, then the combine.
Both read hidden_states, topk_ids and topk_weights inside the timed call and keep no state derived from them.
- bs >= 33 (SG1, _mc256_cuda) front: the token lists' first pass keeps each route's expert and its rank among the same
  warp's earlier routes in registers; the second pass only stores (no second match_any or shared-memory count update).
- bs1 (T == 1, moet1x4v) timing-only changes: the final norm polls reload only stale partial slots; a w13 tile's
  first ring slot is released as soon as its stage is consumed; 5 w13 stages in flight (was 4).
"""
import torch

import types as _types_MS
MS = _types_MS.SimpleNamespace(D=D, MAX_T=MAX_T, SENT=SENT, TILE=TILE, _BIND=_BIND, _CORE_SRC=_CORE_SRC, _CPP=_CPP, _D2=_D2, _LUT=_LUT, _MODS=_MODS, _SRC=_SRC, _codes=_codes, _load=_load, _lut=_lut, _repack=_repack, _run=_run, _scale_codes=_scale_codes, _src_table=_src_table, make_state=make_state, moe=moe, moe_p=moe_p, prep=prep, repack_experts=repack_experts)
import types as _types_MB
MB = _types_MB.SimpleNamespace(BZ=BZ, CUDA_SRC=CUDA_SRC, D=mb_D, DEFS=DEFS, FLAGS_ADD=FLAGS_ADD, GS_FIX=GS_FIX, IMAD_K=IMAD_K, IMAD_P=IMAD_P, MAXR=MAXR, MODE=MODE, MSK=MSK, NLOC=NLOC, NVAR=NVAR, POS=POS, _EXT=_EXT, _NODBG=_NODBG, _check_tables=_check_tables, _encode=_encode, _ext=_ext, _nodbg=_nodbg, moe=mb_moe, prep=mb_prep)
import types as _types_MG
MG = _types_MG.SimpleNamespace(BZ=mg_BZ, CUDA_SRC=mg_CUDA_SRC, D=mg_D, DEFS=mg_DEFS, FLAGS_ADD=mg_FLAGS_ADD, GS_FIX=mg_GS_FIX, IMAD_K=mg_IMAD_K, IMAD_P=mg_IMAD_P, MAXR=mg_MAXR, MODE=mg_MODE, MSK=mg_MSK, NLOC=mg_NLOC, NVAR=mg_NVAR, POS=mg_POS, _EXT=mg_EXT, _NODBG=mg_NODBG, _check_tables=mg_check_tables, _encode=mg_encode, _ext=mg_ext, _nodbg=mg_nodbg, moe=mg_moe, prep=mg_prep)
import types as _types_MC
MC = _types_MC.SimpleNamespace(BZ=mc_BZ, CUDA_SRC=mc_CUDA_SRC, D=mc_D, DEFS=mc_DEFS, FLAGS_ADD=mc_FLAGS_ADD, GS_FIX=mc_GS_FIX, HOTMIN=HOTMIN, IMAD_K=mc_IMAD_K, IMAD_P=mc_IMAD_P, MAXR=mc_MAXR, MODE=mc_MODE, MSK=mc_MSK, NLOC=mc_NLOC, NVAR=mc_NVAR, NW=NW, POS=mc_POS, WGN=WGN, _EXT=mc_EXT, _NODBG=mc_NODBG, _check_tables=mc_check_tables, _codes_scales=_codes_scales, _encode=mc_encode, _encode_wg=_encode_wg, _ext=mc_ext, _nodbg=mc_nodbg, _pack_words=_pack_words, _wg_asm=_wg_asm, cuda_source=cuda_source, moe=mc_moe, prep=mc_prep)

LOCAL_COUNT = 32
BIG_MAX = 32  # moe_big_w4r (r7o + token-ready combine, release-RMW publish); r7o: r7f + 4-stage weight ring / 2-slot x ring; moe_big_r3 (lane M2) for bs 8..32: board jtime bs8 68.3, bs16 96.3, bs32 118.8 vs cute_r3 101.1 / 121.6 at bs16 / 32
GB2_MIN = 5  # mb3g: T 9..32 (bs16 / bs32) run mb_gb2 = w4r's moe_big + the red team's row-pointer x gather and out-of-line
             # producer (all 6 HMMA loops SASS-identical to w4r, bitwise-equal outputs; pod judge-SASS A/B -0.53 / -3.36 us at
             # bs16 / bs32, +0.33 at bs8), sharing w4r's prepared state; T <= 8 keeps w4r's module
# s16: moe_large = s15tg's tight x gather + MB5 lean warp-wide weight producer (elected issue, ring unrolled by WST)
SMALL_MAX = 4  # measured: moe_small wins only at bs <= 4 (board bs1 50.8 vs 53.3 us); moe_big from bs 8 (73.9 vs 77.3)


def prepare(weights):
    dev = weights["w13"].device
    sub = {k: weights[k][:LOCAL_COUNT].contiguous() for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    w13, w2 = MS.repack_experts(sub["w13"], sub["w13_sf"], sub["w2"], sub["w2_sf"], list(range(LOCAL_COUNT)))
    st = {
        "ms": MS.make_state(w13, w2, sub["w13_gs"], sub["w2_gs"], weights["post_norm_w"], dev),
        "mb": MB.prep({**sub, "post_expert_norm": weights["post_norm_w"]}),
        "mc": MC.prep({**sub, "post_expert_norm": weights["post_norm_w"]}),
        "ls0": torch.zeros((1,), dtype=torch.int32, device=dev),
    }
    MG._ext()   # mb3g: build the gb2 extension in prepare (it shares st["mb"]: identical prep)
    _c6mg_build()   # c6mg msplit: per-T-range MG modules, built in prepare
    _mc256_ext()   # SG1 (T >= SG1_MIN): build in prepare too, never inside a timed or captured call
    torch.cuda.synchronize()
    return st


def kernel_fn(data, st):
    cfg = data["config"]
    if cfg["local_start"] != 0 or cfg["local_count"] != LOCAL_COUNT:
        raise ValueError("this entry implements sharding ep8 (local experts 0..31)")
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if x.shape[0] > MC_MAX_T:
        # bs > 288 exceeds the mc_/SG1 route buffers (MAXR = 2304 = 288 x 8): routes are per token, so run fixed
        # 256-token chunks (sizes depend only on the shape) and concatenate; each chunk takes its own size's path.
        return torch.cat([_kernel_one(x[s:s + 256], ids[s:s + 256], tw[s:s + 256], st)
                          for s in range(0, x.shape[0], 256)], 0)
    return _kernel_one(x, ids, tw, st)


def _kernel_one(x, ids, tw, st):
    if x.shape[0] <= SMALL_MAX:
        return MS.moe(x, ids, tw, st["ls0"], st["ms"])
    if x.shape[0] >= SG1_MIN:
        return _mc256_moe(x, ids, tw, st["ls0"], st["mc"])
    if x.shape[0] > BIG_MAX:
        return MC.moe(x, ids, tw, st["ls0"], st["mc"])
    if x.shape[0] >= GB2_MIN:
        return MG.moe(x, ids, tw, st["ls0"], st["mb"])
    return MB.moe(x, ids, tw, st["ls0"], st["mb"])


# SG1 for T>=192 (moe2 P5 judge-node probe b8ca8fd5: SG1-s18 us T129 +0.61, T160 -0.36, T200 -1.23, T256 -3.04, T288 -4.12),
# s18 mc_ for 33..191; BS256 passed timing, nearby boundaries passed bitwise checks.
SG1_MIN = 33
MC_MAX_T = mc_MAXR // 8  # 288: largest batch the mc_ / SG1 route buffers hold
_mc256_cuda = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 3
#endif
#ifndef MBG_WGD
#define MBG_WGD 1
#endif
#ifndef MBG_WIDEG
#define MBG_WIDEG 16
#endif
#ifndef MBG_SG1
#define MBG_SG1 4
#endif
#ifndef MBG_SG2
#define MBG_SG2 2
#endif
#ifndef MBG_WGW
#define MBG_WGW 0
#endif
#ifndef MBG_WGU
#define MBG_WGU 1
#endif
#ifndef MBG_WGG
#define MBG_WGG 1
#endif
#ifndef MBG_TL7
#define MBG_TL7 0
#endif
#ifndef MBG_TL4
#define MBG_TL4 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 24;
constexpr int XSLOT = 16384;
constexpr int XST = 4;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_CNTW = OFF_LOC + MAXR;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_PST = OFF_ITEM + IR * IRW * 4;
constexpr int NPST = 17;
constexpr int OFF_SLOT = OFF_PST + NPST * 32 * 4;
constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;
static_assert((MAXR + 16 * 32 - 1) / (16 * 32) <= 5, "token-list register passes (w10_specew TL16: 16 warps)");
constexpr int CW2 = 34;
constexpr int CTOK = 70;
#ifndef MBG_EPOCH
#define MBG_EPOCH 1
#endif
#ifndef MBG_CLAIM
#define MBG_CLAIM 1
#endif
#ifndef MBG_TWH
#define MBG_TWH 1
#endif
constexpr int CSET = 72;
constexpr int CEPO = 2 * CSET;
constexpr int XFL = 256;
constexpr int XFN = 288;
constexpr int XBO = 1024;
#if MBG_EPOCH
#define MBG_CTL (p.ctrl + reinterpret_cast<const int*>(sm + OFF_CMB)[65])
#else
#define MBG_CTL (p.ctrl)
#endif
constexpr int OFF_BAR = OFF_CMB + (32 + 32 + 4 + 128 + 8) * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W2RL = (size_t)32 * 16 * 16 * SSTR;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) {
return nb < 3 ? 8 * (nb + 1) : (nb == 3 ? 16 : (nb == 4 ? 24 : (nb == 5 ? 32 : (nb == 6 ? 48 : (nb == 7 ? 64 : 128)))));
}
__host__ __device__ constexpr int kx_of(int np) {
return np <= 8 ? 16 : (np <= 16 ? 8 : (np <= 32 ? 4 : (np <= 64 ? 2 : 1)));
}
__host__ __device__ constexpr int wg_bucket(int n) { return n <= 16 ? 3 : (n <= 24 ? 4 : (n <= 32 ? 5 : 6)); }
constexpr int NW = 48;
#ifndef MBG_H64
#define MBG_H64 1
#endif
#ifndef MBG_SG3
#define MBG_SG3 4
#endif
constexpr int NWX = 64;
__host__ __device__ constexpr bool wide128(int c) { return (c >= 97 && c <= 128) || c >= 145; }
__host__ __device__ constexpr bool wide96(int c) { return c >= 65 && c <= 96; }
__host__ __device__ constexpr bool half64(int c) { return wide128(c) || wide96(c) || (MBG_H64 && (c + 63) / 64 < (c + NW - 1) / NW); }
#ifndef MBG_MIXT
#define MBG_MIXT 128
#endif
#ifndef MBG_MRG
#define MBG_MRG 2
#endif
// Exact bounded integer quotients for the routing schedule.
__device__ __forceinline__ int schedule_div(int a, int b) {
const int q = __float2int_rz(__fdividef((float)a, (float)b));
const int r = a - q * b;
return q + (r >= b) - (r < 0);
}
__device__ __forceinline__ int schedule_ceil_div(int a, int b) {
const int q = __float2int_rz(__fdividef((float)a, (float)b));
return q + (q * b < a);
}
static_assert(MAXR * 32 < (1 << 20), "bounded schedule quotient");
// Mixed-order quotients: NT<=15360, pend>=NH, cur<pend.
// Products stay below 15360^2; rounded quotient error stays below 0.005.
__device__ __forceinline__ int schedule_mix_div(int a, int b) {
const int q = __float2int_rz(__fdividef((float)a, (float)b));
const int r = a - q * b;
return q + (r >= b) - (r < 0);
}
__device__ __forceinline__ void decode_mix(int cur, int sph, int spl, int i1, int i2, bool hq, int er, int er1, int ntr, int ntr2,
int r2, int lane, int& ph, int& e, int& mg, int& tt, int& rl, int& uoff) {
const unsigned FULL = 0xffffffffu;
const int th = __shfl_sync(FULL, sph, 31), tl = __shfl_sync(FULL, spl, 31);
const int t1h = th & 0xFFFF, t1l = tl & 0xFFFF, NH = t1h + (th >> 16), NL = t1l + (tl >> 16), NT = NH + NL;
ph = 0; e = 0; mg = 0; tt = 0; rl = 0; uoff = 0;
if (cur >= NT) return;
const int pend = NT - min(NL, MBG_MRG * (int)gridDim.x);
bool hv = false;
int k = cur - NH;
if (NH != 0 && cur < pend) {
const int hp = schedule_mix_div(cur * NH, pend);
hv = schedule_mix_div((cur + 1) * NH, pend) > hp;
k = hv ? hp : cur - hp;
}
const int sp = hv ? sph : spl, t1 = hv ? t1h : t1l;
const bool mine = hq == hv;
if (k < t1) {
const int sq = sp & 0xFFFF;
const int r = __popc(__ballot_sync(FULL, sq <= k));
e = __shfl_sync(FULL, er1, r);
const int lo = k - __shfl_sync(FULL, sq - (mine ? i1 : 0), r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = schedule_div(lo, ntl); tt = lo - mg * ntl; }
ph = 1;
} else {
const int k2 = k - t1, sq = sp >> 16;
const int r = __popc(__ballot_sync(FULL, sq <= k2));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = k2 - __shfl_sync(FULL, sq - (mine ? i2 : 0), r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = schedule_div(lo, ntl); tt = lo - mg * ntl; }
ph = 2;
}
}
constexpr int WGCH2 = 2 * CHUNK;
#ifndef MBG_REGP
#define MBG_REGP 64
#endif
#ifndef MBG_REGC
#define MBG_REGC 104   // w9_sgtrim2 r104: consumer register budget (producers stay 64)
#endif
constexpr int REGP = MBG_REGP, REGC = MBG_REGC;
constexpr int WGU = MBG_WGU;
static_assert((96 - REGP) * 128 >= (REGC - 96) * 512, "register split");
constexpr int WGCH = 2304;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
while (!mbar_try(bar, parity)) { }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint32_t mbar_try_l(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
while (!mbar_try_l(bar, parity)) { }
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_add_u32(unsigned* p, unsigned v) {
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ uint32_t ld_sh_u16(uint32_t addr) {
unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr)); return v;
}
// B3 scale register of a chunk: x = [s(row g), s(row g + 8)] (16-bit) -> bf16x2 (0x7000 | s << 4) pair
__device__ __forceinline__ uint32_t b3_rs(uint32_t x) { return __byte_perm(x, 0u, 0x4140u) * 16u + 0x70007000u; }
__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
uint2 v; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr)); return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint4& a, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<24>(float (&d)[12], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<48>(float (&d)[24], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<96>(float (&d)[48], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<40>(float (&d)[20], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}

template <int N> __device__ __forceinline__ void wgmma_x(float (&d)[N / 2], const uint4& a, uint64_t db) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ (uint32_t)db) & 0x00800000u);
#else
wgmma_rs<N>(d, a, db);
#endif
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t v = __funnelshift_l(w, w, 3);   // dq7 (w7_prmt): 4 LOP3 + 2 SHF.W + 1 IMAD per word, words stored as PHI7
uint32_t t1, t2;   // (w ^ v) & K as one LOP3 each (immLut 0x48 = (a ^ c) & b)
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));   // lands in MSK after << 5
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));   // lands in MSK after rotl 11
const uint32_t p0 = w & MSK;
const uint32_t p1 = v & MSK;
const uint32_t p2 = t1 * 0x80000020u;   // == t1 << 5 (t1 bit 0 is 0): one IMAD on the FMA pipe
const uint32_t p3 = __funnelshift_l(t2, t2, 11);
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t R0, uint32_t R1, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
struct Params {
const uint8_t* w13; const uint8_t* w2;
const uint8_t* w13w; const uint8_t* w2w;
const uint8_t* w13b; const uint8_t* w2b;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* tw; const float* postw; __nv_bfloat16* out;
int fused;
int T;
int halfw2;
int fine;
int nmax2;
int hotmin;
int fewx;
int ilv;
int mix;
int tailh;
int tailq;
unsigned long long* dbg;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
// bf16 pair store: pq = {v(tok) lo, v(tok+1) hi} of this lane's column; lane^4 holds the adjacent column (g^1, same t).
// even g stores row tok {own lo, partner lo}; odd g stores row tok+1 {partner hi, own hi} (sel 0x5410 / 0x3276).
__device__ __forceinline__ uint32_t pk_bf2(float lo, float hi) {
uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void st_pair(__nv_bfloat16* d, uint32_t pq, uint32_t sel, bool ok) {
const uint32_t r = __shfl_xor_sync(0xffffffffu, pq, 4);
const uint32_t w = __byte_perm(pq, r, sel);
if (ok) *reinterpret_cast<uint32_t*>(d) = w;
}
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
const int od = g & 1;
const uint32_t sel = od ? 0x3276u : 0x5410u;
__nv_bfloat16* dst = p.act + (size_t)(slot0 + od) * 4096 + (col - od);
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
if (8 * j >= n) break;
const int tok = 8 * j + 2 * t;
const uint32_t pq = pk_bf2(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]), silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
st_pair(dst + (size_t)tok * 4096, pq, sel, tok + od < n);
}
}
} else {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const int od = g & 1;
const uint32_t sel = od ? 0x3276u : 0x5410u;
__nv_bfloat16* dst = p.y + (size_t)(slot0 + od) * 4096 + (o - od);
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
if (8 * j >= n) break;
const int tok = 8 * j + 2 * t;
const bool ok = tok + od < n;
st_pair(dst + (size_t)tok * 4096, pk_bf2(gs * a[4 * j], gs * a[4 * j + 1]), sel, ok);
st_pair(dst + (size_t)tok * 4096 + 8, pk_bf2(gs * a[4 * j + 2], gs * a[4 * j + 3]), sel, ok);
}
}
}
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
uint32_t lid_; asm volatile("mov.u32 %0, %%laneid;" : "=r"(lid_));
const int lnc = (int)lid_;
const int yj = lnc < 30 ? lnc / 3 : 10, yt = lnc < 30 ? lnc - 3 * yj : (lnc == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cyc);
mma_k64<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
__device__ __forceinline__ uint4 dqraw_cp(uint32_t w) {
const uint32_t v = __funnelshift_l(w, w, 3);   // dq7 (w7_prmt): 4 LOP3 + 2 SHF.W + 1 IMAD per word, words stored as PHI7
uint32_t t1, t2;   // (w ^ v) & K as one LOP3 each (immLut 0x48 = (a ^ c) & b)
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));   // lands in MSK after << 5
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));   // lands in MSK after rotl 11
const uint32_t p0 = w & MSK;
const uint32_t p1 = v & MSK;
const uint32_t p2 = t1 * 0x80000020u;   // == t1 << 5 (t1 bit 0 is 0): one IMAD on the FMA pipe
const uint32_t p3 = __funnelshift_l(t2, t2, 11);
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma16816z(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float scf_cp(uint32_t x, uint32_t orc) {
uint32_t r; asm("lop3.b32 %0, %1, 0x0FF00000, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(orc)); return __uint_as_float(r);
}
template <int TP>
__device__ __forceinline__ void mma_k64_cp(float (&acc0)[4], float (&acc1)[4], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xa0, uint32_t xa1, uint32_t orc) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
float d0[4], d1[4];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint4 bh = ld_sh_u4(h ? xa1 : xa0);
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dqraw_cp(w0[s]), A1 = dqraw_cp(w1[s]);
const uint32_t b0 = u ? bh.z : bh.x, b1 = u ? bh.w : bh.y;
if (s == 0) { mma16816z(d0, A0, b0, b1); mma16816z(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
const float s00 = scf_cp(c << 20, orc), s08 = scf_cp(c << 4, orc), s10 = scf_cp(c << 12, orc), s18 = scf_cp(c >> 4, orc);
acc0[0] = fmaf(s00, d0[0], acc0[0]); acc0[2] = fmaf(s08, d0[2], acc0[2]);
acc1[0] = fmaf(s10, d1[0], acc1[0]); acc1[2] = fmaf(s18, d1[2], acc1[2]);
if (TP == 2) {
acc0[1] = fmaf(s00, d0[1], acc0[1]); acc0[3] = fmaf(s08, d0[3], acc0[3]);
acc1[1] = fmaf(s10, d1[1], acc1[1]); acc1[3] = fmaf(s18, d1[3], acc1[3]);
}
}
template <int TP>
__device__ __forceinline__ void mma_k64_cpc(float (&acc0)[4], float (&acc1)[4], const uint4 q0, const uint4 q1,
uint32_t R0, uint32_t R1, uint32_t xa0, uint32_t xa1) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
float d0[4], d1[4];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint4 bh = ld_sh_u4(h ? xa1 : xa0);
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dqraw_cp(w0[s]), A1 = dqraw_cp(w1[s]);
const uint32_t b0 = u ? bh.z : bh.x, b1 = u ? bh.w : bh.y;
if (s == 0) { mma16816z(d0, A0, b0, b1); mma16816z(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
const float s00 = __uint_as_float(R0 << 16), s08 = __uint_as_float(R0 & 0xFFFF0000u);
const float s10 = __uint_as_float(R1 << 16), s18 = __uint_as_float(R1 & 0xFFFF0000u);
acc0[0] = fmaf(s00, d0[0], acc0[0]); acc0[2] = fmaf(s08, d0[2], acc0[2]);
acc1[0] = fmaf(s10, d1[0], acc1[0]); acc1[2] = fmaf(s18, d1[2], acc1[2]);
if (TP == 2) {
acc0[1] = fmaf(s00, d0[1], acc0[1]); acc0[3] = fmaf(s08, d0[3], acc0[3]);
acc1[1] = fmaf(s10, d1[1], acc1[1]); acc1[3] = fmaf(s18, d1[3], acc1[3]);
}
}
__device__ __forceinline__ void epilogue_cp(const Params& p, int phase, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[4], const float (&acc1)[4], float gs) {
const int g = lane >> 2, t = lane & 3;
if (t != 0) return;
if (phase == 1) {
const float gsu = gs * 4294967296.f;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
dst[0] = __float2bfloat16_rn(silu_mul(gs * a[0], gsu * a[2]));
if (n > 1) dst[4096] = __float2bfloat16_rn(silu_mul(gs * a[1], gsu * a[3]));
}
} else {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
dst[0] = __float2bfloat16_rn(gs * a[0]);
dst[8] = __float2bfloat16_rn(gs * a[2]);
if (n > 1) {
dst[4096] = __float2bfloat16_rn(gs * a[1]);
dst[4096 + 8] = __float2bfloat16_rn(gs * a[3]);
}
}
}
}
template <int TP>
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
uint32_t lid_; asm volatile("mov.u32 %0, %%laneid;" : "=r"(lid_));
const int g = (int)lid_ >> 2, t = (int)lid_ & 3;
const int lnc = (int)lid_;
const int yj = lnc < 30 ? lnc / 3 : 10, yt = lnc < 30 ? lnc - 3 * yj : (lnc == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const bool bact = TP == 2 ? ((g >> 1) == t) : (g == 2 * t);
const int br = bact ? (TP == 2 ? (g & 1) : 0) : 7;
const uint32_t bo0 = (uint32_t)(br * 128 + (((2 * t) ^ br) << 4)), bo1 = (uint32_t)(br * 128 + (((2 * t + 1) ^ br) << 4));
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cyc);
mma_k64_cpc<TP>(acc0, acc1, qa0, qa1, R0a, R1a, xb + bo0, xb + bo1);
mma_k64_cpc<TP>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf + bo0, xb + xhalf + bo1);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#pragma unroll
for (int f = 0; f < 4; ++f) {
if (TP == 1 && (f & 1)) continue;
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 1); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 1);
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 2); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 2);
}
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 2.98023223876953125e-08f;
epilogue_cp(p, rec[0], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
template <int N, bool B3>
__device__ __forceinline__ void epilogue1(const Params& p, int phase, int mg, int slot0, int n, int mb, int wl, int lane,
const float (&a)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
const int kq = ((mg * 4 + mb) & 1) * 32 + wl * 8 + g;
const int col = B3 ? ((mg * 4 + mb) >> 1) * 64 + ((kq >> 2) & 3) * 16 + ((kq >> 1) & 1) * 8 + (kq >> 4) * 2 + (kq & 1)
: (mg * 4 + mb) * 32 + wl * 8 + g;
const int od = g & 1;
const uint32_t sel = od ? 0x3276u : 0x5410u;
__nv_bfloat16* dst = p.act + (size_t)(slot0 + od) * 4096 + (col - od);
asm volatile("" ::: "memory");
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
if (8 * j >= n) break;
const int tok = 8 * j + 2 * t;
const uint32_t pq = pk_bf2(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]), silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
st_pair(dst + (size_t)tok * 4096, pq, sel, tok + od < n);
}
} else {
const int o = (mg * 4 + mb) * 64 + wl * 16 + g;
const int od = g & 1;
const uint32_t sel = od ? 0x3276u : 0x5410u;
__nv_bfloat16* dst = p.y + (size_t)(slot0 + od) * 4096 + (o - od);
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
if (8 * j >= n) break;
const int tok = 8 * j + 2 * t;
const bool ok = tok + od < n;
st_pair(dst + (size_t)tok * 4096, pk_bf2(gs * a[4 * j], gs * a[4 * j + 1]), sel, ok);
st_pair(dst + (size_t)tok * 4096 + 8, pk_bf2(gs * a[4 * j + 2], gs * a[4 * j + 3]), sel, ok);
}
}
}
// dcu lean wide loop (bitwise: same LDS / dq / wgmma / barrier sequence): (a) x descriptor once per item, + offset >> 4
// per k64 (exact: smem window < 2^18, offsets % 16 == 0); (b) j unrolled, x wait at the stage top / x arrive at the stage
// end (kx0 even: a stage's k64 pair shares one x slot)
template <int N, int SG>
__device__ __forceinline__ void run_wg2(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
static_assert(KX >= 2 && (KX & (KX - 1)) == 0, "lean: a stage's k64 pair must share one x slot");
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8 + (lane & 3) * 2)));
const uint64_t dx0 = desc_sw128(sbase + OFF_X);
if (N == 48 && rec[4] <= 40) {   // w8_ntrim w40: 33..40-token w48 tile, m64n40k16 on acc0/acc1[0..19] (the rest stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 2; ++st) {
const int kx0 = KX == 2 ? 0 : ((2 * st) & (KX - 1));
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (kx0 == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
const uint64_t dst = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx0 * (N * 8));
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint32_t r0 = b3_rs(ld_sh_u16(sofs + wo)), r1 = b3_rs(ld_sh_u16(sofs + wo + CHUNK));
const uint64_t d = dst + (uint32_t)(j * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<40>(*reinterpret_cast<float (*)[20]>(&acc0[0]), A0[u], d + 2 * (s0 + u)); wgmma_x<40>(*reinterpret_cast<float (*)[20]>(&acc1[0]), A1[u], d + 2 * (s0 + u));
}
wg_commit(); wg_wait<0>();
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
if (kx0 == KX - 2) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
} else {
#pragma unroll 1
for (int st = 0; st < KBN / 2; ++st) {
const int kx0 = KX == 2 ? 0 : ((2 * st) & (KX - 1));
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (kx0 == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
const uint64_t dst = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx0 * (N * 8));
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint32_t r0 = b3_rs(ld_sh_u16(sofs + wo)), r1 = b3_rs(ld_sh_u16(sofs + wo + CHUNK));
const uint64_t d = dst + (uint32_t)(j * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<N>(acc0, A0[u], d + 2 * (s0 + u)); wgmma_x<N>(acc1, A1[u], d + 2 * (s0 + u));
}
wg_commit(); wg_wait<0>();
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
if (kx0 == KX - 2) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N, true>(p, rec[0], 2 * rec[2], rec[3], rec[4], mb, wl, lane, acc0, gs);
epilogue1<N, true>(p, rec[0], 2 * rec[2] + 1, rec[3], rec[4], mb, wl, lane, acc1, gs);
}
template <int N, int SG>
__device__ __forceinline__ void run_wg1(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint64_t dx0 = desc_sw128(sbase + OFF_X);
if (N == 128 && (rec[5] & 1)) {   // w8_ntrim u96: <= 96-token tile, m64n96k16 on acc[0..47] (acc[48..63] stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kx = KX <= 4 ? (j & (KX - 1)) : ((4 * st + j) & (KX - 1));
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<96>(*reinterpret_cast<float (*)[48]>(&acc[0]), A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
} else {
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kx = KX <= 4 ? (j & (KX - 1)) : ((4 * st + j) & (KX - 1));
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<N>(acc, A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N, false>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int N, int SGP>
__device__ __forceinline__ void run_wg1p(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
constexpr int GPJ = 4 / SGP;
constexpr int NG = 4 * GPJ;
static_assert(KX == 1 || KX == 2, "pg: x slot spans 1 or 2 k64 chunks");
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8 + (lane & 3) * 2)));
const uint32_t xbase = sbase + OFF_X;
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
uint4 A[2][SGP];
uint32_t w0[4], r0 = 0;
uint64_t d = 0;
bool relp = false;
int rel = 0, relg = 0;
#pragma unroll
for (int gi = 0; gi < NG; ++gi) {
const int j = gi / GPJ, s0 = (gi % GPJ) * SGP;
const int kx = j & (KX - 1);
if (s0 == 0) {
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b3_rs(ld_sh_u16(sofs + wo));
d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
}
if (gi >= 2) {
wg_wait<1>();
if (relp && gi >= relg) {
if (lane == 0) mbar_arrive(B_XE + 8 * rel);
relp = false;
}
}
#pragma unroll
for (int u = 0; u < SGP; ++u) {
const int sl = s0 + u;
A[gi & 1][u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SGP; ++u) wgmma_x<N>(acc, A[gi & 1][u], d + 2 * (s0 + u));
wg_commit();
if (s0 + SGP == 4 && kx == KX - 1) {
rel = rg.xs; relg = gi + 2; relp = true;
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
wg_wait<0>();
if (relp && lane == 0) mbar_arrive(B_XE + 8 * rel);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N, true>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void tg_copy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
tg_copy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_t(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
#if !(MBG_MODE & 4)
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#endif
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

__device__ __forceinline__ void cp_x32(uint32_t d) {
const uint32_t two32 = 0x4F804F80u;
#pragma unroll 4
for (int k = 0; k < 16; ++k) {
uint32_t v0, v1, v2, v3;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(d + k * 1024) : "memory");
asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v0) : "r"(two32)); asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v1) : "r"(two32));
asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v2) : "r"(two32)); asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v3) : "r"(two32));
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(d + k * 1024), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}
}

// column-packed items (n <= 2): rows j0 < n copied exactly like gather_t<8>; row 7 zero-filled (src-size 0) = the B
// source of inactive column-packed lanes
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
const bool cpy = j0 < n, zf = j0 == 7;
const int jj = cpy ? j0 : 0;
const __nv_bfloat16* rp = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
const uint32_t sz = cpy ? 16u : 0u;
if (ph == 1) {
int pend = 0; uint32_t pd = 0;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += 16) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t d = sbase + OFF_X + xs * XSLOT + sw;
if (cpy || zf) {
#pragma unroll
for (int k = 0; k < 16; ++k)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d + k * 1024), "l"(rp + k * 64), "r"(sz) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
if (kb0 > 0) {
asm volatile("cp.async.wait_group 1;" ::: "memory");
if (cpy) cp_x32(pd);
mbar_arrive(B_XF + 8 * pend);
}
pend = xs; pd = d;
rp += 16 * 64;
if (++xs == XST) { xs = 0; xph ^= 1; }
}
asm volatile("cp.async.wait_group 0;" ::: "memory");
if (cpy) cp_x32(pd);
mbar_arrive(B_XF + 8 * pend);
return;
}
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += 16) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
if (cpy || zf) {
const uint32_t d = sbase + OFF_X + xs * XSLOT + sw;
#pragma unroll
for (int k = 0; k < 16; ++k)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d + k * 1024), "l"(rp + k * 64), "r"(sz) : "memory");
}
rp += 16 * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

template <int I>
__device__ __forceinline__ void hot128_copy(uint32_t dst, uint64_t base, const uint32_t (&offs)[16], int j0, int n) {
if constexpr (I < 16) {
asm volatile("{\n.reg .pred valid;\n.reg .u64 ptr;\n.reg .u32 zsz;\nsetp.lt.s32 valid, %3, %4;\nselp.u32 zsz, 16, 0, valid;\ncvt.u64.u32 ptr, %2;\nadd.u64 ptr, ptr, %1;\ncp.async.cg.shared.global [%0+%5], [ptr], 16, zsz;\n}\n"
 :: "r"(dst), "l"(base), "r"(offs[I]), "r"(j0 + 8 * I), "r"(n), "n"(I * 8 * 128) : "memory");
hot128_copy<I+1>(dst,base,offs,j0,n);
}
}
__device__ __forceinline__ void gather128(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
uint32_t offs[16];
#pragma unroll
for(int i=0;i<16;++i) {
const int j=j0+8*i, jj=j<n?j:0;
offs[i]=(uint32_t)(ph==1?toks[slot0+jj]:slot0+jj)*8192u;
}
uint64_t base=(uint64_t)(ph==1?p.xm:p.act)+(uint64_t)c*16;
const uint32_t sw=(uint32_t)(j0*128+((c^j0)<<4));
#pragma unroll 1
for(int kb=0;kb<KBN;++kb) {
mbar_wait(B_XE+8*xs,xph^1);
hot128_copy<0>(sbase+OFF_X+xs*XSLOT+sw,base,offs,j0,n);
base+=128;
cp_async_mbar_arrive(B_XF+8*xs);
if(++xs==XST) {xs=0;xph^=1;}
}
}

// B3 wide phase-1 x gather: 4-byte cp.async to the B3-permuted positions (smem pair 8 s + 4 h + t <- true pair 8 t + 2 s + h)
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void tg_copy4(uint32_t d, const uint32_t (&o)[4], const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
if (a[i]) {
asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(d + o[0]), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128) : "memory");
asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(d + o[1]), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128 + 4) : "memory");
asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(d + o[2]), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128 + 8) : "memory");
asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(d + o[3]), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128 + 12) : "memory");
}
tg_copy4<NP, KX, NR, K + 1>(d, o, s, a);
}
}
__device__ __forceinline__ void b3_offs(int j0i, int ci, uint32_t (&o)[4]) {
int j0, c;
asm volatile("mov.b32 %0, %1;" : "=r"(j0) : "r"(j0i));
asm volatile("mov.b32 %0, %1;" : "=r"(c) : "r"(ci));
#pragma unroll
for (int r = 0; r < 4; ++r) {
const int s = (2 * c + (r >> 1)) & 3, h = r & 1;
o[r] = (uint32_t)(j0 * 128 + (((2 * s + h) ^ j0) << 4) + 4 * (c >> 1));
}
}
template <int NP>
__device__ __forceinline__ void gather_t4(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = p.xm + (size_t)toks[slot0 + jj] * 4096 + c * 8;
}
uint32_t o[4];
b3_offs(j0, c, o);
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
asm volatile("cp.async.wait_all;" ::: "memory");
#if !(MBG_MODE & 4)
tg_copy4<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT, o, rp, act);
#endif
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

template <int NP>
__device__ __forceinline__ void gather_t4n(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const unsigned* xfl = p.ctrl + XFL + (ld_sh_u32(sbase + OFF_CMB + 65 * 4) ? XFN : 0);
const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(p.ctrl + XBO);
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
const int tk = toks[slot0 + jj];
rp[i] = xb + (size_t)tk * 4096 + c * 8;
}
if (c < NR && j0 + 8 * c < n) {
const unsigned* f = xfl + toks[slot0 + j0 + 8 * c];
if (ld_acquire(f) < 16u) {
const long long t0 = clock64();
while (ld_acquire(f) < 16u) { __nanosleep(32); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
}
__syncwarp();
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
#if !(MBG_MODE & 4)
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#endif
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
int* order1 = cnt + 336;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL7
unsigned long long* tl7 = p.dbg ? p.dbg + 132 * 128 + 512 + (size_t)blockIdx.x * 32 : nullptr;
if (tid == 0 && tl7) tl7[0] = gtimer();
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); mbar_init(B_IE + 8 * (IR + i), 1); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
float gsv = 0.f;
if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
#if MBG_EPOCH
const unsigned epo = tid == 0 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;
#endif
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
if (tid >= 64 && tid < 128) reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[tid - 64] = gsv;
#if MBG_EPOCH
if (tid == 0) {
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
#endif
__syncthreads();
#if MBG_EPOCH
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
const unsigned FULL = 0xffffffffu;
int* pst = reinterpret_cast<int*>(sm + OFF_PST);
if (warp == 0) {
int c, offe, nt, tc, nt2, tc2, er, er1, ntr, ntr2, i1, s1 = 0, s2 = 0, r2 = 0, i2 = 0;
#if MBG_TL5
long long k0 = clock64();
#endif
c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
// w10_specew PC: post-count static item 0. Fast mode (A * 16 >= G active local experts): CTA b's item 0 is the phase-1
// tile lo = b / A (lo = mg * nt + tt) of the (b % A)-th active expert (index order). Its record and opening burst go out
// here, before the rank / tile / scan plan; the plan then counts i1 - g(E) phase-1 items per expert and claims start at 0.
const unsigned pcm = __ballot_sync(FULL, c > 0);
const int pcA = __popc(pcm);
const bool pcf = pcA * 16 >= (int)gridDim.x;
int pcpre = 0;
if (pcf) {
const int fb = (int)blockIdx.x;
const int flo = fb / pcA, fj = fb - flo * pcA;
const int fe = __ffs(__ballot_sync(FULL, c > 0 && __popc(pcm & ((1u << lane) - 1u)) == fj)) - 1;
const int fce = __shfl_sync(FULL, c, fe), foe = __shfl_sync(FULL, offe, fe);
const int fhm = pcA <= p.fewx ? max(p.hotmin, 16) : p.hotmin;
const bool fhot = fce > fhm, fh64 = fhot && half64(fce);
const int fnt = fhot ? ((wide128(fce) || wide96(fce)) ? (fce + 127) / 128 : (fh64 ? (fce + 63) / 64 : (fce + NW - 1) / NW)) : (fce + NMAX - 1) / NMAX;
const int ftc = wide128(fce) ? 128 : (fnt <= 1 ? fce : schedule_ceil_div(fce, fnt));
int fmg = flo, ftt = 0;
if (fnt > 1) { fmg = schedule_div(flo, fnt); ftt = flo - fmg * fnt; }
const int ftok0 = ftt * ftc, fn = min(fce - ftok0, ftc);
const int fk5 = fh64 ? (fn > 64 ? (fn > 96 ? 8 : 9) : 7) : (fhot ? wg_bucket(fn) : (fn - 1) >> 3);
pcpre = 1;
if (lane == 0) {
items[0] = 1; items[1] = fe; items[2] = fmg; items[3] = foe + ftok0; items[4] = fn;
items[5] = fk5; items[6] = 256 * fnt; items[7] = (fh64 ? 8 : (fhot ? 16 : 8)) << 8;
mbar_arrive(B_IF);
const uint8_t* fsrc = fhot ? (fk5 >= 8 ? p.w13w : p.w13b) + ((size_t)fe * 16 + (fh64 ? fmg >> 1 : fmg)) * KBN * WGCH2
: p.w13 + ((size_t)fe * 32 + fmg) * 16 * SSTR;
const uint32_t fcpb = fhot ? (uint32_t)WBYTES : (uint32_t)SBLK;
const uint64_t fpol = fnt > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pcpre; ++st) {
mbar_expect_tx(B_WF + 8 * st, fcpb);
if (fh64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, fsrc + (size_t)(st * 4 + j) * WGCH2 + (fmg & 1) * CHUNK, CHUNK, B_WF + 8 * st, fpol);
} else {
bulk_g2s(sbase + OFF_W + st * WBYTES, fsrc + (size_t)st * WBYTES, fcpb, B_WF + 8 * st, fpol);
}
}
}
}
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
{
const int E = __popc(__ballot_sync(FULL, c > 0));
int pos1 = rank;
if (p.ilv && rank < E) pos1 = rank < (E + 1) / 2 ? 2 * rank : 2 * (E - 1 - rank) + 1;
order1[pos1] = lane;
}
const int hm = __popc(__ballot_sync(FULL, c > 0)) <= p.fewx ? max(p.hotmin, 16) : p.hotmin;
cnt[368] = hm;
const bool hot = c > hm;
nt = hot ? ((wide128(c) || wide96(c)) ? (c + 127) / 128 : (half64(c) ? (c + 63) / 64 : (c + NW - 1) / NW)) : (c + NMAX - 1) / NMAX;
tc = wide128(c) ? 128 : (nt <= 1 ? c : schedule_ceil_div(c, nt));
ntile[lane] = nt;
tch[lane] = tc;
nt2 = hot ? nt : schedule_ceil_div(c, p.nmax2);
tc2 = wide128(c) ? 128 : (nt2 <= 1 ? c : schedule_ceil_div(c, nt2));
{
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
cm[lane] = 128 * nt2;
cm[32 + lane] = 0;
}
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
er = order[lane];
er1 = order1[lane];
ntr = __shfl_sync(FULL, nt, er1);
ntr2 = __shfl_sync(FULL, nt2, er);
const int tcr2 = __shfl_sync(FULL, tc2, er);
const bool hotr = __shfl_sync(FULL, c, er) > hm;
#if MBG_TL5
long long k3 = clock64();
#endif
const int c1r = __shfl_sync(FULL, c, er1), cr = __shfl_sync(FULL, c, er);
const bool hot1r = c1r > hm;
i1 = (hot1r && !half64(c1r) ? 16 : 32) * ntr;
{
const int Ea = __popc(__ballot_sync(FULL, c > 0));
if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - p.tailq) ? (tcr2 <= 8 ? 2 : 1) : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - p.tailq - p.tailh) ? 1 : 0);
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
const int pcg = (pcf && c1r > 0 && __popc(pcm & ((1u << er1) - 1u)) < (int)gridDim.x)
? ((int)gridDim.x - 1 - __popc(pcm & ((1u << er1) - 1u))) / pcA + 1 : 0;   // w10_specew PC: phase-1 tiles of er1 taken as item 0s
const int sp = (i2 << 16) | (i1 - pcg);
const bool hq = p.mix && hotr;
s1 = hq ? sp : 0; s2 = hq ? 0 : sp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int y1 = __shfl_up_sync(FULL, s1, d), y2 = __shfl_up_sync(FULL, s2, d);
if (lane >= d) { s1 += y1; s2 += y2; }
}
}
{
int* q = pst + lane;
q[0] = c; q[32] = offe; q[64] = nt; q[96] = tc; q[128] = nt2; q[160] = tc2; q[192] = er; q[224] = ntr;
q[256] = ntr2; q[288] = i1; q[320] = s1; q[352] = s2; q[384] = r2; q[416] = i2; q[448] = er1;
q[512] = (p.mix && hotr) ? 1 : 0;
}
if (pcf) {   // w10_specew PC: item 0 + burst already out; ST1: stage 1 issued here, after the plan
if (lane == 0) {
const int sk5 = items[5], se = items[1], smg = items[2];
const bool shot = sk5 >= 3, sh64 = sk5 >= 7;
const uint8_t* ssrc = shot ? (sk5 >= 8 ? p.w13w : p.w13b) + ((size_t)se * 16 + (sh64 ? smg >> 1 : smg)) * KBN * WGCH2
: p.w13 + ((size_t)se * 32 + smg) * 16 * SSTR;
const uint32_t scpb = shot ? (uint32_t)WBYTES : (uint32_t)SBLK;
const uint64_t spol = (items[6] >> 8) > 1 ? pol_evict_normal() : pol_first();
mbar_expect_tx(B_WF + 8, scpb);
if (sh64) {
for (int j = 0; j < 4; ++j) bulk_g2s(sbase + OFF_W + WBYTES + j * CHUNK, ssrc + (size_t)(4 + j) * WGCH2 + (smg & 1) * CHUNK, CHUNK, B_WF + 8, spol);
} else {
bulk_g2s(sbase + OFF_W + WBYTES, ssrc + (size_t)WBYTES, scpb, B_WF + 8, spol);
}
}
pst[480 + lane] = pcpre + 1;
} else {
const int cur = (int)blockIdx.x;
int ph, e, mg, tt, rl, uoff;
decode_mix(cur, s1, s2, i1, i2, p.mix && hotr, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
const bool wide = ce > hm;
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 96 ? 8 : 9) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: class 9 = N128 tile with <= 96 tokens (runs m64n96k16 inside run_wg1<128,1>)
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF);
}
int pre = 0;
if (ph) {
const bool hot = ce > hm, h64 = hot && half64(ce);
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
pre = min(2, NST);
#if !(MBG_MODE & 8)
if (lane == 0) {
const int gw = h64 ? mg >> 1 : mg;
const bool n128 = h64 && min(ce - tt * tce, tce) > 64;
const uint8_t* src = hot ? (ph == 1 ? (n128 ? p.w13w : p.w13b) + ((size_t)e * 16 + gw) * KBN * WGCH2 : (n128 ? p.w2w : p.w2b) + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR);
const uint32_t cpb = hot ? (uint32_t)WBYTES : (uint32_t)SBLK;
const uint64_t polw = nte2 > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pre; ++st) {
mbar_expect_tx(B_WF + 8 * st, cpb);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * st, polw);
} else if (rl == 0 || !hot) {
bulk_g2s(sbase + OFF_W + st * WBYTES, src + (size_t)st * WBYTES, cpb, B_WF + 8 * st, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * st, polw);
}
}
}
#else
pre = 0;
#endif
}
pst[480 + lane] = pre;
}
__syncwarp();
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
} else {
if (warp >= 4) {   // w10_specew TL16: token lists on the 16 consumer warps; warps 1-3 go straight to their loops
const int w = warp - 4;
const int CW = ((NF + 16 * 32 - 1) / (16 * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
int te[5], tq[5];
#pragma unroll
for (int k = 0; k < 5; ++k) {
te[k] = 255; tq[k] = 0;
if (f0 + 32 * k < f1) {
const int f = f0 + 32 * k + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int ld = __ffs(peers) - 1;
int pv = 0;
if (e < 32 && lane == ld) { pv = cntw[w * 32 + e]; cntw[w * 32 + e] = pv + __popc(peers); }
te[k] = e; tq[k] = __shfl_sync(0xffffffffu, pv, ld) + __popc(peers & ((1u << lane) - 1u));
__syncwarp();
}
}
named_sync(3, 16 * 32);
if (warp == 4) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < 16; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, 16 * 32);
#pragma unroll
for (int k = 0; k < 5; ++k) {
if (f0 + 32 * k < f1) {
const int f = f0 + 32 * k + lane;
const int e = te[k];
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + tq[k]; toks[slot] = (uint16_t)(f >> 3); }
if (f < f1) {
reinterpret_cast<int16_t*>(sm + OFF_SLOT)[f] = (int16_t)slot;
if (blockIdx.x == 0) p.slot_of[f] = slot;
}
}
}
named_sync(3, 16 * 32);
named_arrive(7, 16 * 32 + 64);   // w10_specew TL16: toks ready (the gathers sync on barrier 7 at their first item)
}
}
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGP));
if (warp == 0) {
const int* q = pst + lane;
const int c = q[0], offe = q[32], nt = q[64], tc = q[96], nt2 = q[128], tc2 = q[160], er = q[192], ntr = q[224];
const int ntr2 = q[256], i1 = q[288], s1 = q[320], s2 = q[352], r2 = q[384], i2 = q[416], er1 = q[448];
const bool hq = q[512] != 0;
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
const int pre0 = q[480];
int ws = pre0 == WST ? 0 : pre0; uint32_t wph = pre0 == WST ? 1u : 0u;
const bool pcf = __popc(__ballot_sync(FULL, c > 0)) * 16 >= (int)gridDim.x;   // w10_specew PC: same test as the plan
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (pcf ? 0 : (int)gridDim.x) + (int)atomicAdd(MBG_CTL, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph, e, mg, tt, rl, uoff;
if (it == 0 && pcf) { ph = items[0]; e = items[1]; mg = items[2]; tt = 0; rl = 0; uoff = 0; }   // w10_specew PC: the fast item 0
else decode_mix(cur, s1, s2, i1, i2, hq, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items + sl * IRW;
if (it) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool wide = ce > *reinterpret_cast<volatile int*>(cnt + 368);
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 96 ? 8 : 9) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: class 9 = N128 tile with <= 96 tokens (runs m64n96k16 inside run_wg1<128,1>)
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const int* rec = items + sl * IRW;
{
const bool hot = rec[5] >= 3;
const bool h64 = rec[5] >= 7;
const bool n128 = rec[5] >= 8;   // w8_ntrim: every N-trim class streams the w layout
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? (n128 ? p.w13w : p.w13b) + ((size_t)e * 16 + gw) * KBN * WGCH2 : (n128 ? p.w2w : p.w2b) + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR);
const uint32_t cpb = hot ? (uint32_t)WBYTES : (uint32_t)SBLK;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TL3
if (p.dbg && it < 30) reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4)[4] = (uint32_t)(gtimer() - tentry);
#endif
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
#if !(MBG_MODE & 8)
if (!h64 && rl == 0) {
int st = it == 0 ? pre0 : 0;
const uint8_t* sp = src + (size_t)st * WBYTES;
for (; st < NST && ws != 0; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, cpb); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, cpb, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * s, cpb); bulk_g2s(sbase + OFF_W + s * WBYTES, sp + (size_t)s * WBYTES, cpb, B_WF + 8 * s, polw); }
__syncwarp();
}
sp += (size_t)WST * WBYTES;
wph ^= 1;
}
for (; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, cpb); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, cpb, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else
#endif
if (lane == 0)
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
#if MBG_MODE & 8
mbar_arrive(B_WF + 8 * ws); (void)src; (void)polw;
#else
mbar_expect_tx(B_WF + 8 * ws, cpb);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * ws, polw);
} else if (rl == 0 || !hot) {
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * WBYTES, cpb, B_WF + 8 * ws, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
#endif
if (++ws == WST) { ws = 0; wph ^= 1; }
}
ws = __shfl_sync(FULL, ws, 0); wph = __shfl_sync(FULL, wph, 0);
}
}
__syncwarp();
if (!ph) break;
}
} else if (warp == CWARP) {
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], units = (items[sl * IRW + 7] >> 8) & 255;
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(MBG_CTL + (ph == 1 ? 2 : CW2) + e), "r"((unsigned)units) : "memory");
#if MBG_TL7
if (tl7) { if (ph == 2) tl7[2] = gtimer(); else tl7[1] = gtimer(); }
#endif
}
}
named_sync(5, NCW * 32 + 32);
} else {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (it == 0) named_sync(7, 16 * 32 + 64);   // w10_specew TL16: the token lists are complete
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
const unsigned* cw13 = MBG_CTL + 2 + e;
while (ld_acquire(cw13) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
(void)KX; (void)np;
{   // class dispatch as a bit-test tree (no jump table)
const int k5 = rec[5];
if (k5 == 0) { if (n <= 2) gather_cp(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); else gather_t<8>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); }
else if (k5 >= 8) gather128(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph);
else if (k5 & 4) {
if (k5 & 2) { if (k5 & 1) { if (ph == 1) gather_t4n<64>(p, toks, sbase, B_XF, B_XE, slot0, n, j0, c, xs, xph); else gather_t<64>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); }
else { if (ph == 1) gather_t4n<48>(p, toks, sbase, B_XF, B_XE, slot0, n, j0, c, xs, xph); else gather_t<48>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); } }
else { if (k5 & 1) { if (ph == 1) gather_t4n<32>(p, toks, sbase, B_XF, B_XE, slot0, n, j0, c, xs, xph); else gather_t<32>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); }
else { if (ph == 1) gather_t4n<24>(p, toks, sbase, B_XF, B_XE, slot0, n, j0, c, xs, xph); else gather_t<24>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); } }
} else if (k5 & 2) { if (k5 & 1) { if (ph == 1) gather_t4n<16>(p, toks, sbase, B_XF, B_XE, slot0, n, j0, c, xs, xph); else gather_t<16>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); }
else gather_t<24>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); }
else gather_t<16>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph);
}
}
}
return;
}
{   // w9_sgtrim2 r104late: setmaxnreg.inc moved below the x-prep block
const int cw = warp - 4;
const int par = reinterpret_cast<const int*>(sm + OFF_CMB)[65] ? XFN : 0;
unsigned* xfl = p.ctrl + XFL + par;
if (blockIdx.x == 0 && cw == NCW - 1)
for (int i = lane; i < XFN / 4; i += 32) reinterpret_cast<uint4*>(p.ctrl + XFL + (XFN - par))[i] = make_uint4(0u, 0u, 0u, 0u);
const int cc = cnt[lane];
const int Ea = __popc(__ballot_sync(FULL, cc > 0));
const int hmx = Ea <= p.fewx ? max(p.hotmin, 16) : p.hotmin;
const uint32_t* xs32 = reinterpret_cast<const uint32_t*>(p.xm);
uint4* xbw = reinterpret_cast<uint4*>(p.ctrl + XBO);
const int D = cw * 32 + lane, xq = D & 7, xblk = D >> 3;
const int G = (int)gridDim.x;
#pragma unroll 1
for (int r = (int)blockIdx.x; r < T; r += G) {
bool h = false;
if (lane < 8) { const int e = loc[r * 8 + lane]; h = e < 32 && cnt[e] > hmx; }
if (!__any_sync(FULL, h)) continue;
const uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;
uint4 v;
v.x = __ldg(s); v.y = __ldg(s + 8); v.z = __ldg(s + 16); v.w = __ldg(s + 24);
xbw[(size_t)r * 512 + D] = v;
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(xfl + r) : "memory");
}
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));   // w9_sgtrim2 r104late
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
uint32_t sbi;
asm volatile("mov.u32 %0, %1;" : "=r"(sbi) : "r"(sbase));
{   // class dispatch as a bit-test tree (no jump table)
const int k5 = rec[5];
if (k5 == 0) { if (rec[4] == 1) run_item_cp<1>(p, rec, rg, sbi, bar, cwi, lane); else if (rec[4] == 2) run_item_cp<2>(p, rec, rg, sbi, bar, cwi, lane); else run_item<8>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); }
else if (k5 >= 8) run_wg1<128, 1>(p, rec, rg, sbi, bar, cwi, lane);
else if (k5 & 4) {
if (k5 & 2) { if (k5 & 1) run_wg1p<64, 2>(p, rec, rg, sbi, bar, cwi, lane); else run_wg2<48, MBG_SG2>(p, rec, rg, sbi, bar, cwi, lane); }
else { if (k5 & 1) run_wg2<32, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); else run_wg2<24, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); }
} else if (k5 & 2) { if (k5 & 1) run_wg2<16, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); else run_item<24>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); }
else run_item<16>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry);
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_TL7
if (tl7 && tid == 128) tl7[3] = gtimer();
#endif
if (p.fused) {   // w10_bfcomb v3: v2 + bf16x2 math in raw PTX on packed registers (BFV_PK) + CWARP readiness poll service with EARLY routes (BFV_CWP)   [set v3npf]
#define BFV_ACC16 0
#define BFV_TOT1 0
#define BFV_CWP 0
#define BFV_PAIR 1
// BFV_CWP: the consumer warps never poll global memory: CWARP (idle after its item loop) polls the experts a waiting token
// needs (cwp[0]) and publishes the experts it has seen complete (cwp[1], st.release.cta); while a token waits, every warp
// stages and squares the routes whose expert it already knows complete (EARLY), then spins on cwp[1] (ld.acquire.cta),
// so after readiness only the late routes are loaded and squared. No poll barrier: warps stay within one token (B1).
// The per-token combine runs on all 16 consumer warps and is ISSUE-bound (every warp repeats the per-token setup), so v2
// cuts per-warp instructions: (1) em / route list / y slots of every token are built once per CTA in the claim-order pass
// (meta: 32 B per token in the idle weight ring), (2) partials and r values are indexed by local-route position j (no route
// index extraction in the loops), (3) squares as bf16x2 HMUL2/HFMA2 (fp32 from the per-thread partial on), (4) route sum as
// bf16x2 HFMA2 with (1 + w) factored out (BFV_ACC16) or fp32 with (1 + w) factored out, (5) tree-shaped 16-warp total.
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
const int* need2 = cm;
const int16_t* slot_s = reinterpret_cast<const int16_t*>(sm + OFF_SLOT);
// combine scratch in the (now idle) weight ring: claim order, per-warp key offsets, hand-off words, double-buffered partials,
// staging slots (8 KB per local route), per-token metadata
uint16_t* perm = reinterpret_cast<uint16_t*>(sm + OFF_W);
int* wkey = reinterpret_cast<int*>(sm + OFF_W + 1024);
volatile int* hand = reinterpret_cast<volatile int*>(sm + OFF_W + 2304);
float* redb = reinterpret_cast<float*>(sm + OFF_W + 2368);
uint8_t* metp = sm + OFF_W + 69632;   // per token t: [t * 32] em, kl, nl, -, then 8 x uint16 y slots of the local routes
const uint32_t mbase = sbase + OFF_W + 69632;
#if BFV_CWP
volatile unsigned* cwp = reinterpret_cast<volatile unsigned*>(sm + OFF_CMB) + 32;   // [0] wanted experts, [1] seen complete, [2] combine done
const uint32_t cwpa = sbase + OFF_CMB + 33 * 4;
#endif
const int ctid = tid - 128, cw = ctid >> 5, c0 = ctid * 8;
uint32_t pwh[4];   // bf16x2 (1 + w) of this thread's 8 columns (round to nearest)
#if BFV_ACC16
uint32_t pwl[4];   // bf16x2 remainder (1 + w) - pwh: pwh + pwl carries (1 + w) to ~2^-16
#else
float pw[8];
#endif
{
const float4 a = *reinterpret_cast<const float4*>(p.postw + c0), b = *reinterpret_cast<const float4*>(p.postw + c0 + 4);
const float pf[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int q = 0; q < 4; ++q) {
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pwh[q]) : "f"(pf[2 * q + 1]), "f"(pf[2 * q]));   // one packed register (hi, lo)
#if BFV_ACC16
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pwl[q]) : "f"(pf[2 * q + 1] - __uint_as_float(pwh[q] & 0xFFFF0000u)), "f"(pf[2 * q] - __uint_as_float(pwh[q] << 16)));
#else
pw[2 * q] = pf[2 * q]; pw[2 * q + 1] = pf[2 * q + 1];
#endif
}
}
// bf16x2 arithmetic on packed 32-bit registers (raw PTX: no half-register repacking in the loops)
auto bmul = [](uint32_t x, uint32_t y) -> uint32_t { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(x), "r"(y)); return d; };
auto bfma = [](uint32_t x, uint32_t y, uint32_t z) -> uint32_t { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(y), "r"(z)); return d; };
auto badd = [](uint32_t x, uint32_t y) -> uint32_t { uint32_t d; asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(x), "r"(y)); return d; };
auto sq8h = [&](const uint4 v) -> uint32_t {   // bf16x2 (lo-column, hi-column) partial sums of (y * (1 + w))^2 over 8 columns
uint32_t z = bmul(v.x, pwh[0]);
uint32_t s2 = bmul(z, z);
z = bmul(v.y, pwh[1]); s2 = bfma(z, z, s2);
z = bmul(v.z, pwh[2]); s2 = bfma(z, z, s2);
z = bmul(v.w, pwh[3]); s2 = bfma(z, z, s2);
return s2;
};
(void)badd; (void)sq8h;
auto sq8 = [&](const uint4 v) -> float {   // this thread's sum of (y * (1 + w))^2 over its 8 columns: bf16x2 products, fp32 at the end
uint32_t z = bmul(v.x, pwh[0]);
uint32_t s2 = bmul(z, z);
z = bmul(v.y, pwh[1]); s2 = bfma(z, z, s2);
z = bmul(v.z, pwh[2]); s2 = bfma(z, z, s2);
z = bmul(v.w, pwh[3]); s2 = bfma(z, z, s2);
return __uint_as_float(s2 << 16) + __uint_as_float(s2 & 0xFFFF0000u);
};
unsigned i0 = 0u, dv = 0u;
if (ctid == 0) i0 = atomicAdd(MBG_CTL + CTOK, 1u);
if (cw == 0) {   // done-expert refresh: one acquire load per active expert, in flight while the claim order is built
const int nd = need2[lane];
dv = __ballot_sync(FULL, nd > 0 && ld_acquire(MBG_CTL + CW2 + lane) >= (unsigned)nd);
}
// claim order = stable counting sort of the tokens by readiness class: 0 = no local route (zero row, ready at once),
// 1 = every local expert has >= 31 tokens, 32 - m for a smallest local expert count m <= 30 (small experts finish last).
// The same pass writes token ctid's metadata.
int key = 0, rk = 0;
if (ctid < T) {
const uint2 lv = *reinterpret_cast<const uint2*>(loc + ctid * 8);
const uint4 sv = *reinterpret_cast<const uint4*>(slot_s + ctid * 8);
const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
uint16_t* ys = reinterpret_cast<uint16_t*>(metp + ctid * 32 + 16);
int m = 4096, nl = 0;
unsigned em = 0u, kl = 0u;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int e = (int)(((k < 4 ? lv.x : lv.y) >> (8 * (k & 3))) & 255u);
if (e < 32) { m = min(m, cnt[e]); em |= 1u << e; }
const unsigned sl = (sw[k >> 1] >> (16 * (k & 1))) & 0xFFFFu;
if (!(sl & 0x8000u)) { ys[nl] = (uint16_t)sl; kl |= (unsigned)k << (4 * nl); ++nl; }
}
*reinterpret_cast<uint4*>(metp + ctid * 32) = make_uint4(em, kl, (unsigned)nl, 0u);
key = m == 4096 ? 0 : (m >= 31 ? 1 : 32 - m);
}
if (T == -6) __trap();
for (int i = ctid; i < 9 * 32; i += NCW * 32) wkey[i] = 0;
named_sync(6, NCW * 32);
if (cw < 9) {
const unsigned pr = __match_any_sync(FULL, ctid < T ? key : 32 + lane);
rk = __popc(pr & ((1u << lane) - 1u));
if (ctid < T && rk == 0) wkey[cw * 32 + key] = __popc(pr);
}
named_sync(6, NCW * 32);
if (cw == 0) {
int c9[9], s = 0;
#pragma unroll
for (int w = 0; w < 9; ++w) { c9[w] = wkey[w * 32 + lane]; s += c9[w]; }
int x = s;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
int run = x - s;
#pragma unroll
for (int w = 0; w < 9; ++w) { wkey[w * 32 + lane] = run; run += c9[w]; }
if (lane == 0) { hand[0] = (int)i0; hand[2] = (int)dv; }
}
named_sync(6, NCW * 32);
int i = hand[0];
unsigned dm = (unsigned)hand[2];   // read before the next barrier: hand[2] is rewritten only after it
if (ctid < T) perm[wkey[cw * 32 + key] + rk] = (uint16_t)ctid;
named_sync(6, NCW * 32);
int par = 0;
#if MBG_TL7
int kt7 = 0;
#endif
const uint32_t stg = sbase + OFF_W + 4096 + (uint32_t)ctid * 16u;   // this thread's staging column (8 KB per local route)
while (i < T) {
const int t = perm[i];
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) { tl7[8 + 4 * kt7] = gtimer(); tl7[8 + 4 * kt7 + 3] = (unsigned long long)t; }
#endif
const uint4 mt = ld_sh_u4(mbase + (uint32_t)t * 32u);
const unsigned em = mt.x, kl = mt.y;
const int nl = (int)mt.z;
float* red = redb + par * 136;
const uint32_t ysa = mbase + (uint32_t)t * 32u + 16u;
unsigned kd = 0u;   // routes (bit j) this warp staged + squared before t was ready
if (em & ~dm) {   // (uniform per warp) a local expert of t not yet seen complete
#if BFV_CWP
if (ctid == 0) cwp[0] = em;   // CWARP polls the token's experts
#pragma unroll 1
for (int j = 0; j < nl; ++j) {   // EARLY: routes whose expert this warp already knows complete
const int k = (int)((kl >> (4 * j)) & 15u);
if ((dm >> (loc[t * 8 + k] & 31u)) & 1u) kd |= 1u << j;
}
if (kd) {
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
if ((kd >> j) & 1u) cp_async16(stg + (uint32_t)j * 8192u, p.y + (size_t)ld_sh_u16(ysa + 2u * (uint32_t)j) * 4096 + c0);
}
asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
if ((kd >> j) & 1u) {
float a = sq8(ld_sh_u4(stg + (uint32_t)j * 8192u));
#pragma unroll
for (int dd = 16; dd; dd >>= 1) a += __shfl_xor_sync(FULL, a, dd);
if (lane == 0) red[cw * 8 + j] = a;
}
}
}
for (;;) {   // readiness from CWARP's published mask (acquire: the y rows of those experts are visible after it)
unsigned x;
asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(x) : "r"(cwpa) : "memory");
dm |= x;
if (!(em & ~dm)) break;
__nanosleep(20);
}
#else
if (cw == 0) {
const long long tq0 = clock64();
const int nd = need2[lane];
unsigned v = dm;
for (;;) {
const bool wv = ((em & ~v) >> lane) & 1u;
v |= __ballot_sync(FULL, wv && ld_acquire(MBG_CTL + CW2 + lane) >= (unsigned)nd);
if (!(em & ~v)) break;
__nanosleep(32);
if (clock64() - tq0 > (1ll << 31)) __trap();
}
if (lane == 0) hand[2] = (int)v;
}
named_sync(6, NCW * 32);
dm = (unsigned)hand[2];
#endif
}
unsigned nxt = 0u;
if (ctid == 0) nxt = atomicAdd(MBG_CTL + CTOK, 1u);   // next claim once t is ready: in flight during its loads + math
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 1] = gtimer();
#endif
if (!nl) {   // no local route: the output row is zero
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(0u, 0u, 0u, 0u);
if (ctid == 0) hand[par] = (int)nxt;
named_sync(6, NCW * 32);
} else {
// stage this thread's 16-byte chunk of every remaining local route's y row (local route j -> slot j), async
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
if (!((kd >> j) & 1u)) cp_async16(stg + (uint32_t)j * 8192u, p.y + (size_t)ld_sh_u16(ysa + 2u * (uint32_t)j) * 4096 + c0);
}
#if BFV_TOT1
const float w = (lane & 7) < nl ? ld_cg_f32(p.tw + t * 8 + (int)((kl >> (4 * (lane & 7))) & 15u)) : 0.f;   // every warp: lane l -> route j = l & 7
#else
float w = 0.f;
if (ctid < nl) w = ld_cg_f32(p.tw + t * 8 + (int)((kl >> (4 * ctid)) & 15u));
#endif
asm volatile("cp.async.wait_all;" ::: "memory");
#if BFV_PAIR
#pragma unroll 1
for (int j = 0; j < nl; j += 2) {   // two routes per pass: (sum_j, sum_j+1) packed bf16x2, one 5-level bf16x2 butterfly for both
const bool two = j + 1 < nl;
const uint32_t sa = sq8h(ld_sh_u4(stg + (uint32_t)j * 8192u));
const uint32_t sb = two ? sq8h(ld_sh_u4(stg + (uint32_t)(j + 1) * 8192u)) : 0u;
uint32_t lo, hi;
asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo) : "r"(sa), "r"(sb));
asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi) : "r"(sa), "r"(sb));
uint32_t pr = badd(lo, hi);
#pragma unroll
for (int dd = 16; dd; dd >>= 1) pr = badd(pr, __shfl_xor_sync(FULL, pr, dd));
if (lane == 0) {
red[cw * 8 + j] = __uint_as_float(pr << 16);
if (two) red[cw * 8 + j + 1] = __uint_as_float(pr & 0xFFFF0000u);
}
}
#else
#pragma unroll 1
for (int j = 0; j < nl; ++j) {   // per-warp sum of squares of z = y * (1 + w) of the remaining routes
if (!((kd >> j) & 1u)) {
float a = sq8(ld_sh_u4(stg + (uint32_t)j * 8192u));
#pragma unroll
for (int dd = 16; dd; dd >>= 1) a += __shfl_xor_sync(FULL, a, dd);
if (lane == 0) red[cw * 8 + j] = a;
}
}
#endif
if (ctid == 0) hand[par] = (int)nxt;
named_sync(6, NCW * 32);
#if BFV_TOT1
float rr;   // one barrier per token: every warp sums the 16 warp partials itself (lane l: route l & 7, warps 4 (l >> 3) .. +3)
{
const float* rq = red + (lane >> 3) * 32 + (lane & 7);
float u = (rq[0] + rq[8]) + (rq[16] + rq[24]);
u += __shfl_xor_sync(FULL, u, 8);
u += __shfl_xor_sync(FULL, u, 16);
rr = rsqrtf(u * (1.f / 4096.f) + 1e-8f) * w;
}
#else
if (ctid < nl) {   // route j = ctid: 16 warp partials as a tree, r = rsqrt(mean + eps) * w
const float* rq = red + ctid;
const float u0 = (rq[0] + rq[8]) + (rq[16] + rq[24]), u1 = (rq[32] + rq[40]) + (rq[48] + rq[56]);
const float u2 = (rq[64] + rq[72]) + (rq[80] + rq[88]), u3 = (rq[96] + rq[104]) + (rq[112] + rq[120]);
red[128 + ctid] = rsqrtf(((u0 + u1) + (u2 + u3)) * (1.f / 4096.f) + 1e-8f) * w;
}
named_sync(6, NCW * 32);
#endif
#if BFV_ACC16
uint32_t acc2[4] = {0u, 0u, 0u, 0u};   // sum_j c_j y_j as bf16x2 HFMA2; (1 + w) applied once at the end as a hi + lo pair
#if BFV_TOT1
uint32_t cc;
asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(cc) : "f"(rr));
#endif
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
#if BFV_TOT1
const uint32_t c2 = __shfl_sync(FULL, cc, j);
#else
uint32_t c2;
asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(c2) : "f"(red[128 + j]));
#endif
const uint4 v = ld_sh_u4(stg + (uint32_t)j * 8192u);
acc2[0] = bfma(v.x, c2, acc2[0]); acc2[1] = bfma(v.y, c2, acc2[1]); acc2[2] = bfma(v.z, c2, acc2[2]); acc2[3] = bfma(v.w, c2, acc2[3]);
}
uint32_t o[4];
#pragma unroll
for (int q = 0; q < 4; ++q) o[q] = bfma(acc2[q], pwl[q], bmul(acc2[q], pwh[q]));
#else
float acc[8];   // fp32 route sum with (1 + w) factored out: acc += y * c_j; out = acc * (1 + w)
#pragma unroll
for (int q = 0; q < 8; ++q) acc[q] = 0.f;
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
#if BFV_TOT1
const float r = __shfl_sync(FULL, rr, j);
#else
const float r = red[128 + j];
#endif
const uint4 v = ld_sh_u4(stg + (uint32_t)j * 8192u);
const uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int q = 0; q < 4; ++q) {
acc[2 * q] += __uint_as_float(uu[q] << 16) * r;
acc[2 * q + 1] += __uint_as_float(uu[q] & 0xFFFF0000u) * r;
}
}
uint32_t o[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * q] * pw[2 * q], acc[2 * q + 1] * pw[2 * q + 1]);
o[q] = *reinterpret_cast<uint32_t*>(&h);
}
#endif
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
}
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 2] = gtimer();
++kt7;
#endif
i = hand[par];
par ^= 1;
}
#if BFV_CWP
if (ctid == 0) cwp[2] = 1u;   // the poll service can stop
#endif
}
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
#if MBG_TL7
if (tl7 && tid == 128) tl7[4] = gtimer();
#endif
#if !MBG_EPOCH
if (tid == 128) {
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if MBG_TL7
if (tl7) tl7[5] = gtimer();
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) { p.ctrl[2 + e] = 0u; p.ctrl[CW2 + e] = 0u; }
p.ctrl[CTOK] = 0u;
p.ctrl[1] = 0u;
__threadfence();
#if MBG_TL7
if (tl7) tl7[6] = gtimer();
#endif
}
}
#endif
#endif
}
__global__ void __launch_bounds__(256) moe_combine(const __nv_bfloat16* y, const int* slot_of, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned long long* dbg) {
__shared__ float red[8][8];
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 16, wp = tid >> 5, ln = tid & 31;
float pw[16];
{
const float4* pp = reinterpret_cast<const float4*>(postw + c0);
#pragma unroll
for (int i = 0; i < 4; ++i) { const float4 v = pp[i]; pw[4 * i] = v.x; pw[4 * i + 1] = v.y; pw[4 * i + 2] = v.z; pw[4 * i + 3] = v.w; }
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 1] = gtimer();
#endif
int sl[8];
float w[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { sl[k] = ld_cg_s32(slot_of + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k); }
uint4 u[8][2];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (sl[k] >= 0) {
const __nv_bfloat16* src = y + (size_t)sl[k] * 4096 + c0;
u[k][0] = ld_cg_u4(src); u[k][1] = ld_cg_u4(src + 8);
} else {
u[k][0] = make_uint4(0, 0, 0, 0); u[k][1] = make_uint4(0, 0, 0, 0);
}
}
float ss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i], v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1];
a += v0 * v0 + v1 * v1;
}
ss[k] = a;
}
#pragma unroll
for (int d = 16; d; d >>= 1)
#pragma unroll
for (int k = 0; k < 8; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], d);
if (ln < 8) {
float v = ss[0];
#pragma unroll
for (int k = 1; k < 8; ++k) v = ln == k ? ss[k] : v;
red[wp][ln] = v;
}
__syncthreads();
float r[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i][k];
r[k] = sl[k] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
}
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
acc[2 * i] += __uint_as_float(uu[i] << 16) * pw[2 * i] * r[k];
acc[2 * i + 1] += __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r[k];
}
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0);
dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 2] = gtimer();
#endif
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor w13b, torch::Tensor w2b, torch::Tensor gs13,
torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw,
torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl,
torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.w13w = w13w.data_ptr<uint8_t>(); p.w2w = w2w.data_ptr<uint8_t>();
p.w13b = w13b.data_ptr<uint8_t>(); p.w2b = w2b.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.tw = tw.data_ptr<float>(); p.postw = postw.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.fused = (flags & 1024) ? 0 : 1;
p.T = (int)xm.size(0);
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) ? 32 : 16) ? 1 : 0);
p.fine = 0;
p.nmax2 = (flags & 64) ? 16 : 24;
p.hotmin = (int)hotmin;
p.fewx = (flags & 4096) ? -1 : 16;
p.mix = p.T > MBG_MIXT ? 1 : 0;
p.tailh = (int)((flags >> 32) & 63);
p.tailq = (int)((flags >> 38) & 63);
p.ilv = p.mix ? 0 : ((flags & 512) ? 1 : 0);
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&cfg, moe_main, p);
if ((flags & 2) || p.fused) return;
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T); c2.blockDim = dim3(256); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&c2, moe_combine, (const __nv_bfloat16*)p.y, (const int*)p.slot_of, (const float*)tw.data_ptr<float>(),
(const float*)postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
MBG_TL2 ? p.dbg : (unsigned long long*)nullptr);
}
'''
_mc256_cpp = 'void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg);'
_mc256b_cpp = 'void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor w13b, torch::Tensor w2b, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg);'

_mc256_module = None


def _mc256_ext():
    global _mc256_module
    if _mc256_module is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _mc256_module = load_inline(
            name="okc_mc256_sg1_pc" + hashlib.sha256(_sgc_apply(_mc256_cuda, "lo").encode()).hexdigest()[:16], cpp_sources=_mc256b_cpp,
            cuda_sources=_sgc_apply(_mc256_cuda, "lo"), functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _mc256_module

def _mc256_moe(xm, ids, tw, local_start, st, flags=1 | 512, dbg=None, hotmin=None):
                                                                                                       
    T = xm.shape[0]
    assert T * 8 <= mc_MAXR
    out = torch.empty((T, mc_D), dtype=torch.bfloat16, device=xm.device)
    ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
    tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    if st.get("sg1z13") is not None:   # SG1 narrow items read mb_'s codec stage blocks (shared tensors)
        _dsplit_sg1(T).run(st["sg1z13"], st["sg1z2"], st["w13w"], st["w2w"], st["w13b"], st["w2b"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw,
               st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"],
               flags | (SG1Z_TAIL_LO if T <= SG1Z_TAIL_MAXT else SG1Z_TAIL_HI),
               HOTMIN if hotmin is None else hotmin, dbg if dbg is not None else mc_nodbg(xm.device))
        return out
    if st.get("sg1c813") is not None:   # m14w c8: codec SG1 kernel, narrow items on the 8-bit-scale blocks
        _m14w_ext_sg1().run(st["sg1c813"], st["sg1c82"], st["w13w"], st["w2w"], st["w13b"], st["w2b"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw,
               st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"],
               flags | (SG1Z_TAIL_LO if T <= SG1Z_TAIL_MAXT else SG1Z_TAIL_HI),
               HOTMIN if hotmin is None else hotmin, dbg if dbg is not None else mc_nodbg(xm.device))
        return out
    _mc256_fb_ext().run(st["w13"], st["w2"], st["w13w"], st["w2w"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw,
               st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | mc_FLAGS_ADD,
               HOTMIN if hotmin is None else hotmin, dbg if dbg is not None else mc_nodbg(xm.device))
    return out

_mc256_original_prepare = prepare


def prepare(weights):
    st = _mc256_original_prepare(weights)
    if st["mb"].get("codec"):   # SG1 narrow codec shares mb_'s codec blocks
        st["mc"]["sg1z13"], st["mc"]["sg1z2"] = st["mb"]["w13c"], st["mb"]["w2c"]
    elif st["mb"].get("c8"):   # m14w c8: SG1 narrow items on the 8-bit-scale codec-layout blocks
        st["mc"]["sg1c813"], st["mc"]["sg1c82"] = st["mb"]["w13c8"], st["mb"]["w2c8"]
    else:
        _mc256_fb_ext()   # codec prep failed: build the plain SG1 module in prepare (never in a timed call)
    _mc256_ext()
    return st


SG1Z_TAIL_MAXT = 128


SG1Z_TAIL_LO = (1 << 32) | (2 << 38)


SG1Z_TAIL_HI = 4 << 32


_S30_SG1_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 3
#endif
#ifndef MBG_WGD
#define MBG_WGD 1
#endif
#ifndef MBG_WIDEG
#define MBG_WIDEG 16
#endif
#ifndef MBG_SG1
#define MBG_SG1 4
#endif
#ifndef MBG_SG2
#define MBG_SG2 2
#endif
#ifndef MBG_WGW
#define MBG_WGW 0
#endif
#ifndef MBG_WGU
#define MBG_WGU 1
#endif
#ifndef MBG_WGG
#define MBG_WGG 1
#endif
#ifndef MBG_TL7
#define MBG_TL7 0
#endif
#ifndef MBG_TL4
#define MBG_TL4 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 24;
constexpr int XSLOT = 16384;
constexpr int XST = 4;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_CNTW = OFF_LOC + MAXR;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_PST = OFF_ITEM + IR * IRW * 4;
constexpr int NPST = 17;
constexpr int OFF_SLOT = OFF_PST + NPST * 32 * 4;
constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;
constexpr int CW2 = 34;
constexpr int CTOK = 70;
#ifndef MBG_EPOCH
#define MBG_EPOCH 1
#endif
#ifndef MBG_CLAIM
#define MBG_CLAIM 1
#endif
#ifndef MBG_TWH
#define MBG_TWH 1
#endif
constexpr int CSET = 72;
constexpr int CEPO = 2 * CSET;
#if MBG_EPOCH
#define MBG_CTL (p.ctrl + reinterpret_cast<const int*>(sm + OFF_CMB)[65])
#else
#define MBG_CTL (p.ctrl)
#endif
constexpr int OFF_BAR = OFF_CMB + (32 + 32 + 4 + 128 + 8) * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) {
return nb < 3 ? 8 * (nb + 1) : (nb == 3 ? 16 : (nb == 4 ? 24 : (nb == 5 ? 32 : (nb == 6 ? 48 : (nb == 7 ? 64 : 128)))));
}
__host__ __device__ constexpr int kx_of(int np) {
return np <= 8 ? 16 : (np <= 16 ? 8 : (np <= 32 ? 4 : (np <= 64 ? 2 : 1)));
}
__host__ __device__ constexpr int wg_bucket(int n) { return n <= 16 ? 3 : (n <= 24 ? 4 : (n <= 32 ? 5 : 6)); }
constexpr int NW = 48;
#ifndef MBG_H64
#define MBG_H64 1
#endif
#ifndef MBG_SG3
#define MBG_SG3 4
#endif
constexpr int NWX = 64;
__host__ __device__ constexpr bool wide128(int c) { return (c >= 97 && c <= 128) || c >= 145; }
__host__ __device__ constexpr bool half64(int c) { return wide128(c) || (MBG_H64 && (c + 63) / 64 < (c + NW - 1) / NW); }
#ifndef MBG_MIXT
#define MBG_MIXT 128
#endif
#ifndef MBG_MRG
#define MBG_MRG 2
#endif
__device__ __forceinline__ void decode_mix(int cur, int sph, int spl, int i1, int i2, bool hq, int er, int er1, int ntr, int ntr2,
int r2, int lane, int& ph, int& e, int& mg, int& tt, int& rl, int& uoff) {
const unsigned FULL = 0xffffffffu;
const int th = __shfl_sync(FULL, sph, 31), tl = __shfl_sync(FULL, spl, 31);
const int t1h = th & 0xFFFF, t1l = tl & 0xFFFF, NH = t1h + (th >> 16), NL = t1l + (tl >> 16), NT = NH + NL;
ph = 0; e = 0; mg = 0; tt = 0; rl = 0; uoff = 0;
if (cur >= NT) return;
const int pend = NT - min(NL, MBG_MRG * (int)gridDim.x);
bool hv = false;
int k = cur - NH;
if (cur < pend) {
const int hp = cur * NH / pend;
hv = (cur + 1) * NH / pend > hp;
k = hv ? hp : cur - hp;
}
const int sp = hv ? sph : spl, t1 = hv ? t1h : t1l;
const bool mine = hq == hv;
if (k < t1) {
const int sq = sp & 0xFFFF;
const int r = __popc(__ballot_sync(FULL, sq <= k));
e = __shfl_sync(FULL, er1, r);
const int lo = k - __shfl_sync(FULL, sq - (mine ? i1 : 0), r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 1;
} else {
const int k2 = k - t1, sq = sp >> 16;
const int r = __popc(__ballot_sync(FULL, sq <= k2));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = k2 - __shfl_sync(FULL, sq - (mine ? i2 : 0), r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 2;
}
}
constexpr int WGCH2 = 2 * CHUNK;
#ifndef MBG_REGP
#define MBG_REGP 64
#endif
#ifndef MBG_REGC
#define MBG_REGC 96
#endif
constexpr int REGP = MBG_REGP, REGC = MBG_REGC;
constexpr int WGU = MBG_WGU;
static_assert((96 - REGP) * 128 >= (REGC - 96) * 512, "register split");
constexpr int WGCH = 2304;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint32_t mbar_try_l(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
if (!mbar_try_l(bar, parity)) { const long long t0 = clock64(); while (!mbar_try_l(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); } }
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_add_u32(unsigned* p, unsigned v) {
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
uint2 v; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr)); return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint4& a, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<24>(float (&d)[12], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<48>(float (&d)[24], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}

template <int N> __device__ __forceinline__ void wgmma_x(float (&d)[N / 2], const uint4& a, uint64_t db) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ (uint32_t)db) & 0x00800000u);
#else
wgmma_rs<N>(d, a, db);
#endif
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
struct Params {
const uint8_t* w13; const uint8_t* w2;
const uint8_t* w13w; const uint8_t* w2w;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* tw; const float* postw; __nv_bfloat16* out;
int fused;
int T;
int halfw2;
int fine;
int nmax2;
int hotmin;
int fewx;
int ilv;
int mix;
int tailh;
int tailq;
unsigned long long* dbg;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) {
dst[(size_t)tok * 4096] = __float2bfloat16_rn(gs * a[4 * j]);
dst[(size_t)tok * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 2]);
}
if (tok + 1 < n) {
dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(gs * a[4 * j + 1]);
dst[(size_t)(tok + 1) * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 3]);
}
}
}
}
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
mma_k64<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
__device__ __forceinline__ uint4 dqraw_cp(uint32_t w) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma16816z(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float scf_cp(uint32_t x, uint32_t orc) {
uint32_t r; asm("lop3.b32 %0, %1, 0x0FF00000, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(orc)); return __uint_as_float(r);
}
template <int TP>
__device__ __forceinline__ void mma_k64_cp(float (&acc0)[4], float (&acc1)[4], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xa0, uint32_t xa1, uint32_t orc) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
float d0[4], d1[4];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint4 bh = ld_sh_u4(h ? xa1 : xa0);
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dqraw_cp(w0[s]), A1 = dqraw_cp(w1[s]);
const uint32_t b0 = u ? bh.z : bh.x, b1 = u ? bh.w : bh.y;
if (s == 0) { mma16816z(d0, A0, b0, b1); mma16816z(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
const float s00 = scf_cp(c << 20, orc), s08 = scf_cp(c << 4, orc), s10 = scf_cp(c << 12, orc), s18 = scf_cp(c >> 4, orc);
acc0[0] = fmaf(s00, d0[0], acc0[0]); acc0[2] = fmaf(s08, d0[2], acc0[2]);
acc1[0] = fmaf(s10, d1[0], acc1[0]); acc1[2] = fmaf(s18, d1[2], acc1[2]);
if (TP == 2) {
acc0[1] = fmaf(s00, d0[1], acc0[1]); acc0[3] = fmaf(s08, d0[3], acc0[3]);
acc1[1] = fmaf(s10, d1[1], acc1[1]); acc1[3] = fmaf(s18, d1[3], acc1[3]);
}
}
__device__ __forceinline__ void epilogue_cp(const Params& p, int phase, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[4], const float (&acc1)[4], float gs) {
const int g = lane >> 2, t = lane & 3;
if (t != 0) return;
if (phase == 1) {
const float gsu = gs * 4294967296.f;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
dst[0] = __float2bfloat16_rn(silu_mul(gs * a[0], gsu * a[2]));
if (n > 1) dst[4096] = __float2bfloat16_rn(silu_mul(gs * a[1], gsu * a[3]));
}
} else {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
dst[0] = __float2bfloat16_rn(gs * a[0]);
dst[8] = __float2bfloat16_rn(gs * a[2]);
if (n > 1) {
dst[4096] = __float2bfloat16_rn(gs * a[1]);
dst[4096 + 8] = __float2bfloat16_rn(gs * a[3]);
}
}
}
}
template <int TP>
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
const uint32_t orc = rec[0] == 1 ? 0x70000000u : 0x60000000u;
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
uint32_t lid_; asm volatile("mov.u32 %0, %%laneid;" : "=r"(lid_));
const int g = (int)lid_ >> 2, t = (int)lid_ & 3;
const bool bact = TP == 2 ? ((g >> 1) == t) : (g == 2 * t);
const int br = bact ? (TP == 2 ? (g & 1) : 0) : 7;
const uint32_t bo0 = (uint32_t)(br * 128 + (((2 * t) ^ br) << 4)), bo1 = (uint32_t)(br * 128 + (((2 * t + 1) ^ br) << 4));
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait(B_XF + 8 * rg.xs, rg.xph);
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
mma_k64_cp<TP>(acc0, acc1, qa0, qa1, ca, xb + bo0, xb + bo1, orc);
mma_k64_cp<TP>(acc0, acc1, qb0, qb1, cb, xb + xhalf + bo0, xb + xhalf + bo1, orc);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#pragma unroll
for (int f = 0; f < 4; ++f) {
if (TP == 1 && (f & 1)) continue;
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 1); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 1);
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 2); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 2);
}
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue_cp(p, rec[0], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
template <int N>
__device__ __forceinline__ void epilogue1(const Params& p, int phase, int mg, int slot0, int n, int mb, int wl, int lane,
const float (&a)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
const int col = (mg * 4 + mb) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
asm volatile("" ::: "memory");
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
} else {
const int o = (mg * 4 + mb) * 64 + wl * 16 + g;
__nv_bfloat16* dst = p.y + (size_t)slot0 * 4096 + o;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) {
dst[(size_t)tok * 4096] = __float2bfloat16_rn(gs * a[4 * j]);
dst[(size_t)tok * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 2]);
}
if (tok + 1 < n) {
dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(gs * a[4 * j + 1]);
dst[(size_t)(tok + 1) * 4096 + 8] = __float2bfloat16_rn(gs * a[4 * j + 3]);
}
}
}
}
// dcu lean wide loop (bitwise: same LDS / dq / wgmma / barrier sequence): (a) x descriptor once per item, + offset >> 4
// per k64 (exact: smem window < 2^18, offsets % 16 == 0); (b) j unrolled, x wait at the stage top / x arrive at the stage
// end (kx0 even: a stage's k64 pair shares one x slot)
template <int N, int SG>
__device__ __forceinline__ void run_wg2(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
static_assert(KX >= 2 && (KX & (KX - 1)) == 0, "lean: a stage's k64 pair must share one x slot");
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint64_t dx0 = desc_sw128(sbase + OFF_X);
#pragma unroll 1
for (int st = 0; st < KBN / 2; ++st) {
const int kx0 = KX == 2 ? 0 : ((2 * st) & (KX - 1));
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (kx0 == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
const uint64_t dst = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx0 * (N * 8));
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint2 c0 = ld_sh_u2(sofs + wo), c1 = ld_sh_u2(sofs + wo + CHUNK);
const uint64_t d = dst + (uint32_t)(j * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
const uint32_t cw0[2] = {c0.x, c0.y}, cw1[2] = {c1.x, c1.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
const uint32_t r1 = (sl & 1) ? lop3_or_and(cw1[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw1[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<N>(acc0, A0[u], d + 2 * (s0 + u)); wgmma_x<N>(acc1, A1[u], d + 2 * (s0 + u));
}
wg_commit(); wg_wait<0>();
}
}
if (kx0 == KX - 2) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], 2 * rec[2], rec[3], rec[4], mb, wl, lane, acc0, gs);
epilogue1<N>(p, rec[0], 2 * rec[2] + 1, rec[3], rec[4], mb, wl, lane, acc1, gs);
}
template <int N, int SG>
__device__ __forceinline__ void run_wg1(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint64_t dx0 = desc_sw128(sbase + OFF_X);
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kx = KX <= 4 ? (j & (KX - 1)) : ((4 * st + j) & (KX - 1));
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<N>(acc, A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int N, int SGP>
__device__ __forceinline__ void run_wg1p(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int KX = kx_of(N);
constexpr int GPJ = 4 / SGP;
constexpr int NG = 4 * GPJ;
static_assert(KX == 1 || KX == 2, "pg: x slot spans 1 or 2 k64 chunks");
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int mb = cwi >> 2, wl = cwi & 3, g = lane >> 2;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
uint32_t wofs, sofs;
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8)));
const uint32_t xbase = sbase + OFF_X;
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
uint4 A[2][SGP];
uint32_t w0[4], cw0[2];
uint64_t d = 0;
bool relp = false;
int rel = 0, relg = 0;
#pragma unroll
for (int gi = 0; gi < NG; ++gi) {
const int j = gi / GPJ, s0 = (gi % GPJ) * SGP;
const int kx = j & (KX - 1);
if (s0 == 0) {
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; cw0[0] = c0.x; cw0[1] = c0.y;
d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
}
if (gi >= 2) {
wg_wait<1>();
if (relp && gi >= relg) {
if (lane == 0) mbar_arrive(B_XE + 8 * rel);
relp = false;
}
}
#pragma unroll
for (int u = 0; u < SGP; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A[gi & 1][u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SGP; ++u) wgmma_x<N>(acc, A[gi & 1][u], d + 2 * (s0 + u));
wg_commit();
if (s0 + SGP == 4 && kx == KX - 1) {
rel = rg.xs; relg = gi + 2; relp = true;
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
wg_wait<0>();
if (relp && lane == 0) mbar_arrive(B_XE + 8 * rel);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue1<N>(p, rec[0], rec[2], rec[3], rec[4], mb, wl, lane, acc, gs);
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void tg_copy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
tg_copy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_t(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
#if !(MBG_MODE & 4)
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#endif
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

// column-packed items (n <= 2): rows j0 < n copied exactly like gather_t<8>; row 7 zero-filled (src-size 0) = the B
// source of inactive column-packed lanes
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
const bool cpy = j0 < n, zf = j0 == 7;
const int jj = cpy ? j0 : 0;
const __nv_bfloat16* rp = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
const uint32_t sz = cpy ? 16u : 0u;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += 16) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
if (cpy || zf) {
const uint32_t d = sbase + OFF_X + xs * XSLOT + sw;
#pragma unroll
for (int k = 0; k < 16; ++k)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d + k * 1024), "l"(rp + k * 64), "r"(sz) : "memory");
}
rp += 16 * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}

template <int I>
__device__ __forceinline__ void hot128_copy(uint32_t dst, uint64_t base, const uint32_t (&offs)[16], int j0, int n) {
if constexpr (I < 16) {
asm volatile("{\n.reg .pred valid;\n.reg .u64 ptr;\n.reg .u32 zsz;\nsetp.lt.s32 valid, %3, %4;\nselp.u32 zsz, 16, 0, valid;\ncvt.u64.u32 ptr, %2;\nadd.u64 ptr, ptr, %1;\ncp.async.cg.shared.global [%0+%5], [ptr], 16, zsz;\n}\n"
 :: "r"(dst), "l"(base), "r"(offs[I]), "r"(j0 + 8 * I), "r"(n), "n"(I * 8 * 128) : "memory");
hot128_copy<I+1>(dst,base,offs,j0,n);
}
}
__device__ __forceinline__ void gather128(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
uint32_t offs[16];
#pragma unroll
for(int i=0;i<16;++i) {
const int j=j0+8*i, jj=j<n?j:0;
offs[i]=(uint32_t)(ph==1?toks[slot0+jj]:slot0+jj)*8192u;
}
uint64_t base=(uint64_t)(ph==1?p.xm:p.act)+(uint64_t)c*16;
const uint32_t sw=(uint32_t)(j0*128+((c^j0)<<4));
#pragma unroll 1
for(int kb=0;kb<KBN;++kb) {
mbar_wait(B_XE+8*xs,xph^1);
hot128_copy<0>(sbase+OFF_X+xs*XSLOT+sw,base,offs,j0,n);
base+=128;
cp_async_mbar_arrive(B_XF+8*xs);
if(++xs==XST) {xs=0;xph^=1;}
}
}

__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
int* order1 = cnt + 336;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL7
unsigned long long* tl7 = p.dbg ? p.dbg + 132 * 128 + 512 + (size_t)blockIdx.x * 32 : nullptr;
if (tid == 0 && tl7) tl7[0] = gtimer();
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); mbar_init(B_IE + 8 * (IR + i), 1); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
float gsv = 0.f;
if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
#if MBG_EPOCH
const unsigned epo = tid == 0 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;
#endif
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
if (tid >= 64 && tid < 128) reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[tid - 64] = gsv;
#if MBG_EPOCH
if (tid == 0) {
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
#endif
__syncthreads();
#if MBG_EPOCH
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
#endif
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
const unsigned FULL = 0xffffffffu;
int* pst = reinterpret_cast<int*>(sm + OFF_PST);
if (warp == 0) {
int c, offe, nt, tc, nt2, tc2, er, er1, ntr, ntr2, i1, s1 = 0, s2 = 0, r2 = 0, i2 = 0;
#if MBG_TL5
long long k0 = clock64();
#endif
c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
{
const int E = __popc(__ballot_sync(FULL, c > 0));
int pos1 = rank;
if (p.ilv && rank < E) pos1 = rank < (E + 1) / 2 ? 2 * rank : 2 * (E - 1 - rank) + 1;
order1[pos1] = lane;
}
const int hm = __popc(__ballot_sync(FULL, c > 0)) <= p.fewx ? max(p.hotmin, 16) : p.hotmin;
cnt[368] = hm;
const bool hot = c > hm;
nt = hot ? (wide128(c) ? (c + 127) / 128 : (half64(c) ? (c + 63) / 64 : (c + NW - 1) / NW)) : (c + NMAX - 1) / NMAX;
tc = wide128(c) ? 128 : (nt <= 1 ? c : (c + nt - 1) / nt);
ntile[lane] = nt;
tch[lane] = tc;
nt2 = hot ? nt : (c + p.nmax2 - 1) / p.nmax2;
tc2 = wide128(c) ? 128 : (nt2 <= 1 ? c : (c + nt2 - 1) / nt2);
{
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
cm[lane] = 128 * nt2;
cm[32 + lane] = 0;
}
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
er = order[lane];
er1 = order1[lane];
ntr = __shfl_sync(FULL, nt, er1);
ntr2 = __shfl_sync(FULL, nt2, er);
const int tcr2 = __shfl_sync(FULL, tc2, er);
const bool hotr = __shfl_sync(FULL, c, er) > hm;
#if MBG_TL5
long long k3 = clock64();
#endif
const int c1r = __shfl_sync(FULL, c, er1), cr = __shfl_sync(FULL, c, er);
const bool hot1r = c1r > hm;
i1 = (hot1r && !half64(c1r) ? 16 : 32) * ntr;
{
const int Ea = __popc(__ballot_sync(FULL, c > 0));
if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - p.tailq) ? 2 : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - p.tailq - p.tailh) ? 1 : 0);
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
const int sp = (i2 << 16) | i1;
const bool hq = p.mix && hotr;
s1 = hq ? sp : 0; s2 = hq ? 0 : sp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int y1 = __shfl_up_sync(FULL, s1, d), y2 = __shfl_up_sync(FULL, s2, d);
if (lane >= d) { s1 += y1; s2 += y2; }
}
}
{
int* q = pst + lane;
q[0] = c; q[32] = offe; q[64] = nt; q[96] = tc; q[128] = nt2; q[160] = tc2; q[192] = er; q[224] = ntr;
q[256] = ntr2; q[288] = i1; q[320] = s1; q[352] = s2; q[384] = r2; q[416] = i2; q[448] = er1;
q[512] = (p.mix && hotr) ? 1 : 0;
}
{
const int cur = (int)blockIdx.x;
int ph, e, mg, tt, rl, uoff;
decode_mix(cur, s1, s2, i1, i2, p.mix && hotr, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
const bool wide = ce > hm;
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? 8 : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF);
}
int pre = 0;
if (ph) {
const bool hot = ce > hm, h64 = hot && half64(ce);
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
pre = min(WST, NST);
#if !(MBG_MODE & 8)
if (lane == 0) {
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? p.w13w + ((size_t)e * 16 + gw) * KBN * WGCH2 : p.w2w + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK : p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK);
const uint64_t polw = nte2 > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pre; ++st) {
mbar_expect_tx(B_WF + 8 * st, WBYTES);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * st, polw);
} else if (rl == 0) {
bulk_g2s(sbase + OFF_W + st * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * st, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * st, polw);
}
}
}
#else
pre = 0;
#endif
}
pst[480 + lane] = pre;
}
__syncwarp();
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
} else {
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); }
if (f < f1) {
reinterpret_cast<int16_t*>(sm + OFF_SLOT)[f] = (int16_t)slot;
if (blockIdx.x == 0) p.slot_of[f] = slot;
}
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
}
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGP));
if (warp == 0) {
const int* q = pst + lane;
const int c = q[0], offe = q[32], nt = q[64], tc = q[96], nt2 = q[128], tc2 = q[160], er = q[192], ntr = q[224];
const int ntr2 = q[256], i1 = q[288], s1 = q[320], s2 = q[352], r2 = q[384], i2 = q[416], er1 = q[448];
const bool hq = q[512] != 0;
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
const int pre0 = q[480];
int ws = pre0 == WST ? 0 : pre0; uint32_t wph = pre0 == WST ? 1u : 0u;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(MBG_CTL, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph, e, mg, tt, rl, uoff;
decode_mix(cur, s1, s2, i1, i2, hq, er, er1, ntr, ntr2, r2, lane, ph, e, mg, tt, rl, uoff);
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
int* rec = items + sl * IRW;
if (it) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool wide = ce > *reinterpret_cast<volatile int*>(cnt + 368);
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? 8 : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const int* rec = items + sl * IRW;
{
const bool hot = rec[5] >= 3;
const bool h64 = rec[5] >= 7;
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? p.w13w + ((size_t)e * 16 + gw) * KBN * WGCH2 : p.w2w + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK : p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK);
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TL3
if (p.dbg && it < 30) reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4)[4] = (uint32_t)(gtimer() - tentry);
#endif
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
#if !(MBG_MODE & 8)
if (!h64 && rl == 0) {
int st = it == 0 ? pre0 : 0;
const uint8_t* sp = src + (size_t)st * WBYTES;
for (; st < NST && ws != 0; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * s, WBYTES); bulk_g2s(sbase + OFF_W + s * WBYTES, sp + (size_t)s * WBYTES, WBYTES, B_WF + 8 * s, polw); }
__syncwarp();
}
sp += (size_t)WST * WBYTES;
wph ^= 1;
}
for (; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else
#endif
if (lane == 0)
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
#if MBG_MODE & 8
mbar_arrive(B_WF + 8 * ws); (void)src; (void)polw;
#else
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,
CHUNK, B_WF + 8 * ws, polw);
} else if (rl == 0) {
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * ws, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
#endif
if (++ws == WST) { ws = 0; wph ^= 1; }
}
ws = __shfl_sync(FULL, ws, 0); wph = __shfl_sync(FULL, wph, 0);
}
}
__syncwarp();
if (!ph) break;
}
} else if (warp == CWARP) {
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], units = (items[sl * IRW + 7] >> 8) & 255;
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(MBG_CTL + (ph == 1 ? 2 : CW2) + e), "r"((unsigned)units) : "memory");
#if MBG_TL7
if (tl7) { if (ph == 2) tl7[2] = gtimer(); else tl7[1] = gtimer(); }
#endif
}
}
named_sync(5, NCW * 32 + 32);
} else {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
const unsigned* cw13 = MBG_CTL + 2 + e;
while (ld_acquire(cw13) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
(void)KX; (void)np;
switch (rec[5]) {
case 0: if (n <= 2) gather_cp(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph);
else gather_t<8>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 1: case 3: gather_t<16>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 2: case 4: gather_t<24>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 5: gather_t<32>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 6: gather_t<48>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 7: gather_t<64>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
default: gather128(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
uint32_t sbi;
asm volatile("mov.u32 %0, %1;" : "=r"(sbi) : "r"(sbase));
switch (rec[5]) {
case 0: if (rec[4] == 1) run_item_cp<1>(p, rec, rg, sbi, bar, cwi, lane);
else if (rec[4] == 2) run_item_cp<2>(p, rec, rg, sbi, bar, cwi, lane);
else run_item<8>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 2: run_item<24>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 3: run_wg2<16, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 4: run_wg2<24, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 5: run_wg2<32, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 6: run_wg2<48, MBG_SG2>(p, rec, rg, sbi, bar, cwi, lane); break;
case 7: run_wg1p<64, 2>(p, rec, rg, sbi, bar, cwi, lane); break;
default: run_wg1<128, 1>(p, rec, rg, sbi, bar, cwi, lane); break;
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_TL7
if (tl7 && tid == 128) tl7[3] = gtimer();
#endif
if (p.fused) {
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
int* need2 = cm; int* done = cm + 32; int* tcl = cm + 64;
float* red = reinterpret_cast<float*>(cm + 68);
[[maybe_unused]] float* twv = reinterpret_cast<float*>(cm + 196);
const int16_t* slot_s = reinterpret_cast<const int16_t*>(sm + OFF_SLOT);
const int ctid = tid - 128, cw = ctid >> 5, c0 = ctid * 8;
float pw[8];
{
const float4 a = *reinterpret_cast<const float4*>(p.postw + c0), b = *reinterpret_cast<const float4*>(p.postw + c0 + 4);
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
if (ctid == 0) *tcl = (int)atomicAdd(MBG_CTL + CTOK, 1u);
named_sync(6, NCW * 32);
int t = *tcl;
#if MBG_TL7
int kt7 = 0;
#endif
while (t < T) {
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) { tl7[8 + 4 * kt7] = gtimer(); tl7[8 + 4 * kt7 + 3] = (unsigned long long)t; }
#endif
named_sync(6, NCW * 32);
unsigned nxt = 0u;
#if MBG_CLAIM == 0
constexpr bool ahead = true;
#elif MBG_CLAIM == 1
constexpr bool ahead = false;
#else
const bool ahead = t + (int)gridDim.x < T;
#endif
if (ctid == 0 && ahead) *tcl = (int)atomicAdd(MBG_CTL + CTOK, 1u);
if (ctid < 8) {
#if MBG_TWH
const float w = ld_cg_f32(p.tw + t * 8 + ctid);
#endif
const int e = loc[t * 8 + ctid];
if (e < 32 && !done[e]) {
const long long t0 = clock64();
const unsigned* cw2 = MBG_CTL + CW2 + e;
while (ld_acquire(cw2) < (unsigned)need2[e]) {
__nanosleep(128);
if (clock64() - t0 > (1ll << 31)) __trap();
}
done[e] = 1;
}
#if MBG_TWH
twv[ctid] = w;
#endif
}
named_sync(6, NCW * 32);
if (!ahead && ctid == 0) nxt = atomicAdd(MBG_CTL + CTOK, 1u);
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 1] = gtimer();
#endif
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int sk = slot_s[t * 8 + k];
u[k] = sk >= 0 ? ld_cg_u4(p.y + (size_t)sk * 4096 + c0) : make_uint4(0, 0, 0, 0);
}
float ss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i], v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1];
a += v0 * v0 + v1 * v1;
}
ss[k] = a;
}
#pragma unroll
for (int dd = 16; dd; dd >>= 1)
#pragma unroll
for (int k = 0; k < 8; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], dd);
if (lane < 8) {
float v = ss[0];
#pragma unroll
for (int k = 1; k < 8; ++k) v = lane == k ? ss[k] : v;
if (!ahead && ctid == 0) *tcl = (int)nxt;
red[cw * 8 + lane] = v;
}
named_sync(6, NCW * 32);
if (ctid < 8) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < NCW; ++i) tot += red[i * 8 + ctid];
#if MBG_TWH
red[ctid] = slot_s[t * 8 + ctid] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * twv[ctid] : 0.f;
#else
red[ctid] = slot_s[t * 8 + ctid] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * ld_cg_f32(p.tw + t * 8 + ctid) : 0.f;
#endif
}
named_sync(6, NCW * 32);
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = red[k];
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
acc[2 * i] += __uint_as_float(uu[i] << 16) * pw[2 * i] * r;
acc[2 * i + 1] += __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL7
if (tl7 && ctid == 0 && kt7 < 6) tl7[8 + 4 * kt7 + 2] = gtimer();
++kt7;
#endif
if (!ahead) {
named_sync(6, NCW * 32);
}
t = *tcl;
}
}
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
#if MBG_TL7
if (tl7 && tid == 128) tl7[4] = gtimer();
#endif
#if !MBG_EPOCH
if (tid == 128) {
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
#if MBG_TL7
if (tl7) tl7[5] = gtimer();
#endif
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) { p.ctrl[2 + e] = 0u; p.ctrl[CW2 + e] = 0u; }
p.ctrl[CTOK] = 0u;
p.ctrl[1] = 0u;
__threadfence();
#if MBG_TL7
if (tl7) tl7[6] = gtimer();
#endif
}
}
#endif
#endif
}
__global__ void __launch_bounds__(256) moe_combine(const __nv_bfloat16* y, const int* slot_of, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned long long* dbg) {
__shared__ float red[8][8];
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 16, wp = tid >> 5, ln = tid & 31;
float pw[16];
{
const float4* pp = reinterpret_cast<const float4*>(postw + c0);
#pragma unroll
for (int i = 0; i < 4; ++i) { const float4 v = pp[i]; pw[4 * i] = v.x; pw[4 * i + 1] = v.y; pw[4 * i + 2] = v.z; pw[4 * i + 3] = v.w; }
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 1] = gtimer();
#endif
int sl[8];
float w[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { sl[k] = ld_cg_s32(slot_of + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k); }
uint4 u[8][2];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (sl[k] >= 0) {
const __nv_bfloat16* src = y + (size_t)sl[k] * 4096 + c0;
u[k][0] = ld_cg_u4(src); u[k][1] = ld_cg_u4(src + 8);
} else {
u[k][0] = make_uint4(0, 0, 0, 0); u[k][1] = make_uint4(0, 0, 0, 0);
}
}
float ss[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
float a = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i], v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1];
a += v0 * v0 + v1 * v1;
}
ss[k] = a;
}
#pragma unroll
for (int d = 16; d; d >>= 1)
#pragma unroll
for (int k = 0; k < 8; ++k) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], d);
if (ln < 8) {
float v = ss[0];
#pragma unroll
for (int k = 1; k < 8; ++k) v = ln == k ? ss[k] : v;
red[wp][ln] = v;
}
__syncthreads();
float r[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
float tot = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) tot += red[i][k];
r[k] = sl[k] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
}
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const uint32_t uu[8] = {u[k][0].x, u[k][0].y, u[k][0].z, u[k][0].w, u[k][1].x, u[k][1].y, u[k][1].z, u[k][1].w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
acc[2 * i] += __uint_as_float(uu[i] << 16) * pw[2 * i] * r[k];
acc[2 * i + 1] += __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r[k];
}
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0);
dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
#if MBG_TL2
if (threadIdx.x == 0 && dbg) dbg[132 * 128 + blockIdx.x * 4 + 2] = gtimer();
#endif
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor gs13,
torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw,
torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl,
torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.w13w = w13w.data_ptr<uint8_t>(); p.w2w = w2w.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.tw = tw.data_ptr<float>(); p.postw = postw.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.fused = (flags & 1024) ? 0 : 1;
p.T = (int)xm.size(0);
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) ? 32 : 16) ? 1 : 0);
p.fine = 0;
p.nmax2 = (flags & 64) ? 16 : 24;
p.hotmin = (int)hotmin;
p.fewx = (flags & 4096) ? -1 : 16;
p.mix = p.T > MBG_MIXT ? 1 : 0;
p.tailh = (int)((flags >> 32) & 63);
p.tailq = (int)((flags >> 38) & 63);
p.ilv = p.mix ? 0 : ((flags & 512) ? 1 : 0);
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&cfg, moe_main, p);
if ((flags & 2) || p.fused) return;
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T); c2.blockDim = dim3(256); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&c2, moe_combine, (const __nv_bfloat16*)p.y, (const int*)p.slot_of, (const float*)tw.data_ptr<float>(),
(const float*)postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
MBG_TL2 ? p.dbg : (unsigned long long*)nullptr);
}
'''


_mc256_fb_module = None


def _mc256_fb_ext():
    global _mc256_fb_module
    if _mc256_fb_module is None:   # (TORCH_CUDA_ARCH_LIST is already 9.0a: set by the module loads earlier in prepare)
        _mc256_fb_module = load_inline(
            name="okc_mc256_fb_d35d1276b022beb4", cpp_sources=_mc256_cpp,
            cuda_sources=_S30_SG1_SRC, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _mc256_fb_module

# ---- fastprep (moe-lead2): build the five extensions concurrently; the original prepare() is unchanged ----
_fastprep_original_prepare = prepare


def prepare(weights):
    import threading as _fpth
    _fp_err = []

    def _fp_build(f):
        try:
            f()
        except Exception as e:  # noqa: BLE001  (the original prepare rebuilds it sequentially)
            _fp_err.append("%s: %s" % (type(e).__name__, str(e)[-200:]))

    _fp_th = [_fpth.Thread(target=_fp_build, args=(f,)) for f in (MS._load, MB._ext, MG._ext, MC._ext, _mc256_ext, _c6mg_build)]
    for t in _fp_th:
        t.start()
    for t in _fp_th:
        t.join()
    if _fp_err:
        print("fastprep: sequential fallback for", _fp_err)
    return _fastprep_original_prepare(weights)


# ====================================================================================================
# s25 fallback: s24's MB (moe_big_w4r) and MG (mg_udv) modules, used only when the codec prep failed in prepare.
# ====================================================================================================
_S24F_MB_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 4
#endif
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_CONS
#define MBG_CONS 0
#endif
#ifndef MBG_TKREL
#define MBG_TKREL 1
#endif
#ifndef MBG_EPF
#define MBG_EPF 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 8;
constexpr int XSLOT = 16384;
#ifndef MBG_XST
#define MBG_XST 2
#endif
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int NLOC = 32;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_FK = OFF_LOC + MAXR;
constexpr int OFF_CNTW = OFF_FK + MAXR * 2;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_BAR = OFF_ITEM + IR * IRW * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) { return 8 * (nb + 1); }
__host__ __device__ constexpr int kx_of(int np) { return np <= 8 ? 16 : (np <= 16 ? 8 : 4); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ int ld_sh_u16(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(addr)); return (int)v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma0f(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf_lo(uint32_t r) {
uint32_t d; asm("mul.lo.u32 %0, %1, 65536;" : "=r"(d) : "r"(r)); return __uint_as_float(d);
}
__device__ __forceinline__ float bf_hi(uint32_t r) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x3F800000u)); return __uint_as_float(d);
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t hm64(uint32_t a) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x5F805F80u)); return r;
}
__device__ __forceinline__ uint4 hmul64(uint4 v) { return make_uint4(hm64(v.x), hm64(v.y), hm64(v.z), hm64(v.w)); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void mma_k64f(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, const uint4 (&bhh)[2][N / 8]) {
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane);
struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs,
uint32_t fka, const float (&pw)[4]) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
float sq[N / 4];
#pragma unroll
for (int i = 0; i < N / 4; ++i) sq[i] = 0.f;
int fr[N / 4];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
fr[2 * j] = tok < n ? ld_sh_u16(fka + 2 * (slot0 + tok)) : 0;
fr[2 * j + 1] = tok + 1 < n ? ld_sh_u16(fka + 2 * (slot0 + tok + 1)) : 0;
}
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const float p0 = pw[2 * b], p1 = pw[2 * b + 1];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (tok + h < n) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
sq[2 * j + h] += f0 * f0 + f1 * f1;
}
}
}
}
#pragma unroll
for (int i = 0; i < N / 4; ++i) {
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 4);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 8);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 16);
}
if (g == 0) {
const int u = mg * 8 + cw * 4 + wl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) p.ssq[(size_t)fr[2 * j] * 128 + u] = sq[2 * j];
if (tok + 1 < n) p.ssq[(size_t)fr[2 * j + 1] * 128 + u] = sq[2 * j + 1];
}
}
}
}
#if MBG_CONS == 1
template <int N>
__device__ __forceinline__ void mma_k64_rev(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int h = 1 - hh;
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
const int u = 1 - uu, s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#endif
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
{
const int g = lane >> 2, t = lane & 3;
uint4 fa[2][N / 8], fb[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
fa[h][i] = ld_sh_u4(xb + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
fb[h][i] = ld_sh_u4(xb + xhalf + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
}
mma_k64f<N>(acc0, acc1, qa0, qa1, ca, fa);
mma_k64f<N>(acc0, acc1, qb0, qb1, cb, fb);
}
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}

__device__ __forceinline__ void mma_cp(float (&d0)[4], float (&d1)[4], const uint4 q0, const uint4 q1, const uint4 (&f)[2]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq_raw(w0[s]), A1 = dq_raw(w1[s]);
const uint32_t b0 = u ? f[h].z : f[h].x, b1 = u ? f[h].w : f[h].y;
if (s == 0) { mma0f(d0, A0, b0, b1); mma0f(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
}
__device__ __forceinline__ void cons_stage_cp(float (&ac)[8], uint4 (&fa)[2], uint4 (&fb)[2], uint32_t wb, uint32_t xb,
uint32_t xhalf, bool pa, bool pb, uint32_t bo0, uint32_t bo1, int lane) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
const uint32_t R0a = lop3_or_and(ca << 4, 0x50005000u), R1a = lop3_or_and(ca >> 4, 0x50005000u);
const uint32_t R0b = lop3_or_and(cb << 4, 0x50005000u), R1b = lop3_or_and(cb >> 4, 0x50005000u);
if (pa) { fa[0] = ld_sh_u4(xb + bo0); fa[1] = ld_sh_u4(xb + bo1); }
if (pb) { fb[0] = ld_sh_u4(xb + xhalf + bo0); fb[1] = ld_sh_u4(xb + xhalf + bo1); }
float da0[4], da1[4], db0[4], db1[4];
mma_cp(da0, da1, qa0, qa1, fa);
mma_cp(db0, db1, qb0, qb1, fb);
const float s0al = bf_lo(R0a), s0ah = bf_hi(R0a), s1al = bf_lo(R1a), s1ah = bf_hi(R1a);
const float s0bl = bf_lo(R0b), s0bh = bf_hi(R0b), s1bl = bf_lo(R1b), s1bh = bf_hi(R1b);
ac[0] = fmaf(s0bl, db0[0], fmaf(s0al, da0[0], ac[0]));
ac[1] = fmaf(s0bl, db0[1], fmaf(s0al, da0[1], ac[1]));
ac[2] = fmaf(s0bh, db0[2], fmaf(s0ah, da0[2], ac[2]));
ac[3] = fmaf(s0bh, db0[3], fmaf(s0ah, da0[3], ac[3]));
ac[4] = fmaf(s1bl, db1[0], fmaf(s1al, da1[0], ac[4]));
ac[5] = fmaf(s1bl, db1[1], fmaf(s1al, da1[1], ac[5]));
ac[6] = fmaf(s1bh, db1[2], fmaf(s1ah, da1[2], ac[6]));
ac[7] = fmaf(s1bh, db1[3], fmaf(s1ah, da1[3], ac[7]));
}
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
const int g = lane >> 2, t = lane & 3, tp = rec[4];
const bool pa = tp == 1 ? g == 2 * t : (g >> 1) == t;
const bool pb = tp == 1 ? g == 2 * t + 1 : (g >> 1) == t;
const int tau = tp == 1 ? 0 : (g & 1);
const uint32_t bo0 = (uint32_t)(tau * 128 + (((2 * t) ^ tau) << 4));
const uint32_t bo1 = (uint32_t)(tau * 128 + (((2 * t + 1) ^ tau) << 4));
float ac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) ac[i] = 0.f;
uint4 fa[2], fb[2];
#pragma unroll
for (int h = 0; h < 2; ++h) { fa[h] = make_uint4(0u, 0u, 0u, 0u); fb[h] = make_uint4(0u, 0u, 0u, 0u); }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(ac, fa, fb, wbase + rg.ws * WBYTES, xb, xhalf, pa, pb, bo0, bo1, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
float acc0[4], acc1[4];
acc0[0] = tp == 1 ? ac[0] + ac[1] : ac[0]; acc0[1] = ac[1];
acc0[2] = tp == 1 ? ac[2] + ac[3] : ac[2]; acc0[3] = ac[3];
acc1[0] = tp == 1 ? ac[4] + ac[5] : ac[4]; acc1[1] = ac[5];
acc1[2] = tp == 1 ? ac[6] + ac[7] : ac[6]; acc1[3] = ac[7];
#pragma unroll
for (int f = 0; f < 4; ++f) {
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 1); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 1);
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 2); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 2);
}
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
if (rec[0] == 1) {
const float gu = gs * 18446744073709551616.0f;
const int cw = ug >> 2, wl = ug & 3, n = rec[4];
if (t == 0) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (rec[2] * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)rec[3] * 4096 + col;
dst[0] = __float2bfloat16_rn(silu_mul(gs * a[0], gu * a[2]));
if (n > 1) dst[4096] = __float2bfloat16_rn(silu_mul(gs * a[1], gu * a[3]));
}
}
} else {
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}
}
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int slot0,
int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = 16, NP = 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* r0 = p.xm + (size_t)toks[slot0] * 4096 + c * 8;
const __nv_bfloat16* r1 = p.xm + (size_t)toks[slot0 + (n > 1 ? 1 : 0)] * 4096 + c * 8;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
uint4 v[4];
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) v[m] = ld_cg_u4((j ? r1 : r0) + (kb0 + kbl) * 64);
}
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) st_sh_u4(dst0 + (uint32_t)((kbl * NP + j) * 128 + ((c ^ j) << 4)), hmul64(v[m]));
}
mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
#if MBG_FCF
__device__ __forceinline__ void fused_combine(const Params& p, uint32_t sbase, int cwi, int lane, int tot2) {
const int NQ = p.T * 16, G = (int)gridDim.x, wi = cwi & 7;
const bool worker = cwi < 8;
const uint32_t rsm = sbase + OFF_XCH + (uint32_t)wi * 32;
const int q0 = wi * G + (int)blockIdx.x;
const int ls = ld_cg_s32(p.lstart);
float pw[8];
bool lok = false;
float twk = 0.f;
if (q0 < NQ) {
const int t = q0 >> 4;
if (worker) {
const int c0 = (q0 & 15) * 256 + lane * 8;
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
} else {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
}
#if MBG_TL2
if (p.dbg && worker && lane == 0 && q0 < NQ && (q0 & 15) == 0) p.dbg[132 * 128 + (q0 >> 4) * 4] = gtimer();
#endif
if (cwi == 0 && lane == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 34) < (unsigned)tot2) { __nanosleep(128); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(2, NCW * 32);
#pragma unroll 1
for (int base = 0; base < NQ; base += 8 * G) {
const int q = base + q0;
const bool has = q < NQ;
const int t = q >> 4, c0 = (q & 15) * 256 + lane * 8;
uint4 u[8];
if (worker) {
if (has) {
if (base) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const __nv_bfloat16* yr = p.y + (size_t)(t * 8) * 4096 + c0;
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ld_cg_u4(yr + k * 4096);
}
} else if (has) {
if (base) {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
const float* qp = p.ssq + (size_t)(t * 8 + (lane >> 2)) * 128 + (lane & 3) * 32;
uint4 qv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) qv[i] = ld_cg_u4(qp + 4 * i);
float qs = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i)
qs += (__uint_as_float(qv[i].x) + __uint_as_float(qv[i].y)) + (__uint_as_float(qv[i].z) + __uint_as_float(qv[i].w));
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
if ((lane & 3) == 0) st_sh_f32(rsm + (lane >> 2) * 4, lok ? rsqrtf(qs * (1.f / 4096.f) + 1e-8f) * twk : 0.f);
}
named_sync(2, NCW * 32);
if (worker && has) {
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = ld_sh_f32(rsm + k * 4);
const bool lk = r != 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
named_sync(2, NCW * 32);
}
}
#endif
__device__ __forceinline__ void bulk_pf(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __noinline__ void early_pf(const uint8_t* w13, const __nv_bfloat16* xm, int T, int epf, const int* cnt, int* scr,
int lane) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
scr[gt + __popc(eq & ((1u << lane) - 1u))] = lane;
__syncwarp();
const int er = scr[lane];
__syncwarp();
const int ntr = (__shfl_sync(FULL, c, er) + NMAX - 1) / NMAX;
int s = 32 * ntr;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, s, d); if (lane >= d) s += yv; }
const int cur = (int)blockIdx.x;
const int r = __popc(__ballot_sync(FULL, s <= cur));
const int rr = r < 32 ? r : 31;
const int e = __shfl_sync(FULL, er, rr), ntl = __shfl_sync(FULL, ntr, rr);
const int lo = cur - __shfl_sync(FULL, s - 32 * ntr, rr);
if (r < 32 && ntl > 0 && lane < (epf & 7)) {
const int mg = ntl == 1 ? lo : lo / ntl;
bulk_pf(w13 + ((size_t)e * 32 + mg) * KBN * CHUNK + (size_t)lane * WBYTES, WBYTES);
}
if ((epf & 8) && lane == 31 && cur < T) bulk_pf(xm + (size_t)cur * 4096, 8192);
}
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
#if MBG_TKREL
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
#else
__threadfence();
if (lane < n) atomicAdd(tokc + toks[slot0 + lane], (unsigned)u);
#endif
}
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
uint16_t* fkk = reinterpret_cast<uint16_t*>(sm + OFF_FK);
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
#if MBG_TLBW
if (tid >= 128 && tid < 128 + MBG_TLBW) {
const int G = (int)gridDim.x;
constexpr int P13 = (NLOC * 32 * KBN * CHUNK) >> 21, P2 = (NLOC * 16 * KBN * CHUNK) >> 21;
for (int pg = (int)blockIdx.x + G * (tid - 128); pg < P13 + P2; pg += G * MBG_TLBW) {
const uint8_t* a = pg < P13 ? p.w13 + ((size_t)pg << 21) : p.w2 + ((size_t)(pg - P13) << 21);
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
__syncthreads();
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
#if MBG_TL5
long long k0 = clock64();
#endif
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (c + nt - 1) / nt;
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (c + p.nmax2 - 1) / p.nmax2;
const int tc2 = nt2 <= 1 ? c : (c + nt2 - 1) / nt2;
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
#if MBG_TL5
long long k3 = clock64();
#endif
const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.head2) {
int f2 = 16 * ntr2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, f2, d); if (lane >= d) f2 += y2; }
int h2 = p.head2;
if (h2 < 0) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = m % g16;
h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0;
if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128);   // moe2 tail rule (pod sweep)
}
if (f2 <= __shfl_sync(FULL, f2, 31) - h2) r2 = 0;
}
i2 = (16 * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = (16 * ntr2) << r2;
s2 = i2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = 0; uint32_t wph = 0;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 1;
} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
const int r = __popc(__ballot_sync(FULL, s2 <= i2c));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = i2c - __shfl_sync(FULL, s2 - i2, r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = lo / ntl; tt = lo - mg * ntl; }
ph = 2;
}
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n; rec[5] = (n - 1) >> 3;
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
if (ph) {
const uint8_t* src = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK
: p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
#if MBG_TL3
if (p.dbg && it < 30) reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4)[4] = (uint32_t)(gtimer() - tentry);
#endif
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS;
for (int st = 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
#if MBG_MODE & 8
mbar_arrive(B_WF + 8 * ws); (void)src; (void)polw;
#else
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
if (rl == 0) {
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * ws, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
#endif
if (++ws == WST) { ws = 0; wph ^= 1; }
}
}
}
__syncwarp();
if (!ph) break;
}
return;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
#if MBG_EPF
if (p.epf) early_pf(p.w13, p.xm, p.T, p.epf, cnt, reinterpret_cast<int*>(sm + OFF_XCH), lane);
#endif
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, toks, slot0, nit, 8 >> rl, lane);
#if MBG_FCF
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(ph == 1 ? p.ctrl + 2 + e : p.ctrl + 34, ph == 1 ? (unsigned)(8 >> rl) : 1u); }
#else
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
#endif
}
named_sync(5, NCW * 32 + 32);
return;
}
if (warp < 4) {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 2 + e) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
if (ph == 1 && n <= 2) { gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); continue; }
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
#if !(MBG_MODE & 4)
int kbl = 0, j = j0;
while (j >= n && kbl < KX) { j -= n; ++kbl; }
while (kbl < KX) {
const __nv_bfloat16* row = ph == 1 ? p.xm + (size_t)toks[slot0 + j] * 4096 : p.act + (size_t)(slot0 + j) * 4096;
cp_async16(dst0 + (kbl * np + j) * 128 + ((c ^ (j & 7)) << 4), row + (kb0 + kbl) * 64 + c * 8);
j += NGT / 8;
while (j >= n && kbl < KX) { j -= n; ++kbl; }
}
#endif
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
switch (rec[5]) {
case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
#if MBG_FCF
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#else
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#endif
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_FCF
fused_combine(p, sbase, cwi, lane, base2[32]);
#endif
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const int ls = ld_cg_s32(lstart);
int id[8];
float w[8];
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k);
u[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
}
float qs;
{
const float* q = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const uint4 q0 = ld_cg_u4(q), q1 = ld_cg_u4(q + 4), q2 = ld_cg_u4(q + 8), q3 = ld_cg_u4(q + 12);
qs = ((__uint_as_float(q0.x) + __uint_as_float(q0.y)) + (__uint_as_float(q0.z) + __uint_as_float(q0.w))) +
((__uint_as_float(q1.x) + __uint_as_float(q1.y)) + (__uint_as_float(q1.z) + __uint_as_float(q1.w))) +
((__uint_as_float(q2.x) + __uint_as_float(q2.y)) + (__uint_as_float(q2.z) + __uint_as_float(q2.w))) +
((__uint_as_float(q3.x) + __uint_as_float(q3.y)) + (__uint_as_float(q3.z) + __uint_as_float(q3.w)));
}
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
if ((tid & 7) == 0) red[tid >> 3] = qs;
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const bool lk = ((id[k] - ls) & 255) < 32;
const float r = lk ? rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
__global__ void __launch_bounds__(128, 16) moe_combine_tk(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned* tokc, int T, unsigned long long* dbg) {
extern __shared__ __align__(16) float tk_sm[];
float* red = tk_sm;
float (*stw)[8] = reinterpret_cast<float (*)[8]>(tk_sm + 8);
unsigned* smask = reinterpret_cast<unsigned*>(tk_sm + 24);
unsigned* stg = reinterpret_cast<unsigned*>(tk_sm + 26);
int* ssel = reinterpret_cast<int*>(tk_sm + 28);
const int tid = threadIdx.x, NU = T * 8, G = (int)gridDim.x;
const int c0 = ((int)blockIdx.x & 7) * 512 + tid * 4;
#if MBG_TL2
if (tid == 0 && dbg) {
unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
dbg[132 * 128 + 4 * 300 + blockIdx.x] = gtimer(); dbg[132 * 128 + 4 * 300 + 128 + blockIdx.x] = sm;
}
#endif
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + c0));
if (tid < 32) {
const int ls = ld_cg_s32(lstart);
const int k = tid & 7, uk = (int)blockIdx.x + (tid >> 3) * G;
const bool val = tid < 16 && uk < NU;
const int id = val ? ld_cg_s32(ids + (uk >> 3) * 8 + k) : 0;
const bool lk = val && ((id - ls) & 255) < 32;
if (val) stw[tid >> 3][k] = ld_cg_f32(tw + (uk >> 3) * 8 + k);
const unsigned bm = __ballot_sync(0xffffffffu, lk);
if (tid == 0) {
smask[0] = bm & 0xFFu; smask[1] = (bm >> 8) & 0xFFu;
stg[0] = 128u * __popc(bm & 0xFFu); stg[1] = 128u * __popc(bm & 0xFF00u);
}
}
int pend = ((int)blockIdx.x < NU ? 1 : 0) | ((int)blockIdx.x + G < NU ? 2 : 0);
while (pend) {
if (tid == 0) {
const long long t0 = clock64();
int sel = -1;
const unsigned tg0 = stg[0], tg1 = stg[1];
for (;;) {
if ((pend & 1) && (tg0 == 0u || ld_acquire(tokc + ((int)blockIdx.x >> 3)) >= tg0)) { sel = 0; break; }
if ((pend & 2) && (tg1 == 0u || ld_acquire(tokc + (((int)blockIdx.x + G) >> 3)) >= tg1)) { sel = 1; break; }
__nanosleep(32);
if (clock64() - t0 > (1ll << 31)) __trap();
}
*ssel = sel;
}
__syncthreads();
const int ks = *ssel;
pend &= ~(1 << ks);
const int t = ((int)blockIdx.x + ks * G) >> 3;
const unsigned lm = smask[ks];
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
unsigned old = 0u;
if (tid == 0) old = atomicAdd(tokc + 512 + t, 1u);
int kl[4];
{
unsigned m = lm;
#pragma unroll
for (int j = 0; j < 4; ++j) { kl[j] = m ? __ffs(m) - 1 : 8; m &= m - 1u; }
}
uint2 v[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
if (kl[j] < 8) v[j] = ld_cg_u2(y + (size_t)(t * 8 + kl[j]) * 4096 + c0);
{
const int k = tid >> 4, h = tid & 1;
float sa = 0.f, sb = 0.f;
if ((lm >> k) & 1u) {
const float* q = ssq + (size_t)(t * 8 + k) * 128 + ((tid >> 1) & 7) * 16 + h * 8;
const uint4 qa = ld_cg_u4(q), qb = ld_cg_u4(q + 4);
sa = (__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w));
sb = (__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w));
}
const float s2 = __shfl_down_sync(0xffffffffu, sa, 1), s3 = __shfl_down_sync(0xffffffffu, sb, 1);
float qs = ((sa + sb) + s2) + s3;
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
qs += __shfl_xor_sync(0xffffffffu, qs, 8);
if ((tid & 15) == 0) red[k] = qs;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (kl[j] < 8) {
const float r = rsqrtf(red[kl[j]] * (1.f / 4096.f) + 1e-8f) * stw[ks][kl[j]];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y & 0xFFFF0000u), pw.w), r));
}
}
for (unsigned m = __popc(lm) > 4 ? lm & ~((2u << kl[3]) - 1u) : 0u; m; m &= m - 1u) {
const int k = __ffs(m) - 1;
const uint2 w = ld_cg_u2(y + (size_t)(t * 8 + k) * 4096 + c0);
const float r = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * stw[ks][k];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(w.x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(w.y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), pw.w), r));
}
__nv_bfloat162 h0 = __floats2bfloat162_rn(a0, a1), h1 = __floats2bfloat162_rn(a2, a3);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + c0) =
make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
if (tid == 0 && old == 7u) { tokc[t] = 0u; tokc[512 + t] = 0u; }
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
__syncthreads();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
cudaFuncSetAttribute(moe_combine_tk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.postw = postw.data_ptr<float>(); p.ssq = ssq.data_ptr<float>();
p.tw = tw.data_ptr<float>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.T = (int)xm.size(0);
const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = 8;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
#if MBG_FCF
return;
#else
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
if (tk) {
c2.gridDim = dim3((unsigned)(p.T * 8 <= 128 ? p.T * 8 : 128)); c2.blockDim = dim3(128); c2.dynamicSmemBytes = 128;
c2.numAttrs = 1;
cudaLaunchKernelEx(&c2, moe_combine_tk, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), p.tokc, p.T, p.dbg);
return;
}
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr);
#endif
}
'''
_S24F_MG_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_MODE
#define MBG_MODE 0
#endif
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_TL5
#define MBG_TL5 0
#endif
#ifndef MBG_TL3
#define MBG_TL3 0
#endif
#ifndef MBG_WST
#define MBG_WST 4
#endif
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_CONS
#define MBG_CONS 0
#endif
#ifndef MBG_TKREL
#define MBG_TKREL 1
#endif
#ifndef MBG_EPF
#define MBG_EPF 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
namespace mbg {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MBG_NO90A 1
#else
#define MBG_NO90A 0
#endif
constexpr int KBN = 64;
constexpr int CHUNK = 9216;
constexpr int UNIT = 1152;
constexpr int WBYTES = 36864;
constexpr int WST = MBG_WST;
constexpr int NMAX = 16;
constexpr int XSLOT = 16384;
#ifndef MBG_XST
#define MBG_XST 2
#endif
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = 2304;
constexpr int NLOC = 32;
constexpr int OFF_X = 0;
constexpr int OFF_W = OFF_X + XST * XSLOT;
constexpr int OFF_XCH = OFF_W + WST * WBYTES;
constexpr int OFF_TOK = OFF_XCH + XCH;
constexpr int OFF_LOC = OFF_TOK + MAXR * 2;
constexpr int OFF_FK = OFF_LOC + MAXR;
constexpr int OFF_CNTW = OFF_FK + MAXR * 2;
constexpr int OFF_SCH = OFF_CNTW + NWARP * 32 * 4;
constexpr int OFF_ITEM = OFF_SCH + 2048;
constexpr int GSM_OFF = 1088;
constexpr int OFF_BAR = OFF_ITEM + IR * IRW * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) { return 8 * (nb + 1); }
__host__ __device__ constexpr int kx_of(int np) { return np <= 8 ? 16 : (np <= 16 ? 8 : 4); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
return ok;
}
__device__ __noinline__ void mbar_wait_slow(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_cg_s32(const int* p) {
int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ld_cg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
__device__ __forceinline__ int ld_sh_u16(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(addr)); return (int)v;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr)); return v;
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
uint32_t r;
asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
: "=r"(r) : "r"(a), "r"(s));
return r;
}
constexpr uint32_t MSK = 0x81C081C0u;
__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
#if MBG_MODE & 2
return make_uint4(w, w ^ R, w + R, w | R);
#else
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
#endif
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(p0, p1, p2, p3);
}
__device__ __forceinline__ void mma0f(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf_lo(uint32_t r) {
uint32_t d; asm("mul.lo.u32 %0, %1, 65536;" : "=r"(d) : "r"(r)); return __uint_as_float(d);
}
__device__ __forceinline__ float bf_hi(uint32_t r) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x3F800000u)); return __uint_as_float(d);
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t hm64(uint32_t a) {
uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(0x5F805F80u)); return r;
}
__device__ __forceinline__ uint4 hmul64(uint4 v) { return make_uint4(hm64(v.x), hm64(v.y), hm64(v.z), hm64(v.w)); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
#if MBG_MODE & 1
d[0] += __uint_as_float((a.x ^ a.y ^ a.z ^ a.w ^ b0 ^ b1) & 0x00800000u);
#else
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
uint4 bhh[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) bhh[h][i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane);
struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};
struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ float silu_mul(float g, float u) { return __fdividef(g, 1.f + __expf(-g)) * u; }
template <int N>
__device__ __forceinline__ void epilogue(const Params& p, int phase, int e, int mg, int slot0, int n, int cw, int wl,
int lane, const float (&acc0)[N / 2], const float (&acc1)[N / 2], float gs,
uint32_t fka, const float (&pw)[4]) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (mg * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
}
}
} else {
float sq[N / 4];
#pragma unroll
for (int i = 0; i < N / 4; ++i) sq[i] = 0.f;
int fr[N / 4];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
fr[2 * j] = tok < n ? ld_sh_u16(fka + 2 * (slot0 + tok)) : 0;
fr[2 * j + 1] = tok + 1 < n ? ld_sh_u16(fka + 2 * (slot0 + tok + 1)) : 0;
}
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int o = (mg * 4 + 2 * cw + b) * 64 + wl * 16 + g;
const float p0 = pw[2 * b], p1 = pw[2 * b + 1];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (tok + h < n) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
sq[2 * j + h] += f0 * f0 + f1 * f1;
}
}
}
}
#pragma unroll
for (int i = 0; i < N / 4; ++i) {
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 4);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 8);
sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 16);
}
if (g == 0) {
const int u = mg * 8 + cw * 4 + wl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tok = 8 * j + 2 * t;
if (tok < n) p.ssq[(size_t)fr[2 * j] * 128 + u] = sq[2 * j];
if (tok + 1 < n) p.ssq[(size_t)fr[2 * j + 1] * 128 + u] = sq[2 * j + 1];
}
}
}
}
#if MBG_CONS == 1
template <int N>
__device__ __forceinline__ void mma_k64_rev(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int h = 1 - hh;
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
const int u = 1 - uu, s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#endif
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
#if MBG_CONS == 1
mma_k64_rev<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
mma_k64_rev<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
#else
mma_k64<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
#endif
}
template <int N>
__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane, uint32_t* ts, unsigned long long t0) {
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
float acc0[N / 2], acc1[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
#if MBG_TL3
if (ts && xsl == 0 && j == 0) ts[1] = (uint32_t)(gtimer() - t0);
#endif
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
#if MBG_TL2
if (p.dbg && xsl == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 115]) p.dbg[(size_t)blockIdx.x * 128 + 115] = clock64();
#endif
}
#if MBG_TL2
if (p.dbg && xsl == 0 && j == 0 && cwi == 0 && lane == 0 && !p.dbg[(size_t)blockIdx.x * 128 + 119]) {
p.dbg[(size_t)blockIdx.x * 128 + 119] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 114] = clock64(); }
#endif
cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
#if MBG_TL3
if (ts) ts[2] = (uint32_t)(gtimer() - t0);
#endif
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
}
#if MBG_TL3
if (ts) ts[3] = (uint32_t)(gtimer() - t0);
#endif
#if MBG_MODE & 32
if (kg == 0 && acc0[0] == 1234.5f) {
#else
if (kg == 0) {
#endif
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}

__device__ __forceinline__ void mma_cp(float (&d0)[4], float (&d1)[4], const uint4 q0, const uint4 q1, const uint4 (&f)[2]) {
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq_raw(w0[s]), A1 = dq_raw(w1[s]);
const uint32_t b0 = u ? f[h].z : f[h].x, b1 = u ? f[h].w : f[h].y;
if (s == 0) { mma0f(d0, A0, b0, b1); mma0f(d1, A1, b0, b1); }
else { mma16816(d0, A0, b0, b1); mma16816(d1, A1, b0, b1); }
}
}
}
__device__ __forceinline__ void cons_stage_cp(float (&ac)[8], uint4 (&fa)[2], uint4 (&fb)[2], uint32_t wb, uint32_t xb,
uint32_t xhalf, bool pa, bool pb, uint32_t bo0, uint32_t bo1, int lane) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
const uint32_t R0a = lop3_or_and(ca << 4, 0x50005000u), R1a = lop3_or_and(ca >> 4, 0x50005000u);
const uint32_t R0b = lop3_or_and(cb << 4, 0x50005000u), R1b = lop3_or_and(cb >> 4, 0x50005000u);
if (pa) { fa[0] = ld_sh_u4(xb + bo0); fa[1] = ld_sh_u4(xb + bo1); }
if (pb) { fb[0] = ld_sh_u4(xb + xhalf + bo0); fb[1] = ld_sh_u4(xb + xhalf + bo1); }
float da0[4], da1[4], db0[4], db1[4];
mma_cp(da0, da1, qa0, qa1, fa);
mma_cp(db0, db1, qb0, qb1, fb);
const float s0al = bf_lo(R0a), s0ah = bf_hi(R0a), s1al = bf_lo(R1a), s1ah = bf_hi(R1a);
const float s0bl = bf_lo(R0b), s0bh = bf_hi(R0b), s1bl = bf_lo(R1b), s1bh = bf_hi(R1b);
ac[0] = fmaf(s0bl, db0[0], fmaf(s0al, da0[0], ac[0]));
ac[1] = fmaf(s0bl, db0[1], fmaf(s0al, da0[1], ac[1]));
ac[2] = fmaf(s0bh, db0[2], fmaf(s0ah, da0[2], ac[2]));
ac[3] = fmaf(s0bh, db0[3], fmaf(s0ah, da0[3], ac[3]));
ac[4] = fmaf(s1bl, db1[0], fmaf(s1al, da1[0], ac[4]));
ac[5] = fmaf(s1bl, db1[1], fmaf(s1al, da1[1], ac[5]));
ac[6] = fmaf(s1bh, db1[2], fmaf(s1ah, da1[2], ac[6]));
ac[7] = fmaf(s1bh, db1[3], fmaf(s1ah, da1[3], ac[7]));
}
__device__ __forceinline__ void run_item_cp(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
int cwi, int lane) {
constexpr int N = 8;
constexpr int KX = kx_of(N);
const int rl = rec[7] & 15;
const int U = 8 >> rl, NKG = 2 << rl, KPS = 4 << rl;
const int spx = KX >> (2 + rl);
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const int uo = cwi & (U - 1), kg = cwi >> (3 - rl);
float pw[4] = {0.f, 0.f, 0.f, 0.f};
if (rec[0] == 2 && kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo, cw = ug >> 2, wl = ug & 3, g = lane >> 2;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int o = (rec[2] * 4 + 2 * cw + b) * 64 + wl * 16 + g;
pw[2 * b] = __ldg(p.postw + o); pw[2 * b + 1] = __ldg(p.postw + o + 8);
}
}
const int g = lane >> 2, t = lane & 3, tp = rec[4];
const bool pa = tp == 1 ? g == 2 * t : (g >> 1) == t;
const bool pb = tp == 1 ? g == 2 * t + 1 : (g >> 1) == t;
const int tau = tp == 1 ? 0 : (g & 1);
const uint32_t bo0 = (uint32_t)(tau * 128 + (((2 * t) ^ tau) << 4));
const uint32_t bo1 = (uint32_t)(tau * 128 + (((2 * t + 1) ^ tau) << 4));
float ac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) ac[i] = 0.f;
uint4 fa[2], fb[2];
#pragma unroll
for (int h = 0; h < 2; ++h) { fa[h] = make_uint4(0u, 0u, 0u, 0u); fb[h] = make_uint4(0u, 0u, 0u, 0u); }
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(ac, fa, fb, wbase + rg.ws * WBYTES, xb, xhalf, pa, pb, bo0, bo1, lane);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
float acc0[4], acc1[4];
acc0[0] = tp == 1 ? ac[0] + ac[1] : ac[0]; acc0[1] = ac[1];
acc0[2] = tp == 1 ? ac[2] + ac[3] : ac[2]; acc0[3] = ac[3];
acc1[0] = tp == 1 ? ac[4] + ac[5] : ac[4]; acc1[1] = ac[5];
acc1[2] = tp == 1 ? ac[6] + ac[7] : ac[6]; acc1[3] = ac[7];
#pragma unroll
for (int f = 0; f < 4; ++f) {
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 1); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 1);
acc0[f] += __shfl_xor_sync(0xffffffffu, acc0[f], 2); acc1[f] += __shfl_xor_sync(0xffffffffu, acc1[f], 2);
}
const uint32_t xc = sbase + OFF_XCH;
if (kg > 0) {
const uint32_t a = xc + (uint32_t)(((kg - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { st_sh_f32(a + f * 128, acc0[f]); st_sh_f32(a + (N / 2 + f) * 128, acc1[f]); }
}
named_sync(2, NCW * 32);
if (kg == 0) {
#pragma unroll 1
for (int k = 1; k < NKG; ++k) {
const uint32_t a = xc + (uint32_t)(((k - 1) * U + uo) * N * 32 + lane) * 4;
#pragma unroll
for (int f = 0; f < N / 2; ++f) { acc0[f] += ld_sh_f32(a + f * 128); acc1[f] += ld_sh_f32(a + (N / 2 + f) * 128); }
}
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
if (rec[0] == 1) {
const float gu = gs * 18446744073709551616.0f;
const int cw = ug >> 2, wl = ug & 3, n = rec[4];
if (t == 0) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float* a = b ? acc1 : acc0;
const int col = (rec[2] * 4 + 2 * cw + b) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)rec[3] * 4096 + col;
dst[0] = __float2bfloat16_rn(silu_mul(gs * a[0], gu * a[2]));
if (n > 1) dst[4096] = __float2bfloat16_rn(silu_mul(gs * a[1], gu * a[3]));
}
}
} else {
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}
}
__device__ __forceinline__ void gather_cp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int slot0,
int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = 16, NP = 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* r0 = p.xm + (size_t)toks[slot0] * 4096 + c * 8;
const __nv_bfloat16* r1 = p.xm + (size_t)toks[slot0 + (n > 1 ? 1 : 0)] * 4096 + c * 8;
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT;
uint4 v[4];
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) v[m] = ld_cg_u4((j ? r1 : r0) + (kb0 + kbl) * 64);
}
#pragma unroll
for (int m = 0; m < 4; ++m) {
const int idx = j0 + 8 * m, kbl = n == 1 ? idx : (idx >> 1), j = n == 1 ? 0 : (idx & 1);
if (m < 2 * n) st_sh_u4(dst0 + (uint32_t)((kbl * NP + j) * 128 + ((c ^ j) << 4)), hmul64(v[m]));
}
mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
#if MBG_FCF
__device__ __forceinline__ void fused_combine(const Params& p, uint32_t sbase, int cwi, int lane, int tot2) {
const int NQ = p.T * 16, G = (int)gridDim.x, wi = cwi & 7;
const bool worker = cwi < 8;
const uint32_t rsm = sbase + OFF_XCH + (uint32_t)wi * 32;
const int q0 = wi * G + (int)blockIdx.x;
const int ls = ld_cg_s32(p.lstart);
float pw[8];
bool lok = false;
float twk = 0.f;
if (q0 < NQ) {
const int t = q0 >> 4;
if (worker) {
const int c0 = (q0 & 15) * 256 + lane * 8;
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
} else {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
}
#if MBG_TL2
if (p.dbg && worker && lane == 0 && q0 < NQ && (q0 & 15) == 0) p.dbg[132 * 128 + (q0 >> 4) * 4] = gtimer();
#endif
if (cwi == 0 && lane == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 34) < (unsigned)tot2) { __nanosleep(128); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(2, NCW * 32);
#pragma unroll 1
for (int base = 0; base < NQ; base += 8 * G) {
const int q = base + q0;
const bool has = q < NQ;
const int t = q >> 4, c0 = (q & 15) * 256 + lane * 8;
uint4 u[8];
if (worker) {
if (has) {
if (base) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + c0)), b = __ldg(reinterpret_cast<const float4*>(p.postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const __nv_bfloat16* yr = p.y + (size_t)(t * 8) * 4096 + c0;
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ld_cg_u4(yr + k * 4096);
}
} else if (has) {
if (base) {
lok = ((ld_cg_s32(p.ids + t * 8 + (lane >> 2)) - ls) & 255) < 32;
twk = ld_cg_f32(p.tw + t * 8 + (lane >> 2));
}
const float* qp = p.ssq + (size_t)(t * 8 + (lane >> 2)) * 128 + (lane & 3) * 32;
uint4 qv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) qv[i] = ld_cg_u4(qp + 4 * i);
float qs = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i)
qs += (__uint_as_float(qv[i].x) + __uint_as_float(qv[i].y)) + (__uint_as_float(qv[i].z) + __uint_as_float(qv[i].w));
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
if ((lane & 3) == 0) st_sh_f32(rsm + (lane >> 2) * 4, lok ? rsqrtf(qs * (1.f / 4096.f) + 1e-8f) * twk : 0.f);
}
named_sync(2, NCW * 32);
if (worker && has) {
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float r = ld_sh_f32(rsm + k * 4);
const bool lk = r != 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (p.dbg && lane == 0 && (q & 15) == 0) p.dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
named_sync(2, NCW * 32);
}
}
#endif
__device__ __forceinline__ void bulk_pf(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __noinline__ void early_pf(const uint8_t* w13, const __nv_bfloat16* xm, int T, int epf, const int* cnt, int* scr,
int lane) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
scr[gt + __popc(eq & ((1u << lane) - 1u))] = lane;
__syncwarp();
const int er = scr[lane];
__syncwarp();
const int ntr = (__shfl_sync(FULL, c, er) + NMAX - 1) / NMAX;
int s = 32 * ntr;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, s, d); if (lane >= d) s += yv; }
const int cur = (int)blockIdx.x;
const int r = __popc(__ballot_sync(FULL, s <= cur));
const int rr = r < 32 ? r : 31;
const int e = __shfl_sync(FULL, er, rr), ntl = __shfl_sync(FULL, ntr, rr);
const int lo = cur - __shfl_sync(FULL, s - 32 * ntr, rr);
if (r < 32 && ntl > 0 && lane < (epf & 7)) {
const int mg = ntl == 1 ? lo : lo / ntl;
bulk_pf(w13 + ((size_t)e * 32 + mg) * KBN * CHUNK + (size_t)lane * WBYTES, WBYTES);
}
if ((epf & 8) && lane == 31 && cur < T) bulk_pf(xm + (size_t)cur * 4096, 8192);
}
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
#if MBG_TKREL
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
#else
__threadfence();
if (lane < n) atomicAdd(tokc + toks[slot0 + lane], (unsigned)u);
#endif
}
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void gcopy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
gcopy<NP, KX, NR, K + 1>(d, s, a);
}
}
template <int NP>
__device__ __forceinline__ void gather_rp(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t bar, int ph,
int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
const uint32_t B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t dst0 = sbase + OFF_X + xs * XSLOT + sw;
gcopy<NP, KX, NR, 0>(dst0, rp, act);
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
__device__ __forceinline__ bool elect_one() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void mbar_wait_lean(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = ring >> 8;
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS;
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (int q = 0; q < NST / WST; ++q) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, WBYTES);
bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)s * WBYTES, WBYTES, B_WF + 8 * s, polw);
}
__syncwarp();
}
src += (size_t)WST * WBYTES;
wph ^= 1;
}
return (uint32_t)ws | (wph << 8);
}
for (int st = 0; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
if (rl == 0) bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * WBYTES, WBYTES, B_WF + 8 * ws, polw);
else for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
return (uint32_t)ws | (wph << 8);
}
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const uint32_t sbase = smem_u32(sm);
int* cnt = reinterpret_cast<int*>(sm + OFF_SCH);
int* off = cnt + 32;
int* order = off + 33;
int* ntile = order + 32;
int* tch = ntile + 32;
int* base1 = tch + 32;
int* base2 = base1 + 33;
int* rl2 = base2 + 33;
uint16_t* toks = reinterpret_cast<uint16_t*>(sm + OFF_TOK);
uint8_t* loc = sm + OFF_LOC;
uint16_t* fkk = reinterpret_cast<uint16_t*>(sm + OFF_FK);
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if MBG_TL3
const unsigned long long tentry = gtimer();
if (tid == 0 && p.dbg) p.dbg[(size_t)blockIdx.x * 128 + 127] = tentry;
#else
const unsigned long long tentry = 0;
#endif
if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 127] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 122] = clock64(); }
#endif
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
#if MBG_TLBW
if (tid >= 128 && tid < 128 + MBG_TLBW) {
const int G = (int)gridDim.x;
constexpr int P13 = (NLOC * 32 * KBN * CHUNK) >> 21, P2 = (NLOC * 16 * KBN * CHUNK) >> 21;
for (int pg = (int)blockIdx.x + G * (tid - 128); pg < P13 + P2; pg += G * MBG_TLBW) {
const uint8_t* a = pg < P13 ? p.w13 + ((size_t)pg << 21) : p.w2 + ((size_t)(pg - P13) << 21);
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 123] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 110] = clock64(); }
#endif
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int f = tid + i * THREADS;
if (f < NF) {
const int e = (v[i] - ls) & 255;
loc[f] = (uint8_t)(e < 32 ? e : 255);
if (e < 32) atomicAdd(&cnt[e], 1);
}
}
}
__syncthreads();
#if MBG_TL2
if (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }
#endif
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
#if MBG_TL5
long long k0 = clock64();
#endif
const int c = cnt[lane];
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
#if MBG_TL5
long long k1 = clock64();
#endif
int rank;
{
const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (int)((unsigned)(c + nt - 1) / (unsigned)nt);
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (int)((unsigned)(c + p.nmax2 - 1) / (unsigned)p.nmax2);
const int tc2 = nt2 <= 1 ? c : (int)((unsigned)(c + nt2 - 1) / (unsigned)nt2);
#if MBG_TL5
long long k2 = clock64();
#endif
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
#if MBG_TL5
long long k3 = clock64();
#endif
const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.head2) {
int f2 = 16 * ntr2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, f2, d); if (lane >= d) f2 += y2; }
int h2 = p.head2;
if (h2 < 0) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = (int)((unsigned)m % (unsigned)g16);
h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)
}
const int f2t = __shfl_sync(FULL, f2, 31);
if (f2 <= f2t - h2) r2 = 0;
if (p.head2 < 0 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters
}
i2 = (16 * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = (16 * ntr2) << r2;
s2 = i2;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
#if MBG_TL5
long long k4 = clock64();
if (lane == 0 && p.dbg) { long long* q = reinterpret_cast<long long*>(p.dbg) + (size_t)blockIdx.x * 128 + 100;
q[0] = k1 - k0; q[1] = k2 - k1; q[2] = k3 - k2; q[3] = k4 - k3; }
#endif
#if MBG_TL2
if (lane == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 125] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 112] = clock64(); }
#endif
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = 0; uint32_t wph = 0;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 1;
} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
const int r = __popc(__ballot_sync(FULL, s2 <= i2c));
e = __shfl_sync(FULL, er, r);
rl = __shfl_sync(FULL, r2, r);
int lo = i2c - __shfl_sync(FULL, s2 - i2, r);
const int ntl = __shfl_sync(FULL, ntr2, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
ph = 2;
}
const int ce = __shfl_sync(FULL, c, e), oe = __shfl_sync(FULL, offe, e);
const int tce = __shfl_sync(FULL, ph == 2 ? tc2 : tc, e), nte = __shfl_sync(FULL, nt, e);
const int nte2 = __shfl_sync(FULL, ph == 2 ? nt2 : nt, e);
if (lane == 0) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n; rec[5] = (n - 1) >> 3;
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
#if MBG_TL2
if (it == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 124] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 113] = clock64(); }
#endif
}
__syncwarp();
if (ph) {
const uint8_t* srcw = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK
: p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK;
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8));
ws = (int)(st2 & 0xff); wph = st2 >> 8;
}
__syncwarp();
if (!ph) break;
}
return;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
}
named_sync(3, (NWARP - 1) * 32);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
for (int fb = f0; fb < f1; fb += 32) {
const int f = fb + lane;
const int e = f < f1 ? loc[f] : 255;
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1u));
int slot = -1;
if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
#if MBG_EPF
if (p.epf) early_pf(p.w13, p.xm, p.T, p.epf, cnt, reinterpret_cast<int*>(sm + OFF_XCH), lane);
#endif
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, toks, slot0, nit, 8 >> rl, lane);
#if MBG_FCF
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(ph == 1 ? p.ctrl + 2 + e : p.ctrl + 34, ph == 1 ? (unsigned)(8 >> rl) : 1u); }
#else
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
#endif
}
named_sync(5, NCW * 32 + 32);
return;
}
if (warp < 4) {
const int xt = tid - 32;
const int c = xt & 7, j0 = xt >> 3;
int xs = 0; uint32_t xph = 0;
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
const int ph = rec[0];
if (!ph) break;
const int e = rec[1], slot0 = rec[3], n = rec[4], np = nvar(rec[5]), need = rec[6];
const int KX = kx_of(np);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (ph == 2) {
if (xt == 0) {
const long long t0 = clock64();
while (ld_acquire(p.ctrl + 2 + e) < (unsigned)need) { __nanosleep(64); if (clock64() - t0 > (1ll << 31)) __trap(); }
}
named_sync(1, NGT);
}
switch (rec[5]) {
case 0: if (ph == 1 && n <= 2) gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); else gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: __trap();
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
#if MBG_TL2
const unsigned long long tg0 = gtimer(), tc0 = clock64();
#endif
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
#if MBG_TL3
if (tid == 128 && p.dbg && it < 30) { ts = reinterpret_cast<uint32_t*>(p.dbg + (size_t)blockIdx.x * 128 + it * 4); ts[0] = (uint32_t)(gtimer() - tentry); }
#endif
switch (rec[5]) {
case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
#if MBG_TL2
if (tid == 128 && p.dbg && it < 40) {
unsigned long long* d = p.dbg + (size_t)blockIdx.x * 128 + it * 3;
d[0] = tg0; d[1] = gtimer();
d[2] = (unsigned long long)(rec[0] | (rec[5] << 4) | (rec[1] << 8) | (rec[2] << 16) | (rl << 24)) | ((clock64() - tc0) << 32);
}
#endif
#if MBG_FCF
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#else
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
#endif
#if MBG_TL3
if (ts) { ts[5] = (uint32_t)(gtimer() - tentry); ts[6] = (uint32_t)(rec[0] | (rec[5] << 4) | (rl << 8) | (rec[1] << 12) | (rec[2] << 20)); }
#endif
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
#if MBG_FCF
fused_combine(p, sbase, cwi, lane, base2[32]);
#endif
named_sync(5, NCW * 32 + 32);
#if MBG_TL2
if (tid == 128 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 121] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 120] = clock64(); }
#endif
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4] = gtimer();
#endif
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
const int ls = ld_cg_s32(lstart);
int id[8];
float w[8];
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k);
u[k] = ld_cg_u4(y + (size_t)(t * 8 + k) * 4096 + c0);
}
float qs;
{
const float* q = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const uint4 q0 = ld_cg_u4(q), q1 = ld_cg_u4(q + 4), q2 = ld_cg_u4(q + 8), q3 = ld_cg_u4(q + 12);
qs = ((__uint_as_float(q0.x) + __uint_as_float(q0.y)) + (__uint_as_float(q0.z) + __uint_as_float(q0.w))) +
((__uint_as_float(q1.x) + __uint_as_float(q1.y)) + (__uint_as_float(q1.z) + __uint_as_float(q1.w))) +
((__uint_as_float(q2.x) + __uint_as_float(q2.y)) + (__uint_as_float(q2.z) + __uint_as_float(q2.w))) +
((__uint_as_float(q3.x) + __uint_as_float(q3.y)) + (__uint_as_float(q3.z) + __uint_as_float(q3.w)));
}
qs += __shfl_xor_sync(0xffffffffu, qs, 1);
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
if ((tid & 7) == 0) red[tid >> 3] = qs;
__syncthreads();
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const bool lk = ((id[k] - ls) & 255) < 32;
const float r = lk ? rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k] : 0.f;
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __uint_as_float(uu[i] << 16) * pw[2 * i] * r, v1 = __uint_as_float(uu[i] & 0xFFFF0000u) * pw[2 * i + 1] * r;
acc[2 * i] += lk ? v0 : 0.f;
acc[2 * i + 1] += lk ? v1 : 0.f;
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
#if MBG_TL2
if (tid == 0 && dbg && (blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
}
__global__ void __launch_bounds__(128, 16) moe_combine_tk(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned* tokc, int T, unsigned long long* dbg) {
extern __shared__ __align__(16) float tk_sm[];
float* red = tk_sm;
float (*stw)[8] = reinterpret_cast<float (*)[8]>(tk_sm + 8);
unsigned* smask = reinterpret_cast<unsigned*>(tk_sm + 24);
unsigned* stg = reinterpret_cast<unsigned*>(tk_sm + 26);
int* ssel = reinterpret_cast<int*>(tk_sm + 28);
const int tid = threadIdx.x, NU = T * 8, G = (int)gridDim.x;
const int c0 = ((int)blockIdx.x & 7) * 512 + tid * 4;
#if MBG_TL2
if (tid == 0 && dbg) {
unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
dbg[132 * 128 + 4 * 300 + blockIdx.x] = gtimer(); dbg[132 * 128 + 4 * 300 + 128 + blockIdx.x] = sm;
}
#endif
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + c0));
if (tid < 32) {
const int ls = ld_cg_s32(lstart);
const int k = tid & 7, uk = (int)blockIdx.x + (tid >> 3) * G;
const bool val = tid < 16 && uk < NU;
const int id = val ? ld_cg_s32(ids + (uk >> 3) * 8 + k) : 0;
const bool lk = val && ((id - ls) & 255) < 32;
if (val) stw[tid >> 3][k] = ld_cg_f32(tw + (uk >> 3) * 8 + k);
const unsigned bm = __ballot_sync(0xffffffffu, lk);
if (tid == 0) {
smask[0] = bm & 0xFFu; smask[1] = (bm >> 8) & 0xFFu;
stg[0] = 128u * __popc(bm & 0xFFu); stg[1] = 128u * __popc(bm & 0xFF00u);
}
}
int pend = ((int)blockIdx.x < NU ? 1 : 0) | ((int)blockIdx.x + G < NU ? 2 : 0);
while (pend) {
if (tid == 0) {
const long long t0 = clock64();
int sel = -1;
const unsigned tg0 = stg[0], tg1 = stg[1];
for (;;) {
if ((pend & 1) && (tg0 == 0u || ld_acquire(tokc + ((int)blockIdx.x >> 3)) >= tg0)) { sel = 0; break; }
if ((pend & 2) && (tg1 == 0u || ld_acquire(tokc + (((int)blockIdx.x + G) >> 3)) >= tg1)) { sel = 1; break; }
__nanosleep(32);
if (clock64() - t0 > (1ll << 31)) __trap();
}
*ssel = sel;
}
__syncthreads();
const int ks = *ssel;
pend &= ~(1 << ks);
const int t = ((int)blockIdx.x + ks * G) >> 3;
const unsigned lm = smask[ks];
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 1] = gtimer();
#endif
unsigned old = 0u;
if (tid == 0) old = atomicAdd(tokc + 512 + t, 1u);
int kl[4];
{
unsigned m = lm;
#pragma unroll
for (int j = 0; j < 4; ++j) { kl[j] = m ? __ffs(m) - 1 : 8; m &= m - 1u; }
}
uint2 v[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
if (kl[j] < 8) v[j] = ld_cg_u2(y + (size_t)(t * 8 + kl[j]) * 4096 + c0);
{
const int k = tid >> 4, h = tid & 1;
float sa = 0.f, sb = 0.f;
if ((lm >> k) & 1u) {
const float* q = ssq + (size_t)(t * 8 + k) * 128 + ((tid >> 1) & 7) * 16 + h * 8;
const uint4 qa = ld_cg_u4(q), qb = ld_cg_u4(q + 4);
sa = (__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w));
sb = (__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w));
}
const float s2 = __shfl_down_sync(0xffffffffu, sa, 1), s3 = __shfl_down_sync(0xffffffffu, sb, 1);
float qs = ((sa + sb) + s2) + s3;
qs += __shfl_xor_sync(0xffffffffu, qs, 2);
qs += __shfl_xor_sync(0xffffffffu, qs, 4);
qs += __shfl_xor_sync(0xffffffffu, qs, 8);
if ((tid & 15) == 0) red[k] = qs;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (kl[j] < 8) {
const float r = rsqrtf(red[kl[j]] * (1.f / 4096.f) + 1e-8f) * stw[ks][kl[j]];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(v[j].x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(v[j].y & 0xFFFF0000u), pw.w), r));
}
}
for (unsigned m = __popc(lm) > 4 ? lm & ~((2u << kl[3]) - 1u) : 0u; m; m &= m - 1u) {
const int k = __ffs(m) - 1;
const uint2 w = ld_cg_u2(y + (size_t)(t * 8 + k) * 4096 + c0);
const float r = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * stw[ks][k];
a0 = __fadd_rn(a0, __fmul_rn(__fmul_rn(__uint_as_float(w.x << 16), pw.x), r));
a1 = __fadd_rn(a1, __fmul_rn(__fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), pw.y), r));
a2 = __fadd_rn(a2, __fmul_rn(__fmul_rn(__uint_as_float(w.y << 16), pw.z), r));
a3 = __fadd_rn(a3, __fmul_rn(__fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), pw.w), r));
}
__nv_bfloat162 h0 = __floats2bfloat162_rn(a0, a1), h1 = __floats2bfloat162_rn(a2, a3);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + c0) =
make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
if (tid == 0 && old == 7u) { tokc[t] = 0u; tokc[512 + t] = 0u; }
#if MBG_TL2
if (tid == 0 && dbg && ((int)blockIdx.x & 7) == 0) dbg[132 * 128 + t * 4 + 2] = gtimer();
#endif
__syncthreads();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
cudaFuncSetAttribute(moe_combine_tk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
g_attr = true;
}
Params p;
p.w13 = w13.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
p.xm = reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()); p.ids = ids.data_ptr<int>();
p.lstart = lstart.data_ptr<int>();
p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.slot_of = slot_of.data_ptr<int>(); p.ctrl = reinterpret_cast<unsigned*>(ctrl.data_ptr<int>());
p.postw = postw.data_ptr<float>(); p.ssq = ssq.data_ptr<float>();
p.tw = tw.data_ptr<float>(); p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.T = (int)xm.size(0);
const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = 16;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
#if MBG_FCF
return;
#else
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
if (tk) {
c2.gridDim = dim3((unsigned)(p.T * 8 <= 128 ? p.T * 8 : 128)); c2.blockDim = dim3(128); c2.dynamicSmemBytes = 128;
c2.numAttrs = 1;
cudaLaunchKernelEx(&c2, moe_combine_tk, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), p.tokc, p.T, p.dbg);
return;
}
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr);
#endif
}
'''
_S24F_CPP = ("void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
             "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
             "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
             "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
             "torch::Tensor ssq, torch::Tensor tokc);")
_S24F_MODS = {}


def _s24f_load(key, prefix, src):
    if key not in _S24F_MODS:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        h = hashlib.sha256((src + "0" + "").encode()).hexdigest()[:16]
        _S24F_MODS[key] = load_inline(
            name=prefix + h, cpp_sources=_S24F_CPP, cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _S24F_MODS[key]


def _s24f_mb_ext():
    return _s24f_load("mb", "okc_moe_big_w4r_", _S24F_MB_SRC)


def _s24f_mg_ext():
    return _s24f_load("mg", "okc_mc8_mg_udv_", _S24F_MG_SRC)


def _s24f_build():
    import threading
    th = [threading.Thread(target=f) for f in (_s24f_mb_ext, _s24f_mg_ext)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    _s24f_mb_ext()   # re-raise here if a threaded build failed
    _s24f_mg_ext()


# ---- r13 lane w1 B3: SG1 wide-path weights K-permuted inside each k64 chunk (lossless nibble permutation) so each
# thread's 4 k16 words share one 16-K scale block -> one scale register per chunk. SG1-only copies (w13b / w2b) for
# the N16..N64 wide buckets; SG1's N128 tiles and mc_ keep w13w / w2w.
def _w1b3_encode_wg(wq, sf, row_perm):
    R = wq.shape[0]
    codes, sb = _codes_scales(wq, sf, row_perm)
    MG = R // 256
    # codes[r, blk, i]: r = (a, b, c, d) = (wg, warp, row half, g); blk = (e, t) = (k64 chunk, block = thread t);
    # i = (s, h, l) = (k16 word, pair half, element): word s of thread t holds true k = 16 t + 4 s + 2 h + l
    C = codes.view(MG, 4, 4, 2, 8, 64, 4, 4, 2, 2)
    C = C.permute(0, 5, 1, 2, 4, 6, 7, 8, 3, 9).contiguous()
    C = C.view(MG, 64, 4, 4, 32, 4, 4, 2).to(torch.int64)
    words = _pack_words(C)
    fp4 = words.contiguous().view(MG, 64, 4, 512).view(torch.uint8)
    # scales: thread t's pair [s(row g, block t), s(row g + 8, block t)] adjacent: byte = b * 64 + d * 8 + t * 2 + c
    S = sb.view(MG, 4, 4, 2, 8, 64, 4)
    S = S.permute(0, 5, 1, 2, 4, 6, 3).contiguous().view(MG, 64, 4, 256)
    return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)


_w1b3_original_prepare = prepare


def prepare(weights):
    st = _w1b3_original_prepare(weights)
    mc = st["mc"]
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    perm13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
    w13b = torch.empty_like(mc["w13w"])
    w2b = torch.empty_like(mc["w2w"])
    for e in range(mc_NLOC):
        w13b[e] = _w1b3_encode_wg(weights["w13"][e], weights["w13_sf"][e], perm13).view(16, 2, 64, 9216).transpose(1, 2).reshape(16, 64, 2 * 9216)
        w2b[e] = _w1b3_encode_wg(weights["w2"][e], weights["w2_sf"][e], None).view(8, 2, 64, 9216).transpose(1, 2).reshape(8, 64, 2 * 9216)
    mc["w13b"], mc["w2b"] = w13b, w2b
    torch.cuda.synchronize()
    return st


# ====================================================================================================
# m14w c8: held-out (wide-scale) weights. When the 5.33-bit codec cannot encode the block scales, MB / MG / SG1-narrow
# run the CODEC kernels (dq6, single-copy stage layouts, fc, nmax8, tails, ...) on codec-layout stage blocks that carry
# s24's exact 8-bit E5M3 scale bytes (stage = 32 KiB fp4 + 4 KiB scales = _SSTR): lossless; only the scale decode
# differs (s24's OR template, 2^7 x the codec's: s24's gs13/gs2 for MB/MG, SG1 narrow epilogue factor / 2^7).
# ====================================================================================================
def _m14w_rep(src, reps):
    for old, new, cnt in reps:
        if src.count(old) != cnt:
            raise ValueError("m14w c8 source edit: %d x %r" % (src.count(old), old[:60]))
        src = src.replace(old, new)
    return src


_M14W_COMMON = [
    ("constexpr int SBLK = 35520;", "constexpr int SBLK = 36864;", 1),
    ("constexpr int CWS = 172;", "constexpr int CWS = 256;", 1),
    ("offy = cbo + 128u + 4u * (uint32_t)yj;", "offy = cbo + 128u + 4u * (uint32_t)lane;", 2),
]
_M14W_R0A = ("const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);",
             "const uint32_t R0a = lop3_or_and(cx << 4, 0x70007000u), R1a = lop3_or_and(cx >> 4, 0x70007000u);")
_M14W_R0B = "const uint32_t R0b = lop3_or_and(cyw << 4, 0x70007000u), R1b = lop3_or_and(cyw >> 4, 0x70007000u);"
_M14W_MBG = _M14W_COMMON + [
    _M14W_R0A + (1,),
    ("const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);", _M14W_R0B, 1),
    ("const uint32_t R0a = lop3_m6(cx >> 6, 0x58005800u), R1a = lop3_m6(cx << 4, 0x5A005A00u);",
     "const uint32_t R0a = lop3_or_and(cx << 4, 0x50005000u), R1a = lop3_or_and(cx >> 4, 0x50005000u);", 1),
    ("const uint32_t R0b = lop3_m6(cx >> 1, 0x5A005A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);",
     "const uint32_t R0b = lop3_or_and(cyw << 4, 0x50005000u), R1b = lop3_or_and(cyw >> 4, 0x50005000u);", 1),
]
_M14W_SG1 = _M14W_COMMON + [
    _M14W_R0A + (2,),
    ("const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cyc);", _M14W_R0B, 2),
    ("+ rec[1])) * 128.f;", "+ rec[1]));", 1),
    ("+ rec[1])) * 2.98023223876953125e-08f;", "+ rec[1])) * 2.3283064365386962890625e-10f;", 1),
]
_M14W_MODS = {}


def _m14w_load(key, prefix, base, reps, cpp):
    if key not in _M14W_MODS:   # (TORCH_CUDA_ARCH_LIST is already 9.0a: set by the module loads earlier in prepare)
        src = _m14w_rep(base, reps)
        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        _M14W_MODS[key] = load_inline(
            name=prefix + h, cpp_sources=cpp, cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _M14W_MODS[key]


def _m14w_ext_mb():
    return _m14w_load("mb", "okc_m14w_mbc8_", CUDA_SRC, _M14W_MBG, _S24F_CPP)


def _m14w_ext_mg():
    return _m14w_load("mg", "okc_m14w_mgc8_", mg_CUDA_SRC, _M14W_MBG, _S24F_CPP)


def _m14w_ext_sg1():
    return _m14w_load("sg1", "okc_m14w_sg1c8_", _mc256_cuda, _M14W_SG1, _mc256b_cpp)


def _m14w_c8_blocks(enc, rl):
    """enc: s24 _encode output of one expert [MG, 64, 9216] (chunk, 8 unit rows x (1024 fp4 B + 128 scale B)) ->
    [MG, 16 stages, _SSTR]: the codec's stage fp4 words (same gather as _codec_blocks) + per warp w the scale bytes of
    unit a (stage unit w) and unit b (stage unit w + 16), 32 lanes x 4 B each (s24's E5M3 bytes, unchanged)."""
    MG = enc.shape[0]
    dev = enc.device
    e = enc.view(MG, 64, 8, 1152)
    U, KPS = 8 >> rl, 4 << rl
    P, NST = 1 << rl, 16 >> rl
    us = torch.arange(32, device=dev)
    part = torch.arange(P, device=dev)[:, None, None]
    st = torch.arange(NST, device=dev)[None, :, None]
    chunk = (st * KPS + (us // U)[None, None, :]).expand(P, NST, 32).reshape(-1)
    urow = (part * U + (us % U)[None, None, :]).expand(P, NST, 32).reshape(-1)
    g = e[:, chunk, urow]                                                       # [MG, P * NST * 32, 1152]
    f = g[..., :1024].reshape(MG, P * NST, 32 * 1024)
    s = g[..., 1024:].reshape(MG, P * NST, 2, 16, 128).transpose(2, 3).reshape(MG, P * NST, 4096)
    return torch.cat((f, s), dim=-1).contiguous()


def _m14w_build():
    import threading
    th = [threading.Thread(target=f) for f in (_m14w_ext_mb, _m14w_ext_mg, _m14w_ext_sg1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    _m14w_ext_mb()   # re-raise here if a threaded build failed
    _m14w_ext_mg()
    _m14w_ext_sg1()


def _m14w_c8_prep(st):
    """Called by mb_prep when the codec prep failed: c8 blocks from s24's encodings (st["w13"] / st["w2"]) + the dq6
    copies for MB / MG + the three c8 modules (built here, never in a timed call). False -> s24 fallback."""
    try:
        NL = st["w13"].shape[0]
        dev = st["w13"].device
        w13c8 = torch.empty((NL, 32, 16, _SSTR), dtype=torch.uint8, device=dev)
        w2c8 = torch.empty((3, NL, 16, 16, _SSTR), dtype=torch.uint8, device=dev)
        for e in range(NL):
            w13c8[e] = _m14w_c8_blocks(st["w13"][e].view(32, 64, 9216), 0)
            for rl in range(3):
                w2c8[rl, e] = _m14w_c8_blocks(st["w2"][e].view(16, 64, 9216), rl).view(16, 16, _SSTR)
        c8 = {"w13c8": w13c8, "w2c8": w2c8, "w13c86": _cps_dq6_copy(w13c8), "w2c86": _cps_dq6_copy(w2c8), "c8": True}
        _m14w_build()
    except Exception as e:  # noqa: BLE001
        print("m14w c8 prep failed (%s: %s): MB/MG/SG1 run the s24 fallback" % (type(e).__name__, str(e)[:160]))
        torch.cuda.empty_cache()
        return False
    st.update(c8)
    return True
# f1 kgen: py:SG1Z_TAIL_LO=(1 << 32) | (2 << 38)


# ====================================================================================================
# ms-b x (moex lane ms-b): MS bs1 r12-style scale codec - prepare (codec tiles, permutation, fallback) + T == 1 dispatch
# ====================================================================================================
_MSB_Y2 = frozenset(_Y2)   # S46 r12: lanes whose Y template is the 6-bit one (yt == 2)
_MSB_MOD0 = {}


def _msb_load0():
    """S46's MS module (MS source without the ms-b edits): used for every T when the codec prep failed."""
    if "m" not in _MSB_MOD0:
        from torch.utils.cpp_extension import load_inline
        import hashlib as _hl
        _MSB_MOD0["m"] = load_inline("okc_ms17_t1x_" + _hl.sha256((_MSB_SRC0 + _BIND).encode()).hexdigest()[:16],
                                     cpp_sources=_CPP, cuda_sources=_MSB_SRC0 + _BIND, functions=["moe_t1x4_run"],
                                     extra_cflags=["-O3", "-std=c++20"],
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                        "--use_fast_math", "-DR4_INFL=4", "-Xptxas", "--register-usage-level=0"],
                                     verbose=False)
    return _MSB_MOD0["m"]


def _msb_plan_perm(sf13, sf2):
    """Permutation of the 4096 intermediate indices (pinv[position] = original index; None = identity) so that every
    block scale with E < 5 sits in a 6-bit slot. MS tiles: w13 tile u = positions 8u..8u+7, lane group g = position & 7,
    row g = gate (g even) / up (g odd), row g+8 = the other; hidden block k -> (stage k>>7, t (k>>1)&3, q k&1).
    6-bit slots: stage 0: s0 (row g, q 0) and s3 (row g+8, q 1) on every lane; stage 1: s0 / s3 only on lanes 4g+t in _Y2.
    w2 tile j = out rows 16j..16j+15 (g = o&7, half = (o>>3)&1); K block beta -> (stage beta>>7, t (beta>>1)&3, q beta&1)."""
    E13, _ = _em(sf13)
    E2, _ = _em(sf2)
    for E in (E13, E2):
        if int(E.min()) < 1 or int(E.max()) > 8:
            raise ValueError("ms-b codec: scale exponent outside E1..E8")
    bad13 = (E13 < 5).nonzero().tolist()
    bad2 = (E2 < 5).nonzero().tolist()
    if not bad13 and not bad2:
        return None
    need_g = {}
    for row, k in bad13:
        i, gate, s, t, q = row % 4096, row < 4096, k >> 7, (k >> 1) & 3, k & 1
        # q 0 -> s0 (row g: gate for even g); q 1 -> s3 (row g+8: gate for odd g)
        gs = {g for g in range(8) if ((g % 2) == q) == gate and (s == 0 or (4 * g + t) in _MSB_Y2)}
        need_g[i] = need_g.get(i, set(range(8))) & gs
        if not need_g[i]:
            raise ValueError("ms-b codec: w13 escape placement failed")
    allb = set(range(256))
    allowed = {}
    for o, kap in bad2:
        g, half = o & 7, (o >> 3) & 1
        s = {b for b in allb if (b & 1) == half and (b < 128 or (4 * g + ((b >> 1) & 3)) in _MSB_Y2)}
        allowed[kap] = allowed.get(kap, allb) & s
    owner = list(range(256))
    where = list(range(256))
    locked = set()
    for kap in sorted(allowed, key=lambda z: (len(allowed[z]), z)):
        if where[kap] in allowed[kap] and where[kap] not in locked:
            locked.add(where[kap])
            continue
        cand = [b for b in sorted(allowed[kap]) if b not in locked]
        if not cand:
            raise ValueError("ms-b codec: w2 escape placement failed")
        free = [b for b in cand if owner[b] not in allowed] or cand
        b = free[0]
        k2, b0 = owner[b], where[kap]
        owner[b], owner[b0] = kap, k2
        where[kap], where[k2] = b, b0
        locked.add(b)
    pinv = [0] * 4096
    for kap in range(256):
        beta = where[kap]
        idx = [kap * 16 + j for j in range(16)]
        pos = list(range(16))
        at = list(range(16))
        lk = set()
        for j in sorted([j for j in range(16) if idx[j] in need_g], key=lambda z: (len(need_g[idx[z]]), z)):
            ok = need_g[idx[j]]
            if (pos[j] & 7) in ok and pos[j] not in lk:
                lk.add(pos[j])
                continue
            cand = [q for q in range(16) if (q & 7) in ok and q not in lk]
            if not cand:
                raise ValueError("ms-b codec: in-block placement failed")
            free = [q for q in cand if idx[at[q]] not in need_g] or cand
            q = free[0]
            j2, q0 = at[q], pos[j]
            at[q], at[q0] = j, j2
            pos[j], pos[j2] = q, q0
            lk.add(q)
        for j in range(16):
            pinv[beta * 16 + pos[j]] = idx[j]
    if sorted(pinv) != list(range(4096)):
        raise ValueError("ms-b codec: permutation is not a bijection")
    if pinv == list(range(4096)):
        return None
    return pinv


def _msb_code(E, M, lo):
    if not bool(((E >= lo) & (E <= 8)).all()):
        raise ValueError("ms-b codec: scale outside its slot window")
    return ((E - lo) << 3) | M


def _msb_tiles(packed, sf, rows):
    """packed [R, 2048] fp4 bytes, sf [R, 256] e4m3, rows [tiles, 16] -> codec tiles [tiles, TILE] (see gen_msbx.py)."""
    tiles = rows.shape[0]
    dev = packed.device
    old = _repack(packed, sf, rows, "d2").view(tiles, 2, 2, 8, 2, 576)   # [tile, stage, half, warp, gb, 576]
    codes = old[..., :512].reshape(tiles, 2, 2, 8192)
    E, M = _em(sf[rows.flatten()])
    E = E.view(tiles, 2, 8, 2, 16, 4, 2).to(torch.int64)   # [tile, r1, g, stage, warp, t, q]
    M = M.view(tiles, 2, 8, 2, 16, 4, 2).to(torch.int64)

    def sel(r1, s, q):   # -> [tile, warp, lane = 4g + t]
        return (E[:, r1, :, s, :, :, q].permute(0, 2, 1, 3).reshape(tiles, 16, 32),
                M[:, r1, :, s, :, :, q].permute(0, 2, 1, 3).reshape(tiles, 16, 32))
    six = torch.tensor([L in _MSB_Y2 for L in range(32)], device=dev)

    def mixed(E_, M_):
        if not bool((((E_ >= 1) & six) | (E_ >= 5)).all()) or not bool((E_ <= 8).all()):
            raise ValueError("ms-b codec: Y scale outside its slot window")
        return torch.where(six, ((E_ - 1) << 3) | M_, ((E_ - 5) << 3) | M_)
    x = (_msb_code(*sel(0, 0, 0), 1) | (_msb_code(*sel(0, 0, 1), 5) << 6) | (_msb_code(*sel(1, 0, 0), 5) << 11)
         | (_msb_code(*sel(1, 0, 1), 1) << 16) | (_msb_code(*sel(0, 1, 1), 5) << 22) | (_msb_code(*sel(1, 1, 0), 5) << 27))
    x = torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(torch.int32).contiguous().view(torch.uint8).view(tiles, 2, 8 * 128)
    lo, hi = mixed(*sel(0, 1, 0)), mixed(*sel(1, 1, 1))
    yj = [L // 3 if L < 30 else 10 for L in range(32)]
    yt = [L % 3 if L < 30 else (0 if L == 30 else 2) for L in range(32)]
    y = torch.zeros((tiles, 16, 11), dtype=torch.int64, device=dev)
    for L in range(32):
        y[:, :, yj[L]] |= (lo[:, :, L] << (5 * yt[L])) | (hi[:, :, L] << (16 + 5 * yt[L]))
    y = torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32).contiguous().view(torch.uint8).view(tiles, 2, 8 * 44)
    pad = torch.zeros((tiles, 2, 9216 - 8192 - 8 * 44), dtype=torch.uint8, device=dev)
    st0 = torch.cat((codes[:, 0], x), dim=-1)                 # [tile, half, 9216]
    st1 = torch.cat((codes[:, 1], y, pad), dim=-1)            # [tile, half, 9216]
    return torch.stack((st0, st1), dim=1).contiguous().view(tiles, TILE)


def _msb_prep_codec(w13, w13_sf, w2, w2_sf):
    """Codec tiles for the local experts: w13 [n, 512, TILE], w2 [n, 256, TILE]; nesc = experts that needed a permutation."""
    dev = w13.device
    n = w13.shape[0]
    o13 = torch.empty((n, 512, TILE), dtype=torch.uint8, device=dev)
    o2 = torch.empty((n, 256, TILE), dtype=torch.uint8, device=dev)
    rows2 = (16 * torch.arange(256, device=dev))[:, None] + torch.arange(16, device=dev)
    p = torch.arange(4096, device=dev)
    gate_lo = (p & 7) % 2 == 0
    nesc = 0
    for e in range(n):
        a13, sf13, a2, sf2 = w13[e], w13_sf[e], w2[e], w2_sf[e]
        pinv = _msb_plan_perm(sf13, sf2)
        if pinv is None:
            ip = p
        else:
            nesc += 1
            ip = torch.tensor(pinv, device=dev, dtype=torch.int64)
            a2, sf2 = _permute_w2(a2, sf2, pinv)
        lo = torch.where(gate_lo, ip, 4096 + ip).view(512, 8)
        hi = torch.where(gate_lo, 4096 + ip, ip).view(512, 8)
        o13[e] = _msb_tiles(a13, sf13, torch.cat((lo, hi), dim=1))
        o2[e] = _msb_tiles(a2, sf2, rows2)
    return o13, o2, nesc


def _run(x, ids, tw, local_start, st, prenorm, eflag=None):   # ms-b: replaces MS's _run (T == 1 on the codec tiles)
    T = x.shape[0]
    if not 1 <= T <= MAX_T:
        raise ValueError(f"moe_t1x_r4 handles 1..{MAX_T} tokens (got {T})")
    out = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    if st.get("msb_codec"):
        mod = _load()
        if T == 1:
            w13, w2, g13, g2 = st["msb_w13"], st["msb_w2"], st["msb_gs13"], st["msb_gs2"]
        else:
            w13, w2, g13, g2 = st["w13"], st["w2"], st["gs13"], st["gs2"]
    else:
        mod = _msb_load0()
        w13, w2, g13, g2 = st["w13"], st["w2"], st["gs13"], st["gs2"]
    mod.moe_t1x4_run(w13, w2, g13, g2, st["pen"], x.contiguous(), st["prew"], ids.contiguous(), tw.contiguous(), local_start,
                     st["r4_inter"], st["r4_arrive"], out, st["grid"], st["pdl"], prenorm,
                     eflag if eflag is not None else st["noef"])
    return out


_msb_original_prepare = prepare


def prepare(weights):
    n = LOCAL_COUNT
    w13c = w2c = err = None
    nesc = -1

    def build():
        try:
            return _msb_prep_codec(weights["w13"][:n], weights["w13_sf"][:n], weights["w2"][:n], weights["w2_sf"][:n]), None
        except Exception as e:  # noqa: BLE001
            torch.cuda.empty_cache()
            return (None, None, -1), e
    if not _MSB_LATE:
        (w13c, w2c, nesc), err = build()
    st = _msb_original_prepare(weights)
    if _MSB_LATE:
        (w13c, w2c, nesc), err = build()
    ms = st["ms"]
    if w13c is not None:
        ms.update(msb_w13=w13c, msb_w2=w2c, msb_gs13=(ms["gs13"] * 2.0).contiguous(), msb_gs2=(ms["gs2"] * 2.0).contiguous(),
                  msb_nesc=nesc, msb_codec=True)
    else:
        print("ms-b codec prep failed (%s: %s): MS runs the 8-bit layout" % (type(err).__name__, str(err)[:160]))
        ms["msb_codec"] = False
        _msb_load0()   # build in prepare, never in a timed call
    torch.cuda.synchronize()
    return st


# ====================================================================================================
# integ3 split (gen_split2.py, moex 11-02): per-T-range module binaries stored as positional edits against BASE's
# source of the same module (sha256-asserted before and after). T ranges listed here run their own extension
# (content-hash name, built in prepare); every other T runs BASE's exact binaries.
#   sg1 T129-288 <- D_lcnL.py; mg lo <- S51.py
# ====================================================================================================
_I3SPLIT = True


def _i3_apply(a, E, sa, sb):
    """rebuild a donor module source from BASE's source of the same module: anchored text replacements."""
    assert hashlib.sha256(a.encode()).hexdigest() == sa, "integ3 split: BASE module source changed"
    for old, new in E:
        assert a.count(old) == 1, "integ3 split: anchor not unique"
        a = a.replace(old, new)
    assert hashlib.sha256(a.encode()).hexdigest() == sb, "integ3 split: rebuilt donor source mismatch"
    return a


_I3_E_SG1_0 = [   # SG1 T129-288 <- D_lcnL.py: (old, new) replacements on BASE _mc256_cuda
    ('const int pre0 = q[480];\n',
     'const int pre0 = q[480];\nwhile (reinterpret_cast<const volatile int*>(sm + OFF_CMB)[65] < 0) { }\nasm volatile("" ::: "memory");\n'),
    ('__syncwarp();\n}\n}\nnamed_sync(3, (NWARP - 1) * 32);\n',
     r'''__syncwarp();
}
}
named_sync(3, (NWARP - 1) * 32);
#if MBG_EPOCH
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const volatile int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
#endif
'''),
    ('#endif\n} else {\n',
     r'''#endif
} else {
#if MBG_EPOCH
if (tid == 96) {   // sgs-b EPX: epoch bookkeeping off the count barrier
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<volatile int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
#endif
'''),
    (r'''#if MBG_EPOCH
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
#endif
''',
     ''),
    ('#if MBG_EPOCH\nif (tid == 0) {\nred_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);\nreinterpret_cast<int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;\n}\n#endif\n',
     ''),
    ('constexpr int PER = (MAXR + THREADS - 1) / THREADS;\nint v[PER];\n#pragma unroll\nfor (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }\n',
     ''),
    ('const unsigned epo = tid == 0 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;\n',
     'const unsigned epo = tid == 96 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;\n'),
    ('const int ls = ld_cg_s32(p.lstart);\n',
     ''),
    ('if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }\n',
     r'''if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }
constexpr int PER = (MAXR + THREADS - 1) / THREADS;   // sgs-b IDE: input loads in flight during the prologue
const int ls = ld_cg_s32(p.lstart);
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < p.T * 8 ? ld_cg_s32(p.ids + f) : 0; }
'''),
    ('if (tid < 32) cnt[tid] = 0;\n',
     'if (tid < 32) cnt[tid] = 0;\nif (tid == 0) reinterpret_cast<volatile int*>(sm + OFF_CMB)[65] = -1;\n'),
]

_I3_E_MG_lo = [   # MG kind lo: (old, new) replacements on BASE _c6mg_src('lo')
    ('if (p.head2 < 0 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters\n',
     'if (p.head2 < 0 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - qlo) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters\n'),
    ('h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)\n',
     r'''h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)
{ const int nx = __popc(__ballot_sync(FULL, c > 0)); const int tb = nx < 16 ? (int)((0x5005002020000000ull >> (4 * nx)) & 15ull) : 0; if (tb & 3) h2 = (tb & 3) == 1 ? 64 : ((tb & 3) == 2 ? 4000 : 32); if (tb >> 2) qlo = (tb >> 2) == 1 ? 0 : 16 * (tb >> 2); }   // mg-b lotab
'''),
    ('int s1, s2, r2 = 0, i2;\n',
     'int s1, s2, r2 = 0, i2, qlo = 16;\n'),
]

_W7LA_E_SG1 = [   # w7_ldsa (11-03): SG1 T129-288 only: run_wg2 N <= 32 loads both k-steps' words at the stage top   (w8_ntrim: anchors lengthened to stay unique)
    (r'''#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint32_t r0 = b3_rs(ld_sh_u16(sofs + wo)), r1 = b3_rs(ld_sh_u16(sofs + wo + CHUNK));
const uint64_t d = dst + (uint32_t)(j * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<N>(acc0, A0[u], d + 2 * (s0 + u)); wgmma_x<N>(acc1, A1[u], d + 2 * (s0 + u));
''',
     r'''constexpr int JA = N <= 32 ? 2 : 1;   // w7_ldsa w32: k-steps loaded at the stage top
uint4 Q0[2], Q1[2];   // w7_ldsa: both k-steps' words at the stage top (the j = 1 LDS no longer waits behind the j = 0 wgmma drain)
uint32_t S0[2], S1[2];
#pragma unroll
for (int j = 0; j < JA; ++j) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + CHUNK);
S0[j] = ld_sh_u16(sofs + wo); S1[j] = ld_sh_u16(sofs + wo + CHUNK);
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
if (j >= JA) {
const uint32_t wo = wb + (uint32_t)(j * WGCH2);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + CHUNK);
S0[j] = ld_sh_u16(sofs + wo); S1[j] = ld_sh_u16(sofs + wo + CHUNK);
}
const uint4 q0 = Q0[j], q1 = Q1[j];
const uint32_t r0 = b3_rs(S0[j]), r1 = b3_rs(S1[j]);
const uint64_t d = dst + (uint32_t)(j * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG], A1[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
A0[u] = dq(w0[sl], r0); A1[u] = dq(w1[sl], r1);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) {
wgmma_x<N>(acc0, A0[u], d + 2 * (s0 + u)); wgmma_x<N>(acc1, A1[u], d + 2 * (s0 + u));
'''),
]
_W8NT_E_SG1 = [   # w8_ntrim (11-03): SG1 T129-288 only: N-trim classes / planner edits on the donor (applied last)
    ('\ntemplate <> __device__ __forceinline__ void wgmma_rs<96>(float (&d)[48], const uint4& a, uint64_t db) {\n',
     r'''
template <> __device__ __forceinline__ void wgmma_rs<80>(float (&d)[40], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<96>(float (&d)[48], const uint4& a, uint64_t db) {
'''),
    (r'''    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
''',
     r'''    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_rs<112>(float (&d)[56], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
'''),
    (r'''    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
''',
     r'''    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<56>(float (&d)[28], const uint4& a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));
'''),
    ('const uint64_t dx0 = desc_sw128(sbase + OFF_X);\nif (N == 128 && (rec[5] & 1)) {   // w8_ntrim u96: <= 96-token tile, m64n96k16 on acc[0..47] (acc[48..63] stay 0)\n#pragma unroll 1\n',
     'const uint64_t dx0 = desc_sw128(sbase + OFF_X);\nif (N == 128 && (rec[5] & 1)) {   // w8_ntrim u96: <= 96-token tile, m64n96k16 on acc[0..47] (the rest stay 0)\n#pragma unroll 1\n'),
    ('for (int u = 0; u < SG; ++u) wgmma_x<96>(*reinterpret_cast<float (*)[48]>(&acc[0]), A0[u], d + 2 * (s0 + u));\nwg_commit(); wg_wait<0>();\n',
     r'''for (int u = 0; u < SG; ++u) wgmma_x<96>(*reinterpret_cast<float (*)[48]>(&acc[0]), A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
} else if (N == 128 && (rec[5] & 2)) {   // w8_ntrim u96: <= 112-token tile, m64n112k16 on acc[0..55] (the rest stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kx = KX <= 4 ? (j & (KX - 1)) : ((4 * st + j) & (KX - 1));
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<112>(*reinterpret_cast<float (*)[56]>(&acc[0]), A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
}
if (kx == KX - 1) {
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
} else if (N == 128 && (rec[5] & 4)) {   // w8_ntrim u96: <= 80-token tile, m64n80k16 on acc[0..39] (the rest stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int kx = KX <= 4 ? (j & (KX - 1)) : ((4 * st + j) & (KX - 1));
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
const uint2 c0 = ld_sh_u2(sofs + wo);
const uint64_t d = dx0 + (uint32_t)(rg.xs * (XSLOT / 16) + kx * (N * 8));
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
const uint32_t cw0[2] = {c0.x, c0.y};
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += SG) {
uint4 A0[SG];
#pragma unroll
for (int u = 0; u < SG; ++u) {
const int sl = s0 + u;
const uint32_t r0 = (sl & 1) ? lop3_or_and(cw0[sl >> 1] >> 4, 0x70007000u) : lop3_or_and(cw0[sl >> 1] << 4, 0x70007000u);
A0[u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SG; ++u) wgmma_x<80>(*reinterpret_cast<float (*)[40]>(&acc[0]), A0[u], d + 2 * (s0 + u));
wg_commit(); wg_wait<0>();
'''),
    ('const uint32_t xbase = sbase + OFF_X;\n#pragma unroll 1\n',
     r'''const uint32_t xbase = sbase + OFF_X;
if (N == 64 && rec[4] <= 48) {   // w8_ntrim h48: <= 48-token h64 tile, m64n48k16 on acc[0..23] (the rest stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
uint4 A[2][SGP];
uint32_t w0[4], r0 = 0;
uint64_t d = 0;
bool relp = false;
int rel = 0, relg = 0;
#pragma unroll
for (int gi = 0; gi < NG; ++gi) {
const int j = gi / GPJ, s0 = (gi % GPJ) * SGP;
const int kx = j & (KX - 1);
if (s0 == 0) {
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b3_rs(ld_sh_u16(sofs + wo));
d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
}
if (gi >= 2) {
wg_wait<1>();
if (relp && gi >= relg) {
if (lane == 0) mbar_arrive(B_XE + 8 * rel);
relp = false;
}
}
#pragma unroll
for (int u = 0; u < SGP; ++u) {
const int sl = s0 + u;
A[gi & 1][u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SGP; ++u) wgmma_x<48>(*reinterpret_cast<float (*)[24]>(&acc[0]), A[gi & 1][u], d + 2 * (s0 + u));
wg_commit();
if (s0 + SGP == 4 && kx == KX - 1) {
rel = rg.xs; relg = gi + 2; relp = true;
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
wg_wait<0>();
if (relp && lane == 0) mbar_arrive(B_XE + 8 * rel);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
} else if (N == 64 && rec[4] <= 56) {   // w8_ntrim h56: <= 56-token h64 tile, m64n56k16 on acc[0..27] (the rest stay 0)
#pragma unroll 1
for (int st = 0; st < KBN / 4; ++st) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
uint4 A[2][SGP];
uint32_t w0[4], r0 = 0;
uint64_t d = 0;
bool relp = false;
int rel = 0, relg = 0;
#pragma unroll
for (int gi = 0; gi < NG; ++gi) {
const int j = gi / GPJ, s0 = (gi % GPJ) * SGP;
const int kx = j & (KX - 1);
if (s0 == 0) {
if (kx == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
fence_proxy_async();
}
const uint32_t wo = wb + (uint32_t)(j * CHUNK);
const uint4 q0 = ld_sh_u4(wofs + wo);
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b3_rs(ld_sh_u16(sofs + wo));
d = desc_sw128(xbase + rg.xs * XSLOT + kx * (N * 128));
}
if (gi >= 2) {
wg_wait<1>();
if (relp && gi >= relg) {
if (lane == 0) mbar_arrive(B_XE + 8 * rel);
relp = false;
}
}
#pragma unroll
for (int u = 0; u < SGP; ++u) {
const int sl = s0 + u;
A[gi & 1][u] = dq(w0[sl], r0);
}
wg_fence();
#pragma unroll
for (int u = 0; u < SGP; ++u) wgmma_x<56>(*reinterpret_cast<float (*)[28]>(&acc[0]), A[gi & 1][u], d + 2 * (s0 + u));
wg_commit();
if (s0 + SGP == 4 && kx == KX - 1) {
rel = rg.xs; relg = gi + 2; relp = true;
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
}
}
wg_wait<0>();
if (relp && lane == 0) mbar_arrive(B_XE + 8 * rel);
if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
}
} else {
#pragma unroll 1
'''),
    ('if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);\nif (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }\n}\nconst float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));\n',
     'if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);\nif (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }\n}\n}\nconst float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));\n'),
    (r'''rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 96 ? 8 : 9) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: class 9 = N128 tile with <= 96 tokens (runs m64n96k16 inside run_wg1<128,1>)
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
''',
     r'''rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 112 ? 8 : (n > 96 ? 10 : (n > 80 ? 9 : 12))) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: classes 9 / 10 / 12 = N128 tiles run at N96 / N112 / N80 inside run_wg1<128,1>
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
'''),
    (r'''const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 96 ? 8 : 9) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: class 9 = N128 tile with <= 96 tokens (runs m64n96k16 inside run_wg1<128,1>)
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
''',
     r'''const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? (n > 112 ? 8 : (n > 96 ? 10 : (n > 80 ? 9 : 12))) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);   // w8_ntrim u96: classes 9 / 10 / 12 = N128 tiles run at N96 / N112 / N80 inside run_wg1<128,1>
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
'''),
]
_W9ST_E_LOUNDO = [   # w9_sgtrim2 (11-03): SG1 T129-288 donor chain, first layer: undo the T<=128-only trims (lo112 / loh56 / twin comment) so the BASE donor layers below apply unchanged
    ('#ifndef MBG_REGC\n#define MBG_REGC 104   // w9_sgtrim2 r104: consumer register budget (producers stay 64)\n#endif\n',
     '#ifndef MBG_REGC\n#define MBG_REGC 96\n#endif\n'),
    ('}\n{   // w9_sgtrim2 r104late: setmaxnreg.inc moved below the x-prep block\nconst int cw = warp - 4;\n',
     '}\nasm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));\n{\nconst int cw = warp - 4;\n'),
    ('}\nasm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));   // w9_sgtrim2 r104late\nconst int cwi = warp - 4;\n',
     '}\nconst int cwi = warp - 4;\n'),
]
_W9ST_E_SG1 = [   # w9_sgtrim2 (11-03): SG1 T129-288 donor only: hirs planner split (193..224 -> [112 | 81..112]), applied last
    ('#ifndef MBG_REGC\n#define MBG_REGC 96\n#endif\n',
     '#ifndef MBG_REGC\n#define MBG_REGC 104   // w9_sgtrim2 r104: consumer register budget (producers stay 64)\n#endif\n'),
    ('}\nasm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));\n{\nconst int cw = warp - 4;\n',
     '}\n{   // w9_sgtrim2 r104late: setmaxnreg.inc moved below the x-prep block\nconst int cw = warp - 4;\n'),
    ('}\nconst int cwi = warp - 4;\n',
     '}\nasm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));   // w9_sgtrim2 r104late\nconst int cwi = warp - 4;\n'),
]
_W10UN_E_SG1 = [   # w10_specew (11-03): SG1 T129-288 donor, first layer: revert the T<=128 edits that overlap the donor chain
    ('const int* rec = items + sl * IRW;\nif (it == 0) named_sync(7, 16 * 32 + 64);   // w10_specew TL16: the token lists are complete\nconst int ph = rec[0];\n',
     'const int* rec = items + sl * IRW;\nconst int ph = rec[0];\n'),
    ('}\nnamed_sync(3, 16 * 32);\nnamed_arrive(7, 16 * 32 + 64);   // w10_specew TL16: toks ready (the gathers sync on barrier 7 at their first item)\n}\n',
     '}\nnamed_sync(3, (NWARP - 1) * 32);\n}\n'),
    ('#pragma unroll\nfor (int k = 0; k < 5; ++k) {\nif (f0 + 32 * k < f1) {\n',
     '#pragma unroll\nfor (int k = 0; k < 4; ++k) {\nif (f0 + 32 * k < f1) {\n'),
    ('}\nnamed_sync(3, 16 * 32);\n#pragma unroll\n',
     '}\nnamed_sync(3, (NWARP - 1) * 32);\n#pragma unroll\n'),
    ('int run = x - c;\nfor (int i = 0; i < 16; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }\n}\n',
     'int run = x - c;\nfor (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }\n}\n'),
    ('}\nnamed_sync(3, 16 * 32);\nif (warp == 4) {\nconst int c = cnt[lane];\n',
     '}\nnamed_sync(3, (NWARP - 1) * 32);\nif (warp == 1) {\nconst int c = cnt[lane];\n'),
    ('#pragma unroll\nfor (int k = 0; k < 5; ++k) {\nte[k] = 255; tq[k] = 0;\n',
     '#pragma unroll\nfor (int k = 0; k < 4; ++k) {\nte[k] = 255; tq[k] = 0;\n'),
    ('const int f0 = w * CW, f1 = min(NF, f0 + CW);\nint te[5], tq[5];\n#pragma unroll\n',
     'const int f0 = w * CW, f1 = min(NF, f0 + CW);\nint te[4], tq[4];\n#pragma unroll\n'),
    (r'''} else {
if (warp >= 4) {   // w10_specew TL16: token lists on the 16 consumer warps; warps 1-3 go straight to their loops
const int w = warp - 4;
const int CW = ((NF + 16 * 32 - 1) / (16 * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
''',
     '} else {\n{\nconst int w = warp - 1;\nconst int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;\nconst int f0 = w * CW, f1 = min(NF, f0 + CW);\n'),
    ('constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;\nstatic_assert((MAXR + 16 * 32 - 1) / (16 * 32) <= 5, "token-list register passes (w10_specew TL16: 16 warps)");\nconstexpr int CW2 = 34;\n',
     'constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;\nstatic_assert((MAXR + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32) <= 4, "token-list register passes");\nconstexpr int CW2 = 34;\n'),
]
_W10PC_E_SG1 = [   # w10_specew (11-03): SG1 T129-288 only: post-count static item 0 edits on the donor (applied last)
    ('__syncwarp();\nif (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(xfl + r) : "memory");\n}\n',
     '__syncwarp();\nif (lane == 0 && (hv[0] || hv[1] || hv[2])) {\n__threadfence();\n#pragma unroll\nfor (int k = 0; k < 3; ++k) if (hv[k]) red_add_u32(xfl + r0 + k * G, 1u);\n}\n}\n'),
    ('const uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;\nuint4 v;\nv.x = __ldg(s); v.y = __ldg(s + 8); v.z = __ldg(s + 16); v.w = __ldg(s + 24);\nxbw[(size_t)r * 512 + D] = v;\n__syncwarp();\n',
     r'''const uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;
v[k].x = __ldg(s); v[k].y = __ldg(s + 8); v[k].z = __ldg(s + 16); v[k].w = __ldg(s + 24);
}
}
#pragma unroll
for (int k = 0; k < 3; ++k) if (hv[k]) xbw[(size_t)(r0 + k * G) * 512 + D] = v[k];
__syncwarp();
'''),
    ('bool h = false;\nif (lane < 8) { const int e = loc[r * 8 + lane]; h = e < 32 && cnt[e] > hmx; }\nif (!__any_sync(FULL, h)) continue;\nconst uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;\n',
     r'''bool h = false;
if (r < T && lane < 8) { const int e = loc[r * 8 + lane]; h = e < 32 && cnt[e] > hmx; }
hv[k] = __any_sync(FULL, h);
v[k] = make_uint4(0u, 0u, 0u, 0u);
if (hv[k]) {
const uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;
'''),
    ('#pragma unroll 1\nfor (int r = (int)blockIdx.x; r < T; r += G) {\nbool h = false;\n',
     r'''#pragma unroll 1
for (int r0 = (int)blockIdx.x; r0 < T; r0 += 3 * G) {   // w10_specew XPI (w8_sgfront form): rows loaded together, one fence
bool hv[3];
uint4 v[3];
#pragma unroll
for (int k = 0; k < 3; ++k) {
const int r = r0 + k * G;
bool h = false;
'''),
    ('const int ftok0 = ftt * ftc, fn = min(fce - ftok0, ftc);\nconst int fk5 = fh64 ? (fn > 64 ? (fn > 96 ? 8 : 9) : 7) : (fhot ? wg_bucket(fn) : (fn - 1) >> 3);\npcpre = 1;\n',
     r'''const int ftok0 = ftt * ftc, fn = min(fce - ftok0, ftc);
const int fk5 = fh64 ? (fn > 64 ? (fn > 112 ? 8 : (fn > 96 ? 10 : (fn > 80 ? 9 : 12))) : 7) : (fhot ? wg_bucket(fn) : (fn - 1) >> 3);
pcpre = 1;
'''),
]
_DSPLIT_SG1 = [(129, 288, 'okc_mc256_sg1_pcd8f91f1c9c5f6a42a', _i3_apply(_i3_apply(_i3_apply(_i3_apply(_i3_apply(_i3_apply(_i3_apply(_mc256_cuda, _W10UN_E_SG1, 'efd388850dc6dd9e69d071f1b4b4da624c450a91f774a674992f1f031bc3818a', '295602acb021683ac4cc2bd6f8d9b3deeaa6118fb47adad16144c11069b2cf88'), _W9ST_E_LOUNDO, '295602acb021683ac4cc2bd6f8d9b3deeaa6118fb47adad16144c11069b2cf88', 'e915e4d6b50bcd3823735ea441c5cf045a49774beb7728ff0121af545a75378f'), _I3_E_SG1_0, 'e915e4d6b50bcd3823735ea441c5cf045a49774beb7728ff0121af545a75378f', '05eb184ad499f596934e8bbff955733c74b91e995a1dff6a4b763d470629c2a1'), _W7LA_E_SG1, '05eb184ad499f596934e8bbff955733c74b91e995a1dff6a4b763d470629c2a1', '0edd05565c692a0dbc5e088680c44f7604f3389d540414356879ddf184a50f28'), _W8NT_E_SG1, '0edd05565c692a0dbc5e088680c44f7604f3389d540414356879ddf184a50f28', 'ff23cc8912f36c5ee43c015ecff9ffe369782b1e16fb32771547f456f31e165e'), _W9ST_E_SG1, 'ff23cc8912f36c5ee43c015ecff9ffe369782b1e16fb32771547f456f31e165e', '0f971377a2dbc270ff967a24dd15b735fc5de9adcb121500d02a98a78e484b7a'), _W10PC_E_SG1, '0f971377a2dbc270ff967a24dd15b735fc5de9adcb121500d02a98a78e484b7a', '8f91f1c9c5f6a42a041e6c6217fd4e37b1e040e28696e31bb79b8ac6fd56d0ab'))]
_DSPLIT_MG = {'lo': _i3_apply(_c6mg_src('lo'), _I3_E_MG_lo, '1f6709a7a3fe602222de2ce244a765706e93e7755bc17529c6be7c4dcf2c78a8', 'aeac6fa676276b14a836039145124f535b69ef8059f96574249f21285dc69795')}
_DSPLIT_EXT = {}


def _dsplit_sg1_build(i):
    lo, hi, name, src = _DSPLIT_SG1[i]
    e = _DSPLIT_EXT.get(("sg1", i))
    if e is None:
        e = _DSPLIT_EXT[("sg1", i)] = load_inline(
            name=name, cpp_sources=_mc256b_cpp,
            cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return e


def _dsplit_sg1(T):
    for i, (lo, hi, _, _s) in enumerate(_DSPLIT_SG1):
        if lo <= T <= hi:
            return _dsplit_sg1_build(i)
    return _mc256_ext()


_dsplit_orig_c6mg_ext = _c6mg_ext


def _c6mg_ext(kind):
    src = _DSPLIT_MG.get(kind)
    if src is None:
        return _dsplit_orig_c6mg_ext(kind)
    e = _DSPLIT_EXT.get(("mg", kind))
    if e is None:
        h = hashlib.sha256((src + str(mg_MODE) + mg_DEFS).encode()).hexdigest()[:16]
        e = _DSPLIT_EXT[("mg", kind)] = load_inline(
            name="okc_r12b_mgc_" + h,
            cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
                        "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
                        "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
                        "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
                        "torch::Tensor ssq, torch::Tensor tokc);",
            cuda_sources=src, functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                               f"-DMBG_MODE={mg_MODE}"] + [f"-D{d}" for d in mg_DEFS.split(",") if d],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return e


_dsplit_orig_prepare = prepare


def prepare(weights):
    import threading as _dsth
    _ds_err = []

    def _ds_build(i):
        try:
            _dsplit_sg1_build(i)
        except Exception as e:  # noqa: BLE001  (rebuilt sequentially below, which re-raises)
            _ds_err.append("%s: %s" % (type(e).__name__, str(e)[-200:]))

    _ds_th = [_dsth.Thread(target=_ds_build, args=(i,)) for i in range(len(_DSPLIT_SG1))]
    for t in _ds_th:
        t.start()
    st = _dsplit_orig_prepare(weights)
    for t in _ds_th:
        t.join()
    for i in range(len(_DSPLIT_SG1)):
        _dsplit_sg1_build(i)
    for k in _DSPLIT_MG:
        _c6mg_ext(k)
    torch.cuda.synchronize()
    return st


# ---- dqX (moex 11-02): SG1 decodes the xor layout too (same p0..p3 as MB/MG's dq, see _dqx_cols). After the whole
# prepare chain every SG1-read weight word is repacked in place with PHI: narrow codec blocks sg1z13/sg1z2 (= mb_'s
# w13c/w2c) or sg1c813/sg1c82 (m14w c8 blocks): words = first 32 KiB of each 36 KiB stage; N128 / B3 tiles w13w, w2w,
# w13b, w2b: words = first 2048 B of each 2304 B sub-block (then 256 B of scales). MB/MG already hold their own PHI
# copies (w13c6 / w2c6 / w13c86 / w2c86). The plain-SG1 fallback (codec and c8 prep both failed) keeps the rotation
# layout and its own module (_S30_SG1_SRC). dq7 (lane w7_prmt, 11-03): SG1 decodes the 7-op dq7 layout instead, so this
# repack stores PHI7 (_dq7_words); MB/MG still read their own PHI_K copies.
def _dq7_cols():
    """dq7 (lane w7_prmt, moex 11-03): SG1 decodes a stored word w into the four A-fragment registers
        v = rotl(w, 3); p0 = w & M; p1 = v & M; p2 = ((w ^ v) & 0x040E040E) << 5; p3 = rotl((w ^ v) & 0x38103810, 11)
    M = 0x81C081C0: 4 LOP3 + 2 SHF.W + 1 IMAD = 7 ops per word (dqX: 8). The masks are the preimages of M under the
    final move, so every register is clean (zero outside M). GF(2)-linear and invertible, so the SG1 words store
    PHI7(x) = dq7^-1(rotation-decode(x)) (a lossless linear bijection of the 32 bits; A fragments bit-identical to the
    dqX / rotation layouts). Returns PHI7(1 << b)."""
    M, F = 0x81C081C0, 0xFFFFFFFF

    def rotl(x, r):
        r %= 32
        return ((x << r) | (x >> (32 - r))) & F if r else x

    def dq7(w):
        v = rotl(w, 3)
        return (w & M, v & M, (((w ^ v) & 0x040E040E) * 0x80000020) & F, rotl((w ^ v) & 0x38103810, 11))

    def dqr(x):
        return (x & M, rotl(x, 10) & M, rotl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M)

    pos = [i for i in range(32) if M >> i & 1]

    def vec(regs):   # the 32 decoded bits (4 registers x the 8 positions of M) as one integer
        return sum(((r >> i) & 1) << (8 * k + j) for k, r in enumerate(regs) for j, i in enumerate(pos))

    for b in range(32):
        assert all(r & ~M & F == 0 for r in dq7(1 << b)), "dq7 register not clean"
    basis = {}   # Gaussian elimination: pivot bit -> (decoded vector, stored word)
    for b in range(32):
        v, s = vec(dq7(1 << b)), 1 << b
        while v and (v.bit_length() - 1) in basis:
            pv, ps = basis[v.bit_length() - 1]
            v, s = v ^ pv, s ^ ps
        assert v, "dq7 decode is not invertible"
        basis[v.bit_length() - 1] = (v, s)

    def solve(t):
        s = 0
        while t:
            pv, ps = basis[t.bit_length() - 1]
            t, s = t ^ pv, s ^ ps
        return s

    cols = [solve(vec(dqr(1 << b))) for b in range(32)]
    for x in (0x12345678, 0x9ABCDEF0, 0xFFFFFFFF, 0x0F1E2D3C, 0x80000001, 0x7FFFFFFE, 0x00000001):
        w = 0
        for b in range(32):
            if x >> b & 1:
                w ^= cols[b]
        assert dq7(w) == dqr(x), "dq7 repack check"
    return cols


_DQ7_LUT = {}


def _dq7_lut(dev):
    """PHI7 as two 65536-entry tables (PHI7 is linear: PHI7(x) = PHI7(x & 0xFFFF) ^ PHI7(x & 0xFFFF0000))."""
    t = _DQ7_LUT.get(str(dev))
    if t is None:
        cols = _dq7_cols()
        i = torch.arange(65536, dtype=torch.int64, device=dev)
        lo = torch.zeros(65536, dtype=torch.int64, device=dev)
        hi = torch.zeros(65536, dtype=torch.int64, device=dev)
        for b in range(16):
            bit = (i >> b) & 1
            lo ^= bit * cols[b]
            hi ^= bit * cols[16 + b]
        t = _DQ7_LUT[str(dev)] = (lo, hi)
    return t


def _dq7_words(w):
    """SG1 in-place repack (lossless): rotation-layout codec word x -> PHI7(x) (see _dq7_cols). w: uint8 view."""
    x = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    lo, hi = _dq7_lut(x.device)
    y = lo[x & 0xFFFF] ^ hi[x >> 16]
    y = torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32)
    w.copy_(y.view(torch.uint8).view(w.shape))


_dqx_sg1_orig_prepare = prepare


def _dqx_words_inplace(t, unit, nbytes):
    v = t.view(-1, unit)
    step = max(1, (1 << 23) // unit)
    for s in range(0, v.shape[0], step):
        _dq7_words(v[s:s + step, :nbytes])   # dq7 (w7_prmt): SG1 words store PHI7, matching SG1's 7-op dq


def prepare(weights):
    st = _dqx_sg1_orig_prepare(weights)
    mc = st["mc"]
    if mc.get("sg1z13") is not None or mc.get("sg1c813") is not None:
        for k in ("sg1z13", "sg1z2", "sg1c813", "sg1c82"):
            if mc.get(k) is not None:
                _dqx_words_inplace(mc[k], _SSTR, 32768)
        for k in ("w13w", "w2w", "w13b", "w2b"):
            _dqx_words_inplace(mc[k], 2304, 2048)
        torch.cuda.synchronize()
    return st


# ====================================================================================================
# prm (moex lane prm, 11-02): kernel-parameter layout, set mgB. Each 64-B line of kernel parameters (c[0x0], params
# from 0x210; line 0x200 also holds the global-memory descriptor) that a kernel touches is one constant-cache fill on
# its path (lanes/tt paramprobe: ~+0.035 us first line, ~+0.08 us per extra line). The MG (mbg::Params) / SG1 Params
# fields are reordered so the lines the prologue and the first TMA need are filled at kernel entry (lanes/prm/gen_prm.py
# lists the per-set rationale). Pure layout: every access is by field name (kernel p.x, host p.x = ...), so the
# SASS differs only in c[0x0] offsets and the outputs are bitwise identical. Applied to every MG / SG1 module source
# (incl. the integ3 per-range donors); SG1 module names become content hashes of the edited source.
# ====================================================================================================
_PRM_EDITS = {'mg': [(r'''struct Params {
const uint8_t* w13; const uint8_t* w2;
const float* gs13; const float* gs2;
const __nv_bfloat16* xm; const int* ids; const int* lstart;
__nv_bfloat16* act; __nv_bfloat16* y;
int* slot_of; unsigned* ctrl;
const float* postw; float* ssq;
const float* tw; __nv_bfloat16* out;
int T;
int halfw2;
int fine;
int nmax2;
int head2;
int late;
unsigned long long* dbg;
unsigned* tokc;
int epf;
};''', r'''struct Params {   // prm mgB: warp 0 prologue + schedule fields in c[0x0] lines 0x200 + 0x240
const int* ids; const int* lstart; const float* gs13; const uint8_t* w13;
int T; int late; int epf; int nmax2;
const float* gs2;   // 0x240: filled at entry by warp 3
int fine; int halfw2; int head2;
const __nv_bfloat16* xm; const uint8_t* w2; unsigned* ctrl; unsigned* tokc; __nv_bfloat16* y;
__nv_bfloat16* act; const float* postw; float* ssq; const float* tw; __nv_bfloat16* out;   // 0x280
int* slot_of; unsigned long long* dbg;
};''')]}


def _prm_apply(src, kind):
    for old, new in _PRM_EDITS.get(kind, ()):
        assert src.count(old) == 1, "prm: Params anchor not unique (" + kind + ")"
        src = src.replace(old, new)
    return src


mg_CUDA_SRC = _prm_apply(mg_CUDA_SRC, "mg")
mg_CUDA_SRC_T8 = _prm_apply(mg_CUDA_SRC_T8, "mg")
MG.CUDA_SRC = mg_CUDA_SRC
if "_DSPLIT_MG" in globals():
    _DSPLIT_MG = {_k: _prm_apply(_v, "mg") for _k, _v in _DSPLIT_MG.items()}


# ====================================================================================================
# sched-1 w2b (moex lane w6_mix, 11-03): MG claim order for T 9..32 (modules lo + hot; the T <= 8 module is untouched).
# S60 claims all phase-1 (w13) items in count-rank order and then all w2 items (hot experts first), so the hot experts'
# consumer-bound w2 items (N16: ~22.7 us vs ~16.7 for n8cp w2 items at bs32) start together after the last w13 claim,
# in the low-clock w2 window. Here the heavy experts' (count > 8) w2 items are claimed as ONE block starting at claim
# A = max(k*G/4, G, heavy w13 items) (k = 8: 2G), i.e. inside phase 1, so they overlap the HBM-bound light w13 items.
# Every expert's w13 items are still claimed before its w2 items (A >= heavy w13 items, light w2 after all w13), so no
# new wait can deadlock; claims < G are unchanged (the first-item TMA needs no change). Warp 0 (planner) code only: the
# item records are unchanged, so the outputs are bitwise identical. The order is a runtime field (Params.mix in the
# padding word after head2; flags bits 26..30): k = 0 restores S60's order in the same binary.
# ====================================================================================================
_W2B_MIX = 232
_W2B_EDITS = [
    (("int fine; int halfw2; int head2;\n", "int head2;\nint late;\n"),   # prm mgB Params (S60+) or the pre-prm struct (S50..S59)
     ("int fine; int halfw2; int head2; int mix;   // sched-1 w2b: claim order (the padding word after head2)\n",
      "int head2;\nint mix;   // sched-1 w2b: claim order\nint late;\n")),
    ("struct Ring { int ws, xs; uint32_t wph, xph; };\n",
     "struct Ring { int ws, xs; uint32_t wph, xph; };\n"
     "__device__ __forceinline__ int mix_hp(int j, int n, int pend, bool& hv) {   // sched-1: floor(j * n / pend), exact; hv: claim j is heavy\n"
     "const int a = j * n;\n"
     "int q = __float2int_rz(__fdividef((float)a, (float)pend));\n"
     "int r = a - q * pend;\n"
     "if (r < 0) { --q; r += pend; } else if (r >= pend) { ++q; r -= pend; }\n"
     "hv = r + n >= pend;\n"
     "return q;\n"
     "}\n"),
    ("int pcur = 0;   // mg-b clb\n",
     r"""int pcur = 0;   // mg-b clb
int mxP = 0, mxN2 = 0, mxW = 0;   // sched-1 w2b: the heavy experts' w2 items are claimed from claim mxP (window mxW)
if (p.mix & 15) {
const int rh = __popc(__ballot_sync(FULL, c > ((p.mix & 16) ? 2 : 8)));   // heavy experts: a prefix of the count-rank order
if (rh) { mxN2 = __shfl_sync(FULL, s2, rh - 1); mxP = min(max(max(((p.mix & 15) * (int)gridDim.x) >> 2, (int)gridDim.x), __shfl_sync(FULL, s1, rh - 1)), tot1);
mxW = min((((p.mix >> 5) & 7) + 1) * mxN2, tot1 - mxP + mxN2); }   // spread window: heavy w2 mixed with light w13 items
}
"""),
    ("if (cur < tot1) {\nconst int r = __popc(__ballot_sync(FULL, s1 <= cur));\ne = __shfl_sync(FULL, er, r);\n"
     "const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);\n",
     r"""int q = cur;   // sched-1 w2b: claim -> item index
if (mxN2 && cur >= mxP) {
const int j = cur - mxP;
if (j < mxW) { bool hv; const int hp = mix_hp(j, mxN2, mxW, hv); q = hv ? tot1 + hp : mxP + j - hp; }
else q = cur < tot1 + mxN2 ? cur - mxN2 : cur;
}
if (q < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= q));
e = __shfl_sync(FULL, er, r);
const int lo = q - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
"""),
    ("} else if (cur - tot1 < tot2) {\nconst int i2c = cur - tot1;\n",
     "} else if (q - tot1 < tot2) {\nconst int i2c = q - tot1;\n"),
    ("p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);\n",
     "p.epf = (flags & (1 << 21)) ? 0 : (epo ? epo : MBG_EPF);\np.mix = (int)((flags >> 26) & 255);   // sched-1 w2b claim order\n"),
]


def _w2b_apply(src):
    for old, new in _W2B_EDITS:
        if isinstance(old, tuple):   # alternative anchors: the first one present is used
            i = next(k for k, o in enumerate(old) if src.count(o) == 1)
            old, new = old[i], new[i]
        assert src.count(old) == 1, "sched-1 w2b: anchor not unique: " + old[:48]
        src = src.replace(old, new)
    return src


if "_DSPLIT_MG" in globals():
    _DSPLIT_MG = dict(_DSPLIT_MG)
    for _k in ("hot",):   # ij7 S64h: w2j for T 17..32 only (hot); T 9..16 (lo) keeps the count-rank order (judge JR7: w2j +0.05 us at bs16)
        _DSPLIT_MG[_k] = _w2b_apply(_DSPLIT_MG[_k] if _k in _DSPLIT_MG else _c6mg_src(_k))
else:
    _w2b_orig_c6mg_src = _c6mg_src

    def _c6mg_src(kind):
        src = _w2b_orig_c6mg_src(kind)
        return src if kind == "t8" else _w2b_apply(src)
mg_FLAGS_ADD_W = mg_FLAGS_ADD_W | (_W2B_MIX << 26)


# w7_sgcomb (moex wave 7): SG1 fused end-combine = readiness-ordered claims, per-CTA done-expert mask, local routes only (sets c8)

_CX_MSDQ_KIND = 'dq7'


# cx_msdq: immutable-weight layout change, MS codec only. The original scale
# bytes, weight count, routing, intermediate precision, and fallback are preserved.
def _cx_msdq_cols():
    M, F = 0x81C081C0, 0xFFFFFFFF
    def rol(x, n):
        return ((x << n) | (x >> (32-n))) & F
    def old(x):
        return (x & M, (x << 3) & M, (x << 6) & M,
                ((((x >> 7) | (x << 25)) & 0x00D800D8) * 2081) & M)
    def new(x):
        if _CX_MSDQ_KIND == 'k31':
            v = rol(x, 26)
            s = (x * 0x80000040) & F
            return (x & M, (x * 0x80000010) & M,
                    (s ^ v) & M, (s ^ ((v * 0x80000004) & F)) & M)
        v = rol(x, 3)
        return (x & M, v & M, (((x ^ v) & 0x040E040E) * 0x80000020) & F,
                rol((x ^ v) & 0x38103810, 11))
    pos = [i for i in range(32) if (M >> i) & 1]
    def vec(regs):
        assert all((r & ~M & F) == 0 for r in regs)
        return sum(((r >> b) & 1) << (8*k+j) for k, r in enumerate(regs) for j, b in enumerate(pos))
    basis = {}
    for b in range(32):
        v, w = vec(new(1 << b)), 1 << b
        while v and (v.bit_length()-1) in basis:
            pv, pw = basis[v.bit_length()-1]
            v, w = v ^ pv, w ^ pw
        assert v, 'decoder is not rank 32'
        basis[v.bit_length()-1] = (v, w)
    def solve(v):
        w = 0
        while v:
            pv, pw = basis[v.bit_length()-1]
            v, w = v ^ pv, w ^ pw
        return w
    cols = [solve(vec(old(1 << b))) for b in range(32)]
    for b, w in enumerate(cols):
        assert new(w) == old(1 << b)
    return cols


_CX_MSDQ_TABLES = {}


def _cx_msdq_words_inplace(tiles):
    """Each 9216-byte half-stage has 8192 code bytes, then untouched scale/pad bytes."""
    dev = tiles.device
    key = str(dev)
    if key not in _CX_MSDQ_TABLES:
        cols = _cx_msdq_cols()
        i = torch.arange(65536, device=dev, dtype=torch.int64)
        lo, hi = torch.zeros_like(i), torch.zeros_like(i)
        for b in range(16):
            bit = (i >> b) & 1
            lo ^= bit * cols[b]
            hi ^= bit * cols[16+b]
        _CX_MSDQ_TABLES[key] = lo, hi
    lo, hi = _CX_MSDQ_TABLES[key]
    v = tiles.view(-1, 9216)
    for start in range(0, v.shape[0], 1024):
        codes = v[start:start+1024, :8192]
        x = codes.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        y = lo[x & 0xFFFF] ^ hi[x >> 16]
        y = torch.where(y >= 2**31, y-2**32, y).to(torch.int32)
        codes.copy_(y.view(torch.uint8).view(codes.shape))


_cx_msdq_original_codec = _msb_prep_codec


def _msb_prep_codec(*args, **kwargs):
    c13, c2, nesc = _cx_msdq_original_codec(*args, **kwargs)
    if c13 is not None and c2 is not None:
        _cx_msdq_words_inplace(c13)
        _cx_msdq_words_inplace(c2)
    return c13, c2, nesc


# w10_bfcomb (moex wave 10): SG1 fused end-combine with BF16 arithmetic (set v3npf: SS16=1 ACC16=0 EARLY=0 TOT1=0 ORC=0)


# ====================================================================================================
# c1104_sgt b5 (moex lane c1104_sgt, 11-04; generator lanes/c1104_sgt/gen/gen_b5.py, parent S77.py 2b391b63e11cd980):
# SG1 hot B3 layout (w13b / w2b: run_wg2 w16..w48 and run_wg1p h64 items) with the sgC LOSSLESS 5.33-bit block-scale
# codec (lanes/sgC/gen_sgc.py), on BOTH SG1 modules. Per (expert, 512-row group, k64 chunk, 256-row half) an 8,880-B block
# holds the unchanged PHI7 fp4 words of the 4 warpgroup sub-blocks (4 x 2,048 B) and their scale codes (4 x 43 words):
# thread k = 32 wl + 4 g + t of a sub-block owns field k % 3 of word k / 3 (bits 4 / 9 / 14, pair partner + 16, wrapping):
# 5-bit ((E-5) << 3) | M, or for k % 3 == 2 a 6-bit ((E-1) << 3) | M (E, M = exponent, 3 mantissa bits of the scale).
# b5_rs = 0x7BF07BF0 & (rotr(x, R) | R) = SHF + LOP3 = 2^-7 x the 8-bit decode; the B3 epilogues take gs x 128 (exact).
# Blocks sit at pitch 8,896 B inside each 512-row group's region: a B3 stage = ONE 35,568-B TMA copy (was 36,864), an
# h64 stage = 4 x 8,880 B. Scales outside E5..E8 move to 6-bit slots via an intermediate-dimension block permutation of
# the expert's B3 copies (exact up to fp32 summation order). N128-layout and narrow stages, the m14w c8 path and the
# plain fallback are unchanged. Codec modules are a separate pair; _B5_ON selects them (decided in prepare from the
# weights before any module is built; off -> S77's own modules and 8-bit B3 tensors).
# ====================================================================================================
_B5_EDITS = [
    (_W7LA_E_SG1[0][0], _W7LA_E_SG1[0][1].replace('constexpr int JA = N <= 32 ? 2 : 1;   // w7_ldsa w32: k-steps loaded at the stage top\n',
     'constexpr int JA = N <= 48 ? 2 : 1;   // w7_ldsa + c1104_sgt lola (T<=128, REGC 104)\n'), 1, 0),
    ('constexpr int WGCH = 2304;\n',
     r'''constexpr int WGCH = 2304;
constexpr int HC5 = 8880;   // c1104_sgt b5: codec half-chunk block = 4 x 2048 B fp4 words + 4 x 172 B scale codes
constexpr int HB5 = 8896;   // c1104_sgt b5: codec block pitch (global and shared memory, 16-B aligned)
''', 1, 1),
    ('__device__ __forceinline__ uint32_t b3_rs(uint32_t x) { return __byte_perm(x, 0u, 0x4140u) * 16u + 0x70007000u; }\n',
     r'''__device__ __forceinline__ uint32_t b3_rs(uint32_t x) { return __byte_perm(x, 0u, 0x4140u) * 16u + 0x70007000u; }
// c1104_sgt orcC (sgC b5): B3 codec scale register from a code word x and the thread's R = template | shift
__device__ __forceinline__ uint32_t b5_rs(uint32_t x, uint32_t r) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xC8;" : "=r"(d) : "r"(__funnelshift_r(x, x, r)), "n"(0x7BF07BF0), "r"(r)); return d;
}
''', 1, 1),
    (r'''asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(mb * WGCH + 2048 + wl * 64 + g * 8 + (lane & 3) * 2)));
''',
     r'''asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * 2048 + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(8192 + mb * 172 + ((wl * 32 + lane) / 3) * 4)));
const int k3 = (wl * 32 + lane) % 3;   // c1104_sgt orcC: sgC code field of this thread (6-bit iff k3 == 2)
const uint32_t csr = k3 == 2 ? 0x7800780Au : (0x7A007A00u | (uint32_t)(5 * k3));
(void)g;
''', 2, 2),
    (r'''const uint32_t wo = wb + (uint32_t)(j * WGCH2);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + CHUNK);
const uint32_t r0 = b3_rs(ld_sh_u16(sofs + wo)), r1 = b3_rs(ld_sh_u16(sofs + wo + CHUNK));
''',
     r'''const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + HB5);
const uint32_t r0 = b5_rs(ld_sh_u32(sofs + wo), csr), r1 = b5_rs(ld_sh_u32(sofs + wo + HB5), csr);
''', 1, 1),
    ('const uint32_t wo = wb + (uint32_t)(j * WGCH2);\nQ0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + CHUNK);\nS0[j] = ld_sh_u16(sofs + wo); S1[j] = ld_sh_u16(sofs + wo + CHUNK);\n',
     'const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);\nQ0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);\nS0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);\n', 2, 2),
    ('const uint32_t r0 = b3_rs(S0[j]), r1 = b3_rs(S1[j]);',
     'const uint32_t r0 = b5_rs(S0[j], csr), r1 = b5_rs(S1[j], csr);', 1, 1),
    ('r0 = b3_rs(ld_sh_u16(sofs + wo));',
     'r0 = b5_rs(ld_sh_u32(sofs + wo), csr);', 1, 3),
    ('const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));\nepilogue1<N, true>(p, rec[0], 2 * rec[2],',
     'const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;   // b5: codec scales = 2^-7 x 8-bit\nepilogue1<N, true>(p, rec[0], 2 * rec[2],', 1, 1),
    ('const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));\nepilogue1<N, true>(p, rec[0], rec[2],',
     'const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;   // b5: codec scales = 2^-7 x 8-bit\nepilogue1<N, true>(p, rec[0], rec[2],', 1, 1),
    ('const uint32_t cpb = hot ? (uint32_t)WBYTES : (uint32_t)SBLK;',
     'const uint32_t cpb = hot ? ((n128 || rl != 0) ? (uint32_t)WBYTES : (h64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;   // b5', 2, 2),
    ('src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,\nCHUNK, B_WF + 8 * st, polw);',
     'src + (size_t)(st * 4 + j) * (n128 ? WGCH2 : 2 * HB5) + (mg & 1) * (n128 ? CHUNK : HB5),\n(n128 ? CHUNK : HC5), B_WF + 8 * st, polw);', 1, 1),
    ('src + (size_t)(st * 4 + j) * WGCH2 + (mg & 1) * CHUNK,\nCHUNK, B_WF + 8 * ws, polw);',
     'src + (size_t)(st * 4 + j) * (n128 ? WGCH2 : 2 * HB5) + (mg & 1) * (n128 ? CHUNK : HB5),\n(n128 ? CHUNK : HC5), B_WF + 8 * ws, polw);', 1, 1),
    ('src + (size_t)st * WBYTES, cpb,',
     'src + (size_t)st * (hot ? 4 * HB5 : WBYTES), cpb,', 2, 2),
    ('const uint8_t* sp = src + (size_t)st * WBYTES;\n',
     'const size_t gst = hot ? (size_t)(4 * HB5) : (size_t)WBYTES;   // b5: B3 codec stages are packed at pitch 4 HB5\nconst uint8_t* sp = src + (size_t)st * gst;\n', 1, 1),
    ('sp += WBYTES;\n',
     'sp += gst;\n', 2, 2),
    ('sp + (size_t)s * WBYTES, cpb,',
     'sp + (size_t)s * gst, cpb,', 1, 1),
    ('sp += (size_t)WST * WBYTES;\n',
     'sp += (size_t)WST * gst;\n', 1, 1),
    ('const uint32_t fcpb = fhot ? (uint32_t)WBYTES : (uint32_t)SBLK;',
     'const uint32_t fcpb = fhot ? (fk5 >= 8 ? (uint32_t)WBYTES : (fh64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;   // b5', 1, 1),
    ('fsrc + (size_t)(st * 4 + j) * WGCH2 + (fmg & 1) * CHUNK, CHUNK, B_WF + 8 * st, fpol);',
     'fsrc + (size_t)(st * 4 + j) * (fk5 >= 8 ? WGCH2 : 2 * HB5) + (fmg & 1) * (fk5 >= 8 ? CHUNK : HB5), fk5 >= 8 ? (uint32_t)CHUNK : (uint32_t)HC5, B_WF + 8 * st, fpol);', 1, 1),
    ('fsrc + (size_t)st * WBYTES, fcpb, B_WF + 8 * st, fpol);',
     'fsrc + (size_t)st * (fhot ? 4 * HB5 : WBYTES), fcpb, B_WF + 8 * st, fpol);', 1, 1),
    ('const uint32_t scpb = shot ? (uint32_t)WBYTES : (uint32_t)SBLK;',
     'const uint32_t scpb = shot ? (sk5 >= 8 ? (uint32_t)WBYTES : (sh64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;   // b5', 1, 1),
    ('ssrc + (size_t)(4 + j) * WGCH2 + (smg & 1) * CHUNK, CHUNK, B_WF + 8, spol);',
     'ssrc + (size_t)(4 + j) * (sk5 >= 8 ? WGCH2 : 2 * HB5) + (smg & 1) * (sk5 >= 8 ? CHUNK : HB5), sk5 >= 8 ? (uint32_t)CHUNK : (uint32_t)HC5, B_WF + 8, spol);', 1, 1),
    ('ssrc + (size_t)WBYTES, scpb, B_WF + 8, spol);',
     'ssrc + (size_t)(shot ? 4 * HB5 : WBYTES), scpb, B_WF + 8, spol);', 1, 1),
]
_B5_TWIN = ''


def _b5_apply(src, which):
    for old, new, n_lo, n_hi in _B5_EDITS:
        n = n_lo if which == "lo" else n_hi
        if src.count(old) != n:
            raise ValueError("b5 edit (%s): %d x %r (want %d)" % (which, src.count(old), old[:80], n))
        if n:
            src = src.replace(old, new)
    return src + _B5_TWIN


assert hashlib.sha256(_mc256_cuda.encode()).hexdigest()[:16] == "efd388850dc6dd9e", "b5: T<=128 SG1 source is not S77's"
assert _DSPLIT_SG1[0][:3] == (129, 288, "okc_mc256_sg1_pcd8f91f1c9c5f6a42a") and hashlib.sha256(_DSPLIT_SG1[0][3].encode()).hexdigest()[:16] == "8f91f1c9c5f6a42a", \
    "b5: T129-288 SG1 donor is not S77's"
_B5_SRC = {"lo": _b5_apply(_mc256_cuda, "lo"), "hi": _b5_apply(_DSPLIT_SG1[0][3], "hi")}
_B5_NAME = {k: "okc_mc256_sg1_b5" + ("h" if k == "hi" else "") + hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in _B5_SRC.items()}
_B5_ON = True
_B5_MODS = {}
_b5_orig_mc256_ext = _mc256_ext
_b5_orig_dsplit_build = _dsplit_sg1_build


def _b5_ext(k):
    m = _B5_MODS.get(k)
    if m is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        m = _B5_MODS[k] = load_inline(
            name=_B5_NAME[k], cpp_sources=_mc256b_cpp, cuda_sources=_B5_SRC[k], functions=["run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-DMBG_MODE=0"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return m


def _mc256_ext():
    return _b5_ext("lo") if _B5_ON else _b5_orig_mc256_ext()


def _dsplit_sg1_build(i):
    return _b5_ext("hi") if (_B5_ON and i == 0) else _b5_orig_dsplit_build(i)


def _b5_plan(E13, E2):
    # sgC _sgc_plan (verbatim logic). Escape placement for the B3 codec. Thread k = 32 wl + 4 g + t of a sub-block holds
    # the scale pair (row g, row g + 8) of block t of its k64 chunk; its field is 6-bit iff k % 3 == 2. Intermediate index i
    # at position p = 16 beta + q (beta = block position, q = slot in the block): w13 rows (gate and up of i) sit at
    # wl = 2 (beta & 1) + (q >> 3), g = q & 7, so a w13 escape in hidden block b needs ((beta & 1) + 2 (q >> 3) + (q & 7)
    # + b % 4) % 3 == 2; a w2 escape (out row o, K block kappa at position beta) needs (2 wl(o) + g(o) + beta % 4) % 3 == 2.
    # Returns pinv[4096] (position -> original intermediate index) or None (identity); raises if impossible.
    bad13 = (E13 < 5).nonzero().tolist()
    bad2 = (E2 < 5).nonzero().tolist()
    if not bad13 and not bad2:
        return None
    t13 = {}
    for row, b in bad13:
        t13.setdefault(row % 4096, set()).add(b % 4)
    r2 = {}
    for o, kap in bad2:
        r2.setdefault(kap, set()).add((2 * ((o % 64) // 16) + o % 8) % 3)
    blocks = sorted(set(i // 16 for i in t13) | set(r2))

    def q_ok(beta, q, ts):
        return all(((beta & 1) + 2 * (q >> 3) + (q & 7) + t) % 3 == 2 for t in ts)

    def place(kap, beta):
        if any((r + beta % 4) % 3 != 2 for r in r2.get(kap, ())):
            return None
        idx = [i for i in range(16 * kap, 16 * kap + 16) if i in t13]
        tau, used = {}, set()
        for i in sorted(idx, key=lambda i: sum(q_ok(beta, q, t13[i]) for q in range(16))):
            c = [q for q in range(16) if q not in used and q_ok(beta, q, t13[i])]
            if not c:
                return None
            q = (i % 16) if (i % 16) in c else c[0]
            tau[i] = q
            used.add(q)
        return tau

    pos, occ, taus = list(range(256)), list(range(256)), {}
    cons = set(blocks)
    for kap in blocks:
        tau = place(kap, pos[kap])
        if tau is None:
            for beta in range(256):
                k2 = occ[beta]
                if k2 in cons:
                    continue
                tau = place(kap, beta)
                if tau is not None:
                    b0 = pos[kap]
                    pos[kap], pos[k2], occ[beta], occ[b0] = beta, b0, kap, k2
                    break
        if tau is None:
            raise ValueError("b5: escape placement failed (block %d)" % kap)
        taus[kap] = tau
    pinv = [0] * 4096
    for kap in range(256):
        beta, tau = pos[kap], taus.get(kap, {})
        asg = dict(tau)
        free = set(range(16)) - set(tau.values())
        pend = []
        for i in range(16 * kap, 16 * kap + 16):
            if i in asg:
                continue
            if i % 16 in free:
                asg[i] = i % 16
                free.discard(i % 16)
            else:
                pend.append(i)
        for i, q in zip(pend, sorted(free)):
            asg[i] = q
        for i, q in asg.items():
            pinv[16 * beta + q] = i
    assert sorted(pinv) == list(range(4096))
    assert all(len({pinv[16 * b + q] // 16 for q in range(16)}) == 1 for b in range(256))
    return None if pinv == list(range(4096)) else pinv


def _b5_em_b3(sf, row_perm):
    # E / M of the block scales in B3 order [MG, 64 chunks, 4 warpgroups, 128 threads, 2 (row g, row g + 8)] (sgC).
    if row_perm is not None:
        sf = sf[row_perm]
    E, M = _em(sf)
    MG = E.shape[0] // 256

    def arr(t):
        return t.view(MG, 4, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3).reshape(MG, 64, 4, 128, 2)
    return arr(E), arr(M)


def _b5_layout(enc, E, M):
    # sgC _sgc_layout. enc: B3 words [MG, 64, 9216] (PHI7); E / M: _b5_em_b3 of the same rows -> codec blocks
    # [MG // 2, 64, 2, 8880] (512-row group, k64 chunk, 256-row half).
    MG = enc.shape[0]
    k = torch.arange(128, device=enc.device)
    six = ((k % 3) == 2).view(1, 1, 1, 128, 1)
    ok = torch.where(six, (E >= 1) & (E <= 8), (E >= 5) & (E <= 8))
    if not bool(ok.all()):
        raise ValueError("b5: block scale outside its code window")
    c = torch.where(six, ((E - 1) << 3) | M, ((E - 5) << 3) | M).to(torch.int64)
    cl = (k % 3).view(1, 1, 1, 128)
    lo, hi = c[..., 0], c[..., 1]
    v = torch.where(cl == 0, (lo << 4) | (hi << 20), torch.where(cl == 1, (lo << 9) | (hi << 25),
                    (lo << 14) | ((hi << 30) & 0xFFFFFFFF) | (hi >> 2)))   # 6-bit partner wraps: bits 30, 31, 0..3
    v = torch.cat((v, torch.zeros_like(v[..., :1])), -1).view(MG, 64, 4, 43, 3).sum(-1)   # disjoint fields: sum == or
    w = torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).contiguous().view(torch.uint8)
    fp4 = enc.view(MG, 64, 4, 2304)[..., :2048]
    blk = torch.cat((fp4.reshape(MG, 64, 8192), w.reshape(MG, 64, 688)), -1)
    return blk.view(MG // 2, 2, 64, 8880).transpose(1, 2).contiguous()


def _b5_plans(weights):
    # per-expert escape plans; raises if any expert cannot be encoded (codec off).
    plans = []
    for e in range(mc_NLOC):
        E13, _ = _em(weights["w13_sf"][e])
        E2, _ = _em(weights["w2_sf"][e])
        if min(int(E13.min()), int(E2.min())) < 1 or max(int(E13.max()), int(E2.max())) > 8:
            raise ValueError("b5: scale exponent outside E1..E8")
        plans.append(_b5_plan(E13, E2))
    return plans


def _b5_prep(weights, mc, plans):
    # In place: w13b / w2b -> codec layout (packed at pitch 8,896 B inside each 512-row group's region). Encodes every
    # expert before writing anything.
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    M_, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    perm13 = torch.where(hi == 0, M_ * 32 + wl * 8 + g, 4096 + M_ * 32 + wl * 8 + g)
    w13b, w2b = mc["w13b"], mc["w2b"]
    if tuple(w13b.shape) != (mc_NLOC, 16, 64, 2 * 9216) or tuple(w2b.shape) != (mc_NLOC, 8, 64, 2 * 9216):
        raise ValueError("b5: unexpected B3 tensor shapes")
    out = []
    for e in range(mc_NLOC):
        pinv = plans[e]
        if pinv is None:   # BASE words (PHI7 already applied by the dqX prepare stage)
            enc13 = w13b[e].view(16, 64, 2, 9216).transpose(1, 2).reshape(32, 64, 9216)
            enc2 = w2b[e].view(8, 64, 2, 9216).transpose(1, 2).reshape(16, 64, 9216)
            E13, M13 = _b5_em_b3(weights["w13_sf"][e], perm13)
            E2, M2 = _b5_em_b3(weights["w2_sf"][e], None)
        else:   # re-encode this expert's B3 copies with the permuted intermediate order, then PHI7 exactly once
            pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
            ip = perm13 % 4096
            p13 = torch.where(perm13 >= 4096, 4096 + pv[ip], pv[ip])
            w2p, sf2p = _permute_w2(weights["w2"][e], weights["w2_sf"][e], pinv)
            enc13 = _w1b3_encode_wg(weights["w13"][e], weights["w13_sf"][e], p13).contiguous()
            enc2 = _w1b3_encode_wg(w2p, sf2p, None).contiguous()
            _dqx_words_inplace(enc13, 2304, 2048)
            _dqx_words_inplace(enc2, 2304, 2048)
            E13, M13 = _b5_em_b3(weights["w13_sf"][e], p13)
            E2, M2 = _b5_em_b3(sf2p, None)
        out.append((_b5_layout(enc13, E13, M13), _b5_layout(enc2, E2, M2)))
    P = 8896
    for e in range(mc_NLOC):
        w13b[e].view(16, -1)[:, :128 * P].view(16, 64, 2, P)[..., :8880].copy_(out[e][0])
        w2b[e].view(8, -1)[:, :128 * P].view(8, 64, 2, P)[..., :8880].copy_(out[e][1])
    return sum(p is not None for p in plans)


_b5_orig_prepare = prepare


def prepare(weights):
    global _B5_ON
    try:   # decided BEFORE the BASE chain builds the SG1 modules (the builders above follow _B5_ON)
        plans = _b5_plans(weights)
        _B5_ON = True
    except Exception as e:  # noqa: BLE001
        plans = None
        _B5_ON = False
        print("b5 B3 codec off (%s: %s)" % (type(e).__name__, str(e)[:160]))
    st = _b5_orig_prepare(weights)
    mc = st["mc"]
    mc["b5"] = False
    if _B5_ON and mc.get("sg1z13") is not None:   # SG1's narrow codec path is active: it is the path the codec modules serve
        try:
            mc["b5_nperm"] = _b5_prep(weights, mc, plans)
            mc["b5"] = True
        except Exception as e:  # noqa: BLE001
            print("b5 B3 codec off after build (%s: %s)" % (type(e).__name__, str(e)[:160]))
    if not mc["b5"] and _B5_ON:   # codec modules built but not usable here: S77's own modules + 8-bit B3 tensors
        _B5_ON = False
        _mc256_ext()
        for i in range(len(_DSPLIT_SG1)):
            _dsplit_sg1_build(i)
    torch.cuda.synchronize()
    return st


# ====================================================================================================
# layer b5st (lane c1104): per-state B5 codec selection (auditor xstate fix; see lanes/c1104/gen/gen_b5st.py)
# ====================================================================================================
_b5st_orig_mc256_moe = _mc256_moe


def _mc256_moe(xm, ids, tw, local_start, st, *args, **kwargs):
    global _B5_ON
    _B5_ON = bool(st.get("b5", False))   # this state's own codec decision, never the last prepare()'s
    return _b5st_orig_mc256_moe(xm, ids, tw, local_start, st, *args, **kwargs)


# ====================================================================================================
# layer atr (lane c1104_sgt2, gen/gen_atr.py): adaptive T129-288 SG1 tail policy, B5 codec hi module ONLY.
# Routings whose hottest local expert has <= 160 tokens use the row-split tail h3q1 (knob 779); mega routings
# and every other SG1 module / path keep S78's SG1Z_TAIL_HI (h4q0). SG1Z_TAIL_HI and all builders are untouched; anchors
# asserted exactly once; _B5_NAME["hi"] follows the patched source.
# ====================================================================================================
_ATR_KNOB = 779
_ATR_EDITS = [
    ("if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - p.tailq) ? (tcr2 <= 8 ? 2 : 1) : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - p.tailq - p.tailh) ? 1 : 0);\n",
     "const bool tdef = (p.fine & 512) && __reduce_max_sync(FULL, c) <= 96 + 16 * ((p.fine >> 6) & 7);   // sgt2 ATr: no mega expert\n"
     "const int tlh = tdef ? (p.fine & 7) : p.tailh, tlq = tdef ? ((p.fine >> 3) & 7) : p.tailq;   // knob policy | launch flags' policy\n"
     "if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - tlq) ? (tcr2 <= 8 ? 2 : 1) : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - tlq - tlh) ? 1 : 0);\n"),
    ("p.fine = 0;\n", "p.fine = (int)((flags >> 44) & 1023);   // sgt2 ATr knob: def h | def q << 3 | thr code << 6 | 512 = on\n"),
]
_ATR_TWIN = ''


def _atr(src):
    for old, new in _ATR_EDITS:
        if src.count(old) != 1:
            raise ValueError("atr: anchor %d x %r" % (src.count(old), old[:70]))
        src = src.replace(old, new)
    return src + _ATR_TWIN


_B5_SRC = dict(_B5_SRC, hi=_atr(_B5_SRC["hi"]))   # B5 codec T129-288 module only
_B5_NAME = dict(_B5_NAME, hi="okc_mc256_sg1_b5h" + hashlib.sha256(_B5_SRC["hi"].encode()).hexdigest()[:16])
_atr_prev_mc256_moe = _mc256_moe


def _mc256_moe(xm, ids, tw, local_start, st, flags=1 | 512, *args, **kwargs):
    if xm.shape[0] > 128:   # read only by the patched B5 hi module; S78's other SG1 modules set p.fine = 0
        flags = flags | (_ATR_KNOB << 44)
    return _atr_prev_mc256_moe(xm, ids, tw, local_start, st, flags, *args, **kwargs)


# ====================================================================================================
# c1104_sgc (moex lane c1104_sgc, 11-04): SG1 T<=128 module edit set st1x (generator lanes/c1104_sgc/gen/gen_sgc.py,
# parent 1d4c67bd5edad6f8). st1x: ST1 deferred until this CTA consumers x-prep releases are done (named barrier 8)
# Rebinds _mc256_cuda (T 33..128 module + m14w c8 SG1 fallback) and, if an sgt B5 layer is present, _B5_SRC["lo"] /
# _B5_NAME["lo"]. The T129-288 donor (_DSPLIT_SG1) is untouched. _mc256_ext() names its module by the source's sha16.
# ====================================================================================================
_SGC_EDITS = [('if (pcf) {   // w10_specew PC: item 0 + burst already out; ST1: stage 1 issued here, after the plan\nif (lane == 0) {\n', r'''if (pcf) {   // w10_specew PC: item 0 + burst already out; ST1: stage 1 issued here, after the plan
named_sync(8, 16 * 32 + 32);   // c1104_sgc st1x: ST1 only after this CTA's 16 consumer warps finished their x-prep
if (lane == 0) {
''', 1, None), ('if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(xfl + r) : "memory");\n}\n}\nasm volatile("setmaxnreg.inc', r'''if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(xfl + r) : "memory");
}
if (Ea * 16 >= G) named_arrive(8, 16 * 32 + 32);   // c1104_sgc st1x: this CTA's x-prep releases are done (PC mode: warp 0 now issues ST1)
}
asm volatile("setmaxnreg.inc''', 1, None)]
_SGC_FX = []
_SGC_TWIN = ''


def _sgc_apply(src, which):
    for old, new, n_lo, n_b5 in _SGC_EDITS:
        n = n_lo if (which == "lo" or n_b5 is None) else n_b5
        if src.count(old) != n:
            raise ValueError("c1104_sgc edit (%s): %d x %r (want %d)" % (which, src.count(old), old[:80], n))
        if n:
            src = src.replace(old, new)
    return src + _SGC_TWIN


# (probe form: _mc256_cuda is not rebound; _mc256_ext() compiles _sgc_apply(_mc256_cuda, "lo"))
if "_B5_SRC" in globals() and "lo" in _B5_SRC:
    _B5_SRC["lo"] = _sgc_apply(_B5_SRC["lo"], "b5")
    _B5_NAME["lo"] = "okc_mc256_sg1_b5" + hashlib.sha256(_B5_SRC["lo"].encode()).hexdigest()[:16]


# ====================================================================================================
# c8j v2 (lane c1104_aud, 11-04, gen/gen_c8j.py): all-consumer join before the SG1 fused-combine tail's first weight-ring
# scratch write. After its item loop a consumer warp enters the tail, which writes per-token metadata (OFF_W + 69632 + 32 t)
# and zeroes wkey (OFF_W + 1024 + 4 i) INSIDE the weight ring before the tail's first all-consumer barrier; a wide final item
# (run_wg2 / run_wg1 / run_wg1p) ends without an all-consumer barrier, so another consumer warpgroup may still have weight
# loads of its final stage pending (forced-lag oracle lanes/c1104_aud/tools/c8lag.py: corrupted output without this join,
# bitwise clean with it). The join is the tail's own barrier (id 6, all 16 consumer warps): arithmetic unchanged.
# v2: NO builder is redefined (v1's appended _mc256_ext replaced a base's own dispatch override, e.g. sgt B5's codec choice).
# The join goes into the SG1 source variables (_mc256_cuda = lo + m14w c8 base, _DSPLIT_SG1, _B5_SRC if present) and, as a
# safety net for every builder, into a load_inline wrapper that also renames each SG1 build by content hash (okc_c8j_<sha16>).
# ====================================================================================================
_C8J_A = "if (p.fused) {   // w10_bfcomb v3"
_C8J_B = "named_sync(6, NCW * 32);   // c8j: every consumer warp is past its last item's weight-ring reads\n"


def _c8j(src):
    if src.count(_C8J_A) != 1:
        raise ValueError("c8j: tail anchor %d x" % src.count(_C8J_A))
    return src if src.count(_C8J_B + _C8J_A) == 1 else src.replace(_C8J_A, _C8J_B + _C8J_A)


_mc256_cuda = _c8j(_mc256_cuda)
_DSPLIT_SG1 = [(_lo, _hi, _n, _c8j(_s)) for _lo, _hi, _n, _s in _DSPLIT_SG1]
if "_B5_SRC" in globals():
    _B5_SRC = {_k: _c8j(_v) for _k, _v in _B5_SRC.items()}
_c8j_prev_load_inline = load_inline


def load_inline(*args, **kwargs):
    src = kwargs.get("cuda_sources")
    if isinstance(src, str) and src.count(_C8J_A) == 1:   # an SG1 module with the fused tail: joined, content-hash name
        src = _c8j(src)
        kwargs["cuda_sources"] = src
        name = "okc_c8j_" + hashlib.sha256((src + repr(kwargs.get("cpp_sources")) + repr(kwargs.get("extra_cuda_cflags"))).encode()).hexdigest()[:16]
        if args:
            args = (name,) + tuple(args[1:])
        else:
            kwargs["name"] = name
    return _c8j_prev_load_inline(*args, **kwargs)


# ====================================================================================================
# k1104_mgt S81 (11-04): MG tail constants re-tuned on S80r (tt64: hot h2 48 -> 64, lo per-n entries n9..n15 -> h2 64)
# and drop2: the 2nd token chunk of a >16-token expert (hot module, T 17..32) reads its duplicate weight tile with an L2
# evict_first policy (tt = 0 keeps evict_normal so the pair still shares L2).
# ====================================================================================================
_S81_EDITS = {
    "lo": [],
    "hot": [("h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)",
             "h2 = 64;   // moe2 tail rule: h64 + q16 (k1104_mgt tt64 re-tune on S80r; was h48)"),
            ("const uint64_t polw = nte2 > 1 ? pol_normal : pol;",
             "const uint64_t polw = (nte2 > 1 && tt == 0) ? pol_normal : pol;   // k1104 drop2: duplicate chunk tile -> evict_first")],
}
_DSPLIT_MG = dict(_DSPLIT_MG)   # rebind (no in-place mutation of a shared dict)
for _sk, _se in _S81_EDITS.items():
    _ss = _DSPLIT_MG[_sk]
    for _so, _sn in _se:
        assert _ss.count(_so) == 1, "S81: anchor not unique (" + _sk + ")"
        _ss = _ss.replace(_so, _sn)
    _DSPLIT_MG[_sk] = _ss


# ====================================================================================================
# k1104_sg rul layer (lane k1104_sg, gen/gen_rul.py): compiler-schedule choice for the B5 T129-288 SG1 module only.
# ptxas --register-usage-level=6 (default 5) re-schedules moe_main of that module (18,168 -> 18,160 SASS instructions,
# no local memory); device source and arithmetic unchanged -> outputs bitwise S80r's. Applied as a load_inline wrapper keyed on
# the ATr marker (present only in the B5 hi source), so it composes with later layers; c8j names the module by content +
# flags hash, so the build never collides with S80r's.
# ====================================================================================================
_RUL_MARK = "// sgt2 ATr: no mega expert"
_RUL_FLAGS = ["-Xptxas", "--register-usage-level=6"]
_rul_prev_load_inline = load_inline


def load_inline(*args, **kwargs):
    src = kwargs.get("cuda_sources")
    if isinstance(src, str) and src.count(_RUL_MARK) == 1 and src.count(_C8J_A) == 1:
        fl = list(kwargs.get("extra_cuda_cflags") or [])
        if _RUL_FLAGS[1] not in fl:
            kwargs["extra_cuda_cflags"] = fl + _RUL_FLAGS
    return _rul_prev_load_inline(*args, **kwargs)


# ====================================================================================================
# k1104_sg pf1 layer (lane k1104_sg, gen/gen_pf1.py): B5 T129-288 SG1 module only - multi-tile hot experts (c >= 129: 2 x N128 or
# 3 x w48 token tiles that stream the same weight tile) use L2 evict_first like every other weight stage instead of evict_normal.
# One source line; outputs exact (cache hint); the T<=128 module is untouched.
# ====================================================================================================
_PF1_OLD = "const uint64_t polw = nte2 > 1 ? pol_normal : pol;"
_PF1_NEW = "const uint64_t polw = pol;   // k1104_sg pf1: evict_first for every weight stage, multi-tile experts included (was nte2 > 1 ? pol_normal : pol)"
_PF1_TWIN = ''
if _B5_SRC["hi"].count(_PF1_OLD) != 1:
    raise ValueError("k1104_sg pf1: polw anchor %d x" % _B5_SRC["hi"].count(_PF1_OLD))
_B5_SRC = dict(_B5_SRC, hi=_B5_SRC["hi"].replace(_PF1_OLD, _PF1_NEW) + (("\n// k1104_sg pf1 twin %s\n" % _PF1_TWIN) if _PF1_TWIN else ""))
_B5_NAME = dict(_B5_NAME, hi="okc_mc256_sg1_b5h" + hashlib.sha256(_B5_SRC["hi"].encode()).hexdigest()[:16])


# ====================================================================================================
# k2_stk h2lo layer (lane k2_stk, gen/gen_h2lo.py; device text = k2_wgo gen_h2er2.py, B5 T33..128 module ONLY): early release of
# the weight-ring stage in narrow (run_item / run_item_cp, flag 56) and two-tile w-class (run_wg2, flag 59) SG1 items, right after
# the stage's last weight-slot LDS. _H2LO_KNOB bit 0 = narrow, bit 1 = two-tile; 0 = K3 release points (same CUDA source).
# The T129-288 (hi) module is untouched. Exact outputs.
# ====================================================================================================
_H2LO_KNOB = 3
_H2LO_CX = 'const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);\n'
_H2LO_ARR = 'if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);\n'
_H2LO_EL = ('if ((((uint32_t)p.fine >> 12) & 1u)) { __syncwarp(); if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws); }   // k2_wgo h2er: release after the stage-top LDS\n', 'if (!(((uint32_t)p.fine >> 12) & 1u) && lane == 0) mbar_arrive(B_WE + 8 * rg.ws);   // k2_wgo h2er\n')
_H2LO_FINE = ('p.fine = 0;\n', 'p.fine = (int)(((flags >> 44) & 0xFFFFF) & ~1023);   // k2_wgo h2er knob bits only (ATr is hi-only)\n')
_H2LO_V2 = (r'''for (int j = 0; j < JA; ++j) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);
S0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);
}
''', 'if (j >= JA) {\nconst uint32_t wo = wb + (uint32_t)(j * 2 * HB5);\nQ0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);\nS0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);\n', 'if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);\n', r'''for (int j = 0; j < JA; ++j) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);
S0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);
}
if (JA == 2 && (((uint32_t)p.fine >> 15) & 1u)) { __syncwarp(); if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws); }   // k2_wgo h2er2: two-tile release after the stage's last LDS
''', r'''if (j >= JA) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);
S0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);
if ((((uint32_t)p.fine >> 15) & 1u)) { __syncwarp(); if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws); }   // k2_wgo h2er2: two-tile release after the stage's last LDS
''', 'if (!(((uint32_t)p.fine >> 15) & 1u) && lane == 0) mbar_arrive(B_WE + 8 * rg.ws);   // k2_wgo h2er2\n')


def _h2lo_apply(src):
    if src.count(_H2LO_CX) != 2 or 'k2_wgo h2er' in src:
        raise ValueError("k2_stk h2lo cx anchor %d x" % src.count(_H2LO_CX))
    out, pos = [], 0
    for _ in range(2):
        a = src.index(_H2LO_CX, pos)
        b = src.index(_H2LO_ARR, a)
        mid = src[a + len(_H2LO_CX):b]
        if mid.count('mma_k64') != 2 or 'mbar_arrive' in mid or 'ld_sh' in mid:
            raise ValueError("k2_stk h2lo narrow stage body unexpected")
        out.append(src[pos:a] + _H2LO_CX + _H2LO_EL[0] + mid + _H2LO_EL[1])
        pos = b + len(_H2LO_ARR)
    out.append(src[pos:])
    src = ''.join(out)
    _fo, _fn = _H2LO_FINE
    if src.count(_fo) != 1:
        raise ValueError("k2_stk h2lo fine edit %d x" % src.count(_fo))
    src = src.replace(_fo, _fn)
    TOP, INL, ARR, TOPN, INLN, LATE2 = _H2LO_V2
    if src.count(TOP) != 1 or src.count(INL) != 1:
        raise ValueError("k2_stk h2lo two-tile anchors %d %d" % (src.count(TOP), src.count(INL)))
    a = src.index(INL)
    b = src.index(ARR, a)
    mid = src[a + len(INL):b]
    if 'mbar_arrive' in mid or 'ld_sh' in mid or mid.count('wg_commit') < 1:
        raise ValueError("k2_stk h2lo two-tile body unexpected")
    src = src[:a] + INLN + mid + LATE2 + src[b + len(ARR):]
    return src.replace(TOP, TOPN)


_B5_SRC = dict(_B5_SRC, lo=_h2lo_apply(_B5_SRC["lo"]))
_B5_NAME = dict(_B5_NAME, lo="okc_mc256_sg1_b5" + hashlib.sha256(_B5_SRC["lo"].encode()).hexdigest()[:16])
_h2lo_prev_mc256_moe = _mc256_moe


def _mc256_moe(xm, ids, tw, local_start, st, flags=1 | 512, *args, **kwargs):
    return _h2lo_prev_mc256_moe(xm, ids, tw, local_start, st, flags | ((_H2LO_KNOB & 1) << 56) | (((_H2LO_KNOB >> 1) & 1) << 59), *args, **kwargs)


# ====================================================================================================
# k2_fr hfr (lane k2_fr FRO branch, 11-04, gen/gen_hfr.py, parent 8c7ddb4e63c8f3a5, mode st1h): SG1 B5 hi module (T 129..288) front
# weight-flood order edit. Arithmetic unchanged. Every anchor asserted exactly once; hi module only.
# ====================================================================================================
_HFR_EDITS = [('ST1: stage 1 issued here, after the plan\nif (lane == 0) {\n', "ST1: stage 1 issued here, after the plan\nnamed_sync(8, 16 * 32 + 32);   // k2_fr st1h: ST1 only after this CTA's 16 consumer warps finished their x-prep (sgc st1x port)\nif (lane == 0) {\n"), ('for (int k = 0; k < 3; ++k) if (hv[k]) red_add_u32(xfl + r0 + k * G, 1u);\n}\n}\n}\nasm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));   // w9_sgtrim2 r104late\n', r'''for (int k = 0; k < 3; ++k) if (hv[k]) red_add_u32(xfl + r0 + k * G, 1u);
}
}
if (Ea * 16 >= G) named_arrive(8, 16 * 32 + 32);   // k2_fr st1h: this CTA's x-prep releases are done (PC mode: warp 0 issues ST1)
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));   // w9_sgtrim2 r104late
''')]
_HFR_TWIN = ''


def _hfr(src):
    for old, new in _HFR_EDITS:
        if src.count(old) != 1:
            raise ValueError("k2_fr hfr edit: %d x %r" % (src.count(old), old[:80]))
        src = src.replace(old, new)
    return src + _HFR_TWIN


_B5_SRC = dict(_B5_SRC, hi=_hfr(_B5_SRC["hi"]))
_B5_NAME = dict(_B5_NAME, hi="okc_mc256_sg1_b5h" + hashlib.sha256(_B5_SRC["hi"].encode()).hexdigest()[:16])


# ====================================================================================================
# k1104_aud pdlfix layer (lane k1104_aud, gen/gen_pdlfix.py): PDL safety. The SG1 T129-288 prologue ('sgs-b IDE') loaded topk_ids and
# local_start BEFORE griddepcontrol.wait; under programmatic dependent launch after a router kernel those loads could read stale ids.
# This wrapper moves them to right after the wait in every compiled source that carries that prologue (B5 hi, codec-off hi). The values
# are consumed only after the following __syncthreads(): arithmetic and outputs unchanged. Outermost load_inline wrapper; chains to the
# previous wrappers (rul, c8j) so their keys / joins / content-hash names still apply.
# ====================================================================================================
_PDLFIX_OLD = r'''constexpr int PER = (MAXR + THREADS - 1) / THREADS;   // sgs-b IDE: input loads in flight during the prologue
const int ls = ld_cg_s32(p.lstart);
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < p.T * 8 ? ld_cg_s32(p.ids + f) : 0; }
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
'''
_PDLFIX_NEW = r'''constexpr int PER = (MAXR + THREADS - 1) / THREADS;   // k1104 pdlfix: ids / local_start loads moved after griddepcontrol.wait
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
const int ls = ld_cg_s32(p.lstart);   // k1104 pdlfix: input-derived loads only after the PDL wait (serving-safe)
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < p.T * 8 ? ld_cg_s32(p.ids + f) : 0; }
'''
_pdlfix_prev_load_inline = load_inline


def load_inline(*args, **kwargs):
    src = kwargs.get("cuda_sources")
    if isinstance(src, str) and src.count(_PDLFIX_OLD) == 1:
        kwargs["cuda_sources"] = src.replace(_PDLFIX_OLD, _PDLFIX_NEW)
    return _pdlfix_prev_load_inline(*args, **kwargs)


# ====================================================================================================
# k2_mspf layer (lane k2_mspf, gen/gen_mspf.py): MS T == 1 kernel code layout only (namespace moet1x4v).
# role-chain order 'ECAP'; cem 0; twin ''. Arithmetic untouched -> outputs bitwise base.
# ====================================================================================================
_MSPF_ORDER, _MSPF_TWIN, _MSPF_CEM = 'ECAP', '', 0
_MSPF_CEM_A = ("} else if (warp < NCW) {\nconst unsigned em = expert_mask(a, lane);\n", "} else if (warp < NCW) {\n")
_MSPF_CEM_B = ("const int n13 = __popc(em) * 512;\n", "mbar_wait(&S.planbar, 0);\nconst int n13 = pl.nact * 512;   // k2_mspf cem\n")
_MSPF_HEAD = {"P": "if (warp == WPROD) {\nunsigned em;", "C": "} else if (warp < NCW) {", "A": "} else if (warp == APROD) {",
              "E": "} else if (warp == EPIW) {"}
_MSPF_COND = {"P": "warp == WPROD", "C": "warp < NCW", "A": "warp == APROD", "E": "warp == EPIW"}
_MSPF_R = "} else if (!R4_NORST && warp == RSTW) {"


def _mspf_apply(src):
    i = src.index("namespace moet1x4v {")
    assert src.count("namespace moet1x4v {") == 1
    head, v = src[:i], src[i:]
    if _MSPF_CEM:
        for old, new in (_MSPF_CEM_A, _MSPF_CEM_B):
            if v.count(old) != 1:
                raise ValueError("k2_mspf cem anchor %r: %d x in moet1x4v (want 1)" % (old[:60], v.count(old)))
            v = v.replace(old, new)
    if _MSPF_ORDER != "PCAE":
        pos = {}
        for k, h in list(_MSPF_HEAD.items()) + [("R", _MSPF_R)]:
            if v.count(h) != 1:
                raise ValueError("k2_mspf anchor %r: %d x in moet1x4v (want 1)" % (h[:60], v.count(h)))
            pos[k] = v.index(h)
        assert pos["P"] < pos["C"] < pos["A"] < pos["E"] < pos["R"], "unexpected role order in base"
        seq = ["P", "C", "A", "E", "R"]
        body = {}
        for j, k in enumerate(seq[:-1]):
            body[k] = v[pos[k] + len(_MSPF_HEAD[k]):pos[seq[j + 1]]]
        body["P"] = "\nunsigned em;" + body["P"]
        chain = ""
        for j, k in enumerate(_MSPF_ORDER):
            chain += ("if (%s) {" if j == 0 else "} else if (%s) {") % _MSPF_COND[k] + body[k]
        v = v[:pos["P"]] + chain + v[pos["R"]:]
    out = head + v
    if _MSPF_TWIN:
        out += "\n// k2_mspf rename twin %s\n" % _MSPF_TWIN
    return out


_CORE_SRC = _mspf_apply(_CORE_SRC)


# ====================================================================================================
# k2_mgo layer (lane k2_mgo, gen/gen_mgo.py): MG moe_main ROLE-ORDER code layout only (modules ['t8']).
# per-module (form, order) {'t8': ('flip', '')} twin ''. Source order of the warp-role blocks changes ptxas' block layout (RPO of
# the CFG); the device arithmetic of every role is untouched -> outputs bitwise == base.
# ====================================================================================================
_MGO_SPEC, _MGO_TWIN = {'t8': ('flip', '')}, ''
_MGO_A = {
    "SYNC": "__syncthreads();\n#if MBG_TL2\nif (tid == 0 && p.dbg) { p.dbg[(size_t)blockIdx.x * 128 + 126] = gtimer(); p.dbg[(size_t)blockIdx.x * 128 + 111] = clock64(); }\n#endif\n",
    "W": "if (warp == 0) {\nconst unsigned FULL = 0xffffffffu;\n",
    "TS": "return;\n}\n{\nconst int w = warp - 1;\n",
    "C": "named_sync(3, (NWARP - 1) * 32);\n}\nif (warp == CWARP) {\n",
    "G": "named_sync(5, NCW * 32 + 32);\nreturn;\n}\nif (warp < 4) {\n",
    "N": "return;\n}\nconst int cwi = warp - 4;\n",
    "END": "#endif\n#endif\n}\n__global__ void __launch_bounds__(64) moe_combine_fc(",
}
_MGO_COND = {"W": "wq == 0", "C": "wq == CWARP", "G": "wq > 0 && wq < CWARP", "N": "wq > CWARP"}


def _mgo_chain(order, body):
    s = ""
    for j, k in enumerate(order):
        if j == 0:
            s += "if (%s) {   // k2_mgo role %s\n" % (_MGO_COND[k], k)
        elif j == len(order) - 1:
            s += "} else {   // k2_mgo role %s\n" % k
        else:
            s += "} else if (%s) {   // k2_mgo role %s\n" % (_MGO_COND[k], k)
        s += body[k]
    return s + "}\n"


def _mgo_apply(s, which):
    _MGO_FORM, _MGO_ORDER = _MGO_SPEC[which]
    if _MGO_FORM == "base":
        return s + ("\n// k2_mgo rename twin %s\n" % _MGO_TWIN if _MGO_TWIN else "")
    k0 = s.index("moe_main(const Params p) {")
    head, v = s[:k0], s[k0:]
    pos = {}
    for k, a in _MGO_A.items():
        if v.count(a) != 1:
            raise ValueError("k2_mgo anchor %s (%s): %d x (want 1)" % (k, which, v.count(a)))
        pos[k] = v.index(a)
    assert pos["SYNC"] < pos["W"] < pos["TS"] < pos["C"] < pos["G"] < pos["N"] < pos["END"], which
    assert pos["SYNC"] + len(_MGO_A["SYNC"]) == pos["W"], "prologue end must directly precede warp 0's block (" + which + ")"
    i_w = pos["W"] + len("if (warp == 0) {\n")
    i_ts = pos["TS"] + len("return;\n}\n")
    i_c = pos["C"] + len("named_sync(3, (NWARP - 1) * 32);\n}\n")
    i_g = pos["G"] + len("named_sync(5, NCW * 32 + 32);\nreturn;\n}\n")
    i_n = pos["N"] + len("return;\n}\n")
    i_end = pos["END"] + len("#endif\n")
    body = {
        "W": v[i_w:i_ts - len("}\n")],                                     # ... return;\n
        "TS": v[i_ts:i_c],                                                  # {\nconst int w = warp - 1; ... }\n
        "C": v[i_c + len("if (warp == CWARP) {\n"):i_g - len("}\n")],      # ... return;\n
        "G": v[i_g + len("if (warp < 4) {\n"):i_n - len("}\n")],           # ... return;\n
        "N": v[i_n:i_end],                                                  # const int cwi ... #endif (N1_FC)\n
    }
    assert body["W"].endswith("return;\n") and body["C"].endswith("return;\n") and body["G"].endswith("return;\n"), which
    assert body["TS"].startswith("{\nconst int w = warp - 1;\n") and body["TS"].endswith("}\n"), which
    assert v[i_ts - len("}\n"):i_ts] == "}\n" and v[i_g - len("}\n"):i_g] == "}\n" and v[i_n - len("}\n"):i_n] == "}\n", which
    pre = v[:pos["W"]]
    post = v[i_end:]
    opq = "int wq;   // k2_mgo: opaque copy of the warp index for the role chain (no CFG re-threading by LLVM)\n" \
          "asm(\"mov.b32 %0, %1;\" : \"=r\"(wq) : \"r\"(warp));\n"
    if _MGO_FORM == "chain":
        mid = opq + "if (warp != 0) " + body["TS"] + _mgo_chain(_MGO_ORDER, body)
    elif _MGO_FORM == "flip":
        rest = body["TS"] + "if (warp == CWARP) {\n" + body["C"] + "}\nif (warp < 4) {\n" + body["G"] + "}\n" + body["N"]
        mid = opq + "if (wq > 0) {   // k2_mgo flip: warps 1..19\n" + rest + "} else {   // k2_mgo flip: warp 0\n" + body["W"] + "}\n"
    elif _MGO_FORM == "flipchain":
        rest = body["TS"] + _mgo_chain(_MGO_ORDER, body)
        mid = opq + "if (wq > 0) {   // k2_mgo flipchain: warps 1..19\n" + rest + "} else {   // k2_mgo flipchain: warp 0\n" + body["W"] + "}\n"
    elif _MGO_FORM == "gflip":   # TS guarded, then warp 0 as the else-branch of the role split
        rest = "if (warp == CWARP) {\n" + body["C"] + "}\nif (warp < 4) {\n" + body["G"] + "}\n" + body["N"]
        mid = opq + "if (warp != 0) " + body["TS"] + "if (wq > 0) {   // k2_mgo gflip: warps 1..19\n" + rest + \
            "} else {   // k2_mgo gflip: warp 0\n" + body["W"] + "}\n"
    else:   # tail: base structure (warp 0 first, early return), C / G / N as a chain in the given order
        mid = "if (warp == 0) {\n" + body["W"] + "}\n" + body["TS"] + opq + _mgo_chain(_MGO_ORDER, body)
    out = head + pre + mid + post
    if _MGO_TWIN:
        out += "\n// k2_mgo rename twin %s\n" % _MGO_TWIN
    return out


if "t8" in _MGO_SPEC:
    mg_CUDA_SRC_T8 = _mgo_apply(mg_CUDA_SRC_T8, "t8")
_DSPLIT_MG = dict(_DSPLIT_MG)   # rebind (no in-place mutation of a shared dict)
for _mk in ("lo", "hot"):
    if _mk in _MGO_SPEC:
        _DSPLIT_MG[_mk] = _mgo_apply(_DSPLIT_MG[_mk], _mk)


# ====================================================================================================
# k2_pff layer (lane k2_pff, gen/gen_pffr.py --mods=lo twin ''): EXACT MG first-item (FFI) burst at ids-landing.
# Warp 0 counts its 32 local experts from the ids it loads itself (warp-0-private smem counts, zeroed pre-wait) and runs the
# module's own pick block before the first __syncthreads; the planner drops its pick. Outputs bitwise == base.
# ====================================================================================================
_PFF_MODS, _PFF_TWIN = ['lo'], ''
_PFF_NCH = {"t8": 2, "lo": 4, "hot": 8}   # id chunks of 32 = max T of the module * 8 / 32
_PFF_ZERO = "if (tid < 32) cnt[tid] = 0;\n"
_PFF_LS = "const int T = p.T, NF = T * 8;\nconst int ls = ld_cg_s32(p.lstart);\n"
_PFF_IDS = "#pragma unroll\nfor (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }\n__syncthreads();\n"
_PFF_P0 = "int nf0 = 0;\nif (p.epf) {\nint key = c > 0 ? ((c << 5) | (31 - lane)) : 0, km = 0;\n"
_PFF_P1 = "__syncwarp();\nint x = c;\n"


def _pff_apply(s, kind):
    nch = _PFF_NCH[kind]
    k0 = s.index("moe_main(const Params p) {")
    v = s[k0:]
    for a in (_PFF_ZERO, _PFF_LS, _PFF_IDS, _PFF_P0):
        if v.count(a) != 1:
            raise ValueError("k2_pff anchor (%s): %d x %r" % (kind, v.count(a), a[:50]))
    i0 = v.index(_PFF_P0)
    i1 = v.index(_PFF_P1, i0)
    pick = v[i0 + len("int nf0 = 0;\n"):i1]   # the module's own pick block "if (p.epf) { ... }\n"
    if not (pick.startswith("if (p.epf) {\n") and pick.endswith("}\n") and pick.count("bulk_g2s(") == 1 and "nf0 = nf;" in pick):
        raise ValueError("k2_pff pick block (%s) not recognised" % kind)
    if v.index(_PFF_IDS) > i0:
        raise ValueError("k2_pff: ids load after the pick (%s)" % kind)
    early = ("if (warp == 0 && NF <= 32 * %d) {   // k2_pff: exact first-item pick at ids-landing (warp-0 private counts + this module's pick)\n"
             "const unsigned FULL = 0xffffffffu;\n"
             "int* const pfc = cnt + 384;   // OFF_SCH + 1536: 32 warp-0-private counts (zeroed pre-wait with cnt[])\n"
             "int pfe[%d];\n"
             "pfe[0] = lane < NF ? ((v[0] - ls) & 255) : 255;\n"
             "#pragma unroll\n"
             "for (int j = 1; j < %d; ++j) { const int f = lane + 32 * j; pfe[j] = f < NF ? ((ld_cg_s32(p.ids + f) - ls) & 255) : 255; }\n"
             "__syncwarp();\n"
             "#pragma unroll\n"
             "for (int j = 0; j < %d; ++j) if (pfe[j] < 32) atomicAdd(pfc + pfe[j], 1);\n"
             "__syncwarp();\n"
             "const int c = pfc[lane];\n" % (nch, nch, nch, nch)) + pick + "}\n"
    v = v.replace(_PFF_IDS, _PFF_IDS[:-len("__syncthreads();\n")] + early + "__syncthreads();\n", 1)
    i0 = v.index(_PFF_P0)
    i1 = v.index(_PFF_P1, i0)
    v = v[:i0] + v[i1:]   # the planner's pick block moved to ids-landing
    v = v.replace(_PFF_ZERO, "if (tid < 32) { cnt[tid] = 0; cnt[384 + tid] = 0; }   // k2_pff: + warp-0 private counts\n", 1)
    v = v.replace(_PFF_LS, _PFF_LS + "int nf0 = 0;   // k2_pff: first-item stages issued at ids-landing\n", 1)
    s = s[:k0] + v
    if _PFF_TWIN:
        s += "\n// k2_pff rename twin %s\n" % _PFF_TWIN
    return s


if "t8" in _PFF_MODS:
    mg_CUDA_SRC_T8 = _pff_apply(mg_CUDA_SRC_T8, "t8")
_DSPLIT_MG = dict(_DSPLIT_MG)   # rebind (no in-place mutation of a shared dict)
if sorted(_DSPLIT_MG) != ["hot", "lo"]:
    raise ValueError("k2_pff: _DSPLIT_MG kinds %r" % sorted(_DSPLIT_MG))
for _pk in ("lo", "hot"):
    if _pk in _PFF_MODS:
        _DSPLIT_MG[_pk] = _pff_apply(_DSPLIT_MG[_pk], _pk)
