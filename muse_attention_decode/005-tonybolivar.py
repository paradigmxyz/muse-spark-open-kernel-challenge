# okc: problem=muse_attention_decode
"""Gated attention for Muse Spark Open: QK-norm, RoPE on sliding layers, FP8 cache write, paged attention and the gated
output norm. Kernels chosen by shape: a fused split-K family (cluster combine) and a warp-specialized family (wgmma over
the FP8 cache)."""
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline
ROPE_THETA = 500_000.0
class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


ATTN_FLAGS = 6
SW1 = 1
_SW1_PROF = None
VERIFY_FULL = "ws2"
VERIFY_SL = "ws2"
ATTN3_CUDA = r"""
#define SW13_F 0
#define SW13_S 0
#define SW13_C 0
#define SW13_L 0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <type_traits>
#include <math.h>
#include <stdexcept>
#include <string>
namespace cg = cooperative_groups;
#define DEV __device__ __forceinline__
#ifndef MU
#define MU 8
#endif
#ifndef DMU
#define DMU 8
#endif
#define PROF_MARK(k) do { } while (0)
#define PROF_C0() do { } while (0)
#define PROF_C(k) do { } while (0)
#define PROF_V(k, v) do { } while (0)
#define PCLK() 0ll
#define CYC_DECL(n) do { } while (0)
#define CYC(k) do { } while (0)
#define CYC_DUMP(base, n, cond) do { } while (0)
#define PT_DECL() do { } while (0)
#define PT(k) do { } while (0)
#define PTG(k) do { } while (0)
#define PTF(k) do { } while (0)
#define PTN(k) do { } while (0)
#define HMARK(slot, v) do { } while (0)
#define FLAG_QKV_F32 1
#define FLAG_Q_HP 2
#define WS2S 8
#define FLAG_PDL 4
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
struct Params {
const void* qkv;
const long long* cache_loc;
const int* seq_lens;
const int* page_table;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
__nv_bfloat16* out;
float* ws_o;
float* ws_lse;
int* counters;
unsigned long long* prof;
int B, L, Hq, Hkv, page_size, max_pages, window, nsplit, cl, rope, flags, ps_lg;
unsigned ps_m, l_m, ns_m;
int ps_s, l_s, ns_s;
float sm_scale;
};
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV int mdiv(int n, unsigned m, int s) { return (int)((__umulhi((unsigned)n, m) + (unsigned)n) >> s); }
DEV int pg_div(const Params& p, int n) { return mdiv(n, p.ps_m, p.ps_s); }
DEV void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v)); }
DEV uint64_t mkdesc(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | lo; }
DEV void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
DEV void cp_async4(uint32_t dst, const void* src, bool valid) {
int sz = valid ? 4 : 0;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(sz));
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEV void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
DEV void f8x4_f16(uint32_t r, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }"
: "=r"(lo), "=r"(hi) : "r"(r));
}
DEV uint32_t pack_fp8x4(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
DEV uint32_t movm(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
DEV float ex2(float x) {
float r;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int N> DEV void fence_regs(float* r) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> DEV void fence_u32(uint32_t* r) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
DEV uint64_t gmma_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
uint64_t d = 0;
d |= (uint64_t)((saddr & 0x3FFFFu) >> 4);
d |= (uint64_t)((lbo & 0x3FFFFu) >> 4) << 16;
d |= (uint64_t)((sbo & 0x3FFFFu) >> 4) << 32;
d |= (uint64_t)swz << 62;
return d;
}
DEV void wgmma64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
DEV void wgmma64x2(float* d, const uint32_t* a, const uint32_t* b, uint64_t desc0, uint64_t desc1, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%32,%33,%34,%35}, %40, p, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"{%36,%37,%38,%39}, %41, 1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
"l"(desc0), "l"(desc1), "r"(scale_d)
: "memory");
}
DEV void wgmma72x2(float* d, const uint32_t* a, const uint32_t* b, uint64_t desc0, uint64_t desc1) {
asm volatile(
"{\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%36,%37,%38,%39}, %44, 1, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
"{%40,%41,%42,%43}, %45, 1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
"+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
"l"(desc0), "l"(desc1)
: "memory");
}
DEV void wgmma64x2_ss(float* d, uint64_t da0, uint64_t db0, uint64_t da1, uint64_t db1, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"%32, %33, p, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
"%34, %35, 1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(da0), "l"(db0), "l"(da1), "l"(db1), "r"(scale_d)
: "memory");
}
DEV void mbar_init(uint64_t* b, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
DEV void mbar_arrive(uint64_t* b) {
asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(smem_u32(b)) : "memory");
}
DEV void cp_async_mbar_arrive(uint64_t* b) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
DEV void mbar_wait(uint64_t* b, int parity) {
const uint32_t a = smem_u32(b);
uint32_t ok = 0;
do {
asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
} while (!ok);
}
DEV void mbar_wait_u(uint32_t a, int parity) {
uint32_t ok = 0;
do {
asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
} while (!ok);
}
DEV void mbar_arrive_u(uint32_t a) {
asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory");
}
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int N> DEV void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DEV void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }
DEV float bf2f(uint32_t u, int hi) { return __uint_as_float(hi ? (u & 0xffff0000u) : (u << 16)); }
DEV uint4 ldg_nc16(const void* p) {
uint4 r;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
template <int R>
struct ProLoad {
uint4 u[R], u2[R];
long long crow[R];
};
template <int THREADS, int R>
DEV void prologue_load(const Params& p, int b, int hp, bool write, int qtok, ProLoad<R>& pl, int nqtok = 1) {
const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
constexpr int GROUPS = THREADS / 8;
const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll
for (int i = 0; i < R; ++i) {
const int task = grp + i * GROUPS;
pl.crow[i] = 0;
pl.u[i] = make_uint4(0, 0, 0, 0);
pl.u2[i] = make_uint4(0, 0, 0, 0);
if (task < total) {
int j, kind, idx;
if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
const int col = kind == 0 ? (hp * 16 + idx) * 64
: (kind == 1 ? p.Hq * 64 + (hp * 2 + idx) * 64 : p.Hq * 64 + p.Hkv * 64 + (hp * 2 + idx) * 64);
const size_t el = (size_t)(b * L + j) * stride + col + sub * 8;
if (p.flags & FLAG_QKV_F32) {
pl.u[i] = ldg_nc16((const float*)p.qkv + el);
pl.u2[i] = ldg_nc16((const float*)p.qkv + el + 4);
} else {
pl.u[i] = ldg_nc16((const __nv_bfloat16*)p.qkv + el);
}
if (kind != 0 && write) pl.crow[i] = p.cache_loc[b * L + j];
}
}
}
template <int THREADS>
DEV void rope_table(const Params& p, int p0, float invf, float* rope_s) {
if (!p.rope) return;
#pragma unroll 1
for (int i = threadIdx.x; i < p.L * 32; i += THREADS) {
const int j = i >> 5, f = i & 31;
const float ang = (float)(p0 + j) * invf;
float sn, cs;
sincosf(ang, &sn, &cs);
rope_s[j * 64 + f] = cs;
rope_s[j * 64 + 32 + f] = sn;
}
}
template <int THREADS, int R, bool QF16>
DEV void prologue_compute(const Params& p, int hp, bool write, int qtok, const ProLoad<R>& pl, const float* rope_s,
float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s,
int nqtok = 1) {
const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
constexpr int GROUPS = THREADS / 8;
const unsigned mask = 0xFFu << ((tid & 31) & ~7);
const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
float x[R][8], ss[R];
#pragma unroll
for (int i = 0; i < R; ++i) {
if (p.flags & FLAG_QKV_F32) {
x[i][0] = __uint_as_float(pl.u[i].x); x[i][1] = __uint_as_float(pl.u[i].y); x[i][2] = __uint_as_float(pl.u[i].z);
x[i][3] = __uint_as_float(pl.u[i].w); x[i][4] = __uint_as_float(pl.u2[i].x); x[i][5] = __uint_as_float(pl.u2[i].y);
x[i][6] = __uint_as_float(pl.u2[i].z); x[i][7] = __uint_as_float(pl.u2[i].w);
} else {
x[i][0] = bf2f(pl.u[i].x, 0); x[i][1] = bf2f(pl.u[i].x, 1); x[i][2] = bf2f(pl.u[i].y, 0); x[i][3] = bf2f(pl.u[i].y, 1);
x[i][4] = bf2f(pl.u[i].z, 0); x[i][5] = bf2f(pl.u[i].z, 1); x[i][6] = bf2f(pl.u[i].w, 0); x[i][7] = bf2f(pl.u[i].w, 1);
}
float s = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) s += x[i][k] * x[i][k];
ss[i] = s;
}
PTF(22);
#pragma unroll
for (int o = 1; o < 8; o <<= 1)
#pragma unroll
for (int i = 0; i < R; ++i) ss[i] += __shfl_xor_sync(mask, ss[i], o);
PTF(23);
#pragma unroll
for (int i = 0; i < R; ++i) {
const int task = grp + i * GROUPS;
if (task >= total) continue;
int j, kind, idx;
if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
float* xv = x[i];
if (kind != 2) {
const float r = rsqrtf(ss[i] * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] *= r;
if (p.rope) {
const float4 c4 = *(const float4*)(rope_s + j * 64 + sub * 4);
const float4 s4 = *(const float4*)(rope_s + j * 64 + 32 + sub * 4);
const float cs[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float e = xv[2 * k], o = xv[2 * k + 1];
xv[2 * k] = e * cs[k] - o * sn[k];
xv[2 * k + 1] = e * sn[k] + o * cs[k];
}
}
}
if (kind != 0) {
const float sc = kind == 1 ? ksc : vsc;
const uint32_t sb = __float_as_uint(sc);
if ((sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u) {
const float rs = 1.f / sc;
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] *= rs;
} else {
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] = xv[k] / sc;
}
}
if (kind == 0 && QF16) {
uint4 qh;
qh.x = pack_h2(xv[0], xv[1]); qh.y = pack_h2(xv[2], xv[3]); qh.z = pack_h2(xv[4], xv[5]); qh.w = pack_h2(xv[6], xv[7]);
*(uint4*)(q_s + task * 128 + sub * 16) = qh;
continue;
}
uint2 pk;
pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
const int qr = j * 8 + (idx & 7);
const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((((sub >> 1) ^ ((qr >> 1) & 3))) << 4) + (sub & 1) * 8;
uint8_t* dst = kind == 0 ? q_s + qoff : (kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 8;
*(uint2*)dst = pk;
if (kind == 0 && (p.flags & FLAG_Q_HP)) {
uint32_t h0, h1, h2, h3;
f8x4_f16(pk.x, h0, h1);
f8x4_f16(pk.y, h2, h3);
const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
const float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2)), f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
uint2 lo;
lo.x = pack_fp8x4(xv[0] - f0.x, xv[1] - f0.y, xv[2] - f1.x, xv[3] - f1.y);
lo.y = pack_fp8x4(xv[4] - f2.x, xv[5] - f2.y, xv[6] - f3.x, xv[7] - f3.y);
*(uint2*)(qlo_s + qoff) = lo;
}
if (kind != 0 && write) {
uint8_t* gdst = (kind == 1 ? p.k_cache : p.v_cache) + (size_t)pl.crow[i] * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 8;
*(uint2*)gdst = pk;
}
}
PTF(24);
}
template <int THREADS, int R, bool QF16>
DEV void prologue_compute_r(const Params& p, int hp, bool write, int qtok, const ProLoad<R>& pl, const float* rope_s,
float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s,
int nqtok = 1) {
const int tid = threadIdx.x, sub = tid & 7, grp = tid >> 3;
constexpr int GROUPS = THREADS / 8;
const unsigned mask = 0xFFu << ((tid & 31) & ~7);
const int L = p.L, nq = qtok >= 0 ? 16 * nqtok : L * 16, nkv = L * 2, total = nq + 2 * nkv;
#pragma unroll 1
for (int i = 0; i < R; ++i) {
const int task = grp + i * GROUPS;
if (task >= total) break;
uint4 u = pl.u[0], u2 = pl.u2[0];
long long crow = pl.crow[0];
#pragma unroll
for (int j = 1; j < R; ++j)
if (i == j) { u = pl.u[j]; u2 = pl.u2[j]; crow = pl.crow[j]; }
float xv[8];
if (p.flags & FLAG_QKV_F32) {
xv[0] = __uint_as_float(u.x); xv[1] = __uint_as_float(u.y); xv[2] = __uint_as_float(u.z); xv[3] = __uint_as_float(u.w);
xv[4] = __uint_as_float(u2.x); xv[5] = __uint_as_float(u2.y); xv[6] = __uint_as_float(u2.z); xv[7] = __uint_as_float(u2.w);
} else {
xv[0] = bf2f(u.x, 0); xv[1] = bf2f(u.x, 1); xv[2] = bf2f(u.y, 0); xv[3] = bf2f(u.y, 1);
xv[4] = bf2f(u.z, 0); xv[5] = bf2f(u.z, 1); xv[6] = bf2f(u.w, 0); xv[7] = bf2f(u.w, 1);
}
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) ss += xv[k] * xv[k];
ss += __shfl_xor_sync(mask, ss, 1);
ss += __shfl_xor_sync(mask, ss, 2);
ss += __shfl_xor_sync(mask, ss, 4);
int j, kind, idx;
if (task < nq) { kind = 0; j = (qtok >= 0 ? qtok : 0) + (task >> 4); idx = task & 15; }
else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
if (kind != 2) {
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] *= r;
if (p.rope) {
const float4 c4 = *(const float4*)(rope_s + j * 64 + sub * 4);
const float4 s4 = *(const float4*)(rope_s + j * 64 + 32 + sub * 4);
const float cs[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float e = xv[2 * k], o = xv[2 * k + 1];
xv[2 * k] = e * cs[k] - o * sn[k];
xv[2 * k + 1] = e * sn[k] + o * cs[k];
}
}
}
if (kind != 0) {
const float sc = kind == 1 ? ksc : vsc;
const uint32_t sb = __float_as_uint(sc);
if ((sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u) {
const float rs = 1.f / sc;
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] *= rs;
} else {
#pragma unroll
for (int k = 0; k < 8; ++k) xv[k] = xv[k] / sc;
}
}
if (kind == 0 && QF16) {
uint4 qh;
qh.x = pack_h2(xv[0], xv[1]); qh.y = pack_h2(xv[2], xv[3]); qh.z = pack_h2(xv[4], xv[5]); qh.w = pack_h2(xv[6], xv[7]);
*(uint4*)(q_s + task * 128 + sub * 16) = qh;
continue;
}
uint2 pk;
pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
const int qr = j * 8 + (idx & 7);
const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((((sub >> 1) ^ ((qr >> 1) & 3))) << 4) + (sub & 1) * 8;
uint8_t* dst = kind == 0 ? q_s + qoff : (kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 8;
*(uint2*)dst = pk;
if (kind == 0 && (p.flags & FLAG_Q_HP)) {
uint32_t h0, h1, h2, h3;
f8x4_f16(pk.x, h0, h1);
f8x4_f16(pk.y, h2, h3);
const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
const float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&h2)), f3 = __half22float2(*reinterpret_cast<__half2*>(&h3));
uint2 lo;
lo.x = pack_fp8x4(xv[0] - f0.x, xv[1] - f0.y, xv[2] - f1.x, xv[3] - f1.y);
lo.y = pack_fp8x4(xv[4] - f2.x, xv[5] - f2.y, xv[6] - f3.x, xv[7] - f3.y);
*(uint2*)(qlo_s + qoff) = lo;
}
if (kind != 0 && write) {
uint8_t* gdst = (kind == 1 ? p.k_cache : p.v_cache) + (size_t)crow * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 8;
*(uint2*)gdst = pk;
}
}
}
template <int ROWS>
DEV void prefetch_gate(const Params& p, int b, int hp, int q, int CL, int tok0) {
const int RPC = ROWS / CL;
const int tid = threadIdx.x;
if (tid < RPC) {
const int r = q * RPC + tid;
const int tok = tok0 + (r >> 4);
if (tok < p.L) {
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const size_t gel = (size_t)(b * p.L + tok) * stride + (p.Hq + 2 * p.Hkv) * 64 + (hp * 16 + (r & 15)) * 64;
const void* gate = (p.flags & FLAG_QKV_F32) ? (const void*)((const float*)p.qkv + gel)
: (const void*)((const __nv_bfloat16*)p.qkv + gel);
asm volatile("prefetch.global.L2 [%0];" :: "l"(gate));
if (p.flags & FLAG_QKV_F32) asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)gate + 128));
}
}
}
template <int THREADS, int ROWS>
DEV void preload_gate(const Params& p, int b, int hp, int q, int CL, int tok0, uint8_t* gate_s, int gcap) {
const int RPC = ROWS >> (31 - __clz(CL));
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32, cpr = rowb >> 4;
if (gate_s == nullptr || RPC * rowb > gcap) return;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll 1
for (int c = threadIdx.x; c < RPC * cpr; c += THREADS) {
const int rr = c >> (3 + f32), ch = c & (cpr - 1);
const int r = q * RPC + rr;
const int tok = tok0 + (r >> 4);
if (tok < p.L) {
const size_t gel = (size_t)(b * p.L + tok) * stride + (p.Hq + 2 * p.Hkv) * 64 + (hp * 16 + (r & 15)) * 64;
cp_async16(smem_u32(gate_s + rr * rowb + ch * 16), (const uint8_t*)p.qkv + gel * (2 << f32) + ch * 16);
}
}
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV uint32_t mapa_u32(uint32_t a, int rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
return r;
}
DEV void st_async4(uint32_t a, float4 v, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),
"r"(__float_as_uint(v.w)), "r"(bar) : "memory");
}
DEV void st_async1(uint32_t a, float v, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
:: "r"(a), "r"(__float_as_uint(v)), "r"(bar) : "memory");
}
DEV void mbar_expect(uint64_t* b, uint32_t bytes) {
asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint64_t* b, int parity) {
const uint32_t a = smem_u32(b);
uint32_t ok = 0;
do {
asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
} while (!ok);
}
DEV void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV float4 ld_dsm4(uint32_t a) {
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
return v;
}
DEV float ld_dsm(uint32_t a) {
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a));
return v;
}
DEV void finalize4(const Params& p, int b, int hp, int r, int c, float4 v, float vsc, const uint8_t* grow, bool ok) {
v.x *= vsc; v.y *= vsc; v.z *= vsc; v.w *= vsc;
float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
if (!ok) return;
const int tok = r >> 4, qh = hp * 16 + (r & 15);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
float g[4];
if (p.flags & FLAG_QKV_F32) {
const float4 gf = *(const float4*)(grow + c * 16);
g[0] = gf.x; g[1] = gf.y; g[2] = gf.z; g[3] = gf.w;
} else {
const uint2 gu = *(const uint2*)(grow + c * 8);
g[0] = bf2f(gu.x, 0); g[1] = bf2f(gu.x, 1); g[2] = bf2f(gu.y, 0); g[3] = bf2f(gu.y, 1);
}
const float y0 = __fdividef(v.x * rn, 1.f + __expf(-g[0]));
const float y1 = __fdividef(v.y * rn, 1.f + __expf(-g[1]));
const float y2 = __fdividef(v.z * rn, 1.f + __expf(-g[2]));
const float y3 = __fdividef(v.w * rn, 1.f + __expf(-g[3]));
__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
uint2 st;
st.x = *reinterpret_cast<uint32_t*>(&o01);
st.y = *reinterpret_cast<uint32_t*>(&o23);
*(uint2*)(p.out + (size_t)(b * p.L + tok) * (p.Hq * 64) + qh * 64 + 4 * c) = st;
}
DEV void combine_dsm(uint32_t po, uint32_t pls, int r, int c, int CL, float4& a, float& lse) {
float mx = -INFINITY, sum = 0.f;
a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int s0 = 0; s0 < CL; s0 += 8) {
float4 v[8];
float lv[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int s = s0 + u < CL ? s0 + u : s0;
v[u] = ld_dsm4(mapa_u32(po, s) + (r * 16 + c) * 16);
lv[u] = s0 + u < CL ? ld_dsm(mapa_u32(pls, s) + r * 4) : -INFINITY;
}
float bm = mx;
#pragma unroll
for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < 8; ++u) {
const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
}
}
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}
template <int NB, int N> DEV void csync() { if (NB == 0) __syncthreads(); else named_bar(NB, N); }
template <int THREADS, int ROWS, int NB = 0>
DEV void finish(const Params& p, int b, int hp, int tok0, const float* part_o, const float* part_lse,
const uint8_t* gate_s, int gcap, float vsc, float* scr) {
const int tid0 = threadIdx.x;
const bool in = tid0 < THREADS;
const int CL = p.cl, lg = 31 - __clz(CL);
const int q = (int)(blockIdx.x & (CL - 1));
const int RPC = ROWS >> lg;
const int r0 = q * RPC;
const int NI = RPC * 16;
const int nrnd = (NI + THREADS - 1) / THREADS;
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
const int nclu = p.nsplit >> lg;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const int unit = blockIdx.y * gridDim.z + hp;
const int clu = blockIdx.x >> lg;
const size_t base = (size_t)unit * nclu;
__shared__ int s_last;
auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
return gsm ? gate_s + rr * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
};
cluster_arrive();
cluster_wait();
PROF_MARK(5);
PROF_C(9);
const uint32_t po = smem_u32(part_o), pls = smem_u32(part_lse);
#pragma unroll 1
for (int k = 0; k < nrnd; ++k) {
const int i = k * THREADS + tid0;
if (!in || k * THREADS + (tid0 & ~31) >= NI) continue;
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
float4 a;
float lse;
if (CL > 1) {
combine_dsm(po, pls, r, c, CL, a, lse);
} else {
a = ((const float4*)part_o)[r * 16 + c];
lse = part_lse[r];
}
const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
if (nclu == 1) {
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
} else if ((i >> 4) < RPC) {
__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
}
}
PROF_C(10);
cluster_arrive_relaxed();
PROF_MARK(7);
PROF_C(12);
if (nclu > 1) {
__threadfence();
csync<NB, THREADS>();
if (tid0 == 0) {
const int prev = atomicAdd(p.counters + unit * 16 + q, 1);
s_last = prev == nclu - 1;
}
csync<NB, THREADS>();
if (s_last) {
__threadfence();
int G = 1;
const int per = (nclu + G - 1) / G;
#pragma unroll 1
for (int k = 0; k < nrnd; ++k) {
const int i = G > 1 ? tid0 % NI : k * THREADS + tid0;
const int part = G > 1 ? tid0 / NI : 0;
if (!in || (G == 1 && k * THREADS + (tid0 & ~31) >= NI) || part >= G) continue;
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
const int kb = part * per, ke = min(nclu, kb + per);
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int k0 = kb; k0 < ke; k0 += MU) {
float lv[MU];
float4 ov[MU];
#pragma unroll
for (int u = 0; u < MU; ++u) {
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k0 + u < ke) {
lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * ROWS + r);
ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * ROWS + r) * 64) + c);
}
}
float bm = mx;
#pragma unroll
for (int u = 0; u < MU; ++u) bm = fmaxf(bm, lv[u]);
const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < MU; ++u) {
const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += w; a.x += w * ov[u].x; a.y += w * ov[u].y; a.z += w * ov[u].z; a.w += w * ov[u].w;
}
}
if (G > 1) {
float* e = scr + (part * NI + i) * 8;
*(float4*)e = a;
e[4] = mx;
e[5] = sum;
continue;
}
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
}
if (G > 1) {
csync<NB, THREADS>();
if (in && (tid0 & ~31) < NI) {
const int i = tid0 < NI ? tid0 : 0;
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
float mx = -INFINITY;
for (int g = 0; g < G; ++g) mx = fmaxf(mx, scr[(g * NI + i) * 8 + 4]);
float sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int g = 0; g < G; ++g) {
const float* e = scr + (g * NI + i) * 8;
const float w = e[4] == -INFINITY ? 0.f : ex2(e[4] - mx);
const float4 v = *(const float4*)e;
sum += w * e[5]; a.x += w * v.x; a.y += w * v.y; a.z += w * v.z; a.w += w * v.w;
}
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = tid0 < NI && (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
}
}
if (tid0 == 0) p.counters[unit * 16 + q] = 0;
}
}
PROF_C(13);
cluster_wait();
PROF_C(14);
}
DEV void st_dsm_u32(uint32_t a, uint32_t v) { asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEV void st_dsm_f32(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
DEV void push_partial(const float* o, float m, float l, int pr, int r, int src, int CL, int t, int jsel,
uint32_t fin_u, uint32_t finl_u) {
const int lg = 31 - __clz(CL);
const int RPC = 128 >> lg;
const int q = r >> (7 - lg);
const int slot = (src * 2 + pr) * RPC + (r - q * RPC);
const float inv = l > 0.f ? 1.f / l : 0.f;
const uint32_t rb = mapa_u32(fin_u + slot * 128, q);
#pragma unroll
for (int j = 0; j < 8; ++j)
st_dsm_u32(rb + ((j ^ (slot & 7)) << 4) + 4 * t, pack_h2(o[4 * j + jsel] * inv, o[4 * j + jsel + 1] * inv));
if (t == 0) st_dsm_f32(mapa_u32(finl_u + slot * 4, q), l > 0.f ? m + __log2f(l) : -INFINITY);
}
DEV void unpack8_e4m3(uint2 v, float* f) {
uint32_t h0, h1, h2, h3;
f8x4_f16(v.x, h0, h1);
f8x4_f16(v.y, h2, h3);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&h2));
const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&h3));
f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y; f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}
DEV void nk_spin_partial(const Params& p, int q, int RPC, int r0, int R, const uint8_t* qw_s, const uint8_t* knew_s,
const uint8_t* vnew_s, float nscale, float* nko, float* nkl, int tb = 32) {
const int u = (int)threadIdx.x - tb;
const int rr = u >> 3, c8 = u & 7;
if (rr >= R) return;
const unsigned mask = 0xFFu << (threadIdx.x & 24);
const int r = q * RPC + r0 + rr;
const int tok = r >> 4, qh = r & 15, e = qh >> 3, qrow = tok * 8 + (qh & 7);
const int qoff = 4096 * e + qrow * 64 + (((c8 >> 1) ^ ((qrow >> 1) & 3)) << 4) + (c8 & 1) * 8;
float qf[8];
unpack8_e4m3(*(const uint2*)(qw_s + qoff), qf);
if (p.flags & FLAG_Q_HP) {
float ql[8];
unpack8_e4m3(*(const uint2*)(qw_s + 8192 + qoff), ql);
#pragma unroll
for (int d = 0; d < 8; ++d) qf[d] += ql[d];
}
float sj[8];
#pragma unroll
for (int j = 0; j < 8; ++j) {
float kf[8];
unpack8_e4m3(*(const uint2*)(knew_s + j * 128 + e * 64 + c8 * 8), kf);
float acc = 0.f;
#pragma unroll
for (int d = 0; d < 8; ++d) acc = fmaf(qf[d], kf[d], acc);
sj[j] = acc;
}
#pragma unroll
for (int o = 1; o < 8; o <<= 1)
#pragma unroll
for (int j = 0; j < 8; ++j) sj[j] += __shfl_xor_sync(mask, sj[j], o);
float mn = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const bool vis = j <= tok && j < p.L && (p.window <= 0 || j > tok - p.window);
sj[j] = vis ? sj[j] * nscale : -INFINITY;
mn = fmaxf(mn, sj[j]);
}
float ln = 0.f, o8[8];
#pragma unroll
for (int d = 0; d < 8; ++d) o8[d] = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (sj[j] != -INFINITY) {
const float w = ex2(sj[j] - mn);
float vf[8];
unpack8_e4m3(*(const uint2*)(vnew_s + j * 128 + e * 64 + c8 * 8), vf);
ln += w;
#pragma unroll
for (int d = 0; d < 8; ++d) o8[d] = fmaf(w, vf[d], o8[d]);
}
}
const float inv = ln > 0.f ? 1.f / ln : 0.f;
float4* dstp = (float4*)(nko + rr * 64 + c8 * 8);
dstp[0] = make_float4(o8[0] * inv, o8[1] * inv, o8[2] * inv, o8[3] * inv);
dstp[1] = make_float4(o8[4] * inv, o8[5] * inv, o8[6] * inv, o8[7] * inv);
if (c8 == 0) nkl[rr] = ln > 0.f ? mn + __log2f(ln) + 7.f : -INFINITY;
}
template <int THREADS, int CLT, bool NKP = false>
DEV void finish_push(const Params& p, int b, int hp, const uint8_t* fin_s, const float* fin_lse, const uint8_t* gate_s,
int gcap, float vsc, float* scr, const uint8_t* nqw = nullptr, const uint8_t* nkn = nullptr,
const uint8_t* nvn = nullptr, float nsc = 0.f, float* nko = nullptr, float* nkl = nullptr, bool nkdone = false) {
constexpr int NS = 2 * CLT;
constexpr int RPC = 128 / CLT;
constexpr int NI = RPC * 16;
const int tid0 = threadIdx.x;
const int q = (int)(blockIdx.x % CLT);
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
const int nclu = p.nsplit / CLT;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const int unit = blockIdx.y * gridDim.z + hp;
const int clu = blockIdx.x / CLT;
const size_t base = (size_t)unit * nclu;
float* wt_s = scr;
float* rlse_s = scr + 256;
float* wg_s = scr + 512;
auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
return gsm ? gate_s + rr * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
};
if (tid0 < 256) {
const int rl = tid0 / NS, sidx = tid0 % NS;
const float ls = fin_lse[sidx * RPC + rl];
float mx = ls;
#pragma unroll
for (int o = 1; o < NS; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
const float wv = ls == -INFINITY ? 0.f : ex2(ls - mx);
float sum = wv;
#pragma unroll
for (int o = 1; o < NS; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
wt_s[sidx * RPC + rl] = sum > 0.f ? wv / sum : 0.f;
if (sidx == 0) rlse_s[rl] = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}
named_bar(7, THREADS);
#pragma unroll 1
for (int i0 = 0; i0 < NI; i0 += THREADS) {
const int i = i0 + tid0;
if (i0 + (tid0 & ~31) >= NI) continue;
const bool in = i < NI;
const int rl = in ? (i >> 4) : 0, c = i & 15;
uint2 h[NS];
#pragma unroll
for (int sidx = 0; sidx < NS; ++sidx) {
const int slot = sidx * RPC + rl;
h[sidx] = *(const uint2*)(fin_s + slot * 128 + ((((c >> 1) ^ (slot & 7))) << 4) + (c & 1) * 8);
}
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int sidx = 0; sidx < NS; ++sidx) {
const float wv = wt_s[sidx * RPC + rl];
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h[sidx].x));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h[sidx].y));
a.x += wv * f0.x; a.y += wv * f0.y; a.z += wv * f1.x; a.w += wv * f1.y;
}
const int r = q * RPC + rl;
const bool ok = in && (r >> 4) < p.L;
if (nclu == 1) {
finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
} else if (in) {
__stcg((float4*)(p.ws_o + ((base + clu) * 128 + r) * 64) + c, a);
if (c == 0) __stcg(p.ws_lse + (base + clu) * 128 + r, rlse_s[rl]);
}
}
PTF(25);
if (nclu > 1) {
named_bar(7, THREADS);
PTF(26);
const int r0 = clu * RPC / nclu, r1 = (clu + 1) * RPC / nclu;
if (tid0 == 0) {
int* cnt = p.counters + unit * 16 + q;
int old, v;
asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
const int target = (old / nclu + 1) * nclu;
do {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
} while (v - target < 0);
} else {
if constexpr (NKP) {
if (nqw != nullptr && tid0 >= 32 && !nkdone) {
nk_spin_partial(p, q, RPC, r0, r1 - r0, nqw, nkn, nvn, nsc, nko, nkl);
PTN(28);
}
}
}
named_bar(7, THREADS);
PTF(27);
const int NO = (r1 - r0) * 16;
#pragma unroll 1
for (int i0 = 0; i0 < NO; i0 += THREADS) {
const int i = i0 + tid0;
if (i0 + (tid0 & ~31) >= NO) continue;
const bool in = i < NO;
const int rl = r0 + (in ? (i >> 4) : 0), c = i & 15;
const int r = q * RPC + rl;
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
if constexpr (NKP) {
if (nqw != nullptr && in) {
mx = nkl[rl - r0];
sum = 1.f;
a = *(const float4*)(nko + (rl - r0) * 64 + 4 * c);
}
}
#pragma unroll 1
for (int k0 = 0; k0 < nclu; k0 += DMU) {
float lv[DMU];
float4 ov[DMU];
#pragma unroll
for (int u = 0; u < DMU; ++u) {
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k0 + u < nclu) {
lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * 128 + r);
ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * 128 + r) * 64) + c);
}
}
float bm = mx;
#pragma unroll
for (int u = 0; u < DMU; ++u) bm = fmaxf(bm, lv[u]);
const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < DMU; ++u) {
const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
}
}
const float inv = sum > 0.f ? 1.f / sum : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = in && (r >> 4) < p.L;
if (tid0 == 0) PTF(29);
finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
}
PTF(30);
}
}
template <int THREADS>
DEV void finish_push_rt(const Params& p, int b, int hp, const uint8_t* fin_s, const float* fin_lse, const uint8_t* gate_s,
int gcap, float vsc, float* scr, const int CLT) {
const int lgc = 31 - __clz(CLT);
const int NS = 2 * CLT;
const int RPC = 128 >> lgc;
const int NI = RPC * 16;
const int tid0 = threadIdx.x;
const int q = (int)(blockIdx.x & (CLT - 1));
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
const int nclu = p.nsplit / CLT;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const int unit = blockIdx.y * gridDim.z + hp;
const int clu = blockIdx.x / CLT;
const size_t base = (size_t)unit * nclu;
float* wt_s = scr;
float* rlse_s = scr + 256;
float* wg_s = scr + 512;
auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
return gsm ? gate_s + rr * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
};
if (tid0 < 256) {
const int rl = tid0 >> (lgc + 1), sidx = tid0 & (NS - 1);
const float ls = fin_lse[sidx * RPC + rl];
float mx = ls;
#pragma unroll 1
for (int o = 1; o < NS; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
const float wv = ls == -INFINITY ? 0.f : ex2(ls - mx);
float sum = wv;
#pragma unroll 1
for (int o = 1; o < NS; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
wt_s[sidx * RPC + rl] = sum > 0.f ? wv / sum : 0.f;
if (sidx == 0) rlse_s[rl] = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}
named_bar(7, THREADS);
#pragma unroll 1
for (int i0 = 0; i0 < NI; i0 += THREADS) {
const int i = i0 + tid0;
if (i0 + (tid0 & ~31) >= NI) continue;
const bool in = i < NI;
const int rl = in ? (i >> 4) : 0, c = i & 15;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int s0 = 0; s0 < NS; s0 += 8) {
uint2 h[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int slot = (s0 + u) * RPC + rl;
if (s0 + u < NS) h[u] = *(const uint2*)(fin_s + slot * 128 + ((((c >> 1) ^ (slot & 7))) << 4) + (c & 1) * 8);
}
#pragma unroll
for (int u = 0; u < 8; ++u) {
if (s0 + u < NS) {
const float wv = wt_s[(s0 + u) * RPC + rl];
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h[u].x));
const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h[u].y));
a.x += wv * f0.x; a.y += wv * f0.y; a.z += wv * f1.x; a.w += wv * f1.y;
}
}
}
const int r = q * RPC + rl;
const bool ok = in && (r >> 4) < p.L;
if (nclu == 1) {
finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
} else if (in) {
__stcg((float4*)(p.ws_o + ((base + clu) * 128 + r) * 64) + c, a);
if (c == 0) __stcg(p.ws_lse + (base + clu) * 128 + r, rlse_s[rl]);
}
}
PTF(25);
if (nclu > 1) {
named_bar(7, THREADS);
PTF(26);
if (tid0 == 0) {
int* cnt = p.counters + unit * 16 + q;
int old, v;
asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
const int target = (old / nclu + 1) * nclu;
do {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
} while (v - target < 0);
}
named_bar(7, THREADS);
PTF(27);
const int r0 = clu * RPC / nclu, r1 = (clu + 1) * RPC / nclu;
const int NO = (r1 - r0) * 16;
#pragma unroll 1
for (int i0 = 0; i0 < NO; i0 += THREADS) {
const int i = i0 + tid0;
if (i0 + (tid0 & ~31) >= NO) continue;
const bool in = i < NO;
const int rl = r0 + (in ? (i >> 4) : 0), c = i & 15;
const int r = q * RPC + rl;
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int k0 = 0; k0 < nclu; k0 += DMU) {
float lv[DMU];
float4 ov[DMU];
#pragma unroll
for (int u = 0; u < DMU; ++u) {
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k0 + u < nclu) {
lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * 128 + r);
ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * 128 + r) * 64) + c);
}
}
float bm = mx;
#pragma unroll
for (int u = 0; u < DMU; ++u) bm = fmaxf(bm, lv[u]);
const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < DMU; ++u) {
const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
}
}
const float inv = sum > 0.f ? 1.f / sum : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = in && (r >> 4) < p.L;
if (tid0 == 0) PTF(29);
finalize4(p, b, hp, r, c, a, vsc, grow_of(rl, r, ok), ok);
}
PTF(30);
}
}
DEV void combine_loc(const float* ro, const float* rl, int rr, int c, int CL, int RPC, float4& a, float& lse) {
float mx = -INFINITY, sum = 0.f;
a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int s0 = 0; s0 < CL; s0 += 8) {
float4 v[8];
float lv[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int s = s0 + u < CL ? s0 + u : CL - 1;
v[u] = *(const float4*)(ro + (s * RPC + rr) * 64 + 4 * c);
lv[u] = s0 + u < CL ? rl[s * RPC + rr] : -INFINITY;
}
float bm = mx;
#pragma unroll
for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < 8; ++u) {
const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
}
}
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
}
#define SXBK 1
DEV void sx_red4(float* a, float x, float y, float z, float w) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEV void sx_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }
template <int THREADS, int ROWS>
DEV void sx_bk_fin(const Params& p, int b, int hp, int tok0, float* pb, const uint8_t* gate_s, int gcap, float vsc) {
__shared__ int s_bk_last;
const int tid0 = threadIdx.x;
const int unit = blockIdx.y * gridDim.z + hp;
float* ga = p.ws_o + (size_t)unit * ROWS * 72;
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
if (tid0 == 0) {
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(ga), "r"(smem_u32(pb)), "r"(ROWS * 72 * 4) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
asm volatile("fence.proxy.async.global;" ::: "memory");
int prev;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16) : "memory");
s_bk_last = prev == (int)gridDim.x - 1;
}
__syncthreads();
if (!s_bk_last) return;
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && ROWS * rowb <= gcap;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll 1
for (int i = tid0; i < ROWS * 16; i += THREADS) {
const int r = i >> 4, c = i & 15;
float4 a = __ldcg((const float4*)(ga + r * 72) + c);
const float lv = __ldcg(ga + r * 72 + 64);
const float inv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = tok0 + (r >> 4) < p.L;
const uint8_t* grow = gsm ? gate_s + r * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow, ok);
__stcg((float4*)(ga + r * 72) + c, make_float4(0.f, 0.f, 0.f, 0.f));
if (c < 2) __stcg((float4*)(ga + r * 72 + 64) + c, make_float4(0.f, 0.f, 0.f, 0.f));
}
if (tid0 == 0) p.counters[unit * 16] = 0;
}
template <int THREADS, int ROWS, int BK = 0>
DEV void finish_dec(const Params& p, int b, int hp, int tok0, const float* recv_o, const float* recv_lse,
const uint8_t* gate_s, int gcap, float vsc, uint64_t* bar) {
const int tid0 = threadIdx.x;
const int CL = p.cl, lg = 31 - __clz(CL);
const int q = (int)(blockIdx.x & (CL - 1));
const int RPC = ROWS >> lg;
const int r0 = q * RPC;
const int NI = RPC * 16;
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
const int nclu = p.nsplit >> lg;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const int unit = blockIdx.y * gridDim.z + hp;
const int clu = blockIdx.x >> lg;
const size_t base = (size_t)unit * nclu;
__shared__ int s_last;
auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
return gsm ? gate_s + rr * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
};
if ((tid0 & ~31) < NI) {
mbar_wait_cl(bar, 0);
PROF_C(9);
#pragma unroll 1
for (int i = tid0; (i & ~31) < NI; i += THREADS) {
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
float4 a;
float lse;
combine_loc(recv_o, recv_lse, rr, c, CL, RPC, a, lse);
const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
if (nclu == 1) {
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
} else if ((i >> 4) < RPC) {
if constexpr (BK == 2) {
float* ga = p.ws_o + ((size_t)unit * ROWS + r) * 72;
const float f = lse == -INFINITY ? 0.f : ex2(fminf(lse, 126.f));
sx_red4(ga + 4 * c, a.x * f, a.y * f, a.z * f, a.w * f);
if (c == 0) sx_red1(ga + 64, f);
} else {
__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
}
}
}
}
PROF_C(10);
if (nclu > 1) {
__syncthreads();
if (tid0 == 0) {
int prev;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16 + q) : "memory");
s_last = prev == nclu - 1;
}
__syncthreads();
if (s_last) {
if constexpr (BK == 2) {
#pragma unroll 1
for (int i = tid0; (i & ~31) < NI; i += THREADS) {
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
float* ga = p.ws_o + ((size_t)unit * ROWS + r) * 72;
float4 a = __ldcg((const float4*)ga + c);
const float lv = __ldcg(ga + 64);
const float inv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
if ((i >> 4) < RPC) { __stcg((float4*)ga + c, make_float4(0.f, 0.f, 0.f, 0.f)); if (c == 0) __stcg(ga + 64, 0.f); }
}
} else {
#pragma unroll 1
for (int i = tid0; (i & ~31) < NI; i += THREADS) {
const int rr = (i >> 4) < RPC ? (i >> 4) : 0, c = i & 15;
const int r = r0 + rr;
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int k0 = 0; k0 < nclu; k0 += MU) {
float lv[MU];
float4 ov[MU];
#pragma unroll
for (int u = 0; u < MU; ++u) {
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k0 + u < nclu) {
lv[u] = __ldcg(p.ws_lse + (base + k0 + u) * ROWS + r);
ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k0 + u) * ROWS + r) * 64) + c);
}
}
float bm = mx;
#pragma unroll
for (int u = 0; u < MU; ++u) bm = fmaxf(bm, lv[u]);
const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < MU; ++u) {
const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += w; a.x += w * ov[u].x; a.y += w * ov[u].y; a.z += w * ov[u].z; a.w += w * ov[u].w;
}
}
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = (i >> 4) < RPC && tok0 + (r >> 4) < p.L;
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok);
}
}
if (tid0 == 0) p.counters[unit * 16 + q] = 0;
}
}
PROF_C(13);
}
template <int THREADS, int ROWS, int PW>
DEV void finish_dec_f(const Params& p, int b, int hp, int tok0, const float* recv_o, const float* recv_lse,
const uint8_t* gate_s, int gcap, float vsc, uint64_t* bar) {
const int tid0 = threadIdx.x, wq = tid0 >> 5, lane = tid0 & 31, h = lane >> 4, c = lane & 15;
const int CL = p.cl, lg = 31 - __clz(CL);
const int q = (int)(blockIdx.x & (CL - 1));
const int RPC = ROWS >> lg;
const int r0 = q * RPC;
const int NP = CL * PW;
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int rowb = 128 << f32;
const bool gsm = gate_s != nullptr && RPC * rowb <= gcap;
const int nclu = p.nsplit >> lg;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const int unit = blockIdx.y * gridDim.z + hp;
const int clu = blockIdx.x >> lg;
const size_t base = (size_t)unit * nclu;
__shared__ int s_last;
auto grow_of = [&](int rr, int r, bool ok) -> const uint8_t* {
return gsm ? gate_s + rr * rowb
: (const uint8_t*)p.qkv + ((size_t)(b * p.L + (ok ? tok0 + (r >> 4) : 0)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
};
auto fold = [&](float& mx, float& sum, float4& a, const float* lv, const float4* v) {
float bm = mx;
#pragma unroll
for (int u = 0; u < 8; ++u) bm = fmaxf(bm, lv[u]);
const float sc = (mx == -INFINITY) ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < 8; ++u) {
const float w = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += w; a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
}
};
auto merge2 = [&](float& mx, float& sum, float4& a) {
const float mo = __shfl_xor_sync(0xffffffffu, mx, 16);
const float so = __shfl_xor_sync(0xffffffffu, sum, 16);
float4 ao;
ao.x = __shfl_xor_sync(0xffffffffu, a.x, 16);
ao.y = __shfl_xor_sync(0xffffffffu, a.y, 16);
ao.z = __shfl_xor_sync(0xffffffffu, a.z, 16);
ao.w = __shfl_xor_sync(0xffffffffu, a.w, 16);
const float M = fmaxf(mx, mo);
const float w1 = mx == -INFINITY ? 0.f : ex2(mx - M);
const float w2 = mo == -INFINITY ? 0.f : ex2(mo - M);
sum = sum * w1 + so * w2;
a.x = a.x * w1 + ao.x * w2; a.y = a.y * w1 + ao.y * w2; a.z = a.z * w1 + ao.z * w2; a.w = a.w * w1 + ao.w * w2;
mx = M;
};
if (wq < RPC) {
mbar_wait_cl(bar, 0);
#pragma unroll 1
for (int rr = wq; rr < RPC; rr += THREADS / 32) {
const int r = r0 + rr;
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int k0 = h; k0 < NP; k0 += 16) {
float4 v[8];
float lv[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int s = k0 + 2 * u;
const int sc = s < NP ? s : k0;
v[u] = *(const float4*)(recv_o + (sc * RPC + rr) * 64 + 4 * c);
lv[u] = s < NP ? recv_lse[sc * RPC + rr] : -INFINITY;
}
fold(mx, sum, a, lv, v);
}
merge2(mx, sum, a);
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const float lse = sum > 0.f ? mx + __log2f(sum) : -INFINITY;
const bool ok = tok0 + (r >> 4) < p.L;
if (nclu == 1) {
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok && h == 0);
} else if (h == 0) {
__stcg((float4*)(p.ws_o + ((base + clu) * ROWS + r) * 64) + c, a);
if (c == 0) __stcg(p.ws_lse + (base + clu) * ROWS + r, lse);
}
}
}
if (nclu > 1) {
__syncthreads();
if (tid0 == 0) {
int prev;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prev) : "l"(p.counters + unit * 16 + q) : "memory");
s_last = prev == nclu - 1;
}
__syncthreads();
if (s_last) {
if (wq < RPC) {
#pragma unroll 1
for (int rr = wq; rr < RPC; rr += THREADS / 32) {
const int r = r0 + rr;
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int k0 = h; k0 < nclu; k0 += 16) {
float lv[8];
float4 ov[8];
#pragma unroll
for (int u = 0; u < 8; ++u) {
const int k = k0 + 2 * u;
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k < nclu) {
lv[u] = __ldcg(p.ws_lse + (base + k) * ROWS + r);
ov[u] = __ldcg((const float4*)(p.ws_o + ((base + k) * ROWS + r) * 64) + c);
}
}
fold(mx, sum, a, lv, ov);
}
merge2(mx, sum, a);
const float inv = sum > 0.f ? __fdividef(1.f, sum) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
const bool ok = tok0 + (r >> 4) < p.L;
finalize4(p, b, hp, r + tok0 * 16, c, a, vsc, grow_of(rr, r, ok), ok && h == 0);
}
}
if (tid0 == 0) p.counters[unit * 16 + q] = 0;
}
}
}
template <int WARPS, int S, bool TS, int NT, bool SL, int BK>
__device__ __forceinline__ void attn_decode_body(const Params& p) {
PROF_MARK(0);
PROF_C0();
constexpr bool SW13W = WARPS == 8;
constexpr bool SW13F = SW13_F && SW13W;
constexpr bool SW13S = SW13_S && SW13W;
constexpr bool SW13C = SW13_C;
constexpr bool SW13L = SW13_L && SW13W && S == 2;
extern __shared__ __align__(1024) uint8_t smem[];
constexpr int TB = 32 * 256;
constexpr int PR = 2 * S;
constexpr int ROWS = 16 * NT;
uint8_t* kv_s = smem;
int* pidx_s = (int*)(smem + WARPS * S * TB);
uint8_t* q_s = (uint8_t*)(pidx_s + WARPS * PR * 32);
constexpr int LT = TS ? 8 : 1;
constexpr int GCAP = (WARPS == 4 && S == 2) ? 1024 : 2048;
uint8_t* knew_s = q_s + ROWS * 128;
uint8_t* vnew_s = knew_s + LT * 128;
float* rope_s = (float*)(vnew_s + LT * 128);
uint8_t* gate_s = (uint8_t*)(rope_s + LT * 64);
float* part_o = (float*)(gate_s + GCAP);
float* part_lse = part_o + ROWS * 64 * (SW13L ? WARPS : 1);
constexpr int OS = 68;
float (*m_s)[ROWS] = (float (*)[ROWS])(kv_s + WARPS * ROWS * OS * 4);
float (*l_s)[ROWS] = m_s + WARPS;
__shared__ uint64_t cmb_bar;
if (threadIdx.x == 0) { mbar_init(&cmb_bar, 1); mbar_expect(&cmb_bar, ROWS * 260 * (SW13L ? WARPS : 1)); fence_mbar_init(); }
if constexpr (SW13C && BK != 1) { __syncwarp(); cluster_arrive_relaxed(); }
const int ngrp = p.L / NT;
const int split = blockIdx.x, b = NT == 1 ? mdiv(blockIdx.y, p.l_m, p.l_s) : blockIdx.y / ngrp, jq = (blockIdx.y - b * ngrp) * NT, hp = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int W = SL ? p.window : 0;
const int p0 = p.seq_lens[b];
const int kend = p0 + jq + NT;
const int kstart = W > 0 ? max(0, p0 + jq - W + 1) : 0;
const bool writer = split == 0 && jq == 0;
const int nk = kend - kstart;
const int ntiles = (nk + 31) >> 5;
const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
const int nt = (T1 - T0 - warp + WARPS - 1) / WARPS;
const int* ptb = p.page_table + (size_t)b * p.max_pages;
const int ps = p.page_size;
const size_t rowb = (size_t)p.Hkv * 64;
const uint8_t* kbase = p.k_cache + hp * 128;
const uint8_t* vbase = p.v_cache + hp * 128;
uint8_t* my_kv = kv_s + warp * S * TB;
int* my_pidx = pidx_s + warp * PR * 32;
auto tile_lo = [&](int i) { return kstart + ((T0 + warp + i * WARPS) << 5); };
auto issue_pidx = [&](int i) {
if (i < nt) {
const int pos = tile_lo(i) + lane;
const bool ok = pos < kend;
cp_async4(smem_u32(my_pidx + (i % PR) * 32 + lane), ptb + (ok ? pg_div(p, pos) : 0), ok);
}
};
auto issue_kv = [&](int i, int mode) {
if (i < nt) {
const int lo = tile_lo(i);
uint8_t* kt = my_kv + (i % S) * TB;
uint8_t* vt = kt + 4096;
const int* pi = my_pidx + (i % PR) * 32;
const int ch = lane & 7;
if (mode != 2) {
#pragma unroll
for (int r = 0; r < 8; ++r) {
const int key = (lane >> 3) + 4 * r;
const int pos = lo + key;
if (pos < p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
const size_t row = (size_t)pi[key] * ps + (pos - pg_div(p, pos) * ps);
cp_async16(smem_u32(kt + off), kbase + row * rowb + ch * 16);
cp_async16(smem_u32(vt + off), vbase + row * rowb + ch * 16);
}
}
}
if (mode != 1 && lo + 32 > p0) {
#pragma unroll 1
for (int r = 0; r < 8; ++r) {
const int key = (lane >> 3) + 4 * r;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 k4 = make_uint4(0, 0, 0, 0), v4 = k4;
if (pos < kend) {
k4 = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
v4 = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = k4;
*(uint4*)(vt + off) = v4;
}
}
}
}
};
constexpr bool R1I = WARPS == 8 && !SL && !TS && NT == 1;
if constexpr (!R1I) griddep_launch();
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
constexpr int PRR = ((TS ? 16 * NT + 4 * 8 : 20) * 8 + WARPS * 32 - 1) / (WARPS * 32);
ProLoad<PRR> pl;
const bool early = !(SL && (TS));
constexpr bool LP1 = WARPS == 4 && !TS && SL;
if constexpr (LP1) {
#pragma unroll
for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
}
if (early) griddep_wait();
if (early) {
prologue_load<WARPS * 32, PRR>(p, b, hp, writer, jq, pl, NT);
preload_gate<WARPS * 32, ROWS>(p, b, hp, split & (p.cl - 1), p.cl, jq, gate_s, GCAP);
}
if constexpr (!LP1) {
#pragma unroll
for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
}
#pragma unroll
for (int i = 0; i < S - 1; ++i) {
cp_wait<S - 2>();
__syncwarp();
issue_pidx(i + S - 1);
issue_kv(i, 1);
cp_commit();
}
PROF_C(1);
griddep_wait();
if (!early) {
prologue_load<WARPS * 32, PRR>(p, b, hp, writer, jq, pl, NT);
preload_gate<WARPS * 32, ROWS>(p, b, hp, split & (p.cl - 1), p.cl, jq, gate_s, GCAP);
}
PROF_C(2);
rope_table<WARPS * 32>(p, p0, invf, rope_s);
__syncthreads();
PROF_C(3);
prologue_compute<WARPS * 32, PRR, true>(p, hp, writer, jq, pl, rope_s, ksc, vsc, q_s, nullptr, knew_s, vnew_s, NT);
__syncthreads();
PROF_C(4);
#pragma unroll
for (int i = 0; i < S - 1; ++i) issue_kv(i, 2);
PROF_MARK(1);
PROF_C(5);
uint32_t qb[NT][2][4][2];
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint2 qq = *(const uint2*)(q_s + (tk * 16 + e * 8 + g) * 128 + (16 * s + 4 * t) * 2);
qb[tk][e][s][0] = qq.x;
qb[tk][e][s][1] = qq.y;
}
float m[2][NT][2], l[2][NT][2], o[2][NT][4][4];
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk) {
m[e][tk][0] = m[e][tk][1] = -INFINITY;
l[e][tk][0] = l[e][tk][1] = 0.f;
#pragma unroll
for (int dg = 0; dg < 4; ++dg)
#pragma unroll
for (int c = 0; c < 4; ++c) o[e][tk][dg][c] = 0.f;
}
const float scale = p.sm_scale * ksc * 1.4426950408889634f;
for (int i = 0; i < nt; ++i) {
cp_wait<S - 2>();
__syncwarp();
if (i == 0) { PROF_MARK(2); PROF_C(6); }
issue_pidx(i + 2 * S - 2);
issue_kv(i + S - 1, 0);
cp_commit();
const uint8_t* kt = my_kv + (i % S) * TB;
const uint8_t* vt = kt + 4096;
const int lo = tile_lo(i);
float sc[2][2][NT][4];
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
for (int tk = 0; tk < NT; ++tk) sc[e][mt][tk][0] = sc[e][mt][tk][1] = sc[e][mt][tk][2] = sc[e][mt][tk][3] = 0.f;
#pragma unroll
for (int sp = 0; sp < 2; ++sp) {
const int key = 16 * mt + (lane & 7) + ((lane >> 3) & 1) * 8;
const int seg = 4 * e + 2 * sp + (lane >> 4);
uint32_t r0, r1, r2, r3, a0, a1, a2, a3, c0, c1, c2, c3;
ldsm_x4(smem_u32(kt + key * 128 + ((seg ^ (key & 7)) << 4)), r0, r1, r2, r3);
f8x4_f16(r0, a0, a2);
f8x4_f16(r1, a1, a3);
f8x4_f16(r2, c0, c2);
f8x4_f16(r3, c1, c3);
#pragma unroll
for (int tk = 0; tk < NT; ++tk) {
mma16816(sc[e][mt][tk], a0, a1, a2, a3, qb[tk][e][2 * sp][0], qb[tk][e][2 * sp][1]);
mma16816(sc[e][mt][tk], c0, c1, c2, c3, qb[tk][e][2 * sp + 1][0], qb[tk][e][2 * sp + 1][1]);
}
}
}
const bool need_mask = NT == 1 ? (lo + 32 > kend) : ((lo + 32 > p0 + jq + 1) || (W > 0 && lo < kstart + NT));
if (need_mask) {
#pragma unroll
for (int tk = 0; tk < NT; ++tk) {
const int qend = p0 + jq + tk + 1;
const int qbeg = W > 0 ? p0 + jq + tk - W + 1 : -1;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const int kp = lo + 16 * mt + g;
const bool ok0 = kp < qend && kp >= qbeg, ok1 = kp + 8 < qend && kp + 8 >= qbeg;
#pragma unroll
for (int e = 0; e < 2; ++e) {
if (!ok0) { sc[e][mt][tk][0] = -INFINITY; sc[e][mt][tk][1] = -INFINITY; }
if (!ok1) { sc[e][mt][tk][2] = -INFINITY; sc[e][mt][tk][3] = -INFINITY; }
}
}
}
}
float mx[2][NT][2];
bool need = false;
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
mx[e][tk][q] = fmaxf(fmaxf(sc[e][0][tk][q], sc[e][0][tk][2 + q]), fmaxf(sc[e][1][tk][q], sc[e][1][tk][2 + q])) * scale;
need |= mx[e][tk][q] > m[e][tk][q] + 8.f;
}
if (__any_sync(0xffffffffu, need)) {
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
float v = mx[e][tk][q];
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
const float mn = fmaxf(m[e][tk][q], v);
const float ms = mn == -INFINITY ? 0.f : mn;
const float al = ex2(m[e][tk][q] - ms);
m[e][tk][q] = mn;
l[e][tk][q] *= al;
#pragma unroll
for (int dg = 0; dg < 4; ++dg) { o[e][tk][dg][q] *= al; o[e][tk][dg][2 + q] *= al; }
}
}
uint32_t pb[2][NT][2][2];
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk) {
const float n0 = m[e][tk][0] == -INFINITY ? 0.f : -m[e][tk][0];
const float n1 = m[e][tk][1] == -INFINITY ? 0.f : -m[e][tk][1];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const float p0v = ex2(fmaf(sc[e][mt][tk][0], scale, n0));
const float p1v = ex2(fmaf(sc[e][mt][tk][1], scale, n1));
const float p2v = ex2(fmaf(sc[e][mt][tk][2], scale, n0));
const float p3v = ex2(fmaf(sc[e][mt][tk][3], scale, n1));
l[e][tk][0] += p0v + p2v;
l[e][tk][1] += p1v + p3v;
pb[e][tk][mt][0] = movm(pack_h2(p0v, p1v));
pb[e][tk][mt][1] = movm(pack_h2(p2v, p3v));
}
}
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int dg = 0; dg < 4; ++dg) {
const int c = 4 * e + dg;
uint32_t r0, r1, r2, r3, a0, a1, a2, a3, c0, c1, c2, c3;
ldsm_x4_t(smem_u32(vt + lane * 128 + ((c ^ (lane & 7)) << 4)), r0, r1, r2, r3);
f8x4_f16(prmt(r0, 0, 0x3120), a0, a1);
f8x4_f16(prmt(r1, 0, 0x3120), a2, a3);
f8x4_f16(prmt(r2, 0, 0x3120), c0, c1);
f8x4_f16(prmt(r3, 0, 0x3120), c2, c3);
#pragma unroll
for (int tk = 0; tk < NT; ++tk) {
mma16816(o[e][tk][dg], a0, a1, a2, a3, pb[e][tk][0][0], pb[e][tk][0][1]);
mma16816(o[e][tk][dg], c0, c1, c2, c3, pb[e][tk][1][0], pb[e][tk][1][1]);
}
}
}
cp_commit();
cp_wait<0>();
if constexpr (R1I) griddep_launch();
if constexpr (!SW13C && BK != 1) cluster_arrive_relaxed();
PROF_MARK(3);
PROF_C(7);
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
float v = l[e][tk][q];
v += __shfl_xor_sync(0xffffffffu, v, 4);
v += __shfl_xor_sync(0xffffffffu, v, 8);
v += __shfl_xor_sync(0xffffffffu, v, 16);
l[e][tk][q] = v;
}
if constexpr (SW13L) {
{
const int CL = p.cl, lg = 31 - __clz(CL);
const int RPC = ROWS >> lg;
constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
const int qs = (int)(blockIdx.x & (CL - 1));
float* o_w = (float*)(kv_s + warp * (S * TB));
float* ls_w = o_w + ROWS * OS;
__syncwarp();
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
const int row = tk * 16 + e * 8 + 2 * t + q;
const float lv = l[e][tk][q];
const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
if (g == 0) ls_w[row] = lv > 0.f ? m[e][tk][q] + __log2f(lv) : -INFINITY;
#pragma unroll
for (int dg = 0; dg < 4; ++dg)
*(float2*)(o_w + row * OS + 16 * dg + 2 * g) = make_float2(o[e][tk][dg][q] * iv, o[e][tk][dg][q + 2] * iv);
}
__syncwarp();
cluster_wait();
const int c13 = lane & 15;
const uint32_t bar0 = smem_u32(&cmb_bar);
#pragma unroll
for (int k = 0; k < ROWS / 2; ++k) {
const int row = (lane >> 4) + 2 * k;
const int own = row >> (LR - lg), rr = row & (RPC - 1);
const int slot = (qs * WARPS + warp) * RPC + rr;
const uint32_t bar = mapa_u32(bar0, own);
st_async4(mapa_u32(smem_u32(part_o + slot * 64 + 4 * c13), own), *(const float4*)(o_w + row * OS + 4 * c13), bar);
if (c13 == 0) st_async1(mapa_u32(smem_u32(part_lse + slot), own), ls_w[row], bar);
}
}
} else if constexpr (SW13S) {
__syncwarp();
float* o_w = (float*)(kv_s + warp * (S * TB));
if (g == 0) {
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
o_w[ROWS * OS + tk * 16 + e * 8 + 2 * t + q] = m[e][tk][q];
o_w[ROWS * OS + ROWS + tk * 16 + e * 8 + 2 * t + q] = l[e][tk][q];
}
}
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int dg = 0; dg < 4; ++dg)
#pragma unroll
for (int q = 0; q < 2; ++q)
*(float2*)(o_w + (tk * 16 + e * 8 + 2 * t + q) * OS + 16 * dg + 2 * g) =
make_float2(o[e][tk][dg][q], o[e][tk][dg][q + 2]);
__syncthreads();
{
constexpr int DPT = ROWS * 64 / (WARPS * 32);
constexpr int TPR = 64 / DPT;
const int r = tid / TPR, d0 = (tid % TPR) * DPT;
float M = -INFINITY;
#pragma unroll
for (int w = 0; w < WARPS; ++w) M = fmaxf(M, ((const float*)(kv_s + w * (S * TB)))[ROWS * OS + r]);
float acc[DPT];
#pragma unroll
for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
float Ls = 0.f;
#pragma unroll
for (int w = 0; w < WARPS; ++w) {
const float* ow = (const float*)(kv_s + w * (S * TB));
const float mw = ow[ROWS * OS + r];
const float wt = (mw == -INFINITY) ? 0.f : ex2(mw - M);
Ls += wt * ow[ROWS * OS + ROWS + r];
#pragma unroll
for (int i = 0; i < DPT; i += 4) {
const float4 v = *(const float4*)(ow + r * OS + d0 + i);
acc[i] += wt * v.x; acc[i + 1] += wt * v.y; acc[i + 2] += wt * v.z; acc[i + 3] += wt * v.w;
}
}
const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
const float lse = Ls > 0.f ? M + __log2f(Ls) : -INFINITY;
constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
const int CL = p.cl, lg = 31 - __clz(CL);
const int RPC = ROWS >> lg;
const int own = r >> (LR - lg), rr = r & (RPC - 1);
const int qs = (int)(blockIdx.x & (CL - 1));
cluster_wait();
const uint32_t bar = mapa_u32(smem_u32(&cmb_bar), own);
const uint32_t dst = mapa_u32(smem_u32(part_o + (qs * RPC + rr) * 64 + d0), own);
#pragma unroll
for (int i = 0; i < DPT; i += 4)
st_async4(dst + i * 4, make_float4(acc[i] * inv, acc[i + 1] * inv, acc[i + 2] * inv, acc[i + 3] * inv), bar);
if (d0 == 0) st_async1(mapa_u32(smem_u32(part_lse + qs * RPC + rr), own), lse, bar);
}
} else {
__syncthreads();
float* o_s = (float*)kv_s;
if (g == 0) {
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int q = 0; q < 2; ++q) {
m_s[warp][tk * 16 + e * 8 + 2 * t + q] = m[e][tk][q];
l_s[warp][tk * 16 + e * 8 + 2 * t + q] = l[e][tk][q];
}
}
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int tk = 0; tk < NT; ++tk)
#pragma unroll
for (int dg = 0; dg < 4; ++dg)
#pragma unroll
for (int q = 0; q < 2; ++q)
*(float2*)(o_s + (warp * ROWS + tk * 16 + e * 8 + 2 * t + q) * OS + 16 * dg + 2 * g) =
make_float2(o[e][tk][dg][q], o[e][tk][dg][q + 2]);
__syncthreads();
{
constexpr int DPT = ROWS * 64 / (WARPS * 32);
constexpr int TPR = 64 / DPT;
const int r = tid / TPR, d0 = (tid % TPR) * DPT;
float M = -INFINITY;
#pragma unroll
for (int w = 0; w < WARPS; ++w) M = fmaxf(M, m_s[w][r]);
float acc[DPT];
#pragma unroll
for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
float Ls = 0.f;
#pragma unroll
for (int w = 0; w < WARPS; ++w) {
const float wt = (m_s[w][r] == -INFINITY) ? 0.f : ex2(m_s[w][r] - M);
Ls += wt * l_s[w][r];
#pragma unroll
for (int i = 0; i < DPT; i += 4) {
const float4 v = *(const float4*)(o_s + (w * ROWS + r) * OS + d0 + i);
acc[i] += wt * v.x; acc[i + 1] += wt * v.y; acc[i + 2] += wt * v.z; acc[i + 3] += wt * v.w;
}
}
if constexpr (BK == 1) {
float* pb = (float*)(kv_s + 36864);
const float f = M == -INFINITY ? 0.f : ex2(fminf(M, 126.f));
#pragma unroll
for (int i = 0; i < DPT; i += 4) *(float4*)(pb + r * 72 + d0 + i) = make_float4(acc[i] * f, acc[i + 1] * f, acc[i + 2] * f, acc[i + 3] * f);
if (d0 == 0) { *(float4*)(pb + r * 72 + 64) = make_float4(Ls * f, 0.f, 0.f, 0.f); *(float4*)(pb + r * 72 + 68) = make_float4(0.f, 0.f, 0.f, 0.f); }
sx_bk_fin<WARPS * 32, ROWS>(p, b, hp, jq, pb, gate_s, GCAP, vsc);
return;
}
const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
const float lse = Ls > 0.f ? M + __log2f(Ls) : -INFINITY;
constexpr int LR = ROWS >= 64 ? 6 : (ROWS >= 32 ? 5 : 4);
const int CL = p.cl, lg = 31 - __clz(CL);
const int RPC = ROWS >> lg;
const int own = r >> (LR - lg), rr = r & (RPC - 1);
const int qs = (int)(blockIdx.x & (CL - 1));
cluster_wait();
const uint32_t bar = mapa_u32(smem_u32(&cmb_bar), own);
const uint32_t dst = mapa_u32(smem_u32(part_o + (qs * RPC + rr) * 64 + d0), own);
#pragma unroll
for (int i = 0; i < DPT; i += 4)
st_async4(dst + i * 4, make_float4(acc[i] * inv, acc[i + 1] * inv, acc[i + 2] * inv, acc[i + 3] * inv), bar);
if (d0 == 0) st_async1(mapa_u32(smem_u32(part_lse + qs * RPC + rr), own), lse, bar);
}
}
PROF_MARK(4);
PROF_C(8);
if constexpr (SW13F || SW13L) finish_dec_f<WARPS * 32, ROWS, SW13L ? WARPS : 1>(p, b, hp, jq, part_o, part_lse, gate_s, GCAP, vsc, &cmb_bar);
else finish_dec<WARPS * 32, ROWS, BK>(p, b, hp, jq, part_o, part_lse, gate_s, GCAP, vsc, &cmb_bar);
PROF_MARK(6);
}
template <int WARPS, int S, bool TS, int NT, bool SL>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? (S == 2 ? 3 : 2) : 1) attn_decode(Params p) {
attn_decode_body<WARPS, S, TS, NT, SL, 0>(p);
}
template <int WARPS, int S, bool TS, int NT, bool SL, int BK>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? (S == 2 ? 3 : 2) : 1) attn_decode_bk(Params p) {
attn_decode_body<WARPS, S, TS, NT, SL, BK>(p);
}
template <int S, bool SL>
__global__ void __launch_bounds__(256, 2) attn_verify_wg(Params p) {
PROF_MARK(0);
PROF_C0();
extern __shared__ __align__(1024) uint8_t smem[];
constexpr int TK = 64;
constexpr int TB = TK * 256;
constexpr int PR = 2 * S;
uint8_t* kv_s = smem;
constexpr int VTB = 72 * 64;
uint8_t* vt_s = smem + S * TB;
uint8_t* qw_s = vt_s + 4 * VTB;
int* pidx_s = (int*)(qw_s + 4 * 4096);
uint8_t* q_s = vt_s;
uint8_t* qlo_s = q_s + 8 * 16 * 64;
uint8_t* knew_s = (uint8_t*)(pidx_s + PR * TK);
uint8_t* vnew_s = knew_s + 8 * 128;
float* rope_s = (float*)(vnew_s + 8 * 128);
uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int e = warp >> 2, w = warp & 3;
const int L = p.L;
const int p0 = p.seq_lens[b];
const int kend = p0 + L;
const int W = SL ? p.window : 0;
const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
const int nk = kend - kstart;
const int ntiles = (nk + TK - 1) / TK;
const int T0 = (int)((unsigned)(ntiles * split) / (unsigned)p.nsplit);
const int T1 = (int)((unsigned)(ntiles * (split + 1)) / (unsigned)p.nsplit);
const int nt = T1 - T0;
const int* ptb = p.page_table + (size_t)b * p.max_pages;
const int ps = p.page_size;
const size_t rowb = (size_t)p.Hkv * 64;
const uint8_t* kbase = p.k_cache + hp * 128;
const uint8_t* vbase = p.v_cache + hp * 128;
auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
const int lg = p.ps_lg, pmask = ps - 1;
const int fkey = tid >> 3, fch = tid & 7;
const uint32_t fsoff = fkey * 128 + ((fch ^ (fkey & 7)) << 4);
const uint8_t* fkb = kbase + fch * 16;
const uint8_t* fvb = vbase + fch * 16;
auto issue_fast = [&](int i, int lo) {
const int* pi = pidx_s + (i % PR) * TK;
const uint32_t kt = smem_u32(kv_s + (i % S) * TB) + fsoff;
int r0 = pi[fkey], r1 = pi[fkey + 32];
if (lg > 0) { r0 = (r0 << lg) | ((lo + fkey) & pmask); r1 = (r1 << lg) | ((lo + fkey + 32) & pmask); }
const size_t o0 = (size_t)r0 * rowb, o1 = (size_t)r1 * rowb;
cp_async16(kt, fkb + o0);
cp_async16(kt + TK * 128, fvb + o0);
cp_async16(kt + 32 * 128, fkb + o1);
cp_async16(kt + TK * 128 + 32 * 128, fvb + o1);
};
auto issue_pidx = [&](int i) {
if (i < nt && tid < TK) {
const int pos = tile_lo(i) + tid;
const bool ok = pos < kend;
cp_async4(smem_u32(pidx_s + (i % PR) * TK + tid), ptb + (ok ? pg_div(p, pos) : 0), ok);
}
};
auto issue_kv = [&](int i, int mode) {
if (i < nt) {
const int lo = tile_lo(i);
uint8_t* kt = kv_s + (i % S) * TB;
uint8_t* vt = kt + TK * 128;
const int* pi = pidx_s + (i % PR) * TK;
#pragma unroll
for (int r = 0; r < TK * 8 / 256; ++r) {
const int c = tid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
if (pos < p0) {
if (mode != 2) {
const size_t row = (size_t)pi[key] * ps + (pos - pg_div(p, pos) * ps);
cp_async16(smem_u32(kt + off), kbase + row * rowb + ch * 16);
cp_async16(smem_u32(vt + off), vbase + row * rowb + ch * 16);
}
} else if (mode != 1) {
if (pos < kend) {
*(uint4*)(kt + off) = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
*(uint4*)(vt + off) = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
} else {
*(uint4*)(kt + off) = make_uint4(0, 0, 0, 0);
*(uint4*)(vt + off) = make_uint4(0, 0, 0, 0);
}
}
}
}
};
griddep_launch();
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
ProLoad<5> pl;
const bool early = !SL && !(p.flags & FLAG_PDL);
auto pro_fill = [&]() {
if (L < 8)
for (int i = tid; i < 4 * 4096 / 16; i += 256) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
for (int i = tid; i < 4 * 512 / 16; i += 256)
*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
};
#pragma unroll 1
for (int i = 0; i < S - 1; ++i) { issue_pidx(i); cp_commit(); }
if (early) {
prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
pro_fill();
rope_table<256>(p, p0, invf, rope_s);
__syncthreads();
prologue_compute_r<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
}
#pragma unroll 1
for (int i = 0; i < S - 1; ++i) {
cp_wait<S - 2>();
__syncthreads();
issue_pidx(i + S - 1);
issue_kv(i, 1);
cp_commit();
}
PROF_C(1);
griddep_wait();
if (!early) {
prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
pro_fill();
}
PROF_C(2);
if (!early) rope_table<256>(p, p0, invf, rope_s);
__syncthreads();
PROF_C(3);
if (!early) prologue_compute_r<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
__syncthreads();
PROF_C(4);
#pragma unroll 1
for (int i = 0; i < S - 1; ++i) issue_kv(i, 2);
PROF_MARK(1);
PROF_C(5);
const int tokA = 2 * w, tokB = 2 * w + 1;
fence_async_smem();
float mA = -INFINITY, mB = -INFINITY;
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
float o[36], sacc[32];
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const float scale = p.sm_scale * ksc * 1.4426950408889634f;
const int qposA = p0 + tokA, qposB = p0 + tokB;
const uint32_t vt_base = smem_u32(vt_s + e * 2 * VTB);
CYC_DECL(8);
for (int i = 0; i < nt; ++i) {
CYC(7);
cp_wait<S - 2>();
CYC(0);
fence_async_smem();
__syncthreads();
CYC(1);
if (i == 0) { PROF_MARK(2); PROF_C(6); }
const uint8_t* kt = kv_s + (i % S) * TB;
const uint8_t* vt = kt + TK * 128;
const int lo = tile_lo(i);
const uint32_t kaddr = smem_u32(kt) + 64 * e;
const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
if (p.flags & FLAG_Q_HP)
wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
CYC(2);
issue_pidx(i + 2 * S - 2);
{
const int j = i + S - 1;
if (j < nt) {
const int lj = tile_lo(j);
if (lg >= 0 && lj + TK <= p0) issue_fast(j, lj); else issue_kv(j, 0);
}
}
cp_commit();
CYC(3);
{
uint8_t* vtb = vt_s + e * 2 * VTB + (i & 1) * VTB;
const int c = 4 * e + w;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
const int d0 = 16 * w + 2 * g;
const int sw = (d0 >> 1) & 3;
uint8_t* row0 = vtb + d0 * 64;
uint8_t* row1 = row0 + 64;
*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
}
}
fence_async_smem();
CYC(4);
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + e, 128);
CYC(5);
const int hiA = min(qposA, kend - 1) - lo, hiB = min(qposB, kend - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
const uint32_t vaddr = vt_base + (i & 1) * VTB;
CYC(6);
wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
}
CYC_DUMP(8 * e, 8, (tid & 127) == 0);
wg_wait<0>();
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
cp_commit();
cp_wait<0>();
PROF_MARK(3);
PROF_C(7);
const float lA = o[32], lB = o[34];
__syncthreads();
float* part_o = (float*)kv_s;
float* part_lse = part_o + 128 * 64;
{
const float invA = lA > 0.f ? 1.f / lA : 0.f, invB = lB > 0.f ? 1.f / lB : 0.f;
const int rA = tokA * 16 + e * 8 + g, rB = tokB * 16 + e * 8 + g;
#pragma unroll
for (int j = 0; j < 8; ++j) {
*(float2*)(part_o + rA * 64 + 8 * j + 2 * t) = make_float2(o[4 * j] * invA, o[4 * j + 1] * invA);
*(float2*)(part_o + rB * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2] * invB, o[4 * j + 3] * invB);
}
if (t == 0) {
part_lse[rA] = lA > 0.f ? mA + __log2f(lA) : -INFINITY;
part_lse[rB] = lB > 0.f ? mB + __log2f(lB) : -INFINITY;
}
}
PROF_MARK(4);
PROF_C(8);
finish<256, 128>(p, b, hp, 0, part_o, part_lse, gate_s, 4096, vsc, (float*)(kv_s + 40960));
PROF_MARK(6);
}
template <int S, bool SL>
__global__ void __maxnreg__(112) attn_verify_ws(Params p) {
extern __shared__ __align__(1024) uint8_t smem[];
constexpr int TK = 64;
constexpr int TB = TK * 256;
constexpr int VTB = 72 * 64;
uint8_t* kv_s = smem;
uint8_t* vt_s = smem + S * TB;
uint8_t* qw_s = vt_s + 4 * VTB;
uint8_t* knew_s = qw_s + 4 * 4096;
uint8_t* vnew_s = knew_s + 8 * 128;
float* rope_s = (float*)(vnew_s + 8 * 128);
uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
__shared__ __align__(8) uint64_t full_b[S], empty_b[S];
const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int L = p.L;
const int p0 = p.seq_lens[b];
const int kend = p0 + L;
const int W = SL ? p.window : 0;
const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
const int nk = kend - kstart;
const int ntiles = (nk + TK - 1) / TK;
const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
const int nt = T1 - T0;
const int ps = p.page_size;
const size_t rowb = (size_t)p.Hkv * 64;
auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
if (tid == 256) {
#pragma unroll
for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], 32); mbar_init(&empty_b[s], 2); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
griddep_launch();
if (warp == 8) {
const int* ptb = p.page_table + (size_t)b * p.max_pages;
const uint8_t* kbase = p.k_cache + hp * 128;
const uint8_t* vbase = p.v_cache + hp * 128;
int rw[4][2];
auto ldp = [&](int i, int* d) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int pos = tile_lo(i) + lane + 32 * u;
d[u] = (i < nt && pos < p0) ? ptb[pos / ps] * ps + pos % ps : 0;
}
};
#pragma unroll
for (int j = 0; j < 3; ++j) ldp(j, rw[j]);
for (int i0 = 0; i0 < nt; i0 += 4) {
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int i = i0 + jj;
if (i >= nt) break;
ldp(i + 3, rw[(jj + 3) & 3]);
const int s = i % S;
if (i >= S) mbar_wait(&empty_b[s], ((i / S) - 1) & 1);
uint8_t* kt = kv_s + s * TB;
const int lo = tile_lo(i);
#pragma unroll
for (int it = 0; it < 16; ++it) {
const int kl = it * 4 + (lane >> 3), ch = lane & 7;
const int row = __shfl_sync(0xffffffffu, it < 8 ? rw[jj][0] : rw[jj][1], kl & 31);
if (lo + kl < p0) {
const uint32_t off = kl * 128 + ((ch ^ (kl & 7)) << 4);
cp_async16(smem_u32(kt + off), kbase + (size_t)row * rowb + ch * 16);
cp_async16(smem_u32(kt + TK * 128 + off), vbase + (size_t)row * rowb + ch * 16);
}
}
cp_async_mbar_arrive(&full_b[s]);
}
}
finish<256, 128>(p, b, hp, 0, (float*)kv_s, (float*)kv_s + 128 * 64, gate_s, 4096, 0.f, (float*)(kv_s + 40960));
return;
}
const int e = warp >> 2, w = warp & 3;
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
ProLoad<5> pl;
const bool early = !SL && !(p.flags & FLAG_PDL);
if (early) {
prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
cp_commit();
}
griddep_wait();
if (!early) {
prologue_load<256, 5>(p, b, hp, split == 0, -1, pl);
preload_gate<256, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 4096);
cp_commit();
}
if (L < 8)
for (int i = tid; i < 4 * 4096 / 16; i += 256) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
for (int i = tid; i < 4 * 512 / 16; i += 256)
*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
rope_table<256>(p, p0, invf, rope_s);
named_bar(3, 256);
prologue_compute<256, 5, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
named_bar(3, 256);
fence_async_smem();
const int tokA = 2 * w, tokB = 2 * w + 1;
float mA = -INFINITY, mB = -INFINITY;
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
float o[36], sacc[32];
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const float scale = p.sm_scale * ksc * 1.4426950408889634f;
const int qposA = p0 + tokA, qposB = p0 + tokB;
const uint32_t vt_base = smem_u32(vt_s + e * 2 * VTB);
for (int i = 0; i < nt; ++i) {
const int s = i % S;
mbar_wait(&full_b[s], (i / S) & 1);
uint8_t* kt = kv_s + s * TB;
const uint8_t* vt = kt + TK * 128;
const int lo = tile_lo(i);
if (lo + TK > p0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int c = tid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (pos < kend) {
kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = kk;
*(uint4*)(kt + TK * 128 + off) = vv;
}
}
fence_async_smem();
named_bar(3, 256);
}
const uint32_t kaddr = smem_u32(kt) + 64 * e;
const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
if (p.flags & FLAG_Q_HP)
wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
{
uint8_t* vtb = vt_s + e * 2 * VTB + (i & 1) * VTB;
const int c = 4 * e + w;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
const int d0 = 16 * w + 2 * g;
const int sw = (d0 >> 1) & 3;
uint8_t* row0 = vtb + d0 * 64;
uint8_t* row1 = row0 + 64;
*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
}
}
fence_async_smem();
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + e, 128);
if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
const int hiA = min(qposA, kend - 1) - lo, hiB = min(qposB, kend - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
const uint32_t vaddr = vt_base + (i & 1) * VTB;
wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
}
wg_wait<0>();
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
cp_wait<0>();
const float lA = o[32], lB = o[34];
named_bar(3, 256);
float* part_o = (float*)kv_s;
float* part_lse = part_o + 128 * 64;
{
const float invA = lA > 0.f ? 1.f / lA : 0.f, invB = lB > 0.f ? 1.f / lB : 0.f;
const int rA = tokA * 16 + e * 8 + g, rB = tokB * 16 + e * 8 + g;
#pragma unroll
for (int j = 0; j < 8; ++j) {
*(float2*)(part_o + rA * 64 + 8 * j + 2 * t) = make_float2(o[4 * j] * invA, o[4 * j + 1] * invA);
*(float2*)(part_o + rB * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2] * invB, o[4 * j + 3] * invB);
}
if (t == 0) {
part_lse[rA] = lA > 0.f ? mA + __log2f(lA) : -INFINITY;
part_lse[rB] = lB > 0.f ? mB + __log2f(lB) : -INFINITY;
}
}
finish<256, 128>(p, b, hp, 0, part_o, part_lse, gate_s, 4096, vsc, (float*)(kv_s + 40960));
}
template <int R>
struct ProLoad4 {
uint4 u[R][4];
long long crow[R];
};
template <int THREADS, int R>
DEV void prologue_load4(const Params& p, int b, int hp, bool write, ProLoad4<R>& pl) {
const int tid = threadIdx.x, sub = tid & 3, grp = tid >> 2;
constexpr int GROUPS = THREADS / 4;
const int L = p.L, nq = L * 16, nkv = L * 2, total = nq + 2 * nkv;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
#pragma unroll
for (int i = 0; i < R; ++i) {
const int task = grp + i * GROUPS;
pl.crow[i] = 0;
#pragma unroll
for (int k = 0; k < 4; ++k) pl.u[i][k] = make_uint4(0, 0, 0, 0);
if (task < total) {
int j, kind, idx;
if (task < nq) { kind = 0; j = task >> 4; idx = task & 15; }
else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
const int col = kind == 0 ? (hp * 16 + idx) * 64
: (kind == 1 ? p.Hq * 64 + (hp * 2 + idx) * 64 : p.Hq * 64 + p.Hkv * 64 + (hp * 2 + idx) * 64);
const size_t el = (size_t)(b * L + j) * stride + col + sub * 16;
if (p.flags & FLAG_QKV_F32) {
const float* srcp = (const float*)p.qkv + el;
#pragma unroll
for (int k = 0; k < 4; ++k) pl.u[i][k] = ldg_nc16(srcp + 4 * k);
} else {
const __nv_bfloat16* srcp = (const __nv_bfloat16*)p.qkv + el;
pl.u[i][0] = ldg_nc16(srcp);
pl.u[i][1] = ldg_nc16(srcp + 8);
}
if (kind != 0 && write) pl.crow[i] = p.cache_loc[b * L + j];
}
}
}
template <int THREADS, int R>
DEV void prologue_compute4(const Params& p, int hp, bool write, const ProLoad4<R>& pl, const float* rope_s,
float ksc, float vsc, uint8_t* q_s, uint8_t* qlo_s, uint8_t* knew_s, uint8_t* vnew_s) {
const int tid = threadIdx.x, sub = tid & 3, grp = tid >> 2;
constexpr int GROUPS = THREADS / 4;
const unsigned mask = 0xFu << ((tid & 31) & ~3);
const int L = p.L, nq = L * 16, nkv = L * 2, total = nq + 2 * nkv;
#pragma unroll 1
for (int i = 0; i < R; ++i) {
const int task = grp + i * GROUPS;
if (task >= total) break;
uint4 u0 = pl.u[0][0], u1 = pl.u[0][1], u2 = pl.u[0][2], u3 = pl.u[0][3];
long long crow = pl.crow[0];
#pragma unroll
for (int jj = 1; jj < R; ++jj)
if (i == jj) { u0 = pl.u[jj][0]; u1 = pl.u[jj][1]; u2 = pl.u[jj][2]; u3 = pl.u[jj][3]; crow = pl.crow[jj]; }
float xv[16];
if (p.flags & FLAG_QKV_F32) {
xv[0] = __uint_as_float(u0.x); xv[1] = __uint_as_float(u0.y); xv[2] = __uint_as_float(u0.z); xv[3] = __uint_as_float(u0.w);
xv[4] = __uint_as_float(u1.x); xv[5] = __uint_as_float(u1.y); xv[6] = __uint_as_float(u1.z); xv[7] = __uint_as_float(u1.w);
xv[8] = __uint_as_float(u2.x); xv[9] = __uint_as_float(u2.y); xv[10] = __uint_as_float(u2.z); xv[11] = __uint_as_float(u2.w);
xv[12] = __uint_as_float(u3.x); xv[13] = __uint_as_float(u3.y); xv[14] = __uint_as_float(u3.z); xv[15] = __uint_as_float(u3.w);
} else {
xv[0] = bf2f(u0.x, 0); xv[1] = bf2f(u0.x, 1); xv[2] = bf2f(u0.y, 0); xv[3] = bf2f(u0.y, 1);
xv[4] = bf2f(u0.z, 0); xv[5] = bf2f(u0.z, 1); xv[6] = bf2f(u0.w, 0); xv[7] = bf2f(u0.w, 1);
xv[8] = bf2f(u1.x, 0); xv[9] = bf2f(u1.x, 1); xv[10] = bf2f(u1.y, 0); xv[11] = bf2f(u1.y, 1);
xv[12] = bf2f(u1.z, 0); xv[13] = bf2f(u1.z, 1); xv[14] = bf2f(u1.w, 0); xv[15] = bf2f(u1.w, 1);
}
float sa = 0.f, sb = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sa += xv[k] * xv[k];
#pragma unroll
for (int k = 0; k < 8; ++k) sb += xv[8 + k] * xv[8 + k];
float ss = sa + sb;
ss += __shfl_xor_sync(mask, ss, 1);
ss += __shfl_xor_sync(mask, ss, 2);
int j, kind, idx;
if (task < nq) { kind = 0; j = task >> 4; idx = task & 15; }
else if (task < nq + nkv) { kind = 1; j = (task - nq) >> 1; idx = (task - nq) & 1; }
else { kind = 2; j = (task - nq - nkv) >> 1; idx = (task - nq - nkv) & 1; }
if (kind != 2) {
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int k = 0; k < 16; ++k) xv[k] *= r;
if (p.rope) {
const float4 c4a = *(const float4*)(rope_s + j * 64 + sub * 8);
const float4 c4b = *(const float4*)(rope_s + j * 64 + sub * 8 + 4);
const float4 s4a = *(const float4*)(rope_s + j * 64 + 32 + sub * 8);
const float4 s4b = *(const float4*)(rope_s + j * 64 + 32 + sub * 8 + 4);
const float cs[8] = {c4a.x, c4a.y, c4a.z, c4a.w, c4b.x, c4b.y, c4b.z, c4b.w};
const float sn[8] = {s4a.x, s4a.y, s4a.z, s4a.w, s4b.x, s4b.y, s4b.z, s4b.w};
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float e = xv[2 * k], o = xv[2 * k + 1];
xv[2 * k] = e * cs[k] - o * sn[k];
xv[2 * k + 1] = e * sn[k] + o * cs[k];
}
}
}
if (kind != 0) {
const float sc = kind == 1 ? ksc : vsc;
const uint32_t sbits = __float_as_uint(sc);
if ((sbits & 0x807fffffu) == 0u && ((sbits >> 23) - 1u) < 253u) {
const float rs = __uint_as_float((254u - (sbits >> 23)) << 23);
#pragma unroll
for (int k = 0; k < 16; ++k) xv[k] *= rs;
} else {
#pragma unroll 1
for (int k = 0; k < 16; ++k) {
const float t = xv[0] / sc;
#pragma unroll
for (int m = 0; m < 15; ++m) xv[m] = xv[m + 1];
xv[15] = t;
}
}
}
uint4 pk;
pk.x = pack_fp8x4(xv[0], xv[1], xv[2], xv[3]);
pk.y = pack_fp8x4(xv[4], xv[5], xv[6], xv[7]);
pk.z = pack_fp8x4(xv[8], xv[9], xv[10], xv[11]);
pk.w = pack_fp8x4(xv[12], xv[13], xv[14], xv[15]);
if (kind == 0) {
const int qr = j * 8 + (idx & 7);
const uint32_t qoff = (idx >> 3) * 4096 + qr * 64 + ((sub ^ ((qr >> 1) & 3)) << 4);
*(uint4*)(q_s + qoff) = pk;
if (p.flags & FLAG_Q_HP) {
const uint32_t w4[4] = {pk.x, pk.y, pk.z, pk.w};
uint32_t lo4[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint32_t h0, h1;
f8x4_f16(w4[k], h0, h1);
const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
lo4[k] = pack_fp8x4(xv[4 * k] - f0.x, xv[4 * k + 1] - f0.y, xv[4 * k + 2] - f1.x, xv[4 * k + 3] - f1.y);
}
*(uint4*)(qlo_s + qoff) = make_uint4(lo4[0], lo4[1], lo4[2], lo4[3]);
}
} else {
*(uint4*)((kind == 1 ? knew_s : vnew_s) + j * 128 + idx * 64 + sub * 16) = pk;
if (write)
*(uint4*)((kind == 1 ? p.k_cache : p.v_cache) + (size_t)crow * (p.Hkv * 64) + (hp * 2 + idx) * 64 + sub * 16) = pk;
}
}
}
template <int S, bool SL, int PM = 0, bool PG1 = false, int PW = 4>
__global__ void __launch_bounds__(512 + PW * 32, 1) attn_verify_ws2(Params p) {
extern __shared__ __align__(1024) uint8_t smem[];
constexpr int TK = 64;
constexpr int TB = TK * 256;
constexpr int VTB = 72 * 64;
uint8_t* kv_s = smem;
uint8_t* vt_s = smem + S * TB;
uint8_t* qw_s = vt_s + 8 * VTB;
uint8_t* knew_s = qw_s + 4 * 4096;
uint8_t* vnew_s = knew_s + 8 * 128;
float* rope_s = (float*)(vnew_s + 8 * 128);
uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
uint8_t* fin_s = gate_s + 8192;
float* fin_lse = (float*)(fin_s + 256 * 128);
__shared__ __align__(8) uint64_t full_b[S], empty_b[S], pro_b;
constexpr bool NKPW = SL && PM == 1 && PW == 4;
PROF_C0();
PT_DECL();
if (threadIdx.x == 0) PTG(0);
const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int L = p.L;
const int p0 = p.seq_lens[b];
const int kend = p0 + L;
const bool nkon = SL && PM == 1 && p.cl == 2 && p.nsplit > 2;
const int kendt = nkon ? p0 : kend;
const int W = SL ? p.window : 0;
const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
const int nk = kendt - kstart;
const int ntiles = (nk + TK - 1) / TK;
const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
const int nt = T1 - T0;
const bool nkpw = NKPW && nkon && p.nsplit == 8 && nt <= S - 1;
const int ps = PG1 ? 1 : p.page_size;
const size_t rowb = (size_t)p.Hkv * 64;
auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
if (tid == 512) {
#pragma unroll
for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], PW * 32); mbar_init(&empty_b[s], 2); }
if constexpr (NKPW) mbar_init(&pro_b, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (threadIdx.x == 0) PT(1);
const int pw0 = warp - 16;
if (warp >= 16) {
reg_dealloc<NKPW ? 64 : 32>();
if (lane == 0 && pw0 == 0) { asm volatile("" :: "r"(p0)); PT(15); }
const int* ptb = p.page_table + (size_t)b * p.max_pages;
const uint8_t* kbase = p.k_cache + hp * 128 + (lane & 7) * 16;
const uint8_t* vbase = p.v_cache + hp * 128 + (lane & 7) * 16;
const int pw = warp - 16;
int r0, r1, r2;
auto ldp = [&](int i, int& d) {
const int pos0 = tile_lo(i) + pw * (64 / PW) + (lane & (64 / PW - 1));
d = (i < nt && pos0 < p0) ? __ldg(ptb + (PG1 ? pos0 : pg_div(p, pos0))) : 0;
};
ldp(0, r0); ldp(1, r1); ldp(2, r2);
if (lane == 0 && pw == 0) PT(16);
if (lane == 0 && pw == 0) { asm volatile("" :: "r"(r0)); PT(17); }
const uint32_t swz = ((lane & 7) ^ (lane >> 3)) << 4;
long long we = 0, pt0 = PCLK();
#pragma unroll 1
for (int i = 0; i < nt; ++i) {
int r3;
ldp(i + 3, r3);
const int s = i % S;
long long t0 = PCLK();
if (i >= S) mbar_wait(&empty_b[s], ((i / S) - 1) & 1);
we += PCLK() - t0;
const uint32_t kt = smem_u32(kv_s + s * TB);
const int lo = tile_lo(i) + pw * (64 / PW);
#pragma unroll
for (int it = 0; it < 16 / PW; ++it) {
const int kl = it * 4 + (lane >> 3);
int row = __shfl_sync(0xffffffffu, r0, kl);
if (ps != 1) row = row * ps + (lo + kl) - pg_div(p, lo + kl) * ps;
if (lo + kl < p0) {
const uint32_t off = (pw * (64 / PW) + kl) * 128 + (swz ^ ((it & 1) << 6));
cp_async16(kt + off, kbase + (size_t)row * rowb);
cp_async16(kt + TK * 128 + off, vbase + (size_t)row * rowb);
}
}
cp_async_mbar_arrive(&full_b[s]);
if (lane == 0 && pw == 0 && i == 0) PT(12);
r0 = r1; r1 = r2; r2 = r3;
}
if (lane == 0 && pw == 0) PT(13);
if (lane == 0 && pw == 0) { PROF_V(4, we); PROF_V(5, PCLK() - pt0); }
if constexpr (NKPW) {
if (nkpw) {
mbar_wait(&pro_b, 0);
const int nclu = p.nsplit / 2, clu = blockIdx.x / 2, r0n = clu * 64 / nclu;
nk_spin_partial(p, (int)(blockIdx.x % 2), 64, r0n, (clu + 1) * 64 / nclu - r0n, qw_s, knew_s, vnew_s,
p.sm_scale * *p.k_scale * 1.4426950408889634f, (float*)(kv_s + 7 * TB), rope_s, 512);
}
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
cluster_arrive(); cluster_wait();
return;
}
reg_alloc<(PW == 8 || NKPW) ? 104 : 112>();
if (tid == 0) PT(18);
const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
const int pr = warp_u >> 3, e = (warp_u >> 2) & 1, w = warp_u & 3, ptid = tid & 255;
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
ProLoad<3> pl;
ProLoad4<2> pl4;
const bool lean = SL;
const bool early = !SL && !(p.flags & FLAG_PDL);
if (early) {
if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
preload_gate<512, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 8192);
cp_commit();
}
griddep_wait();
if (tid == 0) PT(19);
if (!early) {
if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
if (tid == 0) PT(20);
preload_gate<512, 128>(p, b, hp, split & (p.cl - 1), p.cl, 0, gate_s, 8192);
cp_commit();
if (tid == 0) PT(21);
}
if (L < 8)
for (int i = tid; i < 4 * 4096 / 16; i += 512) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
for (int i = tid; i < 8 * 512 / 16; i += 512)
*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
if (tid == 0) PT(2);
rope_table<512>(p, p0, invf, rope_s);
if (tid == 0) PT(3);
named_bar(7, 512);
if (tid == 0) PT(4);
if (lean) prologue_compute4<512, 2>(p, hp, split == 0, pl4, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
else prologue_compute_r<512, 3, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
if (tid == 0) PT(5);
named_bar(7, 512);
if (tid == 0) PT(6);
fence_async_smem();
if constexpr (NKPW) { if (tid == 0) mbar_arrive(&pro_b); }
const int tokA = 2 * w, tokB = 2 * w + 1;
float mA = -INFINITY, mB = -INFINITY;
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
float o[36], sacc[32];
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const float scale = p.sm_scale * ksc * 1.4426950408889634f;
const int qposA = p0 + tokA, qposB = p0 + tokB;
constexpr bool fastloop = !SL;
long long wf = 0, ct0 = PCLK();
CYC_DECL(8);
PROF_C(1);
if constexpr (fastloop) {
const uint32_t kv_u = smem_u32(kv_s);
const uint32_t full_u = smem_u32(&full_b[0]), empty_u = smem_u32(&empty_b[0]);
const uint32_t dq_lo = ((smem_u32(qw_s) + 4096 * e) >> 4) | (1u << 16);
const uint32_t dk_lo = ((kv_u + 64 * e) >> 4) | (1u << 16);
const uint32_t vt_wgu = smem_u32(vt_s) + (pr * 2 + e) * 2 * VTB;
const uint32_t dv_lo = (vt_wgu >> 4) | (1u << 16);
const int cch = 4 * e + w;
const uint32_t vsrc = kv_u + TK * 128 + lane * 128 + ((cch ^ (lane & 7)) << 4);
const int dd0 = 16 * w + 2 * g;
const int swv = (dd0 >> 1) & 3;
const uint32_t vdst = vt_wgu + dd0 * 64 + 4 * t;
const uint32_t va0 = vdst + ((0 ^ swv) << 4), va1 = vdst + ((1 ^ swv) << 4);
const uint32_t va2 = vdst + ((2 ^ swv) << 4), va3 = vdst + ((3 ^ swv) << 4);
const int lo_nm0 = W > 0 ? qposB - W + 1 : INT_MIN;
const int lo_nm1 = min(qposA, kendt - 1) - (TK - 1);
const bool qhp = (p.flags & FLAG_Q_HP) != 0;
constexpr uint32_t DHI_Q = 0x80000020u, DHI_K = 0x40000040u, DHI_V = 0x80000020u;
auto tile = [&](const int i, const int lo, auto J2T, auto RT) {
constexpr int J2 = decltype(J2T)::value;
constexpr bool RARE = decltype(RT)::value;
const int s = i & (S - 1);
CYC(7);
long long t0 = PCLK();
mbar_wait_u(full_u + 8 * s, (i / S) & 1);
if (tid == 0 && i == 0) PT(7);
wf += PCLK() - t0;
CYC(0);
if (RARE && lo + TK > p0) {
uint8_t* kt = kv_s + s * TB;
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int c = ptid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (pos < kendt) {
kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = kk;
*(uint4*)(kt + TK * 128 + off) = vv;
}
}
fence_async_smem();
named_bar(5 + pr, 256);
}
CYC(1);
const uint32_t dks = dk_lo + s * (TB >> 4);
wgmma64x2_ss(sacc, mkdesc(dq_lo, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 2, DHI_Q), mkdesc(dks + 2, DHI_K), 0);
if (qhp)
wgmma64x2_ss(sacc, mkdesc(dq_lo + 512, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 514, DHI_Q), mkdesc(dks + 2, DHI_K), 1);
CYC(2);
{
const uint32_t src = vsrc + s * TB;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(src, r0, r1, r2, r3);
sts_u32(va0 + J2 * VTB, prmt(r0, r1, 0x6420));
sts_u32(va0 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
sts_u32(va1 + J2 * VTB, prmt(r2, r3, 0x6420));
sts_u32(va1 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
ldsm_x4_t(src + 32 * 128, r0, r1, r2, r3);
sts_u32(va2 + J2 * VTB, prmt(r0, r1, 0x6420));
sts_u32(va2 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
sts_u32(va3 + J2 * VTB, prmt(r2, r3, 0x6420));
sts_u32(va3 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
}
fence_async_smem();
CYC(3);
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + pr * 2 + e, 128);
if ((tid & 127) == 0) mbar_arrive_u(empty_u + 8 * s);
const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (RARE && (lo < lo_nm0 || lo > lo_nm1)) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
CYC(5);
const uint32_t dvs = dv_lo + J2 * (VTB >> 4);
wgmma72x2(o, pa[0], pa[1], mkdesc(dvs, DHI_V), mkdesc(dvs + 2, DHI_V));
CYC(6);
};
{
int lo = tile_lo(pr);
int i = pr;
const int i_rare = W > 0 ? 0 : max(0, min(nt, p0 / TK - T0));
for (; i + 2 < i_rare; i += 4, lo += 4 * TK) {
tile(i, lo, std::integral_constant<int, 0>{}, std::false_type{});
tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::false_type{});
}
for (; i < nt; i += 4, lo += 4 * TK) {
tile(i, lo, std::integral_constant<int, 0>{}, std::true_type{});
if (i + 2 >= nt) break;
tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::true_type{});
}
}
} else {
const uint32_t vt_base = smem_u32(vt_s + (pr * 2 + e) * 2 * VTB);
for (int i = pr; i < nt; i += 2) {
const int s = i % S;
const int j2 = (i >> 1) & 1;
CYC(7);
long long t0 = PCLK();
mbar_wait(&full_b[s], (i / S) & 1);
if (tid == 0 && i == 0) PT(7);
wf += PCLK() - t0;
CYC(0);
uint8_t* kt = kv_s + s * TB;
const uint8_t* vt = kt + TK * 128;
const int lo = tile_lo(i);
if (lo + TK > p0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int c = ptid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (pos < kendt) {
kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = kk;
*(uint4*)(kt + TK * 128 + off) = vv;
}
}
fence_async_smem();
named_bar(5 + pr, 256);
}
CYC(1);
const uint32_t kaddr = smem_u32(kt) + 64 * e;
const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
if (p.flags & FLAG_Q_HP)
wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
CYC(2);
{
uint8_t* vtb = vt_s + (pr * 2 + e) * 2 * VTB + j2 * VTB;
const int c = 4 * e + w;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
const int d0 = 16 * w + 2 * g;
const int sw = (d0 >> 1) & 3;
uint8_t* row0 = vtb + d0 * 64;
uint8_t* row1 = row0 + 64;
*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
}
}
fence_async_smem();
CYC(3);
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + pr * 2 + e, 128);
if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
CYC(5);
const uint32_t vaddr = vt_base + j2 * VTB;
wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
CYC(6);
}
}
CYC_DUMP(8 * (pr * 2 + e), 8, (tid & 127) == 0);
wg_wait<0>();
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
cp_wait<0>();
if (tid == 0) { PROF_V(2, wf); PROF_V(6, PCLK() - ct0); }
if (tid == 256) { PROF_V(3, wf); }
PROF_C(7);
griddep_launch();
if (tid == 0) PT(8);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
{
const int src = (int)(blockIdx.x & (p.cl - 1));
const uint32_t fin_u = smem_u32(fin_s), finl_u = smem_u32(fin_lse);
push_partial(o, mA, o[32], pr, tokA * 16 + e * 8 + g, src, p.cl, t, 0, fin_u, finl_u);
push_partial(o, mB, o[34], pr, tokB * 16 + e * 8 + g, src, p.cl, t, 2, fin_u, finl_u);
}
cluster_arrive();
cluster_wait();
if (tid == 0) PT(9);
if constexpr (PM == 1) {
if (p.cl == 1) finish_push<512, 1>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s);
else finish_push<512, 2, SL>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s, nkon ? qw_s : nullptr,
knew_s, vnew_s, scale, (float*)(kv_s + (nkpw ? 7 * TB : 32768)), rope_s, nkpw);
} else {
finish_push_rt<512>(p, b, hp, fin_s, fin_lse, gate_s, 8192, vsc, (float*)kv_s, p.cl);
}
if (tid == 0) { PT(10); PTG(11); }
}
#include <cuda_fp16.h>
#ifndef FLAT_V
#define FLAT_V 4
#endif
#ifndef FLAT_PW
#define FLAT_PW 4
#endif
#ifndef FLAT_PW8
#define FLAT_PW8 1
#endif
#ifndef FLAT_TWICE
#define FLAT_TWICE 0
#endif
#define FLAT_MAXB 64
#define PT_SET(k, v) do { } while (0)
DEV int flat_owner(int x, int G, int VT) { return (int)(((unsigned)(x + 1) * (unsigned)G + (unsigned)(VT - 1)) / (unsigned)VT) - 1; }
DEV int flat_cut(int c, int n, int G) { return (int)(((unsigned)c * (unsigned)n) / (unsigned)G); }
DEV void flat_piece(const Params& p, float* o, float& mA, float& mB, int pr, int e, int w, int g, int t, int slot,
float* stash) {
const int tl = threadIdx.x & 127;
float* st = stash + e * (38 * 128);
if (pr == 1) {
#pragma unroll
for (int k = 0; k < 36; ++k) st[k * 128 + tl] = o[k];
st[36 * 128 + tl] = mA;
st[37 * 128 + tl] = mB;
}
named_bar(8 + e, 256);
if (pr == 0) {
const float m1A = st[36 * 128 + tl], m1B = st[37 * 128 + tl];
const float MA = fmaxf(mA, m1A), MB = fmaxf(mB, m1B);
const float a0A = mA == -INFINITY ? 0.f : ex2(mA - MA), a1A = m1A == -INFINITY ? 0.f : ex2(m1A - MA);
const float a0B = mB == -INFINITY ? 0.f : ex2(mB - MB), a1B = m1B == -INFINITY ? 0.f : ex2(m1B - MB);
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] = o[4 * j] * a0A + st[(4 * j) * 128 + tl] * a1A;
o[4 * j + 1] = o[4 * j + 1] * a0A + st[(4 * j + 1) * 128 + tl] * a1A;
o[4 * j + 2] = o[4 * j + 2] * a0B + st[(4 * j + 2) * 128 + tl] * a1B;
o[4 * j + 3] = o[4 * j + 3] * a0B + st[(4 * j + 3) * 128 + tl] * a1B;
}
mA = MA;
mB = MB;
}
named_bar(8 + e, 256);
if (pr == 0) {
const int rA = (2 * w) * 16 + e * 8 + g, rB = rA + 16;
const float lA = o[32], lB = o[34];
const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
float* wo = p.ws_o + (size_t)slot * 128 * 64;
#pragma unroll
for (int j = 0; j < 8; ++j) {
__stcg((float2*)(wo + rA * 64 + 8 * j + 2 * t), make_float2(o[4 * j] * iA, o[4 * j + 1] * iA));
__stcg((float2*)(wo + rB * 64 + 8 * j + 2 * t), make_float2(o[4 * j + 2] * iB, o[4 * j + 3] * iB));
}
if (t == 0) {
__stcg(p.ws_lse + (size_t)slot * 128 + rA, lA > 0.f ? mA + __log2f(lA) : -INFINITY);
__stcg(p.ws_lse + (size_t)slot * 128 + rB, lB > 0.f ? mB + __log2f(lB) : -INFINITY);
}
}
}
template <int U>
DEV void flat_merge(const Params& p, int b, int r, int ch, int k, int k1, int step, int sbase, float& mx, float& sum,
float4& a) {
#pragma unroll 1
for (; k <= k1; k += step * U) {
float lv[U];
float4 ov[U];
#pragma unroll
for (int u = 0; u < U; ++u) {
const int kk = k + u * step;
lv[u] = -INFINITY;
ov[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (kk <= k1) {
const size_t sl = (size_t)(sbase + kk + b) * 128 + r;
lv[u] = __ldcg(p.ws_lse + sl);
ov[u] = __ldcg((const float4*)(p.ws_o + sl * 64) + ch);
}
}
float bm = mx;
#pragma unroll
for (int u = 0; u < U; ++u) bm = fmaxf(bm, lv[u]);
const float sc = mx == -INFINITY ? 0.f : ex2(mx - bm);
sum *= sc; a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
mx = bm;
#pragma unroll
for (int u = 0; u < U; ++u) {
const float wv = lv[u] == -INFINITY ? 0.f : ex2(lv[u] - mx);
sum += wv; a.x += wv * ov[u].x; a.y += wv * ov[u].y; a.z += wv * ov[u].z; a.w += wv * ov[u].w;
}
}
}
DEV float4 flat_gate(const Params& p, int hp, int b, int r, int ch) {
const int f32 = (p.flags & FLAG_QKV_F32) ? 1 : 0;
const int stride = (2 * p.Hq + 2 * p.Hkv) * 64;
const uint8_t* grow = (const uint8_t*)p.qkv + ((size_t)(b * p.L + (r >> 4)) * stride + (p.Hq + 2 * p.Hkv) * 64 +
(hp * 16 + (r & 15)) * 64) * (2 << f32);
if (f32) return __ldg((const float4*)(grow + ch * 16));
const uint2 gu = __ldg((const uint2*)(grow + ch * 8));
return make_float4(bf2f(gu.x, 0), bf2f(gu.x, 1), bf2f(gu.y, 0), bf2f(gu.y, 1));
}
DEV void flat_fin(const Params& p, int b, int hp, int r, int ch, float4 v, float vsc, float4 g, bool ok) {
v.x *= vsc; v.y *= vsc; v.z *= vsc; v.w *= vsc;
float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
if (!ok) return;
const int tok = r >> 4, qh = hp * 16 + (r & 15);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float y0 = __fdividef(v.x * rn, 1.f + __expf(-g.x));
const float y1 = __fdividef(v.y * rn, 1.f + __expf(-g.y));
const float y2 = __fdividef(v.z * rn, 1.f + __expf(-g.z));
const float y3 = __fdividef(v.w * rn, 1.f + __expf(-g.w));
__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
uint2 st;
st.x = *reinterpret_cast<uint32_t*>(&o01);
st.y = *reinterpret_cast<uint32_t*>(&o23);
*(uint2*)(p.out + (size_t)(b * p.L + tok) * (p.Hq * 64) + qh * 64 + 4 * ch) = st;
}
DEV void flat_comb(float& mx, float& sum, float4& a, float m2, float s2, float4 a2) {
const float M = fmaxf(mx, m2);
const float w1 = mx == -INFINITY ? 0.f : ex2(mx - M), w2 = m2 == -INFINITY ? 0.f : ex2(m2 - M);
sum = sum * w1 + s2 * w2;
a.x = a.x * w1 + a2.x * w2; a.y = a.y * w1 + a2.y * w2; a.z = a.z * w1 + a2.z * w2; a.w = a.w * w1 + a2.w * w2;
mx = M;
}
DEV void flat_tail(const Params& p, int hp, float* scr, const int* vs_s) {
const int tid0 = threadIdx.x, ch = tid0 & 15, grp = tid0 >> 4;
const float vsc = *p.v_scale;
const int G = gridDim.x, B = p.B, VT = vs_s[B];
const int R = B * 128, c = blockIdx.x;
const int ra = flat_cut(c, R, G), rb = flat_cut(c + 1, R, G);
const int nrow = rb - ra;
int lw = 0;
while (lw < 5 && (nrow << (lw + 1)) <= 32) ++lw;
const int W = 1 << lw;
const int sbase = hp * (G + B);
const int sub = grp & (W - 1), rl = grp >> lw;
float4 gq = make_float4(0.f, 0.f, 0.f, 0.f);
if (sub == 0 && rl < nrow) {
const int row = ra + rl, r = row & 127;
if ((r >> 4) < p.L) gq = flat_gate(p, hp, row >> 7, r, ch);
}
named_bar(7, 512);
if (tid0 == 0) {
int* cnt = p.counters + 15;
const int tot = G * (int)gridDim.z;
int old, v;
asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
const int target = (old / tot + 1) * tot;
do {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
} while (v - target < 0);
}
named_bar(7, 512);
PTF(26);
if (nrow == 0) return;
#pragma unroll 1
for (int rep = 0; rep <= FLAT_TWICE; ++rep) {
#pragma unroll 1
for (int r0 = 0; r0 < nrow; r0 += 32 >> lw) {
const int rli = r0 + rl;
const bool act = rli < nrow;
const int row = ra + (act ? rli : 0), b = row >> 7, r = row & 127;
const int k0 = flat_owner(vs_s[b] + FLAT_V, G, VT), k1 = act ? flat_owner(vs_s[b + 1] - 1, G, VT) : -1;
const bool ok = act && sub == 0 && (r >> 4) < p.L;
const float4 g = r0 == 0 ? gq : (ok ? flat_gate(p, hp, b, r, ch) : gq);
float mx = -INFINITY, sum = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
flat_merge<8>(p, b, r, ch, k0 + sub, k1, W, sbase, mx, sum, a);
asm volatile("" :: "f"(sum));
if (rep == 0) PTF(29); else PTF(22);
if (W >= 2) {
const float m2 = __shfl_xor_sync(0xffffffffu, mx, 16), s2 = __shfl_xor_sync(0xffffffffu, sum, 16);
float4 a2;
a2.x = __shfl_xor_sync(0xffffffffu, a.x, 16); a2.y = __shfl_xor_sync(0xffffffffu, a.y, 16);
a2.z = __shfl_xor_sync(0xffffffffu, a.z, 16); a2.w = __shfl_xor_sync(0xffffffffu, a.w, 16);
if (!(sub & 1)) flat_comb(mx, sum, a, m2, s2, a2);
}
if (W >= 4) {
float4* e4 = (float4*)scr;
const int j = sub >> 1, ent = (rl * (W >> 1) + j) * 16 + ch;
const bool lead = act && !(sub & 1);
#pragma unroll 1
for (int h = W >> 2; h >= 1; h >>= 1) {
if (lead && j >= h && j < 2 * h) { e4[2 * ent] = make_float4(mx, sum, 0.f, 0.f); e4[2 * ent + 1] = a; }
named_bar(7, 512);
if (lead && j < h) {
const float4 hh = e4[2 * (ent + h * 16)], a2 = e4[2 * (ent + h * 16) + 1];
flat_comb(mx, sum, a, hh.x, hh.y, a2);
}
}
}
const float inv = sum > 0.f ? 1.f / sum : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
flat_fin(p, b, hp, r, ch, a, vsc, g, ok);
}
if (rep == 0) PTF(27); else PTF(23);
if (rep < FLAT_TWICE) named_bar(7, 512);
}
}
template <int S, bool SL, int PM = 0, bool PG1 = false, int PW = 4>
__global__ void __launch_bounds__(512 + PW * 32, 1) attn_flat(Params p) {
extern __shared__ __align__(1024) uint8_t smem[];
constexpr int TK = 64;
constexpr int TB = TK * 256;
constexpr int VTB = 72 * 64;
uint8_t* kv_s = smem;
uint8_t* vt_s = smem + S * TB;
uint8_t* qw_s = vt_s + 8 * VTB;
uint8_t* knew_s = qw_s + 4 * 4096;
uint8_t* vnew_s = knew_s + 8 * 128;
float* rope_s = (float*)(vnew_s + 8 * 128);
uint8_t* gate_s = (uint8_t*)(rope_s + 8 * 64);
uint8_t* fin_s = gate_s + 8192;
float* fin_lse = (float*)(fin_s + 256 * 128);
__shared__ __align__(8) uint64_t full_b[S], empty_b[S];
__shared__ int vs_s[FLAT_MAXB + 1];
__shared__ int sl_s[FLAT_MAXB];
__shared__ int fl_s[4];
PROF_C0();
PT_DECL();
if (threadIdx.x == 0) PTG(0);
const int split = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int L = p.L;
const int p0 = p.seq_lens[b];
const int kend = p0 + L;
const bool nkon = SL && PM == 1 && p.cl == 2 && p.nsplit > 2;
const int kendt = nkon ? p0 : kend;
const int W = SL ? p.window : 0;
const int kstart = W > 0 ? max(0, p0 - W + 1) : 0;
const int nk = kendt - kstart;
const int ntiles = (nk + TK - 1) / TK;
const int T0 = mdiv(ntiles * split, p.ns_m, p.ns_s);
const int T1 = mdiv(ntiles * (split + 1), p.ns_m, p.ns_s);
const int nt = T1 - T0;
const int ps = PG1 ? 1 : p.page_size;
const size_t rowb = (size_t)p.Hkv * 64;
auto tile_lo = [&](int i) { return kstart + (T0 + i) * TK; };
if (warp == 0) {
const int Bn = p.B;
int run = 0;
for (int b0 = 0; b0 < Bn; b0 += 32) {
const int bb = b0 + lane;
const int sl = bb < Bn ? p.seq_lens[bb] : 0;
const int vl = bb < Bn ? (sl + L + 63) / 64 + FLAT_V : 0;
if (bb < Bn) sl_s[bb] = sl;
int x = vl;
#pragma unroll
for (int o_ = 1; o_ < 32; o_ <<= 1) {
const int y = __shfl_up_sync(0xffffffffu, x, o_);
if (lane >= o_) x += y;
}
if (bb < Bn) vs_s[bb] = run + x - vl;
run += __shfl_sync(0xffffffffu, x, 31);
}
if (lane == 0) vs_s[Bn] = run;
__syncwarp();
const int G_ = gridDim.x, c_ = blockIdx.x;
const int cv0_ = flat_cut(c_, run, G_), cv1_ = flat_cut(c_ + 1, run, G_);
int ba = Bn, bz = -1;
for (int b0 = 0; b0 < Bn; b0 += 32) {
const int bb = b0 + lane;
const bool part = bb < Bn && vs_s[bb] + FLAT_V < cv1_ && cv0_ < vs_s[bb + 1];
const unsigned m = __ballot_sync(0xffffffffu, part);
if (m) { ba = min(ba, b0 + __ffs(m) - 1); bz = max(bz, b0 + 31 - __clz(m)); }
}
if (lane == 0) { fl_s[0] = ba; fl_s[1] = bz; fl_s[2] = cv0_; fl_s[3] = cv1_; }
}
if (tid == 512) {
#pragma unroll
for (int s = 0; s < S; ++s) { mbar_init(&full_b[s], PW * 32); mbar_init(&empty_b[s], 2); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int bA = fl_s[0];
if (threadIdx.x == 0) PT(1);
const int pw0 = warp - 16;
if (warp >= 16) {
reg_dealloc<32>();
if (lane == 0 && warp == 16) PT(14);
int gi = 0;
for (int sb = bA; sb <= fl_s[1]; ++sb) {
const int b = sb;
const int cv0 = fl_s[2], cv1 = fl_s[3];
const int rs_ = vs_s[sb] + FLAT_V, re_ = vs_s[sb + 1];
const int T0 = max(cv0, rs_) - rs_;
const int T1 = max(T0, min(cv1, re_) - rs_);
const int nt = T1 - T0;
const int split = (T1 == re_ - rs_ && nt > 0) ? 0 : 1;
const int p0 = sl_s[b];
const int kend = p0 + L;
const int kendt = kend;
auto tile_lo = [&](int i) { return (T0 + i) * TK; };
if (nt <= 0) continue;
if (lane == 0 && pw0 == 0) { asm volatile("" :: "r"(p0)); PT(15); }
const int* ptb = p.page_table + (size_t)b * p.max_pages;
const uint8_t* kbase = p.k_cache + hp * 128 + (lane & 7) * 16;
const uint8_t* vbase = p.v_cache + hp * 128 + (lane & 7) * 16;
const int pw = warp - 16;
int r0, r1, r2;
auto ldp = [&](int i, int& d) {
const int pos0 = tile_lo(i) + pw * (64 / PW) + (lane & (64 / PW - 1));
d = (i < nt && pos0 < p0) ? __ldg(ptb + (PG1 ? pos0 : pg_div(p, pos0))) : 0;
};
ldp(0, r0); ldp(1, r1); ldp(2, r2);
if (lane == 0 && pw == 0) PT(16);
if (lane == 0 && pw == 0) { asm volatile("" :: "r"(r0)); PT(17); }
const uint32_t swz = ((lane & 7) ^ (lane >> 3)) << 4;
long long we = 0, pt0 = PCLK();
#pragma unroll 1
for (int i = 0; i < nt; ++i) {
int r3;
ldp(i + 3, r3);
const int s = (gi + i) % S;
long long t0 = PCLK();
if (gi + i >= S) mbar_wait(&empty_b[s], (((gi + i) / S) - 1) & 1);
we += PCLK() - t0;
const uint32_t kt = smem_u32(kv_s + s * TB);
const int lo = tile_lo(i) + pw * (64 / PW);
#pragma unroll
for (int it = 0; it < 16 / PW; ++it) {
const int kl = it * 4 + (lane >> 3);
int row = __shfl_sync(0xffffffffu, r0, kl);
if (ps != 1) row = row * ps + (lo + kl) - pg_div(p, lo + kl) * ps;
if (lo + kl < p0) {
const uint32_t off = (pw * (64 / PW) + kl) * 128 + (swz ^ ((it & 1) << 6));
cp_async16(kt + off, kbase + (size_t)row * rowb);
cp_async16(kt + TK * 128 + off, vbase + (size_t)row * rowb);
}
}
cp_async_mbar_arrive(&full_b[s]);
if (lane == 0 && pw == 0 && i == 0) PT(12);
r0 = r1; r1 = r2; r2 = r3;
}
if (lane == 0 && pw == 0) PT(13);
gi += nt;
}
cp_wait<0>();
return;
}
reg_alloc<PW == 8 ? 104 : 112>();
if (tid == 0) PT(18);
const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
const int pr = warp_u >> 3, e = (warp_u >> 2) & 1, w = warp_u & 3, ptid = tid & 255;
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
griddep_wait();
if (tid == 0) PT_SET(31, fl_s[1] - bA + 1);
int gi = 0;
for (int sb = bA; sb <= fl_s[1]; ++sb) {
const int b = sb;
const int cv0 = fl_s[2], cv1 = fl_s[3];
const int rs_ = vs_s[sb] + FLAT_V, re_ = vs_s[sb + 1];
const int T0 = max(cv0, rs_) - rs_;
const int T1 = max(T0, min(cv1, re_) - rs_);
const int nt = T1 - T0;
const int split = (T1 == re_ - rs_ && nt > 0) ? 0 : 1;
const int p0 = sl_s[b];
const int kend = p0 + L;
const int kendt = kend;
auto tile_lo = [&](int i) { return (T0 + i) * TK; };
const int wu_ = __shfl_sync(0xffffffffu, warp, sb & 31);
const int pr = wu_ >> 3, e = (wu_ >> 2) & 1, w = wu_ & 3;
const float ksc = *p.k_scale, vsc = *p.v_scale;
const float invf = p.rope ? p.inv_freq[tid & 31] : 0.f;
ProLoad<3> pl;
ProLoad4<2> pl4;
const bool lean = SL;
if (lean) prologue_load4<512, 2>(p, b, hp, split == 0, pl4);
else prologue_load<512, 3>(p, b, hp, split == 0, -1, pl);
if (tid == 0) PT(19);
if (sb == bA) {
if (L < 8)
for (int i = tid; i < 4 * 4096 / 16; i += 512) ((uint4*)qw_s)[i] = make_uint4(0, 0, 0, 0);
for (int i = tid; i < 8 * 512 / 16; i += 512)
*(uint4*)(vt_s + (i >> 5) * VTB + 4096 + (i & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
if (tid == 0) PT(2);
rope_table<512>(p, p0, invf, rope_s);
if (tid == 0) PT(3);
named_bar(7, 512);
if (tid == 0) PT(4);
if (lean) prologue_compute4<512, 2>(p, hp, split == 0, pl4, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
else prologue_compute_r<512, 3, false>(p, hp, split == 0, -1, pl, rope_s, ksc, vsc, qw_s, qw_s + 8192, knew_s, vnew_s);
if (tid == 0) PT(5);
named_bar(7, 512);
if (tid == 0) PT(6);
fence_async_smem();
const int tokA = 2 * w, tokB = 2 * w + 1;
float mA = -INFINITY, mB = -INFINITY;
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
float o[36], sacc[32];
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const float scale = p.sm_scale * ksc * 1.4426950408889634f;
const int qposA = p0 + tokA, qposB = p0 + tokB;
constexpr bool fastloop = !SL;
long long wf = 0, ct0 = PCLK();
CYC_DECL(8);
PROF_C(1);
if constexpr (fastloop) {
const uint32_t kv_u = smem_u32(kv_s);
const uint32_t full_u = smem_u32(&full_b[0]), empty_u = smem_u32(&empty_b[0]);
const uint32_t dq_lo = ((smem_u32(qw_s) + 4096 * e) >> 4) | (1u << 16);
const uint32_t dk_lo = ((kv_u + 64 * e) >> 4) | (1u << 16);
const uint32_t vt_wgu = smem_u32(vt_s) + (pr * 2 + e) * 2 * VTB;
const uint32_t dv_lo = (vt_wgu >> 4) | (1u << 16);
const int cch = 4 * e + w;
const uint32_t vsrc = kv_u + TK * 128 + lane * 128 + ((cch ^ (lane & 7)) << 4);
const int dd0 = 16 * w + 2 * g;
const int swv = (dd0 >> 1) & 3;
const uint32_t vdst = vt_wgu + dd0 * 64 + 4 * t;
const uint32_t va0 = vdst + ((0 ^ swv) << 4), va1 = vdst + ((1 ^ swv) << 4);
const uint32_t va2 = vdst + ((2 ^ swv) << 4), va3 = vdst + ((3 ^ swv) << 4);
const int lo_nm0 = W > 0 ? qposB - W + 1 : INT_MIN;
const int lo_nm1 = min(qposA, kendt - 1) - (TK - 1);
const bool qhp = (p.flags & FLAG_Q_HP) != 0;
constexpr uint32_t DHI_Q = 0x80000020u, DHI_K = 0x40000040u, DHI_V = 0x80000020u;
auto tile = [&](const int i, const int lo, auto J2T, auto RT) {
constexpr int J2 = decltype(J2T)::value;
constexpr bool RARE = decltype(RT)::value;
const int s = (gi + i) & (S - 1);
CYC(7);
long long t0 = PCLK();
mbar_wait_u(full_u + 8 * s, ((gi + i) / S) & 1);
if (tid == 0 && i == 0) PT(7);
wf += PCLK() - t0;
CYC(0);
if (RARE && lo + TK > p0) {
uint8_t* kt = kv_s + s * TB;
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int c = ptid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (pos < kendt) {
kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = kk;
*(uint4*)(kt + TK * 128 + off) = vv;
}
}
fence_async_smem();
named_bar(5 + pr, 256);
}
CYC(1);
const uint32_t dks = dk_lo + s * (TB >> 4);
wgmma64x2_ss(sacc, mkdesc(dq_lo, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 2, DHI_Q), mkdesc(dks + 2, DHI_K), 0);
if (qhp)
wgmma64x2_ss(sacc, mkdesc(dq_lo + 512, DHI_Q), mkdesc(dks, DHI_K), mkdesc(dq_lo + 514, DHI_Q), mkdesc(dks + 2, DHI_K), 1);
CYC(2);
{
const uint32_t src = vsrc + s * TB;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(src, r0, r1, r2, r3);
sts_u32(va0 + J2 * VTB, prmt(r0, r1, 0x6420));
sts_u32(va0 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
sts_u32(va1 + J2 * VTB, prmt(r2, r3, 0x6420));
sts_u32(va1 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
ldsm_x4_t(src + 32 * 128, r0, r1, r2, r3);
sts_u32(va2 + J2 * VTB, prmt(r0, r1, 0x6420));
sts_u32(va2 + J2 * VTB + 64, prmt(r0, r1, 0x7531));
sts_u32(va3 + J2 * VTB, prmt(r2, r3, 0x6420));
sts_u32(va3 + J2 * VTB + 64, prmt(r2, r3, 0x7531));
}
fence_async_smem();
CYC(3);
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + pr * 2 + e, 128);
if ((tid & 127) == 0) mbar_arrive_u(empty_u + 8 * s);
const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (RARE && (lo < lo_nm0 || lo > lo_nm1)) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
CYC(5);
const uint32_t dvs = dv_lo + J2 * (VTB >> 4);
wgmma72x2(o, pa[0], pa[1], mkdesc(dvs, DHI_V), mkdesc(dvs + 2, DHI_V));
CYC(6);
};
{
int lo = tile_lo(pr);
int i = pr;
const int i_rare = W > 0 ? 0 : max(0, min(nt, p0 / TK - T0));
for (; i + 2 < i_rare; i += 4, lo += 4 * TK) {
tile(i, lo, std::integral_constant<int, 0>{}, std::false_type{});
tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::false_type{});
}
for (; i < nt; i += 4, lo += 4 * TK) {
tile(i, lo, std::integral_constant<int, 0>{}, std::true_type{});
if (i + 2 >= nt) break;
tile(i + 2, lo + 2 * TK, std::integral_constant<int, 1>{}, std::true_type{});
}
}
} else {
const uint32_t vt_base = smem_u32(vt_s + (pr * 2 + e) * 2 * VTB);
for (int i = pr; i < nt; i += 2) {
const int s = i % S;
const int j2 = (i >> 1) & 1;
CYC(7);
long long t0 = PCLK();
mbar_wait(&full_b[s], ((gi + i) / S) & 1);
if (tid == 0 && i == 0) PT(7);
wf += PCLK() - t0;
CYC(0);
uint8_t* kt = kv_s + s * TB;
const uint8_t* vt = kt + TK * 128;
const int lo = tile_lo(i);
if (lo + TK > p0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const int c = ptid + 256 * r;
const int key = c >> 3, ch = c & 7;
const int pos = lo + key;
if (pos >= p0) {
const uint32_t off = key * 128 + ((ch ^ (key & 7)) << 4);
uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (pos < kendt) {
kk = *(const uint4*)(knew_s + (pos - p0) * 128 + ch * 16);
vv = *(const uint4*)(vnew_s + (pos - p0) * 128 + ch * 16);
}
*(uint4*)(kt + off) = kk;
*(uint4*)(kt + TK * 128 + off) = vv;
}
}
fence_async_smem();
named_bar(5 + pr, 256);
}
CYC(1);
const uint32_t kaddr = smem_u32(kt) + 64 * e;
const uint32_t qaddr = smem_u32(qw_s) + 4096 * e;
wgmma64x2_ss(sacc, gmma_desc(qaddr, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 0);
if (p.flags & FLAG_Q_HP)
wgmma64x2_ss(sacc, gmma_desc(qaddr + 8192, 16, 512, 2), gmma_desc(kaddr, 16, 1024, 1),
gmma_desc(qaddr + 8192 + 32, 16, 512, 2), gmma_desc(kaddr + 32, 16, 1024, 1), 1);
CYC(2);
{
uint8_t* vtb = vt_s + (pr * 2 + e) * 2 * VTB + j2 * VTB;
const int c = 4 * e + w;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
ldsm_x4_t(smem_u32(vt + key * 128 + ((c ^ (key & 7)) << 4)), r0, r1, r2, r3);
const int d0 = 16 * w + 2 * g;
const int sw = (d0 >> 1) & 3;
uint8_t* row0 = vtb + d0 * 64;
uint8_t* row1 = row0 + 64;
*(uint32_t*)(row0 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x6420);
*(uint32_t*)(row1 + (((2 * kk) ^ sw) << 4) + 4 * t) = prmt(r0, r1, 0x7531);
*(uint32_t*)(row0 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x6420);
*(uint32_t*)(row1 + (((2 * kk + 1) ^ sw) << 4) + 4 * t) = prmt(r2, r3, 0x7531);
}
}
fence_async_smem();
CYC(3);
wg_wait<0>();
fence_regs<32>(sacc);
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
named_bar(1 + pr * 2 + e, 128);
if ((tid & 127) == 0) mbar_arrive(&empty_b[s]);
const int hiA = min(qposA, kendt - 1) - lo, hiB = min(qposB, kendt - 1) - lo;
const int loA = W > 0 ? qposA - W + 1 - lo : -1, loB = W > 0 ? qposB - W + 1 - lo : -1;
if (loA > 0 || loB > 0 || hiA < TK - 1 || hiB < TK - 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (8 * j >= max(loA, loB) && 8 * j + 7 <= min(hiA, hiB)) continue;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int off = 8 * j + 2 * t + c;
if (off < loA || off > hiA) sacc[4 * j + c] = -INFINITY;
if (off < loB || off > hiB) sacc[4 * j + 2 + c] = -INFINITY;
}
}
}
float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j) {
mxA = fmaxf(mxA, fmaxf(sacc[4 * j], sacc[4 * j + 1]));
mxB = fmaxf(mxB, fmaxf(sacc[4 * j + 2], sacc[4 * j + 3]));
}
mxA *= scale; mxB *= scale;
if (__any_sync(0xffffffffu, (mxA > mA + 1.5f) || (mxB > mB + 1.5f))) {
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
const float msA = mnA == -INFINITY ? 0.f : mnA, msB = mnB == -INFINITY ? 0.f : mnB;
const float alA = ex2(mA - msA), alB = ex2(mB - msB);
mA = mnA; mB = mnB;
#pragma unroll
for (int j = 0; j < 9; ++j) {
o[4 * j] *= alA; o[4 * j + 1] *= alA; o[4 * j + 2] *= alB; o[4 * j + 3] *= alB;
}
}
const float bA = 7.f - (mA == -INFINITY ? 0.f : mA), bB = 7.f - (mB == -INFINITY ? 0.f : mB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
sacc[4 * j] = ex2(fmaf(sacc[4 * j], scale, bA));
sacc[4 * j + 1] = ex2(fmaf(sacc[4 * j + 1], scale, bA));
sacc[4 * j + 2] = ex2(fmaf(sacc[4 * j + 2], scale, bB));
sacc[4 * j + 3] = ex2(fmaf(sacc[4 * j + 3], scale, bB));
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* d0 = sacc + 16 * kk;
pa[kk][0] = pack_fp8x4(d0[0], d0[1], d0[4], d0[5]);
pa[kk][1] = pack_fp8x4(d0[2], d0[3], d0[6], d0[7]);
pa[kk][2] = pack_fp8x4(d0[8], d0[9], d0[12], d0[13]);
pa[kk][3] = pack_fp8x4(d0[10], d0[11], d0[14], d0[15]);
}
CYC(5);
const uint32_t vaddr = vt_base + j2 * VTB;
wgmma72x2(o, pa[0], pa[1], gmma_desc(vaddr, 16, 512, 2), gmma_desc(vaddr + 32, 16, 512, 2));
CYC(6);
}
}
wg_wait<0>();
fence_regs<36>(o);
fence_u32<8>(&pa[0][0]);
if (sb == fl_s[1]) {
griddep_launch();
if (tid == 0) PT(8);
}
flat_piece(p, o, mA, mB, pr, e, w, g, t, hp * ((int)gridDim.x + p.B) + (int)blockIdx.x + sb, (float*)gate_s);
if (tid == 0) PT(9);
gi += nt;
}
if (fl_s[0] > fl_s[1]) griddep_launch();
flat_tail(p, hp, (float*)kv_s, vs_s);
PTF(28);
if (tid == 0) { PT(10); PTG(11); }
}

#define SW1_OS 68
DEV uint2 ldg_nc8(const void* p) {
uint2 r;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
return r;
}
template <int CK>
DEV unsigned long long gt_dep(uint32_t dep) {
unsigned long long t;
if constexpr (CK != 0) asm volatile("{ .reg .pred q; setp.eq.u32 q, %1, 2147483647; @!q mov.u64 %0, %%clock64; @q mov.u64 %0, 0; }" : "=l"(t) : "r"(dep) : "memory");
else asm volatile("{ .reg .pred q; setp.eq.u32 q, %1, 2147483647; @!q mov.u64 %0, %%globaltimer; @q mov.u64 %0, 0; }" : "=l"(t) : "r"(dep) : "memory");
return t;
}
DEV float sw1_qdiv(float x, float sc, float rs, bool p2) { return p2 ? x * rs : x / sc; }
#define SW1_ST(k, dep) do { if constexpr (V & 1) { const unsigned long long _t = gt_dep<(V & 8)>((uint32_t)(dep)); if (lane == 0) p.prof[(rank * W + warp) * 12 + (k)] = _t; } } while (0)
DEV void griddep_wait_dep(uint32_t dep) {
asm volatile("{ .reg .pred q; setp.eq.u32 q, %0, 2147483647; @q griddepcontrol.wait; @!q griddepcontrol.wait; }" :: "r"(dep) : "memory");
}
template <int W> constexpr size_t sw1_smem() { return (size_t)W * 16 * SW1_OS * 4 + 2 * W * 16 * 4 + 16 * 64 * 4 + 32 * 4 + 16 * 128 + 256 + 1024; }
DEV uint32_t u4w(const uint4& u, int s) { return s == 0 ? u.x : (s == 1 ? u.y : (s == 2 ? u.z : u.w)); }
template <int V, int W>
__global__ void __launch_bounds__(W * 32, 1) attn_sw1(Params p) {
constexpr int NCT = 128 / W, HPO = 16 / NCT, LKPC = W == 16 ? 8 : 7, KVB = W == 16 ? 256 : 0;
if constexpr ((V & 16) != 0) griddep_launch();
extern __shared__ __align__(1024) uint8_t smem[];
float* o_s = (float*)smem;
float* m_s = o_s + W * 16 * SW1_OS;
float* l_s = m_s + W * 16;
float* part_o = l_s + W * 16;
float* part_ml = part_o + 16 * 64;
uint8_t* q_s = (uint8_t*)(part_ml + 32);
uint8_t* knew_s = q_s + 16 * 128;
uint8_t* vnew_s = knew_s + 128;
__shared__ uint64_t bar;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int rank = (int)blockIdx.x;
if (tid == 0) { mbar_init(&bar, 1); mbar_expect(&bar, 16 * (256 + 8)); fence_mbar_init(); }
__syncwarp();
cluster_arrive_relaxed();
if constexpr (!(V & 2)) griddep_wait();
SW1_ST(0, tid);
const int hq = (tid >> 4) & 15, c = tid & 15, kt = tid - KVB;
const bool qthr = tid < 256, kvthr = (unsigned)kt < 64u;
const int p0 = __ldg(p.seq_lens);
float xq[4] = {0.f, 0.f, 0.f, 0.f}, xk[4] = {0.f, 0.f, 0.f, 0.f}, xg[4] = {0.f, 0.f, 0.f, 0.f};
long long crow = 0;
auto load_qkv = [&]() {
if (p.flags & FLAG_QKV_F32) {
const float* qf = (const float*)p.qkv;
if (qthr) { const float4 a4 = __ldg((const float4*)(qf + hq * 64 + 4 * c)); xq[0] = a4.x; xq[1] = a4.y; xq[2] = a4.z; xq[3] = a4.w; }
if (kvthr) { const float4 b4 = __ldg((const float4*)(qf + 1024 + 4 * kt)); xk[0] = b4.x; xk[1] = b4.y; xk[2] = b4.z; xk[3] = b4.w; }
if (warp < HPO) { const float4 g4 = __ldg((const float4*)(qf + 1280 + (rank * HPO + warp) * 64 + 4 * (lane & 15))); xg[0] = g4.x; xg[1] = g4.y; xg[2] = g4.z; xg[3] = g4.w; }
} else {
const __nv_bfloat16* qb16 = (const __nv_bfloat16*)p.qkv;
if (qthr) { const uint2 qu = __ldg((const uint2*)(qb16 + hq * 64 + 4 * c)); xq[0] = bf2f(qu.x, 0); xq[1] = bf2f(qu.x, 1); xq[2] = bf2f(qu.y, 0); xq[3] = bf2f(qu.y, 1); }
if (kvthr) { const uint2 ku = __ldg((const uint2*)(qb16 + 1024 + 4 * kt)); xk[0] = bf2f(ku.x, 0); xk[1] = bf2f(ku.x, 1); xk[2] = bf2f(ku.y, 0); xk[3] = bf2f(ku.y, 1); }
if (warp < HPO) { const uint2 gu = __ldg((const uint2*)(qb16 + 1280 + (rank * HPO + warp) * 64 + 4 * (lane & 15))); xg[0] = bf2f(gu.x, 0); xg[1] = bf2f(gu.x, 1); xg[2] = bf2f(gu.y, 0); xg[3] = bf2f(gu.y, 1); }
}
if (kvthr) crow = __ldg(p.cache_loc);
};
if constexpr (!(V & 2)) load_qkv();
const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
float smsc = p.sm_scale;
if constexpr ((V & 4) != 0) asm volatile("" : "+f"(smsc) :: "memory");
float2 iv = make_float2(0.f, 0.f);
if (p.rope) iv = __ldg((const float2*)(p.inv_freq + 2 * c));
if constexpr (!(V & 16)) griddep_launch();
SW1_ST(1, p0);
const int kstart = max(0, p0 - p.window + 1);
const int kb = kstart + rank * (16 * W) + warp * 16;
const int lg = p.ps_lg, psm = (1 << lg) - 1;
const int* ptb = p.page_table;
int posk[2], posv[4], pk[2], pv[4];
posk[0] = kb + g; posk[1] = kb + g + 8;
posv[0] = kb + 2 * t; posv[1] = kb + 2 * t + 1; posv[2] = kb + 2 * t + 8; posv[3] = kb + 2 * t + 9;
#pragma unroll
for (int j = 0; j < 2; ++j) pk[j] = posk[j] < p0 ? __ldg(ptb + (posk[j] >> lg)) : 0;
#pragma unroll
for (int i = 0; i < 4; ++i) pv[i] = posv[i] < p0 ? __ldg(ptb + (posv[i] >> lg)) : 0;
uint4 kr[2][2];
uint2 vr[4][2];
auto load_kv = [&]() {
#pragma unroll
for (int j = 0; j < 2; ++j) {
const bool ok = posk[j] < p0;
const size_t row = ((size_t)pk[j] << lg) + (posk[j] & psm);
#pragma unroll
for (int e = 0; e < 2; ++e) kr[j][e] = ok ? ldg_nc16(p.k_cache + row * 128 + e * 64 + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const bool ok = posv[i] < p0;
const size_t row = ((size_t)pv[i] << lg) + (posv[i] & psm);
#pragma unroll
for (int e = 0; e < 2; ++e) vr[i][e] = ok ? ldg_nc8(p.v_cache + row * 128 + e * 64 + 8 * g) : make_uint2(0u, 0u);
}
};
if constexpr ((V & 2) != 0) {
load_kv();
if constexpr ((V & 32) != 0) griddep_wait_dep(kr[1][1].w ^ vr[3][1].y ^ kr[0][0].x ^ vr[0][0].x ^ kr[1][0].z ^ vr[2][1].x);
else if constexpr ((V & 64) != 0) griddep_wait_dep((uint32_t)p0);
else griddep_wait();
SW1_ST(11, 0);
load_qkv();
}
SW1_ST(2, pk[0] ^ pv[3]);
float cs0 = 1.f, sn0 = 0.f, cs1 = 1.f, sn1 = 0.f;
if (p.rope && (qthr || kvthr)) { sincosf((float)p0 * iv.x, &sn0, &cs0); sincosf((float)p0 * iv.y, &sn1, &cs1); }
float x3 = xq[3];
if (qthr) {
float x0 = xq[0], x1 = xq[1], x2 = xq[2];
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
x0 *= rq; x1 *= rq; x2 *= rq; x3 *= rq;
*(uint2*)(q_s + hq * 128 + c * 8) = make_uint2(pack_h2(x0 * cs0 - x1 * sn0, x0 * sn0 + x1 * cs0),
pack_h2(x2 * cs1 - x3 * sn1, x2 * sn1 + x3 * cs1));
}
if (kvthr) {
float z0 = xk[0], z1 = xk[1], z2 = xk[2], z3 = xk[3];
float s2 = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
const bool isk = kt < 32;
if (isk) {
const float rk = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
z0 *= rk; z1 *= rk; z2 *= rk; z3 *= rk;
const float y0 = z0 * cs0 - z1 * sn0, y1 = z0 * sn0 + z1 * cs0, y2 = z2 * cs1 - z3 * sn1, y3 = z2 * sn1 + z3 * cs1;
if constexpr ((V & 4) != 0) {
const uint32_t sb = __float_as_uint(ksc);
const bool p2 = (sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u;
const float rs = __frcp_rn(ksc);
z0 = sw1_qdiv(y0, ksc, rs, p2); z1 = sw1_qdiv(y1, ksc, rs, p2); z2 = sw1_qdiv(y2, ksc, rs, p2); z3 = sw1_qdiv(y3, ksc, rs, p2);
} else { z0 = y0 / ksc; z1 = y1 / ksc; z2 = y2 / ksc; z3 = y3 / ksc; }
} else {
if constexpr ((V & 4) != 0) {
const uint32_t sb = __float_as_uint(vsc);
const bool p2 = (sb & 0x807fffffu) == 0u && ((sb >> 23) - 1u) < 253u;
const float rs = __frcp_rn(vsc);
z0 = sw1_qdiv(z0, vsc, rs, p2); z1 = sw1_qdiv(z1, vsc, rs, p2); z2 = sw1_qdiv(z2, vsc, rs, p2); z3 = sw1_qdiv(z3, vsc, rs, p2);
} else { z0 = z0 / vsc; z1 = z1 / vsc; z2 = z2 / vsc; z3 = z3 / vsc; }
}
const uint32_t pk8 = pack_fp8x4(z0, z1, z2, z3);
const int e = (kt >> 4) & 1;
*(uint32_t*)((isk ? knew_s : vnew_s) + e * 64 + 4 * c) = pk8;
if (rank == ((p0 - kstart) >> LKPC)) *(uint32_t*)((isk ? p.k_cache : p.v_cache) + (size_t)crow * 128 + e * 64 + 4 * c) = pk8;
}
SW1_ST(3, __float_as_uint(x3));
if constexpr (!(V & 2)) load_kv();
SW1_ST(4, kr[1][1].w ^ vr[3][1].y ^ kr[0][0].x ^ vr[0][0].x);
__syncthreads();
SW1_ST(5, 0);
#pragma unroll
for (int j = 0; j < 2; ++j)
if (posk[j] == p0) {
#pragma unroll
for (int e = 0; e < 2; ++e) kr[j][e] = *(const uint4*)(knew_s + e * 64 + 16 * t);
}
#pragma unroll
for (int i = 0; i < 4; ++i)
if (posv[i] == p0) {
#pragma unroll
for (int e = 0; e < 2; ++e) vr[i][e] = *(const uint2*)(vnew_s + e * 64 + 8 * g);
}
uint32_t qb[2][4][2];
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint2 qq = *(const uint2*)(q_s + (e * 8 + g) * 128 + (16 * t + 4 * s) * 2);
qb[e][s][0] = qq.x; qb[e][s][1] = qq.y;
}
float sc[2][4];
#pragma unroll
for (int e = 0; e < 2; ++e) {
sc[e][0] = sc[e][1] = sc[e][2] = sc[e][3] = 0.f;
#pragma unroll
for (int s = 0; s < 4; ++s) {
uint32_t a0, a1, a2, a3;
f8x4_f16(u4w(kr[0][e], s), a0, a2);
f8x4_f16(u4w(kr[1][e], s), a1, a3);
mma16816(sc[e], a0, a1, a2, a3, qb[e][s][0], qb[e][s][1]);
}
}
const float scale = smsc * ksc * 1.4426950408889634f;
const bool v0 = posk[0] <= p0, v1 = posk[1] <= p0;
float m[2][2], l[2][2];
uint32_t pb[2][2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float s0 = v0 ? sc[e][0] * scale : -INFINITY, s1 = v0 ? sc[e][1] * scale : -INFINITY;
const float s2 = v1 ? sc[e][2] * scale : -INFINITY, s3 = v1 ? sc[e][3] * scale : -INFINITY;
float ma = fmaxf(s0, s2), mb = fmaxf(s1, s3);
ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 4)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 4));
ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 8)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8));
ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 16)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 16));
m[e][0] = ma; m[e][1] = mb;
const float n0 = ma == -INFINITY ? 0.f : ma, n1 = mb == -INFINITY ? 0.f : mb;
const float e0 = ex2(s0 - n0), e1 = ex2(s1 - n1), e2 = ex2(s2 - n0), e3 = ex2(s3 - n1);
l[e][0] = e0 + e2; l[e][1] = e1 + e3;
pb[e][0] = movm(pack_h2(e0, e1));
pb[e][1] = movm(pack_h2(e2, e3));
}
float o[2][4][4];
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const uint32_t X = hf ? vr[0][e].y : vr[0][e].x, Y = hf ? vr[1][e].y : vr[1][e].x;
const uint32_t X2 = hf ? vr[2][e].y : vr[2][e].x, Y2 = hf ? vr[3][e].y : vr[3][e].x;
#pragma unroll
for (int dd = 0; dd < 2; ++dd) {
const uint32_t sel = dd ? 0x7362u : 0x5140u;
uint32_t a0, a1, a2, a3;
f8x4_f16(prmt(X, Y, sel), a0, a1);
f8x4_f16(prmt(X2, Y2, sel), a2, a3);
float* oc = o[e][2 * hf + dd];
oc[0] = oc[1] = oc[2] = oc[3] = 0.f;
mma16816(oc, a0, a1, a2, a3, pb[e][0], pb[e][1]);
}
}
SW1_ST(6, __float_as_uint(o[1][3][3]) ^ __float_as_uint(o[0][0][0]));
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int q = 0; q < 2; ++q) {
float v = l[e][q];
v += __shfl_xor_sync(0xffffffffu, v, 4);
v += __shfl_xor_sync(0xffffffffu, v, 8);
v += __shfl_xor_sync(0xffffffffu, v, 16);
const int h = e * 8 + 2 * t + q;
float* dst = o_s + (warp * 16 + h) * SW1_OS + 8 * g;
*(float4*)dst = make_float4(o[e][0][q], o[e][0][q + 2], o[e][1][q], o[e][1][q + 2]);
*(float4*)(dst + 4) = make_float4(o[e][2][q], o[e][2][q + 2], o[e][3][q], o[e][3][q + 2]);
if (g == 0) { m_s[warp * 16 + h] = m[e][q]; l_s[warp * 16 + h] = v; }
}
__syncthreads();
if (qthr) {
float mw[W], M = -INFINITY;
#pragma unroll
for (int w = 0; w < W; ++w) { mw[w] = m_s[w * 16 + hq]; M = fmaxf(M, mw[w]); }
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float Ls = 0.f;
#pragma unroll
for (int w = 0; w < W; ++w) {
const float wt = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - M);
Ls += wt * l_s[w * 16 + hq];
const float4 v = *(const float4*)(o_s + (w * 16 + hq) * SW1_OS + 4 * c);
a.x += wt * v.x; a.y += wt * v.y; a.z += wt * v.z; a.w += wt * v.w;
}
SW1_ST(7, __float_as_uint(a.x));
cluster_wait();
SW1_ST(8, 0);
const int own = hq / HPO, slot = rank * HPO + (hq % HPO);
const uint32_t rb = mapa_u32(smem_u32(&bar), own);
st_async4(mapa_u32(smem_u32(part_o + slot * 64 + 4 * c), own), a, rb);
if (c == 0) {
st_async1(mapa_u32(smem_u32(part_ml + 2 * slot), own), M, rb);
st_async1(mapa_u32(smem_u32(part_ml + 2 * slot + 1), own), Ls, rb);
}
}
if (warp < HPO) {
mbar_wait_cl(&bar, 0);
SW1_ST(9, 0);
const int jq = lane >> 4, cc = lane & 15;
constexpr int NU = NCT / 2;
float Mj[NU], Lj[NU], M = -INFINITY;
float4 Oj[NU];
#pragma unroll
for (int u = 0; u < NU; ++u) {
const int j = (jq * NU + u) * HPO + warp;
Mj[u] = part_ml[2 * j]; Lj[u] = part_ml[2 * j + 1];
Oj[u] = *(const float4*)(part_o + j * 64 + 4 * cc);
M = fmaxf(M, Mj[u]);
}
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
float Ls = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int u = 0; u < NU; ++u) {
const float wt = Mj[u] == -INFINITY ? 0.f : ex2(Mj[u] - M);
Ls += wt * Lj[u];
a.x += wt * Oj[u].x; a.y += wt * Oj[u].y; a.z += wt * Oj[u].z; a.w += wt * Oj[u].w;
}
Ls += __shfl_xor_sync(0xffffffffu, Ls, 16);
a.x += __shfl_xor_sync(0xffffffffu, a.x, 16);
a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
a.z += __shfl_xor_sync(0xffffffffu, a.z, 16);
a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
const float inv = Ls > 0.f ? __fdividef(vsc, Ls) : 0.f;
a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
float s3 = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
s3 += __shfl_xor_sync(0xffffffffu, s3, 2);
s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
const float rn = rsqrtf(s3 * (1.f / 64.f) + 1e-5f);
const float y0 = __fdividef(a.x * rn, 1.f + __expf(-xg[0]));
const float y1 = __fdividef(a.y * rn, 1.f + __expf(-xg[1]));
const float y2 = __fdividef(a.z * rn, 1.f + __expf(-xg[2]));
const float y3 = __fdividef(a.w * rn, 1.f + __expf(-xg[3]));
if (lane < 16) {
__nv_bfloat162 o01 = __floats2bfloat162_rn(y0, y1), o23 = __floats2bfloat162_rn(y2, y3);
uint2 st;
st.x = *reinterpret_cast<uint32_t*>(&o01);
st.y = *reinterpret_cast<uint32_t*>(&o23);
*(uint2*)(p.out + (rank * HPO + warp) * 64 + 4 * cc) = st;
}
SW1_ST(10, __float_as_uint(y3));
}
}
template <int WARPS, int S, bool TS, int NT = 1>
static size_t dec_smem() {
constexpr int LT = TS ? 8 : 1;
constexpr int GCAP = (WARPS == 4 && S == 2) ? 1024 : 2048;
return (size_t)WARPS * S * 32 * 256 + WARPS * 2 * S * 32 * 4 + NT * 16 * 128 + 2 * LT * 128 + LT * 64 * 4 + GCAP +
NT * 16 * 64 * 4 + NT * 16 * 4 + ((SW13_L && WARPS == 8 && S == 2) ? (WARPS - 1) * (NT * 16 * 64 * 4 + NT * 16 * 4) : 0);
}
template <int S>
static size_t verwg_smem() { return (size_t)S * 64 * 256 + 4 * 72 * 64 + 4 * 4096 + 2 * S * 64 * 4 + 2 * 8 * 128 + 8 * 64 * 4 + 4096; }
template <int S>
static size_t wsv2_smem() { return (size_t)S * 64 * 256 + 8 * 72 * 64 + 4 * 4096 + 2 * 8 * 128 + 8 * 64 * 4 + 8192 + 256 * 128 + 256 * 4; }
template <int S>
static size_t wsv_smem() { return (size_t)S * 64 * 256 + 4 * 72 * 64 + 4 * 4096 + 2 * 8 * 128 + 8 * 64 * 4 + 4096; }
template <typename K>
static void launch(K kernel, dim3 grid, int threads, size_t smem, int cl, cudaStream_t st, const Params& p) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = dim3(threads);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[3];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = cl;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
attr[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
attr[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[2].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = (p.flags & FLAG_PDL) ? 3 : 2;
const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, p);
if (err != cudaSuccess) throw std::runtime_error(std::string("attention launch failed: ") + cudaGetErrorString(err));
}
template <typename K>
static void set_attrs(K kernel, size_t smem) {
cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if (err != cudaSuccess) throw std::runtime_error(std::string("attention set_attrs failed: ") + cudaGetErrorString(err));
}
template <typename K>
static int occ_clusters(K kernel, int threads, size_t smem, int cl) {
set_attrs(kernel, smem);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(cl * 64, 1, 1);
cfg.blockDim = dim3(threads);
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = cl; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
cfg.attrs = attr; cfg.numAttrs = 1;
int n = -1;
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, kernel, &cfg);
if (e != cudaSuccess) return -1000 - (int)e;
return n;
}
int occupancy(int which, int cl) {
if (which == 7) return occ_clusters(attn_flat<WS2S, false, 0, true, FLAT_PW>, 512 + FLAT_PW * 32, wsv2_smem<WS2S>(), cl);
if (which == 0) return occ_clusters(attn_decode<4, 2, false, 1, true>, 128, dec_smem<4, 2, false>(), cl);
if (which == 1) return occ_clusters(attn_decode<8, 2, false, 1, true>, 256, dec_smem<8, 2, false>(), cl);
if (which == 3) return occ_clusters(attn_decode<4, 3, false, 1, false>, 128, dec_smem<4, 3, false>(), cl);
if (which == 8) return occ_clusters(attn_decode<8, 3, false, 1, false>, 256, dec_smem<8, 3, false>(), cl);
if (which == 5) return occ_clusters(attn_verify_ws2<WS2S, false>, 640, wsv2_smem<WS2S>(), cl);
if (which == 6) return occ_clusters(attn_verify_ws<4, false>, 288, wsv_smem<4>(), cl);
return occ_clusters(attn_verify_wg<4, true>, 256, verwg_smem<4>(), cl);
}
void launch_attn(long long qkv, long long cache_loc, long long seq_lens, long long page_table, long long k_cache,
long long v_cache, long long k_scale, long long v_scale, long long inv_freq, long long out,
long long ws_o, long long ws_lse, long long counters, long long prof, int B, int L, int Hq, int Hkv,
int page_size, int max_pages, int window, int nsplit, int cl, int warps, int rope, double sm_scale,
long long stream, int flags) {
Params p;
p.qkv = (const void*)qkv;
p.flags = flags;
p.cache_loc = (const long long*)cache_loc;
p.seq_lens = (const int*)seq_lens;
p.page_table = (const int*)page_table;
p.k_cache = (uint8_t*)k_cache;
p.v_cache = (uint8_t*)v_cache;
p.k_scale = (const float*)k_scale;
p.v_scale = (const float*)v_scale;
p.inv_freq = (const float*)inv_freq;
p.out = (__nv_bfloat16*)out;
p.ws_o = (float*)ws_o;
p.ws_lse = (float*)ws_lse;
p.counters = (int*)counters;
p.prof = (unsigned long long*)prof;
p.B = B; p.L = L; p.Hq = Hq; p.Hkv = Hkv; p.page_size = page_size; p.max_pages = max_pages;
p.ps_lg = -1;
for (int k = 0; k < 31; ++k) if ((1 << k) == page_size) p.ps_lg = k;
auto magic = [](int d, unsigned& m, int& s) {
int l = 0;
while ((1LL << l) < d) ++l;
s = l;
m = (unsigned)((((1ULL << 32) * (unsigned long long)((1LL << l) - d)) / (unsigned long long)d) + 1ULL);
};
magic(page_size, p.ps_m, p.ps_s);
magic(L, p.l_m, p.l_s);
magic(nsplit, p.ns_m, p.ns_s);
if (cl <= 0 || (cl & (cl - 1))) throw std::runtime_error("attention: cluster size must be a power of two");
p.window = window; p.nsplit = nsplit; p.cl = cl; p.rope = rope; p.sm_scale = (float)sm_scale;
const bool tsplit2 = L > 1 && warps >= 20;
const bool tsplit = L > 1 && warps >= 10;
if (tsplit2) warps -= 20; else if (tsplit) warps -= 10;
dim3 grid(nsplit, (L == 1 || tsplit) ? (tsplit2 ? B * L / 2 : B * L) : B, Hkv / 2);
cudaStream_t st = (cudaStream_t)stream;
const bool sl = window > 0;
if (warps == 30) {
static bool init = false;
if (!init) { set_attrs(attn_sw1<18, 8>, sw1_smem<8>()); init = true; }
launch(attn_sw1<18, 8>, dim3(16, 1, 1), 256, sw1_smem<8>(), 16, st, p);
return;
}
if (warps == 7) {
if (cl != 1) throw std::runtime_error("attention: flat split needs cluster size 1");
static bool init = false;
if (!init) {
set_attrs(attn_flat<WS2S, false, 0, true, FLAT_PW>, wsv2_smem<WS2S>());
set_attrs(attn_flat<WS2S, false, 0, true, 8>, wsv2_smem<WS2S>());
set_attrs(attn_flat<WS2S, false, 0, false, 4>, wsv2_smem<WS2S>());
init = true;
}
if (FLAT_PW8 && page_size == 1 && B * L > 128)
launch(attn_flat<WS2S, false, 0, true, 8>, dim3(nsplit, 1, Hkv / 2), 768, wsv2_smem<WS2S>(), 1, st, p);
else if (page_size == 1)
launch(attn_flat<WS2S, false, 0, true, FLAT_PW>, dim3(nsplit, 1, Hkv / 2), 512 + FLAT_PW * 32,
wsv2_smem<WS2S>(), 1, st, p);
else
launch(attn_flat<WS2S, false, 0, false, 4>, dim3(nsplit, 1, Hkv / 2), 640, wsv2_smem<WS2S>(), 1, st, p);
return;
}
if (L == 1 || tsplit) {
if (warps == 8 && tsplit) {
static bool init = false;
auto f = attn_decode<8, 2, true, 1, true>;
if (!init) { set_attrs(f, dec_smem<8, 2, true>()); init = true; }
launch(f, grid, 256, dec_smem<8, 2, true>(), cl, st, p);
} else if (warps == 8 && sl) {
static bool init = false;
auto f = attn_decode<8, 2, false, 1, true>;
if (!init) { set_attrs(f, dec_smem<8, 2, false>()); init = true; }
launch(f, grid, 256, dec_smem<8, 2, false>(), cl, st, p);
} else if (warps == 8) {
static bool init = false;
auto f = attn_decode<8, 2, false, 1, false>;
if (!init) { set_attrs(f, dec_smem<8, 2, false>()); init = true; }
launch(f, grid, 256, dec_smem<8, 2, false>(), cl, st, p);
} else if (warps == 13) {
static bool init = false;
auto f = attn_decode_bk<8, 3, false, 1, false, SXBK>;
if (!init) { set_attrs(f, dec_smem<8, 3, false>()); init = true; }
launch(f, grid, 256, dec_smem<8, 3, false>(), cl, st, p);
} else if (warps == 3) {
static bool init = false;
auto f = attn_decode<8, 3, false, 1, false>;
if (!init) { set_attrs(f, dec_smem<8, 3, false>()); init = true; }
launch(f, grid, 256, dec_smem<8, 3, false>(), cl, st, p);
} else if (warps == 2) {
static bool init = false;
auto f = attn_decode<4, 3, false, 1, true>;
if (!init) { set_attrs(f, dec_smem<4, 3, false>()); init = true; }
launch(f, grid, 128, dec_smem<4, 3, false>(), cl, st, p);
} else if (warps == 5) {
static bool init = false;
auto f = attn_decode<4, 3, false, 1, false>;
if (!init) { set_attrs(f, dec_smem<4, 3, false>()); init = true; }
launch(f, grid, 128, dec_smem<4, 3, false>(), cl, st, p);
} else if (tsplit) {
static bool init = false;
auto f = attn_decode<4, 2, true, 1, true>;
if (!init) { set_attrs(f, dec_smem<4, 2, true>()); init = true; }
launch(f, grid, 128, dec_smem<4, 2, true>(), cl, st, p);
} else {
static bool init = false;
auto f = attn_decode<4, 2, false, 1, true>;
if (!init) { set_attrs(f, dec_smem<4, 2, false>()); init = true; }
launch(f, grid, 128, dec_smem<4, 2, false>(), cl, st, p);
}
} else if (warps == 6 && sl) {
static bool init = false;
auto f = cl <= 2 ? attn_verify_ws2<WS2S, true, 1> : attn_verify_ws2<WS2S, true, 0>;
if (!init) { set_attrs(attn_verify_ws2<WS2S, true, 1>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, true, 0>, wsv2_smem<WS2S>()); init = true; }
launch(f, grid, 640, wsv2_smem<WS2S>(), cl, st, p);
} else if (warps == 6) {
if (page_size == 1 && B * L > 128) {
static bool init = false;
auto f = cl <= 2 ? attn_verify_ws2<WS2S, false, 1, true, 8> : attn_verify_ws2<WS2S, false, 0, true, 4>;
if (!init) { set_attrs(attn_verify_ws2<WS2S, false, 1, true, 8>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, false, 0, true, 4>, wsv2_smem<WS2S>()); init = true; }
launch(f, grid, cl <= 2 ? 768 : 640, wsv2_smem<WS2S>(), cl, st, p);
} else {
static bool init = false;
auto f = cl <= 2 ? attn_verify_ws2<WS2S, false, 1> : attn_verify_ws2<WS2S, false, 0>;
if (!init) { set_attrs(attn_verify_ws2<WS2S, false, 1>, wsv2_smem<WS2S>()); set_attrs(attn_verify_ws2<WS2S, false, 0>, wsv2_smem<WS2S>()); init = true; }
launch(f, grid, 640, wsv2_smem<WS2S>(), cl, st, p);
}
} else if (warps == 9 && sl) {
static bool init = false;
auto f = attn_verify_ws<4, true>;
if (!init) { set_attrs(f, wsv_smem<4>()); init = true; }
launch(f, grid, 288, wsv_smem<4>(), cl, st, p);
} else if (warps == 9) {
static bool init = false;
auto f = attn_verify_ws<4, false>;
if (!init) { set_attrs(f, wsv_smem<4>()); init = true; }
launch(f, grid, 288, wsv_smem<4>(), cl, st, p);
} else if (sl) {
static bool init = false;
auto f = attn_verify_wg<4, true>;
if (!init) { set_attrs(f, verwg_smem<4>()); init = true; }
launch(f, grid, 256, verwg_smem<4>(), cl, st, p);
} else {
static bool init = false;
auto f = attn_verify_wg<4, false>;
if (!init) { set_attrs(f, verwg_smem<4>()); init = true; }
launch(f, grid, 256, verwg_smem<4>(), cl, st, p);
}
}
"""
ATTN3_CPP = r"""
void launch_attn(long long qkv, long long cache_loc, long long seq_lens, long long page_table, long long k_cache,
long long v_cache, long long k_scale, long long v_scale, long long inv_freq, long long out,
long long ws_o, long long ws_lse, long long counters, long long prof, int B, int L, int Hq, int Hkv,
int page_size, int max_pages, int window, int nsplit, int cl, int warps, int rope, double sm_scale,
long long stream, int flags);
int occupancy(int which, int cl);
"""
ATTN3_EXT_NAME = "muse_attn3_atcs17e"
VERIFY_FULL3 = "ws2"
VERIFY_SL3 = "ws2"
SL_PLAN3 = 1
FLAT3 = 1
FLAT3_MINB = 2
_OCC3 = {}
_WS3 = {}
def _capacity3(which, cl):
 key = (which, cl)
 if key not in _OCC3:
  _OCC3[key] = _ATTN3_EXT().occupancy(which, cl) * cl
 return _OCC3[key]
def _plan3(B, L, nhp, window, max_keys):
 if (FLAT3 and L > 1 and not window and FLAT3_MINB <= B <= 64
and B * ((max_keys + L + 63) // 64 + 64) * 264 < (1 << 32)):
  return max(1, _capacity3(7, 1) // nhp), 1, 7
 keys = min(max_keys, window + L) if window else max_keys
 units = B * nhp
 if L > 1 and window and units * L <= 8:
  return 8, 8, 18
 if L == 1:
  tiles = (keys + 31) // 32
  warps = 8 if units <= 2 else 4
  if window:
   ns = 8
  elif units >= 32:
   ns = 8
  elif units >= 16:
   ns = 16
  else:
   ns = 8
   while ns * 2 * units <= 256 and ns * 2 * warps * 2 <= tiles:
    ns *= 2
  which = 1 if warps == 8 else 0
  if not window and warps == 4:
   warps, which = 5, 3
  if not window and warps == 8:
   warps, which = 3, 8
  if not window and ns > 16 and units * ns > _capacity3(which, 8):
   ns8 = max(8, (_capacity3(which, 8) // units) // 8 * 8)
   if ns8 * 8 >= ns * 7 or units * ns > _capacity3(which, 2):
    ns = ns8
 else:
  tiles = (keys + 63) // 64
  warps = {"wg": 8, "ws": 9, "ws2": 6}[VERIFY_SL3 if window else VERIFY_FULL3]
  which = {8: 2, 9: 6, 6: 5}[warps]
  if window and warps == 6 and SL_PLAN3 == 1:
   cap = _capacity3(which, 2)
   ns = 8
   while ns > 1 and units * ns > cap:
    ns //= 2
   return ns, min(ns, 2), warps
  if window:
   ns = 16 if units * 16 <= _capacity3(which, 16) else 8
  elif units >= 32:
   ns = 8
  elif units >= 16:
   ns = 16
  else:
   cap = _capacity3(which, 8)
   ns = max(8, min((cap // units) // 8 * 8, (tiles // 2) // 8 * 8))
 if ns <= 16:
  while ns > 1 and units * ns > _capacity3(which, min(ns, 8) if window else 1):
   ns //= 2
 cl = 16 if ns == 16 and units * 16 <= _capacity3(which, 16) else min(ns, 8)
 while cl > 1 and (ns % cl or units * ns > _capacity3(which, cl)):
  cl //= 2
 if window and L == 1 and warps == 4 and cl == 8 and units * ns <= 128:
  warps = 2
 return ns, cl, warps
def _workspace3(device, B, nhp, nclu, rows):
 key = (str(device), B, nhp, nclu, rows)
 ws = _WS3.get(key)
 if ws is None:
  ws = (torch.empty(max(1, B * nhp * nclu * rows * 64), dtype=torch.float32, device=device),
torch.empty(max(1, B * nhp * nclu * rows), dtype=torch.float32, device=device),
torch.zeros(B * nhp * 16, dtype=torch.int32, device=device))
  _WS3[key] = ws
 return ws
_SXBK_WS = {}
def _sxbk_ws(device, units):
 key = (str(device), units)
 w = _SXBK_WS.get(key)
 if w is None:
  w = torch.zeros(units * 16 * 72, dtype=torch.float32, device=device)
  _SXBK_WS[key] = w
 return w
def _use3(batch, length, window):
 return True
_ATTN3_NOPDL = 0
_ATTN3 = None
def _ATTN3_EXT():
 global _ATTN3
 if _ATTN3 is None:
  _ATTN3 = load_inline(
name=ATTN3_EXT_NAME,
cpp_sources=ATTN3_CPP,
cuda_sources=ATTN3_CUDA,
functions=["launch_attn", "occupancy"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
verbose=False,
)
 return _ATTN3
ATT7_CUDA_SRC = r"""#define TLVQ 1
#define OKC_UNR8 1
#ifndef AF_PG
#define AF_PG 1
#endif
#ifndef AF_PGW
#define AF_PGW 0
#endif
#ifndef AF_PGS
#define AF_PGS 0
#endif
#ifndef AF_PGH
#define AF_PGH 1
#endif
#ifndef AF_PL
#define AF_PL 0
#endif
#ifndef AF_ZS
#define AF_ZS 1
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
#ifndef OKC_SM90
#define OKC_SM90 0
#endif
#ifndef OKC_NP
#define OKC_NP 128
#endif
#ifndef OKC_WS
#define OKC_WS 1
#endif
#ifndef OKC_WS8
#define OKC_WS8 1
#endif
#ifndef OKC_NP8
#define OKC_NP8 128
#endif
#ifndef OKC_WSMINB
#define OKC_WSMINB 2
#endif
#ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_PREGS
#define OKC_PREGS 0
#endif
#ifndef OKC_TMAPG
#define OKC_TMAPG 1
#endif
#ifndef OKC_XHALFPV
#define OKC_XHALFPV 0
#endif
#ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0
#endif
#ifndef OKC_FENCEAR
#define OKC_FENCEAR 0
#endif
#ifndef OKC_MRGDBG
#define OKC_MRGDBG 0
#endif
#ifndef OKC_MERGE2
#define OKC_MERGE2 1
#endif
#ifndef OKC_MERGE3
#define OKC_MERGE3 1
#endif
#ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1
#endif
#ifndef OKC_MAGICDIV
#define OKC_MAGICDIV 1
#endif
#ifndef OKC_SC1
#define OKC_SC1 1
#endif
#ifndef OKC_ONE
#define OKC_ONE 1
#endif
#ifndef OKC_QDIRECT
#define OKC_QDIRECT 1
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 1
#endif
#ifndef OKC_PDLLATE
#define OKC_PDLLATE 0
#endif
#ifndef OKC_QP16
#define OKC_QP16 1
#endif
#ifndef OKC_ONENEW
#define OKC_ONENEW 1
#endif
#ifndef OKC_SC8
#define OKC_SC8 1
#endif
#ifndef OKC_PINDIV
#define OKC_PINDIV 1
#endif
#ifndef OKC_ONEPRED
#define OKC_ONEPRED 1
#endif
#ifndef OKC_LATETID
#define OKC_LATETID 1
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1
#endif
#ifndef OKC_PFAST
#define OKC_PFAST 1
#endif
#ifndef OKC_PGCONT
#define OKC_PGCONT 0
#endif
#ifndef OKC_TMAPG8
#define OKC_TMAPG8 0
#endif
#ifndef OKC_ST8F
#define OKC_ST8F 4
#endif
#ifndef OKC_COOP
#define OKC_COOP 1
#endif
#ifndef OKC_PVW
#define OKC_PVW 0
#endif
#ifndef OKC_WGDEC
#define OKC_WGDEC 1
#endif
#ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
#endif
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#ifndef OKC_EXH2
#define OKC_EXH2 0
#endif
#ifndef OKC_PV8
#define OKC_PV8 1
#endif
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1
#endif
#ifndef OKC_QSS
#define OKC_QSS 1
#endif
#ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0
#endif
#ifndef OKC_Q8RAW
#define OKC_Q8RAW 1
#endif
#ifndef OKC_PROBE_O8
#define OKC_PROBE_O8 0
#endif
#ifndef OKC_P8EMU
#define OKC_P8EMU 0
#endif
#ifndef OKC_FLATCOOP1C
#define OKC_FLATCOOP1C 0
#endif
#ifndef OKC_RAWTHR
#define OKC_RAWTHR 0
#endif
#ifndef OKC_PCHK
#define OKC_PCHK 1
#endif
#ifndef OKC_TURN
#define OKC_TURN 0
#endif
#ifndef OKC_CLSM
#define OKC_CLSM 0
#endif
#ifndef OKC_PDLKV
#define OKC_PDLKV 0
#endif
#ifndef OKC_BRFREE
#define OKC_BRFREE 0
#endif
#ifndef OKC_RARE
#define OKC_RARE 1
#endif
#ifndef OKC_PREUNR
#define OKC_PREUNR 1
#endif
#ifndef OKC_FIN1
#define OKC_FIN1 0
#endif
#ifndef OKC_PCHKTEST
#define OKC_PCHKTEST 0
#endif
#ifndef OKC_UNEV
#define OKC_UNEV 0
#endif
#ifndef OKC_W0L1
#define OKC_W0L1 0
#endif
#ifndef OKC_SEGK8
#define OKC_SEGK8 600
#endif
#ifndef OKC_SEGK1
#define OKC_SEGK1 400
#endif
#ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0
#endif
#ifndef OKC_W0EARLY
#define OKC_W0EARLY 1
#endif
#ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0
#endif
#ifndef OKC_W0BID
#define OKC_W0BID 1
#endif
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0
#endif
#ifndef OKC_W0SPEC
#define OKC_W0SPEC 1
#endif
#ifndef OKC_W0SPECTEST
#define OKC_W0SPECTEST 0
#endif
#ifndef OKC_CLR2
#define OKC_CLR2 1
#endif
#ifndef OKC_DBGON
#define OKC_DBGON 0
#endif
#ifndef OKC_BALPART
#define OKC_BALPART 0
#endif
#ifndef OKC_CONT
#define OKC_CONT 0
#endif
#ifndef OKC_DYN
#define OKC_DYN 0
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3
#endif
#if OKC_DYN && !OKC_CONT
#error "OKC_DYN needs OKC_CONT"
#endif
#ifndef OKC_TQ
#define OKC_TQ 1
#endif
#ifndef OKC_TQF
#define OKC_TQF 80
#endif
#ifndef OKC_TQC
#define OKC_TQC 2
#endif
#ifndef OKC_TQMIN
#define OKC_TQMIN 8192
#endif
#ifndef OKC_TQLA
#define OKC_TQLA 9
#endif
#ifndef OKC_FINWARM
#define OKC_FINWARM 0
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
#endif
#ifndef OKC_TANHSIG
#define OKC_TANHSIG 0
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0
#endif
#ifndef OKC_XP_NORESC
#define OKC_XP_NORESC 0
#endif
#ifndef OKC_INV2
#define OKC_INV2 1
#endif
#ifndef OKC_OZF
#define OKC_OZF 1
#endif
#ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1
#endif
#ifndef OKC_XP_MASKRO
#define OKC_XP_MASKRO 0
#endif
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
#endif
#ifndef OKC_DSHFL
#define OKC_DSHFL 1
#endif
#ifndef OKC_PARITY
#define OKC_PARITY 1
#endif
#ifndef OKC_SENSE2
#define OKC_SENSE2 0
#endif
#ifndef OKC_UNRN
#define OKC_UNRN 1
#endif
#ifndef OKC_ADDRN
#define OKC_ADDRN 1
#endif
#ifndef OKC_OFF32
#define OKC_OFF32 1
#endif
#ifndef OKC_UNR8
#define OKC_UNR8 2
#endif
#ifndef OKC_RED4
#define OKC_RED4 1
#endif
#ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
#endif
#ifndef OKC_LATESYNC
#define OKC_LATESYNC 1
#endif
#ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1
#endif
#ifndef OKC_QKFIRST
#define OKC_QKFIRST 1
#endif
#ifndef OKC_FPART
#define OKC_FPART 1
#endif
#ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1
#endif
#ifndef OKC_PTPF
#define OKC_PTPF 1
#endif
#ifndef OKC_FPRO
#define OKC_FPRO 0
#endif
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1
#endif
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
#ifndef OKC_PK2
#define OKC_PK2 1
#endif
#ifndef OKC_YIELD
#define OKC_YIELD 0
#endif
#ifndef OKC_ST1F
#define OKC_ST1F 3
#endif
#ifndef OKC_STN
#define OKC_STN 3
#endif
#ifndef OKC_PACK4
#define OKC_PACK4 0
#endif
#ifndef OKC_UARGS
#define OKC_UARGS 1
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#ifndef OKC_INEW
#define OKC_INEW 0
#endif
#ifndef OKC_ADDR
#define OKC_ADDR 1
#endif
#ifndef OKC_FASTSC
#define OKC_FASTSC 1
#endif
#ifndef OKC_STSM
#define OKC_STSM 0
#endif
#ifndef OKC_STSMPR
#define OKC_STSMPR 1
#endif
#ifndef OKC_TCHUNK
#define OKC_TCHUNK 1
#endif
#ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0
#endif
#ifndef OKC_EXH8
#define OKC_EXH8 0
#endif
#ifndef AT_HX
#define AT_HX 1
#endif
#ifndef AT_HXH
#define AT_HXH 3
#endif
#ifndef AT_HXN
#define AT_HXN 1
#endif
#ifndef AT_STSM8
#define AT_STSM8 0
#endif
#ifndef OKC_LAZY1
#define OKC_LAZY1 0
#endif
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1
#endif
#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
#endif
#ifndef OKC_QROLL
#define OKC_QROLL 0
#endif
#ifndef OKC_CLR4
#define OKC_CLR4 1
#endif
#ifndef OKC_SENSE
#define OKC_SENSE 0
#endif
#ifndef OKC_WSPLIT
#define OKC_WSPLIT 500
#endif
#ifndef OKC_F2
#define OKC_F2 0
#endif
#ifndef OKC_S2
#define OKC_S2 0
#endif
#ifndef OKC_PTR
#define OKC_PTR 0
#endif
#ifndef OKC_PTRD
#define OKC_PTRD 2
#endif
#ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0
#endif
#ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0
#endif
#ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#ifndef OKC_SMDBG
#define OKC_SMDBG 0
#endif
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_PROFDEP
#define OKC_PROFDEP 0
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
#ifndef AT_QT
#define AT_QT 1
#endif
#ifndef AT_QTS
#define AT_QTS 1.f
#endif
#define AT_QTON(L_, F_) (AT_QT && (L_) == 8 && OKC_SM90 && OKC_Q8RAW && PV8ON && OKC_QSS && (!(F_) || OKC_PV8FLAT))
#ifndef AT_QTOFFM
#define AT_QTOFFM 11
#endif
#define AT_QTK(L_, F_, M_) (AT_QTON(L_, F_) && ((M_) & 15) != AT_QTOFFM)
#ifndef AF_HS
#define AF_HS 1
#endif
#ifndef AF_QD7
#define AF_QD7 0
#endif
template <int L, bool F>
struct Cfg {
static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);
static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
static constexpr int NTX = NT + NP;
static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);
static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
"producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
const __nv_bfloat16* qkv;
const int* seq_lens;
const int64_t* cache_loc;
uint8_t* k_cache;
uint8_t* v_cache;
const int* page_table;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
__nv_bfloat16* out;
float* ws_acc;
float* ws_l;
int* ws_cnt;
int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
long long* dbg;
int cs, ncl;
float* scratch;
int* bar;
int ld_qkv, row_bytes;
float scale_log2;
int tma;
int coop;
int lp;
int lrb;
int off32;
int w0;
int resident;
unsigned ns_magic;
int unev;
int pdlf;
CUtensorMap tk, tv;
CUtensorMap tpt;
};
__device__ __forceinline__ int tq_pool(int n) {
return n >= OKC_TQMIN ? (int)(((long long)n * OKC_TQF) / (1000LL * TILE)) : 0;
}
__device__ __forceinline__ bool tq_gate(const Params& p) {
return p.window == 0 && !p.coop && p.nc == 1 && p.B * (p.Hkv >> 1) <= 1024;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint32_t bf2_rn(float x, float y) {
const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint4 q8f(const __nv_bfloat16* s) {
return *reinterpret_cast<const uint4*>(s);
}
__device__ __forceinline__ uint4 q8cg(const __nv_bfloat16* s) {
return __ldcg(reinterpret_cast<const uint4*>(s));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4z(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#ifndef OKC_TMA
#define OKC_TMA 0
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
for (int spin = 0; spin < (1 << 16); ++spin) {
uint32_t ok;
asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
: "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
if (ok) break;
}
#endif
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
else __syncthreads();
}
__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
__device__ __forceinline__ uint32_t hx_h2(float x) {
uint16_t h;
asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
return (uint32_t)h * 0x10001u;
}
__device__ __forceinline__ float hx_lo(uint32_t v) {
float f;
asm("{\n.reg .b16 l, u;\nmov.b32 {l, u}, %1;\ncvt.f32.f16 %0, l;\n}" : "=f"(f) : "r"(v));
return f;
}
__device__ __forceinline__ float hx_hi(uint32_t v) {
float f;
asm("{\n.reg .b16 l, u;\nmov.b32 {l, u}, %1;\ncvt.f32.f16 %0, u;\n}" : "=f"(f) : "r"(v));
return f;
}
__device__ __forceinline__ uint32_t hx_max2(uint32_t a, uint32_t b) {
uint32_t d;
asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__constant__ uint32_t at_hxk_c = 0x9A009A00u;
template <int HX>
__device__ __forceinline__ uint32_t hx_pk4(uint32_t a, uint32_t b, uint32_t sa, uint32_t sb, uint32_t k) {
constexpr uint32_t TOP = 0x007F007Fu;
uint32_t t0, t1;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(t0) : "r"(a), "r"(sa), "r"(sb));
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(t1) : "r"(b), "r"(sa), "r"(sb));
return prmt(__viaddmin_s16x2_relu(t0, k, TOP), __viaddmin_s16x2_relu(t1, k, TOP), 0x6420u);
}
template <int HX>
__device__ __forceinline__ float hx_q(float m) {
constexpr float M = 8.f;
constexpr float C = 1592.f;
const float D = rintf(m * M) - M * (float)AT_HXH;
uint16_t h;
asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(C - D));
float b;
asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(h));
return (C - b) * (1.f / M);
}
template <int HX>
__device__ __forceinline__ uint32_t hx_b(float d) {
return hx_h2(1592.f - 8.f * d);
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
#else
const uint32_t h = prmt(x, 0u, 0x7170);
const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
__half2 v = *reinterpret_cast<const __half2*>(&bits);
v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
return *reinterpret_cast<uint32_t*>(&v);
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
#if OKC_P8EMU
{
uint16_t q8;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q8) : "f"(ex2(lo)), "f"(ex2(hi)));
uint32_t h;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q8));
return h;
}
#endif
#if OKC_EXH2
uint32_t x = pack_h2(lo, hi), y;
asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
return y;
#else
return pack_h2(ex2(lo), ex2(hi));
#endif
}
__device__ __forceinline__ float pr8(float x) {
#if OKC_PROBE_O8
return __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
#else
return x;
#endif
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
asm volatile(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
mma_f16(c, cvt2(a0), cvt2(a1), cvt2(a0 >> 16), cvt2(a1 >> 16), cvt2(b0), cvt2(b0 >> 16));
mma_f16(c, cvt2(a2), cvt2(a3), cvt2(a2 >> 16), cvt2(a3 >> 16), cvt2(b1), cvt2(b1 >> 16));
#endif
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
uint32_t* b1) {
const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
const int k0 = kb + 2 * tig;
const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
uint32_t x;
x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
#if OKC_FENCEAR
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
__threadfence();
#endif
}
__device__ __forceinline__ uint64_t el_pol() {
uint64_t pol;
asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void red_f32(float* a, float x) {
asm volatile("red.global.add.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(x), "l"(el_pol()) : "memory");
}
__device__ __forceinline__ void st_el_f4(float* a, float4 v) {
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(el_pol()) : "memory");
}
__device__ __forceinline__ void st_el_f1(float* a, float v) {
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(v), "l"(el_pol()) : "memory");
}
__device__ __forceinline__ void st_el_u4(void* a, uint4 v) {
asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(el_pol()) : "memory");
}
__device__ __forceinline__ void st_el_u2(void* a, uint2 v) {
asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;" ::"l"(a), "r"(v.x), "r"(v.y), "l"(el_pol()) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w), "l"(el_pol()) : "memory");
#else
red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}
__device__ __forceinline__ long long gtime() {
long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
#define DBG(k) \
 if (OKC_DBGON && p.dbg && threadIdx.x == 0) \
 p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
: "memory");
#endif
}
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#if OKC_PROF
#define PROF_INIT long long _pt = clock64(); long long _pa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define PROF_MARK(k) do { const long long _t = clock64(); _pa[k] += _t - _pt; _pt = _t; } while (0)
#define PROF_TILE (_pa[7] += 1)
#define PROF_DUMP do { if (p.dbg && lane == 0) { \
 const int _w = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * (blockDim.x / 32) + warp; \
 for (int _k = 0; _k < 8; ++_k) atomicAdd(reinterpret_cast<unsigned long long*>(p.dbg + 65536 + _w * 8 + _k), \
 (unsigned long long)_pa[_k]); } } while (0)
#else
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
"=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
"=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
"=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
: "l"(da), "l"(db), "r"(0));
#endif
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
#endif
}
__device__ __forceinline__ void wgmma_m64n128k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
: "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
"%16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
const float rd = __fdividef(1.f, __int2float_rn(d));
int q = __float2int_rz(__int2float_rn(x) * rd);
const int r = x - q * d;
q += (r >= d) - (r < 0);
return q;
}
__device__ __forceinline__ uint32_t ex2_e4m3x4_h(float x0, float x1, float x2, float x3) {
uint32_t a, b, ea, eb;
asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(a) : "f"(x0), "f"(x1));
asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(b) : "f"(x2), "f"(x3));
asm("ex2.approx.f16x2 %0, %1;" : "=r"(ea) : "r"(a));
asm("ex2.approx.f16x2 %0, %1;" : "=r"(eb) : "r"(b));
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(ea));
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(eb));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float sigm(float x) {
#if OKC_TANHSIG
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
return fmaf(0.5f, t, 0.5f);
#else
return __fdividef(1.f, 1.f + __expf(-x));
#endif
}
__device__ __forceinline__ float ex2_poly(float x) {
x = fmaxf(x, -127.f);
const float j = floorf(x);
const float f = x - j;
float p = fmaf(f, 0.0790209f, 0.2249424f);
p = fmaf(f, p, 0.6960656f);
p = fmaf(f, p, 0.9999893f);
return __int_as_float(__float_as_int(p) + ((int)j << 23));
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
#if OKC_OFF32
typedef int ix_t;
#else
typedef int64_t ix_t;
#endif
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
#if OKC_OFF32
if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
#endif
return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
for (int e0 = 0; e0 < N; e0 += NTH) {
const int e = e0 + tid;
if ((N % NTH) == 0 || e < N) f(e);
}
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
#if OKC_PACK4
uint32_t r;
asm("{\n.reg .b16 l, h;\n"
"cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n"
"cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
"mov.b32 %0, {l, h};\n}"
: "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
return r;
#else
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}
__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
__device__ __forceinline__ uint32_t at_hsub2(uint32_t a, uint32_t b) {
uint32_t d;
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
__half2_raw a, b;
a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(a), "f"(x), "f"(y), "l"(el_pol()) : "memory");
#else
red_f32(a, x); red_f32(a + 1, y);
#endif
}
__device__ __forceinline__ float quad_max(float v) {
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
return v;
}
__device__ __forceinline__ float quad_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
return v;
}
__device__ __forceinline__ float oct_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 4);
return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return (int)r;
#else
return blockIdx.x % p.cs;
#endif
}
__device__ __forceinline__ int cl_gid(const Params& p) {
return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
__syncthreads();
if (threadIdx.x == 0) {
int* bar = p.bar + cl_gid(p);
__threadfence();
atomicAdd(bar, 1);
const int target = phase * p.cs;
SPIN_T0;
while (true) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
if (v >= target) break;
SPIN_CHECK;
}
__threadfence();
}
__syncthreads();
#endif
}
__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
if (threadIdx.x == 0) {
int* bar = p.bar + cl_gid(p);
if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
}
#endif
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t a = smem_u32(local + off_floats), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
return v;
#else
const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint32_t a = smem_u32(local + off_floats), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
return v;
#else
return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
}
template <int L, bool F>
struct Smem {
uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
uint64_t mbar[8];
uint64_t pbar[4];
int pgc;
int dbgn;
int vidx;
alignas(128) int pidx[4][80];
uint64_t full[8];
uint64_t empty[8];
uint64_t vtf[2];
uint64_t vte[2];
uint64_t qdone;
int claim[2];
int nxt[4][2];
int idx[2 * Cfg<L, F>::STAGES * TILE * ((L == 8 && !F && AF_HS) ? 2 : 1)];
#if OKC_SM90
alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? ((AT_QTON(L, F) && !F) ? 16384 : 8192) : 16];
#else
uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
__device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
__nv_bfloat16 kvst[L * 4 * 64];
__nv_bfloat16 gst[L * 4 * 64];
uint8_t kn[L * ROWB];
uint8_t vn[L * ROWB];
float cs[L * 32];
float sn[L * 32];
float ifreq[32];
float scl[4];
long long cloc[L];
int flag;
int sense;
int cum[F ? MAXB + 1 : 1];
int seg[F ? MAXSEG : 1][3];
int nseg;
int fcs, fce;
int pseg[F ? MAXSEG : 1][3];
int pnseg, pchunk;
int dq[F ? 16 : 1][4];
uint64_t dqf[F ? 16 : 1];
uint64_t dqe[F ? 16 : 1];
};
#if OKC_SM90
static_assert(!AT_QTON(8, true) || (__builtin_offsetof(Smem<8, true>, kvst) == __builtin_offsetof(Smem<8, true>, q8s) + 8192 && __builtin_offsetof(Smem<8, true>, gst) == __builtin_offsetof(Smem<8, true>, kvst) + 4096), "AT_QT: FLAT lo plane overlays kvst + gst");
#endif
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
const int row0, const int bp, float* RB, float* RL) {
constexpr int NT = Cfg<L, false>::NT;
const int tid = threadIdx.x;
bool fin = true;
const int clu = fdiv_i(blockIdx.x, CS);
const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
red_v4(acc, a.x, a.y, a.z, a.w);
}
for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
__threadfence();
__syncthreads();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
S.flag = (old == p.ncl - 1);
}
__syncthreads();
fin = S.flag;
if (fin) {
__threadfence();
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
constexpr int NCM = 4;
float4 v[NCM];
#pragma unroll
for (int c = 0; c < NCM; ++c)
if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < NCM; ++c) {
if (c < p.nc) {
a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
st_el_f4(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4, make_float4(0.f, 0.f, 0.f, 0.f));
}
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
}
for (int e = tid; e < RPC; e += NT) {
float a = 0.f;
for (int c = 0; c < p.nc; ++c) {
float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
a += __ldcg(lw);
st_el_f1(lw, 0.f);
}
RL[e] = a;
}
if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
__syncthreads();
}
return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
const int n_keys, const int chunk) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int tid = threadIdx.x;
const int CS = p.cs, rank = cl_rank(p);
const int RPC = fdiv_i(L * 16, CS);
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
float* RB = PL + 1024;
float* RL = RB + RPC * 64;
constexpr int REGION = L * 16 * 64 + 1024;
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
{
float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
__threadfence();
}
#endif
if (OKC_CLDBG) DBG(7);
cl_sync(p, 1);
DBG(4);
long long dbgc0 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
const int row0 = rank * RPC;
#if OKC_CLR2
if constexpr (L == 1) {
const int TOT0 = RPC * 17 * CS;
const int lcs = 31 - __clz(CS);
#pragma unroll 1
for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
int TOT = TOT0;
if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
float4 v[2];
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k < TOT) {
if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
}
}
#pragma unroll
for (int u = 0; u < 2; ++u) {
for (int off = 1; off < CS; off <<= 1) {
v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
}
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
if (k < TOT && q == 0) {
if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
else RL[rl] = v[u].x;
}
}
}
}
} else
#endif
{
constexpr int CSMAX = 16;
#if OKC_CLR4
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll 1
for (int q0 = 0; q0 < CS; q0 += 4) {
float4 v[4];
float lv[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
#else
lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
}
#pragma unroll
for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
if (false)
#endif
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 v[CSMAX];
float lv[CSMAX];
#pragma unroll
for (int q = 0; q < CSMAX; ++q) {
if (q < CS) {
v[q] = cl_ld4(p, PB, q, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
#else
lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
}
}
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll
for (int q = 0; q < CSMAX; ++q)
if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
}
if (OKC_CLDBG) {
long long c1;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
}
if (OKC_CLDBG) DBG(8);
DBG(14);
cl_sync(p, 2);
cl_done(p);
DBG(6);
bool fin = true;
if (OKC_CLDBG) DBG(9);
if (p.ncl > 1) {
fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
}
if (fin) {
if (OKC_CLDBG) DBG(10);
long long dbgc2 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
const float vscale = S.scl[1];
for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
const int e = eb + (tid & 31);
const bool act = e < RPC * 16;
const int rl = act ? (e >> 4) : 0, c4 = e & 15;
const int row = row0 + rl;
const int j = row >> 4, hh = row & 15;
const float lsum = act ? RL[rl] : 0.f;
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float2 gt = __bfloat1622float2(g2[k]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
ow[k] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) st_el_u2(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4, ov);
}
if (OKC_CLDBG) {
long long c3;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
}
DBG(5);
}
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
for (int e = threadIdx.x; e < RPC * 8; e += NT) {
const int rl = e >> 3, ch = e & 7;
const int row = row0 + rl, j = row >> 4, hh = row & 15;
*reinterpret_cast<uint4*>(&S.gst[rl * 64 + ch * 8]) =
q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8);
}
}
__device__ __forceinline__ float4 af_l4(const float4* a) {
if constexpr (AF_PL) return *a;
else return __ldcg(a);
}
__device__ __forceinline__ float af_l1(const float* a) {
if constexpr (AF_PL) return *a;
else return __ldcg(a);
}
template <int L, bool ZL = false>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
const bool act, float (&y)[8], float& lsum) {
if (OKC_SC1 && p.nc == 1) {
if (act) {
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
const float4 xa = af_l4(reinterpret_cast<const float4*>(acc));
const float4 xb = af_l4(reinterpret_cast<const float4*>(acc) + 1);
const float lc = af_l1(p.ws_l + (bp * L + j) * 16 + hh);
y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
lsum += lc;
if constexpr (!(AF_ZS && ZL)) {
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
}
}
return;
}
if (OKC_SC8 && p.nc == 8) {
if (act) {
float4 xa[8], xb[8];
float lc[8];
#pragma unroll
for (int c = 0; c < 8; ++c) {
const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[c] = af_l4(reinterpret_cast<const float4*>(acc));
xb[c] = af_l4(reinterpret_cast<const float4*>(acc) + 1);
lc[c] = af_l1(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
}
#pragma unroll
for (int c = 0; c < 8; ++c) {
y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
lsum += lc[c];
if constexpr (!(AF_ZS && ZL)) {
float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + (((bp * 8 + c) * L + j) * 16 + hh), 0.f);
}
}
}
return;
}
#pragma unroll 1
for (int c0 = 0; c0 < p.nc; c0 += 4) {
float4 xa[4], xb[4];
float lc[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
lc[u] = 0.f;
if (act && c < p.nc) {
const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = af_l4(reinterpret_cast<const float4*>(acc));
xb[u] = af_l4(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = af_l1(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
}
}
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
if (act && c < p.nc) {
y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
lsum += lc[u];
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + (((bp * p.nc + c) * L + j) * 16 + hh), 0.f);
}
}
}
}
template <int L>
__device__ __forceinline__ void zero_copies(const Params& p, const int bp, const int j, const int hh, const int part, const bool act) {
if constexpr (AF_ZS) {
if (!act) return;
if (OKC_SC1 && p.nc == 1) {
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
return;
}
if (OKC_SC8 && p.nc == 8) {
#pragma unroll
for (int c = 0; c < 8; ++c) {
float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + (((bp * 8 + c) * L + j) * 16 + hh), 0.f);
}
}
}
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
const int dry) {
const int tid = threadIdx.x;
constexpr int PASSES = L * 16 / (NT / 8);
constexpr int GP = PASSES >= 2 ? 2 : 1;
const int part = tid & 7;
#pragma unroll 1
for (int p0 = 0; p0 < PASSES; p0 += GP) {
float4 xa[GP], xb[GP];
float lc[GP];
uint4 graw[GP];
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
graw[u] = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
}
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
if (!dry) {
st_el_f4(acc, make_float4(0.f, 0.f, 0.f, 0.f));
st_el_f4(acc + 4, make_float4(0.f, 0.f, 0.f, 0.f));
if (part == 0) st_el_f1(p.ws_l + ((bp * L + j) * 16 + hh), 0.f);
}
const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (!dry) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
}
}
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
SM& S = *Sp;
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
const int start_, const int end_, const int seq_, const int n_keys_,
const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
const bool skip_init_ = false, const int tqp_ = 0) {
#if OKC_UARGS
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#else
#define UNI(x) (x)
#endif
const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
constexpr bool ONE = !FLAT && (MODE & 4) != 0;
constexpr bool HS = AF_HS && !FLAT && L == 8 && (MODE & 16) != 0;
constexpr int TS = HS ? 2 * TILE : TILE;
const int hsh = HS ? (int)(blockIdx.x & 1) : 0;
const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr bool WS = Cfg<L, FLAT>::WS;
const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
const int g = lane >> 2, tig = lane & 3;
const int split = first ? 0 : 1;
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
const int ntiles = ONE ? 1 : (end - start + TS - 1) / TS;
constexpr bool TQ = OKC_TQ && L == 1 && FLAT && Cfg<L, FLAT>::WS && !CONT && !PTR && !OKC_DYN;
const bool tq_dyn = TQ && tqp_ > 0;
if constexpr (WS) {
constexpr int NP = Cfg<L, FLAT>::NP;
constexpr int PR = NP / 8;
constexpr int PK = TILE / PR;
if (!CONT && !skip_init_) {
if (ROLE == 2 && tid == 0) {
for (int st = 0; st < STAGES; ++st) {
mbar_init_n(&S.full[st], NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
}
if constexpr (PTR) {
for (int k = 0; k < 2; ++k) {
mbar_init_n(&S.vtf[k], NP);
mbar_init_n(&S.vte[k], NT / 32);
}
mbar_init_n(&S.qdone, NT / 32);
}
mbar_fence_init();
}
__syncthreads();
}
if constexpr (ROLE == 1) {
const int q = tid - NT;
if (q == 0) FPRO_STAMP(42);
const int ch = q & 7, r0 = q >> 3;
const int* ptr = p.page_table + (ix_t)b * p.max_pages;
const int cache_end = min(end, seq);
int pg[PK];
#if OKC_PFAST
static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
#endif
constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
constexpr int PS = 4, PD = 3;
int pgb = 0;
if constexpr (TMAPG_ON) {
if constexpr (OKC_PGCONT) {
pgb = S.pgc;
} else {
if (q == 0) {
for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
mbar_fence_init();
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
}
const long long pt_total = (long long)p.B * p.max_pages;
const long long pt_lim = (pt_total + 3) & ~3LL;
auto fetch_at = [&](int x, int t0x) {
const int slot = (pgb + x) % PS;
const long long e0 = (long long)b * p.max_pages + (t0x >> p.lp);
const long long w0 = e0 & ~3LL;
const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
const int bytes = (int)(w1 - w0) * 4;
mbar_expect_tx(&S.pbar[slot], bytes);
bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
};
int tq_nxt = 0, tq_cl = 0, tq_pos = 0, tq_st = 0, tq_dq = 0;
const int tq_nb = max(0, tqp_ - 6) / OKC_TQC;
const int tq_nch = tq_nb + (tqp_ - tq_nb * OKC_TQC);
const int tq_pb = seq + L - tqp_ * TILE;
auto tq_take = [&]() -> int {
if (tq_cl == 0) {
if (tq_st == 2) return -1;
const int j = tq_nxt;
const int sl = tq_dq & 15;
++tq_dq;
if (j < tq_nch) {
if (j < tq_nb) {
tq_pos = tq_pb + j * (OKC_TQC * TILE);
tq_cl = OKC_TQC;
} else {
tq_pos = tq_pb + (tq_nb * OKC_TQC + (j - tq_nb)) * TILE;
tq_cl = 1;
}
S.dq[sl][0] = tq_pos;
S.dq[sl][1] = tq_cl;
mbar_arrive(&S.dqf[sl]);
tq_nxt = atomicAdd(p.ws_cnt + 28672 + b * pairs + pair, 1);
} else {
S.dq[sl][1] = 0;
mbar_arrive(&S.dqf[sl]);
tq_st = 2;
return -1;
}
}
const int t = tq_pos;
tq_pos += TILE;
--tq_cl;
return t;
};
auto fetch_pages = [&](int x) {
if constexpr (TQ) {
if (q == 0) {
if (tq_dyn && tq_st == 0 && x + OKC_TQLA >= ntiles) {
pdl_wait();
tq_nxt = atomicAdd(p.ws_cnt + 28672 + b * pairs + pair, 1);
tq_st = 1;
}
if (x < ntiles) {
fetch_at(x, start + x * TILE);
} else if (tq_dyn) {
const int t = tq_take();
S.dq[x & 7][2] = t;
if (t >= 0) fetch_at(x, t);
}
}
} else {
if (q == 0 && x < ntiles) fetch_at(x, start + x * TILE);
}
};
if constexpr (TMAPG_ON) {
for (int x = 0; x < PD; ++x) fetch_pages(x);
}
auto load_pages_t = [&](int x, int* dst) {
const int slot = (pgb + x) % PS;
mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
const int fp = (start + x * TILE) >> p.lp;
const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
}
};
auto load_pages = [&](int x, int* dst) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
}
};
if constexpr (!TMAPG_ON) load_pages(0, pg);
if (OKC_FPRO >= 2 && q == 0) {
asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
volatile int sink = pg[0] + pg[PK - 1];
(void)sink;
FPRO_STAMP(45);
}
auto ptr_transpose = [&](int y) {
if constexpr (PTR) {
const int sty = (tb + y) % STAGES;
if (y == 0) {
mbar_wait_full(&S.qdone, 0);
for (int e = q; e < 4 * 32; e += NP)
*reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);
const int t0 = start + y * TILE;
const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
if (nlo < nhi) {
for (int e = q; e < (nhi - nlo) * 8; e += NP) {
const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
*reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
*reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);
const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
const int pr0 = (pvw >= 4) ? 1 : 0;
const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
}
}
}
fence_proxy_async();
mbar_arrive(&S.vtf[y & 1]);
}
};
PROF_INIT
if constexpr (TQ) {
static_assert(TMAPG_ON && !OKC_PGCONT && !PTR, "TQ needs the TMA page-index path");
#pragma unroll 1
for (int x = 0;; ++x) {
int t0x;
if (x < ntiles) {
t0x = start + x * TILE;
} else {
if (!tq_dyn) break;
t0x = __shfl_sync(0xffffffffu, S.dq[x & 7][2], 0);
if (x == ntiles) pdl_launch_dependents();
if (t0x < 0) break;
}
const bool stat = x < ntiles;
const int cex = stat ? cache_end : seq;
const int enx = stat ? end : seq + L;
const int st = (tb + x) % STAGES;
fetch_pages(x + PD);
{
const int slot = (pgb + x) % PS;
mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
const int fp = t0x >> p.lp;
const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = t0x + r0 + PR * k;
pg[k] = (pos < cex) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
}
}
if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
#if OKC_PFAST
if (pfast && t0x + TILE <= cex) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
}
} else
#endif
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int r = r0 + PR * k;
const int pos = t0x + r;
const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
if (pos < cex) {
#if OKC_OFF32
if (p.off32) {
const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
} else
#endif
{
const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
}
} else if (pos >= enx) {
cp_async16_zero(kb + so, p.k_cache);
cp_async16_zero(vb + so, p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
} else
for (int x = 0; x < ntiles; ++x) {
const int st = (tb + x) % STAGES;
int pgn[PK];
if constexpr (TMAPG_ON) {
fetch_pages(x + PD);
load_pages_t(x, pg);
} else {
load_pages(x + 1, pgn);
}
PROF_MARK(2);
if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
PROF_MARK(0);
if (x == 0 && q == 0) FPRO_STAMP(46);
const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
#if OKC_PFAST
if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
}
} else
#endif
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int r = r0 + PR * k;
const int pos = start + x * TILE + r;
const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
if (pos < cache_end) {
#if OKC_OFF32
if (p.off32) {
const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
} else
#endif
{
const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
}
} else if (pos >= end) {
cp_async16_zero(kb + so, p.k_cache);
cp_async16_zero(vb + so, p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);
if (x == 0 && q == 0) FPRO_STAMP(43);
if constexpr (PTR) {
if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
}
PROF_MARK(1);
PROF_TILE;
if constexpr (TMAPG_ON) {
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
} else {
#pragma unroll
for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
}
}
if constexpr (PTR) {
for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
}
if constexpr (TMAPG_ON && OKC_PGCONT) {
if (q == 0) S.pgc = pgb + ntiles;
}
PROF_DUMP;
if constexpr (!CONT) {
cp_wait<0>();
__syncthreads();
}
return true;
}
}
if constexpr (ROLE != 1) {
const int prow = tid >> 1, phalf = tid & 1;
const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
const int part = tid & 7;
const int cchunk = tid & 7, crow0 = tid >> 3;
const int kvc = HS ? hsh * 4 + (cchunk & 3) : cchunk, kvw = HS ? (cchunk >> 2) * TILE : 0;
constexpr int RPP = NT / 8;
auto issue_kv = [&](int x, bool with_new) {
const int st = x % STAGES;
const int* idxs = &S.idx[(x % IDX_SLOTS) * TS];
bool generic = false;
#if OKC_TMA
const int nv = max(0, min(TILE, min(end, seq) - (start + x * TILE)));
if (p.tma) {
if (tid == 0) mbar_expect_tx(&S.mbar[st], nv * 2 * ROWB);
if (tid < nv) {
const int pos = start + x * TILE + tid;
const int row = (idxs[tid] << p.lp) + (pos & (p.P - 1));
tma_row(S.k + st * STAGE_BYTES + tid * ROWB, &p.tk, pair * 128, row, &S.mbar[st]);
tma_row(S.v + st * STAGE_BYTES + tid * ROWB, &p.tv, pair * 128, row, &S.mbar[st]);
}
}
#endif
#if OKC_BRFREE && !OKC_TMA
{
const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
const int t0x = start + x * TILE;
auto rows = [&](auto o32) {
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const int pos = t0x + r;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
const bool cached = pos < end && pos < seq;
const bool issue = cached || pos >= end;
const bool fresh = with_new && !cached && pos < end;
const int ix = idxs[r];
const uint8_t* ks;
const uint8_t* vs;
if constexpr (decltype(o32)::value) {
const uint32_t off = ((((uint32_t)ix << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
ks = p.k_cache + off;
vs = p.v_cache + off;
} else {
const int64_t off = (((int64_t)ix << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + cchunk * 16;
ks = p.k_cache + off;
vs = p.v_cache + off;
}
if (issue) {
cp_async16(kst + so, cached ? ks : p.k_cache, cached ? 16 : 0);
cp_async16(vst + so, cached ? vs : p.v_cache, cached ? 16 : 0);
}
if (fresh) {
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
generic = true;
}
}
};
#if OKC_OFF32
if (p.off32) rows(std::true_type{});
else
#endif
rows(std::false_type{});
if (L == 8 && generic) fence_proxy_async();
return;
}
#endif
#if OKC_PFASTPR && OKC_OFF32 && !OKC_TMA
if (with_new && p.off32 && p.lp == 0 && start + x * TS + TS <= min(end, seq)) {
const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
const uint32_t col = (uint32_t)(pair * 128 + kvc * 16);
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
const uint32_t off = ((uint32_t)idxs[r + kvw] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
}
return;
}
#endif
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const int pos = start + x * TS + kvw + r;
const int sw = ((cchunk ^ (r & 7)) << 4);
uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
if (pos < end && pos < seq) {
#if OKC_TMA
if (p.tma) continue;
#endif
#if OKC_OFF32
if (p.off32) {
const uint32_t off = ((((uint32_t)idxs[r + kvw] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + kvc * 16);
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
} else
#endif
{
const int64_t row = ((int64_t)idxs[r + kvw] << p.lp) + (pos & (p.P - 1));
const int64_t off = row * p.row_bytes + pair * 128 + kvc * 16;
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
}
} else if (pos < end) {
if (with_new) {
*reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + kvc * 16);
*reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + kvc * 16);
generic = true;
}
} else {
*reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
}
}
if (L == 8 && generic) fence_proxy_async();
};
auto issue_idx = [&](int y) {
#if OKC_BRFREE
const int pos = start + y * TILE + prow;
const bool val = pos < end && pos < seq;
if (phalf == 0 && prow < TILE && y < ntiles)
cp_async4z(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), val ? pt_row + (pos >> p.lp) : pt_row, val ? 4 : 0);
#else
if (phalf == 0 && prow < TS && y < ntiles) {
const int pos = start + y * TS + prow;
if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TS + prow]), pt_row + (pos >> p.lp));
}
#endif
};
auto ws_patch = [&](int i, int st) {
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
};
auto ws_acquire = [&](int i, int st) {
mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
};
auto ws_acquire_t = [&](int i, int st, int t0, int ce) {
mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
const int lo = max(t0, seq), hi = min(t0 + TILE, ce);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
}
return lo < hi;
};
#if OKC_TMA
if (p.tma && tid == 0) {
for (int st = 0; st < STAGES; ++st) mbar_init(&S.mbar[st]);
mbar_fence_init();
}
#endif
int tidL = tid, partL = part;
constexpr int QPASS = L * 16 / RPP;
const bool has_new = end > seq || tq_dyn;
constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
(!FLAT || OKC_PV8FLAT);
constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
#if OKC_PDLKV
if (__builtin_expect(p.pdlf != 0, 0)) {
if constexpr (!WS) {
#pragma unroll
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
}
if (tid < 8) cp_async16(smem_u32(&S.ifreq[tid * 4]), p.inv_freq + tid * 4, 16);
else if (tid == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
else if (tid == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tid == 10)
cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
else if (tid >= 16 && tid < 16 + L) {
const int jj = tid - 16;
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
}
cp_commit();
cp_wait<0>();
csync<WS, NT>();
DBG(1);
if constexpr (!WS) {
constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
#pragma unroll 1
for (int k = 0; k < STAGES - 1; ++k) {
if (k < PRE && k < ntiles) issue_kv(k, false);
issue_idx(k + STAGES - 1);
if (k < PRE - 1 || k == STAGES - 2) cp_commit();
}
}
DBG(8);
pdl_wait();
if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
#pragma unroll
for (int ps = 0; ps < QPASS; ++ps) {
const int rr = ps * RPP + (tid >> 3);
const uint4 v = q8cg((p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8));
*reinterpret_cast<uint4*>(&S.qst()[rr * 64 + (tid & 7) * 8]) = v;
}
if (has_new) {
#pragma unroll
for (int ps = 0; ps < KPASS; ++ps) {
const int rr = ps * RPP + (tid >> 3);
if (rr < L * 4) {
const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + (tid & 7) * 8;
*reinterpret_cast<uint4*>(&S.kvst[rr * 64 + (tid & 7) * 8]) =
q8cg((p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col));
}
}
}
if (split == 0 && (FLAT || !M_CL)) {
tfor<L * 16, NT>(tid, [&](int e) {
const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp + 32));
});
}
} else
#endif
{
if constexpr (!WS) {
#pragma unroll
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
}
cp_commit();
if (OKC_LATETID && !WS && (MODE & 8)) {
asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL = tidL & 7;
}
pdl_wait();
if (tid == 0) FPRO_STAMP(44);
tfor<L * (HS ? 8 : 16) * 8, NT>(tidL, [&](int e) {
const int r00 = e >> 3, ch = e & 7;
const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
const int j = rr >> 4, hh = rr & 15;
*reinterpret_cast<uint4*>(&S.qst()[rr * 64 + ch * 8]) = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8);
});
if (has_new) {
tfor<L * 4 * 8, NT>(tidL, [&](int e) {
const int rr = e >> 3, ch = e & 7;
const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
*reinterpret_cast<uint4*>(&S.kvst[rr * 64 + ch * 8]) = q8f(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col);
});
}
if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
else if (tidL >= 16 && tidL < 16 + L) {
const int jj = tidL - 16;
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
}
cp_commit();
if (split == 0 && (FLAT || !M_CL)) {
tfor<L * 16, NT>(tidL, [&](int e) {
const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp + 32));
});
}
cp_wait<IDXF ? 1 : 0>();
csync<WS, NT>();
if constexpr (!FLAT && (MODE & 8) != 0) {
if (seq_real_ != seq) {
cp_wait<0>();
__syncthreads();
return false;
}
}
DBG(1);
if constexpr (!WS) {
constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
bool one = false;
#if OKC_ONETILE && OKC_OFF32 && !OKC_TMA
if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
one = true;
const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
const int cend = min(end, seq);
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
if constexpr (OKC_ONEPRED) {
const int pr = start + r;
const bool cached = !OKC_ONENEW || pr < cend;
const bool doit = cached || pr >= end;
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
} else if (!OKC_ONENEW || start + r < cend) {
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
} else if (start + r >= end) {
cp_async16_zero(kst + so, p.k_cache);
cp_async16_zero(vst + so, p.v_cache);
}
}
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) cp_commit();
}
#endif
if (!one) {
#if OKC_PREUNR
#pragma unroll
#else
#pragma unroll 1
#endif
for (int k = 0; k < STAGES - 1; ++k) {
if (k < PRE && k < ntiles) issue_kv(k, false);
issue_idx(k + STAGES - 1);
if (k < PRE - 1 || k == STAGES - 2) cp_commit();
}
}
}
DBG(8);
}
if constexpr (IDXF) {
cp_wait<STAGES - 1>();
csync<WS, NT>();
}
if (p.rope) {
tfor<L * 32, NT>(tidL, [&](int e) {
const int j = e >> 5, i = e & 31;
const float ang = (float)(seq + j) * S.ifreq[i];
float sv, cv;
#if OKC_FASTSC
const float kq = rintf(ang * 0.15915493667125702f);
float rr = fmaf(-kq, 6.25f, ang);
rr = fmaf(-kq, 0.03318530693650246f, rr);
rr = fmaf(-kq, 2.430837753308879e-10f, rr);
__sincosf(rr, &sv, &cv);
#else
sincosf(ang, &sv, &cv);
#endif
S.cs[e] = cv;
S.sn[e] = sv;
});
}
csync<WS, NT>();
DBG(9);
const float kscale = S.scl[0], vscale = S.scl[1];
const float sl2 = p.scale_log2 * kscale;
if constexpr (QDIR && OKC_QP16) {
constexpr int RP4 = NT / 4;
constexpr int QP4 = L * (HS ? 8 : 16) / RP4;
const int q4 = tidL & 3;
#pragma unroll
for (int ps = 0; ps < QP4; ++ps) {
const int r00 = ps * RP4 + (tidL >> 2);
const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
const int j = rr >> 4, hh = rr & 15;
const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
float x[16];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 fa = __bfloat1622float2(ha[e]);
const float2 fb = __bfloat1622float2(hb[e]);
x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 8; ++e) {
const int i = q4 * 8 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
const int hk4 = HS ? 0 : hh >> 3, gg4 = hh & 7;
const int r4 = j * 8 + gg4, kb = q4 * 16;
*reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
}
} else
#if OKC_QROLL
#pragma unroll 1
#else
#pragma unroll
#endif
for (int ps = 0; ps < (HS ? QPASS / 2 : QPASS); ++ps) {
const int r00 = ps * RPP + (tidL >> 3);
const int rr = HS ? (r00 >> 3) * 16 + hsh * 8 + (r00 & 7) : r00;
const int j = rr >> 4, hh = rr & 15;
const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
float x[8];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
x[2 * e] = f.x;
x[2 * e + 1] = f.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = oct_sum(ss);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
uint4 qw;
uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
static_assert(!(AT_QTK(L, FLAT, MODE) && QDIR), "AT_QT: QDIR path has no lo plane");
const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? (AT_QTK(L, FLAT, MODE) ? AT_QTS : 1.f) : sl2;
const int hk = HS ? 0 : hh >> 3, gg = hh & 7;
if constexpr (QDIR) {
const int r = j * 8 + gg, kb = partL * 8;
*reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
continue;
}
#pragma unroll
for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
if constexpr (WS) {
*reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
} else {
uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
*reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
}
}
if constexpr (QDIR) fence_proxy_async();
DBG(10);
if (has_new) {
#pragma unroll
for (int ps = 0; ps < KPASS; ++ps) {
const int rr = ps * RPP + (tidL >> 3);
const bool live = rr < L * 4 && (!HS || (rr & 1) == hsh);
const int kind = rr / (2 * L);
const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
float x[8];
const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
x[2 * e] = f.x;
x[2 * e + 1] = f.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = oct_sum(ss);
float sc;
if (kind == 0) {
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope && live) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
sc = __fdividef(1.f, kscale);
} else {
sc = __fdividef(1.f, vscale);
}
if (live) {
uint32_t w0 = 0, w1 = 0;
#pragma unroll
for (int e = 0; e < 4; ++e) {
w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
}
uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
*reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
const int pos = seq + jj;
if ((pos >= start && pos < end) || tq_dyn) {
const int64_t row = S.cloc[jj];
uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
st_el_u2(g8, make_uint2(w0, w1));
}
}
}
}
csync<WS, NT>();
DBG(11);
if (!WS && has_new) {
for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
const int st = x % STAGES;
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const int pos = start + x * TS + kvw + r;
if (pos >= seq && pos < end) {
const int sw = ((cchunk ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + kvc * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + kvc * 16);
}
}
}
if (L == 8) fence_proxy_async();
}
if constexpr (!FLAT && OKC_FINWARM) {
if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
}
DBG(2);
constexpr int MT = 1;
constexpr int NROW = (L == 1) ? 1 : 2;
constexpr bool S2 = Cfg<L, FLAT>::S2;
constexpr bool F2 = Cfg<L, FLAT>::F2;
const int sid = (S2 || F2) ? (warp >> 3) : 0;
const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
: ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
: ((L == 1) ? (warp >> 1) : (warp & 3));
const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
float o[MT][8][4];
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
float m_r[NROW], l_r[NROW];
#pragma unroll
for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);
int tq_add = 0;
if constexpr (L == 1) {
uint32_t qa[4][2];
{
const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
}
PROF_INIT
int tq_lim = ntiles, tq_cb = start, tq_ce = end, tq_hi = hi_all, tq_k = 0;
for (int i = 0; TQ || i < ntiles; ++i) {
if constexpr (TQ) {
if (i == tq_lim) {
if (!tq_dyn) break;
if (tq_k == 0) pdl_launch_dependents();
const int sl = tq_k & 15;
mbar_wait_full(&S.dqf[sl], (tq_k >> 4) & 1);
const int pb = __shfl_sync(0xffffffffu, S.dq[sl][0], 0), pn = __shfl_sync(0xffffffffu, S.dq[sl][1], 0);
++tq_k;
if (pn <= 0) break;
tq_cb = pb - i * TILE;
tq_lim = i + pn;
tq_add += pn * TILE;
tq_ce = seq + L;
tq_hi = seq;
}
}
if constexpr (WS) {
if (TQ ? ws_acquire_t(i, (tb + i) % STAGES, tq_cb + i * TILE, tq_ce) : ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
PROF_MARK(0);
if (i == 0) DBG(12);
} else {
cp_wait<STAGES - 2>();
#if OKC_TMA
if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
__syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
PROF_MARK(1);
}
#if OKC_NOCOMPUTE
if constexpr (WS) { __syncwarp(); if (lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]); }
continue;
#endif
const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
const int t0 = tq_cb + i * TILE;
const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= tq_hi);
float s[4][4];
uint32_t kw[4][4];
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
const int key = 32 * wsub + 8 * nt + g;
const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
}
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int h = 0; h < 2; ++h) {
mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
}
s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
}
PROF_MARK(2);
if (!interior) {
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
if (pos >= tq_ce) s[nt][e] = -INFINITY;
}
}
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
#if OKC_LAZY1
if (__any_sync(0xffffffffu, (m_r[0] == -INFINITY) || (mx > m_r[0] + 8.f))) {
const float mq = quad_max(mx);
const float nd = (m_r[0] == -INFINITY) ? mq : fmaxf(mq, m_r[0]);
if (m_r[0] != -INFINITY && nd != m_r[0]) {
const float alpha = ex2(m_r[0] - nd);
l_r[0] *= alpha;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
}
m_r[0] = nd;
}
const float m_new = m_r[0];
if (m_new != -INFINITY) {
float ls = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float pv = ex2(s[nt][e] - m_new);
s[nt][e] = pv;
ls += pv;
}
l_r[0] += ls;
#else
mx = quad_max(mx);
const float m_new = fmaxf(m_r[0], mx);
if (m_new != -INFINITY) {
const float alpha = ex2(m_r[0] - m_new);
m_r[0] = m_new;
float ls = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float pv = ex2(s[nt][e] - m_new);
s[nt][e] = pv;
ls += pv;
}
if constexpr (ONE) {
l_r[0] = ls;
} else {
l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
}
#endif
#pragma unroll
for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
uint32_t b0[8], b1[8];
load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
}
}
if constexpr (WS) {
__syncwarp();
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
}
PROF_MARK(3);
PROF_TILE;
if (i == 0) DBG(13);
#if OKC_SEGDBG
if (p.dbg && tid == 0 && (i & 15) == 15) {
const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
const int n = S.dbgn;
if (n < 16) {
p.dbg[cta * DBGSTRIDE + 32 + n] = gtime();
p.dbg[cta * DBGSTRIDE + 48 + n] = (long long)b * 1000000 + start + (i + 1) * TILE;
S.dbgn = n + 1;
}
}
#endif
}
PROF_DUMP;
pdl_launch_dependents();
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
uint8_t* V16 = S.kvq;
const uint32_t v16_base = smem_u32(V16) + hk * 8192;
uint32_t qa8[2][4];
if constexpr (!QDIR) if (!HS || hk == 0) {
const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const int r0 = 16 * wsub + g, r1 = r0 + 8;
const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
}
}
if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {
#pragma unroll
for (int ks = 0; ks < 2; ++ks)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int kb = 32 * ks + 16 * hf + 4 * tig;
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf];
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf + 1];
if constexpr (AT_QTK(L, FLAT, MODE)) {
uint8_t* const qls = FLAT ? reinterpret_cast<uint8_t*>(S.kvst) : S.q8s + 8192;
const int dofs = kb * 2;
const uint2 v0 = *reinterpret_cast<const uint2*>(q0 + dofs);
const uint2 v1 = *reinterpret_cast<const uint2*>(q1 + dofs);
const uint32_t a0 = qa8[ks][2 * hf], a1 = qa8[ks][2 * hf + 1];
*reinterpret_cast<uint32_t*>(qls + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
pack_e4m3x4(at_hsub2(v0.x, cvt2(a0)), at_hsub2(v0.y, cvt2h(a0)));
*reinterpret_cast<uint32_t*>(qls + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
pack_e4m3x4(at_hsub2(v1.x, cvt2(a1)), at_hsub2(v1.y, cvt2h(a1)));
}
}
fence_proxy_async();
}
if constexpr (PTR) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.qdone);
}
}
float cr[2] = {0.f, 0.f};
const float ssc = OKC_Q8RAW ? (AT_QTK(L, FLAT, MODE) ? sl2 * (1.f / AT_QTS) : sl2) : 1.f;
const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
const uint32_t hxa = hx_h2(8.f * ssc);
const float sshx = hx_lo(hxa) * 0.125f;
uint32_t hb[2] = {0u, 0u};
const uint32_t hxk = at_hxk_c;
float thr[2] = {0.f, 0.f};
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
bool first = true;
if constexpr (OKC_OZF) {
float* oz = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
const uint32_t ONES = 0x3C003C00u;
const int ckey = tid >> 2, cq = tid & 3;
constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
const int vr0 = (vw >= 4) ? 1 : 0;
const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const int stj = lane & 7, stm = lane >> 3;
const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT) || (AT_STSM8 && L == 8 && FLAT);
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
!PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
int st_c = tb % STAGES;
uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
#if OKC_DSHFL
const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + (HS ? 0 : hk * 4096)) >> 4) | 0x10000u, 0);
const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
#else
const uint64_t qdesc0 = desc_sw64(smem_u32(S.q8s) + (HS ? 0 : hk * 4096));
const uint64_t kdesc0 = desc_sw128(smem_u32(S.k) + hk * 64);
#endif
const uint32_t vsrc0 = smem_u32(S.v);
uint8_t* vtb_c = S.kvq + hk * 4608;
const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
const int i_new = seq > start ? (seq - start) / TILE : 0;
uint32_t i_lo = 0, i_span = 0;
if constexpr (OKC_IRANGE) {
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi_all - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
uint32_t r_lo = 0x7fffffffu, r_span = 0u;
if constexpr (OKC_RARE && WS && ADDR) {
const int hi2 = min(end - 1, seq - 1);
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi2 - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
PROF_INIT
constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
if constexpr (TURN && OKC_TURN == 1) {
if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);
}
int i_cur = 0, cnt2 = 0;
if constexpr (F2) {
if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
csync<WS, NT>();
if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
wgsync(wgi);
i_cur = S.nxt[wgi][0];
}
const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll (UNR8)
for (int jj = 0; jj < nit; ++jj) {
const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
if (F2 && i >= ntiles) break;
{
constexpr int HXP = (AT_HX && L == 8 && ((FLAT && WS && OKC_PCHK) || (AT_HXN && !FLAT && !WS)) && PV8 && OKC_QSS && ADDR && OKC_DSHFL && OKC_LAZYMAX && !OKC_RAWTHR && !OKC_EXH8 && !OKC_PROF && !PTR && !OKC_PK2 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 && !OKC_QKZ && !OKC_XP_MASKRO && PVSPLIT && OKC_PVSPLIT == 1 && !TURN) ? AT_HX : 0;
constexpr bool PCHKP = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
constexpr bool VQ = TLVQ && L == 8 && FLAT && WS && ADDR && PV8 && OKC_QSS && OKC_DSHFL && !S2 && !F2 && !PTR && PVSPLIT &&
OKC_PVSPLIT == 1 && AT_QTK(L, FLAT, MODE) && OKC_RARE && OKC_XP_ARRALL && !STSM_ON && OKC_INV2 && !TURN && !OKC_PROF && PCHKP &&
HXP == 1 && STAGES == 4 && !OKC_XP_NOTR && !OKC_XP_NOFENCE && !OKC_PCHKTEST;
if constexpr (VQ) {
if (!first && (st_c & 1) == 0 && i + 1 < ntiles && (uint32_t)i - r_lo <= r_span && (uint32_t)(i + 1) - r_lo <= r_span) {
const int st = st_c;
mbar_wait_full(&S.full[st], ph_c);
mbar_wait_full(&S.full[st + 1], ph_c);
uint32_t s16[32];
wgmma_fence();
{
const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
wgmma_m64n128k32_e4m3_ss_h(s16, ql1, kd, 0);
wgmma_m64n128k32_e4m3_ss_h(s16, ql2, kd2, 1);
wgmma_m64n128k32_e4m3_ss_h(s16, qdesc0, kd, 1);
wgmma_m64n128k32_e4m3_ss_h(s16, qd2, kd2, 1);
}
wgmma_commit();
uint8_t* const vtb1 = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
#pragma unroll
for (int t = 0; t < 2; ++t) {
const uint32_t vsrc = vsrc0 + (st + t) * STAGE_BYTES;
uint8_t* const vtb = t ? vtb1 : vtb_c;
#pragma unroll
for (int u = 0; u < 2; ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel0);
*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel1);
}
}
}
fence_proxy_async();
wgsync(wgi);
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) asm volatile("" : "+r"(s16[e]));
mbar_arrive(&S.empty[st]);
mbar_arrive(&S.empty[st + 1]);
uint32_t pq[4][4];
float* const od = &o[0][0][0];
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint32_t* hv = s16 + 8 * kk;
bool rchk = true;
#pragma unroll 1
for (;;) {
pq[kk][0] = hx_pk4<1>(hv[0], hv[2], hxa, hb[0], hxk);
pq[kk][1] = hx_pk4<1>(hv[1], hv[3], hxa, hb[1], hxk);
pq[kk][2] = hx_pk4<1>(hv[4], hv[6], hxa, hb[0], hxk);
pq[kk][3] = hx_pk4<1>(hv[5], hv[7], hxa, hb[1], hxk);
if (!rchk) break;
constexpr uint32_t PB = 0x07070707u;
const uint32_t ov = ((pq[kk][0] + PB) | (pq[kk][1] + PB) | (pq[kk][2] + PB) | (pq[kk][3] + PB)) & 0x80808080u;
if (!__any_sync(0xffffffffu, ov != 0u)) break;
const uint32_t ml = hx_max2(hx_max2(hv[0], hv[2]), hx_max2(hv[4], hv[6]));
const uint32_t mh = hx_max2(hx_max2(hv[1], hv[3]), hx_max2(hv[5], hv[7]));
const float hlo = hx_q<1>(quad_max(fmaxf(hx_lo(ml), hx_hi(ml))) * sshx);
const float hhi = hx_q<1>(quad_max(fmaxf(hx_lo(mh), hx_hi(mh))) * sshx);
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
if (kk >= 1) {
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(pq[e >> 2][e & 3]));
}
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
hb[0] = hx_b<1>(nlo);
hb[1] = hx_b<1>(nhi);
rchk = false;
}
if (kk == 0) {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pq[kk][e]));
wgmma_fence();
wgmma_m64n72k32_e4m3(od, lacc, pq[kk], (kk < 2 ? vdesc_c : (vdesc_c ^ vdesc_x)) + 2 * (kk & 1));
wgmma_commit();
}
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(pq[e >> 2][e & 3]));
st_c += 2;
if (st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
++jj;
continue;
}
}
}
if constexpr (F2) {
if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
const int st0 = (tb + i) % STAGES;
mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
const int t0n = start + i * TILE;
const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
if (nlo < nhi) {
for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
*reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
fence_proxy_async();
wgsync(wgi);
}
PROF_MARK(0);
} else if constexpr (WS) {
bool patched;
if constexpr (ADDR) {
mbar_wait_full(&S.full[st_c], ph_c);
if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else patched = (i >= i_new) && ws_patch(i, st_c);
} else if constexpr (OKC_INEW) {
mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
} else {
patched = ws_acquire(i, (tb + i) % STAGES);
}
if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
PROF_MARK(0);
if (i == 0) DBG(12);
} else if constexpr (S2) {
cp_wait<2>();
__syncthreads();
PROF_MARK(0);
if (jj == 0) DBG(12);
if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
issue_idx(2 * jj + 2 * STAGES - 2);
cp_commit();
if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
issue_idx(2 * jj + 2 * STAGES - 1);
cp_commit();
PROF_MARK(1);
if (i >= ntiles) continue;
} else {
if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();
#if OKC_TMA
if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
__syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
if constexpr (!OKC_QKFIRST) {
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
}
PROF_MARK(1);
}
const int st = ADDR ? st_c : (tb + i) % STAGES;
const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {
wgmma_wait<0>();
float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
float s[32];
uint32_t s16[16];
constexpr int HX = (AT_HX && L == 8 && ((FLAT && WS && OKC_PCHK) || (AT_HXN && !FLAT && !WS)) && PV8 && OKC_QSS && ADDR && OKC_DSHFL && OKC_LAZYMAX && !OKC_RAWTHR && !OKC_EXH8 && !OKC_PROF && !PTR && !OKC_PK2 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 && !OKC_QKZ && !OKC_XP_MASKRO && PVSPLIT && OKC_PVSPLIT == 1 && !TURN) ? AT_HX : 0;
wgmma_fence();
if constexpr (PV8 && OKC_QSS && ADDR) {
#if OKC_DSHFL
const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
if constexpr (HX) {
if constexpr (AT_QTK(L, FLAT, MODE)) {
const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
wgmma_m64n64k32_e4m3_ss_h(s16, ql1, kd, 0);
wgmma_m64n64k32_e4m3_ss_h(s16, ql2, kd2, 1);
wgmma_m64n64k32_e4m3_ss_h(s16, qdesc0, kd, 1);
wgmma_m64n64k32_e4m3_ss_h(s16, qd2, kd2, 1);
} else {
wgmma_m64n64k32_e4m3_ss_h(s16, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss_h(s16, qd2, kd2, 1);
}
} else {
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
if constexpr (AT_QTK(L, FLAT, MODE)) {
const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 512u);
const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 514u);
wgmma_m64n64k32_e4m3_ss(s, ql1, kd, 1);
wgmma_m64n64k32_e4m3_ss(s, ql2, kd2, 1);
}
}
#else
const uint64_t kd = kdesc0 + (uint64_t)(st * (STAGE_BYTES >> 4));
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 2, kd + 2, 1);
if constexpr (AT_QTK(L, FLAT, MODE)) {
wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 512u, kd, 1);
wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 514u, kd + 2, 1);
}
#endif
} else if constexpr (PV8 && OKC_QSS) {
const uint32_t qaddr = smem_u32(S.q8s) + (HS ? 0 : hk * 4096);
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
if constexpr (AT_QTK(L, FLAT, MODE)) {
const uint32_t qladdr = FLAT ? smem_u32(S.kvst) + hk * 4096 : qaddr + 8192;
wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr), desc_sw128(kaddr), 1);
wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr + 32), desc_sw128(kaddr + 32), 1);
}
} else {
wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
}
wgmma_commit();
if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
}
if constexpr (PV8 && FLAT && OKC_PVW1) {
wgmma_wait<1>();
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
float* od0 = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
const uint32_t v16b = smem_u32(V16t) + hk * 8192;
uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
if constexpr (PV8 && !PTR) {
if (F2 ? cnt2 == 0 : jj == 0) {
const int wt = tid & 127;
*reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
make_uint2(0x38383838u, 0x38383838u);
}
}
if constexpr (PTR) {
} else if constexpr (PV8) {
const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);
if constexpr (STSM_ON) {
stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
prmt(r2, r3, vsel1));
} else {
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
}
}
}
if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();
} else {
const uint8_t* V = S.v + st * STAGE_BYTES;
const bool dec = WS && OKC_WGDEC;
const int wt = tid & 127;
const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
const int hd = c >> 2, fc = (c & 3) * 2;
const int ckey = vkey;
const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
}
if (OKC_PVW) fence_proxy_async();
}
if constexpr (PTR) {
} else if (LSYNC || LSYNCN) {
} else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);
else csync<WS, NT>();
PROF_MARK(2);
wgmma_wait<0>();
if constexpr (HX) {
#pragma unroll
for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(s16[e]));
} else {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(s[e]);
}
if constexpr (PV8) {
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
if constexpr (WS) {
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
}
if constexpr (PTR) {
if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
}
PROF_MARK(3);
const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
const int t0 = start + i * TS + (HS ? hk * TILE : 0);
const bool interior = OKC_XP_NOMASK || common_t ||
(OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
if (!interior) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int pj = seq + 2 * wsub + hf;
const int vlo = p.window ? max(start, pj - p.window + 1) : start;
const int vhi = min(end - 1, pj);
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 8 * nt + 2 * tig + e;
#if OKC_XP_MASKRO
if (pos < vlo || pos > vhi) asm volatile("" ::"f"(s[4 * nt + 2 * hf + e]));
#else
if (pos < vlo || pos > vhi) {
if constexpr (HX) s16[2 * nt + hf] = e ? ((s16[2 * nt + hf] & 0xFFFFu) | 0xFC000000u) : ((s16[2 * nt + hf] & 0xFFFF0000u) | 0xFC00u);
else s[4 * nt + 2 * hf + e] = -INFINITY;
}
#endif
}
}
}
#if OKC_PROF && OKC_PROFDEP
{
float t = __shfl_sync(0xffffffffu, fmaxf(s[0], s[31]), 0);
asm volatile("" ::"f"(t) : "memory");
PROF_MARK(3);
}
#endif
constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
const bool chk = PCHK && !first;
float mlo = -INFINITY, mhi = -INFINITY;
if (!chk) {
if constexpr (HX) {
uint32_t ml = s16[0], mh = s16[1];
#pragma unroll
for (int nt = 1; nt < 8; ++nt) {
ml = hx_max2(ml, s16[2 * nt]);
mh = hx_max2(mh, s16[2 * nt + 1]);
}
mlo = fmaxf(hx_lo(ml), hx_hi(ml));
mhi = fmaxf(hx_lo(mh), hx_hi(mh));
} else {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
}
}
#if OKC_LAZYMAX
if (!OKC_RAWTHR && !chk) {
mlo *= HX ? sshx : ssc;
mhi *= HX ? sshx : ssc;
}
#else
mlo = quad_max(mlo) * ssc;
mhi = quad_max(mhi) * ssc;
#endif
float dlo, dhi;
if (first) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
if constexpr (HX) {
dlo = (mlo == -INFINITY) ? 0.f : hx_q<HX>(mlo);
dhi = (mhi == -INFINITY) ? 0.f : hx_q<HX>(mhi);
hb[0] = hx_b<HX>(dlo);
hb[1] = hx_b<HX>(dhi);
} else {
dlo = (mlo == -INFINITY) ? 0.f : mlo;
dhi = (mhi == -INFINITY) ? 0.f : mhi;
}
cr[0] = dlo; cr[1] = dhi;
if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
first = false;
} else {
dlo = cr[0]; dhi = cr[1];
if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
: (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
const float nlo = fmaxf(HX ? hx_q<(HX ? HX : 1)>(mlo) : mlo, cr[0]), nhi = fmaxf(HX ? hx_q<(HX ? HX : 1)>(mhi) : mhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#if !OKC_XP_NORESC
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#endif
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
if constexpr (HX) {
hb[0] = hx_b<HX>(dlo);
hb[1] = hx_b<HX>(dhi);
}
if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
}
}
PROF_MARK(4);
if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 1 && jj == 0) bar_sync_n(6, 256);
}
#if OKC_PROF && !OKC_PROFPV8
{
uint32_t pa[4][4];
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
}
#pragma unroll
for (int ks = 0; ks < 4; ++ks)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[ks][e]));
PROF_MARK(5);
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const int mi = lane >> 3;
const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0a, b1a);
mma_f16(o[0][2 * dp + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0b, b1b);
}
mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
}
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(o[0][t][e]));
PROF_MARK(6);
}
#else
if constexpr (PV8) {
constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!TURN && !PTR;
if constexpr (PK2) {
auto pack2 = [&]() {
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* sv = s + 16 * kk;
pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
}
};
pack2();
if (chk) {
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
(pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
if (__any_sync(0xffffffffu, ov != 0u)) {
float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
hlo = quad_max(hlo) * ssc;
hhi = quad_max(hhi) * ssc;
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
pack2();
}
}
float* odk = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (LSYNC) {
fence_proxy_async();
wgsync(wgi);
}
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
} else {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
}
wgmma_commit();
}
#pragma unroll
for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
const float* sv = s + 16 * kk;
#if OKC_EXH8
pa[kk][0] = ex2_e4m3x4_h(fmaf(sv[0], ssc, -dlo), fmaf(sv[1], ssc, -dlo), fmaf(sv[4], ssc, -dlo), fmaf(sv[5], ssc, -dlo));
pa[kk][1] = ex2_e4m3x4_h(fmaf(sv[2], ssc, -dhi), fmaf(sv[3], ssc, -dhi), fmaf(sv[6], ssc, -dhi), fmaf(sv[7], ssc, -dhi));
pa[kk][2] = ex2_e4m3x4_h(fmaf(sv[8], ssc, -dlo), fmaf(sv[9], ssc, -dlo), fmaf(sv[12], ssc, -dlo), fmaf(sv[13], ssc, -dlo));
pa[kk][3] = ex2_e4m3x4_h(fmaf(sv[10], ssc, -dhi), fmaf(sv[11], ssc, -dhi), fmaf(sv[14], ssc, -dhi), fmaf(sv[15], ssc, -dhi));
continue;
#endif
#if OKC_XP_NOEXP
#define ex2(x) (x)
#endif
#if OKC_EXPPOLY > 0
#define EXQ(x, q) ((q) < OKC_EXPPOLY ? ex2_poly(x) : ex2(x))
#else
#define EXQ(x, q) ex2(x)
#endif
bool rchk = chk;
#pragma unroll 1
for (;;) {
if constexpr (HX) {
const uint32_t* hv = s16 + 8 * kk;
pa[kk][0] = hx_pk4<HX>(hv[0], hv[2], hxa, hb[0], hxk);
pa[kk][1] = hx_pk4<HX>(hv[1], hv[3], hxa, hb[1], hxk);
pa[kk][2] = hx_pk4<HX>(hv[4], hv[6], hxa, hb[0], hxk);
pa[kk][3] = hx_pk4<HX>(hv[5], hv[7], hxa, hb[1], hxk);
} else {
pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
}
if constexpr (!PCHK) break;
else {
if (!rchk) break;
{
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
if (!__any_sync(0xffffffffu, ov != 0u)) break;
{
float hlo, hhi;
if constexpr (HX) {
const uint32_t* hv = s16 + 8 * kk;
const uint32_t ml = hx_max2(hx_max2(hv[0], hv[2]), hx_max2(hv[4], hv[6]));
const uint32_t mh = hx_max2(hx_max2(hv[1], hv[3]), hx_max2(hv[5], hv[7]));
hlo = hx_q<HX>(quad_max(fmaxf(hx_lo(ml), hx_hi(ml))) * sshx);
hhi = hx_q<HX>(quad_max(fmaxf(hx_lo(mh), hx_hi(mh))) * sshx);
} else {
hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
hlo = quad_max(hlo) * ssc;
hhi = quad_max(hhi) * ssc;
}
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
wgmma_wait<0>();
float* odw = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
if constexpr (HX) {
hb[0] = hx_b<HX>(dlo);
hb[1] = hx_b<HX>(dhi);
}
rchk = false;
}
}
}
}
#undef EXQ
#if OKC_XP_NOEXP
#undef ex2
#endif
if constexpr (PVSPLIT) {
float* od = &o[0][0][0];
if constexpr (LSYNCN) {
if (kk == 0) {
fence_proxy_async();
wgsync(wgi);
}
}
if (kk == 0) {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
wgmma_fence();
if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
wgmma_commit();
}
}
if constexpr (TURN && OKC_TURN == 1) {
if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
}
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
}
float* od = &o[0][0][0];
if constexpr (PVSPLIT) {
if constexpr (OKC_PVSPLIT == 1) {
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
} else {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
} else {
const uint32_t vtaddr = smem_u32(vtb);
wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
}
wgmma_commit();
if (OKC_PV8SYNC) {
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
}
} else {
#if OKC_PVW
{
uint32_t pa[4][4];
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
}
float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
wgmma_fence();
#pragma unroll
for (int ks = 0; ks < 4; ++ks)
wgmma_m64n64k16_f16_tb(od, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], desc_sw128(v16b + ks * 2048));
wgmma_commit();
#pragma unroll
for (int ks = 0; ks < 4; ++ks) mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
}
PROF_MARK(5);
#else
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
const int mi = lane >> 3;
const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
}
mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
}
#endif
}
PROF_MARK(5);
#endif
PROF_TILE;
if (i == 0) DBG(13);
if constexpr (F2) {
i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
++cnt2;
}
#if OKC_YIELD > 0
if constexpr (FLAT && WS) {
if (blockIdx.x * 2 < gridDim.x) __nanosleep(OKC_YIELD);
}
#endif
if constexpr (ADDR) {
if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
vdesc_c ^= vdesc_x;
}
}
PROF_DUMP;
pdl_launch_dependents();
if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
wgmma_wait<0>();
if constexpr (PV8) {
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
{
float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
}
m_r[0] = first ? -INFINITY : cr[0];
m_r[1] = first ? -INFINITY : cr[1];
l_r[0] = 0.25f * lacc[0];
l_r[1] = 0.25f * lacc[2];
if constexpr (F2) {
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
if (sid == 1) {
xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
}
csync<WS, NT>();
if (sid == 0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[r] = mm;
l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
}
}
}
}
#else
uint8_t* K16 = S.kvq;
uint8_t* V16 = S.kvq + 2 * 64 * 128;
const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
uint32_t qa[4][4];
{
const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const int row = 16 * wsub + (mi & 1) * 8 + rr;
ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
}
}
__syncthreads();
float cr[2] = {0.f, 0.f};
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
bool first = true;
const uint32_t ONES = 0x3C003C00u;
const int ckey = tid >> 2, cq = tid & 3;
for (int i = 0; i < ntiles; ++i) {
cp_wait<STAGES - 2>();
__syncthreads();
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
{
const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int c = 2 * cq + u;
const int hd = c >> 2, fc = (c & 3) * 2;
const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
const uint4 kb = lds128(K + src);
const uint4 vb = lds128(V + src);
*reinterpret_cast<uint4*>(K16 + dst0) = make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
*reinterpret_cast<uint4*>(K16 + dst1) = make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
*reinterpret_cast<uint4*>(V16 + dst0) = make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
*reinterpret_cast<uint4*>(V16 + dst1) = make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
}
}
__syncthreads();
const int t0 = start + i * TILE;
const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
for (int kh = 0; kh < 2; ++kh) {
float s[4][4];
const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
for (int nn = 0; nn < 4; ++nn) {
const int nt = 4 * kh + nn;
s[nn][0] = ilo; s[nn][1] = ilo; s[nn][2] = ihi; s[nn][3] = ihi;
const int key = 8 * nt + (lane & 7);
#pragma unroll
for (int h2 = 0; h2 < 2; ++h2) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2], qa[2 * h2 + 1][3], b0b, b1b);
}
}
if (!interior) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int pj = seq + 2 * wsub + hf;
const int vlo = p.window ? max(start, pj - p.window + 1) : start;
const int vhi = min(end - 1, pj);
#pragma unroll
for (int nn = 0; nn < 4; ++nn)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
}
}
}
float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
for (int nn = 0; nn < 4; ++nn) {
mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
}
mlo = quad_max(mlo);
mhi = quad_max(mhi);
if (first) {
const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
cr[0] = nlo; cr[1] = nhi;
#pragma unroll
for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= nlo; s[nn][1] -= nlo; s[nn][2] -= nhi; s[nn][3] -= nhi; }
first = false;
} else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
const float alo = ex2(-dlo), ahi = ex2(-dhi);
cr[0] += dlo; cr[1] += dhi;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#pragma unroll
for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= dlo; s[nn][1] -= dlo; s[nn][2] -= dhi; s[nn][3] -= dhi; }
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int ks = 2 * kh + kk;
const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
const int mi = lane >> 3;
const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
}
mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
}
}
}
m_r[0] = first ? -INFINITY : cr[0];
m_r[1] = first ? -INFINITY : cr[1];
l_r[0] = 0.25f * lacc[0];
l_r[1] = 0.25f * lacc[2];
#endif
}
DBG(3);
bool do_red = true;
if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;
if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
cp_wait<0>();
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
if (wsub == 1) {
xs[0] = m_r[0];
xs[1] = l_r[0];
#pragma unroll
for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
}
csync<WS, NT>();
if (wsub == 0) {
const float m1 = xs[0], l1 = xs[1];
const float mm = fmaxf(m_r[0], m1);
const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[0] = mm;
l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
}
} else {
do_red = false;
}
}
if (M_CL) {
cp_wait<0>();
csync<WS, NT>();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
#pragma unroll 1
for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
if (ph == 1) csync<WS, NT>();
const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int row = j * 16 + hk * 8 + g;
const float lsum = quad_sum(l_r[r]);
if (do_red && mine) {
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
*reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) {
float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
*d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
}
}
if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
}
}
}
csync<WS, NT>();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
return true;
}
float hsl[2] = {0.f, 0.f};
if constexpr (HS) {
float4* xs = reinterpret_cast<float4*>(S.k) + (tid & 127) * 9;
#pragma unroll
for (int r = 0; r < 2; ++r) {
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
hsl[r] = quad_sum(l_r[r]) * f;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][2 * r] *= f; o[0][t][2 * r + 1] *= f; }
}
if (hk == 1) {
#pragma unroll
for (int t = 0; t < 8; ++t) xs[t] = make_float4(o[0][t][0], o[0][t][1], o[0][t][2], o[0][t][3]);
xs[8] = make_float4(hsl[0], hsl[1], 0.f, 0.f);
}
csync<WS, NT>();
if (hk == 0) {
#pragma unroll
for (int t = 0; t < 8; ++t) {
const float4 v = xs[t];
o[0][t][0] += v.x; o[0][t][1] += v.y; o[0][t][2] += v.z; o[0][t][3] += v.w;
}
const float4 v = xs[8];
hsl[0] += v.x;
hsl[1] += v.y;
} else {
do_red = false;
}
}
if (do_red) {
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int hh = (HS ? hsh : hk) * 8 + g;
const float lsum = HS ? hsl[r] : quad_sum(l_r[r]);
const float f = HS ? 1.f : ((m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f)));
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else if constexpr (OKC_RED4) {
const bool odd = tig & 1;
#pragma unroll
for (int t = 0; t < 8; t += 2) {
const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
}
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
}
if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
}
}
if (OKC_MRGDBG) DBG(7);
constexpr bool PGK = AF_PG && !FLAT && L == 8 && (AF_PGH || !HS);
const bool pgon = PGK && M_COOP;
int pg_nact = 0, pg_R = 0, pg_lo = 0;
uint4 pg_raw = make_uint4(0u, 0u, 0u, 0u);
auto pgf = [&]() __attribute__((always_inline)) {
pg_nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
const int pg_n = HS ? 2 * pg_nact : pg_nact;
pg_R = fdiv_i(L * 16 + pg_n - 1, pg_n);
pg_lo = (int)blockIdx.x * pg_R;
const int pgrr = pg_lo + (tid >> 3);
if (pgrr < min(L * 16, pg_lo + pg_R)) {
const __nv_bfloat16* pgs = p.qkv + (ix_t)(b * L + (pgrr >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (pgrr & 15)) * 64 + (tid & 7) * 8;
pg_raw = q8f(pgs);
}
};
float pg_s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
auto pgs = [&]() __attribute__((always_inline)) {
const uint4 pgg = pg_raw;
const __nv_bfloat162* pg2 = reinterpret_cast<const __nv_bfloat162*>(&pgg);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(pg2[e]);
pg_s[2 * e] = sigm(gt.x);
pg_s[2 * e + 1] = sigm(gt.y);
}
};
if constexpr (PGK) {
if (pgon && (!AF_PGW || tid < 32)) pgf();
}
constexpr bool MRG2 = OKC_MERGE2;
const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
csync<WS, NT>();
if constexpr (PGK && AF_PGW) {
if (pgon && tid >= 32) {
pgf();
if constexpr (AF_PGS) pgs();
}
}
if (OKC_MRGDBG) DBG(6);
if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
DBG(4);
} else if (!FLAT && M_COOP) {
const int split_idx = (int)blockIdx.x;
int nact;
if constexpr (PGK) nact = pg_nact;
else nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
if constexpr (HS) nact *= 2;
const int n_tot = HS ? 2 * n_keys : n_keys;
int R;
if constexpr (PGK) R = pg_R;
else R = fdiv_i(L * 16 + nact - 1, nact);
if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
int* flag = p.ws_cnt + 24576 + bp;
int sense;
if (OKC_SENSE2) sense = S.sense;
else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
const int mine = end - start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
if (old + mine == n_keys) {
p.ws_cnt[bp] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_PARITY) {
const int ep = S.sense;
int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
const int mine = end - start;
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
else old = atomicAdd(c, mine);
if (old + mine == n_tot) {
p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
p.ws_cnt[24576 + bp] = ep + 1;
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
#ifdef OKC_SPINTEST
if (v >= n_tot + 1) break;
#else
if (v >= n_tot) break;
#endif
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(p.ws_cnt + bp, end - start);
int v;
SPIN_T0;
for (int spin = 0;; ++spin) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
if (v >= n_keys) break;
SPIN_CHECK;
if (OKC_SPINDBG && spin > (1 << 20)) {
printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
break;
}
__nanosleep(64);
}
}
csync<WS, NT>();
DBG(4);
const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
const int part = tid & 7;
#if OKC_FIN1
#pragma unroll 1
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#else
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#endif
const int rr = rbase + (tid >> 3);
const bool act = rr < r_hi;
const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
uint4 graw;
if (PGK && rbase == r_lo) {
graw = pg_raw;
} else {
graw = act ? q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
}
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
sum_copies<L, true>(p, bp, j, hh, part, act, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
if (PGK && AF_PGS && tid >= 32 && rbase == r_lo) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * pg_s[2 * e], y[2 * e + 1] * rn * pg_s[2 * e + 1]);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
} else {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
}
if (act) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
zero_copies<L>(p, bp, j, hh, part, act);
}
if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
if (old + 1 == nact) {
p.ws_cnt[bp] = 0;
p.ws_cnt[16384 + bp] = 0;
}
}
}
DBG(5);
} else {
if (tid == 0) {
const int mine = end - start + tq_add;
int old;
if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
else old = atomicAdd(p.ws_cnt + bp, mine);
S.flag = (old + mine == n_keys);
}
csync<WS, NT>();
DBG(4);
if (S.flag) {
if constexpr (!MRG2) gpu_fence();
DBG(14);
if (p.nc == 1) {
fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
} else
{
const int part = tid & 7;
for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
const int j = rr >> 4, hh = rr & 15;
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
const uint4 graw = q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
}
}
if (tid == 0) p.ws_cnt[bp] = 0;
if constexpr (TQ) {
if (tid == 0 && tq_gate(p) && tq_pool(n_keys) > 0) p.ws_cnt[28672 + bp] = 0;
}
DBG(5);
if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
}
}
if constexpr (CONT) csync<WS, NT>();
else __syncthreads();
}
return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
const int tid = threadIdx.x;
pdl_wait();
const int G = gridDim.x * gridDim.y * gridDim.z;
const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
int* cnt = p.ws_cnt + 30000;
if constexpr (!OKC_MERGE3) gpu_fence();
csync<WS, NT>();
constexpr bool PAR = OKC_PARITY;
if (tid == 0 && PAR) {
cp_wait<0>();
const int ep = *reinterpret_cast<const volatile int*>(sense_s);
int* ac = p.ws_cnt + 30020 + (ep & 1);
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
else old = atomicAdd(ac, 1);
if (old + 1 == G) {
p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
p.ws_cnt[30022] = ep + 1;
if (OKC_W0ENABLE) {
cnt[2] = 0;
cnt[3] = 0;
cnt[4] = 0;
for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_SENSE) {
int sense;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
if (old + 1 == G) {
cnt[0] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(cnt, 1);
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
csync<WS, NT>();
const int pairs = p.Hkv >> 1;
const int rows = p.B * pairs * L * 16;
const int R = fdiv_i(rows + G - 1, G);
const int r_lo = c * R, r_hi = min(rows, r_lo + R);
const float vscale = __ldg(p.v_scale);
const int part = tid & 7;
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
const int r = rbase + (tid >> 3);
const bool act = r < r_hi;
const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
const int j = rr >> 4, hh = rr & 15;
const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
const uint4 graw = act ? q8f(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) st_el_u4(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8, ov);
}
if (!OKC_SENSE && !PAR) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(cnt + 1, 1);
if (old + 1 == G) {
cnt[0] = 0;
cnt[1] = 0;
cnt[2] = 0;
cnt[3] = 0;
cnt[4] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
}
}
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
extern __shared__ __align__(1024) uint8_t smem_raw[];
Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
const int pair = blockIdx.z;
DBG(0);
#if OKC_SMDBG
if (p.dbg && threadIdx.x == 0) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = smid;
}
#endif
if (!FLAT) {
const int split = blockIdx.x, b = blockIdx.y;
const int seq_ld = __ldg(p.seq_lens + b);
constexpr bool SPEC = (MODE & 8) != 0;
int seq = SPEC ? p.max_pages - L : seq_ld;
for (;;) {
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
chunk = (chunk + 15) & ~15;
#if OKC_TCHUNK
if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
else chunk = fdiv_i(ntl, p.n_splits) << 6;
}
#endif
constexpr bool HS = AF_HS && !FLAT && L == 8 && (MODE & 16) != 0;
if constexpr (HS) chunk *= 2;
const int ks = HS ? split >> 1 : split;
int start = lo + ks * chunk;
int end = min(seq + L, start + chunk);
const int unev_tiles = (n_keys + 63) >> 6;
const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
if (unev) {
const int H = p.unev;
const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
start = lo + (int)(unev_tiles * w_s / wn) * 64;
end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
}
if (start >= end) {
if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
pdl_wait();
cluster_stage_gate<L>(p, S, b, pair);
if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
cp_commit();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
cp_wait<0>();
__syncthreads();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
}
return;
}
if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, ks - fdiv_i(ks, p.nc) * p.nc,
chunk, 0, SPEC ? seq_ld : seq))
return;
seq = seq_ld;
}
}
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
if (p.coop && threadIdx.x == 0) {
cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
cp_commit();
}
}
const bool w0on = OKC_W0ENABLE && L != 1 && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
const bool w0g = OKC_W0L1 && OKC_W0ENABLE && L != 1 && !p.coop && p.resident && p.w0 != 1024;
int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
unsigned w0_smid = 0;
int w0_rank = 0;
int w0_ep = 0;
if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
const int Gx = gridDim.x;
if (OKC_W0SPEC == 2) {
int ep;
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(ep) : "l"(p.ws_cnt + 30022) : "memory");
const bool reg_ok = (int)w0_smid < Gx / 2 && !(OKC_W0SPECTEST && blockIdx.x % 5 == 2);
const int n = reg_ok ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
w0_rank = n < 2 ? n : 2;
w0_ep = (ep & 0xffff) << 16;
if (n < 2)
asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(p.ws_cnt + 31200 + 2 * w0_smid + n),
"r"(w0_ep | ((int)blockIdx.x + 1)) : "memory");
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ws_cnt + 30002) : "memory");
} else if (OKC_W0SPEC) {
const int g0 = (int)blockIdx.x < Gx / 2 ? 0 : 1;
const bool reg_ok = (int)w0_smid < Gx / 2 && !(OKC_W0SPECTEST && blockIdx.x % 5 == 2);
const int old = reg_ok ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1 + (g0 << 8)) : 2;
const int n = old & 255;
w0_rank = n == 0 ? g0 : (n == 1 ? (((old >> 8) & 1) ^ 1) : 2);
asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ws_cnt + 30002) : "memory");
} else {
w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
gpu_fence();
atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
}
}
if (w0g && threadIdx.x == 32) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
const int Gx = gridDim.x;
const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);
w0g_gen = (int)(og / (unsigned)Gx);
w0g_par = w0g_gen & 1;
if (og % (unsigned)Gx == (unsigned)Gx - 1) {
for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
}
w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
__threadfence();
atomicAdd(p.ws_cnt + 32001, 1);
w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
}
constexpr bool TQK = OKC_TQ && L == 1 && FLAT && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && !OKC_DYN;
const bool tqg = TQK && tq_gate(p);
constexpr bool fpart = OKC_FPART && L == 1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
!OKC_SWAPHALF && !OKC_DYN;
const bool fpr = fpart && !w0on && !w0g;
if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
if (threadIdx.x == 32) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
}
if constexpr (TQK) {
for (int k = 0; k < 16; ++k) mbar_init_n(&S.dqf[k], 1);
}
mbar_fence_init();
}
}
if (threadIdx.x < 32) {
int run = 0;
int incl_l = 0, n_l = 0, seq_l = 0;
for (int b0 = 0; b0 < p.B; b0 += 32) {
const int b = b0 + (int)threadIdx.x;
int n = 0;
if (b < p.B) {
const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
n = seq + L - lo;
if constexpr (TQK) {
if (tqg) n -= TILE * tq_pool(n);
}
seq_l = seq;
}
int incl = n;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, o);
if ((int)threadIdx.x >= o) incl += t;
}
if (b < p.B) S.cum[b + 1] = run + incl;
run += __shfl_sync(0xffffffffu, incl, 31);
incl_l = incl;
n_l = n;
}
if (threadIdx.x == 0) S.cum[0] = 0;
if (fpr && p.B > 32) {
__syncwarp();
if (threadIdx.x == 0) {
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
if (SEGKF > 0) {
auto vmapg = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
};
csg = vmapg(csg);
ceg = vmapg(ceg);
}
int b = 0, n = 0;
while (S.cum[b + 1] <= csg) ++b;
for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
S.fcs = csg;
S.fce = ceg;
}
} else if (fpr) {
const unsigned FULL = 0xffffffffu;
const int lane_f = (int)threadIdx.x;
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int excl = incl_l - n_l;
const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
const int cf = blockIdx.x, Gf = gridDim.x;
int csf, cef;
if (Tf * (int64_t)Gf < 2147483647LL) {
const unsigned t32 = (unsigned)Tf;
csf = (int)(((unsigned)cf * t32) / (unsigned)Gf);
cef = (int)(((unsigned)(cf + 1) * t32) / (unsigned)Gf);
} else {
csf = (int)((int64_t)cf * Tf / Gf);
cef = (int)((int64_t)(cf + 1) * Tf / Gf);
}
if (SEGKF > 0) {
const int vstart = excl + lane_f * SEGKF;
const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
const int bs = 31 - __clz(ms), be = 31 - __clz(me);
const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
csf = min(csf - bs * SEGKF, is);
cef = min(cef - be * SEGKF, ie);
}
const bool in = lane_f < p.B && incl_l > csf && excl < cef;
const unsigned mi = __ballot_sync(FULL, in);
const int rank = __popc(mi & ((1u << lane_f) - 1u));
if (in && rank < MAXSEG) {
S.seg[rank][0] = lane_f;
if (L == 1) S.pseg[rank][0] = seq_l;
S.seg[rank][1] = max(csf, excl) - excl;
S.seg[rank][2] = min(cef, incl_l) - excl;
}
if (lane_f == 0) {
S.nseg = min(__popc(mi), MAXSEG);
S.fcs = csf;
S.fce = cef;
}
if (OKC_PTPF && mi != 0u && csf < cef) {
const int b0 = __ffs(mi) - 1;
const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
if (cend > s0) {
const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
const long long l0 = e0 >> 5, l1 = e1 >> 5;
if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
}
}
}
}
__syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(40);
const int64_t T0 = S.cum[p.B];
constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
const int c = blockIdx.x, G = gridDim.x;
#if OKC_BALPART
const unsigned Tq = (unsigned)T / (unsigned)G, Tr = (unsigned)T - Tq * (unsigned)G;
int cs = (int)(c * Tq + min((unsigned)c, Tr)), ce = cs + (int)Tq + ((unsigned)c < Tr ? 1 : 0);
#else
const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
int cs, ce;
if (fpr) {
cs = S.fcs;
ce = S.fce;
} else if (L == 8 && FLAT && T < (1 << 22) && G <= 512) {
cs = (int)((unsigned)cpart * (unsigned)T / (unsigned)G);
ce = (int)((unsigned)(cpart + 1) * (unsigned)T / (unsigned)G);
} else {
cs = (int)((int64_t)cpart * T / G);
ce = (int)((int64_t)(cpart + 1) * T / G);
}
#endif
if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
}
int vc = c;
if (OKC_W0SPEC && OKC_W0EARLY && w0on) {
if (threadIdx.x == 32) {
int vidx = -1;
if (OKC_W0SPEC == 2 && w0_rank < 2) {
int v, a, rank = 0;
SPIN_T0;
for (;;) {
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31200 + 2 * w0_smid + (w0_rank ^ 1)) : "memory");
if ((v & 0xffff0000) == w0_ep) { rank = ((v & 0xffff) - 1 < c) ? 1 : 0; break; }
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(a) : "l"(p.ws_cnt + 30002) : "memory");
if (a >= G) {
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31200 + 2 * w0_smid + (w0_rank ^ 1)) : "memory");
if ((v & 0xffff0000) == w0_ep) rank = ((v & 0xffff) - 1 < c) ? 1 : 0;
else rank = 0;
break;
}
SPIN_CHECK;
}
vidx = (int)(w0_smid * 2 + rank);
} else if (w0_rank < 2) {
vidx = (int)(w0_smid * 2 + w0_rank);
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30002) : "memory");
if (v >= G) break;
SPIN_CHECK;
}
int k = atomicAdd(p.ws_cnt + 30004, 1);
for (int s = 0; s < G / 2 && vidx < 0; ++s) {
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 31000 + s) : "memory");
const int n = OKC_W0SPEC == 2 ? v : (v & 255);
if (n == 0) {
if (k < 2) vidx = 2 * s + k;
else k -= 2;
} else if (n == 1) {
if (k == 0) vidx = 2 * s + (OKC_W0SPEC == 2 ? 1 : (((v >> 8) & 1) ^ 1));
else k -= 1;
}
}
}
S.vidx = vidx;
}
__syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
if (w0on && !(OKC_W0SPEC && OKC_W0EARLY)) {
if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
unsigned smid = w0_smid;
int* reg = p.ws_cnt + 31000;
int* arrive = p.ws_cnt + 30002;
int* bad = p.ws_cnt + 30003;
int rank = w0_rank;
if (!OKC_W0EARLY) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);
if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;
gpu_fence();
atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
}
int v;
SPIN_T0;
if (OKC_W0SPREAD) {
for (int k = 0; k < 8; ++k) {
const int need = (G - k + 7) >> 3;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
if (v >= need) break;
SPIN_CHECK;
}
}
} else {
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
if (v >= G) break;
SPIN_CHECK;
}
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
if (OKC_W0BID && !v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
rank = (other > 0 && other - 1 < c) ? 1 : 0;
}
S.vidx = v ? -1 : (int)(smid * 2 + rank);
}
__syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
if (w0g) {
if (threadIdx.x == 32) {
const unsigned smid = (unsigned)w0g_rank >> 2;
int rank = w0g_rank & 3;
int v;
const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
if ((int)((unsigned)v - need) >= 0) break;
SPIN_CHECK;
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
if (!v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
rank = (other > 0 && other - 1 < c) ? 1 : 0;
}
S.vidx = v ? -1 : (int)(smid * 2 + rank);
}
__syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
if (L == 8 && FLAT && SEGK > 0 && !fpr && p.B <= 32) {
const int vln = (int)(threadIdx.x & 31u);
const int vcl = vln < p.B ? S.cum[vln] + vln * SEGK : 0x7fffffff;
const unsigned vm0 = __ballot_sync(0xffffffffu, vcl <= cs), vm1 = __ballot_sync(0xffffffffu, vcl <= ce);
const int vl0 = 31 - __clz(vm0), vl1 = 31 - __clz(vm1);
cs = min(cs - vl0 * SEGK, S.cum[vl0 + 1]);
ce = min(ce - vl1 * SEGK, S.cum[vl1 + 1]);
} else if (SEGK > 0 && !fpr) {
auto vmap = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
};
cs = vmap(cs);
ce = vmap(ce);
}
if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) {
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
} else {
flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
return;
}
if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
if (threadIdx.x == Cfg<L, FLAT>::NT) {
for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
S.pgc = 0;
mbar_fence_init();
}
__syncthreads();
}
if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {
if (threadIdx.x == 0) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
}
#if OKC_DYN
for (int k = 0; k < 16; ++k) {
mbar_init_n(&S.dqf[k], 1);
mbar_init_n(&S.dqe[k], Cfg<L, FLAT>::NT / 32);
}
#endif
mbar_fence_init();
}
}
if constexpr (L == 8 && FLAT) {
if (threadIdx.x < 32 && p.B <= 32) {
const int ln = (int)threadIdx.x;
const bool ok = ln < p.B;
const int cb = ok ? S.cum[ln] : 0, cb1 = ok ? S.cum[ln + 1] : 0;
const bool in = ok && cb1 > cs && cb < ce;
const unsigned mi = __ballot_sync(0xffffffffu, in);
const int rk = __popc(mi & ((1u << ln) - 1u));
if (in && rk < MAXSEG) {
S.seg[rk][0] = ln;
S.seg[rk][1] = max(cs, cb) - cb;
S.seg[rk][2] = min(ce, cb1) - cb;
}
if (ln == 0) S.nseg = min(__popc(mi), MAXSEG);
}
}
if (threadIdx.x == 0 && !fpr && !(L == 8 && FLAT && p.B <= 32)) {
int b = 0, n = 0;
while (S.cum[b + 1] <= cs) ++b;
for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
}
if (!fpr) __syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(41);
const int nseg = S.nseg;
#if OKC_SEGDBG
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 7] = nseg;
if (threadIdx.x == 0) S.dbgn = 0;
#endif
#if OKC_SEGDBG
if (p.dbg && threadIdx.x == 0) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 24] = smid;
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 25] = vc;
}
#endif
auto run_segments = [&](auto role) {
constexpr int R = decltype(role)::value;
int tb = 0;
#pragma unroll 1
for (int k = 0; k < nseg; ++k) {
const int b = S.seg[k][0];
const int seq = (L == 1 && fpr && p.B <= 32) ? S.pseg[k][0] : ((L == 8 && FLAT && !p.window) ? S.cum[b + 1] - S.cum[b] - L : __ldg(p.seq_lens + b));
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
const int s0 = S.seg[k][1] + lo;
int s1 = S.seg[k][2] + lo;
int tqp = 0;
if constexpr (TQK) {
const int pt = tqg ? tq_pool(n_keys) : 0;
if (pt > 0) {
if (k + 1 < nseg) {
if (S.seg[k][1] == 0) s1 = lo + n_keys;
} else {
tqp = pt;
}
}
}
const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
if (s0 < s1) {
segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
OKC_CONT ? tb : 0, 0,
OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0, tqp);
tb += (s1 - s0 + TILE - 1) / TILE;
}
if (lead) p.dbg[dbase + 1] = gtime();
}
if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
};
#if OKC_DYN
auto run_dynamic = [&](auto role) {
constexpr int R = decltype(role)::value;
constexpr int QN = 16;
const int NCH = G * OKC_DYNK;
int tb = 0, qk = 0;
if constexpr (R == 1) {
const int q = threadIdx.x - Cfg<L, FLAT>::NT;
int c = blockIdx.x;
#pragma unroll 1
for (;;) {
if (q == 0) {
int n = 0;
if (c < NCH) {
const int cs = (int)((int64_t)c * T / NCH), ce = (int)((int64_t)(c + 1) * T / NCH);
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b) >> 1;
if (S.cum[mid + 1] <= cs) lo_b = mid + 1; else hi_b = mid;
}
for (int b = lo_b; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
S.pseg[n][0] = b;
S.pseg[n][1] = max(cs, S.cum[b]) - S.cum[b];
S.pseg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
++n;
}
}
S.pnseg = n;
S.pchunk = c;
for (int k = 0; k < n + (c < NCH ? 0 : 1); ++k) {
const int slot = qk % QN;
if (qk >= QN) mbar_wait_full(&S.dqe[slot], ((qk / QN) - 1) & 1);
if (c < NCH) {
S.dq[slot][0] = S.pseg[k][0];
S.dq[slot][1] = S.pseg[k][1];
S.dq[slot][2] = S.pseg[k][2];
S.dq[slot][3] = c;
} else {
S.dq[slot][0] = -1;
}
mbar_arrive(&S.dqf[slot]);
++qk;
}
}
asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
const int n = S.pnseg, cc = S.pchunk;
if (cc >= NCH) break;
#pragma unroll 1
for (int k = 0; k < n; ++k) {
const int b = S.pseg[k][0];
const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int s0 = S.pseg[k][1] + lo, s1 = S.pseg[k][2] + lo;
if (s0 < s1) {
segment<L, FLAT, 1>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
tb += (s1 - s0 + TILE - 1) / TILE;
}
}
if (q == 0) {
const int old = atomicAdd(p.ws_cnt + 30010 + pair, 1);
if (old == NCH - 1) p.ws_cnt[30010 + pair] = 0;
c = G + old;
}
asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
}
cp_wait<0>();
} else {
#pragma unroll 1
for (;;) {
const int slot = qk % QN;
mbar_wait_full(&S.dqf[slot], (qk / QN) & 1);
const int b = S.dq[slot][0], r0 = S.dq[slot][1], r1 = S.dq[slot][2], cc = S.dq[slot][3];
__syncwarp();
if ((threadIdx.x & 31) == 0) mbar_arrive(&S.dqe[slot]);
++qk;
if (b < 0) break;
const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int s0 = r0 + lo, s1 = r1 + lo;
if (s0 < s1) {
segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
tb += (s1 - s0 + TILE - 1) / TILE;
}
}
}
};
#endif
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
#if OKC_DYN
run_dynamic(std::integral_constant<int, 1>());
#else
run_segments(std::integral_constant<int, 1>());
#endif
} else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
#if OKC_DYN
run_dynamic(std::integral_constant<int, 2>());
#else
run_segments(std::integral_constant<int, 2>());
#endif
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
}
}
} else {
run_segments(std::integral_constant<int, 0>());
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
Params p = p0;
p.pdlf = pdl ? 1 : 0;
static bool init = false;
const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
const int sm = p.flat ? sm_f : sm_n;
static int occ_c = 0, occ_f = 0, nsm = 0;
static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
typedef void (*KernFn)(const Params);
static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
#if OKC_ONE
static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
#endif
#if OKC_SPEC
static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
#endif
static const KernFn khs[2] = {attn_kernel<L, false, L == 8 ? 19 : 3>, attn_kernel<L, false, L == 8 ? 27 : 11>};
if (!init) {
cudaFuncSetAttribute(khs[0], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
cudaFuncSetAttribute(khs[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
for (int m = 1; m < 4; ++m)
cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
#if OKC_ONE
cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
#endif
#if OKC_SPEC
for (int m = 1; m < 4; m += 2) {
cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
}
#endif
cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
#if OKC_ONE
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
#endif
#if OKC_SPEC
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
#endif
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
init = true;
}
Params q = p;
if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
(int)grid.x <= 2 * nsm) ? nsm : 0;
const bool cl = cs > 1 && clusters;
KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
#if OKC_ONE
if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
: (long long)p.max_pages * p.P;
if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
}
#endif
#if OKC_SPEC
if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
const bool one = kern != kn[q.coop ? 3 : 1];
kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
}
#endif
if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
int occ_k = occ_c;
KernFn plain = kn[1];
#if OKC_ONE
if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
#endif
#if OKC_SPEC
if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
#endif
#ifdef OKC_COOPGUARD_TEST
occ_k = 0;
#endif
if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
q.coop = 0;
kern = plain;
}
}
if (AF_HS && L == 8 && !p.flat && !cl && q.coop && (p.n_splits & 1) == 0) {
if (kern == ksp[3]) kern = khs[1];
}
if (!p.flat && cs > 1 && !clusters) kern = kn[0];
if (cl || pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
cfg.stream = stream;
cudaLaunchAttribute attr[2];
int na = 0;
if (cl) {
attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x = cs;
attr[na].val.clusterDim.y = 1;
attr[na].val.clusterDim.z = 1;
++na;
}
if (pdl) {
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed = 1;
++na;
}
cfg.attrs = attr;
cfg.numAttrs = na;
cudaLaunchKernelEx(&cfg, kern, q);
} else {
kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
}
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
return encode;
}
static CUtensorMap pt_map(void* base, long long n) {
CUtensorMap m;
cuuint64_t dims[1] = {(cuuint64_t)n};
cuuint64_t strides[1] = {0};
cuuint32_t box[1] = {64};
cuuint32_t es[1] = {1};
const CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_INT32, 1, base, dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (page table) failed: ", (int)r);
return m;
}
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
cuuint32_t box[2] = {128, 1};
cuuint32_t es[2] = {1, 1};
const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
int64_t tma) {
Params p;
TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.stride(-1) == 1, "qkv: bfloat16 rows");
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.page_table = page_table.data_ptr<int>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_acc = ws_acc.data_ptr<float>();
p.ws_l = ws_l.data_ptr<float>();
p.ws_cnt = ws_cnt.data_ptr<int>();
p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
p.lp = 0;
while ((1 << p.lp) < P) ++p.lp;
p.max_pages = (int)page_table.size(1);
p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
p.cs = (int)cs; p.ncl = (int)ncl;
p.scratch = scratch.data_ptr<float>();
p.bar = bar.data_ptr<int>();
p.ld_qkv = (int)qkv.stride(-2);
p.row_bytes = (int)(Hkv * 64);
TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
p.lrb = 0;
while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
p.scale_log2 = (float)scale_log2;
dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
static int major = -1;
if (major < 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
}
p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
p.w0 = (int)((tma >> 2) & 4095);
if (p.w0 == 0) p.w0 = 1024;
if (p.tma) {
const long long rows = k_cache.numel() / (Hkv * 64);
p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
} else {
memset(&p.tk, 0, sizeof(p.tk));
memset(&p.tv, 0, sizeof(p.tv));
}
memset(&p.tpt, 0, sizeof(p.tpt));
const bool pdl = ((tma >> 16) & 1) && major >= 9;
if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""
ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
int64_t tma);
"""
_ATT7 = None
def _att7():
 global _ATT7
 if _ATT7 is None:
  major, minor = torch.cuda.get_device_capability()
  arch = f"{major}{minor}" + ("a" if major >= 9 else "")
  _ATT7 = load_inline(name=f"muse_att7_atcs17e_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
functions=["run"], extra_cuda_cflags=['-Xptxas', '-dscm=cs', f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_W0SPEC=2", "-O3", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
verbose=False)
 return _ATT7
_WS7 = {}
_NUM_SMS7 = {}
LOG2E = 1.4426950408889634
def _workspace7(n_rows, device):
 key = str(device)
 ws = _WS7.get(key)
 if ws is None or ws[0].numel() < n_rows * 64:
  n = max(n_rows, 1 << 15)
  ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
torch.zeros(n, dtype=torch.float32, device=device),
torch.zeros(n, dtype=torch.int32, device=device))
  _WS7[key] = ws
 return ws
def _num_sms7(device):
 key = str(device)
 if key not in _NUM_SMS7:
  _NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
 return _NUM_SMS7[key]
_TUNED7 = {
(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
(1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}
OKC_FLATCOOP = 1
OKC_PDL = 0
OKC_FLAT1B = 0
OKC_PLAIN8 = 1
OKC_F2 = 0
OKC_S2 = 0
OKC_W0_L1 = 1024
OKC_W0_PR = 1024
OKC_W0_L8 = 1024
def _plan7(B, pairs, L, window, max_pages, P, device):
 sms = _num_sms7(device)
 target = 2 * sms
 if not window and 1 < B <= 512:
  ft = sms if (L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
  return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
 keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
 tiles = max(1, (keys_max + 63) // 64)
 reqs = B * pairs
 if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
  target = sms
 if not window:
  if L == 1 and B == 1 and OKC_FLAT1B:
   return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
  if L == 8:
   n = max(1, min(tiles, ((target * 21) // 22) // reqs))
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
  n = max(1, min(tiles, target // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
 if L == 1 and reqs < 24:
  n = max(1, min(tiles, target // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 if L == 8 and reqs < 16 and OKC_PLAIN8:
  n = max(1, min(tiles, target // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if L == 8 and reqs >= 16 and OKC_PLAIN8:
  n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if reqs >= 24:
  n = max(1, min(tiles, target // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 cs = 16
 limit = 2 * sms if L == 1 else sms
 if L == 8 and target == sms:
  limit = (sms * 15) // 16
 while cs > 4 and reqs * cs > limit:
  cs //= 2
 ncl = 1
 while cs * ncl > tiles and ncl > 1:
  ncl -= 1
 while cs * ncl > tiles and cs > 4:
  cs //= 2
 if cs * ncl > tiles or cs < 4:
  n = max(1, min(tiles, target // reqs))
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
 return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))
_CL7 = {}
def _cluster_bufs7(n_ctas, L, device):
 key = str(device)
 need = n_ctas * (L * 16 * 64 + 1024)
 cur = _CL7.get(key)
 if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
  cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
  _CL7[key] = cur
 return cur
_INV_FREQ7 = {}
def _inv_freq7(theta, device):
 key = (float(theta), str(device))
 t = _INV_FREQ7.get(key)
 if t is None:
  if theta:
   t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
  else:
   t = torch.zeros(32, device=device)
  _INV_FREQ7[key] = t.float().contiguous()
 return t
def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 qkv = data["qkv"]
 device = qkv.device
 pairs = hkv // 2
 window = cfg["window"]
 page_table = data["page_table"]
 out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
 plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
 tuned = _TUNED7.get((B, L, bool(window), pairs))
 if tuned and not override:
  override = tuned
 if override:
  plan = dict(plan, **override)
  if "cs" in override and override["cs"] > 1:
   plan["flat"] = 0
   if "ncl" not in override:
    plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
   plan["n_splits"] = plan["cs"] * plan["ncl"]
   if "nc" not in override:
    plan["nc"] = max(1, min(plan["ncl"], 4))
  elif "n_splits" in override and "nc" not in override:
   plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
 n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
 if flat:
  coop = int(plan.get("coop", int(OKC_FLATCOOP and L == 8 and
n_splits * pairs <= 2 * _num_sms7(device))))
 else:
  coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
int(n_splits * B * pairs <= 2 * _num_sms7(device))))
 w0 = int(plan.get("w0", (OKC_W0_L1 if L == 1 else OKC_W0_L8) if (flat and (coop or L == 1)) else
(OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
 use_pdl = OKC_PDL if pdl is None else bool(pdl)
 tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
 if flat or cs <= 1:
  cs, ncl = 0, 1
 ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
 n_ctas = n_splits * (1 if flat else B) * pairs
 scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
 scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
 (_mod or _att7()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
data["k_scale"], data["v_scale"], _inv_freq7(cfg["rope_theta"], device), out, ws_acc, ws_l,
ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
dbg, cs, ncl, scratch, bar, tma)
 return out
def _supported7(cfg):
 P = cfg["page_size"]
 return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)
def _att_fits7(data, cfg):
 kc, vc = data["k_cache"], data["v_cache"]
 rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
 return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
and data["page_table"].numel() < (1 << 31)
and cfg["batch"] * cfg["q_len"] * 2304 < (1 << 31)
and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)
VJ_SEL = {(1, 8, False), (16, 1, False), (16, 8, False), (32, 1, False), (32, 8, False), (32, 8, True)}
def _vj_use(data, cfg):
 return ((cfg["batch"], cfg["q_len"], bool(cfg["window"])) in VJ_SEL and _supported7(cfg)
and _att_fits7(data, cfg))
def _attend(data, qkv, cache_loc, seq_lens, attn, batch, length, flags):
 cfg = data["config"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 device = qkv.device
 nhp = hkv // 2
 page_table = data["page_table"]
 max_pages = page_table.shape[1]
 window, page = cfg["window"], cfg["page_size"]
 use3 = _use3(batch, length, window)
 nsplit, cl, warps = _plan3(batch, length, nhp, window, max_pages * page)
 if SW1 and batch == 1 and length == 1 and 0 < window <= 2048 and hq == 16 and hkv == 2 and page & (page - 1) == 0:
  nsplit, cl, warps = 16, 16, 30
 sxbk = warps == 3 and length == 1 and not window
 if sxbk:
  warps = 13
  cl = 1
 assert not use3 or warps != 6 or nsplit // cl <= 16
 tsplit = length == 1 or warps >= 10
 nt2 = length > 1 and warps >= 20
 rows = (32 if nt2 else 16) if tsplit else 128
 units_b = (batch * length // 2 if nt2 else batch * length) if tsplit else batch
 if use3 and warps == 7:
  ws_o, ws_lse, counters = _workspace3(device, 1, nhp, nsplit + batch, 128)
 else:
  ws_o, ws_lse, counters = _workspace3(
device, units_b, nhp, nsplit // cl, rows)
 if sxbk:
  ws_o = _sxbk_ws(device, units_b * nhp)
 if use3 and _ATTN3_NOPDL and length > 1 and batch * length > 64:
  flags &= ~4
 _ATTN3_EXT().launch_attn(
qkv.data_ptr(), cache_loc.data_ptr(), seq_lens.data_ptr(), page_table.data_ptr(),
data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
data["v_scale"].data_ptr(), _inv_freq7(cfg["rope_theta"], device).data_ptr(), attn.data_ptr(), ws_o.data_ptr(),
ws_lse.data_ptr(), counters.data_ptr(), 0, batch, length, hq, hkv, page, max_pages, window, nsplit, cl,
warps, 1 if cfg["rope_theta"] else 0, float(cfg["sm_scale"] * cfg["qk_scale_factor"]),
torch.cuda.current_stream(device).cuda_stream, flags)
 return ws_o, ws_lse
_READY = 0
def kernel_fn(data: Inputs) -> torch.Tensor:
 global _READY
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 qkv = data["qkv"]
 device = qkv.device
 if not _READY:
  _ATTN3_EXT()
  _att7()
  _workspace7(1 << 16, device)
  _cluster_bufs7(1, 8, device)
  _inv_freq7(0.0, device)
  _inv_freq7(ROPE_THETA, device)
  _READY = 1
 if _vj_use(data, cfg):
  return _launch7(data, pdl=B * L <= 256)
 out = torch.empty((B, L, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16, device=device)
 _attend(data, qkv, data["cache_loc"], data["seq_lens"], out, B, L, ATTN_FLAGS)
 return out
