# okc: problem=muse_moe_w4a16
"""Routed experts (NVFP4 W4A16). One token: a unit-stream kernel that folds routing, both GEMMs and the combine. More
tokens: one persistent CTA per SM (wgmma over dequantized weights) with the combine in the same kernel."""
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline
class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


def _moe_wgmma_specs():
 out = []
 for n in range(8, 72, 8):
  na = n // 2
  acc = ",".join("%%%d" % i for i in range(na))
  a0 = na
  cons = ", ".join('"+f"(d[%d])' % i for i in range(na))
  out.append(
"template <> DEVI void wgmma_bf16<%d>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {\n"
"  asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%%d, 0;\\n\"\n"
"    \"wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d,%%%d,%%%d,%%%d}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
"    : %s\n"
"    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(desc), \"r\"(scale_d));\n"
"}\n" % (n, na + 5, n, acc, a0, a0 + 1, a0 + 2, a0 + 3, na + 4, cons))
 return "\n".join(out)
MOE_CUDA = r"""
#ifndef MOE_ZIP
#define MOE_ZIP 0
#endif
#ifndef MOE_SSQFIN
#define MOE_SSQFIN 1
#endif
#ifndef MOE_XDISC
#define MOE_XDISC 0
#endif
#ifndef MOE_OUTEL
#define MOE_OUTEL 0
#endif
#ifndef MOE_DISCARD
#define MOE_DISCARD 0
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
namespace moe {
DEVI float tanh_fast(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
constexpr int HID = 4096;
constexpr int NLOC = 32;
constexpr int RB1 = 128;
constexpr int RB2 = 64;
constexpr int UNIT = 2304;
constexpr int SC8_HC = 8 * 2048 + 32 * 40, SC8_STAGE = 2 * SC8_HC, SC8_GST = 35328, SC8_XREC = 6145, SP_STAGE = 35328;
constexpr int HDR_BYTES = 2048;
constexpr int IKB_ROW = 4096 + 128;
constexpr int RING = 8;
constexpr int CW = 16;
constexpr int NTHREADS = (CW + 2) * 32;
constexpr int PQ_NW = 18, PQ_NT = PQ_NW * 32;
constexpr int C_WORK = 0, C_EXIT = 1, C_GATHER = 2, C_G1 = 3, C_DONE = 40, C_FSEEN = 41;
constexpr int C_TK = 160;
constexpr int C_SET = 64, C_ARR = 128, C_TOTAL = 160;
struct Sched {
int n1, ntotal, nexp, nt;
int e[32];
int cnt[32];
int off[32];
int ntg[32];
int t1[33];
int t2[33];
int g1target[32];
int ppad, pad1;
int n2u, nh, nq;
unsigned splitmask;
int offe[32];
union {
unsigned bm[64];
struct {
int gtok[8];
unsigned gz;
};
};
};
struct TileInfo {
int ph, e, pos_base, n, rt, KC, c, nch;
};
struct MainParams {
int* ids_flag;
const uint8_t* w1;
const uint8_t* w2;
const float* gsc1;
const float* gsc2;
const float* normw;
const __nv_bfloat16* x;
const int* sorted_tok;
const Sched* sched;
__nv_bfloat16* xs;
__nv_bfloat16* inter;
float* Y;
float* ssq;
int* counters;
long long* dbg;
int pcap;
const int* ids;
const int* ls_ptr;
int ls_val;
int M;
const float* tw;
const int* pos_of_pair;
__nv_bfloat16* out;
int fin;
int pdl_x;
int bitmaps;
uint32_t m16;
int hsplit;
const int* xi; const uint8_t* xw; uint32_t xm8[2][32];
const int* xi2; const uint8_t* xw2; uint32_t xm2[2][32];
int split, splitq, splith;
int tks, capx, pcapx;
const float* pn_acc; const float* pn_g; __nv_bfloat16* pn_x; int pn;
};
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void l2_discard_line(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }
DEVI uint64_t policy_evict_last_w() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
DEVI void st_v4_hint_w(void* p, uint4 v, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
#define DBG(slot, val) do {} while (0)
DEVI long long gtime() { return 0; }
DEVI long long eclk() { return 0; }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI bool mbar_try_wait(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok != 0;
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
const uint32_t a = smem_u32(bar);
while (!mbar_try_wait(a, parity)) {}
}
DEVI void mbar_wait_loop(uint32_t a, uint32_t parity) {
asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}\n"
:: "r"(a), "r"(parity) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI uint64_t policy_evict_first() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
DEVI void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
DEVI void named_bar_sync(int id, int n) {
asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
DEVI int r6kp(int f) {
const int L = f & 63;
return (f & ~63) | (((L >> 2) & 3) << 4) | (((L >> 1) & 1) << 3) | ((L >> 4) << 1) | (L & 1);
}
DEVI uint32_t bmul_lo(uint32_t a, uint32_t s) {
__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
__nv_bfloat162 r = __hmul2(av, __low2bfloat162(sv));
return *reinterpret_cast<uint32_t*>(&r);
}
DEVI uint32_t bmul_hi(uint32_t a, uint32_t s) {
__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
__nv_bfloat162 r = __hmul2(av, __high2bfloat162(sv));
return *reinterpret_cast<uint32_t*>(&r);
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEVI void keep(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
DEVI void keepf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
DEVI uint64_t make_desc(uint32_t saddr) {
return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI size_t sa_row(int kb, int pos, size_t pcl) {
return (((size_t)(kb >> 2) * (pcl >> 3) + (size_t)(pos >> 3)) * 32 + (size_t)((kb & 3) * 8 + (pos & 7))) * 64;
}
template <int N> DEVI void wgmma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d);
@@WGMMA_SPECS@@
__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr,
int ls_val, int R, int NT, int* __restrict__ pos_of_pair,
int* __restrict__ sorted_tok, Sched* __restrict__ sched, long long* dbgr) {
griddep_launch();
__shared__ int cnt[32], off[32], run[32], tot[32];
__shared__ int wcnt[32][33];
__shared__ int order[32];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int ls = ls_ptr ? ls_ptr[0] : ls_val;
if (tid < 32) { cnt[tid] = 0; run[tid] = 0; }
__syncthreads();
const int NP = M * 8;
for (int i = tid; i < NP; i += 1024) {
const int v = (ids[i] - ls) & 255;
if (v < NLOC) atomicAdd(&cnt[v], 1);
}
__syncthreads();
if (warp == 0) {
const int v = (cnt[lane] + 7) & ~7;
int a = v;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, a, d);
if (lane >= d) a += u;
}
off[lane] = a - v;
if (lane == 31) sched->ppad = a;
}
__syncthreads();
if (tid < 32 * 8) {
const int e = tid >> 3, k = tid & 7;
const int p0 = off[e] + cnt[e] + k;
if (p0 < off[e] + ((cnt[e] + 7) & ~7)) sorted_tok[p0] = -1;
}
for (int cs = 0; cs < NP; cs += 1024) {
wcnt[warp][lane] = 0;
__syncthreads();
const int i = cs + tid;
int e = -1;
if (i < NP) {
const int v = (ids[i] - ls) & 255;
if (v < NLOC) e = v;
}
const unsigned key = e >= 0 ? (unsigned)e : (unsigned)(64 + lane);
const unsigned mask = __match_any_sync(0xffffffffu, key);
const int rank = __popc(mask & ((1u << lane) - 1u));
if (e >= 0 && rank == 0) wcnt[warp][e] = __popc(mask);
__syncthreads();
if (tid < 32) {
int a = 0;
for (int w = 0; w < 32; ++w) { const int v = wcnt[w][tid]; wcnt[w][tid] = a; a += v; }
tot[tid] = a;
}
__syncthreads();
if (i < NP) {
if (e >= 0) {
const int pos = off[e] + run[e] + wcnt[warp][e] + rank;
pos_of_pair[i] = pos;
sorted_tok[pos] = i >> 3;
} else {
pos_of_pair[i] = -1;
}
}
__syncthreads();
if (tid < 32) run[tid] += tot[tid];
__syncthreads();
}
if (warp == 0) {
const int e = lane;
const int c = cnt[e];
int rank = 0;
for (int o = 0; o < NLOC; ++o) {
const int co = cnt[o];
rank += (co > c) || (co == c && o < e);
}
order[rank] = e;
__syncwarp();
const int ek = order[lane];
const int ck = cnt[ek];
const int ntg = (ck + NT - 1) / NT;
const int RT1 = 2 * HID / R, RT2 = HID / R;
const int v1 = ntg * RT1, v2 = ntg * RT2;
int s1 = v1, s2 = v2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, s1, d);
const int b = __shfl_up_sync(0xffffffffu, s2, d);
if (lane >= d) { s1 += a; s2 += b; }
}
const int nexp = __popc(__ballot_sync(0xffffffffu, c > 0));
sched->e[lane] = ek; sched->cnt[lane] = ck; sched->off[lane] = off[ek]; sched->ntg[lane] = ntg;
sched->t1[lane] = s1 - v1; sched->t2[lane] = s2 - v2;
sched->g1target[e] = ((c + NT - 1) / NT) * RT1;
if (lane == 31) {
sched->t1[32] = s1; sched->t2[32] = s2;
sched->n1 = s1; sched->ntotal = s1 + s2; sched->nexp = nexp; sched->nt = NT;
}
}
}
DEVI uint32_t co_lds16(uint32_t a) {
uint16_t v;
asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
return v;
}
DEVI void co_sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEVI uint32_t co_lds32(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
return v;
}
DEVI uint4 co_lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
return v;
}
constexpr int COOP_OFF_M = 230400;
constexpr int COOP_OFF_L = 228480;
extern __shared__ __align__(1024) uint8_t coop_dyn[];
DEVI uint32_t coop_base(int off) { return smem_u32(coop_dyn) + (uint32_t)off + (threadIdx.x >> 5) * 128u; }
DEVI void eps_cp4(uint32_t s, const float* gp) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gp) : "memory");
}
template <int N, int GW>
DEVI void wg_stage(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint64_t desc0, int scale_first, uint32_t m16) {
uint32_t A[2][16];
const uint32_t dlo = __shfl_sync(0xffffffffu, (uint32_t)desc0, 0);
const uint64_t dbase = ((uint64_t)0x40000100u << 32) | dlo;
uint4 qn = *reinterpret_cast<const uint4*>(cbase);
uint2 svn = *reinterpret_cast<const uint2*>(sbase);
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = qn;
const uint2 sv = svn;
const uint32_t SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
const uint32_t SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
const uint32_t SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
const uint32_t SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
uint32_t* a = A[j & 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t sa = i < 2 ? SA0 : SA1;
const uint32_t sbb = i < 2 ? SB0 : SB1;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
if (i & 1) {
a[4 * i + 0] = bmul_hi(r0, sa); a[4 * i + 1] = bmul_hi(r1, sbb); a[4 * i + 2] = bmul_hi(r2, sa); a[4 * i + 3] = bmul_hi(r3, sbb);
} else {
a[4 * i + 0] = bmul_lo(r0, sa); a[4 * i + 1] = bmul_lo(r1, sbb); a[4 * i + 2] = bmul_lo(r2, sa); a[4 * i + 3] = bmul_lo(r3, sbb);
}
}
wg_fence();
#pragma unroll
for (int i = 0; i < 4; ++i)
wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
dbase + (uint64_t)((j * 1024 + i * 32) >> 4), (j == 0 && i == 0) ? scale_first : 1);
wg_commit();
if (j + 1 < GW) {
qn = *reinterpret_cast<const uint4*>(cbase + (j + 1) * UNIT);
svn = *reinterpret_cast<const uint2*>(sbase + (j + 1) * UNIT);
}
wg_wait<1>();
if (j > 0) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
}
}
wg_wait<0>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
#pragma unroll
for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}
template <int N, int GW>
DEVI void wg_stage_t(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint64_t desc0, int scale_first, uint32_t m16) {
uint32_t A[2][16];
const uint32_t dlo = __shfl_sync(0xffffffffu, (uint32_t)desc0, 0);
const uint64_t dbase = ((uint64_t)0x40000100u << 32) | dlo;
const uint32_t ln = threadIdx.x & 31u, tq = ln & 3u, csel = 0x4140u + (tq & 1u) * 0x202u;
uint4 qn = *reinterpret_cast<const uint4*>(cbase);
const uint2 sv0 = *reinterpret_cast<const uint2*>(sbase);
uint32_t swn = 0u;
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = qn;
uint32_t SA0, SB0, SA1, SB1;
if (j == 0) {
SA0 = __byte_perm(sv0.x, 0, 0x4140) * m16 + 0x70007000u;
SB0 = __byte_perm(sv0.x, 0, 0x4342) * m16 + 0x70007000u;
SA1 = __byte_perm(sv0.y, 0, 0x4140) * m16 + 0x70007000u;
SB1 = __byte_perm(sv0.y, 0, 0x4342) * m16 + 0x70007000u;
} else {
const uint32_t e = __byte_perm(swn, 0, csel) * m16 + 0x70007000u;
uint4 s4;
s4.x = __shfl_sync(0xffffffffu, e, 0, 4); s4.y = __shfl_sync(0xffffffffu, e, 1, 4);
s4.z = __shfl_sync(0xffffffffu, e, 2, 4); s4.w = __shfl_sync(0xffffffffu, e, 3, 4);
SA0 = s4.x; SB0 = s4.y; SA1 = s4.z; SB1 = s4.w;
}
uint32_t* a = A[j & 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t sa = i < 2 ? SA0 : SA1;
const uint32_t sbb = i < 2 ? SB0 : SB1;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
if (i & 1) {
a[4 * i + 0] = bmul_hi(r0, sa); a[4 * i + 1] = bmul_hi(r1, sbb); a[4 * i + 2] = bmul_hi(r2, sa); a[4 * i + 3] = bmul_hi(r3, sbb);
} else {
a[4 * i + 0] = bmul_lo(r0, sa); a[4 * i + 1] = bmul_lo(r1, sbb); a[4 * i + 2] = bmul_lo(r2, sa); a[4 * i + 3] = bmul_lo(r3, sbb);
}
}
wg_fence();
#pragma unroll
for (int i = 0; i < 4; ++i)
wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
dbase + (uint64_t)((j * 1024 + i * 32) >> 4), (j == 0 && i == 0) ? scale_first : 1);
wg_commit();
if (j + 1 < GW) {
qn = *reinterpret_cast<const uint4*>(cbase + (j + 1) * UNIT);
swn = *reinterpret_cast<const uint32_t*>(sbase + (j + 1) * UNIT + (tq >> 1) * 4u);
}
if (j + 1 < GW) {
wg_wait<1>();
if (j > 0) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
}
}
}
wg_wait<0>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
if (GW > 1) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
}
#pragma unroll
for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}
template <int NT_T, int NACC, int GW, int PITCH>
DEVI void mma_stage_r(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint32_t a0b, uint32_t m16) {
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = *reinterpret_cast<const uint4*>(cbase + j * UNIT);
const uint2 sv = *reinterpret_cast<const uint2*>(sbase + j * UNIT);
const uint32_t SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
const uint32_t SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
const uint32_t SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
const uint32_t SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
uint32_t b[NT_T][8];
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
ldsm_x4(a0b + j * 128 + nt * 8 * PITCH, b[nt][0], b[nt][1], b[nt][2], b[nt][3]);
ldsm_x4(a0b + j * 128 + nt * 8 * PITCH + 64, b[nt][4], b[nt][5], b[nt][6], b[nt][7]);
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t sa = i < 2 ? SA0 : SA1;
const uint32_t sbb = i < 2 ? SB0 : SB1;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
uint32_t a0, a1, a2, a3;
if (i & 1) {
a0 = bmul_hi(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_hi(r2, sa); a3 = bmul_hi(r3, sbb);
} else {
a0 = bmul_lo(r0, sa); a1 = bmul_lo(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_lo(r3, sbb);
}
float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) mma_bf16(ac + nt * 4, a0, a1, a2, a3, b[nt][2 * i], b[nt][2 * i + 1]);
}
}
}
template <int NT_T, int NACC>
DEVI void fold_acc(float (&acc)[32]) {
#pragma unroll
for (int a = 1; a < NACC; ++a)
#pragma unroll
for (int i = 0; i < NT_T * 4; ++i) { acc[i] += acc[a * NT_T * 4 + i]; acc[a * NT_T * 4 + i] = 0.f; }
}
template <int NT_T, int GW, int PITCH>
DEVI void mma_stage_w(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint32_t a0b, uint32_t m16) {
const uint32_t ln = threadIdx.x & 31u, tq = ln & 3u;
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = *reinterpret_cast<const uint4*>(cbase + j * UNIT);
uint32_t SA0, SB0, SA1, SB1;
if (j == 0) {
const uint2 sv = *reinterpret_cast<const uint2*>(sbase);
SA0 = __byte_perm(sv.x, 0, 0x4140) * m16 + 0x70007000u;
SB0 = __byte_perm(sv.x, 0, 0x4342) * m16 + 0x70007000u;
SA1 = __byte_perm(sv.y, 0, 0x4140) * m16 + 0x70007000u;
SB1 = __byte_perm(sv.y, 0, 0x4342) * m16 + 0x70007000u;
} else {
const uint32_t sw = *reinterpret_cast<const uint16_t*>(sbase + j * UNIT + tq * 2u);
const uint32_t e = __byte_perm(sw, 0, 0x4140u) * m16 + 0x70007000u;
uint4 s4;
s4.x = __shfl_sync(0xffffffffu, e, 0, 4); s4.y = __shfl_sync(0xffffffffu, e, 1, 4);
s4.z = __shfl_sync(0xffffffffu, e, 2, 4); s4.w = __shfl_sync(0xffffffffu, e, 3, 4);
SA0 = s4.x; SB0 = s4.y; SA1 = s4.z; SB1 = s4.w;
}
uint32_t a[4][4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t sa = i < 2 ? SA0 : SA1;
const uint32_t sbb = i < 2 ? SB0 : SB1;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
if (i & 1) {
a[i][0] = bmul_hi(r0, sa); a[i][1] = bmul_hi(r1, sbb); a[i][2] = bmul_hi(r2, sa); a[i][3] = bmul_hi(r3, sbb);
} else {
a[i][0] = bmul_lo(r0, sa); a[i][1] = bmul_lo(r1, sbb); a[i][2] = bmul_lo(r2, sa); a[i][3] = bmul_lo(r3, sbb);
}
}
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
uint32_t b[8];
ldsm_x4(a0b + j * 128 + nt * 8 * PITCH, b[0], b[1], b[2], b[3]);
ldsm_x4(a0b + j * 128 + nt * 8 * PITCH + 64, b[4], b[5], b[6], b[7]);
#pragma unroll
for (int i = 0; i < 4; ++i) mma_bf16(acc + nt * 4, a[i][0], a[i][1], a[i][2], a[i][3], b[2 * i], b[2 * i + 1]);
}
}
}
template <int R, int STAGE_BYTES>
DEVI int choose_kc(int nall) {
constexpr int NB = R / 64;
constexpr int P = 4 / NB;
#pragma unroll
for (int kc = 1024; kc >= 256; kc >>= 1) {
if (kc / 64 < P) break;
const int act = P > 1 ? nall * (2 * kc + 16) : (kc / 64) * nall * 128;
if (NB * (kc / 64) * UNIT + act <= STAGE_BYTES) return kc;
}
return 64 * P;
}
template <int N, int GW>
DEVI void wg_stage_k(float (&acc)[32], const uint8_t* cbase, const uint8_t* ksbase, uint64_t desc0, int scale_first, uint32_t m16) {
static_assert(GW == 4, "kq: 4 k64 groups per stage");
uint32_t A[2][16];
const uint32_t dlo = __shfl_sync(0xffffffffu, (uint32_t)desc0, 0);
const uint64_t dbase = ((uint64_t)0x40000100u << 32) | dlo;
const uint2 sv = *reinterpret_cast<const uint2*>(ksbase);
uint32_t S[GW];
#pragma unroll
for (int j = 0; j < GW; ++j) S[j] = __byte_perm(j < 2 ? sv.x : sv.y, 0, (j & 1) ? 0x4342u : 0x4140u) * 16u + 0x70007000u;
uint4 qn = *reinterpret_cast<const uint4*>(cbase);
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = qn;
const uint32_t s = S[j];
uint32_t* a = A[j & 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
a[4 * i + 0] = bmul_lo(r0, s); a[4 * i + 1] = bmul_hi(r1, s); a[4 * i + 2] = bmul_lo(r2, s); a[4 * i + 3] = bmul_hi(r3, s);
}
wg_fence();
#pragma unroll
for (int i = 0; i < 4; ++i)
wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
dbase + (uint64_t)((j * 1024 + i * 32) >> 4), (j == 0 && i == 0) ? scale_first : 1);
wg_commit();
if (j + 1 < GW) qn = *reinterpret_cast<const uint4*>(cbase + (j + 1) * UNIT);
if (j + 1 < GW) {
wg_wait<1>();
if (j > 0) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
}
}
}
wg_wait<0>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
if (GW > 1) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
}
#pragma unroll
for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}
DEVI uint4 lds128(uint32_t a);
DEVI uint2 lds64(uint32_t a);
DEVI uint32_t opq2_u32(uint32_t x) { uint32_t o; asm volatile("{\n .reg .u32 z;\n mov.u32 z, %%tid.z;\n xor.b32 %0, %1, z;\n}\n" : "=r"(o) : "r"(x)); return o; }
DEVI uint32_t lds32_a(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEVI uint32_t lds8_a(uint32_t a) { uint32_t v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEVI uint32_t sp_sel(uint32_t a, uint32_t c) { uint32_t d; asm("lop3.b32 %0, %1, 0x01F001F0, %2, 0xE2;" : "=r"(d) : "r"(a), "r"(c)); return d; }
DEVI uint32_t opq3_u32(uint32_t x) { uint32_t o; asm volatile("{\n .reg .u32 z;\n mov.u32 z, %%tid.x;\n shr.u32 z, z, 31;\n add.u32 %0, %1, z;\n}\n" : "=r"(o) : "r"(x)); return o; }
DEVI bool ub_b(bool c) { return __shfl_sync(0xffffffffu, opq3_u32(c ? 1u : 0u), 0) != 0u; }
DEVI void mbar_wait_ub(uint64_t* bar, uint32_t parity) { const uint32_t a = smem_u32(bar); while (!ub_b(mbar_try_wait(a, parity))) {} }
DEVI uint32_t opq_u32(uint32_t x) { uint32_t o; asm volatile("mov.u32 %0, %1;" : "=r"(o) : "r"(x)); return o; }
DEVI void mbar_arrive_a(uint32_t a) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(a) : "memory"); }
DEVI void mbar_wait_st(uint32_t a, uint64_t state) { asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.shared::cta.b64 p, [%0], %1;\n @!p bra.uni LAB_WAIT;\n}\n" :: "r"(a), "l"(state) : "memory"); }
DEVI void mbar_wait_q(uint32_t a, uint32_t q) { asm volatile("{\n .reg .pred p;\n .reg .u32 t;\n bfe.u32 t, %1, 5, 1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], t;\n @!p bra.uni LAB_WAIT;\n}\n" :: "r"(a), "r"(q) : "memory"); }
DEVI void mbar_wait_lu(uint32_t a, uint32_t parity) { asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra.uni LAB_WAIT;\n}\n" :: "r"(a), "r"(parity) : "memory"); }
template <int N, int GW>
DEVI void wg_stage_kl(float (&acc)[32], uint32_t off, uint32_t ck, uint32_t sk, uint32_t skb, uint32_t dku, uint32_t cc) {
static_assert(GW == 4, "kq: 4 k64 groups per stage");
uint32_t A[2][16];
const uint64_t dbase = ((uint64_t)0x40000100u << 32) | ((off >> 4) + dku);
const uint32_t so = lds32_a(sk + off), sx = lds8_a(skb + off);
const uint32_t S0 = sp_sel(so, cc);
const uint32_t S1 = sp_sel(__funnelshift_r(so, so, 5u), S0);
const uint32_t S2 = sp_sel(__funnelshift_r(so, so, 10u), S1);
const uint32_t S3 = sp_sel(((sx * 0x10010u) & 0x00F000F0u) | ((so << 5) & 0x01000100u), S2);
const uint32_t S[4] = {S0, S1, S2, S3};
uint4 qn = lds128(ck + off);
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = qn;
const uint32_t s = S[j];
uint32_t* a = A[j & 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
a[4 * i + 0] = bmul_lo(r0, s); a[4 * i + 1] = bmul_hi(r1, s); a[4 * i + 2] = bmul_lo(r2, s); a[4 * i + 3] = bmul_hi(r3, s);
}
wg_fence();
#pragma unroll
for (int i = 0; i < 4; ++i)
wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
dbase + (uint64_t)((j * 1024 + i * 32) >> 4), 1);
wg_commit();
if (j + 1 < GW) qn = lds128(ck + off + (j + 1) * 2048);
if (j > 0 && j + 1 < GW) {
wg_wait<1>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
}
}
wg_wait<0>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
if (GW > 1) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
}
#pragma unroll
for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}
template <int N, int GW>
DEVI void wg_stage_kl_t1(float (&acc)[32], uint32_t off, uint32_t ck, uint32_t sk, uint32_t skb, uint32_t dku, uint32_t cc) {
static_assert(GW == 4, "kq: 4 k64 groups per stage");
uint32_t A[2][16];
const uint64_t dbase = ((uint64_t)0x40000100u << 32) | ((off >> 4) + dku);
const uint32_t so = lds32_a(sk + off), sx = lds8_a(skb + off);
const uint32_t S0 = sp_sel(so, cc);
const uint32_t S1 = sp_sel(__funnelshift_r(so, so, 5u), S0);
const uint32_t S2 = sp_sel(__funnelshift_r(so, so, 10u), S1);
const uint32_t S3 = sp_sel(((sx * 0x10010u) & 0x00F000F0u) | ((so << 5) & 0x01000100u), S2);
const uint32_t S[4] = {S0, S1, S2, S3};
uint4 qn = lds128(ck + off);
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = qn;
const uint32_t s = S[j];
uint32_t* a = A[j & 1];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r0 = w & 0x81C081C0u;
a[4 * i + 0] = bmul_lo(r0, s);
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
a[4 * i + 1] = bmul_hi(r1, s);
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
a[4 * i + 2] = bmul_lo(r2, s);
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
a[4 * i + 3] = bmul_hi(r3, s);
}
wg_fence();
if (j + 1 < GW) qn = lds128(ck + off + (j + 1) * 2048);
#pragma unroll
for (int i = 0; i < 4; ++i)
wgmma_bf16<N>(acc, a[4 * i + 0], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3],
dbase + (uint64_t)((j * 1024 + i * 32) >> 4), 1);
wg_commit();
if (j > 0 && j + 1 < GW) {
wg_wait<1>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(j - 1) & 1][r]);
}
}
wg_wait<0>();
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[(GW - 1) & 1][r]);
if (GW > 1) {
#pragma unroll
for (int r = 0; r < 16; ++r) keep(A[GW & 1][r]);
}
#pragma unroll
for (int r = 0; r < N / 2; ++r) keepf(acc[r]);
}
template <int N, int NSTAGES, int STAGE_BYTES, int TKV = 0>
DEVI void tile_run(float (&acc)[32], const TileInfo* info, uint64_t* full, int& st, uint32_t& fph, uint32_t tnch, int nst,
uint32_t ck, uint32_t sk, uint32_t skb, uint32_t dk, int lane
) {
static_assert(NSTAGES == 3, "x32: ring test is bit 4");
const uint32_t zk = smem_u32(full) + (uint32_t)(HDR_BYTES + SP_STAGE);
#pragma unroll
for (int r = 0; r < N / 8; ++r) asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(acc[4 * r]), "=f"(acc[4 * r + 1]), "=f"(acc[4 * r + 2]), "=f"(acc[4 * r + 3]) : "r"(zk + (uint32_t)r * 16u));
const uint32_t S8 = (uint32_t)(STAGE_BYTES >> 3), D8 = (uint32_t)(STAGE_BYTES >> 7);
uint32_t bar = __shfl_sync(0xffffffffu, opq3_u32(smem_u32(full) + (uint32_t)st * 8u), 0), par = __shfl_sync(0xffffffffu, opq3_u32(fph), 0);
uint32_t cp = __shfl_sync(0xffffffffu, opq3_u32(((tnch >> 24) << 16) + ((uint32_t)nst << 6)), 0), ccn = 62u;
const uint32_t dku = __shfl_sync(0xffffffffu, opq3_u32(dk), 0);
for (;;) {
uint32_t cc;
asm volatile("mul.lo.u32 %0, %1, 0x02000200;" : "=r"(cc) : "r"(ccn));
for (;;) {
mbar_wait_lu(bar, par);
if constexpr (TKV) wg_stage_kl_t1<N, 4>(acc, bar * S8, ck, sk, skb, dku, cc); else wg_stage_kl<N, 4>(acc, bar * S8, ck, sk, skb, dku, cc);
if (lane == 0) mbar_arrive_a(bar + (uint32_t)(NSTAGES * 8));
asm volatile("{\n .reg .pred p;\n .reg .u32 t;\n and.b32 t, %0, 16;\n setp.ne.u32 p, t, 0;\n add.u32 %0, %0, 8;\n @p add.u32 %0, %0, -24;\n @p xor.b32 %1, %1, 1;\n}\n" : "+r"(bar), "+r"(par));
cp -= 64u;
if ((cp & 0xFFC0u) == 0u) break;
}
if (cp < 0x10000u) break;
mbar_wait_lu(bar, par);
ccn = __shfl_sync(0xffffffffu, (uint32_t)info[(bar >> 3) & 3u].nch >> 26, 0);
asm volatile("add.u32 %0, %0, 0xFFFF0040;" : "+r"(cp));
}
st = (int)((bar >> 3) & 3u);
fph = par;
}
struct TrNoop { DEVI void operator()() const {} };
DEVI bool mbar_test_wait(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok != 0;
}
DEVI uint4 lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
DEVI uint2 lds64(uint32_t a) {
uint2 v;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
return v;
}
template <int NT_T, int NACC, int GW, int PITCH, bool PFB, bool CO, bool KPM = false, bool KS2 = false>
DEVI void mma_stage_p(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t a0b, uint32_t m16) {
static_assert(!KS2 || (KPM && GW == 4), "kqs: kp2 scales with the lane-blocked codes, 4 k64 groups per stage");
uint4 q[GW];
uint2 sv[GW];
uint32_t sw[GW];
const uint32_t ln = threadIdx.x & 31u, tq = ln & 3u;
uint2 svk = make_uint2(0u, 0u);
if (KS2) svk = lds64(sa_);
#pragma unroll
for (int j = 0; j < GW; ++j) {
q[j] = lds128(ca + j * UNIT);
if (!KS2) {
if (KPM || (CO && j > 0)) sw[j] = co_lds16(sa_ + j * UNIT + tq * 2u); else sv[j] = lds64(sa_ + j * UNIT);
}
}
uint32_t b[2][NT_T][8];
if (PFB) {
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
ldsm_x4(a0b + nt * 8 * PITCH, b[0][nt][0], b[0][nt][1], b[0][nt][2], b[0][nt][3]);
ldsm_x4(a0b + nt * 8 * PITCH + 64, b[0][nt][4], b[0][nt][5], b[0][nt][6], b[0][nt][7]);
}
}
#pragma unroll
for (int j = 0; j < GW; ++j) {
const int jl = PFB ? (j + 1) : j;
if (jl < GW) {
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
ldsm_x4(a0b + jl * 128 + nt * 8 * PITCH, b[jl & 1][nt][0], b[jl & 1][nt][1], b[jl & 1][nt][2], b[jl & 1][nt][3]);
ldsm_x4(a0b + jl * 128 + nt * 8 * PITCH + 64, b[jl & 1][nt][4], b[jl & 1][nt][5], b[jl & 1][nt][6], b[jl & 1][nt][7]);
}
}
uint32_t SA0, SB0, SA1, SB1;
if (KS2) {
SA0 = __byte_perm(j < 2 ? svk.x : svk.y, 0, (j & 1) ? 0x4342u : 0x4140u) * m16 + 0x70007000u;
SB0 = SA0; SA1 = SA0; SB1 = SA0;
} else if (KPM) {
SA0 = __byte_perm(sw[j], 0, 0x4140u) * m16 + 0x70007000u;
SB0 = SA0; SA1 = SA0; SB1 = SA0;
} else if (CO && j > 0) {
const uint32_t e = __byte_perm(sw[j], 0, 0x4140u) * m16 + 0x70007000u;
uint4 s4;
s4.x = __shfl_sync(0xffffffffu, e, 0, 4); s4.y = __shfl_sync(0xffffffffu, e, 1, 4);
s4.z = __shfl_sync(0xffffffffu, e, 2, 4); s4.w = __shfl_sync(0xffffffffu, e, 3, 4);
SA0 = s4.x; SB0 = s4.y; SA1 = s4.z; SB1 = s4.w;
} else {
SA0 = __byte_perm(sv[j].x, 0, 0x4140) * m16 + 0x70007000u;
SB0 = __byte_perm(sv[j].x, 0, 0x4342) * m16 + 0x70007000u;
SA1 = __byte_perm(sv[j].y, 0, 0x4140) * m16 + 0x70007000u;
SB1 = __byte_perm(sv[j].y, 0, 0x4342) * m16 + 0x70007000u;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q[j].x)[i];
const uint32_t sa = i < 2 ? SA0 : SA1;
const uint32_t sbb = i < 2 ? SB0 : SB1;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
uint32_t a0, a1, a2, a3;
if (KPM || KS2) {
a0 = bmul_lo(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_hi(r3, sbb);
} else if (i & 1) {
a0 = bmul_hi(r0, sa); a1 = bmul_hi(r1, sbb); a2 = bmul_hi(r2, sa); a3 = bmul_hi(r3, sbb);
} else {
a0 = bmul_lo(r0, sa); a1 = bmul_lo(r1, sbb); a2 = bmul_lo(r2, sa); a3 = bmul_lo(r3, sbb);
}
float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) mma_bf16(ac + nt * 4, a0, a1, a2, a3, b[j & 1][nt][2 * i], b[j & 1][nt][2 * i + 1]);
}
}
}
DEVI uint32_t kp_scale(uint2 sv, int j, uint32_t m16) {
return __byte_perm(j < 2 ? sv.x : sv.y, 0, (j & 1) ? 0x4342u : 0x4140u) * m16 + 0x70007000u;
}
template <int NT_T, int NACC, int GW, int PITCH>
DEVI void mma_stage_k2(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t a0b, uint32_t m16) {
static_assert(GW == 4, "kp2: 4 k64 groups per warp stage");
uint4 q[GW];
#pragma unroll
for (int j = 0; j < GW; ++j) q[j] = lds128(ca + j * UNIT);
const uint2 sv = lds64(sa_);
uint4 b[2][NT_T][2];
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
}
#pragma unroll
for (int j = 0; j < GW; ++j) {
if (j + 1 < GW) {
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
}
}
const uint32_t s = kp_scale(sv, j, m16);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q[j].x)[i];
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 bb = b[j & 1][nt][i >> 1];
mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
}
}
}
}
template <int NT_T, int GW, int PITCH>
DEVI void mma_stage_wk2(float (&acc)[32], const uint8_t* cbase, const uint8_t* sbase, uint32_t a0b, uint32_t m16) {
static_assert(GW == 4, "kp2: 4 k64 groups per warp stage");
const uint2 sv = *reinterpret_cast<const uint2*>(sbase);
#pragma unroll
for (int j = 0; j < GW; ++j) {
const uint4 q = *reinterpret_cast<const uint4*>(cbase + j * UNIT);
const uint32_t s = kp_scale(sv, j, m16);
uint32_t a[4][4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
a[i][0] = bmul_lo(r0, s); a[i][1] = bmul_hi(r1, s); a[i][2] = bmul_lo(r2, s); a[i][3] = bmul_hi(r3, s);
}
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 b0 = lds128(a0b + j * 128 + nt * 8 * PITCH);
const uint4 b1 = lds128(a0b + j * 128 + nt * 8 * PITCH + 16);
mma_bf16(acc + nt * 4, a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
mma_bf16(acc + nt * 4, a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
mma_bf16(acc + nt * 4, a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
mma_bf16(acc + nt * 4, a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
}
}
}
DEVI uint32_t sc_lds32(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
DEVI uint32_t sc_lds8(uint32_t a) {
uint32_t v;
asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
return v;
}
DEVI uint32_t sc_pair(uint32_t w, uint32_t r, uint32_t cc) { return (__funnelshift_r(w, w, r) & 0x01F001F0u) | cc; }
template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t a0b, uint32_t cc) {
uint4 q[4];
#pragma unroll
for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds8(sa2);
const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), ((sh_ * 0x10010u) & 0x00F000F0u) | ((so_ << 5) & 0x01000100u) | cc};
uint4 b[2][NT_T][2];
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (j + 1 < 4) {
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
}
}
const uint32_t s = S[j];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q[j].x)[i];
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 bb = b[j & 1][nt][i >> 1];
mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
}
}
}
}
template <int NT_T, int NACC, int PITCH>
DEVI void mma_stage_c_z1(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t a0b, uint32_t cc) {
uint4 q[4];
#pragma unroll
for (int j = 0; j < 4; ++j) q[j] = lds128(ca + j * 2048);
const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds8(sa2);
const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), ((sh_ * 0x10010u) & 0x00F000F0u) | ((so_ << 5) & 0x01000100u) | cc};
uint4 b[2][NT_T][2];
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[0][nt][0] = lds128(a0b + nt * 8 * PITCH);
b[0][nt][1] = lds128(a0b + nt * 8 * PITCH + 16);
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
if (j + 1 < 4) {
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
b[(j + 1) & 1][nt][0] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH);
b[(j + 1) & 1][nt][1] = lds128(a0b + (j + 1) * 128 + nt * 8 * PITCH + 16);
}
}
const uint32_t s = S[j];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q[j].x)[i];
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
float* ac = acc + (i % NACC) * NT_T * 4;
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 bb = b[j & 1][nt][i >> 1];
mma_bf16(ac + nt * 4, a0, a1, a2, a3, (i & 1) ? bb.z : bb.x, (i & 1) ? bb.w : bb.y);
}
}
}
}
template <int NT_T, int PITCH>
DEVI void mma_stage_wc(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t a0b, uint32_t cc) {
const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds8(sa2);
const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), ((sh_ * 0x10010u) & 0x00F000F0u) | ((so_ << 5) & 0x01000100u) | cc};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint4 q = lds128(ca + j * 2048);
const uint32_t s = S[j];
uint32_t a[4][4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
a[i][0] = bmul_lo(r0, s); a[i][1] = bmul_hi(r1, s); a[i][2] = bmul_lo(r2, s); a[i][3] = bmul_hi(r3, s);
}
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 b0 = lds128(a0b + j * 128 + nt * 8 * PITCH);
const uint4 b1 = lds128(a0b + j * 128 + nt * 8 * PITCH + 16);
mma_bf16(acc + nt * 4, a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
mma_bf16(acc + nt * 4, a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
mma_bf16(acc + nt * 4, a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
mma_bf16(acc + nt * 4, a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
}
}
}
template <int NT_T, int PITCH>
DEVI void mma_stage_wc_z1(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t a0b, uint32_t cc) {
const uint32_t so_ = sc_lds32(sa_), sh_ = sc_lds8(sa2);
const uint32_t S[4] = {(so_ & 0x01F001F0u) | cc, sc_pair(so_, 5u, cc), sc_pair(so_, 10u, cc), ((sh_ * 0x10010u) & 0x00F000F0u) | ((so_ << 5) & 0x01000100u) | cc};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint4 q = lds128(ca + j * 2048);
const uint32_t s = S[j];
uint32_t a[4][4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t w = (&q.x)[i];
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
a[i][0] = bmul_lo(r0, s); a[i][1] = bmul_hi(r1, s); a[i][2] = bmul_lo(r2, s); a[i][3] = bmul_hi(r3, s);
}
#pragma unroll
for (int nt = 0; nt < NT_T; ++nt) {
const uint4 b0 = lds128(a0b + j * 128 + nt * 8 * PITCH);
const uint4 b1 = lds128(a0b + j * 128 + nt * 8 * PITCH + 16);
mma_bf16(acc + nt * 4, a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
mma_bf16(acc + nt * 4, a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
mma_bf16(acc + nt * 4, a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
mma_bf16(acc + nt * 4, a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
}
}
}
template <int ZV, int NT_T, int PITCH>
DEVI void mma_stage_wc_v(float (&acc)[32], uint32_t ca, uint32_t sa_, uint32_t sa2, uint32_t a0b, uint32_t cc) {
if constexpr (ZV) mma_stage_wc_z1<NT_T, PITCH>(acc, ca, sa_, sa2, a0b, cc); else mma_stage_wc<NT_T, PITCH>(acc, ca, sa_, sa2, a0b, cc);
}
template <int NT_T, int NACC, int PITCH, int NSTAGES, int ZV = 0>
DEVI void tile_run_c8(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst, int nmain,
uint32_t coff, uint32_t scoff, uint32_t scoff2, uint32_t aoff, int lane
, const int* soff = nullptr, const TileInfo* scc = nullptr) {
static_assert(NSTAGES == 4, "x32: q bits 3-4 ring slot, bit 5 phase");
const uint32_t f0 = __shfl_sync(0xffffffffu, opq3_u32(smem_u32(full)), 0);
const uint32_t sb0 = smem_u32(stages), D = smem_u32(soff) - smem_u32(full);
coff = opq_u32(coff + sb0); scoff = opq_u32(scoff + sb0); scoff2 = opq_u32(scoff2 + sb0); aoff = opq_u32(aoff + sb0);
uint32_t q = __shfl_sync(0xffffffffu, opq3_u32((uint32_t)st * 8u + (fph << 5)), 0);
uint32_t rest = __shfl_sync(0xffffffffu, opq3_u32((uint32_t)(nst - nmain)), 0), ccn = 62u;
uint32_t qe = q + (uint32_t)nmain * 8u;
for (;;) {
uint32_t cc;
asm volatile("mul.lo.u32 %0, %1, 0x02000200;" : "=r"(cc) : "r"(ccn));
for (;;) {
const uint32_t a = (q & 24u) | f0;
mbar_wait_q(a, q);
const uint32_t so = lds32_a(a + D);
if constexpr (ZV) mma_stage_c_z1<NT_T, NACC, PITCH>(acc, so + coff, so + scoff, so + scoff2, so + aoff, cc); else mma_stage_c<NT_T, NACC, PITCH>(acc, so + coff, so + scoff, so + scoff2, so + aoff, cc);
if (lane == 0) mbar_arrive_a(a + (uint32_t)(NSTAGES * 8));
q += 8u;
if (q == qe) break;
}
if (rest == 0u) break;
const uint32_t a = (qe & 24u) | f0;
mbar_wait_q(a, qe);
ccn = __shfl_sync(0xffffffffu, (uint32_t)scc[(qe >> 3) & 3u].nch >> 26, 0);
--rest;
q = qe;
qe += 8u;
}
st = (int)((qe >> 3) & 3u);
fph = (qe >> 5) & 1u;
}
template <int NT_T, int NACC, int GW, int PITCH, int NSTAGES, int STAGE_BYTES, int RINGB = 0, class AF = TrNoop,
bool KP = false>
DEVI void tile_run_r_kp2(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst,
uint32_t coff, uint32_t scoff, uint32_t aoff, uint32_t m16, int lane
, const int* ringoff = nullptr, AF af = AF()) {
const uint32_t sb0 = smem_u32(stages);
for (int c = 0;;) {
const uint32_t so = (uint32_t)(RINGB > 0 ? ringoff[st] : st * STAGE_BYTES);
const uint8_t* stg = stages + so;
(void)stg;
if constexpr (KP) mma_stage_k2<NT_T, NACC, GW, PITCH>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
else mma_stage_p<NT_T, NACC, GW, PITCH, true, (true)>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
__syncwarp();
if (lane == 0) mbar_arrive(&empty[st]);
if (c == 0) af();
if (++st == NSTAGES) { st = 0; fph ^= 1; }
if (++c == nst) break;
mbar_wait_loop(smem_u32(&full[st]), fph);
}
}
template <int NT_T, int NACC, int GW, int PITCH, int NSTAGES, int STAGE_BYTES, int RINGB = 0, class AF = TrNoop, bool KPM = false,
bool KS2 = false>
DEVI void tile_run_r(float (&acc)[32], const uint8_t* stages, uint64_t* full, uint64_t* empty, int& st, uint32_t& fph, int nst,
uint32_t coff, uint32_t scoff, uint32_t aoff, uint32_t m16, int lane
, const int* ringoff = nullptr, AF af = AF()) {
const uint32_t sb0 = smem_u32(stages);
for (int c = 0;;) {
const uint32_t so = (uint32_t)(RINGB > 0 ? ringoff[st] : st * STAGE_BYTES);
const uint8_t* stg = stages + so;
(void)stg; mma_stage_p<NT_T, NACC, GW, PITCH, true, (true), KPM, KS2>(acc, sb0 + so + coff, sb0 + so + scoff, sb0 + so + aoff, m16);
__syncwarp();
if (lane == 0) mbar_arrive(&empty[st]);
if (c == 0) af();
if (++st == NSTAGES) { st = 0; fph ^= 1; }
if (++c == nst) break;
mbar_wait_loop(smem_u32(&full[st]), fph);
}
}
constexpr bool PD_R = false, PD_A = true, PD_U = true, PD_O = false;
DEVI uint32_t pd_elect() {
uint32_t r;
asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r;
}
template <int R, int NT, int STAGE_BYTES, int NSTAGES, int RINGB = 0, int TKS = 0, int ZI = 0>
__global__ void __launch_bounds__(R == 128 ? PQ_NT : NTHREADS, 1) main_kernel(const MainParams p) {
constexpr int NB = R / 64;
constexpr int P = 4 / NB;
constexpr int NSUB = R / 16;
constexpr int NTL = NT / 8;
static_assert(NTL <= 8, "accumulators sized for 64 tokens per tile");
constexpr int NTX = (RINGB > 0 && NTL > 2) ? 2 : NTL;
static_assert(RINGB == 0 || (R == 128 && NTL <= 4 && NSTAGES == 4), "byte ring: 128-row kernel, <= 32 tokens, 4 slots");
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = P == 1 ? smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : smem_raw;
uint64_t* full = reinterpret_cast<uint64_t*>(smem);
uint64_t* empty = full + NSTAGES;
uint64_t* sigbar = empty + NSTAGES;
uint64_t* sigfree = sigbar + RING;
uint64_t* scrfree = sigfree + RING;
uint64_t* pbar = scrfree + NSUB;
uint64_t* gbar = pbar + NSUB;
TileInfo* info = reinterpret_cast<TileInfo*>(gbar + 1);
int* sig_e = reinterpret_cast<int*>(info + NSTAGES);
int* sub_cnt = sig_e + RING;
int* tile_cnt = sub_cnt + NSUB;
int* soff = RINGB > 0 ? reinterpret_cast<int*>(smem + 544) : tile_cnt + 1;
static_assert(sizeof(uint64_t) * (2 * NSTAGES + 2 * RING + 2 * NSUB + 1) + sizeof(TileInfo) * NSTAGES + 4 * (RING + NSUB + 1 + (RINGB > 0 ? NSTAGES : 0)) <= 640, "header front overflow");
Sched* S = reinterpret_cast<Sched*>(smem + 640);
static_assert(640 + sizeof(Sched) <= HDR_BYTES, "header overflow");
static_assert(RINGB == 0 || sizeof(uint64_t) * (2 * NSTAGES + 2 * RING + 2 * NSUB + 1) + sizeof(TileInfo) * NSTAGES + 4 * (RING + NSUB + 1) <= 544 && 544 + 8 * NSTAGES <= 640, "x32: soff at stride 8");
uint64_t* scrfree_h = reinterpret_cast<uint64_t*>(smem + ((640 + sizeof(Sched) + 7) & ~(size_t)7));
uint64_t* pbar_h = scrfree_h + 4;
int* par_s = reinterpret_cast<int*>(pbar_h + 4);
static_assert(((640 + sizeof(Sched) + 7) & ~(size_t)7) + 72 <= HDR_BYTES, "header overflow (half-tile barriers)");
uint8_t* stages = smem + HDR_BYTES;
float* scratch = reinterpret_cast<float*>(stages + (RINGB > 0 ? RINGB : NSTAGES * STAGE_BYTES));
float* scratch_h = scratch + NSUB * (P > 1 ? P - 1 : 1) * NTX * 128;
const int pw_ = (int)(threadIdx.x >> 5);
const int lw_ = R == 128 ? (int)opq_u32((uint32_t)((pw_ < 12 ? (0x5a928398a418820ull >> (5 * pw_)) : (0x2307b9acull >> (5 * (pw_ - 12)))) & 31ull)) : 0;
const int tid = R == 128 ? (lw_ * 32 + (int)(threadIdx.x & 31u)) : (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
unsigned arr_old = 0u;
if (tid == 0) arr_old = atomicInc(reinterpret_cast<unsigned*>(p.counters + C_ARR), 2u * gridDim.x - 1u);
const int ls_early = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
if (R == 256 && tid == 0) {
for (int s = 0; s < NSTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CW); }
for (int s = 0; s < RING; ++s) { mbar_init(&sigbar[s], 1); mbar_init(&sigfree[s], 1); }
for (int s = 0; s < NSUB; ++s) { mbar_init(&scrfree[s], 1); mbar_init(&pbar[s], P > 1 ? (P - 1) * 32 : 1); sub_cnt[s] = 0; }
mbar_init(gbar, 1);
if constexpr (R == 128) for (int s = 0; s < 4; ++s) { mbar_init(&scrfree_h[s], 1); mbar_init(&pbar_h[s], 3 * 32); }
tile_cnt[0] = 0;
if constexpr (P == 1) for (int z = 0; z < 8; ++z) reinterpret_cast<uint4*>(stages + SP_STAGE)[z] = make_uint4(0u, 0u, 0u, 0u);
fence_mbar_init();
}
if (p.ids_flag) {
if (tid == 0) { while (ld_acquire(p.ids_flag) == 0) { __nanosleep(32); } }
__syncthreads();
} else if (p.pdl_x == 2 && !(P == 1 && TKS)) {
griddep_wait();
}
int idr[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int i = tid + k * (int)blockDim.x;
idr[k] = (k == 0 || P == 1) && i < p.M * 8 && !(P == 1 && TKS) ? __ldcg(p.ids + i) : 0;
}
if (P == 1 && tid == 0 && !TKS) {
const uint32_t total = (uint32_t)p.M * HID * 2;
const uint32_t slice = ((total + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
const uint32_t beg = blockIdx.x * slice;
if (beg < total) {
const uint32_t len = min(slice, total - beg);
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(p.x) + beg), "r"(len) : "memory");
}
}
if (R != 256 && tid == 0) {
for (int s = 0; s < NSTAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], CW); }
for (int s = 0; s < RING; ++s) { mbar_init(&sigbar[s], 1); mbar_init(&sigfree[s], 1); }
for (int s = 0; s < NSUB; ++s) { mbar_init(&scrfree[s], 1); mbar_init(&pbar[s], P > 1 ? (P - 1) * 32 : 1); sub_cnt[s] = 0; }
mbar_init(gbar, 1);
if constexpr (R == 128) for (int s = 0; s < 4; ++s) { mbar_init(&scrfree_h[s], 1); mbar_init(&pbar_h[s], 3 * 32); }
tile_cnt[0] = 0;
if constexpr (P == 1) for (int z = 0; z < 8; ++z) reinterpret_cast<uint4*>(stages + SP_STAGE)[z] = make_uint4(0u, 0u, 0u, 0u);
fence_mbar_init();
}
{
int* ecnt = reinterpret_cast<int*>(stages);
int* ord = ecnt + 32;
const int ls = ls_early;
uint32_t* lbm = reinterpret_cast<uint32_t*>(stages + NSTAGES * STAGE_BYTES);
int* lpw = reinterpret_cast<int*>(lbm + 32 * 64);
if (tid < 32) {
int ec_ = 0;
if constexpr (P == 1 && TKS) {
int nl_;
do {
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(ec_) : "l"(p.counters + C_TK + tid) : "memory");
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(nl_) : "l"(p.counters + 129) : "memory");
} while (__reduce_add_sync(0xffffffffu, ec_) + nl_ < p.M * 8);
}
ecnt[tid] = ec_;
}
if (P > 1 && tid < 64) S->bm[tid] = 0u;
if (P == 1 && p.bitmaps && !TKS) for (int i = tid; i < 32 * 64; i += blockDim.x) lbm[i] = 0u;
__syncthreads();
auto route1 = [&](int i, int id) {
const int v = (id - ls) & 255;
if (v < NLOC) {
atomicAdd(&ecnt[v], 1);
if (P > 1) atomicOr(&S->bm[2 * v + ((i >> 3) >> 5)], 1u << ((i >> 3) & 31));
else if (p.bitmaps) atomicOr(&lbm[v * 64 + ((i >> 3) >> 5)], 1u << ((i >> 3) & 31));
}
};
if constexpr (P == 1) {
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int i = tid + k * (int)blockDim.x;
if (i < p.M * 8 && !TKS) route1(i, idr[k]);
}
for (int i = tid + 4 * (int)blockDim.x; i < (TKS ? 0 : p.M * 8); i += blockDim.x) route1(i, __ldcg(p.ids + i));
} else {
for (int i = tid; i < p.M * 8; i += blockDim.x) route1(i, i == tid ? idr[0] : __ldcg(p.ids + i));
}
__syncthreads();
if (P == 1 && p.bitmaps && warp == 1 && !TKS) {
const int W = (p.M + 31) >> 5;
int a = 0;
for (int w = 0; w < W; ++w) { lpw[lane * 65 + w] = a; a += __popc(lbm[lane * 64 + w]); }
lpw[lane * 65 + W] = a;
}
if (warp == 0) {
const int c = ecnt[lane];
const int v = (c + 7) & ~7;
int a = v;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, a, d);
if (lane >= d) a += u;
}
const int offe = a - v;
int rank = 0;
if constexpr (R == 128) {
#pragma unroll 8
for (int o = 0; o < NLOC; ++o) {
const int co = ecnt[o];
rank += (co > c) || (co == c && o < lane);
}
} else {
for (int o = 0; o < NLOC; ++o) {
const int co = ecnt[o];
rank += (co > c) || (co == c && o < lane);
}
}
if (P == 1 && MOE_ZIP) {
const int ne_ = __popc(__ballot_sync(0xffffffffu, c > 0));
const int ip = rank >= ne_ ? rank : (rank < (ne_ + 1) / 2 ? 2 * rank : 2 * (ne_ - 1 - rank) + 1);
ord[ip] = lane;
} else {
ord[rank] = lane;
}
__syncwarp();
const int ek = ord[lane];
const int ck = ecnt[ek];
const int offk = __shfl_sync(0xffffffffu, offe, ek);
const int ntg = (ck + NT - 1) / NT;
const int RT1 = 2 * HID / R, RT2 = HID / R;
const int v1 = ntg * RT1, v2 = ntg * RT2;
int s1 = v1, s2 = v2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int x1 = __shfl_up_sync(0xffffffffu, s1, d);
const int x2 = __shfl_up_sync(0xffffffffu, s2, d);
if (lane >= d) { s1 += x1; s2 += x2; }
}
const int nexp = __popc(__ballot_sync(0xffffffffu, c > 0));
S->e[lane] = ek; S->cnt[lane] = ck; S->off[lane] = offk; S->ntg[lane] = ntg;
int hav = 0;
if constexpr (R == 128) hav = __reduce_add_sync(0xffffffffu, lane >= __popc(__ballot_sync(0xffffffffu, ck > 8)) ? v2 : 0);
S->t1[lane] = s1 - v1; S->t2[lane] = s2 - v2;
S->g1target[lane] = ((c + NT - 1) / NT) * RT1;
S->offe[lane] = offe;
int n2u = 0, hn = 0, qn = 0;
unsigned smask = 0u;
if constexpr (P == 1) {
const int n2all = __shfl_sync(0xffffffffu, s2, 31);
qn = p.split ? min(n2all, p.splitq) : 0;
hn = p.split ? min(n2all - qn, p.splith) : 0;
n2u = n2all - qn - hn;
smask = __reduce_or_sync(0xffffffffu, (s2 > n2u && v2 > 0) ? (1u << ek) : 0u);
}
if (lane == 31) {
S->t1[32] = s1; S->t2[32] = s2;
S->n1 = s1; S->ntotal = P == 1 ? s1 + n2u + 2 * hn + 4 * qn : s1 + s2; S->nexp = nexp; S->nt = NT; S->ppad = a;
if constexpr (P == 1) { S->n2u = n2u; S->nh = hn; S->nq = qn; S->splitmask = smask; }
if constexpr (R == 128) S->pad1 = hav;
}
}
if (tid == 0) *par_s = arr_old >= gridDim.x ? 1 : 0;
__syncthreads();
}
griddep_launch();
int* const cs = p.counters + C_SET * *par_s;
if (tid == 0) { DBG(0, gtime()); DBG(DBG_PROD - 3, clock64()); }
int dbg_n = 0;
if (R == 128 ? ub_b(warp < CW) : warp < CW) {
const int cw = warp;
if constexpr (P == 1) {
if (tid == 0) DBG(DBG_SIG + 400, gtime());
if (!p.bitmaps) griddep_wait();
if (tid == 0) DBG(DBG_SIG + 401, gtime());
if (p.bitmaps && p.pdl_x) griddep_wait();
const int ppad = S->ppad;
const int q = tid;
const int jb = q >> 3, ch = q & 7;
for (int base = blockIdx.x; base < (TKS ? 0 : ppad); base += 8 * (int)gridDim.x) {
int toks[8];
uint4 vals[8];
unsigned zmask = 0u;
if (tid < 32) {
const int u = lane & 7;
const int pos = base + u * (int)gridDim.x;
int tok = -1;
bool zb = false;
if (lane < 8 && pos < ppad) {
if (p.bitmaps) {
const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
const int W = (p.M + 31) >> 5;
int e = 0;
#pragma unroll
for (int step = 16; step > 0; step >>= 1)
if (e + step < NLOC && S->offe[e + step] <= pos) e += step;
const int r = pos - S->offe[e];
if (r < pw[e * 65 + W]) {
int w = 0;
while (pw[e * 65 + w + 1] <= r) ++w;
tok = w * 32 + (int)__fns(bm[e * 64 + w], 0, r - pw[e * 65 + w] + 1);
zb = p.split && ((S->splitmask >> e) & 1u);
}
} else {
tok = p.sorted_tok[pos];
}
}
const unsigned zbits = __ballot_sync(0xffffffffu, zb);
if (lane < 8) S->gtok[lane] = tok;
if (lane == 0) S->gz = zbits & 255u;
}
named_bar_sync(1, CW * 32);
#pragma unroll
for (int u = 0; u < 8; ++u) toks[u] = S->gtok[u];
zmask = S->gz;
#pragma unroll
for (int u = 0; u < 8; ++u)
if (toks[u] >= 0) vals[u] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)toks[u] * HID + q * 8));
#pragma unroll
for (int u = 0; u < 8; ++u) {
if (toks[u] >= 0) {
const int pos = base + u * (int)gridDim.x;
*reinterpret_cast<uint4*>(p.xs + sa_row(jb, pos, (size_t)p.pcap) + ((ch ^ (pos & 7)) << 3)) = vals[u];
if ((zmask >> u) & 1u) {
float4* yz = reinterpret_cast<float4*>(p.Y + (size_t)pos * HID + q * 8);
yz[0] = make_float4(0.f, 0.f, 0.f, 0.f); yz[1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
}
if (base + 8 * (int)gridDim.x < ppad) named_bar_sync(1, CW * 32);
}
if (tid == 0) DBG(DBG_SIG + 402, gtime());
if (!TKS) __threadfence();
if (tid == 0) DBG(DBG_SIG + 403, gtime());
named_bar_sync(1, CW * 32);
if (tid == 0) { DBG(DBG_SIG + 404, gtime()); mbar_arrive(gbar); atomicAdd(cs + C_GATHER, 1); }
}
if constexpr (R == 64) {
if (p.pn) {
const float4 pg0 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2);
const float4 pg1 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2 + 1);
griddep_wait();
const int psel = __ldcg(p.ids_flag + 8);
const float4* prow = reinterpret_cast<const float4*>(p.pn_acc + (size_t)(8 + psel) * HID);
const float4 pv0 = __ldcg(prow + tid * 2), pv1 = __ldcg(prow + tid * 2 + 1);
float pss = pv0.x * pv0.x + pv0.y * pv0.y + pv0.z * pv0.z + pv0.w * pv0.w +
pv1.x * pv1.x + pv1.y * pv1.y + pv1.z * pv1.z + pv1.w * pv1.w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) pss += __shfl_xor_sync(0xffffffffu, pss, o);
if (lane == 0) scratch[cw] = pss;
named_bar_sync(1, CW * 32);
float ptot = 0.f;
#pragma unroll
for (int w = 0; w < CW; ++w) ptot += scratch[w];
const float pr = rsqrtf(ptot * (1.f / 4096.f) + 1e-5f);
__nv_bfloat162 q0 = __floats2bfloat162_rn(pv0.x * pr * pg0.x, pv0.y * pr * pg0.y);
__nv_bfloat162 q1 = __floats2bfloat162_rn(pv0.z * pr * pg0.z, pv0.w * pr * pg0.w);
__nv_bfloat162 q2 = __floats2bfloat162_rn(pv1.x * pr * pg1.x, pv1.y * pr * pg1.y);
__nv_bfloat162 q3 = __floats2bfloat162_rn(pv1.z * pr * pg1.z, pv1.w * pr * pg1.w);
uint4 qv;
qv.x = *reinterpret_cast<uint32_t*>(&q0); qv.y = *reinterpret_cast<uint32_t*>(&q1);
qv.z = *reinterpret_cast<uint32_t*>(&q2); qv.w = *reinterpret_cast<uint32_t*>(&q3);
*reinterpret_cast<uint4*>(p.pn_x + (size_t)blockIdx.x * HID + tid * 8) = qv;
fence_proxy_async_global();
named_bar_sync(1, CW * 32);
if (tid == 0) mbar_arrive(gbar);
}
}
const int wg = cw >> 2, wi = cw & 3;
const int rb = wg % NB, kp = wg / NB;
const int sg = rb * 4 + wi;
const int g = lane >> 2, t = lane & 3;
const int wgh = rb * 2 + kp, w8 = kp * 4 + wi;
const uint32_t ccoff = (uint32_t)(rb * SC8_HC + kp * 8192 + wi * 512 + lane * 16);
const uint32_t cscoff = (uint32_t)(rb * SC8_HC + 16384 + w8 * 128 + lane * 4), cshoff = (uint32_t)(rb * SC8_HC + 17408 + w8 * 32 + lane);
int st = 0;
uint32_t fph = 0;
int k1 = 0, ktile = 0;
bool hstart = false;
int kind = 0;
float pre_gsc = 0.f, pre_w0 = 0.f, pre_w1 = 0.f;
float acc[32];
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
while (true) {
if constexpr (P == 1) {
const uint32_t sb0k = smem_u32(stages), bf0k = smem_u32(full);
const uint32_t dk = opq_u32((((sb0k + (uint32_t)(NB * 4 * UNIT)) >> 4) | 0x10000u) - bf0k * (uint32_t)(STAGE_BYTES >> 7));
const uint32_t ck = opq_u32(sb0k + (uint32_t)(rb * 8192 + wi * 512 + lane * 16) - bf0k * (uint32_t)(STAGE_BYTES >> 3));
const uint32_t sk = opq2_u32(sb0k + (uint32_t)(32768 + sg * 128 + lane * 4) - bf0k * (uint32_t)(STAGE_BYTES >> 3));
const uint32_t skb = opq2_u32(sb0k + (uint32_t)(34816 + sg * 32 + lane) - bf0k * (uint32_t)(STAGE_BYTES >> 3));
while (true) {
mbar_wait(&full[st], fph);
const TileInfo ti = info[st];
if (__shfl_sync(0xffffffffu, opq3_u32((uint32_t)ti.ph), 0) == 0u) break;
const int tkend = ti.nch & 255, tk0 = (ti.nch >> 8) & 255;
const int nall = (ti.n + 7) & ~7;
const int ntl = (int)__shfl_sync(0xffffffffu, opq3_u32((uint32_t)(nall >> 3)), 0);
{
const uint32_t eslot = coop_base(COOP_OFF_L);
if (ti.ph == 1) {
if (lane == 16) eps_cp4(eslot + 64u, p.gsc1 + ti.e);
} else {
if (lane < 16) eps_cp4(eslot + (uint32_t)lane * 4u, p.normw + (ti.rt * NSUB + sg) * 16 + lane);
else if (lane == 16) eps_cp4(eslot + 64u, p.gsc2 + ti.e);
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
const int nst = tkend - tk0;
#define TLP
switch (ntl) {
case 1: tile_run<8, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 2: tile_run<16, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 3: tile_run<24, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 4: tile_run<32, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 5: tile_run<40, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 6: tile_run<48, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
case 7: tile_run<56, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
default: tile_run<64, NSTAGES, STAGE_BYTES, TKS>(acc, info, full, st, fph, (uint32_t)ti.nch, nst, ck, sk, skb, dk, lane TLP); break;
}
#undef TLP
const int tsplit = (ti.nch >> 16) & 255;
{
{
const uint32_t eslot = coop_base(COOP_OFF_L);
asm volatile("cp.async.wait_group 0;" ::: "memory");
__syncwarp();
pre_gsc = __uint_as_float(co_lds32(eslot + 64u));
if (ti.ph == 1) {
pre_w0 = 1.f; pre_w1 = 1.f;
} else {
pre_w0 = __uint_as_float(co_lds32(eslot + (uint32_t)g * 4u));
pre_w1 = __uint_as_float(co_lds32(eslot + (uint32_t)(g + 8) * 4u));
}
__syncwarp();
}
bool last = true;
long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
if constexpr (P > 1) {
if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
const int owner = (sg + ktile) & (P - 1);
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * (R == 128 ? P - 1 : P) * NTX * 32 + lane;
last = kp == owner;
if (!last) {
if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
te1 = eclk();
const int slot = R == 128 ? kp - (kp > owner ? 1 : 0) : kp;
#pragma unroll
for (int nt = 0; nt < NTX; ++nt)
if (nt < ntl) scr[(slot * NTX + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
te2 = eclk();
} else {
te1 = eclk();
if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
mbar_wait(&pbar[sg], ktile & 1);
te2 = eclk();
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
float4 a4 = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
#pragma unroll
for (int qq = 0; qq < P; ++qq) {
if (qq == kp) continue;
const float4 v = scr[((R == 128 ? qq - (qq > kp ? 1 : 0) : qq) * NTX + nt) * 32];
a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
}
acc[nt * 4 + 0] = a4.x; acc[nt * 4 + 1] = a4.y; acc[nt * 4 + 2] = a4.z; acc[nt * 4 + 3] = a4.w;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
}
}
te3 = eclk();
if (last) {
if (ti.ph == 1) {
const float gsc = pre_gsc;
const int sub = ti.rt * NSUB + sg;
const int jb = sub >> 3;
const bool zy = P == 1 && TKS && p.split && ((S->splitmask >> ti.e) & 1u);
const uint32_t hl_iob = ((((uint32_t)jb >> 2) * ((uint32_t)p.pcap >> 3) + ((uint32_t)ti.pos_base >> 3)) * 32u + (((uint32_t)jb & 3u) * 8u + ((uint32_t)ti.pos_base & 7u))) * 64u + (uint32_t)g;
__nv_bfloat16* const hl_ip0 = p.inter + (hl_iob + (uint32_t)(2 * t) * 64u + ((uint32_t)((sub & 7) ^ (2 * t)) << 3));
__nv_bfloat16* const hl_ip1 = p.inter + (hl_iob + (uint32_t)(2 * t + 1) * 64u + ((uint32_t)((sub & 7) ^ (2 * t + 1)) << 3));
const float hc1 = 0.5f * gsc * gsc, hc2 = 0.5f * gsc;
const int hl_lim = ti.n - 2 * t;
switch (ntl) {
default:
{
const float m0 = acc[28] * acc[30] * hc1, m1 = acc[29] * acc[31] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[28] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[29] * hc2), m1);
if (56 < hl_lim) {
hl_ip0[14336] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 56 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (57 < hl_lim) {
hl_ip1[14336] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 57 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 7:
{
const float m0 = acc[24] * acc[26] * hc1, m1 = acc[25] * acc[27] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[24] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[25] * hc2), m1);
if (48 < hl_lim) {
hl_ip0[12288] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 48 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (49 < hl_lim) {
hl_ip1[12288] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 49 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 6:
{
const float m0 = acc[20] * acc[22] * hc1, m1 = acc[21] * acc[23] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[20] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[21] * hc2), m1);
if (40 < hl_lim) {
hl_ip0[10240] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 40 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (41 < hl_lim) {
hl_ip1[10240] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 41 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 5:
{
const float m0 = acc[16] * acc[18] * hc1, m1 = acc[17] * acc[19] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[16] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[17] * hc2), m1);
if (32 < hl_lim) {
hl_ip0[8192] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 32 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (33 < hl_lim) {
hl_ip1[8192] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 33 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 4:
{
const float m0 = acc[12] * acc[14] * hc1, m1 = acc[13] * acc[15] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[12] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[13] * hc2), m1);
if (24 < hl_lim) {
hl_ip0[6144] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 24 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (25 < hl_lim) {
hl_ip1[6144] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 25 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 3:
{
const float m0 = acc[8] * acc[10] * hc1, m1 = acc[9] * acc[11] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[8] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[9] * hc2), m1);
if (16 < hl_lim) {
hl_ip0[4096] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 16 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (17 < hl_lim) {
hl_ip1[4096] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 17 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 2:
{
const float m0 = acc[4] * acc[6] * hc1, m1 = acc[5] * acc[7] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[4] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[5] * hc2), m1);
if (8 < hl_lim) {
hl_ip0[2048] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 8 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (9 < hl_lim) {
hl_ip1[2048] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 9 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 1:
{
const float m0 = acc[0] * acc[2] * hc1, m1 = acc[1] * acc[3] * hc1;
const float h0 = fmaf(m0, tanh_fast(acc[0] * hc2), m0);
const float h1 = fmaf(m1, tanh_fast(acc[1] * hc2), m1);
if (0 < hl_lim) {
hl_ip0[0] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)(ti.pos_base + 0 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
if (1 < hl_lim) {
hl_ip1[0] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)(ti.pos_base + 1 + 2 * t) * HID + sub * 8 + g] = 0.f;
}
}
case 0:
break;
}
te4 = eclk();
__syncwarp();
uint32_t subd = 0u;
if (lane == 0) {
__threadfence_block();
const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
if (old2 + 1 == NSUB) {
sub_cnt[k1 & 1] = 0;
subd = 1u;
}
}
if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
const int slot = k1 % RING;
if (k1 >= RING) {
const uint32_t sfa = smem_u32(&sigfree[slot]), sfp = (uint32_t)(((k1 / RING) - 1) & 1);
while (__shfl_sync(0xffffffffu, opq3_u32(mbar_try_wait(sfa, sfp) ? 1u : 0u), 0) == 0u) {}
}
if (lane == 0) {
sig_e[slot] = ti.e;
mbar_arrive(&sigbar[slot]);
}
}
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
if (P == 1 && MOE_SSQFIN && !tsplit && p.fin && p.bitmaps) {
const int hl_lim = ti.n - 2 * t;
float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + row0;
switch (ntl) {
default:
if (56 < hl_lim) {
hl_y0[56 * HID] = acc[28] * w0; hl_y0[56 * HID + 8] = acc[30] * w1;
}
if (57 < hl_lim) {
hl_y0[57 * HID] = acc[29] * w0; hl_y0[57 * HID + 8] = acc[31] * w1;
}
case 7:
if (48 < hl_lim) {
hl_y0[48 * HID] = acc[24] * w0; hl_y0[48 * HID + 8] = acc[26] * w1;
}
if (49 < hl_lim) {
hl_y0[49 * HID] = acc[25] * w0; hl_y0[49 * HID + 8] = acc[27] * w1;
}
case 6:
if (40 < hl_lim) {
hl_y0[40 * HID] = acc[20] * w0; hl_y0[40 * HID + 8] = acc[22] * w1;
}
if (41 < hl_lim) {
hl_y0[41 * HID] = acc[21] * w0; hl_y0[41 * HID + 8] = acc[23] * w1;
}
case 5:
if (32 < hl_lim) {
hl_y0[32 * HID] = acc[16] * w0; hl_y0[32 * HID + 8] = acc[18] * w1;
}
if (33 < hl_lim) {
hl_y0[33 * HID] = acc[17] * w0; hl_y0[33 * HID + 8] = acc[19] * w1;
}
case 4:
if (24 < hl_lim) {
hl_y0[24 * HID] = acc[12] * w0; hl_y0[24 * HID + 8] = acc[14] * w1;
}
if (25 < hl_lim) {
hl_y0[25 * HID] = acc[13] * w0; hl_y0[25 * HID + 8] = acc[15] * w1;
}
case 3:
if (16 < hl_lim) {
hl_y0[16 * HID] = acc[8] * w0; hl_y0[16 * HID + 8] = acc[10] * w1;
}
if (17 < hl_lim) {
hl_y0[17 * HID] = acc[9] * w0; hl_y0[17 * HID + 8] = acc[11] * w1;
}
case 2:
if (8 < hl_lim) {
hl_y0[8 * HID] = acc[4] * w0; hl_y0[8 * HID + 8] = acc[6] * w1;
}
if (9 < hl_lim) {
hl_y0[9 * HID] = acc[5] * w0; hl_y0[9 * HID + 8] = acc[7] * w1;
}
case 1:
if (0 < hl_lim) {
hl_y0[0 * HID] = acc[0] * w0; hl_y0[0 * HID + 8] = acc[2] * w1;
}
if (1 < hl_lim) {
hl_y0[1 * HID] = acc[1] * w0; hl_y0[1 * HID + 8] = acc[3] * w1;
}
case 0:
break;
}
} else if (P == 1 && tsplit) {
const int hl_lim = ti.n - 2 * t;
float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + row0;
switch (ntl) {
default:
if (56 < hl_lim) {
atomicAdd(hl_y0 + 56 * HID, acc[28] * w0); atomicAdd(hl_y0 + 56 * HID + 8, acc[30] * w1);
}
if (57 < hl_lim) {
atomicAdd(hl_y0 + 57 * HID, acc[29] * w0); atomicAdd(hl_y0 + 57 * HID + 8, acc[31] * w1);
}
case 7:
if (48 < hl_lim) {
atomicAdd(hl_y0 + 48 * HID, acc[24] * w0); atomicAdd(hl_y0 + 48 * HID + 8, acc[26] * w1);
}
if (49 < hl_lim) {
atomicAdd(hl_y0 + 49 * HID, acc[25] * w0); atomicAdd(hl_y0 + 49 * HID + 8, acc[27] * w1);
}
case 6:
if (40 < hl_lim) {
atomicAdd(hl_y0 + 40 * HID, acc[20] * w0); atomicAdd(hl_y0 + 40 * HID + 8, acc[22] * w1);
}
if (41 < hl_lim) {
atomicAdd(hl_y0 + 41 * HID, acc[21] * w0); atomicAdd(hl_y0 + 41 * HID + 8, acc[23] * w1);
}
case 5:
if (32 < hl_lim) {
atomicAdd(hl_y0 + 32 * HID, acc[16] * w0); atomicAdd(hl_y0 + 32 * HID + 8, acc[18] * w1);
}
if (33 < hl_lim) {
atomicAdd(hl_y0 + 33 * HID, acc[17] * w0); atomicAdd(hl_y0 + 33 * HID + 8, acc[19] * w1);
}
case 4:
if (24 < hl_lim) {
atomicAdd(hl_y0 + 24 * HID, acc[12] * w0); atomicAdd(hl_y0 + 24 * HID + 8, acc[14] * w1);
}
if (25 < hl_lim) {
atomicAdd(hl_y0 + 25 * HID, acc[13] * w0); atomicAdd(hl_y0 + 25 * HID + 8, acc[15] * w1);
}
case 3:
if (16 < hl_lim) {
atomicAdd(hl_y0 + 16 * HID, acc[8] * w0); atomicAdd(hl_y0 + 16 * HID + 8, acc[10] * w1);
}
if (17 < hl_lim) {
atomicAdd(hl_y0 + 17 * HID, acc[9] * w0); atomicAdd(hl_y0 + 17 * HID + 8, acc[11] * w1);
}
case 2:
if (8 < hl_lim) {
atomicAdd(hl_y0 + 8 * HID, acc[4] * w0); atomicAdd(hl_y0 + 8 * HID + 8, acc[6] * w1);
}
if (9 < hl_lim) {
atomicAdd(hl_y0 + 9 * HID, acc[5] * w0); atomicAdd(hl_y0 + 9 * HID + 8, acc[7] * w1);
}
case 1:
if (0 < hl_lim) {
atomicAdd(hl_y0 + 0 * HID, acc[0] * w0); atomicAdd(hl_y0 + 0 * HID + 8, acc[2] * w1);
}
if (1 < hl_lim) {
atomicAdd(hl_y0 + 1 * HID, acc[1] * w0); atomicAdd(hl_y0 + 1 * HID + 8, acc[3] * w1);
}
case 0:
break;
}
} else
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float y00 = acc[nt * 4 + 0] * w0, y01 = acc[nt * 4 + 1] * w0;
const float y10 = acc[nt * 4 + 2] * w1, y11 = acc[nt * 4 + 3] * w1;
float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
if (c0 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
yr[row0] = y00; yr[row0 + 8] = y10;
if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0, s0);
}
if (c0 + 1 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
yr[row0] = y01; yr[row0 + 8] = y11;
if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0 + 1, s1);
}
}
}
}
}
if (cw == 0 && lane == 0 && ktile < 500) {
DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
DBG(DBG_EPI + 8 * ktile + 6, te4);
}
if (ti.ph == 1) ++k1;
++ktile;
}
}
} else {
if constexpr (R == 128) {
while (true) {
const long long tc0 = gtime();
mbar_wait(&full[st], fph);
const long long tc1 = gtime();
const TileInfo ti = info[st];
if (ti.ph == 0) break;
if (ti.KC >> 16) { kind = RINGB > 0 ? ti.KC >> 16 : 1; break; }
const int nst = ti.nch;
const int KC = ti.KC, G = KC / 64, Gw = G / P;
const int ntl = ((ti.n + 7) & ~7) >> 3;
const uint32_t uoff = (uint32_t)((rb * G + kp * Gw) * UNIT);
const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
const uint32_t aoff = (uint32_t)(NB * G * UNIT + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128);
if (ti.ph == 1) {
pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
}
#define TRP
(void)tc0; (void)tc1;
const uint32_t kscoff = uoff + (uint32_t)(wi * UNIT + 2048 + lane * 8);
const uint32_t kaoff = (uint32_t)(NB * G * UNIT + g * (2 * KC + 16) + t * 32 + kp * Gw * 128);
(void)scoff; (void)aoff;
(void)coff; (void)kscoff;
if (ntl == 1) tile_run_c8<1, 4, 1040, NSTAGES, ZI>(acc, stages, full, empty, st, fph, nst, 8, ccoff, cscoff, cshoff, kaoff, lane TRP, soff, info);
else tile_run_c8<2, 2, 1040, NSTAGES, ZI>(acc, stages, full, empty, st, fph, nst, 8, ccoff, cscoff, cshoff, kaoff, lane TRP, soff, info);
#undef TRP
const long long tc2 = gtime();
{
long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
const int owner = (sg + ktile) & 1;
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * NTX * 32 + lane;
const bool last = ub_b(kp == owner);
if (!last) {
if (ktile > 0) mbar_wait_ub(&scrfree[sg], (ktile - 1) & 1);
te1 = eclk();
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
if (nt < ntl) scr[nt * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
te2 = eclk();
} else {
te1 = eclk();
if (ktile > 0) mbar_wait_ub(&scrfree[sg], (ktile - 1) & 1);
mbar_wait_ub(&pbar[sg], ktile & 1);
te2 = eclk();
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
if (nt < ntl) {
const float4 v = scr[nt * 32];
acc[nt * 4 + 0] += v.x; acc[nt * 4 + 1] += v.y; acc[nt * 4 + 2] += v.z; acc[nt * 4 + 3] += v.w;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
te3 = eclk();
if (ti.ph == 1) {
const float gsc = pre_gsc;
const int sub = ti.rt * NSUB + sg;
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
const size_t ib = (size_t)ti.pos_base * IKB_ROW + (size_t)((sub * 8 + g) >> 9) * ti.n * 520 + ((sub * 8 + g) & 511);
if (c0 < ti.n) p.inter[ib + (size_t)c0 * 520] = __float2bfloat16(h0);
if (c0 + 1 < ti.n) p.inter[ib + (size_t)(c0 + 1) * 520] = __float2bfloat16(h1);
}
}
te4 = eclk();
__syncwarp();
uint32_t subd = 0u;
if (lane == 0) {
__threadfence_block();
const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
if (old2 + 1 == NSUB) {
sub_cnt[k1 & 1] = 0;
subd = 1u;
}
}
if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
const int slot = k1 % RING;
if (k1 >= RING) mbar_wait_ub(&sigfree[slot], ((k1 / RING) - 1) & 1);
if (lane == 0) {
sig_e[slot] = ti.e;
mbar_arrive(&sigbar[slot]);
}
}
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
const bool hl_od = (g & 1) != 0;
const int hl_lim = ti.n - 2 * t;
float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + (row0);
float* const hl_q0 = p.ssq + ti.pos_base + 2 * t;
switch (ntl) {
default:
{
const float y00 = acc[4] * w0, y01 = acc[5] * w0;
const float y10 = acc[6] * w1, y11 = acc[7] * w1;
const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
if (8 < hl_lim) {
hl_y0[32768] = y00; hl_y0[32776] = y10;
}
if (9 < hl_lim) {
hl_y0[36864] = y01; hl_y0[36872] = y11;
}
if (g < 2 && 8 + g < hl_lim) atomicAdd(hl_q0 + 8 + g, hl_s);
}
case 1:
{
const float y00 = acc[0] * w0, y01 = acc[1] * w0;
const float y10 = acc[2] * w1, y11 = acc[3] * w1;
const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
if (0 < hl_lim) {
hl_y0[0] = y00; hl_y0[8] = y10;
}
if (1 < hl_lim) {
hl_y0[4096] = y01; hl_y0[4104] = y11;
}
if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
}
case 0:
break;
}
}
}
if (cw == 0 && lane == 0 && ktile < 500) {
DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
DBG(DBG_EPI + 8 * ktile + 6, te4);
}
if (ti.ph == 1) ++k1;
++ktile;
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
}
(void)tc2;
}
} else {
if constexpr (R == 64) {
constexpr bool DEFER = false;
constexpr bool DEFER1 = true;
float dac[8];
#pragma unroll
for (int i = 0; i < 8; ++i) dac[i] = 0.f;
int dpk = 0, dpos = 0;
float ds0 = 0.f, ds1 = 0.f;
auto owner_fin = [&](float (&a)[8], int kt, int k1v, int ph, int e, int n, int pos_base, int rt, float s0, float s1) {
long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
const int ntl = (n + 7) >> 3;
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * P * NTL * 32 + lane;
if (kt > 0) mbar_wait(&scrfree[sg], (kt - 1) & 1);
te1 = eclk();
mbar_wait(&pbar[sg], kt & 1);
te2 = eclk();
#pragma unroll
for (int nt = 0; nt < NTL; ++nt) {
if (nt < ntl) {
float4 a4 = make_float4(a[nt * 4 + 0], a[nt * 4 + 1], a[nt * 4 + 2], a[nt * 4 + 3]);
#pragma unroll
for (int qq = 0; qq < P; ++qq) {
if (qq == kp) continue;
const float4 v = scr[(qq * NTL + nt) * 32];
a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
}
a[nt * 4 + 0] = a4.x; a[nt * 4 + 1] = a4.y; a[nt * 4 + 2] = a4.z; a[nt * 4 + 3] = a4.w;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
te3 = eclk();
if (ph == 1) {
const int sub = rt * NSUB + sg;
#pragma unroll
for (int nt = 0; nt < NTL; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float gt0 = a[nt * 4 + 0] * s0, gt1 = a[nt * 4 + 1] * s0;
const float u0 = a[nt * 4 + 2] * s0, u1 = a[nt * 4 + 3] * s0;
const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
if (c0 < n) p.inter[(size_t)(pos_base + c0) * HID + r6kp(sub * 8 + g)] = __float2bfloat16(h0);
if (c0 + 1 < n) p.inter[(size_t)(pos_base + c0 + 1) * HID + r6kp(sub * 8 + g)] = __float2bfloat16(h1);
}
}
te4 = eclk();
__syncwarp();
if (lane == 0) {
__threadfence_block();
const int old2 = atomicAdd(&sub_cnt[k1v & 1], 1);
if (old2 + 1 == NSUB) {
sub_cnt[k1v & 1] = 0;
const int slot = k1v % RING;
if (k1v >= RING) mbar_wait(&sigfree[slot], ((k1v / RING) - 1) & 1);
sig_e[slot] = e | ((rt >> 5) << 8);
mbar_arrive(&sigbar[slot]);
}
}
} else {
const int row0 = (rt * NSUB + sg) * 16 + g;
#pragma unroll
for (int nt = 0; nt < NTL; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float y00 = a[nt * 4 + 0] * s0, y01 = a[nt * 4 + 1] * s0;
const float y10 = a[nt * 4 + 2] * s1, y11 = a[nt * 4 + 3] * s1;
float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
q0 += __shfl_xor_sync(0xffffffffu, q0, 4);
q1 += __shfl_xor_sync(0xffffffffu, q1, 4);
q0 += __shfl_xor_sync(0xffffffffu, q0, 8);
q1 += __shfl_xor_sync(0xffffffffu, q1, 8);
q0 += __shfl_xor_sync(0xffffffffu, q0, 16);
q1 += __shfl_xor_sync(0xffffffffu, q1, 16);
if (c0 < n) {
float* yr = p.Y + (size_t)(pos_base + c0) * HID;
yr[row0] = y00; yr[row0 + 8] = y10;
if (g == 0) atomicAdd(p.ssq + pos_base + c0, q0);
}
if (c0 + 1 < n) {
float* yr = p.Y + (size_t)(pos_base + c0 + 1) * HID;
yr[row0] = y01; yr[row0 + 8] = y11;
if (g == 0) atomicAdd(p.ssq + pos_base + c0 + 1, q1);
}
}
}
}
if (cw == 0 && lane == 0 && kt < 500) {
DBG(DBG_EPI + 8 * kt + 0, te0); DBG(DBG_EPI + 8 * kt + 1, te1); DBG(DBG_EPI + 8 * kt + 2, te2);
DBG(DBG_EPI + 8 * kt + 3, te3); DBG(DBG_EPI + 8 * kt + 4, eclk()); DBG(DBG_EPI + 8 * kt + 5, (ph << 4) | 1);
DBG(DBG_EPI + 8 * kt + 6, te4);
}
};
auto flush = [&]() {
if (dpk) {
owner_fin(dac, ktile - 1, k1 - ((dpk & 3) == 1 ? 1 : 0), dpk & 3, dpk >> 16, (dpk >> 2) & 63, dpos, (dpk >> 8) & 255, ds0, ds1);
dpk = 0;
}
};
while (true) {
const long long tc0 = gtime();
if constexpr (DEFER) {
if (dpk && ((!DEFER1 && (dpk & 3) == 1) || !mbar_test_wait(smem_u32(&full[st]), fph))) flush();
}
mbar_wait(&full[st], fph);
const long long tc1 = gtime();
const TileInfo ti = info[st];
if (ti.ph == 0) break;
const int nst = ti.nch;
const int KC = ti.KC, G = KC / 64, Gw = G / P;
const int ntl = ((ti.n + 7) & ~7) >> 3;
const uint32_t uoff = (uint32_t)((rb * G + kp * Gw) * UNIT);
const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
const uint32_t aoff = (uint32_t)(NB * G * UNIT + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128);
if (ti.ph == 1) {
pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
}
#define TRP
(void)tc0; (void)tc1;
if constexpr (DEFER) {
if (ntl == 1) tile_run_r<1, 4, 4, 2064, NSTAGES, STAGE_BYTES>(acc, stages, full, empty, st, fph, nst, coff, scoff, aoff, p.m16, lane TRP, nullptr, flush);
else tile_run_r<2, 2, 2, 1040, NSTAGES, STAGE_BYTES>(acc, stages, full, empty, st, fph, nst, coff, scoff, aoff, p.m16, lane TRP, nullptr, flush);
} else {
static_assert(MOE_MID_MIN <= 8, "kqs: 64-row tiles hold <= 7 tokens (ntl == 1)");
const uint32_t kscoff = uoff + (uint32_t)(wi * UNIT + 2048 + lane * 8);
const uint32_t kaoff = (uint32_t)(NB * G * UNIT + g * (2 * KC + 16) + t * 32 + kp * Gw * 128);
(void)scoff;
if (ti.ph == 2) tile_run_r<1, 4, 4, 2064, NSTAGES, STAGE_BYTES, 0, TrNoop, true, true>(acc, stages, full, empty, st, fph, nst, coff, kscoff, aoff, p.m16, lane TRP);
else tile_run_r_kp2<1, 4, 4, 2064, NSTAGES, STAGE_BYTES, 0, TrNoop, true>(acc, stages, full, empty, st, fph, nst, coff, kscoff, kaoff, p.m16, lane TRP);
}
#undef TRP
const long long tc2 = gtime();
{
if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
const int owner = (sg + ktile) & (P - 1);
const float s0 = ti.ph == 1 ? pre_gsc : pre_w0 * pre_gsc, s1 = pre_w1 * pre_gsc;
if (kp != owner) {
long long te0 = eclk();
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * P * NTL * 32 + lane;
if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
long long te1 = eclk();
#pragma unroll
for (int nt = 0; nt < NTL; ++nt)
if (nt < ntl) scr[(kp * NTL + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
if (cw == 0 && lane == 0 && ktile < 500) {
DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, eclk());
DBG(DBG_EPI + 8 * ktile + 3, eclk()); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | 0);
DBG(DBG_EPI + 8 * ktile + 6, 0);
}
} else if constexpr (DEFER) {
#pragma unroll
for (int i = 0; i < 8; ++i) dac[i] = acc[i];
dpk = ti.ph | (ti.n << 2) | (ti.rt << 8) | (ti.e << 16);
dpos = ti.pos_base; ds0 = s0; ds1 = s1;
} else {
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = acc[i];
owner_fin(a, ktile, k1, ti.ph, ti.e, ti.n, ti.pos_base, ti.rt, s0, s1);
}
if (ti.ph == 1) ++k1;
++ktile;
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
}
(void)tc2;
}
if constexpr (DEFER) flush();
} else {
while (true) {
const long long tc0 = gtime();
mbar_wait(&full[st], fph);
const long long tc1 = gtime();
const TileInfo ti = info[st];
if (ti.ph == 0) break;
if (R == 128 && (ti.KC >> 16)) { kind = RINGB > 0 ? ti.KC >> 16 : 1; break; }
const int tkend = (P == 1 || (R == 128 && RINGB > 0)) ? ti.nch & 255 : ti.nch, tk0 = P == 1 ? (ti.nch >> 8) & 255 : 0, tsplit = P == 1 ? ti.nch >> 16 : 0;
const int KC = ti.KC, G = KC / 64, Gw = G / P;
const int nall = (ti.n + 7) & ~7;
const int ntl = nall >> 3;
const uint8_t* stg = stages + (RINGB > 0 ? soff[2 * st] : st * STAGE_BYTES);
const uint8_t* unit0 = stg + (rb * G + kp * Gw) * UNIT;
const uint8_t* cbase = unit0 + wi * 512 + lane * 16;
const uint8_t* scbase = unit0 + 2048 + wi * 64 + g * 8;
const uint64_t desc0 = make_desc(smem_u32(stg + NB * G * UNIT + kp * Gw * nall * 128));
if (ti.c == tk0) {
if (ti.ph == 1) {
pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
}
}
const int sf = ti.c == tk0 ? 0 : 1;
if constexpr (P > 1) {
const int pitch = 2 * KC + 16;
const uint32_t a0b = smem_u32(stg + NB * G * UNIT) + (lane & 7) * pitch + (lane >> 3) * 16 + kp * Gw * 128;
if constexpr (R == 128) {
if (ntl == 1) mma_stage_r<1, 4, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
else mma_stage_r<2, 2, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
} else {
if (ntl == 1) mma_stage_r<1, 4, 4, 2064>(acc, cbase, scbase, a0b, p.m16);
else mma_stage_r<2, 2, 2, 1040>(acc, cbase, scbase, a0b, p.m16);
}
(void)sf; (void)desc0;
} else {
switch (ntl) {
case 1: wg_stage<8, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 2: wg_stage<16, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 3: wg_stage<24, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 4: wg_stage<32, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 5: wg_stage<40, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 6: wg_stage<48, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
case 7: wg_stage<56, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
default: wg_stage<64, 4>(acc, cbase, scbase, desc0, sf, p.m16); break;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&empty[st]);
const long long tc2 = gtime();
if (ti.c == tkend - 1) {
bool last = true;
long long te0 = eclk(), te1 = te0, te2 = te0, te3 = te0, te4 = 0;
if constexpr (P > 1) {
if (ntl == 1) fold_acc<1, 4>(acc); else fold_acc<2, 2>(acc);
const int owner = (sg + ktile) & (P - 1);
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * (R == 128 ? P - 1 : P) * NTX * 32 + lane;
last = kp == owner;
if (!last) {
if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
te1 = eclk();
const int slot = R == 128 ? kp - (kp > owner ? 1 : 0) : kp;
#pragma unroll
for (int nt = 0; nt < NTX; ++nt)
if (nt < ntl) scr[(slot * NTX + nt) * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
te2 = eclk();
} else {
te1 = eclk();
if (ktile > 0) mbar_wait(&scrfree[sg], (ktile - 1) & 1);
mbar_wait(&pbar[sg], ktile & 1);
te2 = eclk();
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
float4 a4 = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
#pragma unroll
for (int qq = 0; qq < P; ++qq) {
if (qq == kp) continue;
const float4 v = scr[((R == 128 ? qq - (qq > kp ? 1 : 0) : qq) * NTX + nt) * 32];
a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
}
acc[nt * 4 + 0] = a4.x; acc[nt * 4 + 1] = a4.y; acc[nt * 4 + 2] = a4.z; acc[nt * 4 + 3] = a4.w;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
}
}
te3 = eclk();
if (last) {
if (ti.ph == 1) {
const float gsc = pre_gsc;
const int sub = ti.rt * NSUB + sg;
const int jb = sub >> 3;
const bool zy = P == 1 && TKS && p.split && ((S->splitmask >> ti.e) & 1u);
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
if (c0 < ti.n) {
const int pos = ti.pos_base + c0;
const size_t o = P > 1 ? (size_t)pos * HID + sub * 8 + g
: sa_row(jb, pos, (size_t)p.pcap) + (((sub & 7) ^ (pos & 7)) << 3) + g;
p.inter[o] = __float2bfloat16(h0);
if (zy) p.Y[(size_t)pos * HID + sub * 8 + g] = 0.f;
}
if (c0 + 1 < ti.n) {
const int pos = ti.pos_base + c0 + 1;
const size_t o = P > 1 ? (size_t)pos * HID + sub * 8 + g
: sa_row(jb, pos, (size_t)p.pcap) + (((sub & 7) ^ (pos & 7)) << 3) + g;
p.inter[o] = __float2bfloat16(h1);
if (zy) p.Y[(size_t)pos * HID + sub * 8 + g] = 0.f;
}
}
}
te4 = eclk();
__syncwarp();
if (lane == 0) {
__threadfence_block();
const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
if (old2 + 1 == NSUB) {
sub_cnt[k1 & 1] = 0;
const int slot = k1 % RING;
if (k1 >= RING) mbar_wait(&sigfree[slot], ((k1 / RING) - 1) & 1);
sig_e[slot] = ti.e;
mbar_arrive(&sigbar[slot]);
}
}
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
if (P == 1 && MOE_SSQFIN && !tsplit && p.fin && p.bitmaps) {
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
if (c0 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
yr[row0] = acc[nt * 4 + 0] * w0; yr[row0 + 8] = acc[nt * 4 + 2] * w1;
}
if (c0 + 1 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
yr[row0] = acc[nt * 4 + 1] * w0; yr[row0 + 8] = acc[nt * 4 + 3] * w1;
}
}
}
} else if (P == 1 && tsplit) {
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
if (c0 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
atomicAdd(yr + row0, acc[nt * 4 + 0] * w0); atomicAdd(yr + row0 + 8, acc[nt * 4 + 2] * w1);
}
if (c0 + 1 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
atomicAdd(yr + row0, acc[nt * 4 + 1] * w0); atomicAdd(yr + row0 + 8, acc[nt * 4 + 3] * w1);
}
}
}
} else
#pragma unroll
for (int nt = 0; nt < NTX; ++nt) {
if (nt < ntl) {
const int c0 = nt * 8 + 2 * t;
const float y00 = acc[nt * 4 + 0] * w0, y01 = acc[nt * 4 + 1] * w0;
const float y10 = acc[nt * 4 + 2] * w1, y11 = acc[nt * 4 + 3] * w1;
float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
if (c0 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0) * HID;
yr[row0] = y00; yr[row0 + 8] = y10;
if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0, s0);
}
if (c0 + 1 < ti.n) {
float* yr = p.Y + (size_t)(ti.pos_base + c0 + 1) * HID;
yr[row0] = y01; yr[row0 + 8] = y11;
if (g == 0) atomicAdd(p.ssq + ti.pos_base + c0 + 1, s1);
}
}
}
}
}
if (cw == 0 && lane == 0 && ktile < 500) {
DBG(DBG_EPI + 8 * ktile + 0, te0); DBG(DBG_EPI + 8 * ktile + 1, te1); DBG(DBG_EPI + 8 * ktile + 2, te2);
DBG(DBG_EPI + 8 * ktile + 3, te3); DBG(DBG_EPI + 8 * ktile + 4, eclk()); DBG(DBG_EPI + 8 * ktile + 5, (ti.ph << 4) | (last ? 1 : 0));
DBG(DBG_EPI + 8 * ktile + 6, te4);
}
if (ti.ph == 1) ++k1;
++ktile;
if constexpr (P > 1) {
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
}
}
if (cw == 0 && lane == 0 && dbg_n < 2000) {
DBG(2 + 4 * dbg_n + 0, tc0); DBG(2 + 4 * dbg_n + 1, tc1); DBG(2 + 4 * dbg_n + 2, tc2);
DBG(2 + 4 * dbg_n + 3, (ti.ph << 28) | (ti.c << 20) | (ti.nch << 12) | (gtime() - tc2 > 0 ? min((long long)4095, (gtime() - tc2) / 16) : 0));
++dbg_n;
}
if (++st == NSTAGES) { st = 0; fph ^= 1; }
}
}
}
}
if constexpr (RINGB > 0) {
if (kind == 2) {
while (true) {
mbar_wait(&full[st], fph);
const TileInfo ti = info[st];
if (ti.ph == 0) { kind = 3; break; }
if ((ti.KC >> 16) != 2) { kind = ti.KC >> 16; break; }
const int KC = ti.KC & 0xFFFF, G = KC / 64, Gw = G / P;
const int ntl = ((ti.n + 7) & ~7) >> 3;
const uint32_t ccw = ti.c < 8 ? 0x7C007C00u : (((uint32_t)ti.nch >> 26) << 9) * 0x10001u;
const uint8_t* stg = stages + soff[2 * st];
const uint8_t* unit0 = stg + (rb * G + kp * Gw) * UNIT;
const uint8_t* cbase = unit0 + wi * 512 + lane * 16;
const uint8_t* scbase = unit0 + 2048 + wi * 64 + g * 8;
if (ti.c == 0) {
if (ti.ph == 1) {
pre_gsc = __ldg(p.gsc1 + ti.e); pre_w0 = 1.f; pre_w1 = 1.f;
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
}
}
const uint32_t a0b = smem_u32(stg + NB * G * UNIT) + (lane & 7) * (2 * KC + 16) + (lane >> 3) * 16 + kp * Gw * 128;
if constexpr (true) mma_stage_wc_v<ZI, 4, 1040>(acc, smem_u32(stg) + ccoff, smem_u32(stg) + cscoff, smem_u32(stg) + cshoff, smem_u32(stg + NB * G * UNIT) + g * (2 * KC + 16) + t * 32 + kp * Gw * 128, ccw);
else
mma_stage_w<4, 4, 1040>(acc, cbase, scbase, a0b, p.m16);
__syncwarp();
if (lane == 0) mbar_arrive(&empty[st]);
if (ti.c == (ti.nch & 255) - 1) {
const int kt = ktile;
float4* scr = reinterpret_cast<float4*>(scratch) + (size_t)sg * NTX * 32 + lane;
const bool own1 = ub_b(kp == ((sg + kt) & 1));
if (kt > 0) mbar_wait_ub(&scrfree[sg], (kt - 1) & 1);
if (own1) {
mbar_wait_ub(&pbar[sg], kt & 1);
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
const float4 v = scr[nt * 32];
acc[nt * 4 + 0] += v.x; acc[nt * 4 + 1] += v.y; acc[nt * 4 + 2] += v.z; acc[nt * 4 + 3] += v.w;
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
if (nt < ntl - 2) scr[nt * 32] = make_float4(acc[8 + nt * 4 + 0], acc[8 + nt * 4 + 1], acc[8 + nt * 4 + 2], acc[8 + nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
} else {
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
scr[nt * 32] = make_float4(acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3]);
mbar_arrive(&pbar[sg]);
mbar_wait_ub(&scrfree[sg], kt & 1);
mbar_wait_ub(&pbar[sg], (kt + 1) & 1);
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
if (nt < ntl - 2) {
const float4 v = scr[nt * 32];
acc[8 + nt * 4 + 0] += v.x; acc[8 + nt * 4 + 1] += v.y; acc[8 + nt * 4 + 2] += v.z; acc[8 + nt * 4 + 3] += v.w;
}
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree[sg]);
#pragma unroll
for (int r = 0; r < 8; ++r) acc[r] = acc[r + 8];
}
const int nr = own1 ? 16 : ti.n - 16, ntr = own1 ? 2 : ntl - 2;
const int pb = ti.pos_base + (own1 ? 0 : 16);
if (ti.ph == 1) {
const float gsc = pre_gsc;
const int sub = ti.rt * NSUB + sg;
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
if (nt < ntr) {
const int c0 = nt * 8 + 2 * t;
const float gt0 = acc[nt * 4 + 0] * gsc, gt1 = acc[nt * 4 + 1] * gsc;
const float u0 = acc[nt * 4 + 2] * gsc, u1 = acc[nt * 4 + 3] * gsc;
const float h0 = gt0 / (1.f + __expf(-gt0)) * u0;
const float h1 = gt1 / (1.f + __expf(-gt1)) * u1;
const size_t ib = (size_t)ti.pos_base * IKB_ROW + (size_t)((sub * 8 + g) >> 9) * ti.n * 520
+ ((sub * 8 + g) & 511) + (size_t)(pb - ti.pos_base) * 520;
if (c0 < nr) p.inter[ib + (size_t)c0 * 520] = __float2bfloat16(h0);
if (c0 + 1 < nr) p.inter[ib + (size_t)(c0 + 1) * 520] = __float2bfloat16(h1);
}
}
__syncwarp();
uint32_t subd = 0u;
if (lane == 0) {
__threadfence_block();
const int old2 = atomicAdd(&sub_cnt[k1 & 1], 1);
if (old2 + 1 == 2 * NSUB) {
sub_cnt[k1 & 1] = 0;
subd = 1u;
}
}
if (__shfl_sync(0xffffffffu, opq3_u32(subd), 0) != 0u) {
const int slot = k1 % RING;
if (k1 >= RING) mbar_wait_ub(&sigfree[slot], ((k1 / RING) - 1) & 1);
if (lane == 0) {
sig_e[slot] = ti.e;
mbar_arrive(&sigbar[slot]);
}
}
} else {
const int row0 = (ti.rt * NSUB + sg) * 16 + g;
const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
const bool hl_od = (g & 1) != 0;
const int hl_lim = nr - 2 * t;
float* const hl_y0 = p.Y + (size_t)(pb + 2 * t) * HID + (row0);
float* const hl_q0 = p.ssq + pb + 2 * t;
switch ((int)__shfl_sync(0xffffffffu, opq3_u32((uint32_t)ntr), 0)) {
default:
{
const float y00 = acc[4] * w0, y01 = acc[5] * w0;
const float y10 = acc[6] * w1, y11 = acc[7] * w1;
const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
if (8 < hl_lim) {
hl_y0[32768] = y00; hl_y0[32776] = y10;
}
if (9 < hl_lim) {
hl_y0[36864] = y01; hl_y0[36872] = y11;
}
if (g < 2 && 8 + g < hl_lim) atomicAdd(hl_q0 + 8 + g, hl_s);
}
case 1:
{
const float y00 = acc[0] * w0, y01 = acc[1] * w0;
const float y10 = acc[2] * w1, y11 = acc[3] * w1;
const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
if (0 < hl_lim) {
hl_y0[0] = y00; hl_y0[8] = y10;
}
if (1 < hl_lim) {
hl_y0[4096] = y01; hl_y0[4104] = y11;
}
if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
}
case 0:
break;
}
}
if (ti.ph == 1) ++k1;
ktile += 2;
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
}
if (++st == NSTAGES) { st = 0; fph ^= 1; }
}
if (kind == 0) continue;
}
}
break;
}
hstart = kind == 1;
if constexpr (R == 128) {
bool waited = hstart;
int khalf = 0;
while (hstart) {
const long long tc0 = gtime();
if (!waited) mbar_wait(&full[st], fph);
waited = false;
const long long tc1 = gtime();
const TileInfo ti = info[st];
if (ti.ph == 0) break;
const int KC = ti.KC & 0xFFFF;
const int G = KC / 64, Gw = G >> 2;
const uint32_t uoff = (uint32_t)(wgh * Gw * UNIT);
const uint32_t coff = uoff + (uint32_t)(wi * 512 + lane * 16);
const uint32_t scoff = uoff + (uint32_t)(2048 + wi * 64 + g * 8);
const uint32_t aoff = (uint32_t)(G * UNIT + (wgh >> 1) * ti.n * 1040 + (lane & 7) * 1040 + (lane >> 3) * 16 + (wgh & 1) * Gw * 128);
{
const int row0 = (ti.rt * 4 + wi) * 16 + g;
pre_gsc = __ldg(p.gsc2 + ti.e); pre_w0 = __ldg(p.normw + row0); pre_w1 = __ldg(p.normw + row0 + 8);
}
#define TRP
(void)tc0; (void)tc1;
(void)scoff; (void)aoff;
(void)coff;
tile_run_c8<1, 4, 2064, NSTAGES, ZI>(acc, stages, full, empty, st, fph, ti.nch, 4, ccoff, cscoff, cshoff, (uint32_t)(G * UNIT + (wgh >> 1) * ti.n * 1040 + g * 1040 + t * 32 + (wgh & 1) * Gw * 128), lane TRP, soff, info);
#undef TRP
{
fold_acc<1, 4>(acc);
const int howner = (wi + khalf) & 3;
float4* hscr = reinterpret_cast<float4*>(scratch_h) + (size_t)wi * 3 * 32 + lane;
if (ub_b(wgh != howner)) {
if (khalf > 0) mbar_wait_ub(&scrfree_h[wi], (khalf - 1) & 1);
hscr[(wgh - (wgh > howner ? 1 : 0)) * 32] = make_float4(acc[0], acc[1], acc[2], acc[3]);
mbar_arrive(&pbar_h[wi]);
} else {
if (khalf > 0) mbar_wait(&scrfree_h[wi], (khalf - 1) & 1);
mbar_wait(&pbar_h[wi], khalf & 1);
float4 a4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
#pragma unroll
for (int qq = 0; qq < 4; ++qq) {
if (qq == wgh) continue;
const float4 v = hscr[(qq - (qq > wgh ? 1 : 0)) * 32];
a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
}
__syncwarp();
if (lane == 0) mbar_arrive(&scrfree_h[wi]);
const int row0 = (ti.rt * 4 + wi) * 16 + g;
const float w0 = pre_w0 * pre_gsc, w1 = pre_w1 * pre_gsc;
{
const bool hl_od = (g & 1) != 0;
const int hl_lim = ti.n - 2 * t;
float* const hl_y0 = p.Y + (size_t)(ti.pos_base + 2 * t) * HID + (row0);
float* const hl_q0 = p.ssq + ti.pos_base + 2 * t;
const float y00 = a4.x * w0, y01 = a4.y * w0;
const float y10 = a4.z * w1, y11 = a4.w * w1;
const float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
float hl_s = (hl_od ? s1 : s0) + __shfl_xor_sync(0xffffffffu, hl_od ? s0 : s1, 4);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 8);
hl_s += __shfl_xor_sync(0xffffffffu, hl_s, 16);
if (0 < hl_lim) {
hl_y0[0] = y00; hl_y0[8] = y10;
}
if (1 < hl_lim) {
hl_y0[4096] = y01; hl_y0[4104] = y11;
}
if (g < 2 && 0 + g < hl_lim) atomicAdd(hl_q0 + 0 + g, hl_s);
}
}
++khalf;
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
}
}
}
if (cw == 0 && lane == 0) {
const int slot = k1 % RING;
if (k1 >= RING) mbar_wait(&sigfree[slot], ((k1 / RING) - 1) & 1);
sig_e[slot] = -1;
mbar_arrive(&sigbar[slot]);
}
if (p.fin) {
int pf_pos = -1;
float pf_w = 0.f;
if constexpr (R == 128) {
if (tid == 0) DBG(4502, gtime());
named_bar_sync(1, CW * 32);
if (tid == 0) {
DBG(4503, gtime());
__threadfence();
DBG(4500, gtime());
atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
}
if (lane == 0 && warp < 8 && (int)blockIdx.x < p.M) {
const int tk = blockIdx.x;
const int e = (p.ids[tk * 8 + warp] - ls_early) & 255;
if (e < NLOC)
pf_pos = S->offe[e] + __popc(S->bm[2 * e] & (tk >= 32 ? 0xffffffffu : (1u << tk) - 1u))
+ (tk > 32 ? __popc(S->bm[2 * e + 1] & ((1u << (tk - 32)) - 1u)) : 0);
pf_w = p.tw[tk * 8 + warp];
}
if (tid == 0 && (int)blockIdx.x < p.M) {
while (ld_acquire(p.counters + C_SET * *par_s + C_DONE) < (int)gridDim.x) {}
DBG(4501, gtime());
}
} else {
__threadfence();
named_bar_sync(1, CW * 32);
if constexpr (P > 1) {
if (warp < 8 && (int)blockIdx.x < p.M) {
const int tk = blockIdx.x;
const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
const int e = (p.ids[tk * 8 + warp] - ls) & 255;
int f0 = 0, f1 = 0;
if (e < NLOC) {
for (int s2 = 0; s2 < 8; ++s2) {
if (lane < tk) f0 |= ((p.ids[lane * 8 + s2] - ls) & 255) == e;
if (lane + 32 < tk) f1 |= ((p.ids[(lane + 32) * 8 + s2] - ls) & 255) == e;
}
}
const int cnt = __popc(__ballot_sync(0xffffffffu, f0)) + __popc(__ballot_sync(0xffffffffu, f1));
if (lane == 0) { pf_pos = e < NLOC ? S->offe[e] + cnt : -1; pf_w = p.tw[tk * 8 + warp]; }
}
} else {
if (!TKS && tid < 8 && (int)blockIdx.x < p.M && !p.bitmaps) {
griddep_wait();
pf_pos = p.pos_of_pair[blockIdx.x * 8 + tid];
pf_w = p.tw[blockIdx.x * 8 + tid];
}
}
}
constexpr int FJ = 4;
constexpr int FDK = 4;
int* fpos = reinterpret_cast<int*>(stages + 1024);
float* fwt4 = reinterpret_cast<float*>(stages + 1024 + 4 * 8 * (FJ + 1));
int* fspl4 = reinterpret_cast<int*>(stages + 1024 + 8 * 8 * (FJ + 1));
auto slotinfo = [&](int tk, int slot, int idx) {
const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
int pos = -1, spl = 0;
float wgt = 0.f;
if (tk < p.M) {
const int pp = TKS ? __ldcg(p.pos_of_pair + tk * 8 + slot) : 0;
const int e = TKS ? (pp < 0 ? 255 : (pp >> 16)) : ((p.ids[tk * 8 + slot] - ls) & 255);
pos = e < NLOC ? S->offe[e] + (TKS ? (pp & 0xFFFF) : pw[e * 65 + (tk >> 5)] + __popc(bm[e * 64 + (tk >> 5)] & ((1u << (tk & 31)) - 1u))) : -1;
wgt = p.tw[tk * 8 + slot];
spl = (pos >= 0 && (MOE_SSQFIN || (p.split && ((S->splitmask >> e) & 1u)))) ? 1 : 0;
}
fpos[idx] = pos; fwt4[idx] = wgt; fspl4[idx] = spl;
};
int frk = blockIdx.x, fgs = gridDim.x, fpass = 1;
if (P == 1 && p.bitmaps) {
fgs = (int)gridDim.x > 2 * FDK ? (int)gridDim.x - FDK : (int)gridDim.x;
if (tid == 0) {
*reinterpret_cast<volatile int*>(stages) = atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
}
named_bar_sync(1, CW * 32);
frk = *reinterpret_cast<volatile int*>(stages);
fpass = frk < fgs && frk < p.M && !(R == 256 && frk >= fgs - 48) ? 0 : 1;
}
if (P == 1 && p.bitmaps && tid < 8 * FJ) slotinfo(frk + (tid >> 3) * fgs, tid & 7, tid);
#pragma unroll 1
for (;; fpass = 1) {
const bool fdry = fpass == 0;
if (!fdry) {
if (R != 128 && tid == 0) {
if (!(P == 1 && p.bitmaps)) {
atomicAdd(p.counters + C_SET * *par_s + C_DONE, 1);
}
while (ld_acquire(p.counters + C_SET * *par_s + C_DONE) < (int)gridDim.x) {}
}
named_bar_sync(1, CW * 32);
if (P == 1 && TKS && blockIdx.x == 0 && tid <= NLOC) p.counters[tid < NLOC ? C_TK + tid : 129] = 0;
#if MOE_DISCARD
if (P == 1 && p.bitmaps) {
const int hl_dn = max(fgs - 48, 1);
const int np = S->ppad;
const int nl = 64 * np;
const char* xsb = reinterpret_cast<const char*>(p.xs);
const char* inb = reinterpret_cast<const char*>(p.inter);
for (int i = (R == 256 ? frk : (int)blockIdx.x) * (CW * 32) + tid; i < (R == 256 && frk >= hl_dn ? 0 : nl); i += (R == 256 ? hl_dn : (int)gridDim.x) * (CW * 32)) {
const int jb = R == 256 ? (i & 63) : i / np, pos = R == 256 ? (i >> 6) : i - jb * np;
const size_t off = sa_row(jb, pos, (size_t)p.pcap) * 2;
size_t xoff = off;
if (TKS) {
int e = 0;
#pragma unroll
for (int step = 16; step > 0; step >>= 1)
if (e + step < NLOC && S->offe[e + step] <= pos) e += step;
xoff = sa_row(jb, e * p.capx + (pos - S->offe[e]), (size_t)p.pcapx) * 2;
}
l2_discard_line(xsb + xoff);
l2_discard_line(inb + off);
}
#if MOE_XDISC
if (!TKS && p.pdl_x == 2) {
const char* xb = reinterpret_cast<const char*>(p.x);
const int nxl = p.M * (HID / 64);
for (int i = (R == 256 ? frk : (int)blockIdx.x) * (CW * 32) + tid; i < (R == 256 && frk >= hl_dn ? 0 : nxl); i += (R == 256 ? hl_dn : (int)gridDim.x) * (CW * 32))
l2_discard_line(xb + (size_t)i * 128);
}
#endif
}
#endif
griddep_wait();
}
if (P == 1 && p.bitmaps) {
float* fsc = reinterpret_cast<float*>(stages + 64);
float* fred = reinterpret_cast<float*>(stages + 256);
for (int j = 0;; ++j) {
const int tk = frk + j * fgs;
if (frk >= fgs || tk >= p.M) break;
const int jj = j < FJ ? j : FJ;
if (j >= FJ) {
if (tid < 8) slotinfo(tk, tid, FJ * 8 + tid);
named_bar_sync(1, CW * 32);
}
if (!fdry && j == 0 && tk + fgs < p.M) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int pos1 = fpos[8 + sl];
if (pos1 >= 0) {
const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
const float* src = p.Y + (size_t)pos1 * HID + tid * 8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(src) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd + 16u), "l"(src + 4) : "memory");
}
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
const bool fsm = !fdry && j == 1;
if (fsm) asm volatile("cp.async.wait_group 0;" ::: "memory");
float4 v[16];
int mypos = -1, myspl = 0;
float qn = 0.f;
if constexpr (R == 256) {
{
const int4 hp0 = *reinterpret_cast<const int4*>(fpos + jj * 8);
const int4 hp1 = *reinterpret_cast<const int4*>(fpos + jj * 8 + 4);
const int hpv[8] = {hp0.x, hp0.y, hp0.z, hp0.w, hp1.x, hp1.y, hp1.z, hp1.w};
if (fsm) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %8, 0;\n@q ld.shared.v4.f32 {%0,%1,%2,%3}, [%9];\n@q ld.shared.v4.f32 {%4,%5,%6,%7}, [%10];\n}\n"
: "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w), "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
: "r"(hpv[sl]), "r"(sd), "r"(sd + 16u) : "memory");
v[2 * sl] = a; v[2 * sl + 1] = b;
}
} else {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int pos = fdry ? -1 : hpv[sl];
const float* yr = p.Y + (size_t)pos * HID + tid * 8;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
asm volatile("{\n.reg .pred q;\nsetp.ge.s32 q, %8, 0;\n@q ld.global.v4.f32 {%0,%1,%2,%3}, [%9];\n@q ld.global.v4.f32 {%4,%5,%6,%7}, [%9+16];\n}\n"
: "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w), "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
: "r"(pos), "l"(yr));
v[2 * sl] = a; v[2 * sl + 1] = b;
}
}
}
if (tid < 8) {
mypos = fdry ? -1 : fpos[jj * 8 + tid];
myspl = fspl4[jj * 8 + tid];
if (mypos >= 0 && !myspl) qn = p.ssq[mypos];
}
if constexpr (!TKS) {
if (MOE_SSQFIN || p.split) {
float hs[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
hs[sl] = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
}
const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
float ht[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float kp = h4 ? hs[i + 4] : hs[i], sn = h4 ? hs[i] : hs[i + 4];
ht[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 16);
}
float hu[2];
#pragma unroll
for (int i = 0; i < 2; ++i) {
const float kp = h3 ? ht[i + 2] : ht[i], sn = h3 ? ht[i] : ht[i + 2];
hu[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 8);
}
float hw;
{
const float kp = h2 ? hu[1] : hu[0], sn = h2 ? hu[0] : hu[1];
hw = kp + __shfl_xor_sync(0xffffffffu, sn, 4);
}
hw += __shfl_xor_sync(0xffffffffu, hw, 2);
hw += __shfl_xor_sync(0xffffffffu, hw, 1);
if ((lane & 3) == 0) fred[(lane >> 2) * 16 + warp] = hw;
}
} else {
if (MOE_SSQFIN || p.split) {
const int4 hq0 = *reinterpret_cast<const int4*>(fspl4 + jj * 8);
const int4 hq1 = *reinterpret_cast<const int4*>(fspl4 + jj * 8 + 4);
const int hqv[8] = {hq0.x, hq0.y, hq0.z, hq0.w, hq1.x, hq1.y, hq1.z, hq1.w};
(void)hqv;
float hs[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
hs[sl] = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
}
const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
float ht[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float kp = h4 ? hs[i + 4] : hs[i], sn = h4 ? hs[i] : hs[i + 4];
ht[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 16);
}
float hu[2];
#pragma unroll
for (int i = 0; i < 2; ++i) {
const float kp = h3 ? ht[i + 2] : ht[i], sn = h3 ? ht[i] : ht[i + 2];
hu[i] = kp + __shfl_xor_sync(0xffffffffu, sn, 8);
}
float hw;
{
const float kp = h2 ? hu[1] : hu[0], sn = h2 ? hu[0] : hu[1];
hw = kp + __shfl_xor_sync(0xffffffffu, sn, 4);
}
hw += __shfl_xor_sync(0xffffffffu, hw, 2);
hw += __shfl_xor_sync(0xffffffffu, hw, 1);
if ((lane & 3) == 0) fred[(lane >> 2) * 16 + warp] = hw;

}
}
} else {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int pos = fdry ? -1 : fpos[jj * 8 + sl];
if (pos >= 0 && fsm) {
const uint32_t sd = smem_u32(stages + 4096 + sl * (HID * 4)) + (uint32_t)tid * 32u;
const uint4 u0 = co_lds128(sd), u1 = co_lds128(sd + 16u);
v[2 * sl] = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
v[2 * sl + 1] = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
} else if (pos >= 0) {
const float4* yr = reinterpret_cast<const float4*>(p.Y + (size_t)pos * HID + tid * 8);
v[2 * sl] = yr[0]; v[2 * sl + 1] = yr[1];
} else {
v[2 * sl] = make_float4(0.f, 0.f, 0.f, 0.f); v[2 * sl + 1] = v[2 * sl];
}
}
if (tid < 8) {
mypos = fdry ? -1 : fpos[jj * 8 + tid];
myspl = fspl4[jj * 8 + tid];
if (mypos >= 0 && !myspl) qn = p.ssq[mypos];
}
if (MOE_SSQFIN || p.split) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
if (fdry || fspl4[jj * 8 + sl]) {
const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
float sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
if (lane == 0) fred[sl * 16 + warp] = sq;
}
}
}
}
named_bar_sync(1, CW * 32);
#if MOE_DISCARD
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int li = tid + k * (CW * 32);
const int dpos = fpos[jj * 8 + (li >> 7)];
if (dpos >= 0 && !fdry) l2_discard_line(reinterpret_cast<const char*>(p.Y + (size_t)dpos * HID) + (li & 127) * 128);
}
#endif
if (tid < 8) {
float q = qn;
if (myspl) {
q = 0.f;
#pragma unroll
for (int w = 0; w < 16; ++w) q += fred[tid * 16 + w];
}
fsc[tid] = mypos >= 0 ? fwt4[jj * 8 + tid] * rsqrtf(q * (1.f / HID) + 1e-8f) : 0.f;
if (mypos >= 0) p.ssq[mypos] = 0.f;
}
named_bar_sync(1, CW * 32);
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const float cc = fsc[sl];
const float4 a0 = v[2 * sl], a1 = v[2 * sl + 1];
a[0] += cc * a0.x; a[1] += cc * a0.y; a[2] += cc * a0.z; a[3] += cc * a0.w;
a[4] += cc * a1.x; a[5] += cc * a1.y; a[6] += cc * a1.z; a[7] += cc * a1.w;
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
if (fdry) break;
#if MOE_OUTEL
if (p.pdl_x == 2)
st_v4_hint_w(p.out + (size_t)tk * HID + tid * 8, make_uint4(o[0], o[1], o[2], o[3]), policy_evict_last_w());
else
#endif
*reinterpret_cast<uint4*>(p.out + (size_t)tk * HID + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}
} else {
int* fsp = reinterpret_cast<int*>(stages);
float* fsc = reinterpret_cast<float*>(stages + 64);
for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
const bool mine = P > 1 ? (lane == 0 && warp < 8) : (tid < 8);
const int slot = P > 1 ? warp : tid;
if (mine) {
int pos;
float wgt;
if (P == 1 && p.bitmaps) {
const uint32_t* bm = reinterpret_cast<const uint32_t*>(stages + NSTAGES * STAGE_BYTES);
const int* pw = reinterpret_cast<const int*>(bm + 32 * 64);
const int ls = p.ls_ptr ? p.ls_ptr[0] : p.ls_val;
const int pp = TKS ? __ldcg(p.pos_of_pair + tk * 8 + slot) : 0;
const int e = TKS ? (pp < 0 ? 255 : (pp >> 16)) : ((p.ids[tk * 8 + slot] - ls) & 255);
pos = e < NLOC ? S->offe[e] + (TKS ? (pp & 0xFFFF) : pw[e * 65 + (tk >> 5)] + __popc(bm[e * 64 + (tk >> 5)] & ((1u << (tk & 31)) - 1u))) : -1;
wgt = p.tw[tk * 8 + slot];
} else {
pos = tk == (int)blockIdx.x ? pf_pos : p.pos_of_pair[tk * 8 + slot];
wgt = tk == (int)blockIdx.x ? pf_w : p.tw[tk * 8 + slot];
}
fsp[slot] = pos;
fsc[slot] = pos >= 0 ? wgt * rsqrtf(p.ssq[pos] * (1.f / HID) + 1e-8f) : 0.f;
}
named_bar_sync(1, CW * 32);
float a[8];
#pragma unroll
for (int i = 0; i < 8; ++i) a[i] = 0.f;
for (int sl = 0; sl < 8; ++sl) {
const int pos = fsp[sl];
if (pos < 0) continue;
const float cc = fsc[sl];
const float4* yr = reinterpret_cast<const float4*>(p.Y + (size_t)pos * HID + tid * 8);
const float4 v0 = yr[0], v1 = yr[1];
a[0] += cc * v0.x; a[1] += cc * v0.y; a[2] += cc * v0.z; a[3] += cc * v0.w;
a[4] += cc * v1.x; a[5] += cc * v1.y; a[6] += cc * v1.z; a[7] += cc * v1.w;
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(p.out + (size_t)tk * HID + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
named_bar_sync(1, CW * 32);
if (tid < 8 && fsp[tid] >= 0) p.ssq[fsp[tid]] = 0.f;
named_bar_sync(1, CW * 32);
}
}
if (!fdry) break;
}
}
} else if (warp == CW + 1) {
if ((p.pdl_x == 1 && !p.ids_flag) || (P == 1 && TKS)) griddep_wait();
{
int* oc = p.counters + C_SET * (*par_s ^ 1);
oc[lane] = 0; oc[lane + 32] = 0;
}
if constexpr (R == 128) {
if (p.pdl_x) griddep_wait();
const int nexp = S->nexp, G0 = (int)gridDim.x;
int gb = 0;
for (int k = 0; k < nexp; ++k) {
const int ck = S->cnt[k];
int r = ((int)blockIdx.x - gb) % G0;
if (r < 0) r += G0;
for (; r < ck; r += G0) {
const int ex = S->e[k];
const unsigned b0 = S->bm[2 * ex], b1 = S->bm[2 * ex + 1];
const int c0n = __popc(b0);
const int tk = r < c0n ? (int)__fns(b0, 0, r + 1) : 32 + (int)__fns(b1, 0, r - c0n + 1);
const int tgx = r / NT, j = r - tgx * NT, nx = min(NT, ck - tgx * NT);
const uint4* xsrc = reinterpret_cast<const uint4*>(p.x + (size_t)tk * HID);
uint4 v[16];
#pragma unroll
for (int i = 0; i < 16; ++i) v[i] = __ldg(xsrc + lane + 32 * i);
__nv_bfloat16* xdst = p.xs + (size_t)(S->off[k] + tgx * NT) * IKB_ROW + j * 520;
#pragma unroll
for (int i = 0; i < 16; ++i) {
const int q = lane + 32 * i;
*reinterpret_cast<uint4*>(xdst + (size_t)(q >> 6) * nx * 520 + (q & 63) * 8) = v[i];
}
}
gb += ck;
}
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(cs + C_GATHER, 1);
}
if (lane == 0) {
if (p.ids_flag && atomicAdd(cs + C_FSEEN, 1) == (int)gridDim.x - 1) *p.ids_flag = 0;
for (int k = 0;; ++k) {
const int slot = k % RING;
mbar_wait(&sigbar[slot], (k / RING) & 1);
const int e = sig_e[slot];
if (e < 0) break;
const long long ts0 = gtime();
__threadfence();
const long long ts1 = gtime();
fence_proxy_async_global();
atomicAdd(cs + C_G1 + (e & 255), R == 64 ? 1 << (8 * (e >> 8)) : 1);
mbar_arrive(&sigfree[slot]);
if (k < 64) { DBG(DBG_SIG + 4 * k + 0, ts0); DBG(DBG_SIG + 4 * k + 1, ts1); DBG(DBG_SIG + 4 * k + 2, gtime()); DBG(DBG_SIG + 4 * k + 3, e); }
}
}
} else if (R != 128 || warp == CW) {
const uint64_t pol = policy_evict_first();
int st = 0;
uint32_t eph = 1;
const int n1 = S->n1;
int nsp = 0;
if constexpr (R == 128) nsp = min(p.hsplit, S->pad1);
const int ntotal = S->ntotal + nsp;
const int hfirst = S->ntotal - nsp;
const int n2u = P == 1 ? S->n2u : 0, nh = P == 1 ? S->nh : 0;
constexpr bool nt1 = R == 128;
auto decode = [&](int ticket, int& ph, int& e, int& rt, int& n, int& nall, int& pos_base, int& KC, int& tok, int& tgo, int& c0, int& cend, int& split) {
int half = -1;
if (nsp > 0 && ticket >= hfirst) { half = (ticket - hfirst) & 1; ticket = hfirst + ((ticket - hfirst) >> 1); }
ph = ticket < n1 ? 1 : 2;
int loc = ph == 1 ? ticket : ticket - n1;
if (R == 128 && ZI && ph == 1) loc = (loc & 1) ? n1 - 1 - (loc >> 1) : (loc >> 1);
if (R == 256 && ph == 1) loc = (loc & 1) ? n1 - 1 - (loc >> 1) : (loc >> 1);
int part = 0, nparts = 1;
split = 0;
if (P == 1 && ph == 2 && loc >= n2u) {
int u = loc - n2u;
if (u < 2 * nh) { part = u & 1; nparts = 2; loc = n2u + (u >> 1); }
else { u -= 2 * nh; part = u & 3; nparts = 4; loc = n2u + nh + (u >> 2); }
split = 1;
}
if (R == 256 && ph == 2 && !split) loc = (loc & 1) ? n2u - 1 - (loc >> 1) : (loc >> 1);
if (R == 64 && ph == 1 && S->nexp == 2 && S->n1 == S->nexp * (2 * HID / R)) {
const int b2 = (S->nexp - 2) * (2 * HID / R);
if (loc >= b2) { const int r = loc - b2; loc = b2 + ((r >> 5) & 1) * (2 * HID / R) + 32 * (r >> 6) + (r & 31); }
}
int tg = 0, gsz = NT;
if constexpr (nt1) {
static_assert(R != 128 || (2 * HID / R == 64 && HID / R == 32), "ticket shift");
const int ls = ph == 1 ? 6 : 5;
const int k = loc >> ls;
rt = loc & ((1 << ls) - 1);
e = S->e[k];
n = S->cnt[k];
pos_base = S->off[k];
} else {
const int* tp = ph == 1 ? S->t1 : S->t2;
int k = 0;
if constexpr (P == 1) {
#pragma unroll
for (int step = 16; step > 0; step >>= 1)
if (tp[k + step] <= loc) k += step;
} else {
if constexpr (R == 128) {
#pragma unroll
for (int step = 16; step > 0; step >>= 1)
if (tp[k + step] <= loc) k += step;
} else {
while (tp[k + 1] <= loc) ++k;
}
}
loc -= tp[k];
e = S->e[k];
const int ntg = S->ntg[k];
rt = loc / ntg;
tg = loc - rt * ntg;
gsz = (P == 1 && ntg >= 2) ? ((S->cnt[k] + ntg - 1) / ntg + 7) & ~7 : NT;
n = min(gsz, S->cnt[k] - tg * gsz);
pos_base = S->off[k] + tg * gsz;
}
nall = (n + 7) & ~7;
static_assert(R != 128 || (2 * 16 * UNIT > STAGE_BYTES && 2 * 8 * UNIT + NT * 1040 <= STAGE_BYTES &&
16 * UNIT + 8 * 2064 <= STAGE_BYTES), "128-row KC constants (= choose_kc)");
KC = R == 128 ? 512 : R == 256 ? 256 : choose_kc<R, STAGE_BYTES>(nall);
if (half >= 0) { rt = rt * 2 + half; KC = (R == 128 ? 1024 : choose_kc<64, STAGE_BYTES>(nall)) | 0x10000; }
else if (RINGB > 0 && nall > 16) KC |= 0x20000;
tgo = P == 1 ? tg * gsz : tg;
tok = -1;
if constexpr (P == 1) {
const int nchf = HID >> (31 - __clz(KC));
const int lnp = 31 - __clz(nparts);
c0 = (part * nchf) >> lnp;
cend = c0 + (nchf >> lnp);
} else {
c0 = 0; cend = 0; (void)part;
}
};
auto tokens = [&](int e, int tg, int n) -> int {
int tok = 0;
const unsigned b0 = S->bm[2 * e], b1 = S->bm[2 * e + 1];
const int r = tg * NT + lane, c0n = __popc(b0);
if (lane < n) tok = r < c0n ? (int)__fns(b0, 0, r + 1) : 32 + (int)__fns(b1, 0, r - c0n + 1);
return tok;
};
bool gathered = P == 1 && TKS;
bool xwaited = false;
bool dep_next = false;
int pdep = 0;
int ticket = blockIdx.x;
int ph = 0, e = 0, rt = 0, n = 0, nall = 0, pos_base = 0, KC = 0, tok = -1, tg = 0, c0 = 0, cend = 0, split = 0;
constexpr bool DEDUP = R == 128;
int dticket = ticket;
if (!DEDUP && ticket < ntotal) decode(ticket, ph, e, rt, n, nall, pos_base, KC, tok, tg, c0, cend, split);
if constexpr (P == 1) mbar_wait(gbar, 0);
int wo = 0, ro1 = 0, re1 = 0, ro2 = 0, re2 = 0, ro3 = 0, re3 = 0, sidx = 0;
int tk1v;
asm volatile("mov.u32 %0, %%laneid;" : "=r"(tk1v));
tk1v = 1 + (tk1v >> 5);
uint64_t pd_polu = pol;
if constexpr (R == 128 && RINGB > 0 && PD_U) pd_polu = (uint64_t)__shfl_sync(0xffffffffu, (unsigned long long)pol, 0);
while (true) {
if constexpr (DEDUP) {
if (dticket < ntotal) decode(dticket, ph, e, rt, n, nall, pos_base, KC, tok, tg, c0, cend, split);
ticket = dticket;
}
if (ticket >= ntotal) break;
const int hf = R == 128 ? (RINGB > 0 ? (KC >> 16) & 1 : KC >> 16) : 0;
const int KCt = R == 128 ? KC & 0xFFFF : KC;
const int nbt = hf ? 1 : NB;
const int nch = P == 1 ? cend : (R == 128 ? HID >> (9 + hf) : HID / KCt);
const int cb = P == 1 ? c0 : 0;
const int G = KCt / 64;
const uint8_t* wbase = (ph == 1 ? p.w1 : p.w2) + (R == 256 ? (size_t)e * (ph == 1 ? RB1 : RB2) * 64 * UNIT + (size_t)rt * 16 * UNIT : ((size_t)e * (ph == 1 ? RB1 : RB2) + (size_t)rt * nbt) * 64 * UNIT);
const size_t wcst = (size_t)(ph == 1 ? 32 : 16) * 16 * UNIT;
const uint8_t* wpb = (ph == 1 ? p.w1 : p.w2) + ((size_t)e * (ph == 1 ? RB1 : RB2) + (size_t)(hf ? (rt & ~1) : rt * 2)) * 64 * UNIT;
const __nv_bfloat16* abuf = ph == 1 ? p.xs : p.inter;
const bool xfirst = R == 128 && ticket == (int)blockIdx.x;
bool dep_ok = ph == 1 ? ((P > 1 && (R != 128 || xfirst)) || gathered) : dep_next;
int cdm = 0;
const uint32_t wbytes = R == 128 ? 16 * UNIT : nbt * G * UNIT;
const int kcl = R == 128 ? 512 : KCt;
const uint32_t abytes = P > 1 ? ((ph == 2 || !xfirst) && R == 128 ? n * (KCt / kcl) * (2 * kcl + 16) : n * KCt * 2) : G * nall * 128;
const int pitch = 2 * KCt + 16;
int nticket = 0, depv = 0x7fffffff;
int nph = 0, ne = 0, nrt = 0, nn = 0, nnall = 0, npos = 0, nKC = 0, ntok = -1, ntg = 0, nc0 = 0, ncend = 0, nsplit = 0;
int xp2 = 0, npt = 0;
if constexpr (P == 1) {
if ((p.xm2[ph - 1][e] >> rt) & 1u) {
const int xb2 = (ph == 1 ? e * 32 : 1024 + e * 16) + rt;
xp2 = __ldg(p.xi2 + xb2);
int xe2 = __ldg(p.xi2 + xb2 + 1);
while (xp2 < xe2 && (__ldg(p.xi2 + 1537 + xp2) & 15) < cb) ++xp2;
while (xe2 > xp2 && (__ldg(p.xi2 + 1537 + xe2 - 1) & 15) >= nch) --xe2;
npt = xe2 - xp2;
}
}
const int ncl = nch + npt;
if constexpr (R == 128 && RINGB > 0) {
constexpr int SLOT = RINGB / NSTAGES;
const bool pd_x1 = ph == 1 && xfirst;
const bool pd_r16 = PD_R && p.M <= 16;
if (pd_r16 && max((int)wbytes + max(nall * pitch, (int)abytes), SLOT) != SLOT) __trap();
const uint8_t* pd_w = (&p.w1)[ph - 1] + (size_t)e * (ph == 1 ? RB1 / 2 : RB2 / 2) * 8 * SC8_GST + (size_t)(hf ? rt >> 1 : rt) * SC8_GST + (hf ? (size_t)(rt & 1) * SC8_HC : (size_t)0);
const __nv_bfloat16* pd_as = (&p.xs)[ph - 1] + (size_t)pos_base * IKB_ROW;
size_t pd_ast = (size_t)(KCt / kcl) * n * (kcl + 8);
uint32_t pd_wb = wbytes, pd_ab = abytes;
int pd_hf = hf | ((ph - 1) << 1);
const uint64_t pd_pol = pd_polu;
if constexpr (PD_U) {
pd_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(pd_w), 0));
pd_as = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(pd_as), 0));
pd_ast = (size_t)__shfl_sync(0xffffffffu, (uint32_t)pd_ast, 0);
pd_ab = __shfl_sync(0xffffffffu, pd_ab, 0);
pd_hf = __shfl_sync(0xffffffffu, pd_hf, 0);
}
const size_t pd_cst = (size_t)((pd_hf >> 1) ? RB2 / 2 : RB1 / 2) * SC8_GST;
pd_hf &= 1;
const size_t pd_wst = pd_hf ? (size_t)2 * pd_cst : pd_cst;
size_t pd_h2 = pd_cst;
int xp = 0, xe = 0, xcd = 0, nch1 = nch - 1;
if ((p.xm8[ph - 1][e] >> (ph == 1 ? (hf ? rt >> 2 : rt >> 1) : (hf ? rt >> 1 : rt))) & 1u) {
const int xb = (ph == 1 ? e * RB1 : NLOC * RB1 + e * RB2) + (hf ? rt : 2 * rt);
xp = __ldg(p.xi + xb); xe = __ldg(p.xi + xb + (hf ? 1 : 2));
}
const int nst_t = nch + xe - xp;
int pd_nch = nst_t;
bool pd_slow = !dep_ok || (p.pdl_x && !xwaited) || pd_x1;
for (int c = cb; c <= nch1; ++c) {
if (c == max(nch - 2, 0) && lane == 0) nticket = (int)gridDim.x + atomicAdd(cs + C_WORK, tk1v);
mbar_wait(&empty[st], eph);
int soffs;
if (pd_r16) {
soffs = st * SLOT;
} else {
const int need = max((int)wbytes + max(nall * pitch, (int)abytes), SLOT);
const int beg = wo + need <= RINGB ? wo : 0, end = beg + need;
int lag = 0;
if (ro3 < end && beg < re3) lag = 3;
if (ro2 < end && beg < re2) lag = 2;
if (ro1 < end && beg < re1) lag = 1;
if (lag) { const int j = sidx - lag; mbar_wait(&empty[j % NSTAGES], (j / NSTAGES) & 1); }
ro3 = ro2; re3 = re2; ro2 = ro1; re2 = re1; ro1 = beg; re1 = end;
wo = end; ++sidx;
soffs = beg;
}
const int pd_st = PD_U ? __shfl_sync(0xffffffffu, st, 0) : st;
const int pd_so = PD_U ? (pd_r16 ? pd_st * SLOT : __shfl_sync(0xffffffffu, soffs, 0)) : soffs;
const uint32_t sb = smem_u32(stages) + (uint32_t)pd_so;
const uint32_t fb = smem_u32(full) + 8u * (uint32_t)pd_st;
if constexpr (!PD_O) {
if (lane == 0) {
TileInfo ti;
ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = pd_nch;
info[st] = ti;
soff[2 * st] = soffs;
mbar_expect_tx(&full[st], (uint32_t)SC8_STAGE + abytes);
}
__syncwarp();
}
if constexpr (PD_U) {
if (pd_elect()) {
if (!pd_hf) {
bulk_g2s_hint(sb, pd_w, SC8_STAGE, fb, pd_pol);
} else {
bulk_g2s_hint(sb, pd_w, SC8_HC, fb, pd_pol);
bulk_g2s_hint(sb + SC8_HC, pd_w + pd_h2, SC8_HC, fb, pd_pol);
}
}
} else {
const uint8_t* ws = PD_A ? pd_w : wpb + (hf ? (size_t)((2 * c) * 2 + (rt & 1)) * 8 * UNIT : (size_t)c * 16 * UNIT);
if (!hf) {
if (lane == 0) bulk_g2s_hint(sb, ws, 16 * UNIT, fb, pol);
} else if (lane < 2) {
bulk_g2s_hint(sb + lane * 8 * UNIT, ws + (size_t)lane * 16 * UNIT, 8 * UNIT, fb, pol);
}
}
if (!PD_A || pd_slow) {
if (!dep_ok) {
if (lane == 0) {
if (ph == 1) {
while (ld_acquire(cs + C_GATHER) < (int)gridDim.x) {}
} else {
const int target = S->g1target[e];
while (ld_acquire(cs + C_G1 + e) < target) {}
}
}
__syncwarp();
fence_proxy_async_global();
dep_ok = true;
if (ph == 1) gathered = true;
}
if (pd_x1 && c == 0 && __shfl_sync(0xffffffffu, tok, 0) < 0) tok = tokens(e, tg, n);
if (p.pdl_x && !xwaited) { griddep_wait(); xwaited = true; }
if (pd_x1) {
if (lane < n) bulk_g2s(sb + wbytes + lane * pitch, p.x + (size_t)tok * HID + (size_t)(c + xcd) * KCt, KCt * 2, fb);
} else if (lane == 0) {
bulk_g2s(sb + wbytes, PD_A ? pd_as : (ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)c * (KCt / kcl) * n * (kcl + 8),
abytes, fb);
}
pd_slow = pd_x1;
} else if constexpr (PD_U) {
if (pd_elect()) bulk_g2s(sb + pd_wb, pd_as, pd_ab, fb);
} else {
if (lane == 0) bulk_g2s(sb + wbytes, pd_as, abytes, fb);
}
if constexpr (PD_A) { pd_w += pd_wst; pd_as += pd_ast; }
if constexpr (PD_O) {
if (lane == 0) {
TileInfo ti;
ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = nch;
info[st] = ti;
soff[2 * st] = soffs;
mbar_expect_tx(&full[st], wbytes + abytes);
}
}
if (++st == NSTAGES) { st = 0; eph ^= 1; }
if (c == nch1) {
if (xp < xe) {
const uint32_t xr = (uint32_t)__ldg(p.xi + SC8_XREC + xp);
const int xc = xr & 7, xwn = xr >> 4;
pd_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(p.xw + (size_t)(3 + 4 * xp) * SC8_HC - (pd_hf ? (size_t)(xc & 1) * SC8_GST : (size_t)((xr >> 3) & 1) * SC8_HC)), 0));
pd_as = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>((ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)(pd_hf ? xc >> 1 : xc) * pd_ast), 0));
pd_h2 = SC8_GST;
pd_nch = (pd_nch & 0x03FFFFFF) | (int)((uint32_t)xwn << 26);
xcd = (pd_hf ? xc >> 1 : xc) - c - 1;
++xp; ++nch1;
} else {
nticket = __shfl_sync(0xffffffffu, nticket, 0);
dep_next = false;
depv = 0x7fffffff;
pdep = 0;
dticket = nticket;
}
}
}
} else {
int tl_nl = 0;
const uint8_t* tl_w = nullptr;
const __nv_bfloat16* tl_a = nullptr;
size_t tl_ast = 0;
uint32_t tl_ab = 0u, tl_wb = 0u;
uint64_t tl_pol = pol;
if constexpr (P == 1) {
const bool tl_xsp = ph == 1 && TKS;
const size_t tl_pcl = tl_xsp ? (size_t)p.pcapx : (size_t)p.pcap;
const int tl_pbl = tl_xsp ? e * p.capx + tg : pos_base;
tl_nl = min(nch, 16);
tl_w = reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(wbase + (size_t)cb * wcst), 0));
tl_a = reinterpret_cast<const __nv_bfloat16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(abuf + sa_row(cb * G, tl_pbl, tl_pcl)), 0));
tl_ast = (size_t)__shfl_sync(0xffffffffu, (unsigned long long)((tl_pcl >> 3) * 2048), 0);
tl_ab = __shfl_sync(0xffffffffu, (uint32_t)(G * nall * 128), 0);
tl_wb = __shfl_sync(0xffffffffu, wbytes, 0);
tl_pol = (uint64_t)__shfl_sync(0xffffffffu, (unsigned long long)pol, 0);
}
for (int c = cb; c < ncl; ++c) {
if (R == 64 && ph == 2) dep_ok = (cdm >> ((c * KCt) >> 10)) & 1;
if (c == (P == 1 ? max(ncl - 3, cb) : max(nch - 2, 0)) && lane == 0) nticket = R == 64 ? ticket + (int)gridDim.x : (int)gridDim.x + atomicAdd(cs + C_WORK, 1);
const long long tq0 = gtime();
mbar_wait(&empty[st], eph);
const long long tq1 = gtime();
int soffs = st * STAGE_BYTES;
if constexpr (RINGB > 0) {
const int need = max((int)wbytes + max(nall * pitch, (int)abytes), RINGB / NSTAGES);
const int beg = wo + need <= RINGB ? wo : 0, end = beg + need;
int lag = 0;
if (ro3 < end && beg < re3) lag = 3;
if (ro2 < end && beg < re2) lag = 2;
if (ro1 < end && beg < re1) lag = 1;
if (lag) { const int j = sidx - lag; mbar_wait(&empty[j % NSTAGES], (j / NSTAGES) & 1); }
ro3 = ro2; re3 = re2; ro2 = ro1; re2 = re1; ro1 = beg; re1 = end;
wo = end; ++sidx;
soffs = beg;
}
uint8_t* sbase = stages + soffs;
const uint32_t sb = smem_u32(sbase);
const uint32_t xr2 = (P == 1 && c >= nch) ? (uint32_t)__ldg(p.xi2 + 1537 + xp2 + c - nch) : (uint32_t)c;
const bool tl_f = P == 1 && c < tl_nl;
const int tl_st = P == 1 ? __shfl_sync(0xffffffffu, st, 0) : st;
const uint32_t tl_sb = smem_u32(stages) + (uint32_t)tl_st * (uint32_t)STAGE_BYTES, tl_fb = smem_u32(full) + 8u * (uint32_t)tl_st;
if (lane == 0) {
if (!tl_f || c == cb) {
TileInfo ti;
ti.ph = ph; ti.e = e; ti.pos_base = pos_base; ti.n = n; ti.rt = rt; ti.KC = KC; ti.c = c; ti.nch = P == 1 ? (c >= nch ? (int)((xr2 >> 4) << 26) : nch | (cb << 8) | (split << 16) | (npt << 24)) : nch;
info[st] = ti;
}
if constexpr (RINGB > 0) soff[2 * st] = soffs;
mbar_expect_tx(&full[st], (P == 1 ? (uint32_t)SP_STAGE : wbytes) + abytes);
}
__syncwarp();
const uint32_t fb = smem_u32(&full[st]);
if constexpr (R == 128) {
if (!hf) {
if (lane == 0) bulk_g2s_hint(sb, wpb + (size_t)c * 16 * UNIT, 16 * UNIT, fb, pol);
} else if (lane < 2) {
bulk_g2s_hint(sb + lane * 8 * UNIT, wpb + ((size_t)(2 * c + lane) * 2 + (rt & 1)) * 8 * UNIT, 8 * UNIT, fb, pol);
}
} else {
static_assert(P != 1 || (4 * 8 * UNIT > STAGE_BYTES && 4 * 4 * UNIT + 4 * NT * 128 <= STAGE_BYTES),
"A2-RP: every 256-row tile has KC = 256 (16 units per stage)");
if constexpr (P == 1) {
if (tl_f) { if (pd_elect()) bulk_g2s_hint(tl_sb, tl_w, SP_STAGE, tl_fb, tl_pol); }
else if (lane == 0) bulk_g2s_hint(sb, c >= nch ? p.xw2 + (size_t)(xp2 + c - nch) * SP_STAGE : wbase + (size_t)c * wcst, SP_STAGE, fb, pol);
} else {
if (lane < nbt) bulk_g2s_hint(sb + lane * G * UNIT, wbase + ((size_t)lane * 64 + (size_t)c * G) * UNIT, G * UNIT, fb, pol);
}
}
long long tdep = 0;
if (!dep_ok) {
const long long td0 = gtime();
if (lane == 0) {
if (ph == 1) {
while (ld_acquire(cs + C_GATHER) < (int)gridDim.x) {}
} else if (R == 64) {
const int tq = S->g1target[e] >> 2, sh = 8 * ((c * KCt) >> 10);
int v = pdep;
if (((v >> sh) & 255) < tq) while ((((v = ld_acquire(cs + C_G1 + e)) >> sh) & 255) < tq) {}
cdm = (int)((v & 255) >= tq) | ((int)(((v >> 8) & 255) >= tq) << 1) | ((int)(((v >> 16) & 255) >= tq) << 2) | ((int)(((v >> 24) & 255) >= tq) << 3);
} else {
const int target = S->g1target[e];
while (ld_acquire(cs + C_G1 + e) < target) {}
}
}
__syncwarp();
if (R == 64 && ph == 2) cdm = __shfl_sync(0xffffffffu, cdm, 0);
fence_proxy_async_global();
dep_ok = true;
if (ph == 1) gathered = true;
tdep = gtime() - td0;
if (lane == 0 && ph == 2 && dbg_n < 2000) DBG(DBG_SIG + 256 + (dbg_n & 127), gtime());
}
if constexpr (P > 1) {
if ((R != 128 || xfirst) && ph == 1 && c == 0 && __shfl_sync(0xffffffffu, tok, 0) < 0) tok = tokens(e, tg, n);
if (p.pdl_x && !xwaited) { griddep_wait(); xwaited = true; if (R == 64 && p.pn) mbar_wait(gbar, 0); }
if (R != 128 || (ph == 1 && xfirst)) {
if (lane < n) {
const __nv_bfloat16* src = ph == 1 ? ((R == 64 && p.pn) ? p.pn_x + (size_t)blockIdx.x * HID : p.x + (size_t)tok * HID) : p.inter + (size_t)(pos_base + lane) * HID;
bulk_g2s(sb + wbytes + lane * pitch, src + (size_t)c * KCt, KCt * 2, fb);
}
} else if (lane == 0) {
bulk_g2s(sb + wbytes, (ph == 1 ? p.xs : p.inter) + (size_t)pos_base * IKB_ROW + (size_t)c * (KCt / kcl) * n * (kcl + 8), abytes, fb);
}
} else {
static_assert(P != 1 || (4 * 8 * UNIT > STAGE_BYTES && 4 * 4 * UNIT + 4 * NT * 128 <= STAGE_BYTES),
"A1-SA: every 256-row stage is one 256-wide chunk (KC = 256, G = 4)");
if (tl_f) {
if (pd_elect()) bulk_g2s(tl_sb + tl_wb, tl_a, tl_ab, tl_fb);
tl_w += wcst; tl_a += tl_ast;
} else if (lane == 0) {
const bool xsp = ph == 1 && TKS;
const size_t pcl = xsp ? (size_t)p.pcapx : (size_t)p.pcap;
const int pbl = xsp ? e * p.capx + tg : pos_base;
bulk_g2s(sb + wbytes, abuf + sa_row((int)(xr2 & 15u) * G, pbl, pcl), G * nall * 128, fb);
}
}
if (lane == 0 && dbg_n < 2000) {
DBG(DBG_PROD + 4 * dbg_n + 0, tq0); DBG(DBG_PROD + 4 * dbg_n + 1, tq1); DBG(DBG_PROD + 4 * dbg_n + 2, gtime());
DBG(DBG_PROD + 4 * dbg_n + 3, ((long long)ph << 28) | ((long long)c << 20) | min(tdep / 16, (long long)0xFFFFF));
++dbg_n;
}
if (++st == NSTAGES) { st = 0; eph ^= 1; }
if (c == (P == 1 ? max(ncl - 2, cb) : nch - 1)) {
nticket = __shfl_sync(0xffffffffu, nticket, 0);
dep_next = false;
depv = 0x7fffffff;
pdep = 0;
if (DEDUP) dticket = nticket;
else if (nticket < ntotal) {
decode(nticket, nph, ne, nrt, nn, nnall, npos, nKC, ntok, ntg, nc0, ncend, nsplit);
if (P > 1 && R != 128 && nph == 1) ntok = tokens(ne, ntg, nn);
if (P == 1 && nph == 2 && lane == 0) depv = ld_acquire(cs + C_G1 + ne);
if (R == 64 && nph == 2 && lane == 0) pdep = ld_acquire(cs + C_G1 + ne);
}
}
if (P == 1 && c == ncl - 1 && nticket < ntotal && nph == 2) {
if (lane == 0) {
const int target = S->g1target[ne];
if (depv < target)
while (ld_acquire(cs + C_G1 + ne) < target) {}
}
__syncwarp();
fence_proxy_async_global();
dep_next = true;
}
}
}
if constexpr (!DEDUP) {
ticket = nticket;
ph = nph; e = ne; rt = nrt; n = nn; nall = nnall; pos_base = npos; KC = nKC; tok = ntok; tg = ntg; c0 = nc0; cend = ncend; split = nsplit;
}
}
mbar_wait(&empty[st], eph);
if (lane == 0) {
info[st].ph = 0;
mbar_arrive(&full[st]);
DBG(DBG_PROD - 1, dbg_n);
}
}
if (warp == 0 && lane == 0) DBG(1, dbg_n);
__syncthreads();
if (tid == 0) { DBG(DBG_PROD - 2, gtime()); DBG(DBG_PROD - 4, clock64()); }
if (tid == 0) griddep_wait();
}
__global__ void __launch_bounds__(256) finalize_kernel(const float* __restrict__ Y, float* __restrict__ ssq,
const int* __restrict__ pos_of_pair, const float* __restrict__ tw,
__nv_bfloat16* __restrict__ out, int M, long long* dbgr) {
griddep_wait();
const int tkn = blockIdx.x;
__shared__ float sc[8];
__shared__ int sp[8];
if (threadIdx.x < 8) {
const int pos = pos_of_pair[tkn * 8 + threadIdx.x];
sp[threadIdx.x] = pos;
sc[threadIdx.x] = pos >= 0 ? tw[tkn * 8 + threadIdx.x] * rsqrtf(ssq[pos] * (1.f / HID) + 1e-8f) : 0.f;
}
__syncthreads();
float a[16];
#pragma unroll
for (int i = 0; i < 16; ++i) a[i] = 0.f;
for (int sl = 0; sl < 8; ++sl) {
const int pos = sp[sl];
if (pos < 0) continue;
const float c = sc[sl];
const float4* yr = reinterpret_cast<const float4*>(Y + (size_t)pos * HID + threadIdx.x * 16);
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 v = yr[q];
a[4 * q + 0] += c * v.x; a[4 * q + 1] += c * v.y; a[4 * q + 2] += c * v.z; a[4 * q + 3] += c * v.w;
}
}
uint32_t o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tkn * HID + threadIdx.x * 16);
dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
__syncthreads();
if (threadIdx.x < 8 && sp[threadIdx.x] >= 0) ssq[sp[threadIdx.x]] = 0.f;
}
}
using namespace moe;
constexpr int S_R = 64, S_NT = 16, S_STAGE = 53504, S_NS = 4;
constexpr int S_SMEM = HDR_BYTES + S_NS * S_STAGE + (S_R / 16) * 4 * (S_NT / 8) * 32 * 16;
constexpr int M_R = 128, M_NT = 32, M_STAGE = 70144, M_RINGB = S_NS * S_STAGE;
constexpr int M_SMEM = HDR_BYTES + M_RINGB + (M_R / 16) * 1 * 2 * 32 * 16 + 4 * 3 * 32 * 16;
static_assert(M_SMEM <= 232448, "mid smem");
constexpr int HSPLIT_DEFAULT = MOE_HSPLIT_DEFAULT;
constexpr int MID_MIN_TOKENS = MOE_MID_MIN;
constexpr int L_R = 256, L_NT = 64, L_STAGE = 69632, L_NS = 3;
constexpr int L_SMEM = 1024 + HDR_BYTES + L_NS * L_STAGE + 32 * 64 * 4 + 32 * 65 * 4 + CW * 128;
static_assert(L_SMEM - CW * 128 == COOP_OFF_L, "coop scratch offset (256-row)");
static_assert(L_SMEM <= 232448, "large smem");
static_assert(4096 + 8 * 4096 * 4 <= 3 * 69632, "mz fp: token-1 staging inside the ring");
constexpr int LARGE_MIN_TOKENS = 33;
static int g_num_sms = 0;
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls_t, int64_t ls_val,
torch::Tensor w1, torch::Tensor w2, torch::Tensor gsc1, torch::Tensor gsc2, torch::Tensor normw,
torch::Tensor sched, torch::Tensor counters, torch::Tensor ssq,
torch::Tensor pos_of_pair, torch::Tensor sorted_tok, torch::Tensor xs, torch::Tensor inter,
torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t phases, torch::Tensor ids_flag,
torch::Tensor pn_acc, torch::Tensor pn_g, torch::Tensor pn_x, torch::Tensor xi, torch::Tensor xw, torch::Tensor xm8, torch::Tensor xi2, torch::Tensor xw2, torch::Tensor xm2) {
const int M = x.size(0);
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
TORCH_CHECK(counters.numel() >= C_TOTAL, "moe counters: need ", C_TOTAL, " ints");
auto ksmall = main_kernel<S_R, S_NT, S_STAGE, S_NS>;
auto klarge = main_kernel<L_R, L_NT, L_STAGE, L_NS>;
auto klarget = main_kernel<L_R, L_NT, L_STAGE, L_NS, 0, 1>;
auto kmid = main_kernel<M_R, M_NT, M_STAGE, S_NS, M_RINGB>;
auto kmidz = main_kernel<M_R, M_NT, M_STAGE, S_NS, M_RINGB, 0, 1>;
if (g_num_sms == 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
const cudaError_t e0 = cudaFuncSetAttribute(ksmall, cudaFuncAttributeMaxDynamicSharedMemorySize, S_SMEM);
const cudaError_t e1 = cudaFuncSetAttribute(kmid, cudaFuncAttributeMaxDynamicSharedMemorySize, M_SMEM);
const cudaError_t e1z = cudaFuncSetAttribute(kmidz, cudaFuncAttributeMaxDynamicSharedMemorySize, M_SMEM);
TORCH_CHECK(e1z == cudaSuccess, "moe mid zi smem attribute: ", cudaGetErrorString(e1z));
const cudaError_t e2 = cudaFuncSetAttribute(klarge, cudaFuncAttributeMaxDynamicSharedMemorySize, L_SMEM);
const cudaError_t e2t = cudaFuncSetAttribute(klarget, cudaFuncAttributeMaxDynamicSharedMemorySize, L_SMEM);
TORCH_CHECK(e2t == cudaSuccess, "moe tks smem attribute: ", cudaGetErrorString(e2t));
TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess, "moe smem attributes: ",
cudaGetErrorString(e0), " ", cudaGetErrorString(e1), " ", cudaGetErrorString(e2));
}
const bool large = M >= LARGE_MIN_TOKENS;
const bool mid = !large && M >= MID_MIN_TOKENS;
TORCH_CHECK(large || mid || M < 8, "kqs: the 64-row kernel takes <= 7 tokens");
TORCH_CHECK(w1.dim() == (large ? 6 : 4) && w2.dim() == (large ? 6 : 4),
"A2-RP: large calls take w1rp / w2rp (6-d), small / mid calls w1 / w2 (4-d)");
const int R = large ? L_R : (mid ? M_R : S_R), NT = large ? L_NT : (mid ? M_NT : S_NT);
const int* ls_ptr = ls_t.numel() > 0 ? ls_t.data_ptr<int>() : nullptr;
const bool bitmaps = M <= 2048;
const bool did_route = (phases & 1) && ((phases & 6) != 6 || (large && !bitmaps));
if (did_route)
route_kernel<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), M, ls_ptr, (int)ls_val, R, NT,
pos_of_pair.data_ptr<int>(), sorted_tok.data_ptr<int>(),
reinterpret_cast<Sched*>(sched.data_ptr<int>()),
dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) + (size_t)g_num_sms * 16384 : nullptr);
if (!(phases & 6)) return;
MainParams p;
p.w1 = w1.data_ptr<uint8_t>(); p.w2 = w2.data_ptr<uint8_t>();
p.xi = xi.data_ptr<int>(); p.xw = xw.data_ptr<uint8_t>();
TORCH_CHECK(xm8.numel() == 64, "sc8: 2 x 32 tile masks");
memcpy(p.xm8, xm8.data_ptr<int>(), sizeof(p.xm8));
p.xi2 = xi2.data_ptr<int>(); p.xw2 = xw2.data_ptr<uint8_t>();
TORCH_CHECK(xm2.numel() == 64, "sp: 2 x 32 tile masks");
memcpy(p.xm2, xm2.data_ptr<int>(), sizeof(p.xm2));
p.gsc1 = gsc1.data_ptr<float>(); p.gsc2 = gsc2.data_ptr<float>(); p.normw = normw.data_ptr<float>();
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
p.sorted_tok = sorted_tok.data_ptr<int>();
p.sched = reinterpret_cast<const Sched*>(sched.data_ptr<int>());
p.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr<at::BFloat16>());
p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
p.Y = Y.data_ptr<float>();
p.ssq = ssq.data_ptr<float>();
p.counters = counters.data_ptr<int>();
p.dbg = dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
p.pcap = (int)Y.size(0);
p.ids = ids.data_ptr<int>();
p.ls_ptr = ls_ptr;
p.ls_val = (int)ls_val;
p.M = M;
p.tw = tw.data_ptr<float>();
p.pos_of_pair = pos_of_pair.data_ptr<int>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
p.fin = (phases & 4) ? 1 : 0;
p.pdl_x = (phases & 8) ? ((phases & 32) ? 2 : 1) : 0;
p.bitmaps = bitmaps ? 1 : 0;
p.ids_flag = ids_flag.numel() > 0 ? ids_flag.data_ptr<int>() : nullptr;
p.pn = (phases & 128) ? 1 : 0;
TORCH_CHECK(!p.pn || (M == 1 && !large && !mid && (phases & 8) && ids_flag.numel() >= 16 && pn_acc.numel() >= 10 * HID &&
pn_g.numel() >= HID && pn_x.numel() >= (int64_t)g_num_sms * HID), "moe pn: M == 1 small config, K1 buffers");
p.pn_acc = p.pn ? pn_acc.data_ptr<float>() : nullptr;
p.pn_g = p.pn ? pn_g.data_ptr<float>() : nullptr;
p.pn_x = p.pn ? reinterpret_cast<__nv_bfloat16*>(pn_x.data_ptr<at::BFloat16>()) : nullptr;
p.m16 = 16u;
p.hsplit = mid ? (HSPLIT_DEFAULT < 0 ? g_num_sms : HSPLIT_DEFAULT) : 0;
TORCH_CHECK(!mid || xs.numel() >= Y.size(0) * (int64_t)IKB_ROW, "moe xg: xs must hold Y.size(0) k-blocked rows");
p.split = (large && bitmaps && (phases & 6) == 6 && (phases & 16)) ? 1 : 0;
p.splitq = (int)((phases >> 8) & 255);
p.splith = (int)((phases >> 16) & 255);
p.tks = ((phases & 64) && large && bitmaps && (phases & 6) == 6) ? 1 : 0;
p.capx = (M + 7) & ~7;
p.pcapx = (int)xs.size(1);
TORCH_CHECK(!large || (p.pcap % 8 == 0 && (!p.tks || p.pcapx % 8 == 0)),
"A1-SA: stage-major activations need pcap / pcapx multiples of 8");
TORCH_CHECK(!(phases & 64) || p.tks, "moe tks: large config, M <= 2048, main + finalize only");
TORCH_CHECK(!p.tks || (xs.size(1) >= 32 * (int64_t)p.capx && M <= 65535 && counters.numel() >= 192),
"moe tks: xs expert regions / counters");
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(large && ((phases >> 24) & 255) ? (int)((phases >> 24) & 255) : g_num_sms);
cfg.blockDim = dim3((!large && mid) ? PQ_NT : NTHREADS);
cfg.dynamicSmemBytes = large ? L_SMEM : (mid ? M_SMEM : S_SMEM);
cfg.stream = stream;
cfg.attrs = attr;
cfg.numAttrs = (did_route || (phases & 8)) ? 1 : 0;
if (phases & 2) {
const cudaError_t e = cudaLaunchKernelEx(&cfg, large ? (p.tks ? klarget : klarge) : (mid ? (M > 16 ? kmidz : kmid) : ksmall), p);
TORCH_CHECK(e == cudaSuccess, "moe main launch: ", cudaGetErrorString(e));
}
if (!(phases & 4) || (phases & 2)) return;
cudaLaunchConfig_t cfg2 = {};
cfg2.gridDim = dim3(M);
cfg2.blockDim = dim3(256);
cfg2.dynamicSmemBytes = 0;
cfg2.stream = stream;
cfg2.attrs = attr;
cfg2.numAttrs = 1;
const cudaError_t ef = cudaLaunchKernelEx(&cfg2, finalize_kernel, (const float*)Y.data_ptr<float>(), ssq.data_ptr<float>(),
(const int*)pos_of_pair.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M,
dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) + (size_t)g_num_sms * 16384 : (long long*)nullptr);
TORCH_CHECK(ef == cudaSuccess, "moe finalize launch: ", cudaGetErrorString(ef));
}
""".replace("@@WGMMA_SPECS@@", _moe_wgmma_specs())
MOE_CPP = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls_t, int64_t ls_val,
torch::Tensor w1, torch::Tensor w2, torch::Tensor gsc1, torch::Tensor gsc2, torch::Tensor normw,
torch::Tensor sched, torch::Tensor counters, torch::Tensor ssq,
torch::Tensor pos_of_pair, torch::Tensor sorted_tok, torch::Tensor xs, torch::Tensor inter,
torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t phases, torch::Tensor ids_flag,
torch::Tensor pn_acc, torch::Tensor pn_g, torch::Tensor pn_x, torch::Tensor xi, torch::Tensor xw, torch::Tensor xm8, torch::Tensor xi2, torch::Tensor xw2, torch::Tensor xm2);
"""
_MOE_EXT = None
GRID_OVERRIDE = 0
MOE_EXT_NAME = "muse_moe_moc17e65b"
MOE_EXT_FLAGS = ["-DMT_SMX=128", "-DMOE_MID_MIN=8", "-DMOE_HSPLIT_DEFAULT=66", "-DMOE_DISCARD=1", "-DMOE_OUTEL=1", "-DMOE_XDISC=1"]
def _moe_ext():
 global _MOE_EXT
 if _MOE_EXT is None:
  _MOE_EXT = load_inline(
name=MOE_EXT_NAME,
cpp_sources=MOE_CPP + _MRM_CPP + _TKS_CPP,
cuda_sources=MOE_CUDA + "\n" + _MRM_CUDA + "\n" + _TKS_CUDA,
functions=["moe_forward", "mt_forward", "cx40_tks_gather"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "--use_fast_math"] + MOE_EXT_FLAGS,
verbose=False,
)
 return _MOE_EXT
HID = 4096
NLOC = 32
SSQ_CAP = 8 * 8192 + 256
LARGE_MIN = 33
SPLIT_Q = 16
SPLIT_H = 48
def _scales_e5m3(sf):
 v = sf.float()
 if torch.isnan(v).any() or torch.isinf(v).any():
  raise ValueError("non-finite block scale")
 neg = v < 0
 a = v.abs()
 zero = a == 0
 m, ex = torch.frexp(a)
 e5 = (ex - 1 + 22).to(torch.int32)
 frac = (m * 2 - 1) * 8
 m3 = frac.round().to(torch.int32)
 nz = ~zero
 if not bool((frac[nz] == m3[nz].float()).all()):
  raise ValueError("block scale not representable")
 if not bool(((e5[nz] >= 1) & (e5[nz] <= 30)).all()):
  raise ValueError("block scale out of range")
 b = torch.where(zero, torch.zeros_like(e5), (e5 << 3) | m3)
 return b.to(torch.uint8), neg, zero
_PLACE = {
0: ((15, 8, 7, 6), (31, 24, 23, 22)),
1: ((18, 11, 10, 9), (2, 27, 26, 25)),
2: ((21, 14, 13, 12), (5, 30, 29, 28)),
3: ((3, 1, 0, 4), (19, 17, 16, 20)),
}
def _place(code, reg, half):
 ps, pe1, pe0, pm = _PLACE[reg][half]
 return ((((code >> 3) & 1) << ps) | (((code >> 2) & 1) << pe1) | (((code >> 1) & 1) << pe0)
| ((code & 1) << pm))
def _wpair(t):
 b = t.shape[0]
 return t.reshape(b // 2, 2, 8, 8, t.shape[2]).permute(0, 2, 1, 3, 4).reshape(t.shape).contiguous()
def _pack_one_kp2(w, sf, gemm1):
 rows = w.shape[0]
 sb, neg, zero = _scales_e5m3(sf)
 lo = w & 0xF
 hi = w >> 4
 codes = torch.stack((lo, hi), -1).reshape(rows, HID)
 negk = neg.repeat_interleave(16, dim=1)
 zerok = zero.repeat_interleave(16, dim=1)
 codes = torch.where(negk, codes ^ 8, codes)
 codes = torch.where(zerok, torch.zeros_like(codes), codes)
 if gemm1:
  half = rows // 2
  codes = torch.cat((codes[:half].reshape(half // 8, 8, HID), codes[half:].reshape(half // 8, 8, HID)), 1).reshape(rows, HID)
  sb = torch.cat((sb[:half].reshape(half // 8, 8, HID // 16), sb[half:].reshape(half // 8, 8, HID // 16)), 1).reshape(rows, HID // 16)
 c_ = torch.arange(64, device=w.device)
 perm = 16 * ((c_ >> 1) & 3) + 4 * (c_ >> 4) + 2 * ((c_ >> 3) & 1) + (c_ & 1)
 codes = codes.reshape(rows, HID // 64, 64)[:, :, perm].reshape(rows // 16, 16, HID)
 S = codes.shape[0]
 c = codes.reshape(S, 2, 8, 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(S, 64, 32, 4, 8).to(torch.int64)
 word = (_place(c[..., 0], 0, 0) | _place(c[..., 1], 0, 1)
| _place(c[..., 4], 1, 0) | _place(c[..., 5], 1, 1)
| _place(c[..., 2], 2, 0) | _place(c[..., 3], 2, 1)
| _place(c[..., 6], 3, 0) | _place(c[..., 7], 3, 1))
 word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
 word = word.to(torch.int32).contiguous().view(torch.uint8).reshape(S, 64, 512)
 sc = sb.reshape(S // 4, 4, 2, 8, 16, 4, 4).permute(0, 4, 1, 3, 6, 5, 2).reshape(S // 4, 64, 256)
 wc = word.reshape(S // 4, 4, 64, 512).permute(0, 2, 1, 3).reshape(S // 4, 64, 2048)
 return torch.cat((wc, sc), 2).contiguous()
def _kq_pi(device):
 f = torch.arange(HID, device=device)
 c = f & 63
 return (f & ~63) | (16 * ((c >> 1) & 3) + 4 * (c >> 4) + 2 * ((c >> 3) & 1) + (c & 1))
def _kq_pr(state, T):
 return state["dense"]["pr_kq"]
def _kq_g(state, T):
 return state["pre_expert_g_kq"]
SC8_LO = 216
SC8_FORCE = 0
SC8_HC = 17664
def _sc8_stage(k):
 nq = k.shape[0]
 f = ((k[..., 2048:].reshape(nq, 8, 2, 8, 32, 8).to(torch.int64) + 0x6E8) & 31)
 pair = f[..., 0::2] | (f[..., 1::2] << 16)
 own = pair[..., 0] | (pair[..., 1] << 5) | (pair[..., 2] << 10)
 own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
 p3l = pair[..., 3] & 31
 p3h = pair[..., 3] >> 16
 own = own | ((p3l >> 4) << 3) | ((p3h >> 4) << 19)
 by = ((p3l & 15) | ((p3h & 15) << 4)).reshape(nq, 8, 2, 64, 4)
 byw = by[..., 0] | (by[..., 1] << 8) | (by[..., 2] << 16) | (by[..., 3] << 24)
 words = torch.cat((own.reshape(nq, 8, 2, 256), byw), 3)
 words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
 return torch.cat((k[..., :2048].reshape(nq, 8, 2, 16384), words.view(torch.uint8).reshape(nq, 8, 2, SC8_HC - 16384)), 3).reshape(nq, 8, 2 * SC8_HC).contiguous()
def _sc8_expert(w, sf, gemm1, base, recs):
 sb, _, zero = _scales_e5m3(sf)
 wn = (sb.to(torch.int32) + 0x6E8) >> 5
 bad = ((wn != 62) | (sb.to(torch.int32) < SC8_LO)) & ~zero
 nq = w.shape[0] // 128
 su = sf.view(torch.uint8)
 def tiles(m):
  return _wpair(_pack_one_kp2(w, torch.where(m, su, torch.zeros_like(su)).view(sf.dtype), gemm1)).reshape(nq, 8, 2, 8, 2304)
 main = _sc8_stage(tiles(~bad))
 if bool(bad.any()):
  for v in wn[bad].unique().tolist():
   kx = tiles(bad & (wn == v))
   st = _sc8_stage(kx)
   nz = (kx[..., :2048] != 0).flatten(3).any(3)
   for q, c, h in nz.nonzero().tolist():
    recs.append((base + 2 * q + h, c, h, v, st[q, c, h * SC8_HC:(h + 1) * SC8_HC].clone()))
 return main
def _sc8_tables(recs, dev):
 recs.sort(key=lambda r: r[:4])
 n = len(recs)
 xi = torch.zeros(6145 + n, dtype=torch.int64)
 for r in recs:
  xi[r[0] + 1] += 1
 xi[:6145] = xi[:6145].cumsum(0)
 xw = torch.zeros(((4 * n + 6) * SC8_HC,), dtype=torch.uint8, device=dev)
 xm8 = torch.zeros(64, dtype=torch.int64)
 for i, r in enumerate(recs):
  xi[6145 + i] = r[1] | (r[2] << 3) | (r[3] << 4)
  xw[(3 + 4 * i) * SC8_HC:(4 + 4 * i) * SC8_HC] = r[4]
  b = r[0]
  if b < 32 * 128:
   xm8[b // 128] |= 1 << ((b % 128) // 4)
  else:
   b -= 32 * 128
   xm8[32 + b // 64] |= 1 << ((b % 64) // 2)
 return xi.to(torch.int32).to(dev).contiguous(), xw, torch.where(xm8 >= 2 ** 31, xm8 - 2 ** 32, xm8).to(torch.int32)
SP_LO = 216
def _sp_stage(k):
 sh0 = k.shape[:-2]
 k = k.reshape(-1, 16, 2304)
 nq = k.shape[0]
 f = (k[..., 2048:].reshape(nq, 16, 32, 8).to(torch.int64) + 0x6E8) & 31
 pair = f[..., 0::2] | (f[..., 1::2] << 16)
 own = pair[..., 0] | (pair[..., 1] << 5) | (pair[..., 2] << 10)
 own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
 p3l = pair[..., 3] & 31
 p3h = pair[..., 3] >> 16
 own = own | ((p3l >> 4) << 3) | ((p3h >> 4) << 19)
 by = ((p3l & 15) | ((p3h & 15) << 4)).to(torch.uint8).reshape(nq, 512)
 words = own.reshape(nq, 512)
 words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
 return torch.cat((k[..., :2048].reshape(nq, 32768), words.view(torch.uint8).reshape(nq, 2048), by), 1).reshape(*sh0, 35328).contiguous()
def _sp_expert(w, sf, gemm1, base, recs):
 sb, _, zero = _scales_e5m3(sf)
 si = sb.to(torch.int32)
 wn = (si + 0x6E8) >> 5
 bad = ((wn != 62) | (si < SP_LO)) & ~zero
 nt = w.shape[0] // 256
 su = sf.view(torch.uint8)
 def tiles(m):
  k = _pack_one_kp2(w, torch.where(m, su, torch.zeros_like(su)).view(sf.dtype), gemm1)
  return k.view(nt, 4, 16, 4, 2304).permute(2, 0, 1, 3, 4).reshape(16, nt, 16, 2304).contiguous()
 main = _sp_stage(tiles(~bad))
 if bool(bad.any()):
  for v in wn[bad].unique().tolist():
   kx = tiles(bad & (wn == v))
   st = _sp_stage(kx)
   nz = (kx[..., :2048] != 0).flatten(2).any(2)
   for c, t in nz.nonzero().tolist():
    recs.append((base + t, c, v, st[c, t].clone()))
 return main
def _sp_tables(recs, dev):
 recs.sort(key=lambda r: r[:3])
 n = len(recs)
 xi = torch.zeros(1537 + n, dtype=torch.int64)
 for r in recs:
  xi[r[0] + 1] += 1
 xi[:1537] = xi[:1537].cumsum(0)
 xw = torch.zeros(((n + 1) * 35328,), dtype=torch.uint8, device=dev)
 xm = torch.zeros(64, dtype=torch.int64)
 for i, r in enumerate(recs):
  xi[1537 + i] = r[1] | (r[2] << 4)
  xw[i * 35328:(i + 1) * 35328] = r[3]
  b = r[0]
  if b < 1024:
   xm[b // 32] |= 1 << (b % 32)
  else:
   b -= 1024
   xm[32 + b // 16] |= 1 << (b % 16)
 return xi.to(torch.int32).to(dev).contiguous(), xw, torch.where(xm >= 2 ** 31, xm - 2 ** 32, xm).to(torch.int32)
def prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
 assert w13.shape[0] == NLOC and w2.shape[0] == NLOC
 dev = w13.device
 w1p = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
 w2k = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
 w1kq = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
 w2kq = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
 pi = _kq_pi(dev)
 pi2 = torch.cat((pi, pi + HID))
 w1mid = torch.empty((NLOC, 128, 64, 2304), dtype=torch.uint8, device=dev)
 w2mid = torch.empty((NLOC, 64, 64, 2304), dtype=torch.uint8, device=dev)
 for e in range(NLOC):
  k1 = _pack_one_kp2(w13[e], w13_sf[e], True)
  w1p[e].copy_(k1)
  w1mid[e].copy_(_wpair(k1))
  k2 = _pack_one_kp2(w2[e], w2_sf[e], False)
  w2k[e].copy_(k2)
  w2mid[e].copy_(_wpair(k2))
  w2kq[e].copy_(k2)
  sfr = w13_sf[e].view(torch.uint8)[pi2].view(w13_sf.dtype)
  w1kq[e].copy_(_pack_one_kp2(w13[e][pi2], sfr, True))
 w1kq = w1kq.view(NLOC, 32, 4, 16, 4, 2304).permute(0, 3, 1, 2, 4, 5).contiguous()
 w2kq = w2kq.view(NLOC, 16, 4, 16, 4, 2304).permute(0, 3, 1, 2, 4, 5).contiguous()
 spr = []
 for e in range(NLOC):
  sfr = w13_sf[e].view(torch.uint8)[pi2].view(w13_sf.dtype)
  w1kq.view(NLOC, 16, 32, 36864)[e, :, :, :35328].copy_(_sp_expert(w13[e][pi2], sfr, True, e * 32, spr))
  w2kq.view(NLOC, 16, 16, 36864)[e, :, :, :35328].copy_(_sp_expert(w2[e], w2_sf[e], False, 1024 + e * 16, spr))
 xi2, xw2, xm2 = _sp_tables(spr, dev)
 w1m = torch.zeros((NLOC, 64, 8, 35328), dtype=torch.uint8, device=dev)
 w2m = torch.zeros((NLOC, 32, 8, 35328), dtype=torch.uint8, device=dev)
 sc8r = []
 for e in range(NLOC):
  w1m[e, :, :, :2 * SC8_HC].copy_(_sc8_expert(w13[e], w13_sf[e], True, e * 128, sc8r))
  w2m[e, :, :, :2 * SC8_HC].copy_(_sc8_expert(w2[e], w2_sf[e], False, NLOC * 128 + e * 64, sc8r))
 xi, xw, xm8 = _sc8_tables(sc8r, dev)
 w1m = w1m.permute(0, 2, 1, 3).contiguous()
 w2m = w2m.permute(0, 2, 1, 3).contiguous()
 del w1mid, w2mid
 state = {
"w1m": w1m, "w2m": w2m, "xi": xi, "xw": xw, "xm8": xm8, "xi2": xi2, "xw2": xw2, "xm2": xm2,
"gsc1c": (w13_gs.float() * 1024.0).contiguous(), "gsc2c": (w2_gs.float() * 1024.0).contiguous(),
"w1": w1p, "w1kq": w1kq, "w2kq": w2kq, "w2_kpm": w2k,
"gsc1": (w13_gs.float() * 128.0).contiguous(),
"gsc2": (w2_gs.float() * 128.0).contiguous(),
"normw": (1.0 + post_norm_w.float()).contiguous(),
"sched": torch.zeros(256, dtype=torch.int32, device=dev),
"counters": torch.zeros(192, dtype=torch.int32, device=dev),
"ssq": torch.zeros(SSQ_CAP, dtype=torch.float32, device=dev),
"no_ls": torch.empty(0, dtype=torch.int32, device=dev),
"dbg": torch.empty(0, dtype=torch.int64, device=dev),
}
 _moe_ext()
 torch.cuda.synchronize()
 return state
def moe_buffers(M, state, dev, tks=False):
 P8 = M * 8
 pcap = P8 + 256
 if pcap > state["ssq"].numel():
  state["ssq"] = torch.zeros(pcap, dtype=torch.float32, device=dev)
 return {"pos_of_pair": torch.empty(P8, dtype=torch.int32, device=dev),
"sorted_tok": torch.empty(pcap, dtype=torch.int32, device=dev),
"xs": torch.empty((64, 32 * ((M + 7) // 8 * 8) if tks else pcap, 66 if 8 <= M < LARGE_MIN else 64), dtype=torch.bfloat16, device=dev),
"inter": torch.empty((64, pcap, 66), dtype=torch.bfloat16, device=dev),
"Y": torch.empty((pcap, HID), dtype=torch.float32, device=dev)}
def moe_run(phases, x, topk_ids, topk_weights, state, local_start, bufs, out, ids_flag=None, pn=None):
 if isinstance(local_start, torch.Tensor):
  ls_t, ls_v = local_start.to(torch.int32).reshape(-1), 0
 else:
  ls_t, ls_v = state["no_ls"], int(local_start)
 M = x.shape[0]
 Y = bufs["Y"]
 if (phases & 6) == 6 and LARGE_MIN <= M <= 2048 and (SPLIT_Q > 0 or SPLIT_H > 0):
  phases = phases | 16 | (SPLIT_Q << 8) | (SPLIT_H << 16)
 if GRID_OVERRIDE and x.shape[0] >= 64:
  phases = phases | (GRID_OVERRIDE << 24)
 w1 = state["w1m"] if 8 <= M < LARGE_MIN else (state["w1kq"] if M >= LARGE_MIN else state["w1"])
 w2 = state["w2_kpm"] if M < 8 else (state["w2m"] if M < LARGE_MIN else state["w2kq"])
 large = M >= 8
 _moe_ext().moe_forward(x, topk_ids, topk_weights, ls_t, ls_v, w1, w2, state["gsc1c" if large else "gsc1"],
state["gsc2c" if large else "gsc2"], state["normw"], state["sched"], state["counters"], state["ssq"],
bufs["pos_of_pair"], bufs["sorted_tok"], bufs["xs"], bufs["inter"], Y, out,
state["dbg"], phases, state["no_ls"] if ids_flag is None else ids_flag,
*(pn if pn is not None else (state["no_ls"],) * 3), state["xi"], state["xw"], state["xm8"], state["xi2"], state["xw2"], state["xm2"])
_MRM_CUDA = r"""
#define MT_ES 1
#define MT_LAYER 0
#define MT_REAL 1
#define MT_IE 1
#define MT_NSLOT 4
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
#ifndef MT_REAL
#define MT_REAL 0
#endif
#ifndef MT_STAMP
#define MT_STAMP 0
#endif
#ifndef MT_PK
#define MT_PK 0
#endif
#ifndef MT_WD
#define MT_WD 0
#endif
#ifndef MT_NS
#define MT_NS 64
#endif
#ifndef MT_NEV
#define MT_NEV 2
#endif
#ifndef MT_AA
#define MT_AA 0
#endif
#ifndef MT_UT
#define MT_UT 0
#endif
#ifndef MT_HQ
#define MT_HQ 1
#endif
#ifndef MT_IE
#define MT_IE 0
#endif
#ifndef MT_DW
#define MT_DW 0
#endif
#ifndef MT_LAYER
#define MT_LAYER 0
#endif
#ifndef MT_TQ
#define MT_TQ 0
#endif
#ifndef MT_TQD
#define MT_TQD 2
#endif
#ifndef MT_SMX
#define MT_SMX 0
#endif
#ifndef MT_ER
#define MT_ER 0
#endif
#ifndef MT_PF
#define MT_PF 0
#endif
#ifndef MT_ES
#define MT_ES 0
#endif
#ifndef MT_NSLOT
#define MT_NSLOT 4
#endif
namespace mt {
constexpr int H = 4096;
constexpr int UNIT = 35840;
constexpr int OFF_OWN = 32768, OFF_SH = OFF_OWN + 2048;
struct Sc5 { uint32_t own, sh0, sh1, r0, r1, cc; };
constexpr int UG1 = 512;
constexpr int UPE = 768;
constexpr int NSLOT = MT_NSLOT;
constexpr int NGRP = 2;
constexpr int WPG = 8;
constexpr int NCW = NGRP * WPG;
constexpr int PWARP = NCW;
constexpr int EWARP = NCW + 1;
constexpr int RWARP = NCW + 2;
constexpr int NTHR = (NCW + 3) * 32;
constexpr int NEV = MT_NEV;
constexpr int NRQ = 32;
constexpr int OFF_PART = NSLOT * UNIT;
constexpr int OFF_HS = OFF_PART + NGRP * NEV * WPG * 512;
constexpr int OFF_PF = OFF_HS + (MT_DW ? 2 * 16384 : 0);
constexpr int OFF_XS = OFF_PF + (MT_PF ? NCW * 2048 : 0) + MT_SMX;
constexpr int OFF_HE = OFF_XS + (MT_LAYER ? 2 * H : 0);
constexpr int NHE = 3;
constexpr int SMEM_DYN = OFF_HE + (MT_ES ? NHE * 16384 : 0);
static_assert(OFF_HE % 128 == 0, "he align");
static_assert(!MT_ES || (MT_HQ && !MT_DW && !MT_PF), "ES needs HQ, no DW / PF");
static_assert(SMEM_DYN <= 227 * 1024 - 3072, "dynamic smem");
static_assert(NSLOT % NGRP == 0, "full-barrier parity: each slot must belong to one consumer group");
static_assert(!MT_DW || MT_HQ, "DW needs HQ");
constexpr int CSET = 64;
constexpr int C_TICK = 0, C_DONE = 1, C_G1 = 32;
constexpr int C_ARR = 128, C_FSEEN = 129;
constexpr int NST = MT_UT ? 288 : 24;
static_assert(!MT_IE || MT_HQ, "IE needs HQ");
struct Params {
const uint8_t* wq;
const uint8_t* xsc;
const __nv_bfloat16* x;
const int* ids;
const float* tw;
const float* normw;
const float* gs1;
const float* gs2;
__nv_bfloat16* hbuf;
int* epoch;
float* Y;
float* ssq;
int* cnt;
__nv_bfloat16* out;
long long* dbg;
int spct;
uint32_t m16;
const int* ids_flag;
int* idsf_w;
const int* topk;
const int* ls_ptr;
const float* pn_acc;
const float* pn_g;
const int* pos;
float* Yl;
float* ssql;
};
struct UInfo { int g2; int ei; int idx; };
struct Meta { int u; int j; };
DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
DEVI bool mbar_try(uint32_t b, uint32_t ph) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
DEVI bool mbar_test(uint32_t b, uint32_t ph) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(b), "r"(ph) : "memory");
return ok != 0;
}
DEVI void mbar_wait(uint32_t b, uint32_t ph) { while (!mbar_try(b, ph)) {} }
constexpr long long WD_LIM = 4000000;
DEVI void wd_hit(long long* wd, long long& n, int loc, long long a, long long b2, long long c2, long long d) {
if (MT_WD && wd && ++n == WD_LIM) {
volatile long long* v = wd;
v[1] = a; v[2] = b2; v[3] = c2; v[4] = d; v[5] = clock64();
__threadfence_system();
v[0] = loc;
__threadfence_system();
}
}
DEVI void pk_rec(long long* wd, int loc, long long a, long long b2, long long c2, long long d) {
if (MT_PK && wd) {
volatile long long* v = wd;
v[1] = a; v[2] = b2; v[3] = c2; v[4] = d; v[0] = loc;
}
}
DEVI void mbar_wait_wd(uint32_t b, uint32_t ph, long long* wd, int loc, long long a, long long b2) {
pk_rec(wd, loc, a, b2, ph, 0);
long long n = 0;
while (!mbar_try(b, ph)) wd_hit(wd, n, loc, a, b2, ph, 0);
}
DEVI void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
DEVI void mbar_expect(uint32_t b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
DEVI void bulk_copy(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void bulk_copy_nh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI int ld_acq(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
DEVI uint2 ldcg2(const void* p) {
uint2 v;
asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
DEVI uint2 ldnc2(const void* p) {
uint2 v;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
DEVI ulonglong2 ldcg2q(const void* p) {
ulonglong2 v;
asm volatile("ld.global.cg.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
return v;
}
DEVI void sth(void* p, unsigned long long v) { asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
DEVI uint4 ldcg4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
DEVI void st_rel_cta(int* p, int v) { asm volatile("st.release.cta.shared.b32 [%0], %1;" :: "r"(su32(p)), "r"(v) : "memory"); }
DEVI int ld_acq_cta(const int* p) {
int v;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(v) : "r"(su32(p)) : "memory");
return v;
}
DEVI UInfo udec(int u, int D) {
UInfo r;
const int L = D > 2 ? 2 : D - 1;
const int a0 = (L + 1) * UG1;
if (u < a0) { r.g2 = 0; r.ei = u >> 9; r.idx = u & (UG1 - 1); return r; }
const int v = u - a0;
const int nb = D - L - 1;
if (v < nb * UPE) {
const int bb = v / UPE;
const int w = v - bb * UPE;
if (w < UG1) { r.g2 = 0; r.ei = L + 1 + bb; r.idx = w; }
else { r.g2 = 1; r.ei = bb; r.idx = w - UG1; }
} else {
const int v2 = v - nb * UPE;
r.g2 = 1; r.ei = D - L - 1 + (v2 >> 8); r.idx = v2 & 255;
}
return r;
}
struct Smem {
uint64_t full[NSLOT];
uint64_t empty[NSLOT];
uint64_t rfull[NGRP][NEV];
uint64_t rfree[NGRP][NEV];
uint64_t hbar;
int hready;
int uj[NSLOT];
int tq[4];
int tcons;
int g2need[NCW];
int unit[NSLOT];
Meta meta[NGRP][NEV];
int rq[NRQ];
int rq_tail;
int rq_done;
int ids[8];
int posv[8];
float red[16];
float tw[8];
int elist[8];
int epair[8];
float gs1[32];
float gs2[32];
int D;
int par;
int ep;
__align__(16) float side[NSLOT][16];
__align__(16) float evnw[NGRP][NEV][16];
};
DEVI uint32_t bmul_lo(uint32_t a, uint32_t s) {
__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
__nv_bfloat162 r = __hmul2(av, __low2bfloat162(sv));
return *reinterpret_cast<uint32_t*>(&r);
}
DEVI uint32_t bmul_hi(uint32_t a, uint32_t s) {
__nv_bfloat162 av = *reinterpret_cast<__nv_bfloat162*>(&a);
__nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
__nv_bfloat162 r = __hmul2(av, __high2bfloat162(sv));
return *reinterpret_cast<uint32_t*>(&r);
}
DEVI void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_z(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
: "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
DEVI void load_bc_x(uint2 (&bc)[2], const __nv_bfloat16* row, int sidx, int lane) {
const __nv_bfloat16* src = row + 256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2);
bc[0] = ldnc2(src);
bc[1] = ldnc2(src + 32);
}
DEVI void load_bc_s(uint2 (&bc)[2], const __nv_bfloat16* row, int sidx, int lane) {
const __nv_bfloat16* src = row + 256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2);
bc[0] = *reinterpret_cast<const uint2*>(src);
bc[1] = *reinterpret_cast<const uint2*>(src + 32);
}
DEVI bool ldh_try(uint2 (&bc)[2], const unsigned long long* hq, int sidx, int lane, uint32_t tag) {
const unsigned long long* src = hq + ((256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1);
const ulonglong2 a = ldcg2q(src);
const ulonglong2 b = ldcg2q(src + 16);
bc[0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
bc[1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
return (uint32_t)(a.x >> 32) == tag && (uint32_t)(a.y >> 32) == tag && (uint32_t)(b.x >> 32) == tag && (uint32_t)(b.y >> 32) == tag;
}
DEVI void pf_issue(uint8_t* buf, const unsigned long long* hq, int wig, int lane) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const unsigned long long* src = hq + ((256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1);
const uint32_t d = su32(buf + lane * 64 + hf * 32);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 16), "l"(src + 16) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
DEVI bool pf_take(uint2 (&bc)[2][2], const uint8_t* buf, int lane, uint32_t tag) {
asm volatile("cp.async.wait_all;" ::: "memory");
bool ok = true;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(buf + lane * 64 + hf * 32);
const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(buf + lane * 64 + hf * 32 + 16);
bc[hf][0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
bc[hf][1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
ok = ok && (uint32_t)(a.x >> 32) == tag && (uint32_t)(a.y >> 32) == tag && (uint32_t)(b.x >> 32) == tag && (uint32_t)(b.y >> 32) == tag;
}
return ok;
}
DEVI void load_bc_h(uint2 (&bc)[2], const __nv_bfloat16* row, int sidx, int lane) {
const __nv_bfloat16* src = row + 256 * sidx + 64 * (lane & 3) + 4 * (lane >> 2);
bc[0] = ldcg2(src);
bc[1] = ldcg2(src + 32);
}
DEVI void unit_load(uint4 (&qq)[2][4], uint2 (&svv)[2], const uint8_t* slot, int wig, int lane) {
svv[0] = *reinterpret_cast<const uint2*>(slot + OFF_OWN + wig * 256 + 8 * lane);
svv[1].x = *reinterpret_cast<const uint32_t*>(slot + OFF_SH + wig * 128 + 4 * lane);
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const uint8_t* sl = slot + (2 * wig + hf) * 2048;
#pragma unroll
for (int i = 0; i < 4; ++i) qq[hf][i] = *reinterpret_cast<const uint4*>(sl + 512 * i + 16 * lane);
}
}
DEVI uint32_t sc5_pair(uint32_t w, uint32_t r, uint32_t cc) { return (__funnelshift_r(w, w, r) & 0x01F001F0u) | cc; }
template <bool REG, class XF>
DEVI void unit_compute_t(float (&acc)[4], const uint8_t* slot, const uint4 (&qreg)[2][4], const uint2 (&sreg)[2], const uint2 (&bc)[2][2], int wig, int lane, uint32_t m16, XF xf, const Sc5& z5) {
float a8[8][4];
uint32_t SS[2][4];
const uint2 ow = REG ? sreg[0] : *reinterpret_cast<const uint2*>(slot + z5.own);
const uint32_t sh0 = REG ? sreg[1].x : *reinterpret_cast<const uint32_t*>(slot + z5.sh0);
if (__builtin_expect((sh0 & 8u) != 0, 0)) {
const uint8_t* xs = xf() + (size_t)wig * 512 + 8 * lane;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const uint2 sv = *reinterpret_cast<const uint2*>(xs + hf * 256);
SS[hf][0] = __byte_perm(sv.x, 0, 0x4240) * m16 + 0x6E806E80u;
SS[hf][1] = __byte_perm(sv.x, 0, 0x4341) * m16 + 0x6E806E80u;
SS[hf][2] = __byte_perm(sv.y, 0, 0x4240) * m16 + 0x6E806E80u;
SS[hf][3] = __byte_perm(sv.y, 0, 0x4341) * m16 + 0x6E806E80u;
}
} else {
SS[0][0] = (ow.x & 0x01F001F0u) | z5.cc;
SS[0][1] = sc5_pair(ow.x, 5u, z5.cc);
SS[0][2] = sc5_pair(ow.x, 10u, z5.cc);
SS[1][0] = (ow.y & 0x01F001F0u) | z5.cc;
SS[1][1] = sc5_pair(ow.y, 5u, z5.cc);
SS[1][2] = sc5_pair(ow.y, 10u, z5.cc);
SS[0][3] = (sh0 & 0x01F001F0u) | z5.cc;
SS[1][3] = sc5_pair(sh0, 5u, z5.cc);
}
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const uint8_t* sl = slot + (2 * wig + hf) * 2048;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint4 q = REG ? qreg[hf][i] : *reinterpret_cast<const uint4*>(sl + 512 * i + 16 * lane);
const uint32_t s5 = SS[hf][i];
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const uint32_t w = (&q.x)[jj];
#if MT_REAL
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(w, w, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(w, w, 6) & 0x81C081C0u;
const uint32_t r3 = ((w & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
const uint32_t a0 = bmul_lo(r0, s5), a1 = bmul_hi(r1, s5), a2 = bmul_lo(r2, s5), a3 = bmul_hi(r3, s5);
#else
const uint32_t a0 = (w >> 9) | 0x3f803f80u, a1 = w | 0x3f803f80u, a2 = (w >> 3) | 0x3f803f80u, a3 = (w >> 6) | 0x3f803f80u;
#endif
const int t = 4 * i + jj;
if (hf == 0 && t < 8) mma_z(a8[t & 7], a0, a1, a2, a3, bc[hf][t >> 3].x, bc[hf][t >> 3].y);
else mma_bf16(a8[t & 7], a0, a1, a2, a3, bc[hf][t >> 3].x, bc[hf][t >> 3].y);
}
}
}
const int qq = lane & 3;
const float l0 = a8[0][0] + a8[1][1], l1 = a8[2][0] + a8[3][1], l2 = a8[4][0] + a8[5][1], l3 = a8[6][0] + a8[7][1];
const float h0 = a8[0][2] + a8[1][3], h1 = a8[2][2] + a8[3][3], h2 = a8[4][2] + a8[5][3], h3 = a8[6][2] + a8[7][3];
float vl = qq == 0 ? l0 : (qq == 1 ? l1 : (qq == 2 ? l2 : l3));
float vh = qq == 0 ? h0 : (qq == 1 ? h1 : (qq == 2 ? h2 : h3));
vl += __shfl_xor_sync(0xffffffffu, vl, 1);
vh += __shfl_xor_sync(0xffffffffu, vh, 1);
vl += __shfl_xor_sync(0xffffffffu, vl, 2);
vh += __shfl_xor_sync(0xffffffffu, vh, 2);
acc[0] = qq == 0 ? vl : 0.f;
acc[1] = 0.f;
acc[2] = qq == 0 ? vh : 0.f;
acc[3] = 0.f;
}
template <class XF>
DEVI void unit_compute_bc(float (&acc)[4], const uint8_t* slot, const uint2 (&bc)[2][2], int wig, int lane, uint32_t m16, XF xf, const Sc5& z5) {
uint4 qq[2][4];
uint2 svv[2];
unit_compute_t<false>(acc, slot, qq, svv, bc, wig, lane, m16, xf, z5);
}
__global__ void __launch_bounds__(NTHR, 1) mt_kernel(const Params p) {
extern __shared__ __align__(128) uint8_t dsm[];
__shared__ Smem s;
const int tid = threadIdx.x;
const int warp = tid >> 5;
const int lane = tid & 31;
const int G = gridDim.x;
const int c = blockIdx.x;
long long* st = (MT_STAMP && p.dbg) ? p.dbg + (size_t)c * NST : nullptr;
long long* wd = ((MT_WD || MT_PK) && p.dbg && (threadIdx.x & 31) == 0) ? p.dbg + ((size_t)c * 20 + (threadIdx.x >> 5)) * 8 : nullptr;
long long wdn = 0;
if (MT_STAMP && st && tid == 0) st[0] = gtime();
uint8_t* ring = dsm;
float* part = reinterpret_cast<float*>(dsm + OFF_PART);
if (tid == 0) {
for (int i = 0; i < NSLOT; ++i) { mbar_init(su32(&s.full[i]), 1); mbar_init(su32(&s.empty[i]), MT_AA ? WPG * 32 : WPG); }
for (int g = 0; g < NGRP; ++g)
for (int i = 0; i < NEV; ++i) { mbar_init(su32(&s.rfull[g][i]), MT_AA ? WPG * 32 : WPG); mbar_init(su32(&s.rfree[g][i]), MT_AA ? 32 : 1); }
s.rq_tail = 0;
s.rq_done = 0;
mbar_init(su32(&s.hbar), 1);
s.hready = 0;
for (int i = 0; i < NSLOT; ++i) s.uj[i] = -1;
for (int i = 0; i < 4; ++i) s.tq[i] = -1;
s.tcons = 0;
for (int i = 0; i < NCW; ++i) s.g2need[i] = 0;
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#if !MT_LAYER
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
if (warp == 1) {
#if MT_LAYER
if (lane == 0) { while (ld_acq(p.ids_flag) == 0) __nanosleep(32); }
__syncwarp();
unsigned arr = 0u;
if (lane == 0) {
arr = atomicInc(reinterpret_cast<unsigned*>(p.cnt + C_ARR), (unsigned)G * 16777216u - 1u);
if (atomicAdd(p.cnt + C_FSEEN, 1) == G - 1) { p.cnt[C_FSEEN] = 0; *reinterpret_cast<volatile int*>(p.idsf_w) = 0; }
}
const int ep = (int)(__shfl_sync(0xffffffffu, arr, 0) / (unsigned)G);
const int lsv = p.ls_ptr ? __ldcg(p.ls_ptr) : 0;
int id = -1;
float tv = 0.f;
if (lane < 8) id = (__ldcg(p.topk + lane) - lsv) & 255;
#else
const int ep = p.epoch[0];
int id = -1;
float tv = 0.f;
if (lane < 8) { id = p.ids[lane]; tv = p.tw[lane]; }
#endif
const bool loc = lane < 8 && (unsigned)id < 32u;
const unsigned bal = __ballot_sync(0xffffffffu, loc);
unsigned emask = 0u;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int ik = __shfl_sync(0xffffffffu, id, k);
if ((bal >> k) & 1u) emask |= 1u << ik;
}
if (lane < 8) { s.ids[lane] = loc ? id : -1; s.tw[lane] = tv; }
if (loc) {
const int ei = __popc(emask & ((1u << id) - 1u));
s.elist[ei] = id;
s.epair[ei] = lane;
}
if (lane == 0) { s.D = __popc(emask); s.ep = ep; s.par = ep & 1; }
} else if (warp == 2) {
s.gs1[lane] = p.gs1[lane];
s.gs2[lane] = p.gs2[lane];
}
__syncthreads();
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int D = s.D;
const int par = s.par;
const int cb = par * CSET;
const int ob = (par ^ 1) * CSET;
const int U = D * UPE;
if (MT_STAMP && st && tid == 0) st[1] = gtime();
if (c == G - 1 && warp == 3) {
p.cnt[ob + lane] = 0; p.cnt[ob + 32 + lane] = 0;
p.ssq[ob + lane] = 0.f; p.ssq[ob + 32 + lane] = 0.f;
}
if (warp == PWARP) {
if (lane == 0) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
int j = 0;
int nt = 0;
auto issue = [&](int u) {
const int sl = j % NSLOT;
if (j >= NSLOT) mbar_wait_wd(su32(&s.empty[sl]), ((j / NSLOT) + 1) & 1, wd, 1, j, u);
if (u < 0) { s.unit[sl] = -1; if (MT_PF) *reinterpret_cast<volatile int*>(&s.uj[sl]) = (j << 14) | 1; mbar_arrive(su32(&s.full[sl])); ++j; return; }
const UInfo ui = udec(u, D);
const int e = s.elist[ui.ei];
s.unit[sl] = u;
if (MT_PF) *reinterpret_cast<volatile int*>(&s.uj[sl]) = (j << 14) | (u + 2);
const uint32_t fb = su32(&s.full[sl]);
mbar_expect(fb, ui.g2 ? UNIT + 64 : UNIT);
const uint8_t* src = p.wq + ((size_t)e * UPE + (ui.g2 ? UG1 + ui.idx : ui.idx)) * UNIT;
bulk_copy(su32(ring + (size_t)sl * UNIT), src, UNIT, fb, pol);
if (ui.g2) bulk_copy_nh(su32(&s.side[sl][0]), p.normw + ui.idx * 16, 64, fb);
if (MT_STAMP && st && j == 0) st[2] = gtime();
if (MT_UT && st && j < 32) { st[24 + j * 8] = u; st[24 + j * 8 + 1] = gtime(); }
++j;
};
const int S = min(U, ((U * p.spct) / 100 / G) * G);
for (int u = c; u < S; u += G) issue(u);
asm volatile("griddepcontrol.wait;" ::: "memory");
if (S < U && MT_TQ && MT_IE) {
int k = 0;
for (;;) {
int w;
while (((w = *reinterpret_cast<volatile int*>(&s.tq[k & 3])) >> 14) != k) {}
const int u = S + (w & 16383);
++k;
if (u >= U) break;
++nt;
issue(u);
*reinterpret_cast<volatile int*>(&s.tcons) = k;
}
} else if (S < U) {
unsigned r;
asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
for (;;) {
const int u = S + (int)r;
if (u >= U) break;
++nt;
asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
issue(u);
}
}
issue(-1);
issue(-1);
pk_rec(wd, 13, j, nt, 0, 0);
if (MT_STAMP && st) { st[12] = j; st[13] = nt; st[14] = 0; }
}
} else if (MT_TQ && MT_IE && warp == EWARP) {
if (lane == 0) {
const int S = min(U, ((U * p.spct) / 100 / G) * G);
if (S < U) {
for (int k = 0;; ++k) {
while (k - *reinterpret_cast<volatile int*>(&s.tcons) >= MT_TQD) __nanosleep(32);
unsigned r;
asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(p.cnt + cb + C_TICK) : "memory");
*reinterpret_cast<volatile int*>(&s.tq[k & 3]) = (k << 14) | (int)min(r, 16383u);
if (S + (int)r >= U) break;
}
}
}
} else if (warp == EWARP && !MT_IE) {
int ev0 = 0, ev1 = 0;
bool dn0 = false, dn1 = false;
int nq = 0;
while (!(dn0 && dn1)) {
wd_hit(wd, wdn, 4, ev0, ev1, dn0 * 2 + dn1, nq);
#pragma unroll
for (int g = 0; g < NGRP; ++g) {
if (g == 0 ? dn0 : dn1) continue;
const int ev = g == 0 ? ev0 : ev1;
const int pp = ev % NEV;
int rdy = mbar_test(su32(&s.rfull[g][pp]), (ev / NEV) & 1) ? 1 : 0;
rdy = __shfl_sync(0xffffffffu, rdy, 0);
if (!rdy) continue;
if (g == 0) ++ev0; else ++ev1;
pk_rec(wd, 4, ev0, ev1, g, nq);
const Meta m = s.meta[g][pp];
if (m.u < 0) { if (g == 0) dn0 = true; else dn1 = true; continue; }
const UInfo ui = udec(m.u, D);
const int e = s.elist[ui.ei];
const int pr = s.epair[ui.ei];
const float4* rb4 = reinterpret_cast<const float4*>(part) + (g * NEV + pp) * WPG * 32 + lane;
float4 av = rb4[0];
#pragma unroll
for (int w = 1; w < WPG; ++w) {
const float4 v = rb4[w * 32];
av.x += v.x; av.y += v.y; av.z += v.z; av.w += v.w;
}
const int gq = lane >> 2;
float nwa = 0.f, nwb = 0.f;
if (ui.g2) { nwa = s.evnw[g][pp][gq]; nwb = s.evnw[g][pp][gq + 8]; }
if (MT_AA) {
mbar_arrive(su32(&s.rfree[g][pp]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive(su32(&s.rfree[g][pp]));
}
if (!ui.g2) {
const float gs = s.gs1[e];
const float g0 = av.x * gs, u0 = av.z * gs;
const float v0 = g0 / (1.f + __expf(-g0)) * u0;
const float o0 = __shfl_xor_sync(0xffffffffu, v0, 4);
if ((lane & 3) == 0 && (gq & 1) == 0) {
__nv_bfloat162 pk = __floats2bfloat162_rn(v0, o0);
if (MT_HQ) {
const unsigned long long wv = ((unsigned long long)((uint32_t)s.ep + 1u) << 32) | *reinterpret_cast<uint32_t*>(&pk);
sth(reinterpret_cast<unsigned long long*>(p.hbuf) + (size_t)e * (H / 2) + ui.idx * 4 + (gq >> 1), wv);
} else {
*reinterpret_cast<__nv_bfloat162*>(p.hbuf + (size_t)e * H + ui.idx * 8 + gq) = pk;
}
}
__syncwarp();
if (!MT_HQ && lane == 0) {
pk_rec(wd, 5, nq, 0, 0, 0);
{ long long n5 = 0; while (nq - ld_acq_cta(&s.rq_done) >= NRQ) wd_hit(wd, n5, 5, nq, 0, 0, 0); }
s.rq[nq & (NRQ - 1)] = e;
++nq;
st_rel_cta(&s.rq_tail, nq);
}
__syncwarp();
} else {
const float gs = s.gs2[e];
const int r0 = ui.idx * 16 + gq, r1 = r0 + 8;
const float y0 = av.x * nwa * gs, y1 = av.z * nwb * gs;
float q0 = y0 * y0 + y1 * y1;
if ((lane & 3) == 0) {
if (MT_LAYER) { p.Yl[(size_t)s.posv[pr] * H + r0] = y0; p.Yl[(size_t)s.posv[pr] * H + r1] = y1; }
else { p.Y[(size_t)pr * H + r0] = y0; p.Y[(size_t)pr * H + r1] = y1; }
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o);
if (lane == 0) { if (MT_LAYER) atomicAdd(p.ssql + s.posv[pr], q0); else atomicAdd(p.ssq + cb + pr * 8 + (ui.idx & 7), q0); }
__syncwarp();
}
if (MT_UT && st && lane == 0 && m.j < 32) st[24 + m.j * 8 + 5] = gtime();
}
}
__threadfence();
__syncwarp();
if (lane == 0) {
atomicAdd(p.cnt + cb + C_DONE, 1);
pk_rec(wd, 14, ev0, ev1, nq, 0);
st_rel_cta(&s.rq_tail, nq | (1 << 30));
}
if (MT_STAMP && st && lane == 0) st[6] = gtime();
} else if (warp == RWARP) {
#if MT_ES
if (D > 0) {
const uint32_t tag = (uint32_t)s.ep + 1u;
const int k0 = D > NHE ? D - NHE : 0;
int hph = 0;
int rmask = 0;
for (int k = k0; k < D; ++k) {
const unsigned long long* src = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[k] * (H / 2);
uint8_t* dst = dsm + OFF_HE + (k - k0) * 16384;
{
int lz = 0;
if (lane == 0) { while ((uint32_t)(ldcg2q(src + (H / 2) - 2).y >> 32) != tag) __nanosleep(512); lz = 1; }
(void)__shfl_sync(0xffffffffu, lz, 0);
}
for (;;) {
const ulonglong2 v0 = ldcg2q(src + lane * 64);
const ulonglong2 v1 = ldcg2q(src + lane * 64 + 62);
const bool sok = (uint32_t)(v0.x >> 32) == tag && (uint32_t)(v0.y >> 32) == tag && (uint32_t)(v1.x >> 32) == tag && (uint32_t)(v1.y >> 32) == tag;
if (__all_sync(0xffffffffu, sok)) break;
__nanosleep(256);
}
for (;;) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) { mbar_expect(su32(&s.hbar), 16384); bulk_copy_nh(su32(dst), src, 16384, su32(&s.hbar)); }
mbar_wait(su32(&s.hbar), hph);
hph ^= 1;
bool ok = true;
const ulonglong2* w = reinterpret_cast<const ulonglong2*>(dst) + lane;
#pragma unroll 8
for (int i = 0; i < 32; ++i) {
const ulonglong2 v = w[i * 32];
ok = ok && (uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag;
}
if (__all_sync(0xffffffffu, ok)) break;
__nanosleep(256);
}
rmask |= 1 << (k - k0);
__syncwarp();
if (lane == 0) st_rel_cta(&s.hready, rmask);
}
}
#endif
if (MT_DW) {
const uint32_t tag = (uint32_t)s.ep + 1u;
uint8_t* hsb = dsm + OFF_HS;
int hph = 0;
for (int k = 0; k < D; ++k) {
for (;;) {
int mn = 1 << 30;
if (lane < NCW) mn = ld_acq_cta(&s.g2need[lane]);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
if (mn >= k - 1) break;
__nanosleep(128);
}
const unsigned long long* src = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[k] * (H / 2);
if (lane == 0) {
for (;;) {
const ulonglong2 v = ldcg2q(src + 2046);
if ((uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag) break;
__nanosleep(256);
}
}
__syncwarp();
uint8_t* dst = hsb + (k & 1) * 16384;
for (;;) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if (lane == 0) { mbar_expect(su32(&s.hbar), 16384); bulk_copy_nh(su32(dst), src, 16384, su32(&s.hbar)); }
mbar_wait(su32(&s.hbar), hph);
hph ^= 1;
bool ok = true;
const ulonglong2* w = reinterpret_cast<const ulonglong2*>(dst) + lane;
#pragma unroll 8
for (int i = 0; i < 32; ++i) {
const ulonglong2 v = w[i * 32];
ok = ok && (uint32_t)(v.x >> 32) == tag && (uint32_t)(v.y >> 32) == tag;
}
if (__all_sync(0xffffffffu, ok)) break;
__nanosleep(512);
}
__syncwarp();
if (lane == 0) st_rel_cta(&s.hready, k + 1);
}
} else if (!MT_HQ && lane == 0) {
int head = 0;
int cntv[8];
#pragma unroll
for (int k = 0; k < 8; ++k) cntv[k] = 0;
for (;;) {
const int tv = ld_acq_cta(&s.rq_tail);
wd_hit(wd, wdn, 6, tv, head, 0, 0);
const int t = tv & ((1 << 30) - 1);
if (t != head) {
for (int k = head; k < t; ++k) {
const int e = s.rq[k & (NRQ - 1)];
#pragma unroll
for (int q = 0; q < 8; ++q) if (q < D && s.elist[q] == e) cntv[q] += 1;
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
for (int q = 0; q < 8; ++q) {
if (cntv[q]) {
if (MT_STAMP && st && q == D - 1) st[15] = gtime();
if (MT_UT && st) st[280 + q] = gtime();
atomicAdd(p.cnt + cb + C_G1 + s.elist[q], cntv[q]);
cntv[q] = 0;
}
}
head = t;
st_rel_cta(&s.rq_done, head);
pk_rec(wd, 6, t, head, 0, 0);
} else if (tv >> 30) {
pk_rec(wd, 16, t, head, 0, 0);
break;
}
}
}
} else if (warp < NCW) {
const int grp = warp / WPG;
const int wig = warp % WPG;
const Sc5 z5 = {(uint32_t)(OFF_OWN + wig * 256 + 8 * lane), (uint32_t)(OFF_SH + wig * 128 + 4 * lane), 0u, 0u, 0u, p.m16 * 0x07C007C0u};
float acc[4];
int ev = 0;
int cseg = -1;
int bkind = -1;
int pfseg = -1;
uint8_t* pfb = dsm + OFF_PF + (size_t)warp * 2048;
uint2 bc[2][2];
#if MT_LAYER
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(dsm + OFF_XS);
asm volatile("griddepcontrol.wait;" ::: "memory");
{
const float4 pg0 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2);
const float4 pg1 = __ldg(reinterpret_cast<const float4*>(p.pn_g) + tid * 2 + 1);
const int psel = __ldcg(p.ids_flag + 8);
const float4* prow = reinterpret_cast<const float4*>(p.pn_acc + (size_t)(8 + psel) * H);
const float4 pv0 = __ldcg(prow + tid * 2), pv1 = __ldcg(prow + tid * 2 + 1);
float pss = pv0.x * pv0.x + pv0.y * pv0.y + pv0.z * pv0.z + pv0.w * pv0.w +
pv1.x * pv1.x + pv1.y * pv1.y + pv1.z * pv1.z + pv1.w * pv1.w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) pss += __shfl_xor_sync(0xffffffffu, pss, o);
if (lane == 0) s.red[warp] = pss;
if (tid < 8) s.posv[tid] = __ldcg(p.pos + tid);
asm volatile("bar.sync 3, %0;" :: "r"(NCW * 32) : "memory");
float ptot = 0.f;
#pragma unroll
for (int w = 0; w < NCW; ++w) ptot += s.red[w];
const float pr = rsqrtf(ptot * (1.f / 4096.f) + 1e-5f);
__nv_bfloat162 q0 = __floats2bfloat162_rn(pv0.x * pr * pg0.x, pv0.y * pr * pg0.y);
__nv_bfloat162 q1 = __floats2bfloat162_rn(pv0.z * pr * pg0.z, pv0.w * pr * pg0.w);
__nv_bfloat162 q2 = __floats2bfloat162_rn(pv1.x * pr * pg1.x, pv1.y * pr * pg1.y);
__nv_bfloat162 q3 = __floats2bfloat162_rn(pv1.z * pr * pg1.z, pv1.w * pr * pg1.w);
uint4 qv;
qv.x = *reinterpret_cast<uint32_t*>(&q0); qv.y = *reinterpret_cast<uint32_t*>(&q1);
qv.z = *reinterpret_cast<uint32_t*>(&q2); qv.w = *reinterpret_cast<uint32_t*>(&q3);
*reinterpret_cast<uint4*>(xs + tid * 8) = qv;
asm volatile("bar.sync 3, %0;" :: "r"(NCW * 32) : "memory");
}
if (D > 0) {
load_bc_s(bc[0], xs, 2 * wig, lane);
load_bc_s(bc[1], xs, 2 * wig + 1, lane);
bkind = 0;
}
#else
if (D > 0) {
load_bc_x(bc[0], p.x, 2 * wig, lane);
load_bc_x(bc[1], p.x, 2 * wig + 1, lane);
bkind = 0;
}
#endif
long long tfw = 0, tdep = 0, tcmp = 0, trf = 0;
int nun = 0;
for (int j = grp;; j += NGRP) {
const int sl = j % NSLOT;
long long t0 = 0;
if (MT_STAMP && st && wig == 0) t0 = clock64();
mbar_wait_wd(su32(&s.full[sl]), (j / NSLOT) & 1, wd, 7, j, nun);
if (MT_STAMP && st && wig == 0) tfw += clock64() - t0;
const int u = s.unit[sl];
if (u < 0) { pk_rec(wd, 15, j, nun, 0, 0); break; }
if (MT_STAMP && st && wig == 0 && lane == 0 && grp == 0) { const long long t = gtime(); if (nun == 0) st[3] = t; st[4] = t; }
if (MT_UT && st && wig == 0 && lane == 0 && j < 32) { st[24 + j * 8 + 2] = gtime(); st[24 + j * 8 + 6] = grp; }
const UInfo ui = udec(u, D);
const int seg = ui.g2 * 32 + ui.ei;
float nwa_e = 0.f, nwb_e = 0.f;
uint4 qq[2][4];
uint2 svv[2];
if (MT_ER && MT_IE) {
unit_load(qq, svv, ring + (size_t)sl * UNIT, wig, lane);
if (ui.g2 && wig == (ev & (WPG - 1))) { nwa_e = s.side[sl][lane >> 2]; nwb_e = s.side[sl][(lane >> 2) + 8]; }
if (MT_AA) {
mbar_arrive(su32(&s.empty[sl]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive(su32(&s.empty[sl]));
}
}
if (seg != cseg) {
cseg = seg;
long long t1 = 0;
if (MT_STAMP && st && wig == 0) t1 = clock64();
if (!ui.g2) {
if (bkind != 0) {
#if MT_LAYER
load_bc_s(bc[0], reinterpret_cast<const __nv_bfloat16*>(dsm + OFF_XS), 2 * wig, lane);
load_bc_s(bc[1], reinterpret_cast<const __nv_bfloat16*>(dsm + OFF_XS), 2 * wig + 1, lane);
#else
load_bc_x(bc[0], p.x, 2 * wig, lane);
load_bc_x(bc[1], p.x, 2 * wig + 1, lane);
#endif
bkind = 0;
}
} else {
const int e = s.elist[ui.ei];
pk_rec(wd, 9, j, e, 0, 0);
const bool stl = MT_STAMP && st && wig == 0 && lane == 0 && ui.ei == D - 1 && st[10] == 0;
if (stl) st[10] = gtime();
if (MT_DW) {
if (lane == 0) {
st_rel_cta(&s.g2need[warp], ui.ei);
while (ld_acq_cta(&s.hready) <= ui.ei) __nanosleep(32);
}
__syncwarp();
(void)ld_acq_cta(&s.hready);
const uint8_t* hsb = dsm + OFF_HS + (ui.ei & 1) * 16384;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int wi = (256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1;
const ulonglong2 a = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)wi * 8);
const ulonglong2 b = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)(wi + 16) * 8);
bc[hf][0] = make_uint2((uint32_t)a.x, (uint32_t)a.y);
bc[hf][1] = make_uint2((uint32_t)b.x, (uint32_t)b.y);
}
if (stl) st[11] = gtime();
} else if (MT_HQ) {
const unsigned long long* hq = reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)e * (H / 2);
const uint32_t tag = (uint32_t)s.ep + 1u;
bool got = false;
if (MT_PF && pfseg == seg) got = __all_sync(0xffffffffu, pf_take(bc, pfb, lane, tag));
if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 7] = MT_PF ? (got ? 1 : (pfseg == seg ? 2 : 3)) : 0;
pfseg = -1;
#if MT_ES
{
const int k0 = D > NHE ? D - NHE : 0;
const int sk = ui.ei - k0;
const int hr = sk >= 0 ? ld_acq_cta(&s.hready) : 0;
if (__all_sync(0xffffffffu, sk >= 0 && ((hr >> sk) & 1))) {
const uint8_t* hsb = dsm + OFF_HE + (size_t)sk * 16384;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int wi = (256 * (2 * wig + hf) + 64 * (lane & 3) + 4 * (lane >> 2)) >> 1;
const ulonglong2 x0 = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)wi * 8);
const ulonglong2 x1 = *reinterpret_cast<const ulonglong2*>(hsb + (size_t)(wi + 16) * 8);
bc[hf][0] = make_uint2((uint32_t)x0.x, (uint32_t)x0.y);
bc[hf][1] = make_uint2((uint32_t)x1.x, (uint32_t)x1.y);
}
got = true;
}
}
#endif
if (!got) for (;;) {
const bool ok0 = ldh_try(bc[0], hq, 2 * wig, lane, tag);
const bool ok1 = ldh_try(bc[1], hq, 2 * wig + 1, lane, tag);
if (__all_sync(0xffffffffu, ok0 && ok1)) break;
__nanosleep(MT_NS);
}
if (stl) st[11] = gtime();
} else {
const int* cp = p.cnt + cb + C_G1 + e;
if (lane == 0) { while (ld_acq(cp) < UG1) __nanosleep(MT_NS); }
if (stl) st[11] = gtime();
__syncwarp();
(void)ld_acq(cp);
const __nv_bfloat16* hr = p.hbuf + (size_t)e * H;
load_bc_h(bc[0], hr, 2 * wig, lane);
load_bc_h(bc[1], hr, 2 * wig + 1, lane);
}
bkind = 1;
}
if (MT_STAMP && st && wig == 0) tdep += clock64() - t1;
}
auto peek = [&]() {
if (!MT_PF || pfseg >= 0) return;
const int jn = j + NGRP;
int un = -2;
if (lane == 0) { const int w = *reinterpret_cast<volatile int*>(&s.uj[jn % NSLOT]); if ((w >> 14) == jn) un = (w & 16383) - 2; }
un = __shfl_sync(0xffffffffu, un, 0);
if (un < 0) return;
const UInfo un_i = udec(un, D);
const int sn = un_i.g2 * 32 + un_i.ei;
if (!un_i.g2 || sn == seg) return;
pf_issue(pfb, reinterpret_cast<const unsigned long long*>(p.hbuf) + (size_t)s.elist[un_i.ei] * (H / 2), wig, lane);
pfseg = sn;
};
peek();
if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 3] = gtime();
long long t2 = 0;
if (MT_STAMP && st && wig == 0) t2 = clock64();
auto xf5 = [&]() { return p.xsc + ((size_t)s.elist[ui.ei] * UPE + (ui.g2 ? UG1 + ui.idx : ui.idx)) * 4096; };
if (MT_ER && MT_IE) {
unit_compute_t<true>(acc, ring + (size_t)sl * UNIT, qq, svv, bc, wig, lane, p.m16, xf5, z5);
} else {
unit_compute_bc(acc, ring + (size_t)sl * UNIT, bc, wig, lane, p.m16, xf5, z5);
}
if (MT_STAMP && st && wig == 0) tcmp += clock64() - t2;
peek();
if (MT_UT && st && wig == 0 && lane == 0 && j < 32) st[24 + j * 8 + 4] = gtime();
const int pp = ev % NEV;
if (MT_IE) {
const int ew = ev & (WPG - 1);
float nwa = 0.f, nwb = 0.f;
if (MT_ER) { nwa = nwa_e; nwb = nwb_e; }
else if (wig == ew && ui.g2) { nwa = s.side[sl][lane >> 2]; nwb = s.side[sl][(lane >> 2) + 8]; }
reinterpret_cast<float4*>(part)[((grp * NEV + pp) * WPG + wig) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
if (MT_ER) {
} else if (MT_AA) {
mbar_arrive(su32(&s.empty[sl]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive(su32(&s.empty[sl]));
}
asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(WPG * 32) : "memory");
if (wig == ew) {
const int e = s.elist[ui.ei];
const int pr = s.epair[ui.ei];
const float4* rb4 = reinterpret_cast<const float4*>(part) + (grp * NEV + pp) * WPG * 32 + lane;
float4 av = rb4[0];
#pragma unroll
for (int w = 1; w < WPG; ++w) {
const float4 v = rb4[w * 32];
av.x += v.x; av.y += v.y; av.z += v.z; av.w += v.w;
}
const int gq = lane >> 2;
if (!ui.g2) {
const float gs = s.gs1[e];
const float g0 = av.x * gs, u0 = av.z * gs;
const float v0 = g0 / (1.f + __expf(-g0)) * u0;
const float o0 = __shfl_xor_sync(0xffffffffu, v0, 4);
if ((lane & 3) == 0 && (gq & 1) == 0) {
__nv_bfloat162 pk = __floats2bfloat162_rn(v0, o0);
const unsigned long long wv = ((unsigned long long)((uint32_t)s.ep + 1u) << 32) | *reinterpret_cast<uint32_t*>(&pk);
sth(reinterpret_cast<unsigned long long*>(p.hbuf) + (size_t)e * (H / 2) + ui.idx * 4 + (gq >> 1), wv);
}
} else {
const float gs = s.gs2[e];
const int r0 = ui.idx * 16 + gq, r1 = r0 + 8;
const float y0 = av.x * nwa * gs, y1 = av.z * nwb * gs;
float q0 = y0 * y0 + y1 * y1;
if ((lane & 3) == 0) {
if (MT_LAYER) { p.Yl[(size_t)s.posv[pr] * H + r0] = y0; p.Yl[(size_t)s.posv[pr] * H + r1] = y1; }
else { p.Y[(size_t)pr * H + r0] = y0; p.Y[(size_t)pr * H + r1] = y1; }
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o);
if (lane == 0) { if (MT_LAYER) atomicAdd(p.ssql + s.posv[pr], q0); else atomicAdd(p.ssq + cb + pr * 8 + (ui.idx & 7), q0); }
}
if (MT_UT && st && lane == 0 && j < 32) st[24 + j * 8 + 5] = gtime();
}
} else {
if (ev >= NEV) {
long long t3 = 0;
if (MT_STAMP && st && wig == 0) t3 = clock64();
mbar_wait_wd(su32(&s.rfree[grp][pp]), ((ev / NEV) + 1) & 1, wd, 10, j, ev);
if (MT_STAMP && st && wig == 0) trf += clock64() - t3;
}
reinterpret_cast<float4*>(part)[((grp * NEV + pp) * WPG + wig) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
if (wig == 0) {
if (lane < 16) s.evnw[grp][pp][lane] = s.side[sl][lane];
if (lane == 0) s.meta[grp][pp] = Meta{u, j};
}
if (MT_AA) {
mbar_arrive(su32(&s.rfull[grp][pp]));
mbar_arrive(su32(&s.empty[sl]));
} else {
__syncwarp();
if (lane == 0) { mbar_arrive(su32(&s.rfull[grp][pp])); mbar_arrive(su32(&s.empty[sl])); }
}
}
++ev;
++nun;
}
if (!MT_IE) {
const int pp = ev % NEV;
if (ev >= NEV) mbar_wait_wd(su32(&s.rfree[grp][pp]), ((ev / NEV) + 1) & 1, wd, 12, -1, ev);
if (wig == 0 && lane == 0) s.meta[grp][pp] = Meta{-1, 0};
if (MT_AA) {
mbar_arrive(su32(&s.rfull[grp][pp]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive(su32(&s.rfull[grp][pp]));
}
}
if (MT_DW && lane == 0) st_rel_cta(&s.g2need[warp], 1 << 20);
if (MT_STAMP && st && wig == 0 && lane == 0) {
const int o = grp ? 20 : 16;
st[o] = tfw; st[o + 1] = tdep; st[o + 2] = tcmp; st[o + 3] = trf;
if (grp == 0) { st[5] = gtime(); st[9] = nun; }
}
}
if (MT_LAYER) return;
__syncthreads();
if (tid == 0) {
pk_rec(wd, 11, 0, s.ep, cb, 0);
if (MT_IE) {
__threadfence();
atomicAdd(p.cnt + cb + C_DONE, 1);
if (MT_STAMP && st) st[6] = gtime();
}
{ long long n11 = 0; while (ld_acq(p.cnt + cb + C_DONE) < G) wd_hit(wd, n11, 11, ld_acq(p.cnt + cb + C_DONE), s.ep, cb, 0); }
if (MT_STAMP && st) st[7] = gtime();
if (c == 0) p.epoch[0] = s.ep + 1;
}
__syncthreads();
if (c < H / 32 && tid < 8) {
const int col = c * 32 + 4 * tid;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
float sc[8];
uint4 yv[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
sc[k] = 0.f;
yv[k] = make_uint4(0u, 0u, 0u, 0u);
if (s.ids[k] >= 0) {
const uint4 qa = ldcg4(p.ssq + cb + k * 8);
const uint4 qb = ldcg4(p.ssq + cb + k * 8 + 4);
const float qv = ((__uint_as_float(qa.x) + __uint_as_float(qa.y)) + (__uint_as_float(qa.z) + __uint_as_float(qa.w)))
+ ((__uint_as_float(qb.x) + __uint_as_float(qb.y)) + (__uint_as_float(qb.z) + __uint_as_float(qb.w)));
sc[k] = s.tw[k] * rsqrtf(qv * (1.0f / H) + 1e-8f);
yv[k] = ldcg4(p.Y + (size_t)k * H + col);
}
}
#pragma unroll
for (int k = 0; k < 8; ++k) {
o.x = fmaf(sc[k], __uint_as_float(yv[k].x), o.x); o.y = fmaf(sc[k], __uint_as_float(yv[k].y), o.y);
o.z = fmaf(sc[k], __uint_as_float(yv[k].z), o.z); o.w = fmaf(sc[k], __uint_as_float(yv[k].w), o.w);
}
__nv_bfloat162 lo = __floats2bfloat162_rn(o.x, o.y), hi = __floats2bfloat162_rn(o.z, o.w);
uint2 pk;
pk.x = *reinterpret_cast<uint32_t*>(&lo);
pk.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(p.out + col) = pk;
}
if (MT_STAMP && st && tid == 0) st[8] = gtime();
}
}
#if MT_LAYER
void mt_layer(torch::Tensor topk, torch::Tensor ids_flag, torch::Tensor ls, torch::Tensor pn_acc, torch::Tensor pn_g,
torch::Tensor pos, torch::Tensor wq, torch::Tensor xsc, torch::Tensor normw, torch::Tensor gs1, torch::Tensor gs2,
torch::Tensor cnt, torch::Tensor ssq_own, torch::Tensor hbuf, torch::Tensor Y, torch::Tensor ssq,
int64_t spct) {
static int nsm = 0;
if (nsm == 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
const cudaError_t e = cudaFuncSetAttribute(mt::mt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, mt::SMEM_DYN);
TORCH_CHECK(e == cudaSuccess, "mt smem attribute: ", cudaGetErrorString(e));
}
TORCH_CHECK(topk.size(0) == 1, "mt_layer: T == 1 only");
TORCH_CHECK(cnt.numel() >= mt::C_FSEEN + 1 && ssq_own.numel() >= 2 * mt::CSET, "mt_layer: scratch sizes");
mt::Params p = {};
p.wq = wq.data_ptr<uint8_t>();
p.xsc = xsc.data_ptr<uint8_t>();
p.normw = normw.data_ptr<float>();
p.gs1 = gs1.data_ptr<float>();
p.gs2 = gs2.data_ptr<float>();
p.hbuf = reinterpret_cast<__nv_bfloat16*>(hbuf.data_ptr());
p.ssq = ssq_own.data_ptr<float>();
p.cnt = cnt.data_ptr<int>();
p.dbg = nullptr;
p.spct = (int)spct;
p.m16 = 16u;
p.ids_flag = ids_flag.data_ptr<int>();
p.idsf_w = ids_flag.data_ptr<int>();
p.topk = topk.data_ptr<int>();
p.ls_ptr = ls.numel() > 0 ? ls.data_ptr<int>() : nullptr;
p.pn_acc = pn_acc.data_ptr<float>();
p.pn_g = pn_g.data_ptr<float>();
p.pos = pos.data_ptr<int>();
p.Yl = Y.data_ptr<float>();
p.ssql = ssq.data_ptr<float>();
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(nsm);
cfg.blockDim = dim3(mt::NTHR);
cfg.dynamicSmemBytes = mt::SMEM_DYN;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
const cudaError_t le = cudaLaunchKernelEx(&cfg, mt::mt_kernel, p);
TORCH_CHECK(le == cudaSuccess, "mt_layer launch: ", cudaGetErrorString(le));
}
#endif
std::vector<int64_t> mt_attrs() {
cudaFuncAttributes a;
cudaFuncGetAttributes(&a, mt::mt_kernel);
return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)mt::SMEM_DYN};
}
void mt_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wq, torch::Tensor xsc, torch::Tensor normw,
torch::Tensor gs1, torch::Tensor gs2, torch::Tensor cnt, torch::Tensor ssq, torch::Tensor hbuf,
torch::Tensor epoch, torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t spct, int64_t pdl) {
static int nsm = 0;
if (nsm == 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
const cudaError_t e = cudaFuncSetAttribute(mt::mt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, mt::SMEM_DYN);
TORCH_CHECK(e == cudaSuccess, "mt smem attribute: ", cudaGetErrorString(e));
}
TORCH_CHECK(x.size(0) == 1, "mt: M == 1 only");
TORCH_CHECK(cnt.numel() >= 2 * mt::CSET && ssq.numel() >= 2 * mt::CSET, "mt: scratch sizes");
mt::Params p;
p.wq = wq.data_ptr<uint8_t>();
p.xsc = xsc.data_ptr<uint8_t>();
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
p.ids = ids.data_ptr<int>();
p.tw = tw.data_ptr<float>();
p.normw = normw.data_ptr<float>();
p.gs1 = gs1.data_ptr<float>();
p.gs2 = gs2.data_ptr<float>();
p.hbuf = reinterpret_cast<__nv_bfloat16*>(hbuf.data_ptr());
p.epoch = epoch.data_ptr<int>();
p.Y = Y.data_ptr<float>();
p.ssq = ssq.data_ptr<float>();
p.cnt = cnt.data_ptr<int>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
p.dbg = dbg.numel() > 0 ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
p.spct = (int)spct;
p.m16 = 16u;
if (pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(nsm);
cfg.blockDim = dim3(mt::NTHR);
cfg.dynamicSmemBytes = mt::SMEM_DYN;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
const cudaError_t le = cudaLaunchKernelEx(&cfg, mt::mt_kernel, p);
TORCH_CHECK(le == cudaSuccess, "mt pdl launch: ", cudaGetErrorString(le));
} else {
mt::mt_kernel<<<nsm, mt::NTHR, mt::SMEM_DYN, at::cuda::getCurrentCUDAStream()>>>(p);
}
const cudaError_t e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "mt launch: ", cudaGetErrorString(e));
}
"""
_MRM_CPP = r"""
void mt_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wq, torch::Tensor xsc, torch::Tensor normw,
torch::Tensor gs1, torch::Tensor gs2, torch::Tensor cnt, torch::Tensor ssq, torch::Tensor hbuf,
torch::Tensor epoch, torch::Tensor Y, torch::Tensor out, torch::Tensor dbg, int64_t spct, int64_t pdl);
"""
_MRM_EXT = None
_MRM_SPCT = 10
def _mrm_ext():
 return _moe_ext()
_MRM_PLACE = {
0: ((15, 8, 7, 6), (31, 24, 23, 22)),
1: ((18, 11, 10, 9), (2, 27, 26, 25)),
2: ((21, 14, 13, 12), (5, 30, 29, 28)),
3: ((3, 1, 0, 4), (19, 17, 16, 20)),
}
def _mrm_place(code, reg, half):
 ps, pe1, pe0, pm = _MRM_PLACE[reg][half]
 return ((((code >> 3) & 1) << ps) | (((code >> 2) & 1) << pe1) | (((code >> 1) & 1) << pe0)
| ((code & 1) << pm))
def _mrm_e5m3(sf):
 v = sf.float()
 if torch.isnan(v).any() or torch.isinf(v).any():
  raise ValueError("non-finite block scale")
 neg = v < 0
 a = v.abs()
 zero = a == 0
 m, ex = torch.frexp(a)
 e5 = (ex - 1 + 22).to(torch.int32)
 frac = (m * 2 - 1) * 8
 m3 = frac.round().to(torch.int32)
 nz = ~zero
 if not bool((frac[nz] == m3[nz].float()).all()):
  raise ValueError("block scale not representable")
 if not bool(((e5[nz] >= 1) & (e5[nz] <= 30)).all()):
  raise ValueError("block scale out of range")
 b = torch.where(zero, torch.zeros_like(e5), (e5 << 3) | m3)
 return b.to(torch.uint8), neg, zero
def _mrm_units(w, sf, gemm1):
 rows = w.shape[0]
 sb, neg, zero = _mrm_e5m3(sf)
 codes = torch.stack((w & 0xF, w >> 4), -1).reshape(rows, HID)
 codes = torch.where(neg.repeat_interleave(16, dim=1), codes ^ 8, codes)
 codes = torch.where(zero.repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
 if gemm1:
  half = rows // 2
  codes = torch.cat((codes[:half].reshape(half // 8, 8, HID), codes[half:].reshape(half // 8, 8, HID)), 1)
  sb = torch.cat((sb[:half].reshape(half // 8, 8, HID // 16), sb[half:].reshape(half // 8, 8, HID // 16)), 1)
 nu = rows // 16
 c = codes.reshape(nu, 2, 8, 16, 4, 4, 4, 4).permute(0, 3, 5, 2, 4, 6, 1, 7).to(torch.int64)
 word = (_mrm_place(c[..., 0, 0], 0, 0) | _mrm_place(c[..., 0, 1], 0, 1)
| _mrm_place(c[..., 1, 0], 1, 0) | _mrm_place(c[..., 1, 1], 1, 1)
| _mrm_place(c[..., 0, 2], 2, 0) | _mrm_place(c[..., 0, 3], 2, 1)
| _mrm_place(c[..., 1, 2], 3, 0) | _mrm_place(c[..., 1, 3], 3, 1))
 word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).contiguous()
 word = word.view(torch.uint8).reshape(nu, 16, 2048)
 sc = sb.reshape(nu, 2, 8, 16, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6).reshape(nu, 16, 256)
 b = sc.reshape(nu, 16, 32, 8).to(torch.int64)
 f = (b + 0x6E8) & 31
 pr = f[..., [0, 1, 4, 5]] | (f[..., [2, 3, 6, 7]] << 16)
 own = pr[..., 0] | (pr[..., 1] << 5) | (pr[..., 2] << 10)
 own = ((own << 4) | (own >> 28)) & 0xFFFFFFFF
 raw = ((b < 216) & (b != 0)).flatten(1).any(1).to(torch.int64)
 sh = (pr[:, 0::2, :, 3] << 4) | (pr[:, 1::2, :, 3] << 9) | (raw[:, None, None] << 3)
 sw = torch.cat((own.reshape(nu, 8, 2, 32).permute(0, 1, 3, 2).reshape(nu, -1), sh.reshape(nu, -1)), 1)
 sw = torch.where(sw >= 2 ** 31, sw - 2 ** 32, sw).to(torch.int32).contiguous()
 return torch.cat((word.reshape(nu, 32768), sw.view(torch.uint8).reshape(nu, -1)), 1), sc.reshape(nu, 4096)
def _mrm_prep(state, weights):
 m = state["moe"]
 w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
 n = w13.shape[0]
 dev = w13.device
 wq = torch.empty((n, 768, 35840), dtype=torch.uint8, device=dev)
 xs = torch.empty((n, 768, 4096), dtype=torch.uint8, device=dev)
 for e in range(n):
  wq[e, :512], xs[e, :512] = _mrm_units(w13[e], w13_sf[e], True)
  wq[e, 512:], xs[e, 512:] = _mrm_units(w2[e], w2_sf[e], False)
 m["mrwq"] = wq
 m["mrsc"] = xs
 m["mrcnt"] = torch.zeros(160, dtype=torch.int32, device=dev)
 m["mrssq"] = torch.zeros(128, dtype=torch.float32, device=dev)
 m["mrh"] = torch.zeros((n, HID // 2), dtype=torch.int64, device=dev)
 _mrm_ext()
_TKS_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace cx40 {
__device__ __forceinline__ int kq_index(int f) {
  const int c = f & 63;
  return (f & ~63) | (16 * ((c >> 1) & 3) + 4 * (c >> 4) + 2 * ((c >> 3) & 1) + (c & 1));
}

__global__ void __launch_bounds__(256) tks_gather(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
    int* __restrict__ counters, int* __restrict__ pos_out,
    __nv_bfloat16* __restrict__ xs, int pcapx, int capx) {
  __shared__ int positions[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < 8) {
    const int expert = ids[t * 8 + tid] & 255;
    const int pos = expert < 32 ? ((expert << 16) | atomicAdd(counters + 160 + expert, 1)) : -1;
    positions[tid] = pos;
    pos_out[t * 8 + tid] = pos;
  }
  uint2 values[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = (j * 256 + tid) * 4;
    values[j] = make_uint2(
        *reinterpret_cast<const uint32_t*>(x + (size_t)t * 4096 + kq_index(c)),
        *reinterpret_cast<const uint32_t*>(x + (size_t)t * 4096 + kq_index(c + 2)));
  }
  __syncthreads();
  if (tid == 0) {
    int nonlocal_slots = 0;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) nonlocal_slots += positions[slot] < 0;
    if (nonlocal_slots) atomicAdd(counters + 129, nonlocal_slots);
  }
  #pragma unroll 1
  for (int slot = 0; slot < 8; ++slot) {
    const int pp = positions[slot];
    if (pp < 0) continue;
    const int pos = (pp >> 16) * capx + (pp & 65535);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = (j * 256 + tid) * 4;
      const size_t at = (((size_t)(c >> 8) * ((size_t)pcapx >> 3) + (size_t)(pos >> 3)) * 32
                         + (size_t)(((c >> 6) & 3) * 8 + (pos & 7))) * 64
                        + ((((c >> 3) & 7) ^ (pos & 7)) << 3) + (c & 4);
      *reinterpret_cast<uint2*>(xs + at) = values[j];
    }
  }
}
}

void cx40_tks_gather(torch::Tensor x, torch::Tensor ids, torch::Tensor counters,
                     torch::Tensor pos, torch::Tensor xs) {
  const int m = x.size(0);
  TORCH_CHECK(m >= 65 && m <= 256 && x.size(1) == 4096 && x.is_contiguous());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && ids.scalar_type() == at::kInt && ids.is_contiguous());
  TORCH_CHECK(ids.numel() == m * 8 && counters.numel() >= 192 && pos.numel() >= m * 8);
  TORCH_CHECK(xs.size(0) == 64 && xs.size(2) == 64 && xs.size(1) >= 32 * ((m + 7) & ~7));
  cx40::tks_gather<<<m, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids.data_ptr<int>(), counters.data_ptr<int>(),
      pos.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), xs.size(1), (m + 7) & ~7);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "standalone TKS gather: ", cudaGetErrorString(e));
}
"""
_TKS_CPP = "void cx40_tks_gather(torch::Tensor x, torch::Tensor ids, torch::Tensor counters, torch::Tensor pos, torch::Tensor xs);"
_MOE_PHASES = 7 | 8
def prepare(weights: Weights):
 sl = slice(0, NLOC)
 w = {k: weights[k][sl] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
 st = prepare_experts(w["w13"], w["w13_sf"], w["w13_gs"], w["w2"], w["w2_sf"], w["w2_gs"], weights["post_norm_w"])
 _mrm_prep({"moe": st}, w)
 dev = weights["w13"].device
 st["kq_pi"] = _kq_pi(dev).contiguous()
 st["epoch"] = torch.zeros(1, dtype=torch.int32, device=dev)
 torch.cuda.synchronize()
 return st
def kernel_fn(data: Inputs, state) -> torch.Tensor:
 cfg = data["config"]
 if cfg["local_start"] != 0 or cfg["local_count"] != NLOC:
  raise ValueError("prepared for experts [0, 32) only")
 x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
 M = x.shape[0]
 dev = x.device
 out = torch.empty((M, HID), dtype=torch.bfloat16, device=dev)
 if M == 1:
  Y = torch.empty((8, HID), dtype=torch.float32, device=dev)
  _moe_ext().mt_forward(x, ids, tw, state["mrwq"], state["mrsc"], state["normw"], state["gsc1c"], state["gsc2c"],
state["mrcnt"], state["mrssq"], state["mrh"], state["epoch"], Y, out, state["dbg"], _MRM_SPCT, 0)
  return out
 tks = 65 <= M <= 256
 bufs = moe_buffers(M, state, dev, tks)
 if tks:
  _moe_ext().cx40_tks_gather(x, ids, state["counters"], bufs["pos_of_pair"], bufs["xs"])
  moe_run(_MOE_PHASES | 32 | 64, x, ids, tw, state, 0, bufs, out)
 elif M >= LARGE_MIN:
  moe_run(_MOE_PHASES | 32, x.index_select(1, state["kq_pi"]), ids, tw, state, 0, bufs, out)
 else:
  moe_run(_MOE_PHASES, x, ids, tw, state, 0, bufs, out)
 return out
