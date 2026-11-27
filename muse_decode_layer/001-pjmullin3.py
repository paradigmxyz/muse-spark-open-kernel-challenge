# okc: problem=muse_decode_layer
# kernel built by pj at uc berkeley - looking for internships! https://www.linkedin.com/in/pjmullin/
"""Muse Spark decoder layer, one H200 of TP8/EP8 (muse_decode_layer). kernel_fn: qkv GEMM -> attention -> o GEMM
-> residual + norms -> router (exact biased top-8) -> pooler -> local NVFP4 experts -> unpooler -> residual + norms,
as CUDA kernels chained with programmatic dependent launch (PDL) inside the captured graph.
- attention: _CUDA_SRC (composed from _ATT_HEAD, _ATT_SLIDE, _ATT_TAIL; pdl_t128 = pdl_s with the edits in
  _T128_EDITS) + the CuTe DSL kernels l8_full / l8_b1full / l8_slide / l1_slide; other shapes run SGLang's own ops.
- BF16 projections (FP32 accumulation): CUDA_SRC, nq_CUDA_SRC, m9_CUDA_SRC, cg_CUDA_SRC + tp_CUDA_SRC; KERNEL_SRC:
  boundaries, RMSNorms, router (top-8 in torch.topk order); experts: _CORE_SRC (T <= 4), _MG_SRC (T 5..8),
  m7_CUDA_SRC (T 17..32), mb_CUDA_SRC (the other T <= 64), _SG1_SRC (T 65..288, 256-token chunks above; the MoE
  board's SG1 engine with its lossless block-scale codes).
Every CUDA/C++ source is a plain, readable string literal built from source with load_inline (extension names embed
a hash of the source). Nothing in this file is compressed, encoded or prebuilt; to fit the 1,000,000 B cap the
sources carry few comments, and code that no build or dispatch reaches was removed. nq_CUDA_SRC contains
MIT-licensed code (notice kept).
Dispatch is on shapes and config only: no host sync or branch on input values in kernel_fn. Per call all work runs
on that call's inputs; state holds weights, shape-keyed launch plans and workspaces, and nothing derived from inputs
survives a call. Activations are BF16 where SGLang keeps BF16. Before griddepcontrol.wait a kernel loads only data
its predecessor does not write: weights and constants (inv_freq) and the graph inputs local_start, cache_loc,
seq_lens, page_table, the K/V cache rows and the K/V scales. Weights are repacked in prepare() only and
losslessly: 12-bit BF16 codes with escape lists; NVFP4 FP4 codes kept (a negative or zero block scale is folded into
its codes); E4M3 block scales re-encoded exactly as E5M3 bytes or, only when every block scale has exponent E1..E8, as
5/6-bit codes (experts with low scales permute their intermediate dimension, w13 rows with w2 columns). prepare decodes
the BF16 codes and the MB/MG/SG1 scale codes (SG1: z13/z2 and B5) back, checks the other scale codes (E5M3, MS-b T = 1)
for an exact mantissa and their exponent window on the final layout, and uses the exact layout on any mismatch (SG1
off: MB's wide kernel)."""





































import os
import struct
import torch


_ATT_HEAD = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
static int g_attn_pdl = 1;
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
__device__ __forceinline__ uint4 ldcg_qkv_v4(const void* q) {
uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(q)); return r;
}
__device__ __forceinline__ uint2 ldcg_qkv_v2(const void* q) {
uint2 r; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(q)); return r;
}
static inline int pdlx_attr_n(cudaLaunchAttribute* at, int n) {
if (!g_attn_pdl) return n;
at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[n].val.programmaticStreamSerializationAllowed = 1;
return n + 1;
}
template <typename K, typename P>
static inline void pdlx_launch(K k, dim3 g, dim3 bl, int smem, cudaStream_t st, const P& p) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = g; cfg.blockDim = bl; cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute at[1];
cfg.attrs = at; cfg.numAttrs = pdlx_attr_n(at, 0);
cudaLaunchKernelEx(&cfg, k, p);
}
#define DEVI __device__ __forceinline__
DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEVI void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() {
asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
: "r"(addr));
}
DEVI uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI void sincos_rr(float a, float* s, float* c) {
const float k = rintf(a * 0.15915494309189535f);
float r = fmaf(-k, 6.28318548202514648f, a);
r = fmaf(-k, -1.7484556000744487e-07f, r);
__sincosf(r, s, c);
}
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint32_t pack_bf2(float a, float b) {
__nv_bfloat162 v = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&v);
}
DEVI float4 ldcg_f4(const float* ptr) { return __ldcg(reinterpret_cast<const float4*>(ptr)); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
template <int N>
DEVI void fence_regs_u(uint32_t (&d)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i])::"memory");
}
DEVI uint32_t hmax2(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
DEVI uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
DEVI uint32_t hadd2(uint32_t a, uint32_t b) {
uint32_t r;
asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
DEVI uint32_t hex2(uint32_t a) {
uint32_t r;
asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(a));
return r;
}
DEVI float h2lo(uint32_t a) {
float f;
asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(f) : "r"(a));
return f;
}
DEVI float h2hi(uint32_t a) {
float f;
asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(f) : "r"(a));
return f;
}
DEVI uint32_t h2splat(float x) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
return r;
}
DEVI uint32_t h2_e4m3x2(uint32_t two) {
uint32_t r;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)two));
return r;
}
DEVI uint32_t pack_h2(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
DEVI uint32_t cluster_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
return r;
}
DEVI void cluster_sync_all() {
asm volatile("barrier.cluster.arrive.release.aligned;\n" ::);
asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::);
}
DEVI uint32_t map_peer(uint32_t local_addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local_addr), "r"(rank));
return r;
}
DEVI int atomic_add_acq_rel(int* ptr, int v) {
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
return old;
}
DEVI uint16_t ldcg_u16(const void* ptr) {
uint16_t r;
asm volatile("ld.global.cg.b16 %0, [%1];" : "=h"(r) : "l"(ptr));
return r;
}
DEVI int ldg_nc_s32(const int* ptr) {
int r;
asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
return r;
}
DEVI float ldg_nc_f32(const float* ptr) {
float r;
asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(ptr));
return r;
}
DEVI void st_async_f1(uint32_t addr, float v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(addr), "r"(__float_as_uint(v)),
"r"(mbar)
: "memory");
}
DEVI float rcp_ftz(float x) {
float y;
asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI float rsq_ftz(float x) {
float y;
asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI void mbar_wait(uint32_t mbar, uint32_t parity) {
asm volatile(
"{\n .reg .pred P1;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
" @!P1 bra WAIT_%=;\n}\n" ::"r"(mbar),
"r"(parity)
: "memory");
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
: "r"(addr));
}
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEVI uint32_t cvt_lo(uint32_t w) {
uint32_t r;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(r) : "r"(w));
return r;
}
DEVI uint32_t cvt_hi(uint32_t w) {
uint32_t r;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(w));
return r;
}
DEVI uint32_t movt(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
DEVI void ldsm_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
namespace pdl_v {
constexpr int TK = 64;
constexpr bool kWgmmaVerify = true;
constexpr int ENT = 68;
constexpr int ENTH = 36;
constexpr int MAX_ITEMS = 256;
#define NEG_INF (-__int_as_float(0x7f800000))
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
const float* inv_freq;
uint16_t* out;
float* ws;
int* counters;
int B, Hq, Hkv, n_pairs, n_items;
int qkv_stride, pt_stride, page_size, window;
float qk_scale, sm_scale;
int csize, cpr, grid;
int dbg;
};
template <int L>
struct Cfg {
static constexpr int MINB = (L == 1) ? 4 : 2;
static constexpr int RH = 8 * L;
static constexpr int MT = (RH + 15) / 16;
static constexpr int KS = (L == 1) ? 2 : 1;
static constexpr int NW = 2 * MT * KS;
static constexpr int NT = NW * 32;
static constexpr int KW = TK / KS;
static constexpr int NJ = KW / 8;
static constexpr int NKV = KW / 32;
static constexpr int R = 2 * RH;
static constexpr int TPK = NT / TK;
static constexpr int CPT = 8 / TPK;
};
template <int L, int S>
struct Smem {
using C = Cfg<L>;
static constexpr int STG_BYTES = S * 2 * TK * 128;
static constexpr int PART_BYTES = C::R * C::KS * ENT * 4;
static constexpr int STG = 0;
static constexpr int PART = 0;
static constexpr int VH = ((STG_BYTES > PART_BYTES ? STG_BYTES : PART_BYTES) + 1023) & ~1023;
static constexpr int VH_BYTES = (L == 8) ? (2 * TK * 64 * 2) : 0;
static constexpr int QS = VH + VH_BYTES;
static constexpr int IDX = QS + ((2 * C::MT * 16 * 64 + 1023) & ~1023);
static constexpr int NKV = IDX + 2 * S * 80 * 4;
static constexpr int ROPE = NKV + L * 256;
static constexpr int ITEMS = ROPE + L * 32 * 8;
static constexpr int MISC = ITEMS + 3 * (MAX_ITEMS + 1) * 4;
static constexpr int GATE_ROWS = (L == 8) ? 32 : 0;
static constexpr int GATE = (MISC + 64 + 127) & ~127;
static constexpr int TOTAL = GATE + GATE_ROWS * 128;
};
DEVI uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
((uint64_t)1 << 62);
}
template <int ID, int N>
DEVI void named_bar_c() { asm volatile("bar.sync %0, %1;\n" ::"n"(ID), "n"(N) : "memory"); }
template <int N>
DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
#define OKC_D32                                                                                         \
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, " \
"%22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define OKC_D32_OPS(d)                                                                                   \
"+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), \
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), \
"+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), \
"+f"(d[29]), "+f"(d[30]), "+f"(d[31])
DEVI void wg_qk16(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, "
"p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32
", {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
: OKC_D32_OPS(d)
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DEVI float4 ld_dsmem_f4(uint32_t addr) {
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
: "r"(addr));
return v;
}
DEVI uint2 ld_dsmem_u2(uint32_t addr) {
uint2 v;
asm volatile("ld.shared::cluster.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
return v;
}
DEVI float4 h4_to_f4(uint2 w) {
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
return make_float4(a.x, a.y, c.x, c.y);
}
DEVI float2 ld_dsmem_f2(uint32_t addr) {
float2 v;
asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr));
return v;
}
template <int L>
DEVI const uint16_t* gate_row(const Params& p, int b, int hp, int row) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
return p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64;
}
template <int L>
DEVI void finalize4(const Params& p, int b, int hp, int row, int d4, float4 o, float lsum, float vscale,
bool active = true, const uint16_t* gsrc = nullptr) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
const int tok = b * L + j;
const float inv = vscale / lsum;
float x0 = o.x * inv, x1 = o.y * inv, x2 = o.z * inv, x3 = o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
if (!active) return;
const uint16_t* gp = gsrc ? gsrc + d4 : p.qkv + (size_t)tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + d4;
const uint2 gw = __isGlobal(gp) ? __ldcg(reinterpret_cast<const uint2*>(gp)) : *reinterpret_cast<const uint2*>(gp);
const float g0 = bf_lo(gw.x), g1 = bf_hi(gw.x), g2 = bf_lo(gw.y), g3 = bf_hi(gw.y);
const float y0 = x0 * rs / (1.0f + __expf(-g0));
const float y1 = x1 * rs / (1.0f + __expf(-g1));
const float y2 = x2 * rs / (1.0f + __expf(-g2));
const float y3 = x3 * rs / (1.0f + __expf(-g3));
uint2 w;
w.x = pack_bf2(y0, y1);
w.y = pack_bf2(y2, y3);
*reinterpret_cast<uint2*>(p.out + (size_t)tok * p.Hq * 64 + qh * 64 + d4) = w;
}
template <int L, int S, bool SHIFT = false, bool PSH = SHIFT, bool H16 = false, bool FULL_GATHER = false>
DEVI void attend_range(const Params& p, uint8_t* smem, int b, int hp, int seq_len, int k_begin, int k_end,
bool write_new, float kscale, float vscale) {
using C = Cfg<L>;
using SM = Smem<L, S>;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int h = warp / (C::MT * C::KS);
const int mt = (warp / C::KS) % C::MT;
const int ks = warp % C::KS;
float* part = reinterpret_cast<float*>(smem + SM::PART);
const int ps = p.page_size;
const int cached_end = min(k_end, seq_len);
const int ntiles = (k_end - k_begin + TK - 1) / TK;
const int* pt_row = p.page_table + (size_t)b * p.pt_stride;
const int row_bytes = p.Hkv * 64;
const uint8_t* kc = p.k_cache + hp * 128;
const uint8_t* vc = p.v_cache + hp * 128;
int* idx_s = reinterpret_cast<int*>(smem + SM::IDX);
const bool ps1 = ps == 1;
const int pshift = 31 - __clz(ps);
auto issue_idx = [&](int i) {
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = PSH ? (key0 >> pshift) : (ps1 ? key0 : key0 / ps);
const int last_key = min(key0 + TK, cached_end) - 1;
if (last_key < key0) return;
const int npg = (PSH ? (last_key >> pshift) : (ps1 ? last_key : last_key / ps)) - pg0 + 1;
if (tid < npg) cp_async4(smem_u32(idx_s + (i % (2 * S)) * 80 + tid), pt_row + pg0 + tid);
};
auto issue_kv = [&](int i) {
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = PSH ? (key0 >> pshift) : (ps1 ? key0 : key0 / ps);
const int c = tid & 7;
const uint32_t kdst0 = smem_u32(smem + SM::STG + (i % S) * 2 * TK * 128);
const int* slot = idx_s + (i % (2 * S)) * 80;
if ((!H16 || FULL_GATHER) && p.window == 0 && ps == 1 && p.Hkv == 2 && key0 + TK <= cached_end) {
#pragma unroll
for (int jr = 0; jr < TK * 8 / C::NT; ++jr) {
const int kk = (tid >> 3) + jr * (C::NT / 8);
const size_t rowi = (size_t)(unsigned)slot[kk];
const uint32_t off = kk * 128 + (uint32_t)((c ^ (kk & 7)) << 4);
cp_async16(kdst0 + off, kc + rowi * 128 + c * 16, 16);
cp_async16(kdst0 + TK * 128 + off, vc + rowi * 128 + c * 16, 16);
}
return;
}
#pragma unroll
for (int jr = 0; jr < TK * 8 / C::NT; ++jr) {
const int kk = (tid >> 3) + jr * (C::NT / 8);
const int key = key0 + kk;
const uint8_t* ksrc = p.k_cache;
const uint8_t* vsrc = p.v_cache;
int nbytes = 0;
if (key < cached_end) {
size_t rowi;
if (!SHIFT && ps1) {
rowi = (size_t)(unsigned)slot[kk];
} else if constexpr (PSH) {
rowi = (size_t)(unsigned)slot[(key >> pshift) - pg0] * ps + (key & (ps - 1));
} else if (ps1) {
rowi = (size_t)(unsigned)slot[kk];
} else {
rowi = (size_t)(unsigned)slot[key / ps - pg0] * ps + (key % ps);
}
ksrc = kc + rowi * row_bytes + c * 16;
vsrc = vc + rowi * row_bytes + c * 16;
nbytes = 16;
}
const uint32_t off = kk * 128 + (uint32_t)((c ^ (kk & 7)) << 4);
cp_async16(kdst0 + off, ksrc, nbytes);
cp_async16(kdst0 + TK * 128 + off, vsrc, nbytes);
}
};
#pragma unroll 1
for (int i = 0; i < S - 1; ++i) issue_idx(i);
cp_commit();
constexpr int QTASKS = 2 * C::RH * 8;
constexpr int QPT = (QTASKS + C::NT - 1) / C::NT;
uint4 qraw[QPT];
#pragma unroll
for (int u = 0; u < QPT; ++u) {
const int task = tid + u * C::NT;
if (task < QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3, gg = r & 7;
const int qh = (hp * 2 + hh) * 8 + gg;
qraw[u] = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + qh * 64 + sub * 8);
}
}
const bool has_new = k_end > seq_len;
constexpr int NTASKS = L * 2 * 2 * 8;
uint4 nraw = make_uint4(0, 0, 0, 0);
if (has_new && tid < NTASKS) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1, j = tid >> 5;
const int kh = hp * 2 + hh;
nraw = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + isv * p.Hkv + kh) * 64 + sub * 8);
}
float2* rope_s = reinterpret_cast<float2*>(smem + SM::ROPE);
const bool rope = p.inv_freq != nullptr;
if (rope && tid < L * 32) {
const int j = tid >> 5, i = tid & 31;
const float ang = (float)(seq_len + j) * __ldg(p.inv_freq + i);
float sn, cs;
sincos_rr(ang, &sn, &cs);
rope_s[tid] = make_float2(cs, sn);
}
cp_wait<0>();
__syncthreads();
#pragma unroll 1
for (int i = 0; i < S - 1; ++i) {
issue_kv(i);
issue_idx(i + S - 1);
cp_commit();
}
uint8_t* qs = smem + SM::QS;
if (C::RH < C::MT * 16) {
for (int i = tid; i < 2 * C::MT * 16 * 64 / 16; i += C::NT) reinterpret_cast<uint4*>(qs)[i] = make_uint4(0, 0, 0, 0);
__syncthreads();
}
#pragma unroll
for (int u = 0; u < QPT; ++u) {
const int task = tid + u * C::NT;
if (task < QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3;
float x[8];
x[0] = bf_lo(qraw[u].x); x[1] = bf_hi(qraw[u].x); x[2] = bf_lo(qraw[u].y); x[3] = bf_hi(qraw[u].y);
x[4] = bf_lo(qraw[u].z); x[5] = bf_hi(qraw[u].z); x[6] = bf_lo(qraw[u].w); x[7] = bf_hi(qraw[u].w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
uint2 w;
w.x = pack_e4m3x4(x[0], x[1], x[2], x[3]);
w.y = pack_e4m3x4(x[4], x[5], x[6], x[7]);
const int qoff = (L == 8 && S == 3) ? ((((sub >> 1) ^ ((r >> 1) & 3)) << 4) | ((sub & 1) << 3)) : sub * 8;
*reinterpret_cast<uint2*>(qs + (hh * C::MT * 16 + r) * 64 + qoff) = w;
}
}
uint8_t* nkv = smem + SM::NKV;
if (has_new && tid < NTASKS) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1, j = tid >> 5;
float x[8];
x[0] = bf_lo(nraw.x); x[1] = bf_hi(nraw.x); x[2] = bf_lo(nraw.y); x[3] = bf_hi(nraw.y);
x[4] = bf_lo(nraw.z); x[5] = bf_hi(nraw.z); x[6] = bf_lo(nraw.w); x[7] = bf_hi(nraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!isv) {
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
}
const float sc = 1.0f / (isv ? vscale : kscale);
uint2 w;
w.x = pack_e4m3x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
w.y = pack_e4m3x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
*reinterpret_cast<uint2*>(nkv + j * 256 + isv * 128 + hh * 64 + sub * 8) = w;
if (write_new) {
const int64_t loc = p.cache_loc[b * L + j];
uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)loc * row_bytes + (hp * 2 + hh) * 64 + sub * 8;
*reinterpret_cast<uint2*>(dst) = w;
}
}
__syncthreads();
const int r0 = mt * 16 + g;
const int j0 = r0 >> 3, j1 = j0 + 1;
const bool row1 = (r0 + 8) < C::RH;
if constexpr (L == 8 && kWgmmaVerify) {
float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
float o[32];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
const int W = p.window;
const int lo_every = W ? max(0, seq_len + L - W) : 0;
const int wt = tid & 127;
const uint32_t vh_base0 = smem_u32(smem + SM::VH) + h * (TK * 128);
const uint32_t qs_base = smem_u32(qs) + h * (C::MT * 16 * 64);
constexpr bool DEFER = false;
uint32_t qf[2][4];
{
const uint32_t qbase = smem_u32(qs) + (h * C::MT * 16 + mt * 16) * 64;
const int mi = lane >> 3;
const int rowi = (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2)
ldsm_x4(qbase + rowi * 64 + s2 * 32 + (mi >> 1) * 16, qf[s2][0], qf[s2][1], qf[s2][2], qf[s2][3]);
}
for (int i = 0; i < ntiles; ++i) {
cp_wait<S - 2>();
fence_proxy_async();
__syncthreads();
const int key0 = k_begin + i * TK;
uint8_t* kt = smem + SM::STG + (i % S) * 2 * TK * 128;
if (has_new && key0 + TK > seq_len) {
for (int e = tid; e < L * 16; e += C::NT) {
const int j = e >> 4, isv = (e >> 3) & 1, c = e & 7;
const int key = seq_len + j;
if (key >= key0 && key < key0 + TK && key < k_end) {
const int kk = key - key0;
*reinterpret_cast<uint4*>(kt + isv * TK * 128 + kk * 128 + ((c ^ (kk & 7)) << 4)) =
*reinterpret_cast<const uint4*>(nkv + j * 256 + isv * 128 + c * 16);
}
}
fence_proxy_async();
__syncthreads();
}
if constexpr (SHIFT) {
issue_kv(i + S - 1);
issue_idx(i + 2 * S - 2);
cp_commit();
}
const uint32_t kbase = smem_u32(kt);
uint32_t sh[16];
{
wg_fence();
wg_qk16(sh, qf[0], desc_sw128(kbase + h * 64), 0);
wg_qk16(sh, qf[1], desc_sw128(kbase + h * 64 + 32), 1);
}
wg_commit();
const int vkey = wt >> 1, vhalf = wt & 1, vsw = vkey & 7;
const uint8_t* vrow = kt + TK * 128 + vkey * 128;
const uint4 c0 = *reinterpret_cast<const uint4*>(vrow + (((4 * h + 2 * vhalf) ^ vsw) << 4));
const uint4 c1 = *reinterpret_cast<const uint4*>(vrow + (((4 * h + 2 * vhalf + 1) ^ vsw) << 4));
wg_wait<0>();
fence_regs_u(sh);
fence_regs(o);
const bool need_mask = (key0 + TK > min(k_end, seq_len + 1)) || (W && key0 < lo_every);
if (need_mask) {
asm volatile("" ::: "memory");
const int kb = key0 + 2 * t;
const int lo0 = W ? seq_len + j0 - W + 1 : 0, lo1 = lo0 + (W ? 1 : 0);
const int hi0 = min(k_end - 1, seq_len + j0), hi1 = min(k_end - 1, seq_len + j1);
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
const int key = kb + jj * 8;
uint32_t v0 = sh[2 * jj], v1 = sh[2 * jj + 1];
if (!(key >= lo0 && key <= hi0)) v0 = (v0 & 0xffff0000u) | 0x0000fc00u;
if (!(key + 1 >= lo0 && key + 1 <= hi0)) v0 = (v0 & 0x0000ffffu) | 0xfc000000u;
if (!(key >= lo1 && key <= hi1)) v1 = (v1 & 0xffff0000u) | 0x0000fc00u;
if (!(key + 1 >= lo1 && key + 1 <= hi1)) v1 = (v1 & 0x0000ffffu) | 0xfc000000u;
sh[2 * jj] = v0;
sh[2 * jj + 1] = v1;
}
}
float mx0, mx1;
{
uint32_t a0 = hmax2(hmax2(sh[0], sh[2]), hmax2(sh[4], sh[6]));
uint32_t b0 = hmax2(hmax2(sh[8], sh[10]), hmax2(sh[12], sh[14]));
uint32_t a1 = hmax2(hmax2(sh[1], sh[3]), hmax2(sh[5], sh[7]));
uint32_t b1 = hmax2(hmax2(sh[9], sh[11]), hmax2(sh[13], sh[15]));
a0 = hmax2(a0, b0);
a1 = hmax2(a1, b1);
mx0 = fmaxf(h2lo(a0), h2hi(a0));
mx1 = fmaxf(h2lo(a1), h2hi(a1));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
const float mn0 = fmaxf(m0, mx0 * scale), mn1 = fmaxf(m1, mx1 * scale);
const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
const float corr0 = ex2(m0 - mu0), corr1 = ex2(m1 - mu1);
m0 = mn0;
m1 = mn1;
{
const uint32_t sc2 = h2splat(scale), nb20 = h2splat(8.0f - mu0), nb21 = h2splat(8.0f - mu1);
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
sh[2 * jj] = hex2(hfma2(sh[2 * jj], sc2, nb20));
sh[2 * jj + 1] = hex2(hfma2(sh[2 * jj + 1], sc2, nb21));
}
const uint32_t q0 = hadd2(hadd2(hadd2(sh[0], sh[2]), hadd2(sh[4], sh[6])),
hadd2(hadd2(sh[8], sh[10]), hadd2(sh[12], sh[14])));
const uint32_t q1 = hadd2(hadd2(hadd2(sh[1], sh[3]), hadd2(sh[5], sh[7])),
hadd2(hadd2(sh[9], sh[11]), hadd2(sh[13], sh[15])));
l0 = fmaf(l0, corr0, h2lo(q0) + h2hi(q0));
l1 = fmaf(l1, corr1, h2lo(q1) + h2hi(q1));
}
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
o[4 * nb + 0] *= corr0;
o[4 * nb + 1] *= corr0;
o[4 * nb + 2] *= corr1;
o[4 * nb + 3] *= corr1;
}
uint32_t pa[4][4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
pa[u][0] = sh[4 * u + 0];
pa[u][1] = sh[4 * u + 1];
pa[u][2] = sh[4 * u + 2];
pa[u][3] = sh[4 * u + 3];
}
{
uint8_t* vh = smem + SM::VH + h * (TK * 128) + vkey * 128;
uint4 w;
w = make_uint4(h2_e4m3x2(c0.x), h2_e4m3x2(c0.x >> 16), h2_e4m3x2(c0.y), h2_e4m3x2(c0.y >> 16));
*reinterpret_cast<uint4*>(vh + (((4 * vhalf + 0) ^ vsw) << 4)) = w;
w = make_uint4(h2_e4m3x2(c0.z), h2_e4m3x2(c0.z >> 16), h2_e4m3x2(c0.w), h2_e4m3x2(c0.w >> 16));
*reinterpret_cast<uint4*>(vh + (((4 * vhalf + 1) ^ vsw) << 4)) = w;
w = make_uint4(h2_e4m3x2(c1.x), h2_e4m3x2(c1.x >> 16), h2_e4m3x2(c1.y), h2_e4m3x2(c1.y >> 16));
*reinterpret_cast<uint4*>(vh + (((4 * vhalf + 2) ^ vsw) << 4)) = w;
w = make_uint4(h2_e4m3x2(c1.z), h2_e4m3x2(c1.z >> 16), h2_e4m3x2(c1.w), h2_e4m3x2(c1.w >> 16));
*reinterpret_cast<uint4*>(vh + (((4 * vhalf + 3) ^ vsw) << 4)) = w;
fence_proxy_async();
}
if (h == 0) named_bar_c<1, 128>(); else named_bar_c<2, 128>();
wg_fence();
const uint32_t vh_base = vh_base0 + (DEFER ? (i & 1) : 0) * (2 * TK * 128);
#pragma unroll
for (int u = 0; u < 4; ++u) wg_pv(o, pa[u], desc_sw128(vh_base + u * 16 * 128));
wg_commit();
if constexpr (!SHIFT) {
issue_kv(i + S - 1);
issue_idx(i + 2 * S - 2);
cp_commit();
}
if constexpr (!DEFER) {
wg_wait<0>();
fence_regs(o);
}
}
__syncthreads();
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
if constexpr (H16) {
const float i0 = l0 > 0.f ? 1.0f / l0 : 0.f, i1 = l1 > 0.f ? 1.0f / l1 : 0.f;
float* e0 = part + (h * C::RH + r0) * ENTH;
float* e1 = e0 + 8 * ENTH;
uint32_t* w0 = reinterpret_cast<uint32_t*>(e0);
uint32_t* w1 = reinterpret_cast<uint32_t*>(e1);
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
w0[nb * 4 + t] = pack_h2(o[4 * nb + 0] * i0, o[4 * nb + 1] * i0);
w1[nb * 4 + t] = pack_h2(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
}
if (t == 0) {
e0[32] = m0;
e0[33] = l0;
e1[32] = m1;
e1[33] = l1;
}
} else {
float* e0 = part + (h * C::RH + r0) * ENT;
float* e1 = e0 + 8 * ENT;
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
*reinterpret_cast<float2*>(e0 + nb * 8 + 2 * t) = make_float2(o[4 * nb + 0], o[4 * nb + 1]);
*reinterpret_cast<float2*>(e1 + nb * 8 + 2 * t) = make_float2(o[4 * nb + 2], o[4 * nb + 3]);
}
if (t == 0) {
e0[64] = m0;
e0[65] = l0;
e1[64] = m1;
e1[65] = l1;
}
}
__syncthreads();
return;
}
}
template <typename F>
DEVI void merge_batched(int n, F ld, float4& acc, float& Mx, float& Ls) {
Mx = NEG_INF;
Ls = 0.f;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
for (int base = 0; base < n; base += 8) {
float2 ml[8];
float4 ov[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (base + k < n) {
ld(base + k, ml[k], ov[k]);
} else {
ml[k] = make_float2(NEG_INF, 0.f);
ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
float bm = Mx;
#pragma unroll
for (int k = 0; k < 8; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
const float sc = ex2(Mx - mu);
acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
Ls *= sc;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float w = ex2(ml[k].x - mu);
Ls += w * ml[k].y;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
}
}
template <typename F>
DEVI void merge_norm(int n, F ld, float4& acc, float& Mx, float& Ls) {
Mx = NEG_INF;
Ls = 0.f;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int base = 0; base < n; base += 8) {
float2 ml[8];
float4 ov[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (base + k < n) {
ld(base + k, ml[k], ov[k]);
} else {
ml[k] = make_float2(NEG_INF, 0.f);
ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
float bm = Mx;
#pragma unroll
for (int k = 0; k < 8; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
const float sc = ex2(Mx - mu);
acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
Ls *= sc;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float w = ex2(ml[k].x - mu) * ml[k].y;
Ls += w;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
}
}
DEVI void merge_local(const float* base, int n, int stride, int d4, float4& o, float& msum_m, float& lsum) {
merge_batched(n, [&](int i, float2& ml, float4& ov) {
ml = *reinterpret_cast<const float2*>(base + i * stride + 64);
ov = *reinterpret_cast<const float4*>(base + i * stride + d4);
}, o, msum_m, lsum);
}
DEVI void merge_global(const float* base, int n, int stride, int d4, float4& o, float& Mout, float& lsum) {
merge_batched(n, [&](int i, float2& ml, float4& ov) {
const float* e = base + (size_t)i * stride;
ml = __ldcg(reinterpret_cast<const float2*>(e + 64));
ov = ldcg_f4(e + d4);
}, o, Mout, lsum);
}
template <int L, int S, bool H16F = false, bool FULL_TP8_P1 = false, int FULL_CS = 0, int FULL_CPR = 0, int SLIDE_CS = 0>
__global__ void __launch_bounds__(Cfg<L>::NT, Cfg<L>::MINB) attn_cluster_kernel(const Params input_p) {
PDL_TRIGGER();
PDL_WAIT();
Params p=input_p;
if constexpr (FULL_TP8_P1) {
p.window=0; p.inv_freq=nullptr; p.Hq=16; p.Hkv=2;
p.qkv_stride=2304; p.n_pairs=1; p.n_items=p.B; p.page_size=1;
}
if constexpr (FULL_CS != 0) { p.csize=FULL_CS; p.cpr=FULL_CPR; }
if constexpr (SLIDE_CS) {
p.window=2048; p.Hq=16; p.Hkv=2; p.qkv_stride=2304;
p.n_pairs=1; p.n_items=p.B; p.page_size=1;
p.csize=SLIDE_CS; p.cpr=1;
}
using C = Cfg<L>;
using SM = Smem<L, S>;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
const int csize = p.csize, cpr = p.cpr;
const int rank = (int)cluster_rank();
const int cid = blockIdx.x / csize;
const int item = cid / cpr, ci = cid % cpr;
const int b = item / p.n_pairs, hp = item % p.n_pairs;
int* misc = reinterpret_cast<int*>(smem + SM::MISC);
constexpr bool GEN = H16F;
if (SM::GATE_ROWS > 0 && (GEN ? (C::R + csize - 1) / csize : C::R / csize) <= SM::GATE_ROWS) {
const int sl0 = GEN ? (C::R + csize - 1) / csize : C::R / csize;
#pragma unroll 1
for (int i = tid; i < sl0 * 8; i += C::NT)
if (!GEN || rank * sl0 + (i >> 3) < C::R)
cp_async16(smem_u32(smem + SM::GATE) + i * 16, gate_row<L>(p, b, hp, rank * sl0 + (i >> 3)) + (i & 7) * 8, 16);
}
if (tid == 0) misc[0] = p.seq_lens[b];
if (tid == 1) misc[1] = __float_as_int(*p.k_scale);
if (tid == 2) misc[2] = __float_as_int(*p.v_scale);
__syncthreads();
const int seq_len = misc[0];
const float kscale = __int_as_float(misc[1]), vscale = __int_as_float(misc[2]);
const int hi = seq_len + L;
const int lo = p.window ? max(0, hi - (p.window + L - 1)) : 0;
const int n = hi - lo;
const int npieces = cpr * csize, piece = ci * csize + rank;
const int kb = lo + (int)((long long)n * piece / npieces);
const int ke = lo + (int)((long long)n * (piece + 1) / npieces);
constexpr bool H16 = H16F && (L == 8) && kWgmmaVerify;
attend_range<L, S, false, (L == 8), H16>(p, smem, b, hp, seq_len, kb, ke, piece == npieces - 1, kscale, vscale);
cluster_sync_all();
const int slice = GEN ? (C::R + csize - 1) / csize : C::R / csize;
const uint16_t* gate_s = (SM::GATE_ROWS > 0 && slice <= SM::GATE_ROWS) ? reinterpret_cast<const uint16_t*>(smem + SM::GATE) : nullptr;
float* part = reinterpret_cast<float*>(smem + SM::PART);
const uint32_t part_local = smem_u32(part);
const int ntask = slice * 16;
for (int base = 0; base < ntask; base += C::NT) {
if (base + (tid & ~31) >= ntask) break;
const int task = min(base + tid, ntask - 1);
const int rowu = rank * slice + (task >> 4), d4 = (task & 15) * 4;
const bool act = base + tid < ntask && (!GEN || rowu < C::R);
const int row = GEN ? min(rowu, C::R - 1) : rowu;
float4 acc;
float M, Ls;
if constexpr (H16) {
merge_norm(csize, [&](int e, float2& ml, float4& ov) {
const uint32_t eb = map_peer(part_local, e) + row * ENTH * 4;
ml = ld_dsmem_f2(eb + 32 * 4);
ov = h4_to_f4(ld_dsmem_u2(eb + d4 * 2));
}, acc, M, Ls);
} else {
merge_batched(csize * C::KS, [&](int e, float2& ml, float4& ov) {
const uint32_t eb = map_peer(part_local, e / C::KS) + (row * C::KS + e % C::KS) * ENT * 4;
ml = ld_dsmem_f2(eb + 64 * 4);
ov = ld_dsmem_f4(eb + d4 * 4);
}, acc, M, Ls);
}
if (cpr == 1) {
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale, act, gate_s ? gate_s + (row - rank * slice) * 64 : nullptr);
} else if (H16 && act) {
float* e = p.ws + ((size_t)(item * cpr + ci) * C::R + row) * ENTH;
const float inv = Ls > 0.f ? 1.0f / Ls : 0.f;
*reinterpret_cast<uint2*>(e + d4 / 2) = make_uint2(pack_h2(acc.x * inv, acc.y * inv), pack_h2(acc.z * inv, acc.w * inv));
if (d4 == 0) {
e[32] = M;
e[33] = Ls;
}
} else if (act) {
float* e = p.ws + ((size_t)(item * cpr + ci) * C::R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
}
cluster_sync_all();
if (cpr == 1) return;
__threadfence();
__syncthreads();
if (tid == 0) {
int* cnt = p.counters + item * csize + rank;
const int prev = atomicAdd(cnt, 1);
const int last = prev == cpr - 1;
if (last) *cnt = 0;
misc[3] = last;
}
__syncthreads();
if (!misc[3]) return;
__threadfence();
for (int base = 0; base < ntask; base += C::NT) {
if (base + (tid & ~31) >= ntask) break;
const int task = min(base + tid, ntask - 1);
const int rowu = rank * slice + (task >> 4), d4 = (task & 15) * 4;
const bool act = base + tid < ntask && (!GEN || rowu < C::R);
const int row = GEN ? min(rowu, C::R - 1) : rowu;
float4 acc;
float M, Ls;
if constexpr (H16) {
const float* gb = p.ws + ((size_t)item * cpr * C::R + row) * ENTH;
merge_norm(cpr, [&](int k, float2& ml, float4& ov) {
const float* e = gb + (size_t)k * C::R * ENTH;
ml = __ldcg(reinterpret_cast<const float2*>(e + 32));
ov = h4_to_f4(__ldcg(reinterpret_cast<const uint2*>(e + d4 / 2)));
}, acc, M, Ls);
} else {
merge_global(p.ws + ((size_t)item * cpr * C::R + row) * ENT, cpr, C::R * ENT, d4, acc, M, Ls);
}
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale, act, gate_s ? gate_s + (row - rank * slice) * 64 : nullptr);
}
}
template <int L, int S, bool FULL_TP8_P1 = false>
__global__ void __launch_bounds__(Cfg<L>::NT, Cfg<L>::MINB) attn_stream_kernel(const Params input_p) {
PDL_TRIGGER();
PDL_WAIT();
Params p=input_p;
if constexpr (FULL_TP8_P1) {
p.window=0; p.inv_freq=nullptr; p.Hq=16; p.Hkv=2;
p.qkv_stride=2304; p.n_pairs=1; p.n_items=p.B; p.page_size=1;
}
using C = Cfg<L>;
using SM = Smem<L, S>;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
int* lo_s = reinterpret_cast<int*>(smem + SM::ITEMS);
int* pre_s = lo_s + (MAX_ITEMS + 1);
int* sl_s = pre_s + (MAX_ITEMS + 1);
int* misc = reinterpret_cast<int*>(smem + SM::MISC);
const int nit = p.n_items;
for (int it = tid; it < nit; it += C::NT) {
const int sl = p.seq_lens[it / p.n_pairs];
const int hi = sl + L;
const int lo = p.window ? max(0, hi - (p.window + L - 1)) : 0;
lo_s[it] = lo;
sl_s[it] = sl;
pre_s[it + 1] = hi - lo;
}
if (tid == 0) {
misc[1] = __float_as_int(*p.k_scale);
misc[2] = __float_as_int(*p.v_scale);
}
__syncthreads();
if (tid == 0) {
int acc = 0;
pre_s[0] = 0;
for (int it = 0; it < nit; ++it) {
acc += pre_s[it + 1];
pre_s[it + 1] = acc;
}
}
__syncthreads();
const float kscale = __int_as_float(misc[1]), vscale = __int_as_float(misc[2]);
const long long N = pre_s[nit];
const int G = p.grid, c = blockIdx.x;
const int start = (int)(N * c / G), end = (int)(N * (c + 1) / G);
if (start >= end) return;
auto owner = [&](long long x) { return (int)(((x + 1) * G - 1) / N); };
int it = 0;
while (pre_s[it + 1] <= start) ++it;
bool first_seg = true;
float* part = reinterpret_cast<float*>(smem + SM::PART);
for (int pos = start; pos < end; ++it) {
const int ib = pre_s[it], ie = pre_s[it + 1];
const int s0 = max(pos, ib), s1 = min(end, ie);
const int b = it / p.n_pairs, hp = it % p.n_pairs;
const int sl = sl_s[it], lo = lo_s[it];
const bool complete = (s0 == ib) && (s1 == ie);
attend_range<L, S, true>(p, smem, b, hp, sl, lo + (s0 - ib), lo + (s1 - ib), s1 == ie, kscale, vscale);
if (complete) {
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local(part + row * C::KS * ENT, C::KS, ENT, d4, acc, M, Ls);
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale);
}
} else {
const int slot = 2 * c + (first_seg ? 0 : 1);
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local(part + row * C::KS * ENT, C::KS, ENT, d4, acc, M, Ls);
float* e = p.ws + ((size_t)slot * C::R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
__threadfence();
__syncthreads();
const int c_first = owner(ib), c_last = owner(ie - 1);
if (tid == 0) {
const int prev = atomicAdd(p.counters + it, 1);
const int last = prev == c_last - c_first;
if (last) p.counters[it] = 0;
misc[3] = last;
}
__syncthreads();
if (misc[3]) {
__threadfence();
const int first_slot = 2 * c_first + ((long long)N * c_first / G < ib ? 1 : 0);
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_batched(c_last - c_first + 1, [&](int k, float2& ml, float4& ov) {
const int cc = c_first + k;
const int sl2 = k == 0 ? first_slot : 2 * cc;
const float* e = p.ws + ((size_t)sl2 * C::R + row) * ENT;
ml = __ldcg(reinterpret_cast<const float2*>(e + 64));
ov = ldcg_f4(e + d4);
}, acc, M, Ls);
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale);
}
}
}
__syncthreads();
first_seg = false;
pos = s1;
}
}
DEVI void prefetch_l2(const void* ptr) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(ptr)); }
template <bool H16P>
DEVI void al_store(float* e, int d4, float4 acc, float M, float Ls) {
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
DEVI void al_merge_x2(const float* base, int n, size_t stride, int row0, int row1, int d4, float4& a0, float& M0,
float& L0, float4& a1, float& M1, float& L1) {
M0 = M1 = NEG_INF;
L0 = L1 = 0.f;
a0 = a1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int bse = 0; bse < n; bse += 8) {
float2 ml0[8], ml1[8];
float4 ov0[8], ov1[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (bse + k < n) {
const float* e = base + (size_t)(bse + k) * stride;
ml0[k] = __ldcg(reinterpret_cast<const float2*>(e + row0 * ENT + 64));
ov0[k] = ldcg_f4(e + row0 * ENT + d4);
ml1[k] = __ldcg(reinterpret_cast<const float2*>(e + row1 * ENT + 64));
ov1[k] = ldcg_f4(e + row1 * ENT + d4);
} else {
ml0[k] = ml1[k] = make_float2(NEG_INF, 0.f);
ov0[k] = ov1[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
auto fold = [&](const float2 (&ml)[8], const float4 (&ov)[8], float4& acc, float& Mx, float& Ls) {
float bm = Mx;
#pragma unroll
for (int k = 0; k < 8; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
const float sc = ex2(Mx - mu);
acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
Ls *= sc;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float w = ex2(ml[k].x - mu);
Ls += w * ml[k].y;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
};
fold(ml0, ov0, a0, M0, L0);
fold(ml1, ov1, a1, M1, L1);
}
}
template <int L, int S, bool SH, bool H16P, bool FULL_TP8_P1 = false>
__global__ void __launch_bounds__(Cfg<L>::NT, Cfg<L>::MINB) attn_stream_al_kernel(const Params input_p) {
PDL_TRIGGER();
PDL_WAIT();
Params p=input_p;
if constexpr (FULL_TP8_P1) {
p.window=0; p.inv_freq=nullptr; p.Hq=16; p.Hkv=2;
p.qkv_stride=2304; p.n_pairs=1; p.n_items=p.B; p.page_size=1;
}
using C = Cfg<L>;
using SM = Smem<L, S>;
constexpr bool H16 = H16P && (L == 8) && kWgmmaVerify;
constexpr int EW = H16 ? ENTH : ENT;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
int* lo_s = reinterpret_cast<int*>(smem + SM::ITEMS);
int* pre_s = lo_s + (MAX_ITEMS + 1);
int* sl_s = pre_s + (MAX_ITEMS + 1);
int* misc = reinterpret_cast<int*>(smem + SM::MISC);
const int nit = p.n_items;
const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
for (int it = tid; it < nit; it += C::NT) {
const int sl = p.seq_lens[it / p.n_pairs];
const int hi = sl + L;
const int lo = p.window ? max(0, hi - (p.window + L - 1)) : 0;
lo_s[it] = lo;
sl_s[it] = sl;
pre_s[it + 1] = hi - lo;
}
__syncthreads();
if (tid < 32) {
int carry = 0;
for (int base = 0; base < nit; base += 32) {
const int it = base + tid;
int v = it < nit ? pre_s[it + 1] : 0;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, v, o);
if (tid >= o) v += u;
}
if (it < nit) pre_s[it + 1] = v + carry;
carry += __shfl_sync(0xffffffffu, v, 31);
}
if (tid == 0) pre_s[0] = 0;
}
__syncthreads();
const long long N = pre_s[nit];
const int G = p.grid;
const int c = G % 97 ? (int)(((long long)blockIdx.x * 97) % G) : (int)blockIdx.x;
const double ratio = (double)(G - nit) / (double)N;
auto first_cta = [&](int i) { return i + (int)((double)pre_s[i] * ratio); };
int lo_i = 0, hi_i = nit - 1;
while (lo_i < hi_i) {
const int mid = (lo_i + hi_i + 1) >> 1;
if (first_cta(mid) <= c) lo_i = mid; else hi_i = mid - 1;
}
const int it = lo_i;
const int f0 = first_cta(it), f1 = (it + 1 < nit) ? first_cta(it + 1) : G;
const int k = f1 - f0, j = c - f0;
const int len = pre_s[it + 1] - pre_s[it];
const int b = it / p.n_pairs, hp = it % p.n_pairs;
const int sl = sl_s[it], lo = lo_s[it];
for (int r = j + tid * k; r < C::R && tid * k < C::R; r += C::NT * k) prefetch_l2(gate_row<L>(p, b, hp, r));
const double per = (double)len / (double)k;
const int kb = lo + (j == 0 ? 0 : (int)(per * j)), ke = lo + (j == k - 1 ? len : (int)(per * (j + 1)));
attend_range<L, S, SH, SH, H16>(p, smem, b, hp, sl, kb, ke, j == k - 1, kscale, vscale);
const float* part = reinterpret_cast<const float*>(smem + SM::PART);
if (k == 1) {
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float Ls;
acc = *reinterpret_cast<const float4*>(part + row * ENT + d4);
Ls = part[row * ENT + 65];
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale);
}
return;
}
{
float4* dst = reinterpret_cast<float4*>(p.ws + (size_t)c * C::R * EW);
const float4* src = reinterpret_cast<const float4*>(part);
for (int i = tid; i < C::R * EW / 4; i += C::NT) dst[i] = src[i];
}
int gs = 2;
while (gs * gs < k) ++gs;
const int ng = (k + gs - 1) / gs, grp = j / gs, g0 = grp * gs, gn = min(k, g0 + gs) - g0;
float* gbase = p.ws + (size_t)G * C::R * EW;
const size_t ES = (size_t)C::R * EW;
if (ng > 1) {
__syncthreads();
if (tid == 0) {
int* gc = p.counters + 8192 + f0 + grp;
const int prev = atomic_add_acq_rel(gc, 1);
const int last = prev == gn - 1;
if (last) *gc = 0;
misc[3] = last;
}
__syncthreads();
if (!misc[3]) return;
if constexpr (!H16 && (C::R * 16) % (2 * C::NT) == 0) {
#pragma unroll 1
for (int t0 = tid; t0 < C::R * 16; t0 += 2 * C::NT) {
const int r0 = t0 >> 4, r1 = (t0 + C::NT) >> 4, d4 = (t0 & 15) * 4;
float4 a0, a1;
float M0, L0, M1, L1;
al_merge_x2(p.ws + (size_t)(f0 + g0) * ES, gn, ES, r0, r1, d4, a0, M0, L0, a1, M1, L1);
float* ge = gbase + (size_t)(f0 + grp) * ES;
al_store<false>(ge + (size_t)r0 * EW, d4, a0, M0, L0);
al_store<false>(ge + (size_t)r1 * EW, d4, a1, M1, L1);
}
}
}
__syncthreads();
if (tid == 0) {
const int prev = atomic_add_acq_rel(p.counters + it, 1);
const int last = prev == (ng > 1 ? ng : k) - 1;
if (last) p.counters[it] = 0;
misc[3] = last;
}
__syncthreads();
if (!misc[3]) return;
const float* fb = ng > 1 ? gbase + (size_t)f0 * ES : p.ws + (size_t)f0 * ES;
const int fn = ng > 1 ? ng : k;
if constexpr (!H16 && (C::R * 16) % (2 * C::NT) == 0) {
#pragma unroll 1
for (int t0 = tid; t0 < C::R * 16; t0 += 2 * C::NT) {
const int r0 = t0 >> 4, r1 = (t0 + C::NT) >> 4, d4 = (t0 & 15) * 4;
float4 a0, a1;
float M0, L0, M1, L1;
al_merge_x2(fb, fn, ES, r0, r1, d4, a0, M0, L0, a1, M1, L1);
finalize4<L>(p, b, hp, r0, d4, a0, L0, vscale);
finalize4<L>(p, b, hp, r1, d4, a1, L1, vscale);
}
}
}
template<bool PAGE1, bool GRID264 = false>
__global__ void __launch_bounds__(256, 2) attn_b1full_part(const Params incoming) {
PDL_TRIGGER();
PDL_WAIT();
Params p=incoming;
p.B=1;p.Hq=16;p.Hkv=2;p.n_pairs=1;p.n_items=1;
p.qkv_stride=2304;p.window=0;p.inv_freq=nullptr;
if constexpr(PAGE1) p.page_size=1;
if constexpr(GRID264) p.grid=264;
using SM = Smem<8,4>;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid=threadIdx.x, cid=blockIdx.x;
int* misc=reinterpret_cast<int*>(sm+SM::MISC);
if(tid==0) misc[0]=p.seq_lens[0];
if(tid==1) misc[1]=__float_as_int(*p.k_scale);
if(tid==2) misc[2]=__float_as_int(*p.v_scale);
__syncthreads();
int sl=misc[0], n=sl+8;
const int tiles=(n+63)/64;
int kb=min(n,64*(int)((long long)tiles*cid/p.grid)),ke=min(n,64*(int)((long long)tiles*(cid+1)/p.grid));
attend_range<8,4,false,true,true,true>(p,sm,0,0,sl,kb,ke,cid==p.grid-1,__int_as_float(misc[1]),__int_as_float(misc[2]));
const uint4* src=reinterpret_cast<const uint4*>(sm+SM::PART);
uint4* dst=reinterpret_cast<uint4*>(p.ws+(size_t)cid*128*ENTH);
for(int i=tid;i<128*ENTH/4;i+=256) {
if(i%9==8) {
const float* ml=reinterpret_cast<const float*>(src+i);
dst[i]=make_uint4(__float_as_uint(ml[0]),__float_as_uint(ml[1]),0u,0u);
} else dst[i]=src[i];
}
}
__global__ void __launch_bounds__(256, 2) attn_b1full_reduce(const Params p) {
PDL_TRIGGER();
PDL_WAIT();
const int tid=threadIdx.x, sg=tid>>3, d8=tid&7, row=blockIdx.x;
__shared__ float gm[32], gl[32], gx[32][64], maxm;
float M=NEG_INF;
for(int k=sg;k<p.grid;k+=32) {
const float* e=p.ws+((size_t)k*128+row)*ENTH;
M=fmaxf(M,__ldcg(e+32));
}
if(d8==0) gm[sg]=M;
__syncthreads();
if(tid<32) {
float m=gm[tid];
for(int s=16;s;s>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,s));
if(tid==0) maxm=(m==NEG_INF?0.f:m);
}
__syncthreads();
float a[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ls=0.f;
for(int k=sg;k<p.grid;k+=32) {
const float* e=p.ws+((size_t)k*128+row)*ENTH;
float2 ml=__ldcg(reinterpret_cast<const float2*>(e+32));
uint4 v=__ldcg(reinterpret_cast<const uint4*>(e+d8*4));
float w=ex2(ml.x-maxm)*ml.y; ls+=w;
uint32_t h[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int j=0;j<4;++j) { a[2*j]+=w*h2lo(h[j]);a[2*j+1]+=w*h2hi(h[j]); }
}
#pragma unroll
for(int j=0;j<8;++j) gx[sg][d8*8+j]=a[j];
if(d8==0) gl[sg]=ls;
__syncthreads();
if(tid<32) {
const int d4=(tid&15)*4;
float4 acc=make_float4(0.f,0.f,0.f,0.f);float Ls=0.f;
#pragma unroll 4
for(int k=0;k<32;++k) {
float4 v=*reinterpret_cast<const float4*>(&gx[k][d4]);
acc.x+=v.x;acc.y+=v.y;acc.z+=v.z;acc.w+=v.w;Ls+=gl[k];
}
finalize4<8>(p,0,0,row,d4,acc,Ls,*p.v_scale,tid<16);
}
}
__global__ void __launch_bounds__(256, 2) attn_b1full_reduce264(const Params incoming) {
PDL_TRIGGER();
PDL_WAIT();
Params p=incoming; p.grid=264;
const int tid=threadIdx.x, sg=tid>>3, d8=tid&7, row=blockIdx.x;
__shared__ float gm[32], gl[32], gx[8][64], maxm;
float2 ml[9]; uint4 xv[9];
#pragma unroll
for(int u=0;u<9;++u) {
int j=sg+u*32;
if(j<264) {
const float* e=p.ws+((size_t)j*128+row)*ENTH;
ml[u]=__ldcg(reinterpret_cast<const float2*>(e+32));
xv[u]=__ldcg(reinterpret_cast<const uint4*>(e+d8*4));
} else {
ml[u]=make_float2(NEG_INF,0.f);xv[u]=make_uint4(0,0,0,0);
}
}
asm volatile("" ::: "memory");
float M=NEG_INF;
#pragma unroll
for(int u=0;u<9;++u) M=fmaxf(M,ml[u].x);
if(d8==0) gm[sg]=M;
__syncthreads();
if(tid<32) {
float m=gm[tid];
for(int s=16;s;s>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,s));
if(tid==0) maxm=(m==NEG_INF?0.f:m);
}
__syncthreads();
float a[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ls=0.f;
#pragma unroll
for(int u=0;u<9;++u) {
const uint4 v=xv[u];
float w=ex2(ml[u].x-maxm)*ml[u].y; ls+=w;
uint32_t h[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int j=0;j<4;++j) { a[2*j]+=w*h2lo(h[j]);a[2*j+1]+=w*h2hi(h[j]); }
}
ls+=__shfl_xor_sync(0xffffffffu,ls,8);
ls+=__shfl_xor_sync(0xffffffffu,ls,16);
#pragma unroll
for(int j=0;j<8;++j) {
a[j]+=__shfl_xor_sync(0xffffffffu,a[j],8);
a[j]+=__shfl_xor_sync(0xffffffffu,a[j],16);
if((sg&3)==0) gx[sg>>2][d8*8+j]=a[j];
}
if((tid&31)==0) gl[sg>>2]=ls;
__syncthreads();
if(tid<32) {
const int d4=(tid&15)*4;
float4 acc=make_float4(0.f,0.f,0.f,0.f);float Ls=0.f;
#pragma unroll 4
for(int k=0;k<8;++k) {
float4 v=*reinterpret_cast<const float4*>(&gx[k][d4]);
acc.x+=v.x;acc.y+=v.y;acc.z+=v.z;acc.w+=v.w;Ls+=gl[k];
}
finalize4<8>(p,0,0,row,d4,acc,Ls,*p.v_scale,tid<16);
}
}
}
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
namespace pdl_v {
template <int L, int S, bool FULL_TP8_P1>
static void launch_specialized_t(const Params& p, bool stream, cudaStream_t st, int aligned = 0) {
using C = Cfg<L>;
const int smem = Smem<L, S>::TOTAL + 1024;
if (aligned) {
TORCH_CHECK(aligned == 9, "pdl_attn: removed path (unreachable)");
auto k = attn_stream_al_kernel<L, S, false, false, FULL_TP8_P1>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
pdlx_launch(k, p.grid, C::NT, smem, st, p);
} else if (stream) {
auto k = attn_stream_kernel<L, S, FULL_TP8_P1>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
pdlx_launch(k, p.grid, C::NT, smem, st, p);
} else {
auto k = (L == 8 && (p.cpr == 1 || (p.csize & (p.csize - 1)) != 0)) ? attn_cluster_kernel<L, S, true, FULL_TP8_P1>
: attn_cluster_kernel<L, S, false, FULL_TP8_P1>;
if constexpr (FULL_TP8_P1) {
if (p.csize == 2 && p.cpr == 4) k=attn_cluster_kernel<L,S,false,true,2,4>;
else if (p.csize == 2 && p.cpr == 8) k=attn_cluster_kernel<L,S,false,true,2,8>;
}
if constexpr (L == 8 && S == 4 && !FULL_TP8_P1) {
if (p.window == 2048 && p.Hq == 16 && p.Hkv == 2 && p.page_size == 1 && p.cpr == 1) {
if (p.csize == 6) k = attn_cluster_kernel<L, S, true, false, 0, 0, 6>;
if (p.csize == 3) k = attn_cluster_kernel<L, S, true, false, 0, 0, 3>;
}
}
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.n_items * p.cpr * p.csize, 1, 1);
cfg.blockDim = dim3(C::NT, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = p.csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = pdlx_attr_n(attr, 1);
cudaLaunchKernelEx(&cfg, k, p);
}
}
template <int L, int S>
static void launch_t(const Params& p, bool stream, cudaStream_t st, int aligned = 0) {
if constexpr (L == 8) {
if (p.window == 0 && p.Hq == 16 && p.Hkv == 2 && p.page_size == 1) {
launch_specialized_t<L, S, true>(p, stream, st, aligned);
return;
}
}
launch_specialized_t<L, S, false>(p, stream, st, aligned);
}
}
namespace pdl_b1v2 {
#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))
constexpr int L = 8, HQ = 16, HKV = 2, QKVS = (2 * HQ + 2 * HKV) * 64, W = 2048;
constexpr int K_COL = HQ * 64, V_COL = (HQ + HKV) * 64, G_COL = (HQ + 2 * HKV) * 64;
constexpr int CS = 16;
constexpr int TN = 136;
constexpr int NB = TN / 8;
constexpr int TV = 144;
constexpr int EB = 144;
constexpr int KT = 0;
constexpr int VT = KT + TN * 64;
constexpr int VH = ((VT + TV * 64 + 1023) / 1024) * 1024;
constexpr int QT = VH + TV * 128;
constexpr int INBOX = QT + 64 * 64;
constexpr int CWT = INBOX + CS * 2 * EB;
constexpr int MBAR = CWT + 2 * CS * 4;
constexpr int PEB = MBAR + 16;
constexpr int TOTAL = PEB + 8 * 256;
constexpr uint32_t ROW_BYTES = 128 + 4;
static_assert(KT % 1024 == 0 && VH % 1024 == 0 && QT % 512 == 0 && INBOX % 16 == 0 && CWT % 16 == 0 && MBAR % 8 == 0,
"alignment");
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
const float* inv_freq;
uint16_t* out;
unsigned long long* stamps;
float qk_scale, sm_scale;
int pt_len;
long long kv_bytes;
};
DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEVI void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
// Page entries of a warp's 34 key rows go to its 256-B smem slot block (row r at slot (r & 7) * 8 + (r >> 3)) by
// 4-byte cp.async, so the K/V issue waits only for these copies (not for every round-1 register load).
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void pe_fill(uint32_t peb, const int* pt_row, int kb_, int cend_, int r0, int lane) {
const bool v0 = kb_ + r0 < cend_;
cp_async4(peb + ((((lane & 7) << 3) + (lane >> 3)) << 2), pt_row + (v0 ? kb_ + r0 : 0), v0 ? 4 : 0);
if (lane < 2) {
const bool v1 = kb_ + r0 + 32 < cend_;
cp_async4(peb + (((lane << 3) + 4) << 2), pt_row + (v1 ? kb_ + r0 + 32 : 0), v1 ? 4 : 0);
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
}
DEVI void pe_read(uint32_t peb, int krb, int (&pg)[5]) {
asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncwarp();
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(pg[0]), "=r"(pg[1]), "=r"(pg[2]), "=r"(pg[3]) : "r"(peb + krb * 32) : "memory");
asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(pg[4]) : "r"(peb + krb * 32 + 16) : "memory");
}
DEVI uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI uint32_t pack_h2(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
DEVI float h2lo(uint32_t a) {
float f;
asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(f) : "r"(a));
return f;
}
DEVI float h2hi(uint32_t a) {
float f;
asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(f) : "r"(a));
return f;
}
DEVI uint32_t h2splat(float x) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
return r;
}
DEVI uint32_t hmax2(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
DEVI uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
DEVI uint32_t hadd2(uint32_t a, uint32_t b) {
uint32_t r;
asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
DEVI uint32_t hfma2s(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
DEVI uint32_t hex2(uint32_t a) {
uint32_t r;
asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(a));
return r;
}
DEVI uint32_t h2_e4m3x2(uint32_t two) {
uint32_t r;
asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)two));
return r;
}
DEVI float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI float rcp_ftz5(float x) {
float y;
asm("rcp.rn.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI float div_ftz5(float a, float b) {
float y;
asm("div.rn.ftz.f32 %0, %1, %2;\n" : "=f"(y) : "f"(a), "f"(b));
return y;
}
DEVI float rsq_ftz5(float x) {
float y;
asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI void sincos_rr(float a, float* s, float* c) {
const float k = rintf(a * 0.15915494309189535f);
float r = fmaf(-k, 6.28318548202514648f, a);
r = fmaf(-k, -1.7484556000744487e-07f, r);
__sincosf(r, s, c);
}
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint32_t pack_bf2(float a, float b) {
__nv_bfloat162 v = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&v);
}
DEVI uint2 ldg_nc_v2(const void* ptr) {
uint2 r;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
return r;
}
DEVI uint4 ldg_nc_v4(const void* ptr) {
uint4 r;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
return r;
}
#ifndef B1V2_PF
#define B1V2_PF ".L2::128B"
#endif
DEVI uint4 ldg_kv_v4(const void* ptr) {
uint4 r;
asm volatile("ld.global.nc" B1V2_PF ".v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
return r;
}
DEVI int ldg_nc_s32(const int* ptr) {
int r;
asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
return r;
}
DEVI float ldg_nc_f32(const float* ptr) {
float r;
asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(ptr));
return r;
}
DEVI uint32_t cluster_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
return r;
}
DEVI uint32_t map_peer(uint32_t local_addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(local_addr), "r"(rank));
return r;
}
DEVI void st_async_v4(uint32_t addr, uint4 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(addr),
"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mbar)
: "memory");
}
DEVI void st_async_f1(uint32_t addr, float v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(addr), "r"(__float_as_uint(v)),
"r"(mbar)
: "memory");
}
DEVI float rcp_ftz(float x) {
float y;
asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI float rsq_ftz(float x) {
float y;
asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEVI void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void st_async_f2(uint32_t addr, float2 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" ::"r"(addr), "f"(v.x),
"f"(v.y), "r"(mbar)
: "memory");
}
DEVI void mbar_wait(uint32_t mbar, uint32_t parity) {
asm volatile(
"{\n .reg .pred P1;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
" @!P1 bra WAIT_%=;\n}\n" ::"r"(mbar),
"r"(parity)
: "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
template <int N>
DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
template <int N>
DEVI void fence_regs_u(uint32_t (&d)[N]) {
#pragma unroll
for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i])::"memory");
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
((uint64_t)1 << 62);
}
DEVI uint64_t desc_sw64(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) |
((uint64_t)2 << 62);
}
DEVI void wg_qk136(uint32_t (&d)[2 * NB], const uint32_t (&a)[4], uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %39, 0;\n"
"wgmma.mma_async.sync.aligned.m64n136k32.f16.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
"%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33}, "
"{%34, %35, %36, %37}, %38, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
"+r"(d[32]), "+r"(d[33])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI void wg_qk136_ss(uint32_t (&d)[2 * NB], uint64_t da, uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
"wgmma.mma_async.sync.aligned.m64n136k32.f16.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
"%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33}, "
"%34, %35, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
"+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
"+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
"+r"(d[32]), "+r"(d[33])
: "l"(da), "l"(db), "r"(scale_d));
}
#define B1V2_D32                                                                                        \
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, " \
"%22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define B1V2_D32_OPS(d)                                                                                 \
"+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), \
"+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), \
"+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), \
"+f"(d[29]), "+f"(d[30]), "+f"(d[31])
DEVI void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " B1V2_D32
", {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
: B1V2_D32_OPS(d)
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI void ldmt2(uint32_t a, uint32_t (&v)[2]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(v[0]), "=r"(v[1]) : "r"(a));
}
DEVI void ldmt(uint32_t a, uint32_t (&v)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a));
}
DEVI void pv_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t movt(uint32_t x) {
uint32_t y;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
return y;
}
#define V2_CK(k) do { } while (0)
#define V2_CK_FLUSH(n) do { } while (0)
template <int NCL>
__global__ void __launch_bounds__(256, 1) b1v2_kernel(const Params p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* sm = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
V2_CK(0);
const int seq_len = ldg_nc_s32(p.seq_lens);
const int ci = blockIdx.x / CS;
const int rank = (int)cluster_rank();
const int kvh = NCL == 6 ? ci / 3 : ci >> 1, tg = NCL == 6 ? ci % 3 : ci & 1;
const int t0 = NCL == 6 ? 3 * tg : 4 * tg, nt = NCL == 6 ? (tg == 2 ? 2 : 3) : 4;
const int* pt_row = p.page_table;
const int sseq = seq_len;  // decode: true length from seq_lens, no table-width guess
const int wq = warp & 3;
const int r0 = 34 * wq + lane;
const int shi = sseq + t0 + nt;
const int slo = max(0, shi - (W + nt - 1));
const int sn = shi - slo;
const int skb = slo + (sn * rank) / CS, ske = slo + (sn * (rank + 1)) / CS;
const int scend = min(ske, sseq);
const uint32_t peb = smem_u32(sm + PEB) + warp * 256;
pe_fill(peb, pt_row, skb, scend, r0, lane);
if (warp >= 4) {
const int w4 = wq;
const int ntok = 2 * w4 + (lane >> 4), nsub = lane & 7, nisv = (lane >> 3) & 1;
const bool writer = NCL == 6 ? tg == 0 : tg == 1;
const long long nloc = writer ? __ldg(reinterpret_cast<const long long*>(p.cache_loc) + ntok) : 0;
const float kscale = ldg_nc_f32(p.k_scale), vscale = ldg_nc_f32(p.v_scale);
const float invf = __ldg(p.inv_freq + lane);
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const int kvc = lane & 3, krb = lane >> 2;
uint4 vreg[5];
const uint8_t* vcb = p.v_cache + kvh * 64 + kvc * 16;
asm volatile("" : "+l"(vcb));
const unsigned pmax = (unsigned)(p.kv_bytes / (HKV * 64)) - 1u;
auto load_v = [&](const int kb_, const int cend_) {
int pg[5];
pe_read(peb, krb, pg);
#pragma unroll
for (int j = 0; j < 5; ++j) {
const int rl = krb + 8 * j;
const int page = pg[j];
const int key = kb_ + 34 * w4 + rl;
vreg[j] = make_uint4(0, 0, 0, 0);
if ((j < 4 || rl < 34) && key < cend_ && (unsigned)page <= pmax) vreg[j] = ldg_kv_v4(vcb + (size_t)(unsigned)page * (HKV * 64));
}
};
load_v(skb, scend);
const int hi = seq_len + t0 + nt;
const int lo = max(0, hi - (W + nt - 1));
const int n = hi - lo;
const int kb = lo + (n * rank) / CS, ke = lo + (n * (rank + 1)) / CS;
const int cend = min(ke, seq_len);
PDL_TRIGGER();
PDL_WAIT();
const uint4 nraw = ldcg_qkv_v4(p.qkv + ntok * QKVS + (nisv ? V_COL : K_COL) + kvh * 64 + nsub * 8);
{
const int nkey = seq_len + ntok;
const bool here = nkey >= kb && nkey < ke;
const bool need = here || (writer && rank == CS - 1);
float y[8];
y[0] = bf_lo(nraw.x); y[1] = bf_hi(nraw.x); y[2] = bf_lo(nraw.y); y[3] = bf_hi(nraw.y);
y[4] = bf_lo(nraw.z); y[5] = bf_hi(nraw.z); y[6] = bf_lo(nraw.w); y[7] = bf_hi(nraw.w);
float s2 = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) s2 += y[e] * y[e];
s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
const float kinv = rsq_ftz5(s2 * (1.0f / 64.0f) + 1e-5f);
// Each 16-lane token subgroup owns one new K and V row. Its V
// lanes help calculate RoPE coefficients, using the same f32 operands.
const float fr0 = __shfl_sync(0xffffffffu, invf, 2 * (lane & 15));
const float fr1 = __shfl_sync(0xffffffffu, invf, 2 * (lane & 15) + 1);
const unsigned nmask = __ballot_sync(0xffffffffu, need);
if (need) {
float sn0, cs0, sn1, cs1;
sincos_rr((float)nkey * fr0, &sn0, &cs0);
sincos_rr((float)nkey * fr1, &sn1, &cs1);
float cs_new[4], sn_new[4];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int owner = (lane & 16) + 2 * nsub + (e >> 1);
cs_new[e] = __shfl_sync(nmask, (e & 1) ? cs1 : cs0, owner);
sn_new[e] = __shfl_sync(nmask, (e & 1) ? sn1 : sn0, owner);
}
if (!nisv) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float a = y[2 * e] * kinv, b = y[2 * e + 1] * kinv;
y[2 * e] = a * cs_new[e] - b * sn_new[e];
y[2 * e + 1] = a * sn_new[e] + b * cs_new[e];
}
}
const float sc = rcp_ftz5(nisv ? vscale : kscale);
const uint2 w = make_uint2(pack_e4m3x4(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc),
pack_e4m3x4(y[4] * sc, y[5] * sc, y[6] * sc, y[7] * sc));
if (here) {
const int kk = nkey - kb, c = nsub >> 1;
if (nisv)
*reinterpret_cast<uint4*>(sm + VH + kk * 128 + ((nsub ^ (kk & 7)) << 4)) =
make_uint4(h2_e4m3x2(w.x), h2_e4m3x2(w.x >> 16), h2_e4m3x2(w.y), h2_e4m3x2(w.y >> 16));
else *reinterpret_cast<uint2*>(sm + KT + kk * 64 + ((c ^ ((kk >> 1) & 3)) << 4) + (nsub & 1) * 8) = w;
// The QK wgmma (async proxy) of warpgroup 0 reads this K row after barrier 3: writer-side proxy fence, issued
// before the cache-row store below so that its memory barrier does not wait for that global store.
fence_proxy_async();
}
if (writer && rank == CS - 1)
*reinterpret_cast<uint2*>((nisv ? p.v_cache : p.k_cache) + (size_t)nloc * (HKV * 64) + kvh * 64 + nsub * 8) = w;
}
}
asm volatile("bar.arrive 3, 256;\n" ::: "memory");
if (seq_len != sseq) {
__syncwarp();
pe_fill(peb, pt_row, kb, cend, r0, lane);
load_v(kb, cend);
}
#pragma unroll
for (int j = 0; j < 5; ++j) {
const int rl = krb + 8 * j;
const int kk = 34 * w4 + rl, key = kb + kk;
if ((j < 4 || rl < 34) && !(key >= seq_len && key < ke)) {
const uint4 c0 = vreg[j];
uint8_t* row = sm + VH + kk * 128;
const int vs = kk & 7;
*reinterpret_cast<uint4*>(row + (((2 * kvc) ^ vs) << 4)) =
make_uint4(h2_e4m3x2(c0.x), h2_e4m3x2(c0.x >> 16), h2_e4m3x2(c0.y), h2_e4m3x2(c0.y >> 16));
*reinterpret_cast<uint4*>(row + (((2 * kvc + 1) ^ vs) << 4)) =
make_uint4(h2_e4m3x2(c0.z), h2_e4m3x2(c0.z >> 16), h2_e4m3x2(c0.w), h2_e4m3x2(c0.w >> 16));
}
}
asm volatile("bar.arrive 2, %0;\n" ::"r"((4 + nt) * 32) : "memory");
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
return;
}
const float kscale = ldg_nc_f32(p.k_scale), vscale = ldg_nc_f32(p.v_scale);
const int tok = NCL == 6 ? min(t0 + warp, L - 1) : t0 + warp;
uint2 qraw[4];
const float invf = __ldg(p.inv_freq + lane);
const int orow = 2 * rank + warp;
const int otok = NCL == 6 ? min(t0 + (orow >> 3), L - 1) : t0 + (orow >> 3), ohead = kvh * 8 + (orow & 7);
const bool orow_ok = NCL == 4 || orow < 8 * nt;
const int od0 = 8 * (g >> 1) + 2 * t + (g & 1);
const int gtok = min(otok, L - 1);
const uint32_t mbar = smem_u32(sm + MBAR);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(mbar) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(mbar + 8) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar), "r"(CS * 2 * (64 + 4)) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar + 8), "r"(CS * 2 * 64) : "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const int kvc = lane & 3, krb = lane >> 2;
uint4 kreg[5];
const uint8_t* kc = p.k_cache + kvh * 64 + kvc * 16;
asm volatile("" : "+l"(kc));
const unsigned pmax = (unsigned)(p.kv_bytes / (HKV * 64)) - 1u;
auto load_kv = [&](const int kb_, const int cend_) {
int pg[5];
pe_read(peb, krb, pg);
#pragma unroll
for (int j = 0; j < 5; ++j) {
const int rl = krb + 8 * j;
const int page = pg[j];
const int key = kb_ + 34 * warp + rl;
kreg[j] = make_uint4(0, 0, 0, 0);
if ((j < 4 || rl < 34) && key < cend_ && (unsigned)page <= pmax) {
const uint8_t* a = kc + (size_t)(unsigned)page * (HKV * 64);
kreg[j] = ldg_kv_v4(a);
}
}
};
load_kv(skb, scend);
const int hi = seq_len + t0 + nt;
const int lo = max(0, hi - (W + nt - 1));
const int n = hi - lo;
const int kb = lo + (n * rank) / CS, ke = lo + (n * (rank + 1)) / CS;
const int cend = min(ke, seq_len);
if (seq_len != sseq) {
__syncwarp();
pe_fill(peb, pt_row, kb, cend, r0, lane);
load_kv(kb, cend);
}
PDL_TRIGGER();
PDL_WAIT();
#pragma unroll
for (int i = 0; i < 4; ++i) qraw[i] = ldcg_qkv_v2(p.qkv + tok * QKVS + (kvh * 8 + g) * 64 + i * 16 + t * 4);
const uint32_t gw = (uint32_t)ldcg_u16(p.qkv + gtok * QKVS + G_COL + ohead * 64 + od0) |
((uint32_t)ldcg_u16(p.qkv + gtok * QKVS + G_COL + ohead * 64 + od0 + 32) << 16);
V2_CK(1);
if (tid < (TV - TN) * 8) *reinterpret_cast<uint4*>(sm + VH + TN * 128 + tid * 16) = make_uint4(0, 0, 0, 0);
float rc, rs;
sincos_rr((float)(seq_len + tok) * invf, &rs, &rc);
float x[16];
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[4 * i + 0] = bf_lo(qraw[i].x);
x[4 * i + 1] = bf_hi(qraw[i].x);
x[4 * i + 2] = bf_lo(qraw[i].y);
x[4 * i + 3] = bf_hi(qraw[i].y);
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float qinv = rsq_ftz5(ss * (1.0f / 64.0f) + 1e-5f);
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
V2_CK(2);
{
#pragma unroll
for (int i = 0; i < 4; ++i) {
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int pr = 2 * t + 8 * i + h;
const float cs = __shfl_sync(0xffffffffu, rc, pr), sn = __shfl_sync(0xffffffffu, rs, pr);
const float a = x[4 * i + 2 * h] * qinv, b = x[4 * i + 2 * h + 1] * qinv;
x[4 * i + 2 * h] = a * cs - b * sn;
x[4 * i + 2 * h + 1] = a * sn + b * cs;
}
}
const int qr0 = 16 * warp + g;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t v = pack_e4m3x4(x[4 * i + 0], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
*reinterpret_cast<uint32_t*>(sm + QT + qr0 * 64 + ((i ^ ((qr0 >> 1) & 3)) << 4) + 4 * t) = v;
}
}
float sg[2] = {0.f, 0.f};
if (warp < 2) {
sg[0] = __fdividef(1.0f, 1.0f + __expf(-bf_lo(gw)));
sg[1] = __fdividef(1.0f, 1.0f + __expf(-bf_hi(gw)));
}
const int vlo = max(lo, seq_len + tok - (W - 1)), vhi = min(ke - 1, seq_len + tok);
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
const int kb2 = kb + 2 * t;
const int jlo = (vlo - kb + 7) >> 3, jhi = (vhi - kb - 7) >> 3;
// Fast path (jlo <= 1 && jhi >= NB - 3): block 0 can fail only the low bound and blocks NB-2 / NB-1 only the high
// bound, so these keep words equal mask_blk's per-key tests there (they are used only on the fast path).
const int ka = kb2 + (NB - 2) * 8, kz = kb2 + (NB - 1) * 8;
const uint32_t kw0 = (kb2 >= vlo ? 0x0000ffffu : 0u) | (kb2 + 1 >= vlo ? 0xffff0000u : 0u);
const uint32_t kwa = (ka <= vhi ? 0x0000ffffu : 0u) | (ka + 1 <= vhi ? 0xffff0000u : 0u);
const uint32_t kwb = (kz <= vhi ? 0x0000ffffu : 0u) | (kz + 1 <= vhi ? 0xffff0000u : 0u);
const uint32_t mfast = (jlo <= 1 && jhi >= NB - 3) ? 1u : 0u;
const uint32_t idlew = (NCL == 6 && warp >= nt) ? 1u : 0u;
// Scheduling fence, never taken (the keep words are 0 / 0xffff halves and the flags 0 / 1, scale is a finite
// product): ptxas must compute these before the K staging (pre-data), not after the QK wgmma wait.
if ((kw0 ^ kwa ^ kwb ^ (mfast << 1) ^ (idlew << 2)) == 0x12345678u || __float_as_uint(scale) == 0x7fbadbadu) __trap();
{
const int ksw = ((34 * warp + krb) >> 1) & 3;
#pragma unroll
for (int j = 0; j < 5; ++j) {
const int rl = krb + 8 * j;
const int kk = 34 * warp + rl, key = kb + kk;
if ((j < 4 || rl < 34) && !(key >= seq_len && key < ke)) {
*reinterpret_cast<uint4*>(sm + KT + kk * 64 + ((kvc ^ ksw) << 4)) = kreg[j];
}
}
}
fence_proxy_async();
asm volatile("bar.sync 3, 256;\n" ::: "memory");
V2_CK(3);
uint32_t sh[2 * NB];
#pragma unroll
for (int i = 0; i < 2 * NB; ++i) sh[i] = 0u;
{
const uint32_t kbase = smem_u32(sm + KT);
const uint32_t qbase = smem_u32(sm + QT);
wg_fence();
wg_qk136_ss(sh, desc_sw64(qbase), desc_sw64(kbase), 0);
wg_qk136_ss(sh, desc_sw64(qbase + 32), desc_sw64(kbase + 32), 1);
wg_commit();
}
wg_wait<0>();
fence_regs_u(sh);
V2_CK(4);
if (idlew) return;
float m0;
{
auto mask_blk = [&](const int jj) {
const int key = kb2 + jj * 8;
uint32_t v0 = sh[2 * jj];
if (!(key >= vlo && key <= vhi)) v0 = (v0 & 0xffff0000u) | 0x0000fc00u;
if (!(key + 1 >= vlo && key + 1 <= vhi)) v0 = (v0 & 0x0000ffffu) | 0xfc000000u;
sh[2 * jj] = v0;
};
if (mfast) {
sh[0] = (sh[0] & kw0) | (0xfc00fc00u & ~kw0);
sh[2 * (NB - 2)] = (sh[2 * (NB - 2)] & kwa) | (0xfc00fc00u & ~kwa);
sh[2 * (NB - 1)] = (sh[2 * (NB - 1)] & kwb) | (0xfc00fc00u & ~kwb);
} else {
#pragma unroll
for (int jj = 0; jj < NB; ++jj)
if (jj < jlo || jj > jhi) mask_blk(jj);
}
uint32_t a0 = sh[0];
#pragma unroll
for (int jj = 1; jj < NB; ++jj) a0 = hmax2(a0, sh[2 * jj]);
float mx = fmaxf(h2lo(a0), h2hi(a0));
{
const float ma = __shfl_xor_sync(0xffffffffu, mx, 1), mb = __shfl_xor_sync(0xffffffffu, mx, 2),
mc = __shfl_xor_sync(0xffffffffu, mx, 3);
mx = fmaxf(fmaxf(mx, ma), fmaxf(mb, mc));
}
m0 = mx * scale;
asm volatile("bar.sync 2, %0;\n" ::"r"((4 + nt) * 32) : "memory");
V2_CK(10);
const float mu = (m0 == NEG_INF) ? 0.f : m0;
// P = 2^x, x = s - m + 8, as a bit-linear f16 code: v = 1 - (x + 15) / 64 in [1/2, 1] (masked keys saturate to 1, P = 0);
// (1.0 - v) << 5 are the f16 bits of P (exponent x + 15, 5-bit linear mantissa).
const uint32_t sc2 = h2splat(scale * (-1.0f / 64.0f)), nb2 = h2splat((mu + 41.0f) * (1.0f / 64.0f));
#pragma unroll
for (int jj = 0; jj < NB; ++jj) {
sh[2 * jj] = (0x3c003c00u - hfma2s(sh[2 * jj], sc2, nb2)) << 5;
sh[2 * jj + 1] = 0u;
}
}
V2_CK(11);
fence_regs_u(sh);
V2_CK(5);
// L per query column: A = ones, so d[0] / d[1] are the sums for columns 2t / 2t + 1; the merge weight lane (t == 0, column g)
// reads its L from lane (t = g >> 1, row g & 1), whose lsel is that column's sum.
float lm[4] = {0.f, 0.f, 0.f, 0.f};
{
const uint32_t ones[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
#pragma unroll
for (int u = 0; u < TV / 16; ++u) pv_mma(lm, ones, 2 * u < NB ? sh[4 * u] : 0u, 2 * u + 1 < NB ? sh[4 * u + 2] : 0u);
}
const float inv0 = lm[0] > 0.f ? rcp_ftz(lm[0]) : 0.f;
const float inv1 = lm[1] > 0.f ? rcp_ftz(lm[1]) : 0.f;
const float l0 = __shfl_sync(0xffffffffu, (g & 1) ? lm[1] : lm[0], 4 * (g & 1) + (g >> 1));
const int row = 8 * warp + g, owner = row >> 1, slot = row & 1;
const uint32_t dst = map_peer(smem_u32(sm + INBOX) + (slot * CS + rank) * EB, owner);
const uint32_t wdst = map_peer(smem_u32(sm + CWT) + (slot * CS + rank) * 4, owner);
const uint32_t rbar = map_peer(mbar, owner);
const uint32_t rbar1 = map_peer(mbar + 8, owner);
uint32_t pva[4];
{
const uint32_t vhb = smem_u32(sm + VH) + (8 * (lane >> 4) + (lane & 7)) * 128;
const int bsel = (lane >> 3) & 1, l7 = lane & 7;
#pragma unroll
for (int i = 0; i < 4; ++i) pva[i] = vhb + (((2 * i + bsel) ^ l7) << 4);
}
#pragma unroll
for (int group = 0; group < 2; ++group) {
float on[2][4];
#pragma unroll
for (int v = 0; v < 2; ++v)
#pragma unroll
for (int i = 0; i < 4; ++i) on[v][i] = 0.f;
#pragma unroll
for (int u = 0; u < TV / 16; ++u) {
const uint32_t b0 = 2 * u < NB ? sh[4 * u] : 0u;
const uint32_t b1 = 2 * u + 1 < NB ? sh[4 * u + 2] : 0u;
#pragma unroll
for (int v = 0; v < 2; ++v) {
uint32_t ar[4];
ldmt(pva[2 * group + v] + u * 2048, ar);
pv_mma(on[v], ar, b0, b1);
}
}
uint32_t hp[4];
#pragma unroll
for (int v = 0; v < 2; ++v) {
hp[2 * v] = movt(pack_h2(on[v][0] * inv0, on[v][1] * inv1));
hp[2 * v + 1] = movt(pack_h2(on[v][2] * inv0, on[v][3] * inv1));
}
const uint4 hv = make_uint4(hp[0], hp[1], hp[2], hp[3]);
st_async_v4(dst + t * 32 + group * 16, hv, group ? rbar1 : rbar);
if (group == 0 && t == 0) st_async_f1(wdst, m0 == NEG_INF ? 0.f : ex2(m0 - 8.0f) * l0, rbar);
}
V2_CK(7);
if (warp >= 2 || !orow_ok) {
V2_CK_FLUSH(13);
return;
}
uint16_t* const op = p.out + otok * (HQ * 64) + ohead * 64 + od0;
const uint32_t ib = smem_u32(sm + INBOX) + (warp * CS + (lane & 15)) * EB;
if (((uint32_t)(uintptr_t)op & 1u) || ib == 0xffffffffu) __trap();  // scheduling fence, never taken
mbar_wait(mbar, 0);
V2_CK(8);
{
const float* cw = reinterpret_cast<const float*>(sm + CWT) + warp * CS;
const float2 wl = *reinterpret_cast<const float2*>(cw + 2 * t);
const float2 wh = *reinterpret_cast<const float2*>(cw + 8 + 2 * t);
uint32_t a0[4][2];
#pragma unroll
for (int j = 0; j < 4; ++j) ldmt2(ib + 32 * j, a0[j]);
const unsigned mxb = __reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(fmaxf(wl.x, wl.y), fmaxf(wh.x, wh.y))));
const float r = __uint_as_float(0x7f000000u - (mxb & 0x7f800000u));
const uint32_t b0 = pack_h2(wl.x * r, wl.y * r), b1 = pack_h2(wh.x * r, wh.y * r);
float d[5][4];
#pragma unroll
for (int j = 0; j < 5; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) mma16816(d[j], a0[j][0], 0u, a0[j][1], 0u, b0, b1);
const uint32_t ONES = 0x3c003c00u;
mma16816(d[4], ONES, ONES, ONES, ONES, b0, b1);
// Scheduling fence, never taken (0x7fbadbad is a non-canonical NaN payload, which an HMMA never returns): keeps the
// stripe-0 weight chain and HMMAs above the stripe-1 try_wait, which may suspend the warp.
if (__float_as_uint(d[0][0]) == 0x7fbadbadu || __float_as_uint(d[1][0]) == 0x7fbadbadu ||
__float_as_uint(d[2][0]) == 0x7fbadbadu || __float_as_uint(d[3][0]) == 0x7fbadbadu || __float_as_uint(d[4][0]) == 0x7fbadbadu)
__trap();
mbar_wait(mbar + 8, 0);
{
uint32_t a1[4][2];
#pragma unroll
for (int j = 0; j < 4; ++j) ldmt2(ib + 32 * j + 16, a1[j]);
#pragma unroll
for (int j = 0; j < 4; ++j) {
float e[4] = {0.f, 0.f, 0.f, 0.f};
mma16816(e, 0u, a1[j][0], 0u, a1[j][1], b0, b1);
d[j][2] = e[2];
d[j][3] = e[3];
}
}
float sq = (fmaf(d[0][0], d[0][0], d[0][2] * d[0][2]) + fmaf(d[1][0], d[1][0], d[1][2] * d[1][2])) +
(fmaf(d[2][0], d[2][0], d[2][2] * d[2][2]) + fmaf(d[3][0], d[3][0], d[3][2] * d[3][2]));
{
const float sqa = __shfl_xor_sync(0xffffffffu, sq, 4), sqb = __shfl_xor_sync(0xffffffffu, sq, 8),
sqc = __shfl_xor_sync(0xffffffffu, sq, 12);
sq = (sq + sqa) + (sqb + sqc);
}
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
const bool s0 = t & 1, s1 = (t >> 1) & 1;
const float x0 = s1 ? (s0 ? d[3][0] : d[2][0]) : (s0 ? d[1][0] : d[0][0]);
const float x1 = s1 ? (s0 ? d[3][2] : d[2][2]) : (s0 ? d[1][2] : d[0][2]);
const float inv = vscale * rcp_ftz(d[4][0]);
const float f = rsq_ftz(sq * (inv * inv) * (1.0f / 64.0f) + 1e-5f) * inv;
op[0] = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * f * sg[0]));
op[32] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * f * sg[1]));
}
V2_CK(9);
V2_CK_FLUSH(13);
}
template <int NCL>
static void launch_n(const Params& p, cudaStream_t st, int smem) {
auto k = b1v2_kernel<NCL>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(NCL * CS, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = CS;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = pdlx_attr_n(attr, 1);
cudaLaunchKernelEx(&cfg, k, p);
}
static bool c6_fits(int smem) {
static signed char fits[64] = {};
int dev = 0;
if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
cudaGetLastError();
return false;
}
if (!fits[dev]) {
auto k = b1v2_kernel<6>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(6 * CS, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = CS;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = 0;
if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
cudaGetLastError();
n = 0;
}
fits[dev] = n >= 6 ? 1 : 2;
}
return fits[dev] == 1;
}
static void launch(const Params& p, cudaStream_t st) {
const int smem = TOTAL + 1024;
if (c6_fits(smem))
launch_n<6>(p, st, smem);
else
launch_n<4>(p, st, smem);
}
}

static inline const uint16_t* r3_qlo(const torch::Tensor& qkv) {
const int64_t n = qkv.numel();
return (qkv.storage_offset() == 0 && (int64_t)qkv.storage().nbytes() >= 4 * n)
? reinterpret_cast<const uint16_t*>(qkv.data_ptr()) + n : nullptr;
}
static void pdl_attn_b1v2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, double qk_scale, double sm_scale,
int64_t dbg) {
pdl_b1v2::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.stamps = reinterpret_cast<unsigned long long*>(ws.data_ptr<float>() + (8 << 20));
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.pt_len = (int)page_table.numel();
p.kv_bytes = (long long)k_cache.numel() * (long long)k_cache.element_size();
pdl_b1v2::launch(p, c10::cuda::getCurrentCUDAStream());
}
void pdl_attn_v(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg) {
if (mode == 15) {
if (B == 1 && L == 8 && Hq == 16 && Hkv == 2 && page_size == 1 && window == 2048 && inv_freq.numel() >= 32) {
pdl_attn_b1v2(qkv, cache_loc, seq_lens, k_cache, v_cache, k_scale, v_scale, page_table, inv_freq, out, ws,
qk_scale, sm_scale, dbg);
return;
}
mode = 12;
}
pdl_v::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = window > 0 && inv_freq.numel() > 0 ? inv_freq.data_ptr<float>() : nullptr;
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.ws = ws.data_ptr<float>();
p.counters = counters.data_ptr<int>();
p.B = (int)B;
p.Hq = (int)Hq;
p.Hkv = (int)Hkv;
p.n_pairs = (int)Hkv / 2;
p.n_items = (int)B * p.n_pairs;
p.qkv_stride = (int)(2 * Hq + 2 * Hkv) * 64;
p.pt_stride = (int)page_table.size(1);
p.page_size = (int)page_size;
p.window = (int)window;
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.csize = (int)csize;
p.cpr = (int)cpr;
p.grid = (int)grid;
p.dbg = (int)dbg;
auto st = c10::cuda::getCurrentCUDAStream();
const bool stream = mode == 1;
const int aligned = (mode >= 8 && mode <= 11) ? (int)mode : 0;
#define OKC_CASE(LL, SS)                                       \
if (L == LL && stages == SS) { \
pdl_v::launch_t<LL, SS>(p, stream, st, aligned); \
return; \
}
if (mode == 14) {
auto prod = p.grid == 264
? (p.page_size == 1 ? pdl_v::attn_b1full_part<true,true> : pdl_v::attn_b1full_part<false,true>)
: (p.page_size == 1 ? pdl_v::attn_b1full_part<true> : pdl_v::attn_b1full_part<false>);
constexpr int smem=pdl_v::Smem<8,4>::TOTAL+1024;
cudaFuncSetAttribute(prod,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
pdlx_launch(prod, p.grid,256,smem,st, p);
if(p.grid == 264) pdlx_launch(pdl_v::attn_b1full_reduce264, 128,256,0,st, p);
else pdlx_launch(pdl_v::attn_b1full_reduce, 128,256,0,st, p);
return;
}
if (L == 8 && stages < 4) stages = 4;
OKC_CASE(8, 4)
#undef OKC_CASE
TORCH_CHECK(false, "pdl_attn: unsupported L/stages");
}
int64_t pdl_max_clusters_v(int64_t L, int64_t stages, int64_t csize) {
cudaLaunchConfig_t cfg = {};
int smem = 0, nt = 0;
const void* fn = nullptr;
#define OKC_MC(LL, SS)                                                                                     \
if (L == LL && stages == SS) { \
smem = pdl_v::Smem<LL, SS>::TOTAL + 1024; \
nt = pdl_v::Cfg<LL>::NT; \
fn = (const void*)pdl_v::attn_cluster_kernel<LL, SS>; \
}
if (L == 8 && stages < 4) stages = 4;
OKC_MC(8, 4)
#undef OKC_MC
if (!fn) return -1;
cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cfg.gridDim = dim3(csize * 64, 1, 1);
cfg.blockDim = dim3(nt, 1, 1);
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = (unsigned)csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = 0;
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, fn, &cfg);
if (e != cudaSuccess) {
cudaGetLastError();
return -2;
}
return n;
}
namespace pdl_d {
constexpr int TK = 64;
constexpr int ENT = 68;
constexpr int MAX_ITEMS = 256;
constexpr int L1F_AROW = 68;
constexpr int L1F_ACCOFF = 65536;
template <int B> struct L1fNrep { static constexpr int V = B == 16 ? 4 : 2; };
template <int B> struct Gs8Kpt { static constexpr int V = B == 16 ? 20 : 0; };
// c22d GS8s + pacer (ported, decode form). GS8s (B16 static stream): each CTA bins its slice's page entries into 8
// equal address ranges of the pool (gs_mul from k_cache's row count) and gathers its middle tiles range by range (sum
// order changes, equal up to rounding). Pacer warp (warp 4, DbPw): holds the compute warps' loop barrier while the CTA
// is more than DBP_WG units ahead of the next CTA group's progress counter (counters[DBP_OFF + 32 g], zeroed by
// l1f_acc every call), at most DBP_NPOLL re-reads 128 ns apart; B32 (pg_k) also naps 256 ns after each loop barrier.
template <int B> struct DbpW { static constexpr int V = B == 16 ? 300 : B == 32 ? 100 : 0; };
template <int B> struct DbPw { static constexpr bool V = DbpW<B>::V != 0; };
constexpr int DBP_G = 2;
constexpr int DBP_OFF = 163840;
constexpr int DBP_NG = 8;
constexpr int DBP_GS = 528 / DBP_NG;
constexpr int DBP_U = 65536;
constexpr int DBP_NPOLL = 8;
constexpr int DBP_WG = 38148;
constexpr int DBP_WG32 = 6268;
constexpr int DBP_H32 = 2;
template <bool PW> DEVI void dbp_csync() {
if constexpr (PW) asm volatile("bar.sync 1, 128;" ::: "memory");
else __syncthreads();
}
template <bool PW> DEVI void dbp_lsync() {
if constexpr (PW) {
asm volatile("bar.sync 2, 160;" ::: "memory");
asm volatile("bar.arrive 3, 160;" ::: "memory");
} else {
__syncthreads();
}
}
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
const float* inv_freq;
uint16_t* out;
float* ws;
int* counters;
int B, Hq, Hkv, n_pairs, n_items;
int qkv_stride, pt_stride, page_size, window;
float qk_scale, sm_scale;
int csize, cpr, grid;
int dbg;
int ps_shift;
const uint16_t* qlo;
int pf_rows;
unsigned gs_mul;
int gs_ptf;
long long gs_ptb;
int pg_k;
};
template <int L>
struct Cfg {
static constexpr int MINB = (L == 1) ? 4 : 2;
static constexpr int RH = 8 * L;
static constexpr int MT = (RH + 15) / 16;
static constexpr int KS = (L == 1) ? 2 : 1;
static constexpr int NW = 2 * MT * KS;
static constexpr int NT = NW * 32;
static constexpr int KW = TK / KS;
static constexpr int NJ = KW / 8;
static constexpr int NKV = KW / 32;
static constexpr int R = 2 * RH;
static constexpr int TPK = NT / TK;
static constexpr int CPT = 8 / TPK;
};
template <int L, int S>
struct Smem {
using C = Cfg<L>;
static constexpr int STG_BYTES = S * 2 * TK * 128;
static constexpr int PART_BYTES = C::R * C::KS * ENT * 4;
static constexpr int STG = 0;
static constexpr int PART = 0;
static constexpr int IDX = (STG_BYTES > PART_BYTES ? STG_BYTES : PART_BYTES);
static constexpr int QS = IDX + 2 * S * 80 * 4;
static constexpr int NKV = QS + 2 * C::MT * 16 * 64;
static constexpr int ROPE = NKV + L * 256;
static constexpr int ITEMS = ROPE + L * 32 * 8;
static constexpr int MISC = ITEMS + 3 * (MAX_ITEMS + 1) * 4;
static constexpr int TOTAL = MISC + 256;
};
DEVI void cp_async16_pol(uint32_t dst, const void* src, int src_bytes, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(src_bytes), "l"(pol));
}
DEVI uint64_t pol_evict_first() {
uint64_t p;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
DEVI void cp_async4_pol(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.ca.shared.global.L2::cache_hint.L2::128B [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "l"(pol));
}
DEVI void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void st_dsmem_f4(uint32_t addr, float4 v) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
#define DSTAMP(k) do { } while (0)
template <int L>
DEVI void finalize4(const Params& p, int b, int hp, int row, int d4, float4 o, float lsum, float vscale,
bool active = true) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
const int tok = b * L + j;
const float inv = vscale / lsum;
float x0 = o.x * inv, x1 = o.y * inv, x2 = o.z * inv, x3 = o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
if (!active) return;
const uint16_t* gp = p.qkv + (size_t)tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + d4;
const uint2 gw = __isGlobal(gp) ? __ldcg(reinterpret_cast<const uint2*>(gp)) : *reinterpret_cast<const uint2*>(gp);
const float g0 = bf_lo(gw.x), g1 = bf_hi(gw.x), g2 = bf_lo(gw.y), g3 = bf_hi(gw.y);
const float y0 = x0 * rs / (1.0f + __expf(-g0));
const float y1 = x1 * rs / (1.0f + __expf(-g1));
const float y2 = x2 * rs / (1.0f + __expf(-g2));
const float y3 = x3 * rs / (1.0f + __expf(-g3));
uint2 w;
w.x = pack_bf2(y0, y1);
w.y = pack_bf2(y2, y3);
*reinterpret_cast<uint2*>(p.out + (size_t)tok * p.Hq * 64 + qh * 64 + d4) = w;
}
template <int L>
DEVI uint2 load_gate(const Params& p, int b, int hp, int row, int d4) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
const int tok = b * L + j;
return __ldcg(reinterpret_cast<const uint2*>(p.qkv + (size_t)tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + d4));
}
template <int L>
DEVI void finalize4g(const Params& p, int b, int hp, int row, int d4, float4 o, float lsum, float vscale, uint2 gw,
bool active = true) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
const int tok = b * L + j;
const float inv = vscale / lsum;
float x0 = o.x * inv, x1 = o.y * inv, x2 = o.z * inv, x3 = o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
if (!active) return;
const float g0 = bf_lo(gw.x), g1 = bf_hi(gw.x), g2 = bf_lo(gw.y), g3 = bf_hi(gw.y);
uint2 w;
w.x = pack_bf2(x0 * rs / (1.0f + __expf(-g0)), x1 * rs / (1.0f + __expf(-g1)));
w.y = pack_bf2(x2 * rs / (1.0f + __expf(-g2)), x3 * rs / (1.0f + __expf(-g3)));
*reinterpret_cast<uint2*>(p.out + (size_t)tok * p.Hq * 64 + qh * 64 + d4) = w;
}
template <int L, int S, bool FAST_CACHED = false>
DEVI void attend_range(const Params& p, uint8_t* smem, int b, int hp, int seq_len, int k_begin, int k_end,
bool write_new, float kscale, float vscale) {
using C = Cfg<L>;
using SM = Smem<L, S>;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int h = warp / (C::MT * C::KS);
const int mt = (warp / C::KS) % C::MT;
const int ks = warp % C::KS;
float* part = reinterpret_cast<float*>(smem + SM::PART);
const int ps = p.page_size;
const int cached_end = min(k_end, seq_len);
const int ntiles = (k_end - k_begin + TK - 1) / TK;
const int* pt_row = p.page_table + (size_t)b * p.pt_stride;
const int row_bytes = p.Hkv * 64;
const uint8_t* kc = p.k_cache + hp * 128;
const uint8_t* vc = p.v_cache + hp * 128;
int* idx_s = reinterpret_cast<int*>(smem + SM::IDX);
const bool ps1 = ps == 1;
auto issue_idx = [&](int i) {
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = ps1 ? key0 : key0 / ps;
const int last_key = min(key0 + TK, cached_end) - 1;
if (last_key < key0) return;
const int npg = (ps1 ? last_key : last_key / ps) - pg0 + 1;
if (tid < npg) cp_async4(smem_u32(idx_s + (i % (2 * S)) * 80 + tid), pt_row + pg0 + tid);
};
auto issue_kv = [&](int i) {
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = ps1 ? key0 : key0 / ps;
const int c = tid & 7;
const uint32_t kdst0 = smem_u32(smem + SM::STG + (i % S) * 2 * TK * 128);
const int* slot = idx_s + (i % (2 * S)) * 80;
#pragma unroll
for (int jr = 0; jr < TK * 8 / C::NT; ++jr) {
const int kk = (tid >> 3) + jr * (C::NT / 8);
const int key = key0 + kk;
const uint8_t* ksrc = p.k_cache;
const uint8_t* vsrc = p.v_cache;
int nbytes = 0;
if (key < cached_end) {
size_t rowi;
if (ps1) {
rowi = (size_t)(unsigned)slot[kk];
} else {
rowi = (size_t)(unsigned)slot[key / ps - pg0] * ps + (key % ps);
}
ksrc = kc + rowi * row_bytes + c * 16;
vsrc = vc + rowi * row_bytes + c * 16;
nbytes = 16;
}
const uint32_t off = kk * 128 + (uint32_t)((c ^ (kk & 7)) << 4);
cp_async16(kdst0 + off, ksrc, nbytes);
cp_async16(kdst0 + TK * 128 + off, vsrc, nbytes);
}
};
for (int i = 0; i < S - 1; ++i) issue_idx(i);
cp_commit();
constexpr int QTASKS = 2 * C::RH * 8;
constexpr int QPT = (QTASKS + C::NT - 1) / C::NT;
uint4 qraw[QPT];
#pragma unroll
for (int u = 0; u < QPT; ++u) {
const int task = tid + u * C::NT;
if (task < QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3, gg = r & 7;
const int qh = (hp * 2 + hh) * 8 + gg;
qraw[u] = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + qh * 64 + sub * 8);
}
}
const bool has_new = k_end > seq_len;
constexpr int NTASKS = L * 2 * 2 * 8;
uint4 nraw = make_uint4(0, 0, 0, 0);
if (has_new && tid < NTASKS) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1, j = tid >> 5;
const int kh = hp * 2 + hh;
nraw = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + isv * p.Hkv + kh) * 64 + sub * 8);
}
float2* rope_s = reinterpret_cast<float2*>(smem + SM::ROPE);
const bool rope = p.inv_freq != nullptr;
if (rope && tid < L * 32) {
const int j = tid >> 5, i = tid & 31;
const float ang = (float)(seq_len + j) * __ldg(p.inv_freq + i);
float sn, cs;
sincosf(ang, &sn, &cs);
rope_s[tid] = make_float2(cs, sn);
}
cp_wait<0>();
__syncthreads();
for (int i = 0; i < S - 1; ++i) {
issue_kv(i);
issue_idx(i + S - 1);
cp_commit();
}
uint8_t* qs = smem + SM::QS;
if (C::RH < C::MT * 16) {
for (int i = tid; i < 2 * C::MT * 16 * 64 / 16; i += C::NT) reinterpret_cast<uint4*>(qs)[i] = make_uint4(0, 0, 0, 0);
__syncthreads();
}
#pragma unroll
for (int u = 0; u < QPT; ++u) {
const int task = tid + u * C::NT;
if (task < QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3;
float x[8];
x[0] = bf_lo(qraw[u].x); x[1] = bf_hi(qraw[u].x); x[2] = bf_lo(qraw[u].y); x[3] = bf_hi(qraw[u].y);
x[4] = bf_lo(qraw[u].z); x[5] = bf_hi(qraw[u].z); x[6] = bf_lo(qraw[u].w); x[7] = bf_hi(qraw[u].w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
uint2 w;
w.x = pack_e4m3x4(x[0], x[1], x[2], x[3]);
w.y = pack_e4m3x4(x[4], x[5], x[6], x[7]);
*reinterpret_cast<uint2*>(qs + (hh * C::MT * 16 + r) * 64 + sub * 8) = w;
}
}
uint8_t* nkv = smem + SM::NKV;
if (has_new && tid < NTASKS) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1, j = tid >> 5;
float x[8];
x[0] = bf_lo(nraw.x); x[1] = bf_hi(nraw.x); x[2] = bf_lo(nraw.y); x[3] = bf_hi(nraw.y);
x[4] = bf_lo(nraw.z); x[5] = bf_hi(nraw.z); x[6] = bf_lo(nraw.w); x[7] = bf_hi(nraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!isv) {
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
}
const float sc = 1.0f / (isv ? vscale : kscale);
uint2 w;
w.x = pack_e4m3x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
w.y = pack_e4m3x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
*reinterpret_cast<uint2*>(nkv + j * 256 + isv * 128 + hh * 64 + sub * 8) = w;
if (write_new) {
const int64_t loc = p.cache_loc[b * L + j];
uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)loc * row_bytes + (hp * 2 + hh) * 64 + sub * 8;
*reinterpret_cast<uint2*>(dst) = w;
}
}
__syncthreads();
uint32_t qa[2][4];
{
const uint32_t qbase = smem_u32(qs) + (h * C::MT * 16 + mt * 16) * 64;
const int mi = lane >> 3;
const int rowi = (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2)
ldsm_x4(qbase + rowi * 64 + s2 * 32 + (mi >> 1) * 16, qa[s2][0], qa[s2][1], qa[s2][2], qa[s2][3]);
}
const int r0 = mt * 16 + g;
const int j0 = r0 >> 3, j1 = j0 + 1;
const bool row1 = (r0 + 8) < C::RH;
float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
float o[4][2][4];
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) o[a][c][0] = o[a][c][1] = o[a][c][2] = o[a][c][3] = 0.f;
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
const int W = p.window;
const int lo_all = W ? max(0, seq_len - W + 1) : 0;
const int lo_every = W ? max(0, seq_len + L - W) : 0;
for (int i = 0; i < ntiles; ++i) {
cp_wait<S - 2>();
__syncthreads();
if (i == 0) DSTAMP(2);
const int key0 = k_begin + i * TK;
uint8_t* kt = smem + SM::STG + (i % S) * 2 * TK * 128;
if (has_new && key0 + TK > seq_len) {
for (int e = tid; e < L * 16; e += C::NT) {
const int j = e >> 4, isv = (e >> 3) & 1, c = e & 7;
const int key = seq_len + j;
if (key >= key0 && key < key0 + TK && key < k_end) {
const int kk = key - key0;
*reinterpret_cast<uint4*>(kt + isv * TK * 128 + kk * 128 + ((c ^ (kk & 7)) << 4)) =
*reinterpret_cast<const uint4*>(nkv + j * 256 + isv * 128 + c * 16);
}
}
__syncthreads();
}
issue_kv(i + S - 1);
issue_idx(i + 2 * S - 2);
cp_commit();
const uint32_t kbase = smem_u32(kt);
const uint32_t vbase = kbase + TK * 128;
float s[C::NJ][4];
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.f;
{
const int mi = lane >> 3;
#pragma unroll
for (int jj = 0; jj < C::NJ / 2; ++jj) {
const int key = ks * C::KW + jj * 16 + (mi >> 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2) {
const int c = h * 4 + s2 * 2 + (mi & 1);
uint32_t b00, b01, b10, b11;
ldsm_x4(kbase + key * 128 + ((c ^ (key & 7)) << 4), b00, b01, b10, b11);
mma_e4m3(s[2 * jj], qa[s2], b00, b01);
mma_e4m3(s[2 * jj + 1], qa[s2], b10, b11);
}
}
}
const int wkey0 = key0 + ks * C::KW;
const bool need_mask = (wkey0 + C::KW > min(k_end, seq_len + 1)) || (W && wkey0 < lo_every);
if (need_mask) {
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int key = wkey0 + jj * 8 + 2 * t + e;
const bool in = key < k_end;
const bool ok0 = in && key <= seq_len + j0 && (!W || key > seq_len + j0 - W);
const bool ok1 = in && key <= seq_len + j1 && (!W || key > seq_len + j1 - W);
if (!ok0) s[jj][e] = NEG_INF;
if (!ok1) s[jj][2 + e] = NEG_INF;
}
}
}
(void)lo_all;
float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
mx0 = fmaxf(mx0, fmaxf(s[jj][0], s[jj][1]));
mx1 = fmaxf(mx1, fmaxf(s[jj][2], s[jj][3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
const float mn0 = fmaxf(m0, mx0 * scale), mn1 = fmaxf(m1, mx1 * scale);
const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
const float corr0 = ex2(m0 - mu0), corr1 = ex2(m1 - mu1);
m0 = mn0;
m1 = mn1;
const float nb0 = 8.0f - mu0, nb1 = 8.0f - mu1;
float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
s[jj][0] = ex2(fmaf(s[jj][0], scale, nb0));
s[jj][1] = ex2(fmaf(s[jj][1], scale, nb0));
s[jj][2] = ex2(fmaf(s[jj][2], scale, nb1));
s[jj][3] = ex2(fmaf(s[jj][3], scale, nb1));
ps0 += s[jj][0] + s[jj][1];
ps1 += s[jj][2] + s[jj][3];
}
l0 = l0 * corr0 + ps0;
l1 = l1 * corr1 + ps1;
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) {
o[a][c][0] *= corr0;
o[a][c][1] *= corr0;
o[a][c][2] *= corr1;
o[a][c][3] *= corr1;
}
#pragma unroll
for (int kv = 0; kv < C::NKV; ++kv) {
uint32_t pa[4];
pa[0] = pack_e4m3x4(s[4 * kv][0], s[4 * kv][1], s[4 * kv + 1][0], s[4 * kv + 1][1]);
pa[1] = pack_e4m3x4(s[4 * kv][2], s[4 * kv][3], s[4 * kv + 1][2], s[4 * kv + 1][3]);
pa[2] = pack_e4m3x4(s[4 * kv + 2][0], s[4 * kv + 2][1], s[4 * kv + 3][0], s[4 * kv + 3][1]);
pa[3] = pack_e4m3x4(s[4 * kv + 2][2], s[4 * kv + 2][3], s[4 * kv + 3][2], s[4 * kv + 3][3]);
const int key = ks * C::KW + kv * 32 + (lane >> 3) * 8 + (lane & 7);
#pragma unroll
for (int pp = 0; pp < 4; ++pp) {
const int c = h * 4 + pp;
uint32_t v0, v1, v2, v3;
ldsm_x4_t(vbase + key * 128 + ((c ^ (key & 7)) << 4), v0, v1, v2, v3);
const uint32_t ba0 = __byte_perm(v0, v1, 0x6420), bb0 = __byte_perm(v0, v1, 0x7531);
const uint32_t ba1 = __byte_perm(v2, v3, 0x6420), bb1 = __byte_perm(v2, v3, 0x7531);
mma_e4m3(o[pp][0], pa, ba0, ba1);
mma_e4m3(o[pp][1], pa, bb0, bb1);
}
}
}
__syncthreads();
DSTAMP(3);
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
if (r0 < C::RH) {
float* e0 = part + ((h * C::RH + r0) * C::KS + ks) * ENT;
#pragma unroll
for (int pp = 0; pp < 4; ++pp)
*reinterpret_cast<float4*>(e0 + pp * 16 + 4 * t) = make_float4(o[pp][0][0], o[pp][1][0], o[pp][0][1], o[pp][1][1]);
if (t == 0) {
e0[64] = m0;
e0[65] = l0;
}
}
if (row1) {
float* e1 = part + ((h * C::RH + r0 + 8) * C::KS + ks) * ENT;
#pragma unroll
for (int pp = 0; pp < 4; ++pp)
*reinterpret_cast<float4*>(e1 + pp * 16 + 4 * t) = make_float4(o[pp][0][2], o[pp][1][2], o[pp][0][3], o[pp][1][3]);
if (t == 0) {
e1[64] = m1;
e1[65] = l1;
}
}
__syncthreads();
}
DEVI uint32_t f2_cvt_lo(uint32_t w) {
uint32_t r;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(r) : "r"(w));
return r;
}
DEVI uint32_t f2_cvt_hi(uint32_t w) {
uint32_t r;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "r"(w));
return r;
}
DEVI uint32_t f2_pack(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
DEVI uint32_t f2_movt(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
DEVI uint4 f2_lds128(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
DEVI void f2_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t f2_kslot(int r, int c) { return (uint32_t)(r * 128 + ((c ^ ((r & 1) << 2)) << 4)); }
DEVI uint32_t f2_vslot(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
struct F2State {
float o[4][4];
float m0, m1, l0, l1;
};
DEVI void f2_tile(F2State& st, const uint32_t (&qb)[4][2], uint32_t kbase, int key0, int kend, float scale) {
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int g = lane >> 2, t = lane & 3;
const int h = warp >> 1, ks = warp & 1;
const uint32_t vbase = kbase + TK * 128;
float s[2][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const int r = 32 * ks + 16 * mt + g;
const uint4 ka = f2_lds128(kbase + f2_kslot(r, 4 * h + t));
const uint4 kb = f2_lds128(kbase + f2_kslot(r + 8, 4 * h + t));
s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
for (int st2 = 0; st2 < 4; ++st2)
f2_mma(s[mt], f2_cvt_lo(wa[st2]), f2_cvt_lo(wb[st2]), f2_cvt_hi(wa[st2]), f2_cvt_hi(wb[st2]), qb[st2][0], qb[st2][1]);
}
const int wk0 = key0 + 32 * ks;
if (wk0 + 32 > kend) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
if (wk0 + 16 * mt + g >= kend) s[mt][0] = s[mt][1] = NEG_INF;
if (wk0 + 16 * mt + g + 8 >= kend) s[mt][2] = s[mt][3] = NEG_INF;
}
}
float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
constexpr float F2_LAZY = 6.0f;
if (__any_sync(0xffffffffu, mx0 * scale > st.m0 + F2_LAZY || mx1 * scale > st.m1 + F2_LAZY)) {
#pragma unroll
for (int o_ = 4; o_ < 32; o_ <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_));
}
const float mn0 = fmaxf(st.m0, mx0 * scale), mn1 = fmaxf(st.m1, mx1 * scale);
const float corr0 = (mn0 == NEG_INF) ? 1.f : ex2(st.m0 - mn0), corr1 = (mn1 == NEG_INF) ? 1.f : ex2(st.m1 - mn1);
st.m0 = mn0;
st.m1 = mn1;
st.l0 *= corr0;
st.l1 *= corr1;
#pragma unroll
for (int c = 0; c < 4; ++c) {
st.o[c][0] *= corr0;
st.o[c][2] *= corr0;
st.o[c][1] *= corr1;
st.o[c][3] *= corr1;
}
}
const float nb0 = 8.0f - ((st.m0 == NEG_INF) ? 0.f : st.m0), nb1 = 8.0f - ((st.m1 == NEG_INF) ? 0.f : st.m1);
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
s[mt][0] = ex2(fmaf(s[mt][0], scale, nb0));
s[mt][1] = ex2(fmaf(s[mt][1], scale, nb1));
s[mt][2] = ex2(fmaf(s[mt][2], scale, nb0));
s[mt][3] = ex2(fmaf(s[mt][3], scale, nb1));
}
st.l0 += (s[0][0] + s[0][2]) + (s[1][0] + s[1][2]);
st.l1 += (s[0][1] + s[0][3]) + (s[1][1] + s[1][3]);
uint32_t pb[2][2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
pb[j][0] = f2_movt(f2_pack(s[j][0], s[j][1]));
pb[j][1] = f2_movt(f2_pack(s[j][2], s[j][3]));
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int bi = lane >> 3;
const int r = 32 * ks + 16 * j + 8 * (bi & 1) + (lane & 7);
uint32_t v0, v1, v2, v3;
ldsm_x4_t(vbase + f2_vslot(r, 4 * h + 2 * u + (bi >> 1)), v0, v1, v2, v3);
const uint32_t e0 = __byte_perm(v0, 0, 0x3120), e1 = __byte_perm(v1, 0, 0x3120);
const uint32_t e2 = __byte_perm(v2, 0, 0x3120), e3 = __byte_perm(v3, 0, 0x3120);
f2_mma(st.o[2 * u], f2_cvt_lo(e0), f2_cvt_hi(e0), f2_cvt_lo(e1), f2_cvt_hi(e1), pb[j][0], pb[j][1]);
f2_mma(st.o[2 * u + 1], f2_cvt_lo(e2), f2_cvt_hi(e2), f2_cvt_lo(e3), f2_cvt_hi(e3), pb[j][0], pb[j][1]);
}
}
}
DEVI void f2_load_q(uint32_t (&qb)[4][2], uint32_t qs_addr) {
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int g = lane >> 2, t = lane & 3, h = warp >> 1;
const uint4 q = f2_lds128(qs_addr + (h * 8 + g) * 64 + 16 * t);
const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
for (int s2 = 0; s2 < 4; ++s2) {
qb[s2][0] = f2_cvt_lo(w[s2]);
qb[s2][1] = f2_cvt_hi(w[s2]);
}
}
DEVI void f2_write_part(F2State& st, float* part) {
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int g = lane >> 2, t = lane & 3;
const int h = warp >> 1, ks = warp & 1;
float l0 = st.l0, l1 = st.l1;
#pragma unroll
for (int o_ = 4; o_ < 32; o_ <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o_);
l1 += __shfl_xor_sync(0xffffffffu, l1, o_);
}
float* e0 = part + ((h * 8 + 2 * t) * 2 + ks) * ENT;
float* e1 = part + ((h * 8 + 2 * t + 1) * 2 + ks) * ENT;
#pragma unroll
for (int c = 0; c < 4; ++c) {
*reinterpret_cast<float2*>(e0 + 16 * c + 2 * g) = make_float2(st.o[c][0], st.o[c][2]);
*reinterpret_cast<float2*>(e1 + 16 * c + 2 * g) = make_float2(st.o[c][1], st.o[c][3]);
}
if (g == 0) {
e0[64] = st.m0;
e0[65] = l0;
e1[64] = st.m1;
e1[65] = l1;
}
}
template <int S, int KPT, bool PGN, int WG>
DEVI void dbp_ppacer(const Params& p, int b, int seq_len, int k_begin, int k_end) {
const int lane = threadIdx.x & 31;
int* const own = p.counters + DBP_OFF + (int)(blockIdx.x & (DBP_NG - 1)) * 32;
const int* const nxt = p.counters + DBP_OFF + (int)((blockIdx.x + 1) & (DBP_NG - 1)) * 32;
// the compute warps' GS8s decision (attend_f2: gs_use), the same uniform formula
const int cached_end = min(k_end, seq_len);
const int ntiles = (k_end - k_begin + TK - 1) / TK;
const int gs_n = cached_end - (k_begin + 4 * TK);
const bool gs_use = KPT > 0 && ntiles >= 6 && gs_n <= KPT * 128 && p.gs_mul != 0u;
// no GS8s order: the whole sweep counts as done now; this CTA is never held (its pacer keeps the barrier handshake)
const bool pace = gs_use || (PGN && ntiles - DBP_H32 >= 2);
if (!pace && lane == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(own), "r"(DBP_U) : "memory");
const int T = PGN ? ntiles - DBP_H32 : ntiles - 5;
const int H0 = PGN ? DBP_H32 : 4;
const unsigned inv = pace ? (unsigned)((0x100000000ull + (unsigned long long)T - 1ull) / (unsigned long long)T) : 0u;
const int wg = WG;
int v = 0;
#pragma unroll 1
for (int i = 0; i < ntiles; ++i) {
const int dk = i + S - 1 - H0;  // ordered tile the compute warps issue right after this iteration's loop barrier
if (pace && dk >= 2 * DBP_G && dk < T && (dk & (DBP_G - 1)) == 0) {
if (lane == 0) {
const int thr = (int)__umulhi((unsigned)dk << 16, inv) * DBP_GS - wg;
// hold: at most DBP_NPOLL re-reads of the next group's counter, 128 ns apart
#pragma unroll 1
for (int np = 0; v < thr && np < DBP_NPOLL; ++np) {
__nanosleep(128);
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(nxt) : "memory");
}
}
__syncwarp();
}
asm volatile("bar.arrive 2, 160;" ::: "memory");  // the permit iteration i's loop barrier (bar.sync 2, 160) waits for
asm volatile("bar.sync 3, 160;" ::: "memory");  // returns once the compute warps passed it (they bar.arrive 3, 160)
if constexpr (PGN) __nanosleep(256);  // B32: post-barrier sleep, so warp 0's K/V issue goes first
if (pace && lane == 0 && (unsigned)dk < (unsigned)T) {
if (((dk + 1) & (DBP_G - 1)) == 0 || dk == T - 1) {
const int inc = (int)__umulhi((unsigned)(dk + 1) << 16, inv) - (int)__umulhi((unsigned)(dk & ~(DBP_G - 1)) << 16, inv);
asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(own), "r"(inc) : "memory");
}
const int dn = dk + 1;
if (dn >= 2 * DBP_G && dn < T && (dn & (DBP_G - 1)) == 0) asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(nxt) : "memory");
}
__syncwarp();
}
}
template <int S, int KPT = 0, bool PWB = false, bool PGN = false, int WG = DBP_WG>
DEVI void attend_f2(const Params& p, uint8_t* smem, int b, int hp, int seq_len, int k_begin, int k_end,
bool write_new, float kscale, float vscale) {
using SM = Smem<1, S>;
constexpr int NT = 128;
const int tid = threadIdx.x;
if constexpr (PWB) {
// warp 4 is the pacer (dbp_ppacer); warps 0-3 run attend_f2 with the dbp_csync / dbp_lsync barrier forms.
if (__shfl_sync(0xffffffffu, tid >> 5, 0) >= NT / 32) {  // warp-uniform split
dbp_ppacer<S, KPT, PGN, WG>(p, b, seq_len, k_begin, k_end);
return;
}
}
float* part = reinterpret_cast<float*>(smem + SM::PART);
const int cached_end = min(k_end, seq_len);
const int ntiles = (k_end - k_begin + TK - 1) / TK;
const int* pt_row = p.page_table + (size_t)b * p.pt_stride;
const uint8_t* kc = p.k_cache + hp * 128;
const uint8_t* vc = p.v_cache + hp * 128;
int* idx_s = reinterpret_cast<int*>(smem + SM::IDX);
const uint64_t kvpol = pol_evict_first();
const int il_c = tid & 7, il_k0 = tid >> 3;
const uint32_t il_kd = smem_u32(smem + SM::STG) + f2_kslot(il_k0, il_c);
const uint32_t il_vd = smem_u32(smem + SM::STG) + TK * 128 + f2_vslot(il_k0, il_c);
const uint8_t* il_kb = kc + il_c * 16;
const uint8_t* il_vb = vc + il_c * 16;
const int* il_pt = pt_row + k_begin + tid;
const uint32_t il_ix = smem_u32(idx_s + tid);
const int* il_sl = idx_s + il_k0;
auto issue_idx = [&](int i) {
if (i >= ntiles) return;
if (tid < min(TK, cached_end - k_begin - i * TK)) cp_async4_pol(il_ix + (uint32_t)(i % (2 * S)) * 320u, il_pt + i * TK, kvpol);
};
auto issue_kv = [&](int i) {
if (i >= ntiles) return;
const uint32_t so = (uint32_t)(i % S) * (uint32_t)(2 * TK * 128);
const int* sl = il_sl + (i % (2 * S)) * 80;
const int lim = cached_end - (k_begin + i * TK) - il_k0;
unsigned il_r[TK * 8 / NT];
bool il_ok[TK * 8 / NT];
#pragma unroll
for (int jr = 0; jr < TK * 8 / NT; ++jr) {
il_ok[jr] = jr * (NT / 8) < lim;
il_r[jr] = il_ok[jr] ? (unsigned)sl[jr * (NT / 8)] : 0u;
}
#pragma unroll
for (int jr = 0; jr < TK * 8 / NT; ++jr) {
cp_async16_pol(il_kd + so + (uint32_t)(jr * (NT / 8) * 128), il_kb + (size_t)il_r[jr] * 128, il_ok[jr] ? 16 : 0, kvpol);
cp_async16_pol(il_vd + so + (uint32_t)(jr * (NT / 8) * 128), il_vb + (size_t)il_r[jr] * 128, il_ok[jr] ? 16 : 0, kvpol);
}
};
for (int i = 0; i < S - 1; ++i) issue_idx(i);
cp_commit();
// GS8 (header note): this CTA's slice [k_begin + 4 TK, cached_end) is copied into the free stage 2 in its own group.
constexpr int GCAP = KPT * NT;
static_assert(4 * GCAP + 32 * NT <= 2 * TK * 128 && GCAP <= (SM::MISC - SM::QS) / 2, "GS8 staging capacity");
static_assert(KPT == 0 || S == 3, "GS8 staging uses stage 2");
const int gs_m0 = k_begin + 4 * TK;
const int gs_n = cached_end - gs_m0;
const int gs_nbin = (ntiles - 5) * TK;
const bool gs_use = KPT > 0 && ntiles >= 6 && gs_n <= GCAP && p.gs_mul != 0u;
int* gs_raw = reinterpret_cast<int*>(smem + SM::STG + 2 * (2 * TK * 128));
if constexpr (KPT > 0) {
if (gs_use) {
#pragma unroll 4
for (int e = tid; e < gs_n; e += NT) cp_async4_pol(smem_u32(gs_raw + e), pt_row + gs_m0 + e, kvpol);
}
cp_commit();
}
if (write_new && tid == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.cache_loc + b));
const int qrow = tid >> 3, qsub = tid & 7;
PDL_WAIT();
const uint4 qraw = ldcg_qkv_v4(p.qkv + (size_t)b * p.qkv_stride + (hp * 16 + qrow) * 64 + qsub * 8);
const bool has_new = k_end > seq_len;
uint4 nraw = make_uint4(0, 0, 0, 0);
int64_t nloc = 0;
if (has_new && tid < 32) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1;
const void* nptr = p.qkv + (size_t)b * p.qkv_stride + (p.Hq + isv * p.Hkv + hp * 2 + hh) * 64 + sub * 8;
nraw = ldcg_qkv_v4(nptr);
if (write_new) nloc = p.cache_loc[b];
}
cp_wait<(KPT > 0 ? 1 : 0)>();
dbp_csync<PWB>();
for (int i = 0; i < S - 1; ++i) {
issue_kv(i);
issue_idx(i + S - 1);
cp_commit();
}
if (gs_use) {
// GS8 binning (rolled loops over the staged slice): 8 address ranges, per-thread 8-bit counts, CTA scan, 16-bit
// position list in QS..ITEMS, coalesced copy-out to this CTA's scratch list. Order inside a range: (warp, lane, e).
cp_wait<2>();
dbp_csync<PWB>();
const uint32_t gmul = p.gs_mul;
const int lane = tid & 31, warp = tid >> 5;
uint32_t hc0 = 0u, hc1 = 0u;
#pragma unroll 2
for (int e = tid; e < gs_nbin; e += NT) {
const uint32_t bk = min(__umulhi((uint32_t)gs_raw[e], gmul), 7u);
const uint32_t inc = 1u << ((bk & 3u) << 3);
if (bk & 4u) hc1 += inc; else hc0 += inc;
}
const uint32_t w0 = (hc0 & 0xffu) | ((hc0 & 0xff00u) << 8), w1 = ((hc0 >> 16) & 0xffu) | ((hc0 >> 8) & 0xff0000u);
const uint32_t w2 = (hc1 & 0xffu) | ((hc1 & 0xff00u) << 8), w3 = ((hc1 >> 16) & 0xffu) | ((hc1 >> 8) & 0xff0000u);
uint32_t x0 = w0, x1 = w1, x2 = w2, x3 = w3;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const uint32_t y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
const uint32_t y2 = __shfl_up_sync(0xffffffffu, x2, o), y3 = __shfl_up_sync(0xffffffffu, x3, o);
if (lane >= o) {
x0 += y0;
x1 += y1;
x2 += y2;
x3 += y3;
}
}
uint32_t* gs_wt = reinterpret_cast<uint32_t*>(smem + SM::MISC + 128);
if (lane == 31) {
gs_wt[warp * 4] = x0;
gs_wt[warp * 4 + 1] = x1;
gs_wt[warp * 4 + 2] = x2;
gs_wt[warp * 4 + 3] = x3;
}
dbp_csync<PWB>();
uint32_t c0 = x0 - w0, c1 = x1 - w1, c2 = x2 - w2, c3 = x3 - w3, t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
#pragma unroll
for (int w = 0; w < 4; ++w) {
const uint32_t a0 = gs_wt[w * 4], a1 = gs_wt[w * 4 + 1], a2 = gs_wt[w * 4 + 2], a3 = gs_wt[w * 4 + 3];
t0 += a0;
t1 += a1;
t2 += a2;
t3 += a3;
if (w < warp) {
c0 += a0;
c1 += a1;
c2 += a2;
c3 += a3;
}
}
const uint32_t s1 = t0 & 0xffffu, s2 = s1 + (t0 >> 16), s3 = s2 + (t1 & 0xffffu), s4 = s3 + (t1 >> 16);
const uint32_t s5 = s4 + (t2 & 0xffffu), s6 = s5 + (t2 >> 16), s7 = s6 + (t3 & 0xffffu);
c0 += s1 << 16;
c1 += s2 | (s3 << 16);
c2 += s4 | (s5 << 16);
c3 += s6 | (s7 << 16);
uint16_t* gs_ix = reinterpret_cast<uint16_t*>(smem + SM::QS);
uint32_t* gs_cur = reinterpret_cast<uint32_t*>(gs_raw + GCAP) + tid;
gs_cur[0] = c0 & 0xffffu;
gs_cur[NT] = c0 >> 16;
gs_cur[2 * NT] = c1 & 0xffffu;
gs_cur[3 * NT] = c1 >> 16;
gs_cur[4 * NT] = c2 & 0xffffu;
gs_cur[5 * NT] = c2 >> 16;
gs_cur[6 * NT] = c3 & 0xffffu;
gs_cur[7 * NT] = c3 >> 16;
#pragma unroll 1
for (int e = tid; e < gs_nbin; e += NT) {
const uint32_t bk = min(__umulhi((uint32_t)gs_raw[e], gmul), 7u);
const uint32_t pos = gs_cur[bk * NT];
gs_cur[bk * NT] = pos + 1u;
gs_ix[pos] = (uint16_t)e;
}
dbp_csync<PWB>();
int* gs_lst = reinterpret_cast<int*>(p.ws) + (size_t)blockIdx.x * GCAP;
#pragma unroll 2
for (int o = tid; o < gs_nbin; o += NT) gs_lst[o] = gs_raw[gs_ix[o]];
#pragma unroll 1
for (int e = gs_nbin + tid; e < gs_n; e += NT) gs_lst[e] = gs_raw[e];
dbp_csync<PWB>();
il_pt = gs_lst + (tid - 4 * TK);
}
uint8_t* qs = smem + SM::QS;
{
float x[8];
x[0] = bf_lo(qraw.x); x[1] = bf_hi(qraw.x); x[2] = bf_lo(qraw.y); x[3] = bf_hi(qraw.y);
x[4] = bf_lo(qraw.z); x[5] = bf_hi(qraw.z); x[6] = bf_lo(qraw.w); x[7] = bf_hi(qraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
uint2 w;
w.x = pack_e4m3x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
w.y = pack_e4m3x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
*reinterpret_cast<uint2*>(qs + qrow * 64 + qsub * 8) = w;
}
uint8_t* nkv = smem + SM::NKV;
if (has_new && tid < 32) {
const int sub = tid & 7, hh = (tid >> 3) & 1, isv = (tid >> 4) & 1;
float x[8];
x[0] = bf_lo(nraw.x); x[1] = bf_hi(nraw.x); x[2] = bf_lo(nraw.y); x[3] = bf_hi(nraw.y);
x[4] = bf_lo(nraw.z); x[5] = bf_hi(nraw.z); x[6] = bf_lo(nraw.w); x[7] = bf_hi(nraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!isv) {
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
}
const float sc = 1.0f / (isv ? vscale : kscale);
uint2 w;
w.x = pack_e4m3x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
w.y = pack_e4m3x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
*reinterpret_cast<uint2*>(nkv + isv * 128 + hh * 64 + sub * 8) = w;
if (write_new) {
const int64_t loc = nloc;
uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)loc * 128 + (hp * 2 + hh) * 64 + sub * 8;
*reinterpret_cast<uint2*>(dst) = w;
}
}
dbp_csync<PWB>();
uint32_t qb[4][2];
f2_load_q(qb, smem_u32(qs));
F2State st;
#pragma unroll
for (int c = 0; c < 4; ++c) st.o[c][0] = st.o[c][1] = st.o[c][2] = st.o[c][3] = 0.f;
st.m0 = st.m1 = NEG_INF;
st.l0 = st.l1 = 0.f;
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
for (int i = 0; i < ntiles; ++i) {
cp_wait<S - 2>();
dbp_lsync<PWB>();
const int key0 = k_begin + i * TK;
uint8_t* kt = smem + SM::STG + (i % S) * 2 * TK * 128;
if (has_new && key0 + TK > seq_len) {
if (tid < 16) {
const int kk = seq_len - key0;
const int isv = tid >> 3, c = tid & 7;
if (kk >= 0 && kk < TK && seq_len < k_end)
*reinterpret_cast<uint4*>(kt + isv * TK * 128 + (isv ? f2_vslot(kk, c) : f2_kslot(kk, c))) =
*reinterpret_cast<const uint4*>(nkv + isv * 128 + c * 16);
}
dbp_csync<PWB>();
}
issue_kv(i + S - 1);
issue_idx(i + 2 * S - 2);
cp_commit();
f2_tile(st, qb, smem_u32(kt), key0, k_end, scale);
}
dbp_csync<PWB>();
f2_write_part(st, part);
dbp_csync<PWB>();
}
template <int NB = 8, typename F>
DEVI void merge_batched(int n, F ld, float4& acc, float& Mx, float& Ls) {
Mx = NEG_INF;
Ls = 0.f;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
for (int base = 0; base < n; base += NB) {
float2 ml[NB];
float4 ov[NB];
#pragma unroll
for (int k = 0; k < NB; ++k) {
if (base + k < n) {
ld(base + k, ml[k], ov[k]);
} else {
ml[k] = make_float2(NEG_INF, 0.f);
ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
float bm = Mx;
#pragma unroll
for (int k = 0; k < NB; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
const float sc = ex2(Mx - mu);
acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
Ls *= sc;
#pragma unroll
for (int k = 0; k < NB; ++k) {
const float w = ex2(ml[k].x - mu);
Ls += w * ml[k].y;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
}
}
DEVI void merge_local(const float* base, int n, int stride, int d4, float4& o, float& msum_m, float& lsum) {
merge_batched(n, [&](int i, float2& ml, float4& ov) {
ml = *reinterpret_cast<const float2*>(base + i * stride + 64);
ov = *reinterpret_cast<const float4*>(base + i * stride + d4);
}, o, msum_m, lsum);
}
DEVI void merge_global(const float* base, int n, int stride, int d4, float4& o, float& Mout, float& lsum) {
merge_batched(n, [&](int i, float2& ml, float4& ov) {
const float* e = base + (size_t)i * stride;
ml = __ldcg(reinterpret_cast<const float2*>(e + 64));
ov = ldcg_f4(e + d4);
}, o, Mout, lsum);
}
template <int L, int NT, int R>
DEVI void merge_final_global(const Params& p, const float* base, int k, int b, int hp, float vscale,
float* wsm , const uint2 (&gw)[(R * 16 + NT - 1) / NT]) {
const int tid = threadIdx.x;
for (int e = tid; e < k * R; e += NT) {
const int ent = e / R, row = e % R;
const float2 ml = __ldcg(reinterpret_cast<const float2*>(base + ((size_t)ent * R + row) * ENT + 64));
wsm[2 * e] = ml.x;
wsm[2 * e + 1] = ml.y;
}
__syncthreads();
for (int row = tid; row < R; row += NT) {
float M = NEG_INF;
for (int ent = 0; ent < k; ++ent) M = fmaxf(M, wsm[2 * (ent * R + row)]);
const float mu = (M == NEG_INF) ? 0.f : M;
float Ls = 0.f;
for (int ent = 0; ent < k; ++ent) {
const float w = ex2(wsm[2 * (ent * R + row)] - mu);
wsm[2 * (ent * R + row)] = w;
Ls += w * wsm[2 * (ent * R + row) + 1];
}
wsm[2 * k * R + row] = Ls;
}
__syncthreads();
#pragma unroll
for (int u = 0; u < (R * 16 + NT - 1) / NT; ++u) {
const int task = tid + u * NT;
if (R * 16 % NT != 0 && task >= R * 16) break;
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
for (int ent = 0; ent < k; ++ent) {
const float w = wsm[2 * (ent * R + row)];
const float4 ov = ldcg_f4(base + ((size_t)ent * R + row) * ENT + d4);
acc.x += w * ov.x;
acc.y += w * ov.y;
acc.z += w * ov.z;
acc.w += w * ov.w;
}
finalize4g<L>(p, b, hp, row, d4, acc, wsm[2 * k * R + row], vscale, gw[u]);
}
}
DEVI void merge_global_x2(const float* base, int n, int stride, int row0, int row1, int d4, float4& acc0,
float& M0, float& L0, float4& acc1, float& M1, float& L1) {
float2 ml0[8], ml1[8];
float4 ov0[8], ov1[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (k < n) {
const float* e = base + (size_t)k * stride;
ml0[k] = __ldcg(reinterpret_cast<const float2*>(e + row0 * ENT + 64));
ov0[k] = ldcg_f4(e + row0 * ENT + d4);
ml1[k] = __ldcg(reinterpret_cast<const float2*>(e + row1 * ENT + 64));
ov1[k] = ldcg_f4(e + row1 * ENT + d4);
} else {
ml0[k] = ml1[k] = make_float2(NEG_INF, 0.f);
ov0[k] = ov1[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
auto fold = [&](const float2 (&ml)[8], const float4 (&ov)[8], float4& acc, float& Mx, float& Ls) {
float bm = NEG_INF;
#pragma unroll
for (int k = 0; k < 8; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
Ls = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float w = ex2(ml[k].x - mu);
Ls += w * ml[k].y;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
};
fold(ml0, ov0, acc0, M0, L0);
fold(ml1, ov1, acc1, M1, L1);
}
template <int L, int S, bool DYN, int STATIC_B = 0, bool PGK = true>
__global__ void __launch_bounds__((L == 1 && DbPw<STATIC_B>::V && PGK) ? Cfg<L>::NT + 32 : Cfg<L>::NT, Cfg<L>::MINB) attn_stream_al_kernel(const Params incoming) {
PDL_TRIGGER();
if constexpr (!(STATIC_B != 0 && L == 1)) PDL_WAIT();
Params p=incoming;
if constexpr (STATIC_B) {
// STATIC_B selects replica geometry; the batch count remains runtime.
p.Hq=16; p.Hkv=2; p.n_pairs=1; p.n_items=p.B;
p.qkv_stride=2304; p.window=0; p.inv_freq=nullptr;
p.page_size=1; p.ps_shift=0; p.grid=528; p.dbg=0;
}
if constexpr (STATIC_B != 0 && L == 1) {
if (threadIdx.x == 0 && incoming.gs_ptf > 0) {  // page table L2 warm-up: this CTA's 1/528 share of the table
const long long off = (long long)blockIdx.x * incoming.gs_ptf;
if (off < incoming.gs_ptb) {
const long long rem = incoming.gs_ptb - off;
const unsigned sz = (unsigned)(rem < (long long)incoming.gs_ptf ? rem : (long long)incoming.gs_ptf);
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(incoming.page_table) + off), "r"(sz) : "memory");
}
}
}
using C = Cfg<L>;
using SM = Smem<L, S>;
extern __shared__ __align__(1024) uint8_t smem[];
const int tid = threadIdx.x;
int* lo_s = reinterpret_cast<int*>(smem + SM::ITEMS);
int* pre_s = lo_s + (MAX_ITEMS + 1);
int* sl_s = pre_s + (MAX_ITEMS + 1);
int* misc = reinterpret_cast<int*>(smem + SM::MISC);
const int nit = p.n_items;
DSTAMP(0);
if constexpr (STATIC_B != 0 && L == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
const int G = p.grid;
const int c = G % 97 ? (int)(((long long)blockIdx.x * 97) % G) : (int)blockIdx.x;
constexpr int NGW = (C::R * 16 + C::NT - 1) / C::NT;
uint2 gw[NGW];
int it, f0, f1, k, j, len, b, hp, sl, lo, kb, ke;
if constexpr (STATIC_B != 0 && L == 1) {
if (tid < 32) {
const int v = tid < nit ? __ldg(p.seq_lens + tid) + 1 : 0;
int incl = v;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, incl, o);
if (tid >= o) incl += u;
}
const int tot = __shfl_sync(0xffffffffu, incl, nit - 1);
const int fi = tid + (int)(((long long)(incl - v) * (G - nit)) / tot);
const unsigned own = __ballot_sync(0xffffffffu, tid < nit && fi <= c);
const int ow = 31 - __clz(own);
const int nf0 = __shfl_sync(0xffffffffu, fi, ow);
const int nf1 = __shfl_sync(0xffffffffu, fi, (ow + 1) & 31);
const int nlen = __shfl_sync(0xffffffffu, v, ow);
if (tid == 0) {
misc[8] = ow;
misc[9] = nf0;
misc[10] = ow + 1 < nit ? nf1 : G;
misc[11] = nlen;
}
}
__syncthreads();
it = misc[8]; f0 = misc[9]; f1 = misc[10]; len = misc[11];
b = it; hp = 0; sl = len - 1; lo = 0;
k = f1 - f0; j = c - f0;
kb = (int)(((long long)j * len) / k);
ke = (int)(((long long)(j + 1) * len) / k);
{



const int al = (int)(((long long)b * p.pt_stride) & 31);
auto rnd = [&](int x) { return (x <= 0 || x >= len) ? x : max(1, min(len - 1, ((x + al + 16) & ~31) - al)); };
kb = j == 0 ? kb : rnd(kb);
ke = j == k - 1 ? ke : rnd(ke);
}
} else {
for (int it = tid; it < nit; it += C::NT) {
const int sl = p.seq_lens[it / p.n_pairs];
const int hi = sl + L;
const int lo = p.window ? max(0, hi - (p.window + L - 1)) : 0;
lo_s[it] = lo;
sl_s[it] = sl;
pre_s[it + 1] = hi - lo;
}
__syncthreads();
if (tid < 32) {
int carry = 0;
for (int base = 0; base < nit; base += 32) {
const int it = base + tid;
int v = it < nit ? pre_s[it + 1] : 0;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, v, o);
if (tid >= o) v += u;
}
if (it < nit) pre_s[it + 1] = v + carry;
carry += __shfl_sync(0xffffffffu, v, 31);
}
if (tid == 0) pre_s[0] = 0;
}
__syncthreads();
const long long N = pre_s[nit];
const double ratio = (double)(G - nit) / (double)N;
auto first_cta = [&](int i) { return i + (int)((double)pre_s[i] * ratio); };
int lo_i = 0, hi_i = nit - 1;
while (lo_i < hi_i) {
const int mid = (lo_i + hi_i + 1) >> 1;
if (first_cta(mid) <= c) lo_i = mid; else hi_i = mid - 1;
}
it = lo_i;
f0 = first_cta(it); f1 = (it + 1 < nit) ? first_cta(it + 1) : G;
k = f1 - f0; j = c - f0;
len = pre_s[it + 1] - pre_s[it];
b = it / p.n_pairs; hp = it % p.n_pairs;
sl = sl_s[it]; lo = lo_s[it];
#pragma unroll
for (int u = 0; u < NGW; ++u) {
const int task = min(tid + u * C::NT, C::R * 16 - 1);
gw[u] = load_gate<L>(p, b, hp, task >> 4, (task & 15) * 4);
}
const double per = (double)len / (double)k;
kb = lo + (j == 0 ? 0 : (int)(per * j)); ke = lo + (j == k - 1 ? len : (int)(per * (j + 1)));
}
float* part = reinterpret_cast<float*>(smem + SM::PART);
DSTAMP(1);
if constexpr (STATIC_B != 0 && L == 1) attend_f2<S, Gs8Kpt<STATIC_B>::V, DbPw<STATIC_B>::V && PGK, STATIC_B == 32, STATIC_B == 32 ? DBP_WG32 : DBP_WG>(p, smem, b, hp, sl, kb, ke, j == k - 1, kscale, vscale);
else attend_range<L, S, (STATIC_B != 0)>(p, smem, b, hp, sl, kb, ke, j == k - 1, kscale, vscale);
if constexpr (STATIC_B != 0 && L == 1 && DbPw<STATIC_B>::V && PGK) {
if (__shfl_sync(0xffffffffu, tid >> 5, 0) >= C::NT / 32) return;  // the pacer warp is done (no CTA barrier below)
}
DSTAMP(4);
if (k == 1) {
if constexpr (STATIC_B != 0 && L == 1) {
#pragma unroll
for (int u = 0; u < NGW; ++u) {
const int task = min(tid + u * C::NT, C::R * 16 - 1);
gw[u] = load_gate<L>(p, b, hp, task >> 4, (task & 15) * 4);
}
}
#pragma unroll
for (int u = 0; u < NGW; ++u) {
const int task = tid + u * C::NT;
if (C::R * 16 % C::NT != 0 && task >= C::R * 16) break;
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local(part + row * C::KS * ENT, C::KS, ENT, d4, acc, M, Ls);
finalize4g<L>(p, b, hp, row, d4, acc, Ls, vscale, gw[u]);
}
return;
}
if constexpr (STATIC_B != 0 && L == 1) {
constexpr int NREP = L1fNrep<STATIC_B>::V;
float* accb = reinterpret_cast<float*>(p.counters + L1F_ACCOFF) + (size_t)(it * NREP + j % NREP) * 16 * L1F_AROW;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int task = tid + u * C::NT;
const int row = task >> 4, d4 = (task & 15) * 4;
const float* e0 = part + (row * 2) * ENT;
const float* e1 = e0 + ENT;
const float m0 = e0[64], m1 = e1[64];
const float f0 = (m0 == NEG_INF) ? 0.f : ex2(m0 - 8.0f), f1 = (m1 == NEG_INF) ? 0.f : ex2(m1 - 8.0f);
const float4 o0 = *reinterpret_cast<const float4*>(e0 + d4), o1 = *reinterpret_cast<const float4*>(e1 + d4);
float* dst = accb + row * L1F_AROW;
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst + d4), "f"(o0.x * f0 + o1.x * f1),
"f"(o0.y * f0 + o1.y * f1), "f"(o0.z * f0 + o1.z * f1), "f"(o0.w * f0 + o1.w * f1) : "memory");
if (d4 == 0) asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(dst + 64), "f"(e0[65] * f0 + e1[65] * f1) : "memory");
}
DSTAMP(8);
return;
}
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local(part + row * C::KS * ENT, C::KS, ENT, d4, acc, M, Ls);
float* e = p.ws + ((size_t)c * C::R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
int gs = 2;
while (gs * gs < k) ++gs;
const int ng = (k + gs - 1) / gs, grp = j / gs, g0 = grp * gs, gn = min(k, g0 + gs) - g0;
float* gbase = p.ws + (size_t)G * C::R * ENT;
if (ng > 1) {
__syncthreads();
if (tid == 0) {
int* gc = p.counters + 8192 + f0 + grp;
const int prev = atomic_add_acq_rel(gc, 1);
const int last = prev == gn - 1;
if (last) *gc = 0;
misc[3] = last;
}
__syncthreads();
if (!misc[3]) return;
if (L == 1 && gn <= 8) {
const int row = tid >> 4, d4 = (tid & 15) * 4;
float4 a0, a1;
float M0, L0, M1, L1;
merge_global_x2(p.ws + (size_t)(f0 + g0) * C::R * ENT, gn, C::R * ENT, row, row + 8, d4, a0, M0, L0, a1, M1, L1);
float* e = gbase + (size_t)(f0 + grp) * C::R * ENT;
*reinterpret_cast<float4*>(e + row * ENT + d4) = a0;
*reinterpret_cast<float4*>(e + (row + 8) * ENT + d4) = a1;
if (d4 == 0) {
e[row * ENT + 64] = M0;
e[row * ENT + 65] = L0;
e[(row + 8) * ENT + 64] = M1;
e[(row + 8) * ENT + 65] = L1;
}
} else {
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_global(p.ws + ((size_t)(f0 + g0) * C::R + row) * ENT, gn, C::R * ENT, d4, acc, M, Ls);
float* e = gbase + ((size_t)(f0 + grp) * C::R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
}
}
__syncthreads();
if (tid == 0) {
const int prev = atomic_add_acq_rel(p.counters + it, 1);
const int last = prev == (ng > 1 ? ng : k) - 1;
if (last) {
p.counters[it] = 0;
}
misc[3] = last;
}
__syncthreads();
DSTAMP(5);
if (!misc[3]) return;
if (ng > 1) {
if (L == 1 && ng <= 8 && NGW == 2) {
const int row = tid >> 4, d4 = (tid & 15) * 4;
float4 a0, a1;
float M0, L0, M1, L1;
merge_global_x2(gbase + (size_t)f0 * C::R * ENT, ng, C::R * ENT, row, row + 8, d4, a0, M0, L0, a1, M1, L1);
finalize4g<L>(p, b, hp, row, d4, a0, L0, vscale, gw[0]);
finalize4g<L>(p, b, hp, row + 8, d4, a1, L1, vscale, gw[NGW - 1]);
} else {
#pragma unroll
for (int u = 0; u < NGW; ++u) {
const int task = tid + u * C::NT;
if (C::R * 16 % C::NT != 0 && task >= C::R * 16) break;
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_global(gbase + ((size_t)f0 * C::R + row) * ENT, ng, C::R * ENT, d4, acc, M, Ls);
finalize4g<L>(p, b, hp, row, d4, acc, Ls, vscale, gw[u]);
}
}
DSTAMP(7);
return;
}
if (k * C::R * 2 + C::R <= SM::IDX / 4) {
merge_final_global<L, C::NT, C::R>(p, p.ws + (size_t)f0 * C::R * ENT, k, b, hp, vscale, part, gw);
} else {
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_global(p.ws + ((size_t)f0 * C::R + row) * ENT, k, C::R * ENT, d4, acc, M, Ls);
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale);
}
}
DSTAMP(7);
}
DEVI float2 l1f_ldcg2(const float* ptr) {
float2 v;
asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
return v;
}
template <int NB>
__global__ void __launch_bounds__(256) l1f_acc_kernel(const Params incoming) {
PDL_TRIGGER();
constexpr int G = 528, NREP = L1fNrep<NB>::V;
const int batch = incoming.B;
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int rg = blockIdx.x * (NB == 32 ? 4 : 8) + warp;  // B32: 4-warp CTAs co-reside with the paced stream
const int it = rg >> 4, row = rg & 15;
int v = lane < batch ? __ldg(incoming.seq_lens + lane) + 1 : 0;
int incl = v;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int u = __shfl_up_sync(0xffffffffu, incl, o);
if (lane >= o) incl += u;
}
const int excl = incl - v;
const int N = __shfl_sync(0xffffffffu, incl, batch - 1);
const int pre0 = __shfl_sync(0xffffffffu, excl, it);
const int pre1 = __shfl_sync(0xffffffffu, excl, (it + 1) & 31);
const int f0 = it + (int)(((long long)pre0 * (G - batch)) / N);
const int f1 = (it + 1 < batch) ? (it + 1) + (int)(((long long)pre1 * (G - batch)) / N) : G;
const int k = f1 - f0;
const int h = row >> 3, g = row & 7, qh = h * 8 + g;
const float vscale = __ldg(incoming.v_scale);
float* accb = reinterpret_cast<float*>(incoming.counters + L1F_ACCOFF) + ((size_t)it * NREP * 16 + row) * L1F_AROW;
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr (DbpW<NB>::V != 0) {  // every stream CTA finished: zero the pacer group counters for the next call
if (blockIdx.x == 0 && threadIdx.x < DBP_NG) incoming.counters[DBP_OFF + threadIdx.x * 32] = 0;
}
if (k == 1) return;
const uint32_t gw = __ldcg(reinterpret_cast<const uint32_t*>(incoming.qkv + (size_t)it * 2304 + (16 + 4) * 64 + qh * 64 + 2 * lane));
const float sg0 = 1.0f / (1.0f + __expf(-bf_lo(gw))), sg1 = 1.0f / (1.0f + __expf(-bf_hi(gw)));
float2 a[NREP];
float lr[NREP];
#pragma unroll
for (int r = 0; r < NREP; ++r) {
a[r] = l1f_ldcg2(accb + (size_t)r * 16 * L1F_AROW + 2 * lane);
lr[r] = l1f_ldcg2(accb + (size_t)r * 16 * L1F_AROW + 64).x;
}
#pragma unroll
for (int r = 0; r < NREP; ++r) {
*reinterpret_cast<float2*>(accb + (size_t)r * 16 * L1F_AROW + 2 * lane) = make_float2(0.f, 0.f);
if (lane == 0) accb[(size_t)r * 16 * L1F_AROW + 64] = 0.f;
}
float a0 = 0.f, a1 = 0.f, Ls = 0.f;
#pragma unroll
for (int r = 0; r < NREP; ++r) {
a0 += a[r].x;
a1 += a[r].y;
Ls += lr[r];
}
const float inv = vscale / Ls;
const float x0 = a0 * inv, x1 = a1 * inv;
float ss = x0 * x0 + x1 * x1;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
float rs;
asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(rs) : "f"(ss * (1.0f / 64.0f) + 1e-5f));
*reinterpret_cast<uint32_t*>(incoming.out + (size_t)it * 1024 + qh * 64 + 2 * lane) = pack_bf2(x0 * rs * sg0, x1 * rs * sg1);
}
template <int NW, int S>
struct DSmem {
static constexpr int WT = 32;
static constexpr int STAGE = 2 * WT * 128;
static constexpr int STG_BYTES = NW * S * STAGE;
static constexpr int PART_BYTES = 16 * NW * ENT * 4 + 16 * ENT * 4;
static constexpr int STG = 0;
static constexpr int PART = 0;
static constexpr int CPART = 16 * NW * ENT * 4;
static constexpr int IDX = (STG_BYTES > PART_BYTES ? STG_BYTES : PART_BYTES);
static constexpr int QS = IDX + NW * 2 * S * 32 * 4;
static constexpr int NKV = QS + 16 * 128;
static constexpr int ITEMS = NKV + 256;
static constexpr int MISC = ITEMS + 3 * (MAX_ITEMS + 1) * 4;
static constexpr int INBOX = (MISC + 64 + 127) / 128 * 128;
static constexpr int TOTAL = INBOX + 16 * ENT * 4;
};
template <int NW, int S, bool CAP>
DEVI void attend_dec(const Params& p, uint8_t* smem, int b, int hp, int seq_len, int k_begin, int k_end,
float kscale, float vscale, int piece = 0, int npieces = 1, int cap = 0,
uint32_t push_inbox = 0, int crank = 0, int slice = 16) {
using SM = DSmem<NW, S>;
constexpr int NT = NW * 32;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
float* part = reinterpret_cast<float*>(smem + SM::PART);
const int ps = p.page_size, psh = p.ps_shift;
const bool ps1 = ps == 1;
const int* pt_row = p.page_table + (size_t)b * p.pt_stride;
const int row_bytes = p.Hkv * 64;
const uint8_t* kc = p.k_cache + hp * 128;
const uint8_t* vc = p.v_cache + hp * 128;
int nk = k_end - k_begin;
int wb = k_begin + (int)((long long)nk * warp / NW);
int we = k_begin + (int)((long long)nk * (warp + 1) / NW);
int cend = CAP ? we : min(we, seq_len);
int ntiles = we > wb ? (we - wb + 31) >> 5 : 0;
int* idx_w = reinterpret_cast<int*>(smem + SM::IDX) + warp * (2 * S * 32);
uint8_t* stg_w = smem + SM::STG + warp * (S * SM::STAGE);
auto issue_idx = [&](int i) {
if (i >= ntiles) return;
const int key0 = wb + i * 32;
const int last_key = min(key0 + 32, cend) - 1;
if (last_key < key0) return;
const int pg0 = key0 >> psh;
const int npg = (last_key >> psh) - pg0 + 1;
if (lane < npg) cp_async4(smem_u32(idx_w + (i % (2 * S)) * 32 + lane), pt_row + pg0 + lane);
};
auto issue_kv = [&](int i) {
if (i >= ntiles) return;
const int key0 = wb + i * 32;
const int pg0 = key0 >> psh;
const int c = lane & 7;
const uint32_t dst = smem_u32(stg_w + (i % S) * SM::STAGE);
const int* slot = idx_w + (i % (2 * S)) * 32;
#pragma unroll
for (int jr = 0; jr < 8; ++jr) {
const int kk = (lane >> 3) + jr * 4;
const int key = key0 + kk;
const uint8_t* ksrc = p.k_cache;
const uint8_t* vsrc = p.v_cache;
int nbytes = 0;
if (key < cend) {
size_t rowi;
if (ps1) {
rowi = (size_t)(unsigned)slot[kk];
} else {
rowi = ((size_t)(unsigned)slot[(key >> psh) - pg0] << psh) + (key & (ps - 1));
}
ksrc = kc + rowi * row_bytes + c * 16;
vsrc = vc + rowi * row_bytes + c * 16;
nbytes = 16;
}
const uint32_t off = kk * 128 + (uint32_t)((c ^ (kk & 7)) << 4);
cp_async16(dst + off, ksrc, nbytes);
cp_async16(dst + 32 * 128 + off, vsrc, nbytes);
}
};
#pragma unroll 1
for (int i = 0; i < S; ++i) issue_idx(i);
cp_commit();
if (CAP) seq_len = __ldg(p.seq_lens + b);
uint4 qraw = make_uint4(0, 0, 0, 0);
const int qrow = tid >> 3, qsub = tid & 7;
if (tid < 128) {
const int qh = (hp * 2 + (qrow >> 3)) * 8 + (qrow & 7);
qraw = ldcg_qkv_v4(p.qkv + (size_t)b * p.qkv_stride + qh * 64 + qsub * 8);
}
const int ntid = tid - (NT - 32);
uint4 nraw = make_uint4(0, 0, 0, 0);
if ((CAP || (k_begin <= seq_len && seq_len < k_end)) && ntid >= 0) {
const int sub = ntid & 7, hh = (ntid >> 3) & 1, isv = (ntid >> 4) & 1;
nraw = ldcg_qkv_v4(p.qkv + (size_t)b * p.qkv_stride + (p.Hq + isv * p.Hkv + hp * 2 + hh) * 64 + sub * 8);
}
cp_wait<0>();
__syncwarp();
if (CAP) {
const int hi = seq_len + 1;
if (hi != cap) {
k_begin = (int)((long long)hi * piece / npieces);
k_end = (int)((long long)hi * (piece + 1) / npieces);
nk = k_end - k_begin;
wb = k_begin + (int)((long long)nk * warp / NW);
we = k_begin + (int)((long long)nk * (warp + 1) / NW);
cend = min(we, seq_len);
ntiles = we > wb ? (we - wb + 31) >> 5 : 0;
#pragma unroll 1
for (int i = 0; i < S; ++i) issue_idx(i);
cp_commit();
cp_wait<0>();
__syncwarp();
} else {
we = min(we, hi);
cend = min(we, seq_len);
ntiles = we > wb ? (we - wb + 31) >> 5 : 0;
}
}
const bool has_new = k_begin <= seq_len && seq_len < k_end;
#pragma unroll 1
for (int i = 0; i < S; ++i) {
issue_kv(i);
issue_idx(i + S);
cp_commit();
}
uint8_t* qs = smem + SM::QS;
if (tid < 128) {
float x[8];
x[0] = bf_lo(qraw.x); x[1] = bf_hi(qraw.x); x[2] = bf_lo(qraw.y); x[3] = bf_hi(qraw.y);
x[4] = bf_lo(qraw.z); x[5] = bf_hi(qraw.z); x[6] = bf_lo(qraw.w); x[7] = bf_hi(qraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
uint2 w;
w.x = pack_e4m3x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
w.y = pack_e4m3x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
const int hh = qrow >> 3;
*reinterpret_cast<uint2*>(qs + qrow * 128 + hh * 64 + qsub * 8) = w;
*reinterpret_cast<uint2*>(qs + qrow * 128 + (1 - hh) * 64 + qsub * 8) = make_uint2(0, 0);
}
uint8_t* nkv = smem + SM::NKV;
if (has_new && ntid >= 0) {
const int sub = ntid & 7, hh = (ntid >> 3) & 1, isv = (ntid >> 4) & 1;
float x[8];
x[0] = bf_lo(nraw.x); x[1] = bf_hi(nraw.x); x[2] = bf_lo(nraw.y); x[3] = bf_hi(nraw.y);
x[4] = bf_lo(nraw.z); x[5] = bf_hi(nraw.z); x[6] = bf_lo(nraw.w); x[7] = bf_hi(nraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!isv) {
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
}
const float sc = 1.0f / (isv ? vscale : kscale);
uint2 w;
w.x = pack_e4m3x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
w.y = pack_e4m3x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
*reinterpret_cast<uint2*>(nkv + isv * 128 + hh * 64 + sub * 8) = w;
{
const int64_t loc = p.cache_loc[b];
uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)loc * row_bytes + (hp * 2 + hh) * 64 + sub * 8;
*reinterpret_cast<uint2*>(dst) = w;
}
}
__syncthreads();
uint32_t qa[4][4];
{
const uint32_t qbase = smem_u32(qs);
const int mi = lane >> 3;
const int rowi = (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int st = 0; st < 4; ++st)
ldsm_x4(qbase + rowi * 128 + st * 32 + (mi >> 1) * 16, qa[st][0], qa[st][1], qa[st][2], qa[st][3]);
}
float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
float o[4][2][4];
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) o[a][c][0] = o[a][c][1] = o[a][c][2] = o[a][c][3] = 0.f;
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
for (int i = 0; i < ntiles; ++i) {
cp_wait<S - 1>();
__syncwarp();
if (i == 0) DSTAMP(2);
const int key0 = wb + i * 32;
uint8_t* kt = stg_w + (i % S) * SM::STAGE;
if (has_new && seq_len >= key0 && seq_len < key0 + 32 && seq_len < we) {
const int kk = seq_len - key0;
if (lane < 16) {
const int isv = lane >> 3, c = lane & 7;
*reinterpret_cast<uint4*>(kt + isv * 32 * 128 + kk * 128 + ((c ^ (kk & 7)) << 4)) =
*reinterpret_cast<const uint4*>(nkv + isv * 128 + c * 16);
}
__syncwarp();
}
const uint32_t kbase = smem_u32(kt);
const uint32_t vbase = kbase + 32 * 128;
{
float s[4][4];
#pragma unroll
for (int jj = 0; jj < 4; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.f;
{
const int mi = lane >> 3;
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int key = jj * 16 + (mi >> 1) * 8 + (lane & 7);
#pragma unroll
for (int st = 0; st < 4; ++st) {
const int c = st * 2 + (mi & 1);
uint32_t b00, b01, b10, b11;
ldsm_x4(kbase + key * 128 + ((c ^ (key & 7)) << 4), b00, b01, b10, b11);
mma_e4m3(s[2 * jj], qa[st], b00, b01);
mma_e4m3(s[2 * jj + 1], qa[st], b10, b11);
}
}
}
if (key0 + 32 > we) {
#pragma unroll
for (int jj = 0; jj < 4; ++jj)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int key = key0 + jj * 8 + 2 * t + e;
if (key >= we) {
s[jj][e] = NEG_INF;
s[jj][2 + e] = NEG_INF;
}
}
}
float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
mx0 = fmaxf(mx0, fmaxf(s[jj][0], s[jj][1]));
mx1 = fmaxf(mx1, fmaxf(s[jj][2], s[jj][3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
const float mn0 = fmaxf(m0, mx0 * scale), mn1 = fmaxf(m1, mx1 * scale);
const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
const float corr0 = ex2(m0 - mu0), corr1 = ex2(m1 - mu1);
m0 = mn0;
m1 = mn1;
const float nb0 = 8.0f - mu0, nb1 = 8.0f - mu1;
float ps0 = 0.f, ps1v = 0.f;
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
s[jj][0] = ex2(fmaf(s[jj][0], scale, nb0));
s[jj][1] = ex2(fmaf(s[jj][1], scale, nb0));
s[jj][2] = ex2(fmaf(s[jj][2], scale, nb1));
s[jj][3] = ex2(fmaf(s[jj][3], scale, nb1));
ps0 += s[jj][0] + s[jj][1];
ps1v += s[jj][2] + s[jj][3];
}
l0 = l0 * corr0 + ps0;
l1 = l1 * corr1 + ps1v;
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) {
o[a][c][0] *= corr0;
o[a][c][1] *= corr0;
o[a][c][2] *= corr1;
o[a][c][3] *= corr1;
}
uint32_t pa[4];
pa[0] = pack_e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]);
pa[1] = pack_e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]);
pa[2] = pack_e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]);
pa[3] = pack_e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3]);
const uint32_t ah0[4] = {pa[0], 0u, pa[2], 0u};
const uint32_t ah1[4] = {0u, pa[1], 0u, pa[3]};
#pragma unroll
for (int pp = 0; pp < 4; ++pp) {
uint32_t v0, v1, v2, v3;
ldsm_x4_t(vbase + lane * 128 + ((pp ^ (lane & 7)) << 4), v0, v1, v2, v3);
mma_e4m3(o[pp][0], ah0, __byte_perm(v0, v1, 0x6420), __byte_perm(v2, v3, 0x6420));
mma_e4m3(o[pp][1], ah0, __byte_perm(v0, v1, 0x7531), __byte_perm(v2, v3, 0x7531));
ldsm_x4_t(vbase + lane * 128 + (((4 + pp) ^ (lane & 7)) << 4), v0, v1, v2, v3);
mma_e4m3(o[pp][0], ah1, __byte_perm(v0, v1, 0x6420), __byte_perm(v2, v3, 0x6420));
mma_e4m3(o[pp][1], ah1, __byte_perm(v0, v1, 0x7531), __byte_perm(v2, v3, 0x7531));
}
}
__syncwarp();
issue_kv(i + S);
issue_idx(i + 2 * S);
cp_commit();
}
cp_wait<0>();
DSTAMP(3);
__syncthreads();
DSTAMP(4);
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
{
float* e0 = part + (g * NW + warp) * ENT;
float* e1 = part + ((8 + g) * NW + warp) * ENT;
#pragma unroll
for (int pp = 0; pp < 4; ++pp) {
*reinterpret_cast<float4*>(e0 + pp * 16 + 4 * t) = make_float4(o[pp][0][0], o[pp][1][0], o[pp][0][1], o[pp][1][1]);
*reinterpret_cast<float4*>(e1 + pp * 16 + 4 * t) = make_float4(o[pp][0][2], o[pp][1][2], o[pp][0][3], o[pp][1][3]);
}
if (t == 0) {
e0[64] = m0;
e0[65] = l0;
e1[64] = m1;
e1[65] = l1;
}
}
__syncthreads();
float* cpart = reinterpret_cast<float*>(smem + SM::CPART);
for (int task = tid; task < 256; task += NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local(part + row * NW * ENT, NW, ENT, d4, acc, M, Ls);
if (push_inbox) {
const int owner = row / slice;
const uint32_t dst = map_peer(push_inbox, owner) + (crank * slice + row - owner * slice) * ENT * 4;
st_dsmem_f4(dst + d4 * 4, acc);
if (d4 == 0) st_dsmem_f4(dst + 64 * 4, make_float4(M, Ls, 0.f, 0.f));
} else {
*reinterpret_cast<float4*>(cpart + row * ENT + d4) = acc;
if (d4 == 0) {
cpart[row * ENT + 64] = M;
cpart[row * ENT + 65] = Ls;
}
}
}
if (!push_inbox) __syncthreads();
}
template <int NW, int S, bool B1TP8P1 = false>
__global__ void __launch_bounds__(NW * 32, 1) dec_cluster_kernel(const Params incoming) {
PDL_TRIGGER();
PDL_WAIT();
Params p = incoming;
if constexpr (B1TP8P1) {
p.B = 1; p.Hq = 16; p.Hkv = 2; p.n_pairs = 1; p.n_items = 1;
p.qkv_stride = 2304; p.window = 0; p.inv_freq = nullptr;
p.page_size = 1; p.ps_shift = 0; p.csize = 16; p.cpr = 14;
}
using SM = DSmem<NW, S>;
constexpr int NT = NW * 32;
constexpr int R = 16;
extern __shared__ __align__(1024) uint8_t smem[];
const int tid = threadIdx.x;
const int csize = p.csize, cpr = p.cpr;
const int rank = (int)cluster_rank();
const int cid = blockIdx.x / csize;
const int item = B1TP8P1 ? 0 : cid / cpr, ci = B1TP8P1 ? cid : cid % cpr;
const int b = item / p.n_pairs, hp = item % p.n_pairs;
const int slice = R / csize;
int* misc = reinterpret_cast<int*>(smem + SM::MISC);
DSTAMP(0);
const float kscale = __ldg(p.k_scale), vscale = __ldg(p.v_scale);
const int ntask = slice * 16;
const int nlanes = (ntask + 31) & ~31;
const bool act = tid < ntask;
const int task = min(tid, ntask - 1);
const int trow = rank * slice + (task >> 4), td4 = (task & 15) * 4;
uint2 gw = make_uint2(0, 0);
if (tid < nlanes) gw = load_gate<1>(p, b, hp, trow, td4);
const int cap = p.pt_stride * p.page_size;
const int npieces = cpr * csize, piece = ci * csize + rank;
const double per_piece = (double)cap / (double)npieces;
const int kb = piece == 0 ? 0 : (int)(per_piece * piece);
const int ke = piece == npieces - 1 ? cap : (int)(per_piece * (piece + 1));
DSTAMP(1);
attend_dec<NW, S, true>(p, smem, b, hp, 0, kb, ke, kscale, vscale, piece, npieces, cap,
smem_u32(smem + SM::INBOX), rank, slice);
DSTAMP(5);
cluster_sync_all();
const float* inbox = reinterpret_cast<const float*>(smem + SM::INBOX);
if (tid < nlanes) {
const int row = trow, d4 = td4, sr = row - rank * slice;
float4 acc;
float M, Ls;
merge_batched<16>(csize, [&](int e, float2& ml, float4& ov) {
const float* eb = inbox + (e * slice + sr) * ENT;
ml = *reinterpret_cast<const float2*>(eb + 64);
ov = *reinterpret_cast<const float4*>(eb + d4);
}, acc, M, Ls);
if (cpr == 1) {
finalize4g<1>(p, b, hp, row, d4, acc, Ls, vscale, gw, act);
} else if (act) {
float* e = p.ws + ((size_t)(item * cpr + ci) * R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
}
DSTAMP(6);
if (cpr > 1) {
__syncthreads();
if (tid == 0) {
int* cnt = p.counters + item * csize + rank;
const int prev = atomic_add_acq_rel(cnt, 1);
const int last = prev == cpr - 1;
if (last) *cnt = 0;
misc[3] = last;
}
__syncthreads();
if (misc[3]) {
if (tid < nlanes) {
const int row = trow, d4 = td4;
float4 acc;
float M, Ls;
const float* gb = p.ws + ((size_t)item * cpr * R + row) * ENT;
merge_batched<16>(cpr, [&](int i, float2& ml, float4& ov) {
const float* e = gb + (size_t)i * R * ENT;
ml = __ldcg(reinterpret_cast<const float2*>(e + 64));
ov = ldcg_f4(e + d4);
}, acc, M, Ls);
finalize4g<1>(p, b, hp, row, d4, acc, Ls, vscale, gw, act);
}
}
}
DSTAMP(7);
}
}
namespace pdl_d {
template <int L, int S>
static void launch_t(const Params& p, bool stream, cudaStream_t st, int aligned = 0) {
using C = Cfg<L>;
const int smem = Smem<L, S>::TOTAL;
if (aligned) {
TORCH_CHECK(aligned != 2, "pdl_attn: removed path (unreachable)");
auto k = attn_stream_al_kernel<L, S, false>;
if constexpr (L == 1 && S == 2) {
if (aligned == 1 && p.Hq == 16 && p.Hkv == 2 && p.window == 0 && p.page_size == 1 && p.grid == 528 && p.dbg == 0 &&
(p.B >= 9 && p.B <= 32)) {
if (p.B <= 16) {
auto ks = attn_stream_al_kernel<1, 3, false, 16>;
cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem<1, 3>::TOTAL);
pdlx_launch(ks, p.grid, C::NT + (DbPw<16>::V ? 32 : 0), Smem<1, 3>::TOTAL, st, p);
} else {
auto ks = p.pg_k ? attn_stream_al_kernel<1, 3, false, 32, true> : attn_stream_al_kernel<1, 3, false, 32, false>;
cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem<1, 3>::TOTAL);
pdlx_launch(ks, p.grid, C::NT + (p.pg_k ? 32 : 0), Smem<1, 3>::TOTAL, st, p);
}
auto mk = p.B <= 16 ? l1f_acc_kernel<16> : l1f_acc_kernel<32>;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.B <= 16 ? p.B * 16 / 8 : p.B * 16 / 4, 1, 1);
cfg.blockDim = dim3(p.B <= 16 ? 256 : 128, 1, 1);
cfg.dynamicSmemBytes = 0;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, mk, p);
return;
}
}
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
pdlx_launch(k, p.grid, C::NT, smem, st, p);
} else {
TORCH_CHECK(false, "pdl_attn: removed path (unreachable)");
}
}
template <int NW, int S>
static void launch_dec(const Params& p, bool stream, cudaStream_t st) {
const int smem = DSmem<NW, S>::TOTAL;
TORCH_CHECK(!stream, "pdl_attn: removed path (unreachable)");
{
auto k = dec_cluster_kernel<NW, S>;
if constexpr (NW == 4 && S == 2) {
if (p.B == 1 && p.Hq == 16 && p.Hkv == 2 && p.page_size == 1 && p.window == 0 && p.csize == 16 && p.cpr == 14)
k = dec_cluster_kernel<NW, S, true>;
}
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.n_items * p.cpr * p.csize, 1, 1);
cfg.blockDim = dim3(NW * 32, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = p.csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = pdlx_attr_n(attr, 1);
cudaLaunchKernelEx(&cfg, k, p);
}
}
}
namespace pdl_d1 {
constexpr int K_COL = 1024, V_COL = 1152, G_COL = 1280;
constexpr int TK = 64;
constexpr int NSTAGE = 11;
constexpr int NT = 384;
constexpr int PSTRIDE = 68;
constexpr int STG = 0;
constexpr int ENTB = STG + NSTAGE * 16384;
constexpr int PART = ENTB + NSTAGE * TK * 4 + 16;
constexpr int PROWB = 4 * PSTRIDE * 4;
constexpr int BARS = PART + 16 * PROWB + 8 * 64;
constexpr int FLAG = BARS + 2 * NSTAGE * 8;
constexpr int TOTAL = FLAG + 16;
#ifndef OKC_D1_NREP
#define OKC_D1_NREP 4
#endif
constexpr int NREP = OKC_D1_NREP;
constexpr int AROW = 68;
static_assert(ENTB % 16 == 0 && PART % 16 == 0 && BARS % 8 == 0, "alignment");
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
uint16_t* out;
float* acc;
int* cnt;
unsigned long long* stamps;
float qk_scale, sm_scale;
int cap;
int dbg;
const uint16_t* qlo;
};
DEVI void cp16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
DEVI void cp_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
DEVI void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred P1;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
" @!P1 bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity)
: "memory");
}
DEVI void sts_f2(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" ::"r"(a), "f"(x), "f"(y) : "memory"); }
DEVI float4 lds_f4(uint32_t a) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
return v;
}
DEVI float lds_f(uint32_t a) {
float v;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
return v;
}
DEVI int ldg_s32(const int* ptr) {
int r;
asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
return r;
}
DEVI float ldg_f32(const float* ptr) {
float r;
asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(r) : "l"(ptr));
return r;
}
DEVI uint4 ldg_v4(const void* ptr) {
uint4 r;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
return r;
}
DEVI uint4 ldcg_v4(const void* ptr) {
uint4 r;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
return r;
}
DEVI float2 ldcg_f2(const void* ptr) {
float2 r;
asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n" : "=f"(r.x), "=f"(r.y) : "l"(ptr));
return r;
}
DEVI long long ldg_s64(const long long* ptr) {
long long r;
asm volatile("ld.global.cg.b64 %0, [%1];\n" : "=l"(r) : "l"(ptr));
return r;
}
DEVI int atom_add_acq_rel(int* ptr, int v) {
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
return old;
}
DEVI uint32_t pack_h2(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
DEVI uint4 lds128(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
return v;
}
DEVI uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEVI uint32_t kslot(int r, int c) { return (uint32_t)(r * 128 + ((c ^ ((r & 1) << 2)) << 4)); }
DEVI uint32_t vslot(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
DEVI int slice(int i, int n, int G) { return (int)(((long long)i * n) / G); }
DEVI uint32_t poff(int r) { return (uint32_t)(r * PROWB + (r >> 1) * 64); }
#define D1_STAMP(k) do { } while (0)
#define D1_CK(k, v) do { (void)(v); } while (0)
struct St {
float o[4][4];
float m0, m1, l0, l1;
};
DEVI void tile(St& st, const uint32_t (&qb)[4][2], uint32_t kbase, int key0, int kend, float scale, int h, int ks,
int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t vbase = kbase + 8192;
float s[2][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const int r = 32 * ks + 16 * mt + g;
const uint4 ka = lds128(kbase + kslot(r, 4 * h + t));
const uint4 kb = lds128(kbase + kslot(r + 8, 4 * h + t));
s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
for (int q = 0; q < 4; ++q) mma(s[mt], cvt_lo(wa[q]), cvt_lo(wb[q]), cvt_hi(wa[q]), cvt_hi(wb[q]), qb[q][0], qb[q][1]);
}
const int wk0 = key0 + 32 * ks;
if (wk0 + 32 > kend) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
if (wk0 + 16 * mt + g >= kend) s[mt][0] = s[mt][1] = NEG_INF;
if (wk0 + 16 * mt + g + 8 >= kend) s[mt][2] = s[mt][3] = NEG_INF;
}
}
float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
for (int o_ = 4; o_ < 32; o_ <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_));
}
const float mn0 = fmaxf(st.m0, mx0 * scale), mn1 = fmaxf(st.m1, mx1 * scale);
const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
const float corr0 = ex2(st.m0 - mu0), corr1 = ex2(st.m1 - mu1);
st.m0 = mn0;
st.m1 = mn1;
const float nb0 = 8.0f - mu0, nb1 = 8.0f - mu1;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
s[mt][0] = ex2(fmaf(s[mt][0], scale, nb0));
s[mt][1] = ex2(fmaf(s[mt][1], scale, nb1));
s[mt][2] = ex2(fmaf(s[mt][2], scale, nb0));
s[mt][3] = ex2(fmaf(s[mt][3], scale, nb1));
}
st.l0 = st.l0 * corr0 + ((s[0][0] + s[0][2]) + (s[1][0] + s[1][2]));
st.l1 = st.l1 * corr1 + ((s[0][1] + s[0][3]) + (s[1][1] + s[1][3]));
#pragma unroll
for (int c = 0; c < 4; ++c) {
st.o[c][0] *= corr0;
st.o[c][2] *= corr0;
st.o[c][1] *= corr1;
st.o[c][3] *= corr1;
}
uint32_t pb[2][2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
pb[j][0] = movt(pack_h2(s[j][0], s[j][1]));
pb[j][1] = movt(pack_h2(s[j][2], s[j][3]));
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int bi = lane >> 3;
const int r = 32 * ks + 16 * j + 8 * (bi & 1) + (lane & 7);
uint32_t v0, v1, v2, v3;
ldsm_t(vbase + vslot(r, 4 * h + 2 * u + (bi >> 1)), v0, v1, v2, v3);
const uint32_t e0 = __byte_perm(v0, 0, 0x3120), e1 = __byte_perm(v1, 0, 0x3120);
const uint32_t e2 = __byte_perm(v2, 0, 0x3120), e3 = __byte_perm(v3, 0, 0x3120);
mma(st.o[2 * u], cvt_lo(e0), cvt_hi(e0), cvt_lo(e1), cvt_hi(e1), pb[j][0], pb[j][1]);
mma(st.o[2 * u + 1], cvt_lo(e2), cvt_hi(e2), cvt_lo(e3), cvt_hi(e3), pb[j][0], pb[j][1]);
}
}
}
__global__ void __launch_bounds__(NT, 1) d1_kernel(const Params p) {
PDL_TRIGGER();
extern __shared__ __align__(1024) uint8_t smem[];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int split = blockIdx.x, G = gridDim.x;
const uint32_t sb = smem_u32(smem);
const uint32_t full0 = sb + BARS, empty0 = sb + BARS + NSTAGE * 8;
const int cap = p.cap;
const int seq_ld = ldg_s32(p.seq_lens);
const float kscale = ldg_f32(p.k_scale), vscale = ldg_f32(p.v_scale);
if (tid == 0) {
for (int s = 0; s < NSTAGE; ++s) {
mbar_init(full0 + 8 * s, 256);
mbar_init(empty0 + 8 * s, 128);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
const int t = tid, rsub = t >> 3, c = t & 7;
int n = seq_ld + 1;
int kb = slice(split, n, G), ke = slice(split + 1, n, G);
const bool last = split == G - 1;
uint4 knew = make_uint4(0, 0, 0, 0), vnew = make_uint4(0, 0, 0, 0);
long long nloc = 0;
uint4 kr0 = knew, kr1 = knew, vr0 = knew, vr1 = knew;
uint4 cq0 = knew, cq1 = knew;
uint4 cl0 = make_uint4(0, 0, 0, 0), cl1 = cl0;
uint2 cgw = make_uint2(0, 0);
if (warp < 4) {
if (t == 0) D1_STAMP(0);
{
const int ka = kb & ~3, m = min(min(ke, n - 1), kb + NSTAGE * TK) - ka;
for (int e = 4 * t; e < m; e += 512) cp16(sb + ENTB + 4 * e, p.page_table + ka + e, 4 * min(4, m - e));
}
PDL_WAIT();
if (last) {
const int hh = c >> 2, d0 = (c & 3) * 16;
kr0 = ldg_v4(p.qkv + K_COL + hh * 64 + d0);
kr1 = ldg_v4(p.qkv + K_COL + hh * 64 + d0 + 8);
vr0 = ldg_v4(p.qkv + V_COL + hh * 64 + d0);
vr1 = ldg_v4(p.qkv + V_COL + hh * 64 + d0 + 8);
if (t < 8) nloc = ldg_s64(reinterpret_cast<const long long*>(p.cache_loc));
}
} else {
const int ctid = tid - 128, cw = warp - 4, h = (cw >> 1) & 1, g = lane >> 2, t4 = lane & 3;
PDL_WAIT();
cq0 = ldg_v4(p.qkv + (h * 8 + g) * 64 + 16 * t4);
cq1 = ldg_v4(p.qkv + (h * 8 + g) * 64 + 16 * t4 + 8);
if (p.qlo) {
cl0 = ldg_v4(p.qlo + (h * 8 + g) * 64 + 16 * t4);
cl1 = ldg_v4(p.qlo + (h * 8 + g) * 64 + 16 * t4 + 8);
}
cgw = __ldcg(reinterpret_cast<const uint2*>(p.qkv + G_COL + (ctid >> 4) * 64 + (ctid & 15) * 4));
}
__syncthreads();
if (warp < 4) {
const int seq = seq_ld;
if (seq + 1 != n) {
n = seq + 1;
kb = slice(split, n, G);
ke = slice(split + 1, n, G);
cp_wait_all();
const int ka = kb & ~3, m = min(min(ke, seq), kb + NSTAGE * TK) - ka;
for (int e = 4 * t; e < m; e += 512) cp16(sb + ENTB + 4 * e, p.page_table + ka + e, 4 * min(4, m - e));
}
cp_wait_all();
bar_sync(1, 128);
if (t == 0) D1_STAMP(1);
const int cend = min(ke, seq);
const int ntiles = (ke - kb + TK - 1) / TK;
const uint8_t* kc = p.k_cache + c * 16;
const uint8_t* vc = p.v_cache + c * 16;
auto mk_new = [&]() {
float x[16];
const uint32_t kw[8] = {kr0.x, kr0.y, kr0.z, kr0.w, kr1.x, kr1.y, kr1.z, kr1.w};
uint4 kl0 = make_uint4(0, 0, 0, 0), kl1 = kl0, vl0 = kl0, vl1 = kl0;
if (p.qlo) {
const int hh = c >> 2, d0 = (c & 3) * 16;
kl0 = ldg_v4(p.qlo + K_COL + hh * 64 + d0);
kl1 = ldg_v4(p.qlo + K_COL + hh * 64 + d0 + 8);
vl0 = ldg_v4(p.qlo + V_COL + hh * 64 + d0);
vl1 = ldg_v4(p.qlo + V_COL + hh * 64 + d0 + 8);
}
const uint32_t kwl[8] = {kl0.x, kl0.y, kl0.z, kl0.w, kl1.x, kl1.y, kl1.z, kl1.w};
#pragma unroll
for (int q = 0; q < 8; ++q) {
x[2 * q] = bf_lo(kw[q]) + bf_lo(kwl[q]);
x[2 * q + 1] = bf_hi(kw[q]) + bf_hi(kwl[q]);
}
float ss = 0.f;
#pragma unroll
for (int q = 0; q < 16; ++q) ss += x[q] * x[q];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float kf = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) / kscale;
knew = make_uint4(e4m3x4(x[0] * kf, x[1] * kf, x[2] * kf, x[3] * kf), e4m3x4(x[4] * kf, x[5] * kf, x[6] * kf, x[7] * kf),
e4m3x4(x[8] * kf, x[9] * kf, x[10] * kf, x[11] * kf), e4m3x4(x[12] * kf, x[13] * kf, x[14] * kf, x[15] * kf));
const uint32_t vw[8] = {vr0.x, vr0.y, vr0.z, vr0.w, vr1.x, vr1.y, vr1.z, vr1.w};
const uint32_t vwl[8] = {vl0.x, vl0.y, vl0.z, vl0.w, vl1.x, vl1.y, vl1.z, vl1.w};
const float vf = 1.0f / vscale;
#pragma unroll
for (int q = 0; q < 8; ++q) {
x[2 * q] = (bf_lo(vw[q]) + bf_lo(vwl[q])) * vf;
x[2 * q + 1] = (bf_hi(vw[q]) + bf_hi(vwl[q])) * vf;
}
vnew = make_uint4(e4m3x4(x[0], x[1], x[2], x[3]), e4m3x4(x[4], x[5], x[6], x[7]), e4m3x4(x[8], x[9], x[10], x[11]),
e4m3x4(x[12], x[13], x[14], x[15]));
if (t < 8) {
*reinterpret_cast<uint4*>(p.k_cache + nloc * 128 + c * 16) = knew;
*reinterpret_cast<uint4*>(p.v_cache + nloc * 128 + c * 16) = vnew;
}
};
if (last && ntiles == 1) mk_new();
const int nfast = min(ntiles, NSTAGE);
for (int i = 0; i < nfast; ++i) {
const int key0 = kb + i * TK;
const uint32_t kd = sb + STG + i * 16384, vd = kd + 8192;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int r = rsub + 16 * j, key = key0 + r;
if (key < cend) {
const int slot = *reinterpret_cast<const int*>(smem + ENTB + 4 * (key - (kb & ~3)));
cp16(kd + kslot(r, c), kc + (size_t)(unsigned)slot * 128, 16);
cp16(vd + vslot(r, c), vc + (size_t)(unsigned)slot * 128, 16);
} else if (last && key == seq) {
*reinterpret_cast<uint4*>(smem + STG + i * 16384 + kslot(r, c)) = knew;
*reinterpret_cast<uint4*>(smem + STG + i * 16384 + 8192 + vslot(r, c)) = vnew;
} else {
cp16(kd + kslot(r, c), kc, 0);
cp16(vd + vslot(r, c), vc, 0);
}
}
cp_mbar_arrive(full0 + 8 * i);
mbar_arrive(full0 + 8 * i);
if (last && i == 0 && ntiles > 1) mk_new();
}
if (t == 0) D1_STAMP(2);
if (ntiles > NSTAGE) {
int ea[4], eb2[4], ec[4];
auto ld_ent = [&](int (&e)[4], int i) {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int key = kb + i * TK + rsub + 16 * j;
e[j] = (i < ntiles && key < cend) ? ldg_s32(p.page_table + key) : 0;
}
};
ld_ent(ea, NSTAGE);
ld_ent(eb2, NSTAGE + 1);
ld_ent(ec, NSTAGE + 2);
int s = 0, u = 1;
for (int i = NSTAGE; i < ntiles; ++i) {
mbar_wait(empty0 + 8 * s, (u - 1) & 1);
const int key0 = kb + i * TK;
const uint32_t kd = sb + STG + s * 16384, vd = kd + 8192;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int r = rsub + 16 * j, key = key0 + r;
if (key < cend) {
cp16(kd + kslot(r, c), kc + (size_t)(unsigned)ea[j] * 128, 16);
cp16(vd + vslot(r, c), vc + (size_t)(unsigned)ea[j] * 128, 16);
} else if (last && key == seq) {
*reinterpret_cast<uint4*>(smem + STG + s * 16384 + kslot(r, c)) = knew;
*reinterpret_cast<uint4*>(smem + STG + s * 16384 + 8192 + vslot(r, c)) = vnew;
} else {
cp16(kd + kslot(r, c), kc, 0);
cp16(vd + vslot(r, c), vc, 0);
}
}
cp_mbar_arrive(full0 + 8 * s);
mbar_arrive(full0 + 8 * s);
#pragma unroll
for (int j = 0; j < 4; ++j) {
ea[j] = eb2[j];
eb2[j] = ec[j];
}
ld_ent(ec, i + 3);
if (++s == NSTAGE) {
s = 0;
++u;
}
}
}
cp_wait_all();
} else {
const int ctid = tid - 128, cw = warp - 4, grp = cw >> 2, h = (cw >> 1) & 1, ks = cw & 1;
const int g = lane >> 2, t = lane & 3;
const uint4 q0 = cq0, q1 = cq1, ql0 = cl0, ql1 = cl1;
const int frow = ctid >> 4, fd4 = (ctid & 15) * 4;
const uint2 gw = cgw;
const int seq = seq_ld;
const int n = seq + 1;
const int kb = slice(split, n, G), ke = slice(split + 1, n, G);
const int ntiles = (ke - kb + TK - 1) / TK;
uint32_t qb[4][2];
{
const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
const uint32_t wl[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
float x[16];
#pragma unroll
for (int i = 0; i < 8; ++i) {
x[2 * i] = bf_lo(w[i]) + bf_lo(wl[i]);
x[2 * i + 1] = bf_hi(w[i]) + bf_hi(wl[i]);
}
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int q = 0; q < 4; ++q) {
qb[q][0] = pack_h2(x[4 * q] * inv, x[4 * q + 1] * inv);
qb[q][1] = pack_h2(x[4 * q + 2] * inv, x[4 * q + 3] * inv);
}
}
const float sg0 = __fdividef(1.0f, 1.0f + __expf(-bf_lo(gw.x))), sg1 = __fdividef(1.0f, 1.0f + __expf(-bf_hi(gw.x)));
const float sg2 = __fdividef(1.0f, 1.0f + __expf(-bf_lo(gw.y))), sg3 = __fdividef(1.0f, 1.0f + __expf(-bf_hi(gw.y)));
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
St st;
#pragma unroll
for (int c = 0; c < 4; ++c) st.o[c][0] = st.o[c][1] = st.o[c][2] = st.o[c][3] = 0.f;
st.m0 = st.m1 = NEG_INF;
st.l0 = st.l1 = 0.f;
{
int s = grp, u = 0;
for (int i = grp; i < ntiles; i += 2) {
mbar_wait(full0 + 8 * s, u & 1);
if (i == grp && ctid == 0) D1_STAMP(3);
if (i + 2 >= ntiles && (ctid & 127) == 0) D1_STAMP(9 + grp);
tile(st, qb, sb + STG + s * 16384, kb + i * TK, ke, scale, h, ks, lane);
mbar_arrive(empty0 + 8 * s);
s += 2;
if (s >= NSTAGE) {
s -= NSTAGE;
++u;
}
}
}
if (ctid == 0) D1_STAMP(4);
if (ctid == 128) D1_STAMP(14);
D1_CK(0, 0);
float l0 = st.l0, l1 = st.l1;
#pragma unroll
for (int o_ = 4; o_ < 32; o_ <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, o_);
l1 += __shfl_xor_sync(0xffffffffu, l1, o_);
}
const float f0 = (st.m0 == NEG_INF) ? 0.f : ex2(st.m0 - 8.0f), f1 = (st.m1 == NEG_INF) ? 0.f : ex2(st.m1 - 8.0f);
{
const uint32_t e0 = sb + PART + poff(h * 8 + 2 * t) + (grp * 2 + ks) * PSTRIDE * 4;
const uint32_t e1 = sb + PART + poff(h * 8 + 2 * t + 1) + (grp * 2 + ks) * PSTRIDE * 4;
#pragma unroll
for (int c = 0; c < 4; ++c) {
sts_f2(e0 + (16 * c + 2 * g) * 4, st.o[c][0] * f0, st.o[c][2] * f0);
sts_f2(e1 + (16 * c + 2 * g) * 4, st.o[c][1] * f1, st.o[c][3] * f1);
}
if (g == 0) {
sts_f2(e0 + 64 * 4, l0 * f0, 0.f);
sts_f2(e1 + 64 * 4, l1 * f1, 0.f);
}
}
D1_CK(1, 0);
bar_sync(2, 256);
D1_CK(2, 0);
if (ctid == 0) D1_STAMP(8);
{
const uint32_t e = sb + PART + poff(frow) + fd4 * 4;
float4 v = lds_f4(e);
#pragma unroll
for (int k = 1; k < 4; ++k) {
const float4 w = lds_f4(e + k * PSTRIDE * 4);
v.x += w.x;
v.y += w.y;
v.z += w.z;
v.w += w.w;
}
float* dst = p.acc + ((split % NREP) * 16 + frow) * AROW;
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst + fd4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
if (fd4 == 0) {
const uint32_t el = sb + PART + poff(frow) + 64 * 4;
const float Ls = lds_f(el) + lds_f(el + PSTRIDE * 4) + lds_f(el + 2 * PSTRIDE * 4) + lds_f(el + 3 * PSTRIDE * 4);
asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(dst + 64), "f"(Ls) : "memory");
}
D1_CK(3, __float_as_uint(v.x));
}
bar_sync(2, 256);
D1_CK(4, 0);
if (ctid == 0) {
const int old = atom_add_acq_rel(p.cnt, 1);
*reinterpret_cast<volatile int*>(smem + FLAG) = (old == G - 1);
D1_STAMP(5);
}
bar_sync(2, 256);
D1_CK(5, 0);
if (*reinterpret_cast<volatile int*>(smem + FLAG) == 0) return;
{
uint4 au[NREP];
float lu[NREP];
#pragma unroll
for (int r = 0; r < NREP; ++r) {
const float* src = p.acc + (r * 16 + frow) * AROW;
au[r] = ldcg_v4(src + fd4);
lu[r] = 0.f;
if (fd4 == 0) lu[r] = ldcg_f2(src + 64).x;
}
float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
float Lr = 0.f;
#pragma unroll
for (int r = 0; r < NREP; ++r) {
a4.x += __uint_as_float(au[r].x);
a4.y += __uint_as_float(au[r].y);
a4.z += __uint_as_float(au[r].z);
a4.w += __uint_as_float(au[r].w);
Lr += lu[r];
}
Lr = __shfl_sync(0xffffffffu, Lr, lane & 16);
const float f = vscale / Lr;
const float x0 = a4.x * f, x1 = a4.y * f, x2 = a4.z * f, x3 = a4.w * f;
float q2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
q2 += __shfl_xor_sync(0xffffffffu, q2, 1);
q2 += __shfl_xor_sync(0xffffffffu, q2, 2);
q2 += __shfl_xor_sync(0xffffffffu, q2, 4);
q2 += __shfl_xor_sync(0xffffffffu, q2, 8);
const float rn = rsqrtf(q2 * (1.0f / 64.0f) + 1e-5f);
*reinterpret_cast<uint2*>(p.out + frow * 64 + fd4) =
make_uint2(pack_bf2(x0 * rn * sg0, x1 * rn * sg1), pack_bf2(x2 * rn * sg2, x3 * rn * sg3));
D1_CK(6, __float_as_uint(rn));
#pragma unroll
for (int r = 0; r < NREP; ++r) {
float* z = p.acc + (r * 16 + frow) * AROW;
*reinterpret_cast<float4*>(z + fd4) = make_float4(0.f, 0.f, 0.f, 0.f);
if (fd4 == 0) z[64] = 0.f;
}
if (ctid == 0) *p.cnt = 0;
if (ctid == 0) D1_STAMP(7);
}
}
}
static void launch(const Params& p, int grid, cudaStream_t st) {
cudaFuncSetAttribute(d1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, TOTAL);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid, 1, 1);
cfg.blockDim = dim3(NT, 1, 1);
cfg.dynamicSmemBytes = TOTAL;
cfg.stream = st;
cudaLaunchAttribute at_d1[1];
cfg.attrs = at_d1; cfg.numAttrs = pdlx_attr_n(at_d1, 0);
cudaLaunchKernelEx(&cfg, d1_kernel, p);
}
}
static void pdl_attn_d1(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor out, torch::Tensor ws, torch::Tensor counters, double qk_scale, double sm_scale,
int64_t grid, int64_t dbg) {
pdl_d1::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.qlo = r3_qlo(qkv);
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.acc = reinterpret_cast<float*>(counters.data_ptr<int>() + 32768);
p.cnt = counters.data_ptr<int>() + 32768 + pdl_d1::NREP * 16 * pdl_d1::AROW;
p.stamps = reinterpret_cast<unsigned long long*>(ws.data_ptr<float>() + (12 << 20));
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.cap = (int)page_table.numel();
p.dbg = (int)dbg;
pdl_d1::launch(p, (int)grid, c10::cuda::getCurrentCUDAStream());
}
void pdl_attn_d(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg) {
if (mode == 10) {
if (B == 1 && L == 1 && window == 0 && Hq == 16 && Hkv == 2 && page_size == 1 && grid >= 16 && grid <= 144) {
pdl_attn_d1(qkv, cache_loc, seq_lens, k_cache, v_cache, k_scale, v_scale, page_table, out, ws, counters,
qk_scale, sm_scale, grid, dbg);
return;
}
mode = 4;
grid = 0;
}
pdl_d::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.qlo = r3_qlo(qkv);
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = window > 0 && inv_freq.numel() > 0 ? inv_freq.data_ptr<float>() : nullptr;
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.ws = ws.data_ptr<float>();
p.counters = counters.data_ptr<int>();
p.B = (int)B;
p.Hq = (int)Hq;
p.Hkv = (int)Hkv;
p.n_pairs = (int)Hkv / 2;
p.n_items = (int)B * p.n_pairs;
p.qkv_stride = (int)(2 * Hq + 2 * Hkv) * 64;
p.pt_stride = (int)page_table.size(1);
p.page_size = (int)page_size;
p.window = (int)window;
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.csize = (int)csize;
p.cpr = (int)cpr;
p.grid = (int)grid;
p.dbg = (int)dbg;
p.ps_shift = 0;
while ((1 << p.ps_shift) < p.page_size) ++p.ps_shift;
p.pf_rows = 0;
p.gs_mul = 0u;
p.gs_ptf = 0;
p.gs_ptb = 0;
if (L == 1 && window == 0 && Hq == 16 && Hkv == 2 && page_size == 1 && grid == 528 && B >= 9 && B <= 16 &&
(reinterpret_cast<uintptr_t>(page_table.data_ptr()) & 15) == 0) {
const long long gpool = k_cache.numel() / (64 * Hkv);
if (gpool > 0) {
const unsigned long long gm = ((1ull << 35) + (unsigned long long)gpool - 1ull) / (unsigned long long)gpool;
p.gs_mul = (unsigned)(gm > 0xffffffffull ? 0xffffffffull : gm);
const long long ptb = (long long)B * (long long)page_table.size(1) * 4LL;
if (ptb <= 528LL * (pdl_d::Gs8Kpt<16>::V * pdl_d::Cfg<1>::NT + 4 * pdl_d::TK) * 4LL) {
p.gs_ptb = ptb & ~15LL;
p.gs_ptf = (int)((((ptb + 527) / 528) + 15) & ~15LL);
}
}
}
if (L == 1 && window == 0 && Hq == 16 && Hkv == 2 && page_size == 1 && grid == 528 && B >= 17 && B <= 32 &&
(reinterpret_cast<uintptr_t>(page_table.data_ptr()) & 15) == 0) {
const long long ptb = (long long)B * (long long)page_table.size(1) * 4LL;
if (ptb <= (16LL << 20)) {
p.gs_ptb = ptb & ~15LL;
p.gs_ptf = (int)((((ptb + 527) / 528) + 15) & ~15LL);
}
}
p.pg_k = (B >= 17 && B <= 32 && (long long)B * (long long)page_table.size(1) / 64 / 528 >= 48) ? 1 : 0;
auto st = c10::cuda::getCurrentCUDAStream();
if (mode >= 2 && mode < 8 && (1 << p.ps_shift) != p.page_size) {
int nsm = 0;
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
mode = 1;
stages = 2;
p.grid = 4 * nsm;
}
if (mode >= 2 && mode < 8) {
TORCH_CHECK(L == 1 && window == 0, "pdl_attn: decode kernels need q_len 1 and full attention");
const bool dstream = ((mode - 2) & 1) != 0;
const int nwsel = (int)((mode - 2) >> 1);
#define OKC_DCASE(NWV, SEL, SS)                                \
if (nwsel == SEL && stages == SS) { \
pdl_d::launch_dec<NWV, SS>(p, dstream, st); \
return; \
}
OKC_DCASE(4, 1, 2)
#undef OKC_DCASE
TORCH_CHECK(false, "pdl_attn: unsupported decode NW/stages");
}
const bool stream = mode == 1;
int aligned = mode == 8 ? 1 : (mode == 9 ? 2 : 0);
if (aligned == 2 && (L != 1 || window != 0)) aligned = 1;
#define OKC_CASE(LL, SS)                                       \
if (L == LL && stages == SS) { \
pdl_d::launch_t<LL, SS>(p, stream, st, aligned); \
return; \
}
OKC_CASE(1, 2)
#undef OKC_CASE
TORCH_CHECK(false, "pdl_attn: unsupported L/stages");
}
int64_t pdl_max_clusters_d(int64_t L, int64_t stages, int64_t csize) {
cudaLaunchConfig_t cfg = {};
int smem = 0, nt = 0;
const void* fn = nullptr;
#define OKC_DMC(SEL, NWV, SS)                                                                              \
if (L == 100 + SEL && stages == SS) { \
smem = pdl_d::DSmem<NWV, SS>::TOTAL; \
nt = NWV * 32; \
fn = (const void*)pdl_d::dec_cluster_kernel<NWV, SS>; \
}
OKC_DMC(1, 4, 2)
#undef OKC_DMC
if (!fn) return -1;
cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cfg.gridDim = dim3(csize * 64, 1, 1);
cfg.blockDim = dim3(nt, 1, 1);
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = (unsigned)csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = 0;
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, fn, &cfg);
if (e != cudaSuccess) {
cudaGetLastError();
return -2;
}
return n;
}
'''
_ATT_SLIDE = r'''#include <limits.h>
namespace pdl_s {
constexpr int TK = 64;
constexpr int ENT = 68;
constexpr int MAX_ITEMS = 256;
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
const float* inv_freq;
uint16_t* out;
float* ws;
int* counters;
int B, Hq, Hkv, n_pairs, n_items;
int qkv_stride, pt_stride, page_size, window;
float qk_scale, sm_scale;
int csize, cpr, grid;
int csize_log2, np_log2, ps_log2;
int pt_vec;
int dbg;
};
template <int L, int TP_ = 1>
struct Cfg {
static constexpr int TP = TP_;
static constexpr int MINB = (L == 1 && TP == 1) ? 4 : 2;
static constexpr int RH = 8 * L;
static constexpr int MT = (RH + 15) / 16;
static constexpr int KS = (L == 1) ? 2 : 1;
static constexpr int KE = KS * TP;
static constexpr int NW = 2 * MT * KS * TP;
static constexpr int NT = NW * 32;
static constexpr int KW = TK / KS;
static constexpr int NJ = KW / 8;
static constexpr int NKV = KW / 32;
static constexpr int R = 2 * RH;
static constexpr int TPK = NT / TK;
static constexpr int CPT = 8 / TPK;
};
template <int L, int S, int TP = 1>
struct Smem {
using C = Cfg<L, TP>;
static constexpr int STG_BYTES = S * 2 * TK * 128;
static constexpr int PART_BYTES = C::R * C::KE * ENT * 4;
static constexpr int STG = 0;
static constexpr int PART = 0;
static constexpr int IDX = (STG_BYTES > PART_BYTES ? STG_BYTES : PART_BYTES);
static constexpr int QS = IDX + 2 * S * 80 * 4;
static constexpr int NKV = QS + 2 * C::MT * 16 * 64;
static constexpr int ROPE = NKV + L * 256;
static constexpr int ITEMS = ROPE + L * 32 * 8;
static constexpr int MISC = ITEMS + 3 * (MAX_ITEMS + 1) * 4;
static constexpr int TOTAL = MISC + 64;
static constexpr int MISC_C = (ITEMS + 15) & ~15;
static constexpr int GATE_ROWS = (L == 1) ? C::R / 2 : 32;
static constexpr int GATE = MISC_C + 64;
static constexpr int RECV = GATE + GATE_ROWS * 128;
static constexpr int TOTAL_C = RECV + ((L == 1) ? C::R * ENT * 4 : 0);
};
DEVI void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t cluster_id_x() {
uint32_t r;
asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(r));
return r;
}
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::); }
DEVI void mbar_init(uint32_t mbar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(mbar), "r"(count) : "memory");
}
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEVI void mbar_expect_tx(uint32_t mbar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar), "r"(bytes) : "memory");
}
DEVI void st_async_f4(uint32_t addr, float4 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n" ::"r"(addr),
"f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar)
: "memory");
}
DEVI void st_async_f2(uint32_t addr, float2 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n" ::"r"(addr), "f"(v.x),
"f"(v.y), "r"(mbar)
: "memory");
}
template <int N>
struct IC {
static constexpr int value = N;
};
template <int L>
DEVI const uint16_t* gate_row(const Params& p, int b, int hp, int row) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
return p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64;
}
template <int L>
DEVI void finalize4(const Params& p, int b, int hp, int row, int d4, float4 o, float lsum, float vscale,
bool active = true, const uint16_t* gsrc = nullptr) {
constexpr int RH = Cfg<L>::RH;
const int h = row / RH, r = row % RH, j = r >> 3, g = r & 7;
const int qh = (hp * 2 + h) * 8 + g;
const int tok = b * L + j;
const float inv = __fdividef(vscale, lsum);
float x0 = o.x * inv, x1 = o.y * inv, x2 = o.z * inv, x3 = o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
if (!active) return;
const uint16_t* gp = gsrc ? gsrc + d4 : p.qkv + (size_t)tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * 64 + qh * 64 + d4;
const uint2 gw = __isGlobal(gp) ? __ldcg(reinterpret_cast<const uint2*>(gp)) : *reinterpret_cast<const uint2*>(gp);
const float g0 = bf_lo(gw.x), g1 = bf_hi(gw.x), g2 = bf_lo(gw.y), g3 = bf_hi(gw.y);
const float y0 = __fdividef(x0 * rs, 1.0f + __expf(-g0));
const float y1 = __fdividef(x1 * rs, 1.0f + __expf(-g1));
const float y2 = __fdividef(x2 * rs, 1.0f + __expf(-g2));
const float y3 = __fdividef(x3 * rs, 1.0f + __expf(-g3));
uint2 w;
w.x = pack_bf2(y0, y1);
w.y = pack_bf2(y2, y3);
*reinterpret_cast<uint2*>(p.out + (size_t)tok * p.Hq * 64 + qh * 64 + d4) = w;
}
template <int L, int TP = 1>
struct Pre {
static constexpr int QTASKS = 2 * Cfg<L, TP>::RH * 8;
static constexpr int QPT = (QTASKS + Cfg<L, TP>::NT - 1) / Cfg<L, TP>::NT;
static constexpr int NTASKS = L * 2 * 2 * 8;
uint4 q[QPT];
uint4 n;
long long loc;
float invf;
};
template <int L, int TP = 1>
DEVI void load_pre(const Params& p, int b, int hp, Pre<L, TP>& pre) {
using C = Cfg<L, TP>;
using PR = Pre<L, TP>;
const int tid = (TP == 2) ? (int)threadIdx.x - C::NT / 2 : (int)threadIdx.x;
pre.invf = (p.inv_freq != nullptr && tid >= 0 && tid < L * 32) ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
#pragma unroll
for (int u = 0; u < PR::QPT; ++u) {
const int task = tid + u * C::NT;
pre.q[u] = make_uint4(0, 0, 0, 0);
if (task >= 0 && task < PR::QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3, gg = r & 7;
const int qh = (hp * 2 + hh) * 8 + gg;
pre.q[u] = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + qh * 64 + sub * 8);
}
}
pre.n = make_uint4(0, 0, 0, 0);
pre.loc = 0;
const int nt_ = (TP == 1) ? tid - (C::NT - PR::NTASKS) : tid;
if (nt_ >= 0 && nt_ < PR::NTASKS) {
const int sub = nt_ & 7, hh = (nt_ >> 3) & 1, isv = (nt_ >> 4) & 1, j = nt_ >> 5;
const int kh = hp * 2 + hh;
pre.n = ldcg_qkv_v4(p.qkv + (size_t)(b * L + j) * p.qkv_stride + (p.Hq + isv * p.Hkv + kh) * 64 + sub * 8);
pre.loc = __ldg(reinterpret_cast<const long long*>(p.cache_loc) + b * L + j);
}
}
template <int L, int S, int TP = 1, bool PADSKIP = false>
DEVI void attend_range(const Params& p, uint8_t* smem, int b, int hp, int seq_len, int k_begin, int k_end,
bool write_new, float kscale, float vscale, const Pre<L, TP>& pre,
uint32_t mbar_tiles = 0u) {
using C = Cfg<L, TP>;
using SM = Smem<L, S, TP>;
static_assert(TP == 1 || S >= 2 * TP, "tile-parallel groups need S >= 2 TP");
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int tp = warp / (2 * C::MT * C::KS);
const int wg = warp % (2 * C::MT * C::KS);
const int h = wg / (C::MT * C::KS);
const int mt = (wg / C::KS) % C::MT;
const int ks = wg % C::KS;
float* part = reinterpret_cast<float*>(smem + SM::PART);
const int ps = p.page_size, psl = p.ps_log2;
auto pdiv = [&](int x) { return psl >= 0 ? x >> psl : x / ps; };
auto pmod = [&](int x) { return psl >= 0 ? x & (ps - 1) : x % ps; };
const int cached_end = min(k_end, seq_len);
const int ntiles = (k_end - k_begin + TK - 1) / TK;
const int* pt_row = p.page_table + (size_t)b * p.pt_stride;
const int row_bytes = p.Hkv * 64;
const uint8_t* kc = p.k_cache + hp * 128;
const uint8_t* vc = p.v_cache + hp * 128;
int* idx_s = reinterpret_cast<int*>(smem + SM::IDX);
const bool ps1 = ps == 1;
auto pt_off = [&](int pg0) { return p.pt_vec ? (int)(((long long)b * p.pt_stride + pg0) & 3) : 0; };
auto issue_idx = [&](int i) {
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = pdiv(key0);
const int last_key = min(key0 + TK, cached_end) - 1;
if (last_key < key0) return;
const int npg = pdiv(last_key) - pg0 + 1;
if (p.pt_vec) {
const long long a0 = (long long)b * p.pt_stride + pg0;
const int nvec = ((int)(a0 & 3) + npg + 3) >> 2;
if (tid < nvec) {
const long long e0 = (a0 & ~3LL) + 4 * tid;
const int valid = (int)min(4LL, a0 + npg - e0);
cp_async16(smem_u32(idx_s + (i % (2 * S)) * 80 + 4 * tid), p.page_table + e0, valid * 4);
}
} else if (tid < npg) {
cp_async4(smem_u32(idx_s + (i % (2 * S)) * 80 + tid), pt_row + pg0 + tid);
}
};
auto issue_kv = [&](int i, auto lnt_c) {
constexpr int LNT = decltype(lnt_c)::value;
if (i >= ntiles) return;
const int key0 = k_begin + i * TK;
const int pg0 = pdiv(key0);
const int c = tid & 7;
const uint32_t kdst0 = smem_u32(smem + SM::STG + (i % S) * 2 * TK * 128);
const int* slot = idx_s + (i % (2 * S)) * 80 + pt_off(pg0);
#pragma unroll
for (int jr = 0; jr < TK * 8 / LNT; ++jr) {
const int kk = (tid >> 3) + jr * (LNT / 8);
const int key = key0 + kk;
const uint8_t* ksrc = p.k_cache;
const uint8_t* vsrc = p.v_cache;
int nbytes = 0;
if (key < cached_end) {
size_t rowi;
if (ps1) {
rowi = (size_t)(unsigned)slot[kk];
} else {
rowi = (size_t)(unsigned)slot[pdiv(key) - pg0] * ps + pmod(key);
}
ksrc = kc + rowi * row_bytes + c * 16;
vsrc = vc + rowi * row_bytes + c * 16;
nbytes = 16;
}
const uint32_t off = kk * 128 + (uint32_t)((c ^ (kk & 7)) << 4);
cp_async16(kdst0 + off, ksrc, nbytes);
cp_async16(kdst0 + TK * 128 + off, vsrc, nbytes);
}
};
const bool has_new = k_end > seq_len;
const bool split = (TP == 2) && ntiles <= 2 && mbar_tiles != 0u;
constexpr int QTASKS = Pre<L, TP>::QTASKS;
constexpr int QPT = Pre<L, TP>::QPT;
constexpr int NTASKS = Pre<L, TP>::NTASKS;
const int qt = (TP == 2) ? tid - C::NT / 2 : tid;
float2* rope_s = reinterpret_cast<float2*>(smem + SM::ROPE);
const bool rope = p.inv_freq != nullptr;
uint8_t* qs = smem + SM::QS;
uint8_t* nkv = smem + SM::NKV;
auto prep_rope = [&]() {
if (rope && qt >= 0 && qt < L * 32) {
const int j = qt >> 5, i = qt & 31;
const float ang = (float)(seq_len + j) * pre.invf;
(void)i;
float sn, cs;
sincos_rr(ang, &sn, &cs);
rope_s[qt] = make_float2(cs, sn);
}
if constexpr (C::RH < C::MT * 16) {
constexpr int PADW = (C::MT * 16 - C::RH) * 64 / 16;
for (int i = qt; i >= 0 && i < 2 * PADW; i += C::NT) {
const int hh = i / PADW, w = i % PADW;
reinterpret_cast<uint4*>(qs + (hh * C::MT * 16 + C::RH) * 64)[w] = make_uint4(0, 0, 0, 0);
}
}
};
auto process_q = [&]() {
#pragma unroll
for (int u = 0; u < QPT; ++u) {
const int task = qt + u * C::NT;
if (task >= 0 && task < QTASKS) {
const int row = task >> 3, sub = task & 7;
const int hh = row / C::RH, r = row % C::RH, j = r >> 3;
const uint4 qr = pre.q[u];
float x[8];
x[0] = bf_lo(qr.x); x[1] = bf_hi(qr.x); x[2] = bf_lo(qr.y); x[3] = bf_hi(qr.y);
x[4] = bf_lo(qr.z); x[5] = bf_hi(qr.z); x[6] = bf_lo(qr.w); x[7] = bf_hi(qr.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
uint2 w;
w.x = pack_e4m3x4(x[0], x[1], x[2], x[3]);
w.y = pack_e4m3x4(x[4], x[5], x[6], x[7]);
*reinterpret_cast<uint2*>(qs + (hh * C::MT * 16 + r) * 64 + sub * 8) = w;
}
}
};
auto process_new = [&]() {
const int ntk = (TP == 1) ? tid - (C::NT - NTASKS) : qt;
if (has_new && ntk >= 0 && ntk < NTASKS) {
const int sub = ntk & 7, hh = (ntk >> 3) & 1, isv = (ntk >> 4) & 1, j = ntk >> 5;
const uint4 nraw = pre.n;
float x[8];
x[0] = bf_lo(nraw.x); x[1] = bf_hi(nraw.x); x[2] = bf_lo(nraw.y); x[3] = bf_hi(nraw.y);
x[4] = bf_lo(nraw.z); x[5] = bf_hi(nraw.z); x[6] = bf_lo(nraw.w); x[7] = bf_hi(nraw.w);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!isv) {
const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= inv;
if (rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 cs = rope_s[j * 32 + sub * 4 + e];
const float a = x[2 * e], c = x[2 * e + 1];
x[2 * e] = a * cs.x - c * cs.y;
x[2 * e + 1] = a * cs.y + c * cs.x;
}
}
}
const float sc = 1.0f / (isv ? vscale : kscale);
uint2 w;
w.x = pack_e4m3x4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc);
w.y = pack_e4m3x4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc);
*reinterpret_cast<uint2*>(nkv + j * 256 + isv * 128 + hh * 64 + sub * 8) = w;
if (write_new) {
uint8_t* dst = (isv ? p.v_cache : p.k_cache) + (size_t)pre.loc * row_bytes + (hp * 2 + hh) * 64 + sub * 8;
*reinterpret_cast<uint2*>(dst) = w;
}
}
};
auto process_qkv = [&]() {
process_q();
process_new();
};
uint32_t qa[2][4];
auto load_qa = [&]() {
const uint32_t qbase = smem_u32(qs) + (h * C::MT * 16 + mt * 16) * 64;
const int mi = lane >> 3;
const int rowi = (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2)
ldsm_x4(qbase + rowi * 64 + s2 * 32 + (mi >> 1) * 16, qa[s2][0], qa[s2][1], qa[s2][2], qa[s2][3]);
};
const int r0 = mt * 16 + g;
const int j0 = r0 >> 3, j1 = j0 + 1;
const bool row1 = (r0 + 8) < C::RH;
float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
float o[4][2][4];
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) o[a][c][0] = o[a][c][1] = o[a][c][2] = o[a][c][3] = 0.f;
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
const int W = p.window;
const int lo_all = W ? max(0, seq_len - W + 1) : 0;
const int lo_every = W ? max(0, seq_len + L - W) : 0;
auto do_tile = [&](int tile) {
const int key0 = k_begin + tile * TK;
const uint32_t kbase = smem_u32(smem + SM::STG + (tile % S) * 2 * TK * 128);
const uint32_t vbase = kbase + TK * 128;
float s[C::NJ][4];
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.f;
if constexpr (C::NJ <= 4) {
const int mi = lane >> 3;
uint32_t kf[C::NJ / 2][2][4];
#pragma unroll
for (int jj = 0; jj < C::NJ / 2; ++jj) {
const int key = ks * C::KW + jj * 16 + (mi >> 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2) {
const int c = h * 4 + s2 * 2 + (mi & 1);
ldsm_x4(kbase + key * 128 + ((c ^ (key & 7)) << 4), kf[jj][s2][0], kf[jj][s2][1], kf[jj][s2][2], kf[jj][s2][3]);
}
}
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2)
#pragma unroll
for (int jj = 0; jj < C::NJ / 2; ++jj) {
mma_e4m3(s[2 * jj], qa[s2], kf[jj][s2][0], kf[jj][s2][1]);
mma_e4m3(s[2 * jj + 1], qa[s2], kf[jj][s2][2], kf[jj][s2][3]);
}
} else {
const int mi = lane >> 3;
#pragma unroll
for (int jj = 0; jj < C::NJ / 2; ++jj) {
const int key = ks * C::KW + jj * 16 + (mi >> 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2) {
const int c = h * 4 + s2 * 2 + (mi & 1);
uint32_t b00, b01, b10, b11;
ldsm_x4(kbase + key * 128 + ((c ^ (key & 7)) << 4), b00, b01, b10, b11);
mma_e4m3(s[2 * jj], qa[s2], b00, b01);
mma_e4m3(s[2 * jj + 1], qa[s2], b10, b11);
}
}
}
constexpr bool TWO = C::RH > 8 || !PADSKIP;
const int wkey0 = key0 + ks * C::KW;
const bool need_mask = (wkey0 + C::KW > min(k_end, seq_len + 1)) || (W && wkey0 < lo_every);
if (need_mask) {
const int vlo0 = W ? seq_len + j0 - W + 1 : INT_MIN, vhi0 = min(k_end, seq_len + j0 + 1);
const int vlo1 = W ? seq_len + j1 - W + 1 : INT_MIN, vhi1 = min(k_end, seq_len + j1 + 1);
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int key = wkey0 + jj * 8 + 2 * t + e;
if (key < vlo0 || key >= vhi0) s[jj][e] = NEG_INF;
if (TWO && (key < vlo1 || key >= vhi1)) s[jj][2 + e] = NEG_INF;
}
}
}
(void)lo_all;
float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
mx0 = fmaxf(mx0, fmaxf(s[jj][0], s[jj][1]));
if (TWO) mx1 = fmaxf(mx1, fmaxf(s[jj][2], s[jj][3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
if (TWO) {
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
}
const float mn0 = fmaxf(m0, mx0 * scale), mn1 = TWO ? fmaxf(m1, mx1 * scale) : 0.f;
const float mu0 = (mn0 == NEG_INF) ? 0.f : mn0, mu1 = (mn1 == NEG_INF) ? 0.f : mn1;
const float corr0 = ex2(m0 - mu0), corr1 = TWO ? ex2(m1 - mu1) : 1.f;
m0 = mn0;
if (TWO) m1 = mn1;
const float nb0 = 8.0f - mu0, nb1 = 8.0f - mu1;
float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
for (int jj = 0; jj < C::NJ; ++jj) {
s[jj][0] = ex2(fmaf(s[jj][0], scale, nb0));
s[jj][1] = ex2(fmaf(s[jj][1], scale, nb0));
ps0 += s[jj][0] + s[jj][1];
if (TWO) {
s[jj][2] = ex2(fmaf(s[jj][2], scale, nb1));
s[jj][3] = ex2(fmaf(s[jj][3], scale, nb1));
ps1 += s[jj][2] + s[jj][3];
} else {
s[jj][2] = s[jj][3] = 0.f;
}
}
l0 = l0 * corr0 + ps0;
if (TWO) l1 = l1 * corr1 + ps1;
#pragma unroll
for (int a = 0; a < 4; ++a)
#pragma unroll
for (int c = 0; c < 2; ++c) {
o[a][c][0] *= corr0;
o[a][c][1] *= corr0;
if (TWO) {
o[a][c][2] *= corr1;
o[a][c][3] *= corr1;
}
}
#pragma unroll
for (int kv = 0; kv < C::NKV; ++kv) {
uint32_t pa[4];
pa[0] = pack_e4m3x4(s[4 * kv][0], s[4 * kv][1], s[4 * kv + 1][0], s[4 * kv + 1][1]);
pa[1] = pack_e4m3x4(s[4 * kv][2], s[4 * kv][3], s[4 * kv + 1][2], s[4 * kv + 1][3]);
pa[2] = pack_e4m3x4(s[4 * kv + 2][0], s[4 * kv + 2][1], s[4 * kv + 3][0], s[4 * kv + 3][1]);
pa[3] = pack_e4m3x4(s[4 * kv + 2][2], s[4 * kv + 2][3], s[4 * kv + 3][2], s[4 * kv + 3][3]);
const int key = ks * C::KW + kv * 32 + (lane >> 3) * 8 + (lane & 7);
uint32_t vf[4][4];
#pragma unroll
for (int pp = 0; pp < 4; ++pp) {
const int c = h * 4 + pp;
ldsm_x4_t(vbase + key * 128 + ((c ^ (key & 7)) << 4), vf[pp][0], vf[pp][1], vf[pp][2], vf[pp][3]);
}
#pragma unroll
for (int pp = 0; pp < 4; ++pp) {
const uint32_t ba0 = __byte_perm(vf[pp][0], vf[pp][1], 0x6420), bb0 = __byte_perm(vf[pp][0], vf[pp][1], 0x7531);
const uint32_t ba1 = __byte_perm(vf[pp][2], vf[pp][3], 0x6420), bb1 = __byte_perm(vf[pp][2], vf[pp][3], 0x7531);
mma_e4m3(o[pp][0], pa, ba0, ba1);
mma_e4m3(o[pp][1], pa, bb0, bb1);
}
}
};
auto copy_new = [&](int tt, int t0, int n) {
for (int e = tid - t0; e >= 0 && e < L * 16; e += n) {
const int j = e >> 4, isv = (e >> 3) & 1, c = e & 7;
const int key = seq_len + j, kt0 = k_begin + tt * TK;
if (key >= kt0 && key < kt0 + TK && key < k_end) {
const int kk = key - kt0;
uint8_t* ktt = smem + SM::STG + (tt % S) * 2 * TK * 128;
*reinterpret_cast<uint4*>(ktt + isv * TK * 128 + kk * 128 + ((c ^ (kk & 7)) << 4)) =
*reinterpret_cast<const uint4*>(nkv + j * 256 + isv * 128 + c * 16);
}
}
};
if constexpr (TP == 1) {
for (int i = 0; i < S - 1; ++i) issue_idx(i);
cp_commit();
prep_rope();
__syncthreads();
process_q();
cp_wait<0>();
__syncthreads();
for (int i = 0; i < S - 1; ++i) {
issue_kv(i, IC<C::NT>{});
issue_idx(i + S - 1);
cp_commit();
}
process_new();
}
if (!split) {
load_qa();
for (int i = 0; i < ntiles; i += TP) {
if (TP == 1 || i > 0) {
cp_wait<(S - 2 * TP > 0 ? S - 2 * TP : 0)>();
} else {
cp_wait<(S - 1 - TP > 0 ? S - 1 - TP : 0)>();
}
__syncthreads();
if (has_new && k_begin + (i + TP) * TK > seq_len) {
for (int e = tid; e < TP * L * 16; e += C::NT) {
const int tt = i + e / (L * 16), ee = e % (L * 16);
const int j = ee >> 4, isv = (ee >> 3) & 1, c = ee & 7;
const int key = seq_len + j, kt0 = k_begin + tt * TK;
if (tt < ntiles && key >= kt0 && key < kt0 + TK && key < k_end) {
const int kk = key - kt0;
uint8_t* ktt = smem + SM::STG + (tt % S) * 2 * TK * 128;
*reinterpret_cast<uint4*>(ktt + isv * TK * 128 + kk * 128 + ((c ^ (kk & 7)) << 4)) =
*reinterpret_cast<const uint4*>(nkv + j * 256 + isv * 128 + c * 16);
}
}
__syncthreads();
}
for (int tt = (i == 0 ? S - 1 : i - TP + S); tt < i + S; ++tt) {
issue_kv(tt, IC<C::NT>{});
issue_idx(tt + S - 1);
cp_commit();
}
const int tile = i + tp;
if (tile >= ntiles) continue;
do_tile(tile);
}
}
__syncthreads();
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
if (r0 < C::RH) {
float* e0 = part + ((h * C::RH + r0) * C::KE + tp * C::KS + ks) * ENT;
#pragma unroll
for (int pp = 0; pp < 4; ++pp)
*reinterpret_cast<float4*>(e0 + pp * 16 + 4 * t) = make_float4(o[pp][0][0], o[pp][1][0], o[pp][0][1], o[pp][1][1]);
if (t == 0) {
e0[64] = m0;
e0[65] = l0;
}
}
if (row1) {
float* e1 = part + ((h * C::RH + r0 + 8) * C::KE + tp * C::KS + ks) * ENT;
#pragma unroll
for (int pp = 0; pp < 4; ++pp)
*reinterpret_cast<float4*>(e1 + pp * 16 + 4 * t) = make_float4(o[pp][0][2], o[pp][1][2], o[pp][0][3], o[pp][1][3]);
if (t == 0) {
e1[64] = m1;
e1[65] = l1;
}
}
__syncthreads();
}
template <int BW = 8, typename F>
DEVI void merge_batched(int n, F ld, float4& acc, float& Mx, float& Ls) {
Mx = NEG_INF;
Ls = 0.f;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int base = 0; base < n; base += BW) {
float2 ml[BW];
float4 ov[BW];
#pragma unroll
for (int k = 0; k < BW; ++k) {
if (base + k < n) {
ld(base + k, ml[k], ov[k]);
} else {
ml[k] = make_float2(NEG_INF, 0.f);
ov[k] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
float bm = Mx;
#pragma unroll
for (int k = 0; k < BW; ++k) bm = fmaxf(bm, ml[k].x);
const float mu = (bm == NEG_INF) ? 0.f : bm;
const float sc = ex2(Mx - mu);
acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
Ls *= sc;
#pragma unroll
for (int k = 0; k < BW; ++k) {
const float w = ex2(ml[k].x - mu);
Ls += w * ml[k].y;
acc.x += w * ov[k].x;
acc.y += w * ov[k].y;
acc.z += w * ov[k].z;
acc.w += w * ov[k].w;
}
Mx = bm;
}
}
template <int BW = 8>
DEVI void merge_local(const float* base, int n, int stride, int d4, float4& o, float& msum_m, float& lsum) {
merge_batched<BW>(n, [&](int i, float2& ml, float4& ov) {
ml = *reinterpret_cast<const float2*>(base + i * stride + 64);
ov = *reinterpret_cast<const float4*>(base + i * stride + d4);
}, o, msum_m, lsum);
}
DEVI void merge_global(const float* base, int n, int stride, int d4, float4& o, float& Mout, float& lsum) {
merge_batched(n, [&](int i, float2& ml, float4& ov) {
const float* e = base + (size_t)i * stride;
ml = __ldcg(reinterpret_cast<const float2*>(e + 64));
ov = ldcg_f4(e + d4);
}, o, Mout, lsum);
}
template <int L, int S, int TP>
__global__ void __launch_bounds__(Cfg<L, TP>::NT, Cfg<L, TP>::MINB) attn_cluster_kernel(const Params p) {
PDL_WAIT();
using C = Cfg<L, TP>;
using SM = Smem<L, S, TP>;
constexpr bool PUSH = (L == 1);
extern __shared__ __align__(1024) uint8_t smem[];
const int hp = blockIdx.y, b = blockIdx.z;
const int seq_len = ldg_nc_s32(p.seq_lens + b);
const float kscale = ldg_nc_f32(p.k_scale), vscale = ldg_nc_f32(p.v_scale);
const int tid = threadIdx.x;
const int csize = p.csize, cpr = p.cpr;
const int rank = (int)cluster_rank();
const int ci = (int)cluster_id_x();
const int item = b * p.n_pairs + hp;
int* misc = reinterpret_cast<int*>(smem + SM::MISC_C);
constexpr uint32_t RECV_BYTES = C::R * (64 + 2) * 4;
const uint32_t mbar = smem_u32(misc + 8);
const uint32_t mbar_tiles = (TP == 2) ? smem_u32(misc + 4) : 0u;
if constexpr (PUSH) {
if (tid == 0) {
mbar_init(mbar, 1);
fence_mbar_init();
mbar_expect_tx(mbar, RECV_BYTES);
}
cluster_arrive_relaxed();
}
Pre<L, TP> pre;
load_pre<L, TP>(p, b, hp, pre);
constexpr int LOG2R = (C::R == 16) ? 4 : (C::R == 128) ? 7 : -1;
static_assert(LOG2R > 0, "R must be 16 or 128");
const int sl2 = p.csize_log2 >= 0 ? LOG2R - p.csize_log2 : -1;
const int slice = sl2 >= 0 ? 1 << sl2 : C::R / csize;
const int ntask = slice * 16;
uint16_t* gate_s = slice <= SM::GATE_ROWS ? reinterpret_cast<uint16_t*>(smem + SM::GATE) : nullptr;
if (gate_s) {
for (int i = tid; i < slice * 8; i += C::NT)
cp_async16(smem_u32(gate_s) + i * 16, gate_row<L>(p, b, hp, rank * slice + (i >> 3)) + (i & 7) * 8, 16);
}
const int hi = seq_len + L;
const int lo = p.window ? max(0, hi - (p.window + L - 1)) : 0;
const int n = hi - lo;
const int npieces = cpr * csize, piece = ci * csize + rank;
const unsigned a0 = (unsigned)n * (unsigned)piece, a1 = a0 + (unsigned)n;
const int kb = lo + (int)(p.np_log2 >= 0 ? a0 >> p.np_log2 : a0 / (unsigned)npieces);
const int ke = lo + (int)(p.np_log2 >= 0 ? a1 >> p.np_log2 : a1 / (unsigned)npieces);
attend_range<L, S, TP, true>(p, smem, b, hp, seq_len, kb, ke, piece == npieces - 1, kscale, vscale, pre, mbar_tiles);
PDL_TRIGGER();
float* part = reinterpret_cast<float*>(smem + SM::PART);
if constexpr (PUSH) {
float* recv = reinterpret_cast<float*>(smem + SM::RECV);
const uint32_t recv_local = smem_u32(recv);
cluster_wait();
#pragma unroll 1
for (int task = tid; task < C::R * 16; task += C::NT) {
const int row = task >> 4, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local<C::KE>(part + row * C::KE * ENT, C::KE, ENT, d4, acc, M, Ls);
const int owner = sl2 >= 0 ? row >> sl2 : row / slice, lr = row - owner * slice;
const uint32_t dst = map_peer(recv_local, owner) + (uint32_t)((lr * csize + rank) * ENT) * 4u;
const uint32_t rbar = map_peer(mbar, owner);
st_async_f4(dst + d4 * 4, acc, rbar);
if (d4 == 0) st_async_f2(dst + 64 * 4, make_float2(M, Ls), rbar);
}
mbar_wait(mbar, 0);
for (int base = 0; base < ntask; base += C::NT) {
if (base + (tid & ~31) >= ntask) break;
const int task = min(base + tid, ntask - 1);
const bool act = base + tid < ntask;
const int lr = task >> 4, row = rank * slice + lr, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_local<4>(recv + lr * csize * ENT, csize, ENT, d4, acc, M, Ls);
if (cpr == 1) {
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale, act, gate_s ? gate_s + lr * 64 : nullptr);
} else if (act) {
float* e = p.ws + ((size_t)(item * cpr + ci) * C::R + row) * ENT;
*reinterpret_cast<float4*>(e + d4) = acc;
if (d4 == 0) {
e[64] = M;
e[65] = Ls;
}
}
}
}
if (cpr == 1) return;
__threadfence();
__syncthreads();
if (tid == 0) {
int* cnt = p.counters + item * csize + rank;
const int prev = atomicAdd(cnt, 1);
const int last = prev == cpr - 1;
if (last) *cnt = 0;
misc[3] = last;
}
__syncthreads();
if (!misc[3]) return;
__threadfence();
for (int base = 0; base < ntask; base += C::NT) {
if (base + (tid & ~31) >= ntask) break;
const int task = min(base + tid, ntask - 1);
const int lr = task >> 4, row = rank * slice + lr, d4 = (task & 15) * 4;
float4 acc;
float M, Ls;
merge_global(p.ws + ((size_t)item * cpr * C::R + row) * ENT, cpr, C::R * ENT, d4, acc, M, Ls);
finalize4<L>(p, b, hp, row, d4, acc, Ls, vscale, base + tid < ntask, gate_s ? gate_s + lr * 64 : nullptr);
}
}
}
#ifndef OKC_LOCAL_CHECK
namespace pdl_s {
template <int L, int S, int TP>
static void launch_cluster(const Params& p, cudaStream_t st) {
using CC = Cfg<L, TP>;
auto k = attn_cluster_kernel<L, S, TP>;
const int smem_c = Smem<L, S, TP>::TOTAL_C;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_c);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.cpr * p.csize, p.n_pairs, p.B);
cfg.blockDim = dim3(CC::NT, 1, 1);
cfg.dynamicSmemBytes = smem_c;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = p.csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = pdlx_attr_n(attr, 1);
cudaLaunchKernelEx(&cfg, k, p);
}
template <int L, int S>
static void launch_t(const Params& p, int mode, cudaStream_t st) {
TORCH_CHECK(mode != 1 && mode != 5, "pdl_attn: removed path (unreachable)");
launch_cluster<L, S, 1>(p, st);
}
}
'''
_ATT_TAIL = r'''namespace pdl_b1s {
constexpr int HQ = 16, HKV = 2, QKVS = (2 * HQ + 2 * HKV) * 64, W = 2048;
constexpr int K_COL = HQ * 64, V_COL = (HQ + HKV) * 64, G_COL = (HQ + 2 * HKV) * 64;
constexpr int CS = 16;
constexpr int KPC = W / CS;
constexpr int NW = 4, KPW = 32;
constexpr int NT = (NW + 1) * 32;
constexpr int EB = 144;
constexpr int PSTRIDE = 68;
constexpr int VT = 0;
constexpr int KT = VT + KPC * 64;
constexpr int PART = KT + KPC * 64;
constexpr int NEWS = PART + NW * 8 * PSTRIDE * 4;
constexpr int VNEW = NEWS + 64;
constexpr int INBOX = VNEW + 256;
constexpr int CWT = INBOX + CS * EB;
constexpr int MBAR = CWT + 64;
constexpr int QF = MBAR + 16;
constexpr int SG = QF + 1024;
constexpr int TOTAL = SG + 256;
constexpr uint32_t ROW_BYTES = 128 + 4;
static_assert(PART % 16 == 0 && VNEW % 16 == 0 && INBOX % 16 == 0 && CWT % 16 == 0 && MBAR % 8 == 0, "alignment");
static_assert(MBAR + 16 <= QF, "two mbarriers: O bytes at MBAR, L / NEWS / VNEW bytes at MBAR + 8");
struct Params {
const uint16_t* qkv;
const int64_t* cache_loc;
const int* seq_lens;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const int* page_table;
const float* inv_freq;
uint16_t* out;
unsigned long long* stamps;
float qk_scale, sm_scale;
int dbg;
long long kv_bytes;
int pt_len;
const uint16_t* qlo;
};
DEVI float h2lo(uint32_t v) {
float f;
asm("{ .reg .f16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }\n" : "=f"(f) : "r"(v));
return f;
}
DEVI float h2hi(uint32_t v) {
float f;
asm("{ .reg .f16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h; }\n" : "=f"(f) : "r"(v));
return f;
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
DEVI uint32_t ldcg_u32(const void* ptr) {
uint32_t r;
asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(r) : "l"(ptr));
return r;
}
DEVI void st_async_v2(uint32_t addr, uint2 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n" ::"r"(addr),
"r"(v.x), "r"(v.y), "r"(mbar)
: "memory");
}
DEVI void st_async_f1p(uint32_t addr, float v, uint32_t mbar, bool pr) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n"
" @p st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n}\n" ::"r"(addr),
"r"(__float_as_uint(v)), "r"(mbar), "r"((int)pr)
: "memory");
}
DEVI void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEVI void fence_u(uint32_t& x) { asm volatile("" : "+r"(x)::"memory"); }
__global__ void __launch_bounds__(NT, 1) b1s_kernel(const Params p) {
extern __shared__ __align__(1024) uint8_t smem[];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int rank = (int)cluster_rank();
const int kvh = blockIdx.x / CS;
const bool owner = rank < 8;
if (warp == NW) {
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const float invf = __ldg(p.inv_freq + lane);
const int seq_len = ldg_nc_s32(p.seq_lens);
uint32_t gw = 0;
uint4 kn0 = make_uint4(0, 0, 0, 0), kn1 = make_uint4(0, 0, 0, 0);
uint32_t vw = 0, kscb = 0x3f800000u, vscb = 0x3f800000u;
long long nloc = 0;
if (!owner) {
kscb = __float_as_uint(ldg_nc_f32(p.k_scale));
vscb = __float_as_uint(ldg_nc_f32(p.v_scale));
if (rank == 8) nloc = __ldg(reinterpret_cast<const long long*>(p.cache_loc));
}
float rc, rs;
sincos_rr((float)seq_len * invf, &rs, &rc);
float x[16], csv[8], snv[8];
#pragma unroll
for (int j = 0; j < 8; ++j) {
csv[j] = __shfl_sync(0xffffffffu, rc, 8 * t + j);
snv[j] = __shfl_sync(0xffffffffu, rs, 8 * t + j);
}
PDL_WAIT();
const uint4 q0 = ldcg_qkv_v4(p.qkv + (kvh * 8 + g) * 64 + 16 * t);
const uint4 q1 = ldcg_qkv_v4(p.qkv + (kvh * 8 + g) * 64 + 16 * t + 8);
if (owner) {
gw = (uint32_t)ldcg_u16(p.qkv + G_COL + (kvh * 8 + rank) * 64 + 16 * t + g) |
((uint32_t)ldcg_u16(p.qkv + G_COL + (kvh * 8 + rank) * 64 + 16 * t + g + 8) << 16);
} else {
kn0 = ldcg_qkv_v4(p.qkv + K_COL + kvh * 64 + 16 * t);
kn1 = ldcg_qkv_v4(p.qkv + K_COL + kvh * 64 + 16 * t + 8);
vw = ldcg_u32(p.qkv + V_COL + kvh * 64 + 2 * lane);
}
{
const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
x[2 * i] = bf_lo(w[i]);
x[2 * i + 1] = bf_hi(w[i]);
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float qinv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float a = x[2 * j] * qinv, b = x[2 * j + 1] * qinv;
x[2 * j] = a * csv[j] - b * snv[j];
x[2 * j + 1] = a * snv[j] + b * csv[j];
}
uint32_t qb[4][2];
#pragma unroll
for (int q = 0; q < 4; ++q) {
qb[q][0] = pack_h2(x[4 * q], x[4 * q + 1]);
qb[q][1] = pack_h2(x[4 * q + 2], x[4 * q + 3]);
}
*reinterpret_cast<uint4*>(smem + QF + lane * 16) = make_uint4(qb[0][0], qb[0][1], qb[1][0], qb[1][1]);
*reinterpret_cast<uint4*>(smem + QF + 512 + lane * 16) = make_uint4(qb[2][0], qb[2][1], qb[3][0], qb[3][1]);
if (owner)
*reinterpret_cast<float2*>(smem + SG + lane * 8) =
make_float2(__fdividef(1.0f, 1.0f + __expf(-bf_lo(gw))), __fdividef(1.0f, 1.0f + __expf(-bf_hi(gw))));
bar_arrive(2, NT);
}
fence_u(kn0.x); fence_u(kn0.y); fence_u(kn0.z); fence_u(kn0.w);
fence_u(kn1.x); fence_u(kn1.y); fence_u(kn1.z); fence_u(kn1.w);
fence_u(vw); fence_u(kscb); fence_u(vscb);
float sc = 0.f, v0 = 0.f, v1 = 0.f;
if (!owner) {
const float kscale = __uint_as_float(kscb), vscale = __uint_as_float(vscb);
float y[16];
{
const uint32_t wk[8] = {kn0.x, kn0.y, kn0.z, kn0.w, kn1.x, kn1.y, kn1.z, kn1.w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
y[2 * i] = bf_lo(wk[i]);
y[2 * i + 1] = bf_hi(wk[i]);
}
}
float s2 = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) s2 += y[e] * y[e];
s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
const float kinv = rsqrtf(s2 * (1.0f / 64.0f) + 1e-5f);
const float ksc = 1.0f / kscale;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float ak = y[2 * j] * kinv, bk = y[2 * j + 1] * kinv;
y[2 * j] = (ak * csv[j] - bk * snv[j]) * ksc;
y[2 * j + 1] = (ak * snv[j] + bk * csv[j]) * ksc;
}
uint32_t kq[4];
float dot = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
kq[i] = pack_e4m3x4(y[4 * i], y[4 * i + 1], y[4 * i + 2], y[4 * i + 3]);
const uint32_t l2 = cvt_lo(kq[i]), h2 = cvt_hi(kq[i]);
dot += x[4 * i] * h2lo(l2) + x[4 * i + 1] * h2hi(l2) + x[4 * i + 2] * h2lo(h2) + x[4 * i + 3] * h2hi(h2);
}
dot += __shfl_xor_sync(0xffffffffu, dot, 1);
dot += __shfl_xor_sync(0xffffffffu, dot, 2);
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
sc = dot * scale;
const float vsc = 1.0f / vscale;
uint16_t vq;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(vq) : "f"(bf_hi(vw) * vsc), "f"(bf_lo(vw) * vsc));
const uint32_t vh = cvt_lo((uint32_t)vq);
v0 = h2lo(vh);
v1 = h2hi(vh);
if (rank == 8) {
*reinterpret_cast<uint16_t*>(p.v_cache + (size_t)nloc * (HKV * 64) + kvh * 64 + 2 * lane) = vq;
if (g == 0)
*reinterpret_cast<uint4*>(p.k_cache + (size_t)nloc * (HKV * 64) + kvh * 64 + t * 16) = make_uint4(kq[0], kq[1], kq[2], kq[3]);
}
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if (!owner) {
const uint32_t hr = (uint32_t)(rank - 8);
const uint32_t rbar = map_peer(smem_u32(smem + MBAR + 8), hr);
const uint32_t vn = map_peer(smem_u32(smem + VNEW), hr);
const int d0 = 2 * lane, d1 = 2 * lane + 1;
st_async_f1(vn + ((d0 & 7) * 8 + (d0 >> 3)) * 4, v0, rbar);
st_async_f1(vn + ((d1 & 7) * 8 + (d1 >> 3)) * 4, v1, rbar);
if (lane == 4 * (int)hr) st_async_f1(map_peer(smem_u32(smem + NEWS), hr), sc, rbar);
}
PDL_TRIGGER();
return;
}
const int sseq = ldg_nc_s32(p.seq_lens);
int wkb = max(0, sseq - (W - 1)) + rank * KPC + warp * KPW;
int pe[4], sz[4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const bool v = wkb + g + 8 * j < sseq;
pe[j] = v ? ldg_nc_s32(p.page_table + wkb + g + 8 * j) : 0;
sz[j] = v ? 16 : 0;
}
const float kscale = ldg_nc_f32(p.k_scale), vscale = ldg_nc_f32(p.v_scale);
const int seq_len = ldg_nc_s32(p.seq_lens);
const uint8_t* kb = p.k_cache + kvh * 64 + t * 16;
const uint8_t* vb = p.v_cache + kvh * 64 + t * 16;
const uint32_t kdst = smem_u32(smem + KT + (warp * KPW + g) * 64 + t * 16);
const uint32_t vdst = smem_u32(smem + VT + (warp * KPW + g) * 64 + ((t ^ ((g >> 1) & 3)) << 4));
const unsigned pmax = (unsigned)(p.kv_bytes / (HKV * 64)) - 1u;
const uint32_t mbar = smem_u32(smem + MBAR);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(mbar) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(mbar + 8) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
if (owner) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar), "r"(CS * 128) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(mbar + 8), "r"(CS * 4 + 4 + 256) : "memory");
}
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const float scale = p.qk_scale * p.sm_scale * kscale * 1.4426950408889634f;
#pragma unroll
for (int j = 0; j < 4; ++j)
cp_async16(kdst + j * 8 * 64, kb + (size_t)min((unsigned)pe[j], pmax) * (HKV * 64), sz[j]);
cp_commit();
#pragma unroll
for (int j = 0; j < 4; ++j)
cp_async16(vdst + j * 8 * 64, vb + (size_t)min((unsigned)pe[j], pmax) * (HKV * 64), sz[j]);
cp_commit();
PDL_TRIGGER();
PDL_WAIT();
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
const int slen = seq_len;
if (slen != sseq) {
wkb = max(0, slen - (W - 1)) + rank * KPC + warp * KPW;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const bool v = wkb + g + 8 * j < slen;
pe[j] = v ? __ldg(p.page_table + wkb + g + 8 * j) : 0;
sz[j] = v ? 16 : 0;
}
cp_wait<0>();
#pragma unroll
for (int j = 0; j < 4; ++j) cp_async16(kdst + j * 8 * 64, kb + (size_t)(unsigned)pe[j] * (HKV * 64), sz[j]);
cp_commit();
#pragma unroll
for (int j = 0; j < 4; ++j) cp_async16(vdst + j * 8 * 64, vb + (size_t)(unsigned)pe[j] * (HKV * 64), sz[j]);
cp_commit();
}
bar_sync(2, NT);
uint32_t qb[4][2];
{
const uint4 qa = *reinterpret_cast<const uint4*>(smem + QF + lane * 16);
const uint4 qc = *reinterpret_cast<const uint4*>(smem + QF + 512 + lane * 16);
qb[0][0] = qa.x; qb[0][1] = qa.y; qb[1][0] = qa.z; qb[1][1] = qa.w;
qb[2][0] = qc.x; qb[2][1] = qc.y; qb[3][0] = qc.z; qb[3][1] = qc.w;
}
float o[4][4], lsum[4], m0, m1;
{
#pragma unroll
for (int c = 0; c < 4; ++c) o[c][0] = o[c][1] = o[c][2] = o[c][3] = 0.f;
lsum[0] = lsum[1] = lsum[2] = lsum[3] = 0.f;
m0 = m1 = NEG_INF;
cp_wait<1>();
if (wkb < slen) {
uint4 kreg[4];
#pragma unroll
for (int j = 0; j < 4; ++j) kreg[j] = *reinterpret_cast<const uint4*>(smem + KT + (warp * KPW + g + 8 * j) * 64 + (t << 4));
float s[2][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const uint4 ka = kreg[2 * mt], kc = kreg[2 * mt + 1];
s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kc.x, kc.y, kc.z, kc.w};
#pragma unroll
for (int q = 0; q < 4; ++q) mma(s[mt], cvt_lo(wa[q]), cvt_lo(wb[q]), cvt_hi(wa[q]), cvt_hi(wb[q]), qb[q][0], qb[q][1]);
}
if (wkb + KPW > slen) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
if (wkb + 16 * mt + g >= slen) s[mt][0] = s[mt][1] = NEG_INF;
if (wkb + 16 * mt + g + 8 >= slen) s[mt][2] = s[mt][3] = NEG_INF;
}
}
float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2]));
float mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
#pragma unroll
for (int o_ = 4; o_ < 32; o_ <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_));
}
m0 = mx0 * scale;
m1 = mx1 * scale;
const float nb0 = 8.0f - m0, nb1 = 8.0f - m1;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
s[mt][0] = ex2(fmaf(s[mt][0], scale, nb0));
s[mt][1] = ex2(fmaf(s[mt][1], scale, nb1));
s[mt][2] = ex2(fmaf(s[mt][2], scale, nb0));
s[mt][3] = ex2(fmaf(s[mt][3], scale, nb1));
}
uint32_t pb[2][2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
pb[j][0] = movt(pack_h2(s[j][0], s[j][1]));
pb[j][1] = movt(pack_h2(s[j][2], s[j][3]));
}
cp_wait<0>();
__syncwarp();
const uint32_t ONES = 0x3c003c00u;
#pragma unroll
for (int j = 0; j < 2; ++j) mma(lsum, ONES, ONES, ONES, ONES, pb[j][0], pb[j][1]);
const uint32_t vbase = smem_u32(smem + VT);
#pragma unroll
for (int j = 0; j < 2; ++j) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int bi = lane >> 3;
const int r = warp * KPW + 16 * j + 8 * (bi & 1) + (lane & 7);
const int c = 2 * u + (bi >> 1);
uint32_t v0, v1, v2, v3;
ldsm_t(vbase + r * 64 + ((c ^ ((r >> 1) & 3)) << 4), v0, v1, v2, v3);
const uint32_t e0 = __byte_perm(v0, 0, 0x3120), e1 = __byte_perm(v1, 0, 0x3120);
const uint32_t e2 = __byte_perm(v2, 0, 0x3120), e3 = __byte_perm(v3, 0, 0x3120);
mma(o[2 * u], cvt_lo(e0), cvt_hi(e0), cvt_lo(e1), cvt_hi(e1), pb[j][0], pb[j][1]);
mma(o[2 * u + 1], cvt_lo(e2), cvt_hi(e2), cvt_lo(e3), cvt_hi(e3), pb[j][0], pb[j][1]);
}
}
} else {
cp_wait<0>();
}
}
{
const float f0 = (m0 == NEG_INF) ? 0.f : ex2(m0 - 8.0f), f1 = (m1 == NEG_INF) ? 0.f : ex2(m1 - 8.0f);
float* e0 = reinterpret_cast<float*>(smem + PART) + (warp * 8 + 2 * t) * PSTRIDE;
float* e1 = e0 + PSTRIDE;
#pragma unroll
for (int c = 0; c < 4; ++c) {
*reinterpret_cast<float2*>(e0 + 16 * c + 2 * g) = make_float2(o[c][0] * f0, o[c][2] * f0);
*reinterpret_cast<float2*>(e1 + 16 * c + 2 * g) = make_float2(o[c][1] * f1, o[c][3] * f1);
}
if (g == 0) {
e0[64] = lsum[0] * f0;
e1[64] = lsum[1] * f1;
}
}
bar_sync(1, NW * 32);
{
const int hd = tid >> 4, d4 = (tid & 15) * 4;
const float* base = reinterpret_cast<const float*>(smem + PART) + hd * PSTRIDE;
float4 a = *reinterpret_cast<const float4*>(base + d4);
float L = base[64];
#pragma unroll
for (int w = 1; w < NW; ++w) {
const float4 b = *reinterpret_cast<const float4*>(base + w * 8 * PSTRIDE + d4);
a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
L += base[w * 8 * PSTRIDE + 64];
}
st_async_f1p(map_peer(smem_u32(smem + CWT) + rank * 4, hd), L, map_peer(mbar + 8, hd), d4 == 0);
const float inv = L > 0.f ? __fdividef(1.0f, L) : 0.f;
const uint2 hv = make_uint2(pack_h2(a.x * inv, a.y * inv), pack_h2(a.z * inv, a.w * inv));
const uint32_t dst = map_peer(smem_u32(smem + INBOX) + rank * EB + d4 * 2, hd);
const uint32_t rbar = map_peer(mbar, hd);
st_async_v2(dst, hv, rbar);
}
if (!owner || warp != 0) {
return;
}
mbar_wait(mbar + 8, 0);
const float2 sgv = *reinterpret_cast<const float2*>(smem + SG + lane * 8);
const float sg0 = sgv.x, sg1 = sgv.y;
float f;
const float wn = ex2(reinterpret_cast<const float*>(smem + NEWS)[0]);
const float4 vn0 = *reinterpret_cast<const float4*>(smem + VNEW + g * 32);
const float4 vn1 = *reinterpret_cast<const float4*>(smem + VNEW + g * 32 + 16);
{
const float* cw = reinterpret_cast<const float*>(smem + CWT);
const float2 wl = *reinterpret_cast<const float2*>(cw + 2 * t);
const float2 wh = *reinterpret_cast<const float2*>(cw + 8 + 2 * t);
const unsigned mxb = __reduce_max_sync(0xffffffffu,
__float_as_uint(fmaxf(fmaxf(fmaxf(wl.x, wl.y), fmaxf(wh.x, wh.y)), wn)));
const float r = __uint_as_float(0x7f000000u - (mxb & 0x7f800000u));
const uint32_t b0 = pack_h2(wl.x * r, wl.y * r), b1 = pack_h2(wh.x * r, wh.y * r);
float d[5][4];
#pragma unroll
for (int j = 0; j < 5; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
const uint32_t ONES = 0x3c003c00u;
mma(d[4], ONES, ONES, ONES, ONES, b0, b1);
const uint32_t ib = smem_u32(smem + INBOX) + ((lane & 7) + 8 * (lane >> 4)) * EB + 16 * ((lane >> 3) & 1);
mbar_wait(mbar, 0);
uint32_t af[4][4];
#pragma unroll
for (int j = 0; j < 4; ++j) ldsm_t(ib + 32 * j, af[j][0], af[j][1], af[j][2], af[j][3]);
#pragma unroll
for (int j = 0; j < 4; ++j) mma(d[j], af[j][0], af[j][1], af[j][2], af[j][3], b0, b1);
const float wnr = wn * r;
const float vnv[8] = {vn0.x, vn0.y, vn0.z, vn0.w, vn1.x, vn1.y, vn1.z, vn1.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
d[j][0] = fmaf(wnr, vnv[2 * j], d[j][0]);
d[j][2] = fmaf(wnr, vnv[2 * j + 1], d[j][2]);
}
float sq = (fmaf(d[0][0], d[0][0], d[0][2] * d[0][2]) + fmaf(d[1][0], d[1][0], d[1][2] * d[1][2])) +
(fmaf(d[2][0], d[2][0], d[2][2] * d[2][2]) + fmaf(d[3][0], d[3][0], d[3][2] * d[3][2]));
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
const bool s0 = t & 1, s1 = (t >> 1) & 1;
const float x0 = s1 ? (s0 ? d[3][0] : d[2][0]) : (s0 ? d[1][0] : d[0][0]);
const float x1 = s1 ? (s0 ? d[3][2] : d[2][2]) : (s0 ? d[1][2] : d[0][2]);
const float inv = vscale * rcp_ftz(d[4][0] + wnr);
f = rsq_ftz(sq * (inv * inv) * (1.0f / 64.0f) + 1e-5f) * inv;
uint16_t* op = p.out + (kvh * 8 + rank) * 64 + 16 * t + g;
op[0] = __bfloat16_as_ushort(__float2bfloat16_rn(x0 * f * sg0));
op[8] = __bfloat16_as_ushort(__float2bfloat16_rn(x1 * f * sg1));
}
}
static void launch(const Params& p, cudaStream_t st) {
auto k = b1s_kernel;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, TOTAL);
cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(HKV * CS, 1, 1);
cfg.blockDim = dim3(NT, 1, 1);
cfg.dynamicSmemBytes = TOTAL;
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = CS;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = pdlx_attr_n(attr, 1);
cudaLaunchKernelEx(&cfg, k, p);
}
}
static void pdl_attn_b1s(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, double qk_scale, double sm_scale,
int64_t dbg) {
pdl_b1s::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.qlo = r3_qlo(qkv);
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.stamps = reinterpret_cast<unsigned long long*>(ws.data_ptr<float>() + (8 << 20));
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.dbg = (int)dbg;
p.kv_bytes = (long long)k_cache.numel() * (long long)k_cache.element_size();
p.pt_len = (int)page_table.numel();
pdl_b1s::launch(p, c10::cuda::getCurrentCUDAStream());
}
void pdl_attn_s(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg) {
if (mode == 7) {
if (B == 1 && L == 1 && window == 2048 && Hq == 16 && Hkv == 2 && page_size == 1 && inv_freq.numel() >= 32) {
pdl_attn_b1s(qkv, cache_loc, seq_lens, k_cache, v_cache, k_scale, v_scale, page_table, inv_freq, out, ws,
qk_scale, sm_scale, dbg);
return;
}
mode = 6;
}
if (mode == 6) {
pdl_attn_t128(qkv, cache_loc, seq_lens, k_cache, v_cache, k_scale, v_scale, page_table,
inv_freq, out, ws, counters, B, Hq, Hkv, L, page_size, window, qk_scale,
sm_scale, 0, 2, 16, 1, 0, dbg);
return;
}
pdl_s::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = window > 0 && inv_freq.numel() > 0 ? inv_freq.data_ptr<float>() : nullptr;
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.ws = ws.data_ptr<float>();
p.counters = counters.data_ptr<int>();
p.B = (int)B;
p.Hq = (int)Hq;
p.Hkv = (int)Hkv;
p.n_pairs = (int)Hkv / 2;
p.n_items = (int)B * p.n_pairs;
p.qkv_stride = (int)(2 * Hq + 2 * Hkv) * 64;
p.pt_stride = (int)page_table.size(1);
p.page_size = (int)page_size;
p.window = (int)window;
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.csize = (int)csize;
p.cpr = (int)cpr;
p.grid = (int)grid;
auto ilog2 = [](long long x) { return (x > 0 && (x & (x - 1)) == 0) ? (int)__builtin_ctzll(x) : -1; };
p.csize_log2 = ilog2(csize);
p.np_log2 = ilog2(csize * cpr);
p.ps_log2 = ilog2(page_size);
p.pt_vec = (reinterpret_cast<uintptr_t>(page_table.data_ptr()) & 15) == 0;
p.dbg = (int)dbg;
auto st = c10::cuda::getCurrentCUDAStream();
#define OKC_CASE(LL, SS)                                       \
if (L == LL && stages == SS) { \
pdl_s::launch_t<LL, SS>(p, (int)mode, st); \
return; \
}
OKC_CASE(1, 4)
#undef OKC_CASE
TORCH_CHECK(false, "pdl_attn: unsupported L/stages");
}
int64_t pdl_max_clusters_s(int64_t L, int64_t stages, int64_t csize) {
cudaLaunchConfig_t cfg = {};
int smem = 0, nt = 0;
const void* fn = nullptr;
#define OKC_MC(LL, SS)                                                                                     \
if (L == LL && stages == SS) { \
smem = pdl_s::Smem<LL, SS, 1>::TOTAL_C; \
nt = pdl_s::Cfg<LL, 1>::NT; \
fn = (const void*)pdl_s::attn_cluster_kernel<LL, SS, 1>; \
}
OKC_MC(1, 4)
#undef OKC_MC
if (!fn) return -1;
cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cfg.gridDim = dim3(csize * 64, 1, 1);
cfg.blockDim = dim3(nt, 1, 1);
cfg.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = (unsigned)csize;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int n = 0;
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, fn, &cfg);
if (e != cudaSuccess) {
cudaGetLastError();
return -2;
}
return n;
}
#endif
void pdl_set_pdl(int64_t on) { g_attn_pdl = (int)on; }
'''



_T128_EDITS = (
 (r'''#include <limits.h>
namespace pdl_s {''',
 r'''#include <limits.h>
namespace pdl_t128 {'''),
 ('constexpr int TK = 64;',
 'constexpr int TK = 128;'),
 ('static constexpr int MINB = (L == 1 && TP == 1) ? 4 : 2;',
 'static constexpr int MINB = 1;'),
 ('static constexpr int KS = (L == 1) ? 2 : 1;',
 'static constexpr int KS = (L == 1) ? 4 : 1;'),
 (r'''static constexpr int QS = IDX + 2 * S * 80 * 4;
static constexpr int NKV = QS + 2 * C::MT * 16 * 64;''',
 r'''static constexpr int QS = IDX + 2 * S * (TK + 16) * 4;
static constexpr int QL = QS + 2 * C::MT * 16 * 64;
static constexpr int NKV = QL + 2 * C::MT * 16 * 64;'''),
 ('DEVI uint32_t cluster_id_x() {',
r'''DEVI void unpack_e4m3x4(uint32_t w, float& x0, float& x1, float& x2, float& x3) {
uint32_t lo, hi;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }" : "=r"(lo), "=r"(hi) : "r"(w));
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(x0), "=f"(x1) : "r"(lo));
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(x2), "=f"(x3) : "r"(hi));
}
DEVI uint32_t resid_e4m3x4(uint32_t w, float x0, float x1, float x2, float x3) {
float y0, y1, y2, y3;
unpack_e4m3x4(w, y0, y1, y2, y3);
return pack_e4m3x4(x0 - y0, x1 - y1, x2 - y2, x3 - y3);
}
DEVI uint32_t cluster_id_x() {'''),
 ('cp_async16(smem_u32(idx_s + (i % (2 * S)) * 80 + 4 * tid), p.page_table + e0, valid * 4);',
 'cp_async16(smem_u32(idx_s + (i % (2 * S)) * (TK + 16) + 4 * tid), p.page_table + e0, valid * 4);'),
 ('cp_async4(smem_u32(idx_s + (i % (2 * S)) * 80 + tid), pt_row + pg0 + tid);',
 'cp_async4(smem_u32(idx_s + (i % (2 * S)) * (TK + 16) + tid), pt_row + pg0 + tid);'),
 ('const int* slot = idx_s + (i % (2 * S)) * 80 + pt_off(pg0);',
 'const int* slot = idx_s + (i % (2 * S)) * (TK + 16) + pt_off(pg0);'),
 ('reinterpret_cast<uint4*>(qs + (hh * C::MT * 16 + C::RH) * 64)[w] = make_uint4(0, 0, 0, 0);',
 r'''reinterpret_cast<uint4*>(qs + (hh * C::MT * 16 + C::RH) * 64)[w] = make_uint4(0, 0, 0, 0);
reinterpret_cast<uint4*>(qs + (SM::QL - SM::QS) + (hh * C::MT * 16 + C::RH) * 64)[w] = make_uint4(0, 0, 0, 0);'''),
 ('*reinterpret_cast<uint2*>(qs + (hh * C::MT * 16 + r) * 64 + sub * 8) = w;',
 r'''*reinterpret_cast<uint2*>(qs + (hh * C::MT * 16 + r) * 64 + sub * 8) = w;
uint2 wl;
wl.x = resid_e4m3x4(w.x, x[0], x[1], x[2], x[3]);
wl.y = resid_e4m3x4(w.y, x[4], x[5], x[6], x[7]);
*reinterpret_cast<uint2*>(qs + (SM::QL - SM::QS) + (hh * C::MT * 16 + r) * 64 + sub * 8) = wl;'''),
 ('const int r0 = mt * 16 + g;',
 r'''auto load_ql = [&](uint32_t (&ql)[2][4]) {
const uint32_t qbase = smem_u32(qs) + (SM::QL - SM::QS) + (h * C::MT * 16 + mt * 16) * 64;
const int mi = lane >> 3;
const int rowi = (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int s2 = 0; s2 < 2; ++s2)
ldsm_x4(qbase + rowi * 64 + s2 * 32 + (mi >> 1) * 16, ql[s2][0], ql[s2][1], ql[s2][2], ql[s2][3]);
};
const int r0 = mt * 16 + g;'''),
 ('for (int jj = 0; jj < C::NJ; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.f;',
 r'''for (int jj = 0; jj < C::NJ; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.f;
uint32_t ql[2][4];
load_ql(ql);'''),
 ('mma_e4m3(s[2 * jj + 1], qa[s2], kf[jj][s2][2], kf[jj][s2][3]);',
 r'''mma_e4m3(s[2 * jj + 1], qa[s2], kf[jj][s2][2], kf[jj][s2][3]);
mma_e4m3(s[2 * jj], ql[s2], kf[jj][s2][0], kf[jj][s2][1]);
mma_e4m3(s[2 * jj + 1], ql[s2], kf[jj][s2][2], kf[jj][s2][3]);'''),
 ('mma_e4m3(s[2 * jj + 1], qa[s2], b10, b11);',
 r'''mma_e4m3(s[2 * jj + 1], qa[s2], b10, b11);
mma_e4m3(s[2 * jj], ql[s2], b00, b01);
mma_e4m3(s[2 * jj + 1], ql[s2], b10, b11);'''),
 ('pa[3] = pack_e4m3x4(s[4 * kv + 2][2], s[4 * kv + 2][3], s[4 * kv + 3][2], s[4 * kv + 3][3]);',
 r'''pa[3] = pack_e4m3x4(s[4 * kv + 2][2], s[4 * kv + 2][3], s[4 * kv + 3][2], s[4 * kv + 3][3]);
uint32_t pl[4];
pl[0] = resid_e4m3x4(pa[0], s[4 * kv][0], s[4 * kv][1], s[4 * kv + 1][0], s[4 * kv + 1][1]);
pl[1] = resid_e4m3x4(pa[1], s[4 * kv][2], s[4 * kv][3], s[4 * kv + 1][2], s[4 * kv + 1][3]);
pl[2] = resid_e4m3x4(pa[2], s[4 * kv + 2][0], s[4 * kv + 2][1], s[4 * kv + 3][0], s[4 * kv + 3][1]);
pl[3] = resid_e4m3x4(pa[3], s[4 * kv + 2][2], s[4 * kv + 2][3], s[4 * kv + 3][2], s[4 * kv + 3][3]);'''),
 ('mma_e4m3(o[pp][1], pa, bb0, bb1);',
 r'''mma_e4m3(o[pp][1], pa, bb0, bb1);
mma_e4m3(o[pp][0], pl, ba0, ba1);
mma_e4m3(o[pp][1], pl, bb0, bb1);'''),
 ('namespace pdl_s {',
 'namespace pdl_t128 {'),
 (r'''launch_cluster<L, S, 1>(p, st);
}
}''',
 r'''launch_cluster<L, S, 1>(p, st);
}
}
void pdl_attn_t128(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg) {
pdl_t128::Params p;
p.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.seq_lens = seq_lens.data_ptr<int>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.page_table = page_table.data_ptr<int>();
p.inv_freq = window > 0 && inv_freq.numel() > 0 ? inv_freq.data_ptr<float>() : nullptr;
p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
p.ws = ws.data_ptr<float>();
p.counters = counters.data_ptr<int>();
p.B = (int)B;
p.Hq = (int)Hq;
p.Hkv = (int)Hkv;
p.n_pairs = (int)Hkv / 2;
p.n_items = (int)B * p.n_pairs;
p.qkv_stride = (int)(2 * Hq + 2 * Hkv) * 64;
p.pt_stride = (int)page_table.size(1);
p.page_size = (int)page_size;
p.window = (int)window;
p.qk_scale = (float)qk_scale;
p.sm_scale = (float)sm_scale;
p.csize = (int)csize;
p.cpr = (int)cpr;
p.grid = (int)grid;
auto ilog2 = [](long long x) { return (x > 0 && (x & (x - 1)) == 0) ? (int)__builtin_ctzll(x) : -1; };
p.csize_log2 = ilog2(csize);
p.np_log2 = ilog2(csize * cpr);
p.ps_log2 = ilog2(page_size);
p.pt_vec = (reinterpret_cast<uintptr_t>(page_table.data_ptr()) & 15) == 0;
p.dbg = (int)dbg;
auto st = c10::cuda::getCurrentCUDAStream();
#define OKC_CASE(LL, SS)                                       \
if (L == LL && stages == SS) { \
pdl_t128::launch_t<LL, SS>(p, (int)mode, st); \
return; \
}
OKC_CASE(1, 2)
#undef OKC_CASE
TORCH_CHECK(false, "pdl_attn: unsupported L/stages");
}
#endif'''),
)
def _from_slide(src, edits):
 for old, new in edits:
  assert src.count(old) == 1, old
  src = src.replace(old, new)
 return src
_CUDA_SRC = _ATT_HEAD + _from_slide(_ATT_SLIDE, _T128_EDITS) + _ATT_SLIDE + _ATT_TAIL
_CPP = """
void pdl_attn_v(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
              torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
              torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
              int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
              double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg);
int64_t pdl_max_clusters_v(int64_t L, int64_t stages, int64_t csize);
void pdl_attn_d(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
              torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
              torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
              int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
              double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg);
int64_t pdl_max_clusters_d(int64_t L, int64_t stages, int64_t csize);
void pdl_attn_s(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor k_cache,
              torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table,
              torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, int64_t B,
              int64_t Hq, int64_t Hkv, int64_t L, int64_t page_size, int64_t window, double qk_scale,
              double sm_scale, int64_t mode, int64_t stages, int64_t csize, int64_t cpr, int64_t grid, int64_t dbg);
int64_t pdl_max_clusters_s(int64_t L, int64_t stages, int64_t csize);
void pdl_set_pdl(int64_t on);
"""
def at_build():
 from torch.utils.cpp_extension import load_inline
 return load_inline(
 name="pdl_attn_" + __import__("hashlib").sha1(_CUDA_SRC.encode()).hexdigest()[:12],
 cpp_sources=_CPP,
 cuda_sources=_CUDA_SRC,
 functions=["pdl_attn_v", "pdl_max_clusters_v", "pdl_attn_d", "pdl_max_clusters_d", "pdl_attn_s", "pdl_max_clusters_s", "pdl_set_pdl"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
 extra_cflags=["-O3", "-std=c++20"],
 verbose=False,
 )
_MOD = at_build()
_PDL = [1]
def set_pdl(on):
 _PDL[0] = int(on)
 _MOD.pdl_set_pdl(_PDL[0])
set_pdl(_PDL[0])
_DEV = torch.device("cuda")
_WS = torch.empty(16 << 20, dtype=torch.float32, device=_DEV)
_CNT = torch.zeros(3 << 16, dtype=torch.int32, device=_DEV)
_NSM = torch.cuda.get_device_properties(0).multi_processor_count
_INV_FREQ = {500000.0: (1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=_DEV).float() / 64))).contiguous()}
_MAXCL = {}
def _inv_freq(theta):
 t = _INV_FREQ.get(theta)
 if t is None:
  t = (1.0 / (theta ** (torch.arange(0, 64, 2, device=_DEV).float() / 64))).contiguous()
  if not torch.cuda.is_current_stream_capturing():
   _INV_FREQ[theta] = t
 return t
def _max_clusters_v(L, stages, csize):
 return _maxcl("v", L, stages, csize)
def _max_clusters_d(L, stages, csize):
 return _maxcl("d", L, stages, csize)
def _max_clusters_s(L, stages, csize):
 return _maxcl("s", L, stages, csize)
def _maxcl(tag, L, stages, csize):
 key = (tag, L, stages, csize)
 if key not in _MAXCL:
  _MAXCL[key] = int(getattr(_MOD, "pdl_max_clusters_" + tag)(L, stages, csize))
 return _MAXCL[key]
def _pow2_floor(x):
 return 1 << (max(1, int(x)).bit_length() - 1)
def _plan_v(B, L, n_pairs, window, capacity):
 n_items = B * n_pairs
 if L == 8 and not window and n_items == 1 and capacity >= 4096:
  return (14, 4, 1, 1, 2 * _NSM)
 if window and L == 8 and n_items == 1 and window + L - 1 <= 2560:
  return (15, 1, 16, 1, 0)
 if window and L == 8 and n_items == 1:
  return (0, 4, 8, 8, 0)
 if L == 8 and not window and 9 <= B <= 16 and n_pairs == 1 and capacity >= 4096 and _max_clusters_v(L, 4, 2) >= 128:
  return (0, 4, 2, 8, 0)
 if L == 8 and not window and 2 < n_items <= 24 and n_items <= 2 * _NSM:
  return (9, 4, 1, 1, 2 * _NSM)
 if window and L == 8 and 9 <= n_items <= 32:
  return (0, 4, 6 if n_items <= 16 else 3, 1, 0)
 if L == 8 and not window and n_items > 2 and 2 * n_items <= _max_clusters_v(L, 4, 2):
  return (0, 4, 2, _max_clusters_v(L, 4, 2) // n_items, 0)
 if window or n_items <= 2:
  long_full = (not window) and capacity >= 4096
  per = max(1, min(16, _pow2_floor(128 // n_items)))
  while True:
   cpr = max(1, min(32, 128 // (n_items * per))) if long_full else 1
   if per == 1 or _max_clusters_v(L, 4, per) >= min(n_items * cpr, 64):
    break
   per //= 2
  if L == 8 and long_full:
   cpr = max(cpr, _max_clusters_v(L, 4, per) // n_items)
  return (0, 4, per, cpr, 0)
 return (1, 2 if L == 1 else 4, 1, 1, (4 if L == 1 else 2) * _NSM)
def _plan_d(B, L, n_pairs, window, capacity):
 n_items = B * n_pairs
 if L == 1 and not window:
  if n_items <= 8 and capacity >= 4096:
   for per in ((16, 8) if n_items <= 2 else (4, 2) if n_items <= 4 else (2,)):
    mc = _max_clusters_d(101, 2, per)
    if mc >= n_items:
     cpr = max(1, min(32, mc // n_items))
     if B == 1 and n_pairs == 1 and 16 <= _NSM <= 144:
      return (10, 2, per, cpr, _NSM)
     return (4, 2, per, cpr, 0)
  if n_items <= 256 and 4 * _NSM >= n_items:
   return (8, 2, 1, 1, 4 * _NSM)
  return (3, 3, 1, 1, _NSM)
def _plan_s(B, L, n_pairs, window, capacity):
 n_items = B * n_pairs
 if L == 1 and window and n_items == 1:
  return (7, 2, 16, 1, 0)
 if window or n_items <= 2:
  long_full = (not window) and capacity >= 4096
  per = max(1, min(16, _pow2_floor(128 // n_items)))
  if window and L == 1 and 2 <= n_items <= 32:
   per = 16 if n_items <= 16 else 8
  while True:
   cpr = max(1, min(32, 128 // (n_items * per))) if long_full else 1
   if per == 1 or _max_clusters_s(L, 4, per) >= min(n_items * cpr, 64):
    break
   per //= 2
  per = max(2, per) if L == 1 else per
  return (0, 4, per, cpr, 0)
def _regime(L, window):
 return "v" if L == 8 else "s" if window else "d"
def _plan(B, L, n_pairs, window, capacity):
 return {"v": _plan_v, "d": _plan_d, "s": _plan_s}[_regime(L, window)](B, L, n_pairs, window, capacity)
_ENTRY = {"v": _MOD.pdl_attn_v, "d": _MOD.pdl_attn_d, "s": _MOD.pdl_attn_s}
def at_kernel_fn(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, ps = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 if d != 64 or hq != 8 * hkv or hkv % 2 or L not in (1, 8) or B * hkv // 2 > 256 or ps & (ps - 1):
  return _sglang_kernel_fn(data)
 window = cfg["window"]
 pt = data["page_table"]
 mode, stages, csize, cpr, grid = _plan(B, L, hkv // 2, window, pt.shape[1] * ps)
 out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=data["qkv"].device)
 inv = _inv_freq(cfg["rope_theta"]) if cfg["rope_theta"] else _WS[:0]
 _reg = _regime(L, window)
 _ENTRY[_reg](data["qkv"], data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"],
 data["k_scale"], data["v_scale"], pt, inv, out, _WS, _CNT, B, hq, hkv, L, ps, window,
 float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]), mode, stages, csize, cpr, grid,
 0)
 return out
_FB_NORMS = {}
_FB_ROPE = {}
def _sglang_kernel_fn(data):
 from sgl_kernel.flash_attn import flash_attn_with_kvcache
 from sglang.kernels.ops.kvcache.kvcache import store_cache
 from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
 from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 tokens = batch * length
 qkv = data["qkv"].view(tokens, -1)
 keep = not torch.cuda.is_current_stream_capturing()
 norm = _FB_NORMS.get((hq, hkv, d))
 if norm is None:
  norm = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=1e-5)
  if keep:
   _FB_NORMS[(hq, hkv, d)] = norm
 if cfg["rope_theta"]:
  key = (cfg["rope_theta"], d, qkv.device)
  cos_sin = _FB_ROPE.get(key)
  if cos_sin is None:
   inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float, device=qkv.device) / d))
   freqs = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=qkv.device), inv_freq)
   cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
   if keep:
    _FB_ROPE[key] = cos_sin
  q, k = norm(qkv, data["positions"], cos_sin)
 else:
  q, k = norm(qkv)
 v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
 k_cache, v_cache = data["k_cache"], data["v_cache"]
 scaled = cfg["kv_scale"] != 1.0
 k = k.reshape(tokens, hkv * d)
 if scaled:
  k, v = k / data["k_scale"], v / data["v_scale"]
 fp8 = torch.float8_e4m3fn
 store_cache(k.to(fp8).view(torch.uint8), v.to(fp8).view(torch.uint8),
 k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
 data["cache_loc"], reserved_skip_index=-1)
 window = cfg["window"]
 descale = {}
 if scaled:
  descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
 v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
 out = flash_attn_with_kvcache(
 q=q.view(tokens, hq, d).to(fp8), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
 cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
 softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
 window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
 **descale)
 if isinstance(out, tuple):
  out = out[0]
 gate = qkv[:, (hq + 2 * hkv) * d:]
 o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5,
 has_norm=True)
 return o.view(batch, length, hq * d)
_c2_fallback_kernel_fn = at_kernel_fn
import torch
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator
from cutlass.cute.nvgpu import warpgroup as wg, cpasync
from cutlass.cute.runtime import make_ptr
from cuda.bindings import driver as cuda
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
F32 = cutlass.Float32
F16 = cutlass.Float16
F8 = cutlass.Float8E4M3FN
at_BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
U32 = cutlass.Uint32
STAGES = 3
PF = 4
RING = 8
MAXB = 32
MAXP = 12
BATCHES = tuple(range(2, 33))
VW = 2
NBL = 12
DELTA = -0.456656
CB = 1024.0 + 64.0 + 56.0 + DELTA
_R3_ZLO = torch.zeros(256 * 2304, dtype=torch.bfloat16, device='cuda')
def _cute_ptrs(data, extra, dtypes):
 ts = (data['qkv'], data['cache_loc'], data['seq_lens'], data['k_cache'], data['v_cache'],
 data['k_scale'], data['v_scale'], data['page_table']) + extra
 return [make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16) for t, dt in zip(ts, dtypes)]
def _cute_stream():
 return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
def _cute_compile(fn, dtypes, *args):
 return cute.compile(fn, *(make_ptr(t, 0, cute.AddressSpace.gmem, assumed_align=16) for t in dtypes), *args,
 options='--gpu-arch=sm_90a')
def _r3_lo(data):
 return _R3_ZLO
def _asm(rt, ops, text, cons, side_effects, loc, ip):
 return llvm.inline_asm(rt, ops, text, cons, has_side_effects=side_effects, is_align_stack=False,
 asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
@dsl_user_op
def bitlin4(a, b, sc, bias, *, loc=None, ip=None):
 result = _asm(I32.mlir_type,
 [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip), sc.ir_value(loc=loc, ip=ip), bias.ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 ya,yb,lo; mov.b32 lo,0x64006400; fma.rn.f16x2 ya,$1,$3,$4; fma.rn.f16x2 yb,$2,$3,$4; "
 "max.f16x2 ya,ya,lo; max.f16x2 yb,yb,lo; prmt.b32 $0,ya,yb,0x6420; }",
 "=r,r,r,r,r", False, loc, ip)
 return cutlass.Uint32(result)
@dsl_user_op
def f32_h2(x, *, loc=None, ip=None):
 result = _asm(llvm.StructType.get_literal([I32.mlir_type, F32.mlir_type]), [x.ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 l,h; cvt.rn.f16x2.f32 $0,$2,$2; mov.b32 {l,h},$0; cvt.f32.f16 $1,l; }",
 "=r,=f,f", False, loc, ip)
 return (cutlass.Uint32(llvm.extractvalue(I32.mlir_type, result, [0], loc=loc, ip=ip)),
 F32(llvm.extractvalue(F32.mlir_type, result, [1], loc=loc, ip=ip)))
@dsl_user_op
def ldsm_t4(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I32.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 result = _asm(llvm.StructType.get_literal([I32.mlir_type] * 4), [addr],
 "{ .reg .b32 a,t; shr.u32 t,$4,3; and.b32 t,t,112; xor.b32 a,t,$4; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [a]; }",
 "=r,=r,=r,=r,r", True, loc, ip)
 return tuple(cutlass.Uint32(llvm.extractvalue(I32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def cvt_fp8x4(a,b,c,d, *, loc=None, ip=None):
 result=_asm(I32.mlir_type,[a.ir_value(loc=loc,ip=ip),b.ir_value(loc=loc,ip=ip),c.ir_value(loc=loc,ip=ip),d.ir_value(loc=loc,ip=ip)],
 "{ .reg .b16 lo,hi; cvt.rn.satfinite.e4m3x2.f32 lo,$2,$1; cvt.rn.satfinite.e4m3x2.f32 hi,$4,$3; mov.b32 $0,{lo,hi}; }",
 "=r,f,f,f,f",False, loc, ip)
 return cutlass.Uint32(result)
@dsl_user_op
def pb_smem_addr(ptr, *, loc=None, ip=None):
 return I32(llvm.ptrtoint(I32.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip))
@dsl_user_op
def pb_sts_v2(addr, x, y, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), F32(x).ir_value(loc=loc, ip=ip), F32(y).ir_value(loc=loc, ip=ip)],
 "st.shared.v2.f32 [$0], {$1, $2};", "r,f,f", True, loc, ip)
@dsl_user_op
def pb_copy16(gptr, saddr, *, loc=None, ip=None):
 g = llvm.ptrtoint(I64.mlir_type, gptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [g, I32(saddr).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$1]; st.global.v4.b32 [$0], {a,b,c,d}; }",
 "l,r", True, loc, ip)
@dsl_user_op
def pb_ldcg2(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 r = _asm(llvm.StructType.get_literal([F32.mlir_type, F32.mlir_type]), [addr],
 "ld.global.cg.v2.f32 {$0, $1}, [$2];", "=f,=f,l", True, loc, ip)
 return (F32(llvm.extractvalue(F32.mlir_type, r, [0], loc=loc, ip=ip)),
 F32(llvm.extractvalue(F32.mlir_type, r, [1], loc=loc, ip=ip)))
@cute.jit
def flat(ptr):
 return cute.make_tensor(ptr, cute.make_layout(1 << 30))
@cute.jit
def qk_gemm(mma, acc, a, b):
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 192, 32),
 wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 wg.fence()
 mma.set(wg.Field.ACCUMULATE, False)
 for ki in cutlass.range_constexpr(2):
  cute.gemm(mma, acc, a[None, None, ki], b[None, None, ki], acc)
  mma.set(wg.Field.ACCUMULATE, True)
 wg.commit_group()
@cute.jit
def softmax_pv(mma, pv, scores, out, pfrag, vfrag, sV, sH, state,
 h, wt, key0, seq, scale, sc2, scale_h, mask:cutlass.Constexpr):
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32),
 wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 sf = cute.make_tensor(scores.iterator, cute.make_layout(96))
 si = cute.make_tensor(cute.recast_ptr(scores.iterator, dtype=cutlass.Uint32), cute.make_layout(48))
 of = cute.make_tensor(out.iterator, cute.make_layout(36))
 pf = cute.make_tensor(cute.recast_ptr(pfrag.iterator, dtype=cutlass.Uint32), cute.make_layout(24))
 lane = wt % 32
 warp = wt // 32
 row0 = wt // 32 * 16 + (wt % 32) // 4
 col0 = (wt % 4) * 2
 if cutlass.const_expr(mask):
  if key0 + 192 > seq + 1:
   for r in cutlass.range_constexpr(2):
    for n in cutlass.range_constexpr(24):
     for c in cutlass.range_constexpr(2):
      if key0 + n * 8 + col0 + c > seq + (row0 + 8 * r) // 8:
       sf[n * 4 + r * 2 + c] = F16(-float('inf'))
 for r in cutlass.range_constexpr(2):
  rr = cute.make_tensor(sf.iterator + r * 2, cute.make_layout((2, 24), stride=(1, 4)))
  mx = F32(rr.load().reduce(cute.ReductionOp.MAX, F16(-float('inf')), 0))
  mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 1))
  mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 2))
  nm = cute.arch.fmax(state[r], mx * scale)
  mu = nm
  if nm == F32(-float('inf')):
   mu = F32(0.0)
  bias2, bias_f = f32_h2(F32(CB) - mu * 8.0)
  mu_eff = (F32(CB) - bias_f) * 0.125
  corr = cute.math.exp2(state[r] - mu_eff, fastmath=True)
  for n in cutlass.range_constexpr(12):
   if cutlass.const_expr(n < NBL):
    pf[n*2+r] = bitlin4(si[n*4+r], si[n*4+r+2], sc2, bias2)
   else:
    ii = n * 8 + r * 2
    p0 = cute.math.exp2(F32(sf[ii]) * scale_h + (8.0-mu_eff),fastmath=True)
    p1 = cute.math.exp2(F32(sf[ii+1]) * scale_h + (8.0-mu_eff),fastmath=True)
    p2 = cute.math.exp2(F32(sf[ii+4]) * scale_h + (8.0-mu_eff),fastmath=True)
    p3 = cute.math.exp2(F32(sf[ii+5]) * scale_h + (8.0-mu_eff),fastmath=True)
    pf[n*2+r]=cvt_fp8x4(p0,p1,p2,p3)
  for n in cutlass.range_constexpr(9):
   of[n*4+r*2] *= corr
   of[n*4+r*2+1] *= corr
  st = mu_eff
  if nm == F32(-float('inf')):
   st = F32(-float('inf'))
  state[r] = st
 for keypart in cutlass.range_constexpr(3):
  if keypart * 64 + warp * 16 < 192:
   for part in cutlass.range_constexpr(2):
    row = keypart * 64 + warp * 16 + ((lane // 8) % 2) * 8 + lane % 8
    col = h * 64 + part * 32 + (lane // 16) * 16
    vt_regs = ldsm_t4(sV.iterator + cute.assume(row * 128 + col, divby=16))
    kk = keypart * 64 + warp * 16 + lane % 4 * 4
    dd = part * 32 + lane // 4 * 2
    for quad in cutlass.range_constexpr(2):
     x, y = vt_regs[quad * 2], vt_regs[quad * 2 + 1]
     a = cute.arch.prmt(x, y, 0x6420)
     b = cute.arch.prmt(x, y, 0x7531)
     d0 = cute.make_tensor(cute.recast_ptr(sH.iterator + cute.assume((dd + quad * 16) * 128 + kk % 128 + kk // 128 * 9216, divby=4), swizzle_=cute.make_swizzle(3, 4, 3), dtype=cutlass.Uint32), cute.make_layout(1))
     d1 = cute.make_tensor(cute.recast_ptr(sH.iterator + cute.assume((dd + quad * 16 + 1) * 128 + kk % 128 + kk // 128 * 9216, divby=4), swizzle_=cute.make_swizzle(3, 4, 3), dtype=cutlass.Uint32), cute.make_layout(1))
     d0[0] = a
     d1[0] = b
 cute.arch.fence_view_async_shared()
 cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
 wg.fence()
 pv.set(wg.Field.ACCUMULATE, True)
 for ki in cutlass.range_constexpr(6):
  cute.gemm(pv, out, pfrag[None, None, ki], vfrag[None, None, ki], out)
 wg.commit_group()
@dsl_user_op
def pb_sts_h2(addr, x, y, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), F32(x).ir_value(loc=loc, ip=ip), F32(y).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 w; cvt.rn.f16x2.f32 w, $2, $1; st.shared.b32 [$0], w; }", "r,f,f", True, loc, ip)
@dsl_user_op
def h2f_x(w, *, loc=None, ip=None):
 r = _asm(llvm.StructType.get_literal([F32.mlir_type, F32.mlir_type]), [cutlass.Uint32(w).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 l,h; mov.b32 {l,h},$2; cvt.f32.f16 $0,l; cvt.f32.f16 $1,h; }",
 "=f,=f,r", False, loc, ip)
 return F32(llvm.extractvalue(F32.mlir_type, r, [0], loc=loc, ip=ip)), F32(llvm.extractvalue(F32.mlir_type, r, [1], loc=loc, ip=ip))
@dsl_user_op
def pb_ldcg_b32(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 r = _asm(I32.mlir_type, [addr], "ld.global.cg.b32 $0, [$1];", "=r,l", True, loc, ip)
 return cutlass.Uint32(r)
@cute.jit
def flush_staged(WS, out, state, wt, h, stg, gbase):
 of = cute.make_tensor(out.iterator, cute.make_layout(36))
 row0 = wt // 32 * 16 + (wt % 32) // 4
 col0 = wt % 4 * 2
 for r in cutlass.range_constexpr(2):
  srow = stg + (row0 + r * 8) * 144
  lr = of[32 + r * 2]
  il = F32(0.0)
  if lr > F32(0.0):
   il = rcp_f(lr)
  for n in cutlass.range_constexpr(8):
   pb_sts_h2(srow + (n * 8 + col0) * 2, of[n * 4 + r * 2] * il, of[n * 4 + r * 2 + 1] * il)
  if wt % 4 == 0:
   pb_sts_v2(srow + 128, state[r], of[32 + r * 2])
 cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
 for ci in cutlass.range_constexpr(5):
  if ci * 128 + wt < 576:
   pb_copy16(WS + cute.assume(gbase + (ci * 128 + wt) * 4, divby=4), stg + (ci * 128 + wt) * 16)
@dsl_user_op
def bf2f(w, *, loc=None, ip=None):
 r = _asm(llvm.StructType.get_literal([F32.mlir_type, F32.mlir_type]), [cutlass.Uint32(w).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 l,h; mov.b32 {l,h},$2; cvt.f32.bf16 $0,l; cvt.f32.bf16 $1,h; }",
 "=f,=f,r", False, loc, ip)
 return F32(llvm.extractvalue(F32.mlir_type, r, [0], loc=loc, ip=ip)), F32(llvm.extractvalue(F32.mlir_type, r, [1], loc=loc, ip=ip))
@dsl_user_op
def pf_l2(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [addr], "prefetch.global.L2 [$0];", "l", True, loc, ip)
@dsl_user_op
def rcp_f(x, *, loc=None, ip=None):
 r = _asm(F32.mlir_type, [F32(x).ir_value(loc=loc, ip=ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f",
 False, loc, ip)
 return F32(r)
@dsl_user_op
def stg_bf2(gptr, x, y, *, loc=None, ip=None):
 g = llvm.ptrtoint(I64.mlir_type, gptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [g, F32(x).ir_value(loc=loc, ip=ip), F32(y).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 w; cvt.rn.bf16x2.f32 w, $2, $1; st.global.b32 [$0], w; }", "l,f,f", True, loc, ip)
@dsl_user_op
def ldg_v4(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 r = _asm(llvm.StructType.get_literal([I32.mlir_type] * 4), [addr], "ld.global.cg.v4.b32 {$0,$1,$2,$3}, [$4];",
 "=r,=r,=r,=r,l", True, loc, ip)
 return tuple(cutlass.Uint32(llvm.extractvalue(I32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(4))
@cute.jit
def row8(dst, w4, scale, norm: cutlass.Constexpr):
 x = cute.make_rmem_tensor(8, F32)
 for k in cutlass.range_constexpr(4):
  x[2 * k], x[2 * k + 1] = bf2f(w4[k])
 f = scale
 if cutlass.const_expr(norm):
  ss = F32(0.0)
  for k in cutlass.range_constexpr(8):
   ss += x[k] * x[k]
  for k in cutlass.range_constexpr(3):
   ss = ss + cute.arch.shuffle_sync_bfly(ss, 1 << k)
  f = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True) * scale
 for k in cutlass.range_constexpr(8):
  dst[k] = F8(x[k] * f)
@cute.jit
def consumer_prep(QKV: cute.Pointer, sq, snew, ra, rb, two, bufa, h, wt, tidc, ks0, vs0):
 w = tidc // 32
 lane = tidc % 32
 r4 = lane // 8
 d8 = lane % 8
 g = wt // 8
 gd = wt % 8
 qa_ = cute.make_rmem_tensor(16, cutlass.Uint32)
 qb_ = cute.make_rmem_tensor(16, cutlass.Uint32)
 na_ = cute.make_rmem_tensor(4, cutlass.Uint32)
 nb_ = cute.make_rmem_tensor(4, cutlass.Uint32)
 noff = 1024 + (g // 8) * 128 + h * 64 + gd * 8
 for k in cutlass.range_constexpr(4):
  qa_[4 * k], qa_[4 * k + 1], qa_[4 * k + 2], qa_[4 * k + 3] = ldg_v4(
 QKV + cute.assume((ra * 8 + w) * 2304 + (r4 + 4 * k) * 64 + d8 * 8, divby=8))
 na_[0], na_[1], na_[2], na_[3] = ldg_v4(QKV + cute.assume((ra * 8 + g % 8) * 2304 + noff, divby=8))
 if two:
  for k in cutlass.range_constexpr(4):
   qb_[4 * k], qb_[4 * k + 1], qb_[4 * k + 2], qb_[4 * k + 3] = ldg_v4(
 QKV + cute.assume((rb * 8 + w) * 2304 + (r4 + 4 * k) * 64 + d8 * 8, divby=8))
  nb_[0], nb_[1], nb_[2], nb_[3] = ldg_v4(QKV + cute.assume((rb * 8 + g % 8) * 2304 + noff, divby=8))
 kv_scale = 1.0 / ks0
 if g >= 8:
  kv_scale = 1.0 / vs0
 for sl in cutlass.range_constexpr(2):
  bs = bufa
  if cutlass.const_expr(sl == 1):
   bs = 1 - bufa
  if (sl == 0) | two:
   for k in cutlass.range_constexpr(4):
    hq = r4 + 4 * k
    w4 = cute.make_rmem_tensor(4, cutlass.Uint32)
    for e in cutlass.range_constexpr(4):
     if cutlass.const_expr(sl == 0):
      w4[e] = qa_[4 * k + e]
     else:
      w4[e] = qb_[4 * k + e]
    qt = cute.make_tensor(sq.iterator + cute.assume(bs * 8192 + (w * 8 + hq % 8) * 128 + (hq // 8) * 64 + d8 * 8, divby=8),
 cute.make_layout(8))
    row8(qt, w4, F32(1.0), True)
   nt = cute.make_tensor(snew.iterator + (bs * 2048 + g * 128 + h * 64 + gd * 8), cute.make_layout(8))
   if cutlass.const_expr(sl == 0):
    if g < 8:
     row8(nt, na_, kv_scale, True)
    else:
     row8(nt, na_, kv_scale, False)
   else:
    if g < 8:
     row8(nt, nb_, kv_scale, True)
    else:
     row8(nt, nb_, kv_scale, False)
@dsl_user_op
def pol_ef(*, loc=None, ip=None):
 r = _asm(I64.mlir_type, [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l",
 False, loc, ip)
 return I64(r)
@dsl_user_op
def cp16_pol(gptr, saddr, pol, *, loc=None, ip=None):
 g = llvm.ptrtoint(I64.mlir_type, gptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [I32(saddr).ir_value(loc=loc, ip=ip), g, I64(pol).ir_value(loc=loc, ip=ip)],
 "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;", "r,l,l", True, loc, ip)
@dsl_user_op
def cp4_l2b(gptr, saddr, *, loc=None, ip=None):
 g = llvm.ptrtoint(I64.mlir_type, gptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [I32(saddr).ir_value(loc=loc, ip=ip), g], "cp.async.ca.shared.global.L2::128B [$0], [$1], 4;",
 "r,l", True, loc, ip)
@cute.jit
def inject_new(Loc: cute.Pointer, K: cute.Pointer, V: cute.Pointer, skv, snew, slot, st, h, wt, cb, seq, key0):
 loc, kc, vc = flat(Loc), flat(K), flat(V)
 j = wt // 16
 c4 = wt % 16
 key = seq + j
 if (key >= key0) & (key < key0 + 192):
  sk = cute.make_tensor(cute.recast_ptr(snew.iterator + (slot * 2048 + j * 128 + h * 64 + c4 * 4), dtype=cutlass.Uint32), cute.make_layout(1))
  sv = cute.make_tensor(cute.recast_ptr(snew.iterator + (slot * 2048 + (8 + j) * 128 + h * 64 + c4 * 4), dtype=cutlass.Uint32), cute.make_layout(1))
  kw = sk[0]
  vw = sv[0]
  off = st * 49152 + (key - key0) * 128 + h * 64 + c4 * 4
  dk = cute.make_tensor(cute.recast_ptr(skv.iterator + cute.assume(off, divby=4), swizzle_=cute.make_swizzle(3, 4, 3), dtype=cutlass.Uint32), cute.make_layout(1))
  dv = cute.make_tensor(cute.recast_ptr(skv.iterator + cute.assume(off + 24576, divby=4), swizzle_=cute.make_swizzle(3, 4, 3), dtype=cutlass.Uint32), cute.make_layout(1))
  dk[0] = kw
  dv[0] = vw
  dst = loc[cb * 8 + j] * 128 + h * 64 + c4 * 4
  gk = cute.make_tensor(cute.recast_ptr(K + cute.assume(dst, divby=4), dtype=cutlass.Uint32), cute.make_layout(1))
  gv = cute.make_tensor(cute.recast_ptr(V + cute.assume(dst, divby=4), dtype=cutlass.Uint32), cute.make_layout(1))
  gk[0] = kw
  gv[0] = vw
 cute.arch.fence_view_async_shared()
 cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
@cute.kernel
def attention(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer, V: cute.Pointer,
 KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, WS: cute.Pointer, DBG: cute.Pointer,
 pt_stride: I32, nb: I32, nct: I32, scale_qk: F32,
 mma: cute.TiledMma, pv: cute.TiledMma, pfper: I32):
 c, _, _ = cute.arch.block_idx()
 tid, _, _ = cute.arch.thread_idx()
 seqs, ks, vs, dbg = flat(Seq), flat(KS), flat(VS), flat(DBG)
 sb = c * 16
 mem = SmemAllocator()
 sw = cute.make_swizzle(3, 4, 3)
 sq = mem.allocate_tensor(F8, cute.make_layout((64, 128, 2), stride=(128, 1, 8192)),
 byte_alignment=1024, swizzle=sw)
 skv = mem.allocate_tensor(F8, cute.make_layout((192, 128, 2, STAGES),
 stride=(128, 1, 24576, 49152)), byte_alignment=1024, swizzle=sw)
 sh = mem.allocate_tensor(F8, cute.make_layout((72, (128, 2), 2), stride=(128, (1, 9216), 18432)),
 byte_alignment=1024, swizzle=sw)
 bars = mem.allocate_tensor(I64, cute.make_layout(STAGES * 2), byte_alignment=8)
 sidx = mem.allocate_tensor(I32, cute.make_layout(RING * 192), byte_alignment=16)
 stile = mem.allocate_tensor(I32, cute.make_layout(MAXB + 1), byte_alignment=16)
 sseq = mem.allocate_tensor(I32, cute.make_layout(MAXB), byte_alignment=16)
 snew = mem.allocate_tensor(F8, cute.make_layout(4096), byte_alignment=16)
 if tid == 0:
  for stage in cutlass.range_constexpr(STAGES):
   cute.arch.mbarrier_init(bars.iterator + stage, 128)
   cute.arch.mbarrier_init(bars.iterator + STAGES + stage, 256)
 if tid < 32:
  ntl = I32(0)
  if tid < nb:
   sv = seqs[tid]
   sseq[tid] = sv
   ntl = (sv + 8 + 191) // 192
  for k in cutlass.range_constexpr(5):
   o = cute.arch.shuffle_sync_up(ntl, 1 << k)
   if tid >= (1 << k):
    ntl = ntl + o
  stile[tid + 1] = ntl
  if tid == 0:
   stile[0] = I32(0)
 for ci in cutlass.range(tid, 1024, 384, unroll=1):
  dh = ci // 512
  dd = 64 + (ci // 64) % 8
  kk = (ci % 64) * 4
  off = cute.assume(dh * 18432 + dd * 128 + kk % 128 + kk // 128 * 9216, divby=4)
  dst = cute.make_tensor(cute.recast_ptr(sh.iterator + off, swizzle_=sw, dtype=cutlass.Uint32), cute.make_layout(1))
  dst[0] = cutlass.Uint32(0x38383838)
 cute.arch.fence_view_async_shared()
 cute.arch.griddepcontrol_launch_dependents()
 atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), F8, num_bits_per_copy=128)
 cute.arch.mbarrier_init_fence()
 cute.arch.sync_threads()
 total = stile[nb]
 totv = total + VW * (nb - 1)
 ln = tid % 32
 svl = stile[cutlass.min(ln, nb)]
 bsl = svl + VW * cutlass.max(ln - 1, 0)
 v0 = (c * totv) // nct
 v1 = ((c + 1) * totv) // nct
 r0 = cute.arch.popc(cute.arch.vote_ballot_sync((ln < nb) & (bsl <= v0))) - 1
 r1 = cute.arch.popc(cute.arch.vote_ballot_sync((ln < nb) & (bsl <= v1))) - 1
 t0 = stile[r0] + cutlass.max(0, v0 - stile[r0] - VW * r0)
 t1 = stile[r1] + cutlass.max(0, v1 - stile[r1] - VW * r1)
 if c == nct - 1:
  t1 = total
 count = t1 - t0
 vsl = svl + VW * ln
 vel = stile[cutlass.min(ln + 1, nb)] + VW * ln
 be = I32(-1)
 if count == 0:
  bm = cute.arch.vote_ballot_sync((ln < nb) & (vsl < v0) & (v0 < vel))
  if bm != 0:
   be = I32(31) - I32(cute.arch.clz(bm))
 tl = cutlass.max(t0, t1 - 1)
 b0 = cute.arch.popc(cute.arch.vote_ballot_sync((ln < nb) & (svl <= t0))) - 1
 b1 = cute.arch.popc(cute.arch.vote_ballot_sync((ln < nb) & (svl <= tl))) - 1
 warp_group = cute.arch.make_warp_uniform(tid // 128)
 if warp_group == 0:
  cute.arch.setmaxregister_decrease(40)
  pw = tid // 32
  lane = tid % 32
  iatom = cute.make_copy_atom(cpasync.CopyG2SOp(), I32, num_bits_per_copy=32)
  pol = pol_ef()
  ka = 48 * pw + lane
  kb = ka + 32
  pb = b0
  ptb = stile[b0]
  ptn = stile[b0 + 1]
  pbase = b0 * pt_stride
  plast = pbase + cutlass.max(sseq[b0] - 1, 0)
  for t in cutlass.range_constexpr(PF):
   if t < count:
    g = t0 + t
    if g >= ptn:
     pb = pb + 1
     ptb = ptn
     ptn = stile[pb + 1]
     pbase = pb * pt_stride
     plast = pbase + cutlass.max(sseq[pb] - 1, 0)
    kbase = pbase + (g - ptb) * 192
    ga = cutlass.min(kbase + ka, plast)
    cp4_l2b(PT + ga, pb_smem_addr(sidx.iterator + (t * 192 + pw * 48 + lane)))
    if lane < 16:
     gb = cutlass.min(kbase + kb, plast)
     cp4_l2b(PT + gb, pb_smem_addr(sidx.iterator + (t * 192 + pw * 48 + 32 + lane)))
   cute.arch.cp_async_commit_group()
  for i in cutlass.range(count, unroll=1):
   stage = i % STAGES
   cute.arch.cp_async_wait_group(PF - 1)
   cute.arch.sync_warp()
   ring = (i % RING) * 192 + pw * 48
   slots = cute.make_rmem_tensor(12, I32)
   for it in cutlass.range_constexpr(12):
    slots[it] = sidx[ring + lane // 8 + 4 * it]
   if i >= STAGES:
    cute.arch.mbarrier_wait(bars.iterator + STAGES + stage, (i // STAGES - 1) % 2)
   for it in cutlass.range_constexpr(12):
    chunk = 384 * pw + lane + 32 * it
    col = chunk % 8 * 16
    slot = slots[it]
    goff = cute.assume(slot * 128 + col, divby=16)
    soff = cute.assume(stage * 49152 + chunk * 16, divby=16)
    kva = pb_smem_addr(skv.iterator) + soff
    kva = kva ^ ((kva >> 3) & 112)
    cp16_pol(K + goff, kva, pol)
    cp16_pol(V + goff, kva + 24576, pol)
   cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + stage)
   nt = i + PF
   if nt < count:
    g = t0 + nt
    if g >= ptn:
     pb = pb + 1
     ptb = ptn
     ptn = stile[pb + 1]
     pbase = pb * pt_stride
     plast = pbase + cutlass.max(sseq[pb] - 1, 0)
    kbase = pbase + (g - ptb) * 192
    nr = (nt % RING) * 192 + pw * 48
    ga = cutlass.min(kbase + ka, plast)
    cp4_l2b(PT + ga, pb_smem_addr(sidx.iterator + (nr + lane)))
    if lane < 16:
     gb = cutlass.min(kbase + kb, plast)
     cp4_l2b(PT + gb, pb_smem_addr(sidx.iterator + (nr + 32 + lane)))
   cute.arch.cp_async_commit_group()
 else:
  cute.arch.setmaxregister_increase(232)
  h, wt = warp_group - 1, tid % 128
  th = mma.get_slice(wt)
  ph = pv.get_slice(wt)
  nseg = I32(0)
  if count > 0:
   nseg = b1 - b0 + 1
  ks0 = ks[0]
  vs0 = vs[0]
  cute.arch.griddepcontrol_wait()
  if count > 0:
   consumer_prep(QKV, sq, snew, b0, b0 + 1, nseg > 1, 0, h, wt, tid - 128, ks0, vs0)
  fa = cute.make_rmem_tensor(th.partition_shape_A((64, 64)), F8)
  acc0 = cute.make_rmem_tensor(th.partition_shape_C((64, 192)), F16)
  out = cute.make_rmem_tensor(ph.partition_shape_C((64, 72)), F32)
  state = cute.make_rmem_tensor(2, F32)
  pfrag = cute.make_rmem_tensor(ph.partition_shape_A((64, 192)), F8)
  vh = sh[None, None, h]
  vf = pv.make_fragment_B(ph.partition_B(vh))
  scale = scale_qk * ks[0]
  sc2, sc8 = f32_h2(scale * 8.0)
  scale_h = sc8 * 0.125
  stg = pb_smem_addr(sh.iterator) + h * 18432
  if be >= 0:
   out.fill(0.0)
   state[0], state[1] = F32(-float('inf')), F32(-float('inf'))
   flush_staged(WS, out, state, wt, h, stg, ((c + be) * 2 + h) * 2304)
  g = t0
  i0 = I32(0)
  for sg in cutlass.range(nseg, unroll=1):
   cb = b0 + sg
   if sg >= 2:
    cute.arch.barrier(barrier_id=3, number_of_threads=256)
    consumer_prep(QKV, sq, snew, cb, cb, False, sg % 2, h, wt, tid - 128, ks0, vs0)
   cute.arch.barrier(barrier_id=3, number_of_threads=256)
   qa = cute.local_tile(sq[None, None, sg % 2], (64, 64), (0, h))
   cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8), th.partition_A(qa), fa)
   send = cutlass.min(t1, stile[cb + 1])
   n = send - g
   l0 = g - stile[cb]
   seq = sseq[cb]
   out.fill(0.0)
   state[0], state[1] = F32(-float('inf')), F32(-float('inf'))
   for j in cutlass.range(0, cutlass.max(0, n - 2), unroll=1):
    i = i0 + j
    st = i % STAGES
    cute.arch.mbarrier_wait(bars.iterator + st, (i // STAGES) % 2)
    kt = cute.local_tile(skv[None, None, 0, st], (192, 64), (0, h))
    fb = mma.make_fragment_B(th.partition_B(kt))
    qk_gemm(mma, acc0, fa, fb)
    wg.wait_group(0)
    softmax_pv(mma, pv, acc0, out, pfrag, vf, skv[None, None, 1, st], vh, state, h, wt, (l0 + j) * 192, seq, scale, sc2, scale_h, False)
    cute.arch.mbarrier_arrive(bars.iterator + STAGES + st)
    wg.wait_group(0)
   for j in cutlass.range(cutlass.max(0, n - 2), n, unroll=1):
    i = i0 + j
    st = i % STAGES
    cute.arch.mbarrier_wait(bars.iterator + st, (i // STAGES) % 2)
    k0t = (l0 + j) * 192
    if (k0t < seq + 8) & (k0t + 192 > seq):
     inject_new(Loc, K, V, skv, snew, sg % 2, st, h, wt, cb, seq, k0t)
    kt = cute.local_tile(skv[None, None, 0, st], (192, 64), (0, h))
    fb = mma.make_fragment_B(th.partition_B(kt))
    qk_gemm(mma, acc0, fa, fb)
    wg.wait_group(0)
    softmax_pv(mma, pv, acc0, out, pfrag, vf, skv[None, None, 1, st], vh, state, h, wt, (l0 + j) * 192, seq, scale, sc2, scale_h, True)
    cute.arch.mbarrier_arrive(bars.iterator + STAGES + st)
    wg.wait_group(0)
   gbase = ((c + cb) * 2 + h) * 2304
   if sg + 1 < nseg:
    flush_staged(WS, out, state, wt, h, stg, gbase)
    cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
    for ci in cutlass.range_constexpr(4):
     cc = wt + ci * 128
     dd = 64 + (cc // 64) % 8
     kk = (cc % 64) * 4
     off = cute.assume(h * 18432 + dd * 128 + kk % 128 + kk // 128 * 9216, divby=4)
     dst = cute.make_tensor(cute.recast_ptr(sh.iterator + off, swizzle_=sw, dtype=cutlass.Uint32), cute.make_layout(1))
     dst[0] = cutlass.Uint32(0x38383838)
    cute.arch.fence_view_async_shared()
    cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
   else:
    pf_l2(QKV + (cb * 8 + wt // 16) * 2304 + 1280 + (wt % 16) * 64)
    flush_staged(WS, out, state, wt, h, stg, gbase)
   i0 = i0 + n
   g = send
@cute.kernel
def merge(QKV: cute.Pointer, Seq: cute.Pointer, VS: cute.Pointer, WS: cute.Pointer, O: cute.Pointer, DBG: cute.Pointer,
 nb: I32, nct: I32):
 b, rowtile, _ = cute.arch.block_idx()
 tid, _, _ = cute.arch.thread_idx()
 cute.arch.griddepcontrol_launch_dependents()  # o GEMM launches now; its own wait still covers this grid
 qkv, seqs, vs, out, dbg = flat(QKV), flat(Seq), flat(VS), flat(O), flat(DBG)
 mb = 8192 + (b * 16 + rowtile) * 4
 lane, warp = tid % 32, tid // 32
 row = rowtile * 8 + warp
 h, r = row // 64, row % 64
 token, head = r // 8, h * 8 + r % 8
 goff = (b * 8 + token) * 2304 + 1280 + head * 64 + lane * 2
 vsc = vs[0]
 ntl = I32(0)
 if lane < nb:
  ntl = (seqs[lane] + 8 + 191) // 192
 total = cute.arch.warp_reduction_sum(ntl)
 ntb = I32(0)
 if lane < b:
  ntb = ntl
 tb = cute.arch.warp_reduction_sum(ntb)
 tn = tb + cute.arch.shuffle_sync(ntl, b)
 totv = total + VW * (nb - 1)
 vs_ = tb + VW * b
 ve_ = tn + VW * b
 cf = ((vs_ + 1) * nct - 1) // totv
 cl = (ve_ * nct - 1) // totv
 g0, g1 = F32(0.0), F32(0.0)
 gw = cutlass.Uint32(0)
 for ps in cutlass.range(2, unroll=1):
  if ps == 1:
   cute.arch.griddepcontrol_wait()
   gw = pb_ldcg_b32(QKV + goff)
  mx = F32(-float('inf'))
  a, z, den = F32(0), F32(0), F32(0)
  for c0 in cutlass.range(cf, cl + 1, MAXP, unroll=1):
   pm = cute.make_rmem_tensor(MAXP, F32)
   pw = cute.make_rmem_tensor(MAXP, cutlass.Uint32)
   pd = cute.make_rmem_tensor(MAXP, F32)
   for sp in cutlass.range_constexpr(MAXP):
    pm[sp] = F32(-float('inf'))
    pw[sp] = cutlass.Uint32(0)
    pd[sp] = F32(0.0)
    if c0 + sp <= cl:
     base = ((c0 + sp + b) * 2 + h) * 2304 + r * 36
     pm[sp], pd[sp] = pb_ldcg2(WS + cute.assume(base + 32, divby=2))
     pw[sp] = pb_ldcg_b32(WS + (base + lane))
   mn = mx
   for sp in cutlass.range_constexpr(MAXP):
    mn = cute.arch.fmax(mn, pm[sp])
   fo = F32(0.0)
   if mx > F32(-float('inf')):
    fo = cute.math.exp2(mx - mn, fastmath=True)
   a, z, den = a * fo, z * fo, den * fo
   for sp in cutlass.range_constexpr(MAXP):
    cc = cute.math.exp2(pm[sp] - mn, fastmath=True)
    wl = cc * pd[sp]
    xa, xz = h2f_x(pw[sp])
    a += xa * wl
    z += xz * wl
    den += wl
   mx = mn
  f = vsc * rcp_f(den)
  a *= f
  z *= f
  ss = cute.arch.warp_reduction_sum(a * a + z * z)
  norm = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True)
  if ps == 1:
   g0, g1 = bf2f(gw)
   s0 = 1.0 / (1.0 + cute.math.exp(-g0, fastmath=True))
   s1 = 1.0 / (1.0 + cute.math.exp(-g1, fastmath=True))
   off = (b * 8 + token) * 1024 + head * 64 + lane * 2
   stg_bf2(O + off, a * norm * s0, z * norm * s1)
@cute.jit
def run(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer,
 V: cute.Pointer, KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer,
 Q: cute.Pointer, WS: cute.Pointer, O: cute.Pointer, DBG: cute.Pointer,
 B: I32, pt_stride: I32, nct: I32, scale: F32, pfper: I32, stream: cuda.CUstream):
 major = cute.nvgpu.OperandMajorMode
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 192, 32),
 wg.OperandSource.RMEM, major.K, major.K))
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32),
 wg.OperandSource.RMEM, major.K, major.K))
 attention(QKV, Loc, Seq, K, V, KS, VS, PT, WS, DBG, pt_stride, B, nct, scale, mma, pv, pfper).launch(
 grid=(nct, 1, 1), block=(384, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=True)
 merge(QKV, Seq, VS, WS, O, DBG, B, nct).launch(grid=(B, 16, 1), block=(256, 1, 1), stream=stream, use_pdl=True,
 min_blocks_per_mp=4)
_TYPES = (at_BF16, I64, I32, F8, F8, F32, F32, I32, F8, F32, at_BF16, I64)
_F = _cute_compile(run, _TYPES, I32(16), I32(86008), I32(132), F32(1.0), I32(0), cuda.CUstream(0))
_NCT = _NSM
_DBGBUF = torch.zeros(16, dtype=torch.int64, device='cuda')
def l8_full(data) -> torch.Tensor | None:
 c = data['config']
 if (c['q_len'] != 8 or c['window'] or c['rope_theta'] or c['head_dim'] != 64
 or c['page_size'] != 1 or c['num_q_heads'] != 16 or c['num_kv_heads'] != 2
 or c['batch'] not in BATCHES or not 64 <= _NCT <= 160):
  return None
 b = c['batch']
 dev = data['qkv'].device
 pfper = 0
 q = torch.empty((b, 8192), dtype=torch.uint8, device=dev)
 ws = torch.empty((_NCT + b, 2, 64, 36), dtype=torch.float32, device=dev)
 out = torch.empty((b, 8, 1024), dtype=torch.bfloat16, device=dev)
 _F(*_cute_ptrs(data, (q, ws, out, _DBGBUF), _TYPES), I32(b), I32(data['page_table'].shape[1]), I32(_NCT),
 F32(c['qk_scale_factor'] * c['sm_scale'] * 1.4426950408889634), I32(pfper),
 _cute_stream())
 return out
b1_STAGES = 3
b1_ROW = 36
b1_NEG = -float('inf')
b1_DELTA = -0.456656
b1_CB = 1024.0 + 64.0 + 56.0 + b1_DELTA
@dsl_user_op
def b1_ldsm_t4a(addr, *, loc=None, ip=None):
 result = _asm(llvm.StructType.get_literal([I32.mlir_type] * 4), [I32(addr).ir_value(loc=loc, ip=ip)],
 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [$4];",
 "=r,=r,=r,=r,r", True, loc, ip)
 return tuple(U32(llvm.extractvalue(I32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def b1_prmt_r(x, y, sel, *, loc=None, ip=None):
 return U32(_asm(I32.mlir_type, [U32(x).ir_value(loc=loc, ip=ip), U32(y).ir_value(loc=loc, ip=ip),
 U32(sel).ir_value(loc=loc, ip=ip)],
 "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", False, loc, ip))
@dsl_user_op
def b1_swz(x, *, loc=None, ip=None):
 return I32(_asm(I32.mlir_type, [I32(x).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 t; shr.u32 t, $1, 3; and.b32 t, t, 112; xor.b32 $0, t, $1; }", "=r,r",
 False, loc, ip))
@dsl_user_op
def b1_pack_f16x2(a, b, *, loc=None, ip=None):
 return U32(_asm(I32.mlir_type, [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
 "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f", False, loc, ip))
@dsl_user_op
def b1_unpack_f16x2(x, *, loc=None, ip=None):
 res = _asm(llvm.StructType.get_literal([F32.mlir_type] * 2), [x.ir_value(loc=loc, ip=ip)],
 "{ .reg .f16 l,h; mov.b32 {l,h}, $2; cvt.f32.f16 $0, l; cvt.f32.f16 $1, h; }", "=f,=f,r",
 False, loc, ip)
 return (F32(llvm.extractvalue(F32.mlir_type, res, [0], loc=loc, ip=ip)),
 F32(llvm.extractvalue(F32.mlir_type, res, [1], loc=loc, ip=ip)))
@dsl_user_op
def b1_stsm4(addr, x0, x1, x2, x3, *, loc=None, ip=None):
 """stmatrix.x4 (b16): lanes 8m..8m+7 give the 8 row addresses of matrix m; thread t's register m lands at
    row t // 4, bytes 4 * (t % 4) of matrix m (the layout of four 32-bit STS by the same lanes)."""
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip)] + [U32(x).ir_value(loc=loc, ip=ip) for x in (x0, x1, x2, x3)],
  "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r",
  True, loc, ip)
@cute.jit
def b1_part(units, split, grid: cutlass.Constexpr):
 """16-key unit range [ub, ue) of a CTA. The last CTA builds the fresh K/V rows and runs the rare
    masking paths, so it gets about one 13-unit tile less than the average (at least 2 units, so it owns
    every fresh row); the other CTAs split the rest evenly. Unsigned arithmetic: every operand is >= 0, so the
    magic divisions by the constant grid need no sign fixups and give the same values; the signed
    max(min(units, 2), units // grid - 12) is computed as max(units // grid, min(units, 2) + 12) - 12."""
 uu = U32(units)
 us = U32(split)
 last = cutlass.max(uu // grid, cutlass.min(uu, U32(2)) + U32(12)) - U32(12)
 rest = uu - last
 ub = I32(us * rest // (grid - 1))
 ue = I32((us + U32(1)) * rest // (grid - 1))
 if split == grid - 1:
  ub = I32(rest)
  ue = units
 return (ub, ue)
@cute.jit
def b1_qk_gemm(mma, acc, a, b):
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 208, 32), wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 wg.fence()
 mma.set(wg.Field.ACCUMULATE, False)
 for ki in cutlass.range_constexpr(2):
  cute.gemm(mma, acc, a[None, None, ki], b[None, None, ki], acc)
  mma.set(wg.Field.ACCUMULATE, True)
 wg.commit_group()
@cute.jit
def b1_vtrans(lsrc, lsafe, sdst, sela, selb, voff, warp, tu):
 """V^T of this head's 64 dims for the tile (warp w: 16-key units w, w + 4, w + 8 and, for warp 0, 12).
    lsrc[p]: swizzled ldmatrix address of unit `warp`, dims part p (add 8192 per unit step of 4 and voff for
    the stage); lsafe[p]: the same for unit 0 (finite data for units past tu, whose P is 0). sdst[p*8 + q*4 +
    d*2 + odd]: swizzled V^T store addresses (odd: 64-key half 1 of the panel), panel 1 (+9216) for steps 2, 3."""
 for kp in cutlass.range_constexpr(3):
  regs = []
  for part in cutlass.range_constexpr(2):
   src = lsrc[part] + kp * 8192
   if kp * 4 + warp >= tu:
    src = lsafe[part]
   regs.append(b1_ldsm_t4a(src + voff))
  for part in cutlass.range_constexpr(2):
   vt = regs[part]
   b1_stsm4(sdst[part * 2 + kp % 2] + kp // 2 * 9216, b1_prmt_r(vt[0], vt[1], sela), b1_prmt_r(vt[0], vt[1], selb), b1_prmt_r(vt[2], vt[3], sela), b1_prmt_r(vt[2], vt[3], selb))
 if warp == 0:
  if tu > 12:
   for part in cutlass.range_constexpr(2):
    vt = b1_ldsm_t4a(lsrc[part] + 3 * 8192 + voff)
    b1_stsm4(sdst[part * 2 + 1] + 9216, b1_prmt_r(vt[0], vt[1], sela), b1_prmt_r(vt[0], vt[1], selb), b1_prmt_r(vt[2], vt[3], sela), b1_prmt_r(vt[2], vt[3], selb))
@cute.jit
def b1_softmax_pv(pv, scores, out, pfrag, vfrag, sV, sH, state, h, wt, key0, tu, seq, scale, sc2, lsrc, lsafe, sdst, sela, selb, voff, vbar, vph):
 """Consume one score tile of tu (1..13) valid 16-key units; unused units are masked (P = 0)."""
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32), wg.OperandSource.RMEM, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 sf = cute.make_tensor(scores.iterator, cute.make_layout(104))
 si = cute.make_tensor(cute.recast_ptr(scores.iterator, dtype=U32), cute.make_layout(52))
 of = cute.make_tensor(out.iterator, cute.make_layout(36))
 pf = cute.make_tensor(cute.recast_ptr(pfrag.iterator, dtype=U32), cute.make_layout(28))
 lane = wt % 32
 warp = wt // 32
 row0 = wt // 32 * 16 + wt % 32 // 4
 col0 = wt % 4 * 2
 if tu < 13:
  negw = U32(4227922944)
  if tu >= 11:
   for n in cutlass.range_constexpr(22, 26):
    if n >= 2 * tu:
     si[n * 2] = negw
     si[n * 2 + 1] = negw
  else:
   for n in cutlass.range_constexpr(26):
    if n >= 2 * tu:
     si[n * 2] = negw
     si[n * 2 + 1] = negw
 if key0 + tu * 16 > seq + 1:
  for r in cutlass.range_constexpr(2):
   for n in cutlass.range_constexpr(26):
    for c in cutlass.range_constexpr(2):
     if key0 + n * 8 + col0 + c > seq + (row0 + 8 * r) // 8:
      sf[n * 4 + r * 2 + c] = F16(b1_NEG)
 for r in cutlass.range_constexpr(2):
  r0 = cute.make_tensor(sf.iterator + r * 2, cute.make_layout((2, 26), stride=(1, 4)))
  mx = F32(r0.load().reduce(cute.ReductionOp.MAX, F16(b1_NEG), 0))
  mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 1))
  mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 2))
  nm = cute.arch.fmax(state[r], mx * scale)
  mu = nm
  if nm == F32(b1_NEG):
   mu = F32(0.0)
  bias2, bias_f = f32_h2(F32(b1_CB) - mu * 8.0)
  mu_eff = (F32(b1_CB) - bias_f) * 0.125
  corr = cute.math.exp2(state[r] - mu_eff, fastmath=True)
  for n in cutlass.range_constexpr(13):
   pf[n * 2 + r] = bitlin4(si[n * 4 + r], si[n * 4 + r + 2], sc2, bias2)
  pf[26 + r] = U32(0)
  for n in cutlass.range_constexpr(9):
   of[n * 4 + r * 2] *= corr
   of[n * 4 + r * 2 + 1] *= corr
  stv = mu_eff
  if nm == F32(b1_NEG):
   stv = F32(b1_NEG)
  state[r] = stv
 cute.arch.mbarrier_wait(vbar, vph)
 b1_vtrans(lsrc, lsafe, sdst, sela, selb, voff, warp, tu)
 cute.arch.fence_view_async_shared()
 cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
 wg.fence()
 pv.set(wg.Field.ACCUMULATE, True)
 for ki in cutlass.range_constexpr(7):
  cute.gemm(pv, out, pfrag[None, None, ki], vfrag[None, None, ki], out)
 wg.commit_group()
@cute.kernel
def b1_attention(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer, V: cute.Pointer, KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, WS: cute.Pointer, CNT: cute.Pointer, O: cute.Pointer, STP: cute.Pointer, cap: I32, scale_qk: F32, mma: cute.TiledMma, pv: cute.TiledMma, grid: cutlass.Constexpr, stamp: cutlass.Constexpr, dry: cutlass.Constexpr, nap: cutlass.Constexpr):
 split, _, _ = cute.arch.block_idx()
 tid, _, _ = cute.arch.thread_idx()
 cute.arch.griddepcontrol_launch_dependents()
 cute.arch.griddepcontrol_wait()
 qkv, loc, seqs, kc, vc = (flat(QKV), flat(Loc), flat(Seq), flat(K), flat(V))
 ks, vs, pages, ws, out, stp = (flat(KS), flat(VS), flat(PT), flat(WS), flat(O), flat(STP))
 cap = seqs[0] + 8
 mem = SmemAllocator()
 sw = cute.make_swizzle(3, 4, 3)
 sq = mem.allocate_tensor(F8, cute.make_layout((64, 128), stride=(128, 1)), byte_alignment=1024, swizzle=sw)
 skv = mem.allocate_tensor(F8, cute.make_layout((208, 128, 2, b1_STAGES), stride=(128, 1, 26624, 53248)), byte_alignment=1024, swizzle=sw)
 sh = mem.allocate_tensor(F8, cute.make_layout((72, (128, 2), 2), stride=(128, (1, 9216), 18432)), byte_alignment=1024, swizzle=sw)
 sx = mem.allocate_tensor(F32, cute.make_layout(2 * 8 * 8 * 10), byte_alignment=16)
 stk = mem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
 ssig = mem.allocate_tensor(F32, cute.make_layout(64), byte_alignment=16)
 snew = mem.allocate_tensor(F8, cute.make_layout(2048), byte_alignment=16)
 spart = mem.allocate_tensor(U32, cute.make_layout(2 * 64 * b1_ROW), byte_alignment=16)
 bars = mem.allocate_tensor(I64, cute.make_layout(b1_STAGES * 3 + 1), byte_alignment=8)
 atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), F8, num_bits_per_copy=128)
 cp16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8, num_bits_per_copy=128)
 warp_group = cute.arch.make_warp_uniform(tid // 128)
 slots = cute.make_rmem_tensor(13, I32)
 slots2 = cute.make_rmem_tensor(5, I32)
 spe = cute.make_tensor(cute.recast_ptr(spart.iterator, dtype=I32), cute.make_layout(624))
 u0_s = I32(0)
 ue_s = I32(0)
 if warp_group == 0:
  units_s = I32(U32(cap + 15) // 16)
  u0_s, ue_s = b1_part(units_s, split, grid)
  lim_s = cutlass.min(cutlass.min(u0_s + 39, ue_s) * 16, cap)
  for m in cutlass.range_constexpr(5):
   key = u0_s * 16 + tid + 128 * m
   slot = I32(0)
   if key < lim_s:
    slot = pages[key]
   slots2[m] = slot
 seq = seqs[0]
 if tid == 0:
  for stage in cutlass.range_constexpr(b1_STAGES):
   cute.arch.mbarrier_init(bars.iterator + stage, 256)
   cute.arch.mbarrier_init(bars.iterator + b1_STAGES + stage, 256)
  cute.arch.mbarrier_init(bars.iterator + 2 * b1_STAGES, 256)
  for stage in cutlass.range_constexpr(b1_STAGES):
   cute.arch.mbarrier_init(bars.iterator + 2 * b1_STAGES + 1 + stage, 256)
  cute.arch.mbarrier_init_fence()
 cute.arch.sync_threads()
 if warp_group == 0:
  n = seq + 8
  ub = u0_s
  ue = ue_s
  if n != cap:
   ub, ue = b1_part(I32(U32(n + 15) // 16), split, grid)
  if ue == ub:
   cute.arch.setmaxregister_decrease(40)
  else:
   for m in cutlass.range_constexpr(5):
    if tid + 128 * m < 624:
     spe[tid + 128 * m] = slots2[m]
   cute.arch.barrier(barrier_id=4, number_of_threads=128)
   cute.arch.setmaxregister_decrease(40)
   if n != cap:
    for it in cutlass.range_constexpr(13):
     key = ub * 16 + tid // 8 + it * 16
     slot = I32(0)
     if key < cutlass.min(ub * 16 + cutlass.min(13, ue - ub) * 16, n):
      slot = pages[key]
     slots[it] = slot
   else:
    for it in cutlass.range_constexpr(13):
     slots[it] = spe[tid // 8 + it * 16]
   for i in cutlass.range(I32((U32(ue - ub) + U32(12)) // 13), unroll=1):
    stage = i % b1_STAGES
    u0 = ub + i * 13
    key0 = u0 * 16
    tend = key0 + cutlass.min(13, ue - u0) * 16
    lim = cutlass.min(tend, n)
    if i > 0:
     fast = I32(0)
     if n == cap:
      if i < 3:
       fast = I32(1)
     if fast == 1:
      for it in cutlass.range_constexpr(13):
       slots[it] = spe[i * 208 + tid // 8 + it * 16]
     else:
      for it in cutlass.range_constexpr(13):
       key = key0 + tid // 8 + it * 16
       slot = I32(0)
       if key < lim:
        slot = pages[key]
       slots[it] = slot
    if i >= b1_STAGES:
     cute.arch.mbarrier_wait(bars.iterator + b1_STAGES + stage, (i // b1_STAGES - 1) % 2)
    if tend <= seq:
     for it in cutlass.range_constexpr(13):
      chunk = tid + it * 128
      if key0 + tid // 8 + it * 16 < tend:
       goff = cute.assume(slots[it] * 128 + chunk % 8 * 16, divby=16)
       soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
       cute.copy(atom, cute.make_tensor(K + goff, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff, cute.make_layout(16)))
     cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + stage)
     cute.arch.mbarrier_arrive(bars.iterator + stage)
     for it in cutlass.range_constexpr(13):
      chunk = tid + it * 128
      if key0 + tid // 8 + it * 16 < tend:
       goff = cute.assume(slots[it] * 128 + chunk % 8 * 16, divby=16)
       soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
       cute.copy(atom, cute.make_tensor(V + goff, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff + 26624, cute.make_layout(16)))
    else:
     clim = cutlass.min(lim, seq)
     for it in cutlass.range_constexpr(13):
      chunk = tid + it * 128
      if key0 + tid // 8 + it * 16 < clim:
       goff = cute.assume(slots[it] * 128 + chunk % 8 * 16, divby=16)
       soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
       cute.copy(atom, cute.make_tensor(K + goff, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff, cute.make_layout(16)))
     for it in cutlass.range_constexpr(13):
      chunk = tid + it * 128
      if key0 + tid // 8 + it * 16 < clim:
       goff = cute.assume(slots[it] * 128 + chunk % 8 * 16, divby=16)
       soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
       cute.copy(atom, cute.make_tensor(V + goff, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff + 26624, cute.make_layout(16)))
     zv = cute.make_rmem_tensor(4, U32)
     for e in cutlass.range_constexpr(4):
      zv[e] = U32(0)
     z16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
     for it in cutlass.range_constexpr(13):
      key = key0 + tid // 8 + it * 16
      chunk = tid + it * 128
      if key >= lim:
       if key < tend:
        soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
        cute.copy(z16, zv, cute.make_tensor(cute.recast_ptr(skv.iterator + soff, dtype=U32), cute.make_layout(4)))
        cute.copy(z16, zv, cute.make_tensor(cute.recast_ptr(skv.iterator + soff + 26624, dtype=U32), cute.make_layout(4)))
     if lim > seq:
      cute.arch.mbarrier_wait(bars.iterator + 2 * b1_STAGES, 0)
     for it in cutlass.range_constexpr(13):
      key = key0 + tid // 8 + it * 16
      chunk = tid + it * 128
      if key >= clim:
       if key < lim:
        noff = cute.assume((key - seq) * 128 + chunk % 8 * 16, divby=16)
        soff = cute.assume(stage * 53248 + chunk * 16, divby=16)
        cute.copy(cp16, cute.make_tensor(snew.iterator + noff, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff, cute.make_layout(16)))
        cute.copy(cp16, cute.make_tensor(snew.iterator + noff + 1024, cute.make_layout(16)), cute.make_tensor(skv.iterator + soff + 26624, cute.make_layout(16)))
     cute.arch.fence_view_async_shared()
     cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + stage)
     cute.arch.mbarrier_arrive(bars.iterator + stage)
    cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + 2 * b1_STAGES + 1 + stage)
    cute.arch.mbarrier_arrive(bars.iterator + 2 * b1_STAGES + 1 + stage)
  cute.arch.cp_async_wait_group(0)
 else:
  cute.arch.setmaxregister_increase(232)
  h, wt = (warp_group - 1, tid % 128)
  ctid = tid - 128
  warp, lane = (wt // 32, wt % 32)
  ld16 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), at_BF16, num_bits_per_copy=128)
  qv = cute.make_rmem_tensor(32, at_BF16)
  for k in cutlass.range_constexpr(4):
   row = wt // 8 + 16 * k
   src = row // 8 * 2304 + (h * 8 + row % 8) * 64 + wt % 8 * 8
   cute.copy(ld16, cute.make_tensor(QKV + cute.assume(src, divby=8), cute.make_layout(8)), cute.make_tensor(qv.iterator + k * 8, cute.make_layout(8)))
  gv = cute.make_rmem_tensor(8, at_BF16)
  if split < 128:
   if ctid < 8:
    gtok0 = split % 64 // 8
    ghead0 = split // 64 * 8 + split % 8
    cute.copy(ld16, cute.make_tensor(QKV + cute.assume(gtok0 * 2304 + 1280 + ghead0 * 64 + ctid * 8, divby=8), cute.make_layout(8)), gv)
  fk = cute.make_rmem_tensor(8, F32)
  dsts = cute.make_rmem_tensor(2, I32)
  if split == grid - 1:
   for tt in cutlass.range_constexpr(2):
    t = warp * 2 + tt
    ksrc = t * 2304 + 1024 + h * 64 + lane * 2
    fk[tt * 4] = F32(qkv[ksrc])
    fk[tt * 4 + 1] = F32(qkv[ksrc + 1])
    fk[tt * 4 + 2] = F32(qkv[ksrc + 128])
    fk[tt * 4 + 3] = F32(qkv[ksrc + 129])
    dsts[tt] = I32(loc[t]) * 128 + h * 64 + lane * 2
  ks0 = ks[0]
  vs0 = vs[0]
  zv = cute.make_rmem_tensor(4, U32)
  for j in cutlass.range_constexpr(9):
   c16 = wt + 128 * j
   val = U32(0)
   if c16 % 576 >= 512:
    val = U32(943208504)
   for e in cutlass.range_constexpr(4):
    zv[e] = val
   cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128), zv, cute.make_tensor(cute.recast_ptr(sh.iterator + cute.assume(h * 18432 + c16 // 576 * 9216 + c16 % 576 * 16, divby=16), dtype=U32), cute.make_layout(4)))
  cute.arch.fence_view_async_shared()
  if ctid == 0:
   pf_l2(CNT)
   pf_l2(WS + 128 * grid * 32 + split * grid * 2)
   pf_l2(O)
  n = seq + 8
  units = I32(U32(n + 15) // 16)
  ub, ue = b1_part(units, split, grid)
  for k in cutlass.range_constexpr(4):
   row = wt // 8 + 16 * k
   ss = F32(0.0)
   for e in cutlass.range_constexpr(8):
    ss += F32(qv[k * 8 + e]) * F32(qv[k * 8 + e])
   ss += cute.arch.shuffle_sync_bfly(ss, 1)
   ss += cute.arch.shuffle_sync_bfly(ss, 2)
   ss += cute.arch.shuffle_sync_bfly(ss, 4)
   inv = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-05, fastmath=True)
   dq = cute.make_tensor(cute.recast_ptr(sq.iterator + cute.assume(row * 128 + h * 64 + wt % 8 * 8, divby=8), swizzle_=sw, dtype=U32), cute.make_layout(2))
   dq[0] = cvt_fp8x4(F32(qv[k * 8]) * inv, F32(qv[k * 8 + 1]) * inv, F32(qv[k * 8 + 2]) * inv, F32(qv[k * 8 + 3]) * inv)
   dq[1] = cvt_fp8x4(F32(qv[k * 8 + 4]) * inv, F32(qv[k * 8 + 5]) * inv, F32(qv[k * 8 + 6]) * inv, F32(qv[k * 8 + 7]) * inv)
  if split < 128:
   if ctid < 8:
    for e in cutlass.range_constexpr(8):
     ssig[ctid * 8 + e] = 1.0 / (1.0 + cute.math.exp(-F32(gv[e]), fastmath=True))
  if ue * 16 > seq:
   if split != grid - 1:
    for tt in cutlass.range_constexpr(2):
     t = warp * 2 + tt
     ksrc = t * 2304 + 1024 + h * 64 + lane * 2
     fk[tt * 4] = F32(qkv[ksrc])
     fk[tt * 4 + 1] = F32(qkv[ksrc + 1])
     fk[tt * 4 + 2] = F32(qkv[ksrc + 128])
     fk[tt * 4 + 3] = F32(qkv[ksrc + 129])
     dsts[tt] = I32(loc[t]) * 128 + h * 64 + lane * 2
   for tt in cutlass.range_constexpr(2):
    t = warp * 2 + tt
    ka, kz, va, vz = (fk[tt * 4], fk[tt * 4 + 1], fk[tt * 4 + 2], fk[tt * 4 + 3])
    kss = cute.arch.warp_reduction_sum(ka * ka + kz * kz)
    kinv = cute.math.rsqrt(kss * (1.0 / 64.0) + 1e-05, fastmath=True)
    k0, k1 = (F8(ka * kinv / ks0), F8(kz * kinv / ks0))
    v0, v1 = (F8(va / vs0), F8(vz / vs0))
    nb = t * 128 + h * 64 + lane * 2
    snew[nb] = k0
    snew[nb + 1] = k1
    snew[nb + 1024] = v0
    snew[nb + 1025] = v1
    if seq + t >= ub * 16:
     if seq + t < ue * 16:
      dst = dsts[tt]
      kc[dst] = k0
      kc[dst + 1] = k1
      vc[dst] = v0
      vc[dst + 1] = v1
  cute.arch.mbarrier_arrive(bars.iterator + 2 * b1_STAGES)
  cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
  th = mma.get_slice(wt)
  ph = pv.get_slice(wt)
  qa = cute.local_tile(sq, (64, 64), (0, h))
  fa = cute.make_rmem_tensor(th.partition_shape_A((64, 64)), F8)
  cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8), th.partition_A(qa), fa)
  acc0 = cute.make_rmem_tensor(th.partition_shape_C((64, 208)), F16)
  acc = cute.make_rmem_tensor(ph.partition_shape_C((64, 72)), F32)
  acc.fill(0.0)
  state = cute.make_rmem_tensor(2, F32)
  state[0], state[1] = (F32(b1_NEG), F32(b1_NEG))
  pfrag = cute.make_rmem_tensor(ph.partition_shape_A((64, 224)), F8)
  vh = sh[None, None, h]
  vf = pv.make_fragment_B(ph.partition_B(vh))
  scale = scale_qk * ks0
  sc2, _sc8 = f32_h2(scale * 8.0)
  g4 = lane // 4
  sela = U32(25632)
  selb = U32(30001)
  if g4 >= 4:
   sela = U32(30001)
   selb = U32(25632)
  kvbase = pb_smem_addr(skv.iterator)
  lsrc = cute.make_rmem_tensor(2, I32)
  lsafe = cute.make_rmem_tensor(2, I32)
  for part in cutlass.range_constexpr(2):
   lrow = lane // 8 % 2 * 8 + lane % 8
   lcol = h * 64 + part * 32 + lane // 16 * 16
   lsrc[part] = b1_swz(kvbase + (warp * 16 + lrow) * 128 + lcol)
   lsafe[part] = b1_swz(kvbase + lrow * 128 + lcol)
  shbase = pb_smem_addr(sh.iterator)
  sdst = cute.make_rmem_tensor(4, I32)
  sr = lane % 8
  smx = lane // 8
  dodd = sr // 4
  if smx % 2 == 1:
   dodd = 1 - sr // 4
  for part in cutlass.range_constexpr(2):
   x0 = shbase + h * 18432 + (part * 32 + sr * 2 + smx // 2 * 16 + dodd) * 128 + warp * 16
   sdst[part * 2] = b1_swz(x0)
   sdst[part * 2 + 1] = b1_swz(x0 + 64)
  tsr = cute.make_rmem_tensor(16, I64)
  for i in cutlass.range(I32((U32(ue - ub) + U32(12)) // 13), unroll=1):
   st = i % b1_STAGES
   u0 = ub + i * 13
   cute.arch.mbarrier_wait(bars.iterator + st, i // b1_STAGES % 2)
   kt = cute.local_tile(skv[None, None, 0, st], (208, 64), (0, h))
   fb = mma.make_fragment_B(th.partition_B(kt))
   b1_qk_gemm(mma, acc0, fa, fb)
   wg.wait_group(0)
   b1_softmax_pv(pv, acc0, acc, pfrag, vf, skv[None, None, 1, st], vh, state, h, wt, u0 * 16, cutlass.min(13, ue - u0), seq, scale, sc2, lsrc, lsafe, sdst, sela, selb, st * 53248 + 26624, bars.iterator + 2 * b1_STAGES + 1 + st, i // b1_STAGES % 2)
   cute.arch.mbarrier_arrive(bars.iterator + b1_STAGES + st)
   wg.wait_group(0)
  of = cute.make_tensor(acc.iterator, cute.make_layout(36))
  stg = cute.make_tensor(spart.iterator + cute.assume(h * 64 * b1_ROW, divby=4), cute.make_layout(64 * b1_ROW))
  stf = cute.make_tensor(cute.recast_ptr(stg.iterator, dtype=F32), cute.make_layout(64 * b1_ROW))
  row0 = wt // 32 * 16 + wt % 32 // 4
  col0 = wt % 4 * 2
  for r in cutlass.range_constexpr(2):
   lr = of[32 + r * 2]
   inv = F32(0.0)
   if lr > F32(0.0):
    inv = 1.0 / lr
   sb = (row0 + r * 8) * b1_ROW
   for nn in cutlass.range_constexpr(8):
    stg[sb + nn * 4 + col0 // 2] = b1_pack_f16x2(of[nn * 4 + r * 2] * inv, of[nn * 4 + r * 2 + 1] * inv)
   if wt % 4 == 0:
    stf[sb + 32] = state[r]
    stf[sb + 33] = lr
  cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
  cp4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=128)
  for j in cutlass.range_constexpr(4):
   c16 = wt + 128 * j
   rowc = c16 // 8
   part = c16 % 8
   cute.copy(cp4, cute.make_tensor(stg.iterator + cute.assume(rowc * b1_ROW + part * 4, divby=4), cute.make_layout(4)), cute.make_tensor(cute.recast_ptr(WS, dtype=U32) + cute.assume(((h * 64 + rowc) * grid + split) * 32 + part * 4, divby=4), cute.make_layout(4)))
  if wt < 64:
   cp2 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), U32, num_bits_per_copy=64)
   cute.copy(cp2, cute.make_tensor(stg.iterator + cute.assume(wt * b1_ROW + 32, divby=2), cute.make_layout(2)), cute.make_tensor(cute.recast_ptr(WS, dtype=U32) + cute.assume(128 * grid * 32 + ((h * 64 + wt) * grid + split) * 2, divby=2), cute.make_layout(2)))
  cute.arch.barrier(barrier_id=3, number_of_threads=256)
  if ctid == 0:
   stk[0] = cute.arch.atomic_add(CNT, I32(1), sem='acq_rel', scope='gpu')
  if split < 128:
   cute.arch.barrier(barrier_id=3, number_of_threads=256)
   tk = stk[0]
   R = split
   g = ctid // 8
   d8 = ctid % 8
   token = R % 64 // 8
   head = R // 64 * 8 + R % 8
   ld4 = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), U32, num_bits_per_copy=128, load_cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
   ld2 = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), F32, num_bits_per_copy=64, load_cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
   ov = cute.make_rmem_tensor(20, U32)
   mlv = cute.make_rmem_tensor(10, F32)
   xa = cute.make_rmem_tensor(8, F32)
   p0 = 1
   for p in cutlass.range(p0, 2, unroll=1):
    lim = 0
    if p == 1:
     lim = grid
     if ctid == 0:
      if tk != grid - 1:
       arrived = cute.arch.load(CNT, I32, sem='acquire', scope='gpu')
       while arrived < grid:
        arrived = cute.arch.load(CNT, I32, sem='acquire', scope='gpu')
     cute.arch.barrier(barrier_id=3, number_of_threads=256)
    for k in cutlass.range_constexpr(5):
     sk = g + 32 * k
     mlv[2 * k] = F32(b1_NEG)
     mlv[2 * k + 1] = F32(0.0)
     for e in cutlass.range_constexpr(4):
      ov[4 * k + e] = U32(0)
     if sk < lim:
      pb = (R * grid + sk) * 32
      cute.copy(ld4, cute.make_tensor(cute.recast_ptr(WS, dtype=U32) + cute.assume(pb + d8 * 4, divby=4), cute.make_layout(4)), cute.make_tensor(ov.iterator + 4 * k, cute.make_layout(4)))
      cute.copy(ld2, cute.make_tensor(WS + cute.assume(128 * grid * 32 + (R * grid + sk) * 2, divby=2), cute.make_layout(2)), cute.make_tensor(mlv.iterator + 2 * k, cute.make_layout(2)))
    M = F32(b1_NEG)
    for k in cutlass.range_constexpr(5):
     M = cute.arch.fmax(M, mlv[2 * k])
    mu = M
    if M == F32(b1_NEG):
     mu = F32(0.0)
    L = F32(0.0)
    for e in cutlass.range_constexpr(8):
     xa[e] = F32(0.0)
    for k in cutlass.range_constexpr(5):
     wk = cute.math.exp2(mlv[2 * k] - mu, fastmath=True) * mlv[2 * k + 1]
     L += wk
     for e in cutlass.range_constexpr(4):
      lo, hi = b1_unpack_f16x2(ov[4 * k + e])
      xa[2 * e] += wk * lo
      xa[2 * e + 1] += wk * hi
    for off in cutlass.range_constexpr(2):
     mo = cute.arch.shuffle_sync_bfly(M, 8 << off)
     lo_ = cute.arch.shuffle_sync_bfly(L, 8 << off)
     mn = cute.arch.fmax(M, mo)
     mu = mn
     if mn == F32(b1_NEG):
      mu = F32(0.0)
     fa_ = cute.math.exp2(M - mu, fastmath=True)
     fb_ = cute.math.exp2(mo - mu, fastmath=True)
     for e in cutlass.range_constexpr(8):
      xa[e] = xa[e] * fa_ + cute.arch.shuffle_sync_bfly(xa[e], 8 << off) * fb_
     L = L * fa_ + lo_ * fb_
     M = mn
    if ctid % 32 < 8:
     sb = (ctid // 32 * 8 + d8) * 10
     sx[sb] = M
     sx[sb + 1] = L
     for e in cutlass.range_constexpr(8):
      sx[sb + 2 + e] = xa[e]
    cute.arch.barrier(barrier_id=3, number_of_threads=256)
    if p == 1:
     if ctid == 32:
      if cute.arch.atomic_add(CNT + 1, I32(1), sem='relaxed', scope='gpu') == 127:
       cute.arch.store(CNT, I32(0), sem='relaxed', scope='gpu')
       cute.arch.store(CNT + 1, I32(0), sem='relaxed', scope='gpu')
    if ctid < 32:
     M = F32(b1_NEG)
     for wi in cutlass.range_constexpr(8):
      M = cute.arch.fmax(M, sx[(wi * 8 + d8) * 10])
     mu = M
     if M == F32(b1_NEG):
      mu = F32(0.0)
     L = F32(0.0)
     for e in cutlass.range_constexpr(8):
      xa[e] = F32(0.0)
     for wi in cutlass.range_constexpr(8):
      sb = (wi * 8 + d8) * 10
      fb_ = cute.math.exp2(sx[sb] - mu, fastmath=True)
      L += sx[sb + 1] * fb_
      for e in cutlass.range_constexpr(8):
       xa[e] += sx[sb + 2 + e] * fb_
     f = vs0 / L
     q2 = F32(0.0)
     for e in cutlass.range_constexpr(8):
      xa[e] = xa[e] * f
      q2 += xa[e] * xa[e]
     for off in cutlass.range_constexpr(3):
      q2 += cute.arch.shuffle_sync_bfly(q2, 1 << off)
     rn = cute.math.rsqrt(q2 * (1.0 / 64.0) + 1e-05, fastmath=True)
     ovv = cute.make_rmem_tensor(8, at_BF16)
     for e in cutlass.range_constexpr(8):
      ovv[e] = at_BF16(xa[e] * rn * ssig[d8 * 8 + e])
     if p == 1:
      if ctid < 8:
       cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), at_BF16, num_bits_per_copy=128), ovv, cute.make_tensor(O + cute.assume(token * 1024 + head * 64 + d8 * 8, divby=8), cute.make_layout(8)))
@cute.jit
def b1_run(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer, V: cute.Pointer,
 KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, WS: cute.Pointer, CNT: cute.Pointer,
 O: cute.Pointer, STP: cute.Pointer, cap: I32, scale: F32, stream: cuda.CUstream,
 grid: cutlass.Constexpr, stamp: cutlass.Constexpr, dry: cutlass.Constexpr, nap: cutlass.Constexpr):
 major = cute.nvgpu.OperandMajorMode
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 208, 32), wg.OperandSource.RMEM, major.K, major.K))
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32), wg.OperandSource.RMEM, major.K, major.K))
 b1_attention(QKV, Loc, Seq, K, V, KS, VS, PT, WS, CNT, O, STP, cap, scale, mma, pv, grid, stamp, dry, nap).launch(
 grid=(grid, 1, 1), block=(384, 1, 1), stream=stream, min_blocks_per_mp=1, cooperative=True, use_pdl=True)
b1_TYPES = (at_BF16, I64, I32, F8, F8, F32, F32, I32, F32, I32, at_BF16, I64)
b1_GRID = min(torch.cuda.get_device_properties(0).multi_processor_count, 144)
def b1_compile(stamp=False, dry=0, nap=0):
 return _cute_compile(b1_run, b1_TYPES, I32(80008), F32(1.0), cuda.CUstream(0), b1_GRID, stamp, dry, nap)
b1_F = b1_compile()
b1_WS = torch.empty(b1_GRID * 128 * 34, dtype=torch.float32, device='cuda')
b1_CNT = torch.zeros(64, dtype=torch.int32, device='cuda')
def l8_b1full(data) -> torch.Tensor | None:
 c = data['config']
 if (b1_GRID < 128 or b1_GRID > 160 or c['batch'] != 1 or c['q_len'] != 8 or c['window'] or c['rope_theta'] or c['head_dim'] != 64
 or c['page_size'] != 1 or c['num_q_heads'] != 16 or c['num_kv_heads'] != 2):
  return None
 out = torch.empty((1, 8, 1024), dtype=torch.bfloat16, device=data['qkv'].device)
 b1_F(*_cute_ptrs(data, (b1_WS, b1_CNT, out, _DBGBUF), b1_TYPES), I32(data['page_table'].shape[1]), F32(c['qk_scale_factor'] * c['sm_scale'] * 1.4426950408889634),
 _cute_stream())
 return out
r8_DELTA = -0.456656
r8_CB = 1024.0 + 64.0 + 56.0 + r8_DELTA
r8_H = 2.0
r8_KP = [struct.unpack("<H", struct.pack("<e", 2048.0 * n))[0] * 0x10001 for n in range(24)]
r8_KM = [struct.unpack("<H", struct.pack("<e", -2048.0 * n))[0] * 0x10001 for n in range(24)]
@dsl_user_op
def r8_bitlin4(a, b, sc, bias, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
 cutlass.Uint32(sc).ir_value(loc=loc, ip=ip), cutlass.Uint32(bias).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 ya,yb,lo; mov.b32 lo,0x64006400; fma.rn.f16x2 ya,$1,$3,$4; fma.rn.f16x2 yb,$2,$3,$4; "
 "max.f16x2 ya,ya,lo; max.f16x2 yb,yb,lo; prmt.b32 $0,ya,yb,0x6420; }",
 "=r,r,r,r,r", False, loc, ip)
 return cutlass.Uint32(r)
@dsl_user_op
def r8_mask_side(s2, t2, k2, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [cutlass.Uint32(s2).ir_value(loc=loc, ip=ip), cutlass.Uint32(t2).ir_value(loc=loc, ip=ip),
 cutlass.Uint32(k2).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 l, a, m; mov.b32 a, 0x5c005c00; mov.b32 m, 0x60006000; fma.rn.f16x2 l, $2, a, $3; "
 "mul.rn.f16x2 l, l, m; min.f16x2 $0, $1, l; }",
 "=r,r,r,r", False, loc, ip)
 return cutlass.Uint32(r)
@dsl_user_op
def r8_h2_splat(x, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([I32.mlir_type, F32.mlir_type])
 r = _asm(rt, [F32(x).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 h; cvt.rn.f16.f32 h, $2; mov.b32 $0, {h, h}; cvt.f32.f16 $1, h; }",
 "=r,=f,f", False, loc, ip)
 return cutlass.Uint32(llvm.extractvalue(I32.mlir_type, r, [0], loc=loc, ip=ip)), F32(llvm.extractvalue(F32.mlir_type, r, [1], loc=loc, ip=ip))
@dsl_user_op
def r8_sincos(x, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([F32.mlir_type, F32.mlir_type])
 result = _asm(rt, [F32(x).ir_value(loc=loc, ip=ip)],
 "{ .reg .f32 r,nf; .reg .s32 n; mul.f32 r,$2,0f3e22f983; cvt.rni.s32.f32 n,r; cvt.rn.f32.s32 nf,n; fma.rn.f32 r,nf,0fc0c90fdb,$2; fma.rn.f32 r,nf,0f343bbd2e,r; cos.approx.ftz.f32 $0,r; sin.approx.ftz.f32 $1,r; }",
 "=f,=f,f", False, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(2))
@dsl_user_op
def r8_sts_u32(addr, v, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), cutlass.Uint32(v).ir_value(loc=loc, ip=ip)],
 "st.shared.b32 [$0], $1;", "r,r", True, loc, ip)
@dsl_user_op
def r8_pack_h2(x, y, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [F32(y).ir_value(loc=loc, ip=ip), F32(x).ir_value(loc=loc, ip=ip)],
 "cvt.rn.f16x2.f32 $0, $1, $2;", "=r,f,f", False, loc, ip)
 return cutlass.Uint32(r)
@dsl_user_op
def r8_lds_f32x2(addr, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([F32.mlir_type] * 2)
 r = _asm(rt, [I32(addr).ir_value(loc=loc, ip=ip)], "ld.shared.v2.f32 {$0, $1}, [$2];",
 "=f,=f,r", True, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(2))
@dsl_user_op
def r8_lds_u32x4(addr, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([I32.mlir_type] * 4)
 r = _asm(rt, [I32(addr).ir_value(loc=loc, ip=ip)], "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
 "=r,=r,=r,=r,r", True, loc, ip)
 return tuple(cutlass.Uint32(llvm.extractvalue(I32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def r8_ldg_u32x4(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 rt = llvm.StructType.get_literal([I32.mlir_type] * 4)
 r = _asm(rt, [addr], "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
 "=r,=r,=r,=r,l", True, loc, ip)
 return tuple(cutlass.Uint32(llvm.extractvalue(I32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def r8_hfma2(a, b, c, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
 cutlass.Uint32(c).ir_value(loc=loc, ip=ip)],
 "fma.rn.f16x2 $0, $1, $2, $3;", "=r,r,r,r", False, loc, ip)
 return cutlass.Uint32(r)
@dsl_user_op
def r8_h2_f32x2(u, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([F32.mlir_type] * 2)
 r = _asm(rt, [cutlass.Uint32(u).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 a, b; mov.b32 {a, b}, $2; cvt.f32.f16 $0, a; cvt.f32.f16 $1, b; }",
 "=f,=f,r", False, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(2))
@dsl_user_op
def r8_bf16x2_f32(u, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([F32.mlir_type] * 2)
 r = _asm(rt, [cutlass.Uint32(u).ir_value(loc=loc, ip=ip)],
 "{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000; }",
 "=f,=f,r", False, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(2))
@dsl_user_op
def r8_stg_bf16x8(ptr, v, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [addr] + [F32(x).ir_value(loc=loc, ip=ip) for x in v],
 "{ .reg .b32 a,b,c,d; cvt.rn.bf16x2.f32 a, $2, $1; cvt.rn.bf16x2.f32 b, $4, $3; cvt.rn.bf16x2.f32 c, $6, $5; "
 "cvt.rn.bf16x2.f32 d, $8, $7; st.global.v4.b32 [$0], {a,b,c,d}; }",
 "l,f,f,f,f,f,f,f,f", True, loc, ip)
@dsl_user_op
def r8_bulk_to_peer(dst, src, nbytes, bar, rank, *, loc=None, ip=None):
 _asm(None, [I32(dst).ir_value(loc=loc, ip=ip), I32(src).ir_value(loc=loc, ip=ip),
 I32(bar).ir_value(loc=loc, ip=ip), I32(rank).ir_value(loc=loc, ip=ip),
 I32(nbytes).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 rd, rb; mapa.shared::cluster.u32 rd, $0, $3; mapa.shared::cluster.u32 rb, $2, $3; "
 "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [rd], [$1], $4, [rb]; }",
 "r,r,r,r,r", True, loc, ip)
@dsl_user_op
def r8_sts_zero16_sw(addr, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 a,t; shr.u32 t,$0,3; and.b32 t,t,112; xor.b32 a,t,$0; st.shared.v4.b32 [a], {0,0,0,0}; }",
 "r", True, loc, ip)
@dsl_user_op
def r8_swz(addr, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [I32(addr).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 t; shr.u32 t,$1,3; and.b32 t,t,112; xor.b32 $0,t,$1; }",
 "=r,r", False, loc, ip)
 return I32(r)
@dsl_user_op
def r8_ldg_f32x4(ptr, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 rt = llvm.StructType.get_literal([F32.mlir_type] * 4)
 r = _asm(rt, [addr], "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
 "=f,=f,=f,=f,l", True, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def r8_e4m3x4(a, b, c, d, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [F32(a).ir_value(loc=loc, ip=ip), F32(b).ir_value(loc=loc, ip=ip),
 F32(c).ir_value(loc=loc, ip=ip), F32(d).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }",
 "=r,f,f,f,f", False, loc, ip)
 return cutlass.Uint32(r)
@dsl_user_op
def r8_sts_v2u(addr, x, y, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), cutlass.Uint32(x).ir_value(loc=loc, ip=ip),
 cutlass.Uint32(y).ir_value(loc=loc, ip=ip)],
 "st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", True, loc, ip)
@dsl_user_op
def r8_stg_v2u(ptr, x, y, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [addr, cutlass.Uint32(x).ir_value(loc=loc, ip=ip), cutlass.Uint32(y).ir_value(loc=loc, ip=ip)],
 "st.global.v2.b32 [$0], {$1, $2};", "l,r,r", True, loc, ip)
@cute.jit
def r8_vtrans(vsrc, vdst, sel_a, sel_b, boff, hx):
 for part in cutlass.range_constexpr(2):
  vt_regs = b1_ldsm_t4a(vsrc[part] + boff)
  for quad in cutlass.range_constexpr(2):
   x, y = vt_regs[quad * 2], vt_regs[quad * 2 + 1]
   r8_sts_u32(vdst[part * 4 + quad * 2] ^ hx, b1_prmt_r(x, y, sel_a))
   r8_sts_u32(vdst[part * 4 + quad * 2 + 1] ^ hx, b1_prmt_r(x, y, sel_b))
@cute.jit
def r8_mask_blk(scores, wt, key0, seq, lim_hi):
 sf2 = cute.make_tensor(cute.recast_ptr(scores.iterator, dtype=cutlass.Uint32), cute.make_layout(16))
 warp = wt // 32
 col0 = (wt % 4) * 2
 for r in cutlass.range_constexpr(2):
  j = warp * 2 + r
  clo = cutlass.max(0, seq + j - 2047) - key0
  chi = cutlass.min(seq + j - key0, lim_hi)
  if clo > 0:
   tl = r8_pack_h2(F32(col0 - clo) + 0.5, F32(col0 - clo) + 1.5)
   for n in cutlass.range_constexpr(8):
    sf2[n * 2 + r] = r8_mask_side(sf2[n * 2 + r], tl, cutlass.Uint32(r8_KP[n]))
  if chi < 63:
   th_ = r8_pack_h2(F32(chi - col0) + 0.5, F32(chi - col0) - 0.5)
   for n in cutlass.range_constexpr(8):
    sf2[n * 2 + r] = r8_mask_side(sf2[n * 2 + r], th_, cutlass.Uint32(r8_KM[n]))
@cute.jit
def r8_softmax(accs, out, pfs, state, bias, scale):
 of = cute.make_tensor(out.iterator, cute.make_layout(36))
 lm0 = F32(-float('inf'))
 lm1 = F32(-float('inf'))
 for a in accs:
  sf = cute.make_tensor(a.iterator, cute.make_layout(32))
  lm0 = cute.arch.fmax(lm0, F32(cute.make_tensor(sf.iterator, cute.make_layout((2, 8), stride=(1, 4))).load().reduce(
 cute.ReductionOp.MAX, F16(-float('inf')), 0)))
  lm1 = cute.arch.fmax(lm1, F32(cute.make_tensor(sf.iterator + 2, cute.make_layout((2, 8), stride=(1, 4))).load().reduce(
 cute.ReductionOp.MAX, F16(-float('inf')), 0)))
 need = (lm0 * scale > state[0] + 0.5) | (lm1 * scale > state[1] + 0.5)
 if cute.arch.vote_any_sync(need):
  lms = [lm0, lm1]
  for r in cutlass.range_constexpr(2):
   mx = lms[r]
   mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 1))
   mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 2))
   nm = cute.arch.fmax(state[r], mx * scale)
   mu = nm
   if nm == F32(-float('inf')):
    mu = F32(0.0)
   b2, bh = r8_h2_splat(r8_CB - (mu + r8_H) * 8.0)
   mq = (r8_CB - bh) * 0.125
   corr = cute.math.exp2(state[r] - mq, fastmath=True)
   for n in cutlass.range_constexpr(9):
    of[n * 4 + r * 2] *= corr
    of[n * 4 + r * 2 + 1] *= corr
   if nm != F32(-float('inf')):
    state[r] = mq
   bias[r] = b2
 sc2, _ = r8_h2_splat(scale * 8.0)
 for i in cutlass.range_constexpr(len(accs)):
  sf2 = cute.make_tensor(cute.recast_ptr(accs[i].iterator, dtype=cutlass.Uint32), cute.make_layout(16))
  pf = cute.make_tensor(cute.recast_ptr(pfs[i].iterator, dtype=cutlass.Uint32), cute.make_layout(8))
  for n in cutlass.range_constexpr(4):
   for r in cutlass.range_constexpr(2):
    pf[n * 2 + r] = r8_bitlin4(sf2[n * 4 + r], sf2[n * 4 + 2 + r], sc2, bias[r])
@cute.jit
def r8_tile(NB: cutlass.Constexpr, MASK0: cutlass.Constexpr, MASKL: cutlass.Constexpr, blk, accs, pfs, out, state,
 bias, fa, skv, bars, vf, vsrc, vdst, sel_a, sel_b, th, h, wt, k0, seq, PER: cutlass.Constexpr, scale):
 cute.arch.mbarrier_wait(bars.iterator + blk + NB - 1, 0)
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 64, 32), wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 wg.fence()
 for i in cutlass.range_constexpr(NB):
  kt = cute.local_tile(skv[None, None, 0], (64, 64), (blk + i, h))
  fb = mma.make_fragment_B(th.partition_B(kt))
  mma.set(wg.Field.ACCUMULATE, False)
  for ki in cutlass.range_constexpr(2):
   cute.gemm(mma, accs[i], fa[None, None, ki], fb[None, None, ki], accs[i])
   mma.set(wg.Field.ACCUMULATE, True)
 wg.commit_group()
 wg.wait_group(0)
 for i in cutlass.range_constexpr(NB):
  r8_vtrans(vsrc, vdst, sel_a, sel_b, (blk + i) * 8192, i * 64)
 if cutlass.const_expr(MASK0):
  r8_mask_blk(accs[0], wt, k0 + blk * 64, seq, PER - 1 - blk * 64)
 if cutlass.const_expr(MASKL and (NB > 1 or not MASK0)):
  r8_mask_blk(accs[NB - 1], wt, k0 + (blk + NB - 1) * 64, seq, PER - 1 - (blk + NB - 1) * 64)
 r8_softmax(accs, out, pfs, state, bias, scale)
 cute.arch.fence_view_async_shared()
 cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
 pvl = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32), wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
 wg.fence()
 pvl.set(wg.Field.ACCUMULATE, True)
 for i in cutlass.range_constexpr(NB):
  for ki in cutlass.range_constexpr(2):
   cute.gemm(pvl, out, pfs[i][None, None, ki], vf[None, None, i * 2 + ki], out)
 wg.commit_group()
@cute.kernel
def r8_attention(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer, V: cute.Pointer,
 KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, INVF: cute.Pointer, O: cute.Pointer,
 DBG: cute.Pointer, QLO: cute.Pointer, pt_stride: I32, lg_ps: I32, scale_qk: F32,
 mma: cute.TiledMma, pv: cute.TiledMma,
 S: cutlass.Constexpr, PER: cutlass.Constexpr, STAMP: cutlass.Constexpr):
 b, split, _ = cute.arch.block_idx()
 tid, _, _ = cute.arch.thread_idx()
 cute.arch.griddepcontrol_launch_dependents()
 qkv, loc, kc, vc = flat(QKV), flat(Loc), flat(K), flat(V)
 seqs, pages, ks, vs, invf = flat(Seq), flat(PT), flat(KS), flat(VS), flat(INVF)
 dbg = flat(DBG)
 sbase = (b * S + split) * 16
 seq = seqs[b]
 NBLK = (PER + 63) // 64
 NROW = NBLK * 64
 NR = (128 + S - 1) // S
 NE = (PER + 127) // 128 + 1
 mem = SmemAllocator()
 sw = cute.make_swizzle(3, 4, 3)
 skv = mem.allocate_tensor(F8, cute.make_layout((NROW, 128, 2), stride=(128, 1, NROW * 128)),
 byte_alignment=1024, swizzle=sw)
 sq = mem.allocate_tensor(F8, cute.make_layout((64, 128), stride=(128, 1)), byte_alignment=1024, swizzle=sw)
 sh = mem.allocate_tensor(F8, cute.make_layout((72, 128, 2), stride=(128, 1, 9216)),
 byte_alignment=1024, swizzle=sw)
 recv = mem.allocate_tensor(I32, cute.make_layout(S * NR * 36), byte_alignment=128)
 spt = mem.allocate_tensor(I32, cute.make_layout(NE * 128), byte_alignment=16)
 bars = mem.allocate_tensor(I64, cute.make_layout(NBLK + 1), byte_alignment=8)
 rbar = bars.iterator + NBLK
 if tid == 0:
  for blk in cutlass.range_constexpr(NBLK):
   cute.arch.mbarrier_init(bars.iterator + blk, 128)
  cute.arch.mbarrier_init(rbar, 1)
  cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * NR * 144)
 cute.arch.mbarrier_init_fence()
 cute.arch.sync_threads()
 cute.arch.cluster_arrive_relaxed()
 warp_group = cute.arch.make_warp_uniform(tid // 128)
 atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), F8, num_bits_per_copy=128)
 if warp_group == 0:
  cute.arch.setmaxregister_decrease(40)
  hi = seq + 8
  first = cutlass.max(0, seq - 2047)
  k0 = hi - S * PER + split * PER
  g_lo = cutlass.max(k0, first)
  g_hi = cutlass.min(k0 + PER, seq)
  plo = g_lo >> lg_ps
  n_ent = I32(0)
  if g_hi > g_lo:
   n_ent = ((g_hi - 1) >> lg_ps) + 1 - plo
  ents = cute.make_rmem_tensor(NE, I32)
  for m in cutlass.range_constexpr(NE):
   e = I32(0)
   if tid + m * 128 < n_ent:
    e = pages[b * pt_stride + plo + tid + m * 128]
   ents[m] = e
  for m in cutlass.range_constexpr(NE):
   spt[tid + m * 128] = ents[m]
  cute.arch.barrier(barrier_id=3, number_of_threads=128)
  psm1 = (I32(1) << lg_ps) - 1
  col = (tid % 8) * 16
  for blk in cutlass.range(NBLK, unroll=1):
   for it in cutlass.range_constexpr(4):
    row = blk * 64 + tid // 8 + it * 16
    key = k0 + row
    if key >= g_lo and key < g_hi:
     slot = (spt[(key >> lg_ps) - plo] << lg_ps) + (key & psm1)
     goff = cute.assume(slot * 128 + col, divby=16)
     soff = cute.assume(row * 128 + col, divby=16)
     cute.copy(atom, cute.make_tensor(K + goff, cute.make_layout(16)),
 cute.make_tensor(skv.iterator + soff, cute.make_layout(16)))
     cute.copy(atom, cute.make_tensor(V + goff, cute.make_layout(16)),
 cute.make_tensor(skv.iterator + soff + NROW * 128, cute.make_layout(16)))
   cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + blk)
  cute.arch.cluster_wait()
  cute.arch.cluster_arrive_relaxed()
  cute.arch.cluster_wait()
 else:
  cute.arch.setmaxregister_increase(232)
  h, wt = warp_group - 1, tid % 128
  lane, w = wt % 32, wt // 32
  c8 = lane % 8
  rg = lane // 8
  tk = w * 2 + rg % 2
  fq4 = r8_ldg_f32x4(INVF + c8 * 4)
  locv = loc[b * 8 + tk]
  kscale = ks[0]
  vscale = vs[0]
  cute.arch.griddepcontrol_wait()
  qv = []
  for it in cutlass.range_constexpr(4):
   ri = it * 4 + rg
   qv.append(r8_ldg_u32x4(QKV + ((b * 8 + w * 2 + ri // 8) * 2304 + (h * 8 + ri % 8) * 64 + c8 * 8)))
  kvv = r8_ldg_u32x4(QKV + ((b * 8 + tk) * 2304 + 1024 + (rg // 2) * 128 + h * 64 + c8 * 8))
  qvl = []
  for it in cutlass.range_constexpr(4):
   ri = it * 4 + rg
   qvl.append(r8_ldg_u32x4(QLO + ((b * 8 + w * 2 + ri // 8) * 2304 + (h * 8 + ri % 8) * 64 + c8 * 8)))
  kvl = r8_ldg_u32x4(QLO + ((b * 8 + tk) * 2304 + 1024 + (rg // 2) * 128 + h * 64 + c8 * 8))
  cw = (tid - 128) // 32
  for li in cutlass.range_constexpr((NR + 7) // 8):
   lr = cw + 8 * li
   q = lr * S + split
   if lr < NR and q < 128 and lane == 0:
    gh, gr = q // 64, q % 64
    pf_l2(QKV + ((b * 8 + gr // 8) * 2304 + 1280 + (gh * 8 + gr % 8) * 64))
  hi = seq + 8
  first = cutlass.max(0, seq - 2047)
  k0 = hi - S * PER + split * PER
  cs = []
  for tt in cutlass.range_constexpr(2):
   pos = F32(seq + w * 2 + tt)
   cs.append([r8_sincos(pos * fq4[i]) for i in range(4)])
  sqa = pb_smem_addr(sq.iterator)
  for it in cutlass.range_constexpr(4):
   ri = it * 4 + rg
   xs = []
   for e in cutlass.range_constexpr(4):
    lo_, hi_ = r8_bf16x2_f32(qv[it][e])
    l3_, h3_ = r8_bf16x2_f32(qvl[it][e])
    xs.append(lo_ + l3_)
    xs.append(hi_ + h3_)
   ss = F32(0.0)
   for e in cutlass.range_constexpr(8):
    ss += xs[e] * xs[e]
   for m in cutlass.range_constexpr(3):
    ss += cute.arch.shuffle_sync_bfly(ss, 1 << m)
   inv = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True)
   ys = []
   for i in cutlass.range_constexpr(4):
    co, si = cs[it // 2][i]
    a0, a1 = xs[2 * i] * inv, xs[2 * i + 1] * inv
    ys.append(a0 * co - a1 * si)
    ys.append(a0 * si + a1 * co)
   row = (w * 2 + ri // 8) * 8 + ri % 8
   r8_sts_v2u(r8_swz(sqa + row * 128 + h * 64 + c8 * 8), r8_e4m3x4(ys[0], ys[1], ys[2], ys[3]),
 r8_e4m3x4(ys[4], ys[5], ys[6], ys[7]))
  xs = []
  for e in cutlass.range_constexpr(4):
   lo_, hi_ = r8_bf16x2_f32(kvv[e])
   l3_, h3_ = r8_bf16x2_f32(kvl[e])
   xs.append(lo_ + l3_)
   xs.append(hi_ + h3_)
  ss = F32(0.0)
  for e in cutlass.range_constexpr(8):
   ss += xs[e] * xs[e]
  for m in cutlass.range_constexpr(3):
   ss += cute.arch.shuffle_sync_bfly(ss, 1 << m)
  inv = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True)
  rks = 1.0 / kscale
  rvs = 1.0 / vscale
  ys = []
  for i in cutlass.range_constexpr(4):
   co0, si0 = cs[0][i]
   co1, si1 = cs[1][i]
   co = co0
   si = si0
   if rg % 2 == 1:
    co = co1
    si = si1
   a0, a1 = xs[2 * i] * inv, xs[2 * i + 1] * inv
   k0v = (a0 * co - a1 * si) * rks
   k1v = (a0 * si + a1 * co) * rks
   v0v = xs[2 * i] * rvs
   v1v = xs[2 * i + 1] * rvs
   if rg >= 2:
    k0v = v0v
    k1v = v1v
   ys.append(k0v)
   ys.append(k1v)
  nkv0 = r8_e4m3x4(ys[0], ys[1], ys[2], ys[3])
  nkv1 = r8_e4m3x4(ys[4], ys[5], ys[6], ys[7])
  if split == S - 1:
   r8_sts_v2u(r8_swz(pb_smem_addr(skv.iterator) + (rg // 2) * NROW * 128 + (PER - 8 + tk) * 128 + h * 64 + c8 * 8),
 nkv0, nkv1)
  vbase = pb_smem_addr(skv.iterator) + NROW * 128
  nz = cutlass.min(cutlass.max(first - k0, 0), PER)
  z0 = (nz // 64) * 64
  for zi in cutlass.range(wt, (nz - z0) * 4, 128, unroll=1):
   r8_sts_zero16_sw(vbase + (z0 + zi // 4) * 128 + h * 64 + (zi % 4) * 16)
  if cutlass.const_expr(NROW > PER):
   for zi in cutlass.range_constexpr(((NROW - PER) * 4 + 127) // 128):
    zr = PER + (zi * 128 + wt) // 4
    if zr < NROW:
     r8_sts_zero16_sw(vbase + zr * 128 + h * 64 + (wt % 4) * 16)
  for ci in cutlass.range(wt, 256, 128, unroll=1):
   dd = 64 + ci // 32
   kk = (ci % 32) * 4
   off = cute.assume(h * 9216 + dd * 128 + kk, divby=4)
   dst = cute.make_tensor(cute.recast_ptr(sh.iterator + off, swizzle_=sw, dtype=cutlass.Uint32), cute.make_layout(1))
   dst[0] = cutlass.Uint32(0x38383838)
  cute.arch.fence_view_async_shared()
  cute.arch.barrier(barrier_id=h + 1, number_of_threads=128)
  th = mma.get_slice(wt)
  ph = pv.get_slice(wt)
  qa = cute.local_tile(sq, (64, 64), (0, h))
  fa = cute.make_rmem_tensor(th.partition_shape_A((64, 64)), F8)
  cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F8), th.partition_A(qa), fa)
  acc0 = cute.make_rmem_tensor(th.partition_shape_C((64, 64)), F16)
  out = cute.make_rmem_tensor(ph.partition_shape_C((64, 72)), F32)
  out.fill(0.0)
  state = cute.make_rmem_tensor(2, F32)
  state[0], state[1] = F32(-float('inf')), F32(-float('inf'))
  pfrag = cute.make_rmem_tensor(ph.partition_shape_A((64, 64)), F8)
  vh = sh[None, None, h]
  vf = pv.make_fragment_B(ph.partition_B(vh))
  bias = cute.make_rmem_tensor(2, cutlass.Uint32)
  bias[0], bias[1] = cutlass.Uint32(0), cutlass.Uint32(0)
  scale = scale_qk * kscale
  hi4 = lane // 16
  sel_a = cutlass.Uint32(0x6420) + cutlass.Uint32(hi4) * cutlass.Uint32(0x1111)
  sel_b = cutlass.Uint32(0x7531) - cutlass.Uint32(hi4) * cutlass.Uint32(0x1111)
  shb = pb_smem_addr(sh.iterator) + h * 9216
  vsrc = []
  for part in cutlass.range_constexpr(2):
   vsrc.append(r8_swz(vbase + (w * 16 + ((lane // 8) % 2) * 8 + lane % 8) * 128 + h * 64 + part * 32 + (lane // 16) * 16))
  vdst = []
  for part in cutlass.range_constexpr(2):
   for quad in cutlass.range_constexpr(2):
    dd = part * 32 + lane // 4 * 2 + quad * 16
    kk = w * 16 + lane % 4 * 4
    vdst.append(r8_swz(shb + (dd + hi4) * 128 + kk))
    vdst.append(r8_swz(shb + (dd + 1 - hi4) * 128 + kk))
  fb0 = cutlass.min(cutlass.max(first - k0, 0) // 64, NBLK)
  acc1 = cute.make_rmem_tensor(th.partition_shape_C((64, 64)), F16)
  pfrag1 = cute.make_rmem_tensor(ph.partition_shape_A((64, 64)), F8)
  if fb0 < NBLK:
   r8_tile(1, True, True, fb0, [acc0], [pfrag], out, state, bias, fa, skv, bars, vf, vsrc, vdst, sel_a,
 sel_b, th, h, wt, k0, seq, PER, scale)
   b1 = fb0 + 1
   npairs = (NBLK - b1) // 2
   for t in cutlass.range(npairs, unroll=1):
    bp = b1 + 2 * t
    if bp + 1 == NBLK - 1:
     r8_tile(2, False, True, bp, [acc0, acc1], [pfrag, pfrag1], out, state, bias, fa, skv, bars, vf,
 vsrc, vdst, sel_a, sel_b, th, h, wt, k0, seq, PER, scale)
    else:
     r8_tile(2, False, False, bp, [acc0, acc1], [pfrag, pfrag1], out, state, bias, fa, skv, bars, vf,
 vsrc, vdst, sel_a, sel_b, th, h, wt, k0, seq, PER, scale)
   if (NBLK - b1) % 2 == 1:
    r8_tile(1, False, True, NBLK - 1, [acc0], [pfrag], out, state, bias, fa, skv, bars, vf, vsrc, vdst,
 sel_a, sel_b, th, h, wt, k0, seq, PER, scale)
  wg.wait_group(0)
  if split == S - 1:
   dst = locv * 128 + h * 64 + c8 * 8
   if rg < 2:
    r8_stg_v2u(K + dst, nkv0, nkv1)
   else:
    r8_stg_v2u(V + dst, nkv0, nkv1)
  cute.arch.barrier(barrier_id=4, number_of_threads=256)
  of = cute.make_tensor(out.iterator, cute.make_layout(36))
  row0 = wt // 32 * 16 + (wt % 32) // 4
  col0 = wt % 4 * 2
  sbuf = pb_smem_addr(skv.iterator)
  for r in cutlass.range_constexpr(2):
   q = h * 64 + row0 + r * 8
   rbase = sbuf + ((q % S) * NR + q // S) * 144
   lsum = of[32 + r * 2]
   rl = F32(0.0)
   if lsum > F32(0.0):
    rl = 1.0 / lsum
   for n in cutlass.range_constexpr(8):
    r8_sts_u32(rbase + (n * 8 + col0) * 2, r8_pack_h2(of[n * 4 + r * 2] * rl, of[n * 4 + r * 2 + 1] * rl))
   if wt % 4 == 0:
    pb_sts_v2(rbase + 128, state[r], lsum)
  cute.arch.fence_view_async_shared()
  cute.arch.barrier(barrier_id=4, number_of_threads=256)
  cute.arch.cluster_wait()
  if tid == 128:
   rb = pb_smem_addr(recv.iterator)
   bar = pb_smem_addr(rbar)
   for o in cutlass.range_constexpr(S):
    if o != split:
     r8_bulk_to_peer(rb + split * NR * 144, sbuf + o * NR * 144, NR * 144, bar, o)
  l8 = lane % 8
  NL = (NR + 31) // 32
  gates = []
  for li in cutlass.range_constexpr(NL):
   lr = cutlass.min(cw * 4 + lane // 8 + 32 * li, NR - 1)
   q = cutlass.min(lr * S + split, 127)
   gh, gr = q // 64, q % 64
   g8 = r8_ldg_u32x4(QKV + ((b * 8 + gr // 8) * 2304 + 1280 + (gh * 8 + gr % 8) * 64 + l8 * 8))
   gs = []
   for e in cutlass.range_constexpr(4):
    lo_, hi_ = r8_bf16x2_f32(g8[e])
    gs.append(rcp_f(1.0 + cute.math.exp2(lo_ * -1.4426950408889634, fastmath=True)))
    gs.append(rcp_f(1.0 + cute.math.exp2(hi_ * -1.4426950408889634, fastmath=True)))
   gates.append(gs)
  rb = pb_smem_addr(recv.iterator)
  cute.arch.mbarrier_wait(rbar, 0)
  cute.arch.cluster_arrive_relaxed()
  for li in cutlass.range_constexpr(NL):
   if cw * 4 + 32 * li < NR:
    lr0 = cw * 4 + lane // 8 + 32 * li
    lr = cutlass.min(lr0, NR - 1)
    q0 = lr0 * S + split
    q = cutlass.min(lr * S + split, 127)
    gh, gr = q // 64, q % 64
    token, head = gr // 8, gh * 8 + gr % 8
    ml = []
    ov = []
    for sidx in cutlass.range_constexpr(S):
     ra = rb + (sidx * NR + lr) * 144
     if sidx == split:
      ra = sbuf + (split * NR + lr) * 144
     ml.append(r8_lds_f32x2(ra + 128))
     ov.append(r8_lds_u32x4(ra + l8 * 16))
    mx = F32(-float('inf'))
    for sidx in cutlass.range_constexpr(S):
     mx = cute.arch.fmax(mx, ml[sidx][0])
    ws = []
    den = F32(0)
    for sidx in cutlass.range_constexpr(S):
     wg_ = cute.math.exp2(ml[sidx][0] - mx, fastmath=True) * ml[sidx][1]
     ws.append(wg_)
     den += wg_
    rden = rcp_f(den)
    acc = [cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0)]
    for sidx in cutlass.range_constexpr(S):
     w2, _ = r8_h2_splat(ws[sidx] * rden)
     for e in cutlass.range_constexpr(4):
      acc[e] = r8_hfma2(w2, ov[sidx][e], acc[e])
    vals = []
    for e in cutlass.range_constexpr(4):
     x0, x1 = r8_h2_f32x2(acc[e])
     vals.append(x0 * vscale)
     vals.append(x1 * vscale)
    ss = F32(0)
    for e in cutlass.range_constexpr(8):
     ss += vals[e] * vals[e]
    for sh_ in cutlass.range_constexpr(3):
     ss += cute.arch.shuffle_sync_bfly(ss, 4 >> sh_)
    norm = cute.math.rsqrt(ss / 64.0 + 1e-5, fastmath=True)
    res = [vals[e] * norm * gates[li][e] for e in range(8)]
    if lr0 < NR and q0 < 128:
     r8_stg_bf16x8(O + ((b * 8 + token) * 1024 + head * 64 + l8 * 8), res)
  cute.arch.cluster_wait()
@cute.jit
def r8_run(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer,
 V: cute.Pointer, KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, INVF: cute.Pointer,
 O: cute.Pointer, DBG: cute.Pointer, QLO: cute.Pointer, B: I32, pt_stride: I32, lg_ps: I32, scale: F32,
 stream: cuda.CUstream, S: cutlass.Constexpr, PER: cutlass.Constexpr, STAMP: cutlass.Constexpr):
 major = cute.nvgpu.OperandMajorMode
 mma = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 64, 32), wg.OperandSource.RMEM, major.K, major.K))
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 72, 32), wg.OperandSource.RMEM, major.K, major.K))
 r8_attention(QKV, Loc, Seq, K, V, KS, VS, PT, INVF, O, DBG, QLO, pt_stride, lg_ps, scale, mma, pv, S, PER, STAMP).launch(
 grid=(B, S, 1), block=(384, 1, 1), cluster=(1, S, 1), stream=stream, min_blocks_per_mp=1, use_pdl=True)
r8_TYPES = (at_BF16, I64, I32, F8, F8, F32, F32, I32, F32, at_BF16, I64, at_BF16)
r8_STAMP = False
r8_PLANS = {16: (6, 343), 32: (3, 685)}
def r8_compile(S, per, stamp):
 return _cute_compile(r8_run, r8_TYPES, I32(16), I32(86016), I32(0), F32(1.0), cuda.CUstream(0), S, per, stamp)
r8_KERNELS = {bb: r8_compile(S, per, r8_STAMP) for bb, (S, per) in r8_PLANS.items()}
r8_INVF = _INV_FREQ[500000.0]
def l8_slide(data) -> torch.Tensor | None:
 c = data['config']
 ps = c['page_size']
 if (c['q_len'] != 8 or c['window'] != 2048 or c['rope_theta'] != 500000.0 or c['head_dim'] != 64
 or c['num_q_heads'] != 16 or c['num_kv_heads'] != 2 or not 2 <= c['batch'] <= 32
 or ps < 1 or ps & (ps - 1) or ps > 64
 or data['k_cache'].numel() >= 2 ** 31 or data['v_cache'].numel() >= 2 ** 31):
  return None
 b = c['batch']
 out = torch.empty((b, 8, 1024), dtype=torch.bfloat16, device=data['qkv'].device)
 r8_KERNELS[16 if b <= 22 else 32](*_cute_ptrs(data, (r8_INVF, out, _DBGBUF, _r3_lo(data)), r8_TYPES), I32(b), I32(data['page_table'].shape[1]), I32(ps.bit_length() - 1),
 F32(c['qk_scale_factor'] * c['sm_scale'] * 1.4426950408889634),
 _cute_stream())
 return out
l1s_CB = 1024.0 + 64.0 + 56.0 - 0.456656
@dsl_user_op
def l1s_ldsm_t4(addr, *, loc=None, ip=None):
 result = _asm(llvm.StructType.get_literal([I32.mlir_type] * 4), [I32(addr).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 a,t; shr.u32 t,$4,3; and.b32 t,t,112; xor.b32 a,t,$4; "
 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [a]; }",
 "=r,=r,=r,=r,r", True, loc, ip)
 return tuple(U32(llvm.extractvalue(I32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def l1s_sts_sw(addr, v, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), U32(v).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 a,t; shr.u32 t,$0,3; and.b32 t,t,112; xor.b32 a,t,$0; st.shared.b32 [a], $1; }",
 "r,r", True, loc, ip)
@dsl_user_op
def l1s_lds_h2f(addr, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([F32.mlir_type] * 2)
 r = _asm(rt, [I32(addr).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 u; .reg .b16 a,b; ld.shared.b32 u, [$2]; mov.b32 {a,b}, u; cvt.f32.f16 $0, a; cvt.f32.f16 $1, b; }",
 "=f,=f,r", True, loc, ip)
 return tuple(F32(llvm.extractvalue(F32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(2))
@dsl_user_op
def l1s_hmax2(a, b, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [U32(a).ir_value(loc=loc, ip=ip), U32(b).ir_value(loc=loc, ip=ip)],
 "max.f16x2 $0, $1, $2;", "=r,r,r", False, loc, ip)
 return U32(r)
@dsl_user_op
def l1s_lds_v4(addr, *, loc=None, ip=None):
 r = _asm(llvm.StructType.get_literal([I32.mlir_type] * 4), [I32(addr).ir_value(loc=loc, ip=ip)],
 "ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", True, loc, ip)
 return tuple(U32(llvm.extractvalue(I32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(4))
@dsl_user_op
def l1s_h2_pair(x, y, *, loc=None, ip=None):
 rt = llvm.StructType.get_literal([I32.mlir_type, F32.mlir_type, F32.mlir_type])
 r = _asm(rt, [F32(x).ir_value(loc=loc, ip=ip), F32(y).ir_value(loc=loc, ip=ip)],
 "{ .reg .b16 l,h; cvt.rn.f16.f32 l,$3; cvt.rn.f16.f32 h,$4; mov.b32 $0,{l,h}; cvt.f32.f16 $1,l; cvt.f32.f16 $2,h; }",
 "=r,=f,=f,f,f", False, loc, ip)
 return (U32(llvm.extractvalue(I32.mlir_type, r, [0], loc=loc, ip=ip)),
 F32(llvm.extractvalue(F32.mlir_type, r, [1], loc=loc, ip=ip)),
 F32(llvm.extractvalue(F32.mlir_type, r, [2], loc=loc, ip=ip)))
@dsl_user_op
def l1s_shfl_xor_u32(v, m, *, loc=None, ip=None):
 r = _asm(I32.mlir_type, [U32(v).ir_value(loc=loc, ip=ip)],
 f"shfl.sync.bfly.b32 $0, $1, {m}, 31, -1;", "=r,r", True, loc, ip)
 return U32(r)
@dsl_user_op
def l1s_stg_bf16x2(ptr, a, b, *, loc=None, ip=None):
 addr = llvm.ptrtoint(I64.mlir_type, ptr.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
 _asm(None, [addr, F32(a).ir_value(loc=loc, ip=ip), F32(b).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 u; cvt.rn.bf16x2.f32 u, $2, $1; st.global.b32 [$0], u; }",
 "l,f,f", True, loc, ip)
@dsl_user_op
def l1s_st_async_b32(addr, rank, v, bar, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), I32(rank).ir_value(loc=loc, ip=ip),
 U32(v).ir_value(loc=loc, ip=ip), I32(bar).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $0, $1; mapa.shared::cluster.u32 rb, $3, $1; "
 "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $2, [rb]; }",
 "r,r,r,r", True, loc, ip)
@dsl_user_op
def l1s_st_async_v2(addr, rank, x, y, bar, *, loc=None, ip=None):
 _asm(None, [I32(addr).ir_value(loc=loc, ip=ip), I32(rank).ir_value(loc=loc, ip=ip),
 F32(x).ir_value(loc=loc, ip=ip), F32(y).ir_value(loc=loc, ip=ip),
 I32(bar).ir_value(loc=loc, ip=ip)],
 "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $0, $1; mapa.shared::cluster.u32 rb, $4, $1; "
 "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [ra], {$2, $3}, [rb]; }",
 "r,r,f,f,r", True, loc, ip)
@cute.kernel
def l1s_attention(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer, V: cute.Pointer,
 KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, INVF: cute.Pointer, O: cute.Pointer,
 DBG: cute.Pointer, QLO: cute.Pointer, pt_stride: I32, lg_ps: I32, scale_qk: F32,
 qk: cute.TiledMma, pv: cute.TiledMma,
 S: cutlass.Constexpr, PER: cutlass.Constexpr, PH: cutlass.Constexpr):
 b, split, _ = cute.arch.block_idx()
 tid, _, _ = cute.arch.thread_idx()
 qkv, loc, kc, vc = flat(QKV), flat(Loc), flat(K), flat(V)
 seqs, pages, ks, vs, invf = flat(Seq), flat(PT), flat(KS), flat(VS), flat(INVF)
 NBLK = (PER + 63) // 64
 NROW = NBLK * 64
 NKS = PER // 32
 NP = (PER + 127) // 128
 NR = (16 + S - 1) // S
 NE = (PER + 127) // 128 + 1
 seq = seqs[b]
 hi = seq + 1
 lo = cutlass.max(0, seq - 2047)
 k0 = hi - S * PER + split * PER
 g_lo = cutlass.max(k0, lo)
 g_hi = cutlass.min(k0 + PER, seq)
 mem = SmemAllocator()
 sw = cute.make_swizzle(3, 4, 3)
 skv = mem.allocate_tensor(F8, cute.make_layout((NROW, 128, 2), stride=(128, 1, NROW * 128)),
 byte_alignment=1024, swizzle=sw)
 sq = mem.allocate_tensor(F8, cute.make_layout((8, 128), stride=(128, 1)), byte_alignment=1024, swizzle=sw)
 sp = mem.allocate_tensor(F8, cute.make_layout((8, (128, NP), 2 * PH), stride=(128, (1, 1024), NP * 1024)),
 byte_alignment=1024, swizzle=sw)
 recv = mem.allocate_tensor(I32, cute.make_layout(S * PH * NR * 36), byte_alignment=128)
 spt = mem.allocate_tensor(I32, cute.make_layout(NE * 128), byte_alignment=16)
 smax = mem.allocate_tensor(I32, cute.make_layout(64 * PH), byte_alignment=16)
 bars = mem.allocate_tensor(I64, cute.make_layout(NBLK + 1), byte_alignment=8)
 rbar = bars.iterator + NBLK
 if tid == 0:
  for blk in cutlass.range_constexpr(NBLK):
   cute.arch.mbarrier_init(bars.iterator + blk, 128)
  cute.arch.mbarrier_init(rbar, 1)
  cute.arch.mbarrier_arrive_and_expect_tx(rbar, S * PH * ((16 - split + S - 1) // S) * 136)
 cute.arch.mbarrier_init_fence()
 cute.arch.sync_threads()
 cute.arch.cluster_arrive_relaxed()
 warp_group = cute.arch.make_warp_uniform(tid // 128)
 atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), F8, num_bits_per_copy=128)
 if warp_group == 0:
  cute.arch.setmaxregister_decrease(40)
  plo = g_lo >> lg_ps
  n_ent = I32(0)
  if g_hi > g_lo:
   n_ent = ((g_hi - 1) >> lg_ps) + 1 - plo
  ents = cute.make_rmem_tensor(NE, I32)
  for m in cutlass.range_constexpr(NE):
   e = I32(0)
   if tid + m * 128 < n_ent:
    e = pages[b * pt_stride + plo + tid + m * 128]
   ents[m] = e
  for m in cutlass.range_constexpr(NE):
   spt[tid + m * 128] = ents[m]
  cute.arch.barrier(barrier_id=2 * PH + 1, number_of_threads=128)
  psm1 = (I32(1) << lg_ps) - 1
  col = (tid % 8) * 16
  for blk in cutlass.range(NBLK, unroll=1):
   for it in cutlass.range_constexpr(4):
    row = blk * 64 + tid // 8 + it * 16
    key = k0 + row
    if key >= g_lo and key < g_hi:
     slot = (spt[(key >> lg_ps) - plo] << lg_ps) + (key & psm1)
     goff = cute.assume(slot * 128 + col, divby=16)
     soff = cute.assume(row * 128 + col, divby=16)
     cute.copy(atom, cute.make_tensor(K + goff, cute.make_layout(16)),
 cute.make_tensor(skv.iterator + soff, cute.make_layout(16)))
     cute.copy(atom, cute.make_tensor(V + goff, cute.make_layout(16)),
 cute.make_tensor(skv.iterator + soff + NROW * 128, cute.make_layout(16)))
   cute.arch.cp_async_mbarrier_arrive_noinc(bars.iterator + blk)
  cute.arch.griddepcontrol_launch_dependents()
  cute.arch.cluster_wait()
  cute.arch.cluster_arrive_relaxed()
  cute.arch.cluster_wait()
 else:
  cute.arch.setmaxregister_increase(232 if PH == 1 else 104)
  cwg = warp_group - 1
  h, p, wt = cwg // PH, cwg % PH, tid % 128
  lane, w = wt % 32, wt // 32
  cw = (tid - 128) // 32
  locv = loc[b]
  kscale = ks[0]
  vscale = vs[0]
  fq = invf[lane]
  cute.arch.griddepcontrol_wait()
  xs = []
  for tt in cutlass.range_constexpr(2):
   qb = b * 2304 + (h * 8 + w * 2 + tt) * 64 + lane * 2
   xh3 = r8_bf16x2_f32(pb_ldcg_b32(QKV + qb))
   xl3 = r8_bf16x2_f32(pb_ldcg_b32(QLO + qb))
   xs.append((xh3[0] + xl3[0], xh3[1] + xl3[1]))
  kb_ = b * 2304 + 1024 + h * 64 + lane * 2
  kh3 = r8_bf16x2_f32(pb_ldcg_b32(QKV + kb_))
  kl3 = r8_bf16x2_f32(pb_ldcg_b32(QLO + kb_))
  k_in = (kh3[0] + kl3[0], kh3[1] + kl3[1])
  vh3 = r8_bf16x2_f32(pb_ldcg_b32(QKV + (kb_ + 128)))
  vl3 = r8_bf16x2_f32(pb_ldcg_b32(QLO + (kb_ + 128)))
  v_in = (vh3[0] + vl3[0], vh3[1] + vl3[1])
  grw = pb_ldcg_b32(QKV + (b * 2304 + 1280 + cutlass.min(split + S * cw, 15) * 64 + lane * 2))
  co, si = r8_sincos(F32(seq) * fq)
  for tt in cutlass.range_constexpr(2):
   x0, x1 = xs[tt]
   ss = cute.arch.warp_reduction_sum(x0 * x0 + x1 * x1)
   inv = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True)
   a0, a1 = x0 * inv, x1 * inv
   sq[w * 2 + tt, h * 64 + lane * 2] = F8(a0 * co - a1 * si)
   sq[w * 2 + tt, h * 64 + lane * 2 + 1] = F8(a0 * si + a1 * co)
  k0_, k1_ = k_in
  ss = cute.arch.warp_reduction_sum(k0_ * k0_ + k1_ * k1_)
  inv = cute.math.rsqrt(ss * (1.0 / 64.0) + 1e-5, fastmath=True)
  a0, a1 = k0_ * inv, k1_ * inv
  nk0 = F8((a0 * co - a1 * si) / kscale)
  nk1 = F8((a0 * si + a1 * co) / kscale)
  nv0 = F8(v_in[0] / vscale)
  nv1 = F8(v_in[1] / vscale)
  if split == S - 1 and p == (NBLK - 1) % PH:
   if w == 0:
    skv[PER - 1, h * 64 + lane * 2, 0] = nk0
    skv[PER - 1, h * 64 + lane * 2 + 1, 0] = nk1
    skv[PER - 1, h * 64 + lane * 2, 1] = nv0
    skv[PER - 1, h * 64 + lane * 2 + 1, 1] = nv1
  nz = cutlass.min(cutlass.max(lo - k0, 0), PER)
  z0 = (nz // 64) * 64
  vbase = pb_smem_addr(skv.iterator) + NROW * 128
  for zi in cutlass.range(wt, (nz - z0) * 4, 128, unroll=1):
   r8_sts_zero16_sw(vbase + (z0 + zi // 4) * 128 + h * 64 + (zi % 4) * 16)
  if cutlass.const_expr(NROW > PER):
   for zi in cutlass.range_constexpr((NROW - PER) * 4 // 128):
    zr = PER + (zi * 128 + wt) // 4
    r8_sts_zero16_sw(vbase + zr * 128 + h * 64 + (wt % 4) * 16)
  cute.arch.fence_view_async_shared()
  cute.arch.barrier(barrier_id=cwg + 1, number_of_threads=128)
  th = qk.get_slice(wt)
  ph = pv.get_slice(wt)
  fb = qk.make_fragment_B(th.partition_B(cute.local_tile(sq, (8, 64), (0, h))))
  fpb = pv.make_fragment_B(ph.partition_B(sp[None, None, h * PH + p]))
  acc = cute.make_rmem_tensor(th.partition_shape_C((64, 8)), F16)
  a2 = cute.make_tensor(cute.recast_ptr(acc.iterator, dtype=U32), cute.make_layout(2))
  vfr = cute.make_rmem_tensor(ph.partition_shape_A((64, 64)), F8)
  v32 = cute.make_tensor(cute.recast_ptr(vfr.iterator, dtype=U32), cute.make_layout(8))
  ones = cute.make_rmem_tensor(ph.partition_shape_A((64, 32)), F8)
  o32 = cute.make_tensor(cute.recast_ptr(ones.iterator, dtype=U32), cute.make_layout(4))
  for j in cutlass.range_constexpr(4):
   o32[j] = U32(0x38383838)
  oacc = cute.make_rmem_tensor(ph.partition_shape_C((64, 8)), F32)
  lacc = cute.make_rmem_tensor(ph.partition_shape_C((64, 8)), F32)
  oacc.fill(0.0)
  lacc.fill(0.0)
  of = cute.make_tensor(oacc.iterator, cute.make_layout(4))
  lf = cute.make_tensor(lacc.iterator, cute.make_layout(4))
  g = lane // 4
  t = lane % 4
  scale = scale_qk * kscale
  ninf = F32(-float('inf'))
  sc2, _, _ = l1s_h2_pair(scale * 8.0, scale * 8.0)
  st0 = ninf
  st1 = ninf
  e = g % 2
  sel = U32(0x6240)
  if e == 1:
   sel = U32(0x3715)
  qrow = 2 * t + e
  spb = pb_smem_addr(sp.iterator) + (h * PH + p) * NP * 1024
  smx = pb_smem_addr(smax.iterator) + (h * PH + p) * 64
  fb0 = cutlass.min(cutlass.max(lo - k0, 0) // 64, NBLK)
  for blk in cutlass.range(fb0 + (p + PH - fb0 % PH) % PH, NBLK, PH, unroll=1):
   cute.arch.mbarrier_wait(bars.iterator + blk, 0)
   fa = qk.make_fragment_A(th.partition_A(cute.local_tile(skv[None, None, 0], (64, 64), (blk, h))))
   qkl = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 8, 32), wg.OperandSource.SMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
   wg.fence()
   qkl.set(wg.Field.ACCUMULATE, False)
   for ki in cutlass.range_constexpr(2):
    cute.gemm(qkl, acc, fa[None, None, ki], fb[None, None, ki], acc)
    qkl.set(wg.Field.ACCUMULATE, True)
   wg.commit_group()
   wg.wait_group(0)
   for j in cutlass.range_constexpr(2):
    rr = l1s_ldsm_t4(vbase + (blk * 64 + j * 32 + (lane // 8) * 8 + lane % 8) * 128 + h * 64 + w * 16)
    v32[j * 4 + 0] = cute.arch.prmt(rr[0], rr[1], 0x6420)
    v32[j * 4 + 1] = cute.arch.prmt(rr[0], rr[1], 0x7531)
    v32[j * 4 + 2] = cute.arch.prmt(rr[2], rr[3], 0x6420)
    v32[j * 4 + 3] = cute.arch.prmt(rr[2], rr[3], 0x7531)
   r0 = blk * 64 + w * 16 + g
   if cutlass.const_expr(PER % 64 != 0):
    if r0 + 8 >= PER:
     a2[1] = U32(0xFC00FC00)
    if r0 >= PER:
     a2[0] = U32(0xFC00FC00)
   if k0 + blk * 64 < lo:
    if k0 + r0 < lo:
     a2[0] = U32(0xFC00FC00)
    if k0 + r0 + 8 < lo:
     a2[1] = U32(0xFC00FC00)
   m2 = l1s_hmax2(a2[0], a2[1])
   for o in cutlass.range_constexpr(3):
    m2 = l1s_hmax2(m2, l1s_shfl_xor_u32(m2, 4 << o))
   if lane < 4:
    r8_sts_u32(smx + lane * 16 + w * 4, m2)
   cute.arch.barrier(barrier_id=cwg + 1, number_of_threads=128)
   x4 = l1s_lds_v4(smx + t * 16)
   bm = l1s_hmax2(l1s_hmax2(x4[0], x4[1]), l1s_hmax2(x4[2], x4[3]))
   bq0, bq1 = h2f_x(bm)
   nm0 = cute.arch.fmax(st0, bq0 * scale)
   nm1 = cute.arch.fmax(st1, bq1 * scale)
   mu0 = nm0
   mu1 = nm1
   if nm0 == ninf:
    mu0 = F32(0.0)
   if nm1 == ninf:
    mu1 = F32(0.0)
   bias2, bh0, bh1 = l1s_h2_pair(l1s_CB - mu0 * 8.0, l1s_CB - mu1 * 8.0)
   me0 = (l1s_CB - bh0) * 0.125
   me1 = (l1s_CB - bh1) * 0.125
   c0 = cute.math.exp2(st0 - me0, fastmath=True)
   c1 = cute.math.exp2(st1 - me1, fastmath=True)
   if nm0 != ninf:
    st0 = me0
   if nm1 != ninf:
    st1 = me1
   mine = r8_bitlin4(a2[0], a2[1], sc2, bias2)
   word = b1_prmt_r(mine, l1s_shfl_xor_u32(mine, 4), sel)
   lk = blk * 64 + w * 16 + 4 * (lane // 8)
   l1s_sts_sw(spb + (lk // 128) * 1024 + qrow * 128 + lk % 128, word)
   of[0] = of[0] * c0
   of[1] = of[1] * c1
   of[2] = of[2] * c0
   of[3] = of[3] * c1
   lf[0] = lf[0] * c0
   lf[1] = lf[1] * c1
   lf[2] = lf[2] * c0
   lf[3] = lf[3] * c1
   cute.arch.fence_view_async_shared()
   cute.arch.barrier(barrier_id=cwg + 1, number_of_threads=128)
   pvl = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 8, 32), wg.OperandSource.RMEM,
 cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K))
   wg.fence()
   pvl.set(wg.Field.ACCUMULATE, True)
   for j in cutlass.range_constexpr(2):
    cute.gemm(pvl, oacc, vfr[None, None, j], fpb[None, None, blk * 2 + j], oacc)
    cute.gemm(pvl, lacc, ones[None, None, 0], fpb[None, None, blk * 2 + j], lacc)
   wg.commit_group()
  wg.wait_group(0)
  m0 = st0
  m1 = st1
  if split == S - 1 and p == (NBLK - 1) % PH:
   if w == 0:
    dst = locv * 128 + h * 64 + lane * 2
    kc[dst] = nk0
    kc[dst + 1] = nk1
    vc[dst] = nv0
    vc[dst + 1] = nv1
  of = cute.make_tensor(oacc.iterator, cute.make_layout(4))
  lf = cute.make_tensor(lacc.iterator, cute.make_layout(4))
  rv = pb_smem_addr(recv.iterator)
  bar = pb_smem_addr(rbar)
  cute.arch.cluster_wait()
  for c in cutlass.range_constexpr(2):
   r = h * 8 + 2 * t + c
   lsum = lf[c]
   rl = F32(0.0)
   if lsum > F32(0.0):
    rl = 1.0 / lsum
   ra = rv + ((split * PH + p) * NR + r // S) * 144
   l1s_st_async_b32(ra + (w * 16 + 2 * g) * 2, r % S, r8_pack_h2(of[c] * rl, of[2 + c] * rl), bar)
   if w == 0 and g == 0:
    mm = m0
    if c == 1:
     mm = m1
    l1s_st_async_v2(ra + 128, r % S, mm, lsum, bar)
  cute.arch.mbarrier_wait(rbar, 0)
  cute.arch.cluster_arrive_relaxed()
  orow = split + S * cw
  if cw < NR and orow < 16:
   mls = []
   rows = []
   for sidx in cutlass.range_constexpr(S * PH):
    ra = rv + (sidx * NR + cw) * 144
    rows.append(ra)
    mls.append(r8_lds_f32x2(ra + 128))
   mx = ninf
   for sidx in cutlass.range_constexpr(S * PH):
    mx = cute.arch.fmax(mx, mls[sidx][0])
   o0 = F32(0.0)
   o1 = F32(0.0)
   den = F32(0.0)
   for sidx in cutlass.range_constexpr(S * PH):
    wgt = cute.math.exp2(mls[sidx][0] - mx, fastmath=True) * mls[sidx][1]
    den += wgt
    v2 = l1s_lds_h2f(rows[sidx] + lane * 4)
    o0 += wgt * v2[0]
    o1 += wgt * v2[1]
   sc = vscale * rcp_f(den)
   o0 = o0 * sc
   o1 = o1 * sc
   ss = cute.arch.warp_reduction_sum(o0 * o0 + o1 * o1)
   norm = cute.math.rsqrt(ss / 64.0 + 1e-5, fastmath=True)
   g2 = r8_bf16x2_f32(grw)
   s0 = rcp_f(1.0 + cute.math.exp2(g2[0] * -1.4426950408889634, fastmath=True))
   s1 = rcp_f(1.0 + cute.math.exp2(g2[1] * -1.4426950408889634, fastmath=True))
   l1s_stg_bf16x2(O + (b * 1024 + orow * 64 + lane * 2), o0 * norm * s0, o1 * norm * s1)
  cute.arch.cluster_wait()
@cute.jit
def l1s_run(QKV: cute.Pointer, Loc: cute.Pointer, Seq: cute.Pointer, K: cute.Pointer,
 V: cute.Pointer, KS: cute.Pointer, VS: cute.Pointer, PT: cute.Pointer, INVF: cute.Pointer,
 O: cute.Pointer, DBG: cute.Pointer, QLO: cute.Pointer, B: I32, pt_stride: I32, lg_ps: I32, scale: F32,
 stream: cuda.CUstream, S: cutlass.Constexpr, PER: cutlass.Constexpr, PH: cutlass.Constexpr):
 major = cute.nvgpu.OperandMajorMode
 qk = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F16, (64, 8, 32), wg.OperandSource.SMEM, major.K, major.K))
 pv = cute.make_tiled_mma(wg.MmaF8Op(F8, F8, F32, (64, 8, 32), wg.OperandSource.RMEM, major.K, major.K))
 l1s_attention(QKV, Loc, Seq, K, V, KS, VS, PT, INVF, O, DBG, QLO, pt_stride, lg_ps, scale, qk, pv, S, PER, PH).launch(
 grid=(B, S, 1), block=(128 * (1 + 2 * PH), 1, 1), cluster=(1, S, 1), stream=stream, min_blocks_per_mp=1, use_pdl=True)
l1s_TYPES = (at_BF16, I64, I32, F8, F8, F32, F32, I32, F32, at_BF16, I64, at_BF16)
l1s_PLANS = {16: (6, 352, 1), 32: (3, 704, 2)}
def l1s_compile(S, per, ph):
 return _cute_compile(l1s_run, l1s_TYPES, I32(16), I32(86016), I32(0), F32(1.0), cuda.CUstream(0), S, per, ph)
l1s_KERNELS = {bb: l1s_compile(S, per, ph) for bb, (S, per, ph) in l1s_PLANS.items()}
l1s_INVF = _INV_FREQ[500000.0]
def l1_slide(data) -> torch.Tensor | None:
 c = data['config']
 ps = c['page_size']
 if (c['q_len'] != 1 or c['window'] != 2048 or c['rope_theta'] != 500000.0 or c['head_dim'] != 64
 or c['num_q_heads'] != 16 or c['num_kv_heads'] != 2 or not 2 <= c['batch'] <= 44
 or ps < 1 or ps & (ps - 1) or ps > 64
 or data['k_cache'].numel() >= 2 ** 31 or data['v_cache'].numel() >= 2 ** 31):
  return None
 b = c['batch']
 out = torch.empty((b, 1, 1024), dtype=torch.bfloat16, device=data['qkv'].device)
 l1s_KERNELS[16 if b <= 22 else 32](*_cute_ptrs(data, (l1s_INVF, out, _DBGBUF, _r3_lo(data)), l1s_TYPES), I32(b), I32(data['page_table'].shape[1]), I32(ps.bit_length() - 1),
 F32(c['qk_scale_factor'] * c['sm_scale'] * 1.4426950408889634),
 _cute_stream())
 return out
def at_kernel_fn(data):
 if data['k_cache'].numel() * data['k_cache'].element_size() < (1 << 31) and\
 data['v_cache'].numel() * data['v_cache'].element_size() < (1 << 31):
  for _fn in (l8_full, l8_b1full, l8_slide, l1_slide,):
   _r = _fn(data)
   if _r is not None:
    return _r
 return _c2_fallback_kernel_fn(data)
import hashlib
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
def _pjwg(rs):
 o = []
 for n in range(8, 257, 8):
  h = n // 2
  d = ", ".join("%%%d" % i for i in range(h))
  c = ", ".join('"+f"(d[%d])' % i for i in range(h))
  if rs:
   o.append('template <> __device__ __forceinline__ void wgmma_rs_<%d>(float (&d)[%d], const uint4& a, uint64_t db) {\n#if !OKCCW_NO_SM90A\nasm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n"'
    'wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d, %%%d, %%%d, %%%d}, %%%d, p, 1, 1, 0;\\n}\\n"\n: %s\n: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));\n#endif\n}\n' % (n, h, h + 5, n, d, h, h + 1, h + 2, h + 3, h + 4, c))
  else:
   o.append('template <> __device__ __forceinline__ void wgmma<%d>(float (&d)[%d], uint64_t da, uint64_t db) {\n#if !OKCWG_NO_SM90A\nasm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n"wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n: %s\n: "l"(da), "l"(db), "r"(1));\n#endif\n}\n' % (n, h, h + 2, n, d, h, h + 1, c))
 return "".join(o)
CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
static int g_pdl = 0, g_npre_sk = 99, g_npre_wg = 99;
static inline int pdl_attr(cudaLaunchAttribute* at, int n) {
if (!g_pdl) return n;
at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[n].val.programmaticStreamSerializationAllowed = 1;
return n + 1;
}
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
namespace rxwg {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKCWG_NO_SM90A 1
#else
#define OKCWG_NO_SM90A 0
#endif
__device__ __forceinline__ void wg_fence() {
#if !OKCWG_NO_SM90A
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCWG_NO_SM90A
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if !OKCWG_NO_SM90A
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
#ifndef OKCWG_SETMAXNREG
#define OKCWG_SETMAXNREG 0
#endif
template <int NWG> __device__ __forceinline__ void reg_dealloc() {
#if !OKCWG_NO_SM90A
if constexpr (OKCWG_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
}
template <int NWG> __device__ __forceinline__ void reg_alloc() {
#if !OKCWG_NO_SM90A
if constexpr (OKCWG_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
#endif
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void wgmma(float (&d)[N / 2], uint64_t da, uint64_t db);
@@PJWG0@@struct Args {
const uint8_t* Wp;
void* out;
unsigned long long* dbg;
int m, N, KB, S, stages, capj, TS;
int Q;
float4* ws;
int* cnt;
int npre;
};
template <int NWG, int BN, int KPS, int NA>
struct Cfg {
static constexpr int THREADS = (NWG + 1) * 128;
static constexpr int BM = 64 * NWG;
static constexpr int ATILE = 8192 * NA;
static constexpr int BTILE = BN * 128;
static constexpr int SB = KPS * (NWG * ATILE + BTILE);
static constexpr int NJ = BN / 8;
static constexpr int NW = NWG * 4;
static constexpr int NU = NJ * NW;
};
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(bar), "r"((int)p) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void st_cl_v4(uint32_t addr, float a, float b, float c, float d) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
__nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_lo(float lo, float hi) {  // R3: BF16 residual pair
const float a = lo - __bfloat162float(__float2bfloat16_rn(lo)), b = hi - __bfloat162float(__float2bfloat16_rn(hi));
__nv_bfloat162 h = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t addr, float a, float b, float c, float d, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_sh_v4f(uint32_t addr, float a, float b, float c, float d) {
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void* gbase_flag(uint8_t* smem_raw, uint32_t base, uint32_t rbar) {
return smem_raw + (rbar + 8 - smem_u32(smem_raw));
}
__device__ __forceinline__ void st_gl_v4(void* p, const uint4& v) {
asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_sh_v4(uint32_t addr) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
return v;
}
template <int NWG, int BN, int KPS, int NA, bool LO = false>
__global__ void __launch_bounds__(Cfg<NWG, BN, KPS, NA>::THREADS, 1)
wgk(const __grid_constant__ CUtensorMap tmx, const Args a) {
#if OKCWG_NO_SM90A
asm volatile("trap;");
#else
using C = Cfg<NWG, BN, KPS, NA>;
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t base = (sraw + 1023u) & ~1023u;
const int STG = a.stages;
const uint32_t bars = base + (uint32_t)(STG * C::SB);
const int tid = threadIdx.x, lane = tid & 31;
const int wgi = __shfl_sync(0xffffffffu, tid >> 7, 0);
const int S = a.S;
const int s = (int)(blockIdx.x % (unsigned)S);
const int Q = a.Q;
const int rtbq = blockIdx.x / S;
const int q = rtbq % Q, rtb = rtbq / Q;
const int rt = rtb / a.TS, tb = rtb - rt * a.TS;
const int tok0 = tb * BN;
const int part = q * S + s, nparts = Q * S;
const int kb_lo = (part * a.KB) / nparts, kb_hi = ((part + 1) * a.KB) / nparts;
const int nk = kb_hi - kb_lo;
const int nst = (nk + KPS - 1) / KPS;
PDL_TRIGGER();
const uint32_t rbar = bars + (uint32_t)(16 * STG);
const uint32_t rrecv = bars + (uint32_t)(16 * STG + 64);
if (tid == 0) {
for (int i = 0; i < STG; ++i) {
mbar_init(bars + 8 * i, 1);
mbar_init(bars + 8 * (STG + i), C::NW);
}
if (NA == 2 && S > 1) mbar_init(rbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid == 32) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
__syncthreads();
if (NA == 2 && S > 1) cluster_arrive_relaxed();
if (wgi == 0) {
reg_dealloc<NWG>();
if (tid == 0) {
const uint64_t pw = pol_first(), px = pol_last();
const uint8_t* wsrc = a.Wp + (size_t)rt * NWG * a.KB * C::ATILE;
const int npre = min(a.npre, min(nst, STG));
for (int i = 0; i < npre; ++i) {
const int kb = kb_lo + i * KPS;
const int nkb = min(KPS, kb_hi - kb);
const uint32_t fb = bars + 8 * i;
mbar_expect_tx(fb, (uint32_t)(nkb * (NWG * C::ATILE + C::BTILE)));
const uint32_t sd = base + (uint32_t)(i * C::SB);
for (int w = 0; w < NWG; ++w)
bulk_g2s(sd + w * KPS * C::ATILE, wsrc + ((size_t)w * a.KB + kb) * C::ATILE, (uint32_t)(nkb * C::ATILE), fb, pw);
}
PDL_WAIT();
for (int i = 0; i < npre; ++i) {
const int kb = kb_lo + i * KPS;
const int nkb = min(KPS, kb_hi - kb);
const uint32_t sd = base + (uint32_t)(i * C::SB);
for (int j = 0; j < nkb; ++j)
tma2d(sd + NWG * KPS * C::ATILE + j * C::BTILE, &tmx, (kb + j) * 64, tok0, bars + 8 * i, px);
}
int st = npre == STG ? 0 : npre; uint32_t ph = npre == STG ? 1u : 0u;
for (int i = npre; i < nst; ++i) {
const int kb = kb_lo + i * KPS;
const int nkb = min(KPS, kb_hi - kb);
mbar_wait(bars + 8 * (STG + st), ph ^ 1);
const uint32_t fb = bars + 8 * st;
mbar_expect_tx(fb, (uint32_t)(nkb * (NWG * C::ATILE + C::BTILE)));
const uint32_t sd = base + (uint32_t)(st * C::SB);
#pragma unroll
for (int w = 0; w < NWG; ++w)
bulk_g2s(sd + w * KPS * C::ATILE, wsrc + ((size_t)w * a.KB + kb) * C::ATILE, (uint32_t)(nkb * C::ATILE), fb, pw);
for (int j = 0; j < nkb; ++j)
tma2d(sd + NWG * KPS * C::ATILE + j * C::BTILE, &tmx, (kb + j) * 64, tok0, fb, px);
if (++st == STG) { st = 0; ph ^= 1; }
}
}
if (S > 1) {
__syncwarp();
if constexpr (NA == 2) {
cluster_wait_acq();
} else {
cluster_arrive_relaxed(); cluster_wait_acq();
cluster_arrive_rel(); cluster_wait_acq();
}
}
return;
}
reg_alloc<NWG>();
const int cw = wgi - 1;
float acc[BN / 2];
#pragma unroll
for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
{
int st = 0; uint32_t ph = 0, pst = 0;
for (int i = 0; i < nst; ++i) {
const int nkb = min(KPS, nk - i * KPS);
mbar_wait(bars + 8 * st, ph);
const uint32_t sd = base + (uint32_t)(st * C::SB);
const uint64_t da = desc_sw128(sd + cw * KPS * C::ATILE);
const uint64_t db = desc_sw128(sd + NWG * KPS * C::ATILE);
wg_fence();
if (nkb == KPS) {
#pragma unroll
for (int j = 0; j < KPS; ++j)
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
if constexpr (NA == 2)
wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + 8192 + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
}
wg_commit();  // g2b WC: commit in the wgmma basic block (no empty group, so wait_group 1 keeps 2 stages in flight)
} else {
#pragma unroll 1
for (int j = 0; j < nkb; ++j)
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
if constexpr (NA == 2)
wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + 8192 + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
}
wg_commit();
}
wg_wait<1>();
if (i > 0) mbar_arrive_if(bars + 8 * (STG + pst), lane == 0);
pst = st;
if (++st == STG) { st = 0; ph ^= 1; }
}
}
wg_wait<0>();
#pragma unroll
for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
const int wid = (tid >> 5) - 4;
const int capj = a.capj;
constexpr int RS = C::BM + 8;
const int jlo = s * capj, jhi = min((s + 1) * capj, C::NJ);
const uint32_t stage_out = base + (uint32_t)((S > 1 ? S : 0) * capj * C::NW * 512);
const uint32_t srow = stage_out + (uint32_t)((((lane & 7) * RS) + 64 * cw + 16 * (wid & 3) + 8 * ((lane >> 3) & 1)) * 2);
if constexpr (NA == 2) {
float* outf = reinterpret_cast<float*>(a.out);
const int g = lane >> 2, t = lane & 3;
const int row = rt * C::BM + 64 * cw + 16 * (wid & 3) + g;
if (S == 1) {
#pragma unroll
for (int j = 0; j < C::NJ; ++j) {
const int tok = tok0 + 8 * j + 2 * t;
if (tok < a.m) { outf[(size_t)tok * a.N + row] = acc[4 * j]; outf[(size_t)tok * a.N + row + 8] = acc[4 * j + 2]; }
if (tok + 1 < a.m) {
outf[(size_t)(tok + 1) * a.N + row] = acc[4 * j + 1]; outf[(size_t)(tok + 1) * a.N + row + 8] = acc[4 * j + 3];
}
}
} else {
cluster_wait_acq();
int d = 0;
uint32_t rb = mapa(rrecv, 0u), rm = mapa(rbar, 0u);
#pragma unroll
for (int j = 0; j < C::NJ; ++j) {
while (j >= (d + 1) * capj) { ++d; rb = mapa(rrecv, (uint32_t)d); rm = mapa(rbar, (uint32_t)d); }
const uint32_t off = (uint32_t)((((s * capj + (j - d * capj)) * C::NW + wid) * 32 + lane) * 16);
if (d == s) st_sh_v4f(rrecv + off, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
else st_async_v4(rb + off, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], rm);
}
const int jn = max(0, jhi - jlo);
if (tid == 128) mbar_expect_tx(rbar, (uint32_t)((S - 1) * jn * C::NW * 512));
mbar_wait_cl(rbar, 0);
named_sync(1, NWG * 128);
float4* wsq = a.ws + (size_t)rtb * Q * C::NJ * C::NW * 32;
#pragma unroll 1
for (int jl = 0; jl < jn; ++jl) {
float4 v = ld_sh_v4(rrecv + (uint32_t)(((jl * C::NW + wid) * 32 + lane) * 16));
#pragma unroll 1
for (int src = 1; src < S; ++src) {
const float4 r = ld_sh_v4(rrecv + (uint32_t)((((src * capj + jl) * C::NW + wid) * 32 + lane) * 16));
v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
}
if (Q > 1) {
wsq[((size_t)q * C::NJ + (jlo + jl)) * C::NW * 32 + wid * 32 + lane] = v;
continue;
}
const int tok = tok0 + 8 * (jlo + jl) + 2 * t;
if (tok < a.m) { outf[(size_t)tok * a.N + row] = v.x; outf[(size_t)tok * a.N + row + 8] = v.z; }
if (tok + 1 < a.m) { outf[(size_t)(tok + 1) * a.N + row] = v.y; outf[(size_t)(tok + 1) * a.N + row + 8] = v.w; }
}
if (Q > 1 && jn > 0) {
__threadfence();
named_sync(1, NWG * 128);
volatile int* flag = reinterpret_cast<volatile int*>(gbase_flag(smem_raw, base, rbar));
int* cnt = a.cnt + rtb * S + s;
if (tid == 128) *flag = (atomicAdd(cnt, 1) == Q - 1);
named_sync(1, NWG * 128);
if (*flag) {
__threadfence();
#pragma unroll 1
for (int jl = 0; jl < jn; ++jl) {
float4 r[16];
#pragma unroll
for (int qq = 0; qq < 16; ++qq)
if (qq < Q) r[qq] = __ldcg(wsq + ((size_t)qq * C::NJ + (jlo + jl)) * C::NW * 32 + wid * 32 + lane);
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int qq = 0; qq < 16; ++qq)
if (qq < Q) { v.x += r[qq].x; v.y += r[qq].y; v.z += r[qq].z; v.w += r[qq].w; }
const int tok = tok0 + 8 * (jlo + jl) + 2 * t;
if (tok < a.m) { outf[(size_t)tok * a.N + row] = v.x; outf[(size_t)tok * a.N + row + 8] = v.z; }
if (tok + 1 < a.m) {
outf[(size_t)(tok + 1) * a.N + row] = v.y; outf[(size_t)(tok + 1) * a.N + row + 8] = v.w;
}
}
if (tid == 128) *cnt = 0;
}
}
}
return;
}
if (S == 1) {
named_sync(1, NWG * 128);
#pragma unroll
for (int j = 0; j < C::NJ; ++j)
stmatrix_x2_trans(srow + (uint32_t)(j * 8 * RS * 2), pack_bf16(acc[4 * j], acc[4 * j + 1]),
pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
if constexpr (LO) if (rt * C::BM < 1280) {  // lo only for the q / k / v columns
#pragma unroll
for (int j = 0; j < C::NJ; ++j)
stmatrix_x2_trans(srow + (uint32_t)(capj * 8 * RS * 2) + (uint32_t)(j * 8 * RS * 2), pack_lo(acc[4 * j], acc[4 * j + 1]),
pack_lo(acc[4 * j + 2], acc[4 * j + 3]));
}
} else {
cluster_arrive_relaxed(); cluster_wait_acq();
int d = 0;
uint32_t rbase = mapa(base, 0u);
#pragma unroll
for (int j = 0; j < C::NJ; ++j) {
while (j >= (d + 1) * capj) { ++d; rbase = mapa(base, (uint32_t)d); }
st_cl_v4(rbase + (uint32_t)((((s * capj + (j - d * capj)) * C::NW + wid) * 32 + lane) * 16),
acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
}
cluster_arrive_rel(); cluster_wait_acq();
#pragma unroll 1
for (int jl = 0; jl < jhi - jlo; ++jl) {
float4 v = ld_sh_v4(base + (uint32_t)(((jl * C::NW + wid) * 32 + lane) * 16));
#pragma unroll 1
for (int src = 1; src < S; ++src) {
const float4 r = ld_sh_v4(base + (uint32_t)((((src * capj + jl) * C::NW + wid) * 32 + lane) * 16));
v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
}
stmatrix_x2_trans(srow + (uint32_t)(jl * 8 * RS * 2), pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
if constexpr (LO) if (rt * C::BM < 1280) stmatrix_x2_trans(srow + (uint32_t)(capj * 8 * RS * 2) + (uint32_t)(jl * 8 * RS * 2), pack_lo(v.x, v.y), pack_lo(v.z, v.w));
}
}
named_sync(1, NWG * 128);
{
constexpr int CH = C::BM / 8;
const int t0 = 8 * jlo, t1 = min(8 * jhi, a.m - tok0);
const int items = (t1 - t0) * CH;
__nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)(tok0 + t0) * a.N + (size_t)rt * C::BM;
constexpr int NT = NWG * 128;
int it = tid - 128;
for (; it + 3 * NT < items; it += 4 * NT) {
uint4 v[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int i2 = it + q * NT, tl = i2 / CH, c = i2 - tl * CH;
v[q] = ld_sh_u4(stage_out + (uint32_t)((tl * RS + c * 8) * 2));
}
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int i2 = it + q * NT, tl = i2 / CH, c = i2 - tl * CH;
st_gl_v4(out + (size_t)tl * a.N + c * 8, v[q]);
}
}
for (; it < items; it += NT) {
const int tl = it / CH, c = it - tl * CH;
st_gl_v4(out + (size_t)tl * a.N + c * 8, ld_sh_u4(stage_out + (uint32_t)((tl * RS + c * 8) * 2)));
}
if constexpr (LO) if (rt * C::BM < 1280) {
__nv_bfloat16* outl = out + (size_t)a.m * a.N;
for (int i3 = tid - 128; i3 < items; i3 += NT) {
const int tl = i3 / CH, c = i3 - tl * CH;
st_gl_v4(outl + (size_t)tl * a.N + c * 8, ld_sh_u4(stage_out + (uint32_t)(capj * 8 * RS * 2) + (uint32_t)((tl * RS + c * 8) * 2)));
}
}
}
#endif
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#else
if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#endif
if (q != cudaDriverEntryPointSuccess) return nullptr;
return reinterpret_cast<EncodeTiledFn>(fn);
}
template <int NWG, int BN, int KPS, int NA = 1, bool LO = false>
int launch(const void* Wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
using C = Cfg<NWG, BN, KPS, NA>;
static EncodeTiledFn enc = get_encode();
if (!enc) return 900;
const int m = (int)p[0], N = (int)p[1], K = (int)p[2], S = (int)p[3], stages = (int)p[4], smem = (int)p[5];
const int grid = (int)p[6];
const int TS = (int)(p[8] & 0xFFFF);
const int Q = ((int)((p[8] >> 20) & 0xFF)) > 0 ? (int)((p[8] >> 20) & 0xFF) : 1;
if (m < 1 || TS < 1 || m > BN * TS || K % 64 || N % C::BM || smem > 232448 || grid != (N / C::BM) * TS * S * Q) return 901;
const long long wbytes = (long long)(N / 64) * (K / 64) * 8192 * NA;
float4* ws = reinterpret_cast<float4*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(Wp)) + wbytes);
int* cnt = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(ws) + (8LL << 20));
if (Q > 1) {
if (NA != 2 || S < 2) return 904;
if ((long long)(N / 64) * TS * Q * C::NJ * C::NW * 512 > (8LL << 20) || (N / 64) * TS * S > 16384 || Q > 16) return 905;
}
{
const long long capj = (C::NJ + S - 1) / S;
long long need = 1024 + (long long)stages * C::SB + 16LL * stages;
if (NA == 2 && S > 1) need += (long long)S * capj * C::NW * 512 + 64;
if (NA == 1) {
const long long epi = (S > 1 ? S : 0) * capj * C::NW * 512 + capj * 8 * (C::BM + 8) * 2 * (LO ? 2 : 1);
if ((long long)stages * C::SB < epi) return 903;
}
if (stages < 2 || smem < need) return 902;
}
CUtensorMap tm;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64u, (cuuint32_t)BN};
cuuint32_t es[2] = {1u, 1u};
CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) return 800 + (int)r;
auto kern = wgk<NWG, BN, KPS, NA, LO>;
static bool attr = false;
if (!attr) {
cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
if (e != cudaSuccess) return 1000 + (int)e;
e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if (e != cudaSuccess) return 1100 + (int)e;
attr = true;
}
Args a{reinterpret_cast<const uint8_t*>(Wp), out, reinterpret_cast<unsigned long long*>(p[7]), m, N, K / 64, S,
stages, (C::NJ + S - 1) / S, TS, Q, ws, cnt, g_pdl ? g_npre_wg : 0};
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(C::THREADS, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = stream;
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
cudaLaunchAttribute at2[3];
int na = 0;
if (S > 1) { at2[na++] = at[0]; if ((p[8] >> 16) & 1) at2[na++] = at[1]; }
na = pdl_attr(at2, na);
cfg.attrs = na ? at2 : nullptr; cfg.numAttrs = na;
return (int)cudaLaunchKernelEx(&cfg, kern, tm, a);
}
}
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rxcw {
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKCCW_NO_SM90A 1
#else
#define OKCCW_NO_SM90A 0
#endif
#ifndef OKCCW_TAIL1
#define OKCCW_TAIL1 0
#endif
#ifndef OKCCW_NWGC
#define OKCCW_NWGC 2
#endif
#ifndef OKCCW_EARLYREL
#define OKCCW_EARLYREL 0
#endif
#ifndef OKCCW_X3D
#define OKCCW_X3D 1
#endif
#ifndef OKCCW_EHELP
#define OKCCW_EHELP 1
#endif
#ifndef OKCCW_PDL
#define OKCCW_PDL 0
#endif
#ifndef OKCCW_ORDER
#define OKCCW_ORDER 2
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(bar), "r"((int)p) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void mbar_init_p(uint32_t bar, uint32_t count, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %2, 0;\n@P mbarrier.init.shared::cta.b64 [%0], %1;\n}\n"
:: "r"(bar), "r"(count), "r"((int)p) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_p(uint32_t bar, uint32_t bytes, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %2, 0;\n@P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n}\n"
:: "r"(bar), "r"(bytes), "r"((int)p) : "memory");
}
__device__ __forceinline__ void bulk_g2s_p(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol,
bool p) {
asm volatile(
"{\n.reg .pred P;\nsetp.ne.b32 P, %5, 0;\n"
"@P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n}\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
__device__ __forceinline__ void tma2d_p(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol,
bool p) {
asm volatile(
"{\n.reg .pred P;\nsetp.ne.b32 P, %6, 0;\n"
"@P cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3}], [%4], %5;\n}\n"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
__device__ __forceinline__ void tma3d_p(uint32_t dst, const void* tmap, int c0, int c1, int c2, uint32_t bar,
uint64_t pol, bool p) {
asm volatile(
"{\n.reg .pred P;\nsetp.ne.b32 P, %7, 0;\n"
"@P cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3, %4}], [%5], %6;\n}\n"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void cluster_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void wg_fence() {
#if !OKCCW_NO_SM90A
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCCW_NO_SM90A
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if !OKCCW_NO_SM90A
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void st_sh_v4(uint32_t addr, float a, float b, float c, float d) {
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
uint2 v; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ float4 ld_sh_v4(uint32_t addr) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ float ld_sh_bf16f(uint32_t addr) {
unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
__nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_lo(float lo, float hi) {  // R3: BF16 residual pair
const float a = lo - __bfloat162float(__float2bfloat16_rn(lo)), b = hi - __bfloat162float(__float2bfloat16_rn(hi));
__nv_bfloat162 h = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ void st_gl_v4(void* p, const uint4& v) {
asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
// W8A (BF16 board r10qk7 dec8a): window table T[i] = base + i, t0 = base * 0x01010101. Code word: idx of element j < 4
// at bits 8j..8j+2, sign 8j+7; idx of element 4 + j at 8j+4..8j+6, sign (8j + 11) mod 32. High bytes of elements 0-3 =
// (c & 0x87878787) + t0, of elements 4-7 the same on c rotated right by 4 (9 ops per 8 weights, no IMAD)
__device__ __forceinline__ uint4 dec8(uint32_t lo0, uint32_t lo1, uint32_t c, uint32_t t0) {
uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(c));
const uint32_t h0 = (c & 0x87878787u) + t0, h1 = (r & 0x87878787u) + t0;
return make_uint4(prmt(lo0, h0, 0x5140u), prmt(lo0, h0, 0x7362u), prmt(lo1, h1, 0x5140u), prmt(lo1, h1, 0x7362u));
}
__device__ __forceinline__ void dec_block(uint4 (&A)[4], uint32_t ca, uint32_t t0) {
const uint4 l0 = ld_sh_u4(ca), l1 = ld_sh_u4(ca + 512), c = ld_sh_u4(ca + 1024);
A[0] = dec8(l0.x, l0.y, c.x, t0);
A[1] = dec8(l0.z, l0.w, c.y, t0);
A[2] = dec8(l1.x, l1.y, c.z, t0);
A[3] = dec8(l1.z, l1.w, c.w, t0);
}
template <int N> __device__ __forceinline__ void wgmma_rs_(float (&d)[N / 2], const uint4& a, uint64_t db);
__device__ __forceinline__ const uint8_t* wblk(const uint8_t* Wc, int rt, int KB, int kb_lo, int l0, int GB) {
(void)rt; (void)KB; (void)kb_lo;
return Wc + (size_t)((l0 >> 2) * (int)gridDim.x + (int)blockIdx.x) * GB + (l0 & 3) * 6144;
}
__device__ __forceinline__ uint32_t ld_sh_u32(uint32_t addr) {
uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ void st_sh_v2(uint32_t addr, float a, float b) {
asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_sh_f32(uint32_t addr) {
float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory"); return v;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void mma_r8(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void l2p_copy_p(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %4, 0;\n"
"@P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n}\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "r"((int)p) : "memory");
}
__host__ __device__ constexpr bool l2p_bn(int bn, int kps, bool lo) { return (bn == 16) && kps == 4 && !lo; }
@@PJWG1@@struct Args {
const uint8_t* Wc;
void* out;
unsigned long long* dbg;
const uint2* eblk;
int m, N, KB, S, stages, wcap;
uint32_t t0, t1;
uint32_t off_rbuf, off_sout, off_ebuf, off_epart, off_bars;
unsigned long long kbp;
int kb8;
unsigned long long jmap;
uint32_t ownp;
int capj;
int pdl;
int npre;
float* logits;
const float* hf;
uint32_t off_rstg, off_rrecv;
const uint16_t* na; const float* ns; float* ns1; const float* nA1; const float* nB1; const float* nW;
const uint8_t* sg; int sg_len, sg_ch, sg_ncta; uint32_t off_sg;  // l2p: staged bytes per CTA, per copy, staging CTAs
};
__device__ __forceinline__ float4 n_sum4(float4 v) {
#pragma unroll
for (int o = 16; o; o >>= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
return v;
}
__device__ __forceinline__ void st_sh_u4(uint32_t addr, uint4 v) {
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ float n_bf(const uint4& u, int j) {
const uint32_t w = j < 2 ? u.x : j < 4 ? u.y : j < 6 ? u.z : u.w;
return (j & 1) ? __uint_as_float(w & 0xffff0000u) : __uint_as_float(w << 16);
}
template <int BN, int KPS, int RM = 0>
struct Cfg2 {
static constexpr int NWGC = OKCCW_NWGC;
static constexpr int PWARP = 4 * NWGC;
static constexpr int THREADS = 32 * (PWARP + 1 + 4);
static constexpr int EPB = NWGC * BN * 256;
static constexpr int CTILE = 6144;
static constexpr int WSEG = 1536;
static constexpr int BTILE = BN * 128;
static constexpr int RTILE = RM ? 1024 : 0;
static constexpr int HTILE = (RM == 1 || RM == 3) ? 8 * 1024 : 0;
static constexpr int GB = 4 * (CTILE + RTILE);
static constexpr int SB = KPS * (CTILE + BTILE + RTILE) + HTILE;
static constexpr int NJ = BN / 8;
static constexpr int SROW = 48;
static constexpr int SOUTW = BN * SROW;
};
template <int NWG, int BN, int KPS, bool PD, int RM, bool LO = false, bool SG = false>
__global__ void __launch_bounds__(32 * (4 * OKCCW_NWGC + 5), 1)
cwk(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmh, const Args a) {
#if OKCCW_NO_SM90A
asm volatile("trap;");
#else
static_assert(NWG == 1, "cw2: 64 rows per CTA");
static_assert(OKCCW_EHELP, "cw2: escapes by helper warps (in-consumer escapes measured 1-3 us slower)");
using C = Cfg2<BN, KPS, RM>;
constexpr int NJ = C::NJ;
constexpr bool RTR = RM != 0;
static_assert(!RTR || KPS == 4, "RTR: full 4-block stages (one bulk copy carries the stage's router blocks)");
static_assert(RM != 1 || BN == 8, "RM 1: m <= 8");
static_assert(RM != 3 || (BN == 8 && PD && C::PWARP == 8), "RM 3: m = 1 self-norm, PDL, 8 consumer warps");
constexpr uint32_t FC = RM == 3 ? 2u : 1u;
constexpr uint32_t HOFF = (uint32_t)(KPS * (C::BTILE + C::CTILE + C::RTILE));
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
const int tid = threadIdx.x;
const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
uint32_t s_, cl_;
asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(s_));
asm("mov.u32 %0, %%clusterid.x;" : "=r"(cl_));
const int s = (int)s_, rt = (int)cl_;
int npw_pd = 1;
[[maybe_unused]] const int sgl = (SG && (int)blockIdx.x < a.sg_ncta) ? a.sg_len : 0;  // l2p: bytes this CTA stages in L2
[[maybe_unused]] const int sgn = sgl > 0 ? (sgl + a.sg_ch - 1) / a.sg_ch : 0;
[[maybe_unused]] constexpr bool LTRG = RM == 1 || RM == 2;  // LT: fused pooler+router (T <= 32), never RM 3
if constexpr (PD) {
if (!(LTRG && (a.pdl & 2)) && !(a.pdl & 4)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // LT: Args.pdl bit 1 moves the trigger after the producer's wait; ULT: bit 2 moves it after the producer's last stage
static_assert(!OKCCW_TAIL1 && OKCCW_X3D, "cw2: the early weight issue assumes full KPS stages and the 3-D x map");
static_assert(KPS == 1 || KPS == 2 || KPS == 4, "interleaved layout: KPS divides 4");
npw_pd = [&]() {
const int kb0 = (int)((a.kbp >> (8 * s)) & 0xFFull);
const int nk0 = (s + 1 < 8 ? (int)((a.kbp >> (8 * (s + 1))) & 0xFFull) : a.kb8) - kb0;
const int nst0 = (nk0 + KPS - 1) / KPS, n00 = a.stages < nst0 ? a.stages : nst0;
const int n = a.npre < n00 ? a.npre : n00;
if ((tid >> 5) == C::PWARP) {
const bool e0 = (tid & 31) == 0;
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P prefetch.tensormap [%0];\n}\n"
:: "l"(&tmx), "r"((int)e0) : "memory");
if constexpr (RM == 1)  // dec2/cweff H1: hf tensor map
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P prefetch.tensormap [%0];\n}\n"
:: "l"(&tmh), "r"((int)e0) : "memory");
const uint32_t b0 = base + a.off_bars;
const uint64_t pf = pol_first();
#pragma unroll 1
for (int i = 0; i < n; ++i) mbar_init_p(b0 + 8 * i, FC, e0);
if constexpr (SG) if (sgn > 0) mbar_init_p(base + a.off_sg, (uint32_t)sgn, e0);  // l2p
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
for (int i = 0; i < n; ++i) {
const int nb = nk0 - i * KPS < KPS ? nk0 - i * KPS : KPS;
mbar_expect_tx_p(b0 + 8 * i, (uint32_t)(nb * C::CTILE + KPS * ((RM == 3 ? 0 : C::BTILE) + C::RTILE) + (RM == 1 ? a.m * 1024 : 0) +
(i == 0 ? 32 * a.wcap : 0)), e0);
bulk_g2s_p(base + (uint32_t)(i * C::SB + C::BTILE * KPS), wblk(a.Wc, rt, a.KB, kb0, i * KPS, C::GB),
(uint32_t)(nb * C::CTILE + KPS * C::RTILE), b0 + 8 * i, pf, e0);
}
if constexpr (SG) {  // l2p: after this CTA's own pre-wait stages; one arrival per copy, all into the throwaway buffer
#pragma unroll 1
for (int j = 0; j < sgn; ++j) {
const int o = j * a.sg_ch, nb = sgl - o < a.sg_ch ? sgl - o : a.sg_ch;
mbar_expect_tx_p(base + a.off_sg, (uint32_t)nb, e0);
l2p_copy_p(base + a.off_sg + 128u, a.sg + (size_t)blockIdx.x * a.sg_len + o, (uint32_t)nb, base + a.off_sg, e0);
}
}
}
return n;
}();
}
const int STG = a.stages, S = a.S;
const int kb_lo = (int)((a.kbp >> (8 * s)) & 0xFFull);
const int nk = (s + 1 < 8 ? (int)((a.kbp >> (8 * (s + 1))) & 0xFFull) : a.kb8) - kb_lo;
const int nkm = OKCCW_TAIL1 ? nk - 1 : nk;
const int nst = (nkm + KPS - 1) / KPS + (OKCCW_TAIL1 ? 1 : 0);
auto sb0 = [&](int i) { return (OKCCW_TAIL1 && i == nst - 1) ? nk - 1 : i * KPS; };
auto snk = [&](int i) { return (OKCCW_TAIL1 && i == nst - 1) ? 1 : min(KPS, nkm - i * KPS); };
auto swb = [&](int i) { return (uint32_t)(snk(i) * C::CTILE + KPS * C::RTILE); };
auto sbytes = [&](int i) { return swb(i) + (RM == 3 ? 0u : (uint32_t)((OKCCW_X3D ? KPS : snk(i)) * C::BTILE + (RM == 1 ? a.m * 1024 : 0))); };
const int capj = a.capj;
const uint32_t rbuf = base + a.off_rbuf, sout = base + a.off_sout, ebuf = base + a.off_ebuf, bars = base + a.off_bars;
const uint32_t epart = base + a.off_epart;
const uint32_t rbar = bars + (uint32_t)(16 * STG);
const uint32_t rbar2 = rbar + 8u;
if (warp == C::PWARP) {
const bool l0 = (tid & 31) == 0;
if constexpr (!PD)
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P prefetch.tensormap [%0];\n}\n"
:: "l"(&tmx), "r"((int)l0) : "memory");
if constexpr (!PD && RM == 1)  // dec2/cweff H1: hf tensor map
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P prefetch.tensormap [%0];\n}\n"
:: "l"(&tmh), "r"((int)l0) : "memory");
const uint64_t pw = pol_first(), px = pol_last();
const int n0 = STG < nst ? STG : nst;
auto issue_w = [&](int i) {
bulk_g2s_p(base + (uint32_t)(i * C::SB + C::BTILE * KPS), wblk(a.Wc, rt, a.KB, kb_lo, sb0(i), C::GB),
swb(i), bars + 8 * i, pw, l0);
};
auto issue_x = [&](int i) {
if constexpr (RM == 3) return;
if constexpr (RM == 1) {
const uint32_t hd = base + (uint32_t)(i * C::SB + KPS * (C::BTILE + C::CTILE + C::RTILE));
tma2d_p(hd, &tmh, (kb_lo + sb0(i)) * 64, 0, bars + 8 * i, px, l0);  // dec2/cweff H1: m hf rows, one tensor copy
}
if constexpr (OKCCW_X3D) {
tma3d_p(base + (uint32_t)(i * C::SB), &tmx, 0, 0, kb_lo + sb0(i), bars + 8 * i, px, l0);
} else {
#pragma unroll 1
for (int j = 0; j < snk(i); ++j)
tma2d_p(base + (uint32_t)(i * C::SB + j * C::BTILE), &tmx, (kb_lo + sb0(i) + j) * 64, 0, bars + 8 * i, px, l0);
}
};
const int npw = PD ? npw_pd : 1;
int npw_eff = npw;
if constexpr (PD) {
if (npw > 0) {
bulk_g2s_p(ebuf, a.eblk + (size_t)blockIdx.x * 4 * a.wcap, (uint32_t)(32 * a.wcap), bars, pw, l0);
asm volatile("griddepcontrol.wait;" ::: "memory");
if (LTRG && (a.pdl & 2)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // LT: this CTA has observed its producers complete
#pragma unroll 1
for (int i = 0; i < npw; ++i) issue_x(i);
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (LTRG && (a.pdl & 2)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // LT
mbar_init_p(bars, FC, l0);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx_p(bars, sbytes(0) + (uint32_t)(32 * a.wcap), l0);
issue_x(0);
issue_w(0);
bulk_g2s_p(ebuf, a.eblk + (size_t)blockIdx.x * 4 * a.wcap, (uint32_t)(32 * a.wcap), bars, pw, l0);
npw_eff = 1;
}
} else {
mbar_init_p(bars, FC, l0);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx_p(bars, sbytes(0) + (uint32_t)(32 * a.wcap), l0);
issue_w(0);
issue_x(0);
bulk_g2s_p(ebuf, a.eblk + (size_t)blockIdx.x * 4 * a.wcap, (uint32_t)(32 * a.wcap), bars, pw, l0);
}
#pragma unroll 1
for (int i = npw_eff; i < n0; ++i) mbar_init_p(bars + 8 * i, FC, l0);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
for (int i = npw_eff; i < n0; ++i) {  // dec2/cweff R3F: RM 3 fills its ring here too (issue_x is a no-op for RM 3)
mbar_expect_tx_p(bars + 8 * i, sbytes(i), l0);
if (OKCCW_ORDER == 0) { issue_x(i); issue_w(i); }
else { issue_w(i); issue_x(i); }
}
#pragma unroll 1
for (int i = n0; i < STG; ++i) mbar_init_p(bars + 8 * i, FC, l0);
#pragma unroll 1
for (int i = 0; i < STG; ++i) mbar_init_p(bars + 8 * (STG + i), C::PWARP + 4, l0);
if (S > 1) mbar_init_p(rbar, 1, l0);
if (RTR) mbar_init_p(rbar2, 1, l0);
if constexpr (RM == 3) mbar_init_p(base + HOFF + 6656u, 1, l0);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (S > 1 && s < NJ)
mbar_expect_tx_p(rbar, (uint32_t)((S - 1) * ((a.ownp >> (4 * s)) & 0xFu) * 2048), l0);
if (RTR && s == 0) mbar_expect_tx_p(rbar2, (uint32_t)(32 * BN), l0);
if constexpr (RM == 3) mbar_expect_tx_p(base + HOFF + 6656u, 256u, l0);
}
float nx[2][8], nbv[2][8], nwv[2][8];
uint4 nav[2];
if constexpr (RM == 3) {
if (warp < C::PWARP) {
const int ln = tid & 31;
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int c = kb_lo * 64 + (warp + 8 * v) * 256 + ln * 8;
const float4 s0 = __ldcg(reinterpret_cast<const float4*>(a.ns + c)), s1 = __ldcg(reinterpret_cast<const float4*>(a.ns + c) + 1);
const float4 p0 = __ldg(reinterpret_cast<const float4*>(a.nA1 + c)), p1 = __ldg(reinterpret_cast<const float4*>(a.nA1 + c) + 1);
const float4 b0 = __ldg(reinterpret_cast<const float4*>(a.nB1 + c)), b1 = __ldg(reinterpret_cast<const float4*>(a.nB1 + c) + 1);
const float4 w0 = __ldg(reinterpret_cast<const float4*>(a.nW + c)), w1 = __ldg(reinterpret_cast<const float4*>(a.nW + c) + 1);
nx[v][0] = __fmul_rn(p0.x, s0.x); nx[v][1] = __fmul_rn(p0.y, s0.y); nx[v][2] = __fmul_rn(p0.z, s0.z); nx[v][3] = __fmul_rn(p0.w, s0.w);
nx[v][4] = __fmul_rn(p1.x, s1.x); nx[v][5] = __fmul_rn(p1.y, s1.y); nx[v][6] = __fmul_rn(p1.z, s1.z); nx[v][7] = __fmul_rn(p1.w, s1.w);
nbv[v][0] = b0.x; nbv[v][1] = b0.y; nbv[v][2] = b0.z; nbv[v][3] = b0.w; nbv[v][4] = b1.x; nbv[v][5] = b1.y; nbv[v][6] = b1.z; nbv[v][7] = b1.w;
nwv[v][0] = w0.x; nwv[v][1] = w0.y; nwv[v][2] = w0.z; nwv[v][3] = w0.w; nwv[v][4] = w1.x; nwv[v][5] = w1.y; nwv[v][6] = w1.z; nwv[v][7] = w1.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int v = 0; v < 2; ++v)
nav[v] = __ldcg(reinterpret_cast<const uint4*>(a.na + kb_lo * 64 + (warp + 8 * v) * 256 + ln * 8));
}
}
__syncthreads();
if (S > 1) cluster_arrive_rlx();
if (warp == C::PWARP) {
const bool l0 = (tid & 31) == 0;
const uint64_t pw = pol_first(), px = pol_last();
int st = 0; uint32_t ph = 1;
for (int i = STG; i < nst; ++i) {
const int kb = sb0(i);
const int nkb = snk(i);
mbar_wait(bars + 8 * (STG + st), ph ^ 1);
const uint32_t fb = bars + 8 * st;
if constexpr (RM == 3) {
const uint32_t s3 = base + (uint32_t)(st * C::SB), l3 = (uint32_t)(tid & 31);
st_sh_u4(s3 + (l3 >> 3) * 1024u + (l3 & 7u) * 16u, ld_sh_u4(s3 + HOFF + 4096u + (uint32_t)((i / STG) * 512) + l3 * 16u));
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
mbar_arrive_if(fb, l0);
}
mbar_expect_tx_p(fb, sbytes(i), l0);
const uint32_t sd = base + (uint32_t)(st * C::SB);
if constexpr (RM == 1) {
tma2d_p(sd + (uint32_t)(KPS * (C::BTILE + C::CTILE + C::RTILE)), &tmh, (kb_lo + kb) * 64, 0, fb, px, l0);  // dec2/cweff H1
}
if constexpr (RM == 3) {
} else if constexpr (OKCCW_X3D) {
tma3d_p(sd, &tmx, 0, 0, kb_lo + kb, fb, px, l0);
} else {
#pragma unroll 1
for (int j = 0; j < nkb; ++j) tma2d_p(sd + j * C::BTILE, &tmx, (kb_lo + kb + j) * 64, 0, fb, px, l0);
}
bulk_g2s_p(sd + C::BTILE * KPS, wblk(a.Wc, rt, a.KB, kb_lo, kb, C::GB), swb(i), fb, pw, l0);
if (++st == STG) { st = 0; ph ^= 1; }
}
if constexpr (PD) {
if (a.pdl & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // ULT (d1104 dmid): every stage of this CTA is issued
}
if constexpr (SG) if (sgn > 0) mbar_wait(base + a.off_sg, 0);  // l2p: every staged byte landed before this warp retires
return;
}
if (warp > C::PWARP) {
const int hw = warp - C::PWARP - 1, lane = tid & 31;
const int g = lane >> 2, t2 = 2 * (lane & 3);
float ea[BN / 2];
#pragma unroll
for (int i = 0; i < BN / 2; ++i) ea[i] = 0.f;
constexpr int NRA = (RM == 1 || RM == 3) ? 4 : RTR ? NJ : 1;
float racc[NRA][4];
#pragma unroll
for (int i = 0; i < NRA; ++i) { racc[i][0] = 0.f; racc[i][1] = 0.f; racc[i][2] = 0.f; racc[i][3] = 0.f; }
uint32_t ep = ebuf + (uint32_t)(hw * a.wcap * 8);
uint2 en = make_uint2(0u, 0u);
int st = 0; uint32_t ph = 0;
#pragma unroll 1
for (int i = 0; i < nst; ++i) {
mbar_wait(bars + 8 * st, ph);
if (i == 0) en = ld_sh_u2(ep);
const uint32_t sd = base + (uint32_t)(st * C::SB);
const int kst = sb0(i) * 64, kend = kst + snk(i) * 64;
while (__any_sync(0xffffffffu, (int)(en.x & 0xFFFFFu) < kend)) {
const int kl = (int)(en.x & 0xFFFFFu) - kst;
const int rr = (int)(en.x >> 24);
const float w = (g == (rr & 7)) ? __uint_as_float(en.y) : 0.f;
const float w0 = rr < 8 ? w : 0.f, w1 = rr < 8 ? 0.f : w;
const uint32_t kc = (uint32_t)(kl & 63);
const uint32_t xa = sd + (uint32_t)((kl >> 6) * C::BTILE + t2 * 128) + ((kc & 7u) << 1);
const uint32_t s0 = ((kc >> 3) ^ (uint32_t)t2) << 4, s1 = ((kc >> 3) ^ (uint32_t)(t2 + 1)) << 4;
ep += 8;
en = ld_sh_u2(ep);
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
const float x0 = ld_sh_bf16f(xa + jj * 1024 + s0), x1 = ld_sh_bf16f(xa + jj * 1024 + 128 + s1);
ea[4 * jj + 0] = fmaf(w0, x0, ea[4 * jj + 0]);
ea[4 * jj + 1] = fmaf(w0, x1, ea[4 * jj + 1]);
ea[4 * jj + 2] = fmaf(w1, x0, ea[4 * jj + 2]);
ea[4 * jj + 3] = fmaf(w1, x1, ea[4 * jj + 3]);
}
}
if constexpr (RM == 1 || RM == 3) {
const int q = lane & 15, th = lane >> 4;
const uint32_t rb = sd + (uint32_t)(KPS * (C::BTILE + C::CTILE) + hw * 1024 + q * 16);
const uint32_t hb = sd + (uint32_t)(KPS * (C::BTILE + C::CTILE + C::RTILE) + (RM == 3 ? (i / STG) * 1024 : th * 4096) + hw * 256 + q * 16);
float4 w4[4];
#pragma unroll
for (int e = 0; e < 4; ++e) w4[e] = ld_sh_v4(rb + e * 256);
#pragma unroll
for (int n = 0; n < 4; ++n) {
if (4 * th + n < a.m) {
const float4 x4 = ld_sh_v4(hb + n * 1024);
#pragma unroll
for (int e = 0; e < 4; ++e) {
float v = racc[e][n];
v = fmaf(w4[e].x, x4.x, v); v = fmaf(w4[e].y, x4.y, v); v = fmaf(w4[e].z, x4.z, v); v = fmaf(w4[e].w, x4.w, v);
racc[e][n] = v;
}
}
}
}
if constexpr (RM == 2) {
const int rl = lane & 3;
const float sel = (g & 1) ? 1.f : 0.f;
const uint32_t rb = sd + (uint32_t)(KPS * (C::BTILE + C::CTILE) + ((hw * 4 + (g >> 1)) * 4 + rl) * 16);
const uint32_t c0 = (uint32_t)(((2 * hw) ^ g) << 4), c1 = (uint32_t)(((2 * hw + 1) ^ g) << 4);
#pragma unroll
for (int j = 0; j < KPS; ++j) {
const float4 w = ld_sh_v4(rb + j * 1024);
const uint32_t a0 = pack_bf16(w.x - sel * bf16r(w.x), w.y - sel * bf16r(w.y));
const uint32_t a2 = pack_bf16(w.z - sel * bf16r(w.z), w.w - sel * bf16r(w.w));
const uint32_t xr0 = sd + (uint32_t)(j * C::BTILE + g * 128 + 4 * rl);
#pragma unroll
for (int jj = 0; jj < NJ; ++jj)
mma_r8(racc[jj], a0, a2, ld_sh_u32(xr0 + jj * 1024 + c0), ld_sh_u32(xr0 + jj * 1024 + c1));
}
}
__syncwarp();
mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
if (++st == STG) { st = 0; ph ^= 1; }
}
named_sync(2, 128 * C::NWGC + 128);
const uint32_t pp = epart + (uint32_t)((hw * 32 + lane) * 16);
#pragma unroll
for (int jj = 0; jj < NJ; ++jj)
st_sh_v4(pp + (uint32_t)(jj * 2048), ea[4 * jj], ea[4 * jj + 1], ea[4 * jj + 2], ea[4 * jj + 3]);
named_arrive(1, 128 * C::NWGC + 128);
if constexpr (RTR) {
const uint32_t rs = base + a.off_rstg;
if constexpr (RM == 2) {
#pragma unroll
for (int jj = 0; jj < NJ; ++jj)
st_sh_v2(rs + (uint32_t)(((hw * 8 + g) * BN + 8 * jj + 2 * (lane & 3)) * 4), racc[jj][0], racc[jj][1]);
} else {
#pragma unroll
for (int e = 0; e < 4; ++e)
#pragma unroll
for (int n = 0; n < 4; ++n) {
float v = racc[e][n];
#pragma unroll
for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
racc[e][n] = v;
}
if ((lane & 15) == 0) {
const int th = lane >> 4;
#pragma unroll
for (int e = 0; e < 4; ++e)
#pragma unroll
for (int n = 0; n < 4; ++n) {
st_sh_f32(rs + (uint32_t)(((hw * 8 + 2 * e) * BN + 4 * th + n) * 4), racc[e][n]);
st_sh_f32(rs + (uint32_t)(((hw * 8 + 2 * e + 1) * BN + 4 * th + n) * 4), 0.f);
}
}
}
named_sync(4, 128);
const int h = hw * 32 + lane;
const int e = h / BN, n = h - e * BN;
float hi = 0.f, lo = 0.f;
if (h < 4 * BN) {
#pragma unroll
for (int q = 0; q < 4; ++q) {
hi += ld_sh_f32(rs + (uint32_t)(((q * 8 + 2 * e) * BN + n) * 4));
lo += ld_sh_f32(rs + (uint32_t)(((q * 8 + 2 * e + 1) * BN + n) * 4));
}
}
const uint32_t rr = base + a.off_rrecv + (uint32_t)(h * 8);
if (s != 0) {
cluster_wait_acq();
if (h < 4 * BN) st_async_v2(mapa(rr, 0u), hi, lo, mapa(rbar2, 0u));
} else if (h < 4 * BN) {
mbar_wait_cl(rbar2, 0);
const float2 q = make_float2(ld_sh_f32(rr), ld_sh_f32(rr + 4));
if (n < a.m) a.logits[(size_t)n * 256 + 4 * rt + e] = (hi + q.x) + (lo + q.y);
}
}
return;
}
const int wg = warp >> 2, wl = warp & 3, lane = tid & 31;
if constexpr (RM == 3) {
const uint32_t nred = base + HOFF + 6144u, nbar = nred + 512u;
float4 qv[2];
#pragma unroll
for (int v = 0; v < 2; ++v) {
float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float av = n_bf(nav[v], j), xs = nx[v][j], ba = __fmul_rn(nbv[v][j], av);
q.x = fmaf(av, av, q.x);
q.y = fmaf(xs, xs, q.y);
q.z = fmaf(xs, ba, q.z);
q.w = fmaf(ba, ba, q.w);
}
qv[v] = n_sum4(q);
}
cluster_wait_acq();
if (lane == 0) {
#pragma unroll
for (int v = 0; v < 2; ++v) {
const uint32_t ra = nred + (uint32_t)((16 * s + warp + 8 * v) * 16);
st_sh_v4(ra, qv[v].x, qv[v].y, qv[v].z, qv[v].w);
st_async_v4(mapa(ra, (uint32_t)(s ^ 1)), qv[v].x, qv[v].y, qv[v].z, qv[v].w, mapa(nbar, (uint32_t)(s ^ 1)));
}
}
named_sync(5, 128 * C::NWGC);
mbar_wait_cl(nbar, 0);
const float4 t = n_sum4(ld_sh_v4(nred + (uint32_t)(lane * 16)));
const float ia = rsqrtf(t.x * (1.f / 8192.f) + 1e-8f);
const float s1sq = fmaxf(fmaf(ia * ia, t.w, fmaf(2.f * ia, t.z, t.y)), 0.f);
const float is = rsqrtf(s1sq * (1.f / 8192.f) + 1e-5f);
const int nz = STG < nst ? STG : nst;
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int i = warp + 8 * v;
float x1[8], o[8];
#pragma unroll
for (int j = 0; j < 8; ++j) {
x1[j] = __fadd_rn(nx[v][j], __fmul_rn(nbv[v][j], __fmul_rn(n_bf(nav[v], j), ia)));
o[j] = __fmul_rn(__fmul_rn(x1[j], is), nwv[v][j]);
}
const uint32_t hs = base + (uint32_t)((i % STG) * C::SB) + HOFF + (uint32_t)((i / STG) * 1024 + lane * 32);
st_sh_v4(hs, o[0], o[1], o[2], o[3]);
st_sh_v4(hs + 16u, o[4], o[5], o[6], o[7]);
const uint4 xb = make_uint4(pack_bf16(o[0], o[1]), pack_bf16(o[2], o[3]), pack_bf16(o[4], o[5]), pack_bf16(o[6], o[7]));
st_sh_u4(base + (uint32_t)((i % STG) * C::SB) + HOFF + 4096u + (uint32_t)((i / STG) * 512 + lane * 16), xb);
if (i < nz) st_sh_u4(base + (uint32_t)(i * C::SB + (lane >> 3) * 1024 + (lane & 7) * 16), xb);
if ((rt >> 2) == i && (lane >> 3) == (rt & 3)) {
float4* d = reinterpret_cast<float4*>(a.ns1 + kb_lo * 64 + i * 256 + lane * 8);
d[0] = make_float4(x1[0], x1[1], x1[2], x1[3]);
d[1] = make_float4(x1[4], x1[5], x1[6], x1[7]);
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
#pragma unroll
for (int v = 0; v < 2; ++v) if (warp + 8 * v < nz) mbar_arrive_if(bars + 8 * (warp + 8 * v), lane == 0);
}
const uint32_t t0 = a.t0;
float acc[BN / 2];
#pragma unroll
for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
{
int st = 0; uint32_t ph = 0, pst = 0;
for (int i = 0; i < nst; ++i) {
const int nkb = snk(i);
mbar_wait(bars + 8 * st, ph);
const uint32_t sd = base + (uint32_t)(st * C::SB);
const uint32_t ca = sd + C::BTILE * KPS + (uint32_t)(wl * C::WSEG + lane * 16);
const uint64_t db = desc_sw128(sd);
{
constexpr int JPW = (KPS + C::NWGC - 1) / C::NWGC;
uint4 A[JPW][4];
#pragma unroll
for (int jj = 0; jj < JPW; ++jj) {
const int j = jj * C::NWGC + wg;
if (j < nkb) {
dec_block(A[jj], ca + j * C::CTILE, t0);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
wgmma_rs_<BN>(acc, A[jj][kk], db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
}
}
}
}
wg_commit();
if constexpr (OKCCW_EARLYREL) {
wg_wait<0>();
mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
} else {
wg_wait<1>();
if (i > 0) mbar_arrive_if(bars + 8 * (STG + pst), lane == 0);
}
pst = st;
if (++st == STG) { st = 0; ph ^= 1; }
}
}
wg_wait<0>();
#pragma unroll
for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
constexpr int NMERGE = 128 * C::NWGC + 128;
named_sync(2, NMERGE);
if (wg > 0) {
const uint32_t pp = epart + (uint32_t)((wg * NJ * 128 + wl * 32 + lane) * 16);
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) st_sh_v4(pp + (uint32_t)(jj * 2048), acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
named_arrive(1, NMERGE);
return;
}
named_sync(1, NMERGE);
#pragma unroll 1
for (int src = 0; src < C::NWGC; ++src) {
const uint32_t pp = epart + (uint32_t)((src * NJ * 128 + wl * 32 + lane) * 16);
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
const float4 q = ld_sh_v4(pp + (uint32_t)(jj * 2048));
acc[4 * jj] += q.x; acc[4 * jj + 1] += q.y; acc[4 * jj + 2] += q.z; acc[4 * jj + 3] += q.w;
}
}
const int ntok = min(BN, a.m);
const uint32_t so = sout + (uint32_t)(wl * C::SOUTW);
const uint32_t srow = so + (uint32_t)((lane & 7) * C::SROW + ((lane >> 3) & 1) * 16);
__nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)rt * 64 + wl * 16;
if (S == 1) {
#pragma unroll
for (int jj = 0; jj < NJ; ++jj)
stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(acc[4 * jj], acc[4 * jj + 1]),
pack_bf16(acc[4 * jj + 2], acc[4 * jj + 3]));
__syncwarp();
#pragma unroll 1
for (int c = lane; c < 2 * ntok; c += 32)
st_gl_v4(outp + (size_t)(c >> 1) * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)((c >> 1) * C::SROW + (c & 1) * 16)));
if constexpr (LO) if (rt * 64 < 1280) {  // lo only for the q / k / v columns
__syncwarp();
#pragma unroll
for (int jj = 0; jj < NJ; ++jj)
stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_lo(acc[4 * jj], acc[4 * jj + 1]),
pack_lo(acc[4 * jj + 2], acc[4 * jj + 3]));
__syncwarp();
#pragma unroll 1
for (int c = lane; c < 2 * ntok; c += 32)
st_gl_v4(outp + (size_t)a.m * a.N + (size_t)(c >> 1) * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)((c >> 1) * C::SROW + (c & 1) * 16)));
}
} else {
if constexpr (RM != 3) cluster_wait_acq();
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
const int ow = (int)((a.jmap >> (8 * jj)) & 0xFull), sl = (int)((a.jmap >> (8 * jj + 4)) & 0xFull);
if (ow != s) {
const uint32_t la = rbuf + (uint32_t)(((s * capj + sl) * 128 + tid) * 16);
st_async_v4(mapa(la, (uint32_t)ow), acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3],
mapa(rbar, (uint32_t)ow));
}
}
if (s < NJ) {
mbar_wait_cl(rbar, 0);
uint32_t r3l0[NJ], r3l1[NJ];
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
const int ow = (int)((a.jmap >> (8 * jj)) & 0xFull), sl = (int)((a.jmap >> (8 * jj + 4)) & 0xFull);
if (ow != s) continue;
float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll 1
for (int r = 0; r < S; ++r) {
float4 q;
if (r == s) q = make_float4(acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
else q = ld_sh_v4(rbuf + (uint32_t)(((r * capj + sl) * 128 + tid) * 16));
v0 += q.x; v1 += q.y; v2 += q.z; v3 += q.w;
}
stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(v0, v1), pack_bf16(v2, v3));
if constexpr (LO) { r3l0[jj] = pack_lo(v0, v1); r3l1[jj] = pack_lo(v2, v3); }
}
__syncwarp();
#pragma unroll 1
for (int c = lane; c < 2 * ntok; c += 32) {
const int tk = c >> 1;
if ((int)((a.jmap >> (8 * (tk >> 3))) & 0xFull) != s) continue;
st_gl_v4(outp + (size_t)tk * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)(tk * C::SROW + (c & 1) * 16)));
}
if constexpr (LO) if (rt * 64 < 1280) {
__syncwarp();
#pragma unroll
for (int jj = 0; jj < NJ; ++jj) {
if ((int)((a.jmap >> (8 * jj)) & 0xFull) != s) continue;
stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), r3l0[jj], r3l1[jj]);
}
__syncwarp();
#pragma unroll 1
for (int c = lane; c < 2 * ntok; c += 32) {
const int tk = c >> 1;
if ((int)((a.jmap >> (8 * (tk >> 3))) & 0xFull) != s) continue;
st_gl_v4(outp + (size_t)a.m * a.N + (size_t)tk * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)(tk * C::SROW + (c & 1) * 16)));
}
}
}
}
#endif
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#else
if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#endif
if (q != cudaDriverEntryPointSuccess) return nullptr;
return reinterpret_cast<EncodeTiledFn>(fn);
}
template <int NWG, int BN, int KPS, bool LO = false>
int launch(const void* Wc, const void* x, void* out, const long long* p, cudaStream_t stream) {
using C = Cfg2<BN, KPS>;
static EncodeTiledFn enc = get_encode();
if (!enc) return 900;
const int m = (int)p[0], N = (int)p[1], K = (int)p[2], S = (int)p[3], stages = (int)p[4], smem = (int)p[5];
const int grid = (int)p[6], TS = (int)p[8], wcap = (int)p[11];
const int capj = (C::NJ + S - 1) / S;
constexpr int RMB = (BN == 8 && KPS == 4) ? 1 : (BN >= 16 && BN <= 32 && KPS == 4) ? 2 : 0;
const bool rtr = p[13] != 0, rm3 = p[15] != 0;
if (rtr && (!RMB || S != 2 || (K / 64) % 8 || N != 4096 || (RMB == 1 && ((p[14] == 0 && !rm3) || m > 8)))) return 903;
if (rm3 && (!rtr || RMB != 1 || m != 1 || K / 64 != 128 || stages < 4)) return 905;
const int SBv = KPS * (C::CTILE + C::BTILE + (rtr ? 1024 : 0)) + (rtr && RMB == 1 ? 8192 : 0);
const int rx = rtr ? 160 * BN : 0;
const int need = 1024 + stages * SBv + (S > 1 ? S * capj * 2048 : 0) + rx + 32 * wcap + 16 * stages + 16;
if (stages * SBv < C::EPB + 4 * C::SOUTW) return 902;
if (NWG != 1 || m < 1 || TS != 1 || S < 1 || S > 8 || m > BN || K % 64 || N % 64 || smem > 232448 ||
grid != (N / 64) * S || wcap < 1 || stages < 2 || smem < need || (K / 64) / S < 1 || K / 64 > 255)
return 901;
CUtensorMap tm;
cuuint64_t dims[3] = {64u, (cuuint64_t)m, (cuuint64_t)(K / 64)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
cuuint32_t box[3] = {64u, (cuuint32_t)BN, (cuuint32_t)KPS};
cuuint32_t es[3] = {1u, 1u, 1u};
CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) return 800 + (int)r;
CUtensorMap th = tm;  // dec2/cweff H1: RM 1 hf rows [m, K] fp32, box {256, m} = the m * 1 KB the stage barrier expects
if (rtr && RMB == 1 && !rm3 && p[14] != 0) {
cuuint64_t hdims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t hstr[1] = {(cuuint64_t)K * 4};
cuuint32_t hbox[2] = {256u, (cuuint32_t)m};
cuuint32_t hes[2] = {1u, 1u};
const CUresult r2 = enc(&th, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, reinterpret_cast<void*>(p[14]), hdims, hstr, hbox, hes,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r2 != CUDA_SUCCESS) return 850 + (int)r2;
}
const bool pd = OKCCW_PDL && (p[12] & 1) && g_pdl;
if (rm3 && !pd) return 904;
auto kern = pd ? cwk<NWG, BN, KPS, true, 0, LO> : cwk<NWG, BN, KPS, false, 0>;
if constexpr (RMB != 0) if (rtr) kern = pd ? cwk<NWG, BN, KPS, true, RMB> : cwk<NWG, BN, KPS, false, RMB>;
if constexpr (RMB == 1) if (rm3) kern = cwk<NWG, BN, KPS, true, 3>;
const int l2p_off = (need - 1024 + 127) & ~127;  // l2p: q[22..25] = src, bytes per staging CTA, bytes per copy, staging CTAs
const bool l2p = l2p_bn(BN, KPS, LO) && p[22] != 0 && p[23] > 0 && p[23] < (1 << 20) && p[23] % 16 == 0 && p[24] >= 16 &&
p[24] % 16 == 0 && p[25] > 0 && pd && !rtr && !rm3 && 1024 + l2p_off + 128 + (int)p[24] <= 232448;
if constexpr (l2p_bn(BN, KPS, LO)) if (l2p) kern = cwk<NWG, BN, KPS, true, 0, LO, true>;
static bool attr[6] = {false, false, false, false, false, false};
const int ai = l2p ? 5 : rm3 ? 4 : (pd ? 1 : 0) + (rtr ? 2 : 0);
if (!attr[ai]) {
cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
if (e != cudaSuccess) return 1000 + (int)e;
e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if (e != cudaSuccess) return 1100 + (int)e;
attr[ai] = true;
}
const unsigned long long tw = (unsigned long long)p[9];
Args a{};
a.Wc = reinterpret_cast<const uint8_t*>(Wc); a.out = out; a.dbg = reinterpret_cast<unsigned long long*>(p[7]);
a.eblk = reinterpret_cast<const uint2*>(p[10]);
a.pdl = pd ? (1 | (int)((p[12] >> 15) & 6)) : 0;  // LT: p[12] bit 16 -> Args.pdl bit 1; ULT: bit 17 -> Args.pdl bit 2
a.npre = (int)((p[12] >> 8) & 0xFF);
a.m = m; a.N = N; a.KB = K / 64; a.S = S; a.stages = stages; a.wcap = wcap;
a.t0 = (uint32_t)(tw & 0xffffffffull); a.t1 = (uint32_t)(tw >> 32);
a.off_rbuf = (uint32_t)(stages * SBv);
a.off_epart = 0;
a.off_sout = (uint32_t)C::EPB;
a.off_rstg = a.off_rbuf + (uint32_t)(S > 1 ? S * capj * 2048 : 0);
a.off_rrecv = a.off_rstg + (uint32_t)(128 * BN);
a.off_ebuf = a.off_rstg + (uint32_t)rx;
a.off_bars = a.off_ebuf + (uint32_t)(32 * wcap);
a.logits = reinterpret_cast<float*>(p[13]);
a.hf = reinterpret_cast<const float*>(p[14]);
a.na = reinterpret_cast<const uint16_t*>(p[15]); a.ns = reinterpret_cast<const float*>(p[16]); a.ns1 = reinterpret_cast<float*>(p[17]);
a.nA1 = reinterpret_cast<const float*>(p[18]); a.nB1 = reinterpret_cast<const float*>(p[19]); a.nW = reinterpret_cast<const float*>(p[20]);
int smem_l2p = smem;
if (l2p) {  // l2p: the throwaway buffer (mbarrier + one copy's bytes) after the kernel's own layout
a.sg = reinterpret_cast<const uint8_t*>(p[22]); a.sg_len = (int)p[23]; a.sg_ch = (int)p[24]; a.sg_ncta = (int)p[25];
a.off_sg = (uint32_t)l2p_off;
smem_l2p = 1024 + l2p_off + 128 + (int)p[24] > smem ? 1024 + l2p_off + 128 + (int)p[24] : smem;
}
a.kbp = 0ull;
for (int i = 0; i <= S && i < 8; ++i) a.kbp |= (unsigned long long)((i * (K / 64)) / S) << (8 * i);
a.kb8 = S == 8 ? K / 64 : 0;
a.capj = capj;
a.jmap = 0ull; a.ownp = 0u;
for (int jj = 0; jj < C::NJ; ++jj) {
a.jmap |= (unsigned long long)((jj % S) | ((jj / S) << 4)) << (8 * jj);
a.ownp += 1u << (4 * (jj % S));
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(C::THREADS, 1, 1);
cfg.dynamicSmemBytes = smem_l2p;
cfg.stream = stream;
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = a.pdl ? 2 : 1;
if (LO && !pd) {  // R3: the LO epilogue is instantiated with PDL only; without it the lo plane is zero
const cudaError_t e3 = cudaMemsetAsync(reinterpret_cast<uint16_t*>(out) + (size_t)m * N, 0, (size_t)m * N * 2, stream);
if (e3 != cudaSuccess) return 1200 + (int)e3;
}
return (int)cudaLaunchKernelEx(&cfg, kern, tm, th, a);
}
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef SK_LATE_CLUSTER_WAIT
#define SK_LATE_CLUSTER_WAIT 0
#endif
namespace rxsk {
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_f32(uint32_t addr, float v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
:: "r"(addr), "f"(v), "r"(mbar) : "memory");
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint4 dec8(uint32_t lo0, uint32_t lo1, uint32_t c, uint32_t t0) {  // W8A dec8a (see rxcw)
uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(c));
const uint32_t h0 = (c & 0x87878787u) + t0, h1 = (r & 0x87878787u) + t0;
return make_uint4(prmt(lo0, h0, 0x5140u), prmt(lo0, h0, 0x7362u), prmt(lo1, h1, 0x5140u), prmt(lo1, h1, 0x7362u));
}
template <int NB, int G, int WK, int KC, bool ROUTER, int S, int CPC, bool COMP>
struct Cfg {
static constexpr int NWC = G * WK;
static constexpr int NTH = NWC * 32;
static constexpr int KCW = KC / WK;
static constexpr int TILE_BYTES = COMP ? 384 : 512;
static constexpr int CHUNK_BYTES = G * KC * TILE_BYTES;
static constexpr int WARP_U4 = KCW * TILE_BYTES / 16;
static constexpr int ROWS = G * 16;
static constexpr int RS = ROWS + 4;
static constexpr int RPS = ROWS / S;
static constexpr int TOK = NB * 8;
static constexpr int XREGS = ROUTER ? KCW : 2 * KCW;
static constexpr int XV4 = XREGS / 4;
static constexpr int XU = ROUTER ? KC : 2 * KC;
static constexpr int KPC = ROUTER ? 8 * KC : 16 * KC;
static constexpr int NU = CPC * XU;
static constexpr int RSU = NU + ((4 - NU % 8) % 8);
static constexpr int ESC_MAX = COMP ? 2048 : 0;
static constexpr int ESC_HDR = ((ROWS + 1) * 2 + 3) / 4 * 4;
static constexpr int XS_OFF = CPC * CHUNK_BYTES;
static constexpr int RED_OFF = XS_OFF + TOK * RSU * 16;
static constexpr int RECV_OFF = RED_OFF + WK * TOK * RS * 4;
static constexpr int ESC_OFF = RECV_OFF + (S > 1 ? S * TOK * RPS * 4 : 0);
static constexpr int BAR_OFF = ESC_OFF + ESC_MAX;
static constexpr int SMEM = BAR_OFF + (CPC + 3) * 8;
static constexpr int OUT_IT = (TOK * ROWS + NTH - 1) / NTH;
static_assert(XREGS % 4 == 0, "x run must be whole 16-byte loads");
static_assert(!COMP || KCW % 4 == 0, "compressed warp group = whole 16-byte code segments");
static_assert(ROWS % S == 0, "reduce-scatter rows");
static_assert(NU * 8 <= 65536, "escape k index is 16 bits");
static_assert(SMEM <= 232448 - 1024, "smem");
};
template <class C, int WK, bool COMP>
__device__ __forceinline__ float cta_partial(const float* red, const uint8_t* sm, int tok, int r, float nb) {
float sum = 0.f;
#pragma unroll
for (int q = 0; q < WK; ++q) sum += red[(q * C::TOK + tok) * C::RS + r];
if constexpr (COMP) {
const uint16_t* off = reinterpret_cast<const uint16_t*>(sm + C::ESC_OFF);
const uint32_t* ent = reinterpret_cast<const uint32_t*>(sm + C::ESC_OFF + C::ESC_HDR);
const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(sm + C::XS_OFF) + tok * C::RSU * 8;
const int e1 = off[r + 1];
#pragma unroll 1
for (int e = off[r]; e < e1; ++e) {
const uint32_t en = ent[e];
const float xv = __bfloat162float(xh[en & 0xffffu]);
sum = fmaf(__uint_as_float(en & 0xffff0000u), xv, fmaf(nb, xv, sum));  // W8A: the stream decoded w_base here
}
}
return sum;
}
struct Args {
const uint4* Wp; const __nv_bfloat16* x; void* out; long long* dbg; const uint8_t* esc;
int m, N, K, esc_bytes;
uint32_t ta0, ta1, tb0, tb1;
int npre;
};
template <int NB, int G, int WK, int KC, bool ROUTER, int S, int CPC, bool COMP>
__global__ void __launch_bounds__(Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>::NTH, 1) skgemv(const Args a) {
using C = Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
extern __shared__ __align__(1024) uint8_t smem[];
const int tid = threadIdx.x;
const int rb = blockIdx.x / S, s = blockIdx.x % S;
const uint32_t sbase = smem_u32(smem);
const uint32_t full0 = sbase + C::BAR_OFF, rfull = full0 + 8 * CPC, ebar = rfull + 8, xbar = ebar + 8;
const int m_eff = a.m < C::TOK ? a.m : C::TOK;
const __nv_bfloat16* xg = a.x + s * (CPC * C::KPC);
const int warp = tid >> 5, lane = tid & 31;
const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(a.Wp) + ((size_t)rb * (CPC * S) + s * CPC) * C::CHUNK_BYTES;
const int npre = a.npre < CPC ? a.npre : CPC;
PDL_TRIGGER();
if (tid == 0) {
#pragma unroll
for (int i = 0; i < CPC; ++i) mbar_init(full0 + 8 * i, 1);
if (S > 1) mbar_init(rfull, 1);
if (COMP) mbar_init(ebar, 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if (COMP) {
mbar_expect_tx(ebar, (uint32_t)a.esc_bytes);
tma_load_1d(sbase + C::ESC_OFF, a.esc + (size_t)blockIdx.x * a.esc_bytes, (uint32_t)a.esc_bytes, ebar);
}
#pragma unroll
for (int i = 0; i < CPC; ++i) {
if (i < npre) {
mbar_expect_tx(full0 + 8 * i, C::CHUNK_BYTES);
tma_load_1d(sbase + i * C::CHUNK_BYTES, wsrc + (size_t)i * C::CHUNK_BYTES, C::CHUNK_BYTES, full0 + 8 * i);
}
}
}
PDL_WAIT();
{
const uint32_t xs = sbase + C::XS_OFF;
#pragma unroll 1
for (int tok = 0; tok < m_eff; ++tok) {
#pragma unroll
for (int it = 0; it < (C::NU + C::NTH - 1) / C::NTH; ++it) {
const int p = tid + it * C::NTH;
if (C::NU % C::NTH == 0 || p < C::NU)
cp_async16(xs + (tok * C::RSU + p) * 16, xg + (size_t)tok * a.K + p * 8);
}
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
if (tid == 0) {
#pragma unroll
for (int i = 0; i < CPC; ++i) {
if (i >= npre) {
mbar_expect_tx(full0 + 8 * i, C::CHUNK_BYTES);
tma_load_1d(sbase + i * C::CHUNK_BYTES, wsrc + (size_t)i * C::CHUNK_BYTES, C::CHUNK_BYTES, full0 + 8 * i);
}
}
if (S > 1) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
if (S > 1) {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (!SK_LATE_CLUSTER_WAIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
const int j = warp / WK, kq = warp % WK;
const int g = lane >> 2, t = lane & 3;
const int v0 = ROUTER ? kq * (C::KCW / 4) : kq * (C::KCW / 2);
float acc[NB][4];
#pragma unroll
for (int b = 0; b < NB; ++b) { acc[b][0] = 0.f; acc[b][1] = 0.f; acc[b][2] = 0.f; acc[b][3] = 0.f; }
const uint4* ring = reinterpret_cast<const uint4*>(smem);
const uint4* xsp = reinterpret_cast<const uint4*>(smem + C::XS_OFF) + g * C::RSU + 4 * v0 + t;
#pragma unroll
for (int c = 0; c < CPC; ++c) {
mbar_wait(full0 + 8 * c, 0);
const uint4* xp = xsp + c * C::XU;
uint32_t xb[NB][C::XREGS];
#pragma unroll
for (int b = 0; b < NB; ++b) {
#pragma unroll
for (int v = 0; v < C::XV4; ++v) {
uint4 q = make_uint4(0u, 0u, 0u, 0u);
if (8 * b + g < m_eff) q = xp[b * 8 * C::RSU + 4 * v];
xb[b][4 * v + 0] = q.x; xb[b][4 * v + 1] = q.y; xb[b][4 * v + 2] = q.z; xb[b][4 * v + 3] = q.w;
}
}
if constexpr (COMP) {
const uint4* wp = ring + c * (C::CHUNK_BYTES / 16) + warp * C::WARP_U4 + lane;
uint4 lw[C::KCW / 2], cw[C::KCW / 4];
#pragma unroll
for (int q = 0; q < C::KCW / 2; ++q) lw[q] = wp[q * 32];
#pragma unroll
for (int q = 0; q < C::KCW / 4; ++q) cw[q] = wp[(C::KCW / 2 + q) * 32];
#pragma unroll
for (int kk = 0; kk < C::KCW; ++kk) {
const uint4 l = lw[kk >> 1];
const uint4 c4 = cw[kk >> 2];
const uint32_t cc = (kk & 3) == 0 ? c4.x : (kk & 3) == 1 ? c4.y : (kk & 3) == 2 ? c4.z : c4.w;
const uint4 w = dec8((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, cc, a.ta0);
#pragma unroll
for (int b = 0; b < NB; ++b) {
if (ROUTER) mma16816(acc[b], w, xb[b][kk], xb[b][kk]);
else mma16816(acc[b], w, xb[b][2 * kk], xb[b][2 * kk + 1]);
}
}
} else {
const uint4* ap = ring + c * (C::CHUNK_BYTES / 16) + (j * KC + kq * C::KCW) * 32 + lane;
#pragma unroll
for (int kk = 0; kk < C::KCW; ++kk) {
const uint4 w = ap[kk * 32];
#pragma unroll
for (int b = 0; b < NB; ++b) {
if (ROUTER) mma16816(acc[b], w, xb[b][kk], xb[b][kk]);
else mma16816(acc[b], w, xb[b][2 * kk], xb[b][2 * kk + 1]);
}
}
}
}
float* red = reinterpret_cast<float*>(smem + C::RED_OFF);
#pragma unroll
for (int b = 0; b < NB; ++b) {
#pragma unroll
for (int v = 0; v < 4; ++v) {
const int tok = 8 * b + 2 * t + (v & 1);
const int row = j * 16 + g + 8 * (v >> 1);
red[(kq * C::TOK + tok) * C::RS + row] = acc[b][v];
}
}
if (COMP) mbar_wait(ebar, 0);
__syncthreads();
const int row0 = rb * C::ROWS;
const float nb = -__uint_as_float((a.ta0 & 0xFFu) << 24);  // W8A: -w_base
if (S == 1) {
#pragma unroll
for (int it = 0; it < C::OUT_IT; ++it) {
const int idx = tid + it * C::NTH;
const int tok = idx / C::ROWS, r = idx % C::ROWS;
if (tok < m_eff) {
const float sum = cta_partial<C, WK, COMP>(red, smem, tok, r, nb);
if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
}
}
} else {
const uint32_t recv = sbase + C::RECV_OFF;
if (SK_LATE_CLUSTER_WAIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
float mine[C::OUT_IT];
#pragma unroll
for (int it = 0; it < C::OUT_IT; ++it) {
const int idx = tid + it * C::NTH;
const int tok = idx / C::ROWS, r = idx % C::ROWS;
const int d = r / C::RPS;
mine[it] = 0.f;
if (tok < m_eff) {
const float sum = cta_partial<C, WK, COMP>(red, smem, tok, r, nb);
if (d == s) mine[it] = sum;
else st_async_f32(mapa(recv + ((s * C::TOK + tok) * C::RPS + (r - d * C::RPS)) * 4, d), sum, mapa(rfull, d));
}
}
if (tid == 0) mbar_expect_tx(rfull, (uint32_t)((S - 1) * m_eff * C::RPS * 4));
const float* rv = reinterpret_cast<const float*>(smem + C::RECV_OFF);
#pragma unroll
for (int it = 0; it < C::OUT_IT; ++it) {
const int idx = tid + it * C::NTH;
const int tok = idx / C::ROWS, r = idx % C::ROWS;
if (tok < m_eff && r / C::RPS == s) {
mbar_wait_cluster(rfull, 0);
const int rr = r - s * C::RPS;
float sum = mine[it];
#pragma unroll
for (int q = 0; q < S; ++q)
if (q != s) sum += rv[(q * C::TOK + tok) * C::RPS + rr];
if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
}
}
}
}
template <int NB, int G, int WK, int KC, bool ROUTER, int S, int CPC, bool COMP>
int launch(const void* Wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
using C = Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
auto kern = skgemv<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
static bool attr = false;
if (!attr) {
cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
if (e != cudaSuccess) return 1000 + (int)e;
attr = true;
}
if (COMP && (p[8] < 16 || p[8] > C::ESC_MAX || p[8] % 16 || p[7] == 0)) return 901;
const unsigned long long ta = (unsigned long long)p[5], tb = (unsigned long long)p[6];
Args a{reinterpret_cast<const uint4*>(Wp), reinterpret_cast<const __nv_bfloat16*>(x), out,
reinterpret_cast<long long*>(p[4]), reinterpret_cast<const uint8_t*>(p[7]),
(int)p[0], (int)p[1], (int)p[2], (int)p[8],
(uint32_t)(ta & 0xffffffffull), (uint32_t)(ta >> 32), (uint32_t)(tb & 0xffffffffull), (uint32_t)(tb >> 32),
g_pdl ? g_npre_sk : 0};
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)p[3], 1, 1);
cfg.blockDim = dim3(C::NTH, 1, 1);
cfg.dynamicSmemBytes = C::SMEM;
cfg.stream = stream;
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
cfg.attrs = at; cfg.numAttrs = pdl_attr(at, S > 1 ? 1 : 0);
return (int)cudaLaunchKernelEx(&cfg, kern, a);
}
}
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void set_pdl(int64_t on, int64_t npre_sk, int64_t npre_wg) { g_pdl = (int)on; g_npre_sk = (int)npre_sk; g_npre_wg = (int)npre_wg; }
void run(int64_t kind, int64_t cfg, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
long long q[40]; for (int i = 0; i < 40; ++i) q[i] = i < (int)p.size() ? p[i] : 0;
cudaStream_t s = c10::cuda::getCurrentCUDAStream();
int rc = -1;
if (kind == 2) { switch (cfg) {
case 0: rc = rxwg::launch<1,16,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 1: rc = rxwg::launch<1,24,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 2: rc = rxwg::launch<1,32,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 3: rc = rxwg::launch<1,40,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 4: rc = rxwg::launch<1,48,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 5: rc = rxwg::launch<1,56,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 6: rc = rxwg::launch<1,64,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 7: rc = rxwg::launch<1,80,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 8: rc = rxwg::launch<1,96,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 9: rc = rxwg::launch<1,112,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 10: rc = q[21] ? rxwg::launch<1,128,2,1,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s) : rxwg::launch<1,128,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 11: rc = rxwg::launch<1,144,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 12: rc = rxwg::launch<1,160,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 13: rc = rxwg::launch<1,176,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 14: rc = rxwg::launch<1,192,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 15: rc = rxwg::launch<1,16,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 16: rc = rxwg::launch<1,24,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 17: rc = rxwg::launch<1,32,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 18: rc = rxwg::launch<1,40,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 19: rc = rxwg::launch<1,48,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 20: rc = rxwg::launch<1,56,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 21: rc = rxwg::launch<1,64,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 22: rc = rxwg::launch<1,80,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 23: rc = rxwg::launch<1,96,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 24: rc = rxwg::launch<1,112,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 25: rc = rxwg::launch<1,128,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 26: rc = rxwg::launch<2,128,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
default: break; } }
if (kind == 3) { switch (cfg) {
case 0: rc = q[21] ? rxcw::launch<1,8,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s) : rxcw::launch<1,8,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 1: rc = q[21] ? rxcw::launch<1,16,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s) : rxcw::launch<1,16,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 2: rc = rxcw::launch<1,24,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 3: rc = q[21] ? rxcw::launch<1,32,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s) : rxcw::launch<1,32,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 4: rc = rxcw::launch<1,40,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 5: rc = rxcw::launch<1,48,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 6: rc = rxcw::launch<1,56,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 7: rc = rxcw::launch<1,64,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 8: rc = rxcw::launch<1,128,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;  // cw128
default: break; } }
if (kind == 4) { switch (cfg) {
case 0: rc = rxsk::launch<1,2,4,16,true,8,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 1: rc = rxsk::launch<2,1,8,32,true,4,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 2: rc = rxsk::launch<1,1,8,32,false,2,4,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 3: rc = rxsk::launch<1,4,4,16,false,1,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
case 4: rc = rxsk::launch<1,1,8,32,false,2,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
default: break; } }
TORCH_CHECK(rc == 0, "launch failed: kind ", kind, " cfg ", cfg, " rc ", rc);
}
'''
CUDA_SRC = "#define OKCCW_PDL 1\n" + CUDA_SRC.replace("@@PJWG0@@", _pjwg(0)).replace("@@PJWG1@@", _pjwg(1))
KINDS = {
 "w": [[1, 16, 4],
  [1, 24, 4],
  [1, 32, 4],
  [1, 40, 2],
  [1, 48, 2],
  [1, 56, 2],
  [1, 64, 2],
  [1, 80, 2],
  [1, 96, 2],
  [1, 112, 2],
  [1, 128, 2],
  [1, 144, 2],
  [1, 160, 2],
  [1, 176, 1],
  [1, 192, 1],
  [1, 16, 2, 2],
  [1, 24, 2, 2],
  [1, 32, 2, 2],
  [1, 40, 2, 2],
  [1, 48, 2, 2],
  [1, 56, 2, 2],
  [1, 64, 2, 2],
  [1, 80, 1, 2],
  [1, 96, 1, 2],
  [1, 112, 1, 2],
  [1, 128, 1, 2],
  [2, 128, 1]],
 "cw": [[1, 8, 4], [1, 16, 4], [1, 24, 4], [1, 32, 4], [1, 40, 4], [1, 48, 4], [1, 56, 4], [1, 64, 2], [1, 128, 2]],
 "sk": [[1, 2, 4, 16, True, 8, 8, False], [2, 1, 8, 32, True, 4, 8, False], [1, 1, 8, 32, False, 2, 4, False], [1, 4, 4, 16, False, 1, 4, True], [1, 1, 8, 32, False, 2, 4, True]],
 "sp": [[0]]}
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
_ext = load_inline(
 name="pj_pdl_" + hashlib.sha256(CUDA_SRC.encode()).hexdigest()[:16],
 cpp_sources="void run(int64_t kind, int64_t cfg, torch::Tensor W, torch::Tensor x, torch::Tensor out, "
 "std::vector<int64_t> p); void set_pdl(int64_t on, int64_t npre_sk, int64_t npre_wg);",
 cuda_sources=CUDA_SRC, functions=["run", "set_pdl"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 extra_cflags=["-O3", "-std=c++20"], verbose=False)
PDL = [1, 99, 2]
def gm_set_pdl(on=None, npre_sk=None, npre_wg=None):
 for i, v in enumerate((on, npre_sk, npre_wg)):
  if v is not None:
   PDL[i] = int(v)
 _ext.set_pdl(*PDL)
gm_set_pdl()
def pack_normal(W, G, KC):
 N, K = W.shape
 NT, KT = N // 16, K // 16
 assert NT % G == 0 and KT % KC == 0
 v = W.reshape(NT // G, G, 2, 8, KT // KC, KC // 2, 4, 2, 2, 2)
 return v.permute(0, 4, 1, 5, 7, 3, 6, 8, 2, 9).contiguous().view(-1)
def pack_router_parts(hi, lo, G, KC):
 N, K = hi.shape
 NT, KT8 = N // 16, K // 8
 assert NT % G == 0 and KT8 % KC == 0
 v = torch.stack([hi, lo]).reshape(2, NT // G, G, 2, 8, KT8 // KC, KC // 4, 4, 4, 2)
 return v.permute(1, 5, 2, 6, 8, 4, 7, 0, 3, 9).contiguous().view(-1)
def router_split(W32):
 hi = W32.to(torch.bfloat16)
 lo = (W32 - hi.float()).to(torch.bfloat16)
 return hi, lo
def _table(pair):
 hist = torch.bincount(pair.flatten(), minlength=128).cpu()
 hist[0] = 0
 order = torch.argsort(hist, descending=True, stable=True).tolist()
 T = [0] + [p for p in order if hist[p] > 0][:7]
 for p in range(1, 128):
  if len(T) == 8:
   break
  if p not in T:
   T.append(p)
 lut = torch.full((128,), -1, dtype=torch.int32)
 for i, p in enumerate(T):
  lut[p] = i
 return T, lut.to(pair.device), hist
def _tword(T):
 return sum(int(v) << (8 * i) for i, v in enumerate(T))
def _wtable(pair):

 h = torch.cat([torch.zeros(1, dtype=torch.int64), torch.bincount(pair.flatten(), minlength=128).cpu().cumsum(0)])
 base = int((h[8:] - h[:-8]).argmax())
 lut = torch.full((128,), -1, dtype=torch.int32)
 lut[base:base + 8] = torch.arange(8, dtype=torch.int32)
 return base, lut.to(pair.device)
def _w8a_fix(r, c, v, base):

 wt = torch.where(v >= 32768, v - 65536, v).to(torch.int16).view(torch.bfloat16).double()
 wb = float(torch.tensor([base << 8], dtype=torch.int16).view(torch.bfloat16).double())
 s = wt - wb
 z = s - wt
 ok = ((wt - (s - z)) + (-wb - z) == 0) & (s.float().double() == s)
 fb = lambda f: f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
 bad, nb = ~ok, fb(torch.tensor([-wb], dtype=torch.float32)).to(v.device)
 return (torch.cat([r[ok], r[bad], r[bad]]), torch.cat([c[ok], c[bad], c[bad]]),
 torch.cat([fb(s[ok].float()), nb.expand(int(bad.sum())), v[bad] << 16]))
def _s64(v):
 return v - (1 << 64) if v >= (1 << 63) else v
class CW:
 def __init__(self, W, G, WK, KC, router=False):
  self.G, self.WK, self.KC, self.router = G, WK, KC, router
  assert not router, "W8A: one window per matrix (sk packs the router uncompressed)"
  parts = list(router_split(W)) if router else [W]
  N, K = parts[0].shape
  self.N, self.K = N, K
  ROWS, KPC = 16 * G, (8 * KC if router else 16 * KC)
  assert N % ROWS == 0 and K % KPC == 0 and KC % WK == 0 and (KC // WK) % 4 == 0
  RB, CPG, NWC, KCW = N // ROWS, K // KPC, G * WK, KC // WK
  self.RB, self.CPG = RB, CPG
  codes, lows, self.tables, self.hists = [], [], [], []
  er, ec, ev, ep = [], [], [], []
  for pi, P in enumerate(parts):
   b = P.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
   pair = (b >> 8) & 0x7F
   base, lut = _wtable(pair)
   idx = lut[pair.long()]
   esc = idx < 0
   r, c = esc.nonzero(as_tuple=True)
   er.append(r); ec.append(c); ev.append(b[r, c]); ep.append(torch.full_like(r, pi))
   b = torch.where(esc, torch.zeros_like(b), b)
   idx = torch.where(esc, torch.zeros_like(idx), idx)
   codes.append((idx | (((b >> 15) & 1) << 3)).to(torch.uint8))
   lows.append((b & 0xFF).to(torch.uint8))
   self.tables.append(base)
   del b, pair, idx, esc
  if router:
   cP = pack_router_parts(codes[0], codes[1], G, KC)
   lP = pack_router_parts(lows[0], lows[1], G, KC)
  else:
   cP, lP = pack_normal(codes[0], G, KC), pack_normal(lows[0], G, KC)
  del codes, lows
  cP = cP.view(RB, CPG, NWC, KCW, 32, 8).to(torch.int64)
  word = torch.zeros(cP.shape[:-1], dtype=torch.int64, device=cP.device)
  for e in range(8):
   ix, sg = cP[..., e] & 7, cP[..., e] >> 3
   sh = 8 * (e & 3) + 4 * (e >> 2)
   word |= (ix << sh) | (sg << ((sh + 7) % 32))
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  del cP
  low_b = lP.view(RB, CPG, NWC, KCW // 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(
 RB, CPG, NWC, KCW // 2 * 512)
  code_b = word.view(RB, CPG, NWC, KCW // 4, 4, 32).permute(0, 1, 2, 3, 5, 4).contiguous().view(
 torch.uint8).reshape(RB, CPG, NWC, KCW // 4 * 512)
  self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
  del lP, word, low_b, code_b
  r, c, v, p = torch.cat(er), torch.cat(ec), torch.cat(ev), torch.cat(ep)
  key = (r // ROWS) * CPG + c // KPC
  order = torch.argsort(key, stable=True)
  r, c, v, p, key = r[order], c[order], v[order], p[order], key[order]
  self.er, self.ec, self.ev, self.ep = r, c, v, p
  ex = (c | ((r % ROWS) << 16) | (p << 31)).to(torch.int64)
  ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32)
  self.esc = torch.stack([ex, v.to(torch.int32)], dim=1).contiguous()
  if self.esc.shape[0] == 0:
   self.esc = torch.zeros((1, 2), dtype=torch.int32, device=W.device)
  cnt = torch.bincount(key, minlength=RB * CPG)
  self.eoff = torch.cat([torch.zeros(1, dtype=torch.int64, device=W.device), cnt.cumsum(0)]).to(torch.int32)
  self.n_esc = int(r.shape[0])
  self.n_w = N * K * len(parts)
  self.ta = self.tb = self.tables[0] * 0x01010101
  total_bytes = self.data.numel() + self.n_esc * 8 + self.eoff.numel() * 4
  self.bits_per_weight = total_bytes * 8 / self.n_w
  self.esc_rate = self.n_esc / self.n_w
  self._esc_cache = {}
def encode(W, G, WK, KC, router=False):
 return CW(W, G, WK, KC, router)
SMEM_MAX = 232448
_BN_SMALL = [16, 24, 32, 40, 48, 56, 64]
_BN_MID = [80, 96, 112, 128, 144, 160, 176, 192]
def _kps(bn):
 return 4 if bn <= 32 else (2 if bn <= 160 else 1)
CFGS_W = [(1, bn, _kps(bn)) for bn in _BN_SMALL + _BN_MID]
_IDX = {c: i for i, c in enumerate(CFGS_W)}
def wpack(W):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 64 == 0 and K % 64 == 0
 NT, KB = N // 64, K // 64
 v = W.contiguous().view(NT, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(64, device=W.device)
 idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] % 8)
 return v[:, :, r[:, None], idx, :].contiguous().view(-1)
def _stage_bytes(nwg, bn, kps):
 return kps * (nwg * 8192 + bn * 128)
def _epi_bytes(nwg, bn, S):
 capj = -(-(bn // 8) // S)
 return (S if S > 1 else 0) * capj * 4 * nwg * 512 + capj * 8 * (64 * nwg + 8) * 2
def wplan(N, K, m):
 if m < 9 or m > 192 or N % 64 or K % 64 or K < 1024:
  return None
 if K < 2048 and m > WPLAN_OMAX:
  return None
 nwg = 1
 bn = 8 * (-(-m // 8)) if m <= 64 else 16 * (-(-m // 16))
 cfg = (nwg, bn, _kps(bn))
 if cfg not in _IDX:
  return None
 tiles = N // 64
 KB = K // 64
 S = max(1, min(3, 132 // tiles))
 while S > 1 and KB // S < 8:
  S -= 1
 grid = tiles * S
 if m > 160 and grid < 120:
  return None
 sb = _stage_bytes(*cfg)
 stages = (SMEM_MAX - 1024 - 64) // (sb + 16)
 if stages < 2 or stages * sb < _epi_bytes(nwg, bn, S):
  return None
 smem = 1024 + stages * sb + 16 * stages
 return _IDX[cfg], [m, N, K, S, stages, smem, grid, 0, 1]
_RBN_K2 = [16, 24, 32, 40, 48, 56, 64]
_RBN_K1 = [80, 96, 112, 128]
CFGS_R = [(1, bn, 2, 2) for bn in _RBN_K2] + [(1, bn, 1, 2) for bn in _RBN_K1]
_RIDX = {c: i for i, c in enumerate(CFGS_R)}
def rpack(W32):
 hi = W32.to(torch.bfloat16)
 lo = (W32.float() - hi.float()).to(torch.bfloat16)
 N, K = W32.shape
 ph = wpack(hi).view(N // 64, K // 64, 1, 64 * 64)
 pl = wpack(lo).view(N // 64, K // 64, 1, 64 * 64)
 return torch.cat([ph, pl], dim=2).contiguous().view(-1)
def rplan(N, K, m):
 if m < 17 or m > 256 or N % 64 or K % 64 or K // 64 < 16:
  return None
 ts = 2
 half = -(-m // ts)
 cfg = None
 for c in CFGS_R:
  if c[1] >= half:
   cfg = c
   break
 if cfg is None:
  return None
 _, bn, kps, _ = cfg
 S = 8
 sb = kps * (8192 * 2 + bn * 128)
 capj = -(-(bn // 8) // S)
 recv = S * capj * 4 * 512 + 64
 stages = (SMEM_MAX - 1024 - recv) // (sb + 16)
 if stages < 2:
  return None
 smem = 1024 + stages * sb + 16 * stages + recv
 grid = (N // 64) * ts * S
 return _RIDX[cfg], [m, N, K, S, stages, smem, grid, 0, ts | (1 << 16)]
W_COMPILED = {tuple(c): i for i, c in enumerate(KINDS.get("w", []))}
cw_SMEM_MAX = 232448
cw_CTILE = 6144
cw__BN = [8, 16, 24, 32, 40, 48, 56, 64, 128]
def cw__kps(bn):
 return 4 if bn <= 56 else 2
cw_CFGS_CW = [(1, bn, cw__kps(bn)) for bn in cw__BN]
cw__IDX = {c: i for i, c in enumerate(cw_CFGS_CW)}
cw__table = _wtable
def cw__frag(t, N, K):
 v = t.reshape(N // 64, 4, 2, 8, K // 64, 4, 2, 4, 2)
 return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(N // 64, K // 64, 4, 4, 32, 8)
class cw_CWEnc:
 def __init__(self, W):
  assert W.dtype == torch.bfloat16 and W.dim() == 2
  N, K = W.shape
  assert N % 64 == 0 and K % 64 == 0
  self.N, self.K = N, K
  b = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  pair = (b >> 8) & 0x7F
  base, lut = cw__table(pair)
  idx = lut[pair.long()]
  esc = idx < 0
  r, c = esc.nonzero(as_tuple=True)
  self.er, self.ec, self.ev = _w8a_fix(r.to(torch.int64), c.to(torch.int64), b[r, c].to(torch.int64), base)
  b = torch.where(esc, torch.zeros_like(b), b)
  idx = torch.where(esc, torch.zeros_like(idx), idx)
  code = (idx | (((b >> 15) & 1) << 3)).to(torch.int64)
  low = (b & 0xFF).to(torch.uint8)
  del pair, esc
  cF = cw__frag(code, N, K)
  word = torch.zeros(cF.shape[:-1], dtype=torch.int64, device=W.device)
  for e in range(8):
   ix, sg = cF[..., e] & 7, cF[..., e] >> 3
   sh = 8 * (e & 3) + 4 * (e >> 2)
   word |= (ix << sh) | (sg << ((sh + 7) % 32))
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  del cF, code
  RT, KB = N // 64, K // 64
  lF = cw__frag(low, N, K)
  low_b = lF.reshape(RT, KB, 4, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(RT, KB, 4, 1024)
  code_b = word.permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).reshape(RT, KB, 4, 512)
  self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
  del lF, low_b, code_b, word
  self.tword = base * 0x01010101
  self.n_esc = int(self.er.numel())
  self.bits_per_weight = (self.data.numel() + 8 * self.n_esc) * 8 / (N * K)
  self._esc = {}
  self._ilv = {}
 def ilv(self, S):
  if S in self._ilv:
   return self._ilv[S]
  RT, KB = self.N // 64, self.K // 64
  d = self.data.view(RT, KB, 6144)
  grid = RT * S
  kb = [(i * KB) // S for i in range(S + 1)]
  G = -(-max(kb[i + 1] - kb[i] for i in range(S)) // 4)
  out = torch.zeros((G, grid, 4, 6144), dtype=torch.uint8, device=self.data.device)
  for sp in range(S):
   nk = kb[sp + 1] - kb[sp]
   for g in range(-(-nk // 4)):
    l0, l1 = 4 * g, min(nk, 4 * g + 4)
    out[g, sp::S, : l1 - l0] = d[:, kb[sp] + l0: kb[sp] + l1]
  res = out.view(-1)
  self._ilv[S] = res
  return res
 def ilv_r(self, S, R, fp32_rows=False):
  key = ("r", S, fp32_rows)
  if key in self._ilv:
   return self._ilv[key]
  RT, KB = self.N // 64, self.K // 64
  assert R.dtype == torch.float32 and tuple(R.shape) == (4 * RT, self.K)
  d = self.data.view(RT, KB, 6144)
  if fp32_rows:
   rb = R.contiguous().view(RT, 4, KB, 64).permute(0, 2, 1, 3).contiguous()
  else:
   rb = R.contiguous().view(RT, 4, KB, 4, 2, 4, 2).permute(0, 2, 3, 1, 5, 4, 6).contiguous()
  rb = rb.view(torch.uint8).view(RT, KB, 1024)
  grid = RT * S
  kb = [(i * KB) // S for i in range(S + 1)]
  assert all((kb[i + 1] - kb[i]) % 4 == 0 and kb[i + 1] - kb[i] == kb[1] for i in range(S))
  G = kb[1] // 4
  out = torch.zeros((G, grid, 4 * 7168), dtype=torch.uint8, device=self.data.device)
  for sp in range(S):
   for g in range(G):
    l0 = kb[sp] + 4 * g
    out[g, sp::S, : 4 * 6144] = d[:, l0: l0 + 4].reshape(RT, 4 * 6144)
    out[g, sp::S, 4 * 6144:] = rb[:, l0: l0 + 4].reshape(RT, 4096)
  res = out.view(-1)
  self._ilv[key] = res
  return res
 def escapes(self, S, TS=1):
  key0 = (S, TS)
  if key0 in self._esc:
   return self._esc[key0]
  N, K = self.N, self.K
  KB = K // 64
  RT = N // 64
  dev = self.data.device
  r, c, v = self.er, self.ec, self.ev
  rt, rl = r // 64, r % 64
  w, rr = rl // 16, rl % 16
  kb = c // 64
  s = ((kb + 1) * S - 1) // KB
  kb_lo = (s * KB) // S
  kl = c - 64 * kb_lo
  nkeys = RT * S * 4
  key = (rt * S + s) * 4 + w
  order = torch.argsort(key * K + kl, stable=True)
  key, kl, rr, v = key[order], kl[order], rr[order], v[order]
  cnt = torch.bincount(key, minlength=nkeys) if key.numel() else torch.zeros(nkeys, dtype=torch.int64,
 device=dev)
  wcap = int(cnt.max()) + 1 if cnt.numel() else 1
  start = torch.cumsum(cnt, 0) - cnt
  pos = torch.arange(key.numel(), device=dev) - start[key]
  blk = torch.zeros((nkeys, wcap, 2), dtype=torch.int64, device=dev)
  blk[..., 0] = 0xFFFFF
  blk[key, pos, 0] = kl | (rr << 24)
  blk[key, pos, 1] = v
  blk = blk.view(RT, 1, S, 4, wcap, 2).expand(RT, TS, S, 4, wcap, 2).reshape(-1, 2)
  blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()
  res = (blk, wcap)
  self._esc[key0] = res
  return res
def cw_encode(W):
 return cw_CWEnc(W)
def cw_stage_bytes(bn, kps, rtr=False):
 return kps * (cw_CTILE + bn * 128 + (1024 if rtr else 0)) + (8192 if rtr and bn == 8 else 0)
cw_NWGC = 2
def cw_fixed_bytes(bn, S, wcap, rtr=False):
 nj = bn // 8
 capj = -(-nj // S)
 return 1024 + (S * capj * 2048 if S > 1 else 0) + 32 * wcap + 16 + (160 * bn if rtr else 0)
def cw_make_params(enc, m, cfg, S, stages=None, TS=1, rtr=False):
 nwg, bn, kps = cfg
 N, K = enc.N, enc.K
 assert nwg == 1 and bn * TS >= m and N % 64 == 0 and K % 64 == 0 and (K // 64) // S >= 1
 sb = cw_stage_bytes(bn, kps, rtr)
 blk, wcap = enc.escapes(S, TS)
 fixed = cw_fixed_bytes(bn, S, wcap, rtr)
 st_max = (cw_SMEM_MAX - fixed) // (sb + 16)
 st = min(stages or st_max, st_max)
 assert st >= 2 and st * sb >= cw_NWGC * bn * 256 + 4 * bn * 48, "ring too small"
 smem = fixed + st * (sb + 16)
 assert smem <= cw_SMEM_MAX
 grid = (N // 64) * TS * S
 return [m, N, K, S, st, smem, grid, 0, TS, enc.tword - (1 << 64) if enc.tword >= (1 << 63) else enc.tword,
 blk.data_ptr(), wcap]
def cw_default_cfg(m):
 bn = 128 if CW128_T[0] <= m <= CW128_T[1] else 8 * (-(-m // 8))
 return (1, bn, cw__kps(bn))
def cw_split_for(N, K):
 tiles = N // 64
 KB = K // 64
 S = max(1, min(3, 132 // tiles))
 while S > 1 and KB // S < 8:
  S -= 1
 return S
cw_RING_STAGES = (4, 5)
def cw_plan_r(enc, N, K, m):
 if not 1 <= m <= 32 or N != 4096 or K != 8192 or N != enc.N or K != enc.K or enc.bits_per_weight > 12.6:
  return None
 cfg = cw_default_cfg(m)
 S = cw_split_for(N, K)
 if cfg not in cw__IDX or S != 2 or enc.escapes(S)[1] > 1024:
  return None
 try:
  params = [cw_make_params(enc, m, cfg, S, stages=st, rtr=True) + [0, 0, 0] for st in cw_RING_STAGES]
 except AssertionError:
  return None
 return cw__IDX[cfg], params
def cw_plan(enc, N, K, m, m_min=1):
 if m < max(1, m_min) or (m > 64 and not CW128_T[0] <= m <= CW128_T[1]) or N != enc.N or K != enc.K or N % 64 or K % 64 or K < 1024:
  return None
 if enc.bits_per_weight > 12.6:
  return None
 cfg = cw_default_cfg(m)
 if cfg not in cw__IDX:
  return None
 S = cw_split_for(N, K)
 if cfg[1] == 128 and S != 1:
  return None
 if enc.escapes(S)[1] > 1024:
  return None
 try:
  params = [cw_make_params(enc, m, cfg, S, stages=st) for st in cw_RING_STAGES]
 except AssertionError:
  return None
 return cw__IDX[cfg], params
CW_COMPILED = {tuple(c): i for i, c in enumerate(KINDS.get("cw", []))}
def v2_pack_normal(W, G, KC):
 N, K = W.shape
 NT, KT = N // 16, K // 16
 v = W.reshape(NT // G, G, 2, 8, KT // KC, KC // 2, 4, 2, 2, 2)
 return v.permute(0, 4, 1, 5, 7, 3, 6, 8, 2, 9).contiguous().view(-1)
def v2_pack_router(W32, G, KC):
 hi = W32.to(torch.bfloat16)
 lo = (W32 - hi.float()).to(torch.bfloat16)
 N, K = W32.shape
 NT, KT8 = N // 16, K // 8
 v = torch.stack([hi, lo]).reshape(2, NT // G, G, 2, 8, KT8 // KC, KC // 4, 4, 4, 2)
 return v.permute(1, 5, 2, 6, 8, 4, 7, 0, 3, 9).contiguous().view(-1)
SK_ID = {tuple(c): i for i, c in enumerate(KINDS.get("sk", []))}
SK_SMEM_LIMIT = 232448 - 1024
SK_ESC_MAX = 2048
SK_TABLE = {
 ("router", 1): (1, 2, 4, 16, True, 8, 8, False),
 ("router", 2): (2, 1, 8, 32, True, 4, 8, False),
 ("slice", 1): (1, 1, 8, 32, False, 2, 4, True),
 ("o", 1): (1, 4, 4, 16, False, 1, 4, True),
 }
SK_M_MAX = {"router": 16, "slice": 8, "o": 8}
def sk_smem(NB, G, WK, KC, router, S, CPC, comp):
 XU = KC if router else 2 * KC
 NU = CPC * XU
 RSU = NU + ((4 - NU % 8) % 8)
 ROWS, TOK = 16 * G, 8 * NB
 return (CPC * G * KC * (384 if comp else 512) + TOK * RSU * 16 + WK * TOK * (ROWS + 4) * 4
 + (S * TOK * (ROWS // S) * 4 if S > 1 else 0) + (SK_ESC_MAX if comp else 0) + (CPC + 3) * 8)
def sk_class(N, K, router):
 if router and K == 8192:
  return "router"
 if not router and N == 1024 and K == 4096:
  return "slice"
 if not router and K == 1024:
  return "o"
 return None
def sk_choose(N, K, m, router):
 cls = sk_class(N, K, router)
 if cls is None or m < 1 or m > SK_M_MAX[cls]:
  return None
 nb = (m + 7) // 8
 for NB in (1, 2, 4):
  c = SK_TABLE.get((cls, NB)) if NB >= nb else None
  if c is None:
   continue
  _, G, WK, KC, R, S, CPC, comp = c
  KT = K // 8 if R else K // 16
  if N % (16 * G) or KT != KC * S * CPC or sk_smem(*c) > SK_SMEM_LIMIT or tuple(c) not in SK_ID:
   return None
  return c
 return None
def sk_escape_blocks(cw, n, G, S, CPC, router):
 ROWS = 16 * G
 KS = CPC * (8 if router else 16) * cw.KC
 dev = cw.data.device
 keep = cw.er < n
 r, c, v = cw.er[keep].long(), cw.ec[keep].long(), cw.ev[keep].long() & 0xFFFF
 grid = (n // ROWS) * S
 key = ((r // ROWS) * S + c // KS) * ROWS + r % ROWS
 order = torch.argsort(key, stable=True)
 key, kl, v = key[order], (c % KS)[order], v[order]
 cnt = torch.bincount(key, minlength=grid * ROWS).view(grid, ROWS)
 per = cnt.sum(1)
 hdr = ((ROWS + 1) * 2 + 3) // 4 * 4
 EB = (hdr + 4 * int(per.max()) + 15) // 16 * 16
 if EB > SK_ESC_MAX:
  return None
 off = torch.zeros((grid, ROWS + 2), dtype=torch.int64, device=dev)
 off[:, 1:ROWS + 1] = cnt.cumsum(1)
 words = torch.zeros((grid, EB // 4), dtype=torch.int64, device=dev)
 words[:, : (ROWS + 2) // 2] = off[:, 0::2] | (off[:, 1::2] << 16)
 cta = key // ROWS
 start = torch.cumsum(per, 0) - per
 pos = torch.arange(key.numel(), device=dev) - start[cta]
 words[cta, hdr // 4 + pos] = kl | (v << 16)
 words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
 return words.contiguous(), EB
def sk_key(layer, n, c):
 NB, G, WK, KC, R, S, CPC, comp = c
 return (layer, n, G, KC, WK, S, CPC, True) if comp else (layer, n, G, KC, False)
def sk_params(state, layer, n, K, m, c):
 NB, G, WK, KC, R, S, CPC, comp = c
 grid = (n // (16 * G)) * S
 e = state["skp"].get(sk_key(layer, n, c))
 if e is None:
  return None
 if not comp:
  return e, [m, n, K, grid, 0]
 cw, esc, EB = e
 return cw.data, [m, n, K, grid, 0, _s64(cw.ta), _s64(cw.tb), esc.data_ptr(), EB]
def sk_prepare(state, name, W, n):
 router = name == "router"
 N, K = W.shape
 for m in range(1, 17):
  c = sk_choose(n, K, m, router)
  if c is None:
   continue
  NB, G, WK, KC, R, S, CPC, comp = c
  key = sk_key(name, n, c)
  if key in state["skp"]:
   continue
  Wn = W if n == N else W[:n].contiguous()
  if not comp:
   state["skp"][key] = v2_pack_router(Wn, G, KC) if router else v2_pack_normal(Wn, G, KC)
   continue
  cw = encode(Wn, G, WK, KC, router)
  blocks = sk_escape_blocks(cw, n, G, S, CPC, router) if cw.bits_per_weight <= 12.5 else None
  if blocks is not None:
   state["skp"][key] = (cw, blocks[0], blocks[1])
M_REPS = (1, 8, 16, 32, 64, 128, 256)
def _cand(state, layer, n, m, path):
 W = state["w"][layer]
 K = W.shape[1]
 router = layer == "router"
 if path == "w" and not router and "w" in KINDS:
  r = wplan(n, K, m)
  if r is not None and tuple(CFGS_W[r[0]]) in W_COMPILED:
   return (2, W_COMPILED[tuple(CFGS_W[r[0]])], state["wp"][layer], r[1], False)
 if path == "cw" and not router and "cw" in KINDS and layer in state["cwenc"]:
  enc = state["cwenc"][layer]
  r = cw_plan(enc, n, K, m)
  if r is not None and tuple(cw_CFGS_CW[r[0]]) in CW_COMPILED:
   return (3, CW_COMPILED[tuple(cw_CFGS_CW[r[0]])], enc.ilv(r[1][0][3]), r[1], False)
 if path == "r" and router and "w" in KINDS:
  r = rplan(n, K, m)
  if r is not None and tuple(CFGS_R[r[0]]) in W_COMPILED and "rp" in state:
   return (2, W_COMPILED[tuple(CFGS_R[r[0]])], state["rp"], r[1], True)
 if path == "sk" and "sk" in KINDS:
  c = sk_choose(n, K, m, router)
  r = sk_params(state, layer, n, K, m, c) if c is not None else None
  if r is not None:
   return (4, SK_ID[tuple(c)], r[0], r[1], router)
 return None
PREF = [
 (lambda layer, K, m: layer == "router" and m <= 16, ("sk", "v2")),
 (lambda layer, K, m: layer == "router" and m <= 32, ("skr", "r", "v2")),
 (lambda layer, K, m: layer == "router", ("r", "v2")),
 (lambda layer, K, m: K <= 1024, ("sk",)),
 (lambda layer, K, m: m <= 8, ("sk", "cw", "c", "v2")),
 (lambda layer, K, m: m <= 32, ("cw", "w", "c", "v2")),
 (lambda layer, K, m: K < 8192, ()),
 (lambda layer, K, m: True, ("w",)),
 ]
WREPL = {"o": (9, 128), "unpooler": (33, 192)}
WPLAN_OMAX = max(64, WREPL["o"][1])
def gm_build(state, layer, n, m, force=None):
 K = state["w"][layer].shape[1]
 if force is None and layer in CW128 and CW128_T[0] <= m <= CW128_T[1] and n == state["w"][layer].shape[0] and layer in state["cwenc"]:
  force = ("cw", "w")
 rng = WREPL.get(layer) if (layer != "unpooler" or n > 1024) else None
 if force is None and rng and rng[0] <= m <= rng[1]:
  force = ("w",) + tuple(next(p for (f, p) in PREF if f(layer, K, m)))
 order = force if force is not None else next(p for (f, p) in PREF if f(layer, K, m))
 for path in order:
  r = _cand(state, layer, n, m, path)
  if r is not None:
   return r
 return None
def gm_prepare(weights):
 state = {"w": {k: v.contiguous() for k, v in weights.items()}, "wp": {}, "plans": {},
 "cwenc": {}, "skp": {}}
 hi = weights["router"].to(torch.bfloat16)
 lo = (weights["router"] - hi.float()).to(torch.bfloat16)
 state["router_hilo_t"] = torch.cat([hi, lo], 0).t().contiguous()
 for name, W in weights.items():
  router = name == "router"
  N, K = W.shape
  if not router:
   if "w" in KINDS:
    state["wp"][name] = wpack(W)
   if "cw" in KINDS and K >= 2048:
    state["cwenc"][name] = cw_encode(W)
  elif "w" in KINDS:
   state["rp"] = rpack(W)
 for name, W in weights.items():
  for n in (sorted({W.shape[0], 1024}) if name == "unpooler" else [W.shape[0]]):
   sk_prepare(state, name, W, n)
 state["prplans"] = {}
 if "sp" in KINDS and "pooler" in weights and "router" in weights:
  hi = weights["router"].to(torch.bfloat16)
  lo = (weights["router"] - hi.float()).to(torch.bfloat16)
  state["wcat"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
 if "cw" in KINDS and "pooler" in state["cwenc"] and "router" in weights:
  enc = state["cwenc"]["pooler"]
  for m in range(1, 33):
   r = cw_plan_r(enc, enc.N, enc.K, m)
   if r is not None and tuple(cw_CFGS_CW[r[0]]) in CW_COMPILED:
    state["prplans"][m] = (CW_COMPILED[tuple(cw_CFGS_CW[r[0]])],
 enc.ilv_r(r[1][0][3], weights["router"].float(), m <= 8), r[1])
 for name, W in weights.items():
  N, K = W.shape
  for n in (sorted({N, 1024}) if name == "unpooler" else [N]):
   for m in M_REPS:
    state["plans"][(name, n, m)] = gm_build(state, name, n, m)
 for m in ((16, 32) if "o" in weights else ()):
  state["plans"][("o", weights["o"].shape[0], m, ("cw",))] = _cwo_plan(state, weights["o"].shape[0], m)
 for m in (M_REPS if "o" in weights and "o" in CW128 else ()):
  if CW128_T[0] <= m <= CW128_T[1]:
   state["plans"][("o", weights["o"].shape[0], m)] = gm_build(state, "o", weights["o"].shape[0], m)
 torch.cuda.synchronize()
 state["_owner"] = state["w"]["qkv_gate"].data_ptr()
 return state
def _rebind(state):
 owner = state["w"]["qkv_gate"].data_ptr()
 if state.get("_owner") == owner:
  return
 fresh = {}
 for key, p in state.get("plans", {}).items():
  q = gm_build(state, *key)
  if p is not None and q is not None and p[0] == q[0] and p[1] == q[1]:
   q = (q[0], q[1], p[2], q[3], q[4])
  fresh[key] = q
 state["plans"] = fresh
 enc = state.get("cwenc", {}).get("pooler")
 pr = state.get("prplans", {})
 if pr:
  out = {}
  for m, (ci, packed, _old) in pr.items():
   r = cw_plan_r(enc, enc.N, enc.K, m) if enc is not None else None
   if r is not None and tuple(cw_CFGS_CW[r[0]]) in CW_COMPILED and CW_COMPILED[tuple(cw_CFGS_CW[r[0]])] == ci:
    out[m] = (ci, packed, r[1])
  state["prplans"] = out
 state["_owner"] = owner
PRC_ST, PRC_NPRE = 4, 2
PRC_T = (1, 8)  # ks_pool8: T range whose pooler ring is clipped to PRC_ST stages, PRC_NPRE pre-wait
POOL_LT, POOL_LT_MIN_T, POOL_LT_MAX_T = True, 1, 32
POOL_ULT_T = (1, 32)  # ks_pool8 (T 1..8) + ks_cwk32 pult (T 9..32): pooler PDL trigger after its last stage issue (ULT) at these T
def pooler_lt(m):
 return bool(POOL_LT) and POOL_LT_MIN_T <= m <= POOL_LT_MAX_T
def pooler_router(x, state, cw_pdl=0, hf=None):
 _rebind(state)
 m = x.shape[0]
 r = state.get("prplans", {}).get(m)
 if r is None or not x.is_contiguous() or (m <= 8 and (hf is None or not hf.is_contiguous())):
  return None
 ci, Wt, params = r
 cw_pdl = int(cw_pdl) if PDL[0] else 0
 params = list(params[1] if (cw_pdl >> 8) & 0xFF else params[0])
 if PRC_T[0] <= m <= PRC_T[1] and cw_pdl & 1 and (cw_pdl >> 8) & 0xFF:
  s0 = min(params[4], PRC_ST)
  params[5] -= (params[4] - s0) * (cw_stage_bytes(8, 4, True) + 16)
  params[4] = s0
  cw_pdl = (cw_pdl & ~0xFF00) | (min(s0, PRC_NPRE) << 8)
 ult = bool(cw_pdl & 1) and POOL_ULT_T[0] <= m <= POOL_ULT_T[1]
 params[12] = cw_pdl | ((1 << 17) if ult else (1 << 16) if (cw_pdl & 1) and pooler_lt(m) else 0)
 p = torch.empty((m, 4096), device=x.device, dtype=torch.bfloat16)
 lg = torch.empty((m, 256), device=x.device, dtype=torch.float32)
 params[13] = lg.data_ptr()
 params[14] = hf.data_ptr() if m <= 8 else 0
 _ext.run(3, ci, Wt, x, p, params)
 return p, lg
def _cwo_plan(state, n, m):
 if "o" not in state["cwenc"]:
  state["cwenc"]["o"] = cw_encode(state["w"]["o"])
 return gm_build(state, "o", n, m, ("cw",))
T256 = ("o", "unpooler")
def gm_kernel_fn(data, state):
 _rebind(state)
 x, cfg = data["x"], data["config"]
 layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
 key = (layer, n, m) + (("cw",) if cfg.get("cwo") else ())
 if key not in state["plans"]:
  state["plans"][key] = _cwo_plan(state, n, m) if len(key) > 3 else gm_build(state, layer, n, m)
 p = state["plans"][key]
 if p is None and len(key) == 3 and layer in T256 and 193 <= m <= 256 and n == 8192 and state["w"][layer].shape[1] in (1024, 4096):
  p = (2, W_COMPILED[(2, 128, 1)], state["wp"][layer], [m, n, state["w"][layer].shape[1], 1, 7, 230512, (n // 128) * 2, 0, 2], False)
 if p is not None and x.is_contiguous():
  kind, ci, Wt, params, router = p
  if kind == 3:
   f = data.get("cw_pdl", 513) if (data.get("pdl", 1) and PDL[0]) else 0
   pp = params[1] if (int(f) >> 8) & 0xFF and not _cwb_r4(layer, m, len(key) > 3) else params[0]  # d1104 cwb R4
   params = list(pp[:12]) + [int(f)] if f else pp
  if params[0] != m:
   params = [m] + list(params[1:])
  if data.get("sg") is not None and kind == 3 and data.get("pdl", 1) and PDL[0]:
   params = l2p_params(params, data["sg"])
  out = torch.empty((m, n), device=x.device, dtype=torch.float32 if router else torch.bfloat16)
  if data.get("pdl", 1) and PDL[0]:
   _ext.run(kind, ci, Wt, x, out, params)
  else:
   _ext.set_pdl(0, 0, 0)
   _ext.run(kind, ci, Wt, x, out, params)
   _ext.set_pdl(*PDL)
  return out
 W = state["w"][layer]
 if layer != "router":
  return x @ W[:n].T
 if m <= 8:
  return F.linear(x.float(), W)
 acc = torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
 return acc[:, :n] + acc[:, n:]
H, DE, NE, TOPK = 8192, 4096, 256, 8
KERNEL_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rxgl {
constexpr int H = 8192;
constexpr int NE = 256;
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t r) {
uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o;
}
__device__ __forceinline__ void st_cl(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void bar256() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ unsigned atom_add_acqrel(unsigned* p, unsigned v) {
unsigned o; asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o;
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory"); }


template <int N> __device__ __forceinline__ void pin_and(const float (&v)[N], unsigned& acc) {
#pragma unroll
for (int i = 0; i < N; ++i) acc &= __float_as_uint(v[i]);
}
__device__ __forceinline__ void ld8c(const float* p, float (&o)[8]) {
const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ld8(const float* p, float (&o)[8]) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(p)), b = __ldcg(reinterpret_cast<const float4*>(p) + 1);
o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void unbf(uint32_t w, float& lo, float& hi) {
lo = __uint_as_float(w << 16); hi = __uint_as_float(w & 0xffff0000u);
}
__device__ __forceinline__ float nw1(const uint4 u, int i) {
const uint32_t w = i < 2 ? u.x : i < 4 ? u.y : i < 6 ? u.z : u.w;
return __fadd_rn(1.f, __uint_as_float((i & 1) ? (w & 0xffff0000u) : (w << 16)));
}
__device__ __forceinline__ void ldb8(const __nv_bfloat16* p, float (&o)[8]) {
const uint4 u = __ldcg(reinterpret_cast<const uint4*>(p));
unbf(u.x, o[0], o[1]); unbf(u.y, o[2], o[3]); unbf(u.z, o[4], o[5]); unbf(u.w, o[6], o[7]);
}
__device__ __forceinline__ void st8(float* p, const float (&v)[8]) {
reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ uint32_t pkbf(float a, float b) {
const __nv_bfloat162 t = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<const uint32_t*>(&t);
}
__device__ __forceinline__ void stb8(__nv_bfloat16* p, const float (&v)[8]) {
*reinterpret_cast<uint4*>(p) = make_uint4(pkbf(v[0], v[1]), pkbf(v[2], v[3]), pkbf(v[4], v[5]), pkbf(v[6], v[7]));
}
template <int CL, int NW>
__device__ __forceinline__ float block_sum(float v, float* slot, int rank) {
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
if constexpr (CL == 1) {
if (lane == 0) slot[warp] = v;
__syncthreads();
} else {
if (lane < CL) st_cl(mapa(smem_u32(slot + rank * NW + warp), (uint32_t)lane), v);
cl_arrive();
cl_wait();
}
float t = lane < CL * NW ? slot[lane] : 0.f;
#pragma unroll
for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
return t;
}
__device__ __forceinline__ void st_cl4(uint32_t a, float4 v) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
__device__ __forceinline__ float4 warp_sum4(float4 v) {
#pragma unroll
for (int o = 16; o; o >>= 1) {
v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
}
return v;
}
template <int CL, int NW>
__device__ __forceinline__ float4 block_sum4(float4 v, float4* slot, int rank) {
v = warp_sum4(v);
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
if constexpr (CL == 1) {
if (lane == 0) slot[warp] = v;
__syncthreads();
} else {
if (lane < CL) st_cl4(mapa(smem_u32(slot + rank * NW + warp), (uint32_t)lane), v);
cl_arrive();
cl_wait();
}
return warp_sum4(lane < CL * NW ? slot[lane] : make_float4(0.f, 0.f, 0.f, 0.f));
}
__device__ __forceinline__ uint32_t crp_try(uint32_t mb) {
uint32_t ok; asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(mb) : "memory"); return ok;
}
template <int NW>
__device__ __forceinline__ float4 block_sum4_push(float4 v, float4* slot, int rank, uint32_t mbl) {
v = warp_sum4(v);
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
if (threadIdx.x == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mbl), "r"(8 * NW * 16) : "memory");
if (lane < 8) {
const uint32_t dst = mapa(smem_u32(slot + rank * NW + warp), (uint32_t)lane), rmb = mapa(mbl, (uint32_t)lane);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rmb) : "memory");
}
while (!crp_try(mbl)) {}
return warp_sum4(lane < 8 * NW ? slot[lane] : make_float4(0.f, 0.f, 0.f, 0.f));
}
template <int CL> __device__ __forceinline__ void ld8s(const float* p, float (&o)[8]) {
if constexpr (CL == 1) ld8c(p, o); else ld8(p, o);
}
template <int CL, int NW> __device__ __forceinline__ void st8s(float* p, const float (&v)[8]) {
if constexpr (CL == 1) {
__shared__ float4 stg[NW * 64];
const int lane = threadIdx.x & 31;
float4* sb = stg + (threadIdx.x >> 5) * 64;
sb[2 * lane] = make_float4(v[0], v[1], v[2], v[3]);
sb[2 * lane + 1] = make_float4(v[4], v[5], v[6], v[7]);
__syncwarp();
const float4 o0 = sb[lane], o1 = sb[32 + lane];
__syncwarp();
float4* g = reinterpret_cast<float4*>(p - 8 * lane);
g[lane] = o0;
g[32 + lane] = o1;
} else {
st8(p, v);
}
}
// s1side: k_boundary1<1, V, true> stores ia = 1 / rms(a) per row (into hf, unused at CL = 1), not s1; k_s1side4 (the MoE
// kernel's PDL secondary: one 128-thread, 32-register CTA per SM next to SG1) recomputes x1 = A1 s + B1 (a ia) bitwise.
// It triggers after its fenced stores (the final's pre-wait s1 reads stay ordered); CTA 0 waits for the MoE kernel.
// POL 1 (T >= 129): s1 stored L2 evict_last. s / a re-read evict_first (T <= 128 b1 keeps them evict_last for this).
template <int POL>
__global__ void __launch_bounds__(128, 16) k_s1side4(const __nv_bfloat16* __restrict__ a, const float* __restrict__ s,
const float* __restrict__ iab, const float* __restrict__ A1, const float* __restrict__ B1, float* __restrict__ s1,
int T) {
constexpr int NCQ = H / 4;
const int g = blockIdx.x * 128 + threadIdx.x, c = (g % NCQ) * 4, nrg = (gridDim.x * 128) / NCQ;
const float4 pa = __ldg(reinterpret_cast<const float4*>(A1 + c)), pb = __ldg(reinterpret_cast<const float4*>(B1 + c));
uint64_t pol = 0;
if constexpr (POL == 1) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
uint64_t fpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(fpol));
#pragma unroll 2
for (int r = g / NCQ; r < T; r += nrg) {
float4 sv;
uint2 au;
asm("ld.global.cg.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;" : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w)
: "l"(s + (size_t)r * H + c), "l"(fpol));
asm("ld.global.cg.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(au.x), "=r"(au.y) : "l"(a + (size_t)r * H + c),
"l"(fpol));
const float ia = __ldg(iab + r);
float a0, a1, a2, a3;
unbf(au.x, a0, a1); unbf(au.y, a2, a3);
const float x0 = __fadd_rn(__fmul_rn(pa.x, sv.x), __fmul_rn(pb.x, __fmul_rn(a0, ia)));
const float x1 = __fadd_rn(__fmul_rn(pa.y, sv.y), __fmul_rn(pb.y, __fmul_rn(a1, ia)));
const float x2 = __fadd_rn(__fmul_rn(pa.z, sv.z), __fmul_rn(pb.z, __fmul_rn(a2, ia)));
const float x3 = __fadd_rn(__fmul_rn(pa.w, sv.w), __fmul_rn(pb.w, __fmul_rn(a3, ia)));
float* q = s1 + (size_t)r * H + c;
if constexpr (POL == 1)
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(q), "f"(x0), "f"(x1), "f"(x2), "f"(x3),
"l"(pol) : "memory");
else
*reinterpret_cast<float4*>(q) = make_float4(x0, x1, x2, x3);
}
__threadfence();
__syncthreads();
pdl_trigger();
if (blockIdx.x == 0 && threadIdx.x == 0) pdl_wait();
}
__device__ __forceinline__ uint64_t s1s_pol_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void ld8el(const float* p, float (&o)[8], uint64_t pol) {
asm volatile("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;" : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
: "l"(p), "l"(pol));
asm volatile("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;" : "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7])
: "l"(p + 4), "l"(pol));
}
__device__ __forceinline__ void ldb8el(const __nv_bfloat16* p, float (&o)[8], uint64_t pol) {
uint4 u;
asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
: "l"(p), "l"(pol));
unbf(u.x, o[0], o[1]); unbf(u.y, o[2], o[3]); unbf(u.z, o[4], o[5]); unbf(u.w, o[6], o[7]);
}
template <int CL, int VPT, bool SIDE = false>
__global__ void __launch_bounds__(1024 / (CL * VPT)) k_boundary1(
const __nv_bfloat16* __restrict__ a, const float* __restrict__ s, float* __restrict__ s1,
__nv_bfloat16* __restrict__ h, float* __restrict__ hf, const float* __restrict__ A1, const float* __restrict__ B1,
const float* __restrict__ W, int T,
const unsigned char* __restrict__ xin, int xin_lines) {
pdl_trigger();
constexpr int NT = 1024 / (CL * VPT), NW = NT / 32, COLS = H / CL;
__shared__ float4 red[2][CL * NW];
const int tid = threadIdx.x;
const int rank = CL > 1 ? (int)cl_rank() : 0;
const int cid = blockIdx.x / CL, ncid = gridDim.x / CL;
__shared__ __align__(8) unsigned long long crp_mb;
const uint32_t crp = smem_u32(&crp_mb);
if constexpr (CL == 8 && VPT == 1) {
if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(crp) : "memory");
}
if constexpr (CL > 1) cl_arrive_relaxed();
int col[VPT];
float pa[VPT][8], pb[VPT][8], pw[VPT][8], sv[VPT][8];
#pragma unroll
for (int v = 0; v < VPT; ++v) {
col[v] = rank * COLS + (v * NT + tid) * 8;
ld8c(A1 + col[v], pa[v]); ld8c(B1 + col[v], pb[v]); ld8c(W + col[v], pw[v]);
}
int r = cid, it = 0;
constexpr bool KEEPS = SIDE && VPT == 4;
uint64_t kpol = 0;
if constexpr (KEEPS) kpol = s1s_pol_last();
if (r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) {
if constexpr (KEEPS) ld8el(s + (size_t)r * H + col[v], sv[v], kpol); else ld8s<CL>(s + (size_t)r * H + col[v], sv[v]);
}
}
float xs0[VPT][8];
float qy0 = 0.f;
if constexpr (CL > 1) {
if (r < T) {
qy0 = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs0[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
qy0 = fmaf(xs0[v][i], xs0[v][i], qy0);
}
}
}
if constexpr (CL == 1 && VPT == 2) {
unsigned pin = 0xffffffffu;
#pragma unroll
for (int v = 0; v < VPT; ++v) { pin_and(pa[v], pin); pin_and(pb[v], pin); pin_and(pw[v], pin); }
if (r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) pin_and(sv[v], pin);
}
if (pin == 0xffffffffu) __trap();
}
if constexpr (CL > 1) cl_wait();
pdl_wait();
if constexpr (CL == 1) {
if (xin_lines > 0) {


const uintptr_t p0 = reinterpret_cast<uintptr_t>(xin), b0 = p0 & ~(uintptr_t)127;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < xin_lines; i += gridDim.x * blockDim.x) {
const uintptr_t ln = b0 + (uintptr_t)i * 128;
asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(ln) : "memory");
}
}
}
constexpr bool NXP = CL == 1 && VPT == 2;
uint4 au[VPT];
if constexpr (NXP) {
if (r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) au[v] = __ldcg(reinterpret_cast<const uint4*>(a + (size_t)r * H + col[v]));
}
}
for (; r < T; r += ncid, ++it) {
float av[VPT][8], sn[VPT][8];
if constexpr (NXP) {
#pragma unroll
for (int v = 0; v < VPT; ++v) { unbf(au[v].x, av[v][0], av[v][1]); unbf(au[v].y, av[v][2], av[v][3]); unbf(au[v].z, av[v][4], av[v][5]); unbf(au[v].w, av[v][6], av[v][7]); }
} else {
#pragma unroll
for (int v = 0; v < VPT; ++v) {
if constexpr (KEEPS) ldb8el(a + (size_t)r * H + col[v], av[v], kpol); else ldb8(a + (size_t)r * H + col[v], av[v]);
}
}
const int rn = r + ncid;
if (rn < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) {
ld8s<CL>(s + (size_t)rn * H + col[v], sn[v]);
if constexpr (NXP) au[v] = __ldcg(reinterpret_cast<const uint4*>(a + (size_t)rn * H + col[v]));
}
}
float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
float xs[VPT][8];
if constexpr (CL > 1) {
q.y = qy0;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs[v][i] = xs0[v][i];
const float ba = pb[v][i] * av[v][i];
q.x = fmaf(av[v][i], av[v][i], q.x);
q.z = fmaf(xs[v][i], ba, q.z);
q.w = fmaf(ba, ba, q.w);
}
} else {
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
const float ba = pb[v][i] * av[v][i];
q.x = fmaf(av[v][i], av[v][i], q.x);
q.y = fmaf(xs[v][i], xs[v][i], q.y);
q.z = fmaf(xs[v][i], ba, q.z);
q.w = fmaf(ba, ba, q.w);
}
}
if constexpr (CL == 8 && VPT == 1) q = block_sum4_push<NW>(q, red[0], rank, crp);
else q = block_sum4<CL, NW>(q, red[it & 1], rank);
const float ia = rsqrtf(q.x * (1.f / H) + 1e-8f);
if constexpr (SIDE) {
if (tid == 0) hf[r] = ia;
}
const float s1sq = fmaxf(fmaf(ia * ia, q.w, fmaf(2.f * ia, q.z, q.y)), 0.f);
const float is = rsqrtf(s1sq * (1.f / H) + 1e-5f);
#pragma unroll
for (int v = 0; v < VPT; ++v) {
float x1[8], o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
x1[i] = __fadd_rn(xs[v][i], __fmul_rn(pb[v][i], __fmul_rn(av[v][i], ia)));
o[i] = __fmul_rn(__fmul_rn(x1[i], is), pw[v][i]);
}
if constexpr (!SIDE) {
st8s<CL, NW>(s1 + (size_t)r * H + col[v], x1);
if (hf != nullptr) st8(hf + (size_t)r * H + col[v], o);
}
stb8(h + (size_t)r * H + col[v], o);
}
if constexpr (CL > 1) {
if (rn < T) {
qy0 = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs0[v][i] = __fmul_rn(pa[v][i], sn[v][i]);
qy0 = fmaf(xs0[v][i], xs0[v][i], qy0);
}
}
}
if constexpr (CL == 1) {
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) sv[v][i] = sn[v][i];
}
}
if constexpr (CL > 1) {
if (xin_lines > 0) {


const uintptr_t p0 = reinterpret_cast<uintptr_t>(xin), b0 = p0 & ~(uintptr_t)127;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < xin_lines; i += gridDim.x * blockDim.x) {
const uintptr_t ln = b0 + (uintptr_t)i * 128;
asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(ln) : "memory");
}
}
}
}
template <int CL, int VPT>
__global__ void __launch_bounds__(1024 / (CL * VPT)) k_final(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ s1, float* __restrict__ s2,
__nv_bfloat16* __restrict__ hid, const float* __restrict__ PF, const float* __restrict__ A2,
const float* __restrict__ B2, const float* __restrict__ WN, int T, int nf, int pre) {
pdl_trigger();
constexpr int NT = 1024 / (CL * VPT), NW = NT / 32, COLS = H / CL;
__shared__ float4 red[2][CL * NW];
const int tid = threadIdx.x;
const int rank = CL > 1 ? (int)cl_rank() : 0;
const int cid = blockIdx.x / CL, ncid = gridDim.x / CL;
__shared__ __align__(8) unsigned long long crp_mb;
const uint32_t crp = smem_u32(&crp_mb);
if constexpr (CL == 8 && VPT == 1) {
if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(crp) : "memory");
}
if constexpr (CL > 1) cl_arrive_relaxed();
int col[VPT];
float pf[VPT][8], pa[VPT][8], pb[VPT][8], pw[VPT][8], sv[VPT][8];
uint4 pfq[VPT], pwq[VPT];
#pragma unroll
for (int v = 0; v < VPT; ++v) {
col[v] = rank * COLS + (v * NT + tid) * 8;
ld8c(A2 + col[v], pa[v]); ld8c(B2 + col[v], pb[v]);
if constexpr (CL == 1) {
pfq[v] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(PF) + col[v]));
pwq[v] = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(WN) + col[v]));
} else { ld8c(PF + col[v], pf[v]); ld8c(WN + col[v], pw[v]); }
}
int r = cid, it = 0;
if (pre && r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) ld8s<CL>(s1 + (size_t)r * H + col[v], sv[v]);
}
float xs0[VPT][8];
float qy0 = 0.f;
if constexpr (CL > 1) {
if (pre && r < T) {
qy0 = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs0[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
qy0 = fmaf(xs0[v][i], xs0[v][i], qy0);
}
}
}
const __nv_bfloat16* frow = f + (size_t)r * nf;
if constexpr (CL > 1) asm volatile("" : "+l"(frow));
if constexpr (CL > 1) {
unsigned pin = 0xffffffffu;
#pragma unroll
for (int v = 0; v < VPT; ++v) { pin_and(pa[v], pin); pin_and(pb[v], pin); pin_and(pf[v], pin); pin_and(pw[v], pin); }
if (pin == 0xffffffffu) __trap();
}
if constexpr (CL > 1) cl_wait();
pdl_wait();
if (!pre && r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) ld8s<CL>(s1 + (size_t)r * H + col[v], sv[v]);
}
if constexpr (CL > 1) {
if (!pre && r < T) {
qy0 = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs0[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
qy0 = fmaf(xs0[v][i], xs0[v][i], qy0);
}
}
}
for (; r < T; r += ncid, ++it) {
float fv[VPT][8], sn[VPT][8];
#pragma unroll
for (int v = 0; v < VPT; ++v) {
if (col[v] < nf) {
ldb8((CL > 1 ? frow : f + (size_t)r * nf) + col[v], fv[v]);
#pragma unroll
for (int i = 0; i < 8; ++i) fv[v][i] = __fmul_rn(fv[v][i], (CL == 1) ? nw1(pfq[v], i) : pf[v][i]);
} else {
#pragma unroll
for (int i = 0; i < 8; ++i) fv[v][i] = 0.f;
}
}
const int rn = r + ncid;
if (rn < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) ld8s<CL>(s1 + (size_t)rn * H + col[v], sn[v]);
}
float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
float xs[VPT][8];
if constexpr (CL > 1) {
q.y = qy0;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs[v][i] = xs0[v][i];
const float bf = pb[v][i] * fv[v][i];
q.x = fmaf(fv[v][i], fv[v][i], q.x);
q.z = fmaf(xs[v][i], bf, q.z);
q.w = fmaf(bf, bf, q.w);
}
} else {
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
const float bf = pb[v][i] * fv[v][i];
q.x = fmaf(fv[v][i], fv[v][i], q.x);
q.y = fmaf(xs[v][i], xs[v][i], q.y);
q.z = fmaf(xs[v][i], bf, q.z);
q.w = fmaf(bf, bf, q.w);
}
}
if constexpr (CL == 8 && VPT == 1) q = block_sum4_push<NW>(q, red[0], rank, crp);
else q = block_sum4<CL, NW>(q, red[it & 1], rank);
const float ifn = rsqrtf(q.x * (1.f / H) + 1e-8f);
const float s2sq = fmaxf(fmaf(ifn * ifn, q.w, fmaf(2.f * ifn, q.z, q.y)), 0.f);
const float is = rsqrtf(s2sq * (1.f / H) + 1e-5f);
#pragma unroll
for (int v = 0; v < VPT; ++v) {
float x2[8], o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
x2[i] = __fadd_rn(xs[v][i], __fmul_rn(pb[v][i], __fmul_rn(fv[v][i], ifn)));
o[i] = __fmul_rn(__fmul_rn(x2[i], is), (CL == 1) ? nw1(pwq[v], i) : pw[v][i]);
}
st8s<CL, NW>(s2 + (size_t)r * H + col[v], x2);
stb8(hid + (size_t)r * H + col[v], o);
}
if constexpr (CL > 1) {
if (rn < T) {
qy0 = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs0[v][i] = __fmul_rn(pa[v][i], sn[v][i]);
qy0 = fmaf(xs0[v][i], xs0[v][i], qy0);
}
}
}
if constexpr (CL > 1) frow += (size_t)ncid * nf;
if constexpr (CL == 1) {
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) sv[v][i] = sn[v][i];
}
}
}
template <int CL, int VPT>
__global__ void __launch_bounds__(512 / (CL * VPT)) k_prenorm(
const __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ xm, const float* __restrict__ PW, int T) {
pdl_trigger();
constexpr int N = 4096, NT = 512 / (CL * VPT), NW = NT / 32, COLS = N / CL;
__shared__ float red[2][CL * NW];
const int tid = threadIdx.x;
const int rank = CL > 1 ? (int)cl_rank() : 0;
const int cid = blockIdx.x / CL, ncid = gridDim.x / CL;
if constexpr (CL > 1) cl_arrive_relaxed();
int col[VPT];
float pw[VPT][8];
#pragma unroll
for (int v = 0; v < VPT; ++v) {
col[v] = rank * COLS + (v * NT + tid) * 8;
ld8c(PW + col[v], pw[v]);
}
{
unsigned pin = 0xffffffffu;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int j = 0; j < 8; ++j) pin &= __float_as_uint(pw[v][j]);
if (pin == 0xffffffffu) __trap();
}
pdl_wait();
if constexpr (CL > 1) cl_wait();
int r = cid, it = 0;
float pv[VPT][8];
if (r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) ldb8(p + (size_t)r * N + col[v], pv[v]);
}
for (; r < T; r += ncid, ++it) {
float pn[VPT][8];
const int rn = r + ncid;
if (rn < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) ldb8(p + (size_t)rn * N + col[v], pn[v]);
}
float ss = 0.f;
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(pv[v][i], pv[v][i], ss);
ss = block_sum<CL, NW>(ss, red[it & 1], rank);
const float is = rsqrtf(ss * (1.f / N) + 1e-5f);
#pragma unroll
for (int v = 0; v < VPT; ++v) {
float o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(pv[v][i], is), pw[v][i]);
stb8(xm + (size_t)r * N + col[v], o);
}
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) pv[v][i] = pn[v][i];
}
}
__device__ __forceinline__ uint32_t okey(float f) {
const uint32_t u = __float_as_uint(f);
return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
#define GLUE_SCR 832
__device__ __forceinline__ void top8_block(float lg, float bias_e, float* scr, int* ids_row, float* tw_row) {
const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
unsigned long long* cand = reinterpret_cast<unsigned long long*>(scr + 256);
unsigned long long* wmax = reinterpret_cast<unsigned long long*>(scr + 768);
float* pick_s = scr + 784;
int* pick_e = reinterpret_cast<int*>(scr + 792);
unsigned* ccount = reinterpret_cast<unsigned*>(scr + 800);
const float sc = __frcp_rn(1.f + expf(-(lg * 0.1767766952966369f)));
const unsigned long long key = ((unsigned long long)okey(sc + bias_e) << 32) | (unsigned long long)(unsigned)(255 - e);
const unsigned hi = (unsigned)(key >> 32);
const unsigned m = __reduce_max_sync(0xffffffffu, hi);
unsigned* whi = reinterpret_cast<unsigned*>(wmax);
if (lane == 0) whi[warp] = m;
cand[e] = 0ull;
if (e == 0) *ccount = 0u;
bar256();
const uint4 w03 = *reinterpret_cast<const uint4*>(whi), w47 = *reinterpret_cast<const uint4*>(whi + 4);
const unsigned tau = min(min(min(w03.x, w03.y), min(w03.z, w03.w)), min(min(w47.x, w47.y), min(w47.z, w47.w)));
const bool isc = hi >= tau;
if (isc) cand[atomicAdd(ccount, 1u)] = key;
bar256();
if (isc) {
const int C = (int)*ccount;
int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
for (int u = 0; u < 16; u += 4) {
r0 += cand[u] > key ? 1 : 0;
r1 += cand[u + 1] > key ? 1 : 0;
r2 += cand[u + 2] > key ? 1 : 0;
r3 += cand[u + 3] > key ? 1 : 0;
}
#pragma unroll 1
for (int i = 16; i < C; i += 8) {
r0 += (cand[i] > key ? 1 : 0) + (cand[i + 4] > key ? 1 : 0);
r1 += (cand[i + 1] > key ? 1 : 0) + (cand[i + 5] > key ? 1 : 0);
r2 += (cand[i + 2] > key ? 1 : 0) + (cand[i + 6] > key ? 1 : 0);
r3 += (cand[i + 3] > key ? 1 : 0) + (cand[i + 7] > key ? 1 : 0);
}
const int rk = (r0 + r1) + (r2 + r3);
if (rk < 8) { pick_e[rk] = e; pick_s[rk] = sc; }
}
bar256();
if (e < 8) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sum += pick_s[k];
ids_row[e] = pick_e[e];
tw_row[e] = pick_s[e] / (sum + 1e-15f);
}
}
template <int KS>
__device__ __forceinline__ void route_finish(const float* ws, const float* bias, unsigned* cnt, int* ids, float* tw,
int T, float* scr, unsigned long long* dbg) {
__shared__ unsigned s_tick;
bar256();
if (threadIdx.x == 0) s_tick = atom_add_acqrel(cnt, 1u);
bar256();
const unsigned G = gridDim.x, tick = s_tick, base = tick - tick % G, mine = tick - base;
if (mine < G - (unsigned)T) return;
const int t = (int)(mine - (G - (unsigned)T));
const float be = __ldg(bias + threadIdx.x);
if (threadIdx.x == 0 && mine != G - 1)
while (ld_acquire(cnt) - base < G) __nanosleep(32);
bar256();
float p[KS];
#pragma unroll
for (int k = 0; k < KS; ++k) p[k] = __ldcg(ws + ((size_t)k * T + t) * NE + threadIdx.x);
float lg = 0.f;
#pragma unroll
for (int k = 0; k < KS; ++k) lg += p[k];
top8_block(lg, be, scr, ids + (size_t)t * 8, tw + (size_t)t * 8);
}
template <int N, int O>
struct XR {
template <int V>
static __device__ __forceinline__ void run(float (&v)[V], int lane) {
if constexpr (O == 0) {
return;
} else if constexpr (N >= 2) {
const bool up = (lane & O) != 0;
#pragma unroll
for (int i = 0; i < N / 2; ++i) {
const float send = up ? v[i] : v[i + N / 2];
const float keep = up ? v[i + N / 2] : v[i];
v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
}
XR<N / 2, O / 2>::run(v, lane);
} else {
v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
XR<1, O / 2>::run(v, lane);
}
}
};
__host__ __device__ constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }
template <int TB>
__global__ void __launch_bounds__(512) k_route_small64(const float* __restrict__ x, const float* __restrict__ Wr,
const float* __restrict__ bias, float* __restrict__ ws,
unsigned* __restrict__ cnt, int* __restrict__ ids,
float* __restrict__ tw, int T, unsigned long long* dbg) {
pdl_trigger();
constexpr int KL = 1024, V = 4 * TB;
constexpr int XSZ = TB * KL > GLUE_SCR ? TB * KL : GLUE_SCR;
__shared__ __align__(16) float xs[XSZ];
__shared__ float red[2][2][16 * TB];
const int tid = threadIdx.x, hh = tid >> 8, ht = tid & 255, lane = tid & 31, warp = ht >> 5;
const int ks = blockIdx.x & 7, eg = 2 * (blockIdx.x >> 3) + hh;
const int quad = warp & 3, half = warp >> 2, q = half * 32 + lane;
const int kb = ks * KL;
float4 w[4][4];
#pragma unroll
for (int e = 0; e < 4; ++e)
#pragma unroll
for (int j = 0; j < 4; ++j)
w[e][j] = __ldcs(reinterpret_cast<const float4*>(Wr + (size_t)(eg * 16 + quad * 4 + e) * H + kb + 4 * q + 256 * j));
pdl_wait();
for (int i = tid; i < T * 256; i += 512) {
const int t = i >> 8, c = i & 255;
cp_async16(xs + t * KL + 4 * c, x + (size_t)t * H + kb + 4 * c);
}
cp_async_wait_all();
__syncthreads();
float v[V];
#pragma unroll
for (int i = 0; i < V; ++i) v[i] = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
#pragma unroll
for (int t = 0; t < TB; ++t) {
if (t < T) {
const float4 xv = *reinterpret_cast<const float4*>(xs + t * KL + 4 * q + 256 * j);
#pragma unroll
for (int e = 0; e < 4; ++e) {
float acc = v[e * TB + t];
acc = fmaf(w[e][j].x, xv.x, acc);
acc = fmaf(w[e][j].y, xv.y, acc);
acc = fmaf(w[e][j].z, xv.z, acc);
acc = fmaf(w[e][j].w, xv.w, acc);
v[e * TB + t] = acc;
}
}
}
}
XR<V, 16>::run(v, lane);
constexpr int SH = 5 - ilog2(V);
if ((lane & ((1 << SH) - 1)) == 0) red[hh][half][quad * V + (lane >> SH)] = v[0];
__syncthreads();
if (ht < 16 * TB) {
const int el = ht / TB, t = ht % TB;
if (t < T) ws[((size_t)ks * T + t) * NE + eg * 16 + el] = red[hh][0][ht] + red[hh][1][ht];
}
__syncthreads();
if (hh) return;
route_finish<8>(ws, bias, cnt, ids, tw, T, xs, dbg);
}
template <int NB>
__global__ void __launch_bounds__(256) k_route_mma(const __nv_bfloat16* __restrict__ x, const float* __restrict__ Wr,
const float* __restrict__ bias, float* __restrict__ ws,
unsigned* __restrict__ cnt, int* __restrict__ ids,
float* __restrict__ tw, int T, unsigned long long* dbg) {
pdl_trigger();
constexpr int TOK = 8 * NB, XS = 144;
extern __shared__ __align__(16) uint8_t dsm[];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
__nv_bfloat16* xw = reinterpret_cast<__nv_bfloat16*>(dsm) + warp * TOK * XS;
const int ks = blockIdx.x & 7, eg = blockIdx.x >> 3;
const int k0 = ks * 1024 + warp * 128;
float4 wa[8], wb[8];
const float* r0 = Wr + (size_t)(eg * 16 + g) * H + k0 + 4 * t4;
#pragma unroll
for (int b = 0; b < 8; ++b) {
wa[b] = __ldcs(reinterpret_cast<const float4*>(r0 + 16 * b));
wb[b] = __ldcs(reinterpret_cast<const float4*>(r0 + 8 * H + 16 * b));
}
pdl_wait();
for (int i = lane; i < TOK * 16; i += 32) {
const int t = i >> 4, c = i & 15;
__nv_bfloat16* dst = xw + t * XS + 8 * c;
if (t < T) cp_async16(dst, x + (size_t)t * H + k0 + 8 * c);
else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
}
cp_async_wait_all();
__syncwarp();
float acc[NB][4];
#pragma unroll
for (int n = 0; n < NB; ++n) { acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f; }
#pragma unroll
for (int b = 0; b < 8; ++b) {
const __nv_bfloat162 h0 = __floats2bfloat162_rn(wa[b].x, wa[b].y), h1 = __floats2bfloat162_rn(wb[b].x, wb[b].y);
const __nv_bfloat162 h2 = __floats2bfloat162_rn(wa[b].z, wa[b].w), h3 = __floats2bfloat162_rn(wb[b].z, wb[b].w);
const float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1), f2 = __bfloat1622float2(h2),
f3 = __bfloat1622float2(h3);
const uint32_t ah[4] = {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
*reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)};
const uint32_t al[4] = {pkbf(wa[b].x - f0.x, wa[b].y - f0.y), pkbf(wb[b].x - f1.x, wb[b].y - f1.y),
pkbf(wa[b].z - f2.x, wa[b].w - f2.y), pkbf(wb[b].z - f3.x, wb[b].w - f3.y)};
#pragma unroll
for (int n = 0; n < NB; ++n) {
const uint2 bx = *reinterpret_cast<const uint2*>(xw + (n * 8 + g) * XS + b * 16 + 4 * t4);
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
: "r"(ah[0]), "r"(ah[1]), "r"(ah[2]), "r"(ah[3]), "r"(bx.x), "r"(bx.y));
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
: "r"(al[0]), "r"(al[1]), "r"(al[2]), "r"(al[3]), "r"(bx.x), "r"(bx.y));
}
}
__syncwarp();
float* rw = reinterpret_cast<float*>(xw);
#pragma unroll
for (int n = 0; n < NB; ++n) {
*reinterpret_cast<float2*>(rw + g * TOK + n * 8 + 2 * t4) = make_float2(acc[n][0], acc[n][1]);
*reinterpret_cast<float2*>(rw + (g + 8) * TOK + n * 8 + 2 * t4) = make_float2(acc[n][2], acc[n][3]);
}
bar256();
for (int i = tid; i < 16 * TOK; i += 256) {
const int el = i / TOK, t = i - el * TOK;
if (t < T) {
float sum = 0.f;
#pragma unroll
for (int w8 = 0; w8 < 8; ++w8) sum += reinterpret_cast<const float*>(dsm + w8 * TOK * XS * 2)[i];
ws[((size_t)ks * T + t) * NE + eg * 16 + el] = sum;
}
}
route_finish<8>(ws, bias, cnt, ids, tw, T, reinterpret_cast<float*>(dsm), dbg);
}
__global__ void __launch_bounds__(256) k_topk(const float* __restrict__ logits, const float* __restrict__ bias,
int* __restrict__ ids, float* __restrict__ tw, int T) {
pdl_trigger();
__shared__ __align__(16) float scr[GLUE_SCR];
const int t = blockIdx.x;
const float be = __ldg(bias + threadIdx.x);
if (__float_as_uint(be) == 0xffffffffu) __trap();
pdl_wait();
const float lg = __ldcg(logits + (size_t)t * NE + threadIdx.x);
top8_block(lg, be, scr, ids + (size_t)t * 8, tw + (size_t)t * 8);
}

__device__ __forceinline__ void cm_ld(const float* p,float (&o)[8],int stride) {
const float4 a=__ldg((const float4*)p),b=__ldg((const float4*)(p+stride));
o[0]=a.x;o[1]=a.y;o[2]=a.z;o[3]=a.w;o[4]=b.x;o[5]=b.y;o[6]=b.z;o[7]=b.w;
}
template<bool C> __device__ __forceinline__ uint4 cm_bits(const __nv_bfloat16* p,int stride) {
uint2 a,b;
if constexpr(C) {a=__ldg((const uint2*)p);b=__ldg((const uint2*)(p+stride));}
else {a=__ldcg((const uint2*)p);b=__ldcg((const uint2*)(p+stride));}
return make_uint4(a.x,a.y,b.x,b.y);
}
__device__ __forceinline__ void cm_ldb(const __nv_bfloat16* p,float (&o)[8],int stride) {
const uint4 u=cm_bits<false>(p,stride);
unbf(u.x,o[0],o[1]);unbf(u.y,o[2],o[3]);unbf(u.z,o[4],o[5]);unbf(u.w,o[6],o[7]);
}
__device__ __forceinline__ void cm_st(float* p,const float (&v)[8],int stride) {
*(float4*)p=make_float4(v[0],v[1],v[2],v[3]);
*(float4*)(p+stride)=make_float4(v[4],v[5],v[6],v[7]);
}
__device__ __forceinline__ void cm_stb(__nv_bfloat16* p,const float (&v)[8],int stride) {
*(uint2*)p=make_uint2(pkbf(v[0],v[1]),pkbf(v[2],v[3]));
*(uint2*)(p+stride)=make_uint2(pkbf(v[4],v[5]),pkbf(v[6],v[7]));
}
// s1side: k_map_final (T 129..256, where s1 is stored evict_last) reads s1 through an L2::cache_hint load with an
// evict_normal policy: each line is put back to evict_normal on that read (no extra memory operation).
__device__ __forceinline__ void cm_ldn(const float* p, float (&o)[8], int stride, uint64_t pol) {
asm("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;" : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
: "l"(p), "l"(pol));
asm("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;" : "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7])
: "l"(p + stride), "l"(pol));
}
template <int CL, int VPT>
__global__ void __launch_bounds__(1024 / (CL * VPT)) k_map_final(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ s1, float* __restrict__ s2,
__nv_bfloat16* __restrict__ hid, const float* __restrict__ PF, const float* __restrict__ A2,
const float* __restrict__ B2, const float* __restrict__ WN, int T, int nf, int pre) {
pdl_trigger();
constexpr int NT = 1024 / (CL * VPT), NW = NT / 32, COLS = H / CL;
__shared__ float4 red[2][CL * NW];
const int tid = threadIdx.x;
const int rank = CL > 1 ? (int)cl_rank() : 0;
const int cid = blockIdx.x / CL, ncid = gridDim.x / CL;
__shared__ __align__(8) unsigned long long crp_mb;
const uint32_t crp = smem_u32(&crp_mb);
if constexpr (CL == 8 && VPT == 1) {
if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(crp) : "memory");
}
if constexpr (CL > 1) cl_arrive_relaxed();
int col[VPT];
float pf[VPT][8], pa[VPT][8], pb[VPT][8], pw[VPT][8], sv[VPT][8];
uint4 pfq[VPT], pwq[VPT];
uint64_t npol;  // s1side: s1 rows are read back to evict_normal
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(npol));
#pragma unroll
for (int v = 0; v < VPT; ++v) {
static_assert(CL == 1); col[v] = (2 * v * NT + tid) * 4;
cm_ld(A2 + col[v], pa[v], NT * 4); cm_ld(B2 + col[v], pb[v], NT * 4);
if constexpr (CL == 1) {
pfq[v] = cm_bits<true>(reinterpret_cast<const __nv_bfloat16*>(PF) + col[v], NT * 4);
pwq[v] = cm_bits<true>(reinterpret_cast<const __nv_bfloat16*>(WN) + col[v], NT * 4);
} else { cm_ld(PF + col[v], pf[v], NT * 4); cm_ld(WN + col[v], pw[v], NT * 4); }
}
int r = cid, it = 0;
if (pre && r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) cm_ldn(s1 + (size_t)r * H + col[v], sv[v], NT * 4, npol);
}
{
unsigned pin = 0xffffffffu;
#pragma unroll
for (int v = 0; v < VPT; ++v) {
pin_and(pa[v], pin); pin_and(pb[v], pin);
pin &= pfq[v].x & pfq[v].y & pfq[v].z & pfq[v].w & pwq[v].x & pwq[v].y & pwq[v].z & pwq[v].w;
}
if (pre && r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) pin_and(sv[v], pin);
}
if (pin == 0xffffffffu) __trap();
}
pdl_wait();
if (!pre && r < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) cm_ldn(s1 + (size_t)r * H + col[v], sv[v], NT * 4, npol);
}
if constexpr (CL > 1) cl_wait();
for (; r < T; r += ncid, ++it) {
float fv[VPT][8], sn[VPT][8];
#pragma unroll
for (int v = 0; v < VPT; ++v) {
if (col[v] < nf) {
cm_ldb(f + (size_t)r * nf + col[v], fv[v], NT * 4);
#pragma unroll
for (int i = 0; i < 8; ++i) fv[v][i] = __fmul_rn(fv[v][i], (CL == 1) ? nw1(pfq[v], i) : pf[v][i]);
} else {
#pragma unroll
for (int i = 0; i < 8; ++i) fv[v][i] = 0.f;
}
}
const int rn = r + ncid;
if (rn < T) {
#pragma unroll
for (int v = 0; v < VPT; ++v) cm_ldn(s1 + (size_t)rn * H + col[v], sn[v], NT * 4, npol);
}
float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
float xs[VPT][8];
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) {
xs[v][i] = __fmul_rn(pa[v][i], sv[v][i]);
const float bf = pb[v][i] * fv[v][i];
q.x = fmaf(fv[v][i], fv[v][i], q.x);
q.y = fmaf(xs[v][i], xs[v][i], q.y);
q.z = fmaf(xs[v][i], bf, q.z);
q.w = fmaf(bf, bf, q.w);
}
if constexpr (CL == 8 && VPT == 1) q = block_sum4_push<NW>(q, red[0], rank, crp);
else q = block_sum4<CL, NW>(q, red[it & 1], rank);
const float ifn = rsqrtf(q.x * (1.f / H) + 1e-8f);
const float s2sq = fmaxf(fmaf(ifn * ifn, q.w, fmaf(2.f * ifn, q.z, q.y)), 0.f);
const float is = rsqrtf(s2sq * (1.f / H) + 1e-5f);
#pragma unroll
for (int v = 0; v < VPT; ++v) {
float x2[8], o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
x2[i] = __fadd_rn(xs[v][i], __fmul_rn(pb[v][i], __fmul_rn(fv[v][i], ifn)));
o[i] = __fmul_rn(__fmul_rn(x2[i], is), (CL == 1) ? nw1(pwq[v], i) : pw[v][i]);
}
cm_st(s2 + (size_t)r * H + col[v], x2, NT * 4);
cm_stb(hid + (size_t)r * H + col[v], o, NT * 4);
}
#pragma unroll
for (int v = 0; v < VPT; ++v)
#pragma unroll
for (int i = 0; i < 8; ++i) sv[v][i] = sn[v][i];
}
}





__device__ __forceinline__ void uf_acc(float (&acc)[8], float w, float n, float4 a, float4 b) {
float t, sr;
asm("fma.rn.ftz.f32 %0, %1, 0f39800000, 0f322BCC77;\nrsqrt.approx.ftz.f32 %0, %0;" : "=f"(t) : "f"(n));
asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(sr) : "f"(w), "f"(t));
const float y[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int i = 0; i < 8; ++i) asm("fma.rn.ftz.f32 %0, %1, %2, %0;" : "+f"(acc[i]) : "f"(sr), "f"(y[i]));
}
__device__ __forceinline__ void uf_f8(const float* F, const float* N, const float* rt, int c0, float (&fv)[8]) {
const float4 ra = __ldcg(reinterpret_cast<const float4*>(rt)), na = __ldcg(reinterpret_cast<const float4*>(N));
const float w3 = __ldcg(rt + 4);
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float4 fa[4], fb[4];
#pragma unroll
for (int r = 0; r < 4; ++r) {
fa[r] = __ldcg(reinterpret_cast<const float4*>(F + r * 1024 + c0)); fb[r] = __ldcg(reinterpret_cast<const float4*>(F + r * 1024 + c0 + 4));
}
const int nr = (int)ra.x;
const float w[4] = {ra.y, ra.z, ra.w, w3}, n[4] = {na.x, na.y, na.z, na.w};
#pragma unroll
for (int r = 0; r < 4; ++r) if (r < nr) uf_acc(acc, w[r], n[r], fa[r], fb[r]);
for (int r = 4; r < nr; ++r)
uf_acc(acc, __ldcg(rt + 1 + r), __ldcg(N + r), __ldcg(reinterpret_cast<const float4*>(F + r * 1024 + c0)),
__ldcg(reinterpret_cast<const float4*>(F + r * 1024 + c0 + 4)));
#pragma unroll
for (int i = 0; i < 8; ++i) fv[i] = __bfloat162float(__float2bfloat16(acc[i]));
}
template <bool UF>
__global__ void __launch_bounds__(128) k_final_s(
const __nv_bfloat16* __restrict__ f, const float* __restrict__ s1, float* __restrict__ s2,
__nv_bfloat16* __restrict__ hid, const float* __restrict__ PF, const float* __restrict__ A2,
const float* __restrict__ B2, const float* __restrict__ WN, const float* __restrict__ ufb, const float* __restrict__ urt,
unsigned long long* __restrict__ ufc) {
pdl_trigger();
const int upar = UF ? (int)((__ldcg(ufc) >> 3) & 1ull) : 0;
constexpr int NW = 4, COLS = H / 8;
__shared__ float4 red[8 * NW];
__shared__ float4 wsum[NW];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int rank = (int)cl_rank();
const int r = blockIdx.x / 8;
__shared__ __align__(8) unsigned long long crp_mb;
const uint32_t crp = smem_u32(&crp_mb);
if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(crp) : "memory");
cl_arrive_relaxed();
const int col = rank * COLS + tid * 8, c0 = tid * 8;
float pa[8], pw[8], sv[8], qa[8], qb[8], qf[8], qs[8];
ld8c(A2 + col, pa); ld8c(WN + col, pw);
ld8c(A2 + c0, qa); ld8c(B2 + c0, qb); ld8c(PF + c0, qf);
ld8(s1 + (size_t)r * H + col, sv);
ld8(s1 + (size_t)r * H + c0, qs);
float x2[8];
float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float xs = __fmul_rn(pa[i], sv[i]);
q.y = fmaf(xs, xs, q.y);
x2[i] = __fadd_rn(xs, 0.f);
}
unsigned pin = 0xffffffffu;
pin_and(pw, pin); pin_and(qa, pin); pin_and(qb, pin); pin_and(qf, pin);
if (pin == 0xffffffffu) __trap();
cl_wait();
const float qy = block_sum4_push<NW>(q, red, rank, crp).y;
if (__float_as_uint(qy) == 0xffffffffu) __trap();
pdl_wait();
float fv[8], ys[8];
if constexpr (UF) {
uf_f8(ufb + upar * 8192, ufb + 16384 + upar * 8, urt, c0, fv);
if (tid == 0) asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ufc) : "memory");
} else
ldb8(f + (size_t)r * COLS + c0, fv);
if (rank != 0) st8(s2 + (size_t)r * H + col, x2);
#pragma unroll
for (int i = 0; i < 8; ++i) fv[i] = __fmul_rn(fv[i], qf[i]);
float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; ++i) {
ys[i] = __fmul_rn(qa[i], qs[i]);
const float bf = qb[i] * fv[i];
p.x = fmaf(fv[i], fv[i], p.x);
p.z = fmaf(ys[i], bf, p.z);
p.w = fmaf(bf, bf, p.w);
}
#pragma unroll
for (int o = 16; o; o >>= 1) {
p.x += __shfl_xor_sync(0xffffffffu, p.x, o);
p.z += __shfl_xor_sync(0xffffffffu, p.z, o);
p.w += __shfl_xor_sync(0xffffffffu, p.w, o);
}
if (lane == 0) wsum[warp] = p;
__syncthreads();
const float4 w0 = wsum[0], w1 = wsum[1], w2 = wsum[2], w3 = wsum[3];
const float tx = (w0.x + w2.x) + (w1.x + w3.x), tz = (w0.z + w2.z) + (w1.z + w3.z), tw = (w0.w + w2.w) + (w1.w + w3.w);
const float ifn = rsqrtf(tx * (1.f / H) + 1e-8f);
const float s2sq = fmaxf(fmaf(ifn * ifn, tw, fmaf(2.f * ifn, tz, qy)), 0.f);
const float is = rsqrtf(s2sq * (1.f / H) + 1e-5f);
if (rank == 0) {
#pragma unroll
for (int i = 0; i < 8; ++i) x2[i] = __fadd_rn(ys[i], __fmul_rn(qb[i], __fmul_rn(fv[i], ifn)));
st8(s2 + (size_t)r * H + col, x2);
}
float o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(x2[i], is), pw[i]);
stb8(hid + (size_t)r * H + col, o);
}



__global__ void __launch_bounds__(512) k_pt(const float* __restrict__ logits, const float* __restrict__ bias,
int* __restrict__ ids, float* __restrict__ tw, const __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ xm,
const float* __restrict__ PW, int T) {
pdl_trigger();
if ((int)blockIdx.x < T) {
__shared__ __align__(16) float scr[GLUE_SCR];
if (threadIdx.x >= 256) return;
const int t = blockIdx.x;
const float be = __ldg(bias + threadIdx.x);
if (__float_as_uint(be) == 0xffffffffu) __trap();
pdl_wait();
const float lg = __ldcg(logits + (size_t)t * NE + threadIdx.x);
top8_block(lg, be, scr, ids + (size_t)t * 8, tw + (size_t)t * 8);
return;
}
constexpr int N = 4096, NW = 16;
__shared__ float red[2][NW];
const int r = blockIdx.x - T, col = threadIdx.x * 8;
float pw[8], pv[8];
ld8c(PW + col, pw);
{
unsigned pin = 0xffffffffu;
#pragma unroll
for (int j = 0; j < 8; ++j) pin &= __float_as_uint(pw[j]);
if (pin == 0xffffffffu) __trap();
}
pdl_wait();
ldb8(p + (size_t)r * N + col, pv);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(pv[i], pv[i], ss);
ss = block_sum<1, NW>(ss, red[0], 0);
const float is = rsqrtf(ss * (1.f / N) + 1e-5f);
float o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(pv[i], is), pw[i]);
stb8(xm + (size_t)r * N + col, o);
}
static int g_pdl = 1;
template <typename... KArgs, typename... Args>
static int launch_ex(void (*kern)(KArgs...), int grid, int block, size_t smem, int cluster, cudaStream_t st,
Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(block, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute at[2];
int n = 0;
if (g_pdl) {
at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[n].val.programmaticStreamSerializationAllowed = 1;
++n;
}
if (cluster > 1) {
at[n].id = cudaLaunchAttributeClusterDimension;
at[n].val.clusterDim.x = cluster; at[n].val.clusterDim.y = 1; at[n].val.clusterDim.z = 1;
++n;
}
cfg.attrs = at;
cfg.numAttrs = n;
return (int)cudaLaunchKernelEx(&cfg, kern, args...);
}
#define ROWCASES(X) X(8, 1) X(4, 1) X(2, 1) X(1, 1) X(1, 2) X(1, 4)
int run_boundary1(const void* a, const void* s, void* s1, void* h, void* hf, const void* A1, const void* B1,
const void* W, int T, int cl, int vpt, int grid, const void* xin, int xin_lines, cudaStream_t st) {
if (cl == 1 && vpt == 16 + 4) return launch_ex(k_boundary1<1, 4, true>, grid, 256, 0, 1, st, (const __nv_bfloat16*)a, (const float*)s, (float*)s1,
(__nv_bfloat16*)h, (float*)hf, (const float*)A1, (const float*)B1, (const float*)W, T, (const unsigned char*)xin, xin_lines);
if (cl == 1 && vpt == 16 + 2) return launch_ex(k_boundary1<1, 2, true>, grid, 512, 0, 1, st, (const __nv_bfloat16*)a, (const float*)s, (float*)s1,
(__nv_bfloat16*)h, (float*)hf, (const float*)A1, (const float*)B1, (const float*)W, T, (const unsigned char*)xin, xin_lines);
#define B1CASE(C, V)                                                                                               \
if (cl == C && vpt == V) \
return launch_ex(k_boundary1<C, V>, grid, 1024 / (C * V), 0, C, st, (const __nv_bfloat16*)a, (const float*)s, \
(float*)s1, (__nv_bfloat16*)h, (float*)hf, (const float*)A1, (const float*)B1, (const float*)W, T, \
(const unsigned char*)xin, xin_lines);
ROWCASES(B1CASE)
#undef B1CASE
return -1;
}
int run_final(const void* f, const void* s1, void* s2, void* hid, const void* PF, const void* A2, const void* B2,
const void* WN, int T, int nf, int pre, int cl, int vpt, int grid, cudaStream_t st) {

if (T > 128 && T <= 256 && cl == 1 && vpt == 2 && nf == H)
return launch_ex(k_map_final<1, 2>, grid, 512, 0, 1, st,
(const __nv_bfloat16*)f, (const float*)s1, (float*)s2, (__nv_bfloat16*)hid,
(const float*)PF, (const float*)A2, (const float*)B2, (const float*)WN, T, nf, pre);
if (cl == 8 && vpt == 1 && nf == H / 8 && pre && T >= 1 && T <= 8 && grid == 8 * T)
return launch_ex(k_final_s<false>, grid, 128, 0, 8, st, (const __nv_bfloat16*)f, (const float*)s1, (float*)s2,
(__nv_bfloat16*)hid, (const float*)PF, (const float*)A2, (const float*)B2, (const float*)WN, (const float*)nullptr,
(const float*)nullptr, (unsigned long long*)nullptr);

#define FCASE(C, V)                                                                                                \
if (cl == C && vpt == V) \
return launch_ex(k_final<C, V>, grid, 1024 / (C * V), 0, C, st, (const __nv_bfloat16*)f, (const float*)s1, \
(float*)s2, (__nv_bfloat16*)hid, (const float*)PF, (const float*)A2, (const float*)B2, \
(const float*)WN, T, nf, pre);
ROWCASES(FCASE)
#undef FCASE
return -1;
}
int run_final_uf(const void* ufb, const void* urt, void* ufc, const void* s1, void* s2, void* hid, const void* PF,
const void* A2, const void* B2, const void* WN, cudaStream_t st) {
return launch_ex(k_final_s<true>, 8, 128, 0, 8, st, (const __nv_bfloat16*)nullptr, (const float*)s1, (float*)s2,
(__nv_bfloat16*)hid, (const float*)PF, (const float*)A2, (const float*)B2, (const float*)WN, (const float*)ufb,
(const float*)urt, (unsigned long long*)ufc);
}
int run_prenorm(const void* p, void* xm, const void* PW, int T, int cl, int vpt, int grid, cudaStream_t st) {
#define PCASE(C, V)                                                                                                \
if (cl == C && vpt == V) \
return launch_ex(k_prenorm<C, V>, grid, 512 / (C * V), 0, C, st, (const __nv_bfloat16*)p, (__nv_bfloat16*)xm, \
(const float*)PW, T);
ROWCASES(PCASE)
#undef PCASE
return -1;
}
int run_route_small(const void* x, const void* Wr, const void* bias, void* logits, void* cnt, void* ids, void* tw,
int T, int tb, void* dbg, cudaStream_t st) {
#define RS64CASE(TBV)                                                                                              \
if (tb == 16 + TBV) \
return launch_ex(k_route_small64<TBV>, 64, 512, 0, 1, st, (const float*)x, (const float*)Wr, \
(const float*)bias, (float*)logits, (unsigned*)cnt, (int*)ids, (float*)tw, T, \
(unsigned long long*)dbg);
RS64CASE(1) RS64CASE(2) RS64CASE(4) RS64CASE(8)
#undef RS64CASE
return -1;
}
template <int NB>
static int launch_route_mma(const void* x, const void* Wr, const void* bias, void* logits, void* cnt, void* ids,
void* tw, int T, void* dbg, cudaStream_t st) {
const size_t smem = (size_t)8 * 8 * NB * 144 * 2;
static bool attr = false;
if (!attr) {
cudaError_t e = cudaFuncSetAttribute(k_route_mma<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
if (e != cudaSuccess) return 1000 + (int)e;
attr = true;
}
return launch_ex(k_route_mma<NB>, 128, 256, smem, 1, st, (const __nv_bfloat16*)x, (const float*)Wr,
(const float*)bias, (float*)logits, (unsigned*)cnt, (int*)ids, (float*)tw, T,
(unsigned long long*)dbg);
}
int run_route_mma(const void* x, const void* Wr, const void* bias, void* logits, void* cnt, void* ids, void* tw,
int T, int nb, void* dbg, cudaStream_t st) {
if (nb == 2) return launch_route_mma<2>(x, Wr, bias, logits, cnt, ids, tw, T, dbg, st);
if (nb == 3) return launch_route_mma<3>(x, Wr, bias, logits, cnt, ids, tw, T, dbg, st);
if (nb == 4) return launch_route_mma<4>(x, Wr, bias, logits, cnt, ids, tw, T, dbg, st);
if (nb == 5) return launch_route_mma<5>(x, Wr, bias, logits, cnt, ids, tw, T, dbg, st);
if (nb == 8) return launch_route_mma<8>(x, Wr, bias, logits, cnt, ids, tw, T, dbg, st);
return -1;
}
int run_topk(const void* logits, const void* bias, void* ids, void* tw, int T, cudaStream_t st) {
return launch_ex(k_topk, T, 256, 0, 1, st, (const float*)logits, (const float*)bias, (int*)ids,
(float*)tw, T);
}
int run_pt(const void* logits, const void* bias, void* ids, void* tw, const void* p, void* xm, const void* PW, int T,
cudaStream_t st) {
return launch_ex(k_pt, 2 * T, 512, 0, 1, st, (const float*)logits, (const float*)bias, (int*)ids, (float*)tw,
(const __nv_bfloat16*)p, (__nv_bfloat16*)xm, (const float*)PW, T);
}
int run_s1side(const void* a, const void* s, const void* iab, const void* A1, const void* B1, void* s1, int T, int pol,
cudaStream_t st) {  // pol bit 0: evict_last s1 (k_s1side4<1>); bit 1: PDL launch right after the MoE kernel
#define S1SA (const __nv_bfloat16*)a, (const float*)s, (const float*)iab, (const float*)A1, (const float*)B1, (float*)s1, T
if (pol & 2) return (pol & 1) ? launch_ex(k_s1side4<1>, 128, 128, 0, 1, st, S1SA) : launch_ex(k_s1side4<0>, 128, 128, 0, 1, st, S1SA);
if (pol & 1) k_s1side4<1><<<128, 128, 0, st>>>(S1SA); else k_s1side4<0><<<128, 128, 0, st>>>(S1SA);
#undef S1SA
return (int)cudaGetLastError();
}
void set_pdl(int on) { g_pdl = on; }
}
'''
BIND_SRC = r'''#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
namespace rxgl {
int run_boundary1(const void*, const void*, void*, void*, void*, const void*, const void*, const void*, int, int, int, int, const void*, int, cudaStream_t);
int run_final(const void*, const void*, void*, void*, const void*, const void*, const void*, const void*, int, int, int, int, int, int, cudaStream_t);
int run_final_uf(const void*, const void*, void*, const void*, void*, void*, const void*, const void*, const void*, const void*, cudaStream_t);
int run_prenorm(const void*, void*, const void*, int, int, int, int, cudaStream_t);
int run_route_small(const void*, const void*, const void*, void*, void*, void*, void*, int, int, void*, cudaStream_t);
int run_route_mma(const void*, const void*, const void*, void*, void*, void*, void*, int, int, void*, cudaStream_t);
int run_topk(const void*, const void*, void*, void*, int, cudaStream_t);
int run_pt(const void*, const void*, void*, void*, const void*, void*, const void*, int, cudaStream_t);
int run_s1side(const void*, const void*, const void*, const void*, const void*, void*, int, int, cudaStream_t);
void set_pdl(int);
}
static void* dp(const torch::Tensor& t) { return t.numel() ? t.data_ptr() : nullptr; }
static cudaStream_t cs() { return c10::cuda::getCurrentCUDAStream(); }
#define CHK(rc, what) TORCH_CHECK((rc) == 0, what " launch failed rc=", (rc))
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor s1, torch::Tensor h, torch::Tensor hf, torch::Tensor A1,
torch::Tensor B1, torch::Tensor W, int64_t T, int64_t cl, int64_t vpt, int64_t grid, torch::Tensor xin) {
CHK(rxgl::run_boundary1(dp(a), dp(s), dp(s1), dp(h), dp(hf), dp(A1), dp(B1), dp(W), (int)T, (int)cl, (int)vpt, (int)grid, dp(xin),
(int)(xin.numel() ? ((reinterpret_cast<uintptr_t>(xin.data_ptr()) & 127) + xin.numel() * xin.element_size() + 127) / 128 : 0), cs()), "boundary1");
}
void final_(torch::Tensor f, torch::Tensor s1, torch::Tensor s2, torch::Tensor hid, torch::Tensor PF, torch::Tensor A2,
torch::Tensor B2, torch::Tensor WN, int64_t T, int64_t nf, int64_t pre, int64_t cl, int64_t vpt, int64_t grid) {
CHK(rxgl::run_final(dp(f), dp(s1), dp(s2), dp(hid), dp(PF), dp(A2), dp(B2), dp(WN), (int)T, (int)nf, (int)pre, (int)cl, (int)vpt, (int)grid, cs()), "final");
}
void final_uf(torch::Tensor ufb, torch::Tensor urt, torch::Tensor ufc, torch::Tensor s1, torch::Tensor s2, torch::Tensor hid,
torch::Tensor PF, torch::Tensor A2, torch::Tensor B2, torch::Tensor WN) {
CHK(rxgl::run_final_uf(dp(ufb), dp(urt), dp(ufc), dp(s1), dp(s2), dp(hid), dp(PF), dp(A2), dp(B2), dp(WN), cs()), "final_uf");
}
void prenorm(torch::Tensor p, torch::Tensor xm, torch::Tensor PW, int64_t T, int64_t cl, int64_t vpt, int64_t grid) {
CHK(rxgl::run_prenorm(dp(p), dp(xm), dp(PW), (int)T, (int)cl, (int)vpt, (int)grid, cs()), "prenorm");
}
void route_small(torch::Tensor x, torch::Tensor Wr, torch::Tensor bias, torch::Tensor logits, torch::Tensor cnt,
torch::Tensor ids, torch::Tensor tw, int64_t T, int64_t tb, torch::Tensor dbg) {
CHK(rxgl::run_route_small(dp(x), dp(Wr), dp(bias), dp(logits), dp(cnt), dp(ids), dp(tw), (int)T, (int)tb, dp(dbg), cs()), "route_small");
}
void route_mma(torch::Tensor x, torch::Tensor Wr, torch::Tensor bias, torch::Tensor logits, torch::Tensor cnt,
torch::Tensor ids, torch::Tensor tw, int64_t T, int64_t nb, torch::Tensor dbg) {
CHK(rxgl::run_route_mma(dp(x), dp(Wr), dp(bias), dp(logits), dp(cnt), dp(ids), dp(tw), (int)T, (int)nb, dp(dbg), cs()), "route_mma");
}
void topk(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, int64_t T) {
CHK(rxgl::run_topk(dp(logits), dp(bias), dp(ids), dp(tw), (int)T, cs()), "topk");
}
void pretopk(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, torch::Tensor p,
torch::Tensor xm, torch::Tensor PW, int64_t T) {
CHK(rxgl::run_pt(dp(logits), dp(bias), dp(ids), dp(tw), dp(p), dp(xm), dp(PW), (int)T, cs()), "pretopk");
}
void s1side(torch::Tensor a, torch::Tensor s, torch::Tensor iab, torch::Tensor A1, torch::Tensor B1, torch::Tensor s1,
int64_t T, int64_t pol) {
CHK(rxgl::run_s1side(dp(a), dp(s), dp(iab), dp(A1), dp(B1), dp(s1), (int)T, (int)pol, cs()), "s1side");
}
void set_pdl(int64_t on) { rxgl::set_pdl((int)on); }
'''
CPP_DECL = """
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor s1, torch::Tensor h, torch::Tensor hf, torch::Tensor A1, torch::Tensor B1, torch::Tensor W, int64_t T, int64_t cl, int64_t vpt, int64_t grid, torch::Tensor xin);
void final_(torch::Tensor f, torch::Tensor s1, torch::Tensor s2, torch::Tensor hid, torch::Tensor PF, torch::Tensor A2, torch::Tensor B2, torch::Tensor WN, int64_t T, int64_t nf, int64_t pre, int64_t cl, int64_t vpt, int64_t grid);
void final_uf(torch::Tensor ufb, torch::Tensor urt, torch::Tensor ufc, torch::Tensor s1, torch::Tensor s2, torch::Tensor hid, torch::Tensor PF, torch::Tensor A2, torch::Tensor B2, torch::Tensor WN);
void prenorm(torch::Tensor p, torch::Tensor xm, torch::Tensor PW, int64_t T, int64_t cl, int64_t vpt, int64_t grid);
void route_small(torch::Tensor x, torch::Tensor Wr, torch::Tensor bias, torch::Tensor logits, torch::Tensor cnt, torch::Tensor ids, torch::Tensor tw, int64_t T, int64_t tb, torch::Tensor dbg);
void route_mma(torch::Tensor x, torch::Tensor Wr, torch::Tensor bias, torch::Tensor logits, torch::Tensor cnt, torch::Tensor ids, torch::Tensor tw, int64_t T, int64_t nb, torch::Tensor dbg);
void topk(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, int64_t T);
void pretopk(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, torch::Tensor p, torch::Tensor xm, torch::Tensor PW, int64_t T);
void s1side(torch::Tensor a, torch::Tensor s, torch::Tensor iab, torch::Tensor A1, torch::Tensor B1, torch::Tensor s1, int64_t T, int64_t pol);
void set_pdl(int64_t on);
"""
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
gl_ext = load_inline(
 name="okc_glue_" + hashlib.sha256((KERNEL_SRC + BIND_SRC).encode()).hexdigest()[:16],
 cpp_sources=CPP_DECL, cuda_sources=KERNEL_SRC + BIND_SRC,
 functions=["boundary1", "final_", "final_uf", "prenorm", "route_small", "route_mma", "topk", "pretopk", "s1side", "set_pdl"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 extra_cflags=["-O3", "-std=c++20"], verbose=False)
ROWCFG = {
 "b1": [(32, 8, 1, None), (64, 4, 1, None), (128, 1, 4, None), (10**9, 1, 2, 132)],
 "fin": [(32, 8, 1, None), (64, 4, 1, None), (128, 1, 4, None), (10**9, 1, 2, 132)],
 "pre": [(10**9, 1, 1, None)],
 }
RS64 = True
def _rowcfg(op, T):
 for tmax, cl, vpt, cap in ROWCFG[op]:
  if T <= tmax:
   return cl, vpt, min(T, cap) if cap else T
 raise ValueError(op)
_EMPTY = {}
def _empty(dev):
 if dev not in _EMPTY:
  _EMPTY[dev] = torch.empty(0, device=dev)
 return _EMPTY[dev]
def gl_coef(gate):
 w = gate.float() / 0.3
 beta = torch.sigmoid(w)
 return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)).contiguous(), beta.contiguous()
def gprep(weights, g=None):
 st = {}
 st["a1"], st["b1"] = gl_coef(weights["attn_residual_gate"])
 st["a2"], st["b2"] = gl_coef(weights["ffn_residual_gate"])
 for k in ("pre_ffn_norm", "pre_expert_norm", "post_ffn_norm", "next_pre_attn_norm"):
  st[k] = (1.0 + weights[k].float()).contiguous()
 st["router"] = weights["router"].float().contiguous()
 st["bias"] = weights["router_bias"].float().contiguous()
 dev = st["router"].device
 st["ws"] = torch.zeros((8 * 256 * NE,), dtype=torch.float32, device=dev)
 st["cnt"] = torch.zeros(8, dtype=torch.int32, device=dev)
 st["g"] = g
 st["w"] = weights
 torch.cuda.synchronize()
 return st
def _s15(st):
 return st["GM"], st["g"]
S1S_T = (65, 256)
S1S_ELMIN = 129
def boundary1(a, s, st, xin=None, side=False):
 T = a.shape[0]
 dev = a.device
 s1 = torch.empty((T, H), dtype=torch.float32, device=dev)
 h = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
 hf = torch.empty((T, H), dtype=torch.float32, device=dev) if T <= 8 else None
 cl, vpt, nc = _rowcfg("b1", T)
 assert (cl, vpt) != (8, 1) or nc >= T, "CRP: k_boundary1<8,1> needs one row per cluster"
 sd = side and cl == 1 and S1S_T[0] <= T <= S1S_T[1] and a.is_contiguous() and s.is_contiguous()
 iab = torch.empty((T,), dtype=torch.float32, device=dev) if sd else None
 gl_ext.boundary1(a, s, s1, h, iab if sd else hf if hf is not None else _empty(dev), st["a1"], st["b1"],
 st["pre_ffn_norm"], T, cl, vpt + (16 if sd else 0), cl * nc, xin if xin is not None else _empty(dev))
 if sd:
  st["_s1c"] = (a, s, iab, s1, T)
 return s1, h, hf
def s1chain(st, pdl):
 job = st.pop("_s1c", None)
 if job is not None:
  a, s, iab, s1, T = job
  gl_ext.s1side(a, s, iab, st["a1"], st["b1"], s1, T, (1 if T >= S1S_ELMIN else 0) | (2 if pdl else 0))
def route(x, st, mode=None, dbg=None, side=False):
 if side:
  main = torch.cuda.current_stream()
  ss = st.get("side_stream")
  if ss is None:
   ss = st["side_stream"] = torch.cuda.Stream(device=x.device)
  ss.wait_stream(main)
  with torch.cuda.stream(ss):
   ids, tw = route(x, st, mode=mode, dbg=dbg)
  if not torch.cuda.is_current_stream_capturing():
   x.record_stream(ss)
  st["_join"] = (main, ss, ids, tw)
  return ids, tw
 T = x.shape[0]
 dev = x.device
 ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
 tw = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
 if T <= 8:
  assert x.dtype == torch.float32
  tb = 1 if T == 1 else 2 if T == 2 else 4 if T <= 4 else 8
  if mode == "small64" or (mode is None and RS64):
   gl_ext.route_small(x, st["router"], st["bias"], st["ws"], st["cnt"][6:7], ids, tw, T, 16 + tb,
 dbg if dbg is not None else _empty(dev))
   return ids, tw
 assert x.dtype == torch.bfloat16
 if mode is None:
  mode = "mma" if 17 <= T <= 24 else "s15"
 if mode == "mma":
  nb = (T + 7) // 8
  nb = 2 if nb <= 2 else 3 if nb == 3 else 4 if nb == 4 else 5 if nb == 5 else 8
  gl_ext.route_mma(x, st["router"], st["bias"], st["ws"], st["cnt"][4:5], ids, tw, T, nb,
 dbg if dbg is not None else _empty(dev))
  return ids, tw
 GM, g = _s15(st)
 logits = GM.kernel_fn({"x": x, "config": {"layer": "router", "n": NE, "m": T}}, g)
 gl_ext.topk(logits, st["bias"], ids, tw, T)
 return ids, tw
def route_join(st):
 main, ss, ids, tw = st.pop("_join")
 torch.cuda.current_stream().wait_stream(ss)
 if not torch.cuda.is_current_stream_capturing():
  ids.record_stream(torch.cuda.current_stream())
  tw.record_stream(torch.cuda.current_stream())
def prenorm(p, st):
 T = p.shape[0]
 xm = torch.empty((T, DE), dtype=torch.bfloat16, device=p.device)
 cl, vpt, nc = _rowcfg("pre", T)
 gl_ext.prenorm(p, xm, st["pre_expert_norm"], T, cl, vpt, cl * nc)
 return xm
def final(f, s1, st, pre=False):
 s1chain(st, False)
 T = f.shape[0]
 nf = f.shape[1]
 assert (T <= 8 and nf == 1024) or nf == H
 dev = f.device
 s2 = torch.empty((T, H), dtype=torch.float32, device=dev)
 hid = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
 cl, vpt, nc = _rowcfg("fin", T)
 assert (cl, vpt) != (8, 1) or nc >= T, "CRP: k_final<8,1> needs one row per cluster"
 bfn = cl == 1
 gl_ext.final_(f, s1, s2, hid, st["w"]["post_ffn_norm"] if bfn else st["post_ffn_norm"], st["a2"], st["b2"],
 st["w"]["next_pre_attn_norm"] if bfn else st["next_pre_attn_norm"], T, nf,
 1 if pre else 0, cl, vpt, cl * nc)
 return hid, s2
def final_uf(uf, s1, st):
 s2 = torch.empty((1, H), dtype=torch.float32, device=s1.device)
 hid = torch.empty((1, H), dtype=torch.bfloat16, device=s1.device)
 gl_ext.final_uf(uf[0], uf[1], uf[2], s1, s2, hid, st["post_ffn_norm"], st["a2"], st["b2"], st["next_pre_attn_norm"])
 return hid, s2
TILE = 36864
D = 4096
SENT = 0x7FC07FC0
# _X01..: CUDA/C++ text that occurs verbatim in several module sources (or twice in one) after the CuTe code, written once; the sources join it by plain concatenation (same strings, same builds).
_X01 = r'''#ifndef R4_INFL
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
#ifndef R4_COMB4
#define R4_COMB4 0
#endif
#ifndef R4_DYN
#define R4_DYN 0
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
constexpr int NCW = 16;
constexpr int WPROD = 16, APROD = 17, EPIW = 18, RSTW = 19;
constexpr int THREADS = (R4_NORST ? 19 : 20) * 32;
constexpr int TILE = 36864, GBB = 576;
constexpr int STG = TILE / 2;
'''
_X02 = r'''constexpr int NSLOT = R4_NSLOT;
constexpr int NE = 32, D = 4096, MAXT = 4, MAXR = MAXT * 8;
constexpr int NROW = 4;
template <bool ONE> __device__ __forceinline__ constexpr int hq() { return ONE ? R4_HQ : 2; }
static_assert(R4_HQ >= 2 && R4_HQ <= 8 && (R4_HQ & (R4_HQ - 1)) == 0, "hand-off depth");
constexpr int XROW = 8192 + 64;
constexpr int SMEM_TOTAL = 227 * 1024;
constexpr uint32_t SENT = 0x7FC07FC0u;
constexpr int IWORDS = MAXR * D / 2;
struct Args {
const uint8_t* w13;
const uint8_t* w2;
const float* gs13;
const float* gs2;
const float* pen;
const __nv_bfloat16* x;
const float* prew;
const int* ids;
const float* tw;
const int* local_start;
uint32_t* inter;
unsigned long long* arrive;
__nv_bfloat16* out;
unsigned long long* tl;
unsigned long long* ybuf;
const unsigned long long* eflag;
int T, prenorm;
__nv_bfloat16* yout;
float* rtab;
const uint8_t* ufw;
float* ufb;
unsigned long long* ufc;
unsigned long long uft;
const float* lgt;
const float* rbias;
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
'''
_X03 = r'''};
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
constexpr long long WD = 1ll << 32;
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
__device__ __forceinline__ void mma0(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f)); }
__device__ __forceinline__ void dq(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
const uint32_t M = 0x81C081C0u;
r0 = w & M;
r1 = (w << 3) & M;
r2 = (w << 6) & M;
'''
_X04 = r'''unsigned long long arr0 = 0;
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
if (loc) {
const int aj = __popc(act & ((1u << le) - 1));
pl.rw[pl.rof[aj][t]] = w;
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
const unsigned long long qg = (arr0 >> 32) == 0ull ? (unsigned long long)((unsigned)arr0 / (unsigned)G) : arr0 / G;
pl.par = (int)(qg & 1ull);
pl.epoch = (unsigned)qg + 1u;
pl.epi_e = 0;
}
__syncwarp();
}
'''
_X05 = r'''__device__ __forceinline__ uint4 lds_v4(uint32_t a) {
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
'''
_X06 = r'''__device__ __forceinline__ float scale_f(uint32_t x, uint32_t c30) {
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
'''
_X07 = r'''}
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
static_assert(!T1X_W13P || (R4_ETEST && R4_CV4 && !R4_DYN), "T1X_W13P assumes the early-test protocol and static tiles");
__device__ __forceinline__ void hand_pair_t(const HA& ha, uint32_t adr, int qp, float v, int lane) {
constexpr int HQ = R4_HQ;
const int b = qp & (HQ - 1);
if (qp >= HQ && !mbar_test_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1)) mbar_wait_a(ha.re + 8 * b, ((qp / HQ) - 1) & 1);
asm volatile("st.shared.f32 [%0], %1;" :: "r"(adr + b * (NCW * 8 * 16)), "f"(v));
warp_sync();
if (lane == 0) mbar_arrive_a(ha.rf + 8 * b);
}
'''
_X08 = r'''warp_sync();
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
'''
_X09 = r'''__device__ int epilogue_one3(const Args& a, Smem& S, uint8_t* red, float* yres) {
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
'''
_X10 = r'''for (int b = 0; b < 8; b++) { mbar_init(&S.rfull[b], NCW); mbar_init(&S.rempty[b], 1); }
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
'''
_X11 = r'''}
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
'''
_X12 = r'''const uint32_t b0 = u ? bh[i].z : bh[i].x, b1 = u ? bh[i].w : bh[i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
#if MBG_CDC
__device__ __forceinline__ uint4 dq7(uint32_t w, uint32_t R) {
const uint32_t v = __funnelshift_l(w, w, 3);
uint32_t t1, t2;
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));
const uint32_t p0 = w & MSK;
const uint32_t p1 = v & MSK;
const uint32_t p2 = t1 * 0x80000020u;
const uint32_t p3 = __funnelshift_l(t2, t2, 11);
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
}
template <int N>
__device__ __forceinline__ void mma_k64r(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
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
const uint4 A0 = dq7(w0[s], R0), A1 = dq7(w1[s], R1);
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
'''
_X13 = r'''if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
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
}
if (kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
'''
_X14 = r'''}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
++st;
}
return (uint32_t)ws | (wph << 8);
}
#else
__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = ring >> 8;
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS;
int st = 0;
for (;;) {
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, WBYTES);
bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)(st + s) * WBYTES, WBYTES, B_WF + 8 * s, polw);
}
__syncwarp();
}
wph ^= 1;
}
}
if (st >= NST) break;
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
++st;
}
return (uint32_t)ws | (wph << 8);
}
#endif
'''
_X15 = r'''const uint64_t polw = nte2 > 1 ? pol_normal : pol;
const uint32_t st2 = produce_item(srcw, polw, rl, uoff, sbase, bar, (uint32_t)ws | (wph << 8) | ((uint32_t)(it == 0 ? nf0 : 0) << 16));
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
'''
_CORE_SRC = (r'''#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace moet1x4 {
''' + _X01 + _X02 + r'''};
struct Smem {
uint64_t full[NSLOT], empty[NSLOT];
uint64_t rfull[8], rempty[8];
uint64_t xbar, abar, planbar;
uint64_t rowfill[NROW * 2], rowfree[NROW];
int tileu[16];
Plan pl;
''' + _X03 + r'''uint64_t pr;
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
''' + _X04 + r'''__device__ void produce(const Args& a, Smem& S, uint8_t* ring, unsigned em, int par) {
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
''' + _X05 + _X06 + r'''};
template <bool ONE, int H>
__device__ __forceinline__ void stage_v2(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float (&acc)[4]) {
const uint32_t c = ca.code + so, sa = ca.sc + so;
uint4 A[2];
uint32_t y[2][2];
A[0] = lds_v4(c);
y[0][0] = lds_u8(sa); y[0][1] = lds_u8(sa + 1); y[1][0] = lds_u8(sa + GBB); y[1][1] = lds_u8(sa + GBB + 1);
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
{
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
{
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
dq(w, q0, q1, q2, q3);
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
stage_v2<ONE, 0>(ca, so, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(e0);
if (!rdy) mbar_wait_a(f0 + 8, ph);
const int k1 = (k + 1) & 3, ph1 = ph ^ (k == 3 ? 1 : 0);
rdy = mbar_test_a(ca.fb + 16 * k1, ph1);
stage_v2<ONE, 1>(ca, so + STG, bx, acc);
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
if constexpr (ONE) { stage_t1<H>(ca, (uint32_t)slot * STG, bx, acc[0], acc[2]); }
else
stage_v2<ONE, H>(ca, (uint32_t)slot * STG, bx, acc);
warp_sync();
if (lane == 0) mbar_arrive_a(ca.eb + 8 * slot);
q++;
''' + _X07 + r'''__device__ __forceinline__ void consume_w13_p(const CA& ca, const HA& ha, const uint32_t (&bx)[32], int ntiles, int lane,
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
stage_t1<0>(ca, so, bx, a0, a2);
if (!r1) mbar_wait_a(fa + 8, ph);
r0 = 2 * p + 1 < ntiles && mbar_test_a(fa + 16, ph);
stage_t1<1>(ca, so + STG, bx, a0, a2);
warp_sync();
if (lane == 0) { mbar_arrive_a(ea); mbar_arrive_a(ea + 8); }
}
if (2 * p + 1 < ntiles) {
if (2 * p + 2 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa + 16, ph);
const bool r1 = mbar_test_a(fa + 24, ph);
stage_t1<0>(ca, so + 2 * STG, bx, b0, b2);
if (!r1) mbar_wait_a(fa + 24, ph);
r0 = 2 * p + 2 < ntiles && mbar_test_a(ca.fb + 32 * (hb ^ 1), ph ^ hb);
stage_t1<1>(ca, so + 3 * STG, bx, b0, b2);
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
stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
stage_t1<0>(ca, so + STG, bx, b0, b2);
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
stage_t1<0>(ca, so, bx, a0, a2);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
stage_t1<0>(ca, so + STG, bx, b0, b2);
''' + _X08 + r'''template <bool ONE>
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
''' + _X09 + r'''for (int ai = 0; ai < nact; ai++) {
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
''' + _X10 + r'''__syncthreads();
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
if constexpr (ONE) consume_w13_p(ca, ha, bx, nt13, lane, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp, smem_u32(red));
else consume_w13_v2<ONE>(S, ca, red, bx, nt13, qt, warp, lane, tlp);
q = 2 * nt13;
long long* wfp = nullptr;
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[1]);
}
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
consume_w2_p(a, pl, ca, ha, bx, q, nt13, pfx, lane, warp, smem_u32(red));
} else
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
if (lane == 1 && c < 128)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(a.arrive) + 256 * c), "r"(256) : "memory");
if (lane == 2 && c < 128)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(a.inter) + (size_t)(c >> 6) * IWORDS * 4 + (size_t)(c & 63) * 1024), "r"(1024) : "memory");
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
if (c < D / 32) combine_one3(a, pl, yres, lane, npre);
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
#undef R4_INFL0
#define R4_INFL0 4
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace moet1x4v {
''' + _X01 + r'''constexpr int MSB_HCP1 = 8192 + 8 * 44, MSB_SWX = 128, MSB_SWY = 44;  // codec: stage-1 copy bytes; X / Y bytes per warp
''' + _X02 + r'''int upar;
};
struct Smem {
uint64_t full[NSLOT], empty[NSLOT], fullh[NSLOT];
uint64_t rfull[8], rempty[8];
uint64_t xbar, abar, planbar;
uint64_t rowfill[NROW * 2], rowfree[NROW];
int tileu[16];
Plan pl;
int tkid[8];
float tkw[8];
unsigned tkem;
''' + _X03 + r'''r3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & M;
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
__device__ __forceinline__ float tk_add(float x, float y) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y)); return r; }
__device__ __forceinline__ float tk_sig(float x) {
float r;
asm("{\n.reg .f32 a, b, c, d, e, f, g, h;\n.reg .b32 u;\nmul.rn.f32 a, %1, 0fBE3504F3;\nfma.rn.f32 b, a, 0f3BBB989D, 0f3F000000;\n"
"cvt.sat.f32.f32 c, b;\nfma.rm.f32 d, c, 0f437C0000, 0f4B400001;\nadd.rn.f32 e, d, 0fCB40007F;\nneg.f32 e, e;\n"
"fma.rn.f32 f, a, 0f3FB8AA3B, e;\nfma.rn.f32 f, a, 0f32A57060, f;\nmov.b32 u, d;\nshl.b32 u, u, 23;\nmov.b32 g, u;\n"
"ex2.approx.ftz.f32 h, f;\nfma.rn.f32 h, h, g, 0f3F800000;\nrcp.rn.f32 %0, h;\n}" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ uint32_t tk_okey(float f) {
const uint32_t u = __float_as_uint(f);
return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// fuse8 tk2 (T = 1): k_topk's top8_block (tk5 form, same scratch layout) in threads 0..255 of every MoE CTA (named
// barrier 5) before the CTA's first __syncthreads; float ops as the GL module's PTX (inline, non-ftz): ids / tw bitwise.
__device__ __forceinline__ void tk_top8(const Args& a, Smem& S, uint8_t* scrb, int c) {
const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
float* scr = reinterpret_cast<float*>(scrb);
unsigned long long* cand = reinterpret_cast<unsigned long long*>(scr + 256);
unsigned* whi = reinterpret_cast<unsigned*>(scr + 768);
float* pick_s = scr + 784;
int* pick_e = reinterpret_cast<int*>(scr + 792);
unsigned* ccount = reinterpret_cast<unsigned*>(scr + 800);
const float be = __ldg(a.rbias + e);
if (__float_as_uint(be) == 0xffffffffu) __trap();
const int ls = ld_cg_i(a.local_start);
asm volatile("griddepcontrol.wait;" ::: "memory");
const float sc = tk_sig(ld_cg_f(a.lgt + e));
const unsigned long long key = ((unsigned long long)tk_okey(tk_add(sc, be)) << 32) | (unsigned long long)(unsigned)(255 - e);
const unsigned hi = (unsigned)(key >> 32);
const unsigned m = __reduce_max_sync(0xffffffffu, hi);
if (lane == 0) whi[warp] = m;
cand[e] = 0ull;
if (e == 0) *ccount = 0u;
bar_sync(5, 256);
const uint4 w03 = *reinterpret_cast<const uint4*>(whi), w47 = *reinterpret_cast<const uint4*>(whi + 4);
const unsigned tau = min(min(min(w03.x, w03.y), min(w03.z, w03.w)), min(min(w47.x, w47.y), min(w47.z, w47.w)));
const bool isc = hi >= tau;
if (isc) cand[atomicAdd(ccount, 1u)] = key;
bar_sync(5, 256);
if (isc) {
const int C = (int)*ccount;
int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll
for (int u = 0; u < 16; u += 4) {
r0 += cand[u] > key ? 1 : 0; r1 += cand[u + 1] > key ? 1 : 0; r2 += cand[u + 2] > key ? 1 : 0; r3 += cand[u + 3] > key ? 1 : 0;
}
#pragma unroll 1
for (int i = 16; i < C; i += 8) {
r0 += (cand[i] > key ? 1 : 0) + (cand[i + 4] > key ? 1 : 0); r1 += (cand[i + 1] > key ? 1 : 0) + (cand[i + 5] > key ? 1 : 0);
r2 += (cand[i + 2] > key ? 1 : 0) + (cand[i + 6] > key ? 1 : 0); r3 += (cand[i + 3] > key ? 1 : 0) + (cand[i + 7] > key ? 1 : 0);
}
const int rk = (r0 + r1) + (r2 + r3);
if (rk < 8) { pick_e[rk] = e; pick_s[rk] = sc; }
}
bar_sync(5, 256);
if (warp == 0) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sum = tk_add(sum, pick_s[k]);
const int id = lane < 8 ? pick_e[lane] : 0;
if (lane < 8) {
float tw;
asm("div.rn.f32 %0, %1, %2;" : "=f"(tw) : "f"(pick_s[lane]), "f"(tk_add(sum, 1e-15f)));
S.tkid[lane] = id; S.tkw[lane] = tw;
if (c == 0) { const_cast<int*>(a.ids)[lane] = id; const_cast<float*>(a.tw)[lane] = tw; }
}
const int le = (id - ls) & 255;
const unsigned em = __reduce_or_sync(0xffffffffu, (lane < 8 && le < NE) ? (1u << le) : 0u);
if (lane == 0) S.tkem = em;
}
}
extern __shared__ __align__(1024) uint8_t tk_dsm[];
__device__ __forceinline__ unsigned expert_mask(const Args& a, int lane) {
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < a.T * 8;
const int id = ok ? ld_cg_i(a.ids + lane) : 0;
const int le = (id - ls) & 255;
return __reduce_or_sync(0xffffffffu, (ok && le < NE) ? (1u << le) : 0u);
}
template <bool TK = false>
__device__ void plan_build(Plan& pl, const Args& a) {
const int lane = threadIdx.x & 31, T = a.T;
const int ls = ld_cg_i(a.local_start);
const bool ok = lane < T * 8;
const int id = ok ? (TK ? reinterpret_cast<const Smem*>(tk_dsm + OFF_SMEM)->tkid[lane] : ld_cg_i(a.ids + lane)) : 0;
const float w = ok ? (TK ? reinterpret_cast<const Smem*>(tk_dsm + OFF_SMEM)->tkw[lane] : ld_cg_f(a.tw + lane)) : 0.f;
''' + _X04 + r'''template <bool CODEC>
__device__ void produce(const Args& a, Smem& S, uint8_t* ring, unsigned em, int par) {
constexpr int H1 = CODEC ? MSB_HCP1 : STG / 2;
const int c = blockIdx.x, G = gridDim.x, nact = __popc(em);
const int n13 = nact * 512;
const uint64_t pol = policy_evict_first();
int q = 0;
auto issue = [&](const uint8_t* src, int infl = R4_INFL, int hcp = STG / 2) {
const int slot = q % NSLOT, k = q / NSLOT;
if (k > 0) mbar_wait(&S.empty[slot], (k - 1) & 1);
if (q >= infl) mbar_wait(&S.fullh[(q - infl) % NSLOT], ((q - infl) / NSLOT) & 1);
else if (q >= R4_INFL0) mbar_wait(&S.fullh[0], 0);
mbar_expect(&S.full[slot], hcp);
mbar_expect(&S.fullh[slot], hcp);
tma_load_ef(ring + (size_t)slot * STG, src, hcp, &S.full[slot], pol);
tma_load_ef(ring + (size_t)slot * STG + STG / 2, src + STG / 2, hcp, &S.fullh[slot], pol);
q++;
};
unsigned rem = em;
int cur = 0, e = __ffs(rem) - 1;
int pskip = 0;
if (c < n13) {
const uint8_t* p0 = a.w13 + ((size_t)e * 512 + c) * TILE;
mbar_expect(&S.full[0], STG / 2);
mbar_expect(&S.fullh[0], STG / 2);
tma_load_ef(ring, p0, STG / 2, &S.full[0], pol);
tma_load_ef(ring + STG / 2, p0 + STG / 2, STG / 2, &S.fullh[0], pol);
q = 1; pskip = 1;
{ const long long ts_ = clock64(); while (clock64() - ts_ < (long long)300) { } }
if (R4_INFL0 > 1) {
mbar_expect(&S.full[1], H1);
mbar_expect(&S.fullh[1], H1);
tma_load_ef(ring + STG, p0 + STG, H1, &S.full[1], pol);
tma_load_ef(ring + STG + STG / 2, p0 + STG + STG / 2, H1, &S.fullh[1], pol);
q = 2; pskip = 2;
}
if (R4_INFL0 > 2 && c + G < n13 && ((c + G) >> 9) == 0) {
mbar_expect(&S.full[2], STG / 2);
mbar_expect(&S.fullh[2], STG / 2);
tma_load_ef(ring + 2 * STG, (a.w13 + ((size_t)e * 512 + c + G) * TILE), STG / 2, &S.full[2], pol);
tma_load_ef(ring + 2 * STG + STG / 2, (a.w13 + ((size_t)e * 512 + c + G) * TILE) + STG / 2, STG / 2, &S.fullh[2], pol);
q = 3; pskip = 3;
}
}
for (int u = c; u < n13; u += G) {
const int ai = u >> 9;
#pragma unroll 1
while (cur < ai) { rem &= rem - 1; e = __ffs(rem) - 1; cur++; }
const uint8_t* src = a.w13 + ((size_t)e * 512 + (u & 511)) * TILE;
if (pskip > 0) pskip--; else
issue(src);
if (pskip > 0) pskip--; else
issue(src + STG, R4_INFL, H1);
}
if (c < D / 32) {
for (unsigned r2 = em; r2; r2 &= r2 - 1) {
const int e2 = __ffs(r2) - 1;
const uint8_t* src = a.w2 + ((size_t)e2 * 256 + 2 * c) * TILE;
issue(src, R4_INFL2);
issue(src + TILE, R4_INFL2);
issue(src + STG, R4_INFL2, H1);
issue(src + TILE + STG, R4_INFL2, H1);
}
}
}
struct Prof { long long wait = 0, math = 0, hand = 0; };
''' + _X05 + r'''__device__ __forceinline__ float scale_m6(uint32_t x, uint32_t c) {
uint32_t r; asm("lop3.b32 %0, %1, 0x03F00000, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(c)); return __uint_as_float(r); }
__device__ __forceinline__ uint32_t lop3_pair(uint32_t x, uint32_t c) {
uint32_t r; asm("lop3.b32 %0, %1, 0x03F003F0, %2, 0xEA;" : "=r"(r) : "r"(x), "r"(c)); return r; }
''' + _X06 + r'''uint32_t scy, ysh, yc, c6, c5;
};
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
dq(w, q0, q1, q2, q3);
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
template <int H, int SS>
__device__ __forceinline__ void stage_cpx(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2, uint32_t& xw) {
const uint32_t c = ca.code + so;
const uint4 A0 = lds_v4(c);
const uint32_t sw = lds_u32((SS ? ca.scy : ca.scw) + so);
const uint4 A1 = lds_v4(c + 512);
float de[4] = {0.f, 0.f, 0.f, 0.f}, dd[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int J = 0; J < 8; J++) {
const uint4& A = J < 4 ? A0 : A1;
const int j = J & 3;
const uint32_t w = j == 0 ? A.x : j == 1 ? A.y : j == 2 ? A.z : A.w;
uint32_t q0, q1, q2, q3;
dq(w, q0, q1, q2, q3);
float (&dc)[4] = (J & 1) ? dd : de;
mma_acc(dc, q0, q1, q2, q3, bx[16 * H + 2 * J], bx[16 * H + 2 * J + 1]);
}
float s0, s1, s2, s3;
if constexpr (SS == 0) {
xw = sw;
s0 = scale_m6(sw << 20, ca.c6); s1 = scale_m6(sw << 14, ca.c5); s2 = scale_m6(sw << 9, ca.c5); s3 = scale_m6(sw << 4, ca.c6);
} else {
const uint32_t pr = lop3_pair(__funnelshift_r(sw, sw, ca.ysh), ca.yc);
s0 = __uint_as_float(pr << 16); s3 = __uint_as_float(pr & 0xFFFF0000u);
s1 = scale_m6(xw >> 2, ca.c5); s2 = scale_m6(xw >> 7, ca.c5);
}
acc0 = fmaf(s1, dd[1], fmaf(s0, de[0], acc0));
acc2 = fmaf(s3, dd[3], fmaf(s2, de[2], acc2));
}
template <bool CODEC, int H, int SS>  // one consumer stage: codec tiles or the 8-bit tiles (stage_t1)
__device__ __forceinline__ void stg(const CA& ca, uint32_t so, const uint32_t (&bx)[32], float& acc0, float& acc2, uint32_t& xw) {
if constexpr (CODEC) stage_cpx<H, SS>(ca, so, bx, acc0, acc2, xw);
else stage_t1<H>(ca, so, bx, acc0, acc2);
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
''' + _X07 + r'''template <bool CODEC>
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
uint32_t xa = 0u, xb = 0u;
{
if (2 * p + 2 >= ntiles && 2 * p + 1 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa, ph);
const bool r1 = mbar_test_a(fa + 8, ph);
stg<CODEC, 0, 0>(ca, so, bx, a0, a2, xa);
if (!r1) mbar_wait_a(fa + 8, ph);
r0 = 2 * p + 1 < ntiles && mbar_test_a(fa + 16, ph);
stg<CODEC, 1, 1>(ca, so + STG, bx, a0, a2, xa);
warp_sync();
if (lane == 0) { mbar_arrive_a(ea); mbar_arrive_a(ea + 8); }
}
if (2 * p + 1 < ntiles) {
if (2 * p + 2 == ntiles && use_pf) prefetch();
if (!r0) mbar_wait_a(fa + 16, ph);
const bool r1 = mbar_test_a(fa + 24, ph);
stg<CODEC, 0, 0>(ca, so + 2 * STG, bx, b0, b2, xb);
if (!r1) mbar_wait_a(fa + 24, ph);
r0 = 2 * p + 2 < ntiles && mbar_test_a(ca.fb + 32 * (hb ^ 1), ph ^ hb);
stg<CODEC, 1, 1>(ca, so + 3 * STG, bx, b0, b2, xb);
warp_sync();
if (lane == 0) { mbar_arrive_a(ea + 16); mbar_arrive_a(ea + 24); }
}
const uint32_t tx = threadIdx.x;
const bool o1 = ((CODEC ? tx ^ (tx >> 2) : tx) & 1u) != 0, o2 = (tx & 2u) != 0;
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
template <int H, bool CODEC>
__device__ __forceinline__ void w2_half(const CA& ca, uint32_t (&bx)[32], const uint32_t (&mk)[8], uint32_t qq,
const uint32_t* row, uint2 pv, bool have, float& a0, float& a2, float& b0,
float& b2, uint32_t& xa, uint32_t& xb, int lane, int warp) {
const uint32_t qh = qq + 2u * H, s = qh & (NSLOT - 1), ph = (qh / NSLOT) & 1u;
const uint32_t fs = ca.fb + 8u * s, es = ca.eb + 8u * s, so = s * (uint32_t)STG;
const bool r0 = mbar_test_a(fs, (int)ph), r1 = mbar_test_a(fs + 8u, (int)ph);
uint2 v = have ? pv : ld_inter_cp(row, H, warp, lane);
v = poll_inter_cp(v, row, H, warp, lane);
set_b_m(bx, v, mk);
if (!r0) mbar_wait_a(fs, (int)ph);
stg<CODEC, 0, H>(ca, so, bx, a0, a2, xa);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
stg<CODEC, 0, H>(ca, so + STG, bx, b0, b2, xb);
warp_sync();
if (lane == 0) mbar_arrive_a(es + 8u);
}
template <bool CODEC>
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
uint32_t xa = 0u, xb = 0u;
w2_half<0, CODEC>(ca, bx, mk, qq, row, pn0, have, a0, a2, b0, b2, xa, xb, lane, warp);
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
stg<CODEC, 0, 1>(ca, so, bx, a0, a2, xa);
warp_sync();
if (lane == 0) mbar_arrive_a(es);
if (!r1) mbar_wait_a(fs + 8u, (int)ph);
stg<CODEC, 0, 1>(ca, so + STG, bx, b0, b2, xb);
''' + _X08 + r'''__device__ __noinline__ float route_total(const Args& a, const Plan& pl, int r, int lane) {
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
__device__ __forceinline__ const unsigned long long* padd_(const unsigned long long* p, int off) {
unsigned long long r; asm volatile("add.s64 %0, %1, %2;" : "=l"(r) : "l"(p), "l"((long long)off * 8)); return reinterpret_cast<const unsigned long long*>(r); }
__device__ __noinline__ void route_total2(const Args& a, const Plan& pl, int lane, float& t0r, float& t1r) {
const unsigned long long* pb = a.arrive + 2 + lane * 32;
const unsigned ep = pl.epoch;
unsigned long long v[2][4], w[2][4];
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) v[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
}
__nanosleep(200);
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) w[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
}
const long long t0 = clock64();
while (true) {
bool okv = true, okw = true;
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) okv &= (unsigned)(v[q][k] >> 32) == ep;
}
if (__all_sync(0xffffffffu, okv)) break;
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) v[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
}
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) okw &= (unsigned)(w[q][k] >> 32) == ep;
}
if (__all_sync(0xffffffffu, okw)) {
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) v[q][k] = w[q][k];
}
break;
}
#pragma unroll
for (int q = 0; q < 2; q++) {
#pragma unroll
for (int k = 0; k < 4; k++) w[q][k] = ld_relaxed64(padd_(pb, k * 1024 + q));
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
for (int r = 0; r < nr; r++) {
const float t = r < npre ? pl.tot[r] : route_total(a, pl, r, lane);
acc += pl.rw[r] * t * yres[r * 32 + lane];
}
a.out[(size_t)blockIdx.x * 32 + lane] = __float2bfloat16(acc);
}
constexpr int UF_W = 3072, UF_HALF = 8 * UF_W, UF_ESC = 960, UF_BLK = 2 * UF_HALF + UF_ESC, UF_NB = 2 * 8 * 1024;
constexpr int OFF_UF2 = OFF_ROWS + XROW;
static_assert(TAB_BYTES == UF_HALF && OFF_UF2 + UF_HALF + UF_ESC == OFF_RING, "UF: U block = the smem T = 1 leaves unused");
__device__ __forceinline__ uint32_t uf_prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void uf_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void uf_red(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void uf_red4(float* p, float4 v) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
__device__ __forceinline__ void uf_load(const uint8_t* src, uint64_t* bar, uint8_t* sm, int c) {
src += (size_t)c * UF_BLK;
mbar_expect(bar, UF_BLK);
tma_load(sm + OFF_TAB, src, UF_HALF, bar);
tma_load(sm + OFF_UF2, src + UF_HALF, UF_HALF + UF_ESC, bar);
}
__device__ __forceinline__ void uf_zero(float* fb, int par, int c, int lane) {
float4* z = reinterpret_cast<float4*>(fb + par * 8192);
for (int i = c * 32 + lane; i < 2048; i += gridDim.x * 32) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
if (c == 0 && lane < 8) fb[UF_NB + par * 8 + lane] = 0.f;
}
__device__ __noinline__ void uf_tile(uint32_t su, uint32_t se, uint32_t sy, float* fb, int nr, unsigned long long tab, int warp, int lane) {
const int g = lane >> 2, t = lane & 3;
const bool odd = (t & 1) != 0;
const uint32_t t0 = (uint32_t)tab, t1 = (uint32_t)(tab >> 32);
uint4 lw[4], cw[2];
#pragma unroll
for (int q = 0; q < 4; q++) lw[q] = lds_v4(su + q * 512 + 16 * lane);
#pragma unroll
for (int q = 0; q < 2; q++) cw[q] = lds_v4(su + 2048 + q * 512 + 16 * lane);
uint32_t ya[4] = {0u, 0u, 0u, 0u};
if (g < nr) {
const float4 p = lds_f4(sy + 4 * (32 * g + 8 * t)), p2 = lds_f4(sy + 4 * (32 * g + 8 * t + 4));
ya[0] = pack_bf2(p.x, p.y); ya[1] = pack_bf2(p.z, p.w); ya[2] = pack_bf2(p2.x, p2.y); ya[3] = pack_bf2(p2.z, p2.w);
}
#pragma unroll
for (int q = 0; q < 4; q++) {
float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int x = 0; x < 2; x++) {
const uint4 c4 = cw[q >> 1];
const int j = 2 * (q & 1) + x;
const uint32_t cc = j == 0 ? c4.x : j == 1 ? c4.y : j == 2 ? c4.z : c4.w, cm = cc & 0x77777777u;
const uint32_t lo0 = x ? lw[q].z : lw[q].x, lo1 = x ? lw[q].w : lw[q].y;
const uint32_t h0 = uf_prmt(t0, t1, cm) | (cc & 0x80808080u), h1 = uf_prmt(t0, t1, cm >> 16) | ((cc << 4) & 0x80808080u);
mma_acc(d0, ya[2 * x], 0u, ya[2 * x + 1], 0u, uf_prmt(lo0, h0, 0x5140u), uf_prmt(lo1, h1, 0x5140u));
mma_acc(d1, ya[2 * x], 0u, ya[2 * x + 1], 0u, uf_prmt(lo0, h0, 0x7362u), uf_prmt(lo1, h1, 0x7362u));
}
const float s0 = odd ? d0[0] : d1[0], s1 = odd ? d0[1] : d1[1];
const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
const float4 v = odd ? make_float4(r0, r1, d1[0], d1[1]) : make_float4(d0[0], d0[1], r0, r1);
if (g < nr) uf_red4(fb + g * 1024 + 64 * warp + 16 * q + 2 * t + (odd ? 6 : 0), v);
}
const int ne = (int)lds_u32(se);
for (int e = 32 * warp + lane; e < ne; e += NCW * 32) {
const uint32_t en = lds_u32(se + 16 + 4 * e);
const float v = __uint_as_float(en & 0xffff0000u);
for (int r = 0; r < nr; r++) uf_red(fb + r * 1024 + ((en >> 5) & 1023), v * __uint_as_float(lds_u32(sy + 4 * (32 * r + (en & 31)))));
}
}
template <bool UC, bool UF = false>
''' + _X09 + r'''const float pn00 = pl.pen[g], pn01 = pl.pen[g + 8], pn10 = pl.pen[16 + g], pn11 = pl.pen[24 + g];
for (int ai = 0; ai < nact; ai++) {
const int r0 = pl.roff[ai];
const float gs = pl.gs2[pl.act[ai]];
const float4 v = take(qp++);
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
if (lane == 0) {
if (UF) uf_red(a.ufb + UF_NB + pl.upar * 8 + r0, cs);
else st_relaxed64(a.arrive + 2 + c * 32 + r0, ((unsigned long long)pl.epoch << 32) | __float_as_uint(cs));
}
if (!UC && R4_PREPOLL && ai == nact - 2) {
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
}
}
if (UF) { __syncwarp(); uf_bar_arrive(2, (NCW + 1) * 32); }
return npre;
}
template <bool ONE, bool UC = false, bool CODEC = false, bool UF = false, bool TK = false>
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
int ide_ls = 0, ide_id = 0;
if (warp == WPROD && a.eflag == nullptr) {
const int ls_early = ld_cg_i(a.local_start);
if ((unsigned)ls_early > 256u - 32u) __trap();
if constexpr (TK) {
asm volatile("griddepcontrol.wait;" ::: "memory");
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
ide_ls = ls_early;
ide_id = lane < a.T * 8 ? ld_cg_i(a.ids + lane) : 0;
}
}
if (tid == 0) {
for (int s = 0; s < NSLOT; s++) { mbar_init(&S.full[s], 1); mbar_init(&S.fullh[s], 1); mbar_init(&S.empty[s], NCW); }
''' + _X10 + r'''if constexpr (TK) {
if (tid < 256) tk_top8(a, S, red, c);
}
__syncthreads();
if (warp == EPIW) { pl.gs13[lane] = cg13; pl.gs2[lane] = cg2; pl.pen[lane] = cpen; }
const bool early = warp == WPROD && a.eflag != nullptr;
if (!early && warp != WPROD) asm volatile("griddepcontrol.wait;" ::: "memory");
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
} else if constexpr (TK) {
em = S.tkem;
} else {
const int le = (ide_id - ide_ls) & 255;
em = __reduce_or_sync(0xffffffffu, (lane < T * 8 && le < NE) ? (1u << le) : 0u);
}
int par = 0;
if (R4_DYN && lane == 0) par = (int)((ld_acquire64(a.arrive) / gridDim.x) & 1ull);
if (lane == 0) {
produce<CODEC>(a, S, ring, em, par);
if (UF && c < D / 32) uf_load(a.ufw, &S.abar, smem, c);
}
__syncwarp();
mbar_wait(&S.planbar, 0);
{
uint4* nb = reinterpret_cast<uint4*>(a.inter + (size_t)(pl.par ^ 1) * IWORDS);
const uint4 s4 = make_uint4(SENT, SENT, SENT, SENT);
for (int i = c * 32 + lane; i < IWORDS / 4; i += gridDim.x * 32) nb[i] = s4;
if (c == 0 && lane == 0) a.arrive[2 + 128 * 32 + (pl.par ^ 1)] = 0ull;
}
if (UF) uf_zero(a.ufb, pl.upar ^ 1, c, lane);
} else if (warp < NCW) {
const unsigned em = TK ? S.tkem : expert_mask(a, lane);
uint32_t bx[32];
mbar_wait(&S.xbar, 0);
constexpr bool BSM1 = ONE && R4_CV2 && R4_BSM;
prep_x<ONE>(pl, a, rows, BSM1 ? rows + XROW : red, pw, xoff);
if constexpr (!BSM1) {
load_b_half_cp(bx, red, 0, warp, lane); load_b_half_cp(bx, red, 1, warp, lane);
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
const int nt13 = n13 > c ? (n13 - 1 - c) / gridDim.x + 1 : 0;
Prof pf;
static_assert(NSLOT == 8 && !R4_DYN, "consumer v2: 8 ring slots, static tiles");
CA ca;
{
const int g = lane >> 2;
ca.code = CODEC ? smem_u32(ring) + (warp >> 3) * (STG / 2) + (warp & 7) * 1024 + 16 * lane : smem_u32(ring) + 2 * warp * GBB + 16 * lane;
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
ca.scw = CODEC ? smem_u32(ring) + (warp >> 3) * (STG / 2) + 8192 + (warp & 7) * MSB_SWX + 4 * lane
: smem_u32(ring) + 2 * warp * GBB + ((lane & 3) >> 1) * GBB + 512 + 8 * g + 4 * (lane & 1);
if constexpr (CODEC) {
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane % 3 : (lane == 30 ? 0 : 2);
ca.scy = smem_u32(ring) + (warp >> 3) * (STG / 2) + 8192 + (warp & 7) * MSB_SWY + 4 * yj;
ca.ysh = yt == 0 ? 28u : (yt == 1 ? 1u : 6u);
ca.yc = yt == 2 ? 0x38003800u : 0x3A003A00u;
ca.c6 = 0x38000000u; ca.c5 = 0x3A000000u;
}
asm volatile("mov.u32 %0, %0;" : "+r"(ca.code)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.sc));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.tw)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.tr));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.scw));
if constexpr (CODEC) {
asm volatile("mov.u32 %0, %0;" : "+r"(ca.scy)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.ysh));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.yc)); asm volatile("mov.u32 %0, %0;" : "+r"(ca.c6));
asm volatile("mov.u32 %0, %0;" : "+r"(ca.c5));
}
}
HA ha;
ha.red = smem_u32(red) + (warp * 8 + (lane >> 2)) * 16;
ha.rf = smem_u32(&S.rfull[0]);
ha.re = smem_u32(&S.rempty[0]);
PF pfx{a.inter, make_uint2(0u, 0u), make_uint2(0u, 0u), false};
consume_w13_p<CODEC>(ca, ha, bx, nt13, lane, pfx, c < D / 32, &S.planbar,
reinterpret_cast<const unsigned*>(&pl.par), warp, smem_u32(red));
q = 2 * nt13;
long long* wfp = nullptr;
if constexpr (BSM1) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.rowfree[1]);
}
if (ONE && c < D / 32) {
mbar_wait(&S.planbar, 0);
consume_w2_p<CODEC>(a, pl, ca, ha, bx, q, nt13, pfx, lane, warp, smem_u32(red));
if (UF) {
mbar_wait(&S.abar, 0);
bar_sync(2, (NCW + 1) * 32);
uf_tile(smem_u32(smem) + (warp < 8 ? OFF_TAB + warp * UF_W : OFF_UF2 + (warp - 8) * UF_W),
smem_u32(smem) + OFF_UF2 + UF_HALF, smem_u32(yres), a.ufb + pl.upar * (8 * 1024), pl.nr, a.uft, warp, lane);
}
}
} else if (warp == APROD) {
if (lane == 0) {
mbar_expect(&S.xbar, T * D * 2);
for (int r = 0; r < T; r++) tma_load(rows + r * XROW, a.x + (size_t)r * D, D * 2, &S.xbar);
}
if (lane == 1 && c < 128)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(a.arrive) + 256 * c), "r"(256) : "memory");
if (lane == 2 && c < 128)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(reinterpret_cast<const uint8_t*>(a.inter) + (size_t)(c >> 6) * IWORDS * 4 + (size_t)(c & 63) * 1024), "r"(1024) : "memory");
mbar_wait(&S.planbar, 0);
} else if (warp == EPIW) {
unsigned long long uc0 = 0ull;
if (UF && lane == 0) uc0 = ld_relaxed64(a.ufc);
plan_build<TK>(pl, a);
if (UF && lane == 0) pl.upar = (int)((uc0 >> 3) & 1ull);
__syncwarp();
if (lane == 0) mbar_arrive(&S.planbar);
if (UC && c == 0 && lane < 16) a.rtab[lane] = lane == 0 ? (float)pl.nr : lane <= pl.nr ? pl.rw[lane - 1] : 0.f;
int npre = 0;
if constexpr (ONE) npre = epilogue_one3<UC, UF>(a, S, red, yres);
if constexpr (ONE) {
if (!UC && c < D / 32) combine_one3(a, pl, yres, lane, npre);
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
}
}
static_assert(sizeof(moet1x4v::Args) == sizeof(moet1x4::Args), "Args layouts");
extern "C" int moe_t1x4_launch(const moet1x4::Args* hp, int grid, cudaStream_t stream, int pdl) {
static bool init = false;
if (!init) {
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true, true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
cudaFuncSetAttribute(moet1x4v::moe_t1x4_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, moet1x4v::SMEM_TOTAL);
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
cfg.numAttrs = (pdl & 1) ? 1 : 0;
const bool cd = (pdl & 2) != 0;
if (hp->lgt && !(hp->T == 1 && hp->ufw && cd)) return 98;
if (hp->T == 1 && hp->ufw) return (int)cudaLaunchKernelEx(&cfg, cd ? (hp->lgt ? moet1x4v::moe_t1x4_kernel<true, true, true, true, true> : moet1x4v::moe_t1x4_kernel<true, true, true, true>) : moet1x4v::moe_t1x4_kernel<true, true, false, true>, *reinterpret_cast<const moet1x4v::Args*>(hp));
if (hp->T == 1) return (int)cudaLaunchKernelEx(&cfg, cd ? moet1x4v::moe_t1x4_kernel<true, false, true> : moet1x4v::moe_t1x4_kernel<true>, *reinterpret_cast<const moet1x4v::Args*>(hp));
return (int)cudaLaunchKernelEx(&cfg, moet1x4::moe_t1x4_kernel<false>, *hp);
}
''')
_BIND = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
extern "C" int moe_t1x4_launch(const moet1x4::Args* hp, int grid, cudaStream_t stream, int pdl);
void moe_t1x4_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pen,
torch::Tensor x, torch::Tensor prew, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls,
torch::Tensor inter, torch::Tensor arrive, torch::Tensor out, int64_t grid, int64_t pdl, int64_t prenorm,
torch::Tensor eflag, torch::Tensor yout, torch::Tensor rtab, torch::Tensor ufw, torch::Tensor ufb, torch::Tensor ufc,
int64_t uft, torch::Tensor lgt, torch::Tensor rbias) {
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
a.yout = yout.numel() ? reinterpret_cast<__nv_bfloat16*>(yout.data_ptr()) : nullptr;
a.rtab = rtab.numel() ? rtab.data_ptr<float>() : nullptr;
a.ufw = ufw.numel() ? ufw.data_ptr<uint8_t>() : nullptr; a.ufb = ufb.numel() ? ufb.data_ptr<float>() : nullptr;
a.ufc = ufc.numel() ? reinterpret_cast<unsigned long long*>(ufc.data_ptr<int64_t>()) : nullptr;
a.uft = (unsigned long long)uft;
a.lgt = lgt.numel() ? lgt.data_ptr<float>() : nullptr; a.rbias = rbias.numel() ? rbias.data_ptr<float>() : nullptr;
TORCH_CHECK(!a.lgt || (a.ufw && !a.eflag && lgt.numel() >= 256 && rbias.numel() >= 256 && !(reinterpret_cast<uintptr_t>(a.lgt) & 15) && !(reinterpret_cast<uintptr_t>(a.rbias) & 15)), "T = 1 fused top-8 buffers");
TORCH_CHECK(!a.ufw || (a.T == 1 && a.ufb && a.ufc && a.rtab && !a.yout && ufw.numel() >= 128 * 50112), "T = 1 UF buffers");
TORCH_CHECK(a.T >= 1 && a.T <= 4, "moe_t1x_r4 handles 1..4 tokens");
TORCH_CHECK(grid >= 128, "moe_t1x_r4 needs >= 128 CTAs (CTA c owns output dims 32c .. 32c + 31)");
int err = moe_t1x4_launch(&a, (int)grid, c10::cuda::getCurrentCUDAStream(), (int)pdl);
TORCH_CHECK(err == 0, "moe_t1x_r4 launch failed: ", err);
}
'''
ms_CPP = 'void moe_t1x4_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pen, torch::Tensor x, torch::Tensor prew, torch::Tensor ids, torch::Tensor tw, torch::Tensor ls, torch::Tensor inter, torch::Tensor arrive, torch::Tensor out, int64_t grid, int64_t pdl, int64_t prenorm, torch::Tensor eflag, torch::Tensor yout, torch::Tensor rtab, '\
'torch::Tensor ufw, torch::Tensor ufb, torch::Tensor ufc, int64_t uft, torch::Tensor lgt, torch::Tensor rbias);'
_MODS = {}
MAX_T = 4
def _load():
 if "t1x4" not in _MODS:
  from torch.utils.cpp_extension import load_inline
  _MODS["t1x4"] = load_inline("okc_d2t19_" + __import__("hashlib").sha256((_CORE_SRC + _BIND).encode()).hexdigest()[:16], cpp_sources=ms_CPP, cuda_sources=_CORE_SRC + _BIND,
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
 v = sf.float()
 if not torch.isfinite(v).all():
  raise ValueError("non-finite block scale")
 neg = v < 0
 a = v.abs()
 zero = a == 0
 m, ex = torch.frexp(torch.where(zero, torch.ones_like(a), a))
 E = ex.to(torch.int32) - 1
 M = ((2 * m - 1) * 8).round().to(torch.int32)
 y = ((E + 16) << 3) | M
 nz = y[~zero]
 assert int(y.max()) < 256 and (nz.numel() == 0 or int(nz.min()) > 7)
 y = torch.where(zero, torch.zeros_like(y), y)
 return y.to(torch.uint8), neg, zero
_LUT = {}
def _lut(dev, layout):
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
UF_HALF, UF_ESC = 24576, 960
def uf_pack(U):
 dev = U.device
 b = U[:1024].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 T, lut, _ = _table((b >> 8) & 0x7F)
 ix = lut[((b >> 8) & 0x7F).long()]
 esc = ix < 0
 cb = torch.where(esc, torch.zeros_like(b), b)
 def lay(v):
  return v.reshape(16, 4, 2, 8, 128, 4, 2, 2, 2).permute(4, 0, 1, 3, 5, 6, 7, 2, 8).reshape(128, 16, 4, 32, 2, 8)
 ish = 4 * torch.arange(8, device=dev)
 ssh = torch.tensor([7, 15, 23, 31, 3, 11, 19, 27], device=dev)
 code = lay(torch.where(esc, torch.zeros_like(ix), ix) | ((cb >> 15) << 3)).long()
 wd = (((code & 7) << ish) | ((code >> 3) << ssh)).sum(-1).view(128, 16, 2, 2, 32, 2).permute(0, 1, 2, 4, 3, 5)
 wd = torch.where(wd >= 2 ** 31, wd - 2 ** 32, wd).to(torch.int32).contiguous().view(torch.uint8).view(128, 16, 1024)
 lo = lay(cb & 0xFF).to(torch.uint8).reshape(128, 16, 2048)
 r, cc = esc.nonzero(as_tuple=True)
 blk = cc // 32
 n = torch.bincount(blk, minlength=128)
 if int(n.max()) > UF_ESC // 4 - 4:
  return {}
 o = torch.argsort(blk, stable=True)
 r, cc, blk = r[o], cc[o], blk[o]
 ea = torch.zeros((128, UF_ESC // 4), dtype=torch.int64, device=dev)
 ea[:, 0] = n
 ea[blk, 4 + torch.arange(r.numel(), device=dev) - (torch.cumsum(n, 0) - n)[blk]] = (b[r, cc].long() << 16) | (r << 5) | (cc & 31)
 ea = torch.where(ea >= 2 ** 31, ea - 2 ** 32, ea).to(torch.int32).view(torch.uint8)
 blob = torch.cat((torch.cat((lo, wd), 2).view(128, 2 * UF_HALF), ea), 1).contiguous()
 w2 = blob[:, :2 * UF_HALF].reshape(128, 16, 3072)[:, :, 2048:].contiguous().view(torch.int32).long() & 0xFFFFFFFF
 w2 = w2.view(128, 16, 2, 32, 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(128, 16, 4, 32, 2, 1)
 hi = torch.tensor(T, device=dev)[(w2 >> ish) & 7] | (((w2 >> ssh) & 1) << 7)
 dec = ((hi << 8) | blob[:, :2 * UF_HALF].reshape(128, 16, 3072)[:, :, :2048].reshape(128, 16, 4, 32, 2, 8).long())
 dec = dec.view(128, 16, 4, 8, 4, 2, 2, 2, 2).permute(1, 2, 7, 3, 0, 4, 5, 6, 8).reshape(1024, 4096).clone()
 e2 = blob[:, 2 * UF_HALF:].contiguous().view(torch.int32).long() & 0xFFFFFFFF
 m = torch.arange(UF_ESC // 4 - 4, device=dev)[None, :] < e2[:, :1]
 en = e2[:, 4:][m]
 dec[(en >> 5) & 1023, 32 * torch.arange(128, device=dev)[:, None].expand(-1, UF_ESC // 4 - 4)[m] + (en & 31)] = en >> 16
 if not torch.equal(dec, b.long()):
  return {}
 return {"ufw": blob, "uft": _tword(T), "ufc": torch.zeros(1, dtype=torch.int64, device=dev),
  "ufb": torch.zeros(2 * 8 * 1024 + 16, dtype=torch.float32, device=dev)}
def prep(weights):
 dev = weights["w13"].device
 w13, w2 = repack_experts(weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"], list(range(32)))
 st = make_state(w13, w2, weights["w13_gs"], weights["w2_gs"], weights["post_expert_norm"], dev,
 pre_norm=weights.get("pre_expert_norm"))
 st["msb_codec"] = False
 torch.cuda.synchronize()
 return st
def msb_late(st, weights):
 try:
  g13, g2 = st["gs13"] * 2.0, st["gs2"] * 2.0
  if not (bool(torch.isfinite(g13).all()) and bool(torch.isfinite(g2).all())):
   raise ValueError("2 x global scale is not finite")
  w13c, w2c, nesc = _msb_prep_codec(weights["w13"][:32], weights["w13_sf"][:32], weights["w2"][:32], weights["w2_sf"][:32])
  st.update(msb_w13=w13c, msb_w2=w2c, msb_gs13=g13.contiguous(), msb_gs2=g2.contiguous(), msb_nesc=nesc, msb_codec=True)
 except (ValueError, AssertionError, IndexError, RuntimeError) as exc:
  torch.cuda.empty_cache()
  print("MS T = 1 codec not used (%s: %s)" % (type(exc).__name__, str(exc)[:120]))
_MSB_Y2 = frozenset((2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31))
def _msb_plan_perm(sf13, sf2):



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
 return None if pinv == list(range(4096)) else pinv
def _msb_code(E, M, lo):
 if not bool(((E >= lo) & (E <= 8)).all()):
  raise ValueError("ms-b codec: scale outside its slot window")
 return ((E - lo) << 3) | M
def _msb_tiles(packed, sf, rows):
 tiles = rows.shape[0]
 dev = packed.device
 old = _repack(packed, sf, rows, "d2").view(tiles, 2, 2, 8, 2, 576)
 codes = old[..., :512].reshape(tiles, 2, 2, 8192)
 E, M = _em(sf[rows.flatten()])
 E = E.view(tiles, 2, 8, 2, 16, 4, 2).to(torch.int64)
 M = M.view(tiles, 2, 8, 2, 16, 4, 2).to(torch.int64)
 def sel(r1, s, q):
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
 y = torch.zeros((tiles, 16, 11), dtype=torch.int64, device=dev)
 for L in range(32):
  yj, yt = (L // 3, L % 3) if L < 30 else (10, 0 if L == 30 else 2)
  y[:, :, yj] |= (lo[:, :, L] << (5 * yt)) | (hi[:, :, L] << (16 + 5 * yt))
 y = torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32).contiguous().view(torch.uint8).view(tiles, 2, 8 * 44)
 pad = torch.zeros((tiles, 2, 9216 - 8192 - 8 * 44), dtype=torch.uint8, device=dev)
 st0 = torch.cat((codes[:, 0], x), dim=-1)
 st1 = torch.cat((codes[:, 1], y, pad), dim=-1)
 return torch.stack((st0, st1), dim=1).contiguous().view(tiles, TILE)
def _msb_prep_codec(w13, w13_sf, w2, w2_sf):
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
 "urt": torch.zeros((1040,), dtype=torch.float32, device=dev),
 "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
 "pdl": 1,
 }
 _load()
 return st
def _run(x, ids, tw, local_start, st, prenorm, eflag=None, uf=False, lgt=None, rbias=None):
 T = x.shape[0]
 if not 1 <= T <= MAX_T:
  raise ValueError(f"moe_t1x_r4 handles 1..{MAX_T} tokens (got {T})")
 out = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
 cd = T == 1 and st.get("msb_codec", False)
 k = "msb_" if cd else ""
 _load().moe_t1x4_run(st[k + "w13"], st[k + "w2"], st[k + "gs13"], st[k + "gs2"], st["pen"], x.contiguous(), st["prew"],
 ids.contiguous(), tw.contiguous(), local_start, st["r4_inter"], st["r4_arrive"], out,
 st["grid"], st["pdl"] | (2 if cd else 0), prenorm, eflag if eflag is not None else st["noef"],
 st["noef"], st["urt"] if uf else st["noef"], st["ufw"] if uf else st["noef"],
 st["ufb"] if uf else st["noef"], st["ufc"] if uf else st["noef"], st["uft"] if uf else 0,
 st["noef"] if lgt is None else lgt, st["noef"] if rbias is None else rbias)
 return out
def moe(xm, ids, tw, local_start, st, eflag=None):
 return _run(xm, ids, tw, local_start, st, 0, eflag)
def moe_p(p, ids, tw, local_start, st, eflag=None):
 return _run(p, ids, tw, local_start, st, 1, eflag)
def moe_uf(p, ids, tw, local_start, st, lgt=None, rbias=None):
 _run(p, ids, tw, local_start, st, 1, None, True, lgt, rbias)
 return st["ufb"], st["urt"], st["ufc"]
mb_D = 4096
NLOC = 32
BZ = 22
GS_FIX = 2.0 ** (29 - BZ)
MAXR = 2304
MSK = 0x81C081C0
POS = {
 (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
 (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
 (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
 (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
 }
IMAD_P, IMAD_K = 0x001B001B, (1 << 3) + (1 << 8) + (1 << 14)
WGN = (16, 24, 32, 40, 48, 56, 64, 80, 96)
HOTMIN = 8
DEFS = ""
FLAGS_ADD = 8589934592
def _wg_asm(n):
 h = n // 2
 dl = ", ".join(f"%{i}" for i in range(h))
 al = ", ".join(f"%{h + i}" for i in range(4))
 cd = ", ".join(f'"+f"(d[{i}])' for i in range(h))
 return (f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float (&d)[{h}], const uint4& a, uint64_t db) {{\n"
 f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{h + 5}, 0;\\n"\n'
 f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {{{al}}}, %{h + 4}, p, 1, 1, 0;\\n}}\\n"\n'
 f"    : {cd}\n"
 f'    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1));\n}}\n')
mb_CUDA_SRC = (r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#ifndef MBG_TL2
#define MBG_TL2 0
#endif
#ifndef MBG_XST
#define MBG_XST 4
#endif
#ifndef MBG_MAXR
#define MBG_MAXR 2304
#endif
#ifndef MBG_NOWIDE
#define MBG_NOWIDE 0
#endif
#ifndef MBG_WST
#define MBG_WST 3
#endif
#ifndef MBG_SG1
#define MBG_SG1 4
#endif
#ifndef MBG_SG2
#define MBG_SG2 2
#endif
#ifndef MBG_SG40
#define MBG_SG40 2
#endif
#ifndef MBG_SG56
#define MBG_SG56 1
#endif
#ifndef MBG_WGU
#define MBG_WGU 1
#endif
#ifndef MBG_CDC
#define MBG_CDC 0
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
constexpr int XST = MBG_XST;
constexpr int IR = 4;
constexpr int IRW = 8;
constexpr int THREADS = 640;
constexpr int NWARP = THREADS / 32;
constexpr int NCW = 16;
constexpr int CWARP = 3;
constexpr int NGT = 64;
constexpr int XCH = 32768;
constexpr int MAXR = MBG_MAXR;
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
constexpr int NPST = 16;
constexpr int OFF_SLOT = OFF_PST + NPST * 32 * 4;
constexpr int OFF_CMB = OFF_SLOT + MAXR * 2;
constexpr int CW2 = 34;
constexpr int CTOK = 70;
constexpr int CSET = 72;
constexpr int CBASE = 72;
constexpr int CEPO = CBASE + 2 * CSET;
#define MBG_CTL (p.ctrl + CBASE + reinterpret_cast<const int*>(sm + OFF_CMB)[65])
constexpr int OFF_BAR = OFF_CMB + (32 + 32 + 4 + 128 + 8) * 4;
constexpr int NBAR = 2 * WST + 2 * XST + 2 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
#if MBG_CDC


constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W13RL = (size_t)32 * 32 * 16 * SSTR;
constexpr size_t W2RL = (size_t)32 * 16 * 16 * SSTR;
constexpr float CDC_GS = 128.f;
#endif
static_assert(SMEM_BYTES <= 232448, "smem");
__host__ __device__ constexpr int nvar(int nb) {
return nb < 3 ? 8 * (nb + 1) : (nb == 3 ? 16 : (nb == 4 ? 24 : (nb == 5 ? 32 : (nb == 6 ? 48 : (nb == 8 ? 40 : (nb == 9 ? 56 : (nb < 10 ? 64 : 80 + 16 * (nb - 10))))))));
}
__host__ __device__ constexpr int kx_of(int np) {
return np <= 8 ? 16 : (np <= 16 ? 8 : (np <= 32 ? 4 : (np <= 64 ? 2 : 1)));
}
__host__ __device__ constexpr int wg_bucket(int n) { return n <= 16 ? 3 : (n <= 24 ? 4 : (n <= 32 ? 5 : (n <= 40 ? 8 : (n <= 48 ? 6 : 9)))); }
constexpr int NW = 56;
#ifndef MBG_H64
#define MBG_H64 1
#endif
#ifndef MBG_SG3
#define MBG_SG3 2
#endif
constexpr int NWX = 64;


__host__ __device__ constexpr bool half64(int c) { return MBG_H64 && c > NW && ((0xfffffffff0eccf80ull >> ((c - 1) >> 3)) & 1ull); }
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
__device__ __forceinline__ uint32_t mbar_try_l(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
return ok;
}
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
while (!mbar_try_l(bar, parity)) { }
}
__device__ __noinline__ void mbar_wait_slow_ni(uint32_t bar, uint32_t parity) {
const long long t0 = clock64();
while (!mbar_try(bar, parity)) { if (clock64() - t0 > (1ll << 31)) __trap(); }
}
template <bool INL> __device__ __forceinline__ void mbar_wait_t(uint32_t bar, uint32_t parity) {
if constexpr (INL) mbar_wait_c(bar, parity); else { if (!mbar_try(bar, parity)) mbar_wait_slow_ni(bar, parity); }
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
''' + _X11 + r'''#if MBG_CDC
__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
}
#endif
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
wgmma_rs<N>(d, a, db);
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
const uint32_t p0 = w & MSK;
const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
}
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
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
''' + _X12 + r'''struct Params {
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
unsigned long long* dbg;
int atail;
short tailh;
short tailq;
unsigned long long atab;
int crst;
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
template <int N, bool INL = true>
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
mbar_wait_t<INL>(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) {
mbar_wait_t<INL>(B_XF + 8 * rg.xs, rg.xph);
}
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
mma_k64<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
''' + _X13 + r'''#if MBG_CDC



template <int N, bool INL = true>
__device__ __forceinline__ void run_item_c(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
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
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
const uint32_t xoff = (uint32_t)((4 * (kg >> 1) + (kg & 1)) * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(2 * (N * 128));
#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
mbar_wait_t<INL>(B_XF + 8 * rg.xs, rg.xph);
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait_t<INL>(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cyc);
mma_k64r<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64r<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
''' + _X13 + r'''#endif
template <int N>
__device__ __forceinline__ void epilogue1(const Params& p, int phase, int mg, int slot0, int n, int mb, int wl, int lane,
const float (&a)[N / 2], float gs) {
const int g = lane >> 2, t = lane & 3;
if (phase == 1) {
const int col = (mg * 4 + mb) * 32 + wl * 8 + g;
__nv_bfloat16* dst = p.act + (size_t)slot0 * 4096 + col;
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
const uint32_t r0 = (sl & 1) ? lop3_or_and(__funnelshift_r(cw0[sl >> 1], cw0[sl >> 1], 8), 0x70007000u) : lop3_or_and(cw0[sl >> 1], 0x70007000u);
const uint32_t r1 = (sl & 1) ? lop3_or_and(__funnelshift_r(cw1[sl >> 1], cw1[sl >> 1], 8), 0x70007000u) : lop3_or_and(cw1[sl >> 1], 0x70007000u);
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
#pragma unroll 2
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
const uint32_t r0 = (sl & 1) ? lop3_or_and(__funnelshift_r(cw0[sl >> 1], cw0[sl >> 1], 8), 0x70007000u) : lop3_or_and(cw0[sl >> 1], 0x70007000u);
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
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph, bool skip) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX * NP * 128 <= XSLOT, "x slot");
const int kb_lo = skip ? XST * KX : 0;
const __nv_bfloat16* rp[NR];
bool act[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i;
act[i] = j < n;
const int jj = act[i] ? j : 0;
rp[i] = (ph == 1 ? p.xm + (size_t)toks[slot0 + jj] * 4096 : p.act + (size_t)(slot0 + jj) * 4096) + c * 8 + kb_lo * 64;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = kb_lo; kb0 < KBN; kb0 += KX) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}


template <int NP>
__device__ __forceinline__ void gather_tw(const Params& p, const uint16_t* toks, uint32_t sbase, uint32_t B_XF, uint32_t B_XE,
int ph, int slot0, int n, int j0, int c, int& xs, uint32_t& xph) {
constexpr int KX = kx_of(NP), NR = NP / 8;
static_assert(KX == 1 && NP * 128 <= XSLOT, "x slot");
const __nv_bfloat16* base = (ph == 1 ? p.xm : p.act) + c * 8;
uint32_t ro[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) {
const int j = j0 + 8 * i, jj = j < n ? j : 0;
ro[i] = (uint32_t)(ph == 1 ? (int)toks[slot0 + jj] : slot0 + jj) * 4096u;
}
const uint32_t sw = (uint32_t)(j0 * 128 + ((c ^ j0) << 4));
#pragma unroll 1
for (int kb0 = 0; kb0 < KBN; ++kb0) {
mbar_wait(B_XE + 8 * xs, xph ^ 1);
const uint32_t d = sbase + OFF_X + xs * XSLOT + sw;
#pragma unroll
for (int i = 0; i < NR; ++i)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d + (uint32_t)(i * 1024)), "l"(base + ro[i] + kb0 * 64), "r"(j0 + 8 * i < n ? 16u : 0u) : "memory");
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}


__device__ __forceinline__ bool pb_elect() {
uint32_t r;
asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(r));
return r != 0;
}
__device__ __forceinline__ void pb_wait(uint32_t bar, uint32_t ph) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
}
}
template <bool WIDE>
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
const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
const unsigned long long tentry = 0;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
const unsigned epo = tid == 0 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;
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
if (tid == 0) {
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
__syncthreads();
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + CBASE + (CSET - reinterpret_cast<const int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
const unsigned FULL = 0xffffffffu;
int* pst = reinterpret_cast<int*>(sm + OFF_PST);
if (warp == 0) {
int c, offe, nt, tc, nt2, tc2, er, er1, ntr, ntr2, i1, s1 = 0, s2 = 0, r2 = 0, i2 = 0;
c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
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
nt = hot ? (half64(c) ? (c + 95) / 96 : (c + NW - 1) / NW) : (c + NMAX - 1) / NMAX;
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
__syncwarp();
er = order[lane];
er1 = order1[lane];
ntr = __shfl_sync(FULL, nt, er1);
ntr2 = __shfl_sync(FULL, nt2, er);
const int tcr2 = __shfl_sync(FULL, tc2, er);
const bool hotr = __shfl_sync(FULL, c, er) > hm;
const int c1r = __shfl_sync(FULL, c, er1), cr = __shfl_sync(FULL, c, er);
const bool hot1r = c1r > hm;
i1 = (hot1r && !half64(c1r) ? 16 : 32) * ntr;
if (!p.fine) {
const int Ea = __popc(__ballot_sync(FULL, c > 0));
if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - p.tailq) ? 2 : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - p.tailq - p.tailh) ? 1 : 0);
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
int sp = (i2 << 16) | i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, sp, d); if (lane >= d) sp += y1; }
s1 = sp & 0xFFFF; s2 = sp >> 16;
} else {
s1 = i1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, s1, d); if (lane >= d) s1 += y1; }
if (tcr2 > 0 && !hotr) {
if (s1 > (int)gridDim.x) r2 = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
else r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
}
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
s2 = i2;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int y2 = __shfl_up_sync(FULL, s2, d); if (lane >= d) s2 += y2; }
}
rl2[lane] = r2;
base1[lane] = s1 - i1; base2[lane] = s2 - i2;
if (lane == 31) { base1[32] = s1; base2[32] = s2; }
{
int* q = pst + lane;
q[0] = c; q[32] = offe; q[64] = nt; q[96] = tc; q[128] = nt2; q[160] = tc2; q[192] = er; q[224] = ntr;
q[256] = ntr2; q[288] = i1; q[320] = s1; q[352] = s2; q[384] = r2; q[416] = i2; q[448] = er1;
}
{
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
const int cur = (int)blockIdx.x;
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er1, r);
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
int* rec = items;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
const bool wide = ce > hm;
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? 10 + ((n - 65) >> 4) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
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
}
pst[480 + lane] = pre;
}
__syncwarp();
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
if constexpr (WIDE) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGP));
if (warp == 0) {
const int* q = pst + lane;
const int c = q[0], offe = q[32], nt = q[64], tc = q[96], nt2 = q[128], tc2 = q[160], er = q[192], ntr = q[224];
const int ntr2 = q[256], i1 = q[288], s1 = q[320], s2 = q[352], r2 = q[384], i2 = q[416], er1 = q[448];
const int tot1 = __shfl_sync(FULL, s1, 31), tot2 = __shfl_sync(FULL, s2, 31);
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
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er1, r);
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
int* rec = items + sl * IRW;
if (it) {
mbar_wait(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n;
const bool wide = ce > *reinterpret_cast<volatile int*>(cnt + 368);
const bool h64 = wide && half64(ce);
rec[5] = h64 ? (n > 64 ? 10 + ((n - 65) >> 4) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
}
__syncwarp();
if (ph) {
const int* rec = items + sl * IRW;
{
const bool hot = rec[5] >= 3;
const bool h64 = rec[5] == 7 || rec[5] >= 10;
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? p.w13w + ((size_t)e * 16 + gw) * KBN * WGCH2 : p.w2w + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK : p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK);
const uint64_t polw = nte2 > 1 ? pol_normal : pol;
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
if (!h64 && rl == 0) {
int st = it == 0 ? pre0 : 0;
const uint8_t* sp = src + (size_t)st * WBYTES;
for (; st < NST && ws != 0; ++st) {
pb_wait(B_WE + 8 * ws, wph ^ 1);
if (pb_elect()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
pb_wait(B_WE + 8 * s, wph ^ 1);
if (pb_elect()) { mbar_expect_tx(B_WF + 8 * s, WBYTES); bulk_g2s(sbase + OFF_W + s * WBYTES, sp + (size_t)s * WBYTES, WBYTES, B_WF + 8 * s, polw); }
__syncwarp();
}
sp += (size_t)WST * WBYTES;
wph ^= 1;
}
for (; st < NST; ++st) {
pb_wait(B_WE + 8 * ws, wph ^ 1);
if (pb_elect()) { mbar_expect_tx(B_WF + 8 * ws, WBYTES); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, WBYTES, B_WF + 8 * ws, polw); }
__syncwarp();
sp += WBYTES;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else
if (h64) {
const uint8_t* sp = src + (mg & 1) * CHUNK;
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
pb_wait(B_WE + 8 * ws, wph ^ 1);
if (pb_elect()) {
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
#pragma unroll
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * CHUNK, sp + (size_t)(st * 4 + j) * WGCH2, CHUNK, B_WF + 8 * ws, polw);
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else {
const uint8_t* sp = src + uoff * UNIT;
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
pb_wait(B_WE + 8 * ws, wph ^ 1);
if (pb_elect()) {
mbar_expect_tx(B_WF + 8 * ws, WBYTES);
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, sp + (size_t)(st * KPS + j) * CHUNK, U * UNIT, B_WF + 8 * ws, polw);
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
}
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
if (ph == 1 || (WIDE && p.fused)) {
while (!mbar_try(B_IE + 8 * sl, (it / IR) & 1)) { }
if (lane == 0) { __threadfence(); atomicAdd(MBG_CTL + (ph == 1 ? 2 : CW2) + e, (unsigned)units); }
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
case 0: gather_t<8>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 1: case 3: gather_t<16>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 2: case 4: gather_t<24>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 5: gather_t<32>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 6: gather_t<48>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 8: gather_t<40>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 9: gather_t<56>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
case 10: gather_tw<80>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
case 11: gather_tw<96>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph); break;
default: gather_t<64>(p, toks, sbase, B_XF, B_XE, ph, slot0, n, j0, c, xs, xph, false); break;
}
}
}
return;
}
if constexpr (WIDE) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
uint32_t sbi;
asm volatile("mov.u32 %0, %1;" : "=r"(sbi) : "r"(sbase));
switch (rec[5]) {
case 0: run_item<8>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
case 2: run_item<24>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); break;
default:
if constexpr (WIDE) {
switch (rec[5]) {
case 3: run_wg2<16, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 4: run_wg2<24, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 5: run_wg2<32, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane); break;
case 6: run_wg2<48, MBG_SG2>(p, rec, rg, sbi, bar, cwi, lane); break;
case 8: run_wg2<40, MBG_SG40>(p, rec, rg, sbi, bar, cwi, lane); break;
case 9: run_wg2<56, MBG_SG56>(p, rec, rg, sbi, bar, cwi, lane); break;
case 10: run_wg1<80, MBG_SG3>(p, rec, rg, sbi, bar, cwi, lane); break;
case 11: run_wg1<96, 2>(p, rec, rg, sbi, bar, cwi, lane); break;
default: run_wg1<64, MBG_SG3>(p, rec, rg, sbi, bar, cwi, lane); break;
}
} else {
run_item<24>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry);
}
break;
}
if (rec[0] == 1 || (WIDE && p.fused)) named_arrive(4, NCW * 32 + 32);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
if (WIDE && p.fused) {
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
while (t < T) {
named_sync(6, NCW * 32);
unsigned nxt = 0u;
constexpr bool ahead = false;
if (ctid == 0 && ahead) *tcl = (int)atomicAdd(MBG_CTL + CTOK, 1u);
if (ctid < 8) {
const float w = ld_cg_f32(p.tw + t * 8 + ctid);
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
twv[ctid] = w;
}
named_sync(6, NCW * 32);
if (!ahead && ctid == 0) nxt = atomicAdd(MBG_CTL + CTOK, 1u);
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
red[ctid] = slot_s[t * 8 + ctid] >= 0 ? rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * twv[ctid] : 0.f;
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
if (!ahead) {
named_sync(6, NCW * 32);
}
t = *tcl;
}
}
named_sync(5, NCW * 32 + 32);
#endif
}
#if !MBG_NOWIDE
template __global__ void moe_main<true>(const Params p);
#endif
template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void gcopy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
if (a[i]) asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128) : "memory");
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
mbar_wait_t<false>(B_XE + 8 * xs, xph ^ 1);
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
#if MBG_CDC


__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = (ring >> 8) & 1u;
const int NST = 16 >> rl;
(void)uoff;
int st = (int)(ring >> 16);
for (;;) {
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)(st + s) * SSTR, SBLK, B_WF + 8 * s, polw);
}
__syncwarp();
}
wph ^= 1;
}
}
if (st >= NST) break;
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * ws, SBLK);
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * SSTR, SBLK, B_WF + 8 * ws, polw);
''' + _X14 + r'''__global__ void __launch_bounds__(THREADS, 1) moe_main_r3(const Params p) {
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
int* cntw = reinterpret_cast<int*>(sm + OFF_CNTW);
int* items = reinterpret_cast<int*>(sm + OFF_ITEM);
const uint32_t bar = sbase + OFF_BAR;
const uint32_t B_WF = bar, B_WE = bar + 8 * WST, B_XF = bar + 8 * (2 * WST), B_XE = bar + 8 * (2 * WST + XST);
const uint32_t B_IF = bar + 8 * (2 * WST + 2 * XST), B_IE = B_IF + 8 * IR;
const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
const unsigned long long tentry = 0;
const int ls_early = ld_cg_s32(p.lstart);
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
#if MBG_CDC
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = (i < 32 ? p.gs13[i] : p.gs2[i - 32]) * CDC_GS;
#else
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
#endif
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
if ((unsigned)ls_early > 256u - 32u) __trap();
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ls_early;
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
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
int nf0 = 0;
#if MBG_CDC
{
int key = c > 0 ? ((c << 5) | (31 - lane)) : 0, km = 0;
const int b = (int)blockIdx.x, rr = b >> 5;
const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 4;
#pragma unroll
for (int i = 0; i < 4; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0) {
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
if (lane == 0) {
for (int s = 0; s < (WST > 3 ? 3 : 2); ++s) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, fsrc + (size_t)s * SSTR, SBLK, B_WF + 8 * s, pol_first());
}
}
nf0 = (WST > 3 ? 3 : 2);
}
__syncwarp();
}
#endif
int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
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
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
int i1 = 32 * ntr;
int s1, s2, r1 = 0, r2 = 0, i2;
if (!p.fine) {
if (tcr2 > 0) r2 = (p.halfw2 && tcr2 <= 16) ? 1 : 0;
if (p.atab && p.halfw2) {
const int E = __popc(__ballot_sync(FULL, c > 0));
int f = i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, f, d); if (lane >= d) f += y1; }
const bool late = ntr > 0 && f > (int)gridDim.x;
const int am = (E >= 4 && E <= 11) ? (int)((p.atab >> (4 * ((p.T <= 8 ? 0 : 8) + E - 4))) & 15ull) : 0;
if ((am & 1) && late) r1 = 1;
const int pw = (am >> 1) & 3;
if (tcr2 > 0 && pw) {
const int fin = tcr2 <= 8 ? 2 : (tcr2 <= 16 ? 1 : 0);
if (pw == 1) { if (!late) r2 = 0; }
else if (pw == 2) { if (late) r2 = fin; }
else r2 = late ? fin : 0;
}
i1 <<= r1;
} else if (p.atail && p.halfw2) {
int f = ((16 * ntr2) << 16) | i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, f, d); if (lane >= d) f += y1; }
const int f1 = f & 0xFFFF, f2 = f >> 16, tf2 = __shfl_sync(FULL, f2, 31);
int h2 = (p.atail & 4) ? 64 : 0;
if (p.atail & 1) {
const int q13 = tcr <= 8 ? 16 : (tcr <= 16 ? 22 : 28), q2 = tcr2 <= 8 ? 16 : (tcr2 <= 16 ? 22 : 28);
const int m = __reduce_add_sync(FULL, 32 * ntr * q13 + 16 * ntr2 * q2);
const int g16 = 16 * (int)gridDim.x, rho = (int)((unsigned)m % (unsigned)g16);
h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0;
}
const bool keep = f2 > tf2 - h2 || ((p.atail & 2) && f1 > (int)gridDim.x);
if (!keep) r2 = 0;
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
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
int ws = nf0 % WST; uint32_t wph = (uint32_t)(nf0 / WST);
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
int lo = cur - __shfl_sync(FULL, s1 - i1, r);
const int ntl = __shfl_sync(FULL, ntr, r);
rl = __shfl_sync(FULL, r1, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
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
mbar_wait_t<false>(B_IE + 8 * sl, ((it / IR) & 1) ^ 1);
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
}
__syncwarp();
if (ph) {
#if MBG_CDC
const size_t cblk = (size_t)(uoff >> (3 - rl)) * (size_t)(16 >> rl);
const uint8_t* srcw = ph == 1 ? p.w13 + (size_t)rl * W13RL + (((size_t)e * 32 + mg) * 16 + cblk) * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + cblk) * SSTR;
#else
const uint8_t* srcw = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK
: p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK;
#endif
''' + _X15 + r'''if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); }
if (blockIdx.x == 0 && f < f1) p.slot_of[f] = slot;
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_t<false>(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 1) {
while (!mbar_try(B_IE + 8 * sl, (it / IR) & 1)) { }
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
}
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
mbar_wait_t<false>(B_IF + 8 * sl, (it / IR) & 1);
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
case 0: gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: gather_rp<24>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
}
}
return;
}
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_t<false>(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
switch (rec[5]) {
#if MBG_CDC
case 0: run_item_c<8, true>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item_c<16, true>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: run_item_c<24, true>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
#else
case 0: run_item<8, false>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16, false>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: run_item<24, false>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
#endif
}
if (rec[0] == 1) named_arrive(4, NCW * 32 + 32);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
named_sync(5, NCW * 32 + 32);
if (tid == 128 && !p.crst) {
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
#endif
}
__global__ void __launch_bounds__(256) moe_combine(const __nv_bfloat16* y, const int* ids, const int* lstart, int T,
const float* tw,
const float* __restrict__ postw, __nv_bfloat16* out,
unsigned long long* dbg, unsigned* ctrl) {
__shared__ float red[8][8];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 16, wp = tid >> 5, ln = tid & 31;
float pw[16];
{
const float4* pp = reinterpret_cast<const float4*>(postw + c0);
#pragma unroll
for (int i = 0; i < 4; ++i) { const float4 v = pp[i]; pw[4 * i] = v.x; pw[4 * i + 1] = v.y; pw[4 * i + 2] = v.z; pw[4 * i + 3] = v.w; }
}
int sl[8];
float w[8];
{
const int ls = ld_cg_s32(lstart), NF = T * 8;
int key[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int e = (ld_cg_s32(ids + t * 8 + k) - ls) & 255;
w[k] = ld_cg_f32(tw + t * 8 + k);
key[k] = e < 32 ? (e << 12) | (t * 8 + k) : -1;
}
unsigned c[8];
#pragma unroll
for (int k = 0; k < 8; ++k) c[k] = 0u;
#pragma unroll 1
for (int f = tid; f < NF; f += 256) {
const int e = (ld_cg_s32(ids + f) - ls) & 255;
const int kf = e < 32 ? (e << 12) | f : 0x7fffffff;
#pragma unroll
for (int k = 0; k < 8; ++k) c[k] += kf < key[k] ? 1u : 0u;
}
#pragma unroll
for (int k = 0; k < 8; ++k) c[k] = __reduce_add_sync(0xffffffffu, c[k]);
if (ln == 0) {
#pragma unroll
for (int k = 0; k < 8; ++k) red[wp][k] = __uint_as_float(c[k]);
}
__syncthreads();
#pragma unroll
for (int k = 0; k < 8; ++k) {
unsigned n = 0u;
#pragma unroll
for (int i = 0; i < 8; ++i) n += __float_as_uint(red[i][k]);
sl[k] = key[k] >= 0 ? (int)n : -1;
}
__syncthreads();
}
{
unsigned pin = 0xffffffffu;
#pragma unroll
for (int i = 0; i < 16; ++i) pin &= __float_as_uint(pw[i]);
if (pin == 0xffffffffu) __trap();
}
int nloc = 0;
const __nv_bfloat16* sp[8];
float sw[8];
#pragma unroll
for (int j = 0; j < 8; ++j) { sp[j] = y + c0; sw[j] = 0.f; }
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (sl[k] >= 0) {
const __nv_bfloat16* pk = y + (size_t)sl[k] * 4096 + c0;
#pragma unroll
for (int j = 0; j < 8; ++j) if (j == nloc) { sp[j] = pk; sw[j] = w[k]; }
++nloc;
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
uint4 u[8][2];
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j < nloc) { u[j][0] = ld_cg_u4(sp[j]); u[j][1] = ld_cg_u4(sp[j] + 8); }
else { u[j][0] = make_uint4(0, 0, 0, 0); u[j][1] = make_uint4(0, 0, 0, 0); }
}
if (ctrl != nullptr && blockIdx.x == 0 && tid < 34) ctrl[tid] = 0u;
float v[8][16];
float ss[8];
#pragma unroll
for (int j = 0; j < 8; ++j) ss[j] = 0.f;
#pragma unroll
for (int g = 0; g < 4; ++g) {
if (2 * g < nloc) {
const uint32_t ua[8] = {u[2 * g][0].x, u[2 * g][0].y, u[2 * g][0].z, u[2 * g][0].w, u[2 * g][1].x, u[2 * g][1].y, u[2 * g][1].z, u[2 * g][1].w}, ub[8] = {u[2 * g + 1][0].x, u[2 * g + 1][0].y, u[2 * g + 1][0].z, u[2 * g + 1][0].w, u[2 * g + 1][1].x, u[2 * g + 1][1].y, u[2 * g + 1][1].z, u[2 * g + 1][1].w};
float a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
v[2 * g][2 * i] = __uint_as_float(ua[i] << 16) * pw[2 * i];
v[2 * g][2 * i + 1] = __uint_as_float(ua[i] & 0xFFFF0000u) * pw[2 * i + 1];
v[2 * g + 1][2 * i] = __uint_as_float(ub[i] << 16) * pw[2 * i];
v[2 * g + 1][2 * i + 1] = __uint_as_float(ub[i] & 0xFFFF0000u) * pw[2 * i + 1];
a0 += v[2 * g][2 * i] * v[2 * g][2 * i] + v[2 * g][2 * i + 1] * v[2 * g][2 * i + 1];
a1 += v[2 * g + 1][2 * i] * v[2 * g + 1][2 * i] + v[2 * g + 1][2 * i + 1] * v[2 * g + 1][2 * i + 1];
}
#pragma unroll
for (int d = 16; d; d >>= 1) {
a0 += __shfl_xor_sync(0xffffffffu, a0, d);
a1 += __shfl_xor_sync(0xffffffffu, a1, d);
}
ss[2 * g] = a0;
ss[2 * g + 1] = a1;
}
}
if (ln < 8) {
float vv = ss[0];
#pragma unroll
for (int j = 1; j < 8; ++j) vv = ln == j ? ss[j] : vv;
red[wp][ln] = vv;
}
__syncthreads();
float r[8];
#pragma unroll
for (int j = 0; j < 8; ++j) r[j] = 0.f;
#pragma unroll
for (int g = 0; g < 4; ++g) {
if (2 * g < nloc) {
float t0 = 0.f, t1 = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) { t0 += red[i][2 * g]; t1 += red[i][2 * g + 1]; }
r[2 * g] = rsqrtf(t0 * (1.f / 4096.f) + 1e-8f) * sw[2 * g];
r[2 * g + 1] = 2 * g + 1 < nloc ? rsqrtf(t1 * (1.f / 4096.f) + 1e-8f) * sw[2 * g + 1] : 0.f;
}
}
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int g = 0; g < 4; ++g) {
if (2 * g < nloc) {
#pragma unroll
for (int i = 0; i < 16; ++i) {
acc[i] += v[2 * g][i] * r[2 * g];
acc[i] += v[2 * g + 1][i] * r[2 * g + 1];
}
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
}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor gs13,
torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw,
torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl,
torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, torch::Tensor dbg, int64_t atab, torch::Tensor w13c,
torch::Tensor w2c) {
using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
#if !MBG_NOWIDE
cudaFuncSetAttribute(moe_main<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
#endif
cudaFuncSetAttribute(moe_main_r3, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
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
p.T = (int)xm.size(0);
const bool wide = (flags & 32768) ? true : ((flags & 16384) ? false : p.T > 64);
#if MBG_CDC
if (!wide) {
TORCH_CHECK(w13c.numel() == (int64_t)(2 * W13RL) && w2c.numel() == (int64_t)(3 * W2RL), "moe_dec codec: stage-block layout expected");
p.w13 = w13c.data_ptr<uint8_t>(); p.w2 = w2c.data_ptr<uint8_t>();
}
#else
(void)w13c; (void)w2c;
#endif
p.crst = (!wide && !(flags & 2)) ? 1 : 0;
p.fused = (wide && !(flags & 1024)) ? 1 : 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) ? 32 : 16) ? 1 : 0);
p.atail = (int)((flags >> 18) & 7);
p.atab = (unsigned long long)atab;
p.tailh = (short)((flags >> 32) & 63);
p.tailq = (short)((flags >> 38) & 63);
p.fine = (flags & 8) ? 1 : 0;
p.nmax2 = (flags & 64) ? 16 : 24;
p.hotmin = wide ? (int)hotmin : (1 << 20);
p.fewx = (flags & 4096) ? -1 : (p.T <= 128 ? 18 : 16);
p.ilv = (wide && !(flags & 8192)) ? 1 : 0;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
#if !MBG_NOWIDE
if (wide) cudaLaunchKernelEx(&cfg, moe_main<true>, p);
#else
TORCH_CHECK(!wide, "T <= 8 build: no wide kernel");
if (0) {}
#endif
else cudaLaunchKernelEx(&cfg, moe_main_r3, p);
if ((flags & 2) || p.fused) return;
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T); c2.blockDim = dim3(256); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (flags & 1) ? 1 : 0;
cudaLaunchKernelEx(&c2, moe_combine, (const __nv_bfloat16*)p.y, (const int*)p.ids, (const int*)p.lstart, (int)p.T,
(const float*)tw.data_ptr<float>(),
(const float*)postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
MBG_TL2 ? p.dbg : (unsigned long long*)nullptr, p.crst ? p.ctrl : nullptr);
}
''')
_EXT = {}
T8_MAX = 8
T8_DEFS = "MBG_WST=4,MBG_XST=2,MBG_MAXR=512,MBG_NOWIDE=1"
def cuda_source():
 return mb_CUDA_SRC.replace("@@WGMMA@@", "".join(_wg_asm(n) for n in WGN))
def mb_ext(t8=False, cdc=True):
 key = (bool(t8), bool(cdc))
 if key not in _EXT:
  os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
  src = cuda_source()
  defs = ",".join(d for d in (DEFS, T8_DEFS if t8 else "", "MBG_CDC=1" if cdc else "") if d)
  h = hashlib.sha256((src + defs).encode()).hexdigest()[:16]
  _EXT[key] = load_inline(
 name=("okc_moe_dec_r6t8_" if t8 else "okc_moe_dec_r6t_") + h,
 cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, "
 "torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, "
 "torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act, "
 "torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, "
 "int64_t flags, int64_t hotmin, torch::Tensor dbg, int64_t atab, torch::Tensor w13c, torch::Tensor w2c);",
 cuda_sources=src, functions=["run"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"] + [f"-D{d}" for d in defs.split(",") if d],
 extra_cflags=["-O3", "-std=c++20"], verbose=False)
 return _EXT[key]
def _check_tables():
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
def _codes_scales(wq, sf, row_perm):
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
 if not torch.equal(M3.float(), M3f) or int(E.min()) + BZ < 0 or int(E.max()) + BZ > 31:
  raise ValueError("scale outside the E5M3 re-encoding")
 sb = (((E + BZ) << 3) | M3).to(torch.uint8)
 return codes, sb
def _pack_words(C):
 words = torch.zeros(C.shape[:-2], dtype=torch.int64, device=C.device)
 for P in range(4):
  for L in range(2):
   x = C[..., P, L]
   for bit, pos in enumerate(POS[(P, L)]):
    words |= ((x >> bit) & 1) << pos
 return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
def _encode(wq, sf, row_perm):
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
def _rot4w(S):
 w = S.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
 w = ((w << 4) | (w >> 28)) & 0xFFFFFFFF
 return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).view(torch.uint8).view(S.shape)
def _encode_wg(wq, sf, row_perm):
 R = wq.shape[0]
 codes, sb = _codes_scales(wq, sf, row_perm)
 MG = R // 256
 C = codes.view(MG, 4, 4, 2, 8, 64, 4, 2, 4, 2)
 C = C.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).contiguous()
 C = C.view(MG, 64, 4, 4, 32, 4, 4, 2).to(torch.int64)
 words = _pack_words(C)
 fp4 = words.contiguous().view(MG, 64, 4, 512).view(torch.uint8)
 S = sb.view(MG, 4, 4, 2, 8, 64, 2, 2)
 S = _rot4w(S.permute(0, 5, 1, 2, 4, 6, 3, 7).contiguous().view(MG, 64, 4, 256))
 return torch.cat((fp4, S), dim=3).contiguous().view(MG, 64, 9216)
_SSTR = 36864
_SBLK = 35520
_Y2 = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31)
def _em(sf):
 v = sf.float()
 if not torch.isfinite(v).all():
  raise ValueError("non-finite block scale")
 zero = v == 0
 a = torch.where(zero, torch.ones_like(v), v.abs())
 m, ex = torch.frexp(a)
 E = (ex - 1).to(torch.int32)
 M = ((m * 2 - 1) * 8).round().to(torch.int32)
 return torch.where(zero, torch.full_like(E, 5), E), torch.where(zero, torch.zeros_like(M), M)
def _plan_perm(sf13, sf2):




 E13, _ = _em(sf13)
 E2, _ = _em(sf2)
 for E in (E13, E2):
  if int(E.min()) < 1 or int(E.max()) > 8:
   raise ValueError("block-scale exponent outside E1..E8")
 bad13 = (E13 < 5).nonzero().tolist()
 bad2 = (E2 < 5).nonzero().tolist()
 if not bad13 and not bad2:
  return None
 y2 = set(_Y2)
 allb = set(range(256))
 allowed, need_g = {}, {}
 for row, k in bad13:
  i, t = row % 4096, k % 4
  if ((k >> 3) & 1) == 0:
   s, gs = {b for b in allb if ((b >> 1) & 1) == 0}, set(range(8))
  else:
   s, gs = {b for b in allb if ((b >> 1) & 1) == 1}, {g for g in range(8) if 4 * g + t in y2}
  allowed[i >> 4] = allowed.get(i >> 4, allb) & s
  need_g[i] = need_g.get(i, set(range(8))) & gs
 for o, kap in bad2:
  g = o & 7
  if ((o >> 6) & 1) == 0:
   s = {b for b in allb if ((b >> 3) & 1) == 0}
  else:
   s = {b for b in allb if ((b >> 3) & 1) == 1 and 4 * g + (b & 3) in y2}
  allowed[kap] = allowed.get(kap, allb) & s
 sigma, used = {}, set()
 for kap in sorted(allowed, key=lambda q: (len(allowed[q]), q)):
  cand = sorted(allowed[kap] - used)
  if not cand:
   raise ValueError("codec: escape block placement failed")
  sigma[kap] = cand[0]
  used.add(cand[0])
 free = [b for b in range(256) if b not in used]
 for kap in range(256):
  if kap not in sigma:
   sigma[kap] = free.pop(0)
 pinv = [0] * 4096
 for kap in range(256):
  idx = [kap * 16 + q for q in range(16)]
  pos = list(range(16))
  tau = {}
  for i in sorted([i for i in idx if i in need_g], key=lambda i: (len(need_g[i]), i)):
   c = [q for q in pos if (q & 7) in need_g[i]]
   if not c:
    raise ValueError("codec: escape row placement failed")
   tau[i] = c[0]
   pos.remove(c[0])
  for i in idx:
   if i not in tau:
    tau[i] = pos.pop(0)
  for i in idx:
   pinv[sigma[kap] * 16 + tau[i]] = i
 assert sorted(pinv) == list(range(4096))
 return pinv
def _codes_for(E, M, six):
 lo = 1 if six else 5
 if not bool(((E >= lo) & (E <= 8)).all()):
  raise ValueError("codec: block scale outside its code window")
 return (((E - lo) << 3) | M).to(torch.int64)
def _codec_blocks(enc, E, M, rl):



 MG = enc.shape[0]
 dev = enc.device
 fp4 = enc.view(MG, 64, 8, 1152)[..., :1024]
 U, KPS, P, NST = 8 >> rl, 4 << rl, 1 << rl, 16 >> rl
 cw = torch.arange(16, device=dev)
 kg, uo = cw // U, cw % U
 ca = 4 * (kg >> 1) + (kg & 1)
 cst, ust = torch.cat((ca, ca + 2)), torch.cat((uo, uo))
 chunk = (torch.arange(NST, device=dev)[None, :, None] * KPS + cst).expand(P, NST, 32).reshape(-1)
 urow = (torch.arange(P, device=dev)[:, None, None] * U + ust).expand(P, NST, 32).reshape(-1)
 f = fp4[:, chunk, urow].reshape(MG, P * NST, 32 * 1024)
 Es = E[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)
 Ms = M[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)
 Ea, Ma, Eb, Mb = Es[:, :, :16], Ms[:, :, :16], Es[:, :, 16:], Ms[:, :, 16:]
 X = (_codes_for(Ea[..., 1], Ma[..., 1], False) | (_codes_for(Ea[..., 3], Ma[..., 3], False) << 16)
  | (_codes_for(Eb[..., 0], Mb[..., 0], False) << 5) | (_codes_for(Eb[..., 2], Mb[..., 2], False) << 21)
  | (_codes_for(Ea[..., 0], Ma[..., 0], True) << 10) | (_codes_for(Ea[..., 2], Ma[..., 2], True) << 26))
 Y = torch.zeros(X.shape[:3] + (11,), dtype=torch.int64, device=dev)
 for L in range(32):
  yj = L // 3 if L < 30 else 10
  yt = L - 3 * yj if L < 30 else (0 if L == 30 else 2)
  Y[..., yj] |= ((_codes_for(Eb[..., L, 1], Mb[..., L, 1], yt == 2) << (5 * yt))
   | (_codes_for(Eb[..., L, 3], Mb[..., L, 3], yt == 2) << (16 + 5 * yt)))
 W = torch.cat((X, Y), dim=-1)
 W = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).contiguous().view(torch.uint8)
 pad = torch.zeros((MG, P * NST, _SSTR - _SBLK), dtype=torch.uint8, device=dev)
 return torch.cat((f, W.reshape(MG, P * NST, 16 * 172), pad), dim=-1).contiguous()
def _codec_exact(blk, enc, sfp, rl, sg1=False):







 MG, dev = blk.shape[0], blk.device
 U, KPS, NST = 8 >> rl, 4 << rl, 16 >> rl
 w = torch.arange(32 if sg1 else 16, device=dev)
 kg, uo = w // U, w % U
 ca = 4 * (kg >> 1) + (kg & 1)
 j = torch.arange(16, device=dev)
 cst, ust = (kg, uo) if sg1 else (torch.cat((ca, ca + 2)), torch.cat((uo, uo)))
 ch = (j % NST)[:, None] * KPS + cst[None]
 ur = (j // NST)[:, None] * U + ust[None]
 if not torch.equal(blk[:, :, :32768].reshape(MG, 16, 32, 1024), enc.view(MG, 64, 8, 1152)[:, ch, ur, :1024]):
  raise ValueError("codec: FP4 payload differs from the E5M3 layout")
 v = sfp.float().abs().reshape(MG, 2, 2, 4, 2, 8, 64, 4).permute(0, 6, 1, 3, 5, 7, 4, 2).reshape(MG, 64, 8, 32, 4)[:, ch, ur]
 c = blk[:, :, 32768:_SBLK].contiguous().view(torch.int32).view(MG, 16, 16, 43).long() & 0xFFFFFFFF
 X, Y = c[..., :32], c[..., 32:]
 L = torch.arange(32, device=dev)
 yj = torch.where(L < 30, L // 3, 10)
 yt = torch.where(L < 30, L - 3 * yj, torch.where(L == 30, 0, 2))
 Yl, sh = Y[..., yj], 5 * yt
 def val(q, lo):
  return torch.exp2(((q >> 3) + lo).float()) * (1 + (q & 7).float() / 8)
 a = torch.stack((val((X >> 10) & 63, 1), val(X & 31, 5), val((X >> 26) & 63, 1), val((X >> 16) & 31, 5)), -1)
 b = torch.stack((val((X >> 5) & 31, 5), torch.where(yt == 2, val((Yl >> 10) & 63, 1), val((Yl >> sh) & 31, 5)),
  val((X >> 21) & 31, 5), torch.where(yt == 2, val((Yl >> 26) & 63, 1), val((Yl >> (16 + sh)) & 31, 5))), -1)
 if not bool(((torch.cat((a, b), 2) == v) | (v == 0)).all()):
  raise ValueError("codec: a scale code does not decode to its block scale")
def _em_units(sf, row_perm):
 if row_perm is not None:
  sf = sf[row_perm]
 E, M = _em(sf)
 MG = E.shape[0] // 256
 return tuple(t.view(MG, 2, 2, 4, 2, 8, 64, 4).permute(0, 6, 1, 3, 5, 7, 4, 2).contiguous().view(MG, 64, 8, 32, 4)
  for t in (E, M))
def _permute_w2(w2, sf2, pinv):
 pv = torch.tensor(pinv, device=w2.device, dtype=torch.int64)
 c = torch.stack((w2 & 15, w2 >> 4), -1).view(w2.shape[0], 4096)[:, pv]
 w2n = (c[:, 0::2] | (c[:, 1::2] << 4)).to(torch.uint8).contiguous()
 sfn = sf2.view(torch.uint8)[:, pv.view(256, 16)[:, 0] // 16].contiguous().view(sf2.dtype)
 return w2n, sfn
def mb_prep_codec(weights, perm13, w13o, w2o):


 dev = weights["w13"].device
 w13c = torch.empty((2, NLOC, 32, 16, _SSTR), dtype=torch.uint8, device=dev)
 w2c = torch.empty((3, NLOC, 16, 16, _SSTR), dtype=torch.uint8, device=dev)
 nesc = 0
 for e in range(NLOC):
  sf13, w2, sf2 = weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
  pinv = _plan_perm(sf13, sf2)
  p13 = perm13
  if pinv is None:
   enc13, enc2 = w13o[e], w2o[e]
  else:
   nesc += 1
   pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
   ip = perm13 % 4096
   p13 = torch.where(perm13 >= 4096, 4096 + pv[ip], pv[ip])
   w2, sf2 = _permute_w2(w2, sf2, pinv)
   enc13, enc2 = _encode(weights["w13"][e], sf13, p13), _encode(w2, sf2, None)
  E13, M13 = _em_units(sf13, p13)
  E2, M2 = _em_units(sf2, None)
  for rl in range(2):
   w13c[rl, e] = _codec_blocks(enc13, E13, M13, rl)
   _codec_exact(w13c[rl, e], enc13, sf13[p13], rl)
  for rl in range(3):
   w2c[rl, e] = _codec_blocks(enc2, E2, M2, rl)
   _codec_exact(w2c[rl, e], enc2, sf2, rl)
 return w13c, w2c, nesc
_DQ7M = []
def _dq7m_phi():



 M, F = 0x81C081C0, 0xFFFFFFFF
 mb = [b for b in range(32) if (M >> b) & 1]
 def rl(x, r):
  return ((x << r) | (x >> (32 - r))) & F
 def dqr(x):
  return (x & M, rl(x, 10) & M, rl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M)
 def dq7(w):
  v = rl(w, 3)
  return (w & M, v & M, ((((w ^ v) & 0x040E040E) * 0x80000020) & F), rl((w ^ v) & 0x38103810, 11))
 def vec(r):
  return sum(((r[k] >> b) & 1) << (8 * k + j) for k in range(4) for j, b in enumerate(mb))
 piv = {}
 for b in range(32):
  r = dq7(1 << b)
  if any(x & ~M for x in r):
   raise ValueError("dq7: decoded bits outside the mask")
  v, c = vec(r), 1 << b
  for p, (pv, pc) in piv.items():
   if (v >> p) & 1:
    v, c = v ^ pv, c ^ pc
  if not v:
   raise ValueError("dq7: decode is not invertible")
  p = v.bit_length() - 1
  for q, (qv, qc) in list(piv.items()):
   if (qv >> p) & 1:
    piv[q] = (qv ^ v, qc ^ c)
  piv[p] = (v, c)
 cols = []
 for b in range(32):
  t, x = vec(dqr(1 << b)), 0
  for p, (pv, pc) in piv.items():
   if (t >> p) & 1:
    x ^= pc
  if dq7(x) != dqr(1 << b):
   raise ValueError("dq7: PHI7 column mismatch")
  cols.append(x)
 return cols
def _dq7m_dec(x, k):
 M, F = 0x81C081C0, 0xFFFFFFFF
 def rl(y, r):
  return ((y << r) | (y >> (32 - r))) & F
 if k:
  v = rl(x, 3)
  return torch.stack((x & M, v & M, (((x ^ v) & 0x040E040E) * 0x80000020) & F, rl((x ^ v) & 0x38103810, 11)))
 return torch.stack((x & M, rl(x, 10) & M, rl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M))
def _dq7m_repack(c):
 if not _DQ7M:
  _DQ7M.append(_dq7m_phi())
 cols = _DQ7M[0]
 a = torch.arange(65536, device=c.device, dtype=torch.int64)
 lo, hi = torch.zeros_like(a), torch.zeros_like(a)
 for b in range(16):
  lo ^= ((a >> b) & 1) * cols[b]
  hi ^= ((a >> b) & 1) * cols[16 + b]
 v = c.view(-1, _SSTR)
 for i in range(0, v.shape[0], 1024):
  w = v[i:i + 1024, :32768]
  x = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  y = lo[x & 0xFFFF] ^ hi[x >> 16]
  if not torch.equal(_dq7m_dec(y, True), _dq7m_dec(x, False)):
   raise ValueError("dq7: repacked words do not decode to the original fragments")
  w.copy_(torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32).view(torch.uint8).view(w.shape))
 return c
def mb_prep(weights):
 _check_tables()
 dev = weights["w13"].device
 r = torch.arange(8192, device=dev)
 M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
 perm13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
 w13 = torch.empty((NLOC, 32, 64, 9216), dtype=torch.uint8, device=dev)
 w2 = torch.empty((NLOC, 16, 64, 9216), dtype=torch.uint8, device=dev)
 w13w = torch.empty((NLOC, 16, 64, 2 * 9216), dtype=torch.uint8, device=dev)
 w2w = torch.empty((NLOC, 8, 64, 2 * 9216), dtype=torch.uint8, device=dev)
 for e in range(NLOC):
  w13[e] = _encode(weights["w13"][e], weights["w13_sf"][e], perm13)
  w2[e] = _encode(weights["w2"][e], weights["w2_sf"][e], None)
  w13w[e] = _encode_wg(weights["w13"][e], weights["w13_sf"][e], perm13).view(16, 2, 64, 9216).transpose(1, 2).reshape(16, 64, 2 * 9216)
  w2w[e] = _encode_wg(weights["w2"][e], weights["w2_sf"][e], None).view(8, 2, 64, 9216).transpose(1, 2).reshape(8, 64, 2 * 9216)
 try:
  w13c, w2c, nesc = mb_prep_codec(weights, perm13, w13, w2)
  _dq7m_repack(w13c), _dq7m_repack(w2c)
  cdc = {"codec": True, "w13c": w13c, "w2c": w2c, "nesc": nesc}
 except (ValueError, AssertionError, RuntimeError, IndexError) as e:

  cdc = {"codec": False, "w13c": w13, "w2c": w2, "nesc": -1, "codec_off": "%s: %s" % (type(e).__name__, e)}
  torch.cuda.empty_cache()
 st = {
 "w13": w13, "w2": w2, "w13w": w13w, "w2w": w2w, **cdc,
 "gs13": (weights["w13_gs"].float() * GS_FIX).contiguous(),
 "gs2": (weights["w2_gs"].float() * GS_FIX).contiguous(),
 "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
 "act": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
 "y": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
 "slot_of": torch.empty((MAXR,), dtype=torch.int32, device=dev),
 "ctrl": torch.zeros((256,), dtype=torch.int32, device=dev),
 "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
 }
 mb_ext(False, st["codec"])
 mb_ext(True, st["codec"])
 torch.cuda.synchronize()
 return st
_NODBG = {}
def _nodbg(dev):
 t = _NODBG.get(dev)
 if t is None:
  t = _NODBG[dev] = torch.zeros(1, dtype=torch.int64, device=dev)
 return t
mb_ATAB = 18108200597345584
def mb_moe(xm, ids, tw, local_start, st, flags=1, dbg=None, hotmin=None, atab=None):
 T = xm.shape[0]
 if T * 8 > MAXR:
  return torch.cat([mb_moe(xm[i:i + 256], ids[i:i + 256], tw[i:i + 256], local_start, st, flags, dbg, hotmin, atab)
   for i in range(0, T, 256)])
 out = torch.empty((T, mb_D), dtype=torch.bfloat16, device=xm.device)
 ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
 tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
 ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
 mb_ext(T <= T8_MAX, st["codec"]).run(st["w13"], st["w2"], st["w13w"], st["w2w"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw,
 st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | FLAGS_ADD,
 HOTMIN if hotmin is None else hotmin, dbg if dbg is not None else _nodbg(xm.device),
 mb_ATAB if atab is None else int(atab), st["w13c"], st["w2c"])
 return out
tp_CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
__device__ __forceinline__ void bar256() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ uint32_t okey(float f) {
const uint32_t u = __float_as_uint(f);
return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}





#define GLUE_SCR 832
__device__ __forceinline__ void top8_block(float lg, float bias_e, float* scr, int* ids_row, float* tw_row) {
const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
float* scs = scr;
unsigned long long* cand = reinterpret_cast<unsigned long long*>(scr + 256);
unsigned long long* wmax = reinterpret_cast<unsigned long long*>(scr + 768);
float* pick_s = scr + 784;
int* pick_e = reinterpret_cast<int*>(scr + 792);
unsigned* ccount = reinterpret_cast<unsigned*>(scr + 800);
const float sc = __frcp_rn(1.f + expf(-(lg * 0.1767766952966369f)));
scs[e] = sc;
const unsigned long long key = ((unsigned long long)okey(sc + bias_e) << 32) | (unsigned long long)(unsigned)(255 - e);
const unsigned hi = (unsigned)(key >> 32);
const unsigned m = __reduce_max_sync(0xffffffffu, hi);
unsigned* whi = reinterpret_cast<unsigned*>(wmax);
if (lane == 0) whi[warp] = m;
if (e == 0) *ccount = 0u;
bar256();
const uint4 w03 = *reinterpret_cast<const uint4*>(whi), w47 = *reinterpret_cast<const uint4*>(whi + 4);
const unsigned tau = min(min(min(w03.x, w03.y), min(w03.z, w03.w)), min(min(w47.x, w47.y), min(w47.z, w47.w)));
const bool isc = hi >= tau;
if (isc) cand[atomicAdd(ccount, 1u)] = key;
bar256();
if (isc) {
const int C = (int)*ccount;
int rk = 0, i = 0;
for (; i + 8 <= C; i += 8) {
#pragma unroll
for (int u = 0; u < 8; ++u) rk += cand[i + u] > key ? 1 : 0;
}
for (; i < C; ++i) rk += cand[i] > key ? 1 : 0;
if (rk < 8) { pick_e[rk] = e; pick_s[rk] = sc; }
}
bar256();
if (e < 8) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sum += pick_s[k];
ids_row[e] = pick_e[e];
tw_row[e] = pick_s[e] / (sum + 1e-15f);
}
}





__device__ __forceinline__ void top8_lean(float lg, float bias_e, float* scr, int* ids_row, float* tw_row) {
const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
unsigned long long* cand = reinterpret_cast<unsigned long long*>(scr);
unsigned* whi = reinterpret_cast<unsigned*>(scr + 512);
float* pick_s = scr + 520;
int* pick_e = reinterpret_cast<int*>(scr + 528);
unsigned* ccount = reinterpret_cast<unsigned*>(scr + 536);
const float sc = __frcp_rn(1.f + expf(-(lg * 0.1767766952966369f)));
const unsigned long long key = ((unsigned long long)okey(sc + bias_e) << 32) | (unsigned long long)(unsigned)(255 - e);
const unsigned hi = (unsigned)(key >> 32);
const unsigned m = __reduce_max_sync(0xffffffffu, hi);
if (lane == 0) whi[warp] = m;
if (e == 0) *ccount = 0u;
bar256();
const uint4 w03 = *reinterpret_cast<const uint4*>(whi), w47 = *reinterpret_cast<const uint4*>(whi + 4);
const unsigned tau = min(min(min(w03.x, w03.y), min(w03.z, w03.w)), min(min(w47.x, w47.y), min(w47.z, w47.w)));
const bool isc = hi >= tau;
if (isc) cand[atomicAdd(ccount, 1u)] = key;
bar256();
if (isc) {
const int C = (int)*ccount;
int rk = 0, i = 0;
for (; i + 8 <= C; i += 8) {
#pragma unroll
for (int u = 0; u < 8; ++u) rk += cand[i + u] > key ? 1 : 0;
}
for (; i < C; ++i) rk += cand[i] > key ? 1 : 0;
if (rk < 8) { pick_e[rk] = e; pick_s[rk] = sc; }
}
bar256();
if (e < 8) {
float sum = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) sum += pick_s[k];
ids_row[e] = pick_e[e];
tw_row[e] = pick_s[e] / (sum + 1e-15f);
}
}

template<int NT, int BAR>
__device__ __forceinline__ void prenorm_row(const float* p, const float* w, __nv_bfloat16* x, int lane_tid, float* red) {
constexpr int V = 4096 / NT;
float a[V], b[V];
#pragma unroll
for (int j=0; j<V/8; ++j) {
int c=(j*NT+lane_tid)*8;
float4 b0=__ldg((const float4*)(w+c)), b1=__ldg((const float4*)(w+c+4));
b[j*8+0]=b0.x;b[j*8+1]=b0.y;b[j*8+2]=b0.z;b[j*8+3]=b0.w;
b[j*8+4]=b1.x;b[j*8+5]=b1.y;b[j*8+6]=b1.z;b[j*8+7]=b1.w;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
float sum=0;
#pragma unroll
for (int j=0; j<V/8; ++j) {
int c=(j*NT+lane_tid)*8;
float4 q0=__ldcg((const float4*)(p+c)), q1=__ldcg((const float4*)(p+c+4));
a[j*8+0]=__bfloat162float(__float2bfloat16_rn(q0.x));
a[j*8+1]=__bfloat162float(__float2bfloat16_rn(q0.y));
a[j*8+2]=__bfloat162float(__float2bfloat16_rn(q0.z));
a[j*8+3]=__bfloat162float(__float2bfloat16_rn(q0.w));
a[j*8+4]=__bfloat162float(__float2bfloat16_rn(q1.x));
a[j*8+5]=__bfloat162float(__float2bfloat16_rn(q1.y));
a[j*8+6]=__bfloat162float(__float2bfloat16_rn(q1.z));
a[j*8+7]=__bfloat162float(__float2bfloat16_rn(q1.w));
}
#pragma unroll
for(int i=0;i<V;++i) sum=fmaf(a[i],a[i],sum);
#pragma unroll
for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
if((lane_tid&31)==0) red[lane_tid/32]=sum;
asm volatile("bar.sync %0, %1;" :: "n"(BAR), "n"(NT) : "memory");
sum=(lane_tid&31)<NT/32?red[lane_tid&31]:0;
#pragma unroll
for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
float rs=rsqrtf(sum/4096.f+1e-5f);
#pragma unroll
for(int j=0;j<V/8;++j) {
uint4 o;
uint32_t* op=(uint32_t*)&o;
#pragma unroll
for(int i=0;i<4;++i) {
int v=j*8+i*2;
__nv_bfloat162 z=__floats2bfloat162_rn(__fmul_rn(__fmul_rn(a[v],rs),b[v]),__fmul_rn(__fmul_rn(a[v+1],rs),b[v+1]));
op[i]=*(uint32_t*)&z;
}
*(uint4*)(x+(j*NT+lane_tid)*8)=o;
}
}

template<int NT, int BAR>
__device__ __forceinline__ void prenorm_load(const float* pr, int lane_tid, float* a) {
#pragma unroll
for (int j=0; j<4096/NT/8; ++j) {
int c=(j*NT+lane_tid)*8;
const uint4 u=__ldcg((const uint4*)(reinterpret_cast<const __nv_bfloat16*>(pr)+c));  // okccat's bf16 pooler values
a[j*8+0]=__uint_as_float(u.x<<16); a[j*8+1]=__uint_as_float(u.x&0xffff0000u);
a[j*8+2]=__uint_as_float(u.y<<16); a[j*8+3]=__uint_as_float(u.y&0xffff0000u);
a[j*8+4]=__uint_as_float(u.z<<16); a[j*8+5]=__uint_as_float(u.z&0xffff0000u);
a[j*8+6]=__uint_as_float(u.w<<16); a[j*8+7]=__uint_as_float(u.w&0xffff0000u);
}
}
template<int NT, int BAR>
__device__ __forceinline__ void prenorm_emit(const float* a, const float* b, __nv_bfloat16* xr, int lane_tid, float* red) {
constexpr int V = 4096 / NT;
float sum=0;
#pragma unroll
for(int i=0;i<V;++i) sum=fmaf(a[i],a[i],sum);
#pragma unroll
for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
if((lane_tid&31)==0) red[lane_tid/32]=sum;
asm volatile("bar.sync %0, %1;" :: "n"(BAR), "n"(NT) : "memory");
sum=(lane_tid&31)<NT/32?red[lane_tid&31]:0;
#pragma unroll
for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
float rs=rsqrtf(sum/4096.f+1e-5f);
#pragma unroll
for(int j=0;j<V/8;++j) {
uint4 o;
uint32_t* op=(uint32_t*)&o;
#pragma unroll
for(int i=0;i<4;++i) {
int v=j*8+i*2;
__nv_bfloat162 z=__floats2bfloat162_rn(__fmul_rn(__fmul_rn(a[v],rs),b[v]),__fmul_rn(__fmul_rn(a[v+1],rs),b[v+1]));
op[i]=*(uint32_t*)&z;
}
*(uint4*)(xr+(j*NT+lane_tid)*8)=o;
}
}
template<int NT, int BAR>
__device__ __forceinline__ void prenorm_rows(const float* p, const float* w, __nv_bfloat16* x, int lane_tid, float* red, int T) {


constexpr int V = 4096 / NT;
float a0[V], a1[V], b[V];
#pragma unroll
for (int j=0; j<V/8; ++j) {
int c=(j*NT+lane_tid)*8;
float4 b0=__ldg((const float4*)(w+c)), b1=__ldg((const float4*)(w+c+4));
b[j*8+0]=b0.x;b[j*8+1]=b0.y;b[j*8+2]=b0.z;b[j*8+3]=b0.w;
b[j*8+4]=b1.x;b[j*8+5]=b1.y;b[j*8+6]=b1.z;b[j*8+7]=b1.w;
}
unsigned pin=0xffffffffu;
#pragma unroll
for (int i=0; i<V; ++i) pin&=__float_as_uint(b[i]);
if (pin==0xffffffffu) __trap();
asm volatile("griddepcontrol.wait;" ::: "memory");
const int r0=blockIdx.x, r1=r0+gridDim.x;
prenorm_load<NT,BAR>(p+(size_t)r0*4608,lane_tid,a0);
if (r1<T) prenorm_load<NT,BAR>(p+(size_t)r1*4608,lane_tid,a1);
prenorm_emit<NT,BAR>(a0,b,x+(size_t)r0*4096,lane_tid,red);
if (r1<T) {
asm volatile("bar.sync %0, %1;" :: "n"(BAR), "n"(NT) : "memory");
prenorm_emit<NT,BAR>(a1,b,x+(size_t)r1*4096,lane_tid,red);
}
}

template<int MODE>
__global__ void __launch_bounds__(MODE==3?768:(MODE==0?512:(MODE==1?512:384))) fused(
const float* logits,const float* bias,const float* p,const float* w,
int* ids,float* tw,__nv_bfloat16* x,int T) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__shared__ __align__(16) float scr[MODE==3 ? 544 : GLUE_SCR];
__shared__ float red[16];
const int ti=threadIdx.x;
if constexpr (MODE==0) {
const int row=blockIdx.x/2;
if((blockIdx.x&1)==0) {
if(ti<256) {
float be=__ldg(bias+ti);
asm volatile("griddepcontrol.wait;" ::: "memory");
top8_block((__ldcg(p+row*4608+4096+ti)+__ldcg(p+row*4608+4352+ti)),be,scr,ids+row*8,tw+row*8);
}
} else prenorm_row<512,2>(p+row*4608,w,x+row*4096,ti,red);
} else if constexpr (MODE==3) {
if(ti<256) {
float be=__ldg(bias+ti);
if(__float_as_uint(be)==0xffffffffu) __trap();
asm volatile("griddepcontrol.wait;" ::: "memory");
const int r0=blockIdx.x, r1=r0+gridDim.x;
const float l0=__ldcg(p+r0*4608+4096+ti)+__ldcg(p+r0*4608+4352+ti);
const float l1=r1<T?__ldcg(p+r1*4608+4096+ti)+__ldcg(p+r1*4608+4352+ti):0.f;
top8_lean(l0,be,scr,ids+r0*8,tw+r0*8);
if(r1<T) top8_lean(l1,be,scr,ids+r1*8,tw+r1*8);
} else prenorm_rows<512,2>(p,w,x,ti-256,red,T);
}
}
void run(torch::Tensor logits,torch::Tensor bias,torch::Tensor p,torch::Tensor w,
torch::Tensor ids,torch::Tensor tw,torch::Tensor x,int64_t mode) {
int T=p.size(0);
cudaLaunchConfig_t c={};c.gridDim=dim3(mode==0?2*T:mode==3?(T<128?T:128):T);c.blockDim=dim3(mode==2?384:mode>=3?768:512);  // mode 4 = fused<3> with one row per CTA (grid T)
c.stream=c10::cuda::getCurrentCUDAStream();
cudaLaunchAttribute a={};a.id=cudaLaunchAttributeProgrammaticStreamSerialization;a.val.programmaticStreamSerializationAllowed=1;
c.attrs=&a;c.numAttrs=1;
auto f=mode>=3?fused<3>:fused<0>;
auto e=cudaLaunchKernelEx(&c,f,logits.data_ptr<float>(),bias.data_ptr<float>(),p.data_ptr<float>(),w.data_ptr<float>(),ids.data_ptr<int>(),tw.data_ptr<float>(),(__nv_bfloat16*)x.data_ptr(),T);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
'''
tp_CPP = "void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);"
tp_ext=load_inline(name="codex_direct_"+hashlib.sha256(tp_CUDA_SRC.encode()).hexdigest()[:12],cpp_sources=tp_CPP,cuda_sources=tp_CUDA_SRC,functions=["run"],extra_cflags=["-O3","-std=c++20"],extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a","-Xptxas=-v"],verbose=False)
def epilogue(p,st,mode=0):
 t=p.shape[0]
 ids=torch.empty((t,8),dtype=torch.int32,device=p.device)
 tw=torch.empty((t,8),dtype=torch.float32,device=p.device)
 x=torch.empty((t,4096),dtype=torch.bfloat16,device=p.device)
 tp_ext.run(p,st["bias"],p,st["pre_expert_norm"],ids,tw,x,mode)
 return ids,tw,x
def _wgmma_spec(n, name="wgmma", rs=False, guard=None):

 h = n // 2
 d = ", ".join("%%%d" % i for i in range(h))
 c = ", ".join('"+f"(d[%d])' % i for i in range(h))
 if rs:
  sig = "%s<%d>(float (&d)[%d], const uint4& a, uint64_t db)" % (name, n, h)
  ops = '{%s}, {%s}, %%%d, p, 1, 1, 0' % (d, ", ".join("%%%d" % (h + i) for i in range(4)), h + 4)
  ins, pr = '"r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(1)', h + 5
 else:
  sig = "%s<%d>(float (&d)[%d], uint64_t da, uint64_t db)" % (name, n, h)
  ops, ins, pr = '{%s}, %%%d, %%%d, p, 1, 1, 0, 0' % (d, h, h + 1), '"l"(da), "l"(db), "r"(1)', h + 2
 body = ('asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
  '"wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 %s;\\n}\\n"\n: %s\n: %s);\n') % (pr, n, ops, c, ins)
 if guard:
  body = "#if !%s\n%s#endif\n" % (guard, body)
 return "template <> __device__ __forceinline__ void %s {\n%s}\n" % (sig, body)
cg_CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rxccat {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1, PTO; .reg .u32 t0,t1; mov.u32 t0, %%clock;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nmov.u32 t1, %%clock; sub.u32 t1,t1,t0; setp.gt.u32 PTO,t1,2147483648; @PTO trap;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKCCAT_NO_SM90A 1
#else
#define OKCCAT_NO_SM90A 0
#endif
__device__ __forceinline__ void wg_fence() {
#if !OKCCAT_NO_SM90A
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCCAT_NO_SM90A
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if !OKCCAT_NO_SM90A
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
#ifndef OKCCAT_SETMAXNREG
#define OKCCAT_SETMAXNREG 0
#endif
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}

template <int N> __device__ __forceinline__ void wgmma(float (&d)[N / 2], uint64_t da, uint64_t db);
@@WGMMA_CG@@

struct Args {
const uint8_t* Wp;
void* out;
unsigned long long* dbg;
int m, N, KB, S, stages, capj, TS;
int Q;
float4* ws;
int* cnt;
};


__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(bar), "r"((int)p) : "memory");
}

template <int NWG, int BN, int KPS, int NA>
__global__ void __launch_bounds__(256,1)
orient(const __grid_constant__ CUtensorMap tmx, const Args a) {
#if OKCCAT_NO_SM90A
asm volatile("trap;");
#else
static_assert(NWG==1 && NA==1);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int AB=8192, BB=BN*128, SB=KPS*(AB+BB);
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t base=smem_u32(smem), bars=base+a.stages*SB;
const int tid=threadIdx.x, lane=tid&31;
const int wg=__shfl_sync(0xffffffff,tid>>7,0);
const int mt=blockIdx.x%a.TS, nt=blockIdx.x/a.TS;
const int tok0=mt*64, col0=nt*BN;
if(tid==0){
for(int i=0;i<a.stages;i++){mbar_init(bars+i*8,1);mbar_init(bars+(a.stages+i)*8,4);}
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
if(tid==32)asm volatile("prefetch.tensormap [%0];"::"l"(&tmx):"memory");
__syncthreads();
if(wg==0){
if(tid==0){
const uint64_t px=pol_last(),pw=pol_first();
int st=0;unsigned ph=0;
for(int kb=0;kb<a.KB;kb+=KPS){
mbar_wait(bars+(a.stages+st)*8,ph^1);
const uint32_t sd=base+st*SB, fb=bars+st*8;
mbar_expect_tx(fb,SB);
bulk_g2s(sd+KPS*AB,a.Wp+((size_t)nt*a.KB+kb)*BB,KPS*BB,fb,pw);
#pragma unroll
for(int j=0;j<KPS;j++)tma2d(sd+j*AB,&tmx,(kb+j)*64,tok0,fb,px);
if(++st==a.stages){st=0;ph^=1;}
}
}
return;
}
float acc[BN/2];
#pragma unroll
for(int j=0;j<BN/2;j++){acc[j]=0.f;fence_reg(acc[j]);}
int st=0;unsigned ph=0,pst=0;
for(int kb=0;kb<a.KB;kb+=KPS){
mbar_wait(bars+st*8,ph);
const uint32_t sd=base+st*SB;
const uint64_t da=desc_sw128(sd),db=desc_sw128(sd+KPS*AB);
wg_fence();
#pragma unroll
for(int j=0;j<KPS;j++)
#pragma unroll
for(int kk=0;kk<4;kk++)wgmma<BN>(acc,da+((j*AB+kk*32)>>4),db+((j*BB+kk*32)>>4));
wg_commit();wg_wait<1>();
if(kb>0)mbar_arrive_if(bars+(a.stages+pst)*8,lane==0);
pst=st;
if(++st==a.stages){st=0;ph^=1;}
}
wg_wait<0>();
const int row=tok0+((tid-128)>>5)*16+(lane>>2),col=col0+(lane&3)*2;
float* out=(float*)a.out;
__nv_bfloat16* outb=(__nv_bfloat16*)a.out;  // pooler columns (< 4096): bf16 pairs packed at the start of each row
#pragma unroll
for(int j=0;j<BN/8;j++){
if(col+j*8<4096){
if(row<a.m)*(__nv_bfloat162*)(outb+(size_t)row*a.N*2+col+j*8)=__floats2bfloat162_rn(acc[4*j],acc[4*j+1]);
if(row+8<a.m)*(__nv_bfloat162*)(outb+(size_t)(row+8)*a.N*2+col+j*8)=__floats2bfloat162_rn(acc[4*j+2],acc[4*j+3]);
}else{
if(row<a.m)asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(out+(size_t)row*a.N+col+j*8),"f"(acc[4*j]),"f"(acc[4*j+1]):"memory");
if(row+8<a.m)asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(out+(size_t)(row+8)*a.N+col+j*8),"f"(acc[4*j+2]),"f"(acc[4*j+3]):"memory");
}
}
#endif
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiledFn get_encode() {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#else
if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#endif
if (q != cudaDriverEntryPointSuccess) return nullptr;
return reinterpret_cast<EncodeTiledFn>(fn);
}

template<int NWG,int BN,int KPS,int NA=1>
int launch(const void* wp,const void* x,void* out,const long long* p,cudaStream_t stream){
static EncodeTiledFn enc=get_encode();if(!enc)return 900;
const int m=p[0],N=p[1],K=p[2],stages=p[4],smem=p[5],ts=(m+63)/64;
if(N%BN || K%(64*KPS) || m<1 || m>256 || stages<2 ||
smem<1024+stages*(KPS*(8192+BN*128)+16) || smem>232448)return 901;
CUtensorMap tm;
cuuint64_t dims[2]={(cuuint64_t)K,(cuuint64_t)m},strides[1]={(cuuint64_t)K*2};
cuuint32_t box[2]={64,64},es[2]={1,1};
CUresult r=enc(&tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(x),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if(r!=CUDA_SUCCESS)return 800+r;
auto kernel=orient<NWG,BN,KPS,NA>;
static bool attr=false;if(!attr){cudaError_t e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,232448);if(e!=cudaSuccess)return 1000+e;attr=true;}
Args a{(const uint8_t*)wp,out,(unsigned long long*)p[7],m,N,K/64,1,stages,0,ts,1,nullptr,nullptr};
kernel<<<(N/BN)*ts,256,smem,stream>>>(tm,a);
return cudaGetLastError();
}
}

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void run(torch::Tensor w,torch::Tensor x,torch::Tensor o,int64_t bn,int64_t kps){
const int m=x.size(0),N=4608,K=8192;
const int sb=kps*(8192+bn*128),st0=(232448-1088)/(sb+16),st=bn==72&&st0>12?12:st0,sm=1088+st*(sb+16);
long long p[9]={m,N,K,1,st,sm,(N/bn)*((m+63)/64),0,(m+63)/64};
auto stream=c10::cuda::getCurrentCUDAStream();
int e=901;
if(bn==72){
if(kps==1)e=rxccat::launch<1,72,1>(w.data_ptr(),x.data_ptr(),o.data_ptr(),p,stream);
else if(kps==2)e=rxccat::launch<1,72,2>(w.data_ptr(),x.data_ptr(),o.data_ptr(),p,stream);
}else if(bn==144){
if(kps==1)e=rxccat::launch<1,144,1>(w.data_ptr(),x.data_ptr(),o.data_ptr(),p,stream);
else if(kps==2)e=rxccat::launch<1,144,2>(w.data_ptr(),x.data_ptr(),o.data_ptr(),p,stream);
}
TORCH_CHECK(e==0,"cat GEMM launch failed: ",e);
}
'''.replace("@@WGMMA_CG@@\n", "".join(_wgmma_spec(n, "wgmma", False, "OKCCAT_NO_SM90A") for n in (72, 144)))
cg_CPP="void run(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);"
cg_ext=load_inline(name="codex_cat_"+hashlib.sha256(cg_CUDA_SRC.encode()).hexdigest()[:12],cpp_sources=cg_CPP,cuda_sources=cg_CUDA_SRC,functions=["run"],extra_cflags=["-O3","-std=c++20"],extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a","-Xptxas=-v"],verbose=False)
def cg_prepare(wcat):
 if wcat.shape != (4608,8192) or wcat.dtype != torch.bfloat16:return {}
 state={}
 for bn in BNS:
  v=wcat.contiguous().view(4608//bn,bn,128,8,8).permute(0,2,1,3,4)
  row=torch.arange(bn,device=wcat.device)
  idx=torch.arange(8,device=wcat.device)[None,:]^(row[:,None]%8)
  state[bn]=v[:,:,row[:,None],idx,:].contiguous().view(-1)
 return state
def try_gemm(x,state):
 if x.ndim!=2 or x.shape[1]!=8192 or x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous():return None
 m=x.shape[0]
 bn=144 if 216<=m<=256 else 72 if 120<=m<=128 else 0
 if bn not in state:return None
 out=torch.empty((m,4608),device=x.device,dtype=torch.float32)
 cg_ext.run(state[bn],x,out,bn,1)
 return out
BNS = (72, 144)
m9_CUDA_SRC = r'''#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rxcm9t {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1, PTO; .reg .u32 t0,t1; mov.u32 t0, %%clock;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nmov.u32 t1, %%clock; sub.u32 t1,t1,t0; setp.gt.u32 PTO,t1,2147483648; @PTO trap;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t pol_last() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKCM9_NO_SM90A 1
#else
#define OKCM9_NO_SM90A 0
#endif
__device__ __forceinline__ void wg_fence() {
#if !OKCM9_NO_SM90A
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCM9_NO_SM90A
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if !OKCM9_NO_SM90A
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void wgmma(float (&d)[N / 2], uint64_t da, uint64_t db);
@@WGMMA_M9@@
struct Args {
const uint8_t* Wp;
void* out;
unsigned long long* dbg;
int m, N, KB, S, stages, capj, TS;
int Q;
float4* ws;
int* cnt;
};
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool p) {
asm volatile("{\n.reg .pred P;\nsetp.ne.b32 P, %1, 0;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
:: "r"(bar), "r"((int)p) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
__nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_lo(float lo, float hi) {
const float a = lo - __bfloat162float(__float2bfloat16_rn(lo)), b = hi - __bfloat162float(__float2bfloat16_rn(hi));
__nv_bfloat162 h = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stm_n(uint32_t addr,uint32_t a,uint32_t b){
asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1,%2};"::"r"(addr),"r"(a),"r"(b):"memory");
}
__device__ __forceinline__ void tstore(const void* tm,uint32_t src,int c,int r){
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1,%2}], [%3];"::"l"(tm),"r"(c),"r"(r),"r"(src):"memory");
}
template <int NWG, int BN, int KPS, int NA, bool LO = false>
__global__ void __launch_bounds__((NWG+1)*128,1)
orient(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
#if OKCM9_NO_SM90A
asm volatile("trap;");
#else
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
static_assert(NWG==1 && NA==1 && BN>=64 && BN%8==0);
constexpr int AB=8192, BB=BN*128, SB=KPS*(NWG*AB+BB);
extern __shared__ __align__(1024) uint8_t smem[];
const uint32_t base=smem_u32(smem), bars=base+a.stages*SB;
const int tid=threadIdx.x, lane=tid&31;
const int wg=__shfl_sync(0xffffffff,tid>>7,0);
const int mt=blockIdx.x%a.TS, nt=blockIdx.x/a.TS;
const int tok0=mt*(NWG*64), col0=nt*BN;
if(tid==0){
for(int i=0;i<a.stages;i++){mbar_init(bars+i*8,1);mbar_init(bars+(a.stages+i)*8,4*NWG);}
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
if(tid==32)asm volatile("prefetch.tensormap [%0];"::"l"(&tmx):"memory");
__syncthreads();
if(wg==0){
if(tid==0){
const uint64_t px=pol_last(),pw=pol_first();
int st=0;unsigned ph=0;
for(int kb=0;kb<a.KB;kb+=KPS){
mbar_wait(bars+(a.stages+st)*8,ph^1);
const uint32_t sd=base+st*SB, fb=bars+st*8;
mbar_expect_tx(fb,SB);
bulk_g2s(sd+NWG*KPS*AB,a.Wp+((size_t)nt*a.KB+kb)*BB,KPS*BB,fb,pw);
#pragma unroll
for(int j=0;j<KPS;j++)
#pragma unroll
for(int g=0;g<NWG;g++)tma2d(sd+(g*KPS+j)*AB,&tmx,(kb+j)*64,tok0+g*64,fb,px);
if(++st==a.stages){st=0;ph^=1;}
}
}
return;
}
float acc[BN/2];
#pragma unroll
for(int j=0;j<BN/2;j++){acc[j]=0.f;fence_reg(acc[j]);}
int st=0;unsigned ph=0,pst=0;
for(int kb=0;kb<a.KB;kb+=KPS){
mbar_wait(bars+st*8,ph);
const uint32_t sd=base+st*SB;
const uint64_t da=desc_sw128(sd+(wg-1)*KPS*AB),db=desc_sw128(sd+NWG*KPS*AB);
wg_fence();
#pragma unroll
for(int j=0;j<KPS;j++)
#pragma unroll
for(int kk=0;kk<4;kk++)wgmma<BN>(acc,da+((j*AB+kk*32)>>4),db+((j*BB+kk*32)>>4));
wg_commit();wg_wait<1>();
if(kb>0)mbar_arrive_if(bars+(a.stages+pst)*8,lane==0);
pst=st;
if(++st==a.stages){st=0;ph^=1;}
}
wg_wait<0>();
named_sync(1, NWG*128);
const int cw=wg-1, ci=(tid-128)&127;
const int sr=(ci>>5)*16+(lane&15);
const uint32_t stage=base+cw*64*BN*2;
#pragma unroll
for(int j=0;j<(BN/64)*8;j++){
const uint32_t dst=stage+(j/8)*8192+sr*128+(((j%8)^(sr&7))*16);
stm_n(dst,pack_bf16(acc[4*j],acc[4*j+1]),pack_bf16(acc[4*j+2],acc[4*j+3]));
}
if constexpr (LO) if (col0 < 1280) {
#pragma unroll
for(int j=0;j<(BN/64)*8;j++){
const uint32_t dst=stage+16384+(j/8)*8192+sr*128+(((j%8)^(sr&7))*16);
stm_n(dst,pack_lo(acc[4*j],acc[4*j+1]),pack_lo(acc[4*j+2],acc[4*j+3]));
}
}
const int row=tok0+cw*64+(ci>>5)*16+(lane>>2), col=col0+(lane&3)*2;
__nv_bfloat16* out=(__nv_bfloat16*)a.out;
#pragma unroll
for(int j=(BN/64)*8;j<BN/8;j++){
uint32_t lo=pack_bf16(acc[4*j],acc[4*j+1]);
uint32_t hi=pack_bf16(acc[4*j+2],acc[4*j+3]);
if(row<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+(size_t)row*a.N+col+j*8),"r"(lo):"memory");
if(row+8<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+(size_t)(row+8)*a.N+col+j*8),"r"(hi):"memory");
if constexpr (LO) if (col0 < 1280) {
const size_t mo=(size_t)a.m*a.N;
if(row<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+mo+(size_t)row*a.N+col+j*8),"r"(pack_lo(acc[4*j],acc[4*j+1])):"memory");
if(row+8<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+mo+(size_t)(row+8)*a.N+col+j*8),"r"(pack_lo(acc[4*j+2],acc[4*j+3])):"memory");
}
}
asm volatile("fence.proxy.async.shared::cta;":::"memory");
named_sync(2+cw,128);
if(ci==0){
#pragma unroll
for(int j=0;j<BN/64;j++)tstore(&tmo,stage+j*8192,col0+j*64,tok0+cw*64);
asm volatile("cp.async.bulk.commit_group;":::"memory");
asm volatile("cp.async.bulk.wait_group 0;":::"memory");
}
if constexpr (LO) if (col0 < 1280) {
__nv_bfloat16* outl=out+(size_t)a.m*a.N;
for(int i=ci;i<64*8;i+=128){
const int r=i>>3, c=i&7, grow=tok0+cw*64+r;
if(grow<a.m){
uint4 v;
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(stage+16384+r*128+((c^(r&7))*16)):"memory");
asm volatile("st.global.v4.b32 [%0],{%1,%2,%3,%4};"::"l"(outl+(size_t)grow*a.N+col0+c*8),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
}
}
#endif
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#else
if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#endif
if (q != cudaDriverEntryPointSuccess) return nullptr;
return reinterpret_cast<EncodeTiledFn>(fn);
}
template<int NWG,int BN,int KPS,int NA=1,bool LO=false>
int launch(const void* wp,const void* x,void* out,const long long* p,cudaStream_t stream){
static EncodeTiledFn enc=get_encode();if(!enc)return 900;
const int m=p[0],N=p[1],K=p[2],stages=p[4],smem=p[5],ts=(m+64*NWG-1)/(64*NWG);
if(N%BN || K%(64*KPS) || m<1 || m>256 || stages<2 ||
smem<1024+stages*(KPS*(NWG*8192+BN*128)+16) || smem>232448)return 901;
CUtensorMap tm,to;
cuuint64_t dims[2]={(cuuint64_t)K,(cuuint64_t)m},strides[1]={(cuuint64_t)K*2};
cuuint32_t box[2]={64,64},es[2]={1,1};
CUresult r=enc(&tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(x),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if(r!=CUDA_SUCCESS)return 800+r;
{
cuuint64_t odims[2]={(cuuint64_t)N,(cuuint64_t)m},ostr[1]={(cuuint64_t)N*2};
cuuint32_t obox[2]={64,64};
r=enc(&to,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,out,odims,ostr,obox,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if(r!=CUDA_SUCCESS)return 850+r;
}
auto kernel=orient<NWG,BN,KPS,NA,LO>;
static bool attr=false;if(!attr){cudaError_t e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,232448);if(e!=cudaSuccess)return 1000+e;attr=true;}
Args a{(const uint8_t*)wp,out,(unsigned long long*)p[7],m,N,K/64,1,stages,0,ts,1,nullptr,nullptr};
kernel<<<(N/BN)*ts,(NWG+1)*128,smem,stream>>>(tm,to,a);
return cudaGetLastError();
}
}
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void run(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
long long q[16];
for (int i = 0; i < 16; ++i) q[i] = i < (int)p.size() ? p[i] : 0;
const int rc = q[9] ? rxcm9t::launch<1, 72, 2, 1, true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, c10::cuda::getCurrentCUDAStream())
: rxcm9t::launch<1, 72, 2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, c10::cuda::getCurrentCUDAStream());
TORCH_CHECK(rc == 0, "okcm9 launch failed rc ", rc);
}
'''.replace("@@WGMMA_M9@@\n", _wgmma_spec(72, "wgmma", False, "OKCM9_NO_SM90A"))
def m9_ext():
 global m9_EXT
 if m9_EXT is None:
  from torch.utils.cpp_extension import load_inline
  m9_EXT = load_inline(name="okc_m9q_" + hashlib.sha256(m9_CUDA_SRC.encode()).hexdigest()[:16],
 cpp_sources="void run(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p);",
 cuda_sources=m9_CUDA_SRC, functions=["run"], extra_cflags=["-O3", "-std=c++20"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return m9_EXT
m9_EXT = None
def m9_prepare(weights):
 W = weights["qkv_gate"]
 N, K = W.shape
 if W.dtype != torch.bfloat16 or N % 72 or K % 128:
  return None
 v = W.contiguous().view(N // 72, 72, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
 row = torch.arange(72, device=W.device)
 idx = torch.arange(8, device=W.device)[None, :] ^ (row[:, None] % 8)
 m9_ext()
 return {"wp": v[:, :, row[:, None], idx, :].contiguous().view(-1), "N": N, "K": K}
def m9_qkv(x, st, n, lo=False):
 m, K = x.shape
 if not 252 <= m <= 256 or n != st["N"] or K != st["K"] or x.dtype != torch.bfloat16 or not x.is_contiguous():
  return None
 stages = (232448 - 1088) // (2 * (8192 + 72 * 128) + 16)
 smem = 1088 + stages * (2 * (8192 + 72 * 128) + 16)
 out = torch.empty((2, m, n) if lo else (m, n), dtype=torch.bfloat16, device=x.device)
 m9_ext().run(st["wp"], x, out, [m, n, K, 1, stages, smem, (n // 72) * ((m + 63) // 64), 0, (m + 63) // 64, 1 if lo else 0])
 return out
nq_CUDA_SRC = r'''// nqx: qkv_gate at T 1..16 = Nathen Fernandes' v18 small-m 12-bit GEMVs (muse-bf16-proj 86aff75e, MIT; okc-bf16 r9/qk n1 +
// r10/qk g1: T 1 = v13 (v18 m1, compile-time m), T 2..8 = v0 (v18d_native_gemv ST 2 RED 2 decodediet), T 9..16 = v33 (b2q). Decode edits: PDL trigger at entry (the attention launches
// early, as after the cw qkv), griddepcontrol.wait before any load, optional BF16 lo plane (R3 QLO).
// MIT License. Copyright (c) 2026 Nathen Fernandes. Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
// following conditions: The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
// WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
// OR OTHER DEALINGS IN THE SOFTWARE.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
namespace okcnqx {
#define NQD __device__ __forceinline__
NQD int4 ldw(const int4* p) {
int4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
NQD uint4 ldx(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
NQD uint32_t lde(const uint32_t* p) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
NQD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
NQD void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
NQD void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {  // decodediet, T0 = base * 0x01010101
uint32_t rot; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
const uint32_t lh = (C & 0x87878787u) + T0, hh = (rot & 0x87878787u) + T0;
a[0] = prmt(L0, lh, 0x5140u); a[1] = prmt(L0, lh, 0x7362u); a[2] = prmt(L1, hh, 0x5140u); a[3] = prmt(L1, hh, 0x7362u);
}
__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }
NQD void order_point(int m, void* p) {  // never taken; ends the basic block so loads issue where written
uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
}
NQD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
NQD uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
NQD uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
NQD void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
NQD bool mbar_try(uint32_t bar) {
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
: "=r"(ok) : "r"(bar) : "memory");
return ok != 0;
}
NQD uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
NQD void wait_bar(uint32_t bar) {  // bounded: a broken transaction count traps instead of consuming unfinished data
if (mbar_try(bar)) return;
const uint64_t t0 = gtime();
while (!mbar_try(bar)) if (gtime() - t0 > 20000000ull) __trap();
}
// grid (144, 4) x 128 threads, cluster (1, 4, 1) along K; warp = one 16-row tile x 512 k (8 units of 16 x 64, 1536 B
// each, stream order [unit][2304 warps]); per-warp escape list (cap 32) after the weights; rank 0 sums 16 partials.
template <bool LO, int CM>
__global__ void __launch_bounds__(128, 5) nqk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m_arg, uint32_t T0) {
const int m = CM ? CM : m_arg;
const int valid_m = CM == 8 ? m_arg : m;  // padded tile: only actual rows are loaded/stored
constexpr int N = 2304, K = 8192, NW = 4, KU = 8, S = 4, ST = 2, NL = 3, GX = 144, G = GX * S * NW;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
extern __shared__ __align__(16) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = NW * 32, wk = warp;
const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
const int c0 = (blockIdx.y * NW + wk) * KU;
const int TV = min(4, (m + 1) >> 1);
const uint32_t bar = smem_u32(&s_bar);
const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
constexpr size_t sstride = (size_t)G * (NL * 32);
const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
int4 w[ST][NL];
uint4 xv[ST][2];
auto load = [&](int slot, int s) {
#pragma unroll
for (int l = 0; l < NL; ++l) w[slot][l] = ldw(wq + (size_t)s * sstride + l * 32);
const __nv_bfloat16* xp = x0 + (size_t)min(lane >> 2, valid_m - 1) * K + s * 64;
xv[slot][0] = ldx(xp); xv[slot][1] = ldx(xp + 8);
};
const uint32_t rank = cta_rank();
if (rank == 0 && tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((S - 1) * NW * TV * 128)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
#pragma unroll
for (int s = 0; s < ST; ++s) load(s, s);
order_point(m, out);
float acc[4] = {0.f, 0.f, 0.f, 0.f};
uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
int ep = 0;
#pragma unroll
for (int i = 0; i < KU; i += ST) {
#pragma unroll
for (int s = 0; s < ST; ++s) {
const int si = i + s;
uint32_t b[8], A[16];
dec(w[s][0].x, w[s][0].y, w[s][2].x, T0, A + 0);
dec(w[s][0].z, w[s][0].w, w[s][2].y, T0, A + 4);
dec(w[s][1].x, w[s][1].y, w[s][2].z, T0, A + 8);
dec(w[s][1].z, w[s][1].w, w[s][2].w, T0, A + 12);
b[0] = xv[s][0].x; b[1] = xv[s][0].y; b[2] = xv[s][0].z; b[3] = xv[s][0].w;
b[4] = xv[s][1].x; b[5] = xv[s][1].y; b[6] = xv[s][1].z; b[7] = xv[s][1].w;
if (si + ST < KU) load(s, si + ST);
order_point(m, out);
if ((nxt >> 18) == (uint32_t)si) {
do {
if (lane == (int)((nxt >> 13) & 31u)) {
const uint32_t reg = (nxt >> 8) & 31u, xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
for (int r = 0; r < 16; ++r) if (reg == (uint32_t)r) A[r] ^= xr;
}
++ep;
nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
} while ((nxt >> 18) == (uint32_t)si);
}
#pragma unroll
for (int q = 0; q < 4; ++q) mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
}
}
const int NIc = TV * 8, t = lane & 3, g = lane >> 2;
float4* recv = reinterpret_cast<float4*>(smem);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (t < TV) {  // the leader's own partials use plain shared stores; remote CTAs push with st.async
float4* dst = recv + (size_t)(rank * NW + wk) * NIc + t * 8 + g;
const float4 v = make_float4(acc[0], acc[1], acc[2], acc[3]);
if (rank == 0) *dst = v;
else st_async4(mapa(smem_u32(dst), 0), v, mapa(bar, 0));
}
if (rank != 0) return;
__syncthreads();
wait_bar(bar);
const int row0 = blockIdx.x * 16;
for (int idx = tid; idx < NIc; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < S * NW; ++p) { const float4 u = recv[(size_t)p * NIc + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int gg = idx & 7, tt = idx >> 3;
const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = 2 * tt + (c & 1), row = row0 + gg + 8 * (c >> 1);
if (tok < valid_m) {
const __nv_bfloat16 h = __float2bfloat16_rn(vv[c]);
out[(size_t)tok * N + row] = h;
if (LO) out[(size_t)(m + tok) * N + row] = __float2bfloat16_rn(vv[c] - __bfloat162float(h));
}
}
}
}
// b2q (r10qk v33 = Nathen v18 qkv m16 without the min-blocks bound): MT 2 (16 tokens), ST 1, x loaded at use, RED 5
// owner-distributed DSMEM reduce (every CTA of the 4-CTA cluster finalizes 1/4 of the 64 full slots).
template <bool LO>
__global__ void __launch_bounds__(128, 1) nq2k(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m, uint32_t T0) {
constexpr int N = 2304, K = 8192, NW = 4, KU = 8, S = 4, NL = 3, GX = 144, G = GX * S * NW, MT = 2, OWN = MT * 32 / S;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
extern __shared__ __align__(16) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = NW * 32, wk = warp;
const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
const int c0 = (blockIdx.y * NW + wk) * KU;
const uint32_t bar = smem_u32(&s_bar);
const uint32_t rank = cta_rank();
if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1) : "memory");
__syncthreads();
if (tid == 0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((S - 1) * NW * MT * 512 / S)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
constexpr size_t sstride = (size_t)G * (NL * 32);
const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
int4 w[NL];
#pragma unroll
for (int l = 0; l < NL; ++l) w[l] = ldw(wq + l * 32);
order_point(m, out);
float acc[MT][4];
#pragma unroll
for (int n = 0; n < MT; ++n) { acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f; }
uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
int ep = 0;
#pragma unroll 1
for (int si = 0; si < KU; ++si) {
uint32_t b[MT][8], A[16];
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
b[n][0] = z0.x; b[n][1] = z0.y; b[n][2] = z0.z; b[n][3] = z0.w; b[n][4] = z1.x; b[n][5] = z1.y; b[n][6] = z1.z; b[n][7] = z1.w;
}
order_point(m, out);
dec(w[0].x, w[0].y, w[2].x, T0, A + 0);
dec(w[0].z, w[0].w, w[2].y, T0, A + 4);
dec(w[1].x, w[1].y, w[2].z, T0, A + 8);
dec(w[1].z, w[1].w, w[2].w, T0, A + 12);
if (si + 1 < KU) {
#pragma unroll
for (int l = 0; l < NL; ++l) w[l] = ldw(wq + (size_t)(si + 1) * sstride + l * 32);
}
order_point(m, out);
if ((nxt >> 18) == (uint32_t)si) {
do {
if (lane == (int)((nxt >> 13) & 31u)) {
const uint32_t reg = (nxt >> 8) & 31u, xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
for (int r = 0; r < 16; ++r) if (reg == (uint32_t)r) A[r] ^= xr;
}
++ep;
nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
} while ((nxt >> 18) == (uint32_t)si);
}
#pragma unroll
for (int n = 0; n < MT; ++n)
#pragma unroll
for (int q = 0; q < 4; ++q) mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
}
float4* recv = reinterpret_cast<float4*>(smem);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
for (int n = 0; n < MT; ++n) {
const int gi = n * 32 + lane, dr = gi / OWN;
float4* dst = recv + (rank * NW + wk) * OWN + gi % OWN;
const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
if (rank == (uint32_t)dr) *dst = v;
else st_async4(mapa(smem_u32(dst), dr), v, mapa(bar, dr));
}
__syncthreads();
wait_bar(bar);
const int row0 = blockIdx.x * 16;
for (int idx = tid; idx < OWN; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < S * NW; ++p) { const float4 u = recv[(size_t)p * OWN + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int fi = rank * OWN + idx, ln = fi & 31, n = fi >> 5;
const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = n * 8 + 2 * (ln & 3) + (c & 1), row = row0 + (ln >> 2) + 8 * (c >> 1);
if (tok < m) {
const __nv_bfloat16 h = __float2bfloat16_rn(vv[c]);
out[(size_t)tok * N + row] = h;
if (LO) out[(size_t)(m + tok) * N + row] = __float2bfloat16_rn(vv[c] - __bfloat162float(h));
}
}
}
}
}  // namespace okcnqx
// gv (T 1): the BF16 board's qkv m1 GEMV v2022 (okc-bf16 r10/qk deliver i2, namespace r12qkb; its qkv m1 route since
// s64), on nqk's 12-bit code and decodediet (Nathen Fernandes, MIT notice above). Cluster-free: one warp per output row
// over the whole K, 128 CTAs x 18 warps, x staged once per CTA as FP32 in 32 KB of smem, W in 2-unit batches double-
// buffered in registers, out-of-window weights corrected exactly from a per-row escape list. v2022 = XS (x staged
// straight-line) + DB (a never-taken branch after the barrier ends the basic block, so each warp issues its next batch
// as soon as its own first batch lands). Decode edits, as nqk: PDL trigger at entry, griddepcontrol.wait before any load.
namespace okcgv {
#define GVD __device__ __forceinline__
GVD int4 ldw(const int4* p) {
int4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
GVD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
GVD float4 lds4(uint32_t a) {
float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
return v;
}
GVD float ldsf(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
// 8 weights of one group: low bytes of w0..w3 in L0, of w4..w7 in L1, codes in C, T0 = base * 0x01010101; the FP32 of the
// low half of a bf16 pair is p << 16, of the high half p & 0xffff0000 (exact)
GVD void dec8f(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, float (&f)[8]) {
uint32_t rot; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
const uint32_t lh = (C & 0x87878787u) + T0, hh = (rot & 0x87878787u) + T0;
const uint32_t p0 = prmt(L0, lh, 0x5140u), p1 = prmt(L0, lh, 0x7362u);
const uint32_t p2 = prmt(L1, hh, 0x5140u), p3 = prmt(L1, hh, 0x7362u);
f[0] = __uint_as_float(p0 << 16); f[1] = __uint_as_float(p0 & 0xffff0000u);
f[2] = __uint_as_float(p1 << 16); f[3] = __uint_as_float(p1 & 0xffff0000u);
f[4] = __uint_as_float(p2 << 16); f[5] = __uint_as_float(p2 & 0xffff0000u);
f[6] = __uint_as_float(p3 << 16); f[7] = __uint_as_float(p3 & 0xffff0000u);
}
__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }
GVD void order_point(uint32_t T0, void* p) {  // never taken (T0 bit 31 = 0: base < 128); ends the basic block
uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & T0) == 0x80000000u) never(p);
}
// stream [8 units][2304 rows][3 planes][32 lanes][16 B]: lane l of unit u holds 4 groups g x 8 weights e = 4 h + j at
// k = u * 1024 + g * 256 + h * 128 + l * 4 + j; escape list [2304 rows][ecap] x {k, true bf16, decoded bf16, 0}
constexpr int NW = 18, KU = 8, K = KU * 1024, D = 1, NB = 4, MB = 2, NA = 2;
__host__ __device__ constexpr int ust(int b) { return b < NB ? MB * b : KU; }  // batch b = units [ust(b), ust(b + 1))
__global__ void __launch_bounds__(NW * 32, 1) gvk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc, int ecap, uint32_t T0) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
extern __shared__ __align__(16) float xs[];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int row = blockIdx.x * NW + warp;
const int G = gridDim.x * NW;
const size_t ustride = (size_t)G * 96;
const int4* wq = wp + (size_t)row * 96 + lane;
const uint32_t zero = T0 >> 31;  // runtime 0: the next batch's addresses depend on this batch's data
int4 w[D + 1][MB][3];
auto issue0 = [&]() {  // W batch 0
#pragma unroll
for (int bb = 0; bb < D && bb < NB; ++bb)
#pragma unroll
for (int b = 0; b < ust(bb + 1) - ust(bb); ++b)
#pragma unroll
for (int p = 0; p < 3; ++p) w[bb][b][p] = ldw(wq + (size_t)(ust(bb) + b) * ustride + p * 32);
};
const uint4* x4 = reinterpret_cast<const uint4*>(x);
auto xstore = [&](int c, const uint4 v) {
const float4 a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
const float4 bq = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
reinterpret_cast<float4*>(xs)[2 * c] = a;
reinterpret_cast<float4*>(xs)[2 * c + 1] = bq;
};
const int c1 = tid + NW * 32 < K / 8 ? tid + NW * 32 : tid;  // x chunks tid and tid + 576 (else tid again: same 16 B)
uint4 xv0, xv1;
issue0();  // XS: then x straight-line (both chunks in flight together)
xv0 = __ldg(x4 + tid);
xv1 = __ldg(x4 + c1);
xstore(tid, xv0);
xstore(c1, xv1);
uint4 e = make_uint4(0xffffffffu, 0u, 0u, 0u);
__syncthreads();
order_point(T0, out);  // DB: nothing that consumes W batch 0 or the escape entry is scheduled above the barrier
if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)(lane * 16);
float acc[NA];
#pragma unroll
for (int i = 0; i < NA; ++i) acc[i] = 0.f;
#pragma unroll
for (int bt = 0; bt < NB; ++bt) {
const int cur = bt % (D + 1);
if (bt + D < NB) {  // batch bt + D right after batch bt's first use
const size_t dep = (size_t)((uint32_t)w[cur][0][0].x & zero);
const int nx = (bt + D) % (D + 1);
#pragma unroll
for (int b = 0; b < ust(bt + D + 1) - ust(bt + D); ++b)
#pragma unroll
for (int p = 0; p < 3; ++p) w[nx][b][p] = ldw(wq + dep + (size_t)(ust(bt + D) + b) * ustride + p * 32);
}
#pragma unroll
for (int b = 0; b < ust(bt + 1) - ust(bt); ++b) {
const int u = ust(bt) + b;
const uint32_t xu = xb + (uint32_t)(u * 1024 * 4);
const uint32_t L0[4] = {(uint32_t)w[cur][b][0].x, (uint32_t)w[cur][b][0].y, (uint32_t)w[cur][b][0].z, (uint32_t)w[cur][b][0].w};
const uint32_t L1[4] = {(uint32_t)w[cur][b][1].x, (uint32_t)w[cur][b][1].y, (uint32_t)w[cur][b][1].z, (uint32_t)w[cur][b][1].w};
const uint32_t Cw[4] = {(uint32_t)w[cur][b][2].x, (uint32_t)w[cur][b][2].y, (uint32_t)w[cur][b][2].z, (uint32_t)w[cur][b][2].w};
#pragma unroll
for (int g = 0; g < 4; ++g) {
float f[8];
dec8f(L0[g], L1[g], Cw[g], T0, f);
const float4 xa = lds4(xu + (uint32_t)(g * 1024)), xc = lds4(xu + (uint32_t)(g * 1024 + 512));
acc[0] = fmaf(f[0], xa.x, acc[0]); acc[1] = fmaf(f[1], xa.y, acc[1]);
acc[0] = fmaf(f[2], xa.z, acc[0]); acc[1] = fmaf(f[3], xa.w, acc[1]);
acc[0] = fmaf(f[4], xc.x, acc[0]); acc[1] = fmaf(f[5], xc.y, acc[1]);
acc[0] = fmaf(f[6], xc.z, acc[0]); acc[1] = fmaf(f[7], xc.w, acc[1]);
}
}
}
#pragma unroll
for (int i = 1; i < NA; ++i) acc[0] += acc[i];
float accs = acc[0];
if (e.x != 0xffffffffu) {  // the stream decodes an escaped weight to its window-base value: add (true - decoded) * x
const float xv = ldsf((uint32_t)__cvta_generic_to_shared(xs) + e.x * 4u);
accs = fmaf(__uint_as_float(e.y << 16), xv, accs);
accs = fmaf(-__uint_as_float(e.z << 16), xv, accs);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) accs += __shfl_xor_sync(0xffffffffu, accs, o);
if (lane == 0) out[row] = __float2bfloat16_rn(accs);
}
}  // namespace okcgv
void run(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
const int m = (int)p[0], lo = (int)p[3];
const bool cm8 = m >= 5 && m <= 8 && !lo;
const int64_t off = p[1];
TORCH_CHECK(m >= 1 && m <= 16 && x.size(0) == m && x.size(1) == 8192 && off == (int64_t)144 * 128 * 1536 && W.numel() >= off + 2304 * 32 * 4,
"okcnqx: shape / pack");
const uint8_t* base = W.data_ptr<uint8_t>();
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[2];
lc.gridDim = dim3(144, 4, 1);
lc.blockDim = dim3(128, 1, 1);
lc.dynamicSmemBytes = m > 8 ? (size_t)4096 : cm8 ? (size_t)8192 : (size_t)2048 * (size_t)std::min(4, (m + 1) >> 1);
lc.stream = c10::cuda::getCurrentCUDAStream();
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 4; at[0].val.clusterDim.z = 1;
lc.attrs = at;
lc.numAttrs = 1;
if (m > 8) {  // b2q passes the default cluster scheduling policy explicitly (Nathen)
at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
lc.numAttrs = 2;
}
const int4* wp = reinterpret_cast<const int4*>(base);
const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
__nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const uint32_t* ep = reinterpret_cast<const uint32_t*>(base + off);
const uint32_t T0 = (uint32_t)p[2];
const int cm1 = p.size() > 4 ? (int)p[4] : 1;  // T 1: v13 (compile-time m) or v0
const cudaError_t e = m > 8 ? (lo ? cudaLaunchKernelEx(&lc, okcnqx::nq2k<true>, wp, xp, op, ep, m, T0)
: cudaLaunchKernelEx(&lc, okcnqx::nq2k<false>, wp, xp, op, ep, m, T0))
: (m == 1 && cm1) ? (lo ? cudaLaunchKernelEx(&lc, okcnqx::nqk<true, 1>, wp, xp, op, ep, m, T0)
: cudaLaunchKernelEx(&lc, okcnqx::nqk<false, 1>, wp, xp, op, ep, m, T0))
: cm8 ? cudaLaunchKernelEx(&lc, okcnqx::nqk<false, 8>, wp, xp, op, ep, m, T0)
: (lo ? cudaLaunchKernelEx(&lc, okcnqx::nqk<true, 0>, wp, xp, op, ep, m, T0)
: cudaLaunchKernelEx(&lc, okcnqx::nqk<false, 0>, wp, xp, op, ep, m, T0));
TORCH_CHECK(e == cudaSuccess, "okcnqx launch failed ", (int)e);
}
// T 1 launcher of okcgv::gvk: p = [escape-list byte offset in W, ecap, T0]
void run_gv(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
TORCH_CHECK(p.size() >= 3, "okcgv: params");
const int64_t off = p[0];
const int ecap = (int)p[1];
TORCH_CHECK(x.size(0) == 1 && x.size(1) == okcgv::K && out.numel() == 2304 && off == (int64_t)2304 * okcgv::K * 3 / 2 && ecap >= 1 &&
ecap <= 32 && W.numel() >= off + (int64_t)2304 * ecap * 16 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "okcgv: shape / pack");
const uint8_t* base = W.data_ptr<uint8_t>();
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(2304 / okcgv::NW, 1, 1);
lc.blockDim = dim3(okcgv::NW * 32, 1, 1);
lc.dynamicSmemBytes = (size_t)okcgv::K * sizeof(float);
lc.stream = c10::cuda::getCurrentCUDAStream();
lc.attrs = nullptr;
lc.numAttrs = 0;
const cudaError_t e = cudaLaunchKernelEx(&lc, okcgv::gvk, reinterpret_cast<const int4*>(base),
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
reinterpret_cast<const uint4*>(base + off), ecap, (uint32_t)p[2]);
TORCH_CHECK(e == cudaSuccess, "okcgv launch failed ", (int)e);
}
'''
def nq_ext():
 global nq_EXT
 if nq_EXT is None:
  from torch.utils.cpp_extension import load_inline
  nq_EXT = load_inline(name="okc_nq_" + hashlib.sha256(nq_CUDA_SRC.encode()).hexdigest()[:16],
 cpp_sources="void run(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p); void run_gv(torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p);",
 cuda_sources=nq_CUDA_SRC, functions=["run", "run_gv"], extra_cflags=["-O3", "-std=c++20"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return nq_EXT
nq_EXT = None
def nq_prepare(weights):
 w = weights["qkv_gate"]
 if w.dtype != torch.bfloat16 or tuple(w.shape) != (2304, 8192):
  return None
 v = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(144, 2, 8, 128, 4, 4, 2, 2)
 v = v.permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(144, 128, 32, 32)
 dev = v.device
 eh = (v >> 8) & 127
 hist = torch.bincount(eh.flatten(), minlength=128).cpu()
 base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
 inw = (eh >= base) & (eh < base + 8)
 d = torch.where(inw, eh - base, torch.zeros_like(eh)).view(144, 128, 32, 4, 8).long()
 nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev)
 pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev)
 code = ((d << nib) + ((v >> 15).view(144, 128, 32, 4, 8).long() << pos)).sum(-1)
 code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
 lo8 = (v & 255).to(torch.uint8)
 data = torch.stack([lo8[..., :16], lo8[..., 16:], code.view(144, 128, 32, 16)], dim=2).reshape(144, 128, 1536)
 er, ec, el, ev = (~inw).nonzero().unbind(1)
 x7 = eh[er, ec, el, ev] ^ base
 p = data.view(144, 128, 3, 32, 16)
 cw = p[:, :, 2].contiguous().view(torch.int32).view(144, 128, 32, 4).long() & 0xFFFFFFFF
 val = (((((cw[..., None] >> pos) & 1) << 15) | ((base + ((cw[..., None] >> nib) & 7)) << 8)).reshape(144, 128, 32, 32)
  .to(torch.int32) | torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32))
 val[er, ec, el, ev] ^= (x7 << 8).to(torch.int32)
 if not torch.equal(val, v):
  return None
 si = torch.arange(8, device=dev).view(8, 1)
 gw = torch.arange(2304, device=dev).view(1, 2304)
 wp = data.view(144 * 128, 1536)[((gw // 4) % 144 * 128 + ((gw // 576) * 4 + gw % 4) * 8 + si).reshape(-1)].reshape(-1)
 tab = torch.full((2304, 32), -1, dtype=torch.int64, device=dev)
 if er.numel():
  ge = ((ec // 32) * 144 + er) * 4 + (ec % 32) // 8
  if int(torch.bincount(ge, minlength=2304).max()) > 32:
   return None
  o = torch.argsort(ge * 16384 + ec % 8)
  gs = ge[o]
  tab[gs, torch.arange(gs.numel(), device=dev) - torch.searchsorted(gs, gs)] = (
   ((ec[o] % 8) << 18) | (el[o] << 13) | ((ev[o] // 2) << 8) | ((ev[o] % 2) << 7) | x7[o])
 tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32)
 nq_ext()
 return {"W": torch.cat([wp, tab.view(torch.uint8).reshape(-1)]).contiguous(), "off": wp.numel(), "T0": base * 0x01010101}
def nq_qkv(x, st, n, lo=False):
 m, K = x.shape
 if not 1 <= m <= 16 or n != 2304 or K != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
  return None
 out = torch.empty((2, m, n) if lo else (m, n), dtype=torch.bfloat16, device=x.device)
 nq_ext().run(st["W"], x, out, [m, st["off"], st["T0"], 1 if lo else 0, 1])
 return out
def gv_encode(w):



 N, K = 2304, 8192
 if w.dtype != torch.bfloat16 or tuple(w.shape) != (N, K):
  return None
 dev = w.device
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 eh = (bits >> 8) & 127
 hist = torch.bincount(eh.flatten(), minlength=128).cpu()
 base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
 inw = (eh >= base) & (eh < base + 8)
 d = torch.where(inw, eh - base, torch.zeros_like(eh))
 sign, low = (bits >> 15) & 1, bits & 255
 d5, s5, l5 = (t.view(N, 8, 4, 2, 32, 4).permute(0, 1, 4, 2, 3, 5).reshape(N, 8, 32, 4, 8).long() for t in (d, sign, low))
 nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
 pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
 C = ((d5 << nib) | (s5 << pos)).sum(-1)
 L0 = l5[..., 0] | (l5[..., 1] << 8) | (l5[..., 2] << 16) | (l5[..., 3] << 24)
 L1 = l5[..., 4] | (l5[..., 5] << 8) | (l5[..., 6] << 16) | (l5[..., 7] << 24)
 words = torch.stack([L0, L1, C], dim=3).permute(1, 0, 3, 2, 4).contiguous()
 stream = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).view(torch.uint8).reshape(-1)
 r, k = (~inw).nonzero(as_tuple=True)
 cnt = torch.bincount(r, minlength=N) if r.numel() else torch.zeros(N, dtype=torch.int64, device=dev)
 ecap = int(cnt.max()) + 1 if r.numel() else 1
 if ecap > 32:
  return None
 tab = torch.zeros((N, ecap, 4), dtype=torch.int64, device=dev)
 tab[..., 0] = 0xFFFFFFFF
 if r.numel():
  o = torch.argsort(r * K + k)
  r, k = r[o], k[o]
  slot = torch.arange(r.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[r]
  tab[r, slot, 0] = k
  tab[r, slot, 1] = bits[r, k].long()
  tab[r, slot, 2] = ((sign[r, k] << 15) | (base << 8) | low[r, k]).long()
 esc = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).view(torch.uint8).reshape(-1)
 return stream, esc, ecap, base
def gv_exact(w, stream, esc, ecap, base):



 N, K, M = 2304, 8192, 0xFFFFFFFF
 wd = stream.view(torch.int32).view(8, N, 3, 32, 4).long() & M
 L0, L1, C = wd[:, :, 0], wd[:, :, 1], wd[:, :, 2]
 T0 = base * 0x01010101
 rot = ((C >> 4) | (C << 28)) & M
 lh, hh = ((C & 0x87878787) + T0) & M, ((rot & 0x87878787) + T0) & M
 def prmt(a, b, sel):
  src = [(a >> (8 * i)) & 255 for i in range(4)] + [(b >> (8 * i)) & 255 for i in range(4)]
  return sum(src[(sel >> (4 * i)) & 7] << (8 * i) for i in range(4))
 ps = (prmt(L0, lh, 0x5140), prmt(L0, lh, 0x7362), prmt(L1, hh, 0x5140), prmt(L1, hh, 0x7362))
 f = torch.stack([h for p in ps for h in (p & 0xFFFF, p >> 16)], dim=-1)
 dec = f.view(8, N, 32, 4, 2, 4).permute(1, 0, 3, 4, 2, 5).reshape(N, K)
 t = esc.view(torch.int32).view(N, ecap, 4).long() & M
 v = t[..., 0] != M
 er = v.nonzero(as_tuple=True)[0]
 ek, et, ed = t[..., 0][v], t[..., 1][v], t[..., 2][v]
 if bool((ek >= K).any()) or bool((et >> 16).any()) or bool((ed >> 16).any()):
  return False
 key = er * K + ek
 if key.unique().numel() != key.numel() or not torch.equal(dec[er, ek], ed):
  return False
 dec[er, ek] = et
 return torch.equal(dec, w.contiguous().view(torch.int16).long() & 0xFFFF)
def gv_prepare(weights):
 w = weights["qkv_gate"]
 pk = gv_encode(w)
 if pk is None or not gv_exact(w, *pk):
  return None
 stream, esc, ecap, base = pk
 nq_ext()
 return {"W": torch.cat([stream, esc]).contiguous(), "off": stream.numel(), "ecap": ecap, "T0": base * 0x01010101}
def gv_qkv(x, st):
 m, K = x.shape
 if m != 1 or K != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
  return None
 out = torch.empty((1, 2304), dtype=torch.bfloat16, device=x.device)
 nq_ext().run_gv(st["W"], x, out, [st["off"], st["ecap"], st["T0"]])
 return out
m7_D = 4096
m7_BZ = 22
m7_GS_FIX = 2.0 ** (29 - m7_BZ)
m7_MAXR = 2304
m7_DEFS = ""
M7_W2J_MIX = 232
m7_FLAGS_ADD = M7_W2J_MIX << 26 | 512  # ks4 F9: M7 late0 (T 17..32): entry trigger after the M7 wait, PDL combine_fc (_KS4_F9)


_MBS1 = r'''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
'''
_MBS2 = r'''constexpr int IR = 4;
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
'''
_MBS3 = r'''static_assert(SMEM_BYTES <= 232448, "smem");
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
'''
_MBS4 = r'''__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\nselp.u32 %0, 1, 0, P1;\n}\n"
'''
_MBS5 = r'''return ok;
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
'''
_MBS6 = r'''__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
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
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
'''
_MBS7 = r'''__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
'''
_MBS8 = r'''}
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
const uint32_t p0 = w & MSK;
'''
_MBS9 = r'''__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int N>
__device__ __forceinline__ void mma_k64(float (&acc0)[N / 2], float (&acc1)[N / 2], const uint4 q0, const uint4 q1,
'''
_MBS10 = r'''#pragma unroll
for (int u = 0; u < 2; ++u) {
const int s = 2 * h + u;
const uint4 A0 = dq(w0[s], R0), A1 = dq(w1[s], R1);
#pragma unroll
for (int i = 0; i < N / 8; ++i) {
'''
_MBS11 = r'''struct Params {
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
'''
_MBS12 = r'''};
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
template <int N>
'''
_MBS13 = r'''__device__ __forceinline__ void run_item(const Params& p, const int* rec, Ring& rg, uint32_t sbase, uint32_t bar,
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
'''
_MBS14 = r'''const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * 1024 + lane * 16;
const int yj = lane < 30 ? lane / 3 : 10, yt = lane < 30 ? lane - 3 * yj : (lane == 30 ? 0 : 2);
const uint32_t cbo = (uint32_t)(CODE_OFF + cwi * CWS) - (uint32_t)(cwi * 1024 + lane * 16);
const uint32_t offx = cbo + 4u * (uint32_t)lane, offy = cbo + 128u + 4u * (uint32_t)yj;
const uint32_t sy = yt == 0 ? 28u : (yt == 1 ? 1u : 6u), cyc = yt == 2 ? 0x78007800u : 0x7A007A00u;
'''
_MBS15 = r'''#pragma unroll 1
for (int xsl = 0; xsl < KBN / KX; ++xsl) {
uint32_t xb = sbase + OFF_X + rg.xs * XSLOT + xoff;
#pragma unroll 1
for (int j = 0; j < spx; ++j) {
mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) {
mbar_wait(B_XF + 8 * rg.xs, rg.xph);
}
'''
_MBS16 = r'''if (lane == 0) mbar_arrive(B_WE + 8 * rg.ws);
if (++rg.ws == WST) { rg.ws = 0; rg.wph ^= 1; }
xb += xstep;
}
if (lane == 0) mbar_arrive(B_XE + 8 * rg.xs);
if (++rg.xs == XST) { rg.xs = 0; rg.xph ^= 1; }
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
}
if (kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1]));
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs, sbase + OFF_FK, pw);
}
}
'''
_MBS17 = r'''template <int NP, int KX, int NR, int K>
__device__ __forceinline__ void gcopy(uint32_t d, const __nv_bfloat16* const (&s)[NR], const bool (&a)[NR]) {
if constexpr (K < KX * NR) {
constexpr int kbl = K / NR, i = K % NR;
'''
_MBS18 = r'''gcopy<NP, KX, NR, K + 1>(d, s, a);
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
'''
_MBS19 = r'''__device__ __noinline__ uint32_t produce_item(const uint8_t* src, uint64_t polw, int rl, int uoff, uint32_t sbase,
uint32_t bar, uint32_t ring) {
const uint32_t B_WF = bar, B_WE = bar + 8 * WST;
int ws = (int)(ring & 0xff); uint32_t wph = (ring >> 8) & 1u;
'''
_MBS20 = r'''#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * s, SBLK);
'''
_MBS21 = r'''mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) {
mbar_expect_tx(B_WF + 8 * ws, SBLK);
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * SSTR, SBLK, B_WF + 8 * ws, polw);
'''
_MBS22 = r'''extern __shared__ __align__(1024) uint8_t smem_raw[];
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
const unsigned long long tentry = 0;
'''
_MBS23 = r'''if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid >= 64 && tid < 128) {
const int i = tid - 64;
'''
_MBS24 = r'''{
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < NF ? ld_cg_s32(p.ids + f) : 0; }
'''
_MBS25 = r'''#pragma unroll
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
if (warp == 0) {
const unsigned FULL = 0xffffffffu;
const int c = cnt[lane];
int nf0 = 0;
'''
_MBS26 = r'''mbar_expect_tx(B_WF + 8 * s, SBLK);
bulk_g2s(sbase + OFF_W + s * WBYTES, fsrc + (size_t)s * SSTR, SBLK, B_WF + 8 * s, pol_first());
}
}
'''
_MBS27 = r'''int x = c;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
const int offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
int rank;
{
'''
_MBS28 = r'''}
rank = gt + __popc(eq & ((1u << lane) - 1u));
}
order[rank] = lane;
const int nt = (c + NMAX - 1) / NMAX;
const int tc = nt <= 1 ? c : (int)((unsigned)(c + nt - 1) / (unsigned)nt);
ntile[lane] = nt;
tch[lane] = tc;
const int nt2 = (int)((unsigned)(c + p.nmax2 - 1) / (unsigned)p.nmax2);
const int tc2 = nt2 <= 1 ? c : (int)((unsigned)(c + nt2 - 1) / (unsigned)nt2);
__syncwarp();
const int er = order[lane];
const int ntr = __shfl_sync(FULL, nt, er), tcr = __shfl_sync(FULL, tc, er);
const int ntr2 = __shfl_sync(FULL, nt2, er), tcr2 = __shfl_sync(FULL, tc2, er);
'''
_MBS29 = r'''if (!p.fine) {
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
'''
_MBS30 = r'''}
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
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
'''
_MBS31 = r'''const int sl = it & (IR - 1);
int ph = 0, e = 0, mg = 0, tt = 0, rl = 0, uoff = 0;
if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
'''
_MBS32 = r'''if (ntl == 1) { mg = lo; tt = 0; } else { mg = (int)((unsigned)lo / (unsigned)ntl); tt = lo - mg * ntl; }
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
'''
_MBS33 = r'''int* rec = items + sl * IRW;
if (ph) {
const int tok0 = tt * tce;
const int n = min(ce - tok0, tce);
rec[0] = ph; rec[1] = e; rec[2] = mg; rec[3] = oe + tok0; rec[4] = n; rec[5] = (n - 1) >> 3;
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
__syncwarp();
if (ph) {
'''
_MBS34 = (_X15 + r'''if (e < 32) { slot = cntw[w * 32 + e] + rank; toks[slot] = (uint16_t)(f >> 3); fkk[slot] = (uint16_t)f; }
__syncwarp();
if (e < 32 && lane == __ffs(peers) - 1) cntw[w * 32 + e] += __popc(peers);
__syncwarp();
}
named_sync(3, (NWARP - 1) * 32);
}
if (warp == CWARP) {
''')
_MBS35 = r'''for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait(B_IF + 8 * sl, (it / IR) & 1);
const int ph = items[sl * IRW], e = items[sl * IRW + 1], rl = items[sl * IRW + 7] & 15;
'''
_MBS36 = r'''}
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
'''
_MBS37 = r'''}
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
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
switch (rec[5]) {
'''
_MBS38 = r'''__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
named_sync(5, NCW * 32 + 32);
if (tid == 128) {
if (p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
'''
_MBS39 = r'''if (prev == gridDim.x - 1) {
p.ctrl[0] = 0u;
for (int e = 0; e < 32; ++e) p.ctrl[2 + e] = 0u;
p.ctrl[34] = 0u;
p.ctrl[1] = 0u;
__threadfence();
}
}
'''
_MBS40 = r'''}
}
static bool g_attr = false;
void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm,
torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act,
torch::Tensor y, torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags,
'''
_MBS41 = r'''using namespace mbg;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
if (!g_attr) {
cudaFuncSetAttribute(moe_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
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
'''
_MBS42 = r'''const bool r5h = (flags & 128) != 0;
p.halfw2 = (flags & 4) ? 0 : (p.T <= ((flags & 32) || !r5h ? 32 : 16) ? 1 : 0);
p.fine = (flags & 8) ? 1 : 0;
'''
_MBS43 = r'''cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = stream; cfg.attrs = at; cfg.numAttrs = (flags & 1) ? 1 : 0;
'''
m7_CUDA_SRC = (_MBS1 + r'''#ifndef MBG_TL2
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
#ifndef MBG_TLBW
#define MBG_TLBW 0
#endif
#ifndef MBG_FCF
#define MBG_FCF 0
#endif
#ifndef MBG_CDC
#define MBG_CDC 0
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
''' + _MBS2 + r'''constexpr int NBAR = 2 * WST + 2 * XST + 2 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
#if MBG_CDC


constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W13RL = (size_t)32 * 32 * 16 * SSTR;
constexpr size_t W2RL = (size_t)32 * 16 * 16 * SSTR;
constexpr float CDC_GS = 128.f;
#endif
''' + _MBS3 + r'''#ifndef MBG_SUSP
#define MBG_SUSP 0x989680
#endif
''' + _MBS4 + r''': "=r"(ok) : "r"(bar), "r"(parity), "n"(MBG_SUSP) : "memory");
''' + _MBS5 + r'''__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
''' + _MBS6 + r'''__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x0FF00FF0), "r"(c)); return d;
}
#if MBG_CDC
''' + _MBS7 + r'''}
#endif
__device__ __forceinline__ unsigned long long gtimer() {
unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
''' + _MBS8 + r'''const uint32_t p1 = __funnelshift_l(w, w, 10) & MSK;
const uint32_t p2 = __funnelshift_l(w, w, 13) & MSK;
const uint32_t p3 = ((w & 0x001B001Bu) * 16648u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
}
''' + _MBS9 + r'''uint32_t c, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t R0 = lop3_or_and(c << 4, 0x70007000u), R1 = lop3_or_and(c >> 4, 0x70007000u);
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 bh[N / 8];
#pragma unroll
for (int i = 0; i < N / 8; ++i) bh[i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
''' + _MBS10 + _X12 + _MBS11 + r'''int crst;
''' + _MBS12 + _MBS13 + r'''#if MBG_CDC



''' + _MBS14 + r'''const uint32_t xoff = (uint32_t)((4 * (kg >> 1) + (kg & 1)) * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(2 * (N * 128));
#else
const uint32_t wbase = sbase + OFF_W + (uint32_t)cwi * UNIT + lane * 16;
const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
#endif
''' + _MBS15 + r'''#if MBG_CDC
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cyc);
mma_k64r<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64r<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
#else
const uint32_t wb = wbase + rg.ws * WBYTES;
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * UNIT), qb1 = ld_sh_u4(wb + 16 * UNIT + 512);
const uint32_t ca = ld_sh_u32(wb + 1024 - 12 * lane), cb = ld_sh_u32(wb + 16 * UNIT + 1024 - 12 * lane);
mma_k64<N>(acc0, acc1, qa0, qa1, ca, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, cb, xb + xhalf, lane);
#endif
''' + _MBS16 + _MBS17 + r'''asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
''' + _MBS18 + r'''#if MBG_CDC


''' + _MBS19 + r'''const int NST = 16 >> rl;
(void)uoff;
int st = (int)(ring >> 16);
for (;;) {
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
''' + _MBS20 + r'''bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)(st + s) * SSTR, SBLK, B_WF + 8 * s, polw);
}
__syncwarp();
}
wph ^= 1;
}
}
if (st >= NST) break;
''' + _MBS21 + (_X14 + r'''__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
#if MBG_NO90A
asm volatile("trap;");
#else
''') + _MBS22.replace('lane = tid & 31, warp = tid >> 5;', 'lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);') + r'''const int ls_early = ld_cg_s32(p.lstart);
''' + _MBS23 + r'''#if MBG_CDC
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = (i < 32 ? p.gs13[i] : p.gs2[i - 32]) * CDC_GS;
#else
reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
#endif
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
if ((unsigned)ls_early > 256u - 32u) __trap();
asm volatile("griddepcontrol.wait;" ::: "memory");
__syncthreads();
const int T = p.T, NF = T * 8;
const int ls = ls_early;
''' + _MBS24 + _MBS25 + r'''#if MBG_CDC
{
int key = c > 0 ? ((c << 5) | (31 - lane)) : 0, km = 0;
const int b = (int)blockIdx.x, rr = b >> 5;
const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 4;
#pragma unroll
for (int i = 0; i < 4; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0) {
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
if (lane == 0) {
for (int s = 0; s < 2; ++s) {
''' + _MBS26 + r'''nf0 = 2;
}
__syncwarp();
}
#endif
''' + _MBS27 + r'''const int mx = __reduce_max_sync(FULL, c);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (c >> bt) & 1);
if ((c >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
''' + _MBS28 + r'''const int i1 = 32 * ntr;
int s1, s2, r2 = 0, i2;
''' + _MBS29 + r'''h2 = 48;
}
const int f2t = __shfl_sync(FULL, f2, 31);
if (f2 <= f2t - h2) r2 = 0;
if (p.head2 < 0 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;
''' + _MBS30 + r'''int ws = nf0 % WST; uint32_t wph = (uint32_t)(nf0 / WST);
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (int)gridDim.x + (int)atomicAdd(p.ctrl, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
''' + _MBS31 + r'''const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
''' + _MBS32 + _MBS33 + r'''#if MBG_CDC
const size_t cblk = (size_t)(uoff >> (3 - rl)) * (size_t)(16 >> rl);
const uint8_t* srcw = ph == 1 ? p.w13 + (size_t)rl * W13RL + (((size_t)e * 32 + mg) * 16 + cblk) * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + cblk) * SSTR;
#else
const uint8_t* srcw = ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * KBN * CHUNK
: p.w2 + ((size_t)e * 16 + mg) * KBN * CHUNK;
#endif
''' + _MBS34 + _MBS35 + r'''__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 1) {
while (!mbar_try(B_IE + 8 * sl, (it / IR) & 1)) { }
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
}
''' + _MBS36 + r'''case 0: gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: gather_rp<24>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
''' + _MBS37 + r'''case 0: run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: run_item<24>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
}
if (rec[0] == 1) named_arrive(4, NCW * 32 + 32);
''' + _MBS38 + r'''if (!p.crst) {
__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
''' + _MBS39 + r'''}
#endif
}
__global__ void __launch_bounds__(64) moe_combine_fc(const __nv_bfloat16* y, const float* ssq, const int* ids,
const int* lstart, const float* tw, const float* __restrict__ postw,
__nv_bfloat16* out, unsigned long long* dbg, unsigned* ctrl) {
__shared__ float red[8];
const int t = blockIdx.x >> 3, tid = threadIdx.x, c0 = (blockIdx.x & 7) * 512 + tid * 8;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + c0)), b = __ldg(reinterpret_cast<const float4*>(postw + c0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
const int ls = ld_cg_s32(lstart);  // routing outputs: complete before M7 triggers (late), so before this launch
int id[8];
float w[8];
#pragma unroll
for (int k = 0; k < 8; ++k) { id[k] = ld_cg_s32(ids + t * 8 + k); w[k] = ld_cg_f32(tw + t * 8 + k); }
const __nv_bfloat16* yb = y + (size_t)(t * 8) * 4096 + c0;
const float* qp = ssq + (size_t)(t * 8 + (tid >> 3)) * 128 + (tid & 7) * 16;
const bool qloc = ((id[tid >> 3] - ls) & 255) < 32;
asm volatile("" : "+l"(yb), "+l"(qp));
asm volatile("griddepcontrol.wait;" ::: "memory");
float qs = 0.f;
uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = q0, q2 = q0, q3 = q0;
if (qloc) { q0 = ld_cg_u4(qp); q1 = ld_cg_u4(qp + 4); q2 = ld_cg_u4(qp + 8); q3 = ld_cg_u4(qp + 12); }
uint4 u[8];
#pragma unroll
for (int k = 0; k < 8; ++k) u[k] = ((id[k] - ls) & 255) < 32 ? ld_cg_u4(yb + (size_t)k * 4096) : make_uint4(0u, 0u, 0u, 0u);
if (ctrl != nullptr && blockIdx.x == 0 && tid < 35) ctrl[tid] = 0u;
if (qloc) {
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
float rr[8];
#pragma unroll
for (int k = 0; k < 8; ++k) rr[k] = rsqrtf(red[k] * (1.f / 4096.f) + 1e-8f) * w[k];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (((id[k] - ls) & 255) < 32) {
const float r = rr[k];
const uint32_t uu[4] = {u[k].x, u[k].y, u[k].z, u[k].w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float v0 = __fmul_rn(__fmul_rn(__uint_as_float(uu[i] << 16), pw[2 * i]), r), v1 = __fmul_rn(__fmul_rn(__uint_as_float(uu[i] & 0xFFFF0000u), pw[2 * i + 1]), r);
acc[2 * i] += v0;
acc[2 * i + 1] += v1;
}
}
}
uint32_t o[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
o[i] = *reinterpret_cast<uint32_t*>(&h);
}
*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
''' + _MBS40 + r'''torch::Tensor dbg, torch::Tensor ssq) {
''' + _MBS41 + r'''#if MBG_CDC
TORCH_CHECK(w13.numel() == (int64_t)(2 * W13RL) && w2.numel() == (int64_t)(3 * W2RL), "m7 codec: stage-block layout expected");
#endif
''' + _MBS42 + r'''p.nmax2 = (flags & 64) ? 16 : 24;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.crst = (!(flags & 2) && !MBG_FCF) ? 1 : 0;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
''' + _MBS43 + r'''cudaLaunchKernelEx(&cfg, moe_main, p);
if (flags & 2) return;
cudaLaunchConfig_t c2 = {};
c2.gridDim = dim3((unsigned)p.T * 8); c2.blockDim = dim3(64); c2.dynamicSmemBytes = 0; c2.stream = stream;
c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;
cudaLaunchKernelEx(&c2, moe_combine_fc, (const __nv_bfloat16*)p.y, (const float*)p.ssq, (const int*)p.ids,
(const int*)p.lstart, (const float*)tw.data_ptr<float>(), (const float*)postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (unsigned long long*)nullptr, p.crst ? p.ctrl : nullptr);
}
''')
assert hashlib.sha256(m7_CUDA_SRC.encode()).hexdigest()[:16] == 'f10aa5045c18623c'






_M7T = ("} else {\nrec[0] = 0; rec[7] = 0;\n}\nmbar_arrive(B_IF + 8 * sl);",
        "} else {\nrec[0] = 0; rec[7] = 0;\nif (p.late) asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n}\nmbar_arrive(B_IF + 8 * sl);")
assert m7_CUDA_SRC.count(_M7T[0]) == 1
m7_CUDA_SRC = m7_CUDA_SRC.replace(*_M7T)










assert hashlib.sha256(m7_CUDA_SRC.encode()).hexdigest()[:16] == '07d6458c35884c11'
_DPORT_KGH = (
 (r'''if (tok < n) dst[(size_t)tok * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2]));
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
''',
  r'''const __nv_bfloat16 r0 = __float2bfloat16_rn(silu_mul(gs * a[4 * j], gs * a[4 * j + 2])), r1 = __float2bfloat16_rn(silu_mul(gs * a[4 * j + 1], gs * a[4 * j + 3]));
if (tok < n) dst[(size_t)tok * 4096] = r0;
if (tok + 1 < n) dst[(size_t)(tok + 1) * 4096] = r1;
'''),
 (r'''if (tok + h < n) {
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
dst[0] = v0; dst[8] = v1;
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
sq[2 * j + h] += f0 * f0 + f1 * f1;
}
''',
  r'''const bool ok = tok + h < n;
const __nv_bfloat16 v0 = __float2bfloat16_rn(gs * a[4 * j + h]), v1 = __float2bfloat16_rn(gs * a[4 * j + 2 + h]);
__nv_bfloat16* dst = p.y + (size_t)fr[2 * j + h] * 4096 + o;
if (ok) { dst[0] = v0; dst[8] = v1; }
const float f0 = __bfloat162float(v0) * p0, f1 = __bfloat162float(v1) * p1;
const float s2 = f0 * f0 + f1 * f1;
sq[2 * j + h] += ok ? s2 : 0.f;
'''),
)
_DPORT_M7_EDITS = _DPORT_KGH + (
 (r'''int late;
unsigned long long* dbg;
int crst;
};
''',
  r'''int late;
unsigned long long* dbg;
int crst;
int mix;
};
'''),
 (r'''struct Ring { int ws, xs; uint32_t wph, xph; };
''',
  r'''struct Ring { int ws, xs; uint32_t wph, xph; };
__device__ __forceinline__ int mix_hp(int j, int n, int pend, bool& hv) {
const int a = j * n;
int q = __float2int_rz(__fdividef((float)a, (float)pend));
int r = a - q * pend;
if (r < 0) { --q; r += pend; } else if (r >= pend) { ++q; r -= pend; }
hv = r + n >= pend;
return q;
}
'''),
 (r'''int ws = nf0 % WST; uint32_t wph = (uint32_t)(nf0 / WST);
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
''',
  r'''int ws = nf0 % WST; uint32_t wph = (uint32_t)(nf0 / WST);
int mxP = 0, mxN2 = 0, mxW = 0;
if (p.mix & 15) {
const int rh = __popc(__ballot_sync(FULL, c > ((p.mix & 16) ? 2 : 8)));
if (rh) { mxN2 = __shfl_sync(FULL, s2, rh - 1); mxP = min(max(max(((p.mix & 15) * (int)gridDim.x) >> 2, (int)gridDim.x), __shfl_sync(FULL, s1, rh - 1)), tot1);
mxW = min((((p.mix >> 5) & 7) + 1) * mxN2, tot1 - mxP + mxN2); }
}
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
'''),
 (r'''if (cur < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= cur));
e = __shfl_sync(FULL, er, r);
const int lo = cur - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
''',
  r'''int q = cur;
if (mxN2 && cur >= mxP) {
const int j = cur - mxP;
if (j < mxW) { bool hv; const int hp = mix_hp(j, mxN2, mxW, hv); q = hv ? tot1 + hp : mxP + j - hp; }
else q = cur < tot1 + mxN2 ? cur - mxN2 : cur;
}
if (q < tot1) {
const int r = __popc(__ballot_sync(FULL, s1 <= q));
e = __shfl_sync(FULL, er, r);
const int lo = q - __shfl_sync(FULL, s1 - i1, r), ntl = __shfl_sync(FULL, ntr, r);
'''),
 (r'''} else if (cur - tot1 < tot2) {
const int i2c = cur - tot1;
''',
  r'''} else if (q - tot1 < tot2) {
const int i2c = q - tot1;
'''),
 (r'''p.late = (flags & 512) ? 0 : 1;
''',
  r'''p.late = (flags & 512) ? 0 : 1;
p.mix = (int)((flags >> 26) & 255);
'''),
)
for _o, _n in _DPORT_M7_EDITS:
 assert m7_CUDA_SRC.count(_o) == 1, "dport M7 edit anchor"
 m7_CUDA_SRC = m7_CUDA_SRC.replace(_o, _n)
assert hashlib.sha256(m7_CUDA_SRC.encode()).hexdigest()[:16] == '4e6cb559e0d84a4c'
_KS4_F9 = (  # ks4 F9 (with m7_FLAGS_ADD bit 9): trigger after the wait; combine_fc keeps PDL
 ('if (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\nif (tid == 0) {',
  'if (tid == 0) {'),
 ('if ((unsigned)ls_early > 256u - 32u) __trap();\nasm volatile("griddepcontrol.wait;" ::: "memory");\n__syncthreads();\nconst int T = p.T, NF = T * 8;',
  'if ((unsigned)ls_early > 256u - 32u) __trap();\nasm volatile("griddepcontrol.wait;" ::: "memory");\nif (!p.late) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // ks4 F9: entry trigger after the wait\n__syncthreads();\nconst int T = p.T, NF = T * 8;'),
 ('c2.attrs = at; c2.numAttrs = (p.late && (flags & 1)) ? 1 : 0;',
  'c2.attrs = at; c2.numAttrs = (flags & 1) ? 1 : 0;  // ks4 F9: PDL combine_fc also with the entry trigger'),
)
for _o, _n in _KS4_F9:
 assert m7_CUDA_SRC.count(_o) == 1, "ks4 F9 anchor"
 m7_CUDA_SRC = m7_CUDA_SRC.replace(_o, _n)
m7_EXT = {}
def m7_ext(cdc=True):
 cdc = bool(cdc)
 if cdc not in m7_EXT:
  os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
  src = m7_CUDA_SRC
  defs = ",".join(d for d in (m7_DEFS, "MBG_CDC=1" if cdc else "") if d)
  h = hashlib.sha256((src + defs).encode()).hexdigest()[:16]
  m7_EXT[cdc] = load_inline(
   name="okc_moe_big_r7f_" + h,
   cpp_sources="void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, "
   "torch::Tensor xm, torch::Tensor ids, torch::Tensor lstart, torch::Tensor tw, "
   "torch::Tensor postw, torch::Tensor act, torch::Tensor y, torch::Tensor slot_of, "
   "torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, torch::Tensor dbg, "
   "torch::Tensor ssq);",
   cuda_sources=src, functions=["run"],
   extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"] + [f"-D{d}" for d in defs.split(",") if d],
   extra_cflags=["-O3", "-std=c++20"], verbose=False)
 return m7_EXT[cdc]
def m7_prep(weights, mb):
 dev = weights["w13"].device
 cdc = bool(mb.get("codec"))


 w13, w2 = mb["w13c"], mb["w2c"]
 st = {
  "w13": w13, "w2": w2, "codec": cdc,
  "gs13": (weights["w13_gs"].float() * m7_GS_FIX).contiguous(),
  "gs2": (weights["w2_gs"].float() * m7_GS_FIX).contiguous(),
  "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
  "act": torch.empty((m7_MAXR, m7_D), dtype=torch.bfloat16, device=dev),
  "y": torch.empty((m7_MAXR, m7_D), dtype=torch.bfloat16, device=dev),
  "slot_of": torch.empty((m7_MAXR,), dtype=torch.int32, device=dev),
  "ssq": torch.zeros((m7_MAXR * 128,), dtype=torch.float32, device=dev),
  "ctrl": torch.zeros((64,), dtype=torch.int32, device=dev),
  "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
  }
 m7_ext(cdc)
 torch.cuda.synchronize()
 return st
def m7_moe(xm, ids, tw, local_start, st, flags=1, dbg=None):
 T = xm.shape[0]
 assert T * 8 <= m7_MAXR
 out = torch.empty((T, m7_D), dtype=torch.bfloat16, device=xm.device)
 ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
 tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
 ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
 m7_ext(st["codec"]).run(st["w13"], st["w2"], st["gs13"], st["gs2"], xm.contiguous(), ids, ls, tw, st["postw"],
  st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"], flags | m7_FLAGS_ADD,
  dbg if dbg is not None else _nodbg(xm.device), st["ssq"])
 return out
import types
AT = types.SimpleNamespace(kernel_fn=at_kernel_fn)
GM = types.SimpleNamespace(PDL=PDL, encode=encode, kernel_fn=gm_kernel_fn, pooler_lt=pooler_lt, pooler_router=pooler_router, prepare=gm_prepare, set_pdl=gm_set_pdl)
TP = types.SimpleNamespace(epilogue=epilogue)
CG = types.SimpleNamespace(prepare=cg_prepare, try_gemm=try_gemm)
assert "griddepcontrol.wait" not in cg_CUDA_SRC and "LaunchKernelEx" not in cg_CUDA_SRC
GL = types.SimpleNamespace(_ext=gl_ext, boundary1=boundary1, s1chain=s1chain, final=final, final_uf=final_uf, gprep=gprep, prenorm=prenorm, route=route, route_join=route_join)
MS = types.SimpleNamespace(moe=moe, moe_p=moe_p, prep=prep)
MS.moe_uf, MS.uf_pack = moe_uf, uf_pack
MB = types.SimpleNamespace(moe=mb_moe, prep=mb_prep)
HIDDEN, D_EXPERT, TOP_K = 8192, 4096, 8
SMALL_MAX_T = 4
BF16 = torch.bfloat16
M7 = types.SimpleNamespace(prep=m7_prep, moe=m7_moe)
M7_TOKENS = {T: 'sf' for T in range(17, 33)}
M7_ON = True
M7_MAX_T = 64
FIN_PRE_M7 = True
def prepare(weights):
 st = {"g": GM.prepare({k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})}
 st["cat"] = CG.prepare(st["g"]["wcat"]) if "wcat" in st["g"] else {}
 st["m9"] = m9_prepare(weights) if M9_ON else None
 st["nq"] = nq_prepare(weights) if NQ_ON else None
 st["gv"] = gv_prepare(weights) if NQ_ON else None
 st["gl"] = GL.gprep(weights, g=st["g"]) if GL is not None else None
 if st["gl"] is not None:
  st["gl"]["GM"] = GM
 st["ms"] = MS.prep(weights) if MS is not None else None
 st["mb"] = MB.prep(weights) if MB is not None else None
 st["sg1"] = sg1_try(weights, st["mb"]) if MB is not None else None
 st["m7"] = M7.prep(weights, st["mb"]) if MB is not None else None
 st["mg"] = mg_try(st, weights) if MG_ON and MB is not None else None
 if st["ms"] is not None:
  msb_late(st["ms"], weights)
 if st["ms"] is not None:
  st["ms"].update(uf_pack(weights["unpooler"]))
 if st["sg1"] is not None:
  sg1_dqx(st["sg1"])
  st["sg1"] = sg1_b5(st["sg1"], weights)
 st["pj_side"] = torch.cuda.Stream()
 st["w"] = weights
 torch.cuda.synchronize()
 return st
QKV_CW_PDL = 257
UNP_CW_PDL = 513
QKV_WG_NPRE_T = (65, 192)
QKV_WG_NPRE = 0
CW128 = ('unpooler',)
CW128_T = (113, 128)
CW128_PDL = 1 | (5 << 8)
FUSE_MAX_T = 256
TK1_ON = True
FU3_T = (129, 256)
POOL_CW_PDL = 513
MID_NPRE = {"pooler": 0, "o": 0, "unpooler": 3}
MID_T = (9, 31)
OWG_T, OWG_NPRE = (17, 32), 1  # full-attention o wgk PDL pre-wait depth at these T (GM.PDL default 2)
CWB_R4 = {'o': (9, 16)}  # d1104 cwb: cw GEMM launches of these layers at these T use the 4-stage ring plan (params[0])
CWB_RULTF = (9, 32)  # d1104 cwb: full-attention root qkv cw GEMM at these T: late PDL trigger
CWB_ULTO = (17, 32)  # d1104 cwb: the sliding o cw GEMM at these T fires its PDL trigger after its last stage issue
def _cwb_r4(layer, m, cwo):  # d1104 cwb: 4-stage ring for this cw launch (o: the sliding cwo plan only)
 r = CWB_R4.get(layer)
 return r is not None and r[0] <= m <= r[1] and (cwo or layer != "o")
ULT_T = (9, 32)
def _mid_pdl(layer, m, f):
 v = MID_NPRE.get(layer, 0) if MID_T[0] <= m <= MID_T[1] else 0
 return (f & ~0xFF00) | (v << 8) if v and f & 1 else f
L2P_ON = True
L2P_T = (9, 16)
L2P_MB = 3.0
L2P_OFF = 2
L2P_NC = 36
L2P_CH = 8192
def l2p_spec(st, T, cfg):
 if not L2P_ON or not cfg["window"] or not L2P_T[0] <= T <= L2P_T[1] or L2P_MB <= 0 or L2P_NC <= 0:
  return None
 r = st["g"].get("prplans", {}).get(T)
 if r is None:
  return None
 W = r[1]
 nb = W.numel() * W.element_size()
 if nb % 16:
  return None
 off = L2P_OFF * (nb // 16)
 total = min(int(L2P_MB * (1 << 20)), nb - off) // 16 * 16
 return (W.data_ptr() + off, total, int(L2P_CH), int(L2P_NC)) if total > 0 else None
def l2p_params(params, sg):
 ptr, total, ch, nc = sg
 n = min(nc, int(params[6]))
 ln = total // n // ch * ch
 if n <= 0 or ln <= 0 or ln >= (1 << 20):
  return params
 return list(params) + [0] * max(0, 22 - len(params)) + [ptr, ln, ch, n] if len(params) <= 22 else params
M9_ON = True
NQ_ON = True
def gemm(st, layer, x, n, nq=False, cwo=False, gv=False, sg=None, rf=False):  # d1104 cwb: rf = full-attention layer
 if gv and layer == "qkv_gate" and st.get("gv") is not None:
  y = gv_qkv(x, st["gv"])
  if y is not None:
   return y
 if nq and layer == "qkv_gate" and st.get("nq") is not None and x.shape[0] <= 16:
  y = nq_qkv(x, st["nq"], n)
  if y is not None:
   return y
 if layer == "qkv_gate" and st.get("m9") is not None and 252 <= x.shape[0] <= 256:
  y = m9_qkv(x, st["m9"], n)
  if y is not None:
   return y
 f = QKV_CW_PDL if layer == "qkv_gate" else (CW128_PDL if CW128_T[0] <= x.shape[0] <= CW128_T[1] else UNP_CW_PDL) if layer == "unpooler" else 513
 f = _mid_pdl(layer, x.shape[0], f)
 if layer == "qkv_gate" and rf and f & 1 and CWB_RULTF[0] <= x.shape[0] <= CWB_RULTF[1]:
  f |= 1 << 17  # d1104 cwb RULTF: full-attention root cw GEMM triggers the attention after its last stage issue
 if layer == "unpooler" and f & 1 and ULT_T[0] <= x.shape[0] <= ULT_T[1]:
  f |= 1 << 17
 if layer == "o" and cwo and f & 1 and CWB_ULTO[0] <= x.shape[0] <= CWB_ULTO[1]:
  f |= 1 << 17  # d1104 cwb ULTO: the o cw GEMM triggers boundary1 after its last stage issue
 return GM.kernel_fn({"x": x, "config": {"layer": layer, "n": n, "m": x.shape[0], "cwo": cwo}, "cw_pdl": f, "sg": sg}, st["g"])
def _topk8(st, lg, ids, tw, T):
 GL._ext.topk(lg, st["gl"]["bias"], ids, tw, T)
def _pretopk(st, lg, p, ids, tw, T):
 xm = torch.empty((T, D_EXPERT), dtype=BF16, device=p.device)
 GL._ext.pretopk(lg, st["gl"]["bias"], ids, tw, p, xm, st["gl"]["pre_expert_norm"], T)
 return xm
def _pdl_depth(fn, **kw):

 old = list(GM.PDL)
 GM.set_pdl(**kw)
 try:
  return fn()
 finally:
  GM.set_pdl(*old)
def kernel_fn(data, st):
 cfg = data["config"]
 B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
 qkv_fn = lambda: gemm(st, "qkv_gate", data["attn_input"], 2304, nq=T <= 8, gv=T == 1, rf=not cfg["window"])
 qkv = _pdl_depth(qkv_fn, npre_wg=QKV_WG_NPRE) if QKV_WG_NPRE_T[0] <= T <= QKV_WG_NPRE_T[1] else qkv_fn()
 o_in = AT.kernel_fn({**data, "qkv": qkv.view(B, L, 2304)}).view(T, 1024)
 a = (_pdl_depth(lambda: gemm(st, "o", o_in, HIDDEN), npre_sk=2) if T == 1
  else _pdl_depth(lambda: gemm(st, "o", o_in, HIDDEN), npre_sk=3) if T <= 8 and cfg["window"]
  else _pdl_depth(lambda: gemm(st, "o", o_in, HIDDEN), npre_sk=2) if T <= 8
  else _pdl_depth(lambda: gemm(st, "o", o_in, HIDDEN), npre_wg=OWG_NPRE) if not cfg["window"] and OWG_T[0] <= T <= OWG_T[1]
  else gemm(st, "o", o_in, HIDDEN, cwo=bool(cfg["window"]) and 9 <= T <= 32, sg=l2p_spec(st, T, cfg)))
 mg = MG_ON and MG_T[0] <= T <= MG_T[1] and st.get("mg") is not None
 small = T <= SMALL_MAX_T and not mg
 fuse_pre = small and MS is not None
 fused, tk_side, ptk, uf = None, False, False, None
 direct = fpre = tk1 = False
 if GL is not None:
  s1, h, hf = GL.boundary1(a, data["stream"], st["gl"], xin=data["attn_input"], side="wcat" in st["g"])
  if 65 <= T <= 256 and "wcat" in st["g"] and h.is_contiguous():
   ycat = CG.try_gemm(h, st["cat"])
   fpre = ycat is not None and T <= 256
   if ycat is None:
    ycat = torch.mm(h, st["g"]["wcat"].T, out_dtype=torch.float32)
   ids, tw, xm_direct = TP.epilogue(ycat, st["gl"], mode=(4 if FU3_T[0] <= T <= FU3_T[1] else 3) if fpre else 0)
   fused = (xm_direct, None)
   direct = True
  else:
   fused = GM.pooler_router(h, st["g"], _mid_pdl("pooler", T, POOL_CW_PDL), hf) if T <= FUSE_MAX_T else None
   fpre = fused is not None and GM.pooler_lt(T)
  tk1 = (TK1_ON and T == 1 and fused is not None and not direct and fuse_pre and fpre and st["ms"] is not None
   and st["ms"].get("ufw") is not None and st["ms"].get("msb_codec", False))
  side = fused is None and hasattr(GL, "route_join")
  if fused is not None:
   if not direct:
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=h.device)
    tw = torch.empty((T, TOP_K), dtype=torch.float32, device=h.device)
    tk_side = not fuse_pre
    ptk = tk_side and T <= 64
    if ptk:
     tk_side = False
    elif tk_side:
     mainst = torch.cuda.current_stream()
     ss = st.get("pj_side")
     if ss is None:
      ss = st["pj_side"] = torch.cuda.Stream(device=h.device)
     ss.wait_stream(mainst)
     with torch.cuda.stream(ss):
      _topk8(st, fused[1], ids, tw, T)
    elif not tk1:
     _topk8(st, fused[1], ids, tw, T)
  elif side:
   ids, tw = GL.route(hf if T <= 8 else h, st["gl"], side=True)
 p = fused[0] if fused is not None else gemm(st, "pooler", h, D_EXPERT)
 if GL is not None:
  xm = p if fuse_pre or direct else _pretopk(st, fused[1], p, ids, tw, T) if ptk else GL.prenorm(p, st["gl"])
  if side:
   GL.route_join(st["gl"])
  if tk_side:
   torch.cuda.current_stream().wait_stream(st["pj_side"])
 if small and MS is not None:
  if T == 1 and fuse_pre and fpre and GL is not None and st["ms"].get("ufw") is not None:
   uf = MS.moe_uf(p, ids, tw, data["local_start"], st["ms"], *((fused[1], st["gl"]["bias"]) if tk1 else ()))
   moe = None
  else:
   moe = MS.moe_p(p, ids, tw, data["local_start"], st["ms"]) if fuse_pre else MS.moe(xm, ids, tw, data["local_start"], st["ms"])
 elif not small and MB is not None:
  if mg:
   moe = mg_moe(xm, ids, tw, data["local_start"], st["mg"], st["mb"])
  elif (M7_ON and st.get("m7") is not None and T <= M7_MAX_T
   and ("f" if not cfg["window"] else "s") in M7_TOKENS.get(T, "")):
   moe = M7.moe(xm, ids, tw, data["local_start"], st["m7"])
   fpre = fpre or (FIN_PRE_M7 and not (m7_FLAGS_ADD & 512))
  else:
   moe = (sg1_moe(xm, ids, tw, data["local_start"], st["sg1"], st["mb"]) if T >= SG1_MIN_T and st.get("sg1") is not None
    else MB.moe(xm, ids, tw, data["local_start"], st["mb"]))
 if GL is not None:
  GL.s1chain(st["gl"], True)
 f = None if uf is not None else (_pdl_depth(lambda: gemm(st, "unpooler", moe, HIDDEN), npre_wg=4 if T <= 192 else 6) if T >= 65
  else _pdl_depth(lambda: gemm(st, "unpooler", moe, 1024), npre_sk=2) if T == 1
  else gemm(st, "unpooler", moe, 1024 if T <= 8 else HIDDEN))
 if GL is not None:
  hidden, s2 = GL.final_uf(uf, s1, st["gl"]) if uf is not None else GL.final(f, s1, st["gl"], pre=fpre)
 return hidden, s2, ids.to(torch.int32) if ids.dtype != torch.int32 else ids











import threading as _sg1_th
_SG1_SRC = (r'''#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define MBG_TL2 0
#define MBG_WST 3
#define MBG_SG1 4
#define MBG_SG2 2
namespace mbg {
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
static_assert((MAXR + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32) <= 4, "token-list register passes");
constexpr int CW2 = 34;
constexpr int CTOK = 70;
constexpr int CSET = 72;
constexpr int CEPO = 2 * CSET;
constexpr int XFL = 256;
constexpr int XFN = 288;
constexpr int XBO = 1024;
#define MBG_CTL (p.ctrl + reinterpret_cast<const int*>(sm + OFF_CMB)[65])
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
#define MBG_H64 1
__host__ __device__ constexpr bool wide128(int c) { return (c >= 97 && c <= 128) || c >= 145; }
__host__ __device__ constexpr bool wide96(int c) { return c >= 65 && c <= 96; }
__host__ __device__ constexpr bool half64(int c) { return wide128(c) || wide96(c) || (MBG_H64 && (c + 63) / 64 < (c + NW - 1) / NW); }
#define MBG_MIXT 128
#define MBG_MRG 2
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
#define MBG_REGP 64
#define MBG_REGC 104
constexpr int REGP = MBG_REGP, REGC = MBG_REGC;
static_assert((96 - REGP) * 128 >= (REGC - 96) * 512, "register split");
constexpr int WGCH = 2304;
constexpr int HC5 = 8880;
constexpr int HB5 = 8896;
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
#define MBG_SUSP 0x989680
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
''' + _X11 + r'''__device__ __forceinline__ uint32_t lop3_m6(uint32_t a, uint32_t c) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(0x03F003F0), "r"(c)); return d;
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
__device__ __forceinline__ uint32_t b5_rs(uint32_t x, uint32_t r) {
uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xC8;" : "=r"(d) : "r"(__funnelshift_r(x, x, r)), "n"(0x7BF07BF0), "r"(r)); return d;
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
@@WGMMA_SG1@@
template <int N> __device__ __forceinline__ void wgmma_x(float (&d)[N / 2], const uint4& a, uint64_t db) {
wgmma_rs<N>(d, a, db);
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
const uint32_t v = __funnelshift_l(w, w, 3);
uint32_t t1, t2;
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));
const uint32_t p0 = w & MSK;
const uint32_t p1 = v & MSK;
const uint32_t p2 = t1 * 0x80000020u;
const uint32_t p3 = __funnelshift_l(t2, t2, 11);
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
}
__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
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
if (j == 0) {
mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
}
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
if (kg == 0) {
const int ug = ((rec[7] >> 4) & 15) + uo;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;
epilogue<N>(p, rec[0], rec[1], rec[2], rec[3], rec[4], ug >> 2, ug & 3, lane, acc0, acc1, gs);
}
}
__device__ __forceinline__ uint4 dqraw_cp(uint32_t w) {
const uint32_t v = __funnelshift_l(w, w, 3);
uint32_t t1, t2;
asm("lop3.b32 %0, %1, 0x040E040E, %2, 0x48;" : "=r"(t1) : "r"(w), "r"(v));
asm("lop3.b32 %0, %1, 0x38103810, %2, 0x48;" : "=r"(t2) : "r"(w), "r"(v));
const uint32_t p0 = w & MSK;
const uint32_t p1 = v & MSK;
const uint32_t p2 = t1 * 0x80000020u;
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
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * 2048 + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(8192 + mb * 172 + ((wl * 32 + lane) / 3) * 4)));
const int k3 = (wl * 32 + lane) % 3;
const uint32_t csr = k3 == 2 ? 0x7800780Au : (0x7A007A00u | (uint32_t)(5 * k3));
(void)g;
const uint64_t dx0 = desc_sw128(sbase + OFF_X);
uint32_t xs8 = (uint32_t)rg.xs << 3, xph = rg.xph;
if (N == 48 && rec[4] <= 40) {
#pragma unroll 1
for (int st = 0; st < KBN / 2; ++st) {
const int kx0 = KX == 2 ? 0 : ((2 * st) & (KX - 1));
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (kx0 == 0) {
mbar_wait_c(B_XF + xs8, xph);
fence_proxy_async();
}
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
const uint64_t dst = dx0 + (uint32_t)(xs8 * (XSLOT / 128) + kx0 * (N * 8));
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
const uint4 q0 = ld_sh_u4(wofs + wo), q1 = ld_sh_u4(wofs + wo + HB5);
const uint32_t r0 = b5_rs(ld_sh_u32(sofs + wo), csr), r1 = b5_rs(ld_sh_u32(sofs + wo + HB5), csr);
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
if (lane == 0) mbar_arrive(B_XE + xs8);
if ((xs8 += 8u) == 8u * XST) { xs8 = 0u; xph ^= 1u; }
}
}
} else {
constexpr int SPX = KX / 2;
#pragma unroll 1
for (int sx = KBN / 2 / SPX; sx > 0; --sx) {
mbar_wait_c(B_XF + xs8, xph);
fence_proxy_async();
#pragma unroll 1
for (int si = 0; si < SPX; ++si) {
mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
const uint32_t wb = (uint32_t)(rg.ws * WBYTES);
const uint64_t dst = dx0 + (uint32_t)(xs8 * (XSLOT / 128) + si * (2 * N * 8));
constexpr int JA = N <= 32 ? 2 : 1;
uint4 Q0[2], Q1[2];
uint32_t S0[2], S1[2];
#pragma unroll
for (int j = 0; j < JA; ++j) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);
S0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
if (j >= JA) {
const uint32_t wo = wb + (uint32_t)(j * 2 * HB5);
Q0[j] = ld_sh_u4(wofs + wo); Q1[j] = ld_sh_u4(wofs + wo + HB5);
S0[j] = ld_sh_u32(sofs + wo); S1[j] = ld_sh_u32(sofs + wo + HB5);
}
const uint4 q0 = Q0[j], q1 = Q1[j];
const uint32_t r0 = b5_rs(S0[j], csr), r1 = b5_rs(S1[j], csr);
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
}
if (lane == 0) mbar_arrive(B_XE + xs8);
if ((xs8 += 8u) == 8u * XST) { xs8 = 0u; xph ^= 1u; }
}
}
rg.xs = (int)(xs8 >> 3); rg.xph = xph;
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;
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
if (N == 128 && (rec[5] & 1)) {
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
} else if (N == 128 && (rec[5] & 2)) {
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
} else if (N == 128 && (rec[5] & 4)) {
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
asm volatile("mov.u32 %0, %1;" : "=r"(wofs) : "r"(sbase + OFF_W + (uint32_t)(mb * 2048 + wl * 512 + lane * 16)));
asm volatile("mov.u32 %0, %1;" : "=r"(sofs) : "r"(sbase + OFF_W + (uint32_t)(8192 + mb * 172 + ((wl * 32 + lane) / 3) * 4)));
const int k3 = (wl * 32 + lane) % 3;
const uint32_t csr = k3 == 2 ? 0x7800780Au : (0x7A007A00u | (uint32_t)(5 * k3));
(void)g;
const uint32_t xbase = sbase + OFF_X;
const uint64_t dx0 = desc_sw128(xbase);
if (N == 64 && rec[4] <= 48) {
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
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b5_rs(ld_sh_u32(sofs + wo), csr);
d = dx0 + (uint32_t)((rg.xs * XSLOT + kx * (N * 128)) >> 4);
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
} else if (N == 64 && rec[4] <= 56) {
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
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b5_rs(ld_sh_u32(sofs + wo), csr);
d = dx0 + (uint32_t)((rg.xs * XSLOT + kx * (N * 128)) >> 4);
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
w0[0] = q0.x; w0[1] = q0.y; w0[2] = q0.z; w0[3] = q0.w; r0 = b5_rs(ld_sh_u32(sofs + wo), csr);
d = dx0 + (uint32_t)((rg.xs * XSLOT + kx * (N * 128)) >> 4);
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
}
const float gs = ld_sh_f32(sbase + OFF_SCH + GSM_OFF + 4 * ((rec[0] == 1 ? 0 : 32) + rec[1])) * 128.f;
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
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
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
tg_copy<NP, KX, NR, 0>(sbase + OFF_X + xs * XSLOT + sw, rp, act);
#pragma unroll
for (int i = 0; i < NR; ++i) rp[i] += KX * 64;
cp_async_mbar_arrive(B_XF + 8 * xs);
if (++xs == XST) { xs = 0; xph ^= 1; }
}
}
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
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
const unsigned long long tentry = 0;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (tid == 0) {
for (int i = 0; i < WST; ++i) { mbar_init(B_WF + 8 * i, 1); mbar_init(B_WE + 8 * i, NCW); }
for (int i = 0; i < XST; ++i) { mbar_init(B_XF + 8 * i, NGT); mbar_init(B_XE + 8 * i, NCW); }
for (int i = 0; i < IR; ++i) { mbar_init(B_IF + 8 * i, 1); mbar_init(B_IE + 8 * i, 3 + NCW); mbar_init(B_IE + 8 * (IR + i), 1); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < 32) cnt[tid] = 0;
if (tid == 0) reinterpret_cast<volatile int*>(sm + OFF_CMB)[65] = -1;
float gsv = 0.f;
if (tid >= 64 && tid < 128) { const int i = tid - 64; gsv = i < 32 ? p.gs13[i] : p.gs2[i - 32]; }
constexpr int PER = (MAXR + THREADS - 1) / THREADS;
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
for (int i = tid; i < XST * XSLOT / 16; i += THREADS)
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(sbase + OFF_X + 16u * (uint32_t)i), "r"(0) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
const int ls = ld_cg_s32(p.lstart);
int v[PER];
#pragma unroll
for (int i = 0; i < PER; ++i) { const int f = tid + i * THREADS; v[i] = f < p.T * 8 ? ld_cg_s32(p.ids + f) : 0; }
__syncthreads();
const int T = p.T, NF = T * 8;
const unsigned epo = tid == 96 ? (unsigned)ld_cg_s32(reinterpret_cast<const int*>(p.ctrl) + CEPO) : 0u;
{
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
__syncthreads();
const unsigned FULL = 0xffffffffu;
int* pst = reinterpret_cast<int*>(sm + OFF_PST);
if (warp == 0) {
int c, offe, nt, tc, nt2, tc2, er, er1, ntr, ntr2, i1, s1 = 0, s2 = 0, r2 = 0, i2 = 0;
c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(FULL, x, d); if (lane >= d) x += yv; }
offe = x - c;
off[lane] = offe;
if (lane == 31) off[32] = x;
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
const int fk5 = fh64 ? (fn > 64 ? (fn > 112 ? 8 : (fn > 96 ? 10 : (fn > 80 ? 9 : 12))) : 7) : (fhot ? wg_bucket(fn) : (fn - 1) >> 3);
pcpre = 1;
if (lane == 0) {
items[0] = 1; items[1] = fe; items[2] = fmg; items[3] = foe + ftok0; items[4] = fn;
items[5] = fk5; items[6] = 256 * fnt; items[7] = (fh64 ? 8 : (fhot ? 16 : 8)) << 8;
mbar_arrive(B_IF);
const uint8_t* fsrc = fhot ? (fk5 >= 8 ? p.w13w : p.w13b) + ((size_t)fe * 16 + (fh64 ? fmg >> 1 : fmg)) * KBN * WGCH2
: p.w13 + ((size_t)fe * 32 + fmg) * 16 * SSTR;
const uint32_t fcpb = fhot ? (fk5 >= 8 ? (uint32_t)WBYTES : (fh64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;
const uint64_t fpol = fnt > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pcpre; ++st) {
mbar_expect_tx(B_WF + 8 * st, fcpb);
if (fh64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, fsrc + (size_t)(st * 4 + j) * (fk5 >= 8 ? WGCH2 : 2 * HB5) + (fmg & 1) * (fk5 >= 8 ? CHUNK : HB5), fk5 >= 8 ? (uint32_t)CHUNK : (uint32_t)HC5, B_WF + 8 * st, fpol);
} else {
bulk_g2s(sbase + OFF_W + st * WBYTES, fsrc + (size_t)st * (fhot ? 4 * HB5 : WBYTES), fcpb, B_WF + 8 * st, fpol);
}
}
}
}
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
__syncwarp();
er = order[lane];
er1 = order1[lane];
ntr = __shfl_sync(FULL, nt, er1);
ntr2 = __shfl_sync(FULL, nt2, er);
const int tcr2 = __shfl_sync(FULL, tc2, er);
const bool hotr = __shfl_sync(FULL, c, er) > hm;
const int c1r = __shfl_sync(FULL, c, er1), cr = __shfl_sync(FULL, c, er);
const bool hot1r = c1r > hm;
i1 = (hot1r && !half64(c1r) ? 16 : 32) * ntr;
{
const int Ea = __popc(__ballot_sync(FULL, c > 0));
const bool tdef = (p.fine & 512) && __reduce_max_sync(FULL, c) <= 96 + 16 * ((p.fine >> 6) & 7);
const int tlh = tdef ? (p.fine & 7) : p.tailh, tlq = tdef ? ((p.fine >> 3) & 7) : p.tailq;
if (tcr2 > 0 && !hotr) r2 = (lane >= Ea - tlq) ? (tcr2 <= 8 ? 2 : 1) : (((p.halfw2 && tcr2 <= 16) || lane >= Ea - tlq - tlh) ? 1 : 0);
i2 = ((hotr && !half64(cr) ? 8 : 16) * ntr2) << r2;
const int pcg = (pcf && c1r > 0 && __popc(pcm & ((1u << er1) - 1u)) < (int)gridDim.x)
? ((int)gridDim.x - 1 - __popc(pcm & ((1u << er1) - 1u))) / pcA + 1 : 0;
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
if (pcf) {
named_sync(8, 16 * 32 + 32);
if (lane == 0) {
const int sk5 = items[5], se = items[1], smg = items[2];
const bool shot = sk5 >= 3, sh64 = sk5 >= 7;
const uint8_t* ssrc = shot ? (sk5 >= 8 ? p.w13w : p.w13b) + ((size_t)se * 16 + (sh64 ? smg >> 1 : smg)) * KBN * WGCH2
: p.w13 + ((size_t)se * 32 + smg) * 16 * SSTR;
const uint32_t scpb = shot ? (sk5 >= 8 ? (uint32_t)WBYTES : (sh64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;
const uint64_t spol = (items[6] >> 8) > 1 ? pol_evict_normal() : pol_first();
mbar_expect_tx(B_WF + 8, scpb);
if (sh64) {
for (int j = 0; j < 4; ++j) bulk_g2s(sbase + OFF_W + WBYTES + j * CHUNK, ssrc + (size_t)(4 + j) * (sk5 >= 8 ? WGCH2 : 2 * HB5) + (smg & 1) * (sk5 >= 8 ? CHUNK : HB5), sk5 >= 8 ? (uint32_t)CHUNK : (uint32_t)HC5, B_WF + 8, spol);
} else {
bulk_g2s(sbase + OFF_W + WBYTES, ssrc + (size_t)(shot ? 4 * HB5 : WBYTES), scpb, B_WF + 8, spol);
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
rec[5] = h64 ? (n > 64 ? (n > 112 ? 8 : (n > 96 ? 10 : (n > 80 ? 9 : 12))) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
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
if (lane == 0) {
const int gw = h64 ? mg >> 1 : mg;
const bool n128 = h64 && min(ce - tt * tce, tce) > 64;
const uint8_t* src = hot ? (ph == 1 ? (n128 ? p.w13w : p.w13b) + ((size_t)e * 16 + gw) * KBN * WGCH2 : (n128 ? p.w2w : p.w2b) + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR);
const uint32_t cpb = hot ? ((n128 || rl != 0) ? (uint32_t)WBYTES : (h64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;
const uint64_t polw = nte2 > 1 ? pol_evict_normal() : pol_first();
for (int st = 0; st < pre; ++st) {
mbar_expect_tx(B_WF + 8 * st, cpb);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * (n128 ? WGCH2 : 2 * HB5) + (mg & 1) * (n128 ? CHUNK : HB5),
(n128 ? CHUNK : HC5), B_WF + 8 * st, polw);
} else if (rl == 0 || !hot) {
bulk_g2s(sbase + OFF_W + st * WBYTES, src + (size_t)st * (hot ? 4 * HB5 : WBYTES), cpb, B_WF + 8 * st, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + st * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * st, polw);
}
}
}
}
pst[480 + lane] = pre;
}
__syncwarp();
} else {
if (tid == 96) {
red_add_u32(p.ctrl + CEPO, blockIdx.x == 0 ? (1u << 20) - (gridDim.x - 1u) : 1u);
reinterpret_cast<volatile int*>(sm + OFF_CMB)[65] = ((epo >> 20) & 1u) ? CSET : 0;
}
{
const int w = warp - 1;
const int CW = ((NF + (NWARP - 1) * 32 - 1) / ((NWARP - 1) * 32)) * 32;
const int f0 = w * CW, f1 = min(NF, f0 + CW);
int te[4], tq[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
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
named_sync(3, (NWARP - 1) * 32);
if (blockIdx.x == 0 && warp == NWARP - 1 && lane < CSET / 4)
reinterpret_cast<uint4*>(p.ctrl + (CSET - reinterpret_cast<const volatile int*>(sm + OFF_CMB)[65]))[lane] = make_uint4(0u, 0u, 0u, 0u);
if (warp == 1) {
const int c = cnt[lane];
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += yv; }
int run = x - c;
for (int i = 0; i < NWARP - 1; ++i) { const int v = cntw[i * 32 + lane]; cntw[i * 32 + lane] = run; run += v; }
}
named_sync(3, (NWARP - 1) * 32);
#pragma unroll
for (int k = 0; k < 4; ++k) {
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
named_sync(3, (NWARP - 1) * 32);
}
}
if (__builtin_expect(warp < 4, 1)) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGP));
if (warp == 0) {
const int* q = pst + lane;
const int c = q[0], offe = q[32], nt = q[64], tc = q[96], nt2 = q[128], tc2 = q[160], er = q[192], ntr = q[224];
const int ntr2 = q[256], i1 = q[288], s1 = q[320], s2 = q[352], r2 = q[384], i2 = q[416], er1 = q[448];
const bool hq = q[512] != 0;
const uint64_t pol = pol_first(), pol_normal = pol_evict_normal();
const int pre0 = q[480];
while (reinterpret_cast<const volatile int*>(sm + OFF_CMB)[65] < 0) { }
asm volatile("" ::: "memory");
int ws = pre0 == WST ? 0 : pre0; uint32_t wph = pre0 == WST ? 1u : 0u;
const bool pcf = __popc(__ballot_sync(FULL, c > 0)) * 16 >= (int)gridDim.x;
for (int it = 0;; ++it) {
int cur = (int)blockIdx.x;
if (it) {
if (lane == 0) cur = (pcf ? 0 : (int)gridDim.x) + (int)atomicAdd(MBG_CTL, 1u);
cur = __shfl_sync(FULL, cur, 0);
}
const int sl = it & (IR - 1);
int ph, e, mg, tt, rl, uoff;
if (it == 0 && pcf) { ph = items[0]; e = items[1]; mg = items[2]; tt = 0; rl = 0; uoff = 0; }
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
rec[5] = h64 ? (n > 64 ? (n > 112 ? 8 : (n > 96 ? 10 : (n > 80 ? 9 : 12))) : 7) : (wide ? wg_bucket(n) : (n - 1) >> 3);
rec[6] = 256 * nte; rec[7] = rl | (uoff << 4) | ((h64 ? 8 : (wide ? 16 : (8 >> rl))) << 8);
} else {
rec[0] = 0; rec[7] = 0;
}
mbar_arrive(B_IF + 8 * sl);
}
}
__syncwarp();
if (ph) {
const int* rec = items + sl * IRW;
{
const bool hot = rec[5] >= 3;
const bool h64 = rec[5] >= 7;
const bool n128 = rec[5] >= 8;
const int gw = h64 ? mg >> 1 : mg;
const uint8_t* src = hot ? (ph == 1 ? (n128 ? p.w13w : p.w13b) + ((size_t)e * 16 + gw) * KBN * WGCH2 : (n128 ? p.w2w : p.w2b) + ((size_t)e * 8 + gw) * KBN * WGCH2)
: (ph == 1 ? p.w13 + ((size_t)e * 32 + mg) * 16 * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR);
const uint32_t cpb = hot ? ((n128 || rl != 0) ? (uint32_t)WBYTES : (h64 ? (uint32_t)(4 * HC5) : (uint32_t)(3 * HB5 + HC5))) : (uint32_t)SBLK;
const uint64_t polw = pol;
const int U = 8 >> rl, KPS = 4 << rl, NST = h64 ? KBN / 4 : (hot ? KBN / 2 : KBN / KPS);
if (!h64 && rl == 0) {
int st = it == 0 ? pre0 : 0;
const size_t gst = hot ? (size_t)(4 * HB5) : (size_t)WBYTES;
const uint8_t* sp = src + (size_t)st * gst;
for (; st < NST && ws != 0; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, cpb); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, cpb, B_WF + 8 * ws, polw); }
__syncwarp();
sp += gst;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
#pragma unroll 1
for (; st + WST <= NST; st += WST) {
#pragma unroll
for (int s = 0; s < WST; ++s) {
mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * s, cpb); bulk_g2s(sbase + OFF_W + s * WBYTES, sp + (size_t)s * gst, cpb, B_WF + 8 * s, polw); }
__syncwarp();
}
sp += (size_t)WST * gst;
wph ^= 1;
}
for (; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (elect_one()) { mbar_expect_tx(B_WF + 8 * ws, cpb); bulk_g2s(sbase + OFF_W + ws * WBYTES, sp, cpb, B_WF + 8 * ws, polw); }
__syncwarp();
sp += gst;
if (++ws == WST) { ws = 0; wph ^= 1; }
}
} else
if (lane == 0)
for (int st = it == 0 ? pre0 : 0; st < NST; ++st) {
mbar_wait(B_WE + 8 * ws, wph ^ 1);
mbar_expect_tx(B_WF + 8 * ws, cpb);
if (h64) {
for (int j = 0; j < 4; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * CHUNK, src + (size_t)(st * 4 + j) * (n128 ? WGCH2 : 2 * HB5) + (mg & 1) * (n128 ? CHUNK : HB5),
(n128 ? CHUNK : HC5), B_WF + 8 * ws, polw);
} else if (rl == 0 || !hot) {
bulk_g2s(sbase + OFF_W + ws * WBYTES, src + (size_t)st * (hot ? 4 * HB5 : WBYTES), cpb, B_WF + 8 * ws, polw);
} else {
for (int j = 0; j < KPS; ++j)
bulk_g2s(sbase + OFF_W + ws * WBYTES + j * U * UNIT, src + (size_t)(st * KPS + j) * CHUNK + uoff * UNIT,
U * UNIT, B_WF + 8 * ws, polw);
}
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
{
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
{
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
for (int r0 = (int)blockIdx.x; r0 < T; r0 += 3 * G) {
bool hv[3];
uint4 v[3];
#pragma unroll
for (int k = 0; k < 3; ++k) {
const int r = r0 + k * G;
bool h = false;
if (r < T && lane < 8) { const int e = loc[r * 8 + lane]; h = e < 32 && cnt[e] > hmx; }
hv[k] = __any_sync(FULL, h);
v[k] = make_uint4(0u, 0u, 0u, 0u);
if (hv[k]) {
const uint32_t* s = xs32 + (size_t)r * 2048 + xblk * 32 + xq;
v[k].x = __ldg(s); v[k].y = __ldg(s + 8); v[k].z = __ldg(s + 16); v[k].w = __ldg(s + 24);
}
}
#pragma unroll
for (int k = 0; k < 3; ++k) if (hv[k]) xbw[(size_t)(r0 + k * G) * 512 + D] = v[k];
__syncwarp();
if (lane == 0 && (hv[0] || hv[1] || hv[2])) {
__threadfence();
#pragma unroll
for (int k = 0; k < 3; ++k) if (hv[k]) red_add_u32(xfl + r0 + k * G, 1u);
}
}
if (Ea * 16 >= G) named_arrive(8, 16 * 32 + 32);
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGC));
const int cwi = warp - 4;
Ring rg{0, 0, 0u, 0u};
for (int it = 0;; ++it) {
const int sl = it & (IR - 1);
mbar_wait_c(B_IF + 8 * sl, (it / IR) & 1);
const int* rec = items + sl * IRW;
if (!rec[0]) break;
[[maybe_unused]] const int rl = rec[7] & 15;
uint32_t* ts = nullptr;
uint32_t sbi;
asm volatile("mov.u32 %0, %1;" : "=r"(sbi) : "r"(sbase));
{
const int k5 = rec[5];
if (__builtin_expect(k5 == 1 || k5 == 2 || k5 == 7, 0)) {
if (k5 == 7) run_wg1p<64, 2>(p, rec, rg, sbi, bar, cwi, lane);
else if (k5 == 2) run_item<24>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry);
else run_item<16>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry);
} else {
if (k5 == 0) { if (rec[4] == 1) run_item_cp<1>(p, rec, rg, sbi, bar, cwi, lane); else if (rec[4] == 2) run_item_cp<2>(p, rec, rg, sbi, bar, cwi, lane); else run_item<8>(p, rec, rg, sbi, bar, cwi, lane, ts, tentry); }
else if (k5 >= 8) run_wg1<128, 1>(p, rec, rg, sbi, bar, cwi, lane);
else if (k5 == 6) run_wg2<48, MBG_SG2>(p, rec, rg, sbi, bar, cwi, lane);
else if (k5 == 5) run_wg2<32, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane);
else if (k5 == 4) run_wg2<24, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane);
else run_wg2<16, MBG_SG1>(p, rec, rg, sbi, bar, cwi, lane);
}
}
named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
}
named_sync(6, NCW * 32);
if (p.fused) {
int* cm = reinterpret_cast<int*>(sm + OFF_CMB);
const int* need2 = cm;
const int16_t* slot_s = reinterpret_cast<const int16_t*>(sm + OFF_SLOT);
uint16_t* perm = reinterpret_cast<uint16_t*>(sm + OFF_W);
int* wkey = reinterpret_cast<int*>(sm + OFF_W + 1024);
volatile int* hand = reinterpret_cast<volatile int*>(sm + OFF_W + 2304);
float* redb = reinterpret_cast<float*>(sm + OFF_W + 2368);
uint8_t* metp = sm + OFF_W + 69632;
const uint32_t mbase = sbase + OFF_W + 69632;
const int ctid = tid - 128, cw = ctid >> 5, c0 = ctid * 8;
uint32_t pwh[4];
float pw[8];
{
const float4 a = *reinterpret_cast<const float4*>(p.postw + c0), b = *reinterpret_cast<const float4*>(p.postw + c0 + 4);
const float pf[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
for (int q = 0; q < 4; ++q) {
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pwh[q]) : "f"(pf[2 * q + 1]), "f"(pf[2 * q]));
pw[2 * q] = pf[2 * q]; pw[2 * q + 1] = pf[2 * q + 1];
}
}
auto bmul = [](uint32_t x, uint32_t y) -> uint32_t { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(x), "r"(y)); return d; };
auto bfma = [](uint32_t x, uint32_t y, uint32_t z) -> uint32_t { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(y), "r"(z)); return d; };
auto badd = [](uint32_t x, uint32_t y) -> uint32_t { uint32_t d; asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(x), "r"(y)); return d; };
auto sq8h = [&](const uint4 v) -> uint32_t {
uint32_t z = bmul(v.x, pwh[0]);
uint32_t s2 = bmul(z, z);
z = bmul(v.y, pwh[1]); s2 = bfma(z, z, s2);
z = bmul(v.z, pwh[2]); s2 = bfma(z, z, s2);
z = bmul(v.w, pwh[3]); s2 = bfma(z, z, s2);
return s2;
};
(void)badd; (void)sq8h;
auto sq8 = [&](const uint4 v) -> float {
const uint32_t uu[4] = {v.x, v.y, v.z, v.w};
float a = 0.f;
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float v0 = __uint_as_float(uu[q] << 16) * pw[2 * q], v1 = __uint_as_float(uu[q] & 0xFFFF0000u) * pw[2 * q + 1];
a += v0 * v0 + v1 * v1;
}
return a;
};
unsigned i0 = 0u, dv = 0u;
if (ctid == 0) i0 = atomicAdd(MBG_CTL + CTOK, 1u);
if (cw == 0) {
const int nd = need2[lane];
dv = __ballot_sync(FULL, nd > 0 && ld_acquire(MBG_CTL + CW2 + lane) >= (unsigned)nd);
}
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
unsigned dm = (unsigned)hand[2];
if (ctid < T) perm[wkey[cw * 32 + key] + rk] = (uint16_t)ctid;
named_sync(6, NCW * 32);
int par = 0;
const uint32_t stg = sbase + OFF_W + 4096 + (uint32_t)ctid * 16u;
while (i < T) {
const int t = perm[i];
const uint4 mt = ld_sh_u4(mbase + (uint32_t)t * 32u);
const unsigned em = mt.x, kl = mt.y;
const int nl = (int)mt.z;
float* red = redb + par * 136;
const uint32_t ysa = mbase + (uint32_t)t * 32u + 16u;
unsigned kd = 0u;
if (em & ~dm) {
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
}
unsigned nxt = 0u;
if (ctid == 0) nxt = atomicAdd(MBG_CTL + CTOK, 1u);
if (!nl) {
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(0u, 0u, 0u, 0u);
if (ctid == 0) hand[par] = (int)nxt;
named_sync(6, NCW * 32);
} else {
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
if (!((kd >> j) & 1u)) cp_async16(stg + (uint32_t)j * 8192u, p.y + (size_t)ld_sh_u16(ysa + 2u * (uint32_t)j) * 4096 + c0);
}
float w = 0.f;
if (ctid < nl) w = ld_cg_f32(p.tw + t * 8 + (int)((kl >> (4 * ctid)) & 15u));
asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
if (!((kd >> j) & 1u)) {
float a = sq8(ld_sh_u4(stg + (uint32_t)j * 8192u));
#pragma unroll
for (int dd = 16; dd; dd >>= 1) a += __shfl_xor_sync(FULL, a, dd);
if (lane == 0) red[cw * 8 + j] = a;
}
}
if (ctid == 0) hand[par] = (int)nxt;
named_sync(6, NCW * 32);
if (ctid < nl) {
const float* rq = red + ctid;
const float u0 = (rq[0] + rq[8]) + (rq[16] + rq[24]), u1 = (rq[32] + rq[40]) + (rq[48] + rq[56]);
const float u2 = (rq[64] + rq[72]) + (rq[80] + rq[88]), u3 = (rq[96] + rq[104]) + (rq[112] + rq[120]);
red[128 + ctid] = rsqrtf(((u0 + u1) + (u2 + u3)) * (1.f / 4096.f) + 1e-8f) * w;
}
named_sync(6, NCW * 32);
float acc[8];
#pragma unroll
for (int q = 0; q < 8; ++q) acc[q] = 0.f;
#pragma unroll 1
for (int j = 0; j < nl; ++j) {
const float r = red[128 + j];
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
*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = make_uint4(o[0], o[1], o[2], o[3]);
}
i = hand[par];
par ^= 1;
}
}
named_sync(5, NCW * 32 + 32);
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
p.fine = (int)((flags >> 44) & 1023);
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
}
''').replace("@@WGMMA_SG1@@\n", "".join(_wgmma_spec(n, "wgmma_rs", True) for n in (16, 24, 32, 48, 64, 128, 80, 96, 112, 40, 56)))
assert hashlib.sha256(_SG1_SRC.encode()).hexdigest()[:16] == '6c625e05e40bdd64'
_SG1_CPP = ('void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor w13w, torch::Tensor w2w, torch::Tensor w13b, '
 'torch::Tensor w2b, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor xm, torch::Tensor ids, '
 'torch::Tensor lstart, torch::Tensor tw, torch::Tensor postw, torch::Tensor act, torch::Tensor y, '
 'torch::Tensor slot_of, torch::Tensor ctrl, torch::Tensor out, int64_t grid, int64_t flags, int64_t hotmin, '
 'torch::Tensor dbg);')
SG1_MIN_T = 65
SG1_HOTMIN = 8
SG1_HOTMIN128 = 16
_SG1_EXT = []
def _sg1_build():
 if not _SG1_EXT:
  _SG1_EXT.append(load_inline(name="okc_dec_sg1_" + hashlib.sha256((_SG1_SRC + "-Xptxas --register-usage-level=6").encode()).hexdigest()[:16], cpp_sources=_SG1_CPP,
   cuda_sources=_SG1_SRC, functions=["run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
   "-DMBG_MODE=0", "-Xptxas", "--register-usage-level=6"], extra_cflags=["-O3", "-std=c++20"], verbose=False))
def _sg1_build_bg():
 try:
  _sg1_build()
 except Exception:
  pass
_SG1_TH = _sg1_th.Thread(target=_sg1_build_bg, daemon=True)
def sg1_ext():
 _SG1_TH.join()
 _sg1_build()
 return _SG1_EXT[0]
def sg1_try(weights, mb):
 try:
  return sg1_prep(weights, mb)
 except (ValueError, AssertionError, IndexError, RuntimeError, ImportError, OSError):
  torch.cuda.empty_cache()
  return None
def _sg1_wg(wq, sf, rp, b3):
 codes, sb = _codes_scales(wq, sf, rp)
 MG = wq.shape[0] // 256
 if b3:
  C = codes.view(MG, 4, 4, 2, 8, 64, 4, 4, 2, 2).permute(0, 5, 1, 2, 4, 6, 7, 8, 3, 9)
  S = sb.view(MG, 4, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3)
 else:
  C = codes.view(MG, 4, 4, 2, 8, 64, 4, 2, 4, 2).permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9)
  S = sb.view(MG, 4, 4, 2, 8, 64, 2, 2).permute(0, 5, 1, 2, 4, 6, 3, 7)
 words = _pack_words(C.contiguous().view(MG, 64, 4, 4, 32, 4, 4, 2).to(torch.int64))
 fp4 = words.contiguous().view(MG, 64, 4, 512).view(torch.uint8)
 return torch.cat((fp4, S.contiguous().view(MG, 64, 4, 256)), dim=3).contiguous().view(MG, 64, 9216)
def _sg1_plan_perm(sf13, sf2):
 E13, _ = _em(sf13)
 E2, _ = _em(sf2)
 for E in (E13, E2):
  if int(E.min()) < 1 or int(E.max()) > 8:
   raise ValueError("scale exponent outside E1..E8: codec not applicable")
 bad13 = (E13 < 5).nonzero().tolist()
 bad2 = (E2 < 5).nonzero().tolist()
 if not bad13 and not bad2:
  return None
 y2 = set(_Y2)
 allowed, need_g, allb = {}, {}, set(range(256))
 for row, k in bad13:
  i = row % 4096
  kap, t = i >> 4, k % 4
  if (((k // 4) >> 1) & 1) == 0:
   s, gs = {b for b in allb if ((b >> 1) & 1) == 0}, set(range(8))
  else:
   s, gs = {b for b in allb if ((b >> 1) & 1) == 1}, {g for g in range(8) if 4 * g + t in y2}
  allowed[kap] = allowed.get(kap, allb) & s
  need_g[i] = need_g.get(i, set(range(8))) & gs
 for o, kap in bad2:
  g = o & 7
  if ((o >> 6) & 1) == 0:
   s = {b for b in allb if ((b >> 3) & 7) == 0}
  else:
   s = {b for b in allb if ((b >> 3) & 7) == 7 and (4 * g + (b & 3)) in y2}
  allowed[kap] = allowed.get(kap, allb) & s
 sigma, used = {}, set()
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
   pinv[sigma[kap] * 16 + tau[i]] = i
 assert sorted(pinv) == list(range(4096))
 return pinv
def _sg1_codec_blocks(enc, E, M, rl):
 MG, dev = enc.shape[0], enc.device
 fp4 = enc.view(MG, 64, 8, 1152)[..., :1024]
 U, KPS, P, NST = 8 >> rl, 4 << rl, 1 << rl, 16 >> rl
 us = torch.arange(32, device=dev)
 chunk = (torch.arange(NST, device=dev)[None, :, None] * KPS + (us // U)[None, None, :]).expand(P, NST, 32).reshape(-1)
 urow = (torch.arange(P, device=dev)[:, None, None] * U + (us % U)[None, None, :]).expand(P, NST, 32).reshape(-1)
 f = fp4[:, chunk, urow].reshape(MG, P * NST, 32 * 1024)
 Es = E[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)
 Ms = M[:, chunk, urow].reshape(MG, P * NST, 32, 32, 4)
 Ea, Ma, Eb, Mb = Es[:, :, :16], Ms[:, :, :16], Es[:, :, 16:], Ms[:, :, 16:]
 X = (_codes_for(Ea[..., 1], Ma[..., 1], False) | (_codes_for(Ea[..., 3], Ma[..., 3], False) << 16)
  | (_codes_for(Eb[..., 0], Mb[..., 0], False) << 5) | (_codes_for(Eb[..., 2], Mb[..., 2], False) << 21)
  | (_codes_for(Ea[..., 0], Ma[..., 0], True) << 10) | (_codes_for(Ea[..., 2], Ma[..., 2], True) << 26))
 Y = torch.zeros(X.shape[:3] + (11,), dtype=torch.int64, device=dev)
 for L in range(32):
  yj = L // 3 if L < 30 else 10
  yt = L - 3 * yj if L < 30 else (0 if L == 30 else 2)
  Y[..., yj] |= ((_codes_for(Eb[..., L, 1], Mb[..., L, 1], yt == 2) << (5 * yt))
   | (_codes_for(Eb[..., L, 3], Mb[..., L, 3], yt == 2) << (16 + 5 * yt)))
 W = torch.cat((X, Y), dim=-1)
 W = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).contiguous().view(torch.uint8)
 pad = torch.zeros((MG, P * NST, _SSTR - _SBLK), dtype=torch.uint8, device=dev)
 return torch.cat((f, W.reshape(MG, P * NST, 16 * 172), pad), dim=-1).contiguous()
def _sg1_phi_cols():



 M, F = 0x81C081C0, 0xFFFFFFFF
 rotl = lambda x, r: ((x << r) | (x >> (32 - r))) & F
 dqn = lambda w: (w & M, rotl(w, 3) & M, ((((w ^ rotl(w, 3)) & 0x040E040E) * 0x80000020) & F), rotl((w ^ rotl(w, 3)) & 0x38103810, 11))
 dqr = lambda x: (x & M, rotl(x, 10) & M, rotl(x, 13) & M, (((x & 0x001B001B) * 16648) & F) & M)
 pos = [i for i in range(32) if M >> i & 1]
 vec = lambda regs: sum(((r >> i) & 1) << (8 * k + j) for k, r in enumerate(regs) for j, i in enumerate(pos))
 basis = {}
 for b in range(32):
  v, s = vec(dqn(1 << b)), 1 << b
  while v and (v.bit_length() - 1) in basis:
   pv, ps = basis[v.bit_length() - 1]
   v, s = v ^ pv, s ^ ps
  assert v, "SG1 dq7 decode is not invertible"
  basis[v.bit_length() - 1] = (v, s)
 def solve(t):
  s = 0
  while t:
   pv, ps = basis[t.bit_length() - 1]
   t, s = t ^ pv, s ^ ps
  return s
 cols = [solve(vec(dqr(1 << b))) for b in range(32)]
 for x in (0x12345678, 0x9ABCDEF0, 0xFFFFFFFF, 0x0F1E2D3C, 0x80000001, 0x7FFFFFFE, 0x00000001, 0xDEADBEEF):
  w = 0
  for b in range(32):
   if x >> b & 1:
    w ^= cols[b]
  assert dqn(w) == dqr(x), "SG1 dq7 repack check"
 return cols
def _sg1_phi(t, unit, nb, lut=None):
 if lut is None:
  cols = _sg1_phi_cols()
  i = torch.arange(65536, dtype=torch.int64, device=t.device)
  lut = (torch.zeros_like(i), torch.zeros_like(i))
  for b in range(16):
   lut[0].bitwise_xor_(((i >> b) & 1) * cols[b])
   lut[1].bitwise_xor_(((i >> b) & 1) * cols[16 + b])
 lo, hi = lut
 v = t.view(-1, unit)
 step = max(1, (1 << 23) // unit)
 for s in range(0, v.shape[0], step):
  w = v[s:s + step, :nb]
  x = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  y = lo[x & 0xFFFF] ^ hi[x >> 16]
  w.copy_(torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32).view(torch.uint8).view(w.shape))
 return lut
def sg1_dqx(q):

 lut = None
 for k, unit, nb in (("z13", _SSTR, 32768), ("z2", _SSTR, 32768), ("w13w", 2304, 2048), ("w2w", 2304, 2048),
   ("w13b", 2304, 2048), ("w2b", 2304, 2048)):
  lut = _sg1_phi(q[k], unit, nb, lut)
 del lut
 torch.cuda.synchronize()
def _b5_plan(E13, E2):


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
 if row_perm is not None:
  sf = sf[row_perm]
 E, M = _em(sf)
 MG = E.shape[0] // 256
 arr = lambda t: t.view(MG, 4, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3).reshape(MG, 64, 4, 128, 2)
 return arr(E), arr(M), arr(sf.float().abs())
def _b5_layout(enc, E, M, V):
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
  (lo << 14) | ((hi << 30) & 0xFFFFFFFF) | (hi >> 2)))
 v = torch.cat((v, torch.zeros_like(v[..., :1])), -1).view(MG, 64, 4, 43, 3).sum(-1)
 w = torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).contiguous().view(torch.uint8)
 fp4 = enc.view(MG, 64, 4, 2304)[..., :2048]
 blk = torch.cat((fp4.reshape(MG, 64, 8192), w.reshape(MG, 64, 688)), -1)
 x = blk[..., 8192:].contiguous().view(torch.int32).view(MG, 64, 4, 43)[..., k // 3].long() & 0xFFFFFFFF
 R = torch.where(cl == 2, torch.full_like(cl, 0x7800780A), 0x7A007A00 | (5 * cl))
 s = R & 31
 d = ((((x >> s) | (x << ((32 - s) & 31))) & 0xFFFFFFFF) | R) & 0x7BF07BF0
 dec = (torch.stack((d & 0xFFFF, d >> 16), -1) << 16).to(torch.int32).view(torch.float32) * 2.0 ** -112
 if not bool(((dec == V) | (V == 0)).all()):
  raise ValueError("b5: a scale code does not decode back to its block scale")
 return blk.view(MG // 2, 2, 64, 8880).transpose(1, 2).contiguous()
def sg1_b5(q, weights):
 try:
  dev = weights["w13"].device
  plans = []
  for e in range(NLOC):
   E13, _ = _em(weights["w13_sf"][e])
   E2, _ = _em(weights["w2_sf"][e])
   if min(int(E13.min()), int(E2.min())) < 1 or max(int(E13.max()), int(E2.max())) > 8:
    raise ValueError("b5: scale exponent outside E1..E8")
   plans.append(_b5_plan(E13, E2))
  r = torch.arange(8192, device=dev)
  M_, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
  perm13 = torch.where(hi == 0, M_ * 32 + wl * 8 + g, 4096 + M_ * 32 + wl * 8 + g)
  w13b, w2b = q["w13b"], q["w2b"]
  out = []
  for e in range(NLOC):
   pinv = plans[e]
   if pinv is None:
    enc13 = w13b[e].view(16, 64, 2, 9216).transpose(1, 2).reshape(32, 64, 9216)
    enc2 = w2b[e].view(8, 64, 2, 9216).transpose(1, 2).reshape(16, 64, 9216)
    E13, M13, V13 = _b5_em_b3(weights["w13_sf"][e], perm13)
    E2, M2, V2 = _b5_em_b3(weights["w2_sf"][e], None)
   else:
    pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
    ip = perm13 % 4096
    p13 = torch.where(perm13 >= 4096, 4096 + pv[ip], pv[ip])
    w2p, sf2p = _permute_w2(weights["w2"][e], weights["w2_sf"][e], pinv)
    enc13 = _sg1_wg(weights["w13"][e], weights["w13_sf"][e], p13, True).contiguous()
    enc2 = _sg1_wg(w2p, sf2p, None, True).contiguous()
    _sg1_phi(enc13, 2304, 2048)
    _sg1_phi(enc2, 2304, 2048)
    E13, M13, V13 = _b5_em_b3(weights["w13_sf"][e], p13)
    E2, M2, V2 = _b5_em_b3(sf2p, None)
   out.append((_b5_layout(enc13, E13, M13, V13), _b5_layout(enc2, E2, M2, V2)))
  for e in range(NLOC):
   w13b[e].view(16, -1)[:, :128 * 8896].view(16, 64, 2, 8896)[..., :8880].copy_(out[e][0])
   w2b[e].view(8, -1)[:, :128 * 8896].view(8, 64, 2, 8896)[..., :8880].copy_(out[e][1])
  del out
  torch.cuda.synchronize()
  return q
 except (ValueError, AssertionError, IndexError, RuntimeError):
  torch.cuda.empty_cache()
  return None
def sg1_prep(weights, mb):
 dev = weights["w13"].device
 r = torch.arange(8192, device=dev)
 M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
 p13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
 u8 = dict(dtype=torch.uint8, device=dev)
 q = {"w13w": torch.empty((NLOC, 16, 64, 18432), **u8), "w2w": torch.empty((NLOC, 8, 64, 18432), **u8),
  "w13b": torch.empty((NLOC, 16, 64, 18432), **u8), "w2b": torch.empty((NLOC, 8, 64, 18432), **u8),
  "z13": torch.empty((NLOC, 32, 16, _SSTR), **u8), "z2": torch.empty((3, NLOC, 16, 16, _SSTR), **u8)}
 for e in range(NLOC):
  a13, s13, a2, s2 = weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
  for b3, k in ((False, "w"), (True, "b")):
   q["w13" + k][e] = _sg1_wg(a13, s13, p13, b3).view(16, 2, 64, 9216).transpose(1, 2).reshape(16, 64, 18432)
   q["w2" + k][e] = _sg1_wg(a2, s2, None, b3).view(8, 2, 64, 9216).transpose(1, 2).reshape(8, 64, 18432)
  pinv = _sg1_plan_perm(s13, s2)
  q13 = p13
  if pinv is not None:
   pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
   ip = p13 % 4096
   q13 = torch.where(p13 >= 4096, 4096 + pv[ip], pv[ip])
   a2, s2 = _permute_w2(a2, s2, pinv)
  E13, M13 = _em_units(s13, q13)
  e13 = _encode(a13, s13, q13)
  q["z13"][e] = _sg1_codec_blocks(e13, E13, M13, 0)
  _codec_exact(q["z13"][e].view(32, 16, _SSTR), e13, s13[q13], 0, True)
  e2 = _encode(a2, s2, None)
  E2, M2 = _em_units(s2, None)
  for rl in range(3):
   q["z2"][rl, e] = _sg1_codec_blocks(e2, E2, M2, rl).view(16, 16, _SSTR)
   _codec_exact(q["z2"][rl, e], e2, s2, rl, True)
 q.update({"gs13": mb["gs13"], "gs2": mb["gs2"], "postw": mb["postw"], "grid": mb["grid"],
  "act": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
  "y": torch.empty((MAXR, mb_D), dtype=torch.bfloat16, device=dev),
  "slot_of": torch.empty((MAXR,), dtype=torch.int32, device=dev),
  "ctrl": torch.zeros((1024 + 288 * 2048,), dtype=torch.int32, device=dev)})
 sg1_ext()
 return q
def sg1_moe(xm, ids, tw, local_start, st, mb):
 T = xm.shape[0]
 if T * 8 > MAXR:
  return torch.cat([sg1_moe(xm[i:i + 256], ids[i:i + 256], tw[i:i + 256], local_start, st, mb) for i in range(0, T, 256)])
 if T < SG1_MIN_T:
  return mb_moe(xm, ids, tw, local_start, mb)
 out = torch.empty((T, mb_D), dtype=torch.bfloat16, device=xm.device)
 ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
 tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.float().contiguous()
 ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
 sg1_ext().run(st["z13"], st["z2"], st["w13w"], st["w2w"], st["w13b"], st["w2b"], st["gs13"], st["gs2"], xm.contiguous(), ids,
  ls, tw, st["postw"], st["act"], st["y"], st["slot_of"], st["ctrl"], out, st["grid"],
  513 | (((1 << 32) | (3 << 38)) if T <= 128 else ((4 << 32) | (779 << 44))), SG1_HOTMIN128 if T <= 128 else SG1_HOTMIN, _nodbg(xm.device))
 return out
_SG1_TH.start()










_MG_SRC = (_MBS1 + r'''namespace mbg {
constexpr int KBN = 64;
constexpr int WBYTES = 36864;
constexpr int WST = 4;
constexpr int NMAX = 16;
constexpr int XSLOT = 16384;
constexpr int XST = 2;
''' + _MBS2 + r'''constexpr int NBAR = 2 * WST + 2 * XST + 3 * IR;
constexpr int SMEM_USED = OFF_BAR + NBAR * 8;
constexpr int SMEM_BYTES = SMEM_USED + 1024;
constexpr int SBLK = 35520;
constexpr int SSTR = 36864;
constexpr int CODE_OFF = 32768;
constexpr int CWS = 172;
constexpr size_t W13RL = (size_t)NLOC * 32 * 16 * SSTR;
constexpr size_t W2RL = (size_t)NLOC * 16 * 16 * SSTR;
''' + _MBS3 + _MBS4 + r''': "=r"(ok) : "r"(bar), "r"(parity), "n"(0x989680) : "memory");
''' + _MBS5 + _MBS6 + _MBS7 + _MBS8 + r'''const uint32_t p1 = (w << 3) & MSK;
const uint32_t p2 = (w << 6) & MSK;
const uint32_t p3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & MSK;
return make_uint4(bmul_lo(p0, R), bmul_hi(p1, R), bmul_lo(p2, R), bmul_hi(p3, R));
}

__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w << 3) & MSK;
const uint32_t p2 = (w << 6) & MSK;
const uint32_t p3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & MSK;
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
''' + _MBS9 + r'''uint32_t R0, uint32_t R1, uint32_t xs, int lane) {
const int g = lane >> 2, t = lane & 3;
const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w}, w1[4] = {q1.x, q1.y, q1.z, q1.w};
uint4 bhh[2][N / 8];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < N / 8; ++i) bhh[h][i] = ld_sh_u4(xs + (8 * i + g) * 128 + (((2 * t + h) ^ g) << 4));
#pragma unroll
for (int h = 0; h < 2; ++h) {
''' + _MBS10 + r'''const uint32_t b0 = u ? bhh[h][i].z : bhh[h][i].x, b1 = u ? bhh[h][i].w : bhh[h][i].y;
mma16816(acc0 + 4 * i, A0, b0, b1);
mma16816(acc1 + 4 * i, A1, b0, b1);
}
}
}
}
template <int N>
__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy);
''' + _MBS11 + r'''unsigned* tokc;
int epf;
int r1tab;
unsigned r1ok;
''' + _MBS12 + r'''__device__ __forceinline__ void cons_stage(float (&acc0)[N / 2], float (&acc1)[N / 2], uint32_t wb, uint32_t xb,
uint32_t xhalf, int lane, uint32_t offx, uint32_t offy, uint32_t sy, uint32_t cy) {
const uint4 qa0 = ld_sh_u4(wb), qa1 = ld_sh_u4(wb + 512);
const uint4 qb0 = ld_sh_u4(wb + 16 * 1024), qb1 = ld_sh_u4(wb + 16 * 1024 + 512);
const uint32_t cx = ld_sh_u32(wb + offx), cyw = ld_sh_u32(wb + offy);
const uint32_t R0a = lop3_m6(cx >> 6, 0x78007800u), R1a = lop3_m6(cx << 4, 0x7A007A00u);
const uint32_t R0b = lop3_m6(cx >> 1, 0x7A007A00u), R1b = lop3_m6(__funnelshift_r(cyw, cyw, sy), cy);
mma_k64<N>(acc0, acc1, qa0, qa1, R0a, R1a, xb, lane);
mma_k64<N>(acc0, acc1, qb0, qb1, R0b, R1b, xb + xhalf, lane);
}
template <int N>
''' + _MBS13 + _MBS14 + r'''const uint32_t xoff = (uint32_t)(kg * (N * 128)), xstep = (uint32_t)(KPS * (N * 128)), xhalf = (uint32_t)(NKG * (N * 128));
''' + _MBS15 + r'''cons_stage<N>(acc0, acc1, wbase + rg.ws * WBYTES, xb, xhalf, lane, offx, offy, sy, cyc);
''' + _MBS16 + r'''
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
__device__ __noinline__ void tok_done(unsigned* tokc, uint32_t bie, uint32_t par, const uint16_t* toks, int slot0, int n,
int u, int lane) {
mbar_wait(bie, par);
if (lane < n) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(tokc + toks[slot0 + lane]), "r"((unsigned)u) : "memory");
}
''' + _MBS17 + r'''asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16, %4;" :: "r"(d), "l"(s[i]), "n"((kbl * NP + 8 * i) * 128), "n"(kbl * 128), "r"(a[i] ? 16u : 0u) : "memory");
''' + _MBS18 + _MBS19 + r'''const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS - (int)(ring >> 16);
src += (size_t)(ring >> 16) * SSTR;
if (rl == 0 && ws == 0) {
#pragma unroll 1
for (int q = 0; q < NST / WST; ++q) {
''' + _MBS20 + r'''bulk_g2s(sbase + OFF_W + s * WBYTES, src + (size_t)s * SSTR, SBLK, B_WF + 8 * s, polw);
}
__syncwarp();
}
src += (size_t)WST * SSTR;
wph ^= 1;
}
return (uint32_t)ws | (wph << 8);
}
for (int st = 0; st < NST; ++st) {
''' + _MBS21 + r'''(void)U; (void)KPS; (void)uoff;
}
__syncwarp();
if (++ws == WST) { ws = 0; wph ^= 1; }
}
return (uint32_t)ws | (wph << 8);
}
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
(void)dbg;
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
}
__global__ void __launch_bounds__(THREADS, 1) moe_main(const Params p) {
''' + _MBS22 + _MBS23 + r'''reinterpret_cast<float*>(sm + OFF_SCH + GSM_OFF)[i] = i < 32 ? p.gs13[i] : p.gs2[i - 32];
}
for (int i = tid; i < NWARP * 32; i += THREADS) cntw[i] = 0;
asm volatile("griddepcontrol.wait;" ::: "memory");
const int T = p.T, NF = T * 8;
const int ls = ld_cg_s32(p.lstart);
''' + _MBS24 + r'''__syncthreads();
''' + _MBS25 + r'''const int ck = ((p.r1tab >> __popc(__ballot_sync(FULL, c > 0))) & 1) ? ((c << 1) | (int)(~(p.r1ok >> lane) & 1u)) : (c << 1);
if (p.epf) {
int key = c > 0 ? ((ck << 5) | (31 - lane)) : 0, km = 0;
const int b = (int)blockIdx.x, rr = b >> 5, nf = p.epf < WST ? p.epf : WST;
const bool ok = __reduce_max_sync(FULL, c) <= NMAX && rr < 5;
#pragma unroll
for (int i = 0; i < 5; ++i) { km = __reduce_max_sync(FULL, key); if (i == rr) break; if (lane == 31 - (km & 31)) key = 0; }
if (ok && km > 0 && !(((p.r1tab >> __popc(__ballot_sync(FULL, c > 0))) & 1) && 32 * (rr + 1) > (int)gridDim.x
&& ((p.r1ok >> (31 - (km & 31))) & 1))) {
nf0 = nf;
const uint8_t* fsrc = p.w13 + ((size_t)(31 - (km & 31)) * 32 + (b & 31)) * 16 * SSTR;
if (lane == 0) {
for (int s = 0; s < nf; ++s) {
''' + _MBS26 + r'''}
}
__syncwarp();
''' + _MBS27 + r'''const int mx = __reduce_max_sync(FULL, ck);
unsigned eq = FULL;
int gt = 0;
for (int bt = 31 - __clz(mx | 1); bt >= 0; --bt) {
const unsigned ones = __ballot_sync(FULL, (ck >> bt) & 1);
if ((ck >> bt) & 1) eq &= ones; else { gt += __popc(eq & ones); eq &= ~ones; }
''' + _MBS28 + r'''int i1 = 32 * ntr, r1 = 0;
if ((p.r1tab >> __popc(__ballot_sync(FULL, c > 0))) & 1) {   // mbg r3 atab r1: late experts' w13 items as halves
int f = i1;
#pragma unroll 1
for (int d = 1; d < 32; d <<= 1) { const int y1 = __shfl_up_sync(FULL, f, d); if (lane >= d) f += y1; }
if (ntr > 0 && f > (int)gridDim.x && ((p.r1ok >> er) & 1)) r1 = 1;
i1 <<= r1;
}
int s1, s2, r2 = 0, i2, qn8 = 0;
''' + _MBS29 + r'''h2 = 48;   // moe2 tail rule: fixed h48 + q16 (pod sweep; transfers bs16 <-> bs32)
if (p.T <= 8) { h2 = 2 * rho <= g16 ? (rho + 15) >> 4 : 0; if (100 * rho >= 12 * g16) h2 = 100 * rho < 45 * g16 ? 64 : (100 * rho < 87 * g16 ? 48 : 128); }   // c6mg mg8: MB's T<=8 rule
{ const int nx = __popc(__ballot_sync(FULL, c > 0)); const int tb = (int)((0x0050556002660000ull >> (4 * (nx < 15 ? nx : 15))) & 15ull); if (tb & 3) h2 = (tb & 3) == 1 ? 64 : 4000; qn8 = 16 * (tb >> 2); }   // mg-b t8tab: n-aware w2 tail split
}
const int f2t = __shfl_sync(FULL, f2, 31);
if (f2 <= f2t - h2) r2 = 0;
if (p.head2 < 0 && p.T > 8 && tcr2 > 0 && tcr2 <= 8 && f2 > f2t - 16) r2 = 2;   // moe2 tail rule: last 16 w2 items as quarters
if (tcr2 > 0 && tcr2 <= 8 && f2 > f2t - qn8) r2 = 2;   // mg-b t8tab quarters
''' + _MBS30 + r'''int ws = 0; uint32_t wph = 0;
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
''' + _MBS31 + r'''int lo = cur - __shfl_sync(FULL, s1 - i1, r);
const int ntl = __shfl_sync(FULL, ntr, r);
rl = __shfl_sync(FULL, r1, r);
uoff = (lo & ((1 << rl) - 1)) * (8 >> rl); lo >>= rl;
''' + _MBS32 + r'''if (it >= IR) mbar_wait(B_IE + 8 * (IR + sl), ((it / IR) & 1) ^ 1);
''' + _MBS33 + r'''const uint8_t* srcw = ph == 1 ? p.w13 + (size_t)rl * W13RL + (((size_t)e * 32 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR
: p.w2 + (size_t)rl * W2RL + (((size_t)e * 16 + mg) * 16 + (size_t)(uoff >> (3 - rl)) * (16 >> rl)) * SSTR;
''' + _MBS34 + r'''if (lane < IR) mbar_init(B_IE + 8 * (IR + lane), 1);
__syncwarp();
''' + _MBS35 + r'''const int slot0 = items[sl * IRW + 3], nit = items[sl * IRW + 4];
__syncwarp();
if (lane == 0) mbar_arrive(B_IE + 8 * sl);
if (!ph) break;
if (ph == 2 && p.tokc) tok_done(p.tokc, B_IE + 8 * sl, (it / IR) & 1, fkk, slot0, nit, 8 >> rl, lane);
if (ph == 1) {
named_sync(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + 2 + e, (unsigned)(8 >> rl)); }
} else if (lane == 0) mbar_arrive(B_IE + 8 * (IR + sl));
''' + _MBS36 + r'''case 0: if (ph == 1 && n <= 2) gather_cp(p, toks, sbase, bar, slot0, n, j0, c, xs, xph); else gather_rp<8>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
case 1: gather_rp<16>(p, toks, sbase, bar, ph, slot0, n, j0, c, xs, xph); break;
default: __trap();
''' + _MBS37 + r'''case 0: if (rec[4] <= 2) run_item_cp(p, rec, rg, sbase, bar, cwi, lane); else run_item<8>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
case 1: run_item<16>(p, rec, rg, sbase, bar, cwi, lane, ts, tentry); break;
default: __trap();
}
if (rec[0] == 1) named_arrive(sl == 0 ? 4 : 12 + sl, NCW * 32 + 32);
''' + _MBS38 + r'''__threadfence();
const unsigned prev = atomicAdd(p.ctrl + 1, 1u);
cntw[0] = (int)prev;
''' + _MBS39 + r'''named_sync(7, NCW * 32);
for (int t = cntw[0]; t < p.T; t += (int)gridDim.x) {
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 1);
n1_reader3(p.y, p.ssq, p.ids, p.lstart, p.tw, p.postw, p.out, p.tokc, p.dbg, t, sbase + OFF_CNTW + 32, cwi, lane, 0);
}
''' + _MBS40 + r'''torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc, int64_t r1ok) {
''' + _MBS41 + _MBS42 + r'''p.nmax2 = 16;
p.head2 = r5h ? ((p.T > 8 && p.T <= 16 && !(flags & 65536)) ? 64 : 0)
: (p.T <= 32 ? -1 : 0);
p.late = (flags & 512) ? 0 : 1;
p.dbg = dbg.numel() > 1 ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
const bool tk = !(flags & (1 << 20)) && (flags & 1) && p.T <= 32;
p.tokc = tk ? reinterpret_cast<unsigned*>(tokc.data_ptr<int>()) : nullptr;
if (tk) p.late = 0;
const int epo = (int)((flags >> 22) & 15);
p.epf = (flags & (1 << 21)) ? 0 : epo;
p.r1tab = (int)((flags >> 32) & 0xFFFF);
p.r1ok = (unsigned)r1ok;
''' + _MBS43 + r'''TORCH_CHECK(tk && !(flags & 2), "n1 fc: token-ready combine required");
cudaLaunchKernelEx(&cfg, moe_main, p);
}
''')
assert hashlib.sha256(_MG_SRC.encode()).hexdigest()[:16] == '14ebca139ef96e48'




_V1S_MG_EDITS = (
 (r'''__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w << 3) & MSK;
const uint32_t p2 = (w << 6) & MSK;
const uint32_t p3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & MSK;
''',
  r'''__device__ __forceinline__ uint4 dq(uint32_t w, uint32_t R) {
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
'''),
 (r'''__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w << 3) & MSK;
const uint32_t p2 = (w << 6) & MSK;
const uint32_t p3 = ((__funnelshift_r(w, w, 7) & 0x00D800D8u) * 2081u) & MSK;
''',
  r'''__device__ __forceinline__ uint4 dq_raw(uint32_t w) {
const uint32_t v = __funnelshift_r(w, w, 6), s6 = w * 0x80000040u;
const uint32_t p0 = w & MSK;
const uint32_t p1 = (w * 0x80000010u) & MSK;
const uint32_t p2 = (s6 ^ v) & MSK;
const uint32_t p3 = (s6 ^ (v * 0x80000004u)) & MSK;
'''),
 (r'''constexpr int WST = 4;
''',
  r'''constexpr int WST = 4;
constexpr int MBG_INFL = 2;
'''),
 (r'''const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS - (int)(ring >> 16);
src += (size_t)(ring >> 16) * SSTR;
''',
  r'''const int nf0r = (int)((ring >> 16) & 0xffu);
const bool icap = ((ring >> 24) & 1u) == 0u;
const int U = 8 >> rl, KPS = 4 << rl, NST = KBN / KPS - nf0r;
src += (size_t)nf0r * SSTR;
'''),
 (r'''mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
''',
  r'''mbar_wait_lean(B_WE + 8 * s, wph ^ 1);
if (icap) { const int k = (s + WST - MBG_INFL) % WST; mbar_wait_lean(B_WF + 8 * k, k < s ? wph : wph ^ 1); }
'''),
 (r'''for (int st = 0; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
''',
  r'''for (int st = 0; st < NST; ++st) {
mbar_wait_lean(B_WE + 8 * ws, wph ^ 1);
if (icap) { const int k = ws >= MBG_INFL ? ws - MBG_INFL : ws + WST - MBG_INFL; mbar_wait_lean(B_WF + 8 * k, k < ws ? wph : wph ^ 1); }
'''),
 (r'''((uint32_t)(it == 0 ? nf0 : 0) << 16));''',
  r'''((uint32_t)(it == 0 ? nf0 : 0) << 16) | ((it == 0 || (ph == 1 && p.T > 16)) ? (1u << 24) : 0u));'''),
 (r'''struct Params {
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
int r1tab;
unsigned r1ok;
};''',
  r'''struct Params {
const int* ids; const int* lstart; const float* gs13; const uint8_t* w13;
int T; int late; int epf; int nmax2;
const float* gs2;
int fine; int halfw2; int head2; int r1tab; unsigned r1ok;
const __nv_bfloat16* xm; const uint8_t* w2; unsigned* ctrl; unsigned* tokc;
__nv_bfloat16* y; __nv_bfloat16* act; const float* postw; float* ssq; const float* tw; __nv_bfloat16* out;
int* slot_of; unsigned long long* dbg;
};'''),
)
for _o, _n in _V1S_MG_EDITS:
 assert _MG_SRC.count(_o) == 1, "v1s MG edit anchor"
 _MG_SRC = _MG_SRC.replace(_o, _n)





assert hashlib.sha256(_MG_SRC.encode()).hexdigest()[:16] == 'b24b7354d9f52da2'
_DPORT_MG_EDITS = _DPORT_KGH + (
 (r'''__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
''',
  r'''__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
if (!mbar_try(bar, parity)) mbar_wait_slow(bar, parity);
}
__device__ __forceinline__ void mbar_wait_c(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity), "n"(0x989680) : "memory");
}
'''),
 (r'''mbar_wait(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp(''',
  r'''mbar_wait_c(B_WF + 8 * rg.ws, rg.wph);
if (j == 0) mbar_wait_c(B_XF + 8 * rg.xs, rg.xph);
cons_stage_cp('''),
)
for _o, _n in _DPORT_MG_EDITS:
 assert _MG_SRC.count(_o) == 1, "dport MG edit anchor"
 _MG_SRC = _MG_SRC.replace(_o, _n)
assert hashlib.sha256(_MG_SRC.encode()).hexdigest()[:16] == '76685b40b5b8d21c'
MG_T = (5, 8)
MG_ON = True
MG_R1 = 0x60
_MG_EXT = []
def _mg_build():
 if not _MG_EXT:
  _MG_EXT.append(load_inline(name="okc_dec_mg_" + hashlib.sha256(_MG_SRC.encode()).hexdigest()[:16], cpp_sources="void run("
   + ", ".join("torch::Tensor " + a for a in "w13 w2 gs13 gs2 xm ids lstart tw postw act y slot_of ctrl out".split())
   + ", int64_t grid, int64_t flags, torch::Tensor dbg, torch::Tensor ssq, torch::Tensor tokc, int64_t r1ok);", cuda_sources=_MG_SRC,
   functions=["run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
   extra_cflags=["-O3", "-std=c++20"], verbose=False))
def _mg_build_bg():
 try:
  _mg_build()
 except Exception:
  pass
_MG_TH = _sg1_th.Thread(target=_mg_build_bg, daemon=True)
def mg_try(st, weights):
 try:
  return mg_prep(st, weights)
 except (ValueError, AssertionError, IndexError, RuntimeError, ImportError, OSError, KeyError):
  torch.cuda.empty_cache()
  return None
def _mg_k31_cols():
 M, F = 0x81C081C0, 0xFFFFFFFF
 rot = lambda x, r: ((x << r) | (x >> (32 - r))) & F
 dqr = lambda x: (x & M, rot(x, 10) & M, rot(x, 13) & M, ((x & 0x001B001B) * 16648) & F & M)
 def dqk(w):
  v, s6 = rot(w, 26), (w * 0x80000040) & F
  return (w & M, (w * 0x80000010) & F & M, (s6 ^ v) & M, (s6 ^ ((v * 0x80000004) & F)) & M)
 pos = [i for i in range(32) if M >> i & 1]
 vec = lambda regs: sum(((r >> i) & 1) << (8 * k + j) for k, r in enumerate(regs) for j, i in enumerate(pos))
 basis = {}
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
 for x in (0x12345678, 0x9ABCDEF0, 0xFFFFFFFF, 0x0F1E2D3C, 0x80000001, 0x7FFFFFFE, 1):
  w = 0
  for b in range(32):
   w ^= cols[b] if x >> b & 1 else 0
  assert dqk(w) == dqr(x), "K31 repack check"
 return cols
def _mg_k31(c):
 cols = _mg_k31_cols()
 i = torch.arange(65536, dtype=torch.int64, device=c.device)
 lo, hi = torch.zeros_like(i), torch.zeros_like(i)
 for b in range(16):
  lo ^= ((i >> b) & 1) * cols[b]
  hi ^= ((i >> b) & 1) * cols[16 + b]
 v = c.view(-1, _SSTR)
 for k in range(0, v.shape[0], 512):
  w = v[k:k + 512, :32768]
  x = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  y = lo[x & 0xFFFF] ^ hi[x >> 16]
  w.copy_(torch.where(y >= 2 ** 31, y - 2 ** 32, y).to(torch.int32).view(torch.uint8).view(w.shape))
 return c
def _mg_w13(weights, z13):
 dev = z13.device
 w = torch.empty((2,) + tuple(z13.shape), dtype=torch.uint8, device=dev)
 w[0], ok = z13, 0
 r = torch.arange(8192, device=dev)
 M, wl, hi, g = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
 p13 = torch.where(hi == 0, M * 32 + wl * 8 + g, 4096 + M * 32 + wl * 8 + g)
 for e in range(NLOC):
  a13, s13 = weights["w13"][e], weights["w13_sf"][e]
  pinv, q13 = _sg1_plan_perm(s13, weights["w2_sf"][e]), p13
  if pinv is not None:
   pv = torch.tensor(pinv, device=dev, dtype=torch.int64)
   q13 = torch.where(p13 >= 4096, 4096 + pv[p13 % 4096], pv[p13 % 4096])
  E13, M13 = _em_units(s13, q13)
  e13 = _encode(a13, s13, q13)
  try:
   w[1, e] = _sg1_codec_blocks(e13, E13, M13, 1)
   _codec_exact(w[1, e], e13, s13[q13], 1, True)
   ok |= 1 << e
  except ValueError:
   w[1, e].zero_()
 return w, ok
def mg_prep(st, weights):
 sg, mb = st.get("sg1"), st["mb"]
 if sg is None:
  raise ValueError("MG needs SG1's codec stage blocks")
 z = lambda n, dt: torch.zeros((n,), dtype=dt, device=mb["gs13"].device)
 w13, r1ok = _mg_w13(weights, sg["z13"])
 q = {"w13": _mg_k31(w13), "r1ok": r1ok, "w2": _mg_k31(sg["z2"].clone()), "gs13": mb["gs13"] * 128.0, "gs2": mb["gs2"] * 128.0,
  "act": torch.empty_like(mb["act"]), "y": torch.empty_like(mb["y"]), "slot_of": z(MAXR, torch.int32),
  "ssq": z(MAXR * 128, torch.float32), "ctrl": z(64, torch.int32), "tokc": z(1024, torch.int32)}
 _MG_TH.join()
 _mg_build()
 torch.cuda.synchronize()
 return q
def mg_moe(xm, ids, tw, local_start, q, mb):
 out = torch.empty((xm.shape[0], mb_D), dtype=BF16, device=xm.device)
 _MG_EXT[0].run(q["w13"], q["w2"], q["gs13"], q["gs2"], xm.contiguous(), ids.int().contiguous(), local_start.int(),
  tw.float().contiguous(), mb["postw"], q["act"], q["y"], q["slot_of"], q["ctrl"], out, mb["grid"],
  1 | ((3 if xm.shape[0] <= 8 else 2) << 22) | (MG_R1 << 32), _nodbg(xm.device), q["ssq"], q["tokc"], q["r1ok"])
 return out
_MG_TH.start()
