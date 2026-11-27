# okc: problem=muse_attention_decode
# okc-strip: comments removed from src 5fd7f50ff121+dirty, version vk18ds
from typing import TypedDict
import torch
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
CUDA_SRC = r"""#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <torch/types.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
namespace {
constexpr int HD = 64;
constexpr int T = 64;
constexpr int ROWB = 128;
constexpr int TILE_BYTES = T * ROWB;
constexpr int SMEM_ALIGN = 1024;
constexpr float RMS_EPS = 1e-5f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float P_OFFSET = 8.f;
#ifndef OKC_LSUM_F32
#define OKC_LSUM_F32 0
#endif
#if OKC_LSUM_F32 == 2
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
#endif
#ifndef OKC_LZ
#define OKC_LZ 3
#endif
#ifndef OKC_LZ_OFF
#define OKC_LZ_OFF 0
#endif
constexpr float LZ_OFFSET = OKC_LZ_OFF, LZ_BOUND = 8.75f - OKC_LZ_OFF;
constexpr float LZ2_BOUND = 8.5f - OKC_LZ_OFF;
#ifndef OKC_WS4_F
#define OKC_WS4_F 1
#endif
#ifndef OKC_WS4_OFF
#define OKC_WS4_OFF 6
#endif
constexpr float WS4_OFF = OKC_WS4_OFF, WS4_BOUND = 8.5f - OKC_WS4_OFF;
#ifndef OKC_WS_HOLDK
#define OKC_WS_HOLDK 1
#endif
#ifndef OKC_WS_EXACT
#define OKC_WS_EXACT 0
#endif
constexpr float WS_P_OFFSET = OKC_WS_EXACT ? 8.f : 6.f, WS_RESC = OKC_WS_EXACT ? 0.f : 2.75f;
#ifndef OKC_CY_TBL
#define OKC_CY_TBL 0
#endif
constexpr int DBG_STRIDE = 40;
#ifdef OKC_F16PART
#error "OKC_F16PART is replaced by OKC_F16R"
#endif
#ifndef OKC_F16R
#define OKC_F16R 2
#endif
#ifndef OKC_PV_FP32
#define OKC_PV_FP32 0
#endif
constexpr bool PVF = OKC_PV_FP32;
#ifndef OKC_HEAD_ORD
#define OKC_HEAD_ORD 3
#endif
#ifndef OKC_PRO_EARLY
#define OKC_PRO_EARLY 0
#endif
#ifndef OKC_IDX_EARLY
#define OKC_IDX_EARLY 1
#endif
#ifndef OKC_HD2
#define OKC_HD2 1
#endif
#ifndef OKC_DEV_BITS
#define OKC_DEV_BITS 1
#endif
#ifndef OKC_SG_PARAM
#define OKC_SG_PARAM 0
#endif
#ifndef OKC_CM_PRE
#define OKC_CM_PRE 1
#endif
#ifndef OKC_CM_EARLYW
#define OKC_CM_EARLYW 0
#endif
#ifndef OKC_CM_O16
#define OKC_CM_O16 0
#endif
#if OKC_CM_O16 && !OKC_CM_PRE
#error "OKC_CM_O16 needs OKC_CM_PRE"
#endif
#ifndef OKC_PAR_OUT
#define OKC_PAR_OUT 0
#endif
#ifndef OKC_WS_ZF
#define OKC_WS_ZF 1
#endif
#ifndef OKC_VT_HALF
#define OKC_VT_HALF 1
#endif
#ifndef OKC_TAIL_APX
#define OKC_TAIL_APX 0
#endif
#ifndef OKC_SEQ_LATE
#define OKC_SEQ_LATE 0
#endif
#ifndef OKC_NP_RCP
#define OKC_NP_RCP 1
#endif
#ifndef OKC_WS_RCP
#define OKC_WS_RCP 0
#endif
#ifndef OKC_WS_IDX2
#define OKC_WS_IDX2 0
#endif
#ifndef OKC_NC4MERGE
#define OKC_NC4MERGE 1
#endif
template <bool H>
using part_tt = std::conditional_t<H, __half, float>;
__device__ __forceinline__ void st_part4(__half* dst, float4 v, float il) {
  const __half2 a = __floats2half2_rn(v.x * il, v.y * il), b = __floats2half2_rn(v.z * il, v.w * il);
  *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ void st_part4(float* dst, float4 v, float) {
#if OKC_ABL_NOPART
  if (v.x == 0x1p-120f) *reinterpret_cast<float4*>(dst) = v;
#else
  *reinterpret_cast<float4*>(dst) = v;
#endif
}
__device__ __forceinline__ float4 ld_part4(const __half* src) {
  const uint2 r = __ldcg(reinterpret_cast<const uint2*>(src));
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 ld_part4(const float* src) { return __ldcg(reinterpret_cast<const float4*>(src)); }
template <bool H>
__device__ __forceinline__ float part_il(float l) { return H && l > 0.f ? 1.f / l : 0.f; }
#if defined(OKC_TL) || defined(OKC_PHASES)
#define DBG_OF(p) ((p).dbg)
#else
#define DBG_OF(p) (static_cast<unsigned long long*>(nullptr))
#endif
struct Params {
  unsigned long long* dbg;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const __nv_bfloat16* qkv;
  int B, Hq, Hkv, page_size, max_pages, window, nsplit, rope;
  float sm_scale;
  int variant;
  unsigned rnp;
#if !OKC_PAR_OUT
  int sg_g, sg_lo, sg_st;
#endif
  int kv_rows;
#if OKC_PAR_OUT
  __nv_bfloat16* out;
#endif
  const int64_t* positions;
  const int64_t* cache_loc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  void* part_o;
  float* part_ml;
  int* cnt;
#if !OKC_PAR_OUT
  __nv_bfloat16* out;
#endif
  float* fr_o;
  float* fr_l;
  unsigned* fr_cnt;
  unsigned* fr_mask;
  int fr_nc;
  int fr_last;
#if OKC_PAR_OUT
  int sg_g, sg_lo, sg_st;
#endif
};
static_assert(!OKC_PAR_OUT || offsetof(Params, out) == 0x60, "out at c[0x0][0x270]");
template <bool H>
__device__ __forceinline__ part_tt<H>* pto(const Params& p) { return static_cast<part_tt<H>*>(p.part_o); }
struct CParams {
  const void* part_o;
  const float* part_ml;
  const __nv_bfloat16* qkv;
  const float* v_scale;
  __nv_bfloat16* out;
  int rows, L, Hq, Hkv, np;
  unsigned long long* dbg;
};
struct DbgRow {
  const Params& p;
  __device__ __forceinline__ explicit operator bool() const { return DBG_OF(p) != nullptr; }
  __device__ __forceinline__ unsigned long long& operator[](int k) const {
    unsigned x, y, z;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(y));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(z));
    return p.dbg[DBG_STRIDE * ((static_cast<size_t>(z) * gridDim.y + y) * gridDim.x + x) + k];
  }
};
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef OKC_TL
__device__ __forceinline__ unsigned long long gtimer_after(unsigned x) {
  unsigned long long t;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %1, 0x7fc00001;\n @q mov.u64 %0, %%globaltimer;\n"
               " @!q mov.u64 %0, 1;\n}" : "=l"(t) : "r"(x));
  return t;
}
#endif
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
constexpr float FR_LIM = 80.f;
constexpr int FR_MAXSPLIT = 256;
__device__ __forceinline__ void red_add(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_add4(float* a, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  red_add(a, v.x);
  red_add(a + 1, v.y);
  red_add(a + 2, v.z);
  red_add(a + 3, v.w);
#endif
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ unsigned ld_relaxed_u(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_at_least(const int* p, int target) {
  if (ld_acquire(p) >= target) return;
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(64);
  }
  ld_acquire(p);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async16s(uint32_t s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4sz(uint32_t s, const void* gmem, uint32_t src_size) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(s), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ const uint8_t* row_ptr(const uint8_t* base, int idx, int rowstride) {
  const uint8_t* r;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(idx), "r"(rowstride), "l"(base));
  return r;
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem)
               : "memory");
}
__device__ __forceinline__ void cp_async16_if(void* smem, const void* gmem, bool c) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16;\n}\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem), "r"(static_cast<int>(c)));
}
__device__ __forceinline__ int ld4_now(const int* g) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(g));
  return r;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void mma_fold(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  d[0] += __uint_as_float(((a[0] ^ b0) & 0x007fffffu) | 0x3c000000u);
  d[1] += __uint_as_float(((a[1] ^ b1) & 0x007fffffu) | 0x3c000000u);
  d[2] += __uint_as_float(((a[2] ^ b0) & 0x007fffffu) | 0x3c000000u);
  d[3] += __uint_as_float(((a[3] ^ b1) & 0x007fffffu) | 0x3c000000u);
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if OKC_ABL_NOMMA
  mma_fold(d, a, b0, b1);
#else
#ifdef OKC_NOCVT
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#if OKC_NOCVT == 1
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[1]), "r"(a[0]), "r"(a[3]), "r"(a[2]), "r"(b1), "r"(b0));
#endif
#else
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
#endif
}
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ uint32_t f16x2_e4m3x2(uint32_t x) {
  uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(static_cast<uint16_t>(x)));
  return d;
}
__device__ __forceinline__ uint32_t f16x2_f32(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if OKC_ABL_NOMMA
  mma_fold(d, a, b0, b1);
#else
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
#ifndef OKC_EX2_EXACT
#define OKC_EX2_EXACT 0
#endif
#ifndef OKC_RCP_EXACT
#define OKC_RCP_EXACT 0
#endif
__device__ __forceinline__ float ex2(float x) {
#if OKC_EX2_EXACT
  return exp2f(x);
#else
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#endif
}
#ifndef OKC_PEX
#define OKC_PEX 0
#endif
__device__ __forceinline__ float ex2p(float x) {
  x = fmaxf(x, -125.f);
  const float t = x + 12582912.f;
  const float f = x - (t - 12582912.f);
  float p = 1.5467368939e-4f;
  p = fmaf(p, f, 1.3400437310e-3f);
  p = fmaf(p, f, 9.6180355176e-3f);
  p = fmaf(p, f, 5.5503271520e-2f);
  p = fmaf(p, f, 2.4022650719e-1f);
  p = fmaf(p, f, 6.9314718246e-1f);
  p = fmaf(p, f, 1.f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
__device__ __forceinline__ float rcp_approx(float x) {
#if OKC_RCP_EXACT
  return 1.f / x;
#else
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#endif
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void ldsm_x4_trans(const void* smem, uint32_t (&r)[4]) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(const void* smem, uint32_t (&r)[4]) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(void* smem, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans_s(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void stsm_x4_s(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void transpose4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t (&o)[4]) {
  const uint32_t t0 = prmt(a, b, 0x5140), t1 = prmt(c, d, 0x5140);
  const uint32_t t2 = prmt(a, b, 0x7362), t3 = prmt(c, d, 0x7362);
  o[0] = prmt(t0, t1, 0x5410);
  o[1] = prmt(t0, t1, 0x7632);
  o[2] = prmt(t2, t3, 0x5410);
  o[3] = prmt(t2, t3, 0x7632);
}
template <bool SW128>
__device__ __forceinline__ int toff(int r, int ch) {
  return r * ROWB + ((ch ^ (SW128 ? (r & 7) : ((r & 6) ^ ((r & 1) << 2)))) << 4);
}
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WGMMA 1
#else
#define OKC_WGMMA 0
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if OKC_WGMMA
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
__device__ __forceinline__ void bulk_s2g(void* gmem, uint32_t s, uint32_t bytes) {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gmem), "r"(s), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bulk_commit_wait_read() {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_fence() {
#if OKC_WGMMA
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OKC_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait0() {
#if OKC_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait1() {
#if OKC_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
#if OKC_WGMMA
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(a), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ bool elect_one() {
  uint32_t r = 0;
#if OKC_WGMMA
  asm volatile("{\n.reg .b32 x;\n.reg .pred p;\nelect.sync x|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r));
#endif
  return r != 0;
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
#if OKC_WGMMA
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a, uint32_t bytes) {
#if OKC_WGMMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
#if OKC_WGMMA
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void cluster_wait() {
#if OKC_WGMMA
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
#if OKC_WGMMA
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t cluster_map(uint32_t a, uint32_t rank) {
  uint32_t r = a;
#if OKC_WGMMA
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
#endif
  return r;
}
__device__ __forceinline__ void st_async_f2(uint32_t a, float x, float y, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x),
               "f"(y), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void st_async_u2(uint32_t a, uint32_t x, uint32_t y, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" ::"r"(a), "r"(x),
               "r"(y), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void st_async_f4(uint32_t a, float4 v, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_arrive(uint32_t a) {
#if OKC_WGMMA
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
#endif
}
template <int N>
__device__ __forceinline__ void setmaxnreg_dec() {
#if OKC_WGMMA
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
#endif
}
template <int N>
__device__ __forceinline__ void setmaxnreg_inc() {
#if OKC_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
#endif
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3fff) | (static_cast<uint64_t>((lbo >> 4) & 0x3fff) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3fff) << 32) | (static_cast<uint64_t>(layout) << 62);
}
__device__ __forceinline__ void wgmma_e4m3_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n72(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
#if OKC_WGMMA
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, 1, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n72z(float (&d)[36], const uint32_t (&a)[4], uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_f16_n64_ss(uint32_t (&d)[16], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_f16_n128_ss(uint32_t (&d)[32], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ __half2 lz_h(uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t lz_u(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
#ifndef OKC_F16_GUARD
#define OKC_F16_GUARD 0
#endif
constexpr float F16_MCAP = 8000.f;
__device__ __forceinline__ float f16_mo(float mo, bool& bigl) {
  if (!OKC_F16_GUARD) return mo;
  bigl = bigl || mo > F16_MCAP;
  return fminf(mo, F16_MCAP);
}
__device__ __forceinline__ uint32_t f16_cap(uint32_t c) { return lz_u(__hmin2(lz_h(c), __float2half2_rn(1150.f))); }
__device__ __forceinline__ void wgmma_e4m3_n64_ss(float (&d)[32], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n128_ss(float (&d)[64], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n32_ss(float (&d)[16], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n8_ss(float (&d)[4], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
template <int N>
__device__ __forceinline__ void reg_fence(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N>
__device__ __forceinline__ void reg_fence(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(x[i])::"memory");
}
__device__ __forceinline__ void pv_fold(float (&wo)[36], float (&wt)[36]) {
  reg_fence(wt);
#pragma unroll
  for (int i = 0; i < 36; ++i) wo[i] += wt[i];
  reg_fence(wo);
}
__device__ __forceinline__ float bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
#ifndef OKC_PRO_ILP
#define OKC_PRO_ILP 1
#endif
#ifndef OKC_PRO_O66
#define OKC_PRO_O66 0
#endif
#ifndef OKC_PRO_O67
#define OKC_PRO_O67 0
#endif
#ifndef OKC_CY_STAGES
#define OKC_CY_STAGES 3
#endif
#ifndef OKC_VT_HOIST
#define OKC_VT_HOIST 1
#endif
#ifndef OKC_O77
#define OKC_O77 1
#endif
#ifndef OKC_PRO_NS
#define OKC_PRO_NS 0
#endif
__device__ __forceinline__ float tail_ex2(float x) { return OKC_TAIL_APX && !OKC_PRO_O66 ? ex2(x) : exp2f(x); }
__device__ __forceinline__ float tail_div(float n, float d) { return OKC_TAIL_APX && !OKC_PRO_O66 ? n * rcp_approx(d) : n / d; }
#ifndef OKC_PRO_O68
#define OKC_PRO_O68 0
#endif
#ifndef OKC_PRO_O69
#define OKC_PRO_O69 1
#endif
constexpr int VAR_SCALED = 1 << 30;
template <bool VOL = false>
__device__ __forceinline__ void bf16_round2(float (&x)[16], int i) {
  uint32_t w;
  if (VOL)
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(x[i + 1]), "f"(x[i]));
  else
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(x[i + 1]), "f"(x[i]));
  x[i] = bf16lo(w);
  x[i + 1] = bf16hi(w);
}
template <bool SEL = false, bool RL = true, bool SC = true>
__device__ __forceinline__ uint4 prologue_unit(const uint4 (&xr)[2], bool norm, bool rope, float s, const float2* cs8,
                                             bool ropel = true, bool noscale = false) {
  float x[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    x[8 * i + 0] = bf16lo(xr[i].x); x[8 * i + 1] = bf16hi(xr[i].x);
    x[8 * i + 2] = bf16lo(xr[i].y); x[8 * i + 3] = bf16hi(xr[i].y);
    x[8 * i + 4] = bf16lo(xr[i].z); x[8 * i + 5] = bf16hi(xr[i].z);
    x[8 * i + 6] = bf16lo(xr[i].w); x[8 * i + 7] = bf16hi(xr[i].w);
  }
#if OKC_ABL_NOPROL
  uint4 w0;
  w0.x = e4m3x4(x[0], x[1], x[2], x[3]);
  w0.y = e4m3x4(x[4], x[5], x[6], x[7]);
  w0.z = e4m3x4(x[8], x[9], x[10], x[11]);
  w0.w = e4m3x4(x[12], x[13], x[14], x[15]);
  return w0;
#endif
  float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 16; ++i) ss[i & 3] = fmaf(x[i], x[i], ss[i & 3]);
  float sq = (ss[0] + ss[1]) + (ss[2] + ss[3]);
  sq += __shfl_xor_sync(0xffffffffu, sq, 1);
  sq += __shfl_xor_sync(0xffffffffu, sq, 2);
#if OKC_PRO_O66
  if (SEL || norm) {
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
    if (SEL) rn = norm ? rn : 1.f;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      x[i] *= rn;
      x[i + 1] *= rn;
      bf16_round2(x, i);
    }
  }
  if (RL && (SEL ? !OKC_PRO_O67 || ropel : rope)) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 a = cs8[i];
      const float e = x[2 * i], o = x[2 * i + 1];
      const float re = e * a.x - o * a.y, ro = e * a.y + o * a.x;
      x[2 * i] = !SEL || rope ? re : e;
      x[2 * i + 1] = !SEL || rope ? ro : o;
      bf16_round2(x, 2 * i);
    }
  }
  if (SC && !(OKC_PRO_NS && noscale) && (!OKC_PRO_O67 || s != 1.f)) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      x[i] *= s;
      x[i + 1] *= s;
      bf16_round2<OKC_PRO_O67>(x, i);
    }
  }
  uint4 w;
  w.x = e4m3x4(x[0], x[1], x[2], x[3]);
  w.y = e4m3x4(x[4], x[5], x[6], x[7]);
  w.z = e4m3x4(x[8], x[9], x[10], x[11]);
  w.w = e4m3x4(x[12], x[13], x[14], x[15]);
  return w;
#else
  if (SEL) {
    if (RL) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 a = cs8[i];
        const float e = x[2 * i], o = x[2 * i + 1];
        const float re = e * a.x - o * a.y, ro = e * a.y + o * a.x;
        x[2 * i] = rope ? re : e;
        x[2 * i + 1] = rope ? ro : o;
      }
    }
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
    s = norm ? s * rn : s;
  } else {
    if (RL && rope) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 a = cs8[i];
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * a.x - o * a.y;
        x[2 * i + 1] = e * a.y + o * a.x;
      }
    }
    if (norm) {
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
      s *= rn;
    }
  }
  uint4 w;
  w.x = e4m3x4(x[0] * s, x[1] * s, x[2] * s, x[3] * s);
  w.y = e4m3x4(x[4] * s, x[5] * s, x[6] * s, x[7] * s);
  w.z = e4m3x4(x[8] * s, x[9] * s, x[10] * s, x[11] * s);
  w.w = e4m3x4(x[12] * s, x[13] * s, x[14] * s, x[15] * s);
  return w;
#endif
}
template <bool SEL = false, bool RL = true>
__device__ __forceinline__ uint4 prologue_unit_l(bool rl, bool sc, const uint4 (&xr)[2], bool norm, bool rope, float s,
                                               const float2* cs8, bool noscale = false) {
  if (!OKC_PRO_O68) return prologue_unit<SEL, RL>(xr, norm, rope, s, cs8, true, noscale);
  if (RL && rl) return sc ? prologue_unit<SEL, true, true>(xr, norm, rope, s, cs8)
                    : prologue_unit<SEL, true, false>(xr, norm, rope, s, cs8);
  return sc ? prologue_unit<SEL, false, true>(xr, norm, rope, s, cs8)
            : prologue_unit<SEL, false, false>(xr, norm, rope, s, cs8);
}
__device__ __forceinline__ void load_row64(const __nv_bfloat16* src, float (&x)[64]) {
  const uint4* s = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint4 w = __ldg(s + i);
    x[8 * i + 0] = bf16lo(w.x); x[8 * i + 1] = bf16hi(w.x);
    x[8 * i + 2] = bf16lo(w.y); x[8 * i + 3] = bf16hi(w.y);
    x[8 * i + 4] = bf16lo(w.z); x[8 * i + 5] = bf16hi(w.z);
    x[8 * i + 6] = bf16lo(w.w); x[8 * i + 7] = bf16hi(w.w);
  }
}
template <int L, int STAGES, int TG = 1, int ST = 1, bool KH1 = false>
struct MainCfg {
  static constexpr int R = 8 * L;
  static constexpr int NW = (L == 1 ? (KH1 ? 2 : 4) : 8) * TG;
  static constexpr int NTH = 32 * NW;
  static constexpr int WN = L == 1 ? 4 : 8;
  static constexpr int RPT = T * TG * ST * 8 / NTH;
  static constexpr int STAGE_BYTES = 2 * TILE_BYTES * TG * ST;
  static constexpr int VT_STEP = 9 * 256;
  static constexpr int VT_BUF = 2 * 2 * ST * VT_STEP;
  static constexpr int VT_OFF = STAGES * STAGE_BYTES;
  static constexpr int XS_TOK = 16 * HD * 2 + 4 * HD * 2;
  static constexpr int XS_OFF = VT_OFF;
  static constexpr int VT_SPAN = L == 1 ? 0 : (2 * TG * VT_BUF > L * XS_TOK ? 2 * TG * VT_BUF : L * XS_TOK);
  static constexpr int Q_OFF = VT_OFF + VT_SPAN;
  static constexpr int NEWK_OFF = Q_OFF + 2 * R * HD;
  static constexpr int NEWV_OFF = NEWK_OFF + L * ROWB;
  static constexpr int CS_OFF = NEWV_OFF + L * ROWB;
  static constexpr int XBAR_OFF = CS_OFF + L * 32 * 8;
  static constexpr int SMEM = XBAR_OFF + (L == 1 ? 0 : 16);
};
__device__ __forceinline__ int vt_off(int hl, int ks, int l, int q) {
  return ((hl * 2 + ks) * 32 + l) * 64 + ((q ^ ((l >> 1) & 3)) << 4);
}
template <int L, int NTH, bool PH>
__device__ __forceinline__ void merge_rows(const Params& p, int b, int kvp, int split, float* red) {
  constexpr int ROWS = 16 * L;
  const int tid = threadIdx.x, ns = p.nsplit;
  const int nmine = split < ROWS ? (ROWS - 1 - split) / ns + 1 : 0;
  if (nmine == 0) return;
  const int rp = min(nmine, NTH / 16), tpr = (NTH / rp) & ~15, G = tpr >> 4;
  const int rloc = tid / tpr, grp = (tid % tpr) >> 4, dp = tid & 15;
  const int Hq = p.Hq, W = (2 * Hq + 2 * p.Hkv) * HD;
  const size_t stride = static_cast<size_t>(L) * Hq;
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const float vs = __ldg(p.v_scale);
  for (int pass = 0; pass * rp < nmine; ++pass) {
    const int k = pass * rp + rloc;
    const bool ok = rloc < rp && k < nmine;
    const int rr = split + k * ns, j = rr >> 4, hq = kvp * 16 + (rr & 15);
    const size_t first = (static_cast<size_t>(b) * ns * L + j) * Hq + hq;
    uint2 graw = make_uint2(0, 0);
    float M = -INFINITY, Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (ok) {
      if (grp == 0)
        graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + j) * W +
                                                    (Hq + 2 * p.Hkv) * HD + hq * HD + dp * 4));
#pragma unroll 8
      for (int s = grp; s < ns; s += G) M = fmaxf(M, __ldcg(ml + first + s * stride).x);
      if (M != -INFINITY) {
#pragma unroll 8
        for (int s = grp; s < ns; s += G) {
          const size_t pi = first + s * stride;
          const float2 v2 = __ldcg(ml + pi);
          const float4 v = ld_part4(static_cast<const part_tt<PH>*>(p.part_o) + pi * HD + 4 * dp);
          const float w = ex2(v2.x - M);
          const float wv = PH ? w * v2.y : w;
          acc[0] = fmaf(v.x, wv, acc[0]);
          acc[1] = fmaf(v.y, wv, acc[1]);
          acc[2] = fmaf(v.z, wv, acc[2]);
          acc[3] = fmaf(v.w, wv, acc[3]);
          Ls = fmaf(v2.y, w, Ls);
        }
      }
    }
    if (rloc < rp) {
      float* rd = red + (rloc * G + grp) * 66;
      if (dp == 0) {
        rd[0] = M;
        rd[1] = Ls;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
    }
    __syncthreads();
    float y[4] = {0.f, 0.f, 0.f, 0.f}, ss = 0.f;
    if (rloc < rp && grp == 0) {
      const float* rd = red + rloc * G * 66;
      float mf = -INFINITY;
      for (int q = 0; q < G; ++q) mf = fmaxf(mf, rd[q * 66]);
      float lf = 0.f, af[4] = {0.f, 0.f, 0.f, 0.f};
      for (int q = 0; q < G; ++q) {
        const float mq = rd[q * 66];
        const float w = mq == -INFINITY ? 0.f : ex2(mq - mf);
        lf += rd[q * 66 + 1] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) af[i] += rd[q * 66 + 2 + dp * 4 + i] * w;
      }
      const float sc = tail_div(vs, lf);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        y[i] = bf16_round(af[i] * sc);
        ss = fmaf(y[i], y[i], ss);
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    if (ok && grp == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
    }
    __syncthreads();
  }
}
__device__ __forceinline__ void fr_wait(const unsigned* p, unsigned base, unsigned target) {
  for (uint32_t n = 0;; ++n) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= target || v < base) return;
    if (n > (1u << 24)) __trap();
    __nanosleep(32);
  }
}
#ifndef OKC_FR_MAXNC
#define OKC_FR_MAXNC 8
#endif
constexpr int FR_MAXNC = OKC_FR_MAXNC;
template <int NTH, int L, int RH>
__device__ __forceinline__ void fr_rows(const Params& p, int gid, int b, int first, int step, int hq0, uint2 graw,
                                        unsigned long long* tl = nullptr) {
  constexpr int RG = RH * L;
  const int tid = threadIdx.x, rl = tid >> 4, dp = tid & 15, nc = p.fr_nc, Hq = p.Hq, np = p.nsplit;
  const int W = (2 * Hq + 2 * p.Hkv) * HD;
  const int nrows = first < RG ? (RG - 1 - first) / step + 1 : 0;
  const size_t cs = static_cast<size_t>(gridDim.y) * gridDim.z * RG;
  const float vs = __ldg(p.v_scale);
#ifdef OKC_TL
  if (tl && tid == 0) tl[30] = gtimer();
#endif
  for (int k0 = 0; k0 < nrows; k0 += NTH / 16) {
    const int k = k0 + rl;
    const bool act = k < nrows;
    const int lr = act ? first + k * step : first, j = lr / RH, hq = hq0 + lr % RH;
    if (k0 > 0 && act)
      graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + j) * W + (Hq + 2 * p.Hkv) * HD +
                                                  hq * HD + dp * 4));
    float* const o = p.fr_o + (static_cast<size_t>(gid) * RG + lr) * HD + 4 * dp;
    float* const l = p.fr_l + static_cast<size_t>(gid) * RG + lr;
    uint4* const mask = reinterpret_cast<uint4*>(p.fr_mask + (static_cast<size_t>(gid) * RG + lr) * 8);
    uint4 mk[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (act) {
      mk[0] = __ldcg(mask);
      mk[1] = __ldcg(mask + 1);
    }
    float4 v[FR_MAXNC];
    float lv[FR_MAXNC];
#pragma unroll
    for (int c = 0; c < FR_MAXNC; ++c) {
      v[c] = make_float4(0.f, 0.f, 0.f, 0.f);
      lv[c] = 0.f;
      if (act && c < nc) {
        v[c] = __ldcg(reinterpret_cast<const float4*>(o + c * cs * HD));
        lv[c] = __ldcg(l + c * cs);
      }
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) {
      unsigned long long t_;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
      tl[31] = t_;
    }
#endif
    float4 acc = v[0];
    float ls = lv[0];
#pragma unroll
    for (int c = 1; c < FR_MAXNC; ++c) {
      acc.x += v[c].x;
      acc.y += v[c].y;
      acc.z += v[c].z;
      acc.w += v[c].w;
      ls += lv[c];
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) tl[23] = gtimer_after(__float_as_uint(ls + acc.x));
#endif
    const unsigned mw[8] = {mk[0].x, mk[0].y, mk[0].z, mk[0].w, mk[1].x, mk[1].y, mk[1].z, mk[1].w};
    if ((mw[0] | mw[1] | mw[2] | mw[3] | mw[4] | mw[5] | mw[6] | mw[7]) != 0) {
      const float2* const ml = reinterpret_cast<const float2*>(p.part_ml);
      auto slot = [&](int sp) { return ((static_cast<size_t>(b) * np + sp) * L + j) * Hq + hq; };
      float M = ls > 0.f ? 0.f : -INFINITY;
      for (int w = 0; w < 8; ++w)
        for (unsigned bits = mw[w]; bits; bits &= bits - 1) M = fmaxf(M, __ldcg(ml + slot(w * 32 + __ffs(bits) - 1)).x);
      const float a0 = ls > 0.f ? ex2(-M) : 0.f;
      acc = make_float4(acc.x * a0, acc.y * a0, acc.z * a0, acc.w * a0);
      ls *= a0;
      for (int w = 0; w < 8; ++w)
        for (unsigned bits = mw[w]; bits; bits &= bits - 1) {
          const size_t pi = slot(w * 32 + __ffs(bits) - 1);
          const float2 m2 = __ldcg(ml + pi);
          const float4 x = ld_part4(static_cast<const float*>(p.part_o) + pi * HD + 4 * dp);
          const float a = ex2(m2.x - M);
          acc = make_float4(fmaf(x.x, a, acc.x), fmaf(x.y, a, acc.y), fmaf(x.z, a, acc.z), fmaf(x.w, a, acc.w));
          ls = fmaf(m2.y, a, ls);
        }
      if (dp == 0) {
        mask[0] = make_uint4(0, 0, 0, 0);
        mask[1] = make_uint4(0, 0, 0, 0);
      }
    }
    if (act) {
#pragma unroll
      for (int c = 0; c < FR_MAXNC; ++c) {
        if (c < nc) {
          *reinterpret_cast<float4*>(o + c * cs * HD) = make_float4(0.f, 0.f, 0.f, 0.f);
          if (dp == 0) l[c * cs] = 0.f;
        }
      }
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) {
      unsigned long long t_;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
      tl[34] = t_;
    }
#endif
    const float scale = tail_div(vs, ls);
    const float y[4] = {bf16_round(acc.x * scale), bf16_round(acc.y * scale), bf16_round(acc.z * scale),
                        bf16_round(acc.w * scale)};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = fmaf(y[i], y[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
    __nv_bfloat16 ob[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
    if (act)
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
  }
}
#ifndef OKC_FR_ROW1
#define OKC_FR_ROW1 1
#endif
struct FrRow {
  float4 acc;
  float ls;
};
__device__ __noinline__ FrRow fr_side(const float2* ml, const float* po, uint4* mask, size_t s0, size_t ss, uint4 mk0,
                                      uint4 mk1, float4 acc, float ls, int dp) {
  const unsigned mw[8] = {mk0.x, mk0.y, mk0.z, mk0.w, mk1.x, mk1.y, mk1.z, mk1.w};
  float M = ls > 0.f ? 0.f : -INFINITY;
  for (int w = 0; w < 8; ++w)
    for (unsigned bits = mw[w]; bits; bits &= bits - 1) M = fmaxf(M, __ldcg(ml + s0 + (w * 32 + __ffs(bits) - 1) * ss).x);
  const float a0 = ls > 0.f ? ex2(-M) : 0.f;
  acc = make_float4(acc.x * a0, acc.y * a0, acc.z * a0, acc.w * a0);
  ls *= a0;
  for (int w = 0; w < 8; ++w)
    for (unsigned bits = mw[w]; bits; bits &= bits - 1) {
      const size_t pi = s0 + (w * 32 + __ffs(bits) - 1) * ss;
      const float2 m2 = __ldcg(ml + pi);
      const float4 x = ld_part4(po + pi * HD + 4 * dp);
      const float a = ex2(m2.x - M);
      acc = make_float4(fmaf(x.x, a, acc.x), fmaf(x.y, a, acc.y), fmaf(x.z, a, acc.z), fmaf(x.w, a, acc.w));
      ls = fmaf(m2.y, a, ls);
    }
  if (dp == 0) {
    mask[0] = make_uint4(0, 0, 0, 0);
    mask[1] = make_uint4(0, 0, 0, 0);
  }
  return {acc, ls};
}
template <int L, int RH, int NC>
__device__ __forceinline__ void fr_row1(const Params& p, int gid, int b, int lr, int hq0, uint2 graw,
                                        unsigned long long* tl = nullptr) {
  constexpr int RG = RH * L;
  const int dp = threadIdx.x;
  if (dp >= 16) return;
  const int Hq = p.Hq, j = lr / RH, hq = hq0 + lr % RH;
  const size_t cs = static_cast<size_t>(gridDim.y) * gridDim.z * RG;
  const float vs = __ldg(p.v_scale);
#ifdef OKC_TL
  if (tl && dp == 0) tl[30] = gtimer();
#endif
  float* const o = p.fr_o + (static_cast<size_t>(gid) * RG + lr) * HD + 4 * dp;
  float* const l = p.fr_l + static_cast<size_t>(gid) * RG + lr;
  uint4* const mask = reinterpret_cast<uint4*>(p.fr_mask + (static_cast<size_t>(gid) * RG + lr) * 8);
  const uint4 mk0 = __ldcg(mask), mk1 = __ldcg(mask + 1);
  float4 v[NC];
  float lv[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    v[c] = __ldcg(reinterpret_cast<const float4*>(o + c * cs * HD));
    lv[c] = __ldcg(l + c * cs);
  }
#ifdef OKC_TL
  if (tl && dp == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
    tl[31] = t_;
  }
#endif
  float4 acc = v[0];
  float ls = lv[0];
#pragma unroll
  for (int c = 1; c < NC; ++c) {
    acc.x += v[c].x;
    acc.y += v[c].y;
    acc.z += v[c].z;
    acc.w += v[c].w;
    ls += lv[c];
  }
#ifdef OKC_TL
  if (tl && dp == 0) tl[23] = gtimer_after(__float_as_uint(ls + acc.x));
#endif
  if ((mk0.x | mk0.y | mk0.z | mk0.w | mk1.x | mk1.y | mk1.z | mk1.w) != 0) {
    const FrRow r = fr_side(reinterpret_cast<const float2*>(p.part_ml), static_cast<const float*>(p.part_o), mask,
                            (static_cast<size_t>(b) * p.nsplit * L + j) * Hq + hq, static_cast<size_t>(L) * Hq, mk0,
                            mk1, acc, ls, dp);
    acc = r.acc;
    ls = r.ls;
  }
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    *reinterpret_cast<float4*>(o + c * cs * HD) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (dp == 0) l[c * cs] = 0.f;
  }
#ifdef OKC_TL
  if (tl && dp == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
    tl[34] = t_;
  }
#endif
  const float scale = tail_div(vs, ls);
  const float y[4] = {bf16_round(acc.x * scale), bf16_round(acc.y * scale), bf16_round(acc.z * scale),
                      bf16_round(acc.w * scale)};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(y[i], y[i], ss);
  ss += __shfl_xor_sync(0xffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffu, ss, 8);
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
constexpr int CL_ROW = 272;
constexpr int CL_RECV = 8192;
constexpr int CL_SMEM = CL_RECV + 16;
constexpr int CL_TX = OKC_CM_O16 ? 136 : 264;
template <int NW, int RW>
__device__ __forceinline__ void cluster_gate_preload(const Params& p, int b, int kvp, int ro, int split,
                                                     uint2 (&gp)[2]) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, W = (2 * p.Hq + 2 * p.Hkv) * HD;
#pragma unroll
  for (int ps = 0; ps < 2; ++ps) {
    const int rr = split + (w + ps * NW) * p.nsplit;
    gp[ps] = make_uint2(0, 0);
    if (lane < 16 && rr < RW)
      gp[ps] = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b) * W + (p.Hq + 2 * p.Hkv) * HD +
                                                    (kvp * 16 + ro + rr) * HD) + lane);
  }
}
template <int NW, int RW, class W>
__device__ __forceinline__ void cluster_merge(const Params& p, int b, int kvp, int ro, int split, const float* recv,
                                              uint32_t bar, W waited, float vs, const uint2 (&gp)[2]) {
  static_assert(2 * NW >= RW, "at most two rows a warp");
  const int ns = p.nsplit, w = threadIdx.x >> 5, lane = threadIdx.x & 31, dq = lane & 15, hf = lane >> 4;
#pragma unroll 1
  for (int k = w, ps = 0; split + k * ns < RW; k += NW, ++ps) {
    const int rr = split + k * ns;
    float2 ml[8];
    float4 v[8];
    float M = -INFINITY;
#if OKC_CM_PRE
    int rm = (k * ns + hf) * (CL_ROW / 4), rv = rm + 4 + (OKC_CM_O16 ? 2 : 4) * dq, nsh = ns - hf;
    size_t oo = static_cast<size_t>(b) * p.Hq * HD + (kvp * 16 + ro + rr) * HD + dq * 4;
    float sg[4];
    {
      const uint2 graw = ps == 0 ? gp[0] : gp[1];
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
#pragma unroll
      for (int e = 0; e < 4; ++e) sg[e] = rcp_approx(1.f + ex2(gt[e] * -LOG2E));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ml[i] = make_float2(-INFINITY, 0.f);
      v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (ps == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        asm volatile("" : "+f"(ml[i].x), "+f"(ml[i].y), "+f"(v[i].x), "+f"(v[i].y), "+f"(v[i].z), "+f"(v[i].w));
      asm volatile("" : "+r"(rm), "+r"(rv), "+r"(nsh), "+l"(oo), "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
      mbar_wait(bar, 0);
      waited();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (2 * i < nsh) {
        ml[i] = *reinterpret_cast<const float2*>(recv + rm + 2 * i * (CL_ROW / 4));
#if OKC_CM_O16
        const uint2 hv = *reinterpret_cast<const uint2*>(recv + rv + 2 * i * (CL_ROW / 4));
        const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        v[i] = make_float4(h0.x, h0.y, h1.x, h1.y);
#else
        v[i] = *reinterpret_cast<const float4*>(recv + rv + 2 * i * (CL_ROW / 4));
#endif
      }
      M = fmaxf(M, ml[i].x);
    }
#else
    const float* ra = recv + k * ns * (CL_ROW / 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int s = hf + 2 * i;
      ml[i] = make_float2(-INFINITY, 0.f);
      v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (s < ns) {
        ml[i] = *reinterpret_cast<const float2*>(ra + s * (CL_ROW / 4));
        v[i] = *reinterpret_cast<const float4*>(ra + s * (CL_ROW / 4) + 4 + 4 * dq);
      }
      M = fmaxf(M, ml[i].x);
    }
#endif
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
    const float Mc = fmaxf(M, -1e30f);
    float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float wt = ex2(ml[i].x - Mc);
      const float wv = OKC_CM_O16 ? wt * ml[i].y : wt;
      acc[0] = fmaf(v[i].x, wv, acc[0]);
      acc[1] = fmaf(v[i].y, wv, acc[1]);
      acc[2] = fmaf(v[i].z, wv, acc[2]);
      acc[3] = fmaf(v[i].w, wv, acc[3]);
      Ls = fmaf(ml[i].y, wt, Ls);
    }
    Ls += __shfl_xor_sync(0xffffffffu, Ls, 16);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 16);
    const float sc = vs * rcp_approx(Ls);
    float y[4], ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      y[e] = bf16_round(acc[e] * sc);
      ss = fmaf(y[e], y[e], ss);
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    if (hf == 0) {
#if OKC_CM_PRE
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) ob[e] = __float2bfloat16_rn(y[e] * r * sg[e]);
      *reinterpret_cast<uint2*>(p.out + oo) = *reinterpret_cast<const uint2*>(ob);
#else
      const uint2 graw = ps == 0 ? gp[0] : gp[1];
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) ob[e] = __float2bfloat16_rn(y[e] * r * rcp_approx(1.f + ex2(gt[e] * -LOG2E)));
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b) * p.Hq * HD + (kvp * 16 + ro + rr) * HD + dq * 4) =
          *reinterpret_cast<const uint2*>(ob);
#endif
    }
  }
}
#if defined(OKC_TL) && !defined(OKC_PHASES)
#define TL_STAMP(k, cond)                          \
  do {                                             \
    if (dbg && (cond)) {                           \
      dbg[k] = clock64();                          \
      if ((k) == 15) dbg[29] = gtimer();   \
    }                                              \
  } while (0)
#define TL_TILES(t, n)                                     \
  do {                                                     \
    if (dbg && tid == 0 && (t) > 0) {                      \
      if ((t) == 1) dbg[12] = gtimer();                    \
      if ((t) == 2) dbg[4] = gtimer();         \
      if ((t) == 3) dbg[14] = gtimer();                    \
      if ((t) == (n) - 1) dbg[13] = gtimer();              \
    }                                                      \
  } while (0)
#else
#define TL_TILES(t, n) \
  do {                 \
  } while (0)
#define TL_STAMP(k, cond) \
  do {                    \
  } while (0)
#endif
#ifndef OKC_HS_HALF
#define OKC_HS_HALF 1
#endif
#ifndef OKC_ABL_CLM
#define OKC_ABL_CLM 0
#endif
#ifndef OKC_CM_ARMLATE
#define OKC_CM_ARMLATE 1
#endif
#ifndef OKC_CM_ARMLATE_T
#define OKC_CM_ARMLATE_T 1
#endif
#if OKC_CM_ARMLATE && OKC_CM_EARLYW
#error "OKC_CM_ARMLATE: not with OKC_CM_EARLYW"
#endif
#ifndef OKC_ABL_PRO
#define OKC_ABL_PRO 0
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 0
#endif
template <int L, int STAGES, bool PS1, int TG, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          bool CLM = false, int ST = 1, bool CY = false, bool PIL = false, bool FRM = false>
__global__ void __launch_bounds__(MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH, TG == 1 && ST == 1 ? 2 : 1)
    __maxnreg__((MAXR)) attn_main(const Params p) {
  using C = MainCfg<L, STAGES, TG, ST, HS && L == 1>;
  constexpr bool PH = OKC_F16R && L != 1 && !FRM && (OKC_F16R == 1 ? TG == 2 : PS1 && (ST == 1 || MINI));
  static_assert(ST == 1 || (L != 1 && TG == 1 && !HS), "two-tile steps: verify, one tile group, no head split");
  static_assert(!HS || (L != 1 ? TG == 1 && !MINI : TG == 2 && !SA),
                "head split: verify (one tile group, no mini-step) or decode (tile groups, no SA)");
  static_assert(!SA || L == 1, "swapped operands: decode");
  static_assert(!CLM || (L == 1 && TG == 2 && !SA), "cluster merge: decode tile groups");
  static_assert(!CY || (PS1 && !MINI && !HS && !CLM && ST == 1), "cyclic splits: page 1, no mini-step / HS / CLM");
  constexpr int R = C::R, WN = C::WN, NTH = C::NTH, RPT = C::RPT;
  constexpr bool SW = true;
  constexpr bool WG = L != 1 && OKC_WGMMA;
#ifndef OKC_DG_DECODE
#define OKC_DG_DECODE 1
#endif
  constexpr bool DG = TG > 1 && (L == 1 ? OKC_DG_DECODE && (!HS || CLM) : WG);
#ifndef OKC_DG_PP
#define OKC_DG_PP 1
#endif
  constexpr bool PP = DG && (L != 1 || OKC_DG_PP == 2) && TG == 2 && OKC_DG_PP;
#ifndef OKC_O9_ORDER
#define OKC_O9_ORDER 1
#endif
  constexpr int O9O = OKC_O9_ORDER >= 0 ? OKC_O9_ORDER : CY ? 1 : 0;
  constexpr bool RLK = !(OKC_PRO_O69 && (CY || FRM));
  constexpr int TS = DG || L != 1 ? T * ST : T * TG;
  constexpr int VOFF = ST * TILE_BYTES;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) &
                                           (SMEM_ALIGN - 1))) & (SMEM_ALIGN - 1));
  uint8_t* vt = sm + C::VT_OFF;
  uint8_t* q_s = sm + C::Q_OFF;
  uint8_t* newk = sm + C::NEWK_OFF;
  uint8_t* newv = sm + C::NEWV_OFF;
  float2* cs = reinterpret_cast<float2*>(sm + C::CS_OFF);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, c = lane & 3;
  const int grp = TG > 1 ? warp >> (L == 1 ? (HS ? 1 : 2) : 3) : 0;
  const int split = blockIdx.x, b = blockIdx.y, kvp = HS ? blockIdx.z >> 1 : blockIdx.z;
  const int wsel = HS && L != 1 ? warp >> 2 : 0;
  const int hl = HS ? static_cast<int>(blockIdx.z & 1)
                    : L == 1 ? (TG > 1 ? (warp >> 1) & 1 : warp >> 1) : (TG > 1 ? (warp >> 2) & 1 : warp >> 2);
  const int sub = L == 1 ? warp & 1 : 0;
  const int mt = L == 1 ? 0 : warp & 3;
  if constexpr (!FRM) pdl_trigger();
  const int zc = HS ? static_cast<int>(blockIdx.z) : kvp;
  unsigned long long* dbg = DBG_OF(p) ? p.dbg + DBG_STRIDE * ((static_cast<size_t>(zc) * gridDim.y + b) * gridDim.x + split) : nullptr;
  auto stamp = [&](int k) {
    if (dbg && tid == 0) {
      dbg[k] = clock64();
#ifdef OKC_TL
      if (k >= 2 && k <= 6) dbg[22 + k] = gtimer();
#endif
    }
  };
#ifdef OKC_PHASES
#ifndef OKC_PH_STEP
#define OKC_PH_STEP -1
#endif
  auto pstamp = [&](int t, int nt, int k) {
    if (dbg && (tid & 127) == 0 && tid < 256 && t == (OKC_PH_STEP < 0 ? nt / 2 : OKC_PH_STEP))
      dbg[10 + 10 * (tid >> 7) + k] = clock64();
  };
#else
  auto pstamp = [](int, int, int) {};
#endif
  if (dbg && tid == 0) dbg[7] = gtimer();
  stamp(0);
  constexpr bool SPC = OKC_SPEC && PS1 && HS && !CY && !FRM && L == 1;
  constexpr int SPTPR = 4, SPR = RPT * SPTPR / 8, SPS = NTH / SPTPR;
#if OKC_SG_PARAM
  const int sg = SPC && OKC_SPEC != 3 ? p.sg_g : -1;
#else
  const int sg = SPC && OKC_SPEC != 3 && p.variant < 0 ? p.max_pages - L : -1;
#endif
  uint8_t* const gsm = sm + (STAGES - 1) * C::STAGE_BYTES;
  int seq_top = 0, gi[SPC ? SPR : 1];
  if constexpr (SPC) {
    seq_top = ld4_now(p.seq_lens + b);
    if (sg >= 0) {
#if OKC_SG_PARAM
      const int* gpt = p.page_table + p.sg_lo + split * p.sg_st + (tid >> 2);
#else
      const int glo = p.window ? max(0, sg + 1 - p.window) : 0;
      const int* gpt = p.page_table + static_cast<size_t>(b) * p.max_pages + glo + split * (((p.variant >> 20) & 255) * T) + (tid >> 2);
      const int* gend = p.page_table + static_cast<size_t>(b + 1) * p.max_pages - 1;
#endif
#pragma unroll
      for (int i = 0; i < SPR; ++i) {
        const int* e = gpt + SPS * i;
#if !OKC_SG_PARAM
        if (e > gend) e = gend;
#endif
        if constexpr (OKC_SPEC == 1 || OKC_SPEC == 4) gi[i] = ld4_now(e);
        if constexpr (OKC_SPEC == 2) {
          if ((tid & 3) == 0) cp_async4(gsm + 4 * ((tid >> 2) + SPS * i), e);
        }
      }
      if constexpr (OKC_SPEC == 2) cp_commit();
    }
  }
  const int Hq = p.Hq, Hkv = p.Hkv, W = (2 * Hq + 2 * Hkv) * HD;
  const int np = p.nsplit;
  constexpr int CL_OFF = (C::SMEM + 127) / 128 * 128;
  const uint32_t recv = static_cast<uint32_t>(__cvta_generic_to_shared(sm + CL_OFF));
  constexpr int RW = HS ? 8 : 16;
  uint2 gpre[2];
  auto cl_arm = [&]() {
    if constexpr (CLM) {
      if (tid == 0) {
        mbar_init(recv + CL_RECV, 1);
        mbar_arrive_tx(recv + CL_RECV, !HS ? ((15 - split) / np + 1) * np * CL_TX
                                           : split < RW ? ((RW - 1 - split) / np + 1) * np * CL_TX : 0);
        fence_mbar_init_cluster();
      }
      cluster_arrive_relaxed();
      cluster_gate_preload<C::NW, RW>(p, b, kvp, HS ? hl * 8 : 0, split, gpre);
    }
  };
  constexpr int PU = (HS ? 40 : 80) * L, UPT = (PU + NTH - 1) / NTH;
  constexpr bool XTMA = L != 1 && OKC_WGMMA;
  const uint32_t xs = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::XS_OFF));
  const uint32_t xbar = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::XBAR_OFF));
  uint4 xr[UPT][2];
  int64_t cloc[UPT];
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = tid + k * NTH, r = u >> 2;
    const bool pq = r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L;
    const int pj = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
    cloc[k] = 0;
    if (u < PU) {
      if (!XTMA) {
        const uint4* src = reinterpret_cast<const uint4*>(
            p.qkv + static_cast<size_t>(b * L + pj) * W +
            (pq ? (kvp * 16 + ph) * HD : (pk ? Hq : Hq + Hkv) * HD + (kvp * 2 + ph) * HD)) + 2 * (u & 3);
        xr[k][0] = __ldg(src);
        xr[k][1] = __ldg(src + 1);
      }
      if (!pq) cloc[k] = __ldg(p.cache_loc + b * L + pj);
    }
  }
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float ifr = RLK && p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
#if OKC_SEQ_LATE
  int seq = SPC ? seq_top : p.seq_lens[b];
  asm volatile("mov.b32 %0, %0;" : "+r"(seq));
#else
  const int seq = SPC ? seq_top : p.seq_lens[b];
#endif
  bool sp_fast = false;
  if constexpr (SPC && OKC_SPEC == 4) {
    if (seq == sg) {
      sp_fast = true;
      const int gch = OKC_HS_HALF ? hl * 4 + (tid & 3) : tid & 7;
      const uint8_t* gk = p.k_cache + kvp * ROWB + gch * 16;
      const uint8_t* gv = p.v_cache + kvp * ROWB + gch * 16;
#if OKC_SG_PARAM
      const int gp0 = p.sg_lo + split * p.sg_st + (tid >> 2);
#else
      const int gp0 = max(0, sg + 1 - p.window) + split * (((p.variant >> 20) & 255) * T) + (tid >> 2);
#endif
#pragma unroll
      for (int i = 0; i < SPR; ++i) {
        const int r = (tid >> 2) + SPS * i;
        const int off = TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, gch) : toff<SW>(r, gch);
        const bool c = gp0 + SPS * i < seq;
        cp_async16_if(sm + off, row_ptr(gk, gi[i], p.Hkv * HD), c);
        cp_async16_if(sm + VOFF + off, row_ptr(gv, gi[i], p.Hkv * HD), c);
      }
      cp_commit();
    }
  }
  if (XTMA && warp == 0) {
    if (lane == 0) {
      mbar_init(xbar, 1);
      fence_proxy_async();
      mbar_arrive_tx(xbar, L * C::XS_TOK);
    }
    __syncwarp();
    if (lane < L) {
      const __nv_bfloat16* row = p.qkv + static_cast<size_t>(b * L + lane) * W;
      const uint32_t d = xs + lane * C::XS_TOK;
      if (Hq == 16 && Hkv == 2) {
        bulk_g2s(d, row, C::XS_TOK, xbar);
      } else {
        bulk_g2s(d, row + kvp * 16 * HD, 16 * HD * 2, xbar);
        bulk_g2s(d + 16 * HD * 2, row + (Hq + kvp * 2) * HD, 2 * HD * 2, xbar);
        bulk_g2s(d + 18 * HD * 2, row + (Hq + Hkv + kvp * 2) * HD, 2 * HD * 2, xbar);
      }
    }
  }
  int sidx[CY ? STAGES + 1 : 1][RPT];
  if constexpr (CY) {
    constexpr int GN = DG ? NTH / TG : NTH;
    const int gt = DG ? tid % GN : tid, gch = gt & 7, grb = gt >> 3;
    const int* ptb = p.page_table + static_cast<size_t>(b) * p.max_pages;
#pragma unroll
    for (int t = 0; t <= STAGES; ++t)
#pragma unroll
      for (int i = 0; i < RPT; ++i)
        sidx[t][i] = __ldg(ptb + min((split + p.nsplit * (DG ? TG * t + grp : t)) * TS + grb + (GN / 8) * i,
                                     p.max_pages - 1));
    int lim = max(max(p.kv_rows - 1, min(seq, -1)), max(min(__float_as_int(ks), -1), min(__float_as_int(vs), -1)));
#pragma unroll
    for (int t = 1; t <= STAGES; ++t)
#pragma unroll
      for (int i = 0; i < RPT; ++i) lim = max(lim, min(sidx[t][i], -1));
    const uint8_t* kc0 = p.k_cache + kvp * ROWB + gch * 16;
    const uint8_t* vc0 = p.v_cache + kvp * ROWB + gch * 16;
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t) {
      uint8_t* kst = sm + t * C::STAGE_BYTES;
      if ((FRM || OKC_CY_TBL) && (split + p.nsplit * (DG ? TG * t + grp : t)) * TS >= p.max_pages * p.page_size) {
        cp_commit();
        continue;
      }
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = grb + (GN / 8) * i;
        const int off = DG ? grp * 2 * TILE_BYTES + toff<SW>(r, gch)
                           : TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, gch) : toff<SW>(r, gch);
        const int row = static_cast<int>(min(static_cast<unsigned>(sidx[t][i]), static_cast<unsigned>(lim)));
        cp_async16(kst + off, row_ptr(kc0, row, Hkv * HD));
        cp_async16(kst + VOFF + off, row_ptr(vc0, row, Hkv * HD));
      }
      cp_commit();
    }
  }
  const int hi = seq + L;
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  constexpr int TQ = T * ST;
#if OKC_HD2
  constexpr int LTQ = __builtin_ctz(TQ), LTS = __builtin_ctz(TS);
  int rmini = 0;
  if constexpr (MINI && WG) {
    const unsigned spn = static_cast<unsigned>(hi - lo), qt = spn >> LTQ, rt = spn & (TQ - 1);
    if (spn > TQ && rt <= L && (p.nsplit == 1 || qt == __umulhi(qt, p.rnp) * static_cast<unsigned>(p.nsplit))) rmini = rt;
  }
#else
  const int rmini =
      MINI && WG && hi - lo > TQ && (hi - lo) % TQ <= L && ((hi - lo) / TQ) % p.nsplit == 0 ? (hi - lo) % TQ : 0;
#endif
  const int hie = hi - rmini;
#if OKC_NP_RCP
  const unsigned chx = static_cast<unsigned>(hie - lo + p.nsplit - 1);
#if OKC_HD2
  const int chunk = static_cast<int>(((p.nsplit == 1 ? chx : __umulhi(chx, p.rnp)) + TQ - 1) & ~static_cast<unsigned>(TQ - 1));
#else
  const int chunk = ((static_cast<int>(p.nsplit == 1 ? chx : __umulhi(chx, p.rnp)) + TQ - 1) / TQ) * TQ;
#endif
#else
  const int chunk = ((hie - lo + p.nsplit - 1) / p.nsplit + TQ - 1) / TQ * TQ;
#endif
  const int c_lo = CY ? lo : lo + split * chunk;
  const int c_hi = CY ? hie : min(hie, c_lo + chunk);
  const bool mini = rmini > 0 && c_lo < c_hi && c_hi == hie;
#if OKC_HD2
  const int ntiles = CY ? (hie > split * TS ? (hie - 1 - split * TS) / (p.nsplit * TS) + 1 : 0)
                        : c_lo < c_hi ? static_cast<int>(static_cast<unsigned>(c_hi - c_lo + TS - 1) >> LTS) : 0;
#else
  const int ntiles = CY ? (hie > split * TS ? (hie - 1 - split * TS) / (p.nsplit * TS) + 1 : 0)
                        : c_lo < c_hi ? (c_hi - c_lo + TS - 1) / TS : 0;
#endif
  const int c_old = min(c_hi, seq);
  if (dbg && tid == 0 && ntiles >= 0) dbg[1] = clock64();
#ifdef OKC_TL
  if (dbg && tid == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[32] = smid;
    dbg[33] = split;
    dbg[35] = ntiles;
  }
#endif
  constexpr int GNT = DG ? NTH / TG : NTH;
  const int nst = DG ? (ntiles - grp + TG - 1) / TG : ntiles;
  auto pos_of = [&](int t) {
    return CY ? (split + p.nsplit * (DG ? TG * t + grp : t)) * TS : DG ? c_lo + (TG * t + grp) * T : c_lo + t * TS;
  };
  auto end_of = [&](int t) {
    return CY ? pos_of(t) + TS : DG ? c_lo + (TG * t + grp + 1) * T : c_lo + (t + 1) * TS;
  };
  auto row_j = [&](int h) { return L == 1 ? 0 : 2 * mt + h; };
  auto part_base = [&](int j) {
    return ((static_cast<size_t>(b) * np + split) * L + j) * Hq + kvp * 16 + hl * 8 + g;
  };
  constexpr int FRH = HS ? 8 : 16;
  auto fr_put = [&](int lr, int d4, float4 v, float m, float l, bool withl, size_t pb) {
    if (m == -INFINITY) return;
    if (fabsf(m) > FR_LIM) {
      if (withl) {
        reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(m, l);
        atomicOr(p.fr_mask + ((static_cast<size_t>(b) * gridDim.z + blockIdx.z) * (FRH * L) + lr) * 8 + (split >> 5),
                 1u << (split & 31));
      }
      st_part4(static_cast<float*>(p.part_o) + pb * HD + d4, v, 0.f);
      return;
    }
    const float f = ex2(m);
    const size_t row = (static_cast<size_t>(split & (p.fr_nc - 1)) * gridDim.y * gridDim.z + b * gridDim.z +
                        blockIdx.z) * (FRH * L) + lr;
#if !OKC_ABL_NORED
    red_add4(p.fr_o + row * HD + d4, make_float4(v.x * f, v.y * f, v.z * f, v.w * f));
#endif
    if (withl) red_add(p.fr_l + row, l * f);
  };
  auto fr_finish = [&]() {
    const int gid = b * gridDim.z + blockIdx.z, first = p.fr_last ? 0 : split, step = p.fr_last ? 1 : np;
    const int hq0 = kvp * 16 + (HS ? hl * 8 : 0);
    uint2 graw = make_uint2(0, 0);
    if (tid < 16 * FRH * L && first + (tid >> 4) * step < FRH * L) {
      const int lr = first + (tid >> 4) * step;
      graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + lr / FRH) * W +
                                                  (Hq + 2 * Hkv) * HD + (hq0 + lr % FRH) * HD + (tid & 15) * 4));
    }
    int* const sflag = reinterpret_cast<int*>(sm);
    __syncthreads();
    if (tid == 0) {
      unsigned* const cn = p.fr_cnt + gid * 8;
      const unsigned old = atom_add_acq_rel(cn, 1u), base = old - old % static_cast<unsigned>(np), target = base + np;
      const bool last = old + 1 == target;
#ifdef OKC_TL
      if (dbg) dbg[20] = gtimer_after(old);
#endif
      if (last && target >= (1u << 30)) asm volatile("st.release.gpu.global.u32 [%0], 0;" ::"l"(cn) : "memory");
      if (!p.fr_last && !last && split < FRH * L) fr_wait(cn, base, target);
#ifdef OKC_TL
      if (dbg) dbg[21] = gtimer();
#endif
      *sflag = last;
    }
    pdl_trigger();
    __syncthreads();
    if (p.fr_last ? !*sflag : split >= FRH * L) return;
    stamp(8);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[22] = gtimer();
    unsigned long long* const tl = dbg;
#else
    unsigned long long* const tl = nullptr;
#endif
    if (OKC_FR_ROW1 && !p.fr_last && np >= FRH * L && p.fr_nc == 8) fr_row1<L, FRH, 8>(p, gid, b, first, hq0, graw, tl);
    else if (OKC_FR_ROW1 && !p.fr_last && np >= FRH * L && p.fr_nc == 4)
      fr_row1<L, FRH, 4>(p, gid, b, first, hq0, graw, tl);
    else fr_rows<NTH, L, FRH>(p, gid, b, first, step, hq0, graw, tl);
    stamp(9);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[39] = gtimer();
#endif
  };
  auto finish = [&]() {
    if constexpr (FRM) {
      fr_finish();
      return;
    }
    if (!p.cnt) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      int* cn = p.cnt + b * gridDim.z + kvp;
      const int old = atomicAdd(cn, 1);
      wait_at_least(cn, old - old % np + np);
    }
    __syncthreads();
    stamp(8);
    merge_rows<L, NTH, PH>(p, b, kvp, split, reinterpret_cast<float*>(sm));
    stamp(9);
  };
  auto cl_finish = [&](int row, int qs, float4 acc, float mm, float ls) {
    if constexpr (CLM) {
      if (!OKC_CM_EARLYW) cluster_wait();
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[35] = gtimer();
#endif
      int owner = row, k = 0;
      while (owner >= np) {
        owner -= np;
        ++k;
      }
      const uint32_t dst = cluster_map(recv + (k * np + split) * CL_ROW, owner);
      const uint32_t rbar = cluster_map(recv + CL_RECV, owner);
      if (qs == 0 && c == 0) st_async_f2(dst, mm, ls, rbar);
#if OKC_CM_O16
      {
        const float il = ls > 0.f ? rcp_approx(ls) : 0.f;
        st_async_u2(dst + 16 + 32 * qs + 8 * c, f16x2_f32(acc.x * il, acc.y * il), f16x2_f32(acc.z * il, acc.w * il), rbar);
      }
#else
      st_async_f4(dst + 16 + 64 * qs + 16 * c, acc, rbar);
#endif
      stamp(6);
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[38] = gtimer();
#endif
      if (split + warp * np < RW) {
        auto waited = [&] {
          stamp(8);
#ifdef OKC_TL
          if (dbg && tid == 0) dbg[37] = gtimer();
#endif
        };
#if !OKC_CM_PRE
        mbar_wait(recv + CL_RECV, 0);
        waited();
#endif
        cluster_merge<C::NW, RW>(p, b, kvp, HS ? hl * 8 : 0, split, reinterpret_cast<const float*>(sm + CL_OFF),
                                 recv + CL_RECV, waited, vs, gpre);
      }
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[39] = gtimer();
#endif
    }
  };
  if (ntiles == 0) {
    if constexpr (CY) cp_wait<0>();
    if constexpr (CLM) {
      cl_arm();
      if (OKC_CM_EARLYW) cluster_wait();
      cl_finish(HS ? g : hl * 8 + g, grp * 2 + sub, make_float4(0.f, 0.f, 0.f, 0.f), -INFINITY, 0.f);
      return;
    }
    if (!FRM && sub == 0 && grp == 0 && wsel == 0) {
#pragma unroll
      for (int h = 0; h < (L == 1 ? 1 : 2); ++h) {
        const size_t pb = part_base(row_j(h));
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(-INFINITY, 0.f);
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 16 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_part4(dst + 4 * q, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
      }
    }
    finish();
    return;
  }
  constexpr bool HH = HS && OKC_HS_HALF;
  constexpr int TPR = HH ? 4 : 8, RPTC = RPT * TPR / 8, RS = GNT / TPR;
  const int gtid = DG ? tid % GNT : tid, ch = HH ? hl * 4 + (gtid & 3) : gtid & 7, rbase = gtid >> (HH ? 2 : 3);
  constexpr bool PRE = OKC_PRO_EARLY && L == 1 && !CY && !SPC && (OKC_HEAD_ORD == 0 || OKC_HEAD_ORD == 3);
  constexpr int UW = (PU + 31) / 32;
  int pdep = 0;
  if constexpr (PRE && OKC_PRO_EARLY != 2) {
    uint32_t x = __float_as_uint(ifr) ^ __float_as_uint(ks) ^ __float_as_uint(vs);
#pragma unroll
    for (int k = 0; k < UPT; ++k)
      if (tid + k * NTH < PU)
        x ^= xr[k][0].x ^ xr[k][0].y ^ xr[k][0].z ^ xr[k][0].w ^ xr[k][1].x ^ xr[k][1].y ^ xr[k][1].z ^ xr[k][1].w ^
             static_cast<uint32_t>(cloc[k]) ^ static_cast<uint32_t>(cloc[k] >> 32);
    pdep = max(p.kv_rows - 1, min(static_cast<int>(x), -1)) - (p.kv_rows - 1);
  }
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages + pdep;
  const int rowstride = Hkv * HD;
  const uint8_t* kc = p.k_cache + kvp * ROWB + ch * 16;
  const uint8_t* vc = p.v_cache + kvp * ROWB + ch * 16;
  int soff[RPTC];
  auto soff_fill = [&]() {
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int r = rbase + RS * i;
      soff[i] = DG ? grp * 2 * TILE_BYTES + toff<SW>(r, ch)
                   : TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, ch) : toff<SW>(r, ch);
    }
  };
  if constexpr (CY || SPC || OKC_HEAD_ORD < 2) soff_fill();
  auto load_idx = [&](int t, int (&idx)[RPTC]) {
    if (OKC_DEV_BITS && (p.variant & 8)) return;
#if OKC_IDX_EARLY
    if constexpr (!SPC) {
      if (t >= nst) {
#pragma unroll
        for (int i = 0; i < RPTC; ++i) idx[i] = -1;
        return;
      }
    }
#endif
    const int pos0 = pos_of(t) + rbase;
    if constexpr (SPC && OKC_SPEC != 3) {
      if (t == 0 && seq == sg) {
#pragma unroll
        for (int i = 0; i < RPTC; ++i) {
          const int ge = OKC_SPEC == 1 ? gi[i] : *reinterpret_cast<const int*>(gsm + 4 * (rbase + RS * i));
          idx[i] = t < nst && pos0 + RS * i < c_old ? ge : -1;
        }
        return;
      }
    }
    if (PS1 && t < nst && end_of(t) <= c_old) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idx[i] = __ldg(pt + pos0 + RS * i);
      return;
    }
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int pos = pos0 + RS * i;
      int r = -1;
      if (t < nst && pos < c_old) {
        if (PS1) r = __ldg(pt + pos);
        else r = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
      }
      idx[i] = r;
    }
  };
  auto issue = [&](int t, const int (&idx)[RPTC], bool fill_new) {
    if (t >= nst || (OKC_DEV_BITS && (p.variant & 8))) return;
    uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES;
    uint8_t* vst = kst + VOFF;
    if (end_of(t) <= c_old) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) {
        cp_async16(kst + soff[i], row_ptr(kc, idx[i], rowstride));
        cp_async16(vst + soff[i], row_ptr(vc, idx[i], rowstride));
      }
      return;
    }
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int r = rbase + RS * i, pos = pos_of(t) + r, off = soff[i];
      if (idx[i] >= 0) {
        cp_async16(kst + off, row_ptr(kc, idx[i], rowstride));
        cp_async16(vst + off, row_ptr(vc, idx[i], rowstride));
      } else if (pos >= c_hi) {
        *reinterpret_cast<uint4*>(kst + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + off) = make_uint4(0, 0, 0, 0);
      } else if (fill_new) {
        *reinterpret_cast<uint4*>(kst + off) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + off) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      }
    }
  };
  int idxA[RPTC], idxB[RPTC];
  int idx0[STAGES - 1][RPTC];
  {
    if constexpr (SPC && OKC_SPEC == 2) {
      if (sg >= 0) {
        cp_wait<0>();
        __syncthreads();
      }
    }
    if (sp_fast) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i] = -1;
#pragma unroll
      for (int t = 1; t < STAGES - 1; ++t) cp_commit();
    } else {
    if constexpr (!CY) {
#pragma unroll
      for (int t = 0; t < STAGES - 1; ++t) load_idx(t, idx0[t]);
    }
    if constexpr (CY) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) {
        const int r = rbase + RS * i;
        idxA[i] = STAGES - 1 < nst && pos_of(STAGES - 1) + r < c_old ? sidx[STAGES - 1][i] : -1;
        idxB[i] = STAGES < nst && pos_of(STAGES) + r < c_old ? sidx[STAGES][i] : -1;
      }
    } else if constexpr (OKC_HEAD_ORD == 0 || OKC_HEAD_ORD == 3) {
      load_idx(STAGES - 1, idxA);
      load_idx(STAGES, idxB);
    }
    if constexpr (!CY) {
      if constexpr (!SPC && OKC_HEAD_ORD >= 2) soff_fill();
#pragma unroll
      for (int t = 0; t < STAGES - 1 && !PRE; ++t) {
        issue(t, idx0[t], false);
        cp_commit();
      }
      if constexpr (OKC_HEAD_ORD == 1 || OKC_HEAD_ORD == 2) {
        load_idx(STAGES - 1, idxA);
        load_idx(STAGES, idxB);
      }
    }
    }
  }
#if defined(OKC_TL) && OKC_TL_ROWS0
  if (!CY && tid == 0) {
    cp_wait<STAGES - 2>();
    stamp(14);
  }
#endif
  if constexpr (!PRE) stamp(2);
  if (RLK && p.rope && !(OKC_ABL_PRO & 1)) {
    for (int i = tid; i < L * 32; i += NTH) {
      float s, co;
      sincosf(static_cast<float>(seq + (i >> 5)) * ifr, &s, &co);
      cs[i] = make_float2(co, s);
    }
    if constexpr (PRE) {
      if (warp < UW) asm volatile("bar.sync 9, %0;" ::"n"(32 * UW) : "memory");
    } else {
      __syncthreads();
    }
  }
  float rks = 1.f / ks, rvs = 1.f / vs;
#ifdef OKC_TL
  stamp(8);
#endif
  if (XTMA) mbar_wait(xbar, 0);
#ifdef OKC_TL
  stamp(9);
#endif
  constexpr bool ILP = PIL && UPT > 1;
  if constexpr (ILP) asm volatile("" : "+f"(rks), "+f"(rvs));
#if OKC_ABL_PRO & 2
  {
    uint32_t s = 0;
#pragma unroll
    for (int k = 0; k < UPT; ++k)
      if (tid + k * NTH < PU) s ^= (XTMA ? 0u : xr[k][0].x ^ xr[k][1].w) ^ static_cast<uint32_t>(cloc[k]);
    if (s == 0x9e3779b9u) q_s[tid & 63] = static_cast<uint8_t>(s >> 3);
  }
#else
  uint4 wv[UPT];
  if constexpr (ILP) {
#pragma unroll
    for (int k = 0; k < UPT; ++k) {
      const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
      const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
      const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
      const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
      const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
      if (XTMA && live) {
        const uint4* x = reinterpret_cast<const uint4*>(
            sm + C::XS_OFF + j * C::XS_TOK + (pq ? ph : pk ? 16 + ph : 18 + ph) * HD * 2) + 2 * qq;
        xr[k][0] = x[0];
        xr[k][1] = x[1];
      }
    }
    auto units = [&](auto rl, auto sc) {
#pragma unroll
      for (int k = 0; k < UPT; ++k) {
        const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
        const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
        const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
        const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
        const bool rope = p.rope && (pq || pk) && live;
        wv[k] = prologue_unit<true, RLK && decltype(rl)::value, decltype(sc)::value>(
            xr[k], pq || pk, rope, pq ? 1.f : pk ? rks : rvs, cs + (rope ? j * 32 + 8 * qq : 0), p.rope);
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (!OKC_PRO_O68) units(T(), T());
    else if (p.rope) (p.variant & VAR_SCALED) ? units(T(), T()) : units(T(), F());
    else (p.variant & VAR_SCALED) ? units(F(), T()) : units(F(), F());
  }
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    if (PRE && warp >= UW) continue;
    const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
    const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
    const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
    const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
    if (!ILP && XTMA && live) {
      const uint4* x = reinterpret_cast<const uint4*>(
          sm + C::XS_OFF + j * C::XS_TOK + (pq ? ph : pk ? 16 + ph : 18 + ph) * HD * 2) + 2 * qq;
      xr[k][0] = x[0];
      xr[k][1] = x[1];
    }
    const uint4 w = ILP ? wv[k]
                        : prologue_unit_l<false, RLK>(p.rope, p.variant & VAR_SCALED, xr[k], pq || pk,
                                          p.rope && (pq || pk) && live, pq ? 1.f : pk ? rks : rvs, cs + j * 32 + 8 * qq, allq);
    if (live) {
      if (pq) {
        const int ql = ph;
#ifdef OKC_QDUMP
        reinterpret_cast<uint4*>(p.dbg)[((static_cast<size_t>(b) * L + j) * 16 * (HS ? gridDim.z >> 1 : gridDim.z) +
                                         kvp * 16 + ql) * 4 + qq] = w;
#endif
        if (WG) {
          const int rr = j * 8 + (ql & 7);
          *reinterpret_cast<uint4*>(q_s + (ql >> 3) * R * HD + (rr >> 3) * 512 + (rr & 7) * 16 + qq * 128) = w;
        } else {
          *reinterpret_cast<uint4*>(q_s + ((ql >> 3) * R + j * 8 + (ql & 7)) * HD + qq * 16) = w;
        }
      } else {
        const int h = ph;
        *reinterpret_cast<uint4*>((pk ? newk : newv) + j * ROWB + h * HD + qq * 16) = w;
        const int pos = seq + j;
        if (CY ? (pos / TS) % p.nsplit == split : pos >= c_lo && pos < (mini ? hi : c_hi))
          *reinterpret_cast<uint4*>((pk ? p.k_cache : p.v_cache) + cloc[k] * rowstride + (kvp * 2 + h) * HD +
                                    qq * 16) = w;
      }
    }
  }
#endif
  if constexpr (PRE) {
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t) {
      issue(t, idx0[t], false);
      cp_commit();
    }
    stamp(2);
  }
  __syncthreads();
  stamp(3);
  if constexpr (CY) {
    bool fix = nst < STAGES - 1;
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t)
#pragma unroll
      for (int i = 0; i < RPTC; ++i) fix |= pos_of(t) + rbase + RS * i >= seq;
    if (fix) cp_wait<0>();
  }
#pragma unroll
  for (int t = 0; t < STAGES - 1; ++t) {
    if (t >= nst) break;
    uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES;
    uint8_t* vst = kst + VOFF;
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int pos = pos_of(t) + rbase + RS * i;
      if (pos >= c_old && pos < c_hi) {
        *reinterpret_cast<uint4*>(kst + soff[i]) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + soff[i]) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      } else if (CY && pos >= c_hi) {
        *reinterpret_cast<uint4*>(kst + soff[i]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + soff[i]) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  const float sl2 = p.sm_scale * ks * LOG2E;
  if constexpr (WG) {
    constexpr bool LZF = (OKC_LZ == 2 && L == 8 && CY && !HS && ST == 1 && TG == 1) || (OKC_LZ == 3 && L == 8 && !HS);
    constexpr bool LZP = OKC_LZ == 4 && L == 8 && !HS;
    constexpr bool LZ = OKC_LZ && L == 8 && CY;
    const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
    const int tkq = mt >> 1, thalf = mt & 1;
    const int lrow = lane & 7, lmat = lane >> 3;
    uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
    bool bigl = false, big = false;
    float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
    constexpr int KS = 2 * ST;
    uint8_t* const vtg = vt + grp * 2 * C::VT_BUF;
    for (int i = tid & 127; i < 2 * KS * 2 * 8; i += 128) {
      const int bf = i / (KS * 16), ks2 = (i >> 4) % KS, hf = (i >> 3) & 1, rr = i & 7;
      if (HS && ks2 != wsel) continue;
      *reinterpret_cast<uint4*>(vtg + bf * C::VT_BUF + (hl * KS + ks2) * C::VT_STEP + 8 * 256 + hf * 128 + rr * 16) =
          rr == 0 && !OKC_LSUM_F32 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
    }
    const uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
    const uint64_t kd = wg_desc(sbase + grp * 2 * TILE_BYTES + 64 * hl, 16, 1024, 1);
    const uint32_t vtgbase = vtbase + grp * 2 * C::VT_BUF;
    const uint64_t vd0 = wg_desc(vtgbase + (hl * KS + wsel) * C::VT_STEP, 128, 256, 0);
    const uint64_t vd1 = wg_desc(vtgbase + (hl * KS + 1) * C::VT_STEP, 128, 256, 0);
    int lds_off[2];
#pragma unroll
    for (int cbp = 0; cbp < 2; ++cbp)
      lds_off[cbp] = HS ? TILE_BYTES + toff<SW>(32 * wsel + 16 * thalf + 8 * (lmat & 1) + lrow,
                                                hl * 4 + 2 * tkq + (lmat >> 1))
                        : grp * 2 * TILE_BYTES + VOFF +
                              toff<SW>(16 * mt + 8 * (lmat & 1) + lrow, hl * 4 + 2 * cbp + (lmat >> 1));
    uint8_t* const vh = HS ? vtg + (hl * 2 + wsel) * C::VT_STEP + thalf * 128 + lrow * 16 + lmat * 256 + tkq * 1024
                           : vtg + (hl * KS + tkq) * C::VT_STEP + thalf * 128 + lrow * 16 + lmat * 256;
    const bool mg = mini && grp == (ntiles >= TG ? TG - 1 : 0);
    uint8_t* const kn = vtg + C::VT_BUF + (hl * KS + 1) * C::VT_STEP;
    uint8_t* const vn = vtg + C::VT_BUF + (hl * KS + 0) * C::VT_STEP;
    if (mg) {
      const int wt = tid & 127;
      if (wt < 32) {
        const int key = wt >> 2, kc = wt & 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (key < rmini) v = *reinterpret_cast<const uint4*>(newk + (L - rmini + key) * ROWB + hl * HD + kc * 16);
        *reinterpret_cast<uint4*>(kn + kc * 128 + key * 16) = v;
      }
      {
        const int ng = wt >> 4, half = (wt >> 3) & 1, gr = wt & 7, dim = 16 * (ng >> 1) + 2 * gr + (ng & 1);
        uint32_t wd[4] = {0u, 0u, 0u, 0u};
        if (half == 0) {
#pragma unroll
          for (int cq = 0; cq < 4; ++cq)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int key = 2 * cq + e;
              if (key < rmini)
                wd[cq] |= static_cast<uint32_t>(newv[(L - rmini + key) * ROWB + hl * HD + dim]) << (8 * e);
            }
        }
        *reinterpret_cast<uint4*>(vn + 16 * wt) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      }
    }
    const uint32_t knb = static_cast<uint32_t>(__cvta_generic_to_shared(kn));
    const uint64_t vnd = wg_desc(static_cast<uint32_t>(__cvta_generic_to_shared(vn)), 128, 256, 0);
    float sn[4];
    auto mini_qk = [&]() {
      wgmma_e4m3_n8_ss(sn, qd0, wg_desc(knb, 128, 512, 0), 0);
      wgmma_e4m3_n8_ss(sn, qd1, wg_desc(knb + 256, 128, 512, 0), 1);
      wg_commit();
    };
    auto mini_pv = [&]() {
      reg_fence(sn);
      TL_STAMP(10, tid == (TG - 1) * (NTH / TG));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = seq + 2 * mt + h;
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = 2 * c + e, pos = hie + key;
          if (key >= rmini || pos > pmax || pos < pmin) sn[2 * h + e] = -INFINITY;
        }
        float mx = fmaxf(sn[2 * h], sn[2 * h + 1]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(wm[h], LZF ? ceilf(mx * sl2 * 8.f) * 0.125f : mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        const float alpha = ex2(wm[h] - base);
        const float pbase = base - (LZF || LZP ? LZ_OFFSET : P_OFFSET);
        wm[h] = m_new;
        if constexpr (LZF) {
          lzb[h] = lz_u(__float2half2_rn(m_new == -INFINITY ? -60000.f : 1080.f - 8.f * f16_mo(m_new - LZ_OFFSET, bigl)));
          if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) sn[2 * h + e] = ex2(fmaf(sn[2 * h + e], sl2, -pbase));
        if (__any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha;
            wo[4 * i + 2 * h + 1] *= alpha;
          }
        }
      }
      uint32_t pm[4] = {e4m3x4(sn[0], sn[1], 0.f, 0.f), e4m3x4(sn[2], sn[3], 0.f, 0.f), 0u, 0u};
      reg_fence(wo);
      wg_fence();
      wgmma_e4m3_n72(wo, pm, vnd);
      wg_commit();
      reg_fence(wo);
      reg_fence(pm);
      TL_STAMP(11, tid == (TG - 1) * (NTH / TG));
    };
    if (DG && mg) {
      fence_proxy_async();
      if (grp == 0) {
        if (hl == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
      } else {
        if (hl == 0) asm volatile("bar.sync 3, 128;" ::: "memory");
        else asm volatile("bar.sync 4, 128;" ::: "memory");
      }
      wg_fence();
      mini_qk();
      wg_wait0();
      mini_pv();
      wg_wait0();
      reg_fence(wo);
    }
#ifdef OKC_TL
    unsigned long long tl_w = 0, tl_f1 = 0, tl_f2 = 0;
#endif
    stamp(4);
    if (CY && !DG && nst <= 0) __builtin_unreachable();
    for (int t = 0; t < nst; ++t) {
      pstamp(t, nst, 0);
#ifdef OKC_TL
      const unsigned long long tl_a = clock64();
#endif
      cp_wait<STAGES - 2>();
#ifdef OKC_TL
      const unsigned long long tl_b = clock64();
#endif
      fence_proxy_async();
#ifdef OKC_TL
      const unsigned long long tl_c = clock64();
      tl_w += tl_b - tl_a;
      tl_f1 += tl_c - tl_b;
#endif
      pstamp(t, nst, 1);
#ifndef OKC_ABL_WGSYNC
#define OKC_ABL_WGSYNC 0
#endif
      if (!DG && OKC_ABL_WGSYNC && !HS) {
        if (hl == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
      } else if (!DG) __syncthreads();
      else if (grp == 0) asm volatile("bar.sync 5, 256;" ::: "memory");
      else asm volatile("bar.sync 6, 256;" ::: "memory");
      pstamp(t, nst, 2);
      TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
      auto next_copies = [&]() {
        issue(t + STAGES - 1, idxA, true);
        cp_commit();
#pragma unroll
        for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
        load_idx(t + STAGES + 1, idxB);
      };
      if (O9O == 0) next_copies();
      pstamp(t, nst, 3);
      if (OKC_DEV_BITS && O9O == 0 && (p.variant & 1)) continue;
      const int stg = t % STAGES, vb = t & 1;
      const uint8_t* stage = sm + stg * C::STAGE_BYTES;
      const int tile_lo = pos_of(t);
      constexpr int NI = HS ? 4 : 8 * ST;
      float sacc[LZF ? 1 : 4 * NI];
      uint32_t scf[LZF || LZP ? 2 * NI : 1];
      constexpr int NCB = HS ? 1 : 2;
      uint32_t vr[OKC_VT_HOIST ? ST : 1][NCB][4];
      if constexpr (OKC_VT_HOIST == 2) {
#pragma unroll
        for (int st = 0; st < ST; ++st)
#pragma unroll
          for (int cbp = 0; cbp < NCB; ++cbp) ldsm_x4_trans(stage + lds_off[cbp] + st * TILE_BYTES, vr[st][cbp]);
      }
      wg_fence();
      if (!DG && mg && t == 0) mini_qk();
      {
        const uint64_t kb = kd + static_cast<uint64_t>(stg * (C::STAGE_BYTES >> 4));
        if constexpr (LZF) {
          if constexpr (ST == 2) {
            wgmma_f16_n128_ss(scf, qd0, kb, 0);
            wgmma_f16_n128_ss(scf, qd1, kb + 2, 1);
          } else {
            wgmma_f16_n64_ss(scf, qd0, kb, 0);
            wgmma_f16_n64_ss(scf, qd1, kb + 2, 1);
          }
        } else if constexpr (HS) {
          wgmma_e4m3_n32_ss(sacc, qd0, kb + 256 * wsel, 0);
          wgmma_e4m3_n32_ss(sacc, qd1, kb + 256 * wsel + 2, 1);
        } else if constexpr (ST == 2) {
          wgmma_e4m3_n128_ss(sacc, qd0, kb, 0);
          wgmma_e4m3_n128_ss(sacc, qd1, kb + 2, 1);
        } else {
          wgmma_e4m3_n64_ss(sacc, qd0, kb, 0);
          wgmma_e4m3_n64_ss(sacc, qd1, kb + 2, 1);
        }
      }
      wg_commit();
      if (!DG && mg && t == 0) {
        wg_wait0();
        mini_pv();
      }
      if (O9O == 1) next_copies();
      pstamp(t, nst, 4);
      if constexpr (OKC_VT_HOIST == 1) {
#pragma unroll
        for (int st = 0; st < ST; ++st)
#pragma unroll
          for (int cbp = 0; cbp < NCB; ++cbp) ldsm_x4_trans(stage + lds_off[cbp] + st * TILE_BYTES, vr[st][cbp]);
      }
#pragma unroll
      for (int st = 0; st < ST; ++st)
#pragma unroll
        for (int cbp = 0; cbp < NCB; ++cbp) {
          uint32_t* r = vr[OKC_VT_HOIST ? st : 0][OKC_VT_HOIST ? cbp : 0];
          if constexpr (!OKC_VT_HOIST) ldsm_x4_trans(stage + lds_off[cbp] + st * TILE_BYTES, vr[0][0]);
          stsm_x4(vh + vb * C::VT_BUF + st * 2 * C::VT_STEP + cbp * 1024, prmt(r[0], r[1], 0x6420),
                  prmt(r[0], r[1], 0x7531), prmt(r[2], r[3], 0x6420), prmt(r[2], r[3], 0x7531));
        }
      if (O9O == 2) next_copies();
      pstamp(t, nst, 5);
      pstamp(t, nst, 6);
      wg_wait0();
      if constexpr (LZF) reg_fence(scf);
      else reg_fence(sacc);
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
      pstamp(t, nst, 7);
      const int hlo = tile_lo + 32 * wsel;
#ifndef OKC_ABL_NOMASK
#define OKC_ABL_NOMASK 0
#endif
      const bool need_mask = !OKC_ABL_NOMASK && (hlo + 8 * NI > min(c_hi, seq + 1) || (p.window && hlo < seq + L - p.window));
      if (need_mask) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pmax = seq + 2 * mt + h;
          const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
          for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = hlo + 8 * i + 2 * c + e;
              if (pos >= c_hi || pos > pmax || pos < pmin) {
                if constexpr (LZF) scf[2 * i + h] = (scf[2 * i + h] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
                else sacc[4 * i + 2 * h + e] = -INFINITY;
              }
            }
        }
      }
      if (PP) {
        if (grp == 0) {
          if (t > 0) asm volatile("bar.sync 7, 512;" ::: "memory");
        } else {
          asm volatile("bar.sync 8, 512;" ::: "memory");
        }
      }
      if constexpr (LZF) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = scf[2 * i + h];
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = lz_u(__hmax2(lz_h(mt8[i]), lz_h(mt8[i + 8])));
          }
#pragma unroll
          for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = lz_u(__hmax2(lz_h(mt8[i]), lz_h(mt8[i + w])));
          lm[h] = fmaxf(__low2float(lz_h(mt8[0])), __high2float(lz_h(mt8[0]))) * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ2_BOUND || lm[1] > wm[1] + LZ2_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ2_BOUND) {
              m = ceilf(m * 8.f) * 0.125f;
              alpha = ex2(wm[h] - m);
              wm[h] = m;
              lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - LZ_OFFSET, bigl)));
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
          if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
        }
        const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < NI; ++i) scf[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(scf[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
        if (OKC_F16_GUARD && big) {
#pragma unroll
          for (int i = 0; i < 2 * NI; ++i) scf[i] = f16_cap(scf[i]);
        }
      } else if constexpr (LZP) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
          }
#pragma unroll
          for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
          lm[h] = mt8[0] * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ2_BOUND || lm[1] > wm[1] + LZ2_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ2_BOUND) {
              alpha = ex2(wm[h] - m);
              wm[h] = m;
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
        }
        const float c8 = 8.f * sl2;
        const __half2 lo2 = __float2half2_rn(1024.f);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float b = wm[h] == -INFINITY ? -60000.f : 1080.f - 8.f * (wm[h] - LZ_OFFSET);
#pragma unroll
          for (int i = 0; i < NI; ++i)
            scf[2 * i + h] = lz_u(__hmax2(__floats2half2_rn(fmaf(sacc[4 * i + 2 * h], c8, b), fmaf(sacc[4 * i + 2 * h + 1], c8, b)), lo2));
        }
      } else if constexpr (LZ) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
          }
#pragma unroll
          for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
          lm[h] = mt8[0] * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ_BOUND || lm[1] > wm[1] + LZ_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ_BOUND) {
              alpha = ex2(wm[h] - m);
              wm[h] = m;
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float pbase = (wm[h] == -INFINITY ? 0.f : wm[h]) - LZ_OFFSET;
#pragma unroll
          for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) sacc[4 * i + 2 * h + e] = ex2(fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase));
        }
      } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mt8[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
        if constexpr (NI == 16) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
        }
#pragma unroll
        for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
          for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
#if OKC_ABL_NOMAX
        if (t == 0) {
          float mx = mt8[0];
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          wm[h] = mx == -INFINITY ? 0.f : mx * sl2;
        }
        const float pbase = wm[h] - P_OFFSET;
        const float alpha = 1.f;
#else
        float mx = mt8[0];
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(wm[h], mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        const float alpha = ex2(wm[h] - base);
        const float pbase = base - P_OFFSET;
        wm[h] = m_new;
#endif
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
#if OKC_ABL_NOEXP == 1 || OKC_ABL_NOEXP == 2
            const float sc = fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase);
            sacc[4 * i + 2 * h + e] = OKC_ABL_NOEXP == 2 && (i & 1) ? ex2(sc) : sc;
#elif OKC_PEX
            const float x = fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase);
            sacc[4 * i + 2 * h + e] = (2 * i + e) % OKC_PEX == OKC_PEX - 1 ? ex2p(x) : ex2(x);
#else
            sacc[4 * i + 2 * h + e] = ex2(fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase));
#endif
          }
        if ((OKC_O77 && CY) || __any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha;
            wo[4 * i + 2 * h + 1] *= alpha;
          }
        }
#if OKC_LSUM_F32
        {
          float rs = 0.f;
#pragma unroll
          for (int i = 0; i < NI; ++i) rs += sacc[4 * i + 2 * h] + sacc[4 * i + 2 * h + 1];
#if OKC_LSUM_F32 == 1
          rs += __shfl_xor_sync(0xffffffffu, rs, 1);
          rs += __shfl_xor_sync(0xffffffffu, rs, 2);
          if (c == 0) wo[32 + 2 * h] += rs;
#else
          wo[32 + 2 * h] += rs;
#endif
        }
#endif
      }
      }
      pstamp(t, nst, 8);
      uint32_t pa[NI / 4][4];
#pragma unroll
      for (int kq = 0; kq < NI / 4; ++kq) {
        if constexpr (LZF || LZP) {
          const uint32_t* s0 = scf + 8 * kq;
          pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
          pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
          pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
          pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
        } else {
        const float* s0 = sacc + 16 * kq;
        pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
        pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
        pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
        }
      }
      if (PP) {
        if (grp == 0) asm volatile("bar.arrive 8, 512;" ::: "memory");
        else asm volatile("bar.arrive 7, 512;" ::: "memory");
      }
#ifdef OKC_TL
      const unsigned long long tl_d = clock64();
#endif
      fence_proxy_async();
#ifdef OKC_TL
      tl_f2 += clock64() - tl_d;
#endif
      if (TG == 1 || grp == 0) {
        if ((HS ? wsel : hl) == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
      } else {
        if (hl == 0) asm volatile("bar.sync 3, 128;" ::: "memory");
        else asm volatile("bar.sync 4, 128;" ::: "memory");
      }
      const uint64_t vbo = static_cast<uint64_t>(vb * (C::VT_BUF >> 4));
      float (&pvd)[36] = PVF ? wt : wo;
      reg_fence(pvd);
      wg_fence();
      if constexpr (PVF) wgmma_e4m3_n72z(wt, pa[0], vd0 + vbo, 0);
      else wgmma_e4m3_n72(wo, pa[0], vd0 + vbo);
      if constexpr (!HS) wgmma_e4m3_n72(pvd, pa[1], vd1 + vbo);
      if constexpr (ST == 2) {
        wgmma_e4m3_n72(pvd, pa[2], vd1 + vbo + (C::VT_STEP >> 4));
        wgmma_e4m3_n72(pvd, pa[3], vd1 + vbo + 2 * (C::VT_STEP >> 4));
      }
      wg_commit();
      reg_fence(pvd);
#pragma unroll
      for (int kq = 0; kq < NI / 4; ++kq) reg_fence(pa[kq]);
      pstamp(t, nst, 9);
    }
    if (PP && !(OKC_DEV_BITS && (p.variant & 1))) {
      if (ntiles % 2 == 0) {
        if (grp == 0) asm volatile("bar.sync 7, 512;" ::: "memory");
      } else if (grp == 1) {
        asm volatile("bar.sync 8, 512;" ::: "memory");
      }
    }
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    cp_wait<0>();
    stamp(5);
#ifdef OKC_TL
    if (dbg && tid == 0) {
      dbg[16] = tl_w;
      dbg[17] = tl_f1;
      dbg[18] = tl_f2;
      dbg[19] = nst;
    }
    if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
    if (dbg && tid == 128) dbg[36] = clock64();
    if (dbg && TG > 1 && tid == NTH / TG + 128) dbg[37] = clock64();
#endif
    const int mgrp = HS ? wsel : grp;
    if constexpr (TG > 1 || HS) {
      __syncthreads();
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[30] = clock64();
#endif
      float* const xw = reinterpret_cast<float*>(sm) + tid;
      const float* const xr = reinterpret_cast<const float*>(sm) + (tid ^ (NTH / 2));
      auto give = [&](auto hc) {
        constexpr int h = decltype(hc)::value;
        xw[0] = wm[h];
#pragma unroll
        for (int i = 0; i < 9; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) xw[(1 + 2 * i + e) * NTH] = wo[4 * i + 2 * h + e];
      };
      auto take = [&](auto hc) {
        constexpr int h = decltype(hc)::value;
        const float m2 = xr[0], mm = fmaxf(wm[h], m2);
        const float a1 = mm == -INFINITY ? 0.f : ex2(wm[h] - mm), a2 = mm == -INFINITY ? 0.f : ex2(m2 - mm);
        wm[h] = mm;
#pragma unroll
        for (int i = 0; i < 9; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            wo[4 * i + 2 * h + e] = fmaf(wo[4 * i + 2 * h + e], a1, xr[(1 + 2 * i + e) * NTH] * a2);
      };
      if (mgrp == 0) give(std::integral_constant<int, 1>());
      else give(std::integral_constant<int, 0>());
      __syncthreads();
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[31] = clock64();
#endif
      if (mgrp == 0) take(std::integral_constant<int, 0>());
      else take(std::integral_constant<int, 1>());
    }
#if OKC_BULKPART
    static_assert(!PH, "bulk-copied partials: FP32");
    constexpr int HPC = HS ? 8 : 16;
    constexpr int XOFF = TG > 1 || HS ? (19 * NTH * 4 + 1023) / 1024 * 1024 : 0;
    static_assert(XOFF + L * HPC * HD * 4 <= STAGES * C::STAGE_BYTES, "partial staging in the stage ring");
    if constexpr (!(TG > 1 || HS)) __syncthreads();
    float* const xs = reinterpret_cast<float*>(sm + XOFF);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if ((TG > 1 || HS) && h != mgrp) continue;
#if OKC_LSUM_F32 == 2
      const float l = quad_sum(wo[32 + 2 * h]);
#else
      const float l = wo[32 + 2 * h];
#endif
      if constexpr (FRM) {
        const int lr = (2 * mt + h) * FRH + (HS ? 0 : hl * 8) + g;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          fr_put(lr, 16 * q + 4 * c, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                                 wo[8 * q + 4 + 2 * h + 1]), wm[h], l, q == 0 && c == 0,
                 part_base(2 * mt + h));
        continue;
      }
      const size_t pb = part_base(2 * mt + h);
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
#if OKC_BULKPART
      float* const xr = xs + ((2 * mt + h) * HPC + (HS ? 0 : hl * 8) + g) * HD + 4 * c;
      const int odd = g & 1;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int k1 = k ^ 1;
        const float4 v0 = make_float4(wo[8 * k + 2 * h], wo[8 * k + 4 + 2 * h], wo[8 * k + 2 * h + 1],
                                      wo[8 * k + 4 + 2 * h + 1]);
        const float4 v1 = make_float4(wo[8 * k1 + 2 * h], wo[8 * k1 + 4 + 2 * h], wo[8 * k1 + 2 * h + 1],
                                      wo[8 * k1 + 4 + 2 * h + 1]);
        *reinterpret_cast<float4*>(xr + 16 * (k ^ odd)) = odd ? v1 : v0;
      }
#else
      const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
      part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                           wo[8 * q + 4 + 2 * h + 1]), il);
#endif
    }
#if OKC_BULKPART
    fence_proxy_async();
    __syncthreads();
    {
      const bool one = Hq == HPC;
      if (tid < (one ? 1 : L)) {
        const size_t o = (((static_cast<size_t>(b) * np + split) * L + tid) * Hq + kvp * 16 + (HS ? hl * 8 : 0)) * HD;
        bulk_s2g(static_cast<float*>(p.part_o) + o, static_cast<uint32_t>(__cvta_generic_to_shared(xs + tid * HPC * HD)),
                 (one ? L : 1) * HPC * HD * 4);
        bulk_commit_wait_read();
      }
    }
#endif
    stamp(6);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[38] = gtimer();
#endif
    finish();
    return;
  }
  if constexpr (SA) {
    uint32_t qb[4][2];
    {
      const uint8_t* q0 = q_s + (hl * R + g) * HD + 4 * c;
#pragma unroll
      for (int ch2 = 0; ch2 < 4; ++ch2) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(q0 + 16 * ch2);
        qb[ch2][0] = f16x2_e4m3x2(w);
        qb[ch2][1] = f16x2_e4m3x2(w >> 16);
      }
    }
    const int lrow8 = lane & 7, lmat8 = lane >> 3;
    const int n0 = 4 * sub;
    float m_run[2], l_run[2], o[4][4];
    m_run[0] = m_run[1] = -INFINITY;
    l_run[0] = l_run[1] = 0.f;
#pragma unroll
    for (int mo = 0; mo < 4; ++mo) o[mo][0] = o[mo][1] = o[mo][2] = o[mo][3] = 0.f;
    stamp(4);
    for (int t = 0; t < nst; ++t) {
      pstamp(t, nst, 0);
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 0 && t == 0) dbg[11] = gtimer();
#endif
      cp_wait<STAGES - 2>();
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 0 && t == 0) dbg[23] = gtimer();
#endif
      pstamp(t, nst, 1);
      if (!DG) __syncthreads();
      else if (grp == 0) asm volatile("bar.sync 5, %0;" ::"n"(NTH / TG) : "memory");
      else asm volatile("bar.sync 6, %0;" ::"n"(NTH / TG) : "memory");
      pstamp(t, nst, 2);
      TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
      issue(t + STAGES - 1, idxA, true);
      cp_commit();
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
      load_idx(t + STAGES + 1, idxB);
      pstamp(t, nst, 3);
      if (OKC_DEV_BITS && (p.variant & 1)) continue;
      const uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES + grp * 2 * TILE_BYTES;
      const uint8_t* vst = kst + TILE_BYTES;
      const int tile_lo = CY ? pos_of(t) + (DG ? 0 : grp * T) : DG ? pos_of(t) : c_lo + t * TS + grp * T;
      float s[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
        for (int cp2 = 0; cp2 < 2; ++cp2) {
          uint32_t kr[4];
          ldsm_x4(kst + toff<SW>(n0 * 8 + 16 * mi + 8 * (lmat8 & 1) + lrow8, hl * 4 + 2 * cp2 + (lmat8 >> 1)), kr);
#pragma unroll
          for (int h2 = 0; h2 < 2; ++h2) {
            const uint32_t a[4] = {f16x2_e4m3x2(kr[2 * h2]), f16x2_e4m3x2(kr[2 * h2 + 1]),
                                   f16x2_e4m3x2(kr[2 * h2] >> 16), f16x2_e4m3x2(kr[2 * h2 + 1] >> 16)};
            mma_f16(s[mi], a, qb[2 * cp2 + h2][0], qb[2 * cp2 + h2][1]);
          }
        }
      }
      pstamp(t, nst, 4);
      const bool need_mask = tile_lo + T > min(c_hi, seq + 1) || (p.window && tile_lo < seq + 1 - p.window);
      if (need_mask) {
        const int pmin = p.window ? seq - p.window + 1 : 0;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int pos = tile_lo + n0 * 8 + 16 * mi + 8 * hh + g;
            if (pos >= c_hi || pos > seq || pos < pmin) s[mi][2 * hh] = s[mi][2 * hh + 1] = -INFINITY;
          }
      }
      float alpha[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float mx = fmaxf(fmaxf(s[0][e], s[0][2 + e]), fmaxf(s[1][e], s[1][2 + e]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        if (e == 0) pstamp(t, nst, 5);
        const float m_new = fmaxf(m_run[e], mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        alpha[e] = ex2(m_run[e] - base);
        const float pbase = base - P_OFFSET;
        m_run[e] = m_new;
        float ls = 0.f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
#if OKC_ABL_DEXP == 1
            const float pv = fmaf(s[mi][2 * hh + e], sl2, -pbase);
#else
            const float pv = ex2(fmaf(s[mi][2 * hh + e], sl2, -pbase));
#endif
            s[mi][2 * hh + e] = pv;
            ls += pv;
          }
        l_run[e] = l_run[e] * alpha[e] + ls;
      }
      pstamp(t, nst, 6);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int mo = 0; mo < 4; ++mo) {
          o[mo][0] *= alpha[0];
          o[mo][1] *= alpha[1];
          o[mo][2] *= alpha[0];
          o[mo][3] *= alpha[1];
        }
      }
      pstamp(t, nst, 7);
      uint32_t pb[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        pb[mi][0] = movm_t(f16x2_f32(s[mi][0], s[mi][1]));
        pb[mi][1] = movm_t(f16x2_f32(s[mi][2], s[mi][3]));
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t r[4];
        ldsm_x4_trans(vst + toff<SW>(n0 * 8 + 16 * (q >> 1) + 8 * (lmat8 & 1) + lrow8, hl * 4 + 2 * (q & 1) + (lmat8 >> 1)),
                      r);
        if (q == 0) pstamp(t, nst, 8);
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
          const uint32_t ev = prmt(r[2 * h2], r[2 * h2 + 1], 0x6420), od = prmt(r[2 * h2], r[2 * h2 + 1], 0x7531);
          const uint32_t a[4] = {f16x2_e4m3x2(ev), f16x2_e4m3x2(od), f16x2_e4m3x2(ev >> 16), f16x2_e4m3x2(od >> 16)};
          mma_f16(o[2 * (q & 1) + h2], a, pb[q >> 1][0], pb[q >> 1][1]);
        }
      }
      pstamp(t, nst, 9);
    }
    cp_wait<0>();
    stamp(5);
#ifdef OKC_TL
    if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
#endif
    float l[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      l[e] = l_run[e];
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 4);
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 8);
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 16);
    }
    constexpr int NS = 2 * TG, XR = 68, ROWS = HS ? 8 : 16;
    const int qs = grp * 2 + sub;
    __syncthreads();
    float* const xo = reinterpret_cast<float*>(sm);
    float2* const xml = reinterpret_cast<float2*>(sm + NS * 16 * XR * 4);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = hl * 8 + 2 * c + e;
#pragma unroll
      for (int mo = 0; mo < 4; ++mo)
        *reinterpret_cast<float2*>(xo + (qs * 16 + row) * XR + 16 * mo + 2 * g) = make_float2(o[mo][e], o[mo][2 + e]);
      if (g == 0) xml[qs * 16 + row] = make_float2(m_run[e], l[e]);
    }
    __syncthreads();
#pragma unroll
    for (int it = tid; it < ROWS * 16; it += NTH) {
      const int row = (HS ? hl * 8 : 0) + (it >> 4), dq = it & 15;
      float2 ml[NS];
      float mm = -INFINITY;
#pragma unroll
      for (int k = 0; k < NS; ++k) {
        ml[k] = xml[k * 16 + row];
        mm = fmaxf(mm, ml[k].x);
      }
      float ls = 0.f;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < NS; ++k) {
        const float a = mm == -INFINITY ? 0.f : tail_ex2(ml[k].x - mm);
        const float4 v = *reinterpret_cast<const float4*>(xo + (k * 16 + row) * XR + 4 * dq);
        ls = fmaf(ml[k].y, a, ls);
        acc.x = fmaf(v.x, a, acc.x);
        acc.y = fmaf(v.y, a, acc.y);
        acc.z = fmaf(v.z, a, acc.z);
        acc.w = fmaf(v.w, a, acc.w);
      }
      if constexpr (FRM) {
        fr_put(row, 4 * dq, acc, mm, ls, dq == 0, (static_cast<size_t>(b) * np + split) * Hq + kvp * 16 + row);
        continue;
      }
      const size_t pb = (static_cast<size_t>(b) * np + split) * Hq + kvp * 16 + row;
      if (dq == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(mm, ls);
      st_part4(pto<PH>(p) + pb * HD + 4 * dq, acc, part_il<PH>(ls));
    }
    stamp(6);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[38] = gtimer();
#endif
    finish();
    return;
  }
  uint32_t qa[2][4];
  {
    const uint8_t* q0 = q_s + (hl * R + 16 * mt + g) * HD + 4 * c;
    const bool r8 = 16 * mt + g + 8 < R;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      qa[kk][0] = *reinterpret_cast<const uint32_t*>(q0 + 32 * kk);
      qa[kk][2] = *reinterpret_cast<const uint32_t*>(q0 + 32 * kk + 16);
      qa[kk][1] = r8 ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 32 * kk) : 0u;
      qa[kk][3] = r8 ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 32 * kk + 16) : 0u;
    }
  }
  const int lrow8 = lane & 7, lmat8 = lane >> 3;
  const int n0 = L == 1 ? 4 * sub : 0;
  constexpr int NH = L == 1 ? 1 : 2;
  float m_run[2], l_run[2], o[8][4];
  m_run[0] = m_run[1] = -INFINITY;
  l_run[0] = l_run[1] = 0.f;
#pragma unroll
  for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  stamp(4);
  constexpr bool ARML = OKC_CM_ARMLATE == 2 || (OKC_CM_ARMLATE == 1 && HS);
  if (!ARML) cl_arm();
  if (CLM && OKC_CM_EARLYW) cluster_wait();
  for (int t = 0; t < nst; ++t) {
    pstamp(t, nst, 0);
#if defined(OKC_TL) && !defined(OKC_PHASES)
    if (dbg && tid == 0 && t == 0) dbg[11] = gtimer();
#endif
    if (ARML && OKC_CM_ARMLATE_T == 2 && t == nst - 1) cl_arm();
    cp_wait<STAGES - 2>();
#if defined(OKC_TL) && !defined(OKC_PHASES)
    if (dbg && tid == 0 && t == 0) dbg[23] = gtimer();
#endif
    pstamp(t, nst, 1);
    if (!DG) __syncthreads();
    else if (grp == 0) asm volatile("bar.sync 5, %0;" ::"n"(NTH / TG) : "memory");
    else asm volatile("bar.sync 6, %0;" ::"n"(NTH / TG) : "memory");
    pstamp(t, nst, 2);
    TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
    if (ARML && OKC_CM_ARMLATE_T != 2 && t == (OKC_CM_ARMLATE_T ? nst - 1 : 0)) cl_arm();
    issue(t + STAGES - 1, idxA, true);
    cp_commit();
#pragma unroll
    for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
    load_idx(t + STAGES + 1, idxB);
    pstamp(t, nst, 3);
    if (OKC_DEV_BITS && (p.variant & 1)) continue;
    const uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES + grp * 2 * TILE_BYTES;
    const uint8_t* vst = kst + TILE_BYTES;
    const int tile_lo = CY ? pos_of(t) + (DG ? 0 : grp * T) : DG ? pos_of(t) : c_lo + t * TS + grp * T;
    float sc[WN][4];
#pragma unroll
    for (int nt = 0; nt < WN; ++nt) {
      uint32_t kb[4];
      ldsm_x4(kst + toff<SW>((n0 + nt) * 8 + lrow8, hl * 4 + lmat8), kb);
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      mma_e4m3(sc[nt], qa[0], kb[0], kb[1]);
      mma_e4m3(sc[nt], qa[1], kb[2], kb[3]);
    }
    pstamp(t, nst, 4);
    const bool need_mask = tile_lo + T > min(c_hi, seq + 1) || (p.window && tile_lo < seq + L - p.window);
    if (need_mask) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = seq + row_j(h);
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int nt = 0; nt < WN; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = tile_lo + (n0 + nt) * 8 + 2 * c + e;
            if (pos >= c_hi || pos > pmax || pos < pmin) sc[nt][2 * h + e] = -INFINITY;
          }
      }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < WN; ++nt) mx = fmaxf(mx, fmaxf(sc[nt][2 * h], sc[nt][2 * h + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (h == 0) pstamp(t, nst, 5);
      const float m_new = fmaxf(m_run[h], mx * sl2);
      const float base = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = ex2(m_run[h] - base);
      const float pbase = base - P_OFFSET;
      m_run[h] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < WN; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#if OKC_ABL_DEXP == 2
          const float pv = fmaf(sc[nt][2 * h + e], sl2, -pbase);
#else
          const float pv = ex2(fmaf(sc[nt][2 * h + e], sl2, -pbase));
#endif
          sc[nt][2 * h + e] = pv;
          ls += pv;
        }
      l_run[h] = l_run[h] * alpha + ls;
      if (h == 0) pstamp(t, nst, 6);
      if ((OKC_O77 && CY) || __any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][2 * h] *= alpha;
          o[n][2 * h + 1] *= alpha;
        }
      }
    }
    pstamp(t, nst, 7);
#pragma unroll
    for (int kq = 0; kq < WN / 4; ++kq) {
      uint32_t pa[4];
      const int n = 4 * kq;
      pa[0] = e4m3x4(sc[n][0], sc[n][1], sc[n + 1][0], sc[n + 1][1]);
      pa[2] = e4m3x4(sc[n + 2][0], sc[n + 2][1], sc[n + 3][0], sc[n + 3][1]);
      if (L == 1) {
        pa[1] = pa[3] = 0u;
      } else {
        pa[1] = e4m3x4(sc[n][2], sc[n][3], sc[n + 1][2], sc[n + 1][3]);
        pa[3] = e4m3x4(sc[n + 2][2], sc[n + 2][3], sc[n + 3][2], sc[n + 3][3]);
      }
      uint32_t b0[8], b1[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t r[4];
        ldsm_x4_trans(vst + toff<SW>((n0 + 4 * kq) * 8 + 16 * (q >> 1) + 8 * (lmat8 & 1) + lrow8,
                                     hl * 4 + 2 * (q & 1) + (lmat8 >> 1)), r);
        uint32_t* bd = (q >> 1 ? b1 : b0) + 4 * (q & 1);
        bd[0] = prmt(r[0], r[1], 0x6420);
        bd[1] = prmt(r[0], r[1], 0x7531);
        bd[2] = prmt(r[2], r[3], 0x6420);
        bd[3] = prmt(r[2], r[3], 0x7531);
      }
      if (kq == 0) pstamp(t, nst, 8);
#pragma unroll
      for (int nn = 0; nn < 8; ++nn) mma_e4m3(o[nn], pa, b0[nn], b1[nn]);
    }
    pstamp(t, nst, 9);
  }
  if constexpr (CLM && ARML && DG) {
    if (nst == 0) {
      cluster_arrive_relaxed();
      cluster_gate_preload<C::NW, RW>(p, b, kvp, HS ? hl * 8 : 0, split, gpre);
    }
  }
  cp_wait<0>();
  stamp(5);
#ifdef OKC_TL
  if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
#endif
  if constexpr (L != 1 && TG > 1) __trap();
  float l[2];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    l[h] = l_run[h];
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
  }
  if constexpr (L == 1 && TG > 1) {
    constexpr int NS = 2 * TG;
    static_assert(NS == 4, "one dim quarter per state");
    const int qs = grp * 2 + sub, row = hl * 8 + g;
    __syncthreads();
    float4* const x4 = reinterpret_cast<float4*>(sm);
    float2* const xml = reinterpret_cast<float2*>(sm + NS * 4 * 16 * 4 * 16);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      x4[((qs * 4 + q) * 16 + row) * 4 + c] = make_float4(o[2 * q][0], o[2 * q + 1][0], o[2 * q][1], o[2 * q + 1][1]);
    if (c == 0) xml[qs * 16 + row] = make_float2(m_run[0], l[0]);
    __syncthreads();
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[32] = gtimer();
#endif
    float2 ml[NS];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      ml[k] = xml[k * 16 + row];
      mm = fmaxf(mm, ml[k].x);
    }
    float ls = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      const float a = mm == -INFINITY ? 0.f : tail_ex2(ml[k].x - mm);
      const float4 v = x4[((k * 4 + qs) * 16 + row) * 4 + c];
      ls = fmaf(ml[k].y, a, ls);
      acc.x = fmaf(v.x, a, acc.x);
      acc.y = fmaf(v.y, a, acc.y);
      acc.z = fmaf(v.z, a, acc.z);
      acc.w = fmaf(v.w, a, acc.w);
    }
    if constexpr (CLM) {
#if OKC_ABL_CLM
      if (!OKC_CM_EARLYW) cluster_wait();
      if (split == 0) {
        const float sc = rcp_approx(ls);
        __nv_bfloat162 ob[2] = {__floats2bfloat162_rn(acc.x * sc, acc.y * sc), __floats2bfloat162_rn(acc.z * sc, acc.w * sc)};
        *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b) * p.Hq * HD + (kvp * 16 + (HS ? hl * 8 : 0) + (HS ? g : row)) * HD +
                                  16 * qs + 4 * c) = *reinterpret_cast<const uint2*>(ob);
      }
      return;
#endif
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[33] = gtimer_after(__float_as_uint(ls + acc.x));
#endif
      cl_finish(HS ? g : row, qs, acc, mm, ls);
      return;
    }
    if constexpr (FRM) {
      fr_put(HS ? g : row, 4 * c + 16 * qs, acc, mm, ls, qs == 0 && c == 0, part_base(0));
    } else {
      const size_t pb = part_base(0);
      if (qs == 0 && c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(mm, ls);
      st_part4(pto<PH>(p) + pb * HD + 4 * c + 16 * qs, acc, part_il<PH>(ls));
    }
  } else if (L == 1) {
    constexpr int NS = 2 * TG;
    const int qs = grp * 2 + sub;
    __syncthreads();
    float* xm = reinterpret_cast<float*>(sm) + (hl * 8 + g) * (NS - 1) * 66;
    if (qs > 0) {
      float* xq = xm + (qs - 1) * 66;
      if (c == 0) {
        xq[0] = m_run[0];
        xq[1] = l[0];
      }
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        xq[2 + 16 * c + n] = o[n][0];
        xq[2 + 16 * c + 8 + n] = o[n][1];
      }
    }
    __syncthreads();
    if (qs == 0) {
      float mm = m_run[0];
#pragma unroll
      for (int k = 0; k < NS - 1; ++k) mm = fmaxf(mm, xm[k * 66]);
      const float a1 = mm == -INFINITY ? 0.f : tail_ex2(m_run[0] - mm);
      l[0] *= a1;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o[n][0] *= a1;
        o[n][1] *= a1;
      }
#pragma unroll
      for (int k = 0; k < NS - 1; ++k) {
        const float* xq = xm + k * 66;
        const float a2 = mm == -INFINITY ? 0.f : tail_ex2(xq[0] - mm);
        l[0] = fmaf(xq[1], a2, l[0]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = fmaf(xq[2 + 16 * c + n], a2, o[n][0]);
          o[n][1] = fmaf(xq[2 + 16 * c + 8 + n], a2, o[n][1]);
        }
      }
      m_run[0] = mm;
    }
  }
  if (!(L == 1 && TG > 1) && sub == 0 && grp == 0) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      if constexpr (FRM) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          fr_put(row_j(h) * 16 + hl * 8 + g, 16 * q + 4 * c, make_float4(o[2 * q][2 * h], o[2 * q + 1][2 * h],
                 o[2 * q][2 * h + 1], o[2 * q + 1][2 * h + 1]), m_run[h], l[h], q == 0 && c == 0,
                 part_base(row_j(h)));
        continue;
      }
      const size_t pb = part_base(row_j(h));
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(m_run[h], l[h]);
      part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
      const float il = part_il<PH>(l[h]);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(o[2 * q][2 * h], o[2 * q + 1][2 * h], o[2 * q][2 * h + 1],
                                           o[2 * q + 1][2 * h + 1]), il);
    }
  }
  stamp(6);
#ifdef OKC_TL
  if (dbg && tid == 0) dbg[38] = gtimer();
#endif
  finish();
}
#ifndef OKC_WS_PREG4
#define OKC_WS_PREG4 56
#endif
template <int STAGES, bool SK = false, int NC = 2>
struct WsCfg {
#ifdef OKC_SK_QSMEM
  static constexpr bool QREG = false;
#else
  static constexpr bool QREG = SK && NC == 2;
#endif
  static constexpr int L = 8, R = 64, NTH = 128 * (1 + NC);
  static constexpr int STAGE_BYTES = 2 * TILE_BYTES;
  static constexpr int VT_STEP = 9 * 256, VT_BUF = 2 * 2 * VT_STEP;
  static constexpr int VT_OFF = STAGES * STAGE_BYTES;
#ifdef OKC_WS_NVT
  static constexpr int NVT = OKC_WS_NVT;
#else
  static constexpr int NVT = SK && !QREG ? 8 : 9;
#endif
  static constexpr int QSETS = SK && !QREG ? 2 : 1;
  static constexpr int Q_OFF = VT_OFF + NVT * VT_BUF;
  static constexpr int NEWK_OFF = Q_OFF + QSETS * 2 * R * HD;
  static constexpr int NEWV_OFF = NEWK_OFF + L * ROWB;
  static constexpr int CS_OFF = NEWV_OFF + L * ROWB;
  static constexpr int PLAN_OFF = CS_OFF + L * 32 * 8;
  static constexpr int IDX_OFF = PLAN_OFF + 128;
  static constexpr int BAR_OFF = IDX_OFF + 2 * STAGES * T * 4;
  static constexpr int TL_OFF = BAR_OFF + (3 * STAGES + NVT) * 8;
#if defined(OKC_TL) && !defined(OKC_PHASES)
  static constexpr int SMEM = TL_OFF + 24 * 8;
#else
  static constexpr int SMEM = TL_OFF;
#endif
  static constexpr int PREG = NC == 4 ? OKC_WS_PREG4 : 56, CREG = NC == 2 ? 224 : 104;
  static_assert(NC == 2 ? PREG + 2 * CREG == 3 * 168 : PREG + 4 * CREG <= 5 * 96, "setmaxnreg budget");
  static_assert(SMEM + SMEM_ALIGN <= 227 * 1024, "shared memory");
};
#ifndef OKC_WS_EARLYDEC
#define OKC_WS_EARLYDEC 1
#endif
#ifndef OKC_WS_NOREG
#define OKC_WS_NOREG 0
#endif
template <int STAGES, bool SK, int NC = 2>
__global__ void __launch_bounds__(128 * (1 + NC), 1) attn_verify_ws(const Params p) {
#if OKC_WGMMA
  using C = WsCfg<STAGES, SK, NC>;
  constexpr bool PH = OKC_F16R;
  constexpr bool MRG = NC == 4 && OKC_NC4MERGE;
  constexpr int PS = NC == 4 && !MRG ? 2 : 1;
  constexpr int L = C::L, R = C::R, NTH = C::NTH;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) &
                                           (SMEM_ALIGN - 1))) & (SMEM_ALIGN - 1));
  uint8_t* vt = sm + C::VT_OFF;
  uint8_t* q_s = sm + C::Q_OFF;
  uint8_t* newk = sm + C::NEWK_OFF;
  uint8_t* newv = sm + C::NEWV_OFF;
  float2* cs = reinterpret_cast<float2*>(sm + C::CS_OFF);
  const uint32_t sms = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::BAR_OFF));
  auto full_bar = [&](int s) { return bar + 8 * s; };
  auto raw_bar = [&](int s) { return bar + 8 * (STAGES + s); };
  auto empty_bar = [&](int s) { return bar + 8 * (2 * STAGES + s); };
  auto vt_empty_bar = [&](int j) { return bar + 8 * (3 * STAGES + j); };
  auto stg = [](int t) { return static_cast<int>(static_cast<unsigned>(t) % STAGES); };
  auto par = [](int t) { return (static_cast<unsigned>(t) / STAGES) & 1; };
  auto vbuf = [](int t) { return static_cast<int>(static_cast<unsigned>(t) % C::NVT); };
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2;
  const int g = lane >> 2, c = lane & 3;
  pdl_trigger();
  const DbgRow dbg{p};
  auto stamp = [&](int k) {
    if (dbg && tid == 0) dbg[k] = clock64();
  };
  if (dbg && tid == 0) dbg[7] = gtimer();
  stamp(0);
#if defined(OKC_TL) && !defined(OKC_PHASES)
  unsigned long long* const tls = reinterpret_cast<unsigned long long*>(sm + C::TL_OFF);
  if (tid < 24) tls[tid] = 0;
#define WS_STAMP(k, cond) \
  do {                    \
    if (cond) tls[k] = clock64(); \
  } while (0)
#define WS_PSTAMP(k) WS_STAMP(k, tid == 0)
#define WS_END()                                                                                     \
  do {                                                                                               \
    if (dbg && lane == 0) atomicMax(&dbg[39], (gtimer() & ~31ull) | static_cast<unsigned long long>(warp)); \
  } while (0)
#else
#define WS_STAMP(k, cond) TL_STAMP(k, cond)
#define WS_PSTAMP(k) stamp(k)
#define WS_END() ((void)0)
#endif
  if (tid == 0) {
    const int cwarps = NC == 2 && (p.variant & 256) ? 4 : 8;
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full_bar(s), 64);
      mbar_init(raw_bar(s), 64);
      mbar_init(empty_bar(s), cwarps);
    }
#pragma unroll
    for (int j = 0; j < C::NVT; ++j) mbar_init(vt_empty_bar(j), cwarps);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int Hq = p.Hq, Hkv = p.Hkv, W = (2 * Hq + 2 * Hkv) * HD;
  const int np = p.nsplit;
#define NS (MRG ? np + 1 : PS * np)
  int b, kvp, split, nsu, n0 = 0, b0 = 0, kvp0 = 0, nsu0 = 0, nseg = 1, seq, c_lo, c_hi;
  if (gridDim.y == 1 && gridDim.z == 1 && !(p.variant & 1024)) {
    int* plan = reinterpret_cast<int*>(sm + C::PLAN_OFF);
    if (warp == 0) {
      const int kvps = Hkv / 2, U = p.B * kvps, G = gridDim.x, cta = blockIdx.x;
      const int ub = lane / kvps, ukvp = lane - ub * kvps;
      int tiles = 0, sq = 0, lo_l = 0;
      if (lane < U) {
        sq = p.seq_lens[ub];
        lo_l = p.window ? max(0, sq + 1 - p.window) : 0;
        tiles = (sq + L - lo_l + T - 1) / T;
      }
      WS_STAMP(10, lane == 0 && tiles >= 0);
      bool stream = false;
      if constexpr (SK) {
        stream = !p.window && !(p.variant & 4096);
        if (stream) {
          const int P = (tiles + 1) >> 1, V = lane < U ? P + ((p.variant >> 20) & 255) : 0;
          const int Vtot = __reduce_add_sync(0xffffffffu, V);
#if OKC_WS_RCP
          const float rG = 1.f / static_cast<float>(G), rV = 1.f / static_cast<float>(Vtot);
          auto div_r = [](unsigned n, unsigned d, float r) {
            const unsigned q = static_cast<unsigned>(static_cast<float>(n) * r);
            const int e = static_cast<int>(n - q * d);
            return q + (e >= static_cast<int>(d) ? 1u : 0u) - (e < 0 ? 1u : 0u);
          };
          const int share = static_cast<int>(div_r(Vtot + G - 1, G, rG));
          stream = Vtot <= (1 << 20) && G < 512 && __all_sync(0xffffffffu, lane >= U || P >= share + 3);
          auto cta_of = [&](int x) {
            return static_cast<int>(div_r(static_cast<unsigned>(x + 1) * G - 1, Vtot, rV));
          };
#else
          const int share = (Vtot + G - 1) / G;
          stream = static_cast<unsigned>(Vtot) <= 0xffffffffu / (G + 1) &&
                   __all_sync(0xffffffffu, lane >= U || P >= share + 3);
          auto cta_of = [&](int x) {
            return static_cast<int>((static_cast<unsigned>(x + 1) * G - 1) / static_cast<unsigned>(Vtot));
          };
#endif
          int Ri = P, Vi = V, Ptot = 0, cf = 0, cl = 0;
          if (stream) {
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int a = __shfl_up_sync(0xffffffffu, Ri, o), v = __shfl_up_sync(0xffffffffu, Vi, o);
              if (lane >= o) {
                Ri += a;
                Vi += v;
              }
            }
            Ptot = __shfl_sync(0xffffffffu, Ri, 31);
            cf = cta_of(Vi - V);
            cl = cta_of(Vi - 1 - (V - P));
            stream = __all_sync(0xffffffffu, lane >= U || cl - cf < np);
          }
          const int Re = Ri - P, Ve = Vi - V;
          if (stream) {
            auto locate = [&](int x, int& r, int& ru) {
              const unsigned own = __ballot_sync(0xffffffffu, lane < U && x >= Ve && x < Vi);
              const int A = own ? __ffs(own) - 1 : 0;
              const int o = x - __shfl_sync(0xffffffffu, Ve, A), PA = __shfl_sync(0xffffffffu, P, A);
              const int f = o < PA - 1 ? o : o == PA - 1 ? PA - 2 : PA;
              r = own ? __shfl_sync(0xffffffffu, Re, A) + f : Ptot;
              ru = own ? (f == PA ? A + 1 : A) : U;
            };
            auto even_head = [&](int rp_u, int r, int ru) {
              const int RB = __shfl_sync(0xffffffffu, Re, ru & 31), PB = __shfl_sync(0xffffffffu, P, ru & 31);
              const int o = r - RB;
              return ru < U && rp_u < ru && o > 0 && (o & 1) ? (o + 1 <= PB - 2 ? r + 1 : r - 1) : r;
            };
            int r0, u0, r1, u1, r2, u2;
#if OKC_WS_RCP
            locate(static_cast<int>(div_r(static_cast<unsigned>(max(cta - 1, 0)) * Vtot, G, rG)), r0, u0);
            locate(static_cast<int>(div_r(static_cast<unsigned>(cta) * Vtot, G, rG)), r1, u1);
            locate(static_cast<int>(div_r(static_cast<unsigned>(cta + 1) * Vtot, G, rG)), r2, u2);
#else
            locate(static_cast<int>(static_cast<unsigned>(max(cta - 1, 0)) * Vtot / G), r0, u0);
            locate(static_cast<int>(static_cast<unsigned>(cta) * Vtot / G), r1, u1);
            locate(static_cast<int>(static_cast<unsigned>(cta + 1) * Vtot / G), r2, u2);
#endif
            const int rs = cta > 0 ? even_head(u0, r1, u1) : 0;
            const int re = even_head(u1, r2, u2);
            const unsigned om = __ballot_sync(0xffffffffu, lane < U && Re < re && Re + P > rs);
            if (lane == 0) plan[0] = __popc(om);
            if (om) {
              const int lo_u = __ffs(om) - 1, hi_u = 31 - __clz(om);
              if (lane == lo_u) {
                const int ta = 2 * (rs - Re), tb = min(tiles, 2 * (min(re, Re + P) - Re));
                plan[1] = ub;
                plan[10] = ukvp;
                plan[2] = cta - cf;
                plan[3] = cl - cf + 1;
                plan[12] = lo_l + ta * T;
                plan[13] = min(sq + L, lo_l + tb * T);
                plan[9] = sq;
              }
              if (hi_u != lo_u && lane == hi_u) {
                plan[6] = ub;
                plan[11] = ukvp;
                plan[7] = cl - cf + 1;
                plan[8] = 2 * (re - Re);
              }
            }
          }
        }
      }
      if (!stream) {
        const int total = __reduce_add_sync(0xffffffffu, tiles), tmax = __reduce_max_sync(0xffffffffu, tiles);
        int wlo = max(1, (total + G - 1) / G), whi = max(wlo, (tmax + G / U - 1) / (G / U));
        while (wlo < whi) {
          const int mid = (wlo + whi) >> 1;
          const int sum = __reduce_add_sync(0xffffffffu, lane < U ? min(np, (tiles + mid - 1) / mid) : 0);
          if (sum <= G) whi = mid;
          else wlo = mid + 1;
        }
        const int n = lane < U ? min(np, (tiles + wlo - 1) / wlo) : 0;
        const int chunk = ((sq + L - lo_l + max(n, 1) - 1) / max(n, 1) + T - 1) / T * T;
        int incl = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane >= o) incl += v;
        }
        const int excl = incl - n;
        const unsigned own = __ballot_sync(0xffffffffu, n > 0 && cta >= excl && cta < incl);
        if (lane == 0) plan[0] = own ? 1 : 0;
        if (own && lane == __ffs(own) - 1) {
          const int cl0 = lo_l + (cta - excl) * chunk;
          plan[1] = ub;
          plan[10] = ukvp;
          plan[2] = cta - excl;
          plan[3] = n;
          plan[12] = cl0;
          plan[13] = min(sq + L, cl0 + chunk);
          plan[9] = sq;
        }
      }
    }
    WS_STAMP(11, tid == 0);
#ifdef OKC_ABL_PLAND
    if (warp == 0) {
      const unsigned long long t0_ = clock64();
      while (clock64() - t0_ < OKC_ABL_PLAND) {}
    }
#endif
    __syncthreads();
    WS_STAMP(12, tid == 0);
    nseg = plan[0];
    if (nseg == 0) {
      WS_END();
      return;
    }
    seq = plan[9];
    b = plan[1];
    kvp = plan[10];
    split = plan[2];
    nsu = plan[3];
    c_lo = plan[12];
    c_hi = plan[13];
    if (SK && nseg == 2) {
      b0 = plan[6];
      kvp0 = plan[11];
      nsu0 = plan[7];
      n0 = plan[8];
    }
  } else {
    split = blockIdx.x;
    b = blockIdx.y;
    kvp = blockIdx.z;
    nsu = np;
    seq = p.seq_lens[b];
    const int hi = seq + L, lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int chunk = ((hi - lo + nsu - 1) / nsu + T - 1) / T * T;
    c_lo = lo + split * chunk;
    c_hi = min(hi, c_lo + chunk);
  }
  auto fill_empty = [&](int i0, int n) {
#pragma unroll 1
    for (int k = 0; k < (SK ? nseg : 1); ++k) {
      const int fn = k ? nsu0 : nsu;
      if (fn >= np) continue;
      const int fb = k ? b0 : b, fkvp = k ? kvp0 : kvp, fsl = k ? 0 : split;
      const int rows = PS * (np - fn) * L, per = (rows + fn - 1) / fn, r0 = fsl * per, r1 = min(rows, r0 + per);
      for (int i = r0 * 16 * (HD / 4) + i0; i < r1 * 16 * (HD / 4); i += n) {
        const int rr = i / (16 * (HD / 4)), w = i % (16 * (HD / 4));
        const size_t pb = ((static_cast<size_t>(fb) * NS + PS * fn) * L + rr) * Hq + fkvp * 16;
        st_part4(pto<PH>(p) + pb * HD + 4 * w, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
        if (w < 16) reinterpret_cast<float2*>(p.part_ml)[pb + w] = make_float2(-INFINITY, 0.f);
      }
    }
  };
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float ifr = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const int ntiles = n0 + (c_lo < c_hi ? (c_hi - c_lo + T - 1) / T : 0);
  const int c_old = min(c_hi, seq);
  int* const sgi = reinterpret_cast<int*>(sm + C::PLAN_OFF) + 16;
  if (SK && n0 && tid == 0) {
    sgi[0] = c_lo - n0 * T;
    sgi[1] = c_old;
    sgi[2] = c_hi;
    sgi[3] = seq;
    sgi[4] = kvp * ROWB;
    sgi[5] = b;
    sgi[6] = c_lo;
    sgi[7] = b0 * NS * L * Hq + kvp0 * 16;
  }
#if defined(OKC_TL) && !defined(OKC_PHASES)
  WS_STAMP(1, tid == 0 && ntiles >= 0);
  auto wsflush = [&]() {
    if (!dbg) return;
    unsigned long long* const row = &dbg[0];
    if (lane >= 1 && lane < 24 && (lane <= 4 || lane >= 10) && lane != 13 && tls[lane]) row[lane] = tls[lane];
    if (lane == 0) {
      row[32] = b * (Hkv / 2) + kvp;
      row[33] = split;
      row[34] = nsu;
      row[35] = ntiles;
      row[24] = n0;
      row[27] = b0 * (Hkv / 2) + kvp0;
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      row[28] = smid;
    }
  };
#else
  if (dbg && tid == 0 && ntiles >= 0) dbg[1] = clock64();
  if (dbg && tid == 0) {
    dbg[32] = b * (Hkv / 2) + kvp;
    dbg[33] = split;
    dbg[34] = nsu;
    dbg[35] = ntiles;
#ifndef OKC_PHASES
    dbg[24] = n0;
    dbg[27] = b0 * (Hkv / 2) + kvp0;
#endif
#ifdef OKC_TL
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[28] = smid;
#endif
  }
  auto wsflush = []() {};
#endif
  auto part_base = [&](int j, int hl, int e = 0) {
    return ((static_cast<size_t>(b) * NS + PS * split + (PS == 2 ? e : 0)) * L + j) * Hq + kvp * 16 + hl * 8 + g;
  };
  if (ntiles == 0) {
    if (wg > 0 && (!MRG || wg <= 2 || split == 0)) {
      const int mt = warp & 3;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        size_t pb = NC == 2 ? part_base(2 * mt + h, wg - 1) : part_base(2 * mt + h, (wg - 1) & 1, (wg - 1) >> 1);
        if (MRG && wg > 2) pb += static_cast<size_t>(np) * L * Hq;
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(-INFINITY, 0.f);
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 16 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_part4(dst + 4 * q, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
      }
    }
    fill_empty(tid, NTH);
    WS_END();
    return;
  }
  constexpr int PR = 8;
  const int ltid = tid & 63, ch = ltid & 7, rb = ltid >> 3;
  const bool loader = warp < 2;
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  const int rowstride = Hkv * HD;
  int lc_lo = n0 ? 0 : c_lo, lc_old = n0 ? n0 * T : c_old, lc_hi = n0 ? n0 * T : c_hi;
  const uint8_t* kc = p.k_cache + (n0 ? kvp0 : kvp) * ROWB + ch * 16;
  const uint8_t* vc = p.v_cache + (n0 ? kvp0 : kvp) * ROWB + ch * 16;
  const int soff0 = toff<true>(rb, ch);
  const int frow = ((ltid & 31) >> 2) * 8 + (ltid >> 5) * 4 + (ltid & 3);
  const uint32_t fdst = sms + C::IDX_OFF + 4 * ((frow & 7) * 8 + (frow >> 3));
  const int* fsrc = (n0 ? p.page_table + static_cast<size_t>(b0) * p.max_pages : pt) + lc_lo + frow;
  int fpos = lc_lo + frow, fold = lc_old, fk = 0;
  auto fetch_switch = [&]() {
    fsrc = pt + c_lo + frow;
    fpos = c_lo + frow;
    fold = c_old;
  };
  auto issue_switch = [&]() {
    lc_lo = sgi[0];
    lc_old = sgi[1];
    lc_hi = sgi[2];
    kc = p.k_cache + sgi[4] + ch * 16;
    vc = p.v_cache + sgi[4] + ch * 16;
  };
  auto fetch_next = [&](bool chk) {
    if (SK && chk && fk == n0 && n0) fetch_switch();
    const bool cached = fpos < fold;
    cp_async4sz(fdst + (static_cast<unsigned>(fk) % (2 * STAGES)) * T * 4, cached ? fsrc : pt, cached ? 4 : 0);
    fsrc += T;
    fpos += T;
    ++fk;
  };
  auto issue = [&](int t, bool fill_new, bool chk) {
    if (SK && chk && t == n0 && n0) issue_switch();
    uint8_t* kst = sm + stg(t) * C::STAGE_BYTES;
    uint8_t* vst = kst + TILE_BYTES;
    const uint32_t kss = sms + stg(t) * C::STAGE_BYTES + soff0;
    const uint32_t is4 = sms + C::IDX_OFF + 4 * ((static_cast<unsigned>(t) % (2 * STAGES)) * T + rb * 8);
#if OKC_ABL_NOGATHER
    if (lc_lo + (t + 1) * T <= lc_old) return false;
#endif
    static_assert(PR == 8, "loader rows per thread");
    int is[8];
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(is[0]), "=r"(is[1]), "=r"(is[2]), "=r"(is[3]) : "r"(is4) : "memory");
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(is[4]), "=r"(is[5]), "=r"(is[6]), "=r"(is[7]) : "r"(is4 + 16) : "memory");
    if (lc_lo + (t + 1) * T <= lc_old) {
#pragma unroll
      for (int i = 0; i < PR; ++i) {
#if OKC_ABL_ZFILL
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(kst + soff0 + 8 * i * ROWB));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(row_ptr(kc, is[i], rowstride)),
                     "n"(OKC_ABL_ZFILL == 2 ? 16 : 0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk + TILE_BYTES), "l"(row_ptr(vc, is[i], rowstride)),
                     "n"(OKC_ABL_ZFILL == 3 ? 16 : 0));
#else
        cp_async16s(kss + 8 * i * ROWB, row_ptr(kc, is[i], rowstride));
        cp_async16s(kss + TILE_BYTES + 8 * i * ROWB, row_ptr(vc, is[i], rowstride));
#endif
      }
      return false;
    }
#pragma unroll
    for (int i = 0; i < PR; ++i) {
      const int pos = lc_lo + t * T + rb + 8 * i, off = soff0 + 8 * i * ROWB;
      if (pos < lc_old) {
        const int idx = is[i];
        cp_async16s(kss + 8 * i * ROWB, row_ptr(kc, idx, rowstride));
        cp_async16s(kss + TILE_BYTES + 8 * i * ROWB, row_ptr(vc, idx, rowstride));
      } else if (pos >= lc_hi) {
        *reinterpret_cast<uint4*>(kst + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + off) = make_uint4(0, 0, 0, 0);
      } else if (fill_new) {
        *reinterpret_cast<uint4*>(kst + off) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + off) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      }
    }
    return true;
  };
  auto arrive_raw = [&](int t, bool direct) {
    if (direct) {
      asm volatile("cp.async.wait_all;" ::: "memory");
      fence_proxy_async();
      mbar_arrive(raw_bar(stg(t)));
    } else {
      cp_async_arrive(raw_bar(stg(t)));
    }
  };
  const int npre_dev = static_cast<int>(static_cast<unsigned>(p.variant) >> 28);
  const int npre = min(npre_dev ? npre_dev : STAGES / 2, ntiles);
  const int t_new = c_old < c_hi ? n0 + (c_old - c_lo) / T : ntiles;
  if (wg == 0 && loader) {
#pragma unroll 8
    for (int k = 0; k < (OKC_WS_IDX2 ? STAGES / 2 : 2 * STAGES); ++k) fetch_next(true);
    cp_commit();
    WS_STAMP(17, tid == 0);
  }
  constexpr bool ED = OKC_WS_EARLYDEC && NC == 4;
  constexpr int NTHU = ED ? NTH - 128 : NTH;
  const int utid = ED ? tid - 128 : tid;
  constexpr int PU = 80 * L, PUX = SK ? 144 * L : PU, UPT = (PUX + NTHU - 1) / NTHU;
  const int pulim = n0 ? PUX : PU;
  uint4 xr[UPT][2];
  int64_t cloc[UPT];
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = utid + k * NTHU;
    const bool allq0 = SK && k * NTHU >= PU;
    const bool q0 = allq0 || (SK && (k + 1) * NTHU > PU && u >= PU);
    const int r = (q0 ? u - PU : u) >> 2;
    const bool pq = q0 || r < 16 * L, pk = !pq && r < 18 * L;
    const int pj = pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = pq ? r & 15 : r & 1;
    const int bb = q0 ? b0 : b, kp = q0 ? kvp0 : kvp;
    cloc[k] = 0;
    if (allq0 && !n0) continue;
    if (u < pulim && !(ED && wg == 0)) {
#if OKC_ABL_NOPRO
      xr[k][0] = xr[k][1] = make_uint4(0, 0, 0, 0);
#else
      const uint4* src = reinterpret_cast<const uint4*>(
          p.qkv + static_cast<size_t>(bb * L + pj) * W +
          (pq ? (kp * 16 + ph) * HD : (pk ? Hq : Hq + Hkv) * HD + (kp * 2 + ph) * HD)) + 2 * (u & 3);
      xr[k][0] = __ldg(src);
      xr[k][1] = __ldg(src + 1);
      if (!pq) cloc[k] = __ldg(p.cache_loc + b * L + pj);
#endif
    }
  }
#if defined(OKC_TL) && !defined(OKC_PHASES)
  if (tid == 128) {
    uint32_t d = xr[0][0].x;
    asm volatile("mov.b32 %0, %0;" : "+r"(d));
    tls[18] = clock64() + (d == 0x7f7f7f7fu);
  }
#endif
  auto loaders_start = [&]() {
    cp_wait<0>();
    WS_STAMP(14, tid == 0);
    asm volatile("bar.sync 3, 64;" ::: "memory");
    WS_STAMP(15, tid == 0);
#pragma unroll 1
    for (int t = 0; t < npre; ++t) {
      const bool direct = issue(t, false, true);
      if (t < t_new) arrive_raw(t, direct);
#if OKC_WS_IDX2
      if (t == 0) {
#pragma unroll
        for (int k = STAGES / 2; k < 2 * STAGES; ++k) fetch_next(true);
        cp_commit();
      }
#endif
    }
#if OKC_WS_IDX2
    if (npre == STAGES / 2 && t_new >= npre) cp_wait<STAGES / 2 - 1>();
    else asm volatile("cp.async.wait_all;" ::: "memory");
#endif
    WS_STAMP(16, tid == 0);
  };
  auto producer_roles = [&]() {
    if (loader) {
#pragma unroll 1
      for (int t = t_new; t < npre; ++t) {
        uint8_t* kst = sm + t * C::STAGE_BYTES;
        uint8_t* vst = kst + TILE_BYTES;
#pragma unroll
        for (int i = 0; i < PR; ++i) {
          const int pos = lc_lo + t * T + rb + 8 * i;
          if (pos >= lc_old && pos < lc_hi) {
            *reinterpret_cast<uint4*>(kst + soff0 + 8 * i * ROWB) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
            *reinterpret_cast<uint4*>(vst + soff0 + 8 * i * ROWB) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
          }
        }
        arrive_raw(t, true);
      }
#ifdef OKC_PHASES
      long long l_empty = 0, l_idx = 0, l0, l1;
#endif
      int tsw = ntiles;
      if (SK && n0) {
        const int tf = n0 - 2 * STAGES + npre;
        tsw = tf >= npre ? tf : n0 >= npre ? n0 : ntiles;
      }
      for (int t = npre; t < ntiles; ++t) {
        const int s = stg(t);
        if (SK && __builtin_expect(t == tsw, 0)) {
          if (fk == n0) fetch_switch();
          if (t == n0) issue_switch();
          tsw = t < n0 ? n0 : ntiles;
        }
        fetch_next(false);
        cp_commit();
#ifdef OKC_PHASES
        l0 = clock64();
#endif
        mbar_wait(empty_bar(s), par(t) ^ 1);
#ifdef OKC_PHASES
        l1 = clock64();
        l_empty += l1 - l0;
#endif
        cp_wait<STAGES - 1>();
        __syncwarp();
#ifdef OKC_PHASES
        l_idx += clock64() - l1;
#endif
        arrive_raw(t, issue(t, true, false));
      }
      fill_empty(ltid, 64);
      TL_STAMP(13, tid == 0);
      cp_wait<0>();
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 0) dbg[36] = gtimer();
#endif
#ifdef OKC_PHASES
      if (dbg && tid == 0) {
        dbg[36] = l_empty;
        dbg[37] = l_idx;
        dbg[39] = ntiles - npre;
      }
#endif
    } else {
      const int xh = warp & 1, lrow = lane & 7, lmat = lane >> 3;
      int xl_off[2];
#pragma unroll
      for (int cbp = 0; cbp < 2; ++cbp)
        xl_off[cbp] = TILE_BYTES + toff<true>(8 * (lmat & 1) + lrow, xh * 4 + 2 * cbp + (lmat >> 1));
      const uint32_t xs0 = static_cast<uint32_t>(__cvta_generic_to_shared(sm + xl_off[0]));
      const uint32_t xs1 = static_cast<uint32_t>(__cvta_generic_to_shared(sm + xl_off[1]));
      const uint32_t xds =
          static_cast<uint32_t>(__cvta_generic_to_shared(vt + xh * 2 * C::VT_STEP + lrow * 16 + lmat * 256));
#ifdef OKC_PHASES
      long long w_raw = 0, w_vt = 0, w_x = 0, c0 = clock64(), c1;
#define XSTAMP(acc) (c1 = clock64(), acc += c1 - c0, c0 = c1)
#else
#define XSTAMP(acc) ((void)0)
#endif
      for (int t = 0; t < ntiles; ++t) {
        const int s = stg(t);
        mbar_wait(raw_bar(s), par(t));
        WS_STAMP(19, tid == 64 && t == 0);
        WS_STAMP(22, tid == 96 && t == 0);
        XSTAMP(w_raw);
        if (t >= C::NVT) mbar_wait(vt_empty_bar(vbuf(t)), ((static_cast<unsigned>(t) / C::NVT) & 1) ^ 1);
        XSTAMP(w_vt);
#if !OKC_ABL_NOTRANS
        uint32_t r[8][4];
        const uint32_t vs0 = xs0 + s * C::STAGE_BYTES, vs1 = xs1 + s * C::STAGE_BYTES;
        const uint32_t dst = xds + vbuf(t) * C::VT_BUF;
#pragma unroll
        for (int k = 0; k < 8; ++k) ldsm_x4_trans_s((k & 1 ? vs1 : vs0) + 16 * (k >> 1) * ROWB, r[k]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int mt = k >> 1;
          stsm_x4_s(dst + (mt >> 1) * C::VT_STEP + (mt & 1) * 128 + (k & 1) * 1024, prmt(r[k][0], r[k][1], 0x6420),
                    prmt(r[k][0], r[k][1], 0x7531), prmt(r[k][2], r[k][3], 0x6420), prmt(r[k][2], r[k][3], 0x7531));
        }
#endif
        fence_proxy_async();
        mbar_arrive(full_bar(s));
        WS_STAMP(20, tid == 64 && t == 0);
        XSTAMP(w_x);
      }
#undef XSTAMP
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 64) dbg[37] = gtimer();
#endif
#ifdef OKC_PHASES
      if (dbg && tid == 64) {
        dbg[8] = w_x;
        dbg[30] = w_raw;
        dbg[31] = w_vt;
        dbg[9] = ntiles;
      }
#endif
    }
  };
  if constexpr (ED) {
    if (wg == 0) {
      setmaxnreg_dec<C::PREG>();
      WS_STAMP(23, tid == 64);
      if (loader) loaders_start();
      asm volatile("bar.sync 0;" ::: "memory");
      asm volatile("bar.sync 0;" ::: "memory");
      WS_PSTAMP(3);
      producer_roles();
      WS_END();
      return;
    }
    if constexpr (OKC_WS_EARLYDEC == 2) {
      setmaxnreg_inc<C::CREG>();
      WS_STAMP(21, tid == 128);
    }
  } else if (wg == 0 && loader) {
    loaders_start();
  }
#if OKC_WS_ZF
  if constexpr (NC == 4) {
    for (int i = utid; i < C::NVT * C::VT_BUF / C::VT_STEP * 16; i += NTHU) {
      const uint32_t w = (i & 7) == 0 && !OKC_LSUM_F32 ? 0x38383838u : 0u;
      *reinterpret_cast<uint4*>(vt + (i >> 4) * C::VT_STEP + 8 * 256 + (i & 15) * 16) = make_uint4(w, w, w, w);
    }
  } else
#endif
  for (int i = utid; i < C::NVT * C::VT_BUF / 16; i += NTHU) {
    const int off = (i * 16) % C::VT_STEP;
    const uint32_t w = (off == 8 * 256 || off == 8 * 256 + 128) && !(OKC_LSUM_F32 && NC == 4) ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(vt + i * 16) = make_uint4(w, w, w, w);
  }
  WS_PSTAMP(2);
  if (p.rope) {
    for (int i = utid; i < L * 32; i += NTHU) {
      float s, co;
      sincosf(static_cast<float>(seq + (i >> 5)) * ifr, &s, &co);
      cs[i] = make_float2(co, s);
    }
  }
  __syncthreads();
  const float rks = 1.f / ks, rvs = 1.f / vs;
  const int qs1 = n0 && !C::QREG ? 2 * R * HD : 0;
  auto qstage = [&](int o) { return vt + (C::NVT - 1) * C::VT_BUF + (o >> 11) * C::VT_STEP + (o & 2047); };
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = utid + k * NTHU, qq = u & 3;
    const bool allq = (k + 1) * NTHU <= 64 * L;
    const bool allq0 = SK && k * NTHU >= PU;
    const bool q0 = allq0 || (SK && (k + 1) * NTHU > PU && u >= PU);
    if (allq0 && !n0) continue;
    const int r = (q0 ? u - PU : u) >> 2;
    const bool pq = allq || q0 || r < 16 * L, pk = !pq && r < 18 * L, live = allq || u < (q0 ? pulim : PU);
    const int j = pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = pq ? r & 15 : r & 1;
    const uint4 w = prologue_unit_l(p.rope, p.variant & VAR_SCALED, xr[k], pq || pk, p.rope && !q0 && (pq || pk) && live,
                                    pq ? 1.f : pk ? rks : rvs, cs + j * 32 + 8 * qq, allq);
    if (live) {
      if (pq) {
        const int ql = ph, rr = j * 8 + (ql & 7);
        const int o = (ql >> 3) * R * HD + (rr >> 3) * 512 + (rr & 7) * 16 + qq * 128;
        *reinterpret_cast<uint4*>(C::QREG && n0 && !q0 ? qstage(o) : q_s + (q0 ? 0 : qs1) + o) = w;
      } else {
        const int h = ph;
        *reinterpret_cast<uint4*>((pk ? newk : newv) + j * ROWB + h * HD + qq * 16) = w;
        const int pos = seq + j;
        if (pos >= c_lo && pos < c_hi)
          *reinterpret_cast<uint4*>((pk ? p.k_cache : p.v_cache) + cloc[k] * rowstride + (kvp * 2 + h) * HD +
                                    qq * 16) = w;
      }
    }
  }
  fence_proxy_async();
  __syncthreads();
  WS_PSTAMP(3);
  if (!ED && wg == 0) {
    if (!(OKC_WS_NOREG && NC == 4)) setmaxnreg_dec<C::PREG>();
    WS_STAMP(23, tid == 64);
    producer_roles();
    WS_END();
    return;
  }
  if constexpr (!(ED && OKC_WS_EARLYDEC == 2)) {
    if (!(OKC_WS_NOREG && NC == 4)) setmaxnreg_inc<C::CREG>();
    WS_STAMP(21, tid == 128);
  }
  if constexpr (NC == 4) {
    const int ci = wg - 1, hl = ci & 1, e = ci >> 1, mt = warp & 3, ctid = tid & 127;
#if OKC_ABL4_NOCONSUME
    for (int t = e; t < ntiles; t += 2) {
      mbar_wait(full_bar(stg(t)), par(t));
      if (lane == 0) {
        mbar_arrive(empty_bar(stg(t)));
        mbar_arrive(vt_empty_bar(vbuf(t)));
      }
    }
    if (ctid < 32 && ci == 0) wsflush();
    return;
#endif
    const float sl2 = p.sm_scale * ks * LOG2E;
    const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
    float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
    uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
    int m_lo = n0 ? 0 : c_lo, m_hi = n0 ? n0 * T : c_hi, m_seq = n0 ? n0 * T : seq;
    const uint64_t kd = wg_desc(sbase + 64 * hl, 16, 1024, 1);
    const uint64_t vd0 = wg_desc(vtbase + (hl * 2 + 0) * C::VT_STEP, 128, 256, 0);
    const uint64_t vd1 = wg_desc(vtbase + (hl * 2 + 1) * C::VT_STEP, 128, 256, 0);
#if OKC_WS4_F
    using ws4s_t = uint32_t[16];
    uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
    bool bigl = false, big = false;
#else
    using ws4s_t = float[32];
#endif
    auto mask = [&](int t, ws4s_t& S) {
      const int tile_lo = m_lo + t * T;
      const bool need_mask = tile_lo + T > min(m_hi, m_seq + 1) || (p.window && tile_lo < m_seq + L - p.window);
      if (need_mask) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pmax = m_seq + 2 * mt + h;
          const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
              const int pos = tile_lo + 8 * i + 2 * c + x;
#if OKC_WS4_F
              if (pos >= m_hi || pos > pmax || pos < pmin) S[2 * i + h] = (S[2 * i + h] & (x ? 0x0000ffffu : 0xffff0000u)) | (x ? 0xfc000000u : 0x0000fc00u);
#else
              if (pos >= m_hi || pos > pmax || pos < pmin) S[4 * i + 2 * h + x] = -INFINITY;
#endif
            }
        }
      }
    };
    auto store_part = [&](size_t pb0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#if OKC_LSUM_F32 == 2
        const float l = quad_sum(wo[32 + 2 * h]);
#else
        const float l = wo[32 + 2 * h];
#endif
        const size_t pb = pb0 + static_cast<size_t>(2 * mt + h) * Hq;
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
        const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                             wo[8 * q + 4 + 2 * h + 1]), il);
      }
    };
    ws4s_t S;
    uint32_t pa[2][4];
    auto qk = [&](int t) {
      const uint64_t ka = kd + static_cast<uint64_t>(stg(t) * (C::STAGE_BYTES >> 4));
#if OKC_WS4_F
      wgmma_f16_n64_ss(S, qd0, ka, 0);
      wgmma_f16_n64_ss(S, qd1, ka + 2, 1);
#else
      wgmma_e4m3_n64_ss(S, qd0, ka, 0);
      wgmma_e4m3_n64_ss(S, qd1, ka + 2, 1);
#endif
      wg_commit();
    };
    auto pv = [&](int t) {
      const uint64_t va = static_cast<uint64_t>(vbuf(t) * (C::VT_BUF >> 4));
#if OKC_ABL4_NOPV
      (void)va;
#else
      if constexpr (PVF) {
        wgmma_e4m3_n72z(wt, pa[0], vd0 + va, 0);
        wgmma_e4m3_n72(wt, pa[1], vd1 + va);
      } else {
        wgmma_e4m3_n72(wo, pa[0], vd0 + va);
        wgmma_e4m3_n72(wo, pa[1], vd1 + va);
      }
#endif
      wg_commit();
    };
    auto soft = [&](int t, float (&alpha)[2]) {
      mask(t, S);
      float lm[2];
#if OKC_WS4_F
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __half2 m0 = __hmax2(__hmax2(lz_h(S[h]), lz_h(S[2 + h])), __hmax2(lz_h(S[4 + h]), lz_h(S[6 + h])));
        const __half2 m1 = __hmax2(__hmax2(lz_h(S[8 + h]), lz_h(S[10 + h])), __hmax2(lz_h(S[12 + h]), lz_h(S[14 + h])));
        const __half2 m2 = __hmax2(m0, m1);
        lm[h] = fmaxf(__low2float(m2), __high2float(m2)) * sl2;
      }
      const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS4_BOUND || lm[1] > wm[1] + WS4_BOUND);
      alpha[0] = alpha[1] = 1.f;
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float m = lm[h];
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (m > wm[h] + WS4_BOUND) {
            m = ceilf(m * 8.f) * 0.125f;
            alpha[h] = ex2(wm[h] - m);
            wm[h] = m;
            lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - WS4_OFF, bigl)));
          }
        }
        if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
      }
      const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) S[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(S[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
      if (OKC_F16_GUARD && big) {
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = f16_cap(S[i]);
      }
#else
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          m4[i] = fmaxf(fmaxf(S[8 * i + 2 * h], S[8 * i + 2 * h + 1]), fmaxf(S[8 * i + 4 + 2 * h], S[8 * i + 5 + 2 * h]));
        lm[h] = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3])) * sl2;
#if OKC_ABL4_NOMAX
        lm[h] = 0.f;
#endif
      }
      const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS_RESC || lm[1] > wm[1] + WS_RESC);
      alpha[0] = alpha[1] = 1.f;
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float m = lm[h];
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (m > wm[h] + WS_RESC) {
            alpha[h] = ex2(wm[h] - m);
            wm[h] = m;
          }
        }
      }
      const float pbase[2] = {(wm[0] == -INFINITY ? 0.f : wm[0]) - WS_P_OFFSET,
                              (wm[1] == -INFINITY ? 0.f : wm[1]) - WS_P_OFFSET};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#if OKC_ABL4_NOEXP
        S[4 * i + 0] = fmaf(S[4 * i + 0], sl2, -pbase[0]);
        S[4 * i + 1] = fmaf(S[4 * i + 1], sl2, -pbase[0]);
        S[4 * i + 2] = fmaf(S[4 * i + 2], sl2, -pbase[1]);
        S[4 * i + 3] = fmaf(S[4 * i + 3], sl2, -pbase[1]);
#elif OKC_PEX
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = fmaf(S[4 * i + e], sl2, -pbase[e >> 1]);
          S[4 * i + e] = (4 * i + e) % OKC_PEX == OKC_PEX - 1 ? ex2p(x) : ex2(x);
        }
#else
        S[4 * i + 0] = ex2(fmaf(S[4 * i + 0], sl2, -pbase[0]));
        S[4 * i + 1] = ex2(fmaf(S[4 * i + 1], sl2, -pbase[0]));
        S[4 * i + 2] = ex2(fmaf(S[4 * i + 2], sl2, -pbase[1]));
        S[4 * i + 3] = ex2(fmaf(S[4 * i + 3], sl2, -pbase[1]));
#endif
      }
#endif
      return resc;
    };
    auto finish = [&](bool resc, const float (&alpha)[2]) {
      reg_fence(S);
#pragma unroll
      for (int kq = 0; kq < 2; ++kq) {
#if OKC_WS4_F
        const uint32_t* s0 = S + 8 * kq;
        pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
        pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
        pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
        pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
#else
        const float* s0 = S + 16 * kq;
        pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
        pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
        pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
#endif
      }
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha[h];
            wo[4 * i + 2 * h + 1] *= alpha[h];
          }
      }
#if OKC_LSUM_F32 && !OKC_WS4_F
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float rs = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) rs += S[4 * i + 2 * h] + S[4 * i + 2 * h + 1];
#if OKC_LSUM_F32 == 1
        rs += __shfl_xor_sync(0xffffffffu, rs, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        if (c == 0) wo[32 + 2 * h] += rs;
#else
        wo[32 + 2 * h] += rs;
#endif
      }
#endif
      reg_fence(wo);
      reg_fence(pa[0]);
      reg_fence(pa[1]);
    };
    reg_fence(wo);
    if (e < ntiles) {
      mbar_wait(full_bar(stg(e)), par(e));
      WS_STAMP(4, ctid == 0 && ci == 0);
      wg_fence();
      qk(e);
      wg_wait0();
      reg_fence(S);
      if (elect_one()) mbar_arrive(empty_bar(stg(e)));
      float alpha[2];
      const bool resc = soft(e, alpha);
      finish(resc, alpha);
    }
#pragma unroll 1
    for (int t = e + 2; t < ntiles; t += 2) {
      const bool sw = SK && n0 && __builtin_expect(t == n0 + e, 0);
      if (sw) {
        qd0 += (2 * R * HD) >> 4;
        qd1 += (2 * R * HD) >> 4;
      }
      mbar_wait(full_bar(stg(t)), par(t));
      wg_fence();
      qk(t);
      pv(t - 2);
      wg_wait1();
      reg_fence(S);
#if !OKC_WS_HOLDK
      if (elect_one()) mbar_arrive(empty_bar(stg(t)));
#endif
      if (sw) {
        wg_wait0();
        reg_fence(wo);
        if constexpr (PVF) {
          pv_fold(wo, wt);
#pragma unroll
          for (int i = 0; i < 36; ++i) wt[i] = 0.f;
        }
        store_part(sgi[7] + static_cast<size_t>(MRG && e ? np : e) * L * Hq + hl * 8 + g);
#pragma unroll
        for (int i = 0; i < 36; ++i) wo[i] = 0.f;
        wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
        lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
        m_lo = sgi[0];
        m_hi = sgi[2];
        m_seq = sgi[3];
      }
      float alpha[2];
      const bool resc = soft(t, alpha);
#if OKC_WS_HOLDK
      if (elect_one()) mbar_arrive(empty_bar(stg(t)));
#endif
      wg_wait0();
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
      if (elect_one()) mbar_arrive(vt_empty_bar(vbuf(t - 2)));
      finish(resc, alpha);
    }
    if (e < ntiles) {
      wg_fence();
      pv(e + ((ntiles - 1 - e) & ~1));
    }
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    if (dbg && ctid == 0 && ci == 0) dbg[5] = clock64();
    if constexpr (MRG) {
      asm volatile("bar.sync 8, 512;" ::: "memory");
      uint32_t xa;
      asm volatile("{\n.reg .u64 t;\ncvta.to.shared.u64 t, %1;\ncvt.u32.u64 %0, t;\n}" : "=r"(xa) : "l"(smem_raw));
      xa = ((xa + SMEM_ALIGN - 1) & ~static_cast<uint32_t>(SMEM_ALIGN - 1)) + 4 * (hl * 38 * 128 + ctid);
      auto xst = [&](int k, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(xa + 512 * k), "f"(v) : "memory"); };
      auto xld = [&](int k) {
        float v;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(xa + 512 * k) : "memory");
        return v;
      };
      size_t pb0 = part_base(0, hl);
      if (e == 1) {
#pragma unroll
        for (int i = 0; i < 36; ++i) xst(i, wo[i]);
        xst(36, wm[0]);
        xst(37, wm[1]);
        if (hl == 0) asm volatile("bar.arrive 9, 256;" ::: "memory");
        else asm volatile("bar.arrive 10, 256;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 36; ++i) wo[i] = 0.f;
        wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
        lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
        pb0 += static_cast<size_t>(np) * L * Hq;
      } else {
        if (hl == 0) asm volatile("bar.sync 9, 256;" ::: "memory");
        else asm volatile("bar.sync 10, 256;" ::: "memory");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float m1 = xld(36 + h), m = fmaxf(wm[h], m1), mc = fmaxf(m, -1e30f);
          const float a0 = ex2(wm[h] - mc), a1 = ex2(m1 - mc);
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] = fmaf(wo[4 * i + 2 * h], a0, xld(4 * i + 2 * h) * a1);
            wo[4 * i + 2 * h + 1] = fmaf(wo[4 * i + 2 * h + 1], a0, xld(4 * i + 2 * h + 1) * a1);
          }
          wm[h] = m;
        }
      }
      if (e == 0 || split == 0) store_part(pb0);
    } else {
      store_part(part_base(0, hl, e));
    }
    if (dbg && ctid == 0 && ci == 0) dbg[6] = clock64();
#ifdef OKC_TL
    if (dbg && ctid == 0 && ci == 0) dbg[38] = gtimer();
#if !defined(OKC_PHASES)
    if (dbg && ctid == 0 && ci > 0) dbg[28 + ci] = gtimer();
#endif
#endif
    if (ctid < 32 && ci == 0) wsflush();
    WS_END();
  } else {
  const int hl = wg - 1, mt = warp & 3, ctid = tid & 127;
#if OKC_ABL_NOCONSUME
  for (int t = 0; t < ntiles; ++t) {
    mbar_wait(full_bar(stg(t)), par(t));
    if (lane == 0) {
      mbar_arrive(empty_bar(stg(t)));
      mbar_arrive(vt_empty_bar(vbuf(t)));
    }
  }
  if (dbg && ctid == 0 && hl == 0) {
    dbg[6] = clock64();
#ifdef OKC_TL
    dbg[38] = gtimer();
#endif
  }
  if (ctid < 32 && hl == 0) wsflush();
  return;
#endif
  if ((p.variant & 256) && hl == 1) return;
  const float sl2 = p.sm_scale * ks * LOG2E;
  const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
  float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
  uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
  int m_lo = n0 ? 0 : c_lo, m_hi = n0 ? n0 * T : c_hi, m_seq = n0 ? n0 * T : seq;
  const uint64_t kd = wg_desc(sbase + 64 * hl, 16, 1024, 1);
  const uint64_t vd0 = wg_desc(vtbase + (hl * 2 + 0) * C::VT_STEP, 128, 256, 0);
  const uint64_t vd1 = wg_desc(vtbase + (hl * 2 + 1) * C::VT_STEP, 128, 256, 0);
#if OKC_WS4_F
  using ws4s_t = uint32_t[16];
  uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
  bool bigl = false, big = false;
#else
  using ws4s_t = float[32];
#endif
  auto qk2 = [&](int t0, ws4s_t& Sa, ws4s_t& Sb) {
    const int t1 = t0 + 1, s0 = stg(t0), s1 = stg(t1);
    mbar_wait(full_bar(s0), par(t0));
    if (t1 < ntiles) mbar_wait(full_bar(s1), par(t1));
    wg_fence();
    const uint64_t ka = kd + static_cast<uint64_t>(s0 * (C::STAGE_BYTES >> 4));
    const uint64_t kb = kd + static_cast<uint64_t>(s1 * (C::STAGE_BYTES >> 4));
#if OKC_WS4_F
    wgmma_f16_n64_ss(Sa, qd0, ka, 0);
    wgmma_f16_n64_ss(Sa, qd1, ka + 2, 1);
    wgmma_f16_n64_ss(Sb, qd0, kb, 0);
    wgmma_f16_n64_ss(Sb, qd1, kb + 2, 1);
#else
    wgmma_e4m3_n64_ss(Sa, qd0, ka, 0);
    wgmma_e4m3_n64_ss(Sa, qd1, ka + 2, 1);
    wgmma_e4m3_n64_ss(Sb, qd0, kb, 0);
    wgmma_e4m3_n64_ss(Sb, qd1, kb + 2, 1);
#endif
    wg_commit();
  };
  auto mask = [&](int t, ws4s_t& S) {
    const int tile_lo = m_lo + t * T;
    const bool need_mask = tile_lo + T > min(m_hi, m_seq + 1) || (p.window && tile_lo < m_seq + L - p.window);
    if (need_mask) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = m_seq + 2 * mt + h;
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = tile_lo + 8 * i + 2 * c + e;
#if OKC_WS4_F
            if (pos >= m_hi || pos > pmax || pos < pmin) S[2 * i + h] = (S[2 * i + h] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
#else
            if (pos >= m_hi || pos > pmax || pos < pmin) S[4 * i + 2 * h + e] = -INFINITY;
#endif
          }
      }
    }
  };
  auto pack = [&](const ws4s_t& S, uint32_t (&pa)[2][4]) {
#pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
#if OKC_WS4_F
      const uint32_t* s0 = S + 8 * kq;
      pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
      pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
      pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
      pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
#else
      const float* s0 = S + 16 * kq;
      pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
      pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
      pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
      pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
#endif
    }
  };
  const bool pingpong = !(p.variant & (128 | 256));
  const int npairs = (ntiles + 1) / 2;
#ifdef OKC_PHASES
  auto pstamp = [&](int u, int k) {
    if (dbg && ctid == 0 && u == npairs / 2) dbg[10 + 10 * hl + k] = clock64();
  };
#else
  auto pstamp = [](int, int) {};
#endif
  auto body = [&](auto more_c, int u, ws4s_t& Sa, ws4s_t& Sb, ws4s_t& Na, ws4s_t& Nb) {
    constexpr bool more = decltype(more_c)::value;
    const int t0 = 2 * u, t1 = t0 + 1;
    pstamp(u, 0);
    if constexpr (more) qk2(t0 + 2, Na, Nb);
    pstamp(u, 1);
    mask(t0, Sa);
    mask(t1, Sb);
#if OKC_WS4_F
    auto lmax = [&](const ws4s_t& S, int h) {
      const __half2 m0 = __hmax2(__hmax2(lz_h(S[h]), lz_h(S[2 + h])), __hmax2(lz_h(S[4 + h]), lz_h(S[6 + h])));
      const __half2 m1 = __hmax2(__hmax2(lz_h(S[8 + h]), lz_h(S[10 + h])), __hmax2(lz_h(S[12 + h]), lz_h(S[14 + h])));
      const __half2 m2 = __hmax2(m0, m1);
      return fmaxf(__low2float(m2), __high2float(m2));
    };
    const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
    auto exps = [&](ws4s_t& S) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) S[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(S[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
      if (OKC_F16_GUARD && big) {
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = f16_cap(S[i]);
      }
    };
#else
    auto lmax = [&](const float (&S)[32], int h) {
      float m4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        m4[i] = fmaxf(fmaxf(S[8 * i + 2 * h], S[8 * i + 2 * h + 1]), fmaxf(S[8 * i + 4 + 2 * h], S[8 * i + 5 + 2 * h]));
      return fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
    };
    auto exps = [&](float (&S)[32], const float (&pb)[2]) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        S[4 * i + 0] = ex2(fmaf(S[4 * i + 0], sl2, -pb[0]));
        S[4 * i + 1] = ex2(fmaf(S[4 * i + 1], sl2, -pb[0]));
        S[4 * i + 2] = ex2(fmaf(S[4 * i + 2], sl2, -pb[1]));
        S[4 * i + 3] = ex2(fmaf(S[4 * i + 3], sl2, -pb[1]));
      }
    };
#endif
    float lm[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) lm[h] = fmaxf(lmax(Sa, h), lmax(Sb, h)) * sl2;
#if OKC_ABL_NOMAX
    if (u > 0) lm[0] = lm[1] = -INFINITY;
#endif
#if OKC_WS4_F
    const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS4_BOUND || lm[1] > wm[1] + WS4_BOUND);
#else
    const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS_RESC || lm[1] > wm[1] + WS_RESC);
#endif
    pstamp(u, 2);
    if (pingpong) {
      if (hl == 0) {
        if (u > 0) asm volatile("bar.sync 4, 256;" ::: "memory");
      } else {
        asm volatile("bar.sync 5, 256;" ::: "memory");
      }
    }
    pstamp(u, 3);
    float alpha[2] = {1.f, 1.f};
    if (resc) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = lm[h];
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
#if OKC_WS4_F
        if (m > wm[h] + WS4_BOUND) {
          m = ceilf(m * 8.f) * 0.125f;
          alpha[h] = ex2(wm[h] - m);
          wm[h] = m;
          lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - WS4_OFF, bigl)));
        }
#else
        if (m > wm[h] + WS_RESC) {
          alpha[h] = ex2(wm[h] - m);
          wm[h] = m;
        }
#endif
      }
#if OKC_WS4_F
      if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
#endif
    }
#if OKC_WS4_F
    exps(Sa);
    exps(Sb);
#else
    const float pbase[2] = {(wm[0] == -INFINITY ? 0.f : wm[0]) - WS_P_OFFSET,
                            (wm[1] == -INFINITY ? 0.f : wm[1]) - WS_P_OFFSET};
#if !OKC_ABL_NOEXP
    exps(Sa, pbase);
    exps(Sb, pbase);
#endif
#endif
    pstamp(u, 4);
    uint32_t pa[2][4], pb[2][4];
    pack(Sa, pa);
    pack(Sb, pb);
    if (pingpong) {
      if (hl == 0) asm volatile("bar.arrive 5, 256;" ::: "memory");
      else asm volatile("bar.arrive 4, 256;" ::: "memory");
    }
    pstamp(u, 5);
    if constexpr (more) wg_wait1();
    else wg_wait0();
    if (u > 0 && lane == 0) {
      mbar_arrive(vt_empty_bar(vbuf(t0 - 2)));
      mbar_arrive(vt_empty_bar(vbuf(t0 - 1)));
    }
    pstamp(u, 6);
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    if (resc) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          wo[4 * i + 2 * h] *= alpha[h];
          wo[4 * i + 2 * h + 1] *= alpha[h];
        }
    }
    const uint64_t va = static_cast<uint64_t>(vbuf(t0) * (C::VT_BUF >> 4));
    const uint64_t vb = static_cast<uint64_t>(vbuf(t1) * (C::VT_BUF >> 4));
    float (&pvd)[36] = PVF ? wt : wo;
    reg_fence(pvd);
    wg_fence();
    if constexpr (PVF) wgmma_e4m3_n72z(wt, pa[0], vd0 + va, 0);
    else wgmma_e4m3_n72(wo, pa[0], vd0 + va);
    wgmma_e4m3_n72(pvd, pa[1], vd1 + va);
    wgmma_e4m3_n72(pvd, pb[0], vd0 + vb);
    wgmma_e4m3_n72(pvd, pb[1], vd1 + vb);
    wg_commit();
    reg_fence(pvd);
    reg_fence(pa[0]);
    reg_fence(pa[1]);
    reg_fence(pb[0]);
    reg_fence(pb[1]);
    pstamp(u, 7);
    if constexpr (more) {
      const int n0 = t0 + 2, n1 = t0 + 3;
      wg_wait1();
      reg_fence(Na);
      reg_fence(Nb);
      pstamp(u, 8);
      if (lane == 0) {
        mbar_arrive(empty_bar(stg(n0)));
        if (n1 < ntiles) mbar_arrive(empty_bar(stg(n1)));
      }
      pstamp(u, 9);
    } else {
      wg_wait0();
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
    }
  };
  ws4s_t S0, S1, S2, S3;
  uint4 q1v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  if (C::QREG && n0) {
    q1v[0] = *reinterpret_cast<const uint4*>(qstage(hl * R * HD + ctid * 32));
    q1v[1] = *reinterpret_cast<const uint4*>(qstage(hl * R * HD + ctid * 32 + 16));
  }
  const int kb1 = n0 ? n0 >> 1 : npairs + 2;
  qk2(0, S0, S1);
  wg_wait0();
  reg_fence(S0);
  reg_fence(S1);
  if (lane == 0) {
    mbar_arrive(empty_bar(0));
    if (1 < ntiles) mbar_arrive(empty_bar(1));
  }
  using More = std::true_type;
  using Last = std::false_type;
  auto qsite = [&](int u) {
    if constexpr (SK) {
      if (__builtin_expect(u + 1 != kb1, 1)) return;
      if constexpr (C::QREG) {
        if (hl == 0) asm volatile("bar.sync 6, 128;" ::: "memory");
        else asm volatile("bar.sync 7, 128;" ::: "memory");
        uint4* qd = reinterpret_cast<uint4*>(q_s + hl * R * HD + ctid * 32);
        qd[0] = q1v[0];
        qd[1] = q1v[1];
        fence_proxy_async();
        if (hl == 0) asm volatile("bar.sync 6, 128;" ::: "memory");
        else asm volatile("bar.sync 7, 128;" ::: "memory");
      } else {
        qd0 += (2 * R * HD) >> 4;
        qd1 += (2 * R * HD) >> 4;
      }
    }
  };
  int u = 0, sw = SK && n0 ? kb1 : -8;
  for (;;) {
    for (; u + 2 < npairs && (!SK || u != sw); u += 2) {
      body(More{}, u, S0, S1, S2, S3);
      qsite(u + 1);
      body(More{}, u + 1, S2, S3, S0, S1);
    }
    if constexpr (!SK) break;
    if (u != sw) break;
    sw = -8;
#ifdef OKC_SK_SWTL
    if (dbg && ctid == 0 && hl == 0) dbg[25] = clock64();
#endif
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) {
      pv_fold(wo, wt);
#pragma unroll
      for (int i = 0; i < 36; ++i) wt[i] = 0.f;
    }
    const int pb0 = sgi[7] + hl * 8 + g;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pb = pb0 + (2 * mt + h) * Hq;
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], wo[32 + 2 * h]);
      const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, wo[32 + 2 * h], lane & ~3)) : 0.f;
      part_tt<PH>* dst = pto<PH>(p) + static_cast<size_t>(pb) * HD + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                           wo[8 * q + 4 + 2 * h + 1]), il);
    }
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = 0.f;
    reg_fence(wo);
    wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
    lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
    m_lo = sgi[0];
    m_hi = sgi[2];
    m_seq = sgi[3];
#ifdef OKC_SK_SWTL
    if (dbg && ctid == 0 && hl == 0) dbg[26] = clock64();
#endif
  }
  if (u + 1 < npairs) {
    body(More{}, u, S0, S1, S2, S3);
    body(Last{}, u + 1, S2, S3, S0, S1);
  } else {
    body(Last{}, u, S0, S1, S2, S3);
  }
  if (pingpong && hl == 0) asm volatile("bar.sync 4, 256;" ::: "memory");
  reg_fence(wo);
  if (dbg && ctid == 0 && hl == 0) dbg[5] = clock64();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float l = wo[32 + 2 * h];
    const size_t pb = part_base(2 * mt + h, hl);
    if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
    const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
    part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                         wo[8 * q + 4 + 2 * h + 1]), il);
  }
  if (dbg && ctid == 0 && hl == 0) dbg[6] = clock64();
#ifdef OKC_TL
  if (dbg && ctid == 0 && hl == 0) dbg[38] = gtimer();
#endif
  if (ctid < 32 && hl == 0) wsflush();
  WS_END();
  }
#endif
}
#undef WS_STAMP
#undef WS_END
#undef NS
#undef WS_PSTAMP
template <int G, int RPC, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine(const CParams p) {
  __shared__ float red[RPC][G][2 + HD];
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
  const int W = (2 * p.Hq + 2 * p.Hkv) * HD;
  uint2 graw = make_uint2(0, 0);
  if (ok && sg == 0)
    graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(bj) * W + (p.Hq + 2 * p.Hkv) * HD +
                                                hq * HD + dp * 4));
  pdl_wait();
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq;
  float M = -INFINITY, Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (ok) {
#pragma unroll 8
    for (int s = sg; s < p.np; s += G) M = fmaxf(M, ml[first + s * stride].x);
    if (M != -INFINITY) {
#pragma unroll 8
      for (int s = sg; s < p.np; s += G) {
        const size_t pi = first + s * stride;
        const float2 v2 = ml[pi];
        const float4 v = ld_part4(static_cast<const part_tt<H>*>(p.part_o) + pi * HD + 4 * dp);
        const float w = ex2(v2.x - M);
        const float wv = H ? w * v2.y : w;
        acc[0] = fmaf(v.x, wv, acc[0]);
        acc[1] = fmaf(v.y, wv, acc[1]);
        acc[2] = fmaf(v.z, wv, acc[2]);
        acc[3] = fmaf(v.w, wv, acc[3]);
        Ls = fmaf(v2.y, w, Ls);
      }
    }
  }
  if (G > 1) {
    if (dp == 0) {
      red[rl][sg][0] = M;
      red[rl][sg][1] = Ls;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[rl][sg][2 + dp * 4 + i] = acc[i];
    __syncthreads();
    float mf = -INFINITY;
#pragma unroll
    for (int s = 0; s < G; ++s) mf = fmaxf(mf, red[rl][s][0]);
    Ls = 0.f;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
    for (int s = 0; s < G; ++s) {
      const float ms = red[rl][s][0];
      const float w = ms == -INFINITY ? 0.f : ex2(ms - mf);
      Ls += red[rl][s][1] * w;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += red[rl][s][2 + dp * 4 + i] * w;
    }
  }
  const float scale = __ldg(p.v_scale) / Ls;
  float y[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = bf16_round(acc[i] * scale);
    ss = fmaf(y[i], y[i], ss);
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!ok || sg != 0) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
template <int G, int RPC, int NPT, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine2(const CParams p) {
  __shared__ float red[G > 1 ? RPC : 1][G][2 + HD];
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
  const int W = (2 * p.Hq + 2 * p.Hkv) * HD;
  uint2 graw = make_uint2(0, 0);
  if (ok && sg == 0)
    graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(bj) * W + (p.Hq + 2 * p.Hkv) * HD +
                                                hq * HD + dp * 4));
  const float vs = __ldg(p.v_scale);
  pdl_wait();
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq;
  float2 m2[NPT];
  float4 v[NPT];
#pragma unroll
  for (int k = 0; k < NPT; ++k) {
    const int s = sg + k * G;
    m2[k] = make_float2(-INFINITY, 0.f);
    v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (ok && s < p.np) {
      const size_t pi = first + s * stride;
      m2[k] = __ldcg(ml + pi);
      v[k] = ld_part4(static_cast<const part_tt<H>*>(p.part_o) + pi * HD + 4 * dp);
    }
  }
  float M = -INFINITY;
#pragma unroll
  for (int k = 0; k < NPT; ++k) M = fmaxf(M, m2[k].x);
  const float Mc = fmaxf(M, -1e30f);
  float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < NPT; ++k) {
    const float w = ex2(m2[k].x - Mc);
    const float wv = H ? w * m2[k].y : w;
    acc[0] = fmaf(v[k].x, wv, acc[0]);
    acc[1] = fmaf(v[k].y, wv, acc[1]);
    acc[2] = fmaf(v[k].z, wv, acc[2]);
    acc[3] = fmaf(v[k].w, wv, acc[3]);
    Ls = fmaf(m2[k].y, w, Ls);
  }
  if (G > 1) {
    float* rd = red[G > 1 ? rl : 0][sg];
    if (dp == 0) {
      rd[0] = M;
      rd[1] = Ls;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
    __syncthreads();
    if (sg == 0) {
      float mf = -INFINITY;
#pragma unroll
      for (int q = 0; q < G; ++q) mf = fmaxf(mf, red[rl][q][0]);
      mf = fmaxf(mf, -1e30f);
      Ls = 0.f;
      acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const float w = ex2(red[rl][q][0] - mf);
        Ls = fmaf(red[rl][q][1], w, Ls);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(red[rl][q][2 + dp * 4 + i], w, acc[i]);
      }
    }
  }
  const float scale = vs / Ls;
  float y[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = bf16_round(acc[i] * scale);
    ss = fmaf(y[i], y[i], ss);
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!ok || sg != 0) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
#ifndef OKC_COMBINE_ONE
#define OKC_COMBINE_ONE 1
#endif
#ifndef OKC_COMBINE_ONE_WIDE
#define OKC_COMBINE_ONE_WIDE 0
#endif
#ifndef OKC_COMBINE_SHF
#define OKC_COMBINE_SHF 4
#endif
#ifndef OKC_CMB_CAPS
#define OKC_CMB_CAPS 0
#endif
template <int G, int RPC, int NPT, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine3(const CParams p) {
  constexpr bool ONE = OKC_COMBINE_ONE && RPC >= 4 &&
                       (NPT <= 8 || (OKC_COMBINE_ONE_WIDE && NPT <= 16) || ((OKC_COMBINE_SHF & 2) && G == 2 && NPT == 17));
#if OKC_COMBINE_SHF & 1
  __shared__ float red[2][G > 2 ? RPC : 1][G > 2 ? G / 2 : 1][2 + HD];
#else
  __shared__ float red[G > 1 ? RPC : 1][G][2 + HD];
#endif
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
#ifdef OKC_ABL_CMBL
  const int bj = row >> OKC_ABL_CMBQS, hq = row & ((1 << OKC_ABL_CMBQS) - 1), b = OKC_ABL_CMBL == 8 ? bj >> 3 : bj, j = OKC_ABL_CMBL == 8 ? bj & 7 : 0;
#else
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
#endif
  const int W = (2 * p.Hq + 2 * p.Hkv) * HD;
  uint2 graw = make_uint2(0, 0);
  if (ok && sg == 0)
    graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(bj) * W + (p.Hq + 2 * p.Hkv) * HD +
                                                hq * HD + dp * 4));
  const float vs = __ldg(p.v_scale);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq + static_cast<size_t>(sg) * stride;
  const float2* mlp = reinterpret_cast<const float2*>(p.part_ml) + first;
  const part_tt<H>* op = static_cast<const part_tt<H>*>(p.part_o) + first * HD + 4 * dp;
  const int nmine = ok ? (p.np - sg + G - 1) / G : 0;
#ifdef OKC_TL
  unsigned long long* const dbg = p.dbg && t == 0 ? p.dbg + 4 * blockIdx.x : nullptr;
  unsigned long long* const dbg2 = dbg ? p.dbg + 5 * 32768 + 2 * blockIdx.x : nullptr;
  if (dbg) dbg[0] = gtimer();
  if (dbg) {
    unsigned smid_;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    p.dbg[4 * 32768 + blockIdx.x] = smid_;
  }
#endif
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
#ifdef OKC_TL
      if (dbg) dbg[3] = gtimer();
#endif
      pdl_wait();
#ifdef OKC_TL
      if (dbg) dbg[1] = gtimer();
#endif
    }
#ifndef OKC_ABL_CMB1
#define OKC_ABL_CMB1 0
#endif
    const int nload = pass == 1 && (!OKC_ABL_CMB1 || b == 0) ? nmine : 0;
    float2 m2[NPT];
    float4 v[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
      m2[k] = make_float2(-INFINITY, 0.f);
      v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (k < nload) {
        m2[k] = __ldcg(mlp + k * G * stride);
        v[k] = ld_part4(op + k * G * stride * HD);
      }
    }
    float M = -INFINITY;
    if (ONE) {
      int lim = p.rows;
#pragma unroll
      for (int k = 0; k < NPT; ++k) lim = max(lim, min(__float_as_int(v[k].x), -1));
      M = lim == p.rows ? -INFINITY : 0.f;
    }
#pragma unroll
    for (int k = 0; k < NPT; ++k) M = fmaxf(M, m2[k].x);
    const float Mc = fmaxf(M, -1e30f);
    float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
      const float w = ex2(m2[k].x - Mc);
      const float wv = H ? w * m2[k].y : w;
      acc[0] = fmaf(v[k].x, wv, acc[0]);
      acc[1] = fmaf(v[k].y, wv, acc[1]);
      acc[2] = fmaf(v[k].z, wv, acc[2]);
      acc[3] = fmaf(v[k].w, wv, acc[3]);
      Ls = fmaf(m2[k].y, w, Ls);
    }
#ifdef OKC_TL
    if (pass == 1 && dbg2) dbg2[0] = gtimer_after(__float_as_uint(Ls) ^ __float_as_uint(acc[0]) ^ __float_as_uint(acc[3]));
#endif
#if OKC_COMBINE_SHF & 1
    if (G > 1) {
      const float Mo = __shfl_xor_sync(0xffffffffu, M, 16);
      const float Mp = fmaxf(M, Mo), Mpc = fmaxf(Mp, -1e30f);
      const float ws = ex2(M - Mpc), wo = ex2(Mo - Mpc);
      Ls = fmaf(__shfl_xor_sync(0xffffffffu, Ls, 16), wo, Ls * ws);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = fmaf(__shfl_xor_sync(0xffffffffu, acc[i], 16), wo, acc[i] * ws);
      M = Mp;
      if (G > 2) {
        float (*rr)[2 + HD] = red[pass][G > 2 ? rl : 0];
        if (!(sg & 1)) {
          if (dp == 0) {
            rr[sg >> 1][0] = M;
            rr[sg >> 1][1] = Ls;
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) rr[sg >> 1][2 + dp * 4 + i] = acc[i];
        }
        __syncthreads();
        if (sg == 0) {
          float mf = -INFINITY;
#pragma unroll
          for (int q = 0; q < G / 2; ++q) mf = fmaxf(mf, rr[q][0]);
          mf = fmaxf(mf, -1e30f);
          Ls = 0.f;
          acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
          for (int q = 0; q < G / 2; ++q) {
            const float w = ex2(rr[q][0] - mf);
            Ls = fmaf(rr[q][1], w, Ls);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(rr[q][2 + dp * 4 + i], w, acc[i]);
          }
        }
      }
    }
#else
    if (G == 2 && (OKC_COMBINE_SHF & 4)) {
      const float Mo = __shfl_xor_sync(0xffffffffu, M, 16);
      const float Mp = fmaxf(fmaxf(M, Mo), -1e30f);
      const float ws = ex2(M - Mp), wo = ex2(Mo - Mp);
      Ls = fmaf(__shfl_xor_sync(0xffffffffu, Ls, 16), wo, Ls * ws);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = fmaf(__shfl_xor_sync(0xffffffffu, acc[i], 16), wo, acc[i] * ws);
    } else if (G > 1) {
      float* rd = red[G > 1 ? rl : 0][sg];
      if (pass == 1) __syncthreads();
      if (dp == 0) {
        rd[0] = M;
        rd[1] = Ls;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
      __syncthreads();
      if (sg == 0) {
        float mf = -INFINITY;
#pragma unroll
        for (int q = 0; q < G; ++q) mf = fmaxf(mf, red[rl][q][0]);
        mf = fmaxf(mf, -1e30f);
        Ls = 0.f;
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
        for (int q = 0; q < G; ++q) {
          const float w = ex2(red[rl][q][0] - mf);
          Ls = fmaf(red[rl][q][1], w, Ls);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i] = fmaf(red[rl][q][2 + dp * 4 + i], w, acc[i]);
        }
      }
    }
#endif
#ifdef OKC_TL
    if (pass == 1 && dbg2) dbg2[1] = gtimer_after(__float_as_uint(Ls) ^ __float_as_uint(acc[0]));
#endif
    const float scale = vs * rcp_approx(Ls);
    float y[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = bf16_round(acc[i] * scale);
      ss = fmaf(y[i], y[i], ss);
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
    __nv_bfloat16 ob[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
    if (pass == 1 && ok && sg == 0)
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
  }
#ifdef OKC_TL
  if (dbg) dbg[2] = gtimer();
#endif
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_k(bool pdl, void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
template <int L, int STAGES, bool PS1, int TG = 1, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          int ST = 1, bool CY = false>
int main_per_sm() {
  constexpr int smem = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  auto kern = attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY>;
  static int per_sm = -1;
  if (per_sm < 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH,
                                                                 smem));
  }
  return per_sm;
}
template <int L, int STAGES, bool PS1, int TG, int MAXR, bool MINI, bool HS, bool SA, int ST, bool CY, bool PIL, bool FRM>
int main_resident() {
  constexpr int smem = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  static int resident = -1;
  if (resident < 0) {
    auto kern = attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, PIL, FRM>;
    int dev = 0, sms = 0, per_sm = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH,
                                                                 smem));
    resident = per_sm * sms;
  }
  return resident;
}
template <int L, int STAGES, bool PS1, int TG = 1, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          int ST = 1, bool CY = false, bool FRA = false>
bool launch_main(Params p, int B) {
  constexpr int smem = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  static int resident = -1, sms = 0;
  if (resident < 0) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    resident = main_per_sm<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY>() * sms;
  }
  const dim3 grid(p.nsplit, B, HS ? p.Hkv : p.Hkv / 2), block(MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH);
  const int ctas = static_cast<int>(grid.x * grid.y * grid.z);
  constexpr bool PILK = OKC_PRO_ILP && L != 1 && TG == 1;
  const bool pil = PILK && ctas <= sms;
  if constexpr (FRA) {
    if (p.fr_nc) {
      Params q = p;
      q.cnt = nullptr;
      if constexpr (PILK) {
        if (pil) {
          if (ctas <= main_resident<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY, true, true>() || p.fr_last) {
            launch_k(false, attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, true, true>, grid, block,
                     smem, q);
            return true;
          }
        }
      }
      if (!pil && (ctas <= main_resident<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY, false, true>() || p.fr_last)) {
        launch_k(false, attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, false, true>, grid, block,
                 smem, q);
        return true;
      }
    }
  }
  TORCH_CHECK(!(FRA && p.fr_nc && OKC_F16R == 2 && L != 1 && PS1 && ST == 1), "FR's fallback on an FP16-partial build");
  p.fr_nc = 0;
#if OKC_BULKPART
  const bool fused = false;
#else
  const bool fused = !HS && p.cnt && p.nsplit * B * (p.Hkv / 2) <= resident;
#endif
  if (!fused) p.cnt = nullptr;
  if constexpr (PILK) {
    if (pil) {
      main_resident<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY, true, false>();
      launch_k(false, attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, true>, grid, block, smem, p);
      return fused;
    }
  }
  launch_k(false, attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY>, grid, block, smem, p);
  return fused;
}
constexpr int CL_DSMEM = (MainCfg<1, 3, 2>::SMEM + 127) / 128 * 128 + CL_SMEM + SMEM_ALIGN;
static_assert(MainCfg<1, 3, 2>::SMEM == MainCfg<1, 3, 2, 1, true>::SMEM, "the head split's shared memory");
template <bool HS>
cudaLaunchConfig_t cl_config(const Params& p, int B, cudaLaunchAttribute* attr) {
  auto kern = attn_main<1, 3, true, 2, 255, false, HS, false, true>;
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, CL_DSMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit, B, HS ? p.Hkv : p.Hkv / 2);
  cfg.blockDim = dim3(MainCfg<1, 3, 2, 1, HS>::NTH);
  cfg.dynamicSmemBytes = CL_DSMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.nsplit;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}
template <bool HS>
void launch_main_cl(Params p, int B) {
  p.cnt = nullptr;
  p.fr_nc = 0;
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = cl_config<HS>(p, B, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_main<1, 3, true, 2, 255, false, HS, false, true>, p));
}
#ifndef OKC_WS_STAGES
#define OKC_WS_STAGES 8
#endif
constexpr int WS_STAGES = OKC_WS_STAGES;
bool ws_supported() {
  static int ok = -1;
  if (ok < 0) {
    int dev = 0, major = 0, minor = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    ok = major == 9 && minor == 0;
  }
  return ok;
}
template <bool SK, int NC>
int ws_per_sm_k() {
  using C = WsCfg<WS_STAGES, SK, NC>;
  constexpr int smem = C::SMEM + SMEM_ALIGN;
  static int per_sm = -1;
  if (per_sm < 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_verify_ws<WS_STAGES, SK, NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, attn_verify_ws<WS_STAGES, SK, NC>, C::NTH, smem));
  }
  return per_sm;
}
int ws_per_sm(int64_t variant) {
  return (variant & 65536) ? min(ws_per_sm_k<false, 4>(), ws_per_sm_k<true, 4>())
                           : min(ws_per_sm_k<false, 2>(), ws_per_sm_k<true, 2>());
}
}
int64_t attn_per_sm(int64_t L, int64_t page_size, int64_t variant) {
  if (page_size != 1) return L == 1 ? main_per_sm<1, 4, false>() : main_per_sm<8, 4, false>();
  if (L == 8 && page_size == 1 && ws_supported() && (variant & 64)) return ws_per_sm(variant);
  if (L == 1 && (variant & 262144)) return main_per_sm<1, 3, true, 1, 255, false, false, true>();
  return L == 1 ? main_per_sm<1, 3, true>() : main_per_sm<8, 3, true>();
}
int64_t attn_part_half(int64_t L, int64_t page_size, int64_t variant, int64_t fr_nc, int64_t nsplit) {
  if (!OKC_F16R || L != 8 || page_size != 1) return 0;
  if (ws_supported() && (variant & 64)) return 1;
  if ((variant & 524288) && ws_supported()) return OKC_F16R == 2;
  if (variant & 16) return 1;
  if (OKC_F16R == 1) return 0;
  if (variant & 268435456) return (variant & 8192) ? 1 : 0;
  if (((variant >> 1) & 3) || (variant & (8192 | 536870912))) return 1;
  return fr_nc && nsplit <= FR_MAXSPLIT ? 0 : 1;
}
int64_t attn_max_clusters(int64_t nsplit) {
  if (!ws_supported() || nsplit < 1 || nsplit > 16) return 0;
  Params p{};
  p.nsplit = nsplit;
  p.rnp = static_cast<unsigned>((1ull << 32) / static_cast<unsigned>(nsplit) + 1);
  p.Hkv = 2;
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = cl_config<false>(p, 1, attr);
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, attn_main<1, 3, true, 2, 255, false, false, false, true>, &cfg));
  return n;
}
#ifndef OKC_VT_SCH
#define OKC_VT_SCH 1
#endif
#ifndef OKC_VT_O16
#define OKC_VT_O16 1
#endif
#ifndef OKC_VT_O8
#define OKC_VT_O8 0
#endif
constexpr int VT_BLK = 1120, VT_OB = OKC_VT_O8 ? 256 : OKC_VT_O16 ? 512 : 1024, VT_TX = VT_OB + 32;
#ifndef OKC_VT_LATEARM
#define OKC_VT_LATEARM 0
#endif
#ifndef OKC_VT_MBM
#define OKC_VT_MBM 0
#endif
constexpr float VT_MINIT = -1.0e30f;
struct VtParams {
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const float* inv_freq;
  __nv_bfloat16* out;
  float c2;
  int sg;
#ifdef OKC_TL
  unsigned long long* dbg;
#endif
};
struct VtSmem {
  uint8_t kt[128 * 128];
  uint8_t vt[128 * 128];
  uint8_t pt[64 * 128];
  uint8_t mrb[16 * VT_BLK];
  float2 tab[256];
  float kdec[8 * 65];
  float qdec[4 * 65];
  float vdec[8 * 64];
  float pp[4 * 8];
  uint8_t qs[64 * 160];
  alignas(16) uint32_t nks[128 * 8];
  alignas(8) unsigned long long mb;
#if OKC_VT_O8
  float lrow[64];
#endif
#if OKC_VT_MBM
  alignas(8) unsigned long long mbm;
#endif
#if OKC_VT_NK1
  alignas(8) float nko[4 * 32 * 2];
  float nkm[4 * 2];
#endif
#if OKC_VT_WSM
  alignas(16) float wts[4 * 16];
#endif
};
__device__ __forceinline__ void vt_cp4(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void vt_cp8(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ uint32_t vt_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ uint32_t vt_e4m3x2h(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
__device__ __forceinline__ float2 vt_f2(uint32_t e2) {
  const uint32_t h = f16x2_e4m3x2(e2);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ uint32_t vt_ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t vt_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ __half2 vt_h(uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t vt_u(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ void vt_qk0(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void vt_qk1(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#ifndef OKC_VT_SPEC
#define OKC_VT_SPEC 0
#endif
#ifndef OKC_ABL_VT
#define OKC_ABL_VT 0
#endif
#ifndef OKC_ABL_LSUM
#define OKC_ABL_LSUM 0
#endif
#ifndef OKC_ABL_VTHALF
#define OKC_ABL_VTHALF 0
#endif
#if OKC_ABL_VTHALF && (!OKC_VT_O16 || OKC_VT_O16W || OKC_VT_ROT || OKC_VT_MBM)
#error "OKC_ABL_VTHALF: the plain OKC_VT_O16 push only"
#endif
#ifndef OKC_VT_WSM
#define OKC_VT_WSM 0
#endif
#if OKC_VT_WSM && (!OKC_VT_O16 || OKC_VT_O8)
#error "OKC_VT_WSM: the OKC_VT_O16 merge only"
#endif
#ifndef OKC_VT_LS16
#define OKC_VT_LS16 2
#endif
#ifndef OKC_VT_EARLYP
#define OKC_VT_EARLYP 1
#endif
#ifndef OKC_VT_NK1
#define OKC_VT_NK1 0
#endif
#ifndef OKC_VT_O16W
#define OKC_VT_O16W 0
#endif
#ifndef OKC_VT_OPRE
#define OKC_VT_OPRE 0
#endif
#ifndef OKC_VT_ROT
#define OKC_VT_ROT 0
#endif
#ifndef OKC_VT_BULK
#define OKC_VT_BULK 0
#endif
static_assert(!(OKC_VT_BULK && OKC_VT_O16), "OKC_VT_BULK stages FP32 rows: build it with OKC_VT_O16 0");
#ifndef OKC_VT_PV4
#define OKC_VT_PV4 1
#endif
#ifndef OKC_VT_F32
#define OKC_VT_F32 0
#endif
__device__ __forceinline__ void vt_qk_f32(float (&d)[64], const uint32_t (&a)[4], uint64_t b, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(acc));
}
__global__ void __launch_bounds__(256, 1) attn_vt_kernel(const VtParams p) {
#if OKC_WGMMA
  extern __shared__ uint8_t smem_raw[];
  uint8_t* const raw = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
  VtSmem& sm = *reinterpret_cast<VtSmem*>(raw);
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(raw));
  const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, w = (tid >> 5) & 3, g = lane >> 2, t = lane & 3;
  const int hk = blockIdx.x >> 4, rank = blockIdx.x & 15, otok = rank >> 1, oh0 = 8 * hk + 4 * (rank & 1);
  constexpr int W = 36 * 64;
#ifdef OKC_TL
  unsigned long long* const dbg = p.dbg ? p.dbg + DBG_STRIDE * blockIdx.x : nullptr;
  if (dbg && tid == 0) {
    dbg[0] = clock64();
    dbg[7] = gtimer();
  }
#define VT_GT(k, cond)                     \
  do {                                     \
    if (dbg && (cond)) dbg[k] = gtimer();  \
  } while (0)
#else
#define VT_GT(k, cond) \
  do {                 \
  } while (0)
#endif
#if OKC_VT_SPEC
  const int seq_top = ld4_now(p.seq_lens);
  int gr[4];
  {
    const int gp0 = min(p.sg, max(0, p.sg - 2047) + rank * 128);
#pragma unroll
#if OKC_VT_HALF
    for (int k = 0; k < 2; ++k) gr[k] = ld4_now(p.page_table + min(gp0 + (tid >> 2) + 64 * k, p.sg + 7));
#else
    for (int k = 0; k < 4; ++k) gr[k] = ld4_now(p.page_table + min(gp0 + (tid >> 3) + 32 * k, p.sg + 7));
#endif
  }
#endif
  const uint32_t s_kt = sb + __builtin_offsetof(VtSmem, kt), s_vt = sb + __builtin_offsetof(VtSmem, vt), s_pt = sb + __builtin_offsetof(VtSmem, pt);
  const uint32_t s_mrb = sb + __builtin_offsetof(VtSmem, mrb), s_mb = sb + __builtin_offsetof(VtSmem, mb);
#if OKC_VT_MBM
  const uint32_t s_mbm = sb + __builtin_offsetof(VtSmem, mbm);
#else
  const uint32_t s_mbm = s_mb;
#endif
  uint8_t* const mrb = sm.mrb;
  __nv_bfloat162 gate = __float2bfloat162_rn(0.f);
  auto new_keys = [&](float& nm, float& nl, float& no0, float& no1) {
    const int j = lane & 7, dq = 16 * (lane >> 3);
    float d = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) d += sm.qdec[w * 65 + dq + i] * sm.kdec[j * 65 + dq + i];
    d += __shfl_xor_sync(0xffffffffu, d, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 16);
    const float sj = j <= otok ? p.c2 * d : VT_MINIT;
    float mx = sj;
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float pj = j <= otok ? ex2(sj - mx) : 0.f;
    float sl = pj;
    sl += __shfl_xor_sync(0xffffffffu, sl, 1);
    sl += __shfl_xor_sync(0xffffffffu, sl, 2);
    sl += __shfl_xor_sync(0xffffffffu, sl, 4);
    nm = mx;
    nl = sl;
    if (lane < 8) sm.pp[w * 8 + lane] = pj;
    __syncwarp();
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float q2 = sm.pp[w * 8 + jj];
      const float2 v = *reinterpret_cast<const float2*>(sm.vdec + jj * 64 + 2 * lane);
      no0 += q2 * v.x;
      no1 += q2 * v.y;
    }
  };
  if (wg == 1) {
    const uint32_t d = sb + __builtin_offsetof(VtSmem, nks) + (tid & 127) * 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = w + 4 * i;
      vt_cp4(d + 4 * i, p.qkv + static_cast<size_t>(j) * W + (16 + hk) * 64 + 2 * lane);
      vt_cp4(d + 8 + 4 * i, p.qkv + static_cast<size_t>(j) * W + (18 + hk) * 64 + 2 * lane);
    }
    vt_cp4(d + 16, p.qkv + static_cast<size_t>(otok) * W + (oh0 + w) * 64 + 2 * lane);
    vt_cp8(d + 24, p.cache_loc + otok);
    cp_commit();
  }
  auto arm = [&]() {
    if (tid == 0) {
      mbar_init(s_mb, 1);
#if OKC_VT_MBM
      mbar_init(s_mbm, 1);
      fence_mbar_init_cluster();
      mbar_arrive_tx(s_mb, 16 * VT_OB);
      mbar_arrive_tx(s_mbm, 16 * (VT_TX - VT_OB));
#else
      fence_mbar_init_cluster();
      mbar_arrive_tx(s_mb, 16 * (VT_TX - (OKC_ABL_VTHALF ? VT_OB / 2 : 0)));
#endif
    }
    cluster_arrive_relaxed();
  };
#if !OKC_VT_LATEARM
  arm();
#endif
#if OKC_VT_SPEC
  const int seq = seq_top;
#else
  const int seq = p.seq_lens[0];
#endif
  const int lo = max(0, seq - 2047), p0 = min(seq, lo + rank * 128), p1 = min(seq, p0 + 128);
  const bool some = p1 > p0;
  VT_GT(24, tid == 0 && seq >= 0);
  const float ifr = __ldg(p.inv_freq + lane);
  {
#if OKC_VT_HALF
    constexpr int GNR = 2, GRS = 64;
    const int gch = hk * 4 + (tid & 3), grs = tid >> 2;
#else
    constexpr int GNR = 4, GRS = 32;
    const int gch = tid & 7, grs = tid >> 3;
#endif
    int rws[GNR];
#pragma unroll
    for (int k = 0; k < GNR; ++k) {
      const int pos = p0 + grs + GRS * k;
#if OKC_VT_SPEC
      rws[k] = pos < p1 ? (seq == p.sg ? gr[k] : p.page_table[pos]) : -1;
#else
      rws[k] = pos < p1 ? p.page_table[pos] : -1;
#endif
    }
    if (wg == 0) {
      const int qrow = tid >> 1, qh = tid & 1;
      const uint8_t* qsrc = reinterpret_cast<const uint8_t*>(p.qkv) + 2 * (static_cast<size_t>(qrow >> 3) * W + (8 * hk + (qrow & 7)) * 64) + 64 * qh;
#pragma unroll
      for (int c = 0; c < 4; ++c) cp_async16s(sb + __builtin_offsetof(VtSmem, qs) + qrow * 160 + 64 * qh + 16 * c, qsrc + 16 * c);
      cp_commit();
      gate = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + static_cast<size_t>(otok) * W + (20 + oh0 + w) * 64 + 2 * lane);
    }
#pragma unroll
    for (int k = 0; k < GNR; ++k) {
      const int gi = grs + GRS * k, off = gi * 128 + ((gch ^ (gi & 7)) << 4);
      if (OKC_ABL_VT == 2) continue;
      if (rws[k] >= 0) {
        cp_async16s(s_kt + off, p.k_cache + static_cast<size_t>(rws[k]) * 128 + gch * 16);
        cp_async16s(s_vt + off, p.v_cache + static_cast<size_t>(rws[k]) * 128 + gch * 16);
      } else {
        *reinterpret_cast<uint4*>(sm.kt + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm.vt + off) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_commit();
  }
#if OKC_VT_LATEARM
  arm();
#endif
  {
    float sn, cs;
    sincosf(static_cast<float>(seq + (tid >> 5)) * ifr, &sn, &cs);
    sm.tab[tid] = make_float2(cs, sn);
  }
  cp_wait<1>();
  __syncthreads();
  VT_GT(25, tid == 0);
  uint32_t qf[2][4];
  if (wg == 0) {
    float x[2][16];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int tok = 2 * w + e;
      float ss = 0.f;
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const uint2 raw2 = *reinterpret_cast<const uint2*>(sm.qs + (8 * tok + g) * 160 + 32 * c4 + 8 * t);
        x[e][4 * c4 + 0] = bf16lo(raw2.x); x[e][4 * c4 + 1] = bf16hi(raw2.x);
        x[e][4 * c4 + 2] = bf16lo(raw2.y); x[e][4 * c4 + 3] = bf16hi(raw2.y);
#pragma unroll
        for (int i = 0; i < 4; ++i) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4)
#pragma unroll
        for (int i2 = 0; i2 < 2; ++i2) {
          const float2 a = sm.tab[tok * 32 + 8 * c4 + 2 * t + i2];
#if OKC_PRO_O66
          const float ev = bf16_round(x[e][4 * c4 + 2 * i2] * rn), od = bf16_round(x[e][4 * c4 + 2 * i2 + 1] * rn);
          x[e][4 * c4 + 2 * i2] = bf16_round(ev * a.x - od * a.y);
          x[e][4 * c4 + 2 * i2 + 1] = bf16_round(ev * a.y + od * a.x);
#else
          const float ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
          x[e][4 * c4 + 2 * i2] = ev * a.x - od * a.y;
          x[e][4 * c4 + 2 * i2 + 1] = ev * a.y + od * a.x;
#endif
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int c4 = 2 * ks + hi;
          qf[ks][e + 2 * hi] = vt_e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (vt_e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
        }
  } else {
    const uint32_t* s = &sm.nks[(tid & 127) * 8];
    const int64_t crow = *reinterpret_cast<const int64_t*>(s + 6);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = w + 4 * i;
      const float kx = bf16lo(s[i]), ky = bf16hi(s[i]);
      float ks = kx * kx + ky * ky;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o);
      const float rn = rsqrtf(ks * (1.f / 64.f) + RMS_EPS);
      const float2 a = sm.tab[j * 32 + lane];
#if OKC_PRO_O66
      const float kxn = bf16_round(kx * rn), kyn = bf16_round(ky * rn);
      const uint32_t k8 = vt_e4m3x2(bf16_round(kxn * a.x - kyn * a.y), bf16_round(kxn * a.y + kyn * a.x));
#else
      const uint32_t k8 = vt_e4m3x2((kx * a.x - ky * a.y) * rn, (kx * a.y + ky * a.x) * rn);
#endif
      const uint32_t v8 = vt_e4m3x2(bf16lo(s[2 + i]), bf16hi(s[2 + i]));
      if (j == otok && !(rank & 1)) {
        *reinterpret_cast<uint16_t*>(p.k_cache + crow * 128 + hk * 64 + 2 * lane) = static_cast<uint16_t>(k8);
        *reinterpret_cast<uint16_t*>(p.v_cache + crow * 128 + hk * 64 + 2 * lane) = static_cast<uint16_t>(v8);
      }
      const float2 kd = vt_f2(k8), vd = vt_f2(v8);
      sm.kdec[j * 65 + 2 * lane] = kd.x;
      sm.kdec[j * 65 + 2 * lane + 1] = kd.y;
      *reinterpret_cast<float2*>(sm.vdec + j * 64 + 2 * lane) = vd;
    }
    const float qx = bf16lo(s[4]), qy = bf16hi(s[4]);
    float qs2 = qx * qx + qy * qy;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs2 += __shfl_xor_sync(0xffffffffu, qs2, o);
    const float rn = rsqrtf(qs2 * (1.f / 64.f) + RMS_EPS);
    const float2 a = sm.tab[otok * 32 + lane];
#if OKC_PRO_O66
    const float qxn = bf16_round(qx * rn), qyn = bf16_round(qy * rn);
    const float2 qd = vt_f2(vt_e4m3x2(bf16_round(qxn * a.x - qyn * a.y), bf16_round(qxn * a.y + qyn * a.x)));
#else
    const float2 qd = vt_f2(vt_e4m3x2((qx * a.x - qy * a.y) * rn, (qx * a.y + qy * a.x) * rn));
#endif
    sm.qdec[w * 65 + 2 * lane] = qd.x;
    sm.qdec[w * 65 + 2 * lane + 1] = qd.y;
#if OKC_VT_NK1
    asm volatile("bar.sync 2, 128;" ::: "memory");
    float nm, nl, no0 = 0.f, no1 = 0.f;
    new_keys(nm, nl, no0, no1);
    *reinterpret_cast<float2*>(sm.nko + (w * 32 + lane) * 2) = make_float2(no0, no1);
    if (lane == 0) *reinterpret_cast<float2*>(sm.nkm + 2 * w) = make_float2(nm, nl);
#endif
  }
  VT_GT(21, tid == 0);
  VT_GT(19, tid == 128);
  cp_wait<0>();
  VT_GT(22, tid == 0);
  fence_proxy_async();
  __syncthreads();
  VT_GT(23, tid == 0);
  cluster_wait();
  VT_GT(26, tid == 0);
  if constexpr (OKC_ABL_VT == 1) {
    if (wg == 0) {
      const float2 gf = __bfloat1622float2(gate);
      *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(otok) * (16 * 64) + (oh0 + w) * 64 + 2 * lane) =
          __floats2bfloat162_rn(gf.x + sm.qdec[w * 65 + 2 * lane], gf.y + __uint_as_float(qf[0][0]));
    }
    return;
  }
  if (wg == 0) {
    float mref[2] = {VT_MINIT, VT_MINIT};
    float la = 0.f, lb = 0.f;
    if (some) {
#if OKC_VT_F32
      float sf[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) sf[i] = 0.f;
      const uint32_t kb = s_kt + 64 * hk;
      wg_fence();
      vt_qk_f32(sf, qf[0], wg_desc(kb, 16, 1024, 1), 0);
      vt_qk_f32(sf, qf[1], wg_desc(kb + 32, 16, 1024, 1), 1);
      wg_commit();
      wg_wait0();
      const int low_a = seq + 2 * w - 2047, low_b = low_a + 1;
      if (p0 < low_b) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = p0 + 2 * t + e;
          if (pos < low_a) sf[e] = -INFINITY;
          if (pos < low_b) sf[2 + e] = -INFINITY;
        }
      }
      if (p0 + 128 > p1) {
#pragma unroll
        for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            if (p0 + 8 * j8 + 2 * t + e >= p1) {
              sf[4 * j8 + e] = -INFINITY;
              sf[4 * j8 + 2 + e] = -INFINITY;
            }
          }
      }
      float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          mxa = fmaxf(mxa, sf[4 * j8 + e]);
          mxb = fmaxf(mxb, sf[4 * j8 + 2 + e]);
        }
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
      mxa *= p.c2;
      mxb *= p.c2;
      if (mxa > -1.0e29f) mref[0] = mxa - 8.f;
      if (mxb > -1.0e29f) mref[1] = mxb - 8.f;
      const float ba = mref[0] > -1.0e29f ? mref[0] : 0.f, bb = mref[1] > -1.0e29f ? mref[1] : 0.f;
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#if OKC_PEX
          const bool fp = (2 * j8 + e) % OKC_PEX == OKC_PEX - 1;
          const float xa = fmaf(sf[4 * j8 + e], p.c2, -ba), xb = fmaf(sf[4 * j8 + 2 + e], p.c2, -bb);
          sf[4 * j8 + e] = fp ? ex2p(xa) : ex2(xa);
          sf[4 * j8 + 2 + e] = fp ? ex2p(xb) : ex2(xb);
#else
          sf[4 * j8 + e] = ex2(fmaf(sf[4 * j8 + e], p.c2, -ba));
          sf[4 * j8 + 2 + e] = ex2(fmaf(sf[4 * j8 + 2 + e], p.c2, -bb));
#endif
          la += sf[4 * j8 + e];
          lb += sf[4 * j8 + 2 + e];
        }
      const int ra = 16 * w + g, rb = ra + 8;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const float* s0 = sf + 8 * jj;
        const uint32_t wa = e4m3x4(s0[0], s0[1], s0[4], s0[5]), wb = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        *reinterpret_cast<uint32_t*>(sm.pt + ra * 128 + ((jj ^ (ra & 7)) << 4) + 4 * t) = wa;
        *reinterpret_cast<uint32_t*>(sm.pt + rb * 128 + ((jj ^ (rb & 7)) << 4) + 4 * t) = wb;
      }
#else
      uint32_t sc[32];
      const uint32_t kb = s_kt + 64 * hk;
      wg_fence();
      vt_qk0(sc, qf[0], wg_desc(kb, 16, 1024, 1));
      vt_qk1(sc, qf[1], wg_desc(kb + 32, 16, 1024, 1));
      wg_commit();
      wg_wait0();
      VT_GT(27, tid == 0);
      const int low_a = seq + 2 * w - 2047, low_b = low_a + 1;
      if (p0 < low_b) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = p0 + 2 * t + e;
          const uint32_t keep = e ? 0x0000ffffu : 0xffff0000u, neg = e ? 0xfc000000u : 0x0000fc00u;
          if (pos < low_a) sc[0] = (sc[0] & keep) | neg;
          if (pos < low_b) sc[1] = (sc[1] & keep) | neg;
        }
      }
      if (p0 + 128 > p1) {
#pragma unroll
        for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t keep = e ? 0x0000ffffu : 0xffff0000u, neg = e ? 0xfc000000u : 0x0000fc00u;
            if (p0 + 8 * j8 + 2 * t + e >= p1) {
              sc[2 * j8] = (sc[2 * j8] & keep) | neg;
              sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
            }
          }
      }
      __half2 ma = vt_h(sc[0]), mb2 = vt_h(sc[1]);
#pragma unroll
      for (int j8 = 1; j8 < 16; ++j8) {
        ma = __hmax2(ma, vt_h(sc[2 * j8]));
        mb2 = __hmax2(mb2, vt_h(sc[2 * j8 + 1]));
      }
      float mxa = fmaxf(__low2float(ma), __high2float(ma)), mxb = fmaxf(__low2float(mb2), __high2float(mb2));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
      mxa *= p.c2;
      mxb *= p.c2;
      if (mxa > -1.0e29f) mref[0] = ceilf(mxa * 8.f) * 0.125f - 8.f;
      if (mxb > -1.0e29f) mref[1] = ceilf(mxb * 8.f) * 0.125f - 8.f;
#if OKC_VT_SCH
      const __half2 c8h = __float2half2_rn(8.f * p.c2), lo2 = __float2half2_rn(1024.f);
      constexpr bool VG = OKC_F16_GUARD == 1;
      bool bigl = false;
      const __half2 ba = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * (VG ? f16_mo(mref[0], bigl) : mref[0]) : -60000.f);
      const __half2 bb = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * (VG ? f16_mo(mref[1], bigl) : mref[1]) : -60000.f);
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8) {
        sc[2 * j8] = vt_u(__hmax2(__hfma2(vt_h(sc[2 * j8]), c8h, ba), lo2));
        sc[2 * j8 + 1] = vt_u(__hmax2(__hfma2(vt_h(sc[2 * j8 + 1]), c8h, bb), lo2));
      }
      if (VG && __any_sync(0xffffffffu, bigl)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) sc[i] = f16_cap(sc[i]);
      }
#else
      const __half2 c1h = __float2half2_rn(p.c2);
      const __half2 ba = __float2half2_rn(mref[0] > -1.0e29f ? -mref[0] : -60000.f);
      const __half2 bb = __float2half2_rn(mref[1] > -1.0e29f ? -mref[1] : -60000.f);
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8) {
        sc[2 * j8] = vt_ex2h2(vt_u(__hfma2(vt_h(sc[2 * j8]), c1h, ba)));
        sc[2 * j8 + 1] = vt_ex2h2(vt_u(__hfma2(vt_h(sc[2 * j8 + 1]), c1h, bb)));
      }
#endif
      const int ra = 16 * w + g, rb = ra + 8;
#if OKC_VT_EARLYP
      uint32_t pw[8][2];
#endif
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
#if OKC_VT_SCH
        const uint32_t wa = vt_prmt(sc[4 * jj], sc[4 * jj + 2], 0x6420), wb = vt_prmt(sc[4 * jj + 1], sc[4 * jj + 3], 0x6420);
#else
        const uint32_t wa = vt_e4m3x2h(sc[4 * jj]) | (vt_e4m3x2h(sc[4 * jj + 2]) << 16);
        const uint32_t wb = vt_e4m3x2h(sc[4 * jj + 1]) | (vt_e4m3x2h(sc[4 * jj + 3]) << 16);
#endif
        *reinterpret_cast<uint32_t*>(sm.pt + ra * 128 + ((jj ^ (ra & 7)) << 4) + 4 * t) = wa;
        *reinterpret_cast<uint32_t*>(sm.pt + rb * 128 + ((jj ^ (rb & 7)) << 4) + 4 * t) = wb;
#if OKC_VT_EARLYP
        pw[jj][0] = wa;
        pw[jj][1] = wb;
      }
      fence_proxy_async();
      __threadfence_block();
      asm volatile("bar.arrive 1, 256;" ::: "memory");
      VT_GT(28, tid == 0);
      VT_GT(35, tid == 96);
#if OKC_VT_LS16 && !OKC_ABL_LSUM
      {
        __half2 ha[4], hb[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          ha[q] = __hadd2(__hadd2(vt_h(f16x2_e4m3x2(pw[2 * q][0])), vt_h(f16x2_e4m3x2(pw[2 * q][0] >> 16))),
                          __hadd2(vt_h(f16x2_e4m3x2(pw[2 * q + 1][0])), vt_h(f16x2_e4m3x2(pw[2 * q + 1][0] >> 16))));
          hb[q] = __hadd2(__hadd2(vt_h(f16x2_e4m3x2(pw[2 * q][1])), vt_h(f16x2_e4m3x2(pw[2 * q][1] >> 16))),
                          __hadd2(vt_h(f16x2_e4m3x2(pw[2 * q + 1][1])), vt_h(f16x2_e4m3x2(pw[2 * q + 1][1] >> 16))));
        }
#if OKC_VT_LS16 == 2
        ha[0] = __hadd2(__hadd2(ha[0], ha[1]), __hadd2(ha[2], ha[3]));
        hb[0] = __hadd2(__hadd2(hb[0], hb[1]), __hadd2(hb[2], hb[3]));
        constexpr int NQ = 1;
#else
        constexpr int NQ = 4;
#endif
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          const float2 fa = __half22float2(ha[q]), fb = __half22float2(hb[q]);
          la += fa.x + fa.y;
          lb += fb.x + fb.y;
        }
      }
#endif
#pragma unroll
      for (int jj = 0; jj < 8 * !(OKC_ABL_LSUM || OKC_VT_LS16); ++jj) {
        const uint32_t wa = pw[jj][0], wb = pw[jj][1];
#endif
        const float2 a0 = vt_f2(wa), a1 = vt_f2(wa >> 16), b0 = vt_f2(wb), b1 = vt_f2(wb >> 16);
        la += a0.x + a0.y + a1.x + a1.y;
        lb += b0.x + b0.y + b1.x + b1.y;
      }
#endif
    }
#if OKC_VT_EARLYP && !OKC_VT_F32
    else {
      asm volatile("bar.arrive 1, 256;" ::: "memory");
    }
#endif
    VT_GT(20, tid == 96);
#if OKC_ABL_LSUM
    la = lb = 1.f;
#else
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#endif
    VT_GT(32, tid == 96);
#if OKC_VT_O8
    if (t == 0) {
      sm.lrow[16 * w + g] = la;
      sm.lrow[16 * w + g + 8] = lb;
    }
    asm volatile("bar.arrive 3, 256;" ::: "memory");
#endif
#if !(OKC_VT_EARLYP && !OKC_VT_F32)
    fence_proxy_async();
    __threadfence_block();
    asm volatile("bar.arrive 1, 256;" ::: "memory");
#endif
    if (t == 0) {
      const int own_a = 4 * w + (g >> 2), own_b = own_a + 2, rib = g & 3;
      const uint32_t mslot = s_mrb + rank * VT_BLK + 1088 + rib * 4;
      const uint32_t da = cluster_map(mslot, own_a), ba2 = cluster_map(s_mbm, own_a);
      const uint32_t db = cluster_map(mslot, own_b), bb2 = cluster_map(s_mbm, own_b);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(da), "f"(mref[0]), "r"(ba2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(db), "f"(mref[1]), "r"(bb2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(da + 16), "f"(la), "r"(ba2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(db + 16), "f"(lb), "r"(bb2) : "memory");
    }
    VT_GT(33, tid == 96);
#if OKC_VT_NK1
    const float2 nko = *reinterpret_cast<const float2*>(sm.nko + (w * 32 + lane) * 2);
    const float2 nkm = *reinterpret_cast<const float2*>(sm.nkm + 2 * w);
    const float nm = nkm.x, nl = nkm.y, no0 = nko.x, no1 = nko.y;
#else
    float nm, nl, no0 = 0.f, no1 = 0.f;
    new_keys(nm, nl, no0, no1);
#endif
#if OKC_VT_OPRE
    float sga, sgb;
    {
      const float2 gf = __bfloat1622float2(gate);
      sga = rcp_approx(1.f + ex2(gf.x * -LOG2E));
      sgb = rcp_approx(1.f + ex2(gf.y * -LOG2E));
    }
#endif
    VT_GT(38, tid == 0);
    mbar_wait(s_mbm, 0);
    VT_GT(37, tid == 0);
    {
      const int sl = lane & 15;
      const float ms = *reinterpret_cast<const float*>(mrb + sl * VT_BLK + 1088 + w * 4);
      const float ls = *reinterpret_cast<const float*>(mrb + sl * VT_BLK + 1104 + w * 4);
      float m = fmaxf(ms, nm);
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float ws = ex2(ms - m);
      float l2 = ls * ws;
#if OKC_VT_O8
      const float wsl = l2;
#endif
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) l2 += __shfl_xor_sync(0xffffffffu, l2, o);
      const float wn = ex2(nm - m);
      l2 += nl * wn;
      float b0 = no0 * wn, b1 = no1 * wn;
#if OKC_VT_MBM
      mbar_wait(s_mb, 0);
#endif
#if OKC_VT_WSM
      if (lane < 16) sm.wts[16 * w + lane] = ws * 512.f;
      __syncwarp();
      float wv[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 x = *reinterpret_cast<const float4*>(sm.wts + 16 * w + 4 * q);
        wv[4 * q] = x.x;
        wv[4 * q + 1] = x.y;
        wv[4 * q + 2] = x.z;
        wv[4 * q + 3] = x.w;
      }
#endif
#pragma unroll
      for (int src = 0; src < 16; ++src) {
#if OKC_VT_O8
        const float wt = __shfl_sync(0xffffffffu, wsl, src);
        const float2 ov = vt_f2(*reinterpret_cast<const uint16_t*>(mrb + src * VT_BLK + (w >> 1) * 128 + 4 * lane + 2 * (w & 1)));
#elif OKC_VT_O16
#if OKC_VT_WSM
        const float wt = wv[src];
#else
        const float wt = __shfl_sync(0xffffffffu, ws, src) * 512.f;
#endif
#if OKC_VT_O16W
        const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(mrb + src * VT_BLK + 16 * lane + 4 * w));
#else
        const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(mrb + src * VT_BLK + (w >> 1) * 256 + 8 * lane + 4 * (w & 1)));
#endif
#elif OKC_VT_PV4
        const float wt = __shfl_sync(0xffffffffu, ws, src);
        const float2 ov = *reinterpret_cast<const float2*>(mrb + src * VT_BLK + (w >> 1) * 512 + 16 * lane + 8 * (w & 1));
#else
        const float wt = __shfl_sync(0xffffffffu, ws, src);
        const float2 ov = *reinterpret_cast<const float2*>(mrb + src * VT_BLK + w * 272 + 8 * lane);
#endif
        b0 += ov.x * wt;
        b1 += ov.y * wt;
      }
      const float inv = rcp_approx(l2);
#if OKC_PRO_O66
      b0 = bf16_round(b0 * inv);
      b1 = bf16_round(b1 * inv);
#else
      b0 *= inv;
      b1 *= inv;
#endif
      float ss = b0 * b0 + b1 * b1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
#if OKC_VT_OPRE
      *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(otok) * (16 * 64) + (oh0 + w) * 64 + 2 * lane) =
          __floats2bfloat162_rn(b0 * rn * sga, b1 * rn * sgb);
#else
      const float2 gf = __bfloat1622float2(gate);
      *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(otok) * (16 * 64) + (oh0 + w) * 64 + 2 * lane) =
          __floats2bfloat162_rn(b0 * rn * rcp_approx(1.f + ex2(gf.x * -LOG2E)), b1 * rn * rcp_approx(1.f + ex2(gf.y * -LOG2E)));
#endif
#ifdef OKC_TL
      if (dbg && tid == 0) {
        dbg[6] = clock64();
        dbg[39] = gtimer();
      }
#endif
    }
#if OKC_VT_BULK
    cluster_arrive_relaxed();
    cluster_wait();
#endif
  } else {
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    uint32_t va[4][4];
    if (some) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(s_vt + key * 128 + ((4 * hk + w) ^ (key & 7)) * 16));
        va[ks][0] = vt_prmt(r0, r1, 0x6420);
        va[ks][1] = vt_prmt(r0, r1, 0x7531);
        va[ks][2] = vt_prmt(r2, r3, 0x6420);
        va[ks][3] = vt_prmt(r2, r3, 0x7531);
      }
    }
    VT_GT(29, tid == 128);
    asm volatile("bar.sync 1, 256;" ::: "memory");
    VT_GT(30, tid == 128);
    if (some) {
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_e4m3_n64(o, va[ks], wg_desc(s_pt + 32 * ks, 16, 1024, 1), ks != 0);
      wg_commit();
      wg_wait0();
    }
    VT_GT(31, tid == 128);
#if OKC_VT_BULK && OKC_VT_PV4
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
      asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(s_kt + (2 * jj + (t >> 1)) * 1024 + (t & 1) * 512 + (8 * w + g) * 16),
                   "f"(o[4 * jj]), "f"(o[4 * jj + 2]), "f"(o[4 * jj + 1]), "f"(o[4 * jj + 3]) : "memory");
    fence_proxy_async();
    asm volatile("bar.sync 2, 128;" ::: "memory");
    if (tid < 144) {
      const int own = tid - 128;
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];" ::"r"(
                       cluster_map(s_mrb + rank * VT_BLK, own)), "r"(s_kt + own * 1024), "r"(cluster_map(s_mb, own)) : "memory");
    }
    VT_GT(36, tid == 128);
    return;
#endif
#if OKC_VT_O8
    asm volatile("bar.sync 3, 256;" ::: "memory");
    VT_GT(34, tid == 128);
    uint32_t wv[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float2 lr = *reinterpret_cast<const float2*>(sm.lrow + 8 * jj + 2 * t);
      const float i0 = lr.x > 0.f ? rcp_approx(lr.x) : 0.f, i1 = lr.y > 0.f ? rcp_approx(lr.y) : 0.f;
      wv[jj] = vt_e4m3x2(o[4 * jj] * i0, o[4 * jj + 2] * i0) | (vt_e4m3x2(o[4 * jj + 1] * i1, o[4 * jj + 3] * i1) << 16);
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int own = 2 * jj + (t >> 1);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
                       cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 128 + (8 * w + g) * 4, own)),
                   "r"(wv[jj]), "r"(cluster_map(s_mb, own)) : "memory");
    }
    VT_GT(36, tid == 128);
    return;
#endif
#if OKC_VT_O16 && OKC_VT_O16W
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      const int ja = 2 * jp, jb = ja + 1;
      const uint32_t a0 = vt_u(__floats2half2_rn(o[4 * ja] * (1.f / 512.f), o[4 * ja + 2] * (1.f / 512.f)));
      const uint32_t a1 = vt_u(__floats2half2_rn(o[4 * ja + 1] * (1.f / 512.f), o[4 * ja + 3] * (1.f / 512.f)));
      const uint32_t b0 = vt_u(__floats2half2_rn(o[4 * jb] * (1.f / 512.f), o[4 * jb + 2] * (1.f / 512.f)));
      const uint32_t b1 = vt_u(__floats2half2_rn(o[4 * jb + 1] * (1.f / 512.f), o[4 * jb + 3] * (1.f / 512.f)));
      const bool odd = t & 1;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), r1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
      const int own = 2 * (odd ? jb : ja) + (t >> 1);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(
                       cluster_map(s_mrb + rank * VT_BLK + (8 * w + g) * 16, own)),
                   "r"(odd ? r0 : a0), "r"(odd ? r1 : a1), "r"(odd ? b0 : r0), "r"(odd ? b1 : r1), "r"(cluster_map(s_mb, own)) : "memory");
    }
    VT_GT(36, tid == 128);
    return;
#endif
#if OKC_VT_O16 && OKC_VT_ROT
    {
      uint32_t hv[8][2];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        hv[jj][0] = vt_u(__floats2half2_rn(o[4 * jj] * (1.f / 512.f), o[4 * jj + 2] * (1.f / 512.f)));
        hv[jj][1] = vt_u(__floats2half2_rn(o[4 * jj + 1] * (1.f / 512.f), o[4 * jj + 3] * (1.f / 512.f)));
      }
      const int rot = rank >> 1;
#pragma unroll
      for (int sh = 1; sh < 8; sh <<= 1)
        if (rot & sh) {
          uint32_t tv[8][2];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            tv[k][0] = hv[(k + sh) & 7][0];
            tv[k][1] = hv[(k + sh) & 7][1];
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            hv[k][0] = tv[k][0];
            hv[k][1] = tv[k][1];
          }
        }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int own = 2 * ((k + rot) & 7) + (t >> 1);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" ::"r"(
                         cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 256 + (8 * w + g) * 8, own)),
                     "r"(hv[k][0]), "r"(hv[k][1]), "r"(cluster_map(s_mb, own)) : "memory");
      }
    }
    VT_GT(36, tid == 128);
    return;
#endif
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int own = 2 * jj + (t >> 1);
      const uint32_t bar = cluster_map(s_mb, own);
#if OKC_VT_O16
      if (OKC_ABL_VTHALF == 1 ? (g & 1) : OKC_ABL_VTHALF == 2 ? (w & 2) : 0) continue;
      {
        const __half2 h0 = __floats2half2_rn(o[4 * jj] * (1.f / 512.f), o[4 * jj + 2] * (1.f / 512.f));
        const __half2 h1 = __floats2half2_rn(o[4 * jj + 1] * (1.f / 512.f), o[4 * jj + 3] * (1.f / 512.f));
        const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 256 + (8 * w + g) * 8, own);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" ::"r"(dst),
                     "r"(vt_u(h0)), "r"(vt_u(h1)), "r"(bar) : "memory");
      }
      continue;
#endif
#if OKC_VT_PV4
      const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 512 + (8 * w + g) * 16, own);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(dst),
                   "f"(o[4 * jj]), "f"(o[4 * jj + 2]), "f"(o[4 * jj + 1]), "f"(o[4 * jj + 3]), "r"(bar) : "memory");
      continue;
#endif
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int rib = 2 * (t & 1) + e;
        const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + rib * 272 + (16 * w + 2 * g) * 4, own);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(dst), "f"(o[4 * jj + e]),
                     "f"(o[4 * jj + 2 + e]), "r"(bar) : "memory");
      }
    }
    VT_GT(36, tid == 128);
  }
#undef VT_GT
#endif
}
void attn_vt(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
             torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double c2,
             torch::Tensor dbg) {
  VtParams p;
#ifdef OKC_TL
  p.dbg = dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
#endif
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.c2 = static_cast<float>(c2);
  p.sg = static_cast<int>(page_table.size(1)) - 8;
  constexpr int smem = sizeof(VtSmem) + 1024;
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_vt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_vt_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_vt_kernel, p));
}
void attn_fwd(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
              torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_ml,
              torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
              int64_t nsplit, int64_t rope, double sm_scale, int64_t G, int64_t variant, torch::Tensor dbg,
              torch::Tensor cnt, torch::Tensor fr_o, torch::Tensor fr_l, torch::Tensor fr_cnt, torch::Tensor fr_mask,
              int64_t fr_nc, int64_t fr_last) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = rope ? inv_freq.data_ptr<float>() : nullptr;
  const bool ph = attn_part_half(L, page_size, variant, fr_nc, nsplit);
  TORCH_CHECK(part_o.scalar_type() == (ph ? at::kHalf : at::kFloat), "part_o: FP16 on attn_part_half's routes, else FP32");
  p.part_o = part_o.data_ptr();
  p.part_ml = part_ml.data_ptr<float>();
  p.B = B;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.page_size = page_size;
  p.max_pages = page_table.size(1);
  p.window = window;
  p.kv_rows = static_cast<int>(k_cache.numel() / (Hkv * 64));
  p.nsplit = nsplit;
  p.rnp = static_cast<unsigned>((1ull << 32) / static_cast<unsigned>(nsplit) + 1);
  p.rope = rope;
  p.sm_scale = sm_scale;
  p.variant = variant;
  p.sg_g = p.variant < 0 ? static_cast<int>(page_table.size(1)) - static_cast<int>(L) : -1;
  p.sg_lo = p.sg_g + 1 - window;
  p.sg_st = static_cast<int>((variant >> 20) & 255) * T;
  p.dbg = dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
  p.cnt = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  TORCH_CHECK(fr_nc >= 0 && fr_nc <= FR_MAXNC && (fr_nc & (fr_nc - 1)) == 0, "FR copies: 0 or a power of 2 <= OKC_FR_MAXNC");
  p.fr_nc = fr_nc && page_size == 1 && nsplit <= FR_MAXSPLIT ? static_cast<int>(fr_nc) : 0;
  TORCH_CHECK(!(OKC_PRO_O69 && p.fr_nc && rope), "FR: full layers, no RoPE (O69: its build has no RoPE code)");
  p.fr_last = static_cast<int>(fr_last);
  p.fr_o = fr_nc ? fr_o.data_ptr<float>() : nullptr;
  p.fr_l = fr_nc ? fr_l.data_ptr<float>() : nullptr;
  p.fr_cnt = fr_nc ? reinterpret_cast<unsigned*>(fr_cnt.data_ptr<int>()) : nullptr;
  p.fr_mask = fr_nc ? reinterpret_cast<unsigned*>(fr_mask.data_ptr<int>()) : nullptr;
  const bool ps1 = page_size == 1;
  const int stages = (variant >> 1) & 3;
  TORCH_CHECK(L == 1 || L == 8, "q_len must be 1 or 8");
  bool fused;
  int64_t pslots = nsplit;
  if (!ps1) {
    if (L == 1) fused = launch_main<1, 4, false>(p, B);
    else fused = launch_main<8, 4, false>(p, B);
  } else if (L == 1) {
    if (variant & 16384) {
      TORCH_CHECK(ws_supported() && (variant & 16) && !(variant & 262144) && nsplit >= 1 && nsplit <= 16,
                  "cluster merge: decode tile groups, 1..16 splits, sm_90a");
      if (variant & 524288) launch_main_cl<true>(p, B);
      else launch_main_cl<false>(p, B);
      return;
    }
    TORCH_CHECK(!(variant & 536870912) || (window == 0 && !(OKC_PRO_O69 && rope) && (variant & 262144)),
                "cyclic splits: full layers (O69: no RoPE), the swapped-operand step");
    TORCH_CHECK(!(variant & 524288) || ((variant & 16) && !(variant & (262144 | 536870912))),
                "head split decode: tile groups, no SA / CY");
    if (variant & 536870912) {
      if (variant & 16) fused = launch_main<1, 3, true, 2, 255, false, false, true, 1, true>(p, B);
      else fused = launch_main<1, 3, true, 1, 255, false, false, true, 1, true, true>(p, B);
    } else if (variant & 524288) fused = launch_main<1, 3, true, 2, 255, false, true>(p, B);
    else if ((variant & 16) && (variant & 262144)) fused = launch_main<1, 3, true, 2, 255, false, false, true>(p, B);
    else if (variant & 262144) fused = launch_main<1, 3, true, 1, 255, false, false, true, 1, false, true>(p, B);
    else if (variant & 16) fused = launch_main<1, 3, true, 2>(p, B);
    else if (stages == 1) fused = launch_main<1, 4, true>(p, B);
    else if (stages == 2) fused = launch_main<1, 2, true>(p, B);
    else if (stages == 3) fused = launch_main<1, 5, true>(p, B);
    else fused = launch_main<1, 3, true>(p, B);
  } else if (ws_supported() && (variant & 64)) {
    const int per_sm = ws_per_sm(variant);
    p.cnt = nullptr;
    p.fr_nc = 0;
    fused = false;
    static int sms = 0;
    if (!sms) {
      int dev = 0;
      C10_CUDA_CHECK(cudaGetDevice(&dev));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    const int ctas = per_sm * sms;
    const bool balanced = !(variant & 1024) && B * (p.Hkv / 2) <= 32 && B * (p.Hkv / 2) <= ctas;
    const dim3 grid = balanced ? dim3(ctas) : dim3(p.nsplit, B, p.Hkv / 2);
    const bool sk = balanced && (variant & 2048);
    if (variant & 65536) {
      pslots = OKC_NC4MERGE ? nsplit + 1 : 2 * nsplit;
      if (sk) launch_k(false, attn_verify_ws<WS_STAGES, true, 4>, grid, dim3(640), WsCfg<WS_STAGES, true, 4>::SMEM + SMEM_ALIGN, p);
      else launch_k(false, attn_verify_ws<WS_STAGES, false, 4>, grid, dim3(640), WsCfg<WS_STAGES, false, 4>::SMEM + SMEM_ALIGN, p);
    } else if (sk) {
      launch_k(false, attn_verify_ws<WS_STAGES, true>, grid, dim3(384), WsCfg<WS_STAGES, true>::SMEM + SMEM_ALIGN, p);
    } else {
      launch_k(false, attn_verify_ws<WS_STAGES, false>, grid, dim3(384), WsCfg<WS_STAGES, false>::SMEM + SMEM_ALIGN, p);
    }
  } else if ((variant & 524288) && ws_supported()) {
    fused = launch_main<8, 3, true, 1, 255, false, true>(p, B);
  } else {
    if (variant & 16) {
      TORCH_CHECK(!(variant & 536870912) || (window == 0 && !(OKC_PRO_O69 && rope) && nsplit > 8 && !(variant & 8192)),
                  "cyclic splits: full layers (O69: no RoPE), > 8 splits, no mini-step");
      if (variant & 536870912) fused = launch_main<8, 3, true, 2, 255, false, false, false, 1, true>(p, B);
      else if (nsplit <= 8 && (variant & 8192)) fused = launch_main<8, 3, true, 2, 112, true>(p, B);
      else if (nsplit <= 8) fused = launch_main<8, 3, true, 2, 112>(p, B);
      else fused = launch_main<8, 3, true, 2>(p, B);
    } else if (variant & 268435456) {
      TORCH_CHECK(ws_supported(), "two-tile verify steps: sm_90a");
      if (variant & 8192) fused = launch_main<8, 3, true, 1, 255, true, false, false, 2>(p, B);
      else fused = launch_main<8, 3, true, 1, 255, false, false, false, 2>(p, B);
    } else if (stages == 1) fused = launch_main<8, 4, true>(p, B);
    else if (stages == 2) fused = launch_main<8, 2, true>(p, B);
    else if (stages == 3) fused = launch_main<8, 5, true>(p, B);
    else if (variant & 8192) fused = launch_main<8, 3, true, 1, 255, true>(p, B);
    else if (variant & 536870912) {
      TORCH_CHECK(window == 0 && !(OKC_PRO_O69 && rope) && nsplit > 8, "cyclic splits: full layers, > 8 splits");
      fused = launch_main<8, OKC_CY_STAGES, true, 1, 255, false, false, false, 1, true, true>(p, B);
    } else if (p.fr_nc) fused = launch_main<8, 3, true, 1, 255, false, false, false, 1, false, true>(p, B);
    else fused = launch_main<8, 3, true>(p, B);
  }
  if (fused) return;
  CParams cp;
  cp.part_o = p.part_o;
  cp.part_ml = p.part_ml;
  cp.qkv = p.qkv;
  cp.v_scale = p.v_scale;
  cp.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cp.rows = B * L * Hq;
  cp.L = L;
  cp.Hq = Hq;
  cp.Hkv = Hkv;
  cp.np = pslots;
  cp.dbg = p.dbg ? p.dbg + DBG_STRIDE * 4096 : nullptr;
  const int np = cp.np;
  auto lean = [&](auto hc) -> bool {
    constexpr bool H = decltype(hc)::value;
    if (variant & 131072) {
#if OKC_CMB_CAPS
      if (np <= 8) { launch_k(true, attn_combine3<1, 8, 8, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
      if (np <= 12) { launch_k(true, attn_combine3<1, 8, 12, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
#endif
      if (np <= 16) { launch_k(true, attn_combine3<1, 8, 16, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
      if (np <= 24) { launch_k(true, attn_combine3<1, 8, 24, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
      if (np <= 32) { launch_k(true, attn_combine3<1, 8, 32, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
    }
    if (np <= 4) { launch_k(true, attn_combine3<1, 8, 4, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
    if (np <= 8) { launch_k(true, attn_combine3<2, 4, 4, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
#if OKC_COMBINE_SHF & 2
    if (false)
#endif
    if (np <= 16 && cp.rows <= 512) { launch_k(true, attn_combine3<8, 1, 2, H>, dim3(cp.rows), dim3(128), 0, cp); return true; }
    if (np <= 16) { launch_k(true, attn_combine3<2, 4, 8, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
    if (np <= 32) { launch_k(true, attn_combine3<8, 1, 4, H>, dim3(cp.rows), dim3(128), 0, cp); return true; }
#if OKC_COMBINE_SHF & 2
    if (np <= 34) { launch_k(true, attn_combine3<2, 4, 17, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
#endif
    if (np <= 40) { launch_k(true, attn_combine3<8, 2, 5, H>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return true; }
    if (np <= 64) { launch_k(true, attn_combine3<8, 2, 8, H>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return true; }
    if (np <= 128) { launch_k(true, attn_combine3<16, 1, 8, H>, dim3(cp.rows), dim3(256), 0, cp); return true; }
    if (np <= 288) { launch_k(true, attn_combine3<32, 1, 9, H>, dim3(cp.rows), dim3(512), 0, cp); return true; }
    return false;
  };
  if (variant & 32768) {
#if OKC_F16R
    if (ph ? lean(std::true_type()) : lean(std::false_type())) return;
#else
    if (lean(std::false_type())) return;
#endif
  }
  TORCH_CHECK(!ph, "FP16 partials: the lean combine only (<= 288 partials)");
  if (!(variant & 32)) {
  if (np <= 4) { launch_k(true, attn_combine2<1, 8, 4>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return; }
  if (np <= 8) { launch_k(true, attn_combine2<2, 4, 4>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return; }
  if (np <= 16 && cp.rows <= 512) { launch_k(true, attn_combine2<4, 2, 4>, dim3((cp.rows + 1) / 2), dim3(128), 0, cp); return; }
  if (np <= 16) { launch_k(true, attn_combine2<2, 4, 8>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return; }
  if (np <= 32) { launch_k(true, attn_combine2<8, 1, 4>, dim3(cp.rows), dim3(128), 0, cp); return; }
  if (np <= 64) { launch_k(true, attn_combine2<8, 2, 8>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return; }
  if (np <= 128) { launch_k(true, attn_combine2<16, 1, 8>, dim3(cp.rows), dim3(256), 0, cp); return; }
  if (np <= 288) { launch_k(true, attn_combine2<32, 1, 9>, dim3(cp.rows), dim3(512), 0, cp); return; }
  }
  if (np <= 8) launch_k(true, attn_combine<2, 4>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp);
  else if (np <= 32) launch_k(true, attn_combine<8, 1>, dim3(cp.rows), dim3(128), 0, cp);
  else if (np <= 128) launch_k(true, attn_combine<16, 1>, dim3(cp.rows), dim3(256), 0, cp);
  else launch_k(true, attn_combine<32, 1>, dim3(cp.rows), dim3(512), 0, cp);
}
"""
_ext = None
def _arch_flag():
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (9, 0):
        return "-gencode=arch=compute_90a,code=sm_90a"
    return f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
def _get_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline(
            "okc_attn_decode_vk18ds", cpp_sources=(
                "void attn_fwd(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, "
                "torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, "
                "torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_o, "
                "torch::Tensor part_ml, torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, "
                "int64_t page_size, int64_t window, int64_t nsplit, int64_t rope, double sm_scale, int64_t G, "
                "int64_t variant, torch::Tensor dbg, torch::Tensor cnt, torch::Tensor fr_o, torch::Tensor fr_l, "
                "torch::Tensor fr_cnt, torch::Tensor fr_mask, int64_t fr_nc, int64_t fr_last);\n"
                "void attn_vt(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table, "
                "torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double c2, "
                "torch::Tensor dbg);\n"
                "int64_t attn_per_sm(int64_t L, int64_t page_size, int64_t variant);"
                "int64_t attn_part_half(int64_t L, int64_t page_size, int64_t variant, int64_t fr_nc, int64_t nsplit);"
                "int64_t attn_max_clusters(int64_t nsplit);"),
            cuda_sources=CUDA_SRC, functions=["attn_fwd", "attn_vt", "attn_per_sm", "attn_part_half", "attn_max_clusters"],
            extra_cuda_cflags=["-O3", "-lineinfo", _arch_flag()] + _FAST_FLAGS, verbose=False)
    return _ext
_INV_FREQ = {}
_SMS = {}
_PER_SM = {}
_VARIANT = 0
_WS_TILES = 32
_NSPLIT = None
_DBG = None
_FUSED = False
_LEAN_COMBINE = True
_ONEWAVE_COMBINE = True
_TILE_GROUPS = True
_TG_VERIFY = True
_TG_VERIFY_TILES = 16
_ST_DEC2 = (8, 24)
_ST2_VERIFY = True
_ST2_TILES = 4
_O75 = True
_O75_TILES = ((391, 4223),)
_O75_FR = 8
_O75_ARCH = (9, 0)
_O75_CY = True
_V8ST = (600, 2300)
_V8ST_SPLITS = 128
_O76 = True
_O76_TILES = ((94, 15626),)
_O76_FR = 8
_O76_CY = True
_O76_ARCH = (9, 0)
_STREAM = True
_SK_D = 5
_WS_NC4 = True
_WS_NC4_TILES = 32
_SWAB = True
_SWAB_TILES = 8
_SWAB_TILES_FULL = 24
_CLUSTER_DEC = True
_CLD_WORK = (2, 4)
_HEAD_SPLIT = True
_HEAD_SPLIT_DEC = True
_HS_CLUSTER = True
_CYCLIC = True
_FR = True
_FR_BATCH = 8
_FR_COPIES = 4
_FR_LAST = 0
_CY_FR = True
_VT = "#define OKC_VT_F32 1" in CUDA_SRC or "#define OKC_PRO_O66 1" not in CUDA_SRC
_SPEC = "#define OKC_SPEC 0" not in CUDA_SRC and "#define OKC_PRO_O66 1" not in CUDA_SRC
_FR_CFG = {}
_FR_WS = {}
_CNT = {}
_PART_HALF = {}
_FAST_FLAGS = ["--ftz=true", "--prec-div=false", "--prec-sqrt=false"] if "#define OKC_FAST_FLAGS 1" in CUDA_SRC else []
_NC4MERGE = "#define OKC_NC4MERGE 0" not in CUDA_SRC
def _counters(batch, length, window, hkv, nsplit, device):
    key = (batch, length, window, hkv, nsplit, str(device))
    if key not in _CNT:
        _CNT[key] = torch.zeros(batch * (hkv // 2), dtype=torch.int32, device=device)
    return _CNT[key]
def _fr_workspace(batch, length, window, hkv, nsplit, nc, device):
    key = (batch, length, window, hkv, nsplit, nc, str(device))
    if key not in _FR_WS:
        rows = batch * hkv * 8 * length
        _FR_WS[key] = (torch.zeros(nc * rows * 64, dtype=torch.float32, device=device),
                       torch.zeros(nc * rows, dtype=torch.float32, device=device),
                       torch.zeros(batch * hkv * 8, dtype=torch.int32, device=device),
                       torch.zeros(rows * 8, dtype=torch.int32, device=device))
    return _FR_WS[key]
def _inv_freq(theta, device):
    key = (theta, str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    return _INV_FREQ[key]
def _sms(device):
    key = str(device)
    if key not in _SMS:
        _SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[key]
def _per_sm(device, length, page, variant):
    key = (str(device), length, page, variant)
    if key not in _PER_SM:
        _PER_SM[key] = _get_ext().attn_per_sm(length, page, variant)
    return _PER_SM[key]
def _tiles(length, window, max_len, mini=False):
    span = min(window + length - 1, max_len) if window else max_len
    tiles = (span + 63) // 64
    if mini and length > 1 and span > 64 and 1 <= span % 64 <= length:
        tiles -= 1
    return tiles
def _plan(batch, length, window, max_len, kv_pairs, sms, per_sm, mini=False):
    tiles = _tiles(length, window, max_len, mini)
    work = batch * kv_pairs
    if work * tiles >= 8 * per_sm * sms:
        ctas = per_sm * sms
    elif length == 1 or work * tiles >= 9 * sms:
        ctas = 2 * sms
    else:
        ctas = sms
    nsplit = max(1, min(ctas // work, tiles, 128))
    np_ = nsplit
    groups = 1 if np_ <= 4 else 2 if np_ <= 16 else 4 if np_ <= 64 else 8
    return nsplit, groups
def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and length in (1, 8)
    qkv = data["qkv"]
    device = qkv.device
    window = cfg["window"]
    rope = 1 if cfg["rope_theta"] else 0
    inv_freq = _inv_freq(cfg["rope_theta"], device) if rope else qkv
    if (_VT and batch == 1 and length == 8 and page == 1 and window == 2048 and rope and hq == 16 and hkv == 2
            and cfg["kv_scale"] == 1.0 and torch.cuda.get_device_capability(device) == (9, 0)):
        out = torch.empty((1, 8, 16 * 64), dtype=torch.bfloat16, device=device)
        _get_ext().attn_vt(qkv, data["cache_loc"], data["seq_lens"], data["page_table"], data["k_cache"], data["v_cache"],
                           inv_freq, out, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634,
                           _DBG if _DBG is not None else out[:0])
        return out
    max_len = data["page_table"].shape[1] * page
    sms = _sms(device)
    variant = _VARIANT
    if (length == 8 and page == 1 and not variant & 512
            and batch * (hkv // 2) * _tiles(length, window, max_len) >= _WS_TILES * sms):
        variant |= 64
        if _WS_NC4 and batch * (hkv // 2) * _tiles(length, window, max_len) >= _WS_NC4_TILES * sms:
            variant |= 65536
    per_sm = _per_sm(device, length, page, variant)
    nsplit, groups = _plan(batch, length, window, max_len, hkv // 2, sms, per_sm)
    tiles = _tiles(length, window, max_len)
    o75 = (_O75 and batch == 1 and length == 8 and page == 1 and not window and not rope and not variant & 64
           and any(lo <= tiles <= hi for lo, hi in _O75_TILES)
           and (_O75_ARCH is None or torch.cuda.get_device_capability(device) == _O75_ARCH))
    v8 = (_V8ST and batch == 1 and length == 8 and page == 1 and not window and not rope and not variant & 64
          and _V8ST[0] <= tiles <= _V8ST[1] and torch.cuda.get_device_capability(device) == (9, 0))
    if v8:
        o75 = False
        k_ = 2 * -(-tiles // (2 * min(_V8ST_SPLITS, sms)))
        nsplit = -(-tiles // k_)
        groups = 1 if nsplit <= 4 else 2 if nsplit <= 16 else 4 if nsplit <= 64 else 8
    if o75:
        nsplit = max(1, min(tiles, 2 * sms * 21 // 22))
        groups = 1 if nsplit <= 4 else 2 if nsplit <= 16 else 4 if nsplit <= 64 else 8
    o76 = (_O76 and batch == 1 and length == 1 and page == 1 and not window and not rope
           and any(lo <= tiles <= hi for lo, hi in _O76_TILES)
           and (_O76_ARCH is None or torch.cuda.get_device_capability(device) == _O76_ARCH))
    if _SWAB and length == 1 and page == 1 and not variant & 6:
        ps = _per_sm(device, length, page, variant | 262144)
        ns, gs = _plan(batch, length, window, max_len, hkv // 2, sms, ps)
        if tiles >= (_SWAB_TILES if batch * (hkv // 2) * ns <= 2 * sms else _SWAB_TILES_FULL) * ns:
            variant |= 262144
            per_sm, nsplit, groups = ps, ns, gs
    if o76:
        variant |= 262144
        nsplit = max(1, min(tiles, 2 * sms * 21 // 22))
        groups = 1 if nsplit <= 4 else 2 if nsplit <= 16 else 4 if nsplit <= 64 else 8
    if length == 8 and not variant & 64 and not o75 and not v8 and torch.cuda.get_device_capability(device) == (9, 0):
        t2 = _tiles(length, window, max_len, True)
        n2, g2 = _plan(batch, length, window, max_len, hkv // 2, sms, per_sm, True)
        if t2 < tiles and t2 % n2 == 0 and t2 // n2 < -(-tiles // nsplit):
            nsplit, groups, tiles = n2, g2, t2
            variant |= 8192
    work = batch * (hkv // 2)
    if page == 1 and _TILE_GROUPS and not variant & 64 and not o76 and not v8 and nsplit * work <= sms:
        if length == 1:
            variant |= 16
            if tiles < 4 * nsplit:
                nsplit = (nsplit + 1) // 2
        elif _TG_VERIFY and tiles >= _TG_VERIFY_TILES * nsplit and torch.cuda.get_device_capability(device) == (9, 0):
            variant |= 16
    if variant & 64 and not variant & 1024 and work <= min(32, sms):
        nsplit = sms // work + 2
        if _STREAM and not window and not rope and sms < 9 * work:
            variant |= 2048 | (_SK_D << 20)
            nsplit += 1
    if _LEAN_COMBINE:
        variant |= 32768
        if _ONEWAVE_COMBINE and variant & 64:
            variant |= 131072
    if _NSPLIT and (batch, length, window) in _NSPLIT:
        nsplit = _NSPLIT[(batch, length, window)]
        groups = 1 if nsplit <= 4 else 2 if nsplit <= 16 else 4 if nsplit <= 64 else 8
    if (_HEAD_SPLIT and page == 1 and length == 8 and not variant & (64 | 16 | 8192 | 6)
            and 2 * work * nsplit <= sms and torch.cuda.get_device_capability(device) == (9, 0)):
        variant |= 524288
    if (_ST2_VERIFY and page == 1 and length == 8 and not variant & (64 | 16 | 524288 | 6) and work * nsplit <= sms
            and (v8 or tiles >= _ST2_TILES * nsplit) and -(-tiles // nsplit) % 2 == 0
            and torch.cuda.get_device_capability(device) == (9, 0)):
        variant |= 268435456
    if (_CLUSTER_DEC and length == 1 and page == 1 and variant & 16 and not variant & 262144 and nsplit <= 16
            and _CLD_WORK[0] <= work <= _CLD_WORK[1] and torch.cuda.get_device_capability(device) == (9, 0)):
        variant |= 16384
    if (_HEAD_SPLIT_DEC and length == 1 and page == 1 and variant & 16 and not variant & (262144 | 16384)
            and 2 * work * nsplit <= sms):
        variant |= 524288
        if _HS_CLUSTER and nsplit <= 16 and torch.cuda.get_device_capability(device) == (9, 0):
            variant |= 16384
    if (_CYCLIC and page == 1 and not window and not rope and variant & 16 and not variant & (64 | 8192 | 16384)
            and (variant & 262144 if length == 1 else nsplit > 8)):
        variant |= 536870912
    if o75 and _O75_CY and nsplit > 8:
        variant |= 536870912
    if o76 and _O76_CY and nsplit > 8:
        variant |= 536870912
    if _ST_DEC2 and length == 1 and window and page == 1 and _ST_DEC2[0] <= batch <= _ST_DEC2[1] and not variant & 6:
        variant |= 4
    if cfg["kv_scale"] != 1.0:
        variant |= 1 << 30
    if _SPEC and batch == 1 and page == 1 and length == 1 and variant & 524288 and data["page_table"].shape[1] >= length:
        w_ = data["page_table"].shape[1]
        sp_ = ((w_ - (max(0, w_ - length + 1 - window) if window else 0) + nsplit - 1) // nsplit + 63) // 64
        if sp_ <= 255 and window and w_ >= window and window % (nsplit * 64 * 2) == 0:
            variant |= (1 << 31) | (sp_ << 20)
    fr_nc, fr_last = 0, 0
    if (_FR and page == 1 and length == 1 and not window and not rope and batch >= _FR_BATCH and variant & 262144
            and not variant & (16 | 16384 | 536870912)):
        fr_nc, fr_last = _FR_COPIES, _FR_LAST
    if o75 and _O75_FR:
        fr_nc, fr_last = _O75_FR, 0
    if o76 and _O76_FR:
        fr_nc, fr_last = _O76_FR, 0
    if _FR_CFG and (batch, length, window) in _FR_CFG:
        fr_nc, fr_last = _FR_CFG[(batch, length, window)]
    if _CY_FR and batch > 1 and fr_nc and variant & 262144:
        variant |= 536870912
    np_ = (nsplit + 1 if _NC4MERGE else 2 * nsplit) if variant & 64 and variant & 65536 else nsplit
    hk_ = (length, page, variant, fr_nc, nsplit)
    if hk_ not in _PART_HALF:
        _PART_HALF[hk_] = _get_ext().attn_part_half(*hk_)
    part_dtype = torch.float16 if _PART_HALF[hk_] else torch.float32
    part_o = torch.empty((batch, np_, length, hq, 64), dtype=part_dtype, device=device)
    part_ml = torch.empty((batch, np_, length, hq, 2), dtype=torch.float32, device=device)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
    _get_ext().attn_fwd(qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
                        data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, part_o,
                        part_ml, out, batch, length, hq, hkv, page, window, nsplit, rope,
                        cfg["sm_scale"] * cfg["qk_scale_factor"], groups, variant,
                        _DBG if _DBG is not None else part_ml[:0],
                        _counters(batch, length, window, hkv, nsplit, device) if _FUSED else part_ml[:0],
                        *(_fr_workspace(batch, length, window, hkv, nsplit, fr_nc, device) if fr_nc else
                          (part_ml[:0],) * 4), fr_nc, fr_last)
    return out
