# okc: problem=muse_decode_layer
import math
import torch
import triton
import triton.language as tl

# ---- templates: `$AB line` is in variants A and B only, `${A ... $}` in A only; _variant(t, tag) = one
def _variant(template, tag):
  lines, keep = [], True
  for line in template.split('\n'):
    if line.startswith('${'):
      keep = tag in line[2:]
    elif line == '$}':
      keep = True
    elif line.startswith('$'):
      tags, _, line = line[1:].partition(' ')
      if tag in tags:
        lines.append(line)
    elif keep:
      lines.append(line)
  return '\n'.join(lines)
HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
N_EXPERTS = 256
TOP_K = 8
_TUNE_LOG = False
PDL = True
PDL_MAX_T = 32

def _pdl(T):
  return PDL and T <= PDL_MAX_T
DEFAULT_MOE = 'agent'
TUNE_MARGIN = 0.95
PIN_PICK = {(1, 'un'): 'bfp', (8, 'un'): 'bfp', (8, 'o'): 'bfp', (32, 'o'): 'bfp', (32, 'pr'): 'bfp', (128, 'qkv'): True, (256, 'qkv'): True}
# ---- att7 attention CUDA template (FP8 paged KV, split-KV, cluster combine): A = set 1 (T 8-32), B = set 2
_ATT7_CUDA_SHARED_1 = r"""    const int t0 = start + i * TILE;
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
"""
_ATT7_CUDA_SHARED_2 = r"""      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
$A         const float2 gt = __bfloat1622float2(g2[e]);
$B         const float2 gt = g32on ? v32q_g2(g32, e) : __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
"""
_ATT7_CUDA_TEMPLATE = r"""$B 
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
${A
#ifndef OKC_SM90
#define OKC_SM90 0
#endif
#ifndef OKC_NP
$}
#define OKC_NP 128
$A #endif
$A #ifndef OKC_WS
#define OKC_WS 1
$A #endif
$A #ifndef OKC_WS8
#define OKC_WS8 1
$A #endif
$A #ifndef OKC_NP8
#define OKC_NP8 128
$A #endif
$A #ifndef OKC_WSMINB
#define OKC_WSMINB 2
$A #endif
$A #ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
${A
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_PREGS
$}
#define OKC_PREGS 0
$A #endif
$A #ifndef OKC_TMAPG
#define OKC_TMAPG 1
$A #endif
$A #ifndef OKC_XHALFPV
#define OKC_XHALFPV 0
$A #endif
$A #ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0
${A
#endif
#ifndef OKC_FENCEAR
#define OKC_FENCEAR 0
#endif
#ifndef OKC_MRGDBG
$}
#define OKC_MRGDBG 0
$A #endif
$A #ifndef OKC_MERGE2
#define OKC_MERGE2 1
$A #endif
$A #ifndef OKC_MERGE3
#define OKC_MERGE3 1
$A #endif
$A #ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1
${A
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1
#endif
#ifndef OKC_MAGICDIV
$}
#define OKC_MAGICDIV 1
$A #endif
$A #ifndef OKC_SC1
#define OKC_SC1 1
${A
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
$}
#define OKC_QP16 1
$A #endif
$A #ifndef OKC_ONENEW
#define OKC_ONENEW 1
$A #endif
$A #ifndef OKC_SC8
#define OKC_SC8 1
$A #endif
$A #ifndef OKC_PINDIV
#define OKC_PINDIV 1
$A #endif
$A #ifndef OKC_ONEPRED
#define OKC_ONEPRED 1
$A #endif
$A #ifndef OKC_LATETID
#define OKC_LATETID 1
${A
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1
#endif
#ifndef OKC_PFAST
#define OKC_PFAST 1
#endif
#ifndef OKC_PGCONT
$}
#define OKC_PGCONT 0
$A #endif
$A #ifndef OKC_TMAPG8
#define OKC_TMAPG8 0
$A #endif
$A #ifndef OKC_ST8F
#define OKC_ST8F 4
$A #endif
$A #ifndef OKC_COOP
#define OKC_COOP 1
$A #endif
$A #ifndef OKC_PVW
#define OKC_PVW 0
$A #endif
$A #ifndef OKC_WGDEC
#define OKC_WGDEC 1
$A #endif
$A #ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
$A #endif
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
${A
#ifndef OKC_EXH2
#define OKC_EXH2 0
#endif
#ifndef OKC_PV8
$}
#define OKC_PV8 1
$A #endif
$A #ifndef OKC_PROF
#define OKC_PROF 0
$A #endif
$A #ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
$A #endif
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
$A #ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1
$A #endif
$A #ifndef OKC_QSS
#define OKC_QSS 1
$A #endif
$A #ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0
$A #endif
$A #ifndef OKC_Q8RAW
#define OKC_Q8RAW 1
${A
#endif
#ifndef OKC_PROBE_O8
#define OKC_PROBE_O8 0
#endif
#ifndef OKC_P8EMU
#define OKC_P8EMU 0
#endif
#ifndef OKC_FLATCOOP1C
$}
#define OKC_FLATCOOP1C 0
$A #endif
$A #ifndef OKC_RAWTHR
#define OKC_RAWTHR 0
$A #endif
$A #ifndef OKC_PCHK
#define OKC_PCHK 1
$A #endif
$A #ifndef OKC_TURN
#define OKC_TURN 0
$A #endif
$A #ifndef OKC_CLSM
#define OKC_CLSM 0
${A
#endif
#ifndef OKC_PDLKVFLAT
#define OKC_PDLKVFLAT 0
#endif
#ifndef OKC_PDLKV
$}
#define OKC_PDLKV 0
${A
#endif
#ifndef OKC_BRFREE
#define OKC_BRFREE 0
#endif
#ifndef OKC_RARE
$}
#define OKC_RARE 1
${A
#endif
#ifndef OKC_PREUNR
#define OKC_PREUNR 1
#endif
#ifndef OKC_FIN1
#define OKC_FIN1 0
#endif
#ifndef OKC_PCHKTEST
$}
#define OKC_PCHKTEST 0
$A #endif
$A #ifndef OKC_UNEV
#define OKC_UNEV 0
$A #endif
$A #ifndef OKC_W0L1
#define OKC_W0L1 0
$A #endif
$A #ifndef OKC_SEGK8
#define OKC_SEGK8 600
$A #endif
$A #ifndef OKC_SEGK1
#define OKC_SEGK1 400
$A #endif
$A #ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0
$A #endif
$A #ifndef OKC_W0EARLY
#define OKC_W0EARLY 1
$A #endif
$A #ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0
$A #endif
$A #ifndef OKC_W0BID
#define OKC_W0BID 1
${A
#endif
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0
#endif
#ifndef OKC_CLR2
#define OKC_CLR2 1
#endif
#ifndef OKC_DBGON
$}
#define OKC_DBGON 0
$A #endif
$A #ifndef OKC_BALPART
#define OKC_BALPART 0
$A #endif
$A #ifndef OKC_CONT
#define OKC_CONT 0
$A #endif
$A #ifndef OKC_DYN
#define OKC_DYN 0
${A
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3
#endif
#if OKC_DYN && !OKC_CONT
#error "OKC_DYN needs OKC_CONT"
#endif
#ifndef OKC_FINWARM
$}
#define OKC_FINWARM 0
$A #endif
$A #ifndef OKC_PVW1
#define OKC_PVW1 1
$A #endif
$A #ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
${A
#endif
#ifndef OKC_TANHSIG
#define OKC_TANHSIG 0
#endif
#ifndef OKC_PVSPLIT
$}
#define OKC_PVSPLIT 1
$A #endif
$A #ifndef OKC_QKZ
#define OKC_QKZ 0
${A
#endif
#ifndef OKC_XP_NORESC
#define OKC_XP_NORESC 0
#endif
#ifndef OKC_INV2
$}
#define OKC_INV2 1
$A #endif
$A #ifndef OKC_OZF
#define OKC_OZF 1
$A #endif
$A #ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1
${A
#endif
#ifndef OKC_XP_MASKRO
#define OKC_XP_MASKRO 0
#endif
#ifndef OKC_XP_NOMASK
$}
#define OKC_XP_NOMASK 0
$A #endif
$A #ifndef OKC_IRANGE
#define OKC_IRANGE 0
$A #endif
$A #ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
${A
#endif
#ifndef OKC_DSHFL
#define OKC_DSHFL 1
#endif
#ifndef OKC_PARITY
$}
#define OKC_PARITY 1
$A #endif
$A #ifndef OKC_SENSE2
#define OKC_SENSE2 0
$A #endif
$A #ifndef OKC_UNRN
#define OKC_UNRN 1
$A #endif
$A #ifndef OKC_ADDRN
#define OKC_ADDRN 1
$A #endif
$A #ifndef OKC_OFF32
#define OKC_OFF32 1
$A #endif
$A #ifndef OKC_UNR8
#define OKC_UNR8 2
$A #endif
$A #ifndef OKC_RED4
#define OKC_RED4 1
$A #endif
$A #ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
$A #endif
$A #ifndef OKC_LATESYNC
#define OKC_LATESYNC 1
$A #endif
$A #ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1
$A #endif
$A #ifndef OKC_QKFIRST
#define OKC_QKFIRST 1
$A #endif
$A #ifndef OKC_FPART
#define OKC_FPART 1
$A #endif
$A #ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1
$A #endif
$A #ifndef OKC_PTPF
#define OKC_PTPF 1
$A #endif
$A #ifndef OKC_FPRO
#define OKC_FPRO 0
$A #endif
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
$A #ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1
$A #endif
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
${A
#ifndef OKC_PK2
#define OKC_PK2 1
#endif
#ifndef OKC_YIELD
#define OKC_YIELD 0
#endif
#ifndef OKC_ST1F
$}
#define OKC_ST1F 3
$A #endif
$A #ifndef OKC_STN
#define OKC_STN 3
${A
#endif
#ifndef OKC_PACK4
#define OKC_PACK4 0
#endif
#ifndef OKC_UARGS
#define OKC_UARGS 1
#endif
#ifndef OKC_UWARP
$}
#define OKC_UWARP 1
$A #endif
$A #ifndef OKC_INEW
#define OKC_INEW 0
$A #endif
$A #ifndef OKC_ADDR
#define OKC_ADDR 1
${A
#endif
#ifndef OKC_FASTSC
#define OKC_FASTSC 1
#endif
#ifndef OKC_STSM
$}
#define OKC_STSM 0
$A #endif
$A #ifndef OKC_STSMPR
#define OKC_STSMPR 1
$A #endif
$A #ifndef OKC_TCHUNK
#define OKC_TCHUNK 1
$A #endif
$A #ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0
$A #endif
$A #ifndef OKC_EXH8
#define OKC_EXH8 0
${A
#endif
#ifndef OKC_LAZY1
#define OKC_LAZY1 0
#endif
#ifndef OKC_NOSYNC0
$}
#define OKC_NOSYNC0 1
$A #endif
$A #ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
${A
#endif
#ifndef OKC_QROLL
#define OKC_QROLL 0
#endif
#ifndef OKC_CLR4
#define OKC_CLR4 1
#endif
#ifndef OKC_SENSE
$}
#define OKC_SENSE 0
$A #endif
$A #ifndef OKC_WSPLIT
#define OKC_WSPLIT 500
$A #endif
$A #ifndef OKC_F2
#define OKC_F2 0
$A #endif
$A #ifndef OKC_S2
#define OKC_S2 0
$A #endif
$A #ifndef OKC_PTR
#define OKC_PTR 0
$A #endif
$A #ifndef OKC_PTRD
#define OKC_PTRD 2
$A #endif
$A #ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0
$A #endif
$A #ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0
$A #endif
$A #ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0
${A
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#ifndef OKC_SMDBG
#define OKC_SMDBG 0
#endif
#ifndef OKC_CLDBG
$}
#define OKC_CLDBG 0
${A
#endif
#ifndef OKC_PROFDEP
#define OKC_PROFDEP 0
#endif
#ifndef OKC_SPINDBG
$}
#define OKC_SPINDBG 0
$A #endif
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
#ifndef Q32_N
#define Q32_N 1280
#endif
__device__ __forceinline__ float q32_bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
struct Params {
  const __nv_bfloat16* qkv;
  const float* qkv32;
  float qkf;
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
  int q8hl;
  CUtensorMap tk, tv;
  CUtensorMap tpt;
};
${B
__device__ __forceinline__ float2 v32q_g2(const float4 (&g)[2], const int e) {
  return (e & 1) ? make_float2(g[e >> 1].z, g[e >> 1].w) : make_float2(g[e >> 1].x, g[e >> 1].y);
}
$}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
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
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
$A #ifndef OKC_TMA
#define OKC_TMA 0
${A
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
$}
__device__ __forceinline__ void mbar_fence_init() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
$A #endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
${A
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
$}
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
$A #endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
$A #endif
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
$A #endif
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
$A #endif
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
${A
#endif
}
__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
$}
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
${A
}
__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
$}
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
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
${A
#else
  const uint32_t h = prmt(x, 0u, 0x7170);
  const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
  __half2 v = *reinterpret_cast<const __half2*>(&bits);
  v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
  return *reinterpret_cast<uint32_t*>(&v);
#endif
$}
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
  return x;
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
${A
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
$}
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
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
${A
#else
  red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
$}
}
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
${A
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
$}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
$A #endif
}
${A
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
$}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
__device__ __forceinline__ void fence_proxy_async() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
}
__device__ __forceinline__ void wgmma_fence() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
$A #endif
}
__device__ __forceinline__ void wgmma_commit() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
$A #endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
$A #endif
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
$A #endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
$A #endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
$A #endif
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
$A #endif
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
${A
}
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -127.f);
  const float j = floorf(x);
  const float f = x - j;
  float p = fmaf(f, 0.0790209f, 0.2249424f);
  p = fmaf(f, p, 0.6960656f);
  p = fmaf(f, p, 0.9999893f);
  return __int_as_float(__float_as_int(p) + ((int)j << 23));
$}
}
__device__ __forceinline__ void pdl_wait() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
$A #endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
$A #endif
}
$A #if OKC_OFF32
typedef int ix_t;
${A
#else
typedef int64_t ix_t;
#endif
$}
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
$A #if OKC_OFF32
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
$A #endif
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
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
${A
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
$}
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4_res(uint32_t h01, uint32_t h23, uint32_t q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t b01, b23;
  asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n\t}"
      : "=r"(b01), "=r"(b23) : "r"(q8));
  uint32_t r01, r23;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r01) : "r"(h01), "r"(b01));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r23) : "r"(h23), "r"(b23));
  return pack_e4m3x4(r01, r23);
#else
  return 0u;
#endif
}
__device__ __forceinline__ void red_v2(float* a, float x, float y) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
${A
#else
  red_f32(a, x); red_f32(a + 1, y);
#endif
$}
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
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
${A
#else
  return blockIdx.x % p.cs;
#endif
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
$}
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
${A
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
$}
}
__device__ __forceinline__ void cl_done(const Params& p) {
${A
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  if (threadIdx.x == 0) {
    int* bar = p.bar + cl_gid(p);
    if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
  }
#endif
$}
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
${A
#else
  const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
  return __ldcg(reinterpret_cast<const float4*>(g));
#endif
$}
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
${A
#else
  return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
$}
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
  int idx[2 * Cfg<L, F>::STAGES * TILE];
$A #if OKC_SM90
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
${A
#else
  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
$}
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];
  __nv_bfloat16 gst[L * 4 * 64];
  __device__ __forceinline__ uint8_t* q8l() { return reinterpret_cast<uint8_t*>(kvst); }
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
using Smem8N_ = Smem<8, false>;
using Smem8F_ = Smem<8, true>;
static_assert(!(PV8ON && OKC_QSS && OKC_PV8FLAT) ||
                  (offsetof(Smem8N_, kvst) == offsetof(Smem8N_, q8s) + 8192 && offsetof(Smem8N_, gst) == offsetof(Smem8N_, kvst) + 4096 &&
                   offsetof(Smem8F_, kvst) == offsetof(Smem8F_, q8s) + 8192 && offsetof(Smem8F_, gst) == offsetof(Smem8F_, kvst) + 4096),
              "Q8HL: q8s, kvst and gst must be contiguous");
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
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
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
${A
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  {
    float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
    for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
    for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
    __threadfence();
  }
#endif
$}
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
$A #if OKC_CLR2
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
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
${A
#else
          else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
$}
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
$A #endif
  {
  constexpr int CSMAX = 16;
$A #if OKC_CLR4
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
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
${A
#else
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
$}
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  if (false)
$A #endif
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
${A
#else
        lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
$}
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
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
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
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (OKC_SC1 && p.nc == 1) {
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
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
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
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
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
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
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}
$A template <int L, int NT>
$B template <int L, int NT, bool V32 = false>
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
$B     float4 g32[GP][2];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
${B
      if (V32 && p.qkv32) {
        const float4* gs = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + j) * ((2 * p.Hq + 2 * p.Hkv) * 64) + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
        g32[u][0] = gs[0];
        g32[u][1] = gs[1];
      } else {
$}
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
$B       }
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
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
$A         const float2 gt = __bfloat1622float2(g2[e]);
$B         const float2 gt = (V32 && p.qkv32) ? v32q_g2(g32[u], e) : __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
                                        const bool skip_init_ = false) {
$A #if OKC_UARGS
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
${A
#else
#define UNI(x) (x)
#endif
$}
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
$B   constexpr bool V32 = L == 8 && !FLAT && (MODE & 16) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  const bool HL = L == 8 && OKC_SM90 && p.q8hl != 0 && !M_CL;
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
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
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
$A #if OKC_PFAST
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
$A #endif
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
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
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
$A #if OKC_PFAST
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
$A #endif
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
$A #if OKC_OFF32
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
$A #endif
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
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;
${A
#if OKC_PFASTPR && OKC_OFF32 && !OKC_TMA
$}
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
$A #endif
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
${A
#if OKC_OFF32
$}
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
$A #endif
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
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
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  auto ws_patch = [&](int i, int st) {
""" + _ATT7_CUDA_SHARED_1 + r"""  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
""" + _ATT7_CUDA_SHARED_1 + r"""${A
$}
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
$A   constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2;
$B   constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
  bool q32on = false;
  float q32r[QPASS > 0 ? QPASS : 1][8], kv32r[KPASS > 0 ? KPASS : 1][8];
${A
#if OKC_PDLKV
  if ((!FLAT || OKC_PDLKVFLAT) && __builtin_expect(p.pdlf != 0, 0)) {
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
    if constexpr (!FLAT && (MODE & 8) != 0) {
      if (seq_real_ != seq) {
        __syncthreads();
        return false;
      }
    }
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
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8));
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
              __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col));
        }
      }
    }
    if (split == 0 && (FLAT || !M_CL)) {
      tfor<L * 16, NT>(tid, [&](int e) {
        const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
      });
    }
  } else
#endif
$}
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
$A   q32on = L == 1 && p.qkv32 != nullptr;
$B   q32on = (L == 1 || V32) && p.qkv32 != nullptr;
$B   const int q32ld = L == 1 ? Q32_N : (2 * p.Hq + 2 * p.Hkv) * 64;
  if (q32on) {
#pragma unroll
    for (int ps = 0; ps < QPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3), j = rr >> 4, hh = rr & 15;
$A       const float4* s4 = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + j) * Q32_N + (16 * pair + hh) * 64 + partL * 8);
$B       const float4* s4 = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + j) * q32ld + (16 * pair + hh) * 64 + partL * 8);
      const float4 a = __ldcg(s4), c = __ldcg(s4 + 1);
      q32r[ps][0] = a.x; q32r[ps][1] = a.y; q32r[ps][2] = a.z; q32r[ps][3] = a.w;
      q32r[ps][4] = c.x; q32r[ps][5] = c.y; q32r[ps][6] = c.z; q32r[ps][7] = c.w;
    }
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      if (has_new && rr < L * 4) {
        const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + partL * 8;
$A         const float4* s4 = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + jj) * Q32_N + col);
$B         const float4* s4 = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + jj) * q32ld + col);
        const float4 a = __ldcg(s4), c = __ldcg(s4 + 1);
        kv32r[ps][0] = a.x; kv32r[ps][1] = a.y; kv32r[ps][2] = a.z; kv32r[ps][3] = a.w;
        kv32r[ps][4] = c.x; kv32r[ps][5] = c.y; kv32r[ps][6] = c.z; kv32r[ps][7] = c.w;
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) kv32r[ps][e] = 0.f;
      }
    }
  } else {
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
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
${B
      if (V32 && q32on) {
        const float* g = p.qkv32 + (size_t)(b * L + (e >> 4)) * q32ld + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(g + 32));
      } else {
$}
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
$B       }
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
$A #if OKC_ONETILE && OKC_OFF32 && !OKC_TMA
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
$A #endif
    if (!one) {
$A #if OKC_PREUNR
#pragma unroll
${A
#else
#pragma unroll 1
#endif
$}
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
$A #if OKC_FASTSC
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
${A
#else
      sincosf(ang, &sv, &cv);
#endif
$}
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
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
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
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    float x[8];
    if (q32on) {
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = q32r[ps][e];
    } else {
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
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
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
$A     if (q32on) {
$B     if (q32on && (L == 1 || p.qkf > 0.f)) {
      const float qr = qsc / p.qkf;
#pragma unroll
      for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(q32_bf16r(x[2 * e] * p.qkf) * qr, q32_bf16r(x[2 * e + 1] * p.qkf) * qr);
    }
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
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      if (q32on) {
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = kv32r[ps][e];
      } else {
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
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
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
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
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();
  }
  if constexpr (!FLAT && OKC_FINWARM) {
$A     if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
$B     if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT, V32>(p, b, pair, bp, 0.f, 1);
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
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
    }
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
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
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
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
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];
  if constexpr (!QDIR) {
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
        }
      if (HL) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2, kb = 32 * ks + 16 * hf + 4 * tig;
            const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
            const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
            *reinterpret_cast<uint32_t*>(S.q8l() + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
                pack_e4m3x4_res(lo.x, lo.y, qa8[ks][2 * hf]);
            *reinterpret_cast<uint32_t*>(S.q8l() + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
                pack_e4m3x4_res(hi.x, hi.y, qa8[ks][2 * hf + 1]);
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
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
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
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
$A #if OKC_DSHFL
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
${A
#else
  const uint64_t qdesc0 = desc_sw64(smem_u32(S.q8s) + hk * 4096);
  const uint64_t kdesc0 = desc_sw128(smem_u32(S.k) + hk * 64);
#endif
$}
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
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
$A #if OKC_DSHFL
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      if (HL) {
        const uint64_t qdh = (uint64_t)((512 >> 4) | (2u << 30)) << 32;
        wgmma_m64n64k32_e4m3_ss(s, qdh | (qlo0 + 512u), kd, 1);
        wgmma_m64n64k32_e4m3_ss(s, qdh | (qlo0 + 514u), kd2, 1);
      }
${A
#else
      const uint64_t kd = kdesc0 + (uint64_t)(st * (STAGE_BYTES >> 4));
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 2, kd + 2, 1);
      if (HL) {
        wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 512, kd, 1);
        wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 514, kd + 2, 1);
      }
#endif
$}
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
      if (HL) {
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 8192), desc_sw128(kaddr), 1);
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 8192 + 32), desc_sw128(kaddr + 32), 1);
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
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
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
    const int t0 = start + i * TILE;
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
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
$A #if OKC_LAZYMAX
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
${A
#else
    mlo = quad_max(mlo) * ssc;
    mhi = quad_max(mhi) * ssc;
#endif
$}
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
    if constexpr (TURN && OKC_TURN == 2) {
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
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
#define EXQ(x, q) ex2(x)
        bool rchk = chk;
#pragma unroll 1
        for (;;) {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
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
              rchk = false;
            }
          }
        }
        }
#undef EXQ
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
    }
    PROF_MARK(5);
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
      ++cnt2;
    }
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
${A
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
$}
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
  if (do_red) {
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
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
  constexpr bool MRG2 = OKC_MERGE2;
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    DBG(4);
  } else if (!FLAT && M_COOP) {
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
    int R = fdiv_i(L * 16 + nact - 1, nact);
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
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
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
$A #if OKC_FIN1
$A #pragma unroll 1
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
${A
#else
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#endif
$}
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
$A       const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
$B       const bool g32on = V32 && p.qkv32;
$B       const uint4 graw = act && !g32on ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
${B
      float4 g32[2];
      if (g32on) {
        const float4* gs = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + j) * ((2 * p.Hq + 2 * p.Hkv) * 64) + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
        g32[0] = act ? gs[0] : make_float4(0.f, 0.f, 0.f, 0.f);
        g32[1] = act ? gs[1] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
$}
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
""" + _ATT7_CUDA_SHARED_2 + r"""      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
    const int mine = end - start;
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
$A     fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
$B     fin_nc1<L, NT, V32>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
$A       const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
${B
      const bool g32on = V32 && p.qkv32;
      const uint4 graw = g32on ? make_uint4(0, 0, 0, 0) : *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      float4 g32[2];
      if (g32on) {
        const float4* gs = reinterpret_cast<const float4*>(p.qkv32 + (size_t)(b * L + j) * ((2 * p.Hq + 2 * p.Hkv) * 64) + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
        g32[0] = gs[0];
        g32[1] = gs[1];
      }
$}
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
""" + _ATT7_CUDA_SHARED_2 + r"""      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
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
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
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
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
$A #if OKC_TCHUNK
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
$A #endif
    int start = lo + split * chunk;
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
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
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
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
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
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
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
    if (fpart && p.B > 32) {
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
    } else if (fpart) {
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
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
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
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
  if (SEGK > 0 && !fpart) {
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
${A
#if OKC_DYN
      for (int k = 0; k < 16; ++k) {
        mbar_init_n(&S.dqf[k], 1);
        mbar_init_n(&S.dqe[k], Cfg<L, FLAT>::NT / 32);
      }
#endif
$}
      mbar_fence_init();
    }
  }
  if (threadIdx.x == 0 && !fpart) {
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
  if (!fpart) __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(41);
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
  };
${A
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
$}
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
${A
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 1>());
#else
$}
      run_segments(std::integral_constant<int, 1>());
$A #endif
    } else {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
${A
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 2>());
#else
$}
      run_segments(std::integral_constant<int, 2>());
$A #endif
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
// A plain launch (not flat, not coop, not a cluster) that fits in one wave gets dynamic smem padded to OKC_PAD1, so at
// most one CTA fits per SM. Launched under PDL beside the qkv GEMM, its CTAs are otherwise packed two or three per SM onto
// the few SMs the GEMM leaves free, and the latency-bound tiles slow down (B: D1s). A keeps its plain launches unpadded.
$A #define OKC_PAD1 0
$B #define OKC_PAD1 118784
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
${A
#if OKC_PDLKV && !OKC_PDLKVFLAT
  p.pdlf = (pdl && !p.flat) ? 1 : 0;
#else
$}
  p.pdlf = pdl ? 1 : 0;
$A #endif
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  typedef void (*KernFn)(const Params);
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
$A #if OKC_ONE
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
$A #endif
$A #if OKC_SPEC
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
$A #endif
$B   static KernFn kv[4] = {nullptr, nullptr, nullptr, nullptr}, kv1[4] = {nullptr, nullptr, nullptr, nullptr};
$B   static int occ_v = 0, occ_v1 = 0;
  if (!init) {
${B
    if constexpr (L == 8) {
      kv[1] = attn_kernel<L, false, 17>; kv[3] = attn_kernel<L, false, 19>;
      kv1[1] = attn_kernel<L, false, 21>; kv1[3] = attn_kernel<L, false, 23>;
      for (int m = 1; m < 4; m += 2) {
        cudaFuncSetAttribute(kv[m], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
        cudaFuncSetAttribute(kv1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
      }
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_v, kv[3], Cfg<L, false>::NTX, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_v1, kv1[3], Cfg<L, false>::NTX, sm_n);
    }
$}
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : std::max(sm_n, OKC_PAD1));
$A #if OKC_ONE
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
$A #endif
$A #if OKC_SPEC
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, std::max(sm_n, OKC_PAD1));
    }
$A #endif
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
$A #if OKC_ONE
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
$A #endif
$A #if OKC_SPEC
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
$A #endif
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
$A #if OKC_ONE
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
$A #endif
$A #if OKC_SPEC
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
$A #endif
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
$A #if OKC_ONE
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
$A #endif
$A #if OKC_SPEC
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
${A
#endif
$}
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
${B
  }
  if (L == 8 && p.qkv32) {
    const int m = kern == kn[1] ? 1 : kern == kn[3] ? 3 : kern == kn1[1] ? 5 : kern == kn1[3] ? 7 : 0;
    TORCH_CHECK(m != 0 && !p.flat && !cl, "V32Q: qkv32 with a launch mode that has no FP32 build");
    KernFn kf = (m & 4) ? kv1[m & 3] : kv[m & 3];
    if ((m & 3) == 3 && OKC_COOPGUARD && (long long)grid.x * grid.y * grid.z > (long long)((m & 4) ? occ_v1 : occ_v) * nsm) {
      q.coop = 0;
      kf = (m & 4) ? kv1[1] : kv[1];
    }
    kern = kf;
$}
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];
  const int smx = (OKC_PAD1 > sm && !p.flat && !q.coop && !cl && (long long)grid.x * grid.y * grid.z <= nsm) ? OKC_PAD1 : sm;
  if (cl || pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : smx;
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
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, smx, stream>>>(q);
  }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
${A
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
$}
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
         int64_t tma, std::optional<torch::Tensor> qkv32, double qkf) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv32 = (qkv32.has_value() && qkv32->numel()) ? qkv32->data_ptr<float>() : nullptr;
  p.qkf = (float)qkf;
  TORCH_CHECK(!p.qkv32 || (L == 1 && Hq == 16 && Hkv == 2 && qkv32->dim() == 2 && qkv32->size(0) == B &&
$A                           qkv32->size(1) == Q32_N && qkv32->is_contiguous() && qkf > 0), "_q32: qkv32");
${B
                          qkv32->size(1) == Q32_N && qkv32->is_contiguous() && qkf > 0) ||
              (L == 8 && !flat && cs <= 1 && Hq == 16 && Hkv == 2 && qkv32->dim() == 2 && qkv32->size(0) == B * L &&
               qkv32->size(1) == (2 * Hq + 2 * Hkv) * 64 && qkv32->is_contiguous()), "_q32 / V32Q: qkv32");
$}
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
  p.ld_qkv = (int)qkv.size(-1);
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
  p.q8hl = (L == 8 && major >= 9) ? (int)((tma >> 17) & 1) : 0;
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
ATT7_CUDA_SRC = _variant(_ATT7_CUDA_TEMPLATE, 'A')
ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma, std::optional<torch::Tensor> qkv32, double qkf);
"""
# ---- att7 build and per-T launch plan, set 1
_ATT7 = None
ATT7_PDLKV = False
Q8HL = 1  # e4m3 hi + lo residual queries at L 8 (V1 full): our h was 4.5-7% off the reference there (push3route_1104)

def _att7_build(pdlkv):
  import os
  from torch.utils.cpp_extension import load_inline
  major, minor = torch.cuda.get_device_capability()
  arch = f'{major}{minor}' + ('a' if major >= 9 else '')
  os.environ['TORCH_CUDA_ARCH_LIST'] = f'{major}.{minor}' + ('a' if major == 9 else '')
  return load_inline(name=f"muse_att_v298w1{('_pdlkv' if pdlkv else '')}_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC, functions=['run'], extra_cuda_cflags=['-DOKC_QDIRECT=0', '-DOKC_PK2=0', '-DOKC_W0ENABLE=1', '-O3', f'-DOKC_SM90={(1 if major >= 9 else 0)}', '--expt-relaxed-constexpr'] + (['-DOKC_PDLKV=1'] if pdlkv else []), verbose=False)

def _att7():
  global _ATT7
  if _ATT7 is None:
    _ATT7 = _att7_build(ATT7_PDLKV)
  return _ATT7
_WS7 = {}
_NUM_SMS7 = {}
LOG2E = 1.4426950408889634

def _build(tag='', flags=()):
  from torch.utils.cpp_extension import load_inline
  major, minor = torch.cuda.get_device_capability()
  arch = f'{major}{minor}' + ('a' if major >= 9 else '')
  return load_inline(name=f'okc_attn_v298{tag}_{arch}', cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=['run'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', f'-DOKC_SM90={(1 if major >= 9 else 0)}', '--expt-relaxed-constexpr', *flags], verbose=False)


def _workspace7(n_rows, device):
  key = str(device)
  ws = _WS7.get(key)
  if ws is None or ws[0].numel() < n_rows * 64:
    n = max(n_rows, 1 << 15)
    ws = torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.int32, device=device)
    _WS7[key] = ws
  return ws

def _num_sms7(device):
  key = str(device)
  if key not in _NUM_SMS7:
    _NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
  return _NUM_SMS7[key]
_TUNED7 = {(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1), (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252)}
OKC_FLATCOOP = 1
OKC_PDL = 0
OKC_PLAIN8 = 1
OKC_F2 = 0
OKC_S2 = 0
OKC_W0_L1 = 1024
OKC_W0_PR = 1024
OKC_W0_L8 = 1135

def _plan7(B, pairs, L, window, max_pages, P, device):
  sms = _num_sms7(device)
  target = 2 * sms
  if not window and 1 < B <= 512:
    ft = sms if L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9 else target
    return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
  keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
  tiles = max(1, (keys_max + 63) // 64)
  reqs = B * pairs
  if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
    target = sms
  if not window:
    if L == 8:
      n = max(1, min(tiles, target * 21 // 22 // reqs))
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
    limit = sms * 15 // 16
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
    cur = torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device), torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)
    _CL7[key] = cur
  return cur
# ---- MoE expert MLP CUDA template (okc_run, NVFP4 W4A16): A = dl_okc_moe (T 8, 128, 256), B = glue_moe, C
_MOE_CUDA_SHARED_1 = r"""      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
${A
#if OKC_XPF
    if (!PB) {
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
$}
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
"""
_MOE_CUDA_SHARED_2 = r"""    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
"""
_MOE_CUDA_SHARED_3 = r"""#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
$}
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
"""
_MOE_CUDA_SHARED_4 = r"""#if OKC_EPI4
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(okc_silu_t(gt) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#else
$}
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
$A           st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(okc_silu_t(gt) * up)));
$BC           st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
$A #endif
    nwc0 = nwn0; nwc1 = nwn1;
"""
_MOE_CUDA_TEMPLATE = r"""
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
$A #ifndef OKC_DEBUG
#define OKC_DEBUG 0
${BC
#define OKC_USE_TMA 1
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
$}
$B #ifndef OKC_B4FIN
$B #define OKC_B4FIN 0
$AB #endif
${A
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFC
#define OKC_WGSFC 0
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_WGSASK
#define OKC_WGSASK 0
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1
$}
$B #ifndef B4_EARLY_Y
$B #define B4_EARLY_Y 1
$AB #endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
$A #ifndef OKC_WGMIN
#define OKC_WGMIN 9
${A
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
$}
#define OKC_XPRE 1
${A
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
$}
#define FAST1_ARCH 1
${A
#else
#define FAST1_ARCH 0
#endif
$}
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
$A #ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
$A #endif
$A #ifndef OKC_DYN
#define OKC_DYN 1
$A #endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
$A #ifndef OKC_TDYN
#define OKC_TDYN 0
$A #endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
$A #ifndef OKC_FT_T
#define OKC_FT_T 64
$A #endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
$A #ifndef OKC_BIGM
#define OKC_BIGM 64
${A
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
$}
#define OKC_XPF 0
$A #endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
${A
#ifndef OKC_SPF
#define OKC_SPF 0
#endif
#ifndef OKC_FATSTATIC
$}
#define OKC_FATSTATIC 1
$A #endif
$A #ifndef OKC_FCOST
#define OKC_FCOST 40
${A
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
$}
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
${A
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
$}
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
${A
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0
#endif
#ifndef OKC_WGSX
$}
#define OKC_WGSX 0
${A
#endif
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0
#endif
$}
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
${A
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1
#endif
#if OKC_FDIV
$}
#define SILU_DIV(a, b) __fdividef((a), (b))
${A
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
__device__ __forceinline__ float okc_silu_t(float x) {
  float th; const float hx = 0.5f * x;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hx));
  return fmaf(hx, th, hx);
}
$}
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
${A
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_W64S
#define OKC_W64S 0
#endif
#ifndef OKC_KPERM3
#define OKC_KPERM3 0
#endif
#ifndef OKC_W64
#define OKC_W64 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
$}
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
${A
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
$}
#define OKC_WSNR 4
${A
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
$}
#define OKC_NOLOAD 0
${A
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
$}
namespace okc {
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);
$C #define TIDX ((int)((threadIdx.x + NT) % NTL))
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
$A #ifndef OKC_SKT
#define OKC_SKT 8
${A
#endif
$}
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int XP_SK = HD + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr int NST = 3;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
$A   int trig;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
${A
#if OKC_SPF
  const unsigned char* spf_addr;
  unsigned spf_lines;
#endif
$}
  unsigned long long* dbg;
$B   float* sspart;
};
struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[4];
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];
#endif
#if OKC_WGS
  int wgr[4];
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
${A
#if OKC_WGSDFL
  int wdfl;
#endif
$}
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
$A __device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
${A
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
$}
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
$AB #define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
$C #define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
$A #if OKC_DQ7
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
$A #endif
$A #if OKC_DQIMAD
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
${A
#else
  r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}
template <bool ODD>
__device__ __forceinline__ void dq4w64(uint32_t q0, uint32_t q1, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  if (ODD) {
    r0 = q1 & M; r1 = (q1 * 64u) & M; r2 = __funnelshift_l(q1, q1, 28) & M;
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(r3) : "r"(q0 * 64u), "r"(__funnelshift_l(q1, q1, 26)), "n"(M));
  } else {
    r0 = q0 & M; r1 = (q0 * 16u) & M; r2 = __funnelshift_l(q0, q0, 26) & M;
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(r3) : "r"(q0 * 32u), "r"(q1 * 8u), "n"(M));
  }
}
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
$}
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
$AB   const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
$C   const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
${A
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = threadIdx.x;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
}
$}
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
$A       float v = okc_silu_t(gt) * up;
$BC       float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
${A
#else
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
$}
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
${A
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
$}
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
$AB   if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
${A
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
$}
$C   if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
$AB   const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
$C   const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
${A
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
$}
  const int egg = (tid & 31) >> 2;
$A #endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
""" + _MOE_CUDA_SHARED_1 + r"""#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
${A
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
$}
""" + _MOE_CUDA_SHARED_2 + r"""${A
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
$}
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
${A
""" + _MOE_CUDA_SHARED_3 + r"""${A
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
$}
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
$A #endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
${A
""" + _MOE_CUDA_SHARED_4 + r"""    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
$AB   const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
$C   const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
${A
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
$}
  const int egg = (tid & 31) >> 2;
$A #endif
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
""" + _MOE_CUDA_SHARED_1 + r"""${A
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
$}
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
$A #endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
$A #if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
$A #endif
""" + _MOE_CUDA_SHARED_2 + r"""$A #if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
${A
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
""" + _MOE_CUDA_SHARED_3 + r"""$A #if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
${A
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
$}
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
${A
""" + _MOE_CUDA_SHARED_4 + r"""  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif
${A
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
$}
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
$AB   if (threadIdx.x == 0) {
$C   if (TIDX == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
${A
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
$}
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
${A
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
$}
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
$A #endif
  }
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
$A #if OKC_WGALU
      const uint32_t K92 = 0x6D806D80u;
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
${A
#else
      const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
      const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
$}
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
$A #if OKC_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
$A #endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
$A #if OKC_NW == 8
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
$A #endif
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
$AB   const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
$C   const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
$A #if OKC_FATSTATIC
  int u = blockIdx.x;
  (void)ctr;
${A
#else
  if (tid == 0) S.unit = atomicAdd(ctr, 1);
  CTA_SYNC();
  int u = S.unit;
  CTA_SYNC();
#endif
$}
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
${A
#else
  auto is_nat = [&](int j) { (void)j; return false; };
#endif
$}
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
$A #if OKC_FATSTATIC
    const int un = u + gridDim.x;
${A
#else
    if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
    CTA_SYNC();
    const int un = S.unit_next;
#endif
$}
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
$A #endif
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
  if (OKC_FATSTATIC && S.njF > 0) {
$AB     if (threadIdx.x == 0) S.preissued = 0;
$C     if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  const int n = min(OKC_EARLYN, v1 - v0);
$AB   if (threadIdx.x == NT - 32) {
$C   if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
${A
#else
  const int n = min(OKC_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
$}
}
#if OKC_WS
${A
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
$}
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
${A
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
$}
#define OKC_WSRF 0
$A #endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
$AB   const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
$C   const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
$A #if OKC_WSB && OKC_WSBL
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
$A #endif
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
$A #if OKC_WSB && OKC_WSBL == 2
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
$A #endif
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
${A
#if !OKC_WGS
        if (i == 0) DBG(7);
#endif
$}
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
${A
#if !OKC_WGS
    if (!PB && i == 0) DBG(6);
#endif
$}
    const unsigned char* slot = ring + sl * UNIT_BYTES;
${A
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
$}
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
$A #endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
$A #if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
$A #endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
${A
#if OKC_W64S
        if (st & 1) dq4w64<true>(ww[st & 2], ww[(st & 2) + 1], r0, r1, r2, r3);
        else dq4w64<false>(ww[st & 2], ww[(st & 2) + 1], r0, r1, r2, r3);
#else
$}
        dq4(ww[st], r0, r1, r2, r3);
${A
#endif
#if OKC_NACC == 4
$}
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
${A
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
$}
      }
    }
$A #if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
${A
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_WSB
$}
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
${A
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
$}
  }
$A #if OKC_WSB && OKC_WSBL
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
$A #if OKC_WSBL == 2
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
${A
#else
    (void)lgs; (void)lnw0; (void)lnw1;
    const float gsc = p.gsB[ce] * TWO62;
    const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
$}
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
$A #endif
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
$AB   const int lane = threadIdx.x & 31;
$C   const int lane = TIDX & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
$A           st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(okc_silu_t(gt) * up)));
$BC           st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();
}
#endif
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
#if OKC_WGS
$A #ifndef OKC_WGSNX
#define OKC_WGSNX 3
$A #endif
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
${A
#if OKC_WGSDFL
constexpr size_t WGS_DFLF = (size_t)WGS_SLOTS * 4 * WGS_FIXW;
constexpr uint32_t WGS_DFLE = 0xFFFFFFFFu;
__device__ __forceinline__ float* wgs_dfl(const Params& p) { return p.ybuf + (size_t)EMAX * HD + WGS_FIXF; }
#endif
#ifndef OKC_WGSA
#define OKC_WGSA 112, 125, 133, 149, 160, 175, 187, 200
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100, 114, 122, 134, 144, 159, 168, 180
#endif
$}
$BC #define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
$BC #define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
${A
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0
#endif
#ifndef OKC_WGSREORD
$}
#define OKC_WGSREORD 1
$A #endif
$A #ifndef OKC_GATHB
#define OKC_GATHB 8
${A
#endif
#ifndef OKC_WGSWE
#define OKC_WGSWE 0
#endif
#ifndef OKC_WGSPR
$}
#define OKC_WGSPR 1
$A #endif
$A #ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2
${A
#endif
#ifndef OKC_WGSDFL
#define OKC_WGSDFL 0
#endif
#ifndef OKC_WGSDFLB
#define OKC_WGSDFLB 0
#endif
#ifndef OKC_WGSFCI
$}
#define OKC_WGSFCI 3
$A #endif
$A #ifndef OKC_WGSGS
#define OKC_WGSGS 2
${A
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0
#endif
$}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
${A
#if OKC_WGSASK
static_assert(OKC_WGSASK == 2, "WGSASK: only bit 1 (phase B) in this copy");
static_assert(!OKC_DEBUG, "WGSASK uses bar 20 (the debug stamps use 19..21)");
static_assert(OKC_WGSFINSS, "WGSASK bit 1: the norm in the final, y = d x w");
constexpr int BZ = 20;
__device__ __forceinline__ void ask_mbar_wait(uint64_t* bar, uint32_t parity) {
  for (uint32_t it = 0;; ++it) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
    if (it == (1u << 26)) __trap();
  }
}
__device__ __forceinline__ void ask_spin_ge(const int* a, int v) {
  for (uint32_t it = 0; ld_acquire(a) < v; ++it) {
    if (it == (1u << 22)) __trap();
    __nanosleep(64);
  }
}
#endif
$}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
$A #endif
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
${A
#if OKC_WGSDFL
__device__ void wgs_dfl_roles(Smem& S);
#endif
$}
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
$AB   if ((threadIdx.x & 31) != 0) return;
$C   if ((TIDX & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
${A
#if OKC_WGSDFL
      if (pb == 0 && i == min(WGS_NS, g1 - g0) - 1) wgs_dfl_roles(S);
#endif
$}
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
$A #if OKC_WGSPR
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
$AB   if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
$C   if ((TIDX & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
${A
#endif
$}
  WS_JOIN();
$AB   if ((threadIdx.x & 31) != 0) return;
$C   if ((TIDX & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
${A
#if OKC_WGSASK & 2
  bool zr = false;
  auto zrel = [&]() {
    if (zr) return;
    zr = true;
    ask_mbar_wait(S.bars + BZ, 0);
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.ctr + 6), "r"(1) : "memory");
  };
#endif
$}
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
${A
#if OKC_WGSASK & 2
    if (pb) {
      zrel();
      if (g1 > g0) ask_spin_ge(p.ctr + 6, (int)gridDim.x);
    }
#endif
$}
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
${A
#if OKC_WGSASK & 2
      if (n == WGS_NX) zrel();
#endif
$}
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
      }
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
$AB   const int tid = threadIdx.x, nj = S.njF + S.njS;
$C   const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
$A #if OKC_GATHB
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
$A #if OKC_KPERM3
${AB
          {
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
$}
$A #else
$AC           v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
$A #endif
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
${A
#else
  static_assert(!OKC_KPERM3, "KPERM3 needs the batched gather (OKC_GATHB > 0)");
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
      const int ntt = (cnt + 7) >> 3;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
      for (int kc = tid; kc < HD / 8; kc += NT) {
        const uint4 v = __ldg(src + kc);
        dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
      }
    }
  }
#endif
$}
  CTA_SYNC();
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
${A
#if OKC_WGSASK & 2
__device__ __forceinline__ void red_add_f32(float* a, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(a), "f"(v) : "memory");
}
#endif
template <bool PB, bool ADD = false>
$}
$BC template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
$AB   const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
$C   const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
$A         const float v = okc_silu_t(gt) * up;
$BC         const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
$A #if OKC_WGSFINSS
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
${A
#if OKC_WGSASK & 2
        if (ADD) {
          red_add_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
          red_add_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
          continue;
        }
#endif
$}
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
${A
#else
    float sq[2];
    epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
$}
${B
#if OKC_B4FIN
    {
      float q0 = 0.f, q1 = 0.f;
      if (tok0 < cnt) { const float a = d4[0] * w0, b = d4[2] * w1; q0 = a * a + b * b; }
      if (tok0 + 1 < cnt) { const float a = d4[1] * w0, b = d4[3] * w1; q1 = a * a + b * b; }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
      }
      if (g == 0) {
        if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
        if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
      }
    }
$}
$AB #endif
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
$AB   const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
$C   const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
$AB   const int tid = threadIdx.x, lane = tid & 31;
$C   const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;
$A #if OKC_WGSDESC0
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
$A #endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
$A #if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
${A
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE;
#endif
$}
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
$A #if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
${A
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
$}
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
${A
#if OKC_KPERM3
    static_assert(OKC_WGSSC2, "KPERM3 reads the [j][h] scale layout");
    const uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#else
$}
$AC     uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
$A #endif
$B     const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
$AC       const uint2 scg = scn;
$B       const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
$A #if !OKC_KPERM3
$AC         scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
$A #endif
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
$BC           const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
${A
#if OKC_W64
          if (js & 1) dq4w64<true>((js & 2) ? cwg.z : cwg.x, (js & 2) ? cwg.w : cwg.y, r0, r1, r2, r3);
          else dq4w64<false>((js & 2) ? cwg.z : cwg.x, (js & 2) ? cwg.w : cwg.y, r0, r1, r2, r3);
#else
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
$}
          dq4(q, r0, r1, r2, r3);
$A #endif
$A #if OKC_WGSSC2
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
${A
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
$}
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
${A
#if OKC_WGSASK & 2
  if (PB && slot >= 0) {
    const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<true, true>(p, S, j, r16, nt, d[nt]);
    return;
  }
#endif
#if OKC_WGSDFL
  int dr = 0;
  if (!PB && slot >= 0 && (s0 == 0) != (s1 == 16)) {
    int r;
    for (uint32_t dwait = 0;;) {  // bounded (rule 8): 2^26 unsuccessful polls, then __trap()
      asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(r) : "r"(smem_u32(&S.wdfl)) : "memory");
      if (__all_sync(0xffffffffu, r & (1 << 30))) break;
      if (++dwait == (1u << 26)) __trap();
    }
    dr = (s0 == 0 ? r : r >> 2) & 3;
  }
  if (dr & 1) {
    float* fd = wgs_dfl(p) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    if (!(dr & 2)) {
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          w[k] = __float_as_uint(d[nt][k]);
          w[k] = w[k] == WGS_DFLE ? 0x7FFFFFFFu : w[k];
        }
        asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"l"(fd + nt * 512), "r"(w[0]), "r"(w[1]),
                     "r"(w[2]), "r"(w[3]) : "memory");
      }
      return;
    }
    for (uint32_t pwait = 0;;) {  // bounded (rule 8): 2^22 unsuccessful polls, then __trap()
      uint32_t v[NTT][4], e = 0;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(v[nt][0]), "=r"(v[nt][1]), "=r"(v[nt][2]), "=r"(v[nt][3]) : "l"(fd + nt * 512) : "memory");
#pragma unroll
        for (int k = 0; k < 4; ++k) e |= v[nt][k] == WGS_DFLE;
      }
      if (__all_sync(0xffffffffu, !e)) {
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] += __uint_as_float(v[nt][k]);
        break;
      }
      if (++pwait == (1u << 22)) __trap();
      __nanosleep(64);
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("st.global.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"l"(fd + nt * 512), "r"(WGS_DFLE) : "memory");
  } else
#endif
$}
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
${A
#if OKC_WGSASK & 2
    const int slot = (s1 - s0 == 16) ? -1 : PB ? 0 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
#else
$}
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
$A #endif
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
$A #if OKC_FT_T > 8
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
$A #endif
$A #if OKC_FT_T > 32
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
$A #endif
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
${A
#if OKC_WGSDFL
  S.wdfl = 0;
#endif
$}
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
${A
#if OKC_WGSDFL
__device__ __noinline__ void wgs_dfl_roles(Smem& S) {
  const int nj = S.njF + S.njS, G = gridDim.x, c = blockIdx.x;
  const int g0 = S.wgr[0], g1 = S.wgr[1];
  const uint32_t tot = S.wtot;
  int r = 0;
  if (g1 > g0) {
    if ((g1 & 15) && g0 <= (g1 & ~15)) {
      const int g1n = c + 2 >= G ? (nj << 9) : wgs_stage_at(S, nj, 0, tot * (uint32_t)(c + 2) / (uint32_t)G);
      if (g1n >= (g1 | 15) + 1) {
        const int cu = wgs_cost(0, S.jC[g1 >> 9]), sh = g1 & 15;
        const int en = (g1n & 15) ? wgs_cost(0, S.jC[(g1n - 1) >> 9]) * (g1n & 15) : 0;
        r |= 1 | (cu * sh > cu * (16 - sh) + en + OKC_WGSDFLB ? 2 : 0);
      }
    }
    if ((g0 & 15) && g1 >= (g0 | 15) + 1) {
      const int g0p = wgs_stage_at(S, nj, 0, tot * (uint32_t)(c - 1) / (uint32_t)G);
      if (g0p <= (g0 & ~15)) {
        const int cu = wgs_cost(0, S.jC[g0 >> 9]), sh = g0 & 15;
        const int en = (g1 & 15) ? wgs_cost(0, S.jC[(g1 - 1) >> 9]) * (g1 & 15) : 0;
        r |= 4 | (cu * sh > cu * (16 - sh) + en + OKC_WGSDFLB ? 0 : 8);
      }
    }
  }
  asm volatile("st.volatile.shared.u32 [%0], %1;\n" ::"r"(smem_u32(&S.wdfl)), "r"(r | (1 << 30)) : "memory");
}
#endif
$}
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
$A #if OKC_FATSTATIC
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
${A
#else
  const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
$}
}
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
$AB   const int tid = threadIdx.x;
${A
#if OKC_SPF
  if (p.spf_lines && (tid >> 5) == (int)(NTL >> 5) - 1) {
#pragma unroll 1
    for (unsigned i = blockIdx.x * 32u + (unsigned)(tid & 31); i < p.spf_lines; i += gridDim.x * 32u)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.spf_addr + (size_t)i * 128));
  }
#endif
$}
$C   const int tid = TIDX;
  DBG(0);
$A   if (p.trig) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
$A #if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
$A #endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
${A
#else
    uint32_t m = 0;
    for (int i = ln; i < p.M * 8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
$}
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
$A #if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
$A #endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
$A #if OKC_XPF2
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
$A #endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if !FAST1_ON
$A #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
${A
#if OKC_WGSASK & 2
    mbar_init(S.bars + BZ, NW);
#endif
$}
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
${A
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
$}
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
$A #endif
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  wgs_gather(p, S);
  DBG(7);
${A
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
$}
  WS_JOIN();
  DBG(6);
${A
#if OKC_WGSASK & 2
  {
    const int b0 = S.wgr[2], b1 = S.wgr[3];
    if ((b1 & 15) != 0 && b1 > b0) {
      const int j = b1 >> 8, ub = (b1 >> 4) & 15, cnt = S.jC[j];
      float4* yz = reinterpret_cast<float4*>(p.ybuf + (size_t)S.jS[j] * HD + ub * 256);
      for (int i = tid; i < cnt * 64; i += NT) yz[(size_t)(i >> 6) * (HD / 4) + (i & 63)] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncwarp();
    if ((tid & 31) == 0) mbar_arrive1(S.bars + BZ);
  }
#endif
$}
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
${A
#if OKC_WGSASK & 2
    if (i0 == 2) p.ctr[6] = 0;
#endif
$}
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
$AC #if OKC_WGS && OKC_WGSFINSS
${B
#if OKC_WGS && OKC_B4FIN
  {
    static_assert(NT == 512 && NW == 16, "B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    constexpr int SEG = 1024, NSEG = HD / SEG;
    for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
      const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
#if B4_EARLY_Y
      float2 yv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tk * 8 + sl];
        yv[sl] = q >= 0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col)) : make_float2(0.f, 0.f);
      }
#endif
      {
        const int sl = warp >> 1, hh = warp & 1;
        const int q = S.pos[tk * 8 + sl];
        float v = 0.f;
        if (q >= 0) {
          const float4 a = __ldcg(reinterpret_cast<const float4*>(p.sspart + (size_t)q * 256 + hh * 128 + lane * 4));
          v = (a.x + a.y) + (a.z + a.w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
      }
      CTA_SYNC();
      float2 acc = make_float2(0.f, 0.f);
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tk * 8 + sl];
        if (q >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + 1e-8f);
#if B4_EARLY_Y
          const float2 v = yv[sl];
#else
          const float2 v = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col));
#endif
          acc.x += r * v.x; acc.y += r * v.y;
        }
      }
      *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
      CTA_SYNC();
    }
  }
#elif OKC_WGS && OKC_WGSFINSS
$}
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
${A
#if OKC_WGSFC
      float wv[8];
      float4 ya[8], yb[8];
#endif
$}
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
${A
#if OKC_WGSFC
        wv[sl] = 0.f;
#endif
$}
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
${A
#if OKC_WGSFC
          wv[sl] = __ldcg(p.topk_w + tk * 8 + sl);
          ya[sl] = a; yb[sl] = b;
#endif
$}
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
${A
#if OKC_WGSFC
          const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4 a = ya[sl], b = yb[sl];
#else
$}
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
$A #endif
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
    }
  }
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
#if OKC_FINPF
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
#endif
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);
}
${A
#if OKC_SPF
__global__ void spf_read_k(const uint4* a, uint4* o, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = __ldcg(a + i);
}
#endif
$}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
${A
#if OKC_SPF
#include <unistd.h>
static int g_spf_mode = 0, g_spf_ok = 0;
static unsigned long long g_spf_va[2] = {0, 0};
static unsigned g_spf_sz[2] = {0, 0};
static unsigned long long g_spf_pva[2] = {0, 0};
static unsigned g_spf_psz[2] = {0, 0};
static int g_spf_pbad[2] = {-1, -1};
static int okc_host_readable_n(unsigned long long v, long n, int on_err) {
  if (v < 0x10000) return 0;
  int fd[2];
  if (pipe(fd) != 0) return on_err;
  const long r = write(fd[1], reinterpret_cast<const void*>(v), n);
  close(fd[0]); close(fd[1]);
  return r == n;
}
static int okc_host_readable(unsigned long long v) { return okc_host_readable_n(v, 8, 1); }
static const void* okc_spf_sym(int b) {
  return b ? (const void*)okc::moe_fused<true> : (const void*)okc::moe_fused<false>;
}
static int okc_spf_locate(int b, unsigned long long* q_out, unsigned long long* d_out, unsigned long long* va_out,
                          unsigned* sz_out) {
  *va_out = 0; *sz_out = 0;
  cudaFuncAttributes fa;
  const cudaError_t e0 = cudaFuncGetAttributes(&fa, okc_spf_sym(b));
  cudaFunction_t f = nullptr;
  const cudaError_t e = cudaGetFuncBySymbol(&f, okc_spf_sym(b));
  if (e0 != cudaSuccess || e != cudaSuccess) (void)cudaGetLastError();
  if (e0 != cudaSuccess || e != cudaSuccess || !f || !okc_host_readable_n((unsigned long long)f, 64 * 8, 0)) return -1;
  const unsigned long long* q = reinterpret_cast<const unsigned long long*>(f);
  const unsigned long long sz = q[7] & 0xffffffffull;
  if (q_out) for (int i = 0; i < 64; ++i) q_out[i] = q[i];
  unsigned long long d[32] = {0};
  const int d_rd = okc_host_readable_n(q[12], 32 * 8, 0);
  if (d_rd) for (int i = 0; i < 32; ++i) d[i] = reinterpret_cast<const unsigned long long*>(q[12])[i];
  if (d_out) for (int i = 0; i < 32; ++i) d_out[i] = d[i];
  const unsigned long long va = d[12];
  int bad = 0;
  if (!(sz != 0 && (q[7] >> 32) == sz)) bad |= 1;
  if (!d_rd) bad |= 2;
  if (!(d[13] == va && d[27] == va)) bad |= 4;
  if (!(va >= (1ull << 32) && va < (1ull << 48) && (va & 127) == 0)) bad |= 8;
  if (!(d[10] == d[14] && d[14] <= va && d[14] < (1ull << 30) && ((va - d[14]) & 0xFFFFull) == 0)) bad |= 16;
  if (!(d[8] == d[11] && d[8] >= sz && d[8] < (1ull << 30))) bad |= 32;
  if (!bad && okc_host_readable(va)) bad |= 64;
  if (!bad) { *va_out = va; *sz_out = (unsigned)sz; }
  return bad;
}
void okc_set_spf(int64_t mode) { g_spf_mode = (int)mode; }
void okc_spf_arm(int64_t mask) { g_spf_ok = (int)(mask & 3); }
void okc_spf_init() {
  for (int b = 0; b < 2; ++b) g_spf_pbad[b] = okc_spf_locate(b, nullptr, nullptr, &g_spf_pva[b], &g_spf_psz[b]);
}
std::vector<int64_t> okc_spf_prod() {
  std::vector<int64_t> r;
  for (int b = 0; b < 2; ++b) { r.push_back((int64_t)g_spf_pva[b]); r.push_back((int64_t)g_spf_psz[b]); r.push_back(g_spf_pbad[b]); }
  return r;
}
std::vector<int64_t> okc_spf_info() {
  std::vector<int64_t> r;
  for (int b = 0; b < 2; ++b) {
    g_spf_va[b] = 0; g_spf_sz[b] = 0;
    unsigned long long q[64] = {0}, d[32] = {0}, va = 0;
    unsigned sz = 0;
    const int bad = okc_spf_locate(b, q, d, &va, &sz);
    if (bad < 0) { for (int i = 0; i < 100; ++i) r.push_back(-1); continue; }
    for (int i = 0; i < 64; ++i) r.push_back((int64_t)q[i]);
    for (int i = 0; i < 32; ++i) r.push_back((int64_t)d[i]);
    r.push_back((int64_t)va);
    r.push_back(bad);
    r.push_back(0);
    r.push_back(bad ? 1 : 0);
    if (!bad) { g_spf_va[b] = va; g_spf_sz[b] = sz; }
  }
  return r;
}
void okc_spf_read(int64_t va, torch::Tensor out) {
  okc::spf_read_k<<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const uint4*>(va),
                                                                    reinterpret_cast<uint4*>(out.data_ptr()), (int)(out.numel() / 16));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
$}
static int g_okc_pdl = 0;
$A void okc_set_pdl(int64_t on) { g_okc_pdl = on ? (on == 2 ? 2 : 1) : 0; }
$BC void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
${A
#if OKC_WGSDFL
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF + okc::WGS_DFLF,
              "OKC_WGSDFL needs the DFL slots (all-ones words) after the fixup area (scratch[1])");
#endif
$}
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
${B
#if OKC_WGS && OKC_B4FIN
  TORCH_CHECK(x.size(0) <= 32 && x.size(0) * 8 <= okc::EMAX - 64, "B4FIN build is for M <= 32");
  p.sspart = p.ybuf + (size_t)(okc::EMAX - 64) * okc::HD;
#else
  p.sspart = nullptr;
#endif
$}
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
${A
#if OKC_SPF
  {
    const int bi = p.M >= OKC_BIGM ? 1 : 0;
    const bool prod = g_spf_mode == 4;
    const unsigned long long va = prod ? g_spf_pva[bi] : g_spf_va[bi];
    const unsigned sz = prod ? g_spf_psz[bi] : g_spf_sz[bi];
    const bool on = (prod || (((g_spf_ok >> bi) & 1) && (g_spf_mode == 1 || g_spf_mode == 2))) && va && sz;
    const unsigned bytes = on ? (g_spf_mode == 2 ? sz / 2 : sz) : 0u;
    p.spf_addr = on ? reinterpret_cast<const unsigned char*>(va) : nullptr;
    p.spf_lines = (bytes + 127u) / 128u;
  }
#endif
$}
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
$A   p.trig = g_okc_pdl == 2 ? 1 : 0;
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}
"""
MOE_CUDA_SRC = _variant(_MOE_CUDA_TEMPLATE, 'A')
MOE_CPP_SRC = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
"""
MOE_SPF_CPP_SRC = MOE_CPP_SRC + r"""
void okc_set_spf(int64_t mode);
void okc_spf_arm(int64_t mask);
std::vector<int64_t> okc_spf_info();
void okc_spf_read(int64_t va, torch::Tensor out);
void okc_spf_init();
std::vector<int64_t> okc_spf_prod();
"""
# ---- MoE builds per T bucket, SPF, RT1 / MSD / NF source patches, weight packing
MOE_SPF_FNS = ['okc_set_spf', 'okc_spf_arm', 'okc_spf_info', 'okc_spf_read', 'okc_spf_init', 'okc_spf_prod']
SPF_MODE = 4
SPF_BUILDS = ('MAIN',)
SPF_T = 32, 128, 256   # push4main: + 32 (d32main runs D32 on MAIN; CPF-D was left off there)
_SPF_INIT = set()

def _spf_set(ext, M):
  if not hasattr(ext, 'okc_set_spf'):
    return
  mode = SPF_MODE if 'MAIN' in SPF_BUILDS and M in SPF_T else 0
  if mode == 4 and id(ext) not in _SPF_INIT:
    ext.okc_spf_init()
    _SPF_INIT.add(id(ext))
  ext.okc_set_spf(mode)
_MOE = None
_MOE_TINY = None
_MOE_TINY2 = None
_MOE_MID = None
MOE_DEFINES = '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1', '-DOKC_W64=1', '-DOKC_WGSFC=1', '-DOKC_KPERM3=1', '-DOKC_WGSASK=2', '-DOKC_WGSDFL=1', '-DOKC_SPF=1'
MOE_TINY_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_L2H=0', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2'
MOE_TINY_MAX_M = 4
MOE_TINY2_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1'
MOE_TINY2_MAX_M = 8
MOE_MID_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1'
MOE_MID_MAX_M = 16
_MA_PRMT_SCALES = True
_MA_SFX_IF_PRMT = ('-DOKC_PRMTSC=1',)

def _ma_scales_prmt_exact(*sfs):
  for sf in sfs:
    b = sf.contiguous().view(torch.uint8)
    if bool(((b < 8) | (b > 126)).any()):
      return False
  return True
_MA_SFX = ()
_MA_EXTS = {}
_MA_ALT_SRCS = {}
_MA_MAIN_NS = 3

def _ma_ext(defines=None):
  defines = tuple(MOE_DEFINES if defines is None else defines)
  if DQ7 and '-DOKC_DQ7=1' not in defines:
    defines = defines + ('-DOKC_DQ7=1',)
  if defines not in _MA_EXTS:
    src = MOE_CUDA_SRC
    defs = [d for d in defines if not d.startswith('@')]
    if torch.cuda.get_device_capability()[0] < 9:
      defs = [d for d in defs if not d.startswith('-DOKC_NS=') and not d.startswith('-DOKC_NSF=')]
    for d in defines:
      if d.startswith('@'):
        src = _MA_ALT_SRCS[d[1:]]
    major, minor = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major == 9 else '')
    tag = '_'.join((d.replace('=', '').replace('-D', '').replace('@', 'src').lower() for d in defines)) or 'main'
    _MA_EXTS[defines] = load_inline(name=f'dl_okc_moe_w4a16_v216x_{tag}_sm{arch}', cpp_sources=MOE_SPF_CPP_SRC if '-DOKC_SPF=1' in defs else MOE_CPP_SRC, cuda_sources=src, functions=['okc_run', 'okc_set_pdl'] + (MOE_SPF_FNS if '-DOKC_SPF=1' in defs else []), extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', '-lineinfo', *([] if any((d.startswith('-DOKC_NS=') for d in defs)) else [f'-DOKC_NS={(_MA_MAIN_NS if major >= 9 else 1)}']), f'-DOKC_FNST={(4 if major >= 9 else 3)}', *([] if any((d.startswith('-DOKC_NSF=') for d in defs)) else [f'-DOKC_NSF={(3 if major >= 9 else 1)}']), *defs], verbose=False)
    _MA_EXTS[defines].okc_set_pdl(0)
  return _MA_EXTS[defines]

def _moe_build(defines):
  ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))
  ext.okc_set_pdl(0)
  return ext

def _rt1_patch(src):

  def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:60])
    return s.replace(a, b)
  src = once(src, '  unsigned long long* dbg;\n};', r"""  unsigned long long* dbg;
#if OKC_RT1
  const float* rt_logits; const float* rt_bias; const __nv_bfloat16* rt_pooled; const __nv_bfloat16* rt_prew;
  const int* rt_ls; int* rt_ids_out; char* rt_buf;
#endif
};""")
  src = once(src, 'namespace okc {', r"""#if OKC_RT1
#define LDX __ldcg
#define LDI(q) (*(q))
#define RT_X(p) ((p).x + (size_t)blockIdx.x * 4128)
#define RT_I(p) (rt_ids_s)
#define RT_W(p) (rt_tw_s)
#else
#define LDX __ldg
#define LDI __ldg
#define RT_X(p) ((p).x)
#define RT_I(p) ((p).topk_ids)
#define RT_W(p) ((p).topk_w)
#endif
namespace okc {
#if OKC_RT1
__shared__ __align__(16) int rt_ids_s[8];
__shared__ __align__(16) float rt_tw_s[8];
#endif""")
  n = 0
  lines = src.split('\n')
  import re
  for i, l in enumerate(lines):
    if '__ldg(' in l and ('p.topk_ids' in l or 'p.topk_w' in l or 'p.x' in l):
      lines[i] = l.replace('__ldg(', 'LDX(' if 'p.x' in l and 'p.topk' not in l else 'LDI(')
      n += 1
  assert n == 9, n
  src = '\n'.join(lines)
  head, tail = src.split('struct Smem {', 1)
  cnt = [0]

  def sub(m):
    cnt[0] += 1
    return {'x': 'RT_X(p)', 'topk_ids': 'RT_I(p)', 'topk_w': 'RT_W(p)'}[m.group(1)]
  tail = re.sub('\\bp\\.(x|topk_ids|topk_w)\\b(?!\\s*=)', sub, tail)
  tail = tail.replace('RT_X(p) = ', 'p.x = ')
  src = head + 'struct Smem {' + tail
  assert cnt[0] >= 15, cnt[0]
  dev = r"""
#if OKC_RT1
static_assert(OKC_WS && !OKC_WGS, "RT1: the WS tiny build only");
#if OKC_RT1_DBG
#define RTS(j) do { if (p.dbg) p.dbg[1536 + blockIdx.x * 8 + (j)] = gtimer(); } while (0)
#else
#define RTS(j) do { } while (0)
#endif
__device__ __forceinline__ void rt1_load_pw(const Params& p, float4 (&pw)[4]) {
  const uint4* pwp = reinterpret_cast<const uint4*>(p.rt_prew) + threadIdx.x * 2;
  const uint4 q[2] = {pwp[0], pwp[1]};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a = (&q[0].x)[2 * i], b = (&q[0].x)[2 * i + 1];
    pw[i] = make_float4(1.f + __uint_as_float(a << 16), 1.f + __uint_as_float(a & 0xFFFF0000u),
                        1.f + __uint_as_float(b << 16), 1.f + __uint_as_float(b & 0xFFFF0000u));
  }
}
__device__ __forceinline__ void rt1_ids(const Params& p, float bias_t, uint4 (&raw)[2], float4 (&pw)[4]) {
  __shared__ float s_csel[64], s_csc[64], s_tsc[8];
  __shared__ int s_cid[64], s_tid[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) RTS(0);
  const float lg = __ldcg(p.rt_logits + tid);
  const int ls = __ldcg(p.rt_ls);
  const uint4* src = reinterpret_cast<const uint4*>(p.rt_pooled) + tid * 2;
  raw[0] = __ldcg(src); raw[1] = __ldcg(src + 1);
  rt1_load_pw(p, pw);
  const float sc = 1.f / (1.f + expf(-0.1767766952966369f * lg));
  const float sel = sc + bias_t;
  if (tid == 0) RTS(1);
  int r = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float sj = __shfl_sync(0xffffffffu, sel, j);
    r += (sj > sel) | ((sj == sel) & (j < lane));
  }
  if (lane < 8) { s_csel[warp * 8 + lane] = -INFINITY; s_cid[warp * 8 + lane] = 0x7fffffff; }
  __syncwarp();
  if (r < 8) { s_csel[warp * 8 + r] = sel; s_csc[warp * 8 + r] = sc; s_cid[warp * 8 + r] = tid; }
  CTA_SYNC();
  if (tid == 0) RTS(2);
  if (tid < 64) {
    const float ms = s_csel[tid];
    const int mi = s_cid[tid];
    int rk = 0;
#pragma unroll 8
    for (int c = 0; c < 64; ++c) {
      const float cs = s_csel[c];
      rk += (cs > ms) | ((cs == ms) & (s_cid[c] < mi));
    }
    if (mi != 0x7fffffff && rk < 8) { s_tid[rk] = mi; s_tsc[rk] = s_csc[tid]; }
  }
  CTA_SYNC();
  if (tid == 0) RTS(3);
  if (tid < 8) {
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ssum += s_tsc[k];
    const int e = s_tid[tid];
    const int le = (e - ls) & 255;
    if (blockIdx.x == 0) p.rt_ids_out[tid] = e;
    rt_ids_s[tid] = le < 32 ? le : -1;
    rt_tw_s[tid] = s_tsc[tid] / (ssum + 1e-15f);
  }
  CTA_SYNC();
  if (tid == 0) RTS(4);
}
__device__ __forceinline__ void rt1_x(const Params& p, const uint4 (&raw)[2], const float4 (&pw)[4]) {
  __shared__ float rt_red[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(p.rt_buf + (size_t)blockIdx.x * 8256 + 64);
  float v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t wd = (&raw[0].x)[i];
    v[2 * i] = __uint_as_float(wd << 16);
    v[2 * i + 1] = __uint_as_float(wd & 0xFFFF0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) rt_red[warp] = ss;
  CTA_SYNC();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += rt_red[i];
  const float rs = rsqrtf(tot * (1.f / HD) + 1e-5f);
  const float pwv[16] = {pw[0].x, pw[0].y, pw[0].z, pw[0].w, pw[1].x, pw[1].y, pw[1].z, pw[1].w,
                         pw[2].x, pw[2].y, pw[2].z, pw[2].w, pw[3].x, pw[3].y, pw[3].z, pw[3].w};
  uint4 o[2];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i] * rs * pwv[2 * i], v[2 * i + 1] * rs * pwv[2 * i + 1]);
    (&o[0].x)[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(xp) + tid * 2;
  dst[0] = o[0];
  dst[1] = o[1];
  if (tid == 0) RTS(5);
  CTA_SYNC();
  if (tid == 0) RTS(6);
}
#endif
"""
  src = once(src, r"""template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {""", dev + r"""template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {""")
  src = once(src, r"""  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper""", r"""#if OKC_RT1
  float rt_bias_t = 0.f;
  uint4 rt_raw[2];
  float4 rt_pw[4];
  if (tid < NT) rt_bias_t = p.rt_bias[tid];
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_RT1
  if (tid < NT) { rt1_ids(p, rt_bias_t, rt_raw, rt_pw); }
#endif
#if OKC_WS
  if (tid >= NT) { ws_helper""")
  src = once(src, r"""#else
  run_phase<false, BIG>(p, S, xbuf);""", r"""#else
#if OKC_RT1
  rt1_x(p, rt_raw, rt_pw);
#endif
  run_phase<false, BIG>(p, S, xbuf);""")
  i0 = src.index('void okc_run(std::vector<torch::Tensor> w')
  body = src[i0:]
  assert body.count('\n}\n') >= 1
  j0 = body.index('\n}\n') + 3
  fn = body[:j0]
  rt = fn.replace(r"""void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {""", r"""void okc_run_rt(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor logits, torch::Tensor pooled,
                torch::Tensor bias, torch::Tensor prew, torch::Tensor lsp, torch::Tensor ids_out, torch::Tensor rtbuf,
                torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {""")
  assert rt != fn
  a = r"""  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;"""
  assert rt.count(a) == 1
  rt = rt.replace(a, r"""  p.x = (const __nv_bfloat16*)((char*)rtbuf.data_ptr() + 64); p.topk_ids = (const int*)rtbuf.data_ptr(); p.topk_w = (const float*)((char*)rtbuf.data_ptr() + 32);
  p.rt_logits = (const float*)logits.data_ptr(); p.rt_pooled = (const __nv_bfloat16*)pooled.data_ptr();
  p.rt_bias = (const float*)bias.data_ptr(); p.rt_prew = (const __nv_bfloat16*)prew.data_ptr(); p.rt_ls = (const int*)lsp.data_ptr();
  p.rt_ids_out = (int*)ids_out.data_ptr(); p.rt_buf = (char*)rtbuf.data_ptr();
  p.M = 1; p.lo = (int)lo; p.nloc = (int)nloc;""")
  src = src[:i0] + fn + '\n#if OKC_RT1\n' + rt + '#endif\n' + body[j0:]
  return src
MOE_RT1_CPP_SRC = MOE_CPP_SRC + r"""
void okc_run_rt(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor logits, torch::Tensor pooled,
                torch::Tensor bias, torch::Tensor prew, torch::Tensor lsp, torch::Tensor ids_out, torch::Tensor rtbuf,
                torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
"""
_MOE_RT1 = None

def _moe_rt1():
  global _MOE_RT1
  if _MOE_RT1 is None:
    defines = tuple(MOE_TINY_DEFINES) + tuple(_MA_SFX) + ('-DOKC_RT1=1',) + ()
    if DQ7 and '-DOKC_DQ7=1' not in defines:
      defines = defines + ('-DOKC_DQ7=1',)
    defs = list(defines)
    major, minor = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major == 9 else '')
    tag = '_'.join((d.replace('=', '').replace('-D', '').lower() for d in defines))
    _MOE_RT1 = load_inline(name=f'dl_okc_moe_w4a16_rt1_{tag}_sm{arch}', cpp_sources=MOE_RT1_CPP_SRC, cuda_sources=_rt1_patch(MOE_CUDA_SRC), functions=['okc_run', 'okc_run_rt', 'okc_set_pdl'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', '-lineinfo', *([] if any((d.startswith('-DOKC_NS=') for d in defs)) else [f'-DOKC_NS={(_MA_MAIN_NS if major >= 9 else 1)}']), f'-DOKC_FNST={(4 if major >= 9 else 3)}', *([] if any((d.startswith('-DOKC_NSF=') for d in defs)) else [f'-DOKC_NSF={(3 if major >= 9 else 1)}']), *defs], verbose=False)
    _MOE_RT1.okc_set_pdl(0)
  return _MOE_RT1
RT1 = True

def _moe(M=None):
  global _MOE, _MOE_TINY, _MOE_TINY2, _MOE_MID
  if M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:
    if _MOE_TINY is None:
      _MOE_TINY = _moe_build(MOE_TINY_DEFINES)
    return _MOE_TINY
  if M is not None and _moe_tiny2_ok() and M <= MOE_TINY2_MAX_M:
    if _MOE_TINY2 is None:
      _MOE_TINY2 = _moe_build(MOE_TINY2_DEFINES)
    return _MOE_TINY2
  if M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:
    if _MOE_MID is None:
      _MOE_MID = _moe_build(MOE_MID_DEFINES)
    return _MOE_MID
  if _MOE is None:
    _MOE = _moe_build(_main_defines(_MA_SFX) if '_main_defines' in globals() else MOE_DEFINES)
  _spf_set(_MOE, M)
  return _MOE

def _moe_tiny2_ok():
  return bool(MOE_TINY2_DEFINES) and (bool(_MA_SFX) or '-DOKC_WGS=1' not in tuple(MOE_TINY2_DEFINES))
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
DQ7 = True

def _stored_pos():
  pos = {}
  for R in range(4):
    for up in range(2):
      outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
      for b, o in outb.items():
        d = (0, 28, 22, 18 if b == 2 else 26)[R]
        pos[R, up, b] = (o + d) % 32
  assert sorted(pos.values()) == list(range(32))
  return pos
_POS = _stored_pos()

def _pack_codes(codes, rows, pos=None):
  pos = _POS if pos is None else pos
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
  n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
  word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
  for Rg, (h, j0) in enumerate(_REG_HJ):
    for up in range(2):
      code = n[..., h, j0 + up]
      for b in range(4):
        word |= (code >> b & 1) << pos[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)

def _pack_scales(sf, rows):
  s = sf.view(torch.uint8).index_select(0, rows)
  R = s.shape[0]
  nb = R // 16
  s = s.view(nb, 2, 8, 8, 8, 4)
  s = s.permute(0, 3, 2, 5, 4, 1)
  return s.contiguous().view(-1)

def _fat_order(codes, scales):
  nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
  c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
  c = c.view(torch.uint8).view(nub, 16, 32768)
  s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
  return torch.cat([c, s], dim=2).contiguous().view(-1)

def _unit_order(codes, scales):
  nblk = codes.numel() // (8 * 8 * 32 * 4)
  c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
  s = scales.contiguous().view(nblk, 4096)
  return torch.cat([c, s], dim=1).contiguous().view(-1)

def _pack_codes_nat(codes, rows, pos=None):
  pos = _POS if pos is None else pos
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
  n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
  word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
  for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    for up in range(2):
      code = n[..., h, q, up]
      for b in range(4):
        word |= (code >> b & 1) << pos[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)

def _w64_pos():
  mlpos = {('A', 0): (15, 8, 7, 6), ('A', 1): (31, 24, 23, 22), ('B', 0): (21, 14, 13, 12), ('B', 1): (5, 30, 29, 28), ('C', 0): (11, 4, 3, 2), ('C', 1): (27, 20, 19, 18), ('D', 0): (1, 26, 25, 0), ('D', 1): (17, 10, 9, 16)}
  pos = {(R, up, b): mlpos['ABCD'[R], up][3 - b] for R in range(4) for up in range(2) for b in range(4)}
  assert sorted(pos.values()) == list(range(32))
  return pos
_W64_POS = _w64_pos()

def _w64_on():
  return '-DOKC_W64=1' in tuple(MOE_DEFINES)

def _kp3_on():
  return '-DOKC_KPERM3=1' in tuple(MOE_DEFINES)

def _kperm_src():
  p = torch.arange(256)
  s, c = p >> 4, p & 15
  lg, j, t, i = s >> 2, s & 3, c >> 1 & 3, c & 1 | c >> 3 << 1
  k = 16 * (4 * t + j) + 4 * lg + i
  assert sorted(k.tolist()) == list(range(256))
  return k

def _kperm_codes(codes):
  R, K = codes.shape[0], codes.shape[1] * 2
  nib = torch.stack((codes & 15, codes >> 4), -1).reshape(R, K // 256, 256)
  nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
  return (nib[..., 0] | nib[..., 1] << 4).contiguous()

def _kperm_rows(rowsA):
  r = rowsA.view(-1, 2, 8)
  gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
  P = torch.arange(gate.numel(), device=rowsA.device)
  cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
  return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)

def _wgs_copy(codes, sf, rows, pos=None, kperm=False):
  wn = _pack_codes_nat(_kperm_codes(codes) if kperm else codes, rows, pos)
  R = rows.numel()
  nb, nub = R // 16, R // 256
  w = wn.view(nb, 8, 8, 8, 4, 4)
  w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
  w = w.view(nub, 4, 4, 16, 4, 4, 32)
  w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
  cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
  s = sf.view(torch.uint8).index_select(0, rows)
  s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
  if kperm:
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
  else:
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
  return torch.cat([cb, s], dim=3).contiguous().view(-1)
MAIN_FALLBACK_DEFINES = '-DOKC_CPF=0', '-DOKC_CPFF=0', '-DOKC_DYNK=7', '-DOKC_EARLYN=2', '-DOKC_EPI4=0', '-DOKC_FCOSTB=35', '-DOKC_FCOSTBB=36', '-DOKC_FINCOL=0', '-DOKC_FPF=5'

def _main_defines(sfx):
  if not sfx and '-DOKC_WGS=1' in tuple(MOE_DEFINES):
    return MAIN_FALLBACK_DEFINES
  return MOE_DEFINES

def _wgs_on():
  return any(('-DOKC_WGS=1' in tuple(d) for d in (MOE_DEFINES, MOE_TINY_DEFINES, MOE_TINY2_DEFINES, MOE_MID_DEFINES)))
MSD_MODE = 'on'
_MSD_ERR = None
_MSD_STATE = {'main': None}
_MSD_EDITS = (r"""    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
""", r"""#pragma unroll 1
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
#pragma unroll 1
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
#pragma unroll 1
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
    {
      const int nl = S.jrow[S.njF + S.njS] * (HD * 2 / 128);
#pragma unroll 1
      for (int i = i0; i < 2 * nl; i += G * NT) {
        const __nv_bfloat16* b = (i < nl ? p.xA : p.xB) + (size_t)(i < nl ? i : i - nl) * 64;
        asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(b) : "memory");
      }
    }
#endif
  }
"""), (r"""        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
""", r"""        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
#if OKC_WGSFC
      {
        static_assert(NT == 512, "MSD: 64 threads per y row slot");
        const int q = S.pos[tk * 8 + (tid >> 6)];
        if (q >= 0) {
          const float* yb = p.ybuf + (size_t)q * HD + (tid & 63) * 32;
          asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(yb) : "memory");
          asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(yb + 2048) : "memory");
        }
      }
#endif
""")

def _msd_apply(src):
  for old, new in _MSD_EDITS:
    if src.count(old) != 1:
      raise RuntimeError(f'MSD: anchor occurs {src.count(old)} times: {old[:70]!r}')
    src = src.replace(old, new)
  return src
MOE_XNF = 1

def _nf_apply(src):
  f = r"""  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix("""
  assert src.count(f) == 1
  return src.replace(f, f[f.index('  float*'):]) if MOE_XNF else src
MOE_FINRK = 3
MOE_FINRKM = 32
# FINRK (push4main 11-04, MAIN's WGS grid barrier + final; bits: 1 = one acq_rel arrival ticket, the last arriver skips
# the poll, final tokens in arrival order; 2 = a token-owning CTA that is not last runs one dry pass of the final's loop
# body while the barrier is open, so its real pass runs on warm instruction cache; MOE_FINRKM = K: only CTAs with
# more than K arrivals still to come run it). MOE_FINRK = 0 leaves msd unchanged.
_FINRK_BLOCK = r"""  // FINRK: rank-ordered WGS final. Bit 1: the arrival ticket is one atom.acq_rel (it releases this CTA's y rows and,
  // for the last arriver, acquires every other CTA's), the last arriver skips the poll, and final tokens go to CTAs in
  // arrival order (tk = rank, rank + G, ...), so the last arrivers own the fewest tokens. Bit 2: a CTA that owns a token
  // and is not among the last OKC_FINRKM + 1 arrivers runs one dry pass of the loop body below on its own token (same code; no discard, no
  // store) while the barrier is still open, then polls, so its real pass runs on a warm instruction cache.
  static_assert(OKC_WGS && OKC_WGSFINSS && HD == NT * 8, "FINRK: the WGS final, 8 columns per thread");
  constexpr unsigned fr = OKC_FINRK;
  constexpr int frm = OKC_FINRKM;
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    int old;
    if (fr & 1) {
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(bc) : "memory");
    } else {
      __threadfence();
      old = atomicAdd(bc, 1);
    }
    const bool last = old == (int)gridDim.x - 1;
    if (last) atomicAdd(p.ctr + 3, 1);
    S.frank = (fr & 1) ? old : (int)blockIdx.x;
    S.flast = last ? 1 : 0;
    if (!(fr & 2) && !((fr & 1) && last)) while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  {
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid), GF = gridDim.x;
    int dry = ((fr & 2) && S.frank < p.M && !S.flast && GF - 1 - S.frank > frm) ? 1 : 0;
    bool zpend = true;
    int tk = S.frank;
#pragma unroll 1
    for (;;) {
      asm volatile("" : "+r"(dry));
      if (!dry && zpend) {
        zpend = false;
        if (fr & 2) {
          if (tid == 0 && !((fr & 1) && S.flast)) {
            const int* bc = p.ctr + 4 + (S.gen & 1);
            while (ld_acquire(bc) < GF) __nanosleep(64);
          }
          CTA_SYNC();
        }
        {
          const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
          if (i0 < 2) p.ctr[i0] = 0;
#if OKC_WGSASK & 2
          if (i0 == 2) p.ctr[6] = 0;
#endif
#pragma unroll 1
          for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
#pragma unroll 1
          for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
#pragma unroll 1
          for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
          {
            const int nl = S.jrow[S.njF + S.njS] * (HD * 2 / 128);
#pragma unroll 1
            for (int i = i0; i < 2 * nl; i += G * NT) {
              const __nv_bfloat16* b = (i < nl ? p.xA : p.xB) + (size_t)(i < nl ? i : i - nl) * 64;
              asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(b) : "memory");
            }
          }
#endif
        }
      }
      if (tk >= p.M) break;
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#if OKC_WGSFC
      float wv[8];
      float4 ya[8], yb[8];
#endif
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
#if OKC_WGSFC
        wv[sl] = 0.f;
#endif
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#if OKC_WGSFC
          wv[sl] = __ldcg(p.topk_w + tk * 8 + sl);
          ya[sl] = a; yb[sl] = b;
#endif
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
#if OKC_WGSFC
      {
        static_assert(NT == 512, "MSD: 64 threads per y row slot");
        const int q = S.pos[tk * 8 + (tid >> 6)];
        if (q >= 0 && !dry) {
          const float* yb = p.ybuf + (size_t)q * HD + (tid & 63) * 32;
          asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(yb) : "memory");
          asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(yb + 2048) : "memory");
        }
      }
#endif
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#if OKC_WGSFC
          const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4 a = ya[sl], b = yb[sl];
#else
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
      if (dry) dry = 0;
      else tk += GF;
    }
  }
"""
_FINRK_BAR = '  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n'
_FINRK_FIN = '#if OKC_WGS && OKC_WGSFINSS\n  {\n    static_assert(HD == NT * 8, "8 columns per thread");\n'
_FINRK_SMEM = '  short ent[EMAX];\n  short pos[EMAX];\n'

def _finrk_apply(src):
  if not MOE_FINRK:
    return src
  for a in (_FINRK_BAR, _FINRK_FIN, _FINRK_SMEM):
    if src.count(a) != 1:
      raise RuntimeError(f'FINRK: anchor occurs {src.count(a)} times: {a[:60]!r}')
  src = src.replace(_FINRK_SMEM, _FINRK_SMEM + '#if OKC_FINRK\n  int frank, flast;\n#endif\n')
  src = src.replace(_FINRK_BAR, '#if OKC_FINRK\n' + _FINRK_BLOCK + '#else\n' + _FINRK_BAR)
  src = src.replace(_FINRK_FIN, '#endif\n#if OKC_FINRK\n#elif' + _FINRK_FIN[3:])
  return (f'#ifndef OKC_FINRK\n#define OKC_FINRK {MOE_FINRK}\n#endif\n'
          f'#ifndef OKC_FINRKM\n#define OKC_FINRKM {MOE_FINRKM}\n#endif\n' + src)
try:
  _MA_ALT_SRCS['msd'] = _nf_apply(_msd_apply(MOE_CUDA_SRC))
  _MA_ALT_SRCS['msdf'] = _finrk_apply(_MA_ALT_SRCS['msd'])
except Exception as _msd_ex:
  _MSD_ERR = repr(_msd_ex)[:300]
_msd_prior_main_defines = _main_defines

def _main_defines(sfx):
  d = tuple(_msd_prior_main_defines(sfx))
  if MSD_MODE == 'on' and _MSD_ERR is None and d == tuple(MOE_DEFINES) and '-DOKC_WGS=1' in d:
    return d + ('@msd',)
  return d
_msd_prior_moe_build = _moe_build

def _moe_build(defines):
  global _MSD_ERR
  if '@msd' not in tuple(defines):
    return _msd_prior_moe_build(defines)
  try:
    ext = _msd_prior_moe_build(defines)
    _MSD_STATE['main'] = ext
    print('MSD: A MAIN WGS dead-scratch discard on', flush=True)
    return ext
  except Exception as ex:
    _MSD_ERR = 'build: ' + repr(ex)[:300]
    print('MSD: discard MAIN build failed, parent MAIN kept:', _MSD_ERR, flush=True)
    return _msd_prior_moe_build(tuple((d for d in defines if d != '@msd')))

# FINRK-V (push4main 11-04): MAIN with the FINRK final (msdf = msd + _finrk_apply) serves only the T in MOE_FINRK_T
# (D32, V32: there the final's token owners arrive early, so the dry pass and the arrival-rank order pay). Every other
# T, V16 included, keeps the parent MAIN ext byte for byte. The FINRK ext builds in a thread beside the parent's build;
# if it fails, or the parent MAIN is not the msd build, the parent ext serves every T.
import threading
MOE_FINRK_T = 32, 256
_FRK_LOCK = threading.Lock()
_FRK_SLOT = [None, None]
_frk_prior_moe = _moe


def _frk_build(key):
  try:
    _FRK_SLOT[1] = _ma_ext(key)
  except Exception as ex:
    _FRK_SLOT[1] = ex
    print('FINRK: msdf build failed, parent MAIN kept:', repr(ex)[:300], flush=True)


def _moe(M=None):
  if M not in MOE_FINRK_T or 'msdf' not in _MA_ALT_SRCS:
    return _frk_prior_moe(M)
  key = tuple(_main_defines(_MA_SFX)) + tuple(_MA_SFX)
  if DQ7 and '-DOKC_DQ7=1' not in key:
    key = key + ('-DOKC_DQ7=1',)
  if '@msd' not in key:
    return _frk_prior_moe(M)
  with _FRK_LOCK:
    if _FRK_SLOT[0] is None:
      _FRK_SLOT[0] = threading.Thread(target=_frk_build, args=(tuple('@msdf' if d == '@msd' else d for d in key),))
      _FRK_SLOT[0].start()
  ext = _frk_prior_moe(M)
  _FRK_SLOT[0].join()
  f = _FRK_SLOT[1]
  if f is None or isinstance(f, Exception) or _MA_EXTS.get(key) is not ext:
    return ext
  _spf_set(f, M)
  return f
# ---- BF16 dense projection CUDA templates (bfp: tma, wgmma gemm, sk2 split-K, wide, map): A = set 1, B = set 2
from typing import TypedDict
import torch
import torch.nn.functional as F
import sys
from torch.utils.cpp_extension import load_inline
import os as _os
bfp__SK2_DELAY = int(_os.environ.get('SK2_DELAY_ESC', '0'))
_BFP_CUDA_TEMPLATE = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
@@MBAR@@
__device__ __noinline__ void okc_spin_trap() { asm volatile("trap;"); }
__device__ __forceinline__ void okc_spin_ge(const int* p, int target, int ns) {
  for (unsigned it = 0;; ++it) {
    if (*((volatile const int*)p) - target >= 0) return;
    if (ns > 0) __nanosleep(ns);
    if (it >= (1u << 24)) okc_spin_trap();
  }
}
@@BODY@@
"""
bfp_CUDA_SRC = _variant(_BFP_CUDA_TEMPLATE, 'A')
_BFP_MBAR_TEMPLATE = r"""
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
$A #if __CUDA_ARCH__ >= 900
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
${A
#else
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#endif
$}
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
$A #if __CUDA_ARCH__ >= 900
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
${A
#else
  mbar_wait(bar, parity);
#endif
$}
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
$A #if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
$A #endif
"""
bfp_MBAR_HELPERS = _variant(_BFP_MBAR_TEMPLATE, 'A')
_BFP_WG_TEMPLATE = r"""
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
${A
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
$}
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
"""
bfp_WG_HELPERS = _variant(_BFP_WG_TEMPLATE, 'A')

def bfp_wgmma_defs(bns):
  out = []
  for bn in bns:
    nacc = bn // 2
    regs = ', '.join((f'%{i}' for i in range(nacc)))
    a0 = nacc
    cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
    pi = a0 + 5
    out.append(f'\ntemplate <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\nwgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n  asm volatile("{{\\n"\n      ".reg .pred p;\\n"\n      "setp.ne.b32 p, %{pi}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n      "{{{regs}}}, {{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n"\n      "}}\\n"\n      : {cons}\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n}}')
  return '\n'.join(out)
_BFP_TMA_TEMPLATE = r"""
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);
  const int nst = NS / KS;
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
$A #if __CUDA_ARCH__ >= 900
      mbar_init(full0 + 8 * i, 1);
${A
#else
      mbar_init(full0 + 8 * i, 32);
#endif
$}
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
$A #if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
$A #endif
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;
  __syncthreads();
  if (warp == NW) {
$A #if __CUDA_ARCH__ >= 900
    const int st0 = NSTAGE < nst ? NSTAGE : nst;
${A
#else
    const int st0 = 0;
#endif
$}
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
$A #if __CUDA_ARCH__ >= 900
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
${A
#else
      for (int off = lane * 16; off < SLOT; off += 512)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + off), "l"(src + off) : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(full0 + 8 * slot) : "memory");
#endif
$}
    }
    return;
  }
  const int rg = rb * RG + warp % RG;
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;
  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];
  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;
  }
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
$A #if __CUDA_ARCH__ >= 900
        if constexpr (WGM) fence_async_smem();
$A #endif
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    constexpr int NL = CHUNK / 512;
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3) {
      if (wr[0].x == 0x9e3779b9u && wr[NL - 1].w == 0x7f4a7c15u) acc[0][0] += 1.f;
      continue;
    }
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
$A #if __CUDA_ARCH__ >= 900
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
${A
#else
      const int g8 = lane >> 2, t8 = lane & 3;
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;
        const unsigned char* tile = reinterpret_cast<const unsigned char*>(xs) + (kl >> 6) * TOK * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t af[4];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int jj = 0; jj < MT; ++jj) {
            const int tok = jj * 8 + g8;
            const unsigned char* row = tile + tok * 128;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t8);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t8);
            mma_bf16(wacc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
          }
        }
      }
#endif
$}
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
$A #if __CUDA_ARCH__ >= 900
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }
$A #endif
  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  if (dg >= 1) {
    if (acc[0][0] == 1.2345e-30f) out[threadIdx.x] = cvt_out<OutT>(acc[0][1]);
    return;
  }
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + rb, target, 20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }
}
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
static void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,
                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {
  constexpr int NW = RG * WS;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  int Kc = Kp / splits;
  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);
  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;
  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  dim3 grid(N / (RG * 16), splits);
  int dev = 0, nsm = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);
  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,
      M, N, Kp, Kx, splits, nrg, dist, dg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
                at::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@TMA_DISPATCH@@
  TORCH_CHECK(false, "skinny_tma: no config");
}
"""
bfp_TMA_SRC = _variant(_BFP_TMA_TEMPLATE, 'A')
_BFP_MAP_TEMPLATE = r"""
#include <cudaTypedefs.h>
#include <cstring>
${A
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
$}
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el()) : "memory");
}
$A #endif
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}
static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
"""
bfp_MAP_SRC = _variant(_BFP_MAP_TEMPLATE, 'A')
bfp_GEMM_SRC = r"""
@@WGMMA_SS_DEFS@@
template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();
  if (warp >= NWG * 4) {
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
        if constexpr (AS)
          bulk_g2s(sbase + slot * ST_BYTES, Wst + ((size_t)rb * nkb_all + kb0 + i) * A_BYTES, A_BYTES, full0 + 8 * slot);
        else
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    okc_spin_ge(counters + rb, target, 32);
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}
template <int NWG, int BN, int STAGES, bool AS, typename OutT>
static void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;
  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);
  dim3 grid(N / BM, splits);
  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      M, N, Kp, Kx, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@GEMM_DISPATCH@@
  TORCH_CHECK(false, "gemm90: no config");
}
"""
_BFP_SK2_TEMPLATE = r"""
${A
#ifndef SK2_DELAY_ESC
#define SK2_DELAY_ESC 0
#endif
#if SK2_DELAY_ESC
__device__ __forceinline__ void sk2_wait_dbg(uint32_t bar, uint32_t parity) {
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  uint32_t ok = 0;
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(1000u) : "memory");
    if (ok) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > 2000000000ull) {
      printf("sk2 ring wedged: block %d warp %d bar 0x%x parity %u\n", (int)blockIdx.x, (int)(threadIdx.x >> 5), bar, parity);
      __trap();
    }
  }
}
#define SK2_WAIT(bar, par) sk2_wait_dbg((bar), (par))
#else
$}
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
${A
#endif
#ifndef SK2_NESC
#define SK2_NESC 3
#endif
$}
static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
${A
static int g_sk2_trig = 0;
void sk2_set_trig(int64_t t) { g_sk2_trig = (int)t; }
#ifndef SK2_DIAG
$}
${B
static float* g_q32 = nullptr;
static long long g_q32_rows = 0;
void sk2_set_q32(at::Tensor t) {
  TORCH_CHECK(t.scalar_type() == at::kFloat && t.dim() == 2 && t.size(1) == 1280 && t.is_contiguous(), "sk2_set_q32");
  g_q32 = t.data_ptr<float>(); g_q32_rows = t.size(0);
}
$}
#define SK2_DIAG 0
$A #endif
#ifndef Q32_N
#define Q32_N 1280
#endif
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ Wsr, float* __restrict__ outr,
${A
           float* __restrict__ part, int* __restrict__ rcnt, int pdlx) {
#if __CUDA_ARCH__ >= 900
  const int pdl = pdlx & 255, ptrig = pdlx >> 8;
  if (pdl && ptrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
$}
$B            float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
  const int dgv = SK2_DIAG ? dg : 0;
  auto gtime = []() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
  const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
  const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
  unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
  const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
  if (trace && threadIdx.x == 0) tr[0] = t_start;
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
  constexpr int NSTR = FUSE ? 4 : 0;
  constexpr int WBYR = NW * 2048;
  static_assert(!FUSE || (COMP && CL == 1 && UPW == 1 && UPS == 8 && WBYR <= WBY), "sk2 fused: pooler-like config only");
  const int rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsr = FUSE ? Wsr + (size_t)rt * WBYR : nullptr;
  const int nstt = nst + NSTR;
$A   const bool hoist = CL == 1 && (pdl & 64);
$A   const int P = (CL == 1 && pdl > 0) ? min(pdl & 31, min(NSTAGE, nst)) : (CL > 1 && (pdl & 32)) ? min(pdl & 31, min(NSTAGE, nst)) : 1;
$B   const bool hoist = CL == 1 && (pdl & 512);
$B   const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL == 1)
      for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
${AB
    if (hoist) {
      if constexpr (CL == 1) {
        if (COMP) {
          mbar_init(pbar, 1);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          mbar_expect_tx(pbar, pmax * 8);
          bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
        }
        mbar_init(empty0, NW + (COMP ? NESC : 0));
        for (int i = 1; i < NSTAGE; ++i) {
          if (i >= P) mbar_init(full0 + 8 * i, 1);
          mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
        }
        if (!COMP) mbar_init(pbar, 1);
        mbar_init(cbar, 32 * NESC);
        mbar_init(qbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
    } else {
$}
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) {
        if (i >= P) mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
      }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
$AB     }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
$AB   if (hoist && tid == 0 && !(dgv & 4))
$AB     for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        if (trace) tr[16 + 3 * st] = gtime();
        const uint32_t s0 = sbase + slot * SST;
        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
        } else {
          const int gsr = rq * NSTR + (st - nst);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
          bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * UPS);
        }
      }
$A       if (pdl && ptrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
$B       if (pdl & 256) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
$A       __syncwarp();
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      int pe = 1;
      for (int st = 0; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (FUSE && st >= nst) {
          SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
${A
#if SK2_DELAY_ESC
        if (ew == 0 && st == 0) {
          const unsigned long long t0 = gtime();
          while (gtime() - t0 < (unsigned long long)SK2_DELAY_ESC) __nanosleep(500);
        }
#endif
$}
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();
    const uint32_t s0 = sbase + slot * SST;
    if (dgv & 2) { __syncwarp(); if (lane == 0) mbar_arrive(empty0 + 8 * slot); continue; }
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = 0x3f803f80u;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      if (dgv & 8) {
        const int nh = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (j < nh) mma_bf16(acc[j % NACC][0][nt], a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3], b[nt][2 * j], b[nt][2 * j + 1]);
            else acc[j % NACC][0][nt][0] += __uint_as_float((b[nt][2 * j] ^ b[nt][2 * j + 1]) & a[j][0][0] & 0x007fffffu);
          }
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 2] = gtime();
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (FUSE) {
    float accr[2][MT][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) accr[h][mt][0] = accr[h][mt][1] = accr[h][mt][2] = accr[h][mt][3] = 0.f;
    for (int st = nst; st < nstt; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
      const uint32_t s0 = sbase + slot * SST;
      const int ui = wk;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t a0 = s0 + XBY + warp * 2048 + lane * 32;
      uint32_t bh[8], bo[8];
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3]) : "r"(a0));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7]) : "r"(a0 + 16));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3]) : "r"(a0 + 1024));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7]) : "r"(a0 + 1040));
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4((PK && trow[mt] >= M) ? zrow
                      : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(accr[0][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bh[2 * j], bh[2 * j + 1]);
          mma_bf16(accr[1][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bo[2 * j], bo[2 * j + 1]);
        }
    }
    if constexpr (COMP) mbar_wait(cbar, 0);
    named_bar(1, NC);
    float* redr = reinterpret_cast<float*>(gbase);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = 2 * t4, tok = mt * 16 + g;
      redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
      redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
      redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
      redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
    }
    named_bar(1, NC);
    float* pp = part + ((size_t)rt * 4 + rq) * 32 * 8;
    for (int i = tid; i < TOKS * 8; i += NC) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; ++w) v += redr[(w * TOKS + (i >> 3)) * 8 + (i & 7)];
      __stcg(pp + i, v);
    }
    named_bar(1, NC);
    __shared__ int s_rlast;
    if (tid == 0) {
      int old;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
      s_rlast = (old & 3) == 3;
      if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    named_bar(1, NC);
    if (s_rlast) {
      const float* pr = part + (size_t)rt * 4 * 32 * 8;
      for (int i = tid; i < M * 8; i += NC) {
        const float v = __ldcg(pr + i) + __ldcg(pr + 256 + i) + __ldcg(pr + 512 + i) + __ldcg(pr + 768 + i);
        outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
      }
    }
    named_bar(1, NC);
  }
  if (trace && lane == 0) tr[1 + warp] = gtime();
  if (dgv & 1) {
    if (acc[0][0][0][0] == 1.2345e-30f) out[tid] = cvt_out<OutT>(acc[NACC - 1][0][0][1]);
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    if (trace && tid == 0) tr[15] = gtime();
    return;
  }
  named_bar(1, NC);
  if (trace && tid == 0) tr[9] = gtime();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      if (trace && mt == 0 && nt == 0) {
        asm volatile("" :: "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
        if (tid == 0) tr[12] = gtime();
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  if (trace && tid == 0) tr[11] = gtime();
  named_bar(1, NC);
  if (trace && tid == 0) tr[10] = gtime();
  if (trace && tid == 0) tr[13] = gtime();
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  if (trace && tid == 0) tr[14] = gtime();
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
$A     if (COMP && ptab_s[0].y != 0)
$A       o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    if constexpr (!FUSE && sizeof(OutT) == 2) {
      if (outr != nullptr) {
        const int col = (int)(o - (out + (size_t)tt * N));
        if (col < Q32_N) *reinterpret_cast<float4*>(outr + (size_t)tt * Q32_N + col) = v;
      }
    }
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
  if (trace && tid == 0) tr[15] = gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[8192 + 3 * cta] = smid; dbg[8192 + 3 * cta + 1] = t_start; dbg[8192 + 3 * cta + 2] = gtime();
  }
$A #endif
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool FUSE = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
$A     const int pdl = g_sk2_pdl, pdlx = pdl > 0 ? (pdl | (g_sk2_trig << 8)) : 0;
$B     const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[2];
      int na = 0;
      if (CL > 1) {
        at_[na].id = cudaLaunchAttributeClusterDimension;
        at_[na].val.clusterDim.x = CL;
        at_[na].val.clusterDim.y = 1;
        at_[na].val.clusterDim.z = 1;
        ++na;
      }
      if (pdl > 0) {
        at_[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at_[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
      }
      lc.attrs = at_;
      lc.numAttrs = na;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
$A                                         wsr, outr, part, rcnt, pdlx));
$B                                         wsr, outr, part, rcnt, pdl));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg,
                                                                               wsr, outr, part, rcnt, 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}
void sk2f(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
          int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, int64_t tokr) {
  @@SK2F_DISPATCH@@
  TORCH_CHECK(false, "sk2f: no config");
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
$A          int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt, at::Tensor out32) {
$B          int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
${A
  float* q32p = out32.numel() ? out32.data_ptr<float>() : nullptr;
  TORCH_CHECK(!q32p || (out32.dim() == 2 && out32.size(0) >= M && out32.size(1) == Q32_N && out32.stride(0) == Q32_N &&
                       N >= Q32_N && out.scalar_type() == at::kBFloat16), "sk2: out32");
$}
${B
  float* q32p = g_q32;
  const long long q32rows = g_q32_rows;
  g_q32 = nullptr;
  TORCH_CHECK(!q32p || (q32rows >= M && N >= Q32_N && out.scalar_type() == at::kBFloat16), "sk2: q32");
$}
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""
bfp_SK2_SRC = _variant(_BFP_SK2_TEMPLATE, 'A')
_BFP_WIDE_TEMPLATE = r"""
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
$A #if __CUDA_ARCH__ >= 900
      mbar_init(full0 + 8 * i, 1);
${A
#else
      mbar_init(full0 + 8 * i, 32);
#endif
$}
      mbar_init(empty0 + 8 * i, NWG);
    }
$A #if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
$A #endif
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
$A #if __CUDA_ARCH__ >= 900
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
${A
#else
    for (int idx = lane; idx < TOK * 8; idx += 32) {
      const int t = idx >> 3, c = idx & 7;
      const uint32_t dst = st + t * 128 + ((c ^ (t & 7)) << 4);
      const __nv_bfloat16* src = x + (size_t)(t0z + (t < Mz ? t : 0)) * K + (u0 + i) * 64 + c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < Mz ? 16 : 0) : "memory");
    }
    const char* wa = reinterpret_cast<const char*>(wsrc) + (size_t)i * A_BYTES;
    for (int off = lane * 16; off < A_BYTES; off += 512)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(st + B_BYTES + off), "l"(wa + off) : "memory");
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(full0 + 8 * slot) : "memory");
#endif
$}
  };
$A #if __CUDA_ARCH__ >= 900
  const bool producer = tid == 0;
${A
#else
  const bool producer = warp == 0;
#endif
#if __CUDA_ARCH__ >= 900
$}
  if (producer) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
${A
#else
  __syncthreads();
  if (producer)
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
#endif
$}
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t* af = afrag[h];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                       : "r"(wa + h * 2048 + j * 512));
$A #if __CUDA_ARCH__ >= 900
#pragma unroll
          for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
${A
#else
          const unsigned char* tile = gbase + slot * ST_BYTES;
#pragma unroll
          for (int jj = 0; jj < TOK / 8; ++jj) {
            const int tok = jj * 8 + g;
            const unsigned char* row = tile + tok * 128;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t4);
            mma_bf16(acc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
          }
#endif
$}
        }
      }
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
$A #if __CUDA_ARCH__ >= 900
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
${A
#else
      const unsigned char* tile = gbase + slot * ST_BYTES;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const int tok = jj * 8 + g;
        const unsigned char* row = tile + tok * 128;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t4);
        mma_bf16(acc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
      }
#endif
$}
    }
    }
$A #if __CUDA_ARCH__ >= 900
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
${A
#else
    named_bar(1, NT);
    if (producer && i + STAGES < nst) issue(i + STAGES);
#endif
$}
  }
$A #if __CUDA_ARCH__ >= 900
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
$A #endif
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }
  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    const int old = atomicAdd(counters + zh * nrb + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + zh * nrb + rb, target, 32);
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  __threadfence();
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
static void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,
                        int M, int N, int K, int splits) {
  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;
  const int nz = (M + TOK - 1) / TOK;
  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;
  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;
  int dev = 0;
  cudaGetDevice(&dev);
  static bool attr_done = false;
  if (!attr_done) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  CUtensorMap mB;
  memset(&mB, 0, sizeof(mB));
  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);
  dim3 grid(N / (NWG * 64), splits, nz);
  int nsm = 0, per_sm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);
  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {
  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;
  @@WIDE_DISPATCH@@
  TORCH_CHECK(false, "wide: no config");
}
"""
bfp_WIDE_SRC = _variant(_BFP_WIDE_TEMPLATE, 'A')

def bfp_wgmma_ss_defs(bns):
  out = []
  for bn in bns:
    nacc = bn // 2
    regs = ', '.join((f'%{i}' for i in range(nacc)))
    cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
    a, b, p = nacc, nacc + 1, nacc + 2
    out.append(f'\ntemplate <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\nwgmma_ss(float* d, uint64_t da, uint64_t db) {{\n  asm volatile("{{\\n"\n      ".reg .pred p;\\n"\n      "setp.ne.b32 p, %{p}, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"\n      "}}\\n"\n      : {cons}\n      : "l"(da), "l"(db), "r"(1));\n}}')
  return '\n'.join(out)
_BFP_CPP_TEMPLATE = r"""
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
$A void gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
$A          int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
$A          int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt, torch::Tensor out32);
$B          int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,
          int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);
void sk2_set_pdl(int64_t n);
$A void sk2_set_trig(int64_t t);
$B void sk2_set_q32(torch::Tensor t);
"""
bfp_CPP_SRC = _variant(_BFP_CPP_TEMPLATE, 'A')
# ---- bfp set 1: configs and sources per shape, weight packing, sk2 run path, fused pooler+router, route picks
bfp_w_rows = {'qkv_gate': 2304, 'o': 8192, 'pooler': 4096, 'unpooler': 8192, 'router': 256}
bfp_COMPRESS = {'qkv_gate', 'o', 'pooler', 'unpooler'}
bfp__ext = None
bfp_TMA_CONFIGS = {('pooler', 0): (1, 2, 8, 4), ('pooler', 1): (2, 4, 4, 4), ('pooler', 2): (4, 8, 2, 4), ('pooler', 4): (8, 16, 1, 4), ('unpooler', 0): (2, 1, 8, 4), ('unpooler', 1): (2, 1, 8, 4), ('unpooler', 2): (2, 8, 2, 4), ('unpooler', 4): (4, 16, 1, 4), ('qkv_gate', 0): (8, 9, 2, 4), ('qkv_gate', 1): (8, 9, 2, 4), ('qkv_gate', 2): (8, 9, 2, 4), ('qkv_gate', 4): (8, 9, 1, 8), ('o', 0): (1, 4, 4, 4), ('o', 1): (1, 4, 4, 4), ('o', 2): (1, 4, 4, 4), ('o', 4): (1, 4, 4, 4), ('router', 0): (8, 1, 8, 4), ('router', 1): (8, 1, 8, 4), ('router', 2): (8, 1, 8, 4), ('router', 4): (8, 1, 8, 4)}
bfp_USE_WGM = True
bfp_WGM_SM80_TEST = False

def bfp__tma_nstage(nw, comp, sm90, ks, hl=False):
  chunk = ks // 4 * 1536 if comp else ks * 512 * (2 if hl else 1)
  budget = (112 if sm90 else 40) * 1024
  return max(2, min(8, budget // (nw * chunk)))
bfp_TMA_TU = {}
bfp_TMA_ALT = {('pooler', 8): (8, 16, 1, 4), ('pooler', 16): (8, 16, 1, 4), ('unpooler', 1): (8, 4, 1, 4), ('unpooler', 8): (8, 4, 1, 4), ('unpooler', 16): (4, 16, 1, 4), ('o', 16): (4, 16, 1, 4), ('o', 32): (4, 16, 1, 4)}

def bfp__tma_cfg_items():
  items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(bfp_TMA_CONFIGS.items())]
  items += [(('alt', layer, m), cfg) for (layer, m), cfg in sorted(bfp_TMA_ALT.items())]
  return items

def bfp__tma_srcs(sm90):
  lines = {}
  for key, (splits, rg, wsn, ks) in bfp__tma_cfg_items():
    if key[0] == 'alt':
      layer, mtk = key[1], bfp__mt_key(key[2])
    else:
      layer, mtk = key
    mt = max(mtk, 1)
    f32 = layer == 'router'
    ot = 'float' if f32 else '__nv_bfloat16'
    comp = 0 if f32 else 1
    hl = f32
    ns = bfp__tma_nstage(rg * wsn, comp, sm90, ks, hl)
    if f32 and mt >= 4:
      ns = min(ns, 3)
    n_cfg = 1024 if layer == 'unpooler' and mtk <= 1 else bfp_w_rows[layer]
    wgm = bool((sm90 or bfp_WGM_SM80_TEST) and comp and bfp_USE_WGM and rg % 4 == 0 and mtk >= 2)
    line = f'if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) {{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}'
    lines.setdefault(line, []).append(key)
  keys = list(lines)
  for ln in keys:
    for cfg in lines[ln]:
      bfp_TMA_TU[cfg] = 0
  return bfp_TMA_SRC.replace('@@TMA_DISPATCH@@', '\n  '.join(keys)).replace('@@TMA_NAME@@', 'skinny_tma_a')
bfp_GEMM_CONFIGS = {('pooler', 64): (2, 4, 8), ('unpooler', 64): (2, 2, 8), ('qkv_gate', 64): (2, 7, 8), ('o', 64): (2, 2, 8), ('router', 64): (2, 32, 8), ('pooler', 128): (2, 4, 6), ('unpooler', 128): (2, 2, 6), ('qkv_gate', 128): (2, 7, 6), ('o', 128): (2, 2, 6), ('router', 128): (2, 32, 6), ('pooler', 256): (2, 4, 4), ('unpooler', 256): (2, 2, 4), ('qkv_gate', 256): (2, 7, 4), ('o', 256): (2, 2, 4), ('router', 256): (2, 32, 4)}

def bfp__gemm_src(sm90):
  if not sm90:
    return 'void gemm90(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) { TORCH_CHECK(false, "gemm90 needs sm_90"); }'
  lines = []
  for (layer, bn), (nwg, splits, stages) in sorted(bfp_GEMM_CONFIGS.items()):
    f32 = layer == 'router'
    ot = 'float' if f32 else '__nv_bfloat16'
    for a_s in (0,):
      lines.append(f'if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) {{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}')
  bns = sorted({bn for _, bn in bfp_GEMM_CONFIGS})
  return bfp_GEMM_SRC.replace('@@WGMMA_SS_DEFS@@', bfp_wgmma_ss_defs(bns)).replace('@@GEMM_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
_BFP_GQ_TEMPLATE = r"""
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
$AB gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
$AB           __nv_bfloat16* __restrict__ out, int M, int N, int K) {
$X gqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
$X            __nv_bfloat16* __restrict__ out, int M, int N, int K) {
$AX #if __CUDA_ARCH__ >= 900
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
${X
  constexpr int NTH = NWG * 128;
  constexpr int NB = BN / 8;
  constexpr int JM = (NB + CL - 1) / CL;
  static_assert(CL <= NB, "gqx: every rank owns at least one token block");
  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");
$}
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
$AB   const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
$AB   float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
${X
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;
  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
  float* recv = reinterpret_cast<float*>(gbase);
$}
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
$AB   const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
${X
  uint32_t crank = 0;
  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int rb = blockIdx.x / CL;
$}
  const int U = K >> 6;
$AB   const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
$X   const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);
  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
${AB
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
$}
$X     mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
$AB   if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
$AB         if (i >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);
$X         mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
$AB     if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
${X
    if constexpr (CL > 1) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
$}
    return;
  }
  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
$AB     mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
$X     mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
${AB
  if constexpr (CL <= 2) {
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
$}
${X
  const int g = lane >> 2, t4 = lane & 3;
  const int row0 = rb * BM + wg * 64 + (warp & 3) * 16 + g;
  if constexpr (CL > 1) {
$}
#pragma unroll
${AB
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
$}
${X
    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;
    const int rl = wg * 64 + (warp & 3) * 16 + g;
$}
#pragma unroll
${AB
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
$}
${X
    for (int r = 0; r < CL; ++r) {
      if (r != (int)crank) continue;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;
        float4 pv[CL];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");
        }
        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;
        }
        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;
        stg[tl * BM + rl] = __float2bfloat16_rn(v0);
        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);
        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);
        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);
$}
      }
    }
$AB     if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
$AB     __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
$X     named_bar(1, NTH);
    {
${AB
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
$}
${X
      constexpr int CH = BM / 8;
      const int nt = 8 * (jhi - jlo);
      for (int idx = tid; idx < nt * CH; idx += NTH) {
        const int tt = idx / CH, c = idx - tt * CH;
        const int tok = 8 * jlo + tt;
        if (tok < M)
          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =
              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);
$}
      }
    }
${AB
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
$}
${X
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row0] = __float2bfloat16_rn(acc[4 * j]);
        out[(size_t)t0 * N + row0 + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
$}
      }
${AB
    }
    return;
  }
  if (CL > 1 && crank > 0) {
    float* mine = reinterpret_cast<float*>(gbase);
    if constexpr (NWG > 1) named_bar(1, NWG * 128);
#pragma unroll
    for (int q = 0; q < NACC; ++q) mine[(wg * NACC + q) * 128 + t] = acc[q];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, NWG * 128);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
      const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * NWG * NACC * 128);
      uint32_t peer_r, qbar_r;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(peer_r), "r"((uint32_t)__cvta_generic_to_shared(mine)), "r"(NWG * NACC * 128 * 4), "r"(qbar_r)
                   : "memory");
      asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
#pragma unroll
    for (int r = 0; r < CL - 1; ++r)
#pragma unroll
      for (int q = 0; q < NACC; ++q) acc[q] += peer[((r * NWG + wg) * NACC + q) * 128 + t];
  }
  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + wg * 64 + (warp & 3) * 16;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = __float2bfloat16_rn(acc[4 * j]);
      out[(size_t)t0 * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = __float2bfloat16_rn(acc[4 * j + 1]);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
$}
${X
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row0] = __float2bfloat16_rn(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row0 + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
$}
    }
  }
$AX #endif
}
template <int BN, int NWG, int NSTAGE, int CL>
$AB static void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
$X static void launch_gqx(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
${AB
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +
                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);
  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;
$}
$X   const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 + (CL > 1 ? (size_t)(BN / 8) * NWG * 128 * 16 : 0);
$X   auto kern = gqx_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
$X     if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
${AB
  if constexpr (CL > 1) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / BM * CL);
    lc.blockDim = dim3(NWG * 128 + 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = CL;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
  } else {
    kern<<<N / BM, NWG * 128 + 32, smem, at::cuda::getCurrentCUDAStream()>>>(mW, mX, op, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
$}
${X
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / BM * CL);
  lc.blockDim = dim3(NWG * 128 + 32);
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = CL;
  at_[0].val.clusterDim.y = 1;
  at_[0].val.clusterDim.z = 1;
  lc.attrs = at_;
  lc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
$}
}
${AB
void gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage) {
  @@GQ_DISPATCH@@
  TORCH_CHECK(false, "gq: no config");
$}
${X
void gqx(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
         int64_t cl, int64_t nstage) {
  @@GQX_DISPATCH@@
  TORCH_CHECK(false, "gqx: no config");
$}
}
"""
bfp_GQ_SRC = _variant(_BFP_GQ_TEMPLATE, 'A')
bfp_GQ_CONFIGS = {('pooler', 64): (1, 2, 10), ('pooler', 128): (1, 2, 7)}
bfp_USE_GQ = True
bfp_GQX_SRC = _variant(_BFP_GQ_TEMPLATE, 'X')
bfp_GQX_CONFIGS = {('qkv_gate', 128): (1, 3, 8)}
bfp_USE_GQX = True

def bfp__gqx_src(sm90):
  if not sm90:
    return 'void gqx(at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) { TORCH_CHECK(false, "gqx needs sm_90"); }'
  lines = []
  for (layer, bn), (nwg, cl, ns) in sorted(bfp_GQX_CONFIGS.items()):
    lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gqx<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
  return bfp_GQX_SRC.replace('@@GQX_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

def bfp__gqx_bn(m):
  return 128 if m <= 128 else 256

def bfp__run_gqx(x, layer, m, n, k, state):
  nwg, cl, ns = bfp_GQX_CONFIGS[layer, bfp__gqx_bn(m)]
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  bfp__get_ext().gqx(state['raw'][layer], x, out, m, n, k, bfp__gqx_bn(m), nwg, cl, ns)
  return out

def bfp__gq_src(sm90):
  if not sm90:
    return 'void gq(at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) { TORCH_CHECK(false, "gq needs sm_90"); }'
  lines = []
  for (layer, bn), (nwg, cl, ns) in sorted(bfp_GQ_CONFIGS.items()):
    lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
  return bfp_GQ_SRC.replace('@@GQ_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

def bfp__gq_bn(m):
  return 64 if m <= 64 else 128 if m <= 128 else 256

def bfp__run_gq(x, layer, m, n, k, state):
  nwg, cl, ns = bfp_GQ_CONFIGS[layer, bfp__gq_bn(m)]
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  bfp__get_ext().gq(state['raw'][layer], x, out, m, n, k, bfp__gq_bn(m), nwg, cl, ns)
  return out
bfp_WIDE_CONFIGS = {('pooler', 64, 1): (1, 2, 8), ('unpooler', 64, 1): (1, 1, 8), ('qkv_gate', 64, 1): (1, 3, 8), ('o', 64, 1): (1, 1, 8), ('pooler', 128, 1): (1, 2, 7), ('unpooler', 128, 1): (1, 1, 7), ('qkv_gate', 128, 1): (1, 3, 7), ('o', 128, 1): (1, 1, 7), ('pooler', 128, 2): (2, 1, 5), ('unpooler', 128, 2): (4, 1, 4), ('qkv_gate', 128, 2): (1, 1, 7), ('o', 128, 2): (4, 1, 4), ('router', 64, 1): (1, 32, 4), ('router', 128, 1): (1, 32, 4), ('router', 128, 2): (1, 16, 4)}

def bfp__wide_key(m):
  return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)

def bfp__wide_src(sm90):
  lines = []
  for (layer, tok, nz), (nwg, splits, stages) in sorted(bfp_WIDE_CONFIGS.items()):
    hl = layer == 'router'
    if not sm90:
      stages = min(stages, 3 if not hl else 2)
    ot = 'float' if hl else '__nv_bfloat16'
    lines.append(f'if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) {{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, M, N, K, splits); return; }}')
  return bfp_WIDE_SRC.replace('@@WIDE_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

def bfp__get_ext():
  global bfp__ext
  if bfp__ext is None:
    major, minor = torch.cuda.get_device_capability()
    sm90 = major >= 9
    arch = f'{major}{minor}a' if sm90 else f'{major}{minor}'
    common = bfp_CUDA_SRC.replace('@@MBAR@@', bfp_MBAR_HELPERS).replace('@@BODY@@', bfp_WG_HELPERS if sm90 else '')
    defs = bfp_wgmma_defs([8, 16, 32, 64, 128]) if sm90 else ''
    cuda_src = common + defs + bfp__tma_srcs(sm90) + bfp_MAP_SRC + bfp__gemm_src(sm90) + bfp__wide_src(sm90) + bfp__sk2_src(sm90) + bfp__gq_src(sm90) + bfp__gqx_src(sm90)
    bfp__ext = load_inline(name=f'dl_okc_bf16proj_v86y4_{arch}' + (f'_dly{bfp__SK2_DELAY}' if bfp__SK2_DELAY else ''), cpp_sources='#include <torch/extension.h>\n' + bfp_CPP_SRC, cuda_sources=cuda_src, functions=['skinny_tma_a', 'gemm90', 'wide', 'sk2', 'gq', 'gqx', 'sk2f', 'sk2_set_pdl', 'sk2_set_trig'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}'] + ([f'-DSK2_DELAY_ESC={bfp__SK2_DELAY}'] if bfp__SK2_DELAY else []), no_implicit_headers=True, verbose=False)
  return bfp__ext

def bfp_pack_fragments(w: torch.Tensor) -> torch.Tensor:
  n, k = w.shape
  t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
  t = t.permute(0, 3, 2, 5, 4, 1, 6)
  return t.contiguous().view(n // 16, k // 16, 32, 8)

def bfp_pack_compressed(w: torch.Tensor):
  n, k = w.shape
  if n % 16 or k % 64:
    return None
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi = bits >> 8
  e71 = hi & 127
  hist = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(win.argmax())
  o = (e71 - base).clamp(0, 7)
  code = hi >> 7 << 3 | o
  dec_hi = hi >> 7 << 7 | base + o
  dec = (dec_hi << 8 | bits & 255).to(torch.int16).view(torch.bfloat16)
  esc = (e71 < base) | (e71 > base + 7)
  n_esc = int(esc.sum())
  if n_esc > n * k // 200:
    return None
  rows, cols = esc.nonzero(as_tuple=True)
  wtrue = w[rows, cols].float()
  wdec = dec[rows, cols].float()
  delta = wtrue - wdec
  if not bool((wdec + delta == wtrue).all()):
    return None
  lo_f = bfp_pack_fragments((bits & 255).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 255
  cd_f = bfp_pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 15
  nrg, S = n // 16, k // 16
  lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
  cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
  lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
  cw = cd_f[..., 0:4] | cd_f[..., 4:8] << 4
  cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
  packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
  order = torch.argsort(rows * k + cols)
  rows, cols, delta = rows[order], cols[order], delta[order]
  rg_idx = rows // 16
  poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
  poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
  return {'packed': packed, 'base4': base * 16843009, 'poff': poff, 'pk': cols.to(torch.int32).contiguous(), 'pr': (rows % 16).to(torch.int32).contiguous(), 'pd': delta.to(torch.float32).contiguous(), 'n_esc': n_esc}

def bfp_build_patch_table(c, n_cfg, k, splits, rg):
  dev = c['pk'].device
  rows_cta = rg * 16
  nrb = n_cfg // rows_cta
  nunits = k // 64
  poff = c['poff'].long()
  nrg_all = poff.numel() - 1
  rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
  rows = rgi * 16 + c['pr'].long()
  cols = c['pk'].long()
  keep = rows < n_cfg
  rows, cols, delta = rows[keep], cols[keep], c['pd'][keep]
  unit = cols // 64
  spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
  k_start = spl * nunits // splits * 64
  cta = spl * nrb + rows // rows_cta
  ncta = nrb * splits
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max().item()) + 1 if rows.numel() else 1
  pmax += pmax % 2
  order = torch.argsort(cta, stable=True)
  cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
  start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(counts, 0)
  slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, slot, 0] = (rows % rows_cta << 16 | cols - k_start).to(torch.int32)
  tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
  return tab.contiguous(), pmax

def bfp_build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
  dev = src.device
  nw = rg * wsn
  nrb = n_cfg // 16 // rg
  ar = lambda n: torch.arange(n, device=dev)
  if wsn == 1:
    s_all = k // 16 // ks
    rb = ar(nrb).view(-1, 1, 1, 1)
    st = ar(s_all).view(1, -1, 1, 1)
    w = ar(nw).view(1, 1, -1, 1)
    rg_idx = rb * rg + w
    if comp:
      u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
      return src[rg_idx, u_idx].contiguous()
    s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
    return src[rg_idx, s_idx].contiguous()
  kc = k // splits
  ns = kc // (16 * wsn)
  nst = ns // ks
  sp = ar(splits).view(-1, 1, 1, 1, 1)
  rb = ar(nrb).view(1, -1, 1, 1, 1)
  st = ar(nst).view(1, 1, -1, 1, 1)
  w = ar(nw).view(1, 1, 1, -1, 1)
  rg_idx = rb * rg + w % rg
  if comp:
    ku = ar(ks // 4).view(1, 1, 1, 1, -1)
    u_idx = sp * (kc // 64) + w // rg * (ns // 4) + st * (ks // 4) + ku
    out = src[rg_idx, u_idx]
  else:
    j = ar(ks).view(1, 1, 1, 1, -1)
    s_idx = sp * (kc // 16) + w // rg * ns + st * ks + j
    out = src[rg_idx, s_idx]
  return out.contiguous()
bfp_SK2_CONFIGS = [('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1), ('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1), ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1), ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3), ('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1), ('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1)]
bfp_SK2_PICK = {('o', 8): 'o8h_r88', ('o', 16): 'o8h_r88', ('o', 32): 'o32h_r100', ('pooler', 8): 'pooler8h_r72', ('pooler', 16): 'pooler', ('pooler', 32): 'pooler32_r144', ('qkv_gate', 8): 'qkv8_r176', ('qkv_gate', 16): 'qkv16_r176', ('qkv_gate', 32): 'qkv32_r208', ('router', 8): 'router', ('router', 16): 'router', ('router', 32): 'router', ('unpooler', 8): 'slice8_r192', ('unpooler', 16): 'unpooler16h_r100', ('unpooler', 32): 'unpooler32_r144'}
SK2_BAL_NAMES = ('qkv32_r208',)
bfp_SK2_K = {'pooler': 8192, 'unpooler': 4096, 'o': 1024, 'qkv_gate': 8192, 'router': 8192}
bfp_USE_SK2 = True
bfp_WIDE_BF16 = False

def bfp__sk2_name(layer, m):
  return bfp_SK2_PICK[layer, bfp__sk2_tokr(m)]

def bfp__sk2_tokr(m):
  return 8 if m <= 8 else 16 if m <= 16 else 32

def bfp__sk2_geom(cfg, tokr):
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  hl = layer == 'router'
  tu = 2048 if hl else 768
  ups = WSK * UPW
  wby = NWR * WSK * UPW * NT * tu
  xby = ups * tokr * 128
  sst = (xby + wby + 1023) // 1024 * 1024
  nst = -(-(bfp_SK2_K[layer] // (ups * 64)) // CL)
  mt = 2 if tokr == 32 else 1
  toks = 16 * mt
  cp = R + 1
  nesc = 4 if not hl else 1
  rp = R + (40 - R % 32) % 32
  extra = 1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0) + 64 * 8 + 128
  cap = 200
  tail = name.rsplit('_r', 1)
  if len(tail) == 2 and tail[1].isdigit():
    cap = int(tail[1])
  ring = min(cap * 1024, 232448 - extra)
  nstage = max(2, min(16, nst, ring // sst))
  return hl, nstage

def bfp__sk2_src(sm90):
  if not sm90:
    return r"""void sk2(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, at::Tensor, at::Tensor) { TORCH_CHECK(false, "sk2 needs sm_90"); }
void sk2f(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, at::Tensor, at::Tensor, int64_t, int64_t) { TORCH_CHECK(false, "sk2f needs sm_90"); }
void sk2_set_pdl(int64_t) {}
void sk2_set_trig(int64_t) {}"""
  lines = []
  for ci, cfg in enumerate(bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    for tokr in (8, 16, 32):
      if bfp_SK2_PICK.get((layer, tokr)) != name:
        continue
      hl, nstage = bfp__sk2_geom(cfg, tokr)
      mt = 2 if tokr == 32 else 1
      ot = 'float' if hl else '__nv_bfloat16'
      lines.append(f'if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, {(1 if mt == 2 and not hl and nstage >= 4 and NT == 4 else NACC)}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg, nullptr, q32p); return; }}')
  flines = []
  for ci, cfg in enumerate(bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    if name != 'pooler':
      continue
    for tokr in (8, 16, 32):
      hl, nstage = bfp__sk2_geom(cfg, tokr)
      mt = 2 if tokr == 32 else 1
      nacc = 1 if mt == 2 and nstage >= 4 and NT == 4 else NACC
      flines.append(f'if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}')
  return bfp_SK2_SRC.replace('@@SK2_DISPATCH@@', '\n  '.join(lines)).replace('@@SK2F_DISPATCH@@', '\n  '.join(flines))

def bfp_sk2_tileunits(w):
  n, k = w.shape
  t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
  return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def bfp_sk2_compress(w):
  n, k = w.shape
  tu = bfp_sk2_tileunits(w)
  bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi = bits >> 8
  low = bits & 255
  e71 = hi & 127
  sign = hi >> 7
  hist = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(win.argmax())
  o = (e71 - base).clamp(0, 7)
  code = sign << 3 | o
  esc = (e71 < base) | (e71 > base + 7)
  if int(esc.sum()) > n * k // 200:
    return None
  T, U = n // 8, k // 64
  c8 = code.to(torch.uint8)
  w0 = c8[..., 0:4] | c8[..., 4:8] << 4
  w1 = c8[..., 8:12] | c8[..., 12:16] << 4
  codes = torch.cat([w0, w1], dim=-1)
  packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
  idx = esc.nonzero()
  dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
  wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
  wtrue = tu[esc].float()
  delta = wtrue - wdec
  if not bool((wdec + delta == wtrue).all()):
    return None
  lane, v = idx[:, 2], idx[:, 3]
  rows = idx[:, 0] * 8 + (lane >> 2)
  cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
  return {'packed': packed, 'base4': base * 16843009, 'rows': rows, 'cols': cols, 'delta': delta.contiguous()}

def bfp_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
  dev = tub.device
  U = tub.shape[1]
  ups = WSK * UPW
  ar = lambda v: torch.arange(v, device=dev)
  s = ar(U // ups).view(-1, 1, 1, 1, 1)
  c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
  w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
  uu = ar(UPW).view(1, 1, 1, -1, 1)
  nt = ar(NT).view(1, 1, 1, 1, -1)
  tile = c * (R // 8) + w // WSK * NT + nt
  unit = s * ups + w % WSK * UPW + uu
  return tub[tile, unit].contiguous()

def bfp_sk2_table(comp, n_cfg, R):
  dev = comp['rows'].device
  rows, cols, delta = comp['rows'], comp['cols'], comp['delta']
  keep = rows < n_cfg
  rows, cols, delta = rows[keep], cols[keep], delta[keep]
  ncta = n_cfg // R
  cta = rows // R
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max().item()) + 1 if rows.numel() else 1
  pmax += pmax % 2
  order = torch.argsort(cta.long() * 65536 + cols.long())
  cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
  start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(counts, 0)
  slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
  tab[cta, slot, 1] = delta.view(torch.int32)
  return tab.contiguous(), pmax

def bfp_sk2_prepare(weights, state):
  state['sk2'] = {}
  if not (bfp_USE_SK2 and state['sm90']):
    return
  dev = weights['o'].device
  shared = {}
  for ci, cfg in enumerate(bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    w = weights[layer]
    if layer == 'router':
      hi = w.to(torch.bfloat16)
      lo = (w - hi.float()).to(torch.bfloat16)
      T, U = w.shape[0] // 8, w.shape[1] // 64
      tub = torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024), bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
      stream = bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
      tab, pmax, b4 = state['dummy'], 0, 0
    else:
      perm = None
      if CL == 1 and layer == 'qkv_gate' and name in SK2_BAL_NAMES:
        pkey = layer, n_rows, R
        bal = state.setdefault('sk2_bal', {})
        if pkey not in bal:
          wl = w[:n_rows]
          bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
          e71 = bits >> 8 & 127
          hist = torch.bincount(e71.flatten(), minlength=128)
          base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
          cnt = ((e71 < base) | (e71 > base + 7)).sum(1)
          order = torch.argsort(cnt.view(n_rows // 4, 4).sum(1), descending=True, stable=True)
          nb = n_rows // R
          ii = torch.arange(n_rows // 4, device=w.device)
          rnd, pos_ = ii // nb, ii % nb
          blk = torch.where(rnd % 2 == 0, pos_, nb - 1 - pos_)
          tperm = torch.empty(n_rows // 4, dtype=torch.long, device=w.device)
          tperm[blk * (R // 4) + rnd] = order
          pr = (tperm.view(-1, 1) * 4 + torch.arange(4, device=w.device).view(1, 4)).reshape(-1)
          bal[pkey] = pr, bfp_sk2_compress(w[:n_rows][pr].contiguous())
        perm, comp = bal[pkey]
        if comp is None:
          perm = None
      if perm is None:
        comp = state.setdefault('sk2_comp', {}).get(layer)
        if comp is None:
          comp = bfp_sk2_compress(w.contiguous())
          state['sk2_comp'][layer] = comp
      if comp is None:
        continue
      lkey = layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None
      if lkey not in shared:
        tab, pmax = bfp_sk2_table(comp, n_rows, R)
        if perm is not None:
          ncta = tab.shape[0]
          pm2 = pmax + R // 2
          pm2 += pm2 % 2
          tout = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
          tout[:, :pmax] = tab
          tout[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
          tout[:, 0, 1] = pmax
          tab, pmax = tout.contiguous(), pm2
        shared[lkey] = bfp_sk2_stream(comp['packed'], n_rows, R, NT, NWR, WSK, UPW), tab, pmax
      stream, tab, pmax = shared[lkey]
      b4 = comp['base4']
    state['sk2'][name] = ci, stream, tab, pmax, b4, n_rows
  state.pop('sk2_comp', None)
  state.pop('sk2_bal', None)

def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
  name = bfp__sk2_name(layer, m)
  ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  ext = bfp__get_ext()
  # HSA (push6t32, 11-05): bit 64 = the CL 1 hoist (escape table copy + mbarrier inits before griddepcontrol.wait; only
  # the x TMA after it), as set 2's KB1Q hoist; o and unpooler at the T in SK2_HOIST_T, the launches behind a PDL wait
  hsa = 64 if layer in ('o', 'unpooler') and m in SK2_HOIST_T and 0 < bfp_SK2_PDL < 32 else 0
  ext.sk2_set_pdl(bfp_SK2_PDL | hsa)
  ext.sk2_set_trig(SK2_TRIG)
  o32 = _q32_out(layer, m)
  ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state['dummy'], _q32_none(x) if o32 is None else o32)
  _q32_mark(o32)
  return out

def bfp_fused_pooler_router(x, state):
  m = x.shape[0]
  assert m <= 32 and state.get('sm90') and 'pooler' in state['sk2'] and 'router' in state['sk2']
  ci, stream, tab, pmax, b4, n_rows = state['sk2']['pooler']
  rstream = state['sk2']['router'][1]
  if 'fused_part' not in state:
    state['fused_part'] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=x.device)
    state['fused_cnt'] = torch.zeros(32, dtype=torch.int32, device=x.device)
  out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
  outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  ext = bfp__get_ext()
  ext.sk2_set_pdl(bfp_SK2_PDL)
  ext.sk2_set_trig(SK2_TRIG)
  ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state['fused_part'], state['fused_cnt'], m, bfp__sk2_tokr(m))
  return out, outr
bfp_SK2_PDL = 0
SK2_HOIST_T = 8, 16, 32  # V1H (lhoist, 11-05): + T 8 = V1's o (set-1 sk2 CL 1)

def bfp__mt_key(m):
  return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8

def bfp_prepare(weights):
  ext = bfp__get_ext()
  dev = weights['qkv_gate'].device
  sm90_ = torch.cuda.get_device_capability()[0] >= 9
  old_paths = not (sm90_ and bfp_USE_SK2)
  state = {'raw': {}, 'cnt': {}, 'comp': {}, 'mid_cnt': {}, 'streams': {}, 'tabs': {}, 'base4': {}}
  state['dummy'] = torch.zeros(2, dtype=torch.int32, device=dev)
  ws_floats = 0
  for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
    mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
    ws_floats = max(ws_floats, splits * mmax * bfp_w_rows[lname])
  for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
    ws_floats = max(ws_floats, splits * mm * bfp_w_rows[lname])
  state['ws_shared'] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
  gemm_floats = 0
  for (lname, bn), (nwg, splits, stages) in bfp_GEMM_CONFIGS.items():
    gemm_floats = max(gemm_floats, bfp_w_rows[lname] // (64 * nwg) * splits * (nwg * 128) * (bn // 2))
  for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
    gemm_floats = max(gemm_floats, nz * (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
  state['mid_ws_shared'] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
  for name, w in weights.items():
    if name == 'router':
      hi = w.to(torch.bfloat16)
      lo = (w - hi.float()).to(torch.bfloat16)
      state['router_hi_t'] = hi.t().contiguous()
      state['router_lo_t'] = lo.t().contiguous()
      state['router_cat'] = torch.cat([hi, lo], dim=1).contiguous()
      src = torch.stack([bfp_pack_fragments(hi), bfp_pack_fragments(lo)], dim=2).contiguous()
      comp, kk = False, w.shape[1]
      c = None
      nrg_r = w.shape[0] // 16
      u_all = w.shape[1] // 64
      t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
      nwg_r = bfp_WIDE_CONFIGS['router', 128, 1][0]
      t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
      state['streams']['router', 0, 4 * nwg_r, 1, 4, w.shape[0]] = t
      for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
        if lname == 'router':
          state['cnt']['router', 'wide', tok, nz] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
    else:
      w = w.contiguous()
      state['raw'][name] = w
      c = bfp_pack_compressed(w) if name in bfp_COMPRESS else None
      if c is not None:
        src, comp = c['packed'].transpose(0, 1).contiguous(), True
        state['base4'][name] = c['base4']
        del c['packed']
      else:
        src, comp = bfp_pack_fragments(w), False
      kk = w.shape[1]
    n = w.shape[0]
    state['comp'][name] = comp
    for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
      if lname != name or not old_paths:
        continue
      n_cfg = 1024 if name == 'unpooler' and mtk <= 1 else n
      key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
      if key not in state['streams']:
        state['streams'][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
      ckey = name, splits, rgc, wsn, ks, n_cfg
      if ckey not in state['cnt']:
        state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
      if comp and (name, splits, rgc, n_cfg) not in state['tabs']:
        state['tabs'][name, splits, rgc, n_cfg] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
    if comp and old_paths:
      for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
        if lname != name:
          continue
        n_cfg = 1024 if name == 'unpooler' and mm <= 8 else n
        key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
        if key not in state['streams']:
          state['streams'][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
        ckey = name, splits, rgc, wsn, ks, n_cfg
        if ckey not in state['cnt']:
          state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        if (name, splits, rgc, n_cfg) not in state['tabs']:
          state['tabs'][name, splits, rgc, n_cfg] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
    for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
      if lname != name or not comp:
        continue
      rgc = 4 * nwg
      key = name, 0, rgc, 1, 4, n
      if key not in state['streams']:
        state['streams'][key] = bfp_build_stream(src, comp, n, kk, splits, rgc, 1, 4)
      if (name, splits, rgc, n) not in state['tabs']:
        state['tabs'][name, splits, rgc, n] = bfp_build_patch_table(c, n, kk, splits, rgc)
      state['cnt'][name, 'wide', tok, nz] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    del src
    state['mid_cnt'][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
  state['sm90'] = sm90_
  state['old_paths'] = old_paths
  bfp_sk2_prepare(weights, state)
  bfp__selftest(weights, state)
  bfp__autotune(weights, state)
  torch.cuda.empty_cache()
  return state
bfp_ROUTE_BF16 = [(32, 'skinny'), (256, 'wide')]
bfp_WIDE_SM80_TEST = False
bfp_ROUTE_ROUTER = [(32, 'skinny'), (256, 'wide')]

def bfp__route(layer, m, sm90):
  for mmax, r in bfp_ROUTE_ROUTER if layer == 'router' else bfp_ROUTE_BF16:
    if m <= mmax:
      if r == 'gemm' and not sm90:
        return 'torch'
      if r == 'wide' and not (sm90 or bfp_WIDE_SM80_TEST):
        return 'torch'
      return r
  return 'torch'

def bfp__route_key(layer, m, route):
  if route == 'sk2':
    return layer, route, bfp__sk2_name(layer, m), bfp__sk2_tokr(m)
  if route == 'skinny':
    return layer, route, bfp__mt_key(m)
  if route == 'wide':
    return (layer, route) + bfp__wide_key(m)
  return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)
bfp_SELFTEST_M = 1, 8, 16, 32, 33, 128, 200, 256

def bfp__selftest(weights, state):
  state['disabled'] = set()
  g = torch.Generator(device=weights['o'].device)
  g.manual_seed(1234)
  for layer, w in weights.items():
    n, k = w.shape
    for m in bfp_SELFTEST_M:
      nn = 1024 if layer == 'unpooler' and m <= 8 else n
      x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
      ref = x.double() @ w[:nn].double().T
      if layer != 'router':
        ref = ref.to(torch.bfloat16).double()
      tol = 2e-05 if layer == 'router' else 0.005
      for ch in bfp__candidates(layer, m, state):
        if ch[0] == 'torch':
          continue
        key = ('skinny_alt', layer, m) if ch[0] == 'skinny' and ch[2][0] == 'alt' else bfp__route_key(layer, m, ch[0])
        try:
          out = bfp__run(ch, x, layer, m, nn, k, state).double()
          torch.cuda.synchronize()
          err = ((out - ref).norm() / ref.norm()).item()
        except RuntimeError as e:
          err = float('inf')
        if not err < tol:
          state['disabled'].add(key)

def bfp__run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
  splits, rg, wsn, ks = cfg
  mtk = bfp__mt_key(m)
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  stream = state['streams'][layer, 0 if wsn == 1 else splits, rg, wsn, ks, n]
  cnt = state['cnt'][layer, splits, rg, wsn, ks, n]
  fn = bfp__get_ext().skinny_tma_a
  if state['comp'][layer]:
    tab, pmax = state['tabs'][layer, splits, rg, n]
    fn(stream, x, out, state['ws_shared'], cnt, tab, pmax, state['base4'][layer], m, n, k, k, splits, max(mtk, 1), rg, wsn, 1, bfp_w_rows[layer] // 16, ks, dg)
  else:
    fn(stream, x, out, state['ws_shared'], cnt, state['dummy'], 2, 0, m, n, k, k, splits, max(mtk, 1), rg, wsn, 0, bfp_w_rows[layer] // 16, ks, dg)
  return out

def bfp__run_wide(x, layer, m, n, k, state):
  tok, nz = bfp__wide_key(m)
  nwg, splits, _ = bfp_WIDE_CONFIGS[layer, tok, nz]
  rgc = 4 * nwg
  if layer == 'router':
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    tab, pmax, b4 = state['dummy'], 0, 0
  else:
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    (tab, pmax), b4 = state['tabs'][layer, splits, rgc, n], state['base4'][layer]
  bfp__get_ext().wide(state['streams'][layer, 0, rgc, 1, 4, n], x, out, state['mid_ws_shared'], state['cnt'][layer, 'wide', tok, nz], tab, pmax, b4, m, n, k, splits, nwg, tok)
  return out

def bfp__run_gemm(x, layer, m, n, k, state):
  bn = 64 if m <= 64 else 128 if m <= 128 else 256
  nwg, splits, _ = bfp_GEMM_CONFIGS[layer, bn]
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  w = state['router_cat'] if layer == 'router' else state['raw'][layer]
  bfp__get_ext().gemm90(w, state['dummy'], x, out, state['mid_ws_shared'], state['mid_cnt'][layer], m, n, w.shape[1], k, splits, nwg, bn, 0)
  return out

def bfp__run_torch(x, layer, m, n, k, state):
  if layer == 'router':
    acc = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
    acc += torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
    return acc
  return torch.mm(x, state['raw'][layer][:n].t(), out_dtype=torch.float32).to(torch.bfloat16)

def bfp__run(choice, x, layer, m, n, k, state):
  kind = choice[0]
  if kind == 'skinny':
    return bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
  if kind == 'wide':
    return bfp__run_wide(x, layer, m, n, k, state)
  if kind == 'sk2':
    return bfp__run_sk2(x, layer, m, n, k, state)
  if kind == 'gemm':
    return bfp__run_gemm(x, layer, m, n, k, state)
  if kind == 'gq':
    return bfp__run_gq(x, layer, m, n, k, state)
  if kind == 'gqx':
    return bfp__run_gqx(x, layer, m, n, k, state)
  return bfp__run_torch(x, layer, m, n, k, state)

def bfp__static_choice(layer, m, state):
  route = bfp__route(layer, m, state['sm90'])
  if not state.get('old_paths', True):
    if route == 'skinny':
      route = 'sk2' if bfp__sk2_name(layer, m) in state.get('sk2', {}) and bfp__route_key(layer, m, 'sk2') not in state.get('disabled', ()) else 'torch'
    elif route == 'wide' and layer != 'router' and not bfp_WIDE_BF16:
      route = 'torch'
  if route != 'torch' and bfp__route_key(layer, m, route) in state.get('disabled', ()):
    route = 'gemm' if layer == 'router' and route == 'wide' and state['sm90'] and bfp__route_key(layer, m, 'gemm') not in state['disabled'] else 'torch'
  if route == 'skinny':
    mtk = bfp__mt_key(m)
    return 'skinny', bfp_TMA_CONFIGS[layer, mtk], (layer, mtk)
  return (route,)

def bfp__candidates(layer, m, state):
  c = [bfp__static_choice(layer, m, state)]
  if c[0][0] == 'skinny' and (layer, m) in bfp_TMA_ALT and ('skinny_alt', layer, m) not in state['disabled']:
    c.append(('skinny', bfp_TMA_ALT[layer, m], ('alt', layer, m)))
  if c[0][0] == 'wide' and layer == 'router' and state['sm90'] and bfp__route_key(layer, m, 'gemm') not in state['disabled']:
    c.append(('gemm',))
  if m <= 32 and c[0][0] != 'sk2' and bfp__sk2_name(layer, m) in state.get('sk2', {}) and bfp__route_key(layer, m, 'sk2') not in state['disabled']:
    c.insert(0, ('sk2',))
  if bfp_USE_GQ and state['sm90'] and 32 < m <= 256 and layer != 'router' and (layer, bfp__gq_bn(m)) in bfp_GQ_CONFIGS and bfp__route_key(layer, m, 'gq') not in state['disabled']:
    c.insert(0, ('gq',))
  if bfp_USE_GQX and state['sm90'] and 32 < m <= 256 and layer != 'router' and (layer, bfp__gqx_bn(m)) in bfp_GQX_CONFIGS and bfp__route_key(layer, m, 'gqx') not in state['disabled']:
    c.insert(0, ('gqx',))
  if c[-1][0] != 'torch' and all((ch[0] != 'torch' for ch in c)):
    c.append(('torch',))
  return c
bfp_PIN = {('o', 32): ('sk2',)}
bfp_TUNE_M = 1, 16, 32, 8, 128, 256

def bfp__autotune(weights, state):
  state['choice'] = {}
  dev = weights['o'].device
  flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
  sink = torch.empty(1024, dtype=torch.float32, device=dev)
  g = torch.Generator(device=dev)
  g.manual_seed(4321)
  reps = 24
  for m in bfp_TUNE_M:
    for layer, w in weights.items():
      n = 1024 if layer == 'unpooler' and m <= 8 else w.shape[0]
      k = w.shape[1]
      cands = bfp__candidates(layer, m, state)
      if len(cands) < 2:
        continue
      x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
      graphs = []
      for ch in cands:
        bfp__run(ch, x, layer, m, n, k, state)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
          bfp__run(ch, x, layer, m, n, k, state)
        graphs.append(gr)
      evs = []
      for r in range(reps):
        order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
        for i in order:
          torch.sum(flush, dim=0, out=sink)
          e0 = torch.cuda.Event(enable_timing=True)
          e1 = torch.cuda.Event(enable_timing=True)
          e0.record()
          graphs[i].replay()
          e1.record()
          evs.append((i, e0, e1))
      torch.cuda.synchronize()
      per = [[] for _ in cands]
      for i, e0, e1 in evs:
        per[i].append(e0.elapsed_time(e1))
      med = [sorted(v)[len(v) // 2] for v in per]
      best = min(range(len(cands)), key=lambda i: med[i])
      pin = bfp_PIN.get((layer, m))
      if pin is not None and pin in cands:
        best = cands.index(pin)
      state['choice'][layer, m] = cands[best]
      state.setdefault('tune_log', []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
      del graphs
  del flush
  torch.cuda.synchronize()
  for layer, m, tl in state.get('tune_log', []):
    ch = state['choice'][layer, m]
    desc = ' '.join((f"{name}{('/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else '')}={t}" for (name, t), c in zip(tl, bfp__candidates(layer, m, state))))
    pick = ch[0] + ('/' + 'x'.join(map(str, ch[1])) if ch[0] == 'skinny' else '')

def bfp__nearby_choice(layer, m, state):
  tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
  if not tm:
    return None
  ch = state.get('choice', {}).get((layer, tm))
  if ch is None:
    return None
  if ch[0] == 'gq' and (layer, bfp__gq_bn(m)) not in bfp_GQ_CONFIGS:
    return None
  if ch[0] == 'gqx' and (layer, bfp__gqx_bn(m)) not in bfp_GQX_CONFIGS:
    return None
  return ch

def bfp_kernel_fn(data, state):
  x = data['x']
  cfg = data['config']
  layer, m, n, k = cfg['layer'], cfg['m'], cfg['n'], cfg['k']
  choice = state.get('choice', {}).get((layer, m)) or bfp__nearby_choice(layer, m, state) or bfp__static_choice(layer, m, state)
  out = bfp__run(choice, x, layer, m, n, k, state)
  return out
# ---- ag_t32: f12n GEMM / GEMV kernels and packing for the T 8-32 projections
_AG_T32_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#define F12N_TCAP 512
__device__ __forceinline__ uint32_t n_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ void n_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t B4, uint32_t* o) {
  const uint32_t h0 = ((C & 0x07070707u) + B4) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + B4) | (C & 0x80808080u);
  o[0] = n_prmt(L0, h0, 0x5140u);
  o[1] = n_prmt(L0, h0, 0x7362u);
  o[2] = n_prmt(L1, h1, 0x5140u);
  o[3] = n_prmt(L1, h1, 0x7362u);
}
__device__ __forceinline__ void n_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t n_sm(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void n_init(uint32_t bar, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void n_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void n_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void n_cap_wait(uint32_t bar, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
  unsigned long long t0 = 0;
  for (;;) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(100000u) : "memory");
    if (ok) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (!t0) t0 = t;
    else if (t - t0 > 1000000000ull) __trap();
  }
#endif
}
__device__ __forceinline__ void n_wait(uint32_t bar, uint32_t par) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void n_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void n_bulk0(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void n_ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
#ifndef Q32_N
#define Q32_N 1280
#endif
template <int V> constexpr int n_pb() { return (V & 4) ? ((V & 8) ? 64 : 32) : 0; }
template <int MT, int NTW, int NWR, int WSK, int UPW, int PB = 0>
struct NCfg {
  static constexpr int TOKR = 16 * MT, NW = NWR * WSK, R = NWR * NTW * 8, UPS = WSK * UPW;
  static constexpr int WT = (R / 8) * UPS * 768;
  static constexpr int XB = UPS * TOKR * 128, WST = WT + PB;
  static constexpr int STB = (XB + WST + 1023) / 1024 * 1024;
  static constexpr int CP = R + 1;
  static constexpr int CSZ = (TOKR * CP + 3) / 4 * 4;
  static constexpr int RP = R + 4;
};
template <int MT, int NTW, int NWR, int WSK, int UPW, int NS, int NESC, int V>
constexpr int n_smem() {
  using C = NCfg<MT, NTW, NWR, WSK, UPW, n_pb<V>()>;
  return 1024 + NS * C::STB + NESC * C::CSZ * 4 + F12N_TCAP * 8 + 128;
}
template <int MT, int NTW, int NWR, int WSK, int UPW, int NS, int NESC, int ER, int ORC, int V>
__global__ void __launch_bounds__((NWR * WSK + 1 + NESC) * 32, 1)
f12n_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wg, __nv_bfloat16* __restrict__ out,
            float* __restrict__ out32, const int2* __restrict__ tab, int EC, int M, int K, int ldo, uint32_t B4, int pdl_wait, int pdl_trig) {
  using C = NCfg<MT, NTW, NWR, WSK, UPW, n_pb<V>()>;
  static_assert(!(V & 4) || NESC == 0, "patches replace the escape warps");
  constexpr int PCAP = n_pb<V>() / 4, WT = C::WT;
  constexpr int TOKR = C::TOKR, NW = C::NW, R = C::R, UPS = C::UPS, XB = C::XB, WST = C::WST, STB = C::STB;
  constexpr int CP = C::CP, CSZ = C::CSZ, RP = C::RP;
  static_assert(WSK * TOKR * RP * 4 <= NS * STB, "red fits the ring");
  extern __shared__ __align__(128) uint8_t n_raw[];
  __shared__ __align__(8) uint64_t full[NS], empty[NS], ebar;
  uint8_t* sm = n_raw + ((1024 - (n_sm(n_raw) & 1023)) & 1023);
  float* corr = reinterpret_cast<float*>(sm + NS * STB);
  int2* tabs = reinterpret_cast<int2*>(sm + NS * STB + NESC * CSZ * 4);
  uint8_t* zrow = sm + NS * STB + NESC * CSZ * 4 + F12N_TCAP * 8;
  const int XU = M * 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x;
  const int nst = ORC == 3 ? 0 : K / (UPS * 64);
  const int infl = ((pdl_trig >> 8) & 255) < NS ? (pdl_trig >> 8) & 255 : 0, npro = (nst < NS ? nst : NS) < (infl ? infl : NS) ? (nst < NS ? nst : NS) : infl;
  const uint32_t sm_s = n_sm(sm), full_s = n_sm(full), empty_s = n_sm(empty), ebar_s = n_sm(&ebar);
  const int2* tabg = tab + (size_t)bx * EC;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int s = 0; s < NS; ++s) { n_init(full_s + 8 * s, 1); n_init(empty_s + 8 * s, NW + NESC); }
    n_init(ebar_s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (V & 1) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const int p0 = npro;
      const int pw = pdl_wait ? (p0 < 2 ? p0 : 2) : 0;
      for (int i = 0; i < pw; ++i) {
        const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
        n_expect(fb, (ORC == 2 ? 0 : UPS * XU) + WST);
        n_bulk(dst + XB, wg + (size_t)bx * WST + (size_t)i * gridDim.x * WST, WST, fb, pol);
        if (i == 0 && NESC) {
          const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
          n_expect(ebar_s, tb);
          n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
        }
      }
      if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < pw; ++i) {
        const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
        if (ORC != 2) asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
      }
      for (int i = pw; i < p0; ++i) {
        const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
        n_expect(fb, (ORC == 2 ? 0 : UPS * XU) + WST);
        n_bulk(dst + XB, wg + (size_t)bx * WST + (size_t)i * gridDim.x * WST, WST, fb, pol);
        if (ORC != 2) asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
        if (i == 0 && NESC) {
          const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
          n_expect(ebar_s, tb);
          n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
        }
      }
    }
  }
  if (tid < 32) reinterpret_cast<uint32_t*>(zrow)[tid] = 0u;
  __syncthreads();
  if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  if ((pdl_trig & 255) == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NA = (V & 2) ? 2 : 1;
  float acc[NA][MT][NTW][4];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NTW; ++b) acc[c][a][b][0] = acc[c][a][b][1] = acc[c][a][b][2] = acc[c][a][b][3] = 0.f;
  if (warp == NW) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wsrc = wg + (size_t)bx * WST;
      const size_t wstr = (size_t)gridDim.x * WST;
      for (int i = (V & 1) ? npro : 0; i < nst; ++i) {
        const int slot = i % NS;
        if (i >= NS) n_wait(empty_s + 8 * slot, ((i / NS) - 1) & 1);
        if (infl && i >= infl) n_cap_wait(full_s + 8 * ((i - infl) % NS), ((i - infl) / NS) & 1);
        const uint32_t dst = sm_s + slot * STB, fb = full_s + 8 * slot;
        n_expect(fb, (ORC == 2 ? 0 : UPS * XU) + WST);
        n_bulk(dst + XB, wsrc + (size_t)i * wstr, WST, fb, pol);
        if (ORC != 2) asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
        if (i == 0 && NESC) {
          const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
          n_expect(ebar_s, tb);
          n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
        }
      }
    }
    __syncwarp();
  } else if (warp > NW) {
    const int ew = warp - NW - 1;
    float* cr = corr + ew * CSZ;
    for (int e = lane; e < CSZ; e += 32) cr[e] = 0.f;
    __syncwarp();
    const float wprime = __uint_as_float((B4 & 0xFFu) << 24);
    if (ORC != 3) n_wait(ebar_s, 0);
    auto get = [&](int e) { return e < F12N_TCAP ? tabs[e] : __ldg(tabg + e); };
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NS;
      n_wait(full_s + 8 * slot, (i / NS) & 1);
      if (ORC == 0 && i % NESC == ew) {
        const int ea = get(i).x, eb = get(i + 1).x, kb = i * UPS * 64;
        const uint8_t* xs = sm + slot * STB;
        for (int e = ea; e < eb; ++e) {
          const int2 en = get(e);
          if (lane < M) {
            const int kl = (en.x & 0xFFFF) - kb, u = kl >> 6, kc = kl & 63;
            const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                xs + (u * M + lane) * 128 + (((kc >> 3) ^ ((u * M + lane) & 7)) << 4) + (kc & 7) * 2));
            cr[lane * CP + (en.x >> 16)] += fmaf(__int_as_float(en.y), xv, -wprime * xv);
          }
        }
      }
      __syncwarp();
      if (lane == 0) n_arrive(empty_s + 8 * slot);
    }
  } else {
    const int wr = warp / WSK, wk = warp % WSK, q = lane >> 3;
    const int xrow = (lane & 7) + 8 * (q & 1), xch = q >> 1;
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NS;
      n_wait(full_s + 8 * slot, (i / NS) & 1);
      const uint32_t s0 = sm_s + slot * STB;
      uint32_t pe = 0xFFFFFFFFu;
      if (V & 4) { if (lane < PCAP) pe = reinterpret_cast<const uint32_t*>(sm + slot * STB + XB + WT)[lane]; }
      if (ORC == 1 || ORC == 2) { __syncwarp(); if (lane == 0) n_arrive(empty_s + 8 * slot); continue; }
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
        const int ui = wk * UPW + uu;
        uint4 lw[NTW];
        uint2 cw[NTW];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
          const uint8_t* wb = sm + slot * STB + XB + (ui * (R / 8) + wr * NTW + nt) * 768;
          lw[nt] = reinterpret_cast<const uint4*>(wb)[lane];
          cw[nt] = reinterpret_cast<const uint2*>(wb + 512)[lane];
        }
        uint32_t a[4][MT][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int row = mt * 16 + xrow, pr = ui * M + row;
            n_ldsm4(row >= M ? n_sm(zrow) : s0 + pr * 128 + (((2 * j + xch) ^ (pr & 7)) << 4), a[j][mt]);
          }
        if (ER && uu == UPW - 1) {
          __syncwarp();
          if (lane == 0) n_arrive(empty_s + 8 * slot);
        }
        uint32_t b[NTW][8];
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
          n_dec(lw[nt].x, lw[nt].y, cw[nt].x, B4, &b[nt][0]);
          n_dec(lw[nt].z, lw[nt].w, cw[nt].y, B4, &b[nt][4]);
        }
        if (V & 4) {
          const uint32_t t0 = ui * (R / 8) + wr * NTW;
          uint32_t mk = __ballot_sync(0xffffffffu, ((pe & 0x7FFFu) - t0) < (uint32_t)NTW);
          while (mk) {
            const int src = __ffs(mk) - 1;
            mk &= mk - 1;
            const uint32_t e = __shfl_sync(0xffffffffu, pe, src);
            const int ntp = (int)((e & 0x7FFFu) - t0), w = (e >> 20) & 15;
            if ((int)((e >> 15) & 31) == lane) {
              const uint32_t sh = (w & 1) ? 24 : 8, hv = (e >> 24) << sh, km = ~(0xFFu << sh);
#pragma unroll
              for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                  if (ntp == nt && (w >> 1) == r) b[nt][r] = (b[nt][r] & km) | hv;
            }
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NTW; ++nt) n_mma(acc[j % NA][mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
      }
      if (!ER) {
        __syncwarp();
        if (lane == 0) n_arrive(empty_s + 8 * slot);
      }
    }
  }
  if (pdl_trig & 255) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr ((V & 32) != 0) {
    constexpr int RP2 = R + ((40 - (R % 32)) % 32);
    static_assert(WSK * TOKR * RP2 * 4 <= NS * STB, "red2 fits the ring");
    constexpr int NC = NW * 32;
    if (warp == NW) return;
    if (warp > NW) {
      __syncwarp();
      asm volatile("bar.arrive 1, %0;" ::"n"(NC + NESC * 32) : "memory");
      return;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NC + NESC * 32) : "memory");
    {
      const int wr = warp / WSK, wk = warp % WSK, g = lane >> 2, t = lane & 3;
      float* red = reinterpret_cast<float*>(sm) + wk * (TOKR * RP2);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
          const int tok = mt * 16 + g, row = (wr * NTW + nt) * 8 + 2 * t;
          float v[4] = {acc[0][mt][nt][0], acc[0][mt][nt][1], acc[0][mt][nt][2], acc[0][mt][nt][3]};
#pragma unroll
          for (int c = 1; c < NA; ++c) { v[0] += acc[c][mt][nt][0]; v[1] += acc[c][mt][nt][1]; v[2] += acc[c][mt][nt][2]; v[3] += acc[c][mt][nt][3]; }
          *reinterpret_cast<float2*>(red + tok * RP2 + row) = make_float2(v[0], v[1]);
          *reinterpret_cast<float2*>(red + (tok + 8) * RP2 + row) = make_float2(v[2], v[3]);
        }
    }
    asm volatile("bar.sync 2, %0;" ::"n"(NC) : "memory");
    const float* red = reinterpret_cast<const float*>(sm);
    constexpr int R4 = R / 4;
    for (int e = tid; e < M * R4; e += NC) {
      const int tok = e / R4, row = (e - tok * R4) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < WSK; ++k) {
        const float4 p = *reinterpret_cast<const float4*>(red + k * (TOKR * RP2) + tok * RP2 + row);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
#pragma unroll
      for (int k = 0; k < NESC; ++k) {
        const float* cr = corr + k * CSZ + tok * CP + row;
        v.x += cr[0]; v.y += cr[1]; v.z += cr[2]; v.w += cr[3];
      }
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + (size_t)tok * ldo + bx * R + row) = pk;
      if (out32 != nullptr && bx * R + row < Q32_N)
        *reinterpret_cast<float4*>(out32 + (size_t)tok * Q32_N + bx * R + row) = v;
    }
    return;
  }
  __syncthreads();
  if (warp < NW) {
    const int wr = warp / WSK, wk = warp % WSK, g = lane >> 2, t = lane & 3;
    float* red = reinterpret_cast<float*>(sm) + wk * (TOKR * RP);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        const int tok = mt * 16 + g, row = (wr * NTW + nt) * 8 + 2 * t;
        float v[4] = {acc[0][mt][nt][0], acc[0][mt][nt][1], acc[0][mt][nt][2], acc[0][mt][nt][3]};
#pragma unroll
        for (int c = 1; c < NA; ++c) { v[0] += acc[c][mt][nt][0]; v[1] += acc[c][mt][nt][1]; v[2] += acc[c][mt][nt][2]; v[3] += acc[c][mt][nt][3]; }
        red[tok * RP + row] = v[0];
        red[tok * RP + row + 1] = v[1];
        red[(tok + 8) * RP + row] = v[2];
        red[(tok + 8) * RP + row + 1] = v[3];
      }
  }
  __syncthreads();
  const float* red = reinterpret_cast<const float*>(sm);
  constexpr int NTH = (NW + 1 + NESC) * 32;
  for (int e = tid; e < M * R; e += NTH) {
    const int tok = e / R, row = e - tok * R;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < WSK; ++k) v += red[k * (TOKR * RP) + tok * RP + row];
#pragma unroll
    for (int k = 0; k < NESC; ++k) v += corr[k * CSZ + tok * CP + row];
    out[(size_t)tok * ldo + bx * R + row] = __float2bfloat16(v);
    if (out32 != nullptr && bx * R + row < Q32_N) out32[(size_t)tok * Q32_N + bx * R + row] = v;
  }
}
template <typename Kern, typename... Args>
static inline void ag_launch_1d(Kern kern, int grid, int block, size_t smem, cudaStream_t st, int pdl_wait, Args... args) {
  if (pdl_wait > 0) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(grid);
    lc.blockDim = dim3(block);
    lc.dynamicSmemBytes = smem;
    lc.stream = st;
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at_[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, args...));
  } else {
    kern<<<grid, block, smem, st>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
template <int MT, int NTW, int NWR, int WSK, int UPW, int NS, int NESC, int ER, int ORC, int V>
static void n_launch(const CUtensorMap& xmap, const uint8_t* wg, __nv_bfloat16* out, float* out32, const int2* tab, int ec, int M, int K,
                     int ldo, uint32_t b4, int gx, cudaStream_t st, int pdl_wait, int pdl_trig) {
  constexpr int SMEM = n_smem<MT, NTW, NWR, WSK, UPW, NS, NESC, V>();
  auto kern = f12n_kernel<MT, NTW, NWR, WSK, UPW, NS, NESC, ER, ORC, V>;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
                "f12n smem ", SMEM);
    attr = true;
  }
  ag_launch_1d(kern, gx, (NWR * WSK + 1 + NESC) * 32, SMEM, st, pdl_wait, xmap, wg, out, out32, tab, ec, M, K, ldo, b4, pdl_wait, pdl_trig);
}
void f12n_gemm(torch::Tensor x, torch::Tensor wg, torch::Tensor out, torch::Tensor out32, torch::Tensor tab, int64_t ec, int64_t b4,
               int64_t mt, int64_t ntw, int64_t nwr, int64_t wsk, int64_t upw, int64_t ns, int64_t nesc, int64_t er, int64_t orc, int64_t v,
               int64_t pdl_wait, int64_t pdl_trig) {
  const int M = x.size(0), K = x.size(1), N = out.size(1), ldo = out.stride(0);
  const int R = nwr * ntw * 8;
  TORCH_CHECK(x.stride(1) == 1 && x.stride(0) == K && out.stride(1) == 1 && N % R == 0 && K % (wsk * upw * 64) == 0 &&
              M >= 1 && M <= 16 * mt, "f12n: shape");
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&enc), 12000, cudaEnableDefault, &qr);
    TORCH_CHECK(enc != nullptr, "f12n: no cuTensorMapEncodeTiled");
  }
  CUtensorMap xmap;
  cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  cuuint32_t box[3] = {64u, (cuuint32_t)M, (cuuint32_t)(wsk * upw)};
  cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult rc = enc(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "f12n: tensor map ", (int)rc);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wgp = (const uint8_t*)wg.data_ptr();
  auto* op = (__nv_bfloat16*)out.data_ptr();
  float* o32 = out32.numel() ? out32.data_ptr<float>() : nullptr;
  TORCH_CHECK(!o32 || (out32.dim() == 2 && out32.size(0) >= M && out32.size(1) == Q32_N && out32.stride(0) == Q32_N &&
                       N >= Q32_N), "f12n: out32");
  const int2* tp = (const int2*)tab.data_ptr();
  const int gx = N / R;
#define NCASE(a, b, c, d, e, f, h, i, j, k) \
  if (mt == a && ntw == b && nwr == c && wsk == d && upw == e && ns == f && nesc == h && er == i && orc == j && v == k) { \
    n_launch<a, b, c, d, e, f, h, i, j, k>(xmap, wgp, op, o32, tp, (int)ec, M, K, ldo, (uint32_t)b4, gx, st, (int)pdl_wait, (int)pdl_trig); return; }
@@INST@@
  TORCH_CHECK(false, "f12n: no instance");
}
__device__ __forceinline__ uint4 ag_ld_u4_cg(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float ag_ld_bf16_cg(const __nv_bfloat16* p) {
  uint16_t bits;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(bits) : "l"(p));
  return __uint_as_float(((uint32_t)bits) << 16);
}
__device__ __forceinline__ float ag_esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t ag_cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) ag_cgemv_kernel(
    const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* out, uint32_t base4, int pdl_wait, int pdl_trig) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = ag_ld_bf16_cg(x + (en.x & 0xFFFF)) * ag_esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncwarp();
    if (pdl_trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("bar.arrive 1, %0;" ::"n"(NTH + 32) : "memory");
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
  if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = ag_ld_u4_cg(xp);
    xv[j][1] = ag_ld_u4_cg(xp + 8);
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = ag_cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = ag_cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  if (pdl_trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NTH + 32) : "memory");
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
void ag_cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out,
              int64_t base4, int64_t rows, int64_t nth, int64_t pdl_wait, int64_t pdl_trig) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "ag_cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint32_t b4 = (uint32_t)base4;
  int pm = (int)pmax, pw = (int)pdl_wait, pt = (int)pdl_trig;
  if (K == 8192 && rows == 2 && nth == 256) {
    ag_launch_1d(ag_cgemv_kernel<2, 256, 8192>, N / 2, 256 + 32, 0, st, pw, a0, a1, xp, tp, pm, op, b4, pw, pt); return;
  }
  if (K == 8192 && rows == 2 && nth == 512) {
    ag_launch_1d(ag_cgemv_kernel<2, 512, 8192>, N / 2, 512 + 32, 0, st, pw, a0, a1, xp, tp, pm, op, b4, pw, pt); return;
  }
  if (K == 1024 && rows == 2 && nth == 64) {
    ag_launch_1d(ag_cgemv_kernel<2, 64, 1024>, N / 2, 64 + 32, 0, st, pw, a0, a1, xp, tp, pm, op, b4, pw, pt); return;
  }
  if (K == 4096 && rows == 2 && nth == 128) {
    ag_launch_1d(ag_cgemv_kernel<2, 128, 4096>, N / 2, 128 + 32, 0, st, pw, a0, a1, xp, tp, pm, op, b4, pw, pt); return;
  }
  TORCH_CHECK(false, "ag_cgemv: unsupported shape");
}
template <int ROWS>
__global__ void __launch_bounds__(256) ag_rgemv_kernel(
    const float* __restrict__ W, const __nv_bfloat16* x, float* out, int N, int pdl_wait, int pdl_trig) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  uint4 xv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xv[j] = ag_ld_u4_cg(x + j * 2048 + tid * 8);
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
      float v = acc[r];
      v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
      v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  if (pdl_trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[tid][q];
    out[r0 + tid] = v;
  }
}
void ag_rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t pdl_wait, int64_t pdl_trig) {
  TORCH_CHECK(W.size(1) == 8192 && x.size(0) == 1, "ag_rgemv: K = 8192, m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  int pw = (int)pdl_wait, pt = (int)pdl_trig, N = (int)W.size(0);
  ag_launch_1d(ag_rgemv_kernel<1>, N, 256, 0, st, pw,
               W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
               out.data_ptr<float>(), N, pw, pt);
}
__device__ __forceinline__ uint32_t g1_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
template <int LDM> __device__ __forceinline__ uint4 g1_ld16(const void* p) {
  if (LDM == 0) return __ldg(reinterpret_cast<const uint4*>(p));
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int LDM> __device__ __forceinline__ uint2 g1_ld8(const void* p) {
  if (LDM == 0) return __ldg(reinterpret_cast<const uint2*>(p));
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ float g1_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float g1_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }
template <int R, int NTH, int K, int LDM>
__global__ void __launch_bounds__(NTH + 32) ag_g1_kernel(
    const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* x, const int2* __restrict__ tab, int pmax,
    __nv_bfloat16* out, uint32_t B4, int pdl_wait, int pdl_trig) {
  constexpr int PER = K / (16 * NTH), NWP = NTH / 32;
  static_assert(PER >= 1 && K % (16 * NTH) == 0, "g1: K");
  __shared__ float red[R][NWP + 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * R;
  if (warp == NWP) {
    const int2* tb = tab + (size_t)blockIdx.x * pmax;
    const float wprime = __uint_as_float((B4 & 0xFFu) << 24);
    const int cnt = __ldg(&tb[0].x);
    if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
    float ec[R];
#pragma unroll
    for (int r = 0; r < R; ++r) ec[r] = 0.f;
    for (int i = 1 + lane; i <= cnt; i += 32) {
      const int2 en = __ldg(&tb[i]);
      const float xv = ag_ld_bf16_cg(x + (en.x & 0xFFFF));
      const float c = fmaf(__int_as_float(en.y), xv, -wprime * xv);
      const int rl = en.x >> 16;
#pragma unroll
      for (int r = 0; r < R; ++r) ec[r] += (rl == r) ? c : 0.f;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWP] = v;
    }
    __syncwarp();
    if (pdl_trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("bar.arrive 1, %0;" ::"n"(NTH + 32) : "memory");
    return;
  }
  uint4 lw[R][PER];
  uint2 cw[R][PER];
  uint4 xv[PER][2];
#pragma unroll
  for (int j = 0; j < PER; ++j)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t e = (size_t)(r0 + r) * K + (size_t)(j * NTH + tid) * 16;
      lw[r][j] = g1_ld16<LDM>(L + e);
      cw[r][j] = g1_ld8<LDM>(C + e / 2);
    }
  if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)(j * NTH + tid) * 16);
    xv[j][0] = ag_ld_u4_cg(xp);
    xv[j][1] = ag_ld_u4_cg(xp + 1);
  }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint32_t xw[8] = {xv[j][0].x, xv[j][0].y, xv[j][0].z, xv[j][0].w, xv[j][1].x, xv[j][1].y, xv[j][1].z, xv[j][1].w};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t c = cws[g];
        const uint32_t h0 = ((c & 0x07070707u) + B4) | ((c << 4) & 0x80808080u);
        const uint32_t h1 = (((c >> 4) & 0x07070707u) + B4) | (c & 0x80808080u);
        const uint32_t w01 = g1_prmt(lws[2 * g], h0, 0x5140u), w23 = g1_prmt(lws[2 * g], h0, 0x7362u);
        const uint32_t w45 = g1_prmt(lws[2 * g + 1], h1, 0x5140u), w67 = g1_prmt(lws[2 * g + 1], h1, 0x7362u);
        const uint32_t x01 = xw[4 * g], x23 = xw[4 * g + 1], x45 = xw[4 * g + 2], x67 = xw[4 * g + 3];
        v = fmaf(g1_lo(w01), g1_lo(x01), v); v = fmaf(g1_hi(w01), g1_hi(x01), v);
        v = fmaf(g1_lo(w23), g1_lo(x23), v); v = fmaf(g1_hi(w23), g1_hi(x23), v);
        v = fmaf(g1_lo(w45), g1_lo(x45), v); v = fmaf(g1_hi(w45), g1_hi(x45), v);
        v = fmaf(g1_lo(w67), g1_lo(x67), v); v = fmaf(g1_hi(w67), g1_hi(x67), v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  if (pdl_trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NTH + 32) : "memory");
  if (tid < R) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
void ag_g1_gemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor tab, int64_t pmax, torch::Tensor out,
                int64_t b4, int64_t r, int64_t nth, int64_t ldm, int64_t pdl_wait, int64_t pdl_trig) {
  const int N = out.size(1), K = x.size(1);
  TORCH_CHECK(x.size(0) == 1 && x.is_contiguous() && out.is_contiguous() && N % r == 0 && L.size(1) == K, "g1: shape");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* lp = (const uint8_t*)L.data_ptr();
  const uint8_t* cp = (const uint8_t*)C.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const int2* tp = (const int2*)tab.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  int pw = (int)pdl_wait, pt = (int)pdl_trig;
#define G1CASE(R_, NTH_, K_, LDM_) \
  if (r == R_ && nth == NTH_ && K == K_ && ldm == LDM_) { \
    ag_launch_1d(ag_g1_kernel<R_, NTH_, K_, LDM_>, N / R_, NTH_ + 32, 0, st, pw, lp, cp, xp, tp, (int)pmax, op, (uint32_t)b4, pw, pt); return; }
  G1CASE(2, 512, 8192, 0)
  G1CASE(2, 64, 1024, 0)
  G1CASE(1, 128, 4096, 0)
#undef G1CASE
  TORCH_CHECK(false, "ag_g1: no instance r ", r, " nth ", nth, " K ", K, " ldm ", ldm);
}
"""
_AG_T32_CPP = r"""void f12n_gemm(torch::Tensor x, torch::Tensor wg, torch::Tensor out, torch::Tensor out32, torch::Tensor tab, int64_t ec, int64_t b4, int64_t mt, int64_t ntw, int64_t nwr, int64_t wsk, int64_t upw, int64_t ns, int64_t nesc, int64_t er, int64_t orc, int64_t v, int64_t pdl_wait, int64_t pdl_trig);
void ag_cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth, int64_t pdl_wait, int64_t pdl_trig);
void ag_rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t pdl_wait, int64_t pdl_trig);
void ag_g1_gemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor tab, int64_t pmax, torch::Tensor out, int64_t b4, int64_t r, int64_t nth, int64_t ldm, int64_t pdl_wait, int64_t pdl_trig);
"""
_AG_F12N_CFG = {('qkv_gate', 8): [(1, 3, 1, 8, 1, 6, 4, 1, 0, 33)], ('qkv_gate', 16): [(1, 3, 1, 8, 1, 6, 4, 1, 0, 33)], ('pooler', 16): [(1, 4, 1, 8, 1, 5, 4, 1, 0, 35)], ('pooler', 32): [(2, 4, 1, 4, 1, 6, 4, 1, 0, 35)], ('unpooler', 8): [(1, 1, 1, 8, 2, 4, 2, 1, 0, 1)]}
_AG_CG_CFG = {}
_AG_G1_CFG = {}
_ag_t32_mod = None
AG_T1_ON = False

def _ag_f12n_insts():
  return sorted({c for cl in _AG_F12N_CFG.values() for c in cl})

def _ag_t32_build():
  global _ag_t32_mod
  if _ag_t32_mod is not None:
    return _ag_t32_mod
  insts = _ag_f12n_insts()
  ncases = '\n'.join(('  NCASE(%d, %d, %d, %d, %d, %d, %d, %d, %d, %d)' % c for c in insts))
  src = _AG_T32_CUDA.replace('@@INST@@', ncases)
  tag = hashlib.sha256((src + _AG_T32_CPP).encode()).hexdigest()[:12]
  _ag_t32_mod = load_inline(name='ag_t32_' + tag, cpp_sources=_AG_T32_CPP, cuda_sources=src, functions=['f12n_gemm', 'ag_cgemv', 'ag_rgemv', 'ag_g1_gemv'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
  if S2_ON:
    _ag_s2_build()
  return _ag_t32_mod

def _ag_f12n_smem(c):
  mt, ntw, nwr, wsk, upw, ns, nesc = c[:7]
  tokr, R, ups = 16 * mt, nwr * ntw * 8, wsk * upw
  cp = R + 1
  csz = (tokr * cp + 3) // 4 * 4
  v = c[9] if len(c) > 9 else 0
  pb = (64 if v & 8 else 32) if v & 4 else 0
  stb = (ups * tokr * 128 + R // 8 * ups * 768 + pb + 1023) // 1024 * 1024
  return 1024 + ns * stb + nesc * csz * 4 + 512 * 8 + 128 + 256

def _ag_f12n_codes(w):
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  eh = bits >> 8 & 127
  hist = torch.bincount(eh.flatten(), minlength=128)
  b = int(torch.argmax(torch.stack([hist[i:i + 8].sum() for i in range(0, 121)])))
  inwin = (eh >= b) & (eh <= b + 7)
  code = torch.where(inwin, bits >> 15 << 3 | eh - b, torch.zeros_like(bits))
  lo = torch.where(inwin, bits & 255, torch.zeros_like(bits))
  return lo.to(torch.uint8), code.to(torch.uint8), b, ~inwin

def _ag_f12n_units(lo, code):
  N, K = lo.shape
  T8, C = N // 8, K // 64
  dev = lo.device
  w = torch.arange(16, device=dev)
  d, qq, e = w // 8, w % 8 // 2, w % 2
  step, bb = 2 * d + qq // 2, qq % 2
  lane = torch.arange(32, device=dev)
  g, t = lane // 4, lane % 4
  kk = (16 * step + 8 * bb + e)[None, :] + 2 * t[:, None]
  rr = g[:, None].expand(32, 16)
  lo4 = lo.view(T8, 8, C, 64)
  co4 = code.view(T8, 8, C, 64)
  L = lo4[:, rr, :, kk].permute(2, 3, 0, 1).contiguous()
  Cw = co4[:, rr, :, kk].permute(2, 3, 0, 1).to(torch.int32)
  j = torch.arange(8, device=dev)
  wl, wh = 8 * (j // 4) + j % 4, 8 * (j // 4) + 4 + j % 4
  cb = (Cw[..., wl] | Cw[..., wh] << 4).to(torch.uint8)
  return torch.cat([L.view(T8, C, 512), cb.contiguous().view(T8, C, 256)], dim=2).contiguous()

def _ag_f12n_pack(w, c):
  N, K = w.shape
  mt, ntw, nwr, wsk, upw, ns, nesc = c[:7]
  R, ups = nwr * ntw * 8, wsk * upw
  gx, nst = N // R, K // (ups * 64)
  lo, code, b, exc = _ag_f12n_codes(w)
  U = _ag_f12n_units(lo, code)
  wg = U.view(gx, R // 8, nst, ups, 768).permute(2, 0, 3, 1, 4).contiguous().view(-1)
  n_idx, k_idx = exc.nonzero(as_tuple=True)
  cta, row = n_idx // R, n_idx % R
  order = torch.argsort(cta * (1 << 20) + k_idx * 64 + row)
  cta, row, k_idx, n_idx = cta[order], row[order], k_idx[order], n_idx[order]
  wv = w[n_idx, k_idx].float().contiguous().view(torch.int32)
  cl, rl, kl, wl = cta.tolist(), row.tolist(), k_idx.tolist(), wv.tolist()
  per = [[] for _ in range(gx)]
  for a, r_, k_, v in zip(cl, rl, kl, wl):
    per[a].append([r_ << 16 | k_, v])
  slots = []
  for a in range(gx):
    es = per[a]
    stg = [(e[0] & 65535) // (ups * 64) for e in es]
    hdr, jj = [], 0
    for i in range(nst + 1):
      while jj < len(stg) and stg[jj] < i:
        jj += 1
      hdr.append([nst + 1 + jj, 0])
    slots.append(hdr + es)
  ec = (max((len(s) for s in slots)) + 1 + 31) // 32 * 32
  flat = []
  for s in slots:
    flat += s + [[0, 0]] * (ec - len(s))
  tab = torch.tensor(flat, dtype=torch.int32, device=w.device).view(-1, 2).contiguous()
  return {'wg': wg, 'tab': tab, 'ec': ec, 'b4': b * 16843009, 'n': N, 'k': K, 'c': tuple(c)}

def _ag_cg_pack(w, rows_per_cta):
  n, k = w.shape
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi, low = bits >> 8, bits & 255
  e71, sign = hi & 127, hi >> 7
  hist = torch.bincount(e71.flatten(), minlength=128)
  base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
  o = (e71 - base).clamp(0, 7)
  code = (sign << 3 | o).to(torch.uint8)
  esc = (e71 < base) | (e71 > base + 7)
  if int(esc.sum()) > n * k // 200:
    return None
  g = code.view(n, k // 8, 8)
  C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
  L = low.to(torch.uint8).contiguous()
  rows, cols = esc.nonzero(as_tuple=True)
  dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
  wtrue = w[rows, cols].float()
  delta = (wtrue - dec).contiguous()
  if not bool((dec + delta == wtrue).all()):
    return None
  ncta = n // rows_per_cta
  cta = rows // rows_per_cta
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max()) + 1 if rows.numel() else 1
  start = torch.cumsum(counts, 0) - counts
  pos_ = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, pos_, 0] = (rows - cta * rows_per_cta << 16 | cols).to(torch.int32)
  tab[cta, pos_, 1] = bits[rows, cols].to(torch.int32)
  return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * 16843009, 'n': n, 'k': k, 'rows': rows_per_cta}

def _ag_g1_pack(w, rows):
  N, K = w.shape
  lo, code, b, exc = _ag_f12n_codes(w)
  if int(exc.sum()) > 0.003 * w.numel():
    return None
  c = code.view(N, K // 8, 8).to(torch.int32)
  C = (c[:, :, 0:4] | c[:, :, 4:8] << 4).to(torch.uint8).reshape(N, K // 2).contiguous()
  rr, kk = exc.nonzero(as_tuple=True)
  ncta = N // rows
  cta = rr // rows
  cnt = torch.bincount(cta, minlength=ncta)
  pmax = int(cnt.max()) + 1 if rr.numel() else 1
  start = torch.cumsum(cnt, 0) - cnt
  pos_ = torch.arange(rr.numel(), device=w.device) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
  tab[:, 0, 0] = cnt.to(torch.int32)
  tab[cta, pos_, 0] = (rr - cta * rows << 16 | kk).to(torch.int32)
  tab[cta, pos_, 1] = w[rr, kk].float().contiguous().view(torch.int32)
  return {'L': lo.contiguous(), 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'b4': b * 16843009, 'n': N, 'k': K}

def _ag_t32_prepare(weights, st):
  st['ag_t32'] = None
  try:
    dev = weights['router'].device
    props = torch.cuda.get_device_properties(dev)
    if props.major != 9:
      return
    ext = _ag_t32_build()
    ag = {'ext': ext, 'cg': {}, 'g1': {}, 'f12n': {}, 'f12n_packs': {}, 'router_f32': weights['router'].float().contiguous()}
    for layer, (rows, nth) in _AG_CG_CFG.items():
      wc = weights[layer][:1024] if layer == 'unpooler' else weights[layer]
      pk = _ag_cg_pack(wc.contiguous(), rows)
      if pk is not None:
        ag['cg'][layer] = pk, rows, nth
    for layer, (r, nth, ldm) in _AG_G1_CFG.items():
      wc = weights[layer][:1024] if layer == 'unpooler' else weights[layer]
      pk = _ag_g1_pack(wc.contiguous(), r)
      if pk is not None:
        ag['g1'][layer] = pk, r, nth, ldm
    for (layer, b), cl in _AG_F12N_CFG.items():
      n = 1024 if layer == 'unpooler' and b <= 8 else weights[layer].shape[0]
      for c in cl:
        if _ag_f12n_smem(c) > props.shared_memory_per_block_optin:
          continue
        key = layer, n, c[1] * c[2] * 8, c[3] * c[4], c[9] & 12
        if key not in ag['f12n_packs']:
          ag['f12n_packs'][key] = _ag_f12n_pack(weights[layer][:n].contiguous(), c)
        ag['f12n'][layer, b] = key, tuple(c)
        break
    for layer, (pk, rows, nth) in ag['cg'].items():
      x0 = torch.zeros((1, pk['k']), dtype=torch.bfloat16, device=dev)
      y0 = torch.empty((1, pk['n']), dtype=torch.bfloat16, device=dev)
      ext.ag_cgemv(pk['L'], pk['C'], x0, pk['tab'], pk['pmax'], y0, pk['base4'], rows, nth, 0, 0)
    for layer, (pk, r, nth, ldm) in ag['g1'].items():
      x0 = torch.zeros((1, pk['k']), dtype=torch.bfloat16, device=dev)
      y0 = torch.empty((1, pk['n']), dtype=torch.bfloat16, device=dev)
      ext.ag_g1_gemv(pk['L'], pk['C'], x0, pk['tab'], pk['pmax'], y0, pk['b4'], r, nth, ldm, 0, 0)
    xr0 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=dev)
    yr0 = torch.empty((1, 256), dtype=torch.float32, device=dev)
    ext.ag_rgemv(ag['router_f32'], xr0, yr0, 0, 0)
    for (layer, b), (key, c) in ag['f12n'].items():
      pk = ag['f12n_packs'][key]
      x0 = torch.zeros((b, pk['k']), dtype=torch.bfloat16, device=dev)
      y0 = torch.empty((b, pk['n']), dtype=torch.bfloat16, device=dev)
      ext.f12n_gemm(x0, pk['wg'], y0, _q32_none(x0), pk['tab'], pk['ec'], pk['b4'], *c, 0, 0)
    torch.cuda.synchronize()
    st['ag_t32'] = ag
  except Exception as ex:
    print('ag_t32 disabled:', repr(ex)[:200], flush=True)
F12N_QKV_MAX_M = 8

def _ag_t32_gemm(st, name, x, m, n, k, upstream_pdl=True, trig=1):
  ag = st.get('ag_t32')
  if ag is None or m > 32 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16 != 0:
    return None
  layer = _BFP_LAYER[name]
  ext = ag['ext']
  use_pdl = _pdl(m)
  pw = 1 if use_pdl and upstream_pdl else 0
  pt = 1 if use_pdl else 0
  if trig != 1 and not (use_pdl and layer == 'pooler' and (9 <= m <= 32 or m in B32_V8)):
    return None
  if m == 1 and not AG_T1_ON:
    return None
  if m == 1:
    if layer == 'router' and n == 256 and k == 8192:
      out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
      ext.ag_rgemv(ag['router_f32'], x, out, pw, pt)
      return out
    if layer in ('o', 'unpooler') and layer in ag['g1']:
      pk, r, nth, ldm = ag['g1'][layer]
      if pk['n'] == n and pk['k'] == k:
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        ext.ag_g1_gemv(pk['L'], pk['C'], x, pk['tab'], pk['pmax'], out, pk['b4'], r, nth, ldm, pw, pt)
        return out
    if layer in ('qkv_gate', 'pooler') and layer in ag['cg']:
      pk, rows, nth = ag['cg'][layer]
      if pk['n'] == n and pk['k'] == k:
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        ext.ag_cgemv(pk['L'], pk['C'], x, pk['tab'], pk['pmax'], out, pk['base4'], rows, nth, pw, pt)
        return out
    return None
  b = 8 if m <= 8 else 16 if m <= 16 else 32
  use_f12n = (layer == 'qkv_gate' and 5 <= m <= F12N_QKV_MAX_M) or (layer == 'unpooler' and 3 <= m <= 8 and n == 1024) or (layer == 'pooler' and 9 <= m <= 32)
  if layer == 'pooler' and trig == 2 and m in B32_V8:
    b, use_f12n = 16, True
  if use_f12n and (layer, b) in ag['f12n']:
    key, c = ag['f12n'][layer, b]
    pk = ag['f12n_packs'][key]
    if pk['n'] == n and pk['k'] == k:
      out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
      infl = F12N_INFL.get((layer, m), F12N_INFL.get(m, 0)) if isinstance(F12N_INFL, dict) else F12N_INFL
      o32 = _q32_out(layer, m)
      ext.f12n_gemm(x, pk['wg'], out, _q32_none(x) if o32 is None else o32, pk['tab'], pk['ec'], pk['b4'], *c, pw, pt and (trig if trig == 2 else pt) | infl << 8)
      _q32_mark(o32)
      return out
  return None
# ---- S2 (push4s2, 11-04): pooler + router in ONE f12n stream at T 8-32 (the B32 path), behind S2_ON
# The B32 path runs the router (sk2, 96 CTAs, FP32 hi / lo) and then the pooler (f12n, 128 CTAs, F12) as two launches.
# S2 folds the router into the pooler's stream: each of the 128 CTAs keeps its 32 pooler rows (F12, exactly as f12n) and
# also owns router rows 2*bx and 2*bx + 1, as BF16 hi / lo pairs in n columns 0..3 of one extra m16n8k16 B tile per
# 64-wide K unit (512 B, appended to every stage). The stage's x tile serves both, so the router adds only its own
# 8.39 MB to the stream and needs no launch and no cross-CTA reduction. Pooler math, order and output are f12n's (bit
# equal, checked at prepare). Logits: each stage's 64-wide K unit is summed into a fresh FP32 partial, added to one of
# two running sums by stage parity (a two-level sum; prepare checks it against FP64 of the hi + lo rows), then
# per warp hi + lo, then the WSK warps in order (sk2f's order), FP32 out. The kernel
# is generated from f12n's helpers (the text of _AG_T32_CUDA before f12n_kernel) plus the kernel below. Every wait is
# bounded (n_cap_wait, 1 s, __trap) and every launch is checked.
S2_ON = 3
_AG_S2_CFG = {16: (1, 8, 4, 4), 32: (2, 4, 6, 4)}
# S2's own in-flight caps by m (else F12N_INFL, as the pooler): at m 32 the cap 5 (< ring 6) makes the prologue issue 2
# weight stages before the PDL wait (with 0, f12n's prologue fetches nothing). Modal a2: D32 -0.5 us on S2; the same
# setting on the split path's pooler lost (+0.24 us), so it is S2's only.
S2_INFL = {32: 5}
_AG_S2_ANCHOR = 'template <int MT, int NTW, int NWR, int WSK, int UPW, int NS, int NESC, int ER, int ORC, int V>\n__global__'
_AG_S2_CUDA = r"""
template <int MT, int WSK, int NS, int NESC>
__global__ void __launch_bounds__((WSK + 1 + NESC) * 32, 1)
s2pr_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wg, __nv_bfloat16* __restrict__ out,
            float* __restrict__ outr, const int2* __restrict__ tab, int EC, int M, int K, uint32_t B4, int pdl_wait, int pdl_trig) {
  constexpr int NTW = 4, NA = 2;
  using C = NCfg<MT, NTW, 1, WSK, 1, WSK * 512>;
  constexpr int WT = C::WT, TOKR = C::TOKR, NW = C::NW, R = C::R, UPS = C::UPS, XB = C::XB, WST = C::WST, STB = C::STB;
  constexpr int CP = C::CP, CSZ = C::CSZ;
  constexpr int RP2 = R + ((40 - (R % 32)) % 32);
  constexpr int NC = NW * 32;
  static_assert(WSK * TOKR * (RP2 + 2) * 4 <= NS * STB, "s2pr: reductions fit the ring");
  extern __shared__ __align__(128) uint8_t n_raw[];
  __shared__ __align__(8) uint64_t full[NS], empty[NS], ebar;
  uint8_t* sm = n_raw + ((1024 - (n_sm(n_raw) & 1023)) & 1023);
  float* corr = reinterpret_cast<float*>(sm + NS * STB);
  int2* tabs = reinterpret_cast<int2*>(sm + NS * STB + NESC * CSZ * 4);
  uint8_t* zrow = sm + NS * STB + NESC * CSZ * 4 + F12N_TCAP * 8;
  const int XU = M * 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x;
  const int nst = K / (UPS * 64);
  const int infl = ((pdl_trig >> 8) & 255) < NS ? (pdl_trig >> 8) & 255 : 0, npro = (nst < NS ? nst : NS) < (infl ? infl : NS) ? (nst < NS ? nst : NS) : infl;
  const uint32_t sm_s = n_sm(sm), full_s = n_sm(full), empty_s = n_sm(empty), ebar_s = n_sm(&ebar);
  const int2* tabg = tab + (size_t)bx * EC;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
    for (int s = 0; s < NS; ++s) { n_init(full_s + 8 * s, 1); n_init(empty_s + 8 * s, NW + NESC); }
    n_init(ebar_s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const int p0 = npro;
    const int pw = pdl_wait ? (p0 < 2 ? p0 : 2) : 0;
    for (int i = 0; i < pw; ++i) {
      const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
      n_expect(fb, UPS * XU + WST);
      n_bulk(dst + XB, wg + (size_t)bx * WST + (size_t)i * gridDim.x * WST, WST, fb, pol);
      if (i == 0 && NESC) {
        const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
        n_expect(ebar_s, tb);
        n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
      }
    }
    if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < pw; ++i) {
      const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                   ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
    }
    for (int i = pw; i < p0; ++i) {
      const uint32_t dst = sm_s + i * STB, fb = full_s + 8 * i;
      n_expect(fb, UPS * XU + WST);
      n_bulk(dst + XB, wg + (size_t)bx * WST + (size_t)i * gridDim.x * WST, WST, fb, pol);
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                   ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
      if (i == 0 && NESC) {
        const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
        n_expect(ebar_s, tb);
        n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
      }
    }
  }
  if (tid < 32) reinterpret_cast<uint32_t*>(zrow)[tid] = 0u;
  __syncthreads();
  if (pdl_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
  if ((pdl_trig & 255) == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[NA][MT][NTW][4], accr[NA][MT][4];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
    for (int a = 0; a < MT; ++a) {
      accr[c][a][0] = accr[c][a][1] = accr[c][a][2] = accr[c][a][3] = 0.f;
#pragma unroll
      for (int b = 0; b < NTW; ++b) acc[c][a][b][0] = acc[c][a][b][1] = acc[c][a][b][2] = acc[c][a][b][3] = 0.f;
    }
  if (warp == NW) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wsrc = wg + (size_t)bx * WST;
      const size_t wstr = (size_t)gridDim.x * WST;
      for (int i = npro; i < nst; ++i) {
        const int slot = i % NS;
        if (i >= NS) n_cap_wait(empty_s + 8 * slot, ((i / NS) - 1) & 1);
        if (infl && i >= infl) n_cap_wait(full_s + 8 * ((i - infl) % NS), ((i - infl) / NS) & 1);
        const uint32_t dst = sm_s + slot * STB, fb = full_s + 8 * slot;
        n_expect(fb, UPS * XU + WST);
        n_bulk(dst + XB, wsrc + (size_t)i * wstr, WST, fb, pol);
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     ::"r"(dst), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(0), "r"(0), "r"(i * UPS), "r"(fb) : "memory");
        if (i == 0 && NESC) {
          const int tb = (EC < F12N_TCAP ? EC : F12N_TCAP) * 8;
          n_expect(ebar_s, tb);
          n_bulk0(n_sm(tabs), tabg, tb, ebar_s);
        }
      }
    }
    __syncwarp();
  } else if (warp > NW) {
    const int ew = warp - NW - 1;
    float* cr = corr + ew * CSZ;
    for (int e = lane; e < CSZ; e += 32) cr[e] = 0.f;
    __syncwarp();
    const float wprime = __uint_as_float((B4 & 0xFFu) << 24);
    n_cap_wait(ebar_s, 0);
    auto get = [&](int e) { return e < F12N_TCAP ? tabs[e] : __ldg(tabg + e); };
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NS;
      n_cap_wait(full_s + 8 * slot, (i / NS) & 1);
      if (i % NESC == ew) {
        const int ea = get(i).x, eb = get(i + 1).x, kb = i * UPS * 64;
        const uint8_t* xs = sm + slot * STB;
        for (int e = ea; e < eb; ++e) {
          const int2 en = get(e);
          if (lane < M) {
            const int kl = (en.x & 0xFFFF) - kb, u = kl >> 6, kc = kl & 63;
            const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                xs + (u * M + lane) * 128 + (((kc >> 3) ^ ((u * M + lane) & 7)) << 4) + (kc & 7) * 2));
            cr[lane * CP + (en.x >> 16)] += fmaf(__int_as_float(en.y), xv, -wprime * xv);
          }
        }
      }
      __syncwarp();
      if (lane == 0) n_arrive(empty_s + 8 * slot);
    }
  } else {
    const int ui = warp, q = lane >> 3;
    const int xrow = (lane & 7) + 8 * (q & 1), xch = q >> 1;
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NS;
      n_cap_wait(full_s + 8 * slot, (i / NS) & 1);
      const uint32_t s0 = sm_s + slot * STB;
      uint4 lw[NTW];
      uint2 cw[NTW];
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        const uint8_t* wb = sm + slot * STB + XB + (ui * (R / 8) + nt) * 768;
        lw[nt] = reinterpret_cast<const uint4*>(wb)[lane];
        cw[nt] = reinterpret_cast<const uint2*>(wb + 512)[lane];
      }
      uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = r0;
      if (lane < 16) {
        const uint8_t* rb = sm + slot * STB + XB + WT + ui * 512;
        r0 = reinterpret_cast<const uint4*>(rb)[lane];
        r1 = reinterpret_cast<const uint4*>(rb + 256)[lane];
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int row = mt * 16 + xrow, pr = ui * M + row;
          n_ldsm4(row >= M ? n_sm(zrow) : s0 + pr * 128 + (((2 * j + xch) ^ (pr & 7)) << 4), a[j][mt]);
        }
      __syncwarp();
      if (lane == 0) n_arrive(empty_s + 8 * slot);
      uint32_t b[NTW][8];
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        n_dec(lw[nt].x, lw[nt].y, cw[nt].x, B4, &b[nt][0]);
        n_dec(lw[nt].z, lw[nt].w, cw[nt].y, B4, &b[nt][4]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NTW; ++nt) n_mma(acc[j % NA][mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
      const uint32_t rb[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      float sr[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sr[mt][0] = sr[mt][1] = sr[mt][2] = sr[mt][3] = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) n_mma(sr[mt], a[j][mt], rb[2 * j], rb[2 * j + 1]);
      if (i & 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) accr[1][mt][e] += sr[mt][e];
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) accr[0][mt][e] += sr[mt][e];
      }
    }
  }
  if (pdl_trig & 255) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (warp == NW) return;
  if (warp > NW) {
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" ::"n"(NC + NESC * 32) : "memory");
    return;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NC + NESC * 32) : "memory");
  float* redr = reinterpret_cast<float*>(sm) + WSK * TOKR * RP2;
  {
    const int wk = warp, g = lane >> 2, t = lane & 3;
    float* red = reinterpret_cast<float*>(sm) + wk * (TOKR * RP2);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NTW; ++nt) {
        const int tok = mt * 16 + g, row = nt * 8 + 2 * t;
        float v[4] = {acc[0][mt][nt][0], acc[0][mt][nt][1], acc[0][mt][nt][2], acc[0][mt][nt][3]};
#pragma unroll
        for (int c = 1; c < NA; ++c) { v[0] += acc[c][mt][nt][0]; v[1] += acc[c][mt][nt][1]; v[2] += acc[c][mt][nt][2]; v[3] += acc[c][mt][nt][3]; }
        *reinterpret_cast<float2*>(red + tok * RP2 + row) = make_float2(v[0], v[1]);
        *reinterpret_cast<float2*>(red + (tok + 8) * RP2 + row) = make_float2(v[2], v[3]);
      }
    if (t < 2) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int tok = mt * 16 + g;
        redr[(wk * TOKR + tok) * 2 + t] = (accr[0][mt][0] + accr[1][mt][0]) + (accr[0][mt][1] + accr[1][mt][1]);
        redr[(wk * TOKR + tok + 8) * 2 + t] = (accr[0][mt][2] + accr[1][mt][2]) + (accr[0][mt][3] + accr[1][mt][3]);
      }
    }
  }
  asm volatile("bar.sync 2, %0;" ::"n"(NC) : "memory");
  const float* red = reinterpret_cast<const float*>(sm);
  constexpr int R4 = R / 4;
  for (int e = tid; e < M * R4; e += NC) {
    const int tok = e / R4, row = (e - tok * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < WSK; ++k) {
      const float4 p = *reinterpret_cast<const float4*>(red + k * (TOKR * RP2) + tok * RP2 + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
#pragma unroll
    for (int k = 0; k < NESC; ++k) {
      const float* cr = corr + k * CSZ + tok * CP + row;
      v.x += cr[0]; v.y += cr[1]; v.z += cr[2]; v.w += cr[3];
    }
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)tok * 4096 + bx * R + row) = pk;
  }
  for (int e = tid; e < M * 2; e += NC) {
    const int tok = e >> 1, r = e & 1;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < WSK; ++k) v += redr[(k * TOKR + tok) * 2 + r];
    outr[(size_t)tok * 256 + 2 * bx + r] = v;
  }
}
template <int MT, int WSK, int NS, int NESC>
static void s2_launch(const CUtensorMap& xmap, const uint8_t* wg, __nv_bfloat16* out, float* outr, const int2* tab, int ec, int M,
                      int K, uint32_t b4, int gx, cudaStream_t st, int pdl_wait, int pdl_trig) {
  using C = NCfg<MT, 4, 1, WSK, 1, WSK * 512>;
  constexpr int SMEM = 1024 + NS * C::STB + NESC * C::CSZ * 4 + F12N_TCAP * 8 + 128;
  auto kern = s2pr_kernel<MT, WSK, NS, NESC>;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess, "s2pr smem ", SMEM);
    attr = true;
  }
  const int block = (WSK + 1 + NESC) * 32;
  if (pdl_wait > 0) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(gx);
    lc.blockDim = dim3(block);
    lc.dynamicSmemBytes = SMEM;
    lc.stream = st;
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at_[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xmap, wg, out, outr, tab, ec, M, K, b4, pdl_wait, pdl_trig));
  } else {
    kern<<<gx, block, SMEM, st>>>(xmap, wg, out, outr, tab, ec, M, K, b4, pdl_wait, pdl_trig);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
void s2pr_gemm(torch::Tensor x, torch::Tensor wg, torch::Tensor out, torch::Tensor outr, torch::Tensor tab, int64_t ec, int64_t b4,
               int64_t mt, int64_t wsk, int64_t ns, int64_t nesc, int64_t pdl_wait, int64_t pdl_trig) {
  const int M = x.size(0), K = x.size(1), N = out.size(1), gx = N / 32;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.stride(1) == 1 && x.stride(0) == K && out.is_contiguous() && outr.is_contiguous() &&
              outr.scalar_type() == at::kFloat && N == 4096 && out.size(0) == M && outr.size(0) == M && outr.size(1) == 2 * gx &&
              K % (wsk * 64) == 0 && M >= 1 && M <= 16 * mt, "s2pr: shape");
  TORCH_CHECK(wg.numel() == (int64_t)(K / (wsk * 64)) * gx * (4 * wsk * 768 + wsk * 512) && tab.numel() >= (int64_t)gx * ec * 2, "s2pr: pack");
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&enc), 12000, cudaEnableDefault, &qr);
    TORCH_CHECK(enc != nullptr, "s2pr: no cuTensorMapEncodeTiled");
  }
  CUtensorMap xmap;
  cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  cuuint32_t box[3] = {64u, (cuuint32_t)M, (cuuint32_t)wsk};
  cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult rc = enc(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "s2pr: tensor map ", (int)rc);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wgp = (const uint8_t*)wg.data_ptr();
  auto* op = (__nv_bfloat16*)out.data_ptr();
  float* orp = outr.data_ptr<float>();
  const int2* tp = (const int2*)tab.data_ptr();
  if (mt == 1 && wsk == 8 && ns == 4 && nesc == 4)
    s2_launch<1, 8, 4, 4>(xmap, wgp, op, orp, tp, (int)ec, M, K, (uint32_t)b4, gx, st, (int)pdl_wait, (int)pdl_trig);
  else if (mt == 2 && wsk == 4 && ns == 6 && nesc == 4)
    s2_launch<2, 4, 6, 4>(xmap, wgp, op, orp, tp, (int)ec, M, K, (uint32_t)b4, gx, st, (int)pdl_wait, (int)pdl_trig);
  else
    TORCH_CHECK(false, "s2pr: no instance");
}
"""
_AG_S2_CPP = 'void s2pr_gemm(torch::Tensor x, torch::Tensor wg, torch::Tensor out, torch::Tensor outr, torch::Tensor tab, int64_t ec, int64_t b4, int64_t mt, int64_t wsk, int64_t ns, int64_t nesc, int64_t pdl_wait, int64_t pdl_trig);\n'
_ag_s2_mod = None

def _ag_s2_source():
  assert _AG_T32_CUDA.count(_AG_S2_ANCHOR) == 1, 's2: f12n anchor'
  return _AG_T32_CUDA.split(_AG_S2_ANCHOR)[0] + _AG_S2_CUDA

def _ag_s2_build():
  global _ag_s2_mod
  if _ag_s2_mod is None:
    src = _ag_s2_source()
    tag = hashlib.sha256((src + _AG_S2_CPP).encode()).hexdigest()[:12]
    _ag_s2_mod = load_inline(name='ag_s2_' + tag, cpp_sources=_AG_S2_CPP, cuda_sources=src, functions=['s2pr_gemm'], extra_cuda_cflags=['-O3', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
  return _ag_s2_mod

def _ag_s2_router_units(rows4):
  """rows4 [G, 4, K] BF16 (per CTA: hi r0, lo r0, hi r1, lo r1) -> [G, K / 64, 512] uint8: the m16n8k16 B fragments
  (n = lane / 4 < 4, k = 16 j + 8 h + 2 (lane % 4) + e) of each 64-wide K unit, regs 0-3 of lanes 0-15 then regs 4-7."""
  G, _, K = rows4.shape
  dev = rows4.device
  v = rows4.contiguous().view(torch.int16).view(G, 4, K // 64, 64)
  lane, r, e = torch.arange(16, device=dev), torch.arange(8, device=dev), torch.arange(2, device=dev)
  k = (16 * (r // 2) + 8 * (r % 2))[None, :, None] + 2 * (lane % 4)[:, None, None] + e[None, None, :]
  n = (lane // 4)[:, None, None].expand(16, 8, 2)
  sel = v[:, n, :, k]
  sel = sel.view(16, 2, 4, 2, G, K // 64).permute(4, 5, 1, 0, 2, 3).contiguous()
  return sel.view(torch.uint8).view(G, K // 64, 512)

def _ag_s2_setup(weights, st, ext):
  """The S2 streams from the f12n pooler packs already built by _ag_t32_prepare (same configs, router bytes appended
  to every stage), checked against the f12n pooler (bit equal) and an FP64 router reference before use."""
  ag = st.get('ag_t32')
  if ag is None:
    return None
  wr = weights['router'].float()
  hi = wr.to(torch.bfloat16)
  lo = (wr - hi.float()).to(torch.bfloat16)
  ru = _ag_s2_router_units(torch.stack([hi[0::2], lo[0::2], hi[1::2], lo[1::2]], 1))
  s2 = {'ext': ext}
  for b, c in _AG_S2_CFG.items():
    ent = ag['f12n'].get(('pooler', b))
    if ent is None:
      continue
    key, fc = ent
    mt, wsk, ns, nesc = c
    if (fc[0], fc[1], fc[2], fc[3], fc[4], fc[6], fc[9]) != (mt, 4, 1, wsk, 1, nesc, 35):
      continue
    pk = ag['f12n_packs'][key]
    if (pk['n'], pk['k']) != (4096, 8192):
      continue
    nst, gx, wt = 8192 // (wsk * 64), 128, 4 * wsk * 768
    wg = torch.cat([pk['wg'].view(nst, gx, wt), ru.view(gx, nst, wsk * 512).transpose(0, 1)], 2).contiguous().view(-1)
    s2[b] = {'wg': wg, 'tab': pk['tab'], 'ec': pk['ec'], 'b4': pk['b4'], 'c': c, 'pk': pk, 'fc': fc}
  if len(s2) == 1:
    return None
  g = torch.Generator(device=wr.device)
  g.manual_seed(4401)
  w64 = weights['router'].double()
  hl64 = hi.double() + lo.double()
  for m in (8, 16, 32):
    e = s2.get(16 if m <= 16 else 32)
    if e is None:
      continue
    x = (torch.randn(m, 8192, generator=g, device=wr.device) * 0.5).to(torch.bfloat16)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=wr.device)
    outr = torch.empty((m, 256), dtype=torch.float32, device=wr.device)
    ext.s2pr_gemm(x, e['wg'], out, outr, e['tab'], e['ec'], e['b4'], *e['c'], 0, 0)
    ref = torch.empty((m, 4096), dtype=torch.bfloat16, device=wr.device)
    pk = e['pk']
    ag['ext'].f12n_gemm(x, pk['wg'], ref, _q32_none(x), pk['tab'], pk['ec'], pk['b4'], *e['fc'], 0, 0)
    torch.cuda.synchronize()
    d64 = (outr.double() - x.double() @ w64.t()).abs().max().item()
    dhl = (outr.double() - x.double() @ hl64.t()).abs().max().item()
    peq = bool(torch.equal(out, ref))
    print(f'S2 check m={m}: pooled bit-equal f12n {peq}, logits max|S2-fp64| {d64:.3e}, max|S2-hilo64| {dhl:.3e}', flush=True)
    if not (peq and dhl <= 2e-5 and torch.isfinite(outr).all().item()):
      return None
  return s2

def _ag_s2_prepare(weights, st):
  st['ag_s2'] = None
  if not S2_ON:
    return
  try:
    st['ag_s2'] = _ag_s2_setup(weights, st, _ag_s2_build())
  except Exception as ex:
    print('ag_s2 disabled:', repr(ex)[:200], flush=True)

def _ag_s2_pr(st, x, m):
  """(pooled BF16 [m, 4096], logits FP32 [m, 256]) from one S2 launch, or None (then the caller runs the B32 pair)."""
  s2 = st.get('ag_s2')
  e = s2.get(16 if m <= 16 else 32) if s2 else None
  if e is None or m > 32 or not _pdl(m) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16 != 0 or x.shape[1] != 8192:
    return None
  out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
  outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  infl = S2_INFL.get(m, F12N_INFL.get(('pooler', m), F12N_INFL.get(m, 0)) if isinstance(F12N_INFL, dict) else F12N_INFL)
  s2['ext'].s2pr_gemm(x, e['wg'], out, outr, e['tab'], e['ec'], e['b4'], *e['c'], 1, 2 | infl << 8)
  return out, outr
# ---- set 1 glue: projection / MoE prepare, Triton kernels (boundaries, routing, q/k prep), tuner, QKV32 / B32 flags
def _bfp_prepare(weights, st):
  st['bfp'] = None
  try:
    w5 = {k: weights[k].contiguous() for k in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router')}
    st['bfp'] = bfp_prepare(w5)
  except Exception as ex:
    print('bfp disabled:', repr(ex)[:160], flush=True)
_BFP_LAYER = {'qkv': 'qkv_gate', 'o': 'o', 'un': 'unpooler', 'pool': 'pooler', 'router': 'router'}
BFP_PDL_N = 2

def _bfp_pdl(T, prewait=0):
  global bfp_SK2_PDL
  bfp_SK2_PDL = (prewait or BFP_PDL_N) if _pdl(T) else 0

def _bfp_gemm(st, name, x, m, n, k, upstream_pdl=None, prewait=0):
  if upstream_pdl is None:
    upstream_pdl = name != 'qkv'
  y = _ag_t32_gemm(st, name, x, m, n, k, upstream_pdl=upstream_pdl)
  if y is not None:
    return y
  _bfp_pdl(m, prewait)
  return bfp_kernel_fn({'x': x, 'config': {'layer': _BFP_LAYER[name], 'm': m, 'n': n, 'k': k}}, st['bfp'])
_MA_MMAX = 384
_MA_EMAX = _MA_MMAX * 8
WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_DFLF = 160 * 4 * 4096
WGS_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)

def _ma_make_scratch(dev):
  s1 = torch.zeros(_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF + WGS_DFLF, dtype=torch.float32, device=dev)
  s1[_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF:].view(torch.int32).fill_(-1)
  return [torch.zeros(8 + 1024 + _MA_EMAX, dtype=torch.int32, device=dev), s1, torch.zeros((_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
SCRATCH_GUARD = 1 << 16
SCRATCH_SENTINEL = 1588444911

def _ma_prepare(weights, st):
  dev = weights['w13'].device
  I = H = 4096
  rb = torch.arange(I // 8, device=dev)
  g = torch.arange(8, device=dev)
  rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
  rowsB = torch.arange(H, device=dev)
  wA, sA, wB, sB = [], [], [], []
  for e in range(32):
    wA.append(_pack_codes(weights['w13'][e].view(torch.uint8), rowsA))
    sA.append(_pack_scales(weights['w13_sf'][e], rowsA))
    wB.append(_pack_codes(weights['w2'][e].view(torch.uint8), rowsB))
    sB.append(_pack_scales(weights['w2_sf'][e], rowsB))
  lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0 ** 64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 65535
  lut = (lut | lut << 16).to(torch.int32)
  st['ma_w'] = [torch.cat(wA), torch.cat(sA), weights['w13_gs'].float().contiguous(), torch.cat(wB), torch.cat(sB), weights['w2_gs'].float().contiguous(), lut.contiguous(), weights['post_expert_norm'].contiguous(), torch.cat([_fat_order(x, y) for x, y in zip(wA, sA)]), torch.cat([_fat_order(x, y) for x, y in zip(wB, sB)]), torch.cat([_unit_order(x, y) for x, y in zip(wA, sA)]), torch.cat([_unit_order(x, y) for x, y in zip(wB, sB)])]
  if '_wgs_on' in globals() and _wgs_on():
    wpos, kp = (_W64_POS if _w64_on() else None, _kp3_on())
    rowsW = _kperm_rows(rowsA) if kp else rowsA
    st['ma_w'].append(torch.cat([_wgs_copy(weights['w13'][e].view(torch.uint8), weights['w13_sf'][e], rowsW, wpos, kp) for e in range(32)]))
    st['ma_w'].append(torch.cat([_wgs_copy(weights['w2'][e].view(torch.uint8), weights['w2_sf'][e], rowsB, wpos, kp) for e in range(32)]))
    if _w64_on():
      rmod = _ml_build()
      rmod.w64_recode(st['ma_w'][12], 8192, 9216)
      rmod.w64_recode(st['ma_w'][13], 8192, 9216)
  if '-DOKC_W64S=1' in _MA_SFX:
    uA = torch.cat([_unit_order(_pack_codes(weights['w13'][e].view(torch.uint8), rowsA, _W64_POS), sA[e]) for e in range(32)])
    uB = torch.cat([_unit_order(_pack_codes(weights['w2'][e].view(torch.uint8), rowsB, _W64_POS), sB[e]) for e in range(32)])
    rmod = _ml_build()
    rmod.w64_recode(uA, 32768, 36864)
    rmod.w64_recode(uB, 32768, 36864)
    st['ma_w'][10], st['ma_w'][11] = uA, uB
  st['ma_scratch'] = [_guarded(t) for t in _ma_make_scratch(dev)]

def _to_i32(x64):
  x64 = x64 & 4294967295
  return (x64 - (x64 >= 2 ** 31).to(torch.int64) * 2 ** 32).to(torch.int32)

def _repack_q(wp, interleave):
  E, R, _ = wp.shape
  if interleave:
    wp = wp.view(E, 2, R // 32, 16, 2048).transpose(1, 2).reshape(E, R, 2048)
  x = wp.view(E, R // 16, 16, 256, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
  B3 = x[..., :8, :4]
  B2 = x[..., 8:, :4]
  B1 = x[..., :8, 4:]
  B0 = x[..., 8:, 4:]
  w = B0 & 15 | (B1 & 15) << 4 | (B2 & 15) << 8 | (B3 & 15) << 12 | B0 >> 4 << 16 | B1 >> 4 << 20 | B2 >> 4 << 24 | B3 >> 4 << 28
  w = _to_i32(w).reshape(E, R // 16, 64, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
  return w

def _repack_s(sf, interleave):
  E, R, _ = sf.shape
  if interleave:
    sf = sf.view(E, 2, R // 32, 16, 256).transpose(1, 2).reshape(E, R, 256)
  x = sf.view(E, R // 16, 16, 64, 4).permute(0, 1, 3, 2, 4)
  return torch.cat([x[:, :, :, :8, :], x[:, :, :, 8:, :]], dim=-1).contiguous()

# ---- set 1 Triton kernels: split-K GEMM, q/k prep, attention split / combine, boundaries, routing
@triton.jit
def _gemm_splitk(X, W, P, T, N, K, KSPLIT: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, USE_PDL: tl.constexpr=False):
  pn = tl.program_id(0)
  ps = tl.program_id(1)
  pt = tl.program_id(2)
  rn = pn * BN + tl.arange(0, BN)
  rt = pt * BT + tl.arange(0, BT)
  rk = tl.arange(0, BK)
  kbase = ps * KSPLIT
  w_ptr = W + rn[:, None].to(tl.int64) * K + (kbase + rk)[None, :]
  x_ptr = X + rt[None, :] * K + (kbase + rk)[:, None]
  tmask = rt[None, :] < T
  acc = tl.zeros([BN, BT], dtype=tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  for _k in range(0, KSPLIT, BK):
    w = tl.load(w_ptr)
    x = tl.load(x_ptr, mask=tmask, other=0.0)
    acc = tl.dot(w, x, acc)
    w_ptr += BK
    x_ptr += BK
  tl.store(P + ps * T * N + rt[None, :] * N + rn[:, None], acc, mask=tmask)

@triton.jit
def _gemm_splitk_ng(X, G, W, P, T, N, K, KSPLIT: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, USE_PDL: tl.constexpr=False):
  pn = tl.program_id(0)
  ps = tl.program_id(1)
  pt = tl.program_id(2)
  rn = pn * BN + tl.arange(0, BN)
  rt = pt * BT + tl.arange(0, BT)
  rk = tl.arange(0, BK)
  kbase = ps * KSPLIT
  w_ptr = W + rn[:, None].to(tl.int64) * K + (kbase + rk)[None, :]
  x_ptr = X + rt[None, :] * K + (kbase + rk)[:, None]
  g_ptr = G + rt[None, :] * K + (kbase + rk)[:, None]
  tmask = rt[None, :] < T
  acc = tl.zeros([BN, BT], dtype=tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  for _k in range(0, KSPLIT, BK):
    w = tl.load(w_ptr)
    x = tl.load(x_ptr, mask=tmask, other=0.0).to(tl.float32)
    gt = tl.load(g_ptr, mask=tmask, other=0.0)
    x3 = tl.reshape(x, [BK // 64, 64, BT])
    r = tl.rsqrt(tl.sum(x3 * x3, 1) / 64.0 + 1e-05)
    xn = tl.reshape(x3 * r[:, None, :], [BK, BT]) * tl.sigmoid(gt)
    acc = tl.dot(w, xn.to(tl.bfloat16), acc)
    w_ptr += BK
    x_ptr += BK
    g_ptr += BK
  tl.store(P + ps * T * N + rt[None, :] * N + rn[:, None], acc, mask=tmask)

@triton.jit
def _normgate(X, G, OUT, USE_PDL: tl.constexpr=False):
  t = tl.program_id(0)
  h = tl.arange(0, 16)[:, None]
  d = tl.arange(0, 64)[None, :]
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  x = tl.load(X + t * 1024 + h * 64 + d).to(tl.float32)
  x = x * tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1e-05)[:, None]
  x = x * tl.sigmoid(tl.load(G + t * 1024 + h * 64 + d))
  tl.store(OUT + t * 1024 + h * 64 + d, x.to(tl.bfloat16))

def dense_ng(x, gate, w, T, state=None):
  N, K = w.shape
  if T > 32 or (state is not None and state.get('mm_pick', {}).get((T, 'o'), False)):
    xn = torch.empty((T, K), device=x.device, dtype=torch.bfloat16)
    _normgate[T,](x, gate, xn, num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    return dense(xn, w, T, state, 'o')
  BN, BK = 64, 128
  BT = 16 if T <= 16 else 32
  S = 1
  P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
  grid = N // BN, S, triton.cdiv(T, BT)
  _gemm_splitk_ng[grid](x, gate, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  return P, S
TUNED_T = 1, 2, 4, 8, 16, 32, 64, 128, 256

def _bucket(T):
  for t in TUNED_T:
    if T <= t:
      return t
  return TUNED_T[-1]
BFP_MAX_T = 32
SK2_TRIG = 1
F12N_INFL = {16: 3, 8: 3, ('qkv_gate', 8): 0}
DENSE_BF16 = 'o', 'un'

def dense(x, w, T, state=None, name=None):
  N, K = w.shape
  if LTX_ARM is not None and T > 32:
    y = _ltx_mm(x, T, name, state)
    if y is not None:
      return y.view(1, T, N), 1
  mmp = state.get('mm_pick', {}) if state is not None else {}
  pick = mmp.get((T, name), mmp.get((_bucket(T), name), False))
  if pick == 'bfp' and T <= BFP_MAX_T and name in _BFP_LAYER and state.get('bfp') is not None:
    return _bfp_gemm(state, name, x, T, N, K).view(1, T, N), 1
  odt = torch.bfloat16 if T > 32 and name in DENSE_BF16 else torch.float32
  if pick is True or pick == 'bfp':
    out = torch.mm(x, w.t(), out_dtype=torch.float32).to(odt)
    return out.view(1, T, N), 1
  if T > 32:
    out = torch.mm(x, w.t(), out_dtype=torch.float32).to(odt)
    return out.view(1, T, N), 1
  BN, BK = 64, 128
  BT = 16 if T <= 16 else 32
  tiles = N // BN * triton.cdiv(T, BT)
  S = 1
  while tiles * S * 2 <= 600 and K // (S * 2) >= 2 * BK:
    S *= 2
  P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
  grid = N // BN, S, triton.cdiv(T, BT)
  _gemm_splitk[grid](x, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  return P, S
LTX_ARM = {'qkv128': 'dgl', 'qkv256': 'dgl', 'un128': 'wt', 'un256': 'lt'}

def _ltx_mm(x, T, name, state, r=None):
  if r is None:
    r = LTX_ARM.get(f'{name}{T}') if LTX_ARM else None
  lx = state.get('ltx') if state is not None else None
  if r is None or lx is None or name == 'pr':
    return None
  if r == 'wt':
    wt = lx['wt'].get(name)
    return torch.mm(x, wt, out_dtype=torch.float32).to(torch.bfloat16) if wt is not None else None
  e = lx['plans'].get((r, T, name))
  if e is None or not x.is_contiguous() or x.data_ptr() % 16:
    return None
  plan, idx, n = e
  out = torch.empty((T, n), device=x.device, dtype=torch.bfloat16)
  rc = plan.run(x, out, idx)
  if rc:
    raise RuntimeError(f'ltx cuBLASLt status {rc}')
  return out

def _ltx_pr(h, T, state):
  r = LTX_ARM.get(f'pr{T}') if LTX_ARM else None
  lx = state.get('ltx')
  if r is None or lx is None:
    return None
  if r == 'wt':
    return torch.mm(h, lx['wt']['pr'], out_dtype=torch.float32).view(1, T, -1), 1
  pooled = _ltx_mm(h, T, 'pool', state, r)
  if pooled is None:
    return None
  logits = _bfp_gemm(state, 'router', h, T, N_EXPERTS, HIDDEN)
  return (pooled, logits), -1

@triton.jit
def _f32_to_e4m3(x):
  x = tl.minimum(tl.maximum(x, -448.0), 448.0)
  bits = x.to(tl.int32, bitcast=True)
  sign = bits >> 24 & 128
  a = tl.abs(x)
  sub = (a * 512.0 + 0.5).to(tl.int32)
  ab = a.to(tl.int32, bitcast=True)
  r = ab + 524287 + (ab >> 20 & 1)
  r = r & 2146435072
  e = (r >> 23) - 120
  m = r >> 20 & 7
  nrm = e << 3 | m
  nrm = tl.minimum(nrm, 126)
  code = tl.where(a < 0.015625, sub, nrm)
  return code | sign

@triton.jit
def _qk_prep(P, S: tl.constexpr, T, POS, LOC, INVF, KC, VC, KS, VS, QOUT, Q8OUT, GOUT, qk_factor, ROPE: tl.constexpr, USE_PDL: tl.constexpr=False):
  t = tl.program_id(0)
  base = P + t * 2304
  hq = tl.arange(0, 16)[:, None]
  hk = tl.arange(0, 2)[:, None]
  i = tl.arange(0, 32)[None, :]
  d = tl.arange(0, 64)[None, :]
  qe = tl.zeros([16, 32], dtype=tl.float32)
  qo = tl.zeros([16, 32], dtype=tl.float32)
  ke = tl.zeros([2, 32], dtype=tl.float32)
  ko = tl.zeros([2, 32], dtype=tl.float32)
  v = tl.zeros([2, 64], dtype=tl.float32)
  g = tl.zeros([1024], dtype=tl.float32)
  gi = tl.arange(0, 1024)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  for s in range(S):
    b = base + s * T * 2304
    qe += tl.load(b + hq * 64 + 2 * i)
    qo += tl.load(b + hq * 64 + 2 * i + 1)
    ke += tl.load(b + 1024 + hk * 64 + 2 * i)
    ko += tl.load(b + 1024 + hk * 64 + 2 * i + 1)
    v += tl.load(b + 1152 + hk * 64 + d)
    g += tl.load(b + 1280 + gi)
  rq = tl.rsqrt(tl.sum(qe * qe + qo * qo, 1) / 64.0 + 1e-05)[:, None]
  rk = tl.rsqrt(tl.sum(ke * ke + ko * ko, 1) / 64.0 + 1e-05)[:, None]
  qe = qe * rq
  qo = qo * rq
  ke = ke * rk
  ko = ko * rk
  if ROPE:
    pos = tl.load(POS + t).to(tl.float32)
    ang = pos * tl.load(INVF + i)
    c = tl.cos(ang)
    sn = tl.sin(ang)
    qe, qo = qe * c - qo * sn, qe * sn + qo * c
    ke, ko = ke * c - ko * sn, ke * sn + ko * c
  qb = QOUT + t * 1024 + hq * 64 + 2 * i
  tl.store(qb, (qe * qk_factor).to(tl.bfloat16))
  tl.store(qb + 1, (qo * qk_factor).to(tl.bfloat16))
  q8b = Q8OUT + t * 1024 + hq * 64 + 2 * i
  tl.store(q8b, _f32_to_e4m3(qe).to(tl.uint8))
  tl.store(q8b + 1, _f32_to_e4m3(qo).to(tl.uint8))
  tl.store(GOUT + t * 1024 + gi, g)
  loc = tl.load(LOC + t).to(tl.int64)
  kinv = 1.0 / tl.load(KS)
  vinv = 1.0 / tl.load(VS)
  kb = KC + loc * 128 + hk * 64 + 2 * i
  tl.store(kb, _f32_to_e4m3(ke * kinv).to(tl.uint8))
  tl.store(kb + 1, _f32_to_e4m3(ko * kinv).to(tl.uint8))
  tl.store(VC + loc * 128 + hk * 64 + d, _f32_to_e4m3(v * vinv).to(tl.uint8))

@triton.jit
def _attn_split(Q, KC, VC, PT, SEQ, KS, ACC, ML, pt_stride, page_size, window, sm_scale, L: tl.constexpr, NSPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SLIDING: tl.constexpr):
  b = tl.program_id(0)
  s = tl.program_id(1)
  seq = tl.load(SEQ + b)
  m_off = tl.arange(0, BM)
  l_idx = m_off // 8
  hh = m_off % 8
  row_ok = m_off < L * 8
  qpos = seq + l_idx
  d = tl.arange(0, 64)
  qrow = (b * L + l_idx) * 16 + hh
  q0 = tl.load(Q + qrow[:, None] * 64 + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
  q1 = tl.load(Q + (qrow + 8)[:, None] * 64 + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
  total = seq + L
  if SLIDING:
    lo = tl.maximum(seq - window + 1, 0)
  else:
    lo = seq * 0
  n = total - lo
  per = tl.cdiv(tl.cdiv(n, NSPLIT), BN) * BN
  kst = lo + s * per
  ken = tl.minimum(total, kst + per)
  scale = sm_scale * 256.0 * tl.load(KS) * 1.4426950408889634
  m0 = tl.full([BM], float('-inf'), dtype=tl.float32)
  m1 = tl.full([BM], float('-inf'), dtype=tl.float32)
  l0 = tl.zeros([BM], dtype=tl.float32)
  l1 = tl.zeros([BM], dtype=tl.float32)
  a0 = tl.zeros([BM, 64], dtype=tl.float32)
  a1 = tl.zeros([BM, 64], dtype=tl.float32)
  for kb in range(kst, ken, BN):
    offs = kb + tl.arange(0, BN)
    kv_ok = offs < ken
    page = tl.load(PT + b * pt_stride + offs // page_size, mask=kv_ok, other=0)
    row = page.to(tl.int64) * page_size + offs % page_size
    kptr = row[:, None] * 128 + d[None, :]
    ok = kv_ok[None, :] & (offs[None, :] <= qpos[:, None])
    if SLIDING:
      ok = ok & (offs[None, :] > qpos[:, None] - window)
    k8 = tl.load(KC + kptr, mask=kv_ok[:, None], other=0).to(tl.int32)
    k16 = ((k8 & 127) << 7 | (k8 & 128) << 8).to(tl.int16).to(tl.float16, bitcast=True)
    k8b = tl.load(KC + kptr + 64, mask=kv_ok[:, None], other=0).to(tl.int32)
    k16b = ((k8b & 127) << 7 | (k8b & 128) << 8).to(tl.int16).to(tl.float16, bitcast=True)
    v8 = tl.load(VC + kptr, mask=kv_ok[:, None], other=0).to(tl.int32)
    v16 = ((v8 & 127) << 7 | (v8 & 128) << 8).to(tl.int16).to(tl.float16, bitcast=True)
    v8b = tl.load(VC + kptr + 64, mask=kv_ok[:, None], other=0).to(tl.int32)
    v16b = ((v8b & 127) << 7 | (v8b & 128) << 8).to(tl.int16).to(tl.float16, bitcast=True)
    sc = tl.where(ok, tl.dot(q0, tl.trans(k16)) * scale, float('-inf'))
    mn = tl.maximum(m0, tl.max(sc, 1))
    mu = tl.where(mn == float('-inf'), 0.0, mn)
    p = tl.exp2(sc - mu[:, None])
    al = tl.exp2(m0 - mu)
    l0 = l0 * al + tl.sum(p, 1)
    a0 = a0 * al[:, None] + tl.dot(p.to(tl.float16), v16)
    m0 = mn
    sc = tl.where(ok, tl.dot(q1, tl.trans(k16b)) * scale, float('-inf'))
    mn = tl.maximum(m1, tl.max(sc, 1))
    mu = tl.where(mn == float('-inf'), 0.0, mn)
    p = tl.exp2(sc - mu[:, None])
    al = tl.exp2(m1 - mu)
    l1 = l1 * al + tl.sum(p, 1)
    a1 = a1 * al[:, None] + tl.dot(p.to(tl.float16), v16b)
    m1 = mn
  ob0 = ((b * 2 + 0) * NSPLIT + s) * BM + m_off
  ob1 = ((b * 2 + 1) * NSPLIT + s) * BM + m_off
  tl.store(ACC + ob0[:, None] * 64 + d[None, :], a0)
  tl.store(ACC + ob1[:, None] * 64 + d[None, :], a1)
  tl.store(ML + ob0 * 2, m0)
  tl.store(ML + ob0 * 2 + 1, l0)
  tl.store(ML + ob1 * 2, m1)
  tl.store(ML + ob1 * 2 + 1, l1)

@triton.jit
def _attn_combine(ACC, ML, GATE, VS, OUT, L: tl.constexpr, NSPLIT: tl.constexpr, BM: tl.constexpr, SB: tl.constexpr, NORMGATE: tl.constexpr=True):
  t = tl.program_id(0)
  h = tl.program_id(1)
  b = t // L
  l = t % L
  g = h // 8
  m_row = l * 8 + h % 8
  d = tl.arange(0, 64)
  base = (b * 2 + g) * NSPLIT
  M = tl.full([SB], float('-inf'), dtype=tl.float32)
  for s0 in range(0, NSPLIT, SB):
    sidx = s0 + tl.arange(0, SB)
    sm = sidx < NSPLIT
    M = tl.maximum(M, tl.load(ML + ((base + sidx) * BM + m_row) * 2, mask=sm, other=float('-inf')))
  Mx = tl.max(M, 0)
  Mx = tl.where(Mx == float('-inf'), 0.0, Mx)
  den = tl.zeros([SB], dtype=tl.float32)
  num = tl.zeros([64], dtype=tl.float32)
  for s0 in range(0, NSPLIT, SB):
    sidx = s0 + tl.arange(0, SB)
    sm = sidx < NSPLIT
    rows = (base + sidx) * BM + m_row
    m_s = tl.load(ML + rows * 2, mask=sm, other=float('-inf'))
    l_s = tl.load(ML + rows * 2 + 1, mask=sm, other=0.0)
    w = tl.exp2(m_s - Mx)
    den += w * l_s
    a = tl.load(ACC + rows[:, None] * 64 + d[None, :], mask=sm[:, None], other=0.0)
    num += tl.sum(w[:, None] * a, 0)
  o = num / tl.sum(den, 0) * (256.0 * tl.load(VS))
  if NORMGATE:
    o = o * tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-05)
    gt = tl.load(GATE + t * 1024 + h * 64 + d)
    o = o * tl.sigmoid(gt)
  tl.store(OUT + t * 1024 + h * 64 + d, o.to(tl.bfloat16))

@triton.jit
def _gemm_o(X, G, W, AOUT, SUMS, STREAM, A1, B1, T, N, K: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, NORMGATE: tl.constexpr):
  pn = tl.program_id(0)
  pt = tl.program_id(1)
  rn = pn * BN + tl.arange(0, BN)
  rt = pt * BT + tl.arange(0, BT)
  rk = tl.arange(0, BK)
  tmask = rt[None, :] < T
  acc = tl.zeros([BN, BT], dtype=tl.float32)
  w_ptr = W + rn[:, None].to(tl.int64) * K + rk[None, :]
  x_ptr = X + rt[None, :] * K + rk[:, None]
  for _k in range(0, K, BK):
    w = tl.load(w_ptr)
    if NORMGATE:
      xv = tl.load(x_ptr, mask=tmask, other=0.0).to(tl.float32)
      gv = tl.load(G + rt[None, :] * K + (rk[:, None] + _k))
      xr = tl.reshape(xv, [BK // 64, 64, BT])
      rs = tl.rsqrt(tl.sum(xr * xr, 1) / 64.0 + 1e-05)
      xv = tl.reshape(xr * rs[:, None, :], [BK, BT]) * tl.sigmoid(gv)
      x = xv.to(tl.bfloat16)
    else:
      x = tl.load(x_ptr, mask=tmask, other=0.0)
    acc = tl.dot(w, x, acc)
    w_ptr += BK
    x_ptr += BK
  tl.store(AOUT + rt[None, :] * N + rn[:, None], acc, mask=tmask)
  st = tl.load(STREAM + rt[None, :] * N + rn[:, None], mask=tmask, other=0.0)
  a1v, b1v = _gate_ab(A1, rn)
  as_ = a1v[:, None] * st
  ba = b1v[:, None] * acc
  ok = (rt[None, :] < T) + tl.zeros([BN, BT], tl.int1)
  q0 = tl.sum(tl.where(ok, acc * acc, 0.0), 0)
  q1 = tl.sum(tl.where(ok, as_ * as_, 0.0), 0)
  q2 = tl.sum(tl.where(ok, as_ * ba, 0.0), 0)
  q3 = tl.sum(tl.where(ok, ba * ba, 0.0), 0)
  m = rt < T
  tl.atomic_add(SUMS + rt * 4 + 0, q0, mask=m)
  tl.atomic_add(SUMS + rt * 4 + 1, q1, mask=m)
  tl.atomic_add(SUMS + rt * 4 + 2, q2, mask=m)
  tl.atomic_add(SUMS + rt * 4 + 3, q3, mask=m)

@triton.jit
def _bnd1_apply(AOUT, SUMS, STREAM, A1, B1, G, S1OUT, HOUT, N: tl.constexpr, BC: tl.constexpr):
  t = tl.program_id(0)
  c0 = tl.program_id(1) * BC
  offs = c0 + tl.arange(0, BC)
  s0 = tl.load(SUMS + t * 4 + 0)
  s1q = tl.load(SUMS + t * 4 + 1)
  s2q = tl.load(SUMS + t * 4 + 2)
  s3q = tl.load(SUMS + t * 4 + 3)
  r = tl.rsqrt(s0 / N + 1e-08)
  r1 = tl.rsqrt((s1q + 2.0 * r * s2q + r * r * s3q) / N + 1e-05)
  a = tl.load(AOUT + t * N + offs)
  a1v, b1v = _gate_ab(A1, offs)
  s1 = a1v * tl.load(STREAM + t * N + offs) + b1v * a * r
  tl.store(S1OUT + t * N + offs, s1)
  tl.store(HOUT + t * N + offs, (s1 * r1 * (1.0 + tl.load(G + offs).to(tl.float32))).to(tl.bfloat16))

@triton.jit
def _route_a(P, S: tl.constexpr, T, BIAS, IDS, WTS, LS, LIDS, POOL, PSUM, BC: tl.constexpr):
  t = tl.program_id(0)
  j = tl.program_id(1)
  c = j * BC + tl.arange(0, BC)
  pooled = tl.zeros([BC], dtype=tl.float32)
  for s in range(S):
    pooled += tl.load(P + (s * T + t) * 4608 + c)
  tl.store(POOL + t * 4096 + c, pooled)
  tl.atomic_add(PSUM + t, tl.sum(pooled * pooled, 0))
  if j == 0:
    e = tl.arange(0, 256)
    logit = tl.zeros([256], dtype=tl.float32)
    for s in range(S):
      b = P + (s * T + t) * 4608
      logit += tl.load(b + 4096 + e) + tl.load(b + 4352 + e)
    sc = tl.sigmoid(logit * 0.1767766952966369)
    sel = sc + tl.load(BIAS + e)
    k8 = tl.arange(0, 8)
    ids = tl.zeros([8], dtype=tl.int32)
    wv = tl.zeros([8], dtype=tl.float32)
    for k in tl.static_range(8):
      idx = tl.argmax(sel, 0)
      val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
      ids = tl.where(k8 == k, idx, ids)
      wv = tl.where(k8 == k, val, wv)
      sel = tl.where(e == idx, float('-inf'), sel)
    wv = wv / (tl.sum(wv, 0) + 1e-15)
    tl.store(IDS + t * 8 + k8, ids)
    lid = (ids - tl.load(LS) + 256) % 256
    tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
    tl.store(WTS + t * 8 + k8, wv)

@triton.jit
def _route_b(POOL, PSUM, GPRE, XOUT, BC: tl.constexpr, PERMUTED: tl.constexpr):
  t = tl.program_id(0)
  c = tl.program_id(1) * BC + tl.arange(0, BC)
  r = tl.rsqrt(tl.load(PSUM + t) / 4096.0 + 1e-05)
  x = tl.load(POOL + t * 4096 + c) * r * (1.0 + tl.load(GPRE + c).to(tl.float32))
  if PERMUTED:
    ch = c // 64
    kk = c % 64
    kb = kk // 16
    rr = kk % 16
    po = ((t * 64 + ch) * 4 + rr % 8 // 2) * 16 + kb * 4 + rr // 8 * 2 + rr % 2
    tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
  else:
    tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))

@triton.jit
def _bnd2_sums(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, FOUT, SUMS, BC: tl.constexpr):
  t = tl.program_id(0)
  c = tl.program_id(1) * BC + tl.arange(0, BC)
  m = c < NU
  f = tl.zeros([BC], dtype=tl.float32)
  for s in range(S):
    f += tl.load(P + (s * T + t) * NU + c, mask=m, other=0.0)
  f = f * (1.0 + tl.load(GPOST + c).to(tl.float32))
  tl.store(FOUT + t * 8192 + c, f)
  st = tl.load(S1 + t * 8192 + c)
  a2v, b2v = _gate_ab(A2, c)
  as_ = a2v * st
  bf = b2v * f
  tl.atomic_add(SUMS + t * 4 + 0, tl.sum(f * f, 0))
  tl.atomic_add(SUMS + t * 4 + 1, tl.sum(as_ * as_, 0))
  tl.atomic_add(SUMS + t * 4 + 2, tl.sum(as_ * bf, 0))
  tl.atomic_add(SUMS + t * 4 + 3, tl.sum(bf * bf, 0))

@triton.jit
def _bnd2_apply(FOUT, SUMS, S1, A2, B2, GNEXT, SOUT, HOUT, N: tl.constexpr, BC: tl.constexpr):
  t = tl.program_id(0)
  c = tl.program_id(1) * BC + tl.arange(0, BC)
  s0 = tl.load(SUMS + t * 4 + 0)
  s1q = tl.load(SUMS + t * 4 + 1)
  s2q = tl.load(SUMS + t * 4 + 2)
  s3q = tl.load(SUMS + t * 4 + 3)
  r = tl.rsqrt(s0 / N + 1e-08)
  r2 = tl.rsqrt((s1q + 2.0 * r * s2q + r * r * s3q) / N + 1e-05)
  a2v, b2v = _gate_ab(A2, c)
  s2 = a2v * tl.load(S1 + t * N + c) + b2v * tl.load(FOUT + t * N + c) * r
  tl.store(SOUT + t * N + c, s2)
  tl.store(HOUT + t * N + c, (s2 * r2 * (1.0 + tl.load(GNEXT + c).to(tl.float32))).to(tl.bfloat16))

@triton.jit
def _gate_ab(G, offs, SIMPLIFY: tl.constexpr=False):
  w = tl.load(G + offs).to(tl.float32) / 0.3
  beta = tl.sigmoid(w)
  if SIMPLIFY:
    alpha = tl.sqrt(tl.maximum(1.0 - beta * beta, 0.001))
  else:
    alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 0.001))
  return alpha, beta

@triton.jit
def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr=False, GATE_IDENT: tl.constexpr=True):
  t = tl.program_id(0)
  offs = tl.arange(0, 8192)
  a1v, b1v = _gate_ab(A1, offs, SIMPLIFY=GATE_IDENT)
  stv = tl.load(STREAM + t * 8192 + offs)
  gw = 1.0 + tl.load(G + offs).to(tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  a = tl.zeros([8192], dtype=tl.float32)
  for s in range(S):
    a += tl.load(P + (s * T + t) * 8192 + offs)
  n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-08)
  s1 = a1v * stv + b1v * n
  tl.store(S1OUT + t * 8192 + offs, s1)
  hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-05) * gw
  tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

@triton.jit
def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr=False):
  t = tl.program_id(0)
  e = tl.arange(0, 256)
  logit = tl.zeros([256], dtype=tl.float32)
  pooled = tl.zeros([4096], dtype=tl.float32)
  c = tl.arange(0, 4096)
  biasv = tl.load(BIAS + e)
  gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
  lsv = tl.load(LS)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  for s in range(S):
    b = P + (s * T + t) * 4608
    logit += tl.load(b + 4096 + e) + tl.load(b + 4352 + e)
    pooled += tl.load(b + c)
  sc = tl.sigmoid(logit * 0.1767766952966369)
  sel = sc + biasv
  k8 = tl.arange(0, 8)
  ids = tl.zeros([8], dtype=tl.int32)
  wv = tl.zeros([8], dtype=tl.float32)
  for k in tl.static_range(8):
    idx = tl.argmax(sel, 0)
    val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
    ids = tl.where(k8 == k, idx, ids)
    wv = tl.where(k8 == k, val, wv)
    sel = tl.where(e == idx, float('-inf'), sel)
  wv = wv / (tl.sum(wv, 0) + 1e-15)
  tl.store(IDS + t * 8 + k8, ids)
  lid = (ids - lsv + 256) % 256
  tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
  tl.store(WTS + t * 8 + k8, wv)
  x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05) * gpre
  ch = c // 64
  kk = c % 64
  kb = kk // 16
  r = kk % 16
  if PERMUTED:
    po = ((t * 64 + ch) * 4 + r % 8 // 2) * 16 + kb * 4 + r // 8 * 2 + r % 2
    tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
  else:
    tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))

@triton.jit
def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr=False):
  t = tl.program_id(0)
  e = tl.arange(0, 256)
  c = tl.arange(0, 4096)
  biasv = tl.load(BIAS + e)
  gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
  lsv = tl.load(LS)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  logit = tl.load(LOGITS + t * 256 + e)
  pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
  sc = tl.sigmoid(logit * 0.1767766952966369)
  sel = sc + biasv
  k8 = tl.arange(0, 8)
  ids = tl.zeros([8], dtype=tl.int32)
  wv = tl.zeros([8], dtype=tl.float32)
  for k in tl.static_range(8):
    idx = tl.argmax(sel, 0)
    val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
    ids = tl.where(k8 == k, idx, ids)
    wv = tl.where(k8 == k, val, wv)
    sel = tl.where(e == idx, float('-inf'), sel)
  wv = wv / (tl.sum(wv, 0) + 1e-15)
  tl.store(IDS + t * 8 + k8, ids)
  lid = (ids - lsv + 256) % 256
  tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
  tl.store(WTS + t * 8 + k8, wv)
  x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05) * gpre
  ch = c // 64
  kk = c % 64
  kb = kk // 16
  r = kk % 16
  if PERMUTED:
    po = ((t * 64 + ch) * 4 + r % 8 // 2) * 16 + kb * 4 + r // 8 * 2 + r % 2
    tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
  else:
    tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))

@triton.jit
def _pexp_norm_sum(x_ptr, w_ptr, s_ptr, out_ptr, ids_ptr, TOPK: tl.constexpr, H: tl.constexpr, eps, BLOCK_H: tl.constexpr):
  tok = tl.program_id(0)
  offs = tl.arange(0, BLOCK_H)
  mask = offs < H
  w = 1.0 + tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
  acc = tl.zeros([BLOCK_H], dtype=tl.float32)
  for k in tl.static_range(TOPK):
    if tl.load(ids_ptr + tok * TOPK + k) >= 0:
      x = tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
      y = x * w
      y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
      acc += y * tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
  tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

@triton.jit
def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL: tl.constexpr=False, GATE_IDENT: tl.constexpr=True):
  t = tl.program_id(0)
  offs = tl.arange(0, 8192)
  m = offs < NU
  gp = 1.0 + tl.load(GPOST + offs).to(tl.float32)
  gn = 1.0 + tl.load(GNEXT + offs).to(tl.float32)
  a2v, b2v = _gate_ab(A2, offs, SIMPLIFY=GATE_IDENT)
  s1v = tl.load(S1 + t * 8192 + offs)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  f = tl.zeros([8192], dtype=tl.float32)
  for s in range(S):
    f += tl.load(P + (s * T + t) * NU + offs, mask=m, other=0.0)
  f = f * gp
  n = f * tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-08)
  s2 = a2v * s1v + b2v * n
  tl.store(SOUT + t * 8192 + offs, s2)
  hh = s2 * tl.rsqrt(tl.sum(s2 * s2, 0) / 8192.0 + 1e-05) * gn
  tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))

def _marlin_bank(weights):
  import types
  from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
  from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
  device = weights['w13'].device
  layer = types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True), intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16, w13_weight=weights['w13'].contiguous().clone(), w2_weight=weights['w2'].contiguous().clone(), w13_weight_scale=weights['w13_sf'].contiguous().clone(), w2_weight_scale=weights['w2_sf'].contiguous().clone(), w13_weight_scale_2=weights['w13_gs'].contiguous().clone(), w2_weight_scale_2=weights['w2_gs'].contiguous().clone())
  prepare_moe_nvfp4_layer_for_marlin(layer)
  expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
  expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
  return {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data, 'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data, 'expert_map': expert_map, 'size_n': layer.intermediate_size_per_partition, 'workspace': marlin_make_workspace(device, max_blocks_per_sm=4)}

def _marlin_experts(x, topk_weights, topk_ids, state):
  from sgl_kernel.scalar_type import scalar_types
  from sglang.kernels.ops.activation.activation import silu_and_mul
  from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
  from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
  bank = state['bank']
  num_tokens, size_k = x.shape
  size_n = bank['size_n']
  gemm1_n = 2 * size_n
  local_ids = topk_ids
  mc = state.get('marlin_cfg', {})
  cfgm = mc.get(num_tokens, mc.get(_bucket(num_tokens)))
  if cfgm is None:
    for block_size_m in (8, 16, 32, 48, 64):
      if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
        break
    atomic = False
  else:
    block_size_m, atomic = cfgm
  sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
  cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
  cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
  cache1 = cache13[:num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
  cache3 = cache13[:num_tokens * TOP_K * size_k].view(-1, size_k)
  common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=atomic, use_fp32_reduce=True, is_zp_float=False)
  ws = bank['workspace']
  cache1 = moe_wna16_marlin_gemm(x, cache1, bank['w13'], None, bank['w13_s'], bank['w13_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K, size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
  silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
  y = moe_wna16_marlin_gemm(cache2, cache3, bank['w2'], None, bank['w2_s'], bank['w2_gs'], None, None, None, ws, sorted_ids, block_experts, n_padded, topk_weights, top_k=1, size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
  m = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
  _pexp_norm_sum[num_tokens,](y, state['g_postexp'], topk_weights, m, local_ids, TOPK=TOP_K, H=size_k, eps=1e-08, BLOCK_H=4096, num_warps=8, num_stages=2)
  return m

def _graph_time(fn, flush, reps=9):
  fn()
  torch.cuda.synchronize()
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    fn()
  ts = []
  for _ in range(reps):
    _FLUSH_SINK.copy_(flush.sum())
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    g.replay()
    b.record()
    torch.cuda.synchronize()
    ts.append(a.elapsed_time(b) * 1000.0)
  ts.sort()
  return ts[len(ts) // 2]
_FLUSH_SINK = None

def _calib_bias(st, dev, g, log=False):
  router = st['pr'][D_EXPERT:].float()
  router = router[:N_EXPERTS] + router[N_EXPERTS:]
  gc = torch.Generator(device=dev).manual_seed(987654321)
  h = torch.randn(512, HIDDEN, generator=gc, device=dev)
  h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-05)
  sc = torch.sigmoid(h.double() @ router.double().T * 0.1767766952966369).float()
  idx = torch.arange(LOCAL_EXPERTS, device=dev).float()

  def stats(shape, delta):
    sel = sc + st['bias']
    sel[:, :LOCAL_EXPERTS] += delta * shape
    ids = sel.topk(TOP_K, dim=-1).indices
    loc = ids < LOCAL_EXPERTS
    rpt = float(loc.float().sum(-1).mean())
    counts = [torch.unique(ids[i:i + 32][loc[i:i + 32]]).numel() for i in range(0, 512, 32)]
    d32 = sum(counts) / len(counts)
    return rpt, d32
  best = None
  for width in (2.0, 3.0, 4.5, 6.0, 9.0):
    shape = torch.exp(-idx / width)
    lo, hi = 0.0, 3.0
    for _ in range(14):
      mid = 0.5 * (lo + hi)
      if stats(shape, mid)[0] < 1.6:
        lo = mid
      else:
        hi = mid
    rpt, d32 = stats(shape, hi)
    if best is None or abs(d32 - 15.7) < abs(best[3] - 15.7):
      best = shape, hi, rpt, d32
  st['bias'][:LOCAL_EXPERTS] += best[1] * best[0]
  if log:
    print(f'calib delta {best[1]:.3f} routes/token {best[2]:.2f} experts@32 {best[3]:.1f}', flush=True)

def _tune(st, log=False):
  dev = st['qkv'].device
  global _FLUSH_SINK
  flush = torch.zeros(int(60000000.0), dtype=torch.float32, device=dev)
  _FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
  g = torch.Generator(device=dev).manual_seed(12345)
  bias0 = st['bias'].clone()
  _calib_bias(st, dev, g, log)
  st['moe_pick'] = {}
  st['gluev2'] = {}
  st['marlin_cfg'] = {}
  st['mm_pick'] = {}
  pb_ok = {}
  for T in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    data = {'stream': torch.randn(T, HIDDEN, generator=g, device=dev), 'local_start': torch.zeros(1, dtype=torch.int32, device=dev)}
    o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    if T <= 4:
      want = max(2, int(round(2.57 * T / 1.0)) if T == 1 else 2 * T)
      for _ in range(40):
        _o, _s, _ids = _after_attention(data, st, o_in, None, T)
        if int(((_ids >= 0) & (_ids < LOCAL_EXPERTS)).sum()) >= min(want, 8 * T):
          break
        data['stream'] = torch.randn(T, HIDDEN, generator=g, device=dev)
        o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    best, bestt, bestv2 = None, 1e+30, True
    times, dfltv2 = {}, False
    msg = []
    nloc = ndis = -1
    for name, w, K in (('qkv', st['qkv'], HIDDEN), ('o', st['o'], 1024), ('pr', st['pr'], HIDDEN), ('un', st['unpool_slice'] if T <= 8 else st['unpool'], D_EXPERT)):
      xd = (torch.randn(T, K, generator=g, device=dev) * 0.1).to(torch.bfloat16)
      if st.get('bfp') is not None:
        st['mm_pick'][T, name] = 'bfp'
        try:
          if name == 'pr':
            t_bfp = _graph_time(lambda: (_bfp_gemm(st, 'pool', xd, T, D_EXPERT, HIDDEN), _bfp_gemm(st, 'router', xd, T, N_EXPERTS, HIDDEN)), flush, reps=5)
          else:
            nn = w.shape[0]
            t_bfp = _graph_time(lambda: _bfp_gemm(st, name, xd, T, nn, K), flush, reps=5)
        except Exception:
          t_bfp = 1e+30
      else:
        t_bfp = 1e+30
      st['mm_pick'][T, name] = False
      try:
        t_tri = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
      except Exception:
        t_tri = 1e+30
      st['mm_pick'][T, name] = True
      try:
        t_mm = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
      except Exception:
        t_mm = 1e+30
      t_bfpf = 1e+30
      if name == 'pr' and T <= 32 and st.get('bfp') is not None and 'bfp_fused_pooler_router' in globals():
        try:
          t_bfpf = _graph_time(lambda: bfp_fused_pooler_router(xd, st['bfp']), flush, reps=5)
        except Exception:
          t_bfpf = 1e+30
      opts = {False: t_tri, True: t_mm, 'bfp': t_bfp, 'bfpf': t_bfpf}
      bestp = min(opts, key=lambda p: opts[p])
      st['mm_pick'][T, name] = bestp
      if log:
        msg.append(f"{name}{ {False: 'T', True: 'M', 'bfp': 'B', 'bfpf': 'F'}[bestp]}:{opts[bestp]:.0f}")
    if st['bank'] is not None and T <= 384:
      xm = (torch.randn(T, D_EXPERT, generator=g, device=dev) * 0.1).to(torch.bfloat16)
      raw = torch.randint(0, N_EXPERTS, (T, 8), generator=g, device=dev, dtype=torch.int32)
      mids = torch.where(raw < LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
      mwt = torch.full((T, 8), 0.125, device=dev)
      bestm, bestmt = None, 1e+30
      for bs in (8, 16, 32, 48, 64):
        for atomic in (False, True):
          st['marlin_cfg'][T] = bs, atomic
          try:
            tm = _graph_time(lambda: _marlin_experts(xm, mwt, mids, st), flush, reps=5)
          except Exception:
            continue
          if tm < bestmt:
            bestm, bestmt = (bs, atomic), tm
      if bestm is not None:
        st['marlin_cfg'][T] = bestm
        if log:
          msg.append(f"mcfg{bestm[0]}{('a' if bestm[1] else '')}:{bestmt:.0f}")
      else:
        st['marlin_cfg'].pop(T, None)
    cands = [c for c in ('marlin', 'agent') if (c != 'marlin' or st['bank'] is not None) and (c != 'agent' or st['ma_ok'])]
    for moe in cands:
      if moe == 'marlin' and st['bank'] is None:
        continue
      if moe == 'agent' and not st['ma_ok']:
        continue
      st['moe_pick'][T] = moe
      for v2 in (True, False):
        st['gluev2'][T] = v2
        try:
          t = _graph_time(lambda: _after_attention(data, st, o_in, None, T), flush)
        except Exception as ex:
          if log:
            msg.append(f'{moe[:3]}{(2 if v2 else 1)}:X{repr(ex)[:40]}')
          continue
        if log:
          msg.append(f'{moe[:3]}{(2 if v2 else 1)}:{t:.0f}')
          if nloc < 0:
            _o, _s, _ids = _after_attention(data, st, o_in, None, T)
            loc = _ids[(_ids >= 0) & (_ids < LOCAL_EXPERTS)]
            nloc, ndis = int(loc.numel()), int(torch.unique(loc).numel())
        if t < times.get(moe, 1e+30):
          times[moe] = t
          if moe == DEFAULT_MOE:
            dfltv2 = v2
        if t < bestt:
          best, bestt, bestv2 = moe, t, v2
    if DEFAULT_MOE in times and best is not None and best != DEFAULT_MOE and times[best] > TUNE_MARGIN * times[DEFAULT_MOE]:
      best, bestv2 = DEFAULT_MOE, dfltv2
    st['moe_pick'][T] = best if best is not None else DEFAULT_MOE
    st['gluev2'][T] = bestv2
    tb = 1e+30
    if log:
      print(f'T{T}/{nloc}r{ndis}e ' + ' '.join(msg) + (f' pb:{tb:.0f}' if tb < 1000000000.0 else ''), flush=True)
    pb_ok[T] = tb < bestt
  pbmax = 0
  for T in (1, 2, 4, 8, 16, 32):
    if pb_ok.get(T):
      pbmax = T
    else:
      break
  st['bias'].copy_(bias0)
  st['pbmax'] = pbmax
  if log:
    print('tune: pbmax', pbmax, 'moe', st['moe_pick'], 'gluev2', st['gluev2'], flush=True)
  del flush
MOE2_T = (16,)
BND_NW_BIG = 16

def _bnd_nw(T):
  return 16 if T <= 32 else BND_NW_BIG
QKV32 = 1
QKV32_T = 16, 32
QKV32_V1 = 1
_Q32_REQ = None
_Q32_SERVED = False
_Q32_ATT = None
_Q32_ATT_USED = False
B32_ON = True
B32_T = 16, 32
B32_ANY = (16,)
B32_V8 = (8,)

def _q32_none(x):
  return torch.empty(0, dtype=torch.float32, device=x.device)

def _q32_out(layer, m):
  r = _Q32_REQ
  return r if layer == 'qkv_gate' and r is not None and r.shape[0] == m else None

def _q32_mark(o32):
  global _Q32_SERVED
  if o32 is not None:
    _Q32_SERVED = True

def _route8_mod(state):
  m2 = state.get('moe2')
  lg = m2.get('large') if isinstance(m2, dict) else None
  mod = lg.get('mod') if isinstance(lg, dict) else None
  return mod if mod is not None and hasattr(mod, 'route8') else None

B32_ROUTER_PREWAIT = 32 | 3
# ---- b1head (att231) attention with a cluster reduction: the sliding-window T 8 load
_ATT231_CPP = r"""
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
         torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws,
         torch::Tensor cnt, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, double log2_theta,
         double qk_log2, int64_t splits, int64_t variant, int64_t chunk_fixed, bool pdl);
int64_t max_clusters(int64_t variant, int64_t cs);
"""
_ATT231_V1_SRC = None
_ATT231_V1PM_SRC = r"""#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>
#define DEV __device__ __forceinline__
#define FULL 0xffffffffu
namespace {
__device__ __align__(16) const float _attn_dry_zero_scratch[128 * 66] = {};
#ifndef Q32_N
#define Q32_N 1280
#endif
__device__ __forceinline__ float q32_bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
struct Params {
  const __nv_bfloat16* qkv; long long stride_tok;
  const float* qkv32; float qkf;
  uint8_t* kc; uint8_t* vc; long long row_bytes;
  const int* pt; long long stride_pt; int page;
  const int* seq_lens; const long long* cache_loc;
  const float* k_scale; const float* v_scale;
  __nv_bfloat16* out;
  float* ws; int* cnt;
  float qk_log2;
  float log2_theta;
  int window;
  int hq, hkv, splits, npairs;
  int chunk_fixed;
  int pt_tokens;
  long long stride_out;
  int rows_req;
  int tok0;
  int pdl;
  int cluster;
  int dry;
};
#define GS 8
#define MAXG 32
DEV uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEV void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define KV_UNIT 1.0f
DEV uint32_t f8pair(uint32_t x) {
  uint32_t lo16 = prmt(x, 0, 0x3131);
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(d) : "r"(lo16));
  return d;
}
#else
#define KV_UNIT 0.00390625f
DEV uint32_t f8pair(uint32_t x) {
  return (x & 0x80008000u) | ((x >> 1) & 0x3F803F80u);
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
DEV uint32_t cvt2(uint32_t x16) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(d) : "r"(x16));
  return d;
}
DEV uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(d) : "r"(x));
  return d;
}
DEV void f8x4_to_h2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  lo = cvt2(x);
  hi = cvt2h(x);
}
DEV void f8x4_eo(uint32_t x, uint32_t& ev, uint32_t& od) {
  const uint32_t y = prmt(x, 0, 0x3120);
  ev = cvt2(y);
  od = cvt2h(y);
}
#else
DEV void f8x4_to_h2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  lo = f8pair(prmt(x, 0, 0x1404));
  hi = f8pair(prmt(x, 0, 0x3424));
}
DEV void f8x4_eo(uint32_t x, uint32_t& ev, uint32_t& od) {
  ev = f8pair(prmt(x, 0, 0x2404));
  od = f8pair(prmt(x, 0, 0x3414));
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define HAS_F8MMA 1
#else
#define HAS_F8MMA 0
#endif
DEV void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if HAS_F8MMA
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}
DEV uint32_t e4m3x2(float lo, float hi) {
#if HAS_F8MMA
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo));
  return d;
#else
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
#endif
}
DEV uint32_t h2(float a, float b) {
  __half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEV float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEV void st_as1(uint32_t a, float x, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n" ::"r"(a), "f"(x), "r"(bar) : "memory");
}
DEV uint32_t cl_map(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV float4 cl_ld4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEV void rope_sincos(float x, float* sn, float* cs) {
  const float k = rintf(x * 0.159154943091895336f);
  float r = fmaf(-k, 6.28318548202514648f, x);
  r = fmaf(-k, -1.74845553146951715e-7f, r);
  __sincosf(r, sn, cs);
}
DEV uint8_t to_e4m3(float x) { return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
DEV int swz(int r, int p) { return r * 128 + ((p ^ (r & 7)) << 4); }
DEV int swz16(int r, int c) { return r * 256 + (((c & 8) | ((c ^ r) & 7)) << 4); }
template <int L, int NWR, int NWK, int NS, bool F8, bool CVQ>
struct Cfg {
  static constexpr int NT = NWR * NWK * 32;
  static constexpr int MT = (L == 1) ? 1 : L;
  static constexpr int MPW = MT / NWR;
  static constexpr int HALF = MT >= 2 ? MT / 2 : 1;
  static constexpr int R = 16 * L;
  static constexpr int NCH = 4;
  static constexpr int NKS = NCH / 2;
  static constexpr int QS = 8 * L * 256;
  static constexpr int NEWKV = 2 * 32 * 128;
  static constexpr int RING = NWK * NS * 2 * 32 * 128;
  static constexpr int MERGE = NWK * R * (64 + 2) * 4;
  static constexpr int BODY = RING > MERGE ? RING : MERGE;
  static constexpr int PTD = 2 * NS;
  static constexpr int PTQ = NWK * PTD * 32 * 4;
  static constexpr bool CV = CVQ && (L > 1) && (NWR > 1) && (NWK == 1) && !F8;
  static constexpr int CVB = CV ? 2 * 2 * 32 * 256 : 0;
  static constexpr int SMEM = QS + NEWKV + BODY + PTQ + CVB + 64;
  // Launch smem: SMEM + the cluster receive buffer (4224 B), its mbarrier and 2112 B, padded by 40,960 B so that only one
  // CTA fits per SM. Two per SM get packed onto the few SMs the qkv GEMM leaves free, and the latency-bound tile slows.
  static constexpr int LAUNCH_SMEM = SMEM + 4224 + 16 + 2112 + 40960;
  static_assert(MT % NWR == 0, "m-tiles per warp");
};
#ifdef ATTN_TL
__device__ unsigned long long attn_tl[8192 * 16];
#define TL(k)                                                                                   \
  do { \
    if (threadIdx.x == 0) { \
      unsigned long long t_;                                                                    \
      asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t_));                                  \
      attn_tl[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = t_;                           \
    } \
  } while (0)
#else
#define TL(k) \
  do { \
  } while (0)
#endif
template <int L, int NWR, int NWK, int NS, bool F8, bool CVQ, int PAGE = 1>
__global__ void __launch_bounds__(NWR * NWK * 32) attn229_localmerge_b1pair8_kernel(Params pp) {
  Params p=pp;
  p.hq=16;p.hkv=2;p.page=PAGE;p.window=2048;p.row_bytes=128;p.npairs=1;
  p.splits=8;p.cluster=8;p.dry=0;p.rows_req=8;p.tok0=0;p.chunk_fixed=0;
  using C = Cfg<L, NWR, NWK, NS, F8, CVQ>;
  TL(0);
  extern __shared__ __align__(128) uint8_t smem[];
  __half* Qs = reinterpret_cast<__half*>(smem);
  uint8_t* Qs8 = smem;
  uint8_t* NK = smem + C::QS;
  uint8_t* NV = NK + 32 * 128;
  uint8_t* body = NV + 32 * 128;
  int* ptq_all = reinterpret_cast<int*>(body + C::BODY);
  uint8_t* cvb = body + C::BODY + C::PTQ;
  int* flag = reinterpret_cast<int*>(cvb + C::CVB);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wk = warp / NWR, wr = warp % NWR;
  const int split = blockIdx.x;
  constexpr int b=0,hp=0;
  const int group=blockIdx.y,headbase=2*group,kh=group>>2;
  const long long rowb = (long long)b * p.rows_req + p.tok0;
  const int g = lane >> 2, t4 = lane & 3;
  const bool last_split = split == p.splits - 1;
  const bool dry = p.dry && split == p.splits;
  if (dry && blockIdx.y != 0) return;
  {
    const uint32_t rbar = smem_addr(smem + C::SMEM + 4224);
    if (threadIdx.x == 0 && true) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(rbar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(rbar), "r"(4224) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  constexpr int QTASKS = 8 * L * 2 * 8;
  constexpr int QP = (QTASKS + C::NT - 1) / C::NT;
  constexpr int KV_TASKS = 8 * 8 * 2;
  // The last split's new-K/V pass (one task per thread) runs on threads KV0.., beside the q pass on threads 0..
  constexpr int KV0 = C::NT - KV_TASKS;
  static_assert(QTASKS <= KV0, "q and new-K/V passes on disjoint threads");
  const int kvt = tid - KV0;
  uint4 qraw[QP];
  uint4 nraw = make_uint4(0, 0, 0, 0);
  const bool q32on = p.qkv32 != nullptr;
  float q32r[QP][8], kv32r[8] = {};
  auto ld8 = [&](const float* s, float* d) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(s)), c = __ldcg(reinterpret_cast<const float4*>(s) + 1);
    d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w; d[4] = c.x; d[5] = c.y; d[6] = c.z; d[7] = c.w;
  };
  auto load_q = [&]() {
    if (q32on) {
#pragma unroll
      for (int u = 0; u < QP; ++u) {
        const int t = u * C::NT + tid;
        if (t < QTASKS) ld8(p.qkv32 + (rowb + (t >> 4)) * Q32_N + (headbase + ((t >> 3) & 1)) * 64 + (t & 7) * 8, q32r[u]);
      }
      if (last_split && kvt >= 0)
        ld8(p.qkv32 + (rowb + ((kvt >> 3) & 7)) * Q32_N + (p.hq + ((kvt >> 6) ? p.hkv : 0) + kh) * 64 + (kvt & 7) * 8, kv32r);
    } else {
#pragma unroll
    for (int u = 0; u < QP; ++u) {
      const int t = u * C::NT + tid;
      const int e = t & 7, h = (t >> 3) & 1, rho = t >> 4;
      const int j = rho, gq = 0;
      const int qh = headbase + h;
      qraw[u] = t < QTASKS ? *reinterpret_cast<const uint4*>(p.qkv + (rowb + j) * p.stride_tok + qh * 64 + e * 8)
                           : make_uint4(0, 0, 0, 0);
    }
    if (last_split && kvt >= 0) {
      const int e = kvt & 7, j = (kvt >> 3) & 7, isv = kvt >> 6;
      const int col = (p.hq + (isv ? p.hkv : 0) + kh) * 64 + e * 8;
      nraw = *reinterpret_cast<const uint4*>(p.qkv + (rowb + j) * p.stride_tok + col);
    }
    }
    if (split == 0 && tid < 16 * L) {
      const int j = tid >> 4, hq16 = tid & 15;
      const __nv_bfloat16* gp = p.qkv + (rowb + j) * p.stride_tok + (p.hq + 2 * p.hkv + 2 * hp * 8 + hq16) * 64;
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
    }
  };
  long long nloc = 0;
  float nks, nvs;
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(nks) : "l"(p.k_scale) : "memory");
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(nvs) : "l"(p.v_scale) : "memory");
  if (last_split && kvt >= 0) nloc = p.cache_loc[rowb + ((kvt >> 3) & 7)];
  if (!p.pdl) load_q();
  const int seqg = p.pt_tokens - p.rows_req + p.tok0;
  long long rowg = -1;
  {
    const int stg = p.window > 0 ? max(seqg - p.window + 1, 0) : 0;
    const int chg = ((seqg - stg + p.splits - 1) / p.splits + 31) & ~31;
    const int log_ = stg + split * chg, hig = min(log_ + chg, seqg);
    const int key = log_ + wk * 32 + lane;
    const int* ptg = p.pt + (long long)b * p.stride_pt;
    if (key < hig) rowg = p.page == 1 ? (long long)__ldg(ptg + key)
                                      : (((long long)__ldg(ptg + (key >> 6)) << 6) | (key & 63));
  }
  const int seq = p.seq_lens[b] + p.tok0;
  const int start = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int n_old = seq - start;
  const int chunk = p.chunk_fixed > 0 ? p.chunk_fixed : ((n_old + p.splits - 1) / p.splits + 31) & ~31;
  const int lo = start + split * chunk;
  const int hi = min(lo + chunk, seq);
  const int cap_hi = p.chunk_fixed > 0 ? min(lo + chunk, p.pt_tokens) : hi;
  const int ntiles = hi > lo ? (hi - lo + 31) >> 5 : 0;
  const int my_tiles = ntiles > wk ? 1 : 0;
  const uint8_t* kbase = p.kc + kh * 64;
  const uint8_t* vbase = p.vc + kh * 64;
  const int* ptb = p.pt + (long long)b * p.stride_pt;
  int* ptq = ptq_all + wk * C::PTD * 32;
  const int gt = wr * 32 + lane;
  auto pt_fetch = [&](int i) {
    if (wr != 0) return;
    const int key = lo + (wk + i * NWK) * 32 + lane;
    const bool ok = key < cap_hi;
    const int* src = ok ? ptb + (p.page == 1 ? key : (p.page == 64 ? (key >> 6) : key / p.page)) : ptb;
    cp_async4(smem_addr(ptq + (i % C::PTD) * 32 + lane), src, ok ? 4 : 0);
  };
  uint8_t* ring = body + wk * NS * 2 * 32 * 128;
  auto row_of = [&](int i) -> long long {
    const int key = lo + (wk + i * NWK) * 32 + lane;
    long long r = -1;
    if (key < cap_hi) r = p.page == 1 ? (long long)__ldg(ptb + key)
                                      : (p.page == 64 ? (((long long)__ldg(ptb + (key >> 6)) << 6) | (key & 63)) : (long long)__ldg(ptb + key / p.page) * p.page + key % p.page);
    return key < hi ? r : -1;
  };
  auto issue_rows = [&](long long myrow, int st) {
    uint8_t* ks = ring + st * 2 * 32 * 128;
    uint8_t* vs = ks + 32 * 128;
#pragma unroll
    for (int c = gt; c < 256; c += NWR * 32) {
      const int r = c >> 3, q = c & 7;
      const long long rr = __shfl_sync(FULL, myrow, r);
      const long long off = rr >= 0 ? rr * p.row_bytes + q * 16 : 0;
      cp_async16(smem_addr(ks + swz(r, q)), kbase + off, rr >= 0 && q<4 ? 16 : 0);
      cp_async16(smem_addr(vs + swz(r, q)), vbase + off, rr >= 0 && q<4 ? 16 : 0);
    }
  };
  auto issue = [&](int i, int st) {
    uint8_t* ks = ring + st * 2 * 32 * 128;
    uint8_t* vs = ks + 32 * 128;
    const int* q32 = ptq + (i % C::PTD) * 32;
    const int kb = lo + (wk + i * NWK) * 32;
#pragma unroll
    for (int c = gt; c < 256; c += NWR * 32) {
      const int r = c >> 3, q = c & 7;
      const int key = kb + r;
      const bool ok = key < hi;
      const long long rr = p.page == 1 ? (long long)q32[r] : (p.page == 64 ? (((long long)q32[r] << 6) | (key & 63)) : (long long)q32[r] * p.page + key % p.page);
      const long long off = ok ? rr * p.row_bytes + q * 16 : 0;
      cp_async16(smem_addr(ks + swz(r, q)), kbase + off, ok && q<4 ? 16 : 0);
      cp_async16(smem_addr(vs + swz(r, q)), vbase + off, ok && q<4 ? 16 : 0);
    }
  };
  auto group_sync = [&]() {
    if (NWR == 1) __syncwarp();
    else asm volatile("bar.sync %0, %1;\n" ::"r"(1 + wk), "r"(NWR * 32));
  };
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (seq != seqg || p.chunk_fixed > 0) rowg = row_of(0);
  issue_rows(rowg,0);
  cp_commit();
  TL(1);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (p.pdl) load_q();
  if (tid < QTASKS) {
    constexpr int TASKS = QTASKS;
#pragma unroll
    for (int u = 0; u < QP; ++u) {
      const int t = u * C::NT + tid;
      const bool act = t < TASKS;
      const int e = t & 7, h = (t >> 3) & 1, rho = t >> 4;
      const int j = rho, gq = 0;
      const int qh = headbase + h;
      float x[8];
      if (act && q32on) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = q32r[u][i];
      } else if (act) {
        const uint4 raw = qraw[u];
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(rb[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = 0.f;
      }
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FULL, ss, 1);
      ss += __shfl_xor_sync(FULL, ss, 2);
      ss += __shfl_xor_sync(FULL, ss, 4);
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (p.log2_theta != 0.f) {
        const float pos = (float)(seq + j);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int fi = e * 4 + m;
          const float inv = exp2f(-(float)(2 * fi) * (1.f / 64.f) * p.log2_theta);
          float sn, cs;
          rope_sincos(pos * inv, &sn, &cs);
          const float a = x[2 * m], c = x[2 * m + 1];
          x[2 * m] = a * cs - c * sn;
          x[2 * m + 1] = a * sn + c * cs;
        }
      }
      if (q32on) {
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = q32_bf16r(x[i] * p.qkf);
      }
      if (act) {
        if constexpr (F8) {
          const uint32_t w0 = e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16);
          const uint32_t w1 = e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16);
          *reinterpret_cast<uint2*>(Qs8 + rho * 128 + h * 64 + e * 8) = make_uint2(w0, w1);
        } else {
          uint4 o;
          o.x = h2(x[0], x[1]); o.y = h2(x[2], x[3]); o.z = h2(x[4], x[5]); o.w = h2(x[6], x[7]);
          *reinterpret_cast<uint4*>(Qs + rho * 128 + h * 64 + e * 8) = o;
        }
      }
    }
  }
  if (last_split) {
    // Zero NK / NV (32 rows x 128 B each) except the 16-byte chunks the new-K/V pass below writes: rows 0-7, logical
    // chunks 0-3 (swz). The two writers touch disjoint chunks, so no barrier between them.
    for (int i = tid; i < 2 * 32 * 128 / 16; i += C::NT)
      if (((i >> 3) & 31) >= 8 || ((i ^ (i >> 3)) & 7) >= 4) reinterpret_cast<uint4*>(NK)[i] = make_uint4(0, 0, 0, 0);
  }
  if (last_split && kvt >= 0) {
    const int e = kvt & 7, j = (kvt >> 3) & 7, isv = kvt >> 6;
    float x[8];
    if (q32on) {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = kv32r[i];
    } else {
      const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&nraw);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(rb[i]);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    ss += __shfl_xor_sync(FULL, ss, 4);
    if (!isv) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= rs;
      if (p.log2_theta != 0.f) {
        const float pos = (float)(seq + j);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int fi = e * 4 + m;
          const float inv = exp2f(-(float)(2 * fi) * (1.f / 64.f) * p.log2_theta);
          float sn, cs;
          rope_sincos(pos * inv, &sn, &cs);
          const float a = x[2 * m], c = x[2 * m + 1];
          x[2 * m] = a * cs - c * sn;
          x[2 * m + 1] = a * sn + c * cs;
        }
      }
    }
    const float inv = 1.f / (isv ? nvs : nks);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w0 |= (uint32_t)to_e4m3(x[i] * inv) << (8 * i);
#pragma unroll
    for (int i = 0; i < 4; ++i) w1 |= (uint32_t)to_e4m3(x[4 + i] * inv) << (8 * i);
    uint8_t* dst = (isv ? p.vc : p.kc) + nloc * p.row_bytes + kh * 64 + e * 8;
    if ((group&3)==0) *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    uint8_t* sm = (isv ? NV : NK) + swz(j, e >> 1) + (e & 1) * 8;
    *reinterpret_cast<uint2*>(sm) = make_uint2(w0, w1);
  }
  __syncthreads();
  TL(2);
  uint32_t grp = 0u;
  if (warp < 2) grp = *reinterpret_cast<const uint32_t*>(p.qkv + split * p.stride_tok + 20 * 64 + (headbase + warp) * 64 + 2 * lane);
  uint32_t qa[C::MPW][F8 ? C::NKS : C::NCH][4];
#pragma unroll
  for (int mi = 0; mi < C::MPW; ++mi) {
    const int mt = wr * C::MPW + mi;
    if constexpr (F8) {
#pragma unroll
      for (int k = 0; k < C::NKS; ++k) {
        if (L == 1) {
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs8 + g * 128 + k * 32 + 4 * t4);
          const bool h0 = k < 2;
          qa[mi][k][0] = h0 ? q0[0] : 0u;
          qa[mi][k][2] = h0 ? q0[4] : 0u;
          qa[mi][k][1] = h0 ? 0u : q0[0];
          qa[mi][k][3] = h0 ? 0u : q0[4];
        } else {
          const int h = mt / C::HALF, mtl = mt % C::HALF;
          const int rho = mtl * 16 + g;
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs8 + rho * 128 + h * 64 + k * 32 + 4 * t4);
          const uint32_t* q8 = reinterpret_cast<const uint32_t*>(Qs8 + (rho + 8) * 128 + h * 64 + k * 32 + 4 * t4);
          qa[mi][k][0] = q0[0];
          qa[mi][k][2] = q0[4];
          qa[mi][k][1] = q8[0];
          qa[mi][k][3] = q8[4];
        }
      }
      continue;
    }
#pragma unroll
    for (int c = 0; c < (F8 ? 0 : C::NCH); ++c) {
      if (L == 1) {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + g * 128 + c * 16 + 4 * t4);
        const uint32_t* q8 = reinterpret_cast<const uint32_t*>(Qs + g * 128 + 64 + c * 16 + 4 * t4);
        qa[mi][c][0]=q0[0];qa[mi][c][2]=q0[1];qa[mi][c][1]=q8[0];qa[mi][c][3]=q8[1];
      } else {
        const int h = mt / C::HALF, mtl = mt % C::HALF;
        const int rho = mtl * 16 + g;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + rho * 128 + h * 64 + c * 16 + 4 * t4);
        const uint32_t* q8 = reinterpret_cast<const uint32_t*>(Qs + (rho + 8) * 128 + h * 64 + c * 16 + 4 * t4);
        qa[mi][c % C::NCH][0] = q0[0];
        qa[mi][c % C::NCH][2] = q0[1];
        qa[mi][c % C::NCH][1] = q8[0];
        qa[mi][c % C::NCH][3] = q8[1];
      }
    }
  }
  const int head_l = (L == 1) ? 0 : (wr * C::MPW) / C::HALF;
  const int ch0 = (L == 1) ? 0 : head_l * 4;
  constexpr int NO = 8;
  float o[C::MPW][NO][4];
  float mrow[C::MPW][2], lrow[C::MPW][2];
#pragma unroll
  for (int mi = 0; mi < C::MPW; ++mi) {
    mrow[mi][0] = mrow[mi][1] = -INFINITY;
    lrow[mi][0] = lrow[mi][1] = 0.f;
#pragma unroll
    for (int n = 0; n < NO; ++n) o[mi][n][0] = o[mi][n][1] = o[mi][n][2] = o[mi][n][3] = 0.f;
  }
  const float sc = p.qk_log2 * nks / KV_UNIT;
  auto tile = [&](auto width, const uint8_t* ks, const uint8_t* vs, int kb, int nvalid, int mode) {
    constexpr int NT = decltype(width)::value;
    static_assert(NT == 4 || (!F8 && !C::CV), "task217 narrow/fused pass is native fp16 only");
    float s[C::MPW][NT][4];
#pragma unroll
    for (int mi = 0; mi < C::MPW; ++mi)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) s[mi][nt][0] = s[mi][nt][1] = s[mi][nt][2] = s[mi][nt][3] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint8_t* ktile = NT == 5 && nt == 4 ? NK : ks;
      const int kn = NT == 5 && nt == 4 ? 0 : nt;
      if constexpr (C::CV) {
#pragma unroll
        for (int c = 0; c < C::NCH; c += 2) {
          uint32_t x0, x1, x2, x3;
          ldsm4(smem_addr(ktile + swz16(kn * 8 + (lane & 7), 2 * (ch0 + c + (lane >> 4)) + ((lane >> 3) & 1))), x0, x1, x2,
                x3);
#pragma unroll
          for (int mi = 0; mi < C::MPW; ++mi) {
            mma16(s[mi][nt], qa[mi][c][0], qa[mi][c][1], qa[mi][c][2], qa[mi][c][3], x0, x1);
            mma16(s[mi][nt], qa[mi][c + 1][0], qa[mi][c + 1][1], qa[mi][c + 1][2], qa[mi][c + 1][3], x2, x3);
          }
        }
        continue;
      }
      if constexpr (F8) {
#pragma unroll
        for (int cg = 0; cg < C::NCH / 4; ++cg) {
          uint32_t x0, x1, x2, x3;
          ldsm4(smem_addr(ktile + swz(kn * 8 + (lane & 7), ch0 + cg * 4 + (lane >> 3))), x0, x1, x2, x3);
#pragma unroll
          for (int mi = 0; mi < C::MPW; ++mi) {
            const uint32_t* a = qa[mi][(2 * cg) % C::NKS];
            const uint32_t* a1 = qa[mi][(2 * cg + 1) % C::NKS];
            mma8(s[mi][nt], a[0], a[1], a[2], a[3], x0, x1);
            mma8(s[mi][nt], a1[0], a1[1], a1[2], a1[3], x2, x3);
          }
        }
        continue;
      }
#pragma unroll
      for (int cg = 0; cg < C::NCH / 4; ++cg) {
        const int r = kn * 8 + (lane & 7);
        const int q = ch0 + cg * 4 + (lane >> 3);
        uint32_t x0, x1, x2, x3;
        ldsm4(smem_addr(ktile + swz(r, q)), x0, x1, x2, x3);
        uint32_t bl[4], bh[4];
        f8x4_to_h2(x0, bl[0], bh[0]);
        f8x4_to_h2(x1, bl[1], bh[1]);
        f8x4_to_h2(x2, bl[2], bh[2]);
        f8x4_to_h2(x3, bl[3], bh[3]);
#pragma unroll
        for (int mi = 0; mi < C::MPW; ++mi)
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int c = (cg * 4 + u) % (F8 ? C::NKS : C::NCH);
            mma16(s[mi][nt], qa[mi][c][0], qa[mi][c][1], qa[mi][c][2], qa[mi][c][3], bl[u], bh[u]);
          }
      }
    }
    uint32_t pa[C::MPW][(NT + 1) / 2][4];
    float al_[C::MPW][2], be_[C::MPW][2];
#pragma unroll
    for (int mi = 0; mi < C::MPW; ++mi) {
      const int mt = wr * C::MPW + mi;
      int jrow[2];
      if (L == 1) { jrow[0] = jrow[1] = g; }
      else { const int mtl = mt % C::HALF; jrow[0] = 2 * mtl; jrow[1] = 2 * mtl + 1; }
      if (mode) {
        const bool causal = mode == 2, win = mode != 2 && p.window > 0;
        const int wlo = kb - seq + p.window - 1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const bool new8 = NT == 5 && nt == 4;
            const int kk = (new8 ? 0 : nt * 8) + 2 * t4 + (e & 1);
            const int jr = jrow[e >> 1];
            const bool ok = new8 ? kk <= jr
                : kk < nvalid && (!causal || kk <= jr) && (!win || kk + wlo >= jr);
            s[mi][nt][e] = ok ? s[mi][nt][e] : -INFINITY;
          }
      }
      float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) mx[e >> 1] = fmaxf(mx[e >> 1], s[mi][nt][e]);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(FULL, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(FULL, mx[hh], 2));
        if constexpr (F8) {
          const float mt_ = mx[hh];
          const float mn = fmaxf(mrow[mi][hh], mt_);
          const float mu = mn == -INFINITY ? 0.f : mn;
          al_[mi][hh] = fexp2((mrow[mi][hh] - mu) * sc);
          be_[mi][hh] = mt_ == -INFINITY ? 0.f : fexp2((mt_ - mu) * sc);
          mrow[mi][hh] = mn;
          mx[hh] = 8.f - (mt_ == -INFINITY ? 0.f : mt_) * sc;
          continue;
        }
      }
      if constexpr (!F8) {
        float mn[2];
        bool up = false;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          mn[hh] = fmaxf(mrow[mi][hh], mx[hh]);
          up = up || mn[hh] > mrow[mi][hh];
          mx[hh] = -(mn[hh] == -INFINITY ? 0.f : mn[hh]) * sc;
        }
        if (__any_sync(FULL, up)) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float al = mn[hh] > mrow[mi][hh] ? fexp2((mrow[mi][hh] - mn[hh]) * sc) : 1.f;
            mrow[mi][hh] = mn[hh];
            lrow[mi][hh] *= al;
#pragma unroll
            for (int n = 0; n < NO; ++n) {
              o[mi][n][2 * hh] *= al;
              o[mi][n][2 * hh + 1] *= al;
            }
          }
        }
      }
      float pr[((NT + 1) / 2) * 2][4] = {};
      float lt[2] = {0.f, 0.f};
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          pr[nt][e] = fexp2(fmaf(s[mi][nt][e], sc, mx[e >> 1]));
          lt[e >> 1] += pr[nt][e];
        }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        lrow[mi][hh] = F8 ? fmaf(lrow[mi][hh], al_[mi][hh], lt[hh] * be_[mi][hh]) : lrow[mi][hh] + lt[hh];
      if constexpr (F8) {
        pa[mi][0][0] = e4m3x2(pr[0][0], pr[0][1]) | (e4m3x2(pr[1][0], pr[1][1]) << 16);
        pa[mi][0][1] = e4m3x2(pr[0][2], pr[0][3]) | (e4m3x2(pr[1][2], pr[1][3]) << 16);
        pa[mi][0][2] = e4m3x2(pr[2][0], pr[2][1]) | (e4m3x2(pr[3][0], pr[3][1]) << 16);
        pa[mi][0][3] = e4m3x2(pr[2][2], pr[2][3]) | (e4m3x2(pr[3][2], pr[3][3]) << 16);
        continue;
      }
#pragma unroll
      for (int ks2 = 0; ks2 < (NT + 1) / 2; ++ks2) {
        pa[mi][ks2][0] = h2(pr[2 * ks2][0], pr[2 * ks2][1]);
        pa[mi][ks2][1] = h2(pr[2 * ks2][2], pr[2 * ks2][3]);
        pa[mi][ks2][2] = h2(pr[2 * ks2 + 1][0], pr[2 * ks2 + 1][1]);
        pa[mi][ks2][3] = h2(pr[2 * ks2 + 1][2], pr[2 * ks2 + 1][3]);
      }
    }
#pragma unroll
    for (int cc = 0; cc < C::NCH; ++cc) {
      if constexpr (C::CV) {
        uint32_t e0, e1, e2, e3, d0, d1, d2, d3;
        ldsm4t(smem_addr(vs + swz16(lane, 2 * (ch0 + cc))), e0, e1, e2, e3);
        ldsm4t(smem_addr(vs + swz16(lane, 2 * (ch0 + cc) + 1)), d0, d1, d2, d3);
#pragma unroll
        for (int mi = 0; mi < C::MPW; ++mi) {
          mma16(o[mi][2 * cc], pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], e0, e1);
          mma16(o[mi][2 * cc], pa[mi][1][0], pa[mi][1][1], pa[mi][1][2], pa[mi][1][3], e2, e3);
          mma16(o[mi][2 * cc + 1], pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], d0, d1);
          mma16(o[mi][2 * cc + 1], pa[mi][1][0], pa[mi][1][1], pa[mi][1][2], pa[mi][1][3], d2, d3);
        }
        continue;
      }
      uint32_t x0, x1, x2, x3;
      ldsm4t(smem_addr(vs + swz(lane, ch0 + cc)), x0, x1, x2, x3);
      if constexpr (F8) {
        const uint32_t be0 = prmt(x0, x1, 0x6420), be1 = prmt(x2, x3, 0x6420);
        const uint32_t bo0 = prmt(x0, x1, 0x7531), bo1 = prmt(x2, x3, 0x7531);
#pragma unroll
        for (int mi = 0; mi < C::MPW; ++mi) {
          float te[4] = {0.f, 0.f, 0.f, 0.f}, tod[4] = {0.f, 0.f, 0.f, 0.f};
          mma8(te, pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], be0, be1);
          mma8(tod, pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], bo0, bo1);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            if (L == 1 && ((cc < 4) != (hh == 0))) continue;
            const float a = al_[mi][hh], bb = be_[mi][hh];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              o[mi][2 * cc][2 * hh + u] = fmaf(o[mi][2 * cc][2 * hh + u], a, te[2 * hh + u] * bb);
              o[mi][2 * cc + 1][2 * hh + u] = fmaf(o[mi][2 * cc + 1][2 * hh + u], a, tod[2 * hh + u] * bb);
            }
          }
        }
        continue;
      }
      uint32_t e0, e1, e2, e3, d0, d1, d2, d3;
      f8x4_eo(x0, e0, d0);
      f8x4_eo(x1, e1, d1);
      f8x4_eo(x2, e2, d2);
      f8x4_eo(x3, e3, d3);
#pragma unroll
      for (int mi = 0; mi < C::MPW; ++mi) {
        mma16(o[mi][2 * cc], pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], e0, e1);
        mma16(o[mi][2 * cc], pa[mi][1][0], pa[mi][1][1], pa[mi][1][2], pa[mi][1][3], e2, e3);
        mma16(o[mi][2 * cc + 1], pa[mi][0][0], pa[mi][0][1], pa[mi][0][2], pa[mi][0][3], d0, d1);
        mma16(o[mi][2 * cc + 1], pa[mi][1][0], pa[mi][1][1], pa[mi][1][2], pa[mi][1][3], d2, d3);
      }
      if constexpr (NT == 5) {
        uint32_t n0, n1, n2, n3, ne0, ne1, nd0, nd1;
        ldsm4t(smem_addr(NV + swz(lane, ch0 + cc)), n0, n1, n2, n3);
        f8x4_eo(n0, ne0, nd0);
        f8x4_eo(n1, ne1, nd1);
#pragma unroll
        for (int mi = 0; mi < C::MPW; ++mi) {
          mma16(o[mi][2 * cc], pa[mi][2][0], pa[mi][2][1], pa[mi][2][2], pa[mi][2][3], ne0, ne1);
          mma16(o[mi][2 * cc + 1], pa[mi][2][0], pa[mi][2][1], pa[mi][2][2], pa[mi][2][3], nd0, nd1);
        }
      }
    }
  };
  cp_wait<0>();
  group_sync();
  TL(7);
  if (last_split && wk == NWK - 1) {
    const int kb = lo + wk * 32;
    tile(std::integral_constant<int, 5>{}, ring, ring + 32 * 128, kb, max(0, min(32, hi - kb)), 1);
  } else if (my_tiles) {
    const int kb = lo + wk * 32;
    tile(std::integral_constant<int, 4>{}, ring, ring + 32 * 128, kb, min(32, hi - kb), 1);
  }
  for(int h=0;h<2;++h){lrow[0][h]+=__shfl_xor_sync(FULL,lrow[0][h],1);lrow[0][h]+=__shfl_xor_sync(FULL,lrow[0][h],2);}
  __syncthreads();
  float* local = reinterpret_cast<float*>(body);
  constexpr int LM = 8*8*2*64;
#pragma unroll
  for(int h=0;h<2;++h){
#pragma unroll
    for(int c=0;c<4;++c){
      const int z=((wk*8+g)*2+h)*64+c*16+t4*4;
      *reinterpret_cast<float4*>(local+z)=make_float4(o[0][2*c][2*h],o[0][2*c+1][2*h],o[0][2*c][2*h+1],o[0][2*c+1][2*h+1]);
    }
    if(t4==0){const int z=(wk*8+g)*2+h;local[LM+z]=mrow[0][h]*sc;local[LM+128+z]=lrow[0][h];}
  }
  __syncthreads();
  constexpr int RBM=8*2*64;
  float* rb=reinterpret_cast<float*>(smem+C::SMEM);
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  const uint32_t rbase=cl_map(smem_addr(rb),wk), rbr=cl_map(smem_addr(rb+8*2*66),wk);
#pragma unroll
  for(int h=0;h<2;++h){
    float mm=-INFINITY;
#pragma unroll
    for(int w=0;w<8;++w)mm=fmaxf(mm,local[LM+(w*8+wk)*2+h]);
    float a=0.f,b_=0.f,lt=0.f;
#pragma unroll
    for(int w=0;w<8;++w){
      const int z=(w*8+wk)*2+h;const float mv=local[LM+z];
      const float wt=mv==-INFINITY?0.f:fexp2(mv-mm);
      const float2 v=*reinterpret_cast<const float2*>(local+z*64+2*lane);
      a=fmaf(wt,v.x,a);b_=fmaf(wt,v.y,b_);lt=fmaf(wt,local[LM+128+z],lt);
    }
    const int z=split*2+h;
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];\n"
                 ::"r"(rbase+(z*64+2*lane)*4),"f"(a),"f"(b_),"r"(rbr):"memory");
    if(lane==0){st_as1(rbase+(RBM+z)*4,mm,rbr);st_as1(rbase+(RBM+16+z)*4,lt,rbr);}
  }
  TL(8);
  float sg0, sg1;
  {
    const uint32_t gr0 = grp;
    const __nv_bfloat16* g0 = reinterpret_cast<const __nv_bfloat16*>(&gr0);
    sg0 = __frcp_rn(1.f + __expf(-__bfloat162float(g0[0])));
    sg1 = __frcp_rn(1.f + __expf(-__bfloat162float(g0[1])));
    asm volatile("" : "+f"(sg0), "+f"(sg1));
  }
  {
    const uint32_t rbar = smem_addr(smem + C::SMEM + 4224);
    uint32_t done = 0;
    while (!done)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(done) : "r"(rbar) : "memory");
  }
  TL(5);
  if(warp<2){
    const int h=warp,d=2*lane;float mm=-INFINITY;
#pragma unroll
    for(int j=0;j<8;++j)mm=fmaxf(mm,rb[RBM+j*2+h]);
    float a=0.f,b=0.f,lt=0.f;
#pragma unroll
    for(int j=0;j<8;++j){
      const int z=j*2+h;const float mv=rb[RBM+z];const float wt=mv==-INFINITY?0.f:fexp2(mv-mm);
      const float2 v=*reinterpret_cast<const float2*>(rb+z*64+d);
      a=fmaf(wt,v.x,a);b=fmaf(wt,v.y,b);lt=fmaf(wt,rb[RBM+16+z],lt);
    }
    const float inv=lt>0?nvs/lt:0;a*=inv;b*=inv;float ss=a*a+b*b;
#pragma unroll
    for(int dd=16;dd;dd>>=1)ss+=__shfl_xor_sync(FULL,ss,dd);
    const float rs=rsqrtf(ss*(1.f/64)+1e-5f);const int head=headbase+warp;
    __nv_bfloat16 y[2]={__float2bfloat16(a*rs*sg0),__float2bfloat16(b*rs*sg1)};
    *reinterpret_cast<uint32_t*>(p.out+split*p.stride_out+head*64+2*lane)=*reinterpret_cast<uint32_t*>(y);
  }
  TL(6);
}
template <int L, int NWR, int NWK, int NS, bool F8, bool CVQ, int PAGE = 1>
cudaError_t launch_t(const Params& p, int grid_x, int grid_y, cudaStream_t st, bool pdl) {
  using C = Cfg<L, NWR, NWK, NS, F8, CVQ>;
  static bool init = false, init_cl = false;
  if (!init) {
    cudaFuncSetAttribute(attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::LAUNCH_SMEM);
    init = true;
  }
  if (p.cluster && !init_cl) {
    cudaFuncSetAttribute(attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init_cl = true;
  }
  if (!pdl && !p.cluster) {
    attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE><<<dim3(grid_x, grid_y), C::NT, C::LAUNCH_SMEM, st>>>(p);
    return cudaSuccess;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid_x, grid_y);
  cfg.blockDim = dim3(C::NT);
  cfg.dynamicSmemBytes = C::LAUNCH_SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (p.cluster) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = p.cluster;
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
  return cudaLaunchKernelEx(&cfg, attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, p);
}
template <int L, int NWR, int NWK, int NS, bool F8, bool CVQ, int PAGE = 1>
int max_clusters_t(int cs) {
  using C = Cfg<L, NWR, NWK, NS, F8, CVQ>;
  cudaFuncSetAttribute(attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::LAUNCH_SMEM);
  cudaFuncSetAttribute(attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cs, 1);
  cfg.blockDim = dim3(C::NT);
  cfg.dynamicSmemBytes = C::LAUNCH_SMEM;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cs;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, attn229_localmerge_b1pair8_kernel<L, NWR, NWK, NS, F8, CVQ, PAGE>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
         torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, torch::Tensor ws,
         torch::Tensor cnt, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window, double log2_theta,
         double qk_log2, int64_t splits, int64_t variant, int64_t chunk_fixed, bool pdl,
         std::optional<torch::Tensor> qkv32, double qkf) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv32 = (qkv32.has_value() && qkv32->numel()) ? qkv32->data_ptr<float>() : nullptr;
  p.qkf = (float)qkf;
  TORCH_CHECK(!p.qkv32 || (hq == 16 && hkv == 2 && qkv32->dim() == 2 && qkv32->size(1) == Q32_N && qkv32->is_contiguous() &&
                          qkv32->size(0) * qkv.size(-1) == qkv.numel() && qkf > 0), "_q32: qkv32");
  p.stride_tok = qkv.stride(-2);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.row_bytes = hkv * 64;
  p.pt = pt.data_ptr<int>();
  p.stride_pt = pt.stride(0);
  p.page = (int)page;
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = reinterpret_cast<const long long*>(cache_loc.data_ptr<int64_t>());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.stride_out = out.dim() == 3 ? out.stride(1) : out.stride(0);
  TORCH_CHECK(out.stride(-1) == 1, "out: unit column stride");
  TORCH_CHECK(out.dim() == 2 || out.stride(0) == out.size(1) * out.stride(1), "out: tokens of a request must be evenly spaced");
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.qk_log2 = (float)(p.qkv32 ? qk_log2 / qkf : qk_log2);
  p.log2_theta = (float)log2_theta;
  p.window = (int)window;
  p.hq = (int)hq;
  p.hkv = (int)hkv;
  TORCH_CHECK(splits >= 1 && splits <= GS * GS, "splits out of range");
  p.splits = (int)splits;
  p.npairs = (int)(hkv / 2);
  p.chunk_fixed = (int)chunk_fixed;
  p.pt_tokens = (int)(pt.size(1) * page);
  p.pdl = pdl ? 1 : 0;
  p.cluster = (int)((variant >> 8) & 255);
  p.tok0 = (int)((variant >> 16) & 255);
  p.rows_req = (int)((variant >> 24) & 255);
  if (p.rows_req == 0) p.rows_req = (int)L;
  TORCH_CHECK(p.tok0 + L <= p.rows_req, "chunk past the request's block");
  TORCH_CHECK(qkv.dim() == 2 || qkv.stride(0) == p.rows_req * qkv.stride(1), "qkv: tokens of a request must be evenly spaced");
  TORCH_CHECK(p.cluster == 0 || (p.cluster >= 2 && p.cluster <= 16 && splits % p.cluster == 0 &&
                                 splits / p.cluster <= GS), "cluster merge: 2..16 CTAs dividing the splits");
  variant &= 255;
  p.dry = (int)((variant >> 7) & 1);
  variant &= 127;
  TORCH_CHECK(!p.dry || (p.cluster == 0 && splits > 1), "dry CTA: plain split launches only");
  TORCH_CHECK(cache_loc.numel() == seq_lens.size(0) * p.rows_req, "cache_loc: one row per token");
  const int batch = (int)seq_lens.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int gy = batch * p.npairs, gx = (int)splits + p.dry;
  TORCH_CHECK(L==8 && hq==16 && hkv==2 && (page==1 || page==64) && window==2048 && batch==1 && splits==8,
      "b1 micro q1 shape");
  p.cluster=8;p.splits=8;p.dry=0;
  auto err=page==64?launch_t<1,1,8,1,false,false,64>(p,8,8,st,pdl):launch_t<1,1,8,1,false,false,1>(p,8,8,st,pdl);
  TORCH_CHECK(err==cudaSuccess,"b1 micro q1 launch: ",cudaGetErrorString(err));
}
int64_t max_clusters(int64_t variant,int64_t cs) {
 return cs==8?min(max_clusters_t<1,1,8,1,false,false,1>(8),max_clusters_t<1,1,8,1,false,false,64>(8)):0;
}
"""
_ATT231_CPP_PM = _ATT231_CPP.replace('bool pdl);', r"""bool pdl,
         std::optional<torch::Tensor> qkv32, double qkf);""")
ATT231_V1PM = True
_ATT231_MODS = {}

def _att231_build(L, pm=None):
  import hashlib
  from torch.utils.cpp_extension import load_inline
  pm = L == 8 and (ATT231_V1PM if pm is None else pm)
  key = 'v1pm' if pm else L
  if key not in _ATT231_MODS:
    src = _ATT231_V1PM_SRC if pm else _ATT231_V1_SRC
    cpp = _ATT231_CPP_PM if pm else _ATT231_CPP
    tag = hashlib.sha1((src + cpp).encode()).hexdigest()[:12]
    _ATT231_MODS[key] = load_inline('b1head_' + tag, cpp_sources=cpp, cuda_sources=src, functions=['run', 'max_clusters'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'], verbose=False)
  return _ATT231_MODS[key]

def _att231_prepare(st, device):
  st['att231'] = {}
  if torch.cuda.get_device_capability(device) == (9, 0):
    for L in (8,):
      mod = _att231_build(L)
      caps = int(mod.max_clusters(0, 8)), int(mod.max_clusters(1, 8))
      if min(caps) > 0:
        st['att231'][L] = mod
    st['att231_ws'] = _guarded(torch.empty(1, dtype=torch.float32, device=device))
    st['att231_cnt'] = _guarded(torch.zeros(1, dtype=torch.int32, device=device))

def _att231_supported(cfg, state, qkv, kc, vc):
  return cfg['batch'] == 1 and cfg['q_len'] in state.get('att231', {}) and cfg['window'] == 2048 and cfg['rope_theta'] == 500000.0 and cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and cfg['head_dim'] == 64 and cfg['page_size'] in (1, 64) and kc.shape[1] == cfg['page_size'] and kc.shape[2:] == (2, 64) and vc.shape == kc.shape and qkv.shape[-1] == 2304 and qkv.stride(-1) == 1

def _att231_launch(data, state, qkv):
  import math
  cfg = data['config']
  L = cfg['q_len']
  out = torch.empty((L, 1024), dtype=torch.bfloat16, device=qkv.device)
  global _Q32_ATT_USED
  mod = state['att231'][L]
  pm = mod is _ATT231_MODS.get('v1pm')
  q32a = _Q32_ATT if pm and QKV32 and QKV32_V1 and _Q32_ATT is not None and _Q32_ATT.shape[0] == L else None
  _Q32_ATT_USED = q32a is not None
  mod.run(qkv, data['k_cache'].view(torch.uint8), data['v_cache'].view(torch.uint8), data['page_table'], data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'], out, state['att231_ws'], state['att231_cnt'], L, 16, 2, cfg['page_size'], cfg['window'], math.log2(500000.0), cfg['sm_scale'] * cfg['qk_scale_factor'] * LOG2E, 8, 8 << 8, 0, bool(_pdl(L)), *((q32a, float(cfg['qk_scale_factor'])) if pm else ()))
  return out

# ---- set 1 prepare, Q32 checks, attention launch (_launch7), guards, _set1_kernel_fn, _after_attention (T 8-32)
def _set1_prepare(weights):
  dev = weights['qkv_gate'].device
  ltx_slot = None
  router = weights['router'].float()
  hi = router.to(torch.bfloat16)
  lo = (router - hi.float()).to(torch.bfloat16)
  st = {}
  st['qkv'] = weights['qkv_gate'].contiguous()
  st['o'] = weights['o'].contiguous()
  st['pr'] = torch.cat([weights['pooler'], hi, lo], 0).contiguous()
  st['unpool'] = weights['unpooler'].contiguous()
  st['unpool_slice'] = weights['unpooler'][:1024].contiguous()
  st['gate1'] = weights['attn_residual_gate'].contiguous()
  st['gate2'] = weights['ffn_residual_gate'].contiguous()
  st['g_preffn'] = weights['pre_ffn_norm'].contiguous()
  st['g_preexp'] = weights['pre_expert_norm'].contiguous()
  st['g_postexp'] = weights['post_expert_norm'].contiguous()
  st['g_postffn'] = weights['post_ffn_norm'].contiguous()
  st['g_next'] = weights['next_pre_attn_norm'].contiguous()
  st['bias'] = weights['router_bias'].float().contiguous()
  st['w13q'] = _repack_q(weights['w13'].view(torch.uint8), True)
  st['w13s'] = _repack_s(weights['w13_sf'].view(torch.uint8), True)
  st['gs13'] = weights['w13_gs'].float().contiguous()
  st['w2q'] = _repack_q(weights['w2'].view(torch.uint8), False)
  st['w2s'] = _repack_s(weights['w2_sf'].view(torch.uint8), False)
  st['gs2'] = weights['w2_gs'].float().contiguous()
  st['invf0'] = torch.zeros(32, device=dev)
  st['invf'] = (1.0 / 500000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64)).contiguous()
  import threading
  errs = []

  def _build(fn):
    try:
      fn()
    except Exception as ex:
      errs.append(ex)
  global _MA_SFX
  _MA_SFX = _MA_SFX_IF_PRMT + ('-DOKC_W64S=1',) if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'], weights['w2_sf']) else ()
  import functools as _ft
  _jobs = _mg_a_jobs()
  if torch.cuda.get_device_capability() == (9, 0):
    _jobs += [_ft.partial(_att231_build, 8)]
  ths = [threading.Thread(target=_build, args=(f,)) for f in _jobs]
  for th in ths:
    th.start()
  for th in ths:
    th.join()
  if errs:
    raise errs[0]
  _ma_prepare(weights, st)
  _bfp_prepare(weights, st)
  _ag_t32_prepare(weights, st)
  _ag_s2_prepare(weights, st)
  st['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
  st['rt_buf'] = torch.zeros(st['nsm'] * 8256 + 4096, dtype=torch.uint8, device=dev)
  st['fa3'] = None
  st['bank'] = None
  st['att_ok'] = True
  st['ma_ok'] = True
  st['pbmax'] = 2
  st['moe_pick'] = {}
  try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    st['fa3'] = flash_attn_with_kvcache
    st['bank'] = None if _static_ok(st) else _marlin_bank(weights)
  except Exception as ex:
    print('fallback (no sgl_kernel/sglang):', repr(ex)[:200])
  if _static_ok(st):
    _apply_static_tune(st)
  else:
    try:
      _tune(st, log=_TUNE_LOG)
    except Exception as ex:
      print('tune failed:', repr(ex)[:200], flush=True)
      st['pbmax'] = 2
      st['moe_pick'] = {}
      st['gluev2'] = {}
      st['marlin_cfg'] = {}
      st['mm_pick'] = {}
  for k, v in PIN_PICK.items():
    st.setdefault('mm_pick', {})[k] = v
  torch.cuda.synchronize()
  _att231_prepare(st, dev)
  if st.get('att_ok'):
    _attn_selftest(st)
  _check_guards()
  st['moe2'] = _hb_prepare({k: weights[k] for k in ('w13', 'w13_sf', 'w13_gs', 'w2', 'w2_sf', 'w2_gs', 'post_expert_norm')})
  st['x9'] = None
  try:
    if torch.cuda.get_device_capability() == (9, 0):
      pass
  except Exception as ex:
    print('x9 attention verify unavailable:', repr(ex)[:200], flush=True)
  _q32_validate(st)
  return st

def _q32_validate(st):
  global QKV32, QKV32_V1, _Q32_REQ, _Q32_SERVED
  if not QKV32:
    return
  ok = v1ok = True
  try:
    W = st['qkv']
    dev = W.device
    g = torch.Generator(device=dev).manual_seed(4242)
    for T in QKV32_T + ((8,) if QKV32_V1 else ()):
      x = torch.randn((T, HIDDEN), generator=g, device=dev).to(torch.bfloat16)
      _Q32_REQ, _Q32_SERVED = torch.full((T, 1280), float('nan'), device=dev), False
      y = _bfp_gemm(st, 'qkv', x, T, W.shape[0], HIDDEN)
      torch.cuda.synchronize()
      q32, served = _Q32_REQ, _Q32_SERVED
      _Q32_REQ, _Q32_SERVED = None, False
      good = _q32_good(q32, served, y, x, W)
      if T in QKV32_T:
        ok = ok and good
      else:
        v1ok = v1ok and good and served
      print(f'Q32 validate T {T}: served {served} ok {good}', flush=True)
    if ok and st.get('att_ok'):
      ok = _q32_att_check()
    if ok and v1ok and QKV32_V1 and 8 in st.get('att231', {}):
      v1ok = _q32_chk3(((1, 8, 2048, 2500, 1), (1, 8, 2048, 300, 1), (1, 8, 2048, 2500, 64)), lambda d, a: _q32_l231(st, d, a))
  except Exception as ex:
    print('Q32 validate error:', repr(ex)[:200], flush=True)
    ok = False
  _Q32_REQ, _Q32_SERVED = None, False
  if not ok:
    QKV32 = 0
  if not (ok and v1ok):
    QKV32_V1 = 0
  print(f'Q32 validate: {ok}, V1s {bool(QKV32_V1)}', flush=True)

def _q32_good(q32, served, y, x, W):
  ref = x.float() @ W[:1280].float().T
  return not served or (bool(torch.isfinite(q32).all()) and bool(((q32 - y[:, :1280].float()).abs() <= q32.abs() * 2.0 ** (-8) + 1e-06).all()) and bool(((q32 - ref).abs() <= ref.abs() * 0.001 + 0.001).all()))

def _q32_chk3(cases, launch):
  dev = torch.device('cuda')
  g = torch.Generator(device=dev).manual_seed(4243)
  one = torch.ones((), dtype=torch.float32, device=dev)
  ok = True
  for B, L, window, ctx, P in cases:
    cfg = dict(batch=B, q_len=L, tokens=B * L, num_q_heads=16, num_kv_heads=2, head_dim=64, page_size=P, window=window, rope_theta=500000.0 if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
    per = (ctx + L + P - 1) // P
    pt = torch.randperm(B * per, generator=g, device=dev).to(torch.int32).view(B, per)
    pos = ctx + torch.arange(L, device=dev)
    loc = (pt.long()[:, pos // P] * P + pos % P).reshape(-1)
    kc, vc = (torch.randn((B * per, P, 2, 64), generator=g, device=dev).to(torch.float8_e4m3fn) for _ in range(2))
    y = torch.randn((B * L, 2304), generator=g, device=dev)
    runs = []
    for r in range(3):
      qkv = y.to(torch.bfloat16)
      if r:
        qkv[:, :1280] = 0
      d = {'config': cfg, 'qkv': qkv, 'seq_lens': torch.full((B,), ctx, dtype=torch.int32, device=dev), 'cache_loc': loc, 'k_cache': kc.clone(), 'v_cache': vc.clone(), 'page_table': pt, 'k_scale': one, 'v_scale': one}
      o, used = launch(d, y[:, :1280].contiguous() if r == 1 else None)
      torch.cuda.synchronize()
      kv = torch.cat([d[k].view(torch.uint8).reshape(-1, 128)[loc] for k in ('k_cache', 'v_cache')])
      runs.append((o.float().reshape(B * L, 16, 64), kv, used))
    d1 = (runs[1][0] - runs[0][0]).abs().mean(-1)
    d2 = (runs[2][0] - runs[0][0]).abs().mean(-1)
    e1, e2 = float(d1.mean()), float(d2.mean())
    worst = float((d1 / d2.clamp_min(1e-06)).max())
    kv_eq = float((runs[1][1] == runs[0][1]).float().mean())
    f0, f1 = (rr[1].view(torch.float8_e4m3fn).float() for rr in runs[:2])
    kv_far = int(((f1 - f0).abs() > 0.13 * torch.maximum(f1.abs(), f0.abs()) + 2.0 ** (-7)).sum())
    good = runs[1][2] and not runs[0][2] and bool(torch.isfinite(runs[1][0]).all()) and e2 > 0.05 and e1 < 0.1 * e2 and worst < 0.25 and bool(torch.isfinite(f1).all()) and kv_far == 0 and kv_eq >= 0.9
    ok = ok and good
    print(f'Q32 check B{B} L{L} w{window} ctx{ctx} p{P}: |d| {e1:.2e} vs ignored {e2:.2e}, worst head ratio {worst:.3f}, kv codes eq {kv_eq:.4f}, over one step {kv_far}, ok {good}', flush=True)
  return ok

def _q32_l7(d, a):
  global _Q32_ATT
  _Q32_ATT = a
  try:
    return _launch7(d, pdl=_pdl(d['config']['batch'])), _Q32_ATT_USED
  finally:
    _Q32_ATT = None

def _q32_l231(st, d, a):
  global _Q32_ATT
  _Q32_ATT = a
  try:
    return _att231_launch(d, st, d['qkv']), _Q32_ATT_USED
  finally:
    _Q32_ATT = None

def _q32_att_check():
  return _q32_chk3(((16, 1, 2048, 2500, 1), (32, 1, 2048, 2500, 1), (16, 1, 2048, 300, 1), (16, 1, 0, 1500, 1), (32, 1, 0, 1500, 1)), _q32_l7)

def _attn_cfg(B, L, sliding):
  BM = 16 if L == 1 else 64
  if sliding:
    nsplit = max(1, min(32, 264 // B))
  else:
    nsplit = max(1, min(132, 528 // B))
  return BM, nsplit
_INV_FREQ7 = {}

def _inv_freq7(theta, device):
  key = float(theta), str(device)
  t = _INV_FREQ7.get(key)
  if t is None:
    if theta:
      t = 1.0 / theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
    else:
      t = torch.zeros(32, device=device)
    _INV_FREQ7[key] = t.float().contiguous()
  return t

def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
  cfg = data['config']
  B, L = cfg['batch'], cfg['q_len']
  hq, hkv, d, P = cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size']
  qkv = data['qkv']
  device = qkv.device
  pairs = hkv // 2
  window = cfg['window']
  page_table = data['page_table']
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
  plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
  tuned = _TUNED7.get((B, L, bool(window), pairs))
  if tuned and not override:
    override = tuned
  if override:
    plan = dict(plan, **override)
    if 'cs' in override and override['cs'] > 1:
      plan['flat'] = 0
      if 'ncl' not in override:
        plan['ncl'] = max(1, plan['n_splits'] // override['cs'])
      plan['n_splits'] = plan['cs'] * plan['ncl']
      if 'nc' not in override:
        plan['nc'] = max(1, min(plan['ncl'], 4))
    elif 'n_splits' in override and 'nc' not in override:
      plan['nc'] = 1 if plan['flat'] else max(1, min(plan['n_splits'], 4))
  n_splits, flat, cs, ncl, nc = plan['n_splits'], plan['flat'], plan['cs'], plan['ncl'], plan['nc']
  if flat:
    coop = int(plan.get('coop', int(OKC_FLATCOOP and L == 8 and n_splits * pairs <= 2 * _num_sms7(device))))
  else:
    coop = int(plan.get('coop', 0 if cs > 1 or n_splits < 64 else int(n_splits * B * pairs <= 2 * _num_sms7(device))))
  w0 = int(plan.get('w0', (OKC_W0_L1 if L == 1 else OKC_W0_L8) if flat and (coop or L == 1) else OKC_W0_PR if coop and not flat and B * pairs == 1 else 1024))
  use_pdl = OKC_PDL if pdl is None else bool(pdl)
  tma = int(plan.get('tma', 0)) | coop << 1 | min(max(w0, 0), 4095) << 2 | int(use_pdl) << 16 | int(bool(Q8HL) and L == 8 and (Q8HL != 2 or window > 0)) << 17
  if flat or cs <= 1:
    cs, ncl = 0, 1
  ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
  n_ctas = n_splits * (1 if flat else B) * pairs
  scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
  scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * LOG2E
  global _Q32_ATT_USED
  q32a = _Q32_ATT if L == 1 and _Q32_ATT is not None and _Q32_ATT.shape[0] == B else None
  _Q32_ATT_USED = q32a is not None
  (_mod or _att7()).run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'], data['v_scale'], _inv_freq7(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P, window, 1 if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, dbg, cs, ncl, scratch, bar, tma, q32a, float(cfg['qk_scale_factor']))
  return out

def _supported7(cfg):
  P = cfg['page_size']
  return cfg['head_dim'] == 64 and cfg['num_q_heads'] == 8 * cfg['num_kv_heads'] and cfg['num_kv_heads'] % 2 == 0 and cfg['q_len'] in (1, 8) and cfg['batch'] <= 512 and P > 0 and P & P - 1 == 0 and cfg['batch'] * (cfg['num_kv_heads'] // 2) <= 4096

def _decode_attention7(data, state, qkv):
  cfg = data['config']
  if _att231_supported(cfg, state, qkv, data['k_cache'], data['v_cache']):
    return _att231_launch(data, state, qkv)
  pdl = {'pdl': _pdl(cfg['batch'] * cfg['q_len'])}
  out = _launch7({'config': cfg, 'qkv': qkv, 'seq_lens': data['seq_lens'], 'cache_loc': data['cache_loc'], 'k_cache': data['k_cache'], 'v_cache': data['v_cache'], 'page_table': data['page_table'], 'k_scale': data['k_scale'], 'v_scale': data['v_scale']}, **pdl)
  return out.view(cfg['batch'] * cfg['q_len'], 1024)
_GUARDS = []
_GUARDED_IDS = set()

def _guarded(t):
  nbytes = t.numel() * t.element_size()
  words = (nbytes + 3) // 4
  full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
  full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
  v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
  _GUARDS.append((full, words))
  _GUARDED_IDS.add(id(v))
  return v

def _check_guards():
  torch.cuda.synchronize()
  for full, words in _GUARDS:
    bad = int((full[words:] != SCRATCH_SENTINEL).sum())
    if bad:
      raise RuntimeError(f'a component kernel wrote {bad} words past a {words * 4}-byte buffer')
_workspace7_raw, _cluster_bufs7_raw = _workspace7, _cluster_bufs7

def _workspace7(n_rows, device):
  ws = _workspace7_raw(n_rows, device)
  if id(ws[0]) not in _GUARDED_IDS:
    ws = tuple((_guarded(t) for t in ws))
    _WS7[str(device)] = ws
  return ws

def _cluster_bufs7(n_ctas, L, device):
  cb = _cluster_bufs7_raw(n_ctas, L, device)
  if id(cb[0]) not in _GUARDED_IDS:
    cb = tuple((_guarded(t) for t in cb))
    _CL7[str(device)] = cb
  return cb

def _attn_selftest(st):
  dev = torch.device('cuda')
  g = torch.Generator(device=dev).manual_seed(4242)
  nq = st['qkv'].shape[0]
  for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1), (0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1), (0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1), (2048, 1, 4, 3000, 64), (0, 8, 4, 3000, 64)):
    cfg = dict(batch=B, q_len=L, num_q_heads=16, num_kv_heads=2, head_dim=64, page_size=P, window=window, rope_theta=500000.0 if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
    if not _supported7(cfg):
      continue
    seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
    per = (ctx + L + P - 1) // P
    pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
    pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
    loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
    kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros_like(kc)
    qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    one = torch.ones((), dtype=torch.float32, device=dev)
    _decode_attention7({'config': cfg, 'seq_lens': seq, 'cache_loc': loc, 'k_cache': kc, 'v_cache': vc, 'page_table': pt, 'k_scale': one, 'v_scale': one}, st, qkv)

def _att_fits7(data, cfg):
  kc, vc = data['k_cache'], data['v_cache']
  rows = kc.numel() // max(1, cfg['num_kv_heads'] * cfg['head_dim'])
  return kc.numel() < 1 << 32 and vc.numel() < 1 << 32 and rows < 1 << 31 and data['page_table'].numel() < 1 << 31 and cfg['batch'] * cfg['q_len'] * 2304 < 1 << 31 and cfg['batch'] * (cfg['num_kv_heads'] // 2) <= 4096

def _kernel_fn_fa3(data, state):
  st2 = dict(state)
  st2['att_ok'] = False
  return kernel_fn(data, st2)
import hashlib
import threading

def _x9_once(fn):
  lock, box = threading.Lock(), []

  def wrapped():
    with lock:
      if not box:
        box.append(fn())
    return box[0]
  return wrapped
STATIC_TUNE = True
_STATIC_MM = {1: dict(qkv='bfp', o='bfp', pr='bfpf', un='bfp'), 2: dict(qkv='bfp', o='bfp', pr='bfpf', un=False), 4: dict(qkv='bfp', o='bfp', pr='bfpf', un=False), 8: dict(qkv='bfp', o='bfp', pr='bfpf', un='bfp'), 16: dict(qkv='bfp', o='bfp', pr='bfpf', un='bfp'), 32: dict(qkv='bfp', o='bfp', pr='bfp', un='bfp'), 64: dict(qkv='bfp', o='bfp', pr=True, un='bfp'), 128: dict(qkv='bfp', o='bfp', pr=False, un='bfp'), 256: dict(qkv=True, o='bfp', pr=False, un='bfp')}

def _static_ok(st):
  return STATIC_TUNE and st.get('bfp') is not None and st.get('ma_ok') and 'bfp_fused_pooler_router' in globals()

def _apply_static_tune(st):
  st['moe_pick'] = {T: DEFAULT_MOE for T in _STATIC_MM}
  st['gluev2'] = {T: False for T in _STATIC_MM}
  st['marlin_cfg'] = {}
  st['mm_pick'] = {(T, name): p for T, d in _STATIC_MM.items() for name, p in d.items()}
  st['pbmax'] = 0
  _warm_static(st)

def _warm_static(st):
  dev = st['qkv'].device
  g = torch.Generator(device=dev).manual_seed(12345)
  for T in _MG_A_TOKENS:
    data = {'stream': torch.randn(T, HIDDEN, generator=g, device=dev), 'local_start': torch.zeros(1, dtype=torch.int32, device=dev)}
    o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    x = (torch.randn(T, HIDDEN, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    pk = st['mm_pick'].get((T, 'qkv'), True)
    if pk == 'bfp':
      _bfp_gemm(st, 'qkv', x, T, st['qkv'].shape[0], HIDDEN)
    elif pk is True:
      torch.mm(x, st['qkv'].t(), out_dtype=torch.float32).to(torch.bfloat16)
    else:
      dense(x, st['qkv'], T, st, 'qkv')
    _after_attention(data, st, o_in, None, T)
  torch.cuda.synchronize()

def _set1_kernel_fn(data, state):
  cfg = data['config']
  B, L, T = cfg['batch'], cfg['q_len'], cfg['tokens']
  agent_attn = state['att_ok'] and _supported7(cfg) and _att_fits7(data, cfg)
  global _Q32_REQ, _Q32_SERVED, _Q32_ATT, _Q32_ATT_USED
  _Q32_REQ, _Q32_SERVED, _Q32_ATT, _Q32_ATT_USED = None, False, None, False
  if agent_attn:
    if QKV32 and ((T in QKV32_T and cfg['q_len'] == 1) or (QKV32_V1 and T == 8 and B == 1 and cfg['q_len'] == 8 and cfg['window'] == 2048)):
      _Q32_REQ = torch.empty((T, 1280), dtype=torch.float32, device=data['attn_input'].device)
    qpick = state.get('mm_pick', {}).get((T, 'qkv'), state.get('mm_pick', {}).get((_bucket(T), 'qkv'), True))
    qy = _ltx_mm(data['attn_input'], T, 'qkv', state) if LTX_ARM is not None and T > 32 else None
    if qy is not None:
      qkv = qy
    elif T == 128 and state.get('_d225_v16', {}).get('qb', {}).get('routes', {}).get(128) is not None:
      qkv = _d225v16_tt_v14_qkv_run_qkvbig(data['attn_input'], 'qkv_gate', 2304, state['_d225_v16']['qb'])
    elif qpick == 'bfp' and T <= BFP_MAX_T and state.get('bfp') is not None:
      qkv = _bfp_gemm(state, 'qkv', data['attn_input'], T, state['qkv'].shape[0], HIDDEN)
    elif qpick is True or qpick == 'bfp':
      qkv = torch.mm(data['attn_input'], state['qkv'].t(), out_dtype=torch.float32).to(torch.bfloat16)
    else:
      Pq, Sq = dense(data['attn_input'], state['qkv'], T)
      qkv = Pq[0] if Sq == 1 else Pq.sum(0)
      qkv = qkv.to(torch.bfloat16)
    _Q32_ATT, _Q32_REQ = (_Q32_REQ if _Q32_SERVED else None, None)
    f16q = cfg['q_len'] == 1 or _att231_supported(cfg, state, qkv, data['k_cache'], data['v_cache'])
    try:
      o_in = _decode_attention7(data, state, qkv)
    except RuntimeError:
      return _kernel_fn_fa3(data, state)
    _Q32_ATT = None
    return _after_attention(data, state, o_in, None, T, f16q)
  dev = data['attn_input'].device
  x = data['attn_input']
  sliding = cfg['window'] > 0
  use_fa3 = state['fa3'] is not None
  P, S = dense(x, state['qkv'], T)
  q = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
  q8 = torch.empty((T, 1024), device=dev, dtype=torch.uint8)
  gate = torch.empty((T, 1024), device=dev, dtype=torch.float32)
  kc = data['k_cache'].view(torch.uint8)
  vc = data['v_cache'].view(torch.uint8)
  _qk_prep[T,](P, S, T, data['positions'], data['cache_loc'], state['invf'], kc, vc, data['k_scale'], data['v_scale'], q, q8, gate, cfg['qk_scale_factor'], ROPE=bool(cfg['rope_theta']), num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  if use_fa3:
    descale = {}
    if cfg['kv_scale'] != 1.0:
      descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(B, 2), v_descale=data['v_scale'].reshape(1, 1).expand(B, 2))
    window = cfg['window']
    out = state['fa3'](q=q8.view(torch.float8_e4m3fn).view(T, 16, 64), k_cache=data['k_cache'], v_cache=data['v_cache'], page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=L, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
    if isinstance(out, tuple):
      out = out[0]
    o_in = out.reshape(T, 1024)
  else:
    BM, NS = _attn_cfg(B, L, sliding)
    acc = torch.empty((B * 2 * NS * BM, 64), device=dev, dtype=torch.float32)
    ml = torch.empty((B * 2 * NS * BM, 2), device=dev, dtype=torch.float32)
    pt = data['page_table']
    _attn_split[B, NS](q, kc, vc, pt, data['seq_lens'], data['k_scale'], acc, ml, pt.stride(0), cfg['page_size'], cfg['window'], cfg['sm_scale'], L=L, NSPLIT=NS, BM=BM, BN=64, SLIDING=sliding, num_warps=4, num_stages=3)
    o_in = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    _attn_combine[T, 16](acc, ml, gate, data['v_scale'], o_in, L=L, NSPLIT=NS, BM=BM, SB=min(64, triton.next_power_of_2(NS)), NORMGATE=False, num_warps=4)
  return _after_attention(data, state, o_in, gate, T)

def _after_attention(data, state, o_in, gate, T, f16q=False):
  dev = o_in.device
  f32 = dict(device=dev, dtype=torch.float32)
  gv = state.get('gluev2', {})
  v2 = gv.get(T, gv.get(_bucket(T), False))
  s1 = torch.empty((T, HIDDEN), **f32)
  h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
  if v2:
    a_out = torch.empty((T, HIDDEN), **f32)
    sums = torch.zeros((T, 4), **f32)
    BN, BT, BK = (64, 16 if T <= 16 else 32, 128)
    _gemm_o[HIDDEN // BN, triton.cdiv(T, BT)](o_in, gate, state['o'], a_out, sums, data['stream'], state['gate1'], state['gate1'], T, HIDDEN, K=1024, BN=BN, BT=BT, BK=BK, NORMGATE=gate is not None, num_warps=4, num_stages=3)
    BC1 = 2048
    _bnd1_apply[T, HIDDEN // BC1](a_out, sums, data['stream'], state['gate1'], state['gate1'], state['g_preffn'], s1, h, N=HIDDEN, BC=BC1, num_warps=8)
  else:
    if gate is None:
      P, S = dense(o_in, state['o'], T, state, 'o')
    else:
      P, S = dense_ng(o_in, gate, state['o'], T, state)
    _boundary1[T,](P, S, T, data['stream'], state['gate1'], state['gate1'], state['g_preffn'], s1, h, num_warps=_bnd_nw(T), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  b32 = False
  mmp = state.get('mm_pick', {})
  ppick = mmp.get((T, 'pr'), mmp.get((_bucket(T), 'pr'), False))
  b32go = (ppick == 'bfp' or T in B32_ANY) and state.get('bfp') is not None and B32_ON and T in B32_T and _pdl(T) and (data.get('config') or {}).get('q_len') == 1
  b32go = b32go or (B32_ON and T in B32_V8 and f16q and state.get('bfp') is not None and _pdl(T) and (data.get('config') or {}).get('q_len') == 8)
  # R8E (51) where it serves (D16 / D32): the B32 split with route8e, which beats S2 there; S2 everywhere else
  s2pr = _ag_s2_pr(state, h, T) if S2_ON & (1 if b32go else 2) and T <= 32 and (b32go or ppick == 'bfpf') and not (b32go and _r8e_serves(state, T)) else None
  if s2pr is not None:
    P, S = s2pr, -1
  elif ppick == 'bfpf' and T <= 32 and state.get('bfp') is not None and not b32go:
    _bfp_pdl(T)
    P, S = bfp_fused_pooler_router(h, state['bfp']), -1
  elif b32go:
    logits = _bfp_gemm(state, 'router', h, T, N_EXPERTS, HIDDEN, prewait=B32_ROUTER_PREWAIT)
    pooled = _ag_t32_gemm(state, 'pool', h, T, D_EXPERT, HIDDEN, trig=2)
    b32 = pooled is not None
    if not b32:
      pooled = _bfp_gemm(state, 'pool', h, T, D_EXPERT, HIDDEN)
    P, S = (pooled, logits), -1
  elif ppick == 'bfp' and state.get('bfp') is not None:
    pooled = _bfp_gemm(state, 'pool', h, T, D_EXPERT, HIDDEN)
    logits = _bfp_gemm(state, 'router', h, T, N_EXPERTS, HIDDEN)
    P, S = (pooled, logits), -1
  else:
    PS = _ltx_pr(h, T, state) if LTX_ARM is not None and T > 32 else None
    P, S = PS if PS is not None else dense(h, state['pr'], T, state, 'pr')
  ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  wts = torch.empty((T, 8), **f32)
  moe = state['moe_pick'].get(T, state['moe_pick'].get(_bucket(T), 'agent'))
  if moe == 'marlin' and state['bank'] is None:
    moe = 'agent'
  if moe != 'marlin' and not state['ma_ok']:
    moe = 'marlin'
  if moe == 'marlin' and state['bank'] is None:
    moe = 'agent'
  use_marlin = moe == 'marlin'
  use_ma = moe == 'agent'
  if not (use_marlin or use_ma):
    raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
  xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
  if RT1 and T == 1 and S == -1 and use_ma and not v2 and not (T in MOE2_T and state.get('moe2') is not None):
    pooled, logits = P
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    ext = _moe_rt1()
    ext.okc_set_pdl(1 if _pdl(T) else 0)
    ext.okc_run_rt(state['ma_w'], state['ma_scratch'], logits, pooled, state['bias'], state['g_preexp'], data['local_start'], ids, state['rt_buf'], m, 0, 32, state['nsm'])
    wu = state['unpool_slice'] if T <= 8 else state['unpool']
    P, S = dense(m, wu, T, state, 'un')
    nu = wu.shape[0]
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    _boundary2[T,](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], state['g_next'], s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
    return out, s2, ids
  r8 = _rsd_route(state, T) if use_ma and not v2 else None
  if r8 is not None and S == -1 and b32 and _r8e_serves(state, T):
    pooled, logits = P
    lids, wts = state['r8e']['buf'][T]      # persistent: route8e writes them before its wait (51)
    _r8e_build().route8e(logits, pooled, state['bias'], state['g_preexp'], data['local_start'], ids, lids, wts, xm, 1 if _pdl(T) else 0)
  elif r8 is not None and S == -1:
    pooled, logits = P
    r8.route8(logits, pooled, state['bias'], state['g_preexp'], data['local_start'], ids, lids, wts, xm, 0, 1 if _pdl(T) else 0)
  elif r8 is not None and S == 1 and P.dim() == 3 and P.shape[-1] == 4608 and P.dtype == torch.float32:
    r8.route8(P, P, state['bias'], state['g_preexp'], data['local_start'], ids, lids, wts, xm, 1, 1 if _pdl(T) else 0)
  elif S == -1:
    pooled, logits = P
    _route_split[T,](pooled, logits, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  elif v2:
    pool = torch.empty((T, D_EXPERT), **f32)
    psum = torch.zeros((T,), **f32)
    BCR = 1024
    _route_a[T, D_EXPERT // BCR](P, S, T, state['bias'], ids, wts, data['local_start'], lids, pool, psum, BC=BCR, num_warps=8)
    _route_b[T, D_EXPERT // BCR](pool, psum, state['g_preexp'], xm, BC=BCR, PERMUTED=not (use_marlin or use_ma), num_warps=8)
  else:
    _route[T,](P, S, T, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  if T in _MG_A_BMOE and '_aly' in state:
    m = _mg_b_moe(xm, lids, wts, T, state['_aly'])
  elif (T in MOE2_T or 33 <= T <= 40) and state.get('moe2') is not None:
    m = moe_forward(xm, lids, wts, state['moe2'], 0)
  elif use_ma:
    m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    ext = _moe(T)
    ext.okc_set_pdl(1 if _pdl(T) else 0)
    for m0 in range(0, T, _MA_MMAX):
      m1 = min(T, m0 + _MA_MMAX)
      ext.okc_run(state['ma_w'], state['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state['nsm'])
  elif use_marlin:
    m = _marlin_experts(xm, wts, lids, state)
  wu = state['unpool_slice'] if T <= 8 else state['unpool']
  P, S = dense(m, wu, T, state, 'un')
  nu = wu.shape[0]
  s2 = torch.empty((T, HIDDEN), **f32)
  out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
  if v2:
    fbuf = torch.zeros((T, HIDDEN), **f32)
    sums2 = torch.zeros((T, 4), **f32)
    BC2 = 1024
    _bnd2_sums[T, HIDDEN // BC2](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], fbuf, sums2, BC=BC2, num_warps=8)
    _bnd2_apply[T, HIDDEN // BC2](fbuf, sums2, s1, state['gate2'], state['gate2'], state['g_next'], s2, out, N=HIDDEN, BC=BC2, num_warps=8)
  else:
    _boundary2[T,](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], state['g_next'], s2, out, num_warps=_bnd_nw(T), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
  return out, s2, ids
# ---- moe_large: route8 routing and the routed expert GEMM (T 8-32)
import torch
_ML_H = 4096
_ML_I = 4096
_ML_NLOCAL = 32
_ML_TOPK = 8
_ML_SCALE_EXP = 19
_ML_NLIST = 8, 16, 24, 32, 48, 64, 80, 96, 112, 128

def _ml_wgmma_fn(n):
  na = n // 2
  d = ', '.join((f'%{i}' for i in range(na)))
  outs = ', '.join((f'"+f"(d[{i}])' for i in range(na)))
  return f'\n__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                          uint64_t desc, uint32_t scd) {{\n  asm volatile(\n    "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"\n    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{%{na}, %{na + 1}, %{na + 2}, %{na + 3}}}, "\n    "%{na + 4}, p, 1, 1, 0;\\n}}\\n"\n    : {outs}\n    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));\n}}\n'
_ML_MMA_MAX_N = 32
MMA_MAX_N64 = 32

def _ml_dispatch(nmax, g1):
  cases = []
  for i, n in enumerate(_ML_NLIST):
    if n <= nmax:
      fn = 'consume_mma' if n <= (_ML_MMA_MAX_N if nmax == 32 else MMA_MAX_N64) else 'consume'
      cases.append(f"        case {i}: {fn}<NMAX, {('true' if g1 else 'false')}, {n}>(CARGS); break;")
  return '\n'.join(cases)
_ML_SHARED_1 = r"""      const uint32_t sp = __shfl_sync(0xffffffffu, (s16 & 1) ? sf_odd : sf_even, (s16 & 7) >> 1, 4);
      const uint32_t q0 = ((s16 & 2) ? wv.z : wv.x), q1 = ((s16 & 2) ? wv.w : wv.y);
      const uint32_t dA = ((s16 & 1) ? q1 : q0) & 0x81C081C0u;
      const uint32_t dB = (s16 & 1) ? ((q1 << 6) & 0x81C081C0u) : ((q0 << 4) & 0x81C081C0u);
      const uint32_t dC = (s16 & 1) ? (__funnelshift_l(q1, q1, 28) & 0x81C081C0u) : (__funnelshift_l(q0, q0, 26) & 0x81C081C0u);
      const uint32_t dD = (s16 & 1) ? w64_xor_mask((q0 << 6), __funnelshift_l(q1, q1, 26)) : w64_xor_mask((q0 << 5), (q1 << 3));
"""
_ML_SHARED_2 = r"""  int psp[8];
  {
    const int4 p0 = __ldcg(reinterpret_cast<const int4*>(rpos + tok * 8));
    const int4 p1 = __ldcg(reinterpret_cast<const int4*>(rpos + tok * 8 + 4));
    psp[0] = p0.x; psp[1] = p0.y; psp[2] = p0.z; psp[3] = p0.w; psp[4] = p1.x; psp[5] = p1.y; psp[6] = p1.z; psp[7] = p1.w;
  }
  float4 ya[8], yb[8];
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    ya[jj] = make_float4(0.f, 0.f, 0.f, 0.f); yb[jj] = ya[jj];
    if (psp[jj] >= 0) {
      ya[jj] = __ldcg(reinterpret_cast<const float4*>(yv + (size_t)psp[jj] * KD + h));
      yb[jj] = __ldcg(reinterpret_cast<const float4*>(yv + (size_t)psp[jj] * KD + h + 4));
    }
  }
"""
_ML_SHARED_3 = r"""  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    if (psp[jj] >= 0) {
      const float cf = coef[jj];
      const float4 a = ya[jj], b = yb[jj];
      acc[0] += cf * a.x; acc[1] += cf * a.y; acc[2] += cf * a.z; acc[3] += cf * a.w;
      acc[4] += cf * b.x; acc[5] += cf * b.y; acc[6] += cf * b.z; acc[7] += cf * b.w;
    }
  }
  __align__(16) __nv_bfloat16 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KD + h) = *reinterpret_cast<uint4*>(o);
}
"""
_ML_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float silu_t(float x) {
  float th; const float hx = 0.5f * x;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hx));
  return fmaf(hx, th, hx);
}
__device__ __forceinline__ uint32_t w64_xor_mask(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(d) : "r"(a), "r"(b), "n"(0x81C081C0u));
  return d;
}
#define KD 4096
#define WCHUNK 18432
#define WG_BYTES 9216
#define XRING 32768
#define CTAS_PER_SM 2
#define NTHR 320
#define MAXSW 10
#define MAXSX 16
#define NU 4
#define UORDER 0
#define SCB 0x71807180u
struct alignas(64) TMaps { CUtensorMap m[5]; };
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t a, bool p) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n@q mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
               :: "r"(a), "r"((int)p) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ uint32_t bmul2lo(uint32_t a, uint32_t b) {
  const __nv_bfloat162 bb = *reinterpret_cast<__nv_bfloat162*>(&b);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(bb));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2hi(uint32_t a, uint32_t b) {
  const __nv_bfloat162 bb = *reinterpret_cast<__nv_bfloat162*>(&b);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(bb));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
WGMMA_FNS
struct Route { uint32_t* mask; int* cnt; int* off; int* ord; int* pe; uint32_t* ptab; };
__device__ __forceinline__ Route route_carve(uint32_t* p, int W) {
  Route r;
  r.mask = p; r.cnt = (int*)(p + 32 * W); r.off = r.cnt + 32; r.ord = r.off + 33; r.pe = r.ord + 32;
  r.ptab = (uint32_t*)(r.pe + 1);
  return r;
}
__device__ void route_build(const int* ids, int M, int ls, int W, int nmax, Route r, bool wrap = false) {
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < 32 * W; i += nt) r.mask[i] = 0u;
  __syncthreads();
  for (int i0 = 0; i0 < M * 8; i0 += 8 * nt) {
    int idv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { const int i = i0 + k * nt + tid; idv[k] = i < M * 8 ? __ldcg(ids + i) : 0; }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = i0 + k * nt + tid, e = wrap ? ((idv[k] - ls) & 255) : idv[k] - ls;
      if (i < M * 8 && (unsigned)e < 32u) {
        const int tok = i >> 3;
        atomicOr(&r.mask[e * W + (tok >> 5)], 1u << (tok & 31));
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int e = tid;
    int c = 0;
    for (int w = 0; w < W; ++w) c += __popc(r.mask[e * W + w]);
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (e >= o) incl += v; }
    r.cnt[e] = c; r.off[e] = incl - c;
    if (e == 31) r.off[32] = incl;
    if (nmax > 0) {
      int rank = 0;
      for (int o = 0; o < 32; ++o) {
        const int co = __shfl_sync(0xffffffffu, c, o);
        rank += (co > c) || (co == c && o < e);
      }
      r.ord[rank] = e;
      __syncwarp();
      const int e2 = r.ord[e];
      const int np = (r.cnt[e2] + nmax - 1) / nmax;
      int pi = np;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, pi, o); if (e >= o) pi += v; }
      for (int p = 0; p < np; ++p) r.ptab[pi - np + p] = ((uint32_t)e2 << 16) | (uint32_t)p;
      if (e == 31) *r.pe = pi;
    }
  }
  __syncthreads();
}
template <int N> struct BoxOf { static constexpr int v = N <= 8 ? 8 : N <= 16 ? 16 : N <= 32 ? 32 : N <= 64 ? 64 : 128; };
__host__ __device__ __forceinline__ int box_index(int b) { return b == 8 ? 0 : b == 16 ? 1 : b == 32 ? 2 : b == 64 ? 3 : 4; }
__device__ __forceinline__ int n_index(int nv) {
  return nv <= 8 ? 0 : nv <= 16 ? 1 : nv <= 24 ? 2 : nv <= 32 ? 3 : nv <= 48 ? 4 : nv <= 64 ? 5 : nv <= 80 ? 6
       : nv <= 96 ? 7 : nv <= 112 ? 8 : 9;
}
__device__ __forceinline__ int box_of_nv(int nv) { return nv <= 8 ? 8 : nv <= 16 ? 16 : nv <= 32 ? 32 : nv <= 64 ? 64 : 128; }
struct Ctx {
  uint32_t xring, wring_s; const uint8_t* wring; uint32_t bar;
  int SW;
};
__device__ __forceinline__ uint32_t b_wfull(const Ctx& c, int i) { return c.bar + 8 * i; }
__device__ __forceinline__ uint32_t b_wempty(const Ctx& c, int i) { return c.bar + 8 * (MAXSW + i); }
__device__ __forceinline__ uint32_t b_xfull(const Ctx& c, int i) { return c.bar + 8 * (2 * MAXSW + i); }
__device__ __forceinline__ uint32_t b_xempty(const Ctx& c, int i) { return c.bar + 8 * (2 * MAXSW + MAXSX + i); }
__device__ __forceinline__ uint32_t b_ufull(const Ctx& c, int i) { return c.bar + 8 * (2 * MAXSW + 2 * MAXSX + i); }
__device__ __forceinline__ uint32_t b_uempty(const Ctx& c, int i) { return c.bar + 8 * (2 * MAXSW + 2 * MAXSX + NU + i); }
template <bool G1, int N>
__device__ __forceinline__ void epilogue(const float* acc, int j, int e, int row0, int nv, const float* __restrict__ gsc,
                                         const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ inter,
                                         float* __restrict__ yv, float* __restrict__ ssp) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  const float gs = gsc[e];
  if constexpr (G1) {
    const int ch = j * 64 + wg * 32 + wi * 8 + g;
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) {
      const int n = jn * 8 + 2 * t;
      const float g0 = acc[4 * jn] * gs, g1 = acc[4 * jn + 1] * gs;
      const float u0 = acc[4 * jn + 2] * gs, u1 = acc[4 * jn + 3] * gs;
      if (n < nv) inter[(size_t)(row0 + n) * KD + ch] = __float2bfloat16(silu_t(g0) * u0);
      if (n + 1 < nv) inter[(size_t)(row0 + n + 1) * KD + ch] = __float2bfloat16(silu_t(g1) * u1);
    }
  } else {
    const int h0 = j * 128 + wg * 64 + wi * 16 + g;
    const float p0 = (1.f + __bfloat162float(pw[h0])) * gs, p1 = (1.f + __bfloat162float(pw[h0 + 8])) * gs;
    const int sidx = j * 8 + wg * 4 + wi;
#pragma unroll
    for (int jn = 0; jn < N / 8; ++jn) {
      const int n = jn * 8 + 2 * t;
      const float y00 = acc[4 * jn] * p0, y01 = acc[4 * jn + 1] * p0;
      const float y10 = acc[4 * jn + 2] * p1, y11 = acc[4 * jn + 3] * p1;
      float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
      q0 += __shfl_xor_sync(0xffffffffu, q0, 4); q1 += __shfl_xor_sync(0xffffffffu, q1, 4);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 8); q1 += __shfl_xor_sync(0xffffffffu, q1, 8);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 16); q1 += __shfl_xor_sync(0xffffffffu, q1, 16);
      if (n < nv) {
        float* yr = yv + (size_t)(row0 + n) * KD;
        yr[h0] = y00; yr[h0 + 8] = y10;
        if (g == 0) ssp[(size_t)(row0 + n) * 256 + sidx] = q0;
      }
      if (n + 1 < nv) {
        float* yr = yv + (size_t)(row0 + n + 1) * KD;
        yr[h0] = y01; yr[h0 + 8] = y11;
        if (g == 0) ssp[(size_t)(row0 + n + 1) * 256 + sidx] = q1;
      }
    }
  }
}
template <int NMAX, bool G1, int N>
__device__ __forceinline__ void consume(const Ctx& cx, int& wit, int& wslot, int& wph, int& xit, int& xslot, int& xph,
                                        int j, int e, int row0, int nv, const float* __restrict__ gsc,
                                        const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ inter,
                                        float* __restrict__ yv, float* __restrict__ ssp) {
  constexpr int B = BoxOf<N>::v;
  constexpr int SX = XRING / (NMAX * 128);
  constexpr int SLOT = NMAX * 128;
  constexpr int CH = NMAX / B;
  constexpr int SPS = 4 * CH;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t xbase = 0, dlo = 0;
  int prev_x = 0;
  for (int kc = 0; kc < 16; ++kc) {
    mbar_wait(b_wfull(cx, wslot), wph);
    const uint32_t wbs = cx.wring_s + wslot * WCHUNK + wg * WG_BYTES;
    const uint32_t scs = wbs + 8192 + (wi * 16 + g) * 16;
    uint4 wv = make_uint4(0, 0, 0, 0);
    uint32_t sf_even = 0, sf_odd = 0;
    uint32_t areg[2][4];
#pragma unroll
    for (int s16 = 0; s16 < 16; ++s16) {
      if ((s16 & 3) == 0) wv = lds128(wbs + (((s16 >> 2) * 4 + wi) * 32 + lane) * 16);
      bool newslot;
      int sin;
      if constexpr (SPS <= 16) { newslot = (s16 % SPS) == 0; sin = s16 % SPS; }
      else { newslot = (s16 == 0) && (((kc * 16) % SPS) == 0); sin = (kc * 16 + s16) % SPS; }
      if (newslot) {
        mbar_wait(b_xfull(cx, xslot), xph);
        xbase = cx.xring + xslot * SLOT;
        dlo = ((xbase & 0x3FFFFu) >> 4) | 0x10000u;
      }
      const uint32_t q = (s16 & 3) == 0 ? wv.x : (s16 & 3) == 1 ? wv.y : (s16 & 3) == 2 ? wv.z : wv.w;
      if ((s16 & 7) == 0) {
        const uint32_t sf_group = lds32(scs + (s16 >> 3) * 128 + (lane & 3) * 4);
        sf_even = __byte_perm(sf_group, 0u, 0x4140) * 0x10u + SCB;
        sf_odd = __byte_perm(sf_group, 0u, 0x4342) * 0x10u + SCB;
      }
""" + _ML_SHARED_1 + r"""      uint32_t* a = areg[s16 & 1];
      a[0] = bmul2lo(dA, sp); a[1] = bmul2hi(dB, sp); a[2] = bmul2lo(dC, sp); a[3] = bmul2hi(dD, sp);
      if (s16 == 15) {
        fence_proxy_async();
        __syncwarp();
        mbar_arrive_if(b_wempty(cx, wslot), true);
        if (++wslot == cx.SW) { wslot = 0; wph ^= 1; }
        ++wit;
      }
      const uint64_t desc = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((((sin >> 2) * (B * 128)) + (sin & 3) * 32) >> 4));
      wg_fence();
      wgmma_fn<N>(acc, a[0], a[1], a[2], a[3], desc);
      wg_commit();
      wg_wait<1>();
      if (newslot) mbar_arrive_if(b_xempty(cx, prev_x), (kc | s16) != 0);
      if (sin == SPS - 1) {
        prev_x = xslot;
        if (++xslot == SX) { xslot = 0; xph ^= 1; }
        ++xit;
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) reg_fence(acc[i]);
  __syncwarp();
  mbar_arrive(b_xempty(cx, prev_x));
  epilogue<G1, N>(acc, j, e, row0, nv, gsc, pw, inter, yv, ssp);
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NMAX, bool G1, int N>
__device__ __forceinline__ void consume_mma(const Ctx& cx, int& wit, int& wslot, int& wph, int& xit, int& xslot,
                                            int& xph, int j, int e, int row0, int nv, const float* __restrict__ gsc,
                                            const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ inter,
                                            float* __restrict__ yv, float* __restrict__ ssp) {
  constexpr int B = BoxOf<N>::v;
  constexpr int SX = XRING / (NMAX * 128);
  constexpr int SLOT = NMAX * 128;
  constexpr int CH = NMAX / B;
  constexpr int SPS = 4 * CH;
  constexpr int NB = N / 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, wi = warp & 3;
  const int g = lane >> 2;
  const int mi = lane >> 3, rr = lane & 7;
  const uint32_t L0 = N == 8 ? rr * 128 + ((mi ^ rr) << 4) : ((mi >> 1) * 8 + rr) * 128 + (((mi & 1) ^ rr) << 4);
  const uint32_t wlo = wg * WG_BYTES + (wi * 32 + lane) * 16, slo = wg * WG_BYTES + 8192 + (wi * 16 + g) * 16;
  float acc[N / 2], acc2[N == 8 ? 4 : 1];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (N == 8 ? 4 : 1); ++i) acc2[i] = 0.f;
  uint32_t xbase = 0;
  uint32_t xr[4] = {0, 0, 0, 0};
  uint32_t bq[4] = {0, 0, 0, 0};
  for (int kc = 0; kc < 16; ++kc) {
    mbar_wait(b_wfull(cx, wslot), wph);
    const uint32_t wsb = cx.wring_s + wslot * WCHUNK;
    const uint32_t wbl = wsb + wlo;
    const uint32_t scs = wsb + slo;
    uint4 wv = make_uint4(0, 0, 0, 0);
    uint32_t sf_even = 0, sf_odd = 0;
#pragma unroll
    for (int s16 = 0; s16 < 16; ++s16) {
      if ((s16 & 3) == 0) wv = lds128(wbl + (s16 >> 2) * 2048);
      if ((s16 & 7) == 0) {
        const uint32_t sf_group = lds32(scs + (s16 >> 3) * 128 + (lane & 3) * 4);
        sf_even = __byte_perm(sf_group, 0u, 0x4140) * 0x10u + SCB;
        sf_odd = __byte_perm(sf_group, 0u, 0x4342) * 0x10u + SCB;
      }
      bool newslot;
      int sin;
      if constexpr (SPS <= 16) { newslot = (s16 % SPS) == 0; sin = s16 % SPS; }
      else { newslot = (s16 == 0) && (((kc * 16) % SPS) == 0); sin = (kc * 16 + s16) % SPS; }
      if (newslot) {
        mbar_wait(b_xfull(cx, xslot), xph);
        xbase = cx.xring + xslot * SLOT;
      }
      if (newslot || (SPS > 16 && s16 == 0)) {
        const uint32_t r0 = xbase + L0 + (SPS > 16 ? (uint32_t)((((kc * 16) % SPS) >> 2) * (B * 128)) : 0u);
        xr[0] = r0; xr[1] = r0 ^ 32u; xr[2] = r0 ^ 64u; xr[3] = r0 ^ 96u;
      }
      const uint32_t q = (s16 & 3) == 0 ? wv.x : (s16 & 3) == 1 ? wv.y : (s16 & 3) == 2 ? wv.z : wv.w;
""" + _ML_SHARED_1 + r"""      uint32_t a[4];
      a[0] = bmul2lo(dA, sp); a[1] = bmul2hi(dB, sp); a[2] = bmul2lo(dC, sp); a[3] = bmul2hi(dD, sp);
      if (s16 == 15) {
        __syncwarp();
        mbar_arrive(b_wempty(cx, wslot));
        if (++wslot == cx.SW) { wslot = 0; wph ^= 1; }
        ++wit;
      }
      const uint32_t coff = (uint32_t)((((SPS <= 16) ? sin : s16) >> 2) * (B * 128));
      const int ks = sin & 3;
      if constexpr (N == 8) {
        if ((s16 & 1) == 0)
          ldsm4(xr[ks] + coff, bq[0], bq[1], bq[2], bq[3]);
        mma16816((s16 & 1) ? acc2 : acc, a, bq[(s16 & 1) * 2], bq[(s16 & 1) * 2 + 1]);
      } else {
#pragma unroll
        for (int p = 0; p < NB / 2; ++p) {
          uint32_t b0, b1, b2, b3;
          ldsm4(xr[ks] + coff + p * 2048, b0, b1, b2, b3);
          mma16816(acc + 8 * p, a, b0, b1);
          mma16816(acc + 8 * p + 4, a, b2, b3);
        }
        if constexpr (NB & 1) {
          uint32_t b0, b1;
          ldsm2(xr[ks] + coff + (NB - 1) * 1024, b0, b1);
          mma16816(acc + 4 * (NB - 1), a, b0, b1);
        }
      }
      if (sin == SPS - 1) {
        __syncwarp();
        mbar_arrive(b_xempty(cx, xslot));
        if (++xslot == SX) { xslot = 0; xph ^= 1; }
        ++xit;
      }
    }
  }
  if constexpr (N == 8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += acc2[i];
  }
  epilogue<G1, N>(acc, j, e, row0, nv, gsc, pw, inter, yv, ssp);
}
#define CTR_DONE2 1024
#define CTR_XRDY 3072
#define CTR_N 4096
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ int select_bit(uint32_t m, int k) {
  int pos = 0;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    const int c = __popc(m & ((1u << s) - 1u));
    if (k >= c) { k -= c; m >>= s; pos += s; }
  }
  return pos;
}
__device__ __forceinline__ int kth_token(const uint32_t* mr, int W, int k) {
  for (int w = 0; w < W; ++w) {
    const uint32_t m = mr[w];
    const int c = __popc(m);
    if (k < c) return 32 * w + select_bit(m, k);
    k -= c;
  }
  return -1;
}
template <int NMAX, int B>
__device__ __forceinline__ void xg_unit(const Ctx& cx, int& slot, int& ph, const __nv_bfloat16* xg, int t0, int t1,
                                        int lane, int sl0 = 0, int sl1 = 1 << 20) {
  constexpr int SLOT = NMAX * 128, SX = XRING / SLOT, CH = NMAX / B, NR = B / 4;
  const int r4 = lane >> 3, v = lane & 7;
  const __nv_bfloat16* rp[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int tk = __shfl_sync(0xffffffffu, i < 8 ? t0 : t1, (r4 + 4 * i) & 31);
    rp[i] = tk >= 0 ? xg + (size_t)tk * KD + v * 8 : nullptr;
  }
  const uint32_t d0 = r4 * 128 + ((v ^ r4) << 4), d1 = r4 * 128 + ((v ^ (r4 + 4)) << 4);
  for (int sl = sl0; sl < min(sl1, 64 / CH); ++sl) {
    mbar_wait(b_xempty(cx, slot), ph ^ 1);
    const uint32_t sb0 = cx.xring + slot * SLOT + d0, sb1 = cx.xring + slot * SLOT + d1;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
#pragma unroll
      for (int i = 0; i < NR; ++i)
        if (rp[i] != nullptr) cp_async16(((i & 1) ? sb1 : sb0) + c * B * 128 + i * 512, rp[i] + (sl * CH + c) * 64);
    }
    cp_async_arrive_noinc(b_xfull(cx, slot));
    if (++slot == SX) { slot = 0; ph ^= 1; }
  }
}
__device__ __forceinline__ void xg_rpos(const Route& r, const int* ids, int* rpos, int M, int ls, int W, int G,
                                        int lane) {
  for (int b0 = blockIdx.x; b0 < M; b0 += 4 * G) {
    const int tok = b0 + G * (lane >> 3), jj = lane & 7;
    if (tok < M) {
      const int e = __ldcg(ids + tok * 8 + jj) - ls;
      int pos = -1;
      if ((unsigned)e < 32u) {
        const uint32_t* mr = r.mask + e * W;
        int rk = __popc(mr[tok >> 5] & ((1u << (tok & 31)) - 1u));
        for (int w = 0; w < (tok >> 5); ++w) rk += __popc(mr[w]);
        pos = r.off[e] + rk;
      }
      rpos[tok * 8 + jj] = pos;
    }
  }
}
struct alignas(64) TMaps2 { CUtensorMap m[10]; };
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
struct Unit { bool g1; int j, ep, e, p; };
__device__ __forceinline__ Unit unit_of(int u, int PE, const Route& r) {
  Unit x;
  x.g1 = u < 64 * PE;
  if (x.g1) { x.ep = u >> 6; x.j = u & 63; } else { const int u2 = u - 64 * PE; x.ep = u2 >> 5; x.j = u2 & 31; }
  const uint32_t v = r.ptab[x.ep];
  x.e = (int)(v >> 16); x.p = (int)(v & 0xFFFF);
  return x;
}
template <int NMAX>
__global__ void __launch_bounds__(NTHR, CTAS_PER_SM)
moe_fused(const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p, const float* __restrict__ gs1,
          const float* __restrict__ gs2, const int* ids, const __grid_constant__ TMaps2 tm,
          __nv_bfloat16* __restrict__ inter, float* __restrict__ yv, float* __restrict__ ssp,
          const __nv_bfloat16* __restrict__ pw, int* __restrict__ done1, const __nv_bfloat16* xg, __nv_bfloat16* xs,
          int* rpos, int M, int ls, int SW) {
  constexpr int SLOT = NMAX * 128;
  constexpr int SX = XRING / SLOT;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  Ctx cx;
  cx.xring = su32(sm);
  cx.wring = sm + XRING;
  cx.wring_s = su32(sm + XRING);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + XRING + SW * WCHUNK);
  cx.bar = su32(bars);
  cx.SW = SW;
  const int W = (M + 31) >> 5;
  volatile int* uring = reinterpret_cast<volatile int*>(bars + 2 * MAXSW + 2 * MAXSX + 2 * NU);
  Route r = route_carve(reinterpret_cast<uint32_t*>(bars + 2 * MAXSW + 2 * MAXSX + 3 * NU), W);
  gdc_launch();
  if (tid == 0) {
    for (int i = 0; i < SW; ++i) { mbar_init(b_wfull(cx, i), 1); mbar_init(b_wempty(cx, i), 256); }
    for (int i = 0; i < SX; ++i) { mbar_init(b_xfull(cx, i), 32); mbar_init(b_xempty(cx, i), 256); }
    for (int i = 0; i < NU; ++i) { mbar_init(b_ufull(cx, i), 1); mbar_init(b_uempty(cx, i), 288); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  gdc_wait();
  route_build(ids, M, ls, W, NMAX, r, false);
  const int PE = *r.pe, U = 96 * PE, G = gridDim.x;
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = policy_evict_first();
      int* ctr = done1 + 32 + (8 * M + NMAX - 1) / NMAX;
      int slot = 0, ph = 0, us = 0, uph = 0, u = blockIdx.x;
      for (bool first = true;; first = false) {
        mbar_wait(b_uempty(cx, us), uph ^ 1);
        uring[us] = u;
        mbar_arrive(b_ufull(cx, us));
        if (++us == NU) { us = 0; uph ^= 1; }
        if (u >= U) break;
        const Unit t = unit_of(u, PE, r);
        const uint8_t* src = t.g1 ? w13p + (size_t)(t.e * 64 + t.j) * 16 * WCHUNK
                                  : w2p + (size_t)(t.e * 32 + t.j) * 16 * WCHUNK;
        for (int kc = 0; kc < 16; ++kc) {
          mbar_wait(b_wempty(cx, slot), ph ^ 1);
          mbar_expect_tx(b_wfull(cx, slot), WCHUNK);
          bulk_g2s(cx.wring_s + slot * WCHUNK, src + (size_t)kc * WCHUNK, WCHUNK, b_wfull(cx, slot), pol);
          if (++slot == SW) { slot = 0; ph ^= 1; }
        }
        if (first) gdc_wait();
        u = G + atomicAdd(ctr, 1);
      }
    }
    return;
  }
  if (warp == 9) {
    int slot = 0, ph = 0, us = 0, uph = 0;
    bool first = true;
    for (;;) {
      mbar_wait(b_ufull(cx, us), uph);
      const int u = uring[us];
      __syncwarp();
      mbar_arrive(b_uempty(cx, us));
      if (++us == NU) { us = 0; uph ^= 1; }
      if (u >= U) break;
      const Unit t = unit_of(u, PE, r);
      const int nv = min(NMAX, r.cnt[t.e] - t.p * NMAX);
      const int B = box_of_nv(nv);
      if (t.g1) {
        const uint32_t* mr = r.mask + t.e * W;
        const int k0 = t.p * NMAX;
        const int t0 = lane < nv ? kth_token(mr, W, k0 + lane) : -1;
        const int t1 = (NMAX > 32 && lane + 32 < nv) ? kth_token(mr, W, k0 + 32 + lane) : -1;
        if (B == 8) xg_unit<NMAX, 8>(cx, slot, ph, xg, t0, t1, lane);
        else if (B == 16) xg_unit<NMAX, 16>(cx, slot, ph, xg, t0, t1, lane);
        else if (B == 32) xg_unit<NMAX, 32>(cx, slot, ph, xg, t0, t1, lane);
        else if constexpr (NMAX >= 64) xg_unit<NMAX, 64>(cx, slot, ph, xg, t0, t1, lane);
      } else {
        const int row0 = r.off[t.e] + t.p * NMAX;
        const int CH = NMAX / B;
        if (lane == 0) {
          while (ld_acquire(done1 + t.ep) < 64) __nanosleep(64);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        __syncwarp();
        const CUtensorMap* m = &tm.m[5 + box_index(B)];
        for (int sl = 0; sl < 64 / CH; ++sl) {
          mbar_wait(b_xempty(cx, slot), ph ^ 1);
          if (lane == 0) {
            mbar_expect_tx(b_xfull(cx, slot), SLOT);
            for (int c = 0; c < CH; ++c)
              tma2d(cx.xring + slot * SLOT + c * B * 128, m, (sl * CH + c) * 64, row0, b_xfull(cx, slot));
          } else {
            mbar_arrive(b_xfull(cx, slot));
          }
          if (++slot == SX) { slot = 0; ph ^= 1; }
        }
      }
      if (first) { first = false; xg_rpos(r, ids, rpos, M, ls, W, G, lane); }
    }
    if (first) xg_rpos(r, ids, rpos, M, ls, W, G, lane);
    return;
  }
  gdc_wait();
  int wit = 0, wslot = 0, wph = 0, xit = 0, xslot = 0, xph = 0, us = 0, uph = 0;
  for (;;) {
    mbar_wait(b_ufull(cx, us), uph);
    const int u = uring[us];
    __syncwarp();
    mbar_arrive(b_uempty(cx, us));
    if (++us == NU) { us = 0; uph ^= 1; }
    if (u >= U) break;
    const Unit t = unit_of(u, PE, r);
    const int j = t.j, e = t.e;
    const int row0 = r.off[e] + t.p * NMAX;
    const int nv = min(NMAX, r.cnt[e] - t.p * NMAX);
    if (t.g1) {
#define CARGS cx, wit, wslot, wph, xit, xslot, xph, j, e, row0, nv, gs1, pw, inter, yv, ssp
      if constexpr (NMAX == 32) {
        switch (n_index(nv)) {
DISPATCH32_G1
        }
      } else {
        switch (n_index(nv)) {
DISPATCH64_G1
        }
      }
#undef CARGS
      consumer_sync();
      if (tid == 0) red_release_add(done1 + t.ep, 1);
    } else {
#define CARGS cx, wit, wslot, wph, xit, xslot, xph, j, e, row0, nv, gs2, pw, inter, yv, ssp
      if constexpr (NMAX == 32) {
        switch (n_index(nv)) {
DISPATCH32_G2
        }
      } else {
        switch (n_index(nv)) {
DISPATCH64_G2
        }
      }
#undef CARGS
    }
  }
}
template <bool STK>
__global__ void __launch_bounds__(256)
route8_kernel(const float* src32, const __nv_bfloat16* pooled, const float* __restrict__ bias,
              const __nv_bfloat16* __restrict__ gpre, const int* lsp, int* ids_out, int* lids, float* tw_out,
              __nv_bfloat16* xn) {
  __shared__ float s_csel[64], s_csc[64], s_tsc[8], red[8];
  __shared__ int s_cid[64], s_tid[8];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float bias_t = __ldg(bias + tid);
  float pwv[16];
  {
    const uint4* pwp = reinterpret_cast<const uint4*>(gpre) + tid * 2;
    const uint4 q0 = __ldg(pwp), q1 = __ldg(pwp + 1);
    const uint32_t qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pwv[2 * i] = 1.f + __uint_as_float(qa[i] << 16);
      pwv[2 * i + 1] = 1.f + __uint_as_float(qa[i] & 0xFFFF0000u);
    }
  }
  gdc_launch();
  gdc_wait();
  float lg, v[16];
  if constexpr (STK) {
    const float* row = src32 + (size_t)tok * 4608;
    lg = __ldcg(row + 4096 + tid) + __ldcg(row + 4352 + tid);
    const float4* pp = reinterpret_cast<const float4*>(row) + tid * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = __ldcg(pp + i);
      v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
  } else {
    lg = __ldcg(src32 + (size_t)tok * 256 + tid);
    const uint4* pp = reinterpret_cast<const uint4*>(pooled + (size_t)tok * KD) + tid * 2;
    const uint4 r0 = __ldcg(pp), r1 = __ldcg(pp + 1);
    const uint32_t ra[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(ra[i] << 16);
      v[2 * i + 1] = __uint_as_float(ra[i] & 0xFFFF0000u);
    }
  }
  const int ls = __ldcg(lsp);
  const float sc = 1.f / (1.f + expf(-0.1767766952966369f * lg));
  const float sel = sc + bias_t;
  int r = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float sj = __shfl_sync(0xffffffffu, sel, j);
    r += (sj > sel) | ((sj == sel) & (j < lane));
  }
  if (lane < 8) { s_csel[warp * 8 + lane] = -INFINITY; s_cid[warp * 8 + lane] = 0x7fffffff; }
  __syncwarp();
  if (r < 8) { s_csel[warp * 8 + r] = sel; s_csc[warp * 8 + r] = sc; s_cid[warp * 8 + r] = tid; }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (tid < 64) {
    const float ms = s_csel[tid];
    const int mi = s_cid[tid];
    int rk = 0;
#pragma unroll 8
    for (int c = 0; c < 64; ++c) {
      const float cs = s_csel[c];
      rk += (cs > ms) | ((cs == ms) & (s_cid[c] < mi));
    }
    if (mi != 0x7fffffff && rk < 8) { s_tid[rk] = mi; s_tsc[rk] = s_csc[tid]; }
  }
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rs = rsqrtf(tot * (1.f / KD) + 1e-5f);
  uint4 o[2];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i] * rs * pwv[2 * i], v[2 * i + 1] * rs * pwv[2 * i + 1]);
    (&o[0].x)[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(xn + (size_t)tok * KD) + tid * 2;
  dst[0] = o[0];
  dst[1] = o[1];
  __syncthreads();
  if (tid < 8) {
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ssum += s_tsc[k];
    const int e = s_tid[tid];
    const int le = (e - ls) & 255;
    ids_out[tok * 8 + tid] = e;
    lids[tok * 8 + tid] = le < 32 ? le : -1;
    tw_out[tok * 8 + tid] = s_tsc[tid] / (ssum + 1e-15f);
  }
}
__global__ void __launch_bounds__(256)
moe_route_norm(const float* logits, const float* __restrict__ bias, const __nv_bfloat16* pooled,
               const float* __restrict__ prew, const int* lsp, int* ids_out, int* lids, float* tw_out,
               __nv_bfloat16* xn) {
  __shared__ float red[8];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float bv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) bv[i] = bias[lane + 32 * i];
  const float4* pwp = reinterpret_cast<const float4*>(prew + tid * 16);
  float pwv[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float4 f = pwp[i]; pwv[4 * i] = f.x; pwv[4 * i + 1] = f.y; pwv[4 * i + 2] = f.z; pwv[4 * i + 3] = f.w; }
  gdc_launch();
  gdc_wait();
  const uint4* src = reinterpret_cast<const uint4*>(pooled + (size_t)tok * KD) + tid * 2;
  uint4 raw[2] = {__ldcg(src), __ldcg(src + 1)};
  if (warp == 0) {
    const int ls = __ldcg(lsp);
    float sc[8], key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float lg = __ldcg(logits + (size_t)tok * 256 + lane + 32 * i);
      sc[i] = 1.f / (1.f + expf(-0.1767766952966369f * lg));
      key[i] = sc[i] + bv[i];
    }
    float ssum = 0.f, mys = 0.f;
    int mye = 0;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      float bk = -INFINITY, bs = 0.f;
      int be = 0x7fffffff;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (key[i] > bk) { bk = key[i]; be = lane + 32 * i; bs = sc[i]; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        const float os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; bs = os; }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (lane + 32 * i == be) key[i] = -INFINITY;
      ssum += bs;
      if (lane == k) { mye = be; mys = bs; }
    }
    if (lane < 8) {
      const int le = (mye - ls) & 255;
      ids_out[tok * 8 + lane] = mye;
      lids[tok * 8 + lane] = le < 32 ? le : -1;
      tw_out[tok * 8 + lane] = mys / (ssum + 1e-15f);
    }
  }
  float v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t wd = (&raw[0].x)[i];
    v[2 * i] = __uint_as_float(wd << 16);
    v[2 * i + 1] = __uint_as_float(wd & 0xFFFF0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rs = rsqrtf(tot * (1.f / KD) + 1e-5f);
  uint4 o[2];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i] * rs * pwv[2 * i], v[2 * i + 1] * rs * pwv[2 * i + 1]);
    (&o[0].x)[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(xn + (size_t)tok * KD) + tid * 2;
  dst[0] = o[0];
  dst[1] = o[1];
}
__global__ void __launch_bounds__(512)
moe_finalize(const int* rpos, const float* tw, const float* yv, const float* ssp, __nv_bfloat16* __restrict__ out,
             int* ctrs, int ndone) {
  __shared__ float coef[8];
  __shared__ int sp[8];
  gdc_launch();
  gdc_wait();
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) { ctrs[i] = 0; ctrs[CTR_XRDY + i] = 0; }
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = tid * 8;
""" + _ML_SHARED_2 + r"""  if (warp < 8) {
    const int pos = psp[warp];
    const float twv = __ldcg(tw + tok * 8 + warp);
    float cf = 0.f;
    if (pos >= 0) {
      const float* s = ssp + (size_t)pos * 256;
      float v = 0.f;
#pragma unroll
      for (int i = lane; i < 256; i += 32) v += __ldcg(s + i);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      cf = twv * rsqrtf(v * (1.f / KD) + 1e-8f);
    }
    if (lane == 0) { coef[warp] = cf; sp[warp] = pos; }
""" + _ML_SHARED_3 + r"""__global__ void __launch_bounds__(512)
moe_finalize_s(const int* rpos, const float* tw, const float* yv, const float* ssp, __nv_bfloat16* __restrict__ out,
               int* ctrs, int ndone, int work) {
  __shared__ float coef[8];
  gdc_launch();
  gdc_wait();
  if (blockIdx.x == 0 && blockIdx.y == 0)
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) { ctrs[i] = 0; ctrs[CTR_XRDY + i] = 0; }
  if (!work) return;
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
  const int h = (blockIdx.y * blockDim.x + tid) * 8;
""" + _ML_SHARED_2 + r"""  for (int rr = warp; rr < 8; rr += nw) {
    const int pos = __shfl_sync(0xffffffffu, rr < 4 ? (rr == 0 ? psp[0] : rr == 1 ? psp[1] : rr == 2 ? psp[2] : psp[3])
                                                    : (rr == 4 ? psp[4] : rr == 5 ? psp[5] : rr == 6 ? psp[6] : psp[7]), 0);
    const float twv = __ldcg(tw + tok * 8 + rr);
    float cf = 0.f;
    if (pos >= 0) {
      const float* sq = ssp + (size_t)pos * 256;
      float v = 0.f;
#pragma unroll
      for (int i = lane; i < 256; i += 32) v += __ldcg(sq + i);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      cf = twv * rsqrtf(v * (1.f / KD) + 1e-8f);
    }
    if (lane == 0) coef[rr] = cf;
""" + _ML_SHARED_3 + r"""static int g_fin = 0;
void set_fin(int64_t v) { g_fin = (int)v; }
__global__ void w64_recode_kernel(uint8_t* bytes, int64_t count, int payload, int record) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int pairs = payload / 8;
  uint64_t* ptr = reinterpret_cast<uint64_t*>(bytes + (i / pairs) * record + (i % pairs) * 8);
  const uint64_t q = *ptr;
  uint64_t v = 0;
  v |= (uint64_t)(__popcll(q & 0x0000001100000000ull) & 1) << 0;
  v |= (uint64_t)(__popcll(q & 0x0800000000000001ull) & 1) << 1;
  v |= (uint64_t)(__popcll(q & 0x0000000000001000ull) & 1) << 2;
  v |= (uint64_t)(__popcll(q & 0x0000000000002000ull) & 1) << 3;
  v |= (uint64_t)(__popcll(q & 0x0000000000004000ull) & 1) << 4;
  v |= (uint64_t)(__popcll(q & 0x0000000008000000ull) & 1) << 5;
  v |= (uint64_t)(__popcll(q & 0x0000000000000040ull) & 1) << 6;
  v |= (uint64_t)(__popcll(q & 0x0000000000000080ull) & 1) << 7;
  v |= (uint64_t)(__popcll(q & 0x0000000000000100ull) & 1) << 8;
  v |= (uint64_t)(__popcll(q & 0x0000000220000400ull) & 1) << 9;
  v |= (uint64_t)(__popcll(q & 0x0000001000000002ull) & 1) << 10;
  v |= (uint64_t)(__popcll(q & 0x0000000000200000ull) & 1) << 11;
  v |= (uint64_t)(__popcll(q & 0x0000000000000004ull) & 1) << 12;
  v |= (uint64_t)(__popcll(q & 0x0000000000000008ull) & 1) << 13;
  v |= (uint64_t)(__popcll(q & 0x0000000000000010ull) & 1) << 14;
  v |= (uint64_t)(__popcll(q & 0x0000000000008000ull) & 1) << 15;
  v |= (uint64_t)(__popcll(q & 0x0011000000000000ull) & 1) << 16;
  v |= (uint64_t)(__popcll(q & 0x0000080000010000ull) & 1) << 17;
  v |= (uint64_t)(__popcll(q & 0x0000000010000000ull) & 1) << 18;
  v |= (uint64_t)(__popcll(q & 0x0000000020000000ull) & 1) << 19;
  v |= (uint64_t)(__popcll(q & 0x0000000040000000ull) & 1) << 20;
  v |= (uint64_t)(__popcll(q & 0x0000000000000800ull) & 1) << 21;
  v |= (uint64_t)(__popcll(q & 0x0000000000400000ull) & 1) << 22;
  v |= (uint64_t)(__popcll(q & 0x0000000000800000ull) & 1) << 23;
  v |= (uint64_t)(__popcll(q & 0x0000000001000000ull) & 1) << 24;
  v |= (uint64_t)(__popcll(q & 0x0002000004002000ull) & 1) << 25;
  v |= (uint64_t)(__popcll(q & 0x0010000000020000ull) & 1) << 26;
  v |= (uint64_t)(__popcll(q & 0x0000000000000020ull) & 1) << 27;
  v |= (uint64_t)(__popcll(q & 0x0000000000040000ull) & 1) << 28;
  v |= (uint64_t)(__popcll(q & 0x0000000000080000ull) & 1) << 29;
  v |= (uint64_t)(__popcll(q & 0x0000000000100000ull) & 1) << 30;
  v |= (uint64_t)(__popcll(q & 0x0000000080000000ull) & 1) << 31;
  v |= (uint64_t)(__popcll(q & 0x0000100000000000ull) & 1) << 32;
  v |= (uint64_t)(__popcll(q & 0x0000200000000000ull) & 1) << 33;
  v |= (uint64_t)(__popcll(q & 0x0000400000000000ull) & 1) << 34;
  v |= (uint64_t)(__popcll(q & 0x0800000000000000ull) & 1) << 35;
  v |= (uint64_t)(__popcll(q & 0x0000000002001000ull) & 1) << 36;
  v |= (uint64_t)(__popcll(q & 0x0000000004002000ull) & 1) << 37;
  v |= (uint64_t)(__popcll(q & 0x0000004000000000ull) & 1) << 38;
  v |= (uint64_t)(__popcll(q & 0x0000008000000000ull) & 1) << 39;
  v |= (uint64_t)(__popcll(q & 0x0000010000000000ull) & 1) << 40;
  v |= (uint64_t)(__popcll(q & 0x0020000000000000ull) & 1) << 41;
  v |= (uint64_t)(__popcll(q & 0x0000000400000000ull) & 1) << 42;
  v |= (uint64_t)(__popcll(q & 0x0000000800000000ull) & 1) << 43;
  v |= (uint64_t)(__popcll(q & 0x0000001000000000ull) & 1) << 44;
  v |= (uint64_t)(__popcll(q & 0x0a00000000000001ull) & 1) << 45;
  v |= (uint64_t)(__popcll(q & 0x0400000000001000ull) & 1) << 46;
  v |= (uint64_t)(__popcll(q & 0x0000800000000000ull) & 1) << 47;
  v |= (uint64_t)(__popcll(q & 0x1000000000000000ull) & 1) << 48;
  v |= (uint64_t)(__popcll(q & 0x2000000000000000ull) & 1) << 49;
  v |= (uint64_t)(__popcll(q & 0x4000000000000000ull) & 1) << 50;
  v |= (uint64_t)(__popcll(q & 0x0000080000000000ull) & 1) << 51;
  v |= (uint64_t)(__popcll(q & 0x0000000010000200ull) & 1) << 52;
  v |= (uint64_t)(__popcll(q & 0x0000000020000400ull) & 1) << 53;
  v |= (uint64_t)(__popcll(q & 0x0040000000000000ull) & 1) << 54;
  v |= (uint64_t)(__popcll(q & 0x0080000000000000ull) & 1) << 55;
  v |= (uint64_t)(__popcll(q & 0x0100000000000000ull) & 1) << 56;
  v |= (uint64_t)(__popcll(q & 0x0000002000000000ull) & 1) << 57;
  v |= (uint64_t)(__popcll(q & 0x0004000000000000ull) & 1) << 58;
  v |= (uint64_t)(__popcll(q & 0x0008000000000000ull) & 1) << 59;
  v |= (uint64_t)(__popcll(q & 0x0010000000000000ull) & 1) << 60;
  v |= (uint64_t)(__popcll(q & 0x00000a0000010000ull) & 1) << 61;
  v |= (uint64_t)(__popcll(q & 0x0000040010000000ull) & 1) << 62;
  v |= (uint64_t)(__popcll(q & 0x8000000000000000ull) & 1) << 63;
  *ptr = v;
}
static int g_max_smem = 0;
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static void encode_maps(void* ptr, int rows, int nmax, TMaps& tm) {
  if (!g_enc) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_enc), 12000,
                                     cudaEnableDefault, &qr);
    TORCH_CHECK(g_enc != nullptr && qr == cudaDriverEntryPointSuccess, "no cuTensorMapEncodeTiled");
  }
  const int boxes[5] = {8, 16, 32, 64, 128};
  for (int i = 0; i < 5; ++i) {
    const int b = boxes[i] > nmax ? nmax : boxes[i];
    cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
    cuuint32_t box[2] = {64u, (cuuint32_t)b};
    cuuint32_t es[2] = {1u, 1u};
    CUresult rc = g_enc(&tm.m[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)rc);
  }
}
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*k)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, k, args...);
  TORCH_CHECK(err == cudaSuccess, "launch failed: ", cudaGetErrorString(err));
}
void setup(int64_t max_smem) {
  int dev = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  g_max_smem = (per_sm - CTAS_PER_SM * 1024) / CTAS_PER_SM;
  if (g_max_smem > (int)max_smem) g_max_smem = (int)max_smem;
  cudaFuncSetAttribute(moe_fused<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_max_smem);
  cudaFuncSetAttribute(moe_fused<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_max_smem);
}
template <int NMAX>
static void launch_all(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p,
                       torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pw, torch::Tensor xs, torch::Tensor inter,
                       torch::Tensor yv, torch::Tensor ssp, torch::Tensor rpos, torch::Tensor ctrs, torch::Tensor out,
                       int ls, int nsm) {
  const int M = x.size(0), R = M * 8, W = (M + 31) / 32;
  TMaps2 tm;
  TMaps t2;
  encode_maps(inter.data_ptr(), R, NMAX, t2);
  for (int i = 0; i < 5; ++i) tm.m[5 + i] = t2.m[i];
  for (int i = 0; i < 5; ++i) tm.m[i] = t2.m[i];
  const int ptmax = 32 + (R + NMAX - 1) / NMAX;
  TORCH_CHECK(ptmax < CTR_DONE2 && ctrs.numel() >= CTR_N, "moe_large: too many tokens for the counter block");
  const int misc = (32 * W + 32 + 33 + 32 + 1 + ptmax) * 4;
  const int fixed = 1024 + XRING + (2 * MAXSW + 2 * MAXSX + 3 * NU) * 8 + misc;
  int SW = (g_max_smem - fixed) / WCHUNK;
  if (SW > 8 / CTAS_PER_SM) SW = 8 / CTAS_PER_SM;
  TORCH_CHECK(SW >= 2, "batch too large for shared memory");
  const int smem = fixed + SW * WCHUNK;
  int occ = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, moe_fused<NMAX>, NTHR, smem);
  if (occ > CTAS_PER_SM) occ = CTAS_PER_SM;
  TORCH_CHECK(occ >= 1, "moe_fused does not fit on an SM");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  launch_pdl(moe_fused<NMAX>, dim3(occ * nsm), dim3(NTHR), smem, st,
             (const uint8_t*)w13p.data_ptr<uint8_t>(), (const uint8_t*)w2p.data_ptr<uint8_t>(),
             (const float*)gs1.data_ptr<float>(), (const float*)gs2.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
             tm, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yv.data_ptr<float>(), ssp.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), ctrs.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), rpos.data_ptr<int>(), M, ls, SW);
  if (g_fin == 0)
    launch_pdl(moe_finalize, dim3(M), dim3(512), 0, st, (const int*)rpos.data_ptr<int>(),
               (const float*)tw.data_ptr<float>(), (const float*)yv.data_ptr<float>(),
               (const float*)ssp.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               ctrs.data_ptr<int>(), ptmax + 1);
  else {
    const int ns = g_fin > 0 ? g_fin : 1;
    TORCH_CHECK(ns == 1 || ns == 2 || ns == 4 || ns == 8, "set_fin: NS must be 2, 4 or 8");
    launch_pdl(moe_finalize_s, dim3(g_fin > 0 ? M : 1, ns), dim3(512 / ns), 0, st, (const int*)rpos.data_ptr<int>(),
               (const float*)tw.data_ptr<float>(), (const float*)yv.data_ptr<float>(),
               (const float*)ssp.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               ctrs.data_ptr<int>(), ptmax + 1, g_fin > 0 ? 1 : 0);
  }
}
void run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p,
         torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pw, torch::Tensor xs, torch::Tensor inter,
         torch::Tensor yv, torch::Tensor ssp, torch::Tensor rpos, torch::Tensor ctrs, torch::Tensor out, int64_t ls,
         int64_t nsm) {
  if (x.size(0) <= 32)
    launch_all<32>(x, ids, tw, w13p, w2p, gs1, gs2, pw, xs, inter, yv, ssp, rpos, ctrs, out, (int)ls, (int)nsm);
  else
    launch_all<64>(x, ids, tw, w13p, w2p, gs1, gs2, pw, xs, inter, yv, ssp, rpos, ctrs, out, (int)ls, (int)nsm);
}
void run_routed(torch::Tensor logits, torch::Tensor bias, torch::Tensor pooled, torch::Tensor prew, torch::Tensor lst,
                torch::Tensor ids_out, torch::Tensor tw_buf, torch::Tensor lids, torch::Tensor xn, torch::Tensor w13p,
                torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pw, torch::Tensor xs,
                torch::Tensor inter, torch::Tensor yv, torch::Tensor ssp, torch::Tensor rpos, torch::Tensor ctrs,
                torch::Tensor out, int64_t nsm) {
  const int M = pooled.size(0);
  launch_pdl(moe_route_norm, dim3(M), dim3(256), 0, at::cuda::getCurrentCUDAStream(), (const float*)logits.data_ptr<float>(),
             (const float*)bias.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()),
             (const float*)prew.data_ptr<float>(), (const int*)lst.data_ptr<int>(), ids_out.data_ptr<int>(),
             lids.data_ptr<int>(), tw_buf.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()));
  if (M <= 32)
    launch_all<32>(xn, lids, tw_buf, w13p, w2p, gs1, gs2, pw, xs, inter, yv, ssp, rpos, ctrs, out, 0, (int)nsm);
  else
    launch_all<64>(xn, lids, tw_buf, w13p, w2p, gs1, gs2, pw, xs, inter, yv, ssp, rpos, ctrs, out, 0, (int)nsm);
}
void route8(torch::Tensor src32, torch::Tensor pooled, torch::Tensor bias, torch::Tensor gpre, torch::Tensor lsp,
            torch::Tensor ids_out, torch::Tensor lids, torch::Tensor tw_out, torch::Tensor xn, int64_t stk, int64_t pdl) {
  const int M = xn.size(0);
  TORCH_CHECK(src32.is_contiguous() && pooled.is_contiguous() && xn.is_contiguous() && bias.numel() >= 256 &&
              gpre.numel() >= KD && xn.size(1) == KD, "route8: bad operands");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float* s32 = (const float*)src32.data_ptr<float>();
  const __nv_bfloat16* pp = reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr());
  const float* bp = (const float*)bias.data_ptr<float>();
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gpre.data_ptr());
  const int* lp = (const int*)lsp.data_ptr<int>();
  int* io = ids_out.data_ptr<int>();
  int* li = lids.data_ptr<int>();
  float* tw = tw_out.data_ptr<float>();
  __nv_bfloat16* xo = reinterpret_cast<__nv_bfloat16*>(xn.data_ptr());
  if (pdl) {
    if (stk) launch_pdl(route8_kernel<true>, dim3(M), dim3(256), 0, st, s32, pp, bp, gp, lp, io, li, tw, xo);
    else launch_pdl(route8_kernel<false>, dim3(M), dim3(256), 0, st, s32, pp, bp, gp, lp, io, li, tw, xo);
  } else {
    if (stk) route8_kernel<true><<<M, 256, 0, st>>>(s32, pp, bp, gp, lp, io, li, tw, xo);
    else route8_kernel<false><<<M, 256, 0, st>>>(s32, pp, bp, gp, lp, io, li, tw, xo);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "route8 launch failed");
  }
}
void w64_recode(torch::Tensor packed, int64_t payload, int64_t record) {
  TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.scalar_type() == torch::kUInt8,
              "w64 recode expects contiguous CUDA byte weights");
  TORCH_CHECK(payload % 8 == 0 && record % 8 == 0 && payload <= record && packed.numel() % record == 0,
              "w64 invalid record");
  const int64_t count = (packed.numel() / record) * (payload / 8);
  w64_recode_kernel<<<(count + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<uint8_t>(), count, (int)payload, (int)record);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "w64 repack launch failed");
}
"""
_ML_CPP_SRC = r"""
void setup(int64_t max_smem);
void run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p,
         torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pw, torch::Tensor xs, torch::Tensor inter,
         torch::Tensor yv, torch::Tensor ssp, torch::Tensor rpos, torch::Tensor ctrs, torch::Tensor out, int64_t ls,
         int64_t nsm);
void run_routed(torch::Tensor logits, torch::Tensor bias, torch::Tensor pooled, torch::Tensor prew, torch::Tensor lst,
                torch::Tensor ids_out, torch::Tensor tw_buf, torch::Tensor lids, torch::Tensor xn, torch::Tensor w13p,
                torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pw, torch::Tensor xs,
                torch::Tensor inter, torch::Tensor yv, torch::Tensor ssp, torch::Tensor rpos, torch::Tensor ctrs,
                torch::Tensor out, int64_t nsm);
void w64_recode(torch::Tensor packed, int64_t payload, int64_t record);
void route8(torch::Tensor src32, torch::Tensor pooled, torch::Tensor bias, torch::Tensor gpre, torch::Tensor lsp,
            torch::Tensor ids_out, torch::Tensor lids, torch::Tensor tw_out, torch::Tensor xn, int64_t stk, int64_t pdl);
void set_fin(int64_t v);
"""

def _ml_full_src():
  fns = ''.join((_ml_wgmma_fn(n) for n in _ML_NLIST))
  fns += r"""
template <int N> __device__ __forceinline__ void wgmma_fn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
"""
  for n in _ML_NLIST:
    fns += f'  if constexpr (N == {n}) wgmma_n{n}(d, a0, a1, a2, a3, desc, 1u);\n'
  fns += '}\n'
  src = _ML_CUDA_SRC.replace('WGMMA_FNS', fns)
  for nmax in (32, 64):
    for g1 in (True, False):
      src = src.replace(f'DISPATCH{nmax}_G{(1 if g1 else 2)}\n', _ml_dispatch(nmax, g1) + '\n')
  return src

@_x9_once
def _ml_build():
  import hashlib
  from torch.utils.cpp_extension import load_inline
  src = _ml_full_src()
  tag = hashlib.sha1((src + _ML_CPP_SRC).encode()).hexdigest()[:10]
  return load_inline(name=f'moe_large_{tag}', cpp_sources=_ML_CPP_SRC, cuda_sources=src, functions=['setup', 'run', 'run_routed', 'w64_recode', 'route8', 'set_fin'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
_ML_POS = {('A', 0): (15, 8, 7, 6), ('A', 1): (31, 24, 23, 22), ('B', 0): (21, 14, 13, 12), ('B', 1): (5, 30, 29, 28), ('C', 0): (11, 4, 3, 2), ('C', 1): (27, 20, 19, 18), ('D', 0): (1, 26, 25, 0), ('D', 1): (17, 10, 9, 16)}
_ML_SRC = {('A', 0): (0, 0), ('B', 0): (1, 0), ('C', 0): (0, 2), ('D', 0): (1, 2), ('A', 1): (0, 1), ('B', 1): (1, 1), ('C', 1): (0, 3), ('D', 1): (1, 3)}

def _ml_pack(w, sf, rows16):
  nb = rows16.shape[0]
  nt = nb // 8
  codes = torch.stack((w & 15, w >> 4), -1).reshape(w.shape[0], 4096)
  c = codes[rows16].view(nb, 2, 8, 16, 16, 2, 4, 2)
  word = torch.zeros((nb, 8, 16, 16, 4), dtype=torch.int64, device=w.device)
  for (slot, hh), (rh, kk) in _ML_SRC.items():
    code = c[:, rh, :, :, :, kk >> 1, :, kk & 1].to(torch.int64)
    for bit, p in zip((3, 2, 1, 0), _ML_POS[slot, hh]):
      word |= (code >> bit & 1) << p
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  word = word.view(nt, 2, 4, 8, 16, 4, 4, 4).permute(0, 4, 1, 5, 2, 3, 7, 6).contiguous()
  wbytes = word.view(torch.uint8).view(nt, 16, 2, 8192)
  s = sf.view(torch.uint8)[rows16].view(nb, 2, 8, 16, 2, 4, 2)
  b = torch.stack((s[:, 0, ..., 0], s[:, 1, ..., 0], s[:, 0, ..., 1], s[:, 1, ..., 1]), -1)
  b = b.view(nt, 2, 4, 8, 16, 2, 4, 4).permute(0, 4, 1, 2, 5, 3, 6, 7).contiguous()
  sbytes = b.view(nt, 16, 2, 1024)
  return torch.cat((wbytes, sbytes), -1).contiguous()

def _ml_rows13(dev):
  j = torch.arange(512, device=dev)
  rho = torch.arange(16, device=dev)
  return torch.where(rho[None, :] < 8, 8 * j[:, None] + rho[None, :], _ML_I + 8 * j[:, None] + rho[None, :] - 8)

def _ml_rows2(dev):
  return 16 * torch.arange(256, device=dev)[:, None] + torch.arange(16, device=dev)[None, :]

def _ml_scales_normal(sf):
  b = sf.view(torch.uint8)
  return bool(((b & 120 != 0) & (b & 128 == 0) & (b != 127)).all())
_ML_E2M1 = 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0

def _ml_dequant(w, sf, gs):
  lut = torch.tensor(_ML_E2M1, dtype=torch.float32, device=w.device)
  v = lut[torch.stack((w & 15, w >> 4), -1).reshape(w.shape[0], -1).long()]
  return v * sf.float().repeat_interleave(16, -1) * gs.float()

def prepare_large(weights, n_local=32):
  assert n_local == _ML_NLOCAL, 'moe_large is built for 32 local experts'
  pw = weights['post_norm_w'] if 'post_norm_w' in weights else weights['post_expert_norm']
  assert pw.dtype == torch.bfloat16, pw.dtype
  dev = weights['w13'].device
  props = torch.cuda.get_device_properties(dev)
  st = {'weights': weights, 'pwt': pw, 'fast': False}
  if props.major != 9:
    return st
  mod = _ml_build()
  max_smem = getattr(props, 'shared_memory_per_block_optin', 0) or 232448
  mod.setup(int(max_smem))
  r13, r2 = _ml_rows13(dev), _ml_rows2(dev)
  w13p = torch.empty((_ML_NLOCAL, 64, 16, 2, 9216), dtype=torch.uint8, device=dev)
  w2p = torch.empty((_ML_NLOCAL, 32, 16, 2, 9216), dtype=torch.uint8, device=dev)
  for e in range(_ML_NLOCAL):
    w13p[e] = _ml_pack(weights['w13'][e], weights['w13_sf'][e], r13)
    w2p[e] = _ml_pack(weights['w2'][e], weights['w2_sf'][e], r2)
  mod.w64_recode(w13p, 8192, 9216)
  mod.w64_recode(w2p, 8192, 9216)
  fast = _ml_scales_normal(weights['w13_sf'][:_ML_NLOCAL]) and _ml_scales_normal(weights['w2_sf'][:_ML_NLOCAL])
  torch.cuda.synchronize()
  st.update({'mod': mod, 'fast': fast, 'w13p': w13p, 'w2p': w2p, 'gs1': (weights['w13_gs'][:_ML_NLOCAL].float() * 2.0 ** _ML_SCALE_EXP).contiguous(), 'gs2': (weights['w2_gs'][:_ML_NLOCAL].float() * 2.0 ** _ML_SCALE_EXP).contiguous(), 'pw': pw.contiguous(), 'nsm': props.multi_processor_count, 'ctrs': torch.zeros((4096,), dtype=torch.int32, device=dev)})
  st['rflag'] = torch.zeros((1,), dtype=torch.int32, device=dev)
  return st

def _ml_fallback(x, ids, tw, st, local_start):
  w = st['weights']
  ids = ids.long()
  out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
  for el in range(_ML_NLOCAL):
    g = (tw.float() * (ids == local_start + el)).sum(-1)
    w13 = _ml_dequant(w['w13'][el], w['w13_sf'][el], w['w13_gs'][el]).to(torch.bfloat16)
    h = torch.mm(x, w13.T, out_dtype=torch.float32).to(torch.bfloat16)
    inter = torch.nn.functional.silu(h[:, :_ML_I]) * h[:, _ML_I:]
    w2 = _ml_dequant(w['w2'][el], w['w2_sf'][el], w['w2_gs'][el]).to(torch.bfloat16)
    y = torch.mm(inter, w2.T, out_dtype=torch.float32).to(torch.bfloat16).float() * (1.0 + st['pwt'].float())
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-08)
    out += g[:, None] * y
  return out.to(torch.bfloat16)

def moe_large_workspace(m, device):
  r = m * _ML_TOPK
  return {'m': m, 'inter': torch.empty((r, _ML_I), dtype=torch.bfloat16, device=device), 'yv': torch.empty((r, _ML_H), dtype=torch.float32, device=device), 'ssp': torch.empty((r, 256), dtype=torch.float32, device=device), 'rpos': torch.empty((r,), dtype=torch.int32, device=device), 'xs': torch.empty((1,), dtype=torch.bfloat16, device=device), 'twr': torch.empty((m, _ML_TOPK), dtype=torch.float32, device=device), 'lids': torch.empty((m, _ML_TOPK), dtype=torch.int32, device=device), 'xn': torch.empty((m, _ML_H), dtype=torch.bfloat16, device=device)}

def moe_large(x, topk_ids, topk_w, state, local_start=0, out=None, ws=None):
  if not state['fast']:
    y = _ml_fallback(x, topk_ids, topk_w, state, local_start)
    if out is None:
      return y
    out.copy_(y)
    return out
  x = x.contiguous()
  ids = topk_ids if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous() else topk_ids.to(torch.int32).contiguous()
  tw = topk_w if topk_w.dtype == torch.float32 and topk_w.is_contiguous() else topk_w.to(torch.float32).contiguous()
  m = x.shape[0]
  if ws is None or ws['m'] != m:
    ws = moe_large_workspace(m, x.device)
  if out is None:
    out = torch.empty((m, _ML_H), dtype=torch.bfloat16, device=x.device)
  if hasattr(state['mod'], 'set_fin'):
    state['mod'].set_fin(ML_FIN)
  state['mod'].run(x, ids, tw, state['w13p'], state['w2p'], state['gs1'], state['gs2'], state['pw'], ws['xs'], ws['inter'], ws['yv'], ws['ssp'], ws['rpos'], state['ctrs'], out, int(local_start), state['nsm'])
  return out
ML_FIN = 2

def moe_prepare(weights, n_local=32):
  return {'large': prepare_large(weights, n_local)}

def moe_forward(x, topk_ids, topk_w, state, local_start=0, out=None):
  x = x.contiguous()
  ids = topk_ids.to(torch.int32).contiguous()
  tw = topk_w.to(torch.float32).contiguous()
  return moe_large(x, ids, tw, state['large'], local_start, out=out)


# ---- R8E (push4arch, 11-04): route8 ranks the router logits BEFORE its griddepcontrol.wait (D16 / D32 only)
# Where it runs: T 16 / 32 with q_len 1, on the B32 split (S2 is skipped there, see _r8e_serves in 50):
# router (sk2) -> pooler (ag_t32 f12n, trig=2) -> route8e -> MoE. The f12n pooler executes
# griddepcontrol.launch_dependents only after its own griddepcontrol.wait, i.e. after the router grid completed and
# flushed, so the router logits are complete when route8e starts. route8e ranks them first, writes lids / wts, fences
# and triggers the MoE, and only then waits for the pooled output for the pre-expert norm (xn) and the per-call ids.
# - lids / wts are written while the pooler still runs, so they live in persistent per-T buffers (st['r8e']['buf'],
#   rewritten every call), never in a graph-pool block that an upstream kernel might still own. ids_out (the layer's
#   returned tensor) and xn are written after the wait, as in route8.
# - The arithmetic and the element layout are route8's stripe-D form (87: the production route at T 16 / 32), so ids,
#   lids, wts and xn are bit-equal to production. prepare checks that on random inputs and leaves R8E off on any
#   mismatch. No new waits or spins; the launch is checked.
# Screened on CSS (Modal, try/push4arch_1104/LOG.md "screen 3"): D16s -1.34, D16f -1.55, D32s -0.61, D32f -0.59 us vs
# S2 there; S2 stays at V1s / V1f, where it is faster.
R8E_ON = 1
R8E_T = 16, 32
# R8V (push4arch, 11-04): R8E at V1 too. At T 8 (B1 q 8 sliding) b32go already holds (B32_V8), so with R8E_V1 the B32
# split + route8e serves V1s instead of S2 (V1f's bfpf S2 is untouched). prepare checks route8e at T 8 on views of the
# T 16 check's own tensors (bit-equal to the stripe-D route; ids / lids / wts equal to production route8 at T 8) and
# serves T 8 from the first 8 rows of the T 16 persistent buffers, so it allocates nothing and loads no module beyond
# R8E's. 0 = cand_frkv's behaviour (S2 at V1).
R8E_V1 = 1
_R8E_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace r8e {
constexpr int KD = 4096;
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__global__ void __launch_bounds__(256)
route8e_kernel(const float* src32, const __nv_bfloat16* pooled, const float* __restrict__ bias,
               const __nv_bfloat16* __restrict__ gpre, const int* lsp, int* ids_out, int* lids, float* tw_out,
               __nv_bfloat16* xn) {
  __shared__ float s_csel[64], s_csc[64], s_tsc[8], red[8];
  __shared__ int s_cid[64], s_tid[8];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float bias_t = __ldg(bias + tid);
  float pwv[16];
#pragma unroll
  for (int stripe = 0; stripe < 2; ++stripe) {
    const uint4 packed = __ldg(reinterpret_cast<const uint4*>(gpre + stripe * (KD / 2)) + tid);
    const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const int index = stripe * 8 + pair * 2;
      pwv[index + 0] = 1.f + __uint_as_float(words[pair] << 16);
      pwv[index + 1] = 1.f + __uint_as_float(words[pair] & 0xFFFF0000u);
    }
  }
  // Before the wait: the router finished before this grid launched (see the section comment).
  float lg, v[16];
  lg = __ldcg(src32 + (size_t)tok * 256 + tid);
  const int ls = __ldcg(lsp);
  const float sc = 1.f / (1.f + expf(-0.1767766952966369f * lg));
  const float sel = sc + bias_t;
  int r = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float sj = __shfl_sync(0xffffffffu, sel, j);
    r += (sj > sel) | ((sj == sel) & (j < lane));
  }
  if (lane < 8) { s_csel[warp * 8 + lane] = -INFINITY; s_cid[warp * 8 + lane] = 0x7fffffff; }
  __syncwarp();
  if (r < 8) { s_csel[warp * 8 + r] = sel; s_csc[warp * 8 + r] = sc; s_cid[warp * 8 + r] = tid; }
  __syncthreads();
  if (tid < 64) {
    const float ms = s_csel[tid];
    const int mi = s_cid[tid];
    int rk = 0;
#pragma unroll 8
    for (int c = 0; c < 64; ++c) {
      const float cs = s_csel[c];
      rk += (cs > ms) | ((cs == ms) & (s_cid[c] < mi));
    }
    if (mi != 0x7fffffff && rk < 8) { s_tid[rk] = mi; s_tsc[rk] = s_csc[tid]; }
  }
  __syncthreads();
  if (tid < 8) {
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ssum += s_tsc[k];
    const int e = s_tid[tid];
    const int le = (e - ls) & 255;
    lids[tok * 8 + tid] = le < 32 ? le : -1;
    tw_out[tok * 8 + tid] = s_tsc[tid] / (ssum + 1e-15f);
  }
  __threadfence();
  __syncthreads();
  gdc_launch();   // the MoE may launch once every CTA has published its lids / wts
  gdc_wait();     // the pooled output (this grid's PDL predecessor) is complete from here
  if (tid < 8) ids_out[tok * 8 + tid] = s_tid[tid];
  {
#pragma unroll
  for (int stripe = 0; stripe < 2; ++stripe) {
    const uint4 packed = __ldcg(reinterpret_cast<const uint4*>(pooled + (size_t)tok * KD + stripe * (KD / 2)) + tid);
    const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const int index = stripe * 8 + pair * 2;
      v[index + 0] = __uint_as_float(words[pair] << 16);
      v[index + 1] = __uint_as_float(words[pair] & 0xFFFF0000u);
    }
  }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float rs = rsqrtf(tot * (1.f / KD) + 1e-5f);
  uint4 o[2];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i] * rs * pwv[2 * i], v[2 * i + 1] * rs * pwv[2 * i + 1]);
    (&o[0].x)[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
#pragma unroll
  for (int stripe = 0; stripe < 2; ++stripe) {
    uint4* dst = reinterpret_cast<uint4*>(xn + (size_t)tok * KD + stripe * (KD / 2)) + tid;
    *dst = *reinterpret_cast<const uint4*>((&o[0].x) + stripe * 4);
  }
}
}  // namespace r8e
void route8e(torch::Tensor logits, torch::Tensor pooled, torch::Tensor bias, torch::Tensor gpre, torch::Tensor lsp,
             torch::Tensor ids_out, torch::Tensor lids, torch::Tensor tw_out, torch::Tensor xn, int64_t pdl) {
  const int M = xn.size(0);
  TORCH_CHECK(logits.is_contiguous() && pooled.is_contiguous() && xn.is_contiguous() && logits.size(0) == M &&
              logits.size(1) == 256 && bias.numel() >= 256 && gpre.numel() >= r8e::KD && xn.size(1) == r8e::KD &&
              ids_out.numel() >= M * 8 && lids.numel() >= M * 8 && tw_out.numel() >= M * 8, "route8e: bad operands");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(M); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, r8e::route8e_kernel, (const float*)logits.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(pooled.data_ptr()), (const float*)bias.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(gpre.data_ptr()), (const int*)lsp.data_ptr<int>(), ids_out.data_ptr<int>(),
      lids.data_ptr<int>(), tw_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()));
  TORCH_CHECK(err == cudaSuccess, "route8e launch failed: ", cudaGetErrorString(err));
}
"""
_R8E_CPP = ('void route8e(torch::Tensor logits, torch::Tensor pooled, torch::Tensor bias, torch::Tensor gpre, '
            'torch::Tensor lsp, torch::Tensor ids_out, torch::Tensor lids, torch::Tensor tw_out, torch::Tensor xn, '
            'int64_t pdl);\n')
_r8e_mod = None


def _r8e_build():
  global _r8e_mod
  if _r8e_mod is None:
    import hashlib
    from torch.utils.cpp_extension import load_inline
    tag = hashlib.sha1((_R8E_CUDA + _R8E_CPP).encode()).hexdigest()[:10]
    # the same flags as moe_large (no fast math), so expf and the norm round exactly as production route8
    _r8e_mod = load_inline(name='route8e_' + tag, cpp_sources=_R8E_CPP, cuda_sources=_R8E_CUDA, functions=['route8e'],
                           extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
  return _r8e_mod


def _r8e_serves(state, T):
  r = state.get('r8e')
  return bool(R8E_ON) and r is not None and r['ok'] and (T in R8E_T or (T == 8 and bool(R8E_V1) and r.get('ok8', False)))


def _r8e_t8_rows(st, mod, lg, pooled, ls, outs):
  """R8V: route8e at T 8 on the first 8 rows of a T 16 check input, written into views of that check's own output
  tensors (no allocation): bit-equal to the stripe-D route (ids, lids, wts, xn), then ids / lids / wts equal to
  production route8 at T 8. Every view is refilled with a sentinel before each run."""
  sd, prod = st.get('_rstripe_d_module'), _rsd_route(st, 8)
  if sd is None:
    return False
  a, b = [x[:8] for x in outs[1]], [x[:8] for x in outs[0]]
  for x in a + b:
    x.fill_(-7)
  mod.route8e(lg, pooled, st['bias'], st['g_preexp'], ls, *a, 0)
  sd.route8(lg, pooled, st['bias'], st['g_preexp'], ls, *b, 0, 0)
  torch.cuda.synchronize()
  ok = all(bool(torch.equal(x, y)) for x, y in zip(a, b))
  for x in b:
    x.fill_(-7)
  prod.route8(lg, pooled, st['bias'], st['g_preexp'], ls, *b, 0, 0)
  torch.cuda.synchronize()
  return ok and all(bool(torch.equal(x, y)) for x, y in zip(a[:3], b[:3]))


def _r8e_prepare(weights, st):
  """Persistent lids / wts per T, then route8e vs the production route (_rsd_route) bit for bit; R8E off on any miss."""
  st['r8e'] = None
  if not R8E_ON:
    return
  try:
    mod = _r8e_build()
    dev = weights['router'].device
    buf = {T: (torch.empty((T, 8), device=dev, dtype=torch.int32), torch.empty((T, 8), device=dev, dtype=torch.float32))
           for T in R8E_T}
    g = torch.Generator(device=dev).manual_seed(4473)
    rows, t8 = [], []
    for T in R8E_T:
      prod = _rsd_route(st, T)
      for rep, (scale, ls0) in enumerate(((0.5, 0), (3.0, 96), (3.0, 224), (8.0, 32))):
        lg = torch.randn((T, 256), generator=g, device=dev) * scale
        pooled = (torch.randn((T, 4096), generator=g, device=dev) * 0.7).to(torch.bfloat16)
        ls = torch.tensor([ls0], device=dev, dtype=torch.int32)
        outs = []
        for run in (0, 1):
          ids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
          lids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
          wts = torch.full((T, 8), -7.0, device=dev, dtype=torch.float32)
          xm = torch.zeros((T, 4096), device=dev, dtype=torch.bfloat16)
          if run == 0:
            prod.route8(lg, pooled, st['bias'], st['g_preexp'], ls, ids, lids, wts, xm, 0, 0)
          else:
            mod.route8e(lg, pooled, st['bias'], st['g_preexp'], ls, ids, lids, wts, xm, 0)
          outs.append((ids, lids, wts, xm))
        torch.cuda.synchronize()
        rows.append(all(bool(torch.equal(a, b)) for a, b in zip(*outs)))
        if T == 16 and R8E_V1:
          t8.append(_r8e_t8_rows(st, mod, lg[:8], pooled[:8], ls, outs))
    ok = all(rows)
    print('R8E validate: route8e vs production route8 bit-equal (ids, lids, wts, xn) on %d of %d inputs, T %s: %s'
          % (sum(rows), len(rows), list(R8E_T), 'on' if ok else 'OFF'), flush=True)
    st['r8e'] = dict(ok=ok, buf=buf)
    if R8E_V1 and ok and 16 in buf:
      ok8 = len(t8) == 4 and all(t8)
      if ok8:
        buf[8] = (buf[16][0][:8], buf[16][1][:8])   # V1 and D16 calls never overlap; route8e rewrites them every call
      st['r8e']['ok8'] = ok8
      print('R8V validate: route8e at T 8 vs stripe-D bit-equal and vs production route8 (ids, lids, wts) on %d of %d '
            'inputs: %s' % (sum(t8), len(t8), 'on' if ok8 else 'OFF (V1 keeps S2)'), flush=True)
  except Exception as ex:  # noqa: BLE001  (R8E stays off; the S2 path serves)
    print('R8E disabled:', repr(ex)[:200], flush=True)
# ---- moe_large weight prep for set 1 (called by _set1_prepare); the entry points are in 90_dispatch.py
def _hb_prepare(weights):
  return moe_prepare(weights, 32)

# ---- o (olayer) and qkv (qbig) projection GEMMs for T 128, from MIT donor cells (licence below)
# Authorized Nathen Fernandes MIT donor cells, task225.
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
_d225v16_OLAYER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}
using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
"""
_d225v16_OLAYER_CPP = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
"""

def _d225v16_olayer_source(configs) -> str:
  ns = sorted({c[0] for c in configs})
  functions = []
  for n in ns:
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    functions.append(f'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
  cases = '\n'.join((f"case {i}: return ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
  calls = '\n'.join((f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns))
  return _d225v16_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _d225v16_build_olayer(configs):
  for cfg in configs:
    bn, bk, st, pipe, pack, hint, *groups = cfg
    tw = groups[0] if groups else 1
    if bn < 16 or bn > 256 or bn % 8 or bk not in (64, 128, 256) or st < 1 or st * ((64 + bn * tw) * bk * 2 + 16) > 227000 or pipe not in (0, 1, 2, 3) or (pipe & 1 and st < 2) or pack not in (0, 1, 2) or hint not in (0, 1) or tw not in (1, 2) or bn * tw > 256 or (tw > 1 and not pipe & 2):
      raise ValueError(f'unsupported olayer configuration: {cfg}')
  source = _d225v16_olayer_source(configs)
  name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
  return load_inline(name, _d225v16_OLAYER_CPP, cuda_sources=source, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)

def _d225v16_pack_olayer(weight) -> torch.Tensor:
  columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
  tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
  return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
_d225v16_OLAYER_PRIMARY_CONFIGS = [(16, 256, 3, 3, 1, 1), (32, 128, 8, 1, 1, 1), (64, 128, 4, 3, 1, 1), (128, 128, 4, 3, 1, 1), (128, 64, 5, 3, 1, 1, 2)]
_d225v16_OLAYER_NEARBY_CONFIGS = {bn: (bn, 128, 4, 3, 1, 1) if bn <= 128 else (bn, 64, min(8, 227000 // ((64 + bn) * 128 + 16)), 3, 1, 1) for bn in range(72, 249, 8)}
_d225v16_OLAYER_CONFIGS = list(dict.fromkeys(_d225v16_OLAYER_PRIMARY_CONFIGS + list(_d225v16_OLAYER_NEARBY_CONFIGS.values())))

def _d225v16_prepare_olayer_candidates(weights, configs) -> dict:
  weight = weights['o'].contiguous()
  return {'enabled': True, 'ext': _d225v16_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': _d225v16_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}

def _d225v16_run_olayer_candidate(x, st, index) -> torch.Tensor:
  pack = st['configs'][index][4]
  weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
  out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
  rc = st['ext'].ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
  if rc:
    raise RuntimeError(f"olayer launch failed: {rc}, config={st['configs'][index]}")
  return out

def _d225v16_run_olayer(x, layer, n, st) -> torch.Tensor | None:
  if not st.get('enabled') or layer != 'o' or n != 8192:
    return None
  if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
    return None
  if x.device != st['weight'].device or x.data_ptr() % 16 or not 1 <= x.shape[0] <= 256:
    return None
  m = x.shape[0]
  if 65 <= m <= 224:
    index = st['token_configs'][(m + 7) // 8 * 8]
    return _d225v16_run_olayer_candidate(x, st, index)
  return None

def _d225v16_tt_v14_qkv_qbig_mma(n):
  regs = ','.join((f'%{i}' for i in range(n // 2)))
  outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
  return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'
_d225v16_tt_v14_qkv_QKVBIG_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  if constexpr(PROFILE) begin=q_time();
  if constexpr(LR<NR) {
    for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
      int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
      ((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
  }
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*16);
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
        if constexpr(RED==1 || RED==3) q_sync();
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      } else {
#pragma unroll
        for(int h=0;h<TM/64;h++) {
          uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
          @@CALL@@
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
      else if(tid==0)load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  if constexpr(PROFILE) stream_end=q_time();
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
  } else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
          *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) emit(j*128+tid,sum);
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  } else {
    if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++) {
        int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
        float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
        uint32_t p=base+RECV+(rank*OWN+local)*16;
        if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
        else q_push(q_map(p,dst),z,q_map(rb,dst));
      }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
    q_wait(rb,0);
    for(int t=tid;t<own;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED==1 || RED==3) q_sync();
  }
  if constexpr(PROFILE) if(lane==0) {
    unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
    int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
    stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
"""

def _d225v16_tt_v14_qkv_build_qkv(configs, profile=False):
  ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
  source = _d225v16_tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((_d225v16_tt_v14_qkv_qbig_mma(n) for n in ns)))
  source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
  source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
  source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs))))
  digest = hashlib.sha256(source.encode()).hexdigest()[:16]
  namespace = 'qb_' + digest
  begin = source.index('#define QD')
  args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
  source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
  cpp = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);"""
  return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])

def _d225v16_tt_v14_qkv_qbig_pack(w, groups, kt=1):
  rows = (2304 + groups - 1) // groups
  if kt == 2:
    return w.view(groups, rows, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(-1, 64)
  if 2304 % groups == 0:
    return w.contiguous()
  out = torch.zeros((groups, rows, 8192), dtype=torch.bfloat16, device=w.device)
  for g in range(groups):
    lo, hi = g * 2304 // groups, (g + 1) * 2304 // groups
    out[g, :hi - lo].copy_(w[lo:hi])
  return out.reshape(-1, 8192)

def _d225v16_tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
  w = weights['qkv_gate']
  return {'ext': _d225v16_tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): _d225v16_tt_v14_qkv_qbig_pack(w, g, kt) for g, kt in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}

def _d225v16_tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
  out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
  cfg = st['configs'][index]
  rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, 0)
  if rc:
    raise RuntimeError(f'qkv launch {cfg} failed: {rc}')
  return out
_d225v16_tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]
_d225v16_tt_v14_qkv_ENABLED_ROUTES = {128: 0}

def _d225v16_tt_v14_qkv_run_qkvbig(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
  if layer != 'qkv_gate' or n != 2304 or x.ndim != 2 or x.shape[1] != 8192:
    return None
  index = st.get('routes', {}).get(x.shape[0])
  if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
    return None
  if x.device != st['device'] or x.data_ptr() % 16:
    return None
  return _d225v16_tt_v14_qkv_run_qbig_candidate(x, st, index)
D225_V16 = 3
_D225B_QB_CFG = [_d225v16_tt_v14_qkv_EXPERIMENT_CONFIGS[_d225v16_tt_v14_qkv_ENABLED_ROUTES[128]]]
_D225B_OL_CFG = [_d225v16_OLAYER_NEARBY_CONFIGS[128]]

def _d225b_build_qb():
  return _d225v16_tt_v14_qkv_build_qkv(_D225B_QB_CFG)

def _d225b_build_ol():
  return _d225v16_build_olayer(_D225B_OL_CFG)

def _d225b_prepare(weights, stb):
  w, wo = weights['qkv_gate'], weights['o']
  plans = stb.get('graft_lt', {})
  if w.shape != (2304, 8192) or wo.shape != (8192, 1024) or not w.is_cuda or torch.cuda.get_device_capability(w.device) != (9, 0):
    return None
  qb = _d225v16_tt_v14_qkv_prepare_qbig_candidates(weights, _D225B_QB_CFG)
  qb['routes'] = {128: 0}
  ol = _d225v16_prepare_olayer_candidates(weights, _D225B_OL_CFG)
  ol['token_configs'] = {128: 0}
  g = torch.Generator(device=w.device).manual_seed(225)
  x = torch.randn((128, 8192), generator=g, device=w.device).to(torch.bfloat16)
  xo = torch.randn((128, 1024), generator=g, device=w.device).to(torch.bfloat16)
  yq = _d225v16_tt_v14_qkv_run_qkvbig(x, 'qkv_gate', 2304, qb)
  yo = _d225v16_run_olayer_candidate(xo, ol, 0)
  ref = x.float() @ w.float().T, xo.float() @ wo.float().T
  msg = []
  for nm, y, r, key in (('qkv', yq, ref[0], ('qkv', 128)), ('o', yo, ref[1], ('o', 128))):
    line = f'{nm}128 rel {float((y.float() - r).norm() / r.norm()):.2e}'
    if key in plans:
      p = _graft_lt_run(x if nm == 'qkv' else xo, plans[key])
      line += f', vs pin max {float((y.float() - p.float()).abs().max()):.2e} equal {float((y == p).float().mean()):.4f}'
    msg.append(line)
  torch.cuda.synchronize(w.device)
  print('D225 B donor: ' + '; '.join(msg), flush=True)
  return {'qb': qb, 'ol': ol}
# ---- CPF-D (SPF) MoE path armed check, run last by prepare (90_dispatch.py)

def _cpfd_armed():
  global SPF_MODE
  ext, info = _MOE, None
  ok = ext is not None and hasattr(ext, 'okc_spf_prod') and id(ext) in _SPF_INIT
  if ok:
    info = list(ext.okc_spf_prod())
    ok = len(info) == 6 and all((info[i] > 0 and info[i + 1] > 0 and info[i + 2] == 0 for i in (0, 3)))
  armed = bool(SPF_MODE == 4 and 'MAIN' in SPF_BUILDS and ok)
  if not armed:
    SPF_MODE = 0
  print('CPF-D production armed:', armed, info, flush=True)

# ---- second kernel set: alygg77/okc-muse-spark-kernels kernels/muse_decode_layer.py ----
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions (the sk2 PDL prologue hoist, bit 512 of BFP_PDL_N; the MID MoE data-flag A->B hand-off, _df_patch) Copyright 2026 team keell0renz (Bohdan Agarkov), from https://github.com/keell0renz/muse-open-kernel-challenge (commit 8e30e1be), licensed under the Apache License 2.0.
import os
import threading
import types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
_aly_HIDDEN = HIDDEN
_aly_D_EXPERT = D_EXPERT
_aly_LOCAL_EXPERTS = LOCAL_EXPERTS
_aly_N_EXPERTS = N_EXPERTS
_aly_TOP_K = TOP_K
QKV_ROWS = 2304
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
Q_DIM = NUM_Q_HEADS * HEAD_DIM
ROPE_THETA = 500000.0
_aly_ROUTER_MULT = 0.1767766952966369
_aly_LOG2E = 1.4426950408889634
_aly__TUNE_LOG = _TUNE_LOG
_aly__pdl = _pdl
_aly_DEFAULT_MOE = DEFAULT_MOE
_aly_TUNE_MARGIN = TUNE_MARGIN
_aly_PIN_PICK = PIN_PICK
_aly_ATT7_CUDA_SRC = _variant(_ATT7_CUDA_TEMPLATE, 'B').replace('#define OKC_ST8F 4\n', '#define OKC_ST8F 3\n')  # vattn: 3 stages in the flat L 8 kernel (V16f / V32f)
_aly_ATT7_CPP_SRC = ATT7_CPP_SRC
_aly__ATT7 = None
_aly_Q8HL = 2
V32Q = 1
V32Q_QR = 0
_V32Q_ATT = None
_V32Q_USED = False
_V32Q_STAT = [0, 0]
_V32Q_PICK = {}

def _aly__att7():
  global _aly__ATT7
  if _aly__ATT7 is None:
    import os
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major >= 9 else '')
    os.environ['TORCH_CUDA_ARCH_LIST'] = f'{major}.{minor}' + ('a' if major == 9 else '')
    _aly__ATT7 = load_inline(name=f'aly_muse_att_v298w1_{arch}', cpp_sources=_aly_ATT7_CPP_SRC, cuda_sources=_aly_ATT7_CUDA_SRC, functions=['run'], extra_cuda_cflags=['-DOKC_QDIRECT=0', '-DOKC_PK2=0', '-DOKC_W0ENABLE=1', '-O3', f'-DOKC_SM90={(1 if major >= 9 else 0)}', '--expt-relaxed-constexpr'], verbose=False)
  return _aly__ATT7
_aly__WS7 = {}
_aly__NUM_SMS7 = {}

def _aly__workspace7(n_rows, device):
  key = str(device)
  ws = _aly__WS7.get(key)
  if ws is None or ws[0].numel() < n_rows * 64:
    n = max(n_rows, 1 << 15)
    ws = tuple((_aly__guarded(t) for t in (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.int32, device=device))))
    _aly__WS7[key] = ws
  return ws

def _aly__num_sms7(device):
  key = str(device)
  if key not in _aly__NUM_SMS7:
    _aly__NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
  return _aly__NUM_SMS7[key]
_aly__TUNED7 = {(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1), (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252)}
_aly_OKC_FLATCOOP = OKC_FLATCOOP
_aly_OKC_PDL = OKC_PDL
_aly_OKC_PLAIN8 = OKC_PLAIN8
_aly_OKC_W0_L1 = OKC_W0_L1
_aly_OKC_W0_PR = OKC_W0_PR
_aly_OKC_W0_L8 = OKC_W0_L8

def _aly__plan7(B, pairs, L, window, max_pages, P, device):
  sms = _aly__num_sms7(device)
  target = 2 * sms
  if not window and 1 < B <= 512:
    ft = target
    return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
  keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
  tiles = max(1, (keys_max + 63) // 64)
  reqs = B * pairs
  if not window:
    if L == 8:
      n = max(1, min(tiles, target * 21 // 22 // reqs))
      return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
  if L == 1 and reqs < 24:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
  if L == 8 and reqs < 16 and _aly_OKC_PLAIN8:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
  if L == 8 and reqs >= 16 and _aly_OKC_PLAIN8:
    n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
  if reqs >= 24:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
  cs = 16
  limit = 2 * sms if L == 1 else sms
  if L == 8 and target == sms:
    limit = sms * 15 // 16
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
_aly__CL7 = {}

def _aly__cluster_bufs7(n_ctas, L, device):
  key = str(device)
  need = n_ctas * (L * 16 * 64 + 1024)
  cur = _aly__CL7.get(key)
  if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
    cur = tuple((_aly__guarded(t) for t in (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device), torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))))
    _aly__CL7[key] = cur
  return cur
_aly_MOE_CUDA_SRC = _variant(_MOE_CUDA_TEMPLATE, 'B')
_aly_MOE_CPP_SRC = MOE_CPP_SRC
_aly__MOE = None
_MOE_B4 = None
_aly__MOE_TINY = None
_aly__MOE_TINY2 = None
_aly__MOE_MID = None
_aly_MOE_DEFINES = '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1'
_aly_MOE_TINY_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_L2H=0', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2'
_aly_MOE_TINY_MAX_M = MOE_TINY_MAX_M
_aly_MOE_TINY2_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1'
_aly_MOE_TINY2_MAX_M = MOE_TINY2_MAX_M
_aly_MOE_MID_DEFINES = '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1'
_aly_MOE_MID_MAX_M = MOE_MID_MAX_M
_aly__MA_PRMT_SCALES = _MA_PRMT_SCALES
_aly__MA_SFX_IF_PRMT = _MA_SFX_IF_PRMT
_aly__ma_scales_prmt_exact = _ma_scales_prmt_exact
_aly__MA_SFX = ()
_aly__MA_EXTS = {}
_aly__MA_ALT_SRCS = {}
_aly__MA_MAIN_NS = _MA_MAIN_NS

def _aly__ma_ext(defines=None):
  defines = tuple(_aly_MOE_DEFINES if defines is None else defines)
  if _aly_DQ7 and '-DOKC_DQ7=1' not in defines:
    defines = defines + ('-DOKC_DQ7=1',)
  if defines not in _aly__MA_EXTS:
    src = _aly_MOE_CUDA_SRC
    defs = [d for d in defines if not d.startswith('@')]
    for d in defines:
      if d.startswith('@'):
        src = _aly__MA_ALT_SRCS[d[1:]]
    major, minor = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major == 9 else '')
    tag = '_'.join((d.replace('=', '').replace('-D', '').replace('@', 'src').lower() for d in defines)) or 'main'
    import hashlib as _native_build_hash
    source_tag = _native_build_hash.md5((_aly_MOE_CPP_SRC + src + repr((defines, _aly__MA_MAIN_NS))).encode()).hexdigest()[:16]
    _aly__MA_EXTS[defines] = load_inline(name=f'glue_moe_{source_tag}_sm{arch}', cpp_sources=_aly_MOE_CPP_SRC, cuda_sources=src, functions=['okc_run', 'okc_set_pdl'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', '-lineinfo', *([] if any((d.startswith('-DOKC_NS=') for d in defs)) else [f'-DOKC_NS={(_aly__MA_MAIN_NS if major >= 9 else 1)}']), f'-DOKC_FNST={(4 if major >= 9 else 3)}', *([] if any((d.startswith('-DOKC_NSF=') for d in defs)) else [f'-DOKC_NSF={(3 if major >= 9 else 1)}']), *defs], verbose=False)
    _aly__MA_EXTS[defines].okc_set_pdl(0)
  return _aly__MA_EXTS[defines]

def _aly__moe_build(defines):
  ext = _aly__ma_ext(tuple(defines) + tuple(_aly__MA_SFX))
  ext.okc_set_pdl(0)
  return ext

def _aly__moe(M=None):
  global _aly__MOE, _aly__MOE_TINY, _aly__MOE_TINY2, _aly__MOE_MID, _MOE_B4
  if M is not None and _aly_MOE_TINY_DEFINES and M <= _aly_MOE_TINY_MAX_M:
    if _aly__MOE_TINY is None:
      _aly__MOE_TINY = _aly__moe_build(_aly_MOE_TINY_DEFINES)
    return _aly__MOE_TINY
  if M is not None and _aly__moe_tiny2_ok() and M <= _aly_MOE_TINY2_MAX_M:
    if _aly__MOE_TINY2 is None:
      _aly__MOE_TINY2 = _aly__moe_build(_aly_MOE_TINY2_DEFINES)
    return _aly__MOE_TINY2
  if M is not None and _aly_MOE_MID_DEFINES and M <= _aly_MOE_MID_MAX_M:
    if _aly__MOE_MID is None:
      _aly__MOE_MID = _aly__moe_build(_aly_MOE_MID_DEFINES)
    return _aly__MOE_MID
  if M is not None and 16 < M <= 32 and '_main_defines' in globals() and tuple(_aly__main_defines(_aly__MA_SFX)) == tuple(_aly_MOE_DEFINES):
    if _MOE_B4 is None:
      _MOE_B4 = _aly__moe_build(tuple(_aly_MOE_DEFINES) + ('-DOKC_B4FIN=1',))
    return _MOE_B4
  if _aly__MOE is None:
    _aly__MOE = _aly__moe_build(_aly__main_defines(_aly__MA_SFX) if '_main_defines' in globals() else _aly_MOE_DEFINES)
  return _aly__MOE

def _aly__moe_mid():
  global _aly__MOE_MID
  if _aly_MOE_MID_DEFINES and _aly__MOE_MID is None:
    _aly__MOE_MID = _aly__moe_build(_aly_MOE_MID_DEFINES)
  return _aly__MOE_MID

def _aly__moe_tiny2_ok():
  return bool(_aly_MOE_TINY2_DEFINES) and (bool(_aly__MA_SFX) or '-DOKC_WGS=1' not in tuple(_aly_MOE_TINY2_DEFINES))

def _aly__moe_tiny2():
  global _aly__MOE_TINY2
  if _aly__moe_tiny2_ok() and _aly__MOE_TINY2 is None:
    _aly__MOE_TINY2 = _aly__moe_build(_aly_MOE_TINY2_DEFINES)
  return _aly__MOE_TINY2

def _aly__moe_tiny():
  global _aly__MOE_TINY
  if _aly_MOE_TINY_DEFINES and _aly__MOE_TINY is None:
    _aly__MOE_TINY = _aly__moe_build(_aly_MOE_TINY_DEFINES)
  return _aly__MOE_TINY
_aly__REG_HJ = _REG_HJ
_aly_DQ7 = DQ7
_aly__stored_pos = _stored_pos
_aly__POS = _aly__stored_pos()

def _aly__pack_codes(codes, rows):
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
  n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
  word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
  for Rg, (h, j0) in enumerate(_aly__REG_HJ):
    for up in range(2):
      code = n[..., h, j0 + up]
      for b in range(4):
        word |= (code >> b & 1) << _aly__POS[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)
_aly__pack_scales = _pack_scales
_aly__fat_order = _fat_order
_aly__unit_order = _unit_order

def _aly__pack_codes_nat(codes, rows):
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
  n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
  word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
  for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    for up in range(2):
      code = n[..., h, q, up]
      for b in range(4):
        word |= (code >> b & 1) << _aly__POS[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)
_aly__kperm_codes = _kperm_codes
_aly__kperm_rows = _kperm_rows

def _aly__wgs_copy(codes, sf, rows):
  wn = _aly__pack_codes_nat(_aly__kperm_codes(codes), rows)
  R = rows.numel()
  nb, nub = R // 16, R // 256
  w = wn.view(nb, 8, 8, 8, 4, 4)
  w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
  w = w.view(nub, 4, 4, 16, 4, 4, 32)
  w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
  cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
  s = sf.view(torch.uint8).index_select(0, rows)
  s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
  s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
  return torch.cat([cb, s], dim=3).contiguous().view(-1)
_aly_MAIN_FALLBACK_DEFINES = MAIN_FALLBACK_DEFINES

def _aly__main_defines(sfx):
  if not sfx and '-DOKC_WGS=1' in tuple(_aly_MOE_DEFINES):
    return _aly_MAIN_FALLBACK_DEFINES
  return _aly_MOE_DEFINES

def _aly__wgs_on():
  return any(('-DOKC_WGS=1' in tuple(d) for d in (_aly_MOE_DEFINES, _aly_MOE_TINY_DEFINES, _aly_MOE_TINY2_DEFINES, _aly_MOE_MID_DEFINES)))
# ---- set 2 bfp (T 1): B-variant sources, configs, packing, sk2 run path
_aly_bfp__SK2_DELAY = int(os.environ.get('SK2_DELAY_ESC', '0'))
_aly_bfp_CUDA_SRC = _variant(_BFP_CUDA_TEMPLATE, 'B')
_aly_bfp_MBAR_HELPERS = _variant(_BFP_MBAR_TEMPLATE, 'B')
_aly_bfp_WG_HELPERS = _variant(_BFP_WG_TEMPLATE, 'B')
_aly_bfp_wgmma_defs = bfp_wgmma_defs
_aly_bfp_TMA_SRC = _variant(_BFP_TMA_TEMPLATE, 'B')
_aly_bfp_MAP_SRC = _variant(_BFP_MAP_TEMPLATE, 'B')
_aly_bfp_GEMM_SRC = bfp_GEMM_SRC
_aly_bfp_SK2_SRC = _variant(_BFP_SK2_TEMPLATE, 'B')
_aly_bfp_WIDE_SRC = _variant(_BFP_WIDE_TEMPLATE, 'B')
_aly_bfp_wgmma_ss_defs = bfp_wgmma_ss_defs
_aly_bfp_CPP_SRC = _variant(_BFP_CPP_TEMPLATE, 'B')
_aly_bfp_w_rows = bfp_w_rows
_aly_bfp_COMPRESS = bfp_COMPRESS
_aly_bfp__ext = None
_aly_bfp_TMA_CONFIGS = bfp_TMA_CONFIGS
_aly_bfp_USE_WGM = bfp_USE_WGM
_aly_bfp_WGM_SM80_TEST = bfp_WGM_SM80_TEST
_aly_bfp__tma_nstage = bfp__tma_nstage
_aly_bfp_TMA_TU = {}
_aly_bfp_TMA_ALT = bfp_TMA_ALT
_aly_bfp__tma_cfg_items = bfp__tma_cfg_items

def _aly_bfp__tma_srcs(sm90):
  lines = {}
  for key, (splits, rg, wsn, ks) in _aly_bfp__tma_cfg_items():
    if key[0] == 'alt':
      layer, mtk = key[1], _aly_bfp__mt_key(key[2])
    else:
      layer, mtk = key
    mt = max(mtk, 1)
    f32 = layer == 'router'
    ot = 'float' if f32 else '__nv_bfloat16'
    comp = 0 if f32 else 1
    hl = f32
    ns = _aly_bfp__tma_nstage(rg * wsn, comp, sm90, ks, hl)
    if f32 and mt >= 4:
      ns = min(ns, 3)
    n_cfg = 1024 if layer == 'unpooler' and mtk <= 1 else _aly_bfp_w_rows[layer]
    wgm = bool((sm90 or _aly_bfp_WGM_SM80_TEST) and comp and _aly_bfp_USE_WGM and rg % 4 == 0 and mtk >= 2)
    line = f'if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) {{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}'
    lines.setdefault(line, []).append(key)
  keys = list(lines)
  for ln in keys:
    for cfg in lines[ln]:
      _aly_bfp_TMA_TU[cfg] = 0
  return _aly_bfp_TMA_SRC.replace('@@TMA_DISPATCH@@', '\n  '.join(keys)).replace('@@TMA_NAME@@', 'skinny_tma_a')
_aly_bfp_GEMM_CONFIGS = bfp_GEMM_CONFIGS

def _aly_bfp__gemm_src(sm90):
  lines = []
  for (layer, bn), (nwg, splits, stages) in sorted(_aly_bfp_GEMM_CONFIGS.items()):
    f32 = layer == 'router'
    ot = 'float' if f32 else '__nv_bfloat16'
    for a_s in (0,):
      lines.append(f'if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) {{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}')
  bns = sorted({bn for _, bn in _aly_bfp_GEMM_CONFIGS})
  return _aly_bfp_GEMM_SRC.replace('@@WGMMA_SS_DEFS@@', _aly_bfp_wgmma_ss_defs(bns)).replace('@@GEMM_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
_aly_bfp_GQ_SRC = _variant(_BFP_GQ_TEMPLATE, 'B')
_aly_bfp_GQ_CONFIGS = bfp_GQ_CONFIGS
_aly_bfp_USE_GQ = bfp_USE_GQ

def _aly_bfp__gq_src(sm90):
  lines = []
  for (layer, bn), (nwg, cl, ns) in sorted(_aly_bfp_GQ_CONFIGS.items()):
    lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
  return _aly_bfp_GQ_SRC.replace('@@GQ_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
_aly_bfp__gq_bn = bfp__gq_bn

def _aly_bfp__run_gq(x, layer, m, n, k, state):
  nwg, cl, ns = _aly_bfp_GQ_CONFIGS[layer, _aly_bfp__gq_bn(m)]
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  _aly_bfp__get_ext().gq(state['raw'][layer], x, out, m, n, k, _aly_bfp__gq_bn(m), nwg, cl, ns)
  return out
_aly_bfp_WIDE_CONFIGS = bfp_WIDE_CONFIGS
_aly_bfp__wide_key = bfp__wide_key

def _aly_bfp__wide_src(sm90):
  lines = []
  for (layer, tok, nz), (nwg, splits, stages) in sorted(_aly_bfp_WIDE_CONFIGS.items()):
    hl = layer == 'router'
    ot = 'float' if hl else '__nv_bfloat16'
    lines.append(f'if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) {{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, M, N, K, splits); return; }}')
  return _aly_bfp_WIDE_SRC.replace('@@WIDE_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

def _aly_bfp__get_ext():
  global _aly_bfp__ext
  if _aly_bfp__ext is None:
    major, minor = torch.cuda.get_device_capability()
    sm90 = major >= 9
    arch = f'{major}{minor}a' if sm90 else f'{major}{minor}'
    common = _aly_bfp_CUDA_SRC.replace('@@MBAR@@', _aly_bfp_MBAR_HELPERS).replace('@@BODY@@', _aly_bfp_WG_HELPERS if sm90 else '')
    defs = _aly_bfp_wgmma_defs([8, 16, 32, 64, 128]) if sm90 else ''
    cuda_src = common + defs + _aly_bfp__tma_srcs(sm90) + _aly_bfp_MAP_SRC + _aly_bfp__gemm_src(sm90) + _aly_bfp__wide_src(sm90) + _aly_bfp__sk2_src(sm90) + _aly_bfp__gq_src(sm90)
    _aly_bfp__ext = load_inline(name=f'aly_dl_okc_bf16proj_v86y4_{arch}' + (f'_dly{_aly_bfp__SK2_DELAY}' if _aly_bfp__SK2_DELAY else ''), cpp_sources='#include <torch/extension.h>\n' + _aly_bfp_CPP_SRC, cuda_sources=cuda_src, functions=['skinny_tma_a', 'gemm90', 'wide', 'sk2', 'gq', 'sk2f', 'sk2_set_pdl', 'sk2_set_q32'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}'] + ([f'-DSK2_DELAY_ESC={_aly_bfp__SK2_DELAY}'] if _aly_bfp__SK2_DELAY else []), no_implicit_headers=True, verbose=False)
  return _aly_bfp__ext
_aly_bfp_pack_fragments = bfp_pack_fragments
_aly_bfp_pack_compressed = bfp_pack_compressed
_aly_bfp_build_patch_table = bfp_build_patch_table
_aly_bfp_build_stream = bfp_build_stream
_aly_bfp_SK2_CONFIGS = [('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1), ('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1), ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1), ('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3), ('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1), ('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1)]
_aly_bfp_SK2_PICK = bfp_SK2_PICK
_aly_bfp_USE_SK2 = bfp_USE_SK2
_aly_bfp_WIDE_BF16 = bfp_WIDE_BF16
_aly_bfp__sk2_name = bfp__sk2_name
_aly_bfp__sk2_tokr = bfp__sk2_tokr
_aly_bfp__sk2_geom = bfp__sk2_geom

def _aly_bfp__sk2_src(sm90):
  lines = []
  for ci, cfg in enumerate(_aly_bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    for tokr in (8, 16, 32):
      if _aly_bfp_SK2_PICK.get((layer, tokr)) != name:
        continue
      hl, nstage = _aly_bfp__sk2_geom(cfg, tokr)
      mt = 2 if tokr == 32 else 1
      ot = 'float' if hl else '__nv_bfloat16'
      lines.append(f'if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, {(1 if mt == 2 and not hl and nstage >= 4 and NT == 4 else NACC)}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg, nullptr, q32p); return; }}')
  flines = []
  for ci, cfg in enumerate(_aly_bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    if name != 'pooler':
      continue
    for tokr in (8, 16, 32):
      hl, nstage = _aly_bfp__sk2_geom(cfg, tokr)
      mt = 2 if tokr == 32 else 1
      nacc = 1 if mt == 2 and nstage >= 4 and NT == 4 else NACC
      flines.append(f'if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}')
  return _sk2_dec_src(_aly_bfp_SK2_SRC).replace('@@SK2_DISPATCH@@', '\n  '.join(lines)).replace('@@SK2F_DISPATCH@@', '\n  '.join(flines))
_aly_bfp_sk2_tileunits = bfp_sk2_tileunits
_aly_bfp_sk2_compress = bfp_sk2_compress
_aly_bfp_sk2_stream = bfp_sk2_stream
_aly_bfp_sk2_table = bfp_sk2_table

def _aly_bfp_sk2_prepare(weights, state):
  state['sk2'] = {}
  if not (_aly_bfp_USE_SK2 and state['sm90']):
    return
  dev = weights['o'].device
  shared = {}
  for ci, cfg in enumerate(_aly_bfp_SK2_CONFIGS):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    w = weights[layer]
    if layer == 'router':
      hi = w.to(torch.bfloat16)
      lo = (w - hi.float()).to(torch.bfloat16)
      T, U = w.shape[0] // 8, w.shape[1] // 64
      tub = torch.cat([_aly_bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024), _aly_bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
      stream = _aly_bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
      tab, pmax, b4 = state['dummy'], 0, 0
    else:
      comp = state.setdefault('sk2_comp', {}).get(layer)
      if comp is None:
        comp = _aly_bfp_sk2_compress(w.contiguous())
        state['sk2_comp'][layer] = comp
      if comp is None:
        continue
      lkey = layer, n_rows, R, NT, NWR, WSK, UPW
      if lkey not in shared:
        shared[lkey] = (_aly_bfp_sk2_stream(comp['packed'], n_rows, R, NT, NWR, WSK, UPW),) + tuple(_aly_bfp_sk2_table(comp, n_rows, R))
      stream, tab, pmax = shared[lkey]
      b4 = comp['base4']
    state['sk2'][name] = ci, stream, tab, pmax, b4, n_rows
  state.pop('sk2_comp', None)
SK2_DEC = 1
_DEC_P = r"""  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;
"""
_DEC_PA = r"""  // dec (D1 qkv only: pdl bit 4096 at M == 1): the escape warps stay off the ring, so the empty barriers count NW only (EDEC)
  constexpr bool DECI = COMP && !FUSE && CL == 1 && R == 24 && TOKR == 8;
  const bool dec = DECI && (pdl & 4096) && M == 1;
  const int EDEC = dec ? NESC : 0;
"""
_DEC_BLK = r"""      if (dec) {   // this warp's entries (stage % NESC == ew) in list order, x from global, row r on lane r
        float acc = 0.f;
        for (int p0 = 1; p0 <= cnt; p0 += 32) {
          const int idx = p0 + lane;
          int2 e = make_int2(0, 0);
          if (idx <= cnt) e = ptab_s[idx];
          const int kk = e.x & 0xFFFF;
          const int sl = kk / KST - gs0;
          const bool own = idx <= cnt && sl >= 0 && sl < nst && (sl % NESC) == ew;
          const float wv = __int_as_float(e.y);
          const float xv = own ? __bfloat162float(x[kk]) : 0.f;
          const int row = e.x >> 16;
          const unsigned msk = __ballot_sync(0xffffffffu, own);
          for (int j = 0; j < 32; ++j) {
            const float wj = __shfl_sync(0xffffffffu, wv, j);
            const float xj = __shfl_sync(0xffffffffu, xv, j);
            const int rj = __shfl_sync(0xffffffffu, row, j);
            if (((msk >> j) & 1u) && lane == rj) acc += wj * xj;
          }
        }
        if (lane < R) cr[lane] = acc;
      }
"""

def _sk2_dec_src(s):
  if not SK2_DEC:
    return s
  a, e = _ESC_HEAD + '\n', 'NW + (COMP ? NESC : 0)'
  assert s.count(_DEC_P) == 1 and s.count(a) == 1 and s.count(e) == 6
  s = s.replace(_DEC_P, _DEC_P + _DEC_PA).replace(a, a.replace('      for', _DEC_BLK + '      for').replace('nstt;', 'nstt && !dec;'))
  return s.replace(e, e + ' - EDEC')

def _sk2_dec_bits(layer, m):
  return 4096 if SK2_DEC and layer == 'qkv_gate' and m == 1 and _aly_bfp_SK2_PDL & 512 else 0

def _aly_bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
  name = _aly_bfp__sk2_name(layer, m)
  ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  ext = _aly_bfp__get_ext()
  ext.sk2_set_pdl(_aly_bfp_SK2_PDL | _sk2_dec_bits(layer, m))
  ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _aly_bfp__sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
  return out

def _aly_bfp_fused_pooler_router(x, state):
  m = x.shape[0]
  assert m <= 32 and state.get('sm90') and 'pooler' in state['sk2'] and 'router' in state['sk2']
  ci, stream, tab, pmax, b4, n_rows = state['sk2']['pooler']
  rstream = state['sk2']['router'][1]
  if 'fused_part' not in state:
    state['fused_part'] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=x.device)
    state['fused_cnt'] = torch.zeros(32, dtype=torch.int32, device=x.device)
  out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
  outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  ext = _aly_bfp__get_ext()
  ext.sk2_set_pdl(_aly_bfp_SK2_PDL)
  ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state['fused_part'], state['fused_cnt'], m, _aly_bfp__sk2_tokr(m))
  return out, outr
_aly_bfp_SK2_PDL = 0
_aly_bfp__mt_key = bfp__mt_key

def _aly_bfp_prepare(weights):
  ext = _aly_bfp__get_ext()
  dev = weights['qkv_gate'].device
  sm90_ = torch.cuda.get_device_capability()[0] >= 9
  old_paths = not (sm90_ and _aly_bfp_USE_SK2)
  state = {'raw': {}, 'cnt': {}, 'comp': {}, 'mid_cnt': {}, 'streams': {}, 'tabs': {}, 'base4': {}}
  state['dummy'] = torch.zeros(2, dtype=torch.int32, device=dev)
  ws_floats = 0
  for (lname, mtk), (splits, rgc, wsn, ks) in _aly_bfp_TMA_CONFIGS.items():
    mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
    ws_floats = max(ws_floats, splits * mmax * _aly_bfp_w_rows[lname])
  for (lname, mm), (splits, rgc, wsn, ks) in _aly_bfp_TMA_ALT.items():
    ws_floats = max(ws_floats, splits * mm * _aly_bfp_w_rows[lname])
  state['ws_shared'] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
  gemm_floats = 0
  for (lname, bn), (nwg, splits, stages) in _aly_bfp_GEMM_CONFIGS.items():
    gemm_floats = max(gemm_floats, _aly_bfp_w_rows[lname] // (64 * nwg) * splits * (nwg * 128) * (bn // 2))
  for (lname, tok, nz), (nwg, splits, stages) in _aly_bfp_WIDE_CONFIGS.items():
    gemm_floats = max(gemm_floats, nz * (_aly_bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
  state['mid_ws_shared'] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
  for name, w in weights.items():
    if name == 'router':
      hi = w.to(torch.bfloat16)
      lo = (w - hi.float()).to(torch.bfloat16)
      state['router_hi_t'] = hi.t().contiguous()
      state['router_lo_t'] = lo.t().contiguous()
      state['router_cat'] = torch.cat([hi, lo], dim=1).contiguous()
      src = torch.stack([_aly_bfp_pack_fragments(hi), _aly_bfp_pack_fragments(lo)], dim=2).contiguous()
      comp, kk = False, w.shape[1]
      c = None
      nrg_r = w.shape[0] // 16
      u_all = w.shape[1] // 64
      t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
      nwg_r = _aly_bfp_WIDE_CONFIGS['router', 128, 1][0]
      t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
      state['streams']['router', 0, 4 * nwg_r, 1, 4, w.shape[0]] = t
      for (lname, tok, nz), (nwg, splits, stages) in _aly_bfp_WIDE_CONFIGS.items():
        if lname == 'router':
          state['cnt']['router', 'wide', tok, nz] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
    else:
      w = w.contiguous()
      state['raw'][name] = w
      c = _aly_bfp_pack_compressed(w) if name in _aly_bfp_COMPRESS else None
      if c is not None:
        src, comp = c['packed'].transpose(0, 1).contiguous(), True
        state['base4'][name] = c['base4']
        del c['packed']
      else:
        src, comp = _aly_bfp_pack_fragments(w), False
      kk = w.shape[1]
    n = w.shape[0]
    state['comp'][name] = comp
    for (lname, mtk), (splits, rgc, wsn, ks) in _aly_bfp_TMA_CONFIGS.items():
      if lname != name or not old_paths:
        continue
      n_cfg = 1024 if name == 'unpooler' and mtk <= 1 else n
      key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
      if key not in state['streams']:
        state['streams'][key] = _aly_bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
      ckey = name, splits, rgc, wsn, ks, n_cfg
      if ckey not in state['cnt']:
        state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
      if comp and (name, splits, rgc, n_cfg) not in state['tabs']:
        state['tabs'][name, splits, rgc, n_cfg] = _aly_bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
    if comp and old_paths:
      for (lname, mm), (splits, rgc, wsn, ks) in _aly_bfp_TMA_ALT.items():
        if lname != name:
          continue
        n_cfg = 1024 if name == 'unpooler' and mm <= 8 else n
        key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
        if key not in state['streams']:
          state['streams'][key] = _aly_bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
        ckey = name, splits, rgc, wsn, ks, n_cfg
        if ckey not in state['cnt']:
          state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        if (name, splits, rgc, n_cfg) not in state['tabs']:
          state['tabs'][name, splits, rgc, n_cfg] = _aly_bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
    for (lname, tok, nz), (nwg, splits, stages) in _aly_bfp_WIDE_CONFIGS.items():
      if lname != name or not comp:
        continue
      rgc = 4 * nwg
      key = name, 0, rgc, 1, 4, n
      if key not in state['streams']:
        state['streams'][key] = _aly_bfp_build_stream(src, comp, n, kk, splits, rgc, 1, 4)
      if (name, splits, rgc, n) not in state['tabs']:
        state['tabs'][name, splits, rgc, n] = _aly_bfp_build_patch_table(c, n, kk, splits, rgc)
      state['cnt'][name, 'wide', tok, nz] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    del src
    state['mid_cnt'][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
  state['sm90'] = sm90_
  state['old_paths'] = old_paths
  _aly_bfp_sk2_prepare(weights, state)
  _aly_bfp__selftest(weights, state)
  _aly_bfp__autotune(weights, state)
  torch.cuda.empty_cache()
  return state
_aly_bfp_ROUTE_BF16 = [(32, 'skinny'), (256, 'wide')]
_aly_bfp_WIDE_SM80_TEST = bfp_WIDE_SM80_TEST
_aly_bfp_ROUTE_ROUTER = [(32, 'skinny'), (256, 'wide')]

def _aly_bfp__route(layer, m, sm90):
  for mmax, r in _aly_bfp_ROUTE_ROUTER if layer == 'router' else _aly_bfp_ROUTE_BF16:
    if m <= mmax:
      if r == 'gemm' and not sm90:
        return 'torch'
      if r == 'wide' and not (sm90 or _aly_bfp_WIDE_SM80_TEST):
        return 'torch'
      return r
  return 'torch'
_aly_bfp__route_key = bfp__route_key
_aly_bfp_SELFTEST_M = bfp_SELFTEST_M

def _aly_bfp__selftest(weights, state):
  state['disabled'] = set()
  g = torch.Generator(device=weights['o'].device)
  g.manual_seed(1234)
  for layer, w in weights.items():
    n, k = w.shape
    for m in _aly_bfp_SELFTEST_M:
      nn = 1024 if layer == 'unpooler' and m <= 8 else n
      x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
      ref = x.double() @ w[:nn].double().T
      if layer != 'router':
        ref = ref.to(torch.bfloat16).double()
      tol = 2e-05 if layer == 'router' else 0.005
      for ch in _aly_bfp__candidates(layer, m, state):
        if ch[0] == 'torch':
          continue
        key = ('skinny_alt', layer, m) if ch[0] == 'skinny' and ch[2][0] == 'alt' else _aly_bfp__route_key(layer, m, ch[0])
        try:
          out = _aly_bfp__run(ch, x, layer, m, nn, k, state).double()
          torch.cuda.synchronize()
          err = ((out - ref).norm() / ref.norm()).item()
        except RuntimeError:
          err = float('inf')
        if not err < tol:
          state['disabled'].add(key)

def _aly_bfp__run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
  splits, rg, wsn, ks = cfg
  mtk = _aly_bfp__mt_key(m)
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  stream = state['streams'][layer, 0 if wsn == 1 else splits, rg, wsn, ks, n]
  cnt = state['cnt'][layer, splits, rg, wsn, ks, n]
  fn = _aly_bfp__get_ext().skinny_tma_a
  if state['comp'][layer]:
    tab, pmax = state['tabs'][layer, splits, rg, n]
    fn(stream, x, out, state['ws_shared'], cnt, tab, pmax, state['base4'][layer], m, n, k, k, splits, max(mtk, 1), rg, wsn, 1, _aly_bfp_w_rows[layer] // 16, ks, dg)
  else:
    fn(stream, x, out, state['ws_shared'], cnt, state['dummy'], 2, 0, m, n, k, k, splits, max(mtk, 1), rg, wsn, 0, _aly_bfp_w_rows[layer] // 16, ks, dg)
  return out

def _aly_bfp__run_wide(x, layer, m, n, k, state):
  tok, nz = _aly_bfp__wide_key(m)
  nwg, splits, _ = _aly_bfp_WIDE_CONFIGS[layer, tok, nz]
  rgc = 4 * nwg
  if layer == 'router':
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    tab, pmax, b4 = state['dummy'], 0, 0
  else:
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    (tab, pmax), b4 = state['tabs'][layer, splits, rgc, n], state['base4'][layer]
  _aly_bfp__get_ext().wide(state['streams'][layer, 0, rgc, 1, 4, n], x, out, state['mid_ws_shared'], state['cnt'][layer, 'wide', tok, nz], tab, pmax, b4, m, n, k, splits, nwg, tok)
  return out

def _aly_bfp__run_gemm(x, layer, m, n, k, state):
  bn = 64 if m <= 64 else 128 if m <= 128 else 256
  nwg, splits, _ = _aly_bfp_GEMM_CONFIGS[layer, bn]
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  w = state['router_cat'] if layer == 'router' else state['raw'][layer]
  _aly_bfp__get_ext().gemm90(w, state['dummy'], x, out, state['mid_ws_shared'], state['mid_cnt'][layer], m, n, w.shape[1], k, splits, nwg, bn, 0)
  return out
_aly_bfp__run_torch = bfp__run_torch

def _aly_bfp__run(choice, x, layer, m, n, k, state):
  kind = choice[0]
  if kind == 'skinny':
    return _aly_bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
  if kind == 'wide':
    return _aly_bfp__run_wide(x, layer, m, n, k, state)
  if kind == 'sk2':
    return _aly_bfp__run_sk2(x, layer, m, n, k, state)
  if kind == 'gemm':
    return _aly_bfp__run_gemm(x, layer, m, n, k, state)
  if kind == 'gq':
    return _aly_bfp__run_gq(x, layer, m, n, k, state)
  return _aly_bfp__run_torch(x, layer, m, n, k, state)

def _aly_bfp__static_choice(layer, m, state):
  route = _aly_bfp__route(layer, m, state['sm90'])
  if not state.get('old_paths', True):
    if route == 'skinny':
      route = 'sk2' if _aly_bfp__sk2_name(layer, m) in state.get('sk2', {}) and _aly_bfp__route_key(layer, m, 'sk2') not in state.get('disabled', ()) else 'torch'
    elif route == 'wide' and layer != 'router' and not _aly_bfp_WIDE_BF16:
      route = 'torch'
  if route != 'torch' and _aly_bfp__route_key(layer, m, route) in state.get('disabled', ()):
    route = 'gemm' if layer == 'router' and route == 'wide' and state['sm90'] and _aly_bfp__route_key(layer, m, 'gemm') not in state['disabled'] else 'torch'
  if route == 'skinny':
    mtk = _aly_bfp__mt_key(m)
    return 'skinny', _aly_bfp_TMA_CONFIGS[layer, mtk], (layer, mtk)
  return (route,)

def _aly_bfp__candidates(layer, m, state):
  c = [_aly_bfp__static_choice(layer, m, state)]
  if c[0][0] == 'skinny' and (layer, m) in _aly_bfp_TMA_ALT and ('skinny_alt', layer, m) not in state['disabled']:
    c.append(('skinny', _aly_bfp_TMA_ALT[layer, m], ('alt', layer, m)))
  if c[0][0] == 'wide' and layer == 'router' and state['sm90'] and _aly_bfp__route_key(layer, m, 'gemm') not in state['disabled']:
    c.append(('gemm',))
  if m <= 32 and c[0][0] != 'sk2' and _aly_bfp__sk2_name(layer, m) in state.get('sk2', {}) and _aly_bfp__route_key(layer, m, 'sk2') not in state['disabled']:
    c.insert(0, ('sk2',))
  if _aly_bfp_USE_GQ and state['sm90'] and 32 < m <= 256 and layer != 'router' and (layer, _aly_bfp__gq_bn(m)) in _aly_bfp_GQ_CONFIGS and _aly_bfp__route_key(layer, m, 'gq') not in state['disabled']:
    c.insert(0, ('gq',))
  if c[-1][0] != 'torch' and all((ch[0] != 'torch' for ch in c)):
    c.append(('torch',))
  return c
_aly_bfp_TUNE_M = bfp_TUNE_M

def _aly_bfp__autotune(weights, state):
  state['choice'] = {}
  dev = weights['o'].device
  flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
  sink = torch.empty(1024, dtype=torch.float32, device=dev)
  g = torch.Generator(device=dev)
  g.manual_seed(4321)
  reps = 24
  for m in _aly_bfp_TUNE_M:
    for layer, w in weights.items():
      n = 1024 if layer == 'unpooler' and m <= 8 else w.shape[0]
      k = w.shape[1]
      cands = _aly_bfp__candidates(layer, m, state)
      if len(cands) < 2:
        continue
      x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
      graphs = []
      for ch in cands:
        _aly_bfp__run(ch, x, layer, m, n, k, state)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
          _aly_bfp__run(ch, x, layer, m, n, k, state)
        graphs.append(gr)
      evs = []
      for r in range(reps):
        order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
        for i in order:
          torch.sum(flush, dim=0, out=sink)
          e0 = torch.cuda.Event(enable_timing=True)
          e1 = torch.cuda.Event(enable_timing=True)
          e0.record()
          graphs[i].replay()
          e1.record()
          evs.append((i, e0, e1))
      torch.cuda.synchronize()
      per = [[] for _ in cands]
      for i, e0, e1 in evs:
        per[i].append(e0.elapsed_time(e1))
      med = [sorted(v)[len(v) // 2] for v in per]
      best = min(range(len(cands)), key=lambda i: med[i])
      state['choice'][layer, m] = cands[best]
      state.setdefault('tune_log', []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
      del graphs
  del flush
  torch.cuda.synchronize()

def _aly_bfp__nearby_choice(layer, m, state):
  tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
  if not tm:
    return None
  ch = state.get('choice', {}).get((layer, tm))
  if ch is None:
    return None
  if ch[0] == 'gq' and (layer, _aly_bfp__gq_bn(m)) not in _aly_bfp_GQ_CONFIGS:
    return None
  return ch

def _aly_bfp_kernel_fn(data, state):
  x = data['x']
  cfg = data['config']
  layer, m, n, k = cfg['layer'], cfg['m'], cfg['n'], cfg['k']
  choice = state.get('choice', {}).get((layer, m)) or _aly_bfp__nearby_choice(layer, m, state) or _aly_bfp__static_choice(layer, m, state)
  out = _aly_bfp__run(choice, x, layer, m, n, k, state)
  return out

# ---- set 2 glue, tuner, attention launch (T 1, 128, 256), base prepare / kernel_fn / after_attention
def _aly__bfp_prepare(weights, st):
  st['bfp'] = None
  try:
    w5 = {k: weights[k].contiguous() for k in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router')}
    st['bfp'] = _aly_bfp_prepare(w5)
  except Exception as ex:
    print('bfp disabled:', repr(ex)[:160], flush=True)
_aly__BFP_LAYER = _BFP_LAYER
_aly_BFP_PDL_N = BFP_PDL_N
BFP_HOIST_T1 = 512

def _aly__bfp_pdl(T):
  global _aly_bfp_SK2_PDL
  _aly_bfp_SK2_PDL = _aly_BFP_PDL_N | (BFP_HOIST_T1 if T == 1 else 0) if _aly__pdl(T) else 0

def _aly__bfp_gemm(st, name, x, m, n, k):
  _aly__bfp_pdl(m)
  return _aly_bfp_kernel_fn({'x': x, 'config': {'layer': _aly__BFP_LAYER[name], 'm': m, 'n': n, 'k': k}}, st['bfp'])
_aly__MA_MMAX = _MA_MMAX
_aly__MA_EMAX = _aly__MA_MMAX * 8
_aly_WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_aly_WGS_XROWS = _aly__MA_EMAX + 8 * (32 + _aly__MA_EMAX // 32 + 8)

def _aly__ma_make_scratch(dev):
  return [torch.zeros(8 + 1024 + _aly__MA_EMAX, dtype=torch.int32, device=dev), torch.zeros(_aly__MA_EMAX + _aly__MA_EMAX * 4096 + _aly_WGS_FIXF, dtype=torch.float32, device=dev), torch.zeros((_aly__MA_EMAX + 2 * _aly_WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
_aly_SCRATCH_GUARD = 1 << 16
_aly_SCRATCH_SENTINEL = SCRATCH_SENTINEL

def _aly__ma_prepare(weights, st):
  dev = weights['w13'].device
  I = H = 4096
  rb = torch.arange(I // 8, device=dev)
  g = torch.arange(8, device=dev)
  rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
  rowsB = torch.arange(H, device=dev)
  wA, sA, wB, sB = [], [], [], []
  for e in range(32):
    wA.append(_aly__pack_codes(weights['w13'][e].view(torch.uint8), rowsA))
    sA.append(_aly__pack_scales(weights['w13_sf'][e], rowsA))
    wB.append(_aly__pack_codes(weights['w2'][e].view(torch.uint8), rowsB))
    sB.append(_aly__pack_scales(weights['w2_sf'][e], rowsB))
  lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0 ** 64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 65535
  lut = (lut | lut << 16).to(torch.int32)
  st['ma_w'] = [torch.cat(wA), torch.cat(sA), weights['w13_gs'].float().contiguous(), torch.cat(wB), torch.cat(sB), weights['w2_gs'].float().contiguous(), lut.contiguous(), weights['post_expert_norm'].contiguous(), torch.cat([_aly__fat_order(x, y) for x, y in zip(wA, sA)]), torch.cat([_aly__fat_order(x, y) for x, y in zip(wB, sB)]), torch.cat([_aly__unit_order(x, y) for x, y in zip(wA, sA)]), torch.cat([_aly__unit_order(x, y) for x, y in zip(wB, sB)])]
  if '_wgs_on' in globals() and _aly__wgs_on():
    st['ma_w'].append(torch.cat([_aly__wgs_copy(weights['w13'][e].view(torch.uint8), weights['w13_sf'][e], _aly__kperm_rows(rowsA)) for e in range(32)]))
    st['ma_w'].append(torch.cat([_aly__wgs_copy(weights['w2'][e].view(torch.uint8), weights['w2_sf'][e], rowsB) for e in range(32)]))
  st['ma_scratch'] = [_aly__guarded(t) for t in _aly__ma_make_scratch(dev)]
_aly__repack_q = _repack_q
_aly__repack_s = _repack_s
_aly__gemm_splitk = _gemm_splitk
_aly__gemm_splitk_ng = _gemm_splitk_ng
_aly__normgate = _normgate

def _aly_dense_ng(x, gate, w, T, state=None):
  N, K = w.shape
  if T > 32 or (state is not None and state.get('mm_pick', {}).get((T, 'o'), False)):
    xn = torch.empty((T, K), device=x.device, dtype=torch.bfloat16)
    _aly__normgate[T,](x, gate, xn, num_warps=4, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
    return _aly_dense(xn, w, T, state, 'o')
  BN, BK = 64, 128
  BT = 16 if T <= 16 else 32
  S = 1
  P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
  grid = N // BN, S, triton.cdiv(T, BT)
  _aly__gemm_splitk_ng[grid](x, gate, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  return P, S
_aly__bucket = _bucket
_aly_BFP_MAX_T = BFP_MAX_T

def _set2_dense_base(x, w, T, state=None, name=None):
  N, K = w.shape
  pick = state.get('mm_pick', {}).get((T, name), False) if state is not None else False
  if pick == 'bfp' and T <= _aly_BFP_MAX_T and name in _aly__BFP_LAYER and state.get('bfp') is not None:
    return _aly__bfp_gemm(state, name, x, T, N, K).view(1, T, N), 1
  if pick is True or pick == 'bfp':
    out = torch.mm(x, w.t(), out_dtype=torch.float32)
    return out.view(1, T, N), 1
  if T > 32:
    out = torch.mm(x, w.t(), out_dtype=torch.float32)
    return out.view(1, T, N), 1
  BN, BK = 64, 128
  BT = 16 if T <= 16 else 32
  tiles = N // BN * triton.cdiv(T, BT)
  S = 1
  while tiles * S * 2 <= 600 and K // (S * 2) >= 2 * BK:
    S *= 2
  P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
  grid = N // BN, S, triton.cdiv(T, BT)
  _aly__gemm_splitk[grid](x, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  return P, S
_aly__qk_prep = _qk_prep
_aly__attn_split = _attn_split
_aly__attn_combine = _attn_combine
_aly__gemm_o = _gemm_o
_aly__bnd1_apply = _bnd1_apply
_aly__route_a = _route_a
_aly__route_b = _route_b
_aly__bnd2_sums = _bnd2_sums
_aly__bnd2_apply = _bnd2_apply
_aly__gate_ab = _gate_ab

@triton.jit
def _aly__boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, ROUTER_OUT, WRITE_ROUTER: tl.constexpr=False, USE_PDL: tl.constexpr=False):
  t = tl.program_id(0)
  offs = tl.arange(0, 8192)
  a1v, b1v = _aly__gate_ab(A1, offs)
  stv = tl.load(STREAM + t * 8192 + offs)
  gw = 1.0 + tl.load(G + offs).to(tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  a = tl.zeros([8192], dtype=tl.float32)
  for s in range(S):
    a += tl.load(P + (s * T + t) * 8192 + offs)
  n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-08)
  s1 = a1v * stv + b1v * n
  tl.store(S1OUT + t * 8192 + offs, s1)
  hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-05) * gw
  tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))
  if WRITE_ROUTER:
    tl.store(ROUTER_OUT + t * 8192 + offs, hh)
_aly__route = _route
_aly__route_split = _route_split
_aly__boundary2 = _boundary2
_aly__marlin_experts = _marlin_experts

def _aly__graph_time(fn, flush, reps=9):
  fn()
  torch.cuda.synchronize()
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    fn()
  ts = []
  for _ in range(reps):
    _aly__FLUSH_SINK.copy_(flush.sum())
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    g.replay()
    b.record()
    torch.cuda.synchronize()
    ts.append(a.elapsed_time(b) * 1000.0)
  ts.sort()
  return ts[len(ts) // 2]
_aly__FLUSH_SINK = None

def _aly__calib_bias(st, dev, g, log=False):
  router = st['pr'][_aly_D_EXPERT:].float()
  router = router[:_aly_N_EXPERTS] + router[_aly_N_EXPERTS:]
  gc = torch.Generator(device=dev).manual_seed(987654321)
  h = torch.randn(512, _aly_HIDDEN, generator=gc, device=dev)
  h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-05)
  sc = torch.sigmoid(h.double() @ router.double().T * _aly_ROUTER_MULT).float()
  idx = torch.arange(_aly_LOCAL_EXPERTS, device=dev).float()

  def stats(shape, delta):
    sel = sc + st['bias']
    sel[:, :_aly_LOCAL_EXPERTS] += delta * shape
    ids = sel.topk(_aly_TOP_K, dim=-1).indices
    loc = ids < _aly_LOCAL_EXPERTS
    rpt = float(loc.float().sum(-1).mean())
    counts = [torch.unique(ids[i:i + 32][loc[i:i + 32]]).numel() for i in range(0, 512, 32)]
    d32 = sum(counts) / len(counts)
    return rpt, d32
  best = None
  for width in (2.0, 3.0, 4.5, 6.0, 9.0):
    shape = torch.exp(-idx / width)
    lo, hi = 0.0, 3.0
    for _ in range(14):
      mid = 0.5 * (lo + hi)
      if stats(shape, mid)[0] < 1.6:
        lo = mid
      else:
        hi = mid
    rpt, d32 = stats(shape, hi)
    if best is None or abs(d32 - 15.7) < abs(best[3] - 15.7):
      best = shape, hi, rpt, d32
  st['bias'][:_aly_LOCAL_EXPERTS] += best[1] * best[0]
  if log:
    print(f'calib delta {best[1]:.3f} routes/token {best[2]:.2f} experts@32 {best[3]:.1f}', flush=True)

def _set2_tune_unguarded(st, log=False):
  dev = st['qkv'].device
  global _aly__FLUSH_SINK
  flush = torch.zeros(int(60000000.0), dtype=torch.float32, device=dev)
  _aly__FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
  g = torch.Generator(device=dev).manual_seed(12345)
  bias0 = st['bias'].clone()
  _aly__calib_bias(st, dev, g, log)
  st['moe_pick'] = {}
  st['gluev2'] = {}
  st['marlin_cfg'] = {}
  st['mm_pick'] = {}
  for T in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    data = {'stream': torch.randn(T, _aly_HIDDEN, generator=g, device=dev), 'local_start': torch.zeros(1, dtype=torch.int32, device=dev)}
    o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    if T <= 4:
      want = max(2, int(round(2.57 * T / 1.0)) if T == 1 else 2 * T)
      for _ in range(40):
        _o, _s, _ids = _aly__after_attention(data, st, o_in, None, T)
        if int(((_ids >= 0) & (_ids < _aly_LOCAL_EXPERTS)).sum()) >= min(want, 8 * T):
          break
        data['stream'] = torch.randn(T, _aly_HIDDEN, generator=g, device=dev)
        o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    best, bestt, bestv2 = None, 1e+30, True
    times, dfltv2 = {}, False
    msg = []
    nloc = ndis = -1
    for name, w, K in (('qkv', st['qkv'], _aly_HIDDEN), ('o', st['o'], 1024), ('pr', st['pr'], _aly_HIDDEN), ('un', st['unpool_slice'] if T <= 8 else st['unpool'], _aly_D_EXPERT)):
      xd = (torch.randn(T, K, generator=g, device=dev) * 0.1).to(torch.bfloat16)
      if st.get('bfp') is not None:
        st['mm_pick'][T, name] = 'bfp'
        try:
          if name == 'pr':
            t_bfp = _aly__graph_time(lambda: (_aly__bfp_gemm(st, 'pool', xd, T, _aly_D_EXPERT, _aly_HIDDEN), _aly__bfp_gemm(st, 'router', xd, T, _aly_N_EXPERTS, _aly_HIDDEN)), flush, reps=5)
          else:
            nn = w.shape[0]
            t_bfp = _aly__graph_time(lambda: _aly__bfp_gemm(st, name, xd, T, nn, K), flush, reps=5)
        except Exception:
          t_bfp = 1e+30
      else:
        t_bfp = 1e+30
      st['mm_pick'][T, name] = False
      try:
        t_tri = _aly__graph_time(lambda: _aly_dense(xd, w, T, st, name), flush, reps=5)
      except Exception:
        t_tri = 1e+30
      st['mm_pick'][T, name] = True
      try:
        t_mm = _aly__graph_time(lambda: _aly_dense(xd, w, T, st, name), flush, reps=5)
      except Exception:
        t_mm = 1e+30
      t_bfpf = 1e+30
      if name == 'pr' and T <= 32 and st.get('bfp') is not None and 'bfp_fused_pooler_router' in globals():
        try:
          t_bfpf = _aly__graph_time(lambda: _aly_bfp_fused_pooler_router(xd, st['bfp']), flush, reps=5)
        except Exception:
          t_bfpf = 1e+30
      opts = {False: t_tri, True: t_mm, 'bfp': t_bfp, 'bfpf': t_bfpf}
      bestp = min(opts, key=lambda p: opts[p])
      st['mm_pick'][T, name] = bestp
      if log:
        msg.append(f"{name}{ {False: 'T', True: 'M', 'bfp': 'B', 'bfpf': 'F'}[bestp]}:{opts[bestp]:.0f}")
    if st['bank'] is not None and T <= 384:
      xm = (torch.randn(T, _aly_D_EXPERT, generator=g, device=dev) * 0.1).to(torch.bfloat16)
      raw = torch.randint(0, _aly_N_EXPERTS, (T, 8), generator=g, device=dev, dtype=torch.int32)
      mids = torch.where(raw < _aly_LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
      mwt = torch.full((T, 8), 0.125, device=dev)
      bestm, bestmt = None, 1e+30
      for bs in (8, 16, 32, 48, 64):
        for atomic in (False, True):
          st['marlin_cfg'][T] = bs, atomic
          try:
            tm = _aly__graph_time(lambda: _aly__marlin_experts(xm, mwt, mids, st), flush, reps=5)
          except Exception:
            continue
          if tm < bestmt:
            bestm, bestmt = (bs, atomic), tm
      if bestm is not None:
        st['marlin_cfg'][T] = bestm
        if log:
          msg.append(f"mcfg{bestm[0]}{('a' if bestm[1] else '')}:{bestmt:.0f}")
      else:
        st['marlin_cfg'].pop(T, None)
    cands = [c for c in ('marlin', 'agent') if (c != 'marlin' or st['bank'] is not None) and (c != 'agent' or st['ma_ok'])]
    for moe in cands:
      if moe == 'marlin' and st['bank'] is None:
        continue
      if moe == 'agent' and not st['ma_ok']:
        continue
      st['moe_pick'][T] = moe
      for v2 in (False,):
        st['gluev2'][T] = v2
        try:
          t = _aly__graph_time(lambda: _aly__after_attention(data, st, o_in, None, T), flush)
        except Exception as ex:
          if log:
            msg.append(f'{moe[:3]}{(2 if v2 else 1)}:X{repr(ex)[:40]}')
          continue
        if log:
          msg.append(f'{moe[:3]}{(2 if v2 else 1)}:{t:.0f}')
          if nloc < 0:
            _o, _s, _ids = _aly__after_attention(data, st, o_in, None, T)
            loc = _ids[(_ids >= 0) & (_ids < _aly_LOCAL_EXPERTS)]
            nloc, ndis = int(loc.numel()), int(torch.unique(loc).numel())
        if t < times.get(moe, 1e+30):
          times[moe] = t
          if moe == _aly_DEFAULT_MOE:
            dfltv2 = v2
        if t < bestt:
          best, bestt, bestv2 = moe, t, v2
    if _aly_DEFAULT_MOE in times and best is not None and best != _aly_DEFAULT_MOE and times[best] > _aly_TUNE_MARGIN * times[_aly_DEFAULT_MOE]:
      best, bestv2 = _aly_DEFAULT_MOE, dfltv2
    st['moe_pick'][T] = best if best is not None else _aly_DEFAULT_MOE
    st['gluev2'][T] = bestv2
    if log:
      print(f'T{T}/{nloc}r{ndis}e ' + ' '.join(msg), flush=True)
  st['bias'].copy_(bias0)
  st['pbmax'] = 0
  if log:
    print('tune: pbmax', st['pbmax'], 'moe', st['moe_pick'], 'gluev2', st['gluev2'], flush=True)
  del flush

def _set2_prepare_base(weights):
  dev = weights['qkv_gate'].device
  router = weights['router'].float()
  hi = router.to(torch.bfloat16)
  lo = (router - hi.float()).to(torch.bfloat16)
  st = {}
  st['router_fp32'] = router.contiguous()
  st['qkv'] = weights['qkv_gate'].contiguous()
  st['o'] = weights['o'].contiguous()
  st['pr'] = torch.cat([weights['pooler'], hi, lo], 0).contiguous()
  st['unpool'] = weights['unpooler'].contiguous()
  st['unpool_slice'] = weights['unpooler'][:1024].contiguous()
  st['gate1'] = weights['attn_residual_gate'].contiguous()
  st['gate2'] = weights['ffn_residual_gate'].contiguous()
  st['g_preffn'] = weights['pre_ffn_norm'].contiguous()
  st['g_preexp'] = weights['pre_expert_norm'].contiguous()
  st['g_postexp'] = weights['post_expert_norm'].contiguous()
  st['g_postffn'] = weights['post_ffn_norm'].contiguous()
  st['g_next'] = weights['next_pre_attn_norm'].contiguous()
  st['bias'] = weights['router_bias'].float().contiguous()
  st['w13q'] = _aly__repack_q(weights['w13'].view(torch.uint8), True)
  st['w13s'] = _aly__repack_s(weights['w13_sf'].view(torch.uint8), True)
  st['gs13'] = weights['w13_gs'].float().contiguous()
  st['w2q'] = _aly__repack_q(weights['w2'].view(torch.uint8), False)
  st['w2s'] = _aly__repack_s(weights['w2_sf'].view(torch.uint8), False)
  st['gs2'] = weights['w2_gs'].float().contiguous()
  st['invf0'] = torch.zeros(32, device=dev)
  st['invf'] = (1.0 / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=dev).float() / HEAD_DIM)).contiguous()
  errs = []

  def _build(fn):
    try:
      fn()
    except Exception as ex:
      errs.append(ex)
  global _aly__MA_SFX
  _aly__MA_SFX = _aly__MA_SFX_IF_PRMT if _aly__MA_PRMT_SCALES and _aly__ma_scales_prmt_exact(weights['w13_sf'], weights['w2_sf']) else ()
  st['ma_sfx'] = tuple(_aly__MA_SFX)
  st['ma_ext'] = {}
  ths = [threading.Thread(target=_build, args=(f,)) for f in (_aly__att7, _aly__moe, _aly__moe_tiny, _aly__moe_tiny2, _aly__moe_mid, _aly_bfp__get_ext, _graft_glue_module, _graft_b2_module, _sl_cluster_module, lambda: _aly__moe(32), *[lambda m=m: _dfm_prebuild(m) for m in _DFM_PREBUILD])]
  for th in ths:
    th.start()
  for th in ths:
    th.join()
  if errs:
    raise errs[0]
  _aly__ma_prepare(weights, st)
  _aly__bfp_prepare(weights, st)
  st['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
  st['fa3'] = None
  st['bank'] = None
  st['att_ok'] = True
  st['ma_ok'] = True
  st['pbmax'] = 2
  st['moe_pick'] = {}
  try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    st['fa3'] = flash_attn_with_kvcache
    st['bank'] = None
  except Exception as ex:
    print('fallback (no sgl_kernel/sglang):', repr(ex)[:200])
  try:
    _aly__tune(st, log=_aly__TUNE_LOG)
  except Exception as ex:
    print('tune failed:', repr(ex)[:200], flush=True)
    st['pbmax'] = 2
    st['moe_pick'] = {}
    st['gluev2'] = {}
    st['marlin_cfg'] = {}
    st['mm_pick'] = {}
  for k, v in _aly_PIN_PICK.items():
    st.setdefault('mm_pick', {})[k] = v
  torch.cuda.synchronize()
  if st.get('att_ok'):
    _aly__attn_selftest(st)
  _aly__check_guards()
  return st
_aly__attn_cfg = _attn_cfg
_INV_FREQ_CACHE = {}

def _aly__inv_freq(theta, device):
  key = float(theta), str(device)
  t = _INV_FREQ_CACHE.get(key)
  if t is None:
    if theta:
      t = 1.0 / theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
    else:
      t = torch.zeros(32, device=device)
    _INV_FREQ_CACHE[key] = t.float().contiguous()
  return t

def _aly__launch7(data, dbg=None, _mod=None, pdl=None, **override):
  cfg = data['config']
  B, L = cfg['batch'], cfg['q_len']
  hq, hkv, d, P = cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size']
  qkv = data['qkv']
  device = qkv.device
  pairs = hkv // 2
  window = cfg['window']
  page_table = data['page_table']
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
  plan = _aly__plan7(B, pairs, L, window, page_table.shape[1], P, device)
  tuned = _aly__TUNED7.get((B, L, bool(window), pairs))
  if tuned and not override:
    override = tuned
  if override:
    plan = dict(plan, **override)
    if 'cs' in override and override['cs'] > 1:
      plan['flat'] = 0
      if 'ncl' not in override:
        plan['ncl'] = max(1, plan['n_splits'] // override['cs'])
      plan['n_splits'] = plan['cs'] * plan['ncl']
      if 'nc' not in override:
        plan['nc'] = max(1, min(plan['ncl'], 4))
    elif 'n_splits' in override and 'nc' not in override:
      plan['nc'] = 1 if plan['flat'] else max(1, min(plan['n_splits'], 4))
  n_splits, flat, cs, ncl, nc = plan['n_splits'], plan['flat'], plan['cs'], plan['ncl'], plan['nc']
  if flat:
    coop = int(plan.get('coop', int(_aly_OKC_FLATCOOP and L == 8 and n_splits * pairs <= 2 * _aly__num_sms7(device))))
  else:
    coop = int(plan.get('coop', 0 if cs > 1 or n_splits < 64 else int(n_splits * B * pairs <= 2 * _aly__num_sms7(device))))
  w0 = int(plan.get('w0', (_aly_OKC_W0_L1 if L == 1 else _aly_OKC_W0_L8) if flat and (coop or L == 1) else _aly_OKC_W0_PR if coop and not flat and B * pairs == 1 else 1024))
  use_pdl = _aly_OKC_PDL if pdl is None else bool(pdl)
  tma = int(plan.get('tma', 0)) | coop << 1 | min(max(w0, 0), 4095) << 2 | int(use_pdl) << 16 | int(bool(_aly_Q8HL) and L == 8 and (_aly_Q8HL != 2 or (window > 0 and B * L == 256 and _V32Q_ATT is not None))) << 17
  if flat or cs <= 1:
    cs, ncl = 0, 1
  ws_acc, ws_l, ws_cnt = _aly__workspace7(B * pairs * nc * L * 16, device)
  n_ctas = n_splits * (1 if flat else B) * pairs
  scratch, bar = _aly__cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
  scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * _aly_LOG2E
  global _V32Q_USED
  q32a = None
  qkf, _V32Q_USED = float(cfg['qk_scale_factor']), False
  if L == 8 and _V32Q_ATT is not None and qkv.data_ptr() == _V32Q_ATT.data_ptr():
    a32 = _V32Q_ATT
    if tma >> 17 & 1 and not flat and cs <= 1 and a32.dim() == 2 and a32.is_contiguous() and a32.dtype == torch.float32 and tuple(a32.shape) == (B * L, (2 * hq + 2 * hkv) * d):
      q32a, _V32Q_USED = a32, True
      qkf = qkf if V32Q_QR else 0.0
    else:
      qkv = a32.to(torch.bfloat16)
    _V32Q_STAT[0 if _V32Q_USED else 1] += 1
  (_mod or _aly__att7()).run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'], data['v_scale'], _aly__inv_freq(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P, window, 1 if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, dbg, cs, ncl, scratch, bar, tma, q32a, qkf)
  return out
_aly__supported7 = _supported7

def _aly__decode_attention7(data, state, qkv):
  cfg = data['config']
  pdl = {'pdl': _aly__pdl(cfg['batch'] * cfg['q_len'])}
  out = _aly__launch7({'config': cfg, 'qkv': qkv, 'seq_lens': data['seq_lens'], 'cache_loc': data['cache_loc'], 'k_cache': data['k_cache'], 'v_cache': data['v_cache'], 'page_table': data['page_table'], 'k_scale': data['k_scale'], 'v_scale': data['v_scale']}, **pdl)
  return out.view(cfg['batch'] * cfg['q_len'], Q_DIM)
_aly__GUARDS = []
_aly__GUARDED_IDS = set()

def _aly__guarded(t):
  nbytes = t.numel() * t.element_size()
  words = (nbytes + 3) // 4
  full = torch.full((words + _aly_SCRATCH_GUARD,), _aly_SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
  full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
  v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
  _aly__GUARDS.append((full, words))
  _aly__GUARDED_IDS.add(id(v))
  return v

def _aly__check_guards():
  torch.cuda.synchronize()
  for full, words in _aly__GUARDS:
    bad = int((full[words:] != _aly_SCRATCH_SENTINEL).sum())
    if bad:
      raise RuntimeError(f'a component kernel wrote {bad} words past a {words * 4}-byte buffer')

def _aly__attn_selftest(st):
  dev = torch.device('cuda')
  g = torch.Generator(device=dev).manual_seed(4242)
  nq = st['qkv'].shape[0]
  for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1), (0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1), (0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1), (2048, 1, 4, 3000, 64), (0, 8, 4, 3000, 64)):
    cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P, window=window, rope_theta=ROPE_THETA if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
    if not _aly__supported7(cfg):
      continue
    seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
    per = (ctx + L + P - 1) // P
    pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
    pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
    loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
    kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros_like(kc)
    qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    one = torch.ones((), dtype=torch.float32, device=dev)
    _aly__decode_attention7({'config': cfg, 'seq_lens': seq, 'cache_loc': loc, 'k_cache': kc, 'v_cache': vc, 'page_table': pt, 'k_scale': one, 'v_scale': one}, st, qkv)

def _aly__att_fits7(data, cfg):
  kc, vc = data['k_cache'], data['v_cache']
  rows = kc.numel() // max(1, cfg['num_kv_heads'] * cfg['head_dim'])
  return kc.numel() < 1 << 32 and vc.numel() < 1 << 32 and rows < 1 << 31 and data['page_table'].numel() < 1 << 31 and cfg['batch'] * cfg['q_len'] * QKV_ROWS < 1 << 31 and cfg['batch'] * (cfg['num_kv_heads'] // 2) <= 4096

def _aly__kernel_fn_fa3(data, state):
  st2 = dict(state)
  st2['att_ok'] = False
  return _aly_kernel_fn(data, st2)

def _set2_kernel_fn_base(data, state):
  cfg = data['config']
  B, L, T = cfg['batch'], cfg['q_len'], cfg['tokens']
  agent_attn = state['att_ok'] and _aly__supported7(cfg) and _aly__att_fits7(data, cfg)
  if agent_attn:
    qpick = state.get('mm_pick', {}).get((T, 'qkv'), True)
    if qpick == 'bfp' and T <= _aly_BFP_MAX_T and state.get('bfp') is not None:
      qkv = _aly__bfp_gemm(state, 'qkv', data['attn_input'], T, state['qkv'].shape[0], _aly_HIDDEN)
    elif qpick is True or qpick == 'bfp':
      qkv = torch.mm(data['attn_input'], state['qkv'].t(), out_dtype=torch.float32).to(torch.bfloat16)
    else:
      Pq, Sq = _aly_dense(data['attn_input'], state['qkv'], T)
      qkv = Pq[0] if Sq == 1 else Pq.sum(0)
      qkv = qkv.to(torch.bfloat16)
    try:
      o_in = _aly__decode_attention7(data, state, qkv)
    except RuntimeError:
      return _aly__kernel_fn_fa3(data, state)
    return _aly__after_attention(data, state, o_in, None, T)
  dev = data['attn_input'].device
  x = data['attn_input']
  sliding = cfg['window'] > 0
  use_fa3 = state['fa3'] is not None
  P, S = _aly_dense(x, state['qkv'], T)
  q = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
  q8 = torch.empty((T, Q_DIM), device=dev, dtype=torch.uint8)
  gate = torch.empty((T, 1024), device=dev, dtype=torch.float32)
  kc = data['k_cache'].view(torch.uint8)
  vc = data['v_cache'].view(torch.uint8)
  _aly__qk_prep[T,](P, S, T, data['positions'], data['cache_loc'], state['invf'], kc, vc, data['k_scale'], data['v_scale'], q, q8, gate, cfg['qk_scale_factor'], ROPE=bool(cfg['rope_theta']), num_warps=4, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  if use_fa3:
    descale = {}
    if cfg['kv_scale'] != 1.0:
      descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(B, 2), v_descale=data['v_scale'].reshape(1, 1).expand(B, 2))
    window = cfg['window']
    out = state['fa3'](q=q8.view(torch.float8_e4m3fn).view(T, 16, 64), k_cache=data['k_cache'], v_cache=data['v_cache'], page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=L, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
    if isinstance(out, tuple):
      out = out[0]
    o_in = out.reshape(T, 1024)
  else:
    BM, NS = _aly__attn_cfg(B, L, sliding)
    acc = torch.empty((B * 2 * NS * BM, 64), device=dev, dtype=torch.float32)
    ml = torch.empty((B * 2 * NS * BM, 2), device=dev, dtype=torch.float32)
    pt = data['page_table']
    _aly__attn_split[B, NS](q, kc, vc, pt, data['seq_lens'], data['k_scale'], acc, ml, pt.stride(0), cfg['page_size'], cfg['window'], cfg['sm_scale'], L=L, NSPLIT=NS, BM=BM, BN=64, SLIDING=sliding, num_warps=4, num_stages=3)
    o_in = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
    _aly__attn_combine[T, 16](acc, ml, gate, data['v_scale'], o_in, L=L, NSPLIT=NS, BM=BM, SB=min(64, triton.next_power_of_2(NS)), NORMGATE=False, num_warps=4)
  return _aly__after_attention(data, state, o_in, gate, T)

def _pick_expert_backend(pick, marlin_available, agent_available):
  if pick == 'marlin' and not marlin_available:
    pick = 'agent'
  if pick != 'marlin' and not agent_available:
    pick = 'marlin'
  if pick == 'marlin' and not marlin_available:
    pick = 'agent'
  return pick

def _set2_after_attention_base(data, state, o_in, gate, T):
  dev = o_in.device
  f32 = dict(device=dev, dtype=torch.float32)
  gv = state.get('gluev2', {})
  v2 = gv.get(T, gv.get(_aly__bucket(T), False))
  s1 = torch.empty((T, _aly_HIDDEN), **f32)
  h = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  hr = torch.empty((T, _aly_HIDDEN), **f32) if T <= 8 else None
  if v2:
    a_out = torch.empty((T, _aly_HIDDEN), **f32)
    sums = torch.zeros((T, 4), **f32)
    BN, BT, BK = (64, 16 if T <= 16 else 32, 128)
    _aly__gemm_o[_aly_HIDDEN // BN, triton.cdiv(T, BT)](o_in, gate, state['o'], a_out, sums, data['stream'], state['gate1'], state['gate1'], T, _aly_HIDDEN, K=1024, BN=BN, BT=BT, BK=BK, NORMGATE=gate is not None, num_warps=4, num_stages=3)
    BC1 = 2048
    _aly__bnd1_apply[T, _aly_HIDDEN // BC1](a_out, sums, data['stream'], state['gate1'], state['gate1'], state['g_preffn'], s1, h, N=_aly_HIDDEN, BC=BC1, num_warps=8)
  else:
    if gate is None:
      P, S = _aly_dense(o_in, state['o'], T, state, 'o')
    else:
      P, S = _aly_dense_ng(o_in, gate, state['o'], T, state)
    _aly__boundary1[T,](P, S, T, data['stream'], state['gate1'], state['gate1'], state['g_preffn'], s1, h, hr, WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  if T <= 8 and v2:
    _router_input_norm[T,](s1, state['g_preffn'], hr, num_warps=8)
  mmp = state.get('mm_pick', {})
  ppick = mmp.get((T, 'pr'), mmp.get((_aly__bucket(T), 'pr'), False))
  P, S = _pool_router_fp32(h, hr, T, state, ppick)
  ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  wts = torch.empty((T, 8), **f32)
  moe = _pick_expert_backend(state['moe_pick'].get(T, state['moe_pick'].get(_aly__bucket(T), 'agent')), marlin_available=state['bank'] is not None, agent_available=state['ma_ok'])
  use_marlin = moe == 'marlin'
  use_ma = moe == 'agent'
  if not (use_marlin or use_ma):
    raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
  xm = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
  if S == -1:
    pooled, logits = P
    _aly__route_split[T,](pooled, logits, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  elif v2:
    pool = torch.empty((T, _aly_D_EXPERT), **f32)
    psum = torch.zeros((T,), **f32)
    BCR = 1024
    _aly__route_a[T, _aly_D_EXPERT // BCR](P, S, T, state['bias'], ids, wts, data['local_start'], lids, pool, psum, BC=BCR, num_warps=8)
    _aly__route_b[T, _aly_D_EXPERT // BCR](pool, psum, state['g_preexp'], xm, BC=BCR, PERMUTED=not (use_marlin or use_ma), num_warps=8)
  else:
    _aly__route[T,](P, S, T, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  if use_ma:
    m = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
    ext = _aly__moe(T, state)
    ext.okc_set_pdl(1 if _aly__pdl(T) else 0)
    for m0 in range(0, T, _aly__MA_MMAX):
      m1 = min(T, m0 + _aly__MA_MMAX)
      ext.okc_run(state['ma_w'], state['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state['nsm'])
  elif use_marlin:
    m = _aly__marlin_experts(xm, wts, lids, state)
  wu = state['unpool_slice'] if T <= 8 else state['unpool']
  P, S = _aly_dense(m, wu, T, state, 'un')
  nu = wu.shape[0]
  s2 = torch.empty((T, _aly_HIDDEN), **f32)
  out = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  if v2:
    fbuf = torch.zeros((T, _aly_HIDDEN), **f32)
    sums2 = torch.zeros((T, 4), **f32)
    BC2 = 1024
    _aly__bnd2_sums[T, _aly_HIDDEN // BC2](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], fbuf, sums2, BC=BC2, num_warps=8)
    _aly__bnd2_apply[T, _aly_HIDDEN // BC2](fbuf, sums2, s1, state['gate2'], state['gate2'], state['g_next'], s2, out, N=_aly_HIDDEN, BC=BC2, num_warps=8)
  else:
    _aly__boundary2[T,](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], state['g_next'], s2, out, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  return out, s2, ids
# ---- graft: T 128/256 boundary kernels (tvm_ffi glue b1 / b2c / b2s) and pinned cuBLASLt projection plans
import ctypes as _C
import hashlib as _hashlib
from functools import lru_cache as _lru_cache
from triton.language.extra.cuda import gdc_wait as _gdc_wait, gdc_launch_dependents as _gdc_launch
from triton.experimental import gluon as _glx
from triton.experimental.gluon import language as _gl
_GRAFT_GLUE_T = 128, 256
_GRAFT_LT_T = 128, 256
_GRAFT_ROUTE_EARLY = False
_GLUE_SHARED_1 = r"""__device__ __forceinline__ float ga(float x, float y) {
  float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gm(float x, float y) {
  float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gf(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float gb(float x) {
  BF z = __float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x, float eps) {
  float z = gf(x, 0.0001220703125f, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
"""
_GLUE_TEMPLATE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
namespace cg = cooperative_groups;
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;
struct GlueArgs {
  const BF *branch, *post, *pre;
  const float *part, *stream, *alpha, *beta;
  BF *out;
  float *next, *router;
  int rows;
$S   const float* alpha2;
$S   float* tail;
};
""" + _GLUE_SHARED_1 + r"""template<int V> __device__ __forceinline__ void glf(const float* p, float* x) {
  if constexpr (V == 4) {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
      :"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
      :"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
  }
}
template<int V> __device__ __forceinline__ void glb(const BF* p, float* x) {
  unsigned u[V/2];
  if constexpr (V == 4) {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.b32 %0,[%1];":"=r"(u[0]):"l"(p):"memory");
  }
  #pragma unroll
  for (int j=0;j<V/2;j++) {
    x[2*j]=__uint_as_float(u[j]<<16);
    x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
  }
}
template<int V> __device__ __forceinline__ void gsf(float* p, const float* x) {
  if constexpr (V == 4) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
      ::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
  } else {
    asm volatile("st.global.v2.f32 [%0],{%1,%2};"
      ::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
  }
}
template<int V> __device__ __forceinline__ void gsb(BF* p, const float* x) {
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++) {
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
  }
  if constexpr(V==4) {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
  } else {
    asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u[0]):"memory");
  }
}
template<int N> __device__ __forceinline__ float local_squares(const float (&x)[N]) {
  float q[N/2];
  #pragma unroll
  for(int j=0;j<N/2;j++) q[j]=gf(x[2*j],x[2*j],gm(x[2*j+1],x[2*j+1]));
  #pragma unroll
  for(int width=N/2;width>1;width/=2) {
    #pragma unroll
    for(int j=0;j<width/2;j++) q[j]=ga(q[2*j],q[2*j+1]);
  }
  return q[0];
}
__device__ __forceinline__ float butterfly(float x, int first) {
  #pragma unroll
  for(int d=first;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares(const float (&x)[N], float* sm,
                                                cg::cluster_group cluster, int rank) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sum=butterfly(local_squares(x),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* p=cluster.map_shared_rank(sm,dst);
      p[rank*warps_per_cta+warp]=sum;
    }
  }
  cluster.sync();
  float all=sm[lane&(NW-1)];
  return butterfly(all,NW/2);
}
${S
template<int NW,int N>
__device__ __forceinline__ float cluster_squares_pair(const float (&x)[N], const float (&y)[N],
    float* sm, float* smy, cg::cluster_group cluster, int rank, float& tail) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sx=butterfly(local_squares(x),16);
  float sy=butterfly(local_squares(y),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* px=cluster.map_shared_rank(sm,dst);
      volatile float* py=cluster.map_shared_rank(smy,dst);
      px[rank*warps_per_cta+warp]=sx;
      py[rank*warps_per_cta+warp]=sy;
    }
  }
  cluster.sync();
  tail=butterfly(smy[lane&(NW-1)],NW/2);
  return butterfly(sm[lane&(NW-1)],NW/2);
}
$}
template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
__global__ __launch_bounds__(128) void glue_cluster_boundary(GlueArgs a) {
  constexpr int logical_threads=NW*32;
  constexpr int per_cta=logical_threads/8;
  constexpr int N=8192/logical_threads;
  constexpr int repeats=N/V;
  cg::cluster_group cluster=cg::this_cluster();
  int rank=cluster.block_rank(), tid=threadIdx.x;
  int logical=rank*per_cta+(tid%per_cta);
  int row=blockIdx.x/8;
  bool active=tid<per_cta;
$G   float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N];
$G   __shared__ float partials[2][NW];
$S   float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N];
$S   __shared__ float partials[3][NW];
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    glf<V>(a.stream+row*8192+col,s+r*V);
    glf<V>(a.alpha+col,alpha+r*V);
    glf<V>(a.beta+col,beta+r*V);
$S     glf<V>(a.alpha2+col,a2+r*V);
    glb<V>(a.pre+col,pre+r*V);
    if constexpr(POST) glb<V>(a.post+col,post+r*V);
    if constexpr(SLICED) {
      if(col>=1024) {
        #pragma unroll
        for(int j=0;j<V;j++) {
          int k=r*V+j;
          ns[k]=gf(alpha[k],s[k],gm(beta[k],gm(0.f,post[k])));
        }
$G         if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
      }
    }
  }
  cluster.sync();
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if constexpr(SLICED) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=0.f;
      if(col<1024) {
        #pragma unroll
        for(int sk=0;sk<8;sk++) {
          float part[V];glf<V>(a.part+(sk*a.rows+row)*1024+col,part);
          #pragma unroll
          for(int j=0;j<V;j++) b[r*V+j]=ga(b[r*V+j],part[j]);
        }
      }
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(b[r*V+j]);
    } else {
      glb<V>(a.branch+row*8192+col,b+r*V);
    }
    if constexpr(POST) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(gm(b[r*V+j],post[r*V+j]));
    }
  }
  float r1=gr(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if(!SLICED || col<1024) {
      #pragma unroll
      for(int j=0;j<V;j++) {
        int k=r*V+j;
        float bn=gb(gm(b[k],r1));
        if(SLICED || (PRELOADED_BASE && col<4096))
          ns[k]=gf(alpha[k],s[k],gm(beta[k],bn));
        else
          ns[k]=gf(beta[k],bn,gm(alpha[k],s[k]));
      }
$G       if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
    }
  }
$G   float r2=gr(cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
${S
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    #pragma unroll
    for(int j=0;j<V;j++) {
      int k=r*V+j;
      carry[k]=gm(a2[k],ns[k]);
      masked[k]=(col+j>=1024) ? carry[k] : 0.f;
    }
  }
  float tail;
  float r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);
  if(rank==0 && tid==0) a.tail[row]=tail;
$}
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    float h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=gm(gm(ns[r*V+j],r2),pre[r*V+j]);
    if(active) {
      gsb<V>(a.out+row*8192+col,h);
$S       gsf<V>(a.next+row*8192+col,carry+r*V);
      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);
    }
  }
}
template<typename F> void glue_launch(GlueArgs a,F fn,cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim={8,1,1};
  attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=2;
  auto e=cudaLaunchKernelEx(&cfg,fn,a);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
$G void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV router,bool write_router) {
$S void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
$G              (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0)};
$S              (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0),(const float*)alpha2.data_ptr(),(float*)tail.data_ptr()};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("graft b1: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(write_router) {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,true,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,true,false>,s);
  } else {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,false,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,false,false>,s);
  }
}
${G
void b2c(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0)};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("graft b2c: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,true,false,false,true>,s);
  else glue_launch(a,glue_cluster_boundary<4,32,true,false,false,false>,s);
}
$}
"""
_GRAFT_GLUE_CUDA = _variant(_GLUE_TEMPLATE, 'G')
_GRAFT_B2_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;
""" + _GLUE_SHARED_1 + r"""__device__ __forceinline__ void lf2(const float* p, float* x) {
  float2 v = *reinterpret_cast<const float2*>(p); x[0]=v.x; x[1]=v.y;
}
__device__ __forceinline__ void lb2(const BF* p, float* x) {
  unsigned u = *reinterpret_cast<const unsigned*>(p);
  x[0]=__uint_as_float(u<<16); x[1]=__uint_as_float(u&0xffff0000u);
}
__device__ __forceinline__ void glf2(const float* p, float* x) {
  asm volatile("ld.global.v2.f32 {%0,%1},[%2];":"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
}
__device__ __forceinline__ void gsf2(float* p, const float* x) {
  asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
}
__device__ __forceinline__ void gsb2(BF* p, const float* x) {
  unsigned u;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u):"f"(x[1]),"f"(x[0]));
  asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u):"memory");
}
__device__ __forceinline__ float pair_sq(float x0, float x1) { return gf(x0,x0,gm(x1,x1)); }
__device__ __forceinline__ float butterfly(float x) {
  #pragma unroll
  for(int d=16;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int P,bool SBF>
__global__ __launch_bounds__(P) void b2_single(const float* part, const float* stream, const BF* post,
    const BF* pre, const float* alpha, const float* beta, BF* out, float* next, int rows) {
  constexpr int J=1024/P, JL=512/P, WP=P/32;
  const int t=threadIdx.x, lane=t&31, w=t>>5, row=blockIdx.x;
  __shared__ float sm1[32], sm2[32];
  const float* srow=stream+(size_t)row*8192;
  float* nrow=next+(size_t)row*8192;
  float ns[J][8], pr[J][8];
  float s0[JL][2], al[JL][2], be[JL][2], po[JL][2];
  float q1[JL], q23[JL];
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      const int col=2*L+2048*r;
      lb2(pre+col,pr[j]+2*r);
      if(j<JL && r==0) {
        lf2(srow+col,s0[j]); lf2(alpha+col,al[j]); lf2(beta+col,be[j]); lb2(post+col,po[j]);
      } else {
        float s[2],a[2],b[2],p[2];
        lf2(srow+col,s); lf2(alpha+col,a); lf2(beta+col,b); lb2(post+col,p);
        #pragma unroll
        for(int k=0;k<2;k++) ns[j][2*r+k]=gf(a[k],s[k],gm(b[k],gm(0.f,p[k])));
      }
    }
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) if(!(j<JL && r==0)) gsf2(nrow+2*L+2048*r,ns[j]+2*r);
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    if(j<JL) {
      q1[j]=pair_sq(ns[j][2],ns[j][3]);
      q23[j]=ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7]));
    } else {
      float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),pair_sq(ns[j][2],ns[j][3])),
                 ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7])));
      v=butterfly(v);
      if(lane==0) { sm2[w+WP*j]=v; sm1[w+WP*j]=0.f; }
    }
  }
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  float b[JL][2];
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
    if constexpr(SBF) {
      unsigned u;
      asm volatile("ld.global.b32 %0,[%1];":"=r"(u):"l"(reinterpret_cast<const BF*>(part)+(size_t)row*1024+col):"memory");
      b[j][0]=gb(gm(__uint_as_float(u<<16),po[j][0]));
      b[j][1]=gb(gm(__uint_as_float(u&0xffff0000u),po[j][1]));
    } else {
    float pp[8][2];
    #pragma unroll
    for(int sk=0;sk<8;sk++) glf2(part+((size_t)(sk*rows+row))*1024+col,pp[sk]);
    #pragma unroll
    for(int k=0;k<2;k++) {
      float x=0.f;
      #pragma unroll
      for(int sk=0;sk<8;sk++) x=ga(x,pp[sk][k]);
      x=gb(x);
      b[j][k]=gb(gm(x,po[j][k]));
    }
    }
    const float z=pair_sq(0.f,0.f);
    float v=ga(ga(pair_sq(b[j][0],b[j][1]),z),ga(z,z));
    v=butterfly(v);
    if(lane==0) sm1[w+WP*j]=v;
  }
  __syncthreads();
  const float r1=gr(butterfly(sm1[lane]),1.e-8f);
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
    #pragma unroll
    for(int k=0;k<2;k++) {
      float bn=gb(gm(b[j][k],r1));
      ns[j][k]=gf(al[j][k],s0[j][k],gm(be[j][k],bn));
    }
    gsf2(nrow+col,ns[j]);
    float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),q1[j]),q23[j]);
    v=butterfly(v);
    if(lane==0) sm2[w+WP*j]=v;
  }
  __syncthreads();
  const float r2=gr(butterfly(sm2[lane]),1.e-5f);
  BF* orow=out+(size_t)row*8192;
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      float h[2];
      #pragma unroll
      for(int k=0;k<2;k++) h[k]=gm(gm(ns[j][2*r+k],r2),pr[j][2*r+k]);
      gsb2(orow+2*L+2048*r,h);
    }
  }
}
void b2s(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
  int rows=(int)stream.size(0);
  if(stream.size(1)!=8192 || branch.size(0)!=rows || branch.size(1)!=1024) throw std::runtime_error("graft b2s: shape");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(rows);cfg.blockDim=dim3(512);cfg.stream=s;
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=1;
  auto e=cudaLaunchKernelEx(&cfg,b2_single<512,true>,(const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
      (const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
      (BF*)out.data_ptr(),(float*)next.data_ptr(),rows);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
"""

@_lru_cache(None)
def _graft_glue_module():
  from tvm_ffi.cpp import load_inline as _tvm_load_inline
  return _tvm_load_inline(name='graft_glue_' + _hashlib.md5(_GRAFT_GLUE_CUDA.encode()).hexdigest()[:12], cuda_sources=_GRAFT_GLUE_CUDA, functions=['b1', 'b2c'], extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])

@_lru_cache(None)
def _graft_b2_module():
  from tvm_ffi.cpp import load_inline as _tvm_load_inline
  return _tvm_load_inline(name='graft_b2_' + _hashlib.md5(_GRAFT_B2_CUDA.encode()).hexdigest()[:12], cuda_sources=_GRAFT_B2_CUDA, functions=['b2s'], extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])

@_glx.jit
def _graft_row_boundary(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream, H: _gl.constexpr, F: _gl.constexpr, POST: _gl.constexpr, V: _gl.constexpr, NW: _gl.constexpr, GATE_IDENT: _gl.constexpr=True):
  _gdc_wait()
  _gdc_launch()
  row = _gl.program_id(0)
  c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
  b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)
  if POST:
    w = (1.0 + _gl.load(PostW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
    b = (b * w).to(_gl.bfloat16).to(_gl.float32)
  r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1e-08)
  b = (b * r).to(_gl.bfloat16).to(_gl.float32)
  gw = _gl.load(Alpha + c).to(_gl.float32) / 0.3
  beta = 1.0 / (1.0 + _gl.exp(-gw))
  if GATE_IDENT:
    a = _gl.sqrt(_gl.maximum(1.0 - beta * beta, 0.001))
  else:
    a = _gl.sqrt(_gl.maximum(1.0 / (1.0 + _gl.exp(gw)) * (1.0 + beta), 0.001))
  s = _gl.load(Stream + row * H + c)
  ns = a * s + beta * b
  _gl.store(NewStream + row * H + c, ns)
  r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1e-05)
  w = (1.0 + _gl.load(PreW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
  h = ns * r * w
  _gl.store(Out + row * H + c, h)

@_glx.jit
def _graft_row_boundary_pre(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream, H: _gl.constexpr, F: _gl.constexpr, POST: _gl.constexpr, V: _gl.constexpr, NW: _gl.constexpr):
  row = _gl.program_id(0)
  c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
  pw = (1.0 + _gl.load(PreW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
  gw = _gl.load(Alpha + c).to(_gl.float32) / 0.3
  beta = 1.0 / (1.0 + _gl.exp(-gw))
  a = _gl.sqrt(_gl.maximum(1.0 / (1.0 + _gl.exp(gw)) * (1.0 + beta), 0.001))
  if POST:
    post_w = (1.0 + _gl.load(PostW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
  _gdc_wait()
  _gdc_launch()
  b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)
  if POST:
    b = (b * post_w).to(_gl.bfloat16).to(_gl.float32)
  r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1e-08)
  b = (b * r).to(_gl.bfloat16).to(_gl.float32)
  s = _gl.load(Stream + row * H + c)
  ns = a * s + beta * b
  _gl.store(NewStream + row * H + c, ns)
  r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1e-05)
  h = ns * r * pw
  _gl.store(Out + row * H + c, h)

# CHOSEN: not read (the near-tie mask it fed is deleted); a pointer argument, kept so the kernel is unchanged
@triton.jit
def _graft_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, PACKED: tl.constexpr, CHOSEN=None):
  t = tl.program_id(0)
  kind = tl.program_id(1)
  if EARLY:
    _gdc_launch()
  _gdc_wait()
  if not EARLY:
    _gdc_launch()
  if kind == 0:
    c = tl.arange(0, 4096)
    if SPLIT:
      pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
    else:
      pooled = tl.load(ALL + t * 4608 + c)
    gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
    x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05) * gpre
    tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))
  else:
    e = tl.arange(0, 256)
    if SPLIT:
      logit = tl.load(LOGITS + t * 256 + e)
    else:
      logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
    sc = tl.sigmoid(logit * 0.1767766952966369)
    sel = sc + tl.load(BIAS + e)
    k8 = tl.arange(0, 8)
    if PACKED != 0:
      bits = sel.to(tl.uint32, bitcast=True)
      ordered = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648).to(tl.uint32)
      packed = ordered.to(tl.uint64) << 32 | (255 - e).to(tl.uint64)
      if PACKED == 1:
        picked = tl.topk(packed, 8)
      else:
        sorted_values = tl.sort(packed, descending=True)
        picked = tl.gather(sorted_values, k8, 0)
      ids = (255 - (picked & 255)).to(tl.int32)
      wv = tl.gather(sc, ids, 0)
    else:
      ids = tl.zeros([8], dtype=tl.int32)
      wv = tl.zeros([8], dtype=tl.float32)
      for k in tl.static_range(8):
        idx = tl.argmax(sel, 0)
        val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
        ids = tl.where(k8 == k, idx, ids)
        wv = tl.where(k8 == k, val, wv)
        sel = tl.where(e == idx, float('-inf'), sel)
    wv = wv / (tl.sum(wv, 0) + 1e-15)
    tl.store(IDS + t * 8 + k8, ids)
    lid = (ids - tl.load(LS) + 256) % 256
    tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
    tl.store(WTS + t * 8 + k8, wv)
_GP, _GI, _GSZ = _C.c_void_p, _C.c_int, _C.c_size_t

class _GraftAlgo(_C.Structure):
  _fields_ = [('data', _C.c_uint64 * 8)]

class _GraftHeur(_C.Structure):
  _fields_ = [('algo', _GraftAlgo), ('workspaceSize', _C.c_size_t), ('state', _C.c_int), ('wavesCount', _C.c_float), ('reserved', _C.c_int * 4)]

class _GraftLt:

  def __init__(self, transpose_a):
    self.lib = _C.CDLL('libcublasLt.so.13')
    sigs = {'cublasLtCreate': [_C.POINTER(_GP)], 'cublasLtMatmulDescCreate': [_C.POINTER(_GP), _GI, _GI], 'cublasLtMatmulDescSetAttribute': [_GP, _GI, _GP, _GSZ], 'cublasLtMatrixLayoutSetAttribute': [_GP, _GI, _GP, _GSZ], 'cublasLtMatrixLayoutCreate': [_C.POINTER(_GP), _GI, _C.c_uint64, _C.c_uint64, _C.c_int64], 'cublasLtMatmul': [_GP] * 12 + [_C.POINTER(_GraftAlgo), _GP, _GSZ, _GP], 'cublasLtMatmulAlgoInit': [_GP, _GI, _GI, _GI, _GI, _GI, _GI, _GI, _C.POINTER(_GraftAlgo)], 'cublasLtMatmulAlgoConfigSetAttribute': [_C.POINTER(_GraftAlgo), _GI, _GP, _GSZ], 'cublasLtMatmulAlgoCheck': [_GP, _GP, _GP, _GP, _GP, _GP, _C.POINTER(_GraftAlgo), _C.POINTER(_GraftHeur)]}
    for name, types_ in sigs.items():
      fn = getattr(self.lib, name)
      fn.argtypes, fn.restype = types_, _GI
    self.handle = _GP()
    self.call('cublasLtCreate', _C.byref(self.handle))
    self.desc = _GP()
    self.call('cublasLtMatmulDescCreate', _C.byref(self.desc), 68, 0)
    op = _GI(1 if transpose_a else 0)
    self.call('cublasLtMatmulDescSetAttribute', self.desc, 3, _C.byref(op), _C.sizeof(op))
    self.workspace = torch.empty(64 << 20, device='cuda', dtype=torch.uint8)
    self.alpha, self.beta = _C.c_float(1), _C.c_float(0)

  def call(self, name, *args):
    code = getattr(self.lib, name)(*args)
    if code:
      raise RuntimeError(f'{name} status {code}')

  def __deepcopy__(self, memo):
    import copy
    result = type(self).__new__(type(self))
    memo[id(self)] = result
    result.lib, result.handle, result.desc = self.lib, self.handle, self.desc
    result.alpha, result.beta = self.alpha, self.beta
    result.workspace = copy.deepcopy(self.workspace, memo)
    return result

class _GraftPlan(dict):

  def __deepcopy__(self, memo):
    import copy
    result = type(self)()
    memo[id(self)] = result
    for key, value in self.items():
      result[key] = value if key == 'layouts' else copy.deepcopy(value, memo)
    return result

def _graft_layouts(lt, m, n, k, mode, batch, fp32):
  wa = (k, n // batch, k, k * n // batch) if mode == 'tn' else (n // batch, k, n, n // batch)
  result = []
  for index, (rows, cols, ld, stride) in enumerate((wa, (k, m, k, 0), (n // batch, m, n, n // batch))):
    desc = _GP()
    lt.call('cublasLtMatrixLayoutCreate', _C.byref(desc), 0 if fp32 and index == 2 else 14, rows, cols, ld)
    count, offset = _GI(batch), _C.c_int64(stride)
    lt.call('cublasLtMatrixLayoutSetAttribute', desc, 5, _C.byref(count), _C.sizeof(count))
    lt.call('cublasLtMatrixLayoutSetAttribute', desc, 6, _C.byref(offset), _C.sizeof(offset))
    result.append(desc)
  return result
_GRAFT_LT_PICKS = {('pr', 256): ('tn', 2, True, [785979015234, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292057776128, 0]), ('pr', 128): ('tn', 1, True, [575525617730, 4294967331, 0, 1970324836974598, 558779540176897, 60129542158, 292057776128, 0]), ('o', 256): ('nn', 2, False, [85899345986, 4294967331, 0, 1407374883553286, 558779540176897, 60129542158, 292058693646, 0]), ('un', 256): ('nn', 2, False, [85899345986, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646, 0]), ('un', 128): ('nn', 2, False, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0]), ('qkv', 128): ('tn', 16, False, [395136991298, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158, 292058693646, 0]), ('o', 128): ('nn', 8, False, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0])}
_GRAFT_QKV256 = {'id': 66, 'tile': 124, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 0, 'cluster': 2}
_GRAFT_QKV256_ATTRS = ('tile', 1, _C.c_uint32), ('splitk', 2, _C.c_int32), ('red', 3, _C.c_uint32), ('swz', 4, _C.c_uint32), ('custom', 5, _C.c_uint32), ('stages', 6, _C.c_uint32), ('cluster', 8, _C.c_uint16)

def _graft_lt_plan(st):
  lt_tn, lt_nn = _GraftLt(True), _GraftLt(False)
  plans, status = {}, {}
  src = {'pr': st['pr'], 'o': st['o'], 'un': st['unpool'], 'qkv': st['qkv']}
  for (name, m), (mode, batch, fp32, words) in _GRAFT_LT_PICKS.items():
    if m not in _GRAFT_LT_T:
      continue
    lt = lt_tn if mode == 'tn' else lt_nn
    if mode == 'tn':
      weight = src[name]
      n, k = weight.shape
    else:
      key = 'graft_t_' + name
      if key not in st:
        st[key] = src[name].t().contiguous()
      weight = st[key]
      k, n = weight.shape
    assert weight.is_contiguous() and weight.data_ptr() % 128 == 0, (name, weight.data_ptr() % 128)
    assert lt.workspace.data_ptr() % 256 == 0 and n % batch == 0 and n // batch * 2 % 16 == 0
    layouts = _graft_layouts(lt, m, n, k, mode, batch, fp32)
    algo = _GraftAlgo((_C.c_uint64 * 8)(*words))
    heur = _GraftHeur()
    code = lt.lib.cublasLtMatmulAlgoCheck(lt.handle, lt.desc, *layouts, layouts[2], _C.byref(algo), _C.byref(heur))
    status[name, m] = code, heur.workspaceSize
    if code or heur.workspaceSize > lt.workspace.numel():
      continue
    plans[name, m] = _GraftPlan(lt=lt, layouts=layouts, algo=algo, weight=weight, n=n, fp32=fp32)
  algo = _GraftAlgo()
  lt_tn.call('cublasLtMatmulAlgoInit', lt_tn.handle, 68, 0, 14, 14, 14, 14, _GRAFT_QKV256['id'], _C.byref(algo))
  for name, attr, ctype in _GRAFT_QKV256_ATTRS:
    value = ctype(_GRAFT_QKV256[name])
    lt_tn.call('cublasLtMatmulAlgoConfigSetAttribute', _C.byref(algo), attr, _C.byref(value), _C.sizeof(value))
  weight = st['qkv']
  n, k = weight.shape
  assert weight.is_contiguous() and weight.data_ptr() % 128 == 0
  layouts = _graft_layouts(lt_tn, 256, n, k, 'tn', 1, False)
  heur = _GraftHeur()
  code = lt_tn.lib.cublasLtMatmulAlgoCheck(lt_tn.handle, lt_tn.desc, *layouts, layouts[2], _C.byref(algo), _C.byref(heur))
  status['qkv', 256] = code, heur.workspaceSize
  if not code and heur.workspaceSize <= lt_tn.workspace.numel():
    plans['qkv', 256] = _GraftPlan(lt=lt_tn, layouts=layouts, algo=algo, weight=weight, n=n, fp32=False)
  _v32q_plan(lt_tn, weight, plans, status)
  st['graft_lt'] = plans
  st['graft_lt_status'] = {f'{k[0]}:{k[1]}': v for k, v in status.items()}

def _graft_lt_run(x, plan):
  x = x.contiguous()
  assert x.data_ptr() % 16 == 0
  out = torch.empty((x.shape[0], plan['n']), device=x.device, dtype=torch.float32 if plan['fp32'] else torch.bfloat16)
  lt = plan['lt']
  a, b, c = plan['layouts']
  lt.call('cublasLtMatmul', lt.handle, lt.desc, _C.byref(lt.alpha), _GP(plan['weight'].data_ptr()), a, _GP(x.data_ptr()), b, _C.byref(lt.beta), _GP(out.data_ptr()), c, _GP(out.data_ptr()), c, _C.byref(plan['algo']), _GP(lt.workspace.data_ptr()), lt.workspace.numel(), _GP(torch.cuda.current_stream().cuda_stream))
  return out

def _aly_dense(x, w, T, state=None, name=None):
  if T == 128 and name == 'o' and D225_V16 & 2 and state is not None and state.get('_d225_b') is not None:
    y = _d225v16_run_olayer(x, 'o', w.shape[0], state['_d225_b']['ol'])
    if y is not None:
      return y.view(1, T, y.shape[1]), 1
  plans = state.get('graft_lt') if state is not None else None
  plan = plans.get((name, T)) if plans and T > 32 else None
  if plan is not None:
    out = _graft_lt_run(x, plan)
    return out.view(1, T, plan['n']), 1
  return _set2_dense_base(x, w, T, state, name)

def _graft_al(*ts):
  for t in ts:
    assert t.is_contiguous() and t.data_ptr() % 16 == 0, (t.shape, t.data_ptr() % 16)

def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=_aly_HIDDEN, router_out=None):
  g = st['graft']
  if S != 1:
    return False
  br = P.view(T, -1)
  width = br.shape[1]
  pfx = '2' if post else '1'
  if T <= 16 and br.dtype == torch.bfloat16:
    _graft_al(br, stream, s_out, h_out)
    if not post and width == _aly_HIDDEN:
      _graft_glue_module().b1(br, stream, g['pre1'], g['alpha1'], g['beta1'], h_out, s_out, router_out if router_out is not None else s_out, router_out is not None)
      return True
    if post and width == 1024 and nu == 1024:
      _graft_b2_module().b2s(br, stream, g['post2'], g['pre2'], g['alpha2'], g['beta2'], h_out, s_out)
      return True
    if post and width == _aly_HIDDEN and nu == _aly_HIDDEN:
      _graft_glue_module().b2c(br, stream, g['post2'], g['pre2'], g['alpha2'], g['beta2'], h_out, s_out)
      return True
    return False
  if 16 < T <= 32 and width == _aly_HIDDEN:
    _graft_al(br, stream, s_out, h_out)
    _graft_row_boundary_pre[T,](br, stream, g['w_post2'], g['w_pre2' if post else 'w_pre1'], g['gate' + pfx], g['gate' + pfx], h_out, s_out, _aly_HIDDEN, width, post, 4, 32, num_warps=32, launch_pdl=True)
    return True
  if T > 32 and width == _aly_HIDDEN:
    _graft_al(br, stream, s_out, h_out)
    if not post and _dwb_on(T) and br.dtype == torch.bfloat16 and _dwb_rows(br, 2):
      _dwb_row_boundary[T,](br, stream, g['w_post2'], g['w_pre2' if post else 'w_pre1'], g['gate' + pfx], g['gate' + pfx], h_out, s_out, _aly_HIDDEN, width, post, 4, 16 if T > 192 else 32, num_warps=16 if T > 192 else 32, launch_pdl=True)
      return True
    _graft_row_boundary[T,](br, stream, g['w_post2'], g['w_pre2' if post else 'w_pre1'], g['gate' + pfx], g['gate' + pfx], h_out, s_out, _aly_HIDDEN, width, post, 4, 16 if T > 192 else 32, num_warps=16 if T > 192 else 32, launch_pdl=True)
    return True
  return False
# ---- _graft_after_attention (T 128/256), prepare-time composition policy

def _graft_after_attention(data, state, o_in, gate, T):
  dev = o_in.device
  f32 = dict(device=dev, dtype=torch.float32)
  s1 = torch.empty((T, _aly_HIDDEN), **f32)
  h = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  hr = torch.empty((T, _aly_HIDDEN), **f32) if T <= 8 else None
  if gate is None:
    P, S = _aly_dense(o_in, state['o'], T, state, 'o')
  else:
    P, S = _aly_dense_ng(o_in, gate, state['o'], T, state)
  if not _graft_boundary(P, S, T, data['stream'], state, False, s1, h, router_out=hr):
    _aly__boundary1[T,](P, S, T, data['stream'], state['gate1'], state['gate1'], state['g_preffn'], s1, h, hr, WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  mmp = state.get('mm_pick', {})
  ppick = mmp.get((T, 'pr'), mmp.get((_aly__bucket(T), 'pr'), False))
  P, S = _pool_router_fp32(h, hr, T, state, ppick)
  ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  wts = torch.empty((T, 8), **f32)
  moe = _pick_expert_backend(state['moe_pick'].get(T, state['moe_pick'].get(_aly__bucket(T), 'agent')), marlin_available=state['bank'] is not None, agent_available=state['ma_ok'])
  use_marlin = moe == 'marlin'
  use_ma = moe == 'agent'
  if not (use_marlin or use_ma):
    raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
  xm = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
  if S == -1:
    pooled, logits = P
    _graft_al(pooled, logits, xm, ids, wts, lids)
    if T in (16, 32):
      nw, parts = {16: (8, 1), 32: (8, 1)}[T]
      _sl_tile_route[T, parts + 1](pooled, logits, logits, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, SPLIT=True, EARLY=False, MODE=0, PARTS=parts, PRELOAD=True, num_warps=nw, launch_pdl=True)
    else:
      _graft_route[T, 2](pooled, logits, logits, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, CHOSEN=state['bias'], num_warps=4 if T > 32 else 1, launch_pdl=True)
  elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
    allp = P.view(T, 4608)
    _graft_al(allp, xm, ids, wts, lids)
    if T in (16, 32):
      nw, parts = {16: (8, 1), 32: (8, 1)}[T]
      _sl_tile_route[T, parts + 1](allp, allp, allp, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, SPLIT=False, EARLY=False, MODE=0, PARTS=parts, PRELOAD=True, num_warps=nw, launch_pdl=True)
    else:
      if _dwb_on(T) and _dwb_rows(allp, 4) and h.dtype == torch.bfloat16 and h.shape[1] == _aly_HIDDEN and _dwb_rows(h, 2):
        _dwb_route[T, 2](allp, allp, allp, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, SPLIT=False, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, CHOSEN=state['bias'], HB=h, num_warps=4 if T > 32 else 1, launch_pdl=True)
      else:
        _graft_route[T, 2](allp, allp, allp, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, SPLIT=False, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, CHOSEN=state['bias'], num_warps=4 if T > 32 else 1, launch_pdl=True)
  else:
    _aly__route[T,](P, S, T, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, PERMUTED=False, num_warps=8, USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  if use_ma:
    m = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
    ext = _aly__moe(T, state)
    ext.okc_set_pdl(1 if _aly__pdl(T) else 0)
    for m0 in range(0, T, _aly__MA_MMAX):
      m1 = min(T, m0 + _aly__MA_MMAX)
      ext.okc_run(state['ma_w'], state['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state['nsm'])
  elif use_marlin:
    m = _aly__marlin_experts(xm, wts, lids, state)
  wu = state['unpool_slice'] if T <= 8 else state['unpool']
  P, S = _aly_dense(m, wu, T, state, 'un')
  nu = wu.shape[0]
  s2 = torch.empty((T, _aly_HIDDEN), **f32)
  out = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  if not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):
    _aly__boundary2[T,](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], state['g_next'], s2, out, num_warps=state.get('compose_boundary_warps', {}).get(T, 16), USE_PDL=_aly__pdl(T), launch_pdl=_aly__pdl(T))
  return out, s2, ids

def _graft_serves(state, T):
  """the graft after-attention path serves this T (graft prepared and enabled for T)"""
  return 'graft' in state and T in _GRAFT_GLUE_T and state.get('compose_graft_enabled', {}).get(T, T in (1, 8, 128, 256))

def _graft_qkv_plan(data, state):
  """the pinned cuBLASLt qkv plan when the graft path serves this T 128 / 256 call, else None"""
  cfg = data['config']
  T = cfg['tokens']
  plan = state.get('graft_lt', {}).get(('qkv', T)) if T in (128, 256) else None
  if plan is not None and state['att_ok'] and _aly__supported7(cfg) and _aly__att_fits7(data, cfg) and state.get('mm_pick', {}).get((T, 'qkv'), True) is True:
    return plan
  return None

def _graft_kernel_fn(data, state, plan):
  """T 128 / 256: qkv by qbig (T 128) or the pinned plan, att7 B, then the set 2 after-attention"""
  global _V32Q_ATT
  cfg = data['config']
  T = cfg['tokens']
  db = state.get('_d225_b') if T == 128 and D225_V16 & 1 else None
  qkv = _d225v16_tt_v14_qkv_run_qkvbig(data['attn_input'], 'qkv_gate', 2304, db['qb']) if db is not None else None
  p32 = state['graft_lt'].get(('qkv32', T)) if V32Q and qkv is None and T == 256 and cfg['q_len'] == 8 and cfg['window'] > 0 else None
  if p32 is not None:
    _V32Q_ATT = _graft_lt_run(data['attn_input'], p32)
    qkv = _V32Q_ATT.view(torch.bfloat16)
  if qkv is None:
    qkv = _graft_lt_run(data['attn_input'], plan)
  try:
    o_in = _aly__decode_attention7(data, state, qkv)
  except RuntimeError:
    return _aly__kernel_fn_fa3(data, state)
  finally:
    _V32Q_ATT = None
  return _aly__after_attention(data, state, o_in, None, T)

def _graft_prepare(st, weights):
  """graft gates (BF16 copies) and pinned cuBLASLt plans"""
  if st.get('bfp') is not None:
    for T in _GRAFT_GLUE_T:
      if T <= 16:
        st['mm_pick'][T, 'o'] = 'bfp'
  g = {}
  for key, name in (('gate1', 'attn_residual_gate'), ('gate2', 'ffn_residual_gate'), ('w_pre1', 'pre_ffn_norm'), ('w_post2', 'post_ffn_norm'), ('w_pre2', 'next_pre_attn_norm')):
    assert weights[name].dtype == torch.bfloat16, (name, weights[name].dtype)
    g[key] = weights[name].contiguous().clone()
  for v in g.values():
    assert v.data_ptr() % 128 == 0, v.data_ptr() % 128
  st['graft'] = g
  _graft_lt_plan(st)
  torch.cuda.synchronize()
_aly__MA_ALT_SRCS['moe_helper0'] = _variant(_MOE_CUDA_TEMPLATE, 'C')
_aly_MOE_MID_DEFINES += ('@moe_helper0',)

def _compose_times(fns, reps=16):
  graphs, outputs = [], []
  for fn in fns:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
      out = fn()
    graphs.append(g)
    outputs.append(out)
  flush = torch.ones((65536, 1024), device='cuda', dtype=torch.float32)
  sink = torch.empty(1024, device='cuda', dtype=torch.float32)
  events = []
  for r in range(reps):
    order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
    for i in order:
      torch.sum(flush, dim=0, out=sink)
      a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
      a.record()
      graphs[i].replay()
      b.record()
      events.append((i, a, b))
  torch.cuda.synchronize()
  samples = [[] for _ in graphs]
  for i, a, b in events:
    samples[i].append(a.elapsed_time(b) * 1000)
  return [sorted(s)[len(s) // 2] for s in samples]

def _static_mm_pick(st):
  """static bfp choices for T 1-32, cuBLASLt (True) for T 128 / 256"""
  bfp = st.get('bfp')
  if bfp is not None:
    for T in (1, 8, 16, 32):
      for name, layer in _aly__BFP_LAYER.items():
        bfp['choice'][layer, T] = _aly_bfp__static_choice(layer, T, bfp)
      for name in ('qkv', 'o', 'un'):
        st['mm_pick'][T, name] = 'bfp'
      can_fuse = bfp['choice']['pooler', T][0] == 'sk2' and bfp['choice']['router', T][0] == 'sk2'
      st['mm_pick'][T, 'pr'] = 'bfpf' if T <= 16 and can_fuse else 'bfp'
  for T in (128, 256):
    for name in ('qkv', 'o', 'pr', 'un'):
      st['mm_pick'][T, name] = True

def _policy_variant(st, T, mode):
  ss = dict(st)
  ss['mm_pick'] = dict(st['mm_pick'])
  ss['graft_lt'] = dict(st.get('graft_lt', {}))
  ss['compose_graft_enabled'] = dict(st.get('compose_graft_enabled', {}))
  ss['compose_boundary_warps'] = dict(st.get('compose_boundary_warps', {}))
  graft, bw, drops = mode
  ss['compose_graft_enabled'][T] = graft
  ss['compose_boundary_warps'][T] = bw
  for name in drops:
    ss['graft_lt'].pop((name, T), None)
  return ss

def _compose_policy(st):
  """per T: time graft on / off and boundary warps on synthetic data, keep the fastest (0.4 us margin)"""
  st['compose_base_mm'] = dict(st['mm_pick'])
  st['compose_base_graft_lt'] = dict(st['graft_lt'])
  st['compose_active'] = set()
  st['compose_selection'] = []
  st['compose_graft_enabled'] = {T: T in (1, 8, 128, 256) for T in (1, 8, 16, 32, 128, 256)}
  st['compose_boundary_warps'] = {}
  gen = torch.Generator(device=st['qkv'].device).manual_seed(1618033)
  for T in (1, 8, 16, 32, 128, 256):
    original = st['compose_graft_enabled'][T]
    modes = [(original, 16, ()), (True, 16, ()), (False, 16, ()), (False, 8, ()), (False, 4, ())]
    modes = list(dict.fromkeys(modes))
    data = {'stream': torch.randn(T, _aly_HIDDEN, device=st['qkv'].device, generator=gen), 'local_start': torch.zeros(1, device=st['qkv'].device, dtype=torch.int32)}
    o_in = (0.1 * torch.randn(T, 1024, device=st['qkv'].device, generator=gen)).to(torch.bfloat16)
    ids = _aly__after_attention(data, st, o_in, None, T)[2]
    counts = torch.bincount(ids.flatten().long() // 32, minlength=8)
    data['local_start'].fill_(32 * int(counts.argmax()))
    variants = [_policy_variant(st, T, mode) for mode in modes]
    ts = _compose_times([lambda ss=ss: _aly__after_attention(data, ss, o_in, None, T) for ss in variants], reps=32)
    best = min(range(len(ts)), key=ts.__getitem__)
    if ts[best] >= ts[0] - 0.4:
      best = 0
    picked = variants[best]
    st['compose_graft_enabled'][T] = picked['compose_graft_enabled'][T]
    st['compose_boundary_warps'][T] = picked['compose_boundary_warps'][T]
    st['graft_lt'] = picked['graft_lt']
    st['compose_selection'].append({'T': T, 'region': 'chain_policy', 'us': ts, 'modes': modes, 'choice': modes[best]})
# ---- sl_early_tail: T 1 cluster tail kernel; proj_dl_escape: sk2 build for the narrow 8-token qkv
_SL_GLUE_CUDA = _variant(_GLUE_TEMPLATE, 'S')

@_lru_cache(None)
def _sl_tail_module():
  from tvm_ffi.cpp import load_inline as _tvm_load_inline
  return _tvm_load_inline(name='sl_early_tail_' + _hashlib.md5(_SL_GLUE_CUDA.encode()).hexdigest()[:12], cuda_sources=_SL_GLUE_CUDA, functions=['b1'], extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'])

@triton.jit
def _sl_cluster_finish(P, T, CARRY, TAIL, BETA, POST, NEXT, SOUT, HOUT, BC: tl.constexpr, USE_PDL: tl.constexpr=True):
  t = tl.program_id(0)
  tile = tl.program_id(1)
  c = tl.arange(0, 1024)
  gw2 = tl.load(BETA + c).to(tl.float32) / 0.3
  beta = tl.sigmoid(gw2)
  gp = (1.0 + tl.load(POST + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
  carry = tl.load(CARRY + t * 8192 + c)
  tail = tl.load(TAIL + t)
  o = tile * BC + tl.arange(0, BC)
  outcarry = tl.load(CARRY + t * 8192 + o)
  gn = (1.0 + tl.load(NEXT + o).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  f = (tl.load(P + t * 1024 + c).to(tl.float32) * gp).to(tl.bfloat16).to(tl.float32)
  inv = tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-08)
  n = (f * inv).to(tl.bfloat16).to(tl.float32)
  head = carry + beta * n
  invnext = tl.rsqrt((tail + tl.sum(head * head, 0)) / 8192.0 + 1e-05)
  result = tl.where(o < 1024, tl.gather(head, o % 1024, 0), outcarry)
  tl.store(SOUT + t * 8192 + o, result)
  tl.store(HOUT + t * 8192 + o, (result * invnext * gn).to(tl.bfloat16))
SL_CLUSTER_CONFIG = {1: (8, 256), 8: (16, 1024)}
SL_ROUTE_CONFIG = {1: (8, 0, 0), 8: (4, 0, 0)}

@triton.jit
def _sl_tile_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, MODE: tl.constexpr, PARTS: tl.constexpr, PRELOAD: tl.constexpr):
  t = tl.program_id(0)
  kind = tl.program_id(1)
  if kind < PARTS:
    c = tl.arange(0, 4096)
    oc = kind * (4096 // PARTS) + tl.arange(0, 4096 // PARTS)
    if PRELOAD:
      gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
    _gdc_wait()
    _gdc_launch()
    if SPLIT:
      pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
    else:
      pooled = tl.load(ALL + t * 4608 + c)
    inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05)
    if not PRELOAD:
      gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
    if PARTS == 1:
      vals = pooled
    elif SPLIT:
      vals = tl.load(POOLED + t * 4096 + oc).to(tl.float32)
    else:
      vals = tl.load(ALL + t * 4608 + oc)
    tl.store(XOUT + t * 4096 + oc, (vals * inv * gpre).to(tl.bfloat16))
  else:
    e = tl.arange(0, 256)
    if PRELOAD:
      bias = tl.load(BIAS + e)
      ls = tl.load(LS)
    _gdc_wait()
    _gdc_launch()
    if not PRELOAD:
      bias = tl.load(BIAS + e)
      ls = tl.load(LS)
    if SPLIT:
      logit = tl.load(LOGITS + t * 256 + e)
    else:
      logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
    sc = tl.sigmoid(logit * 0.1767766952966369)
    sel = sc + bias
    k8 = tl.arange(0, 8)
    if MODE != 2:
      bits = sel.to(tl.uint32, bitcast=True)
      ordered = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648).to(tl.uint32)
      packed = ordered.to(tl.uint64) << 32 | (255 - e).to(tl.uint64)
      if MODE == 0:
        picked = tl.topk(packed, 8)
      else:
        sorted_values = tl.sort(packed, descending=True)
        picked = tl.gather(sorted_values, k8, 0)
      ids = (255 - (picked & 255)).to(tl.int32)
      wv = tl.gather(sc, ids, 0)
    else:
      ids = tl.zeros([8], dtype=tl.int32)
      wv = tl.zeros([8], dtype=tl.float32)
      for k in tl.static_range(8):
        idx = tl.argmax(sel, 0)
        val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
        ids = tl.where(k8 == k, idx, ids)
        wv = tl.where(k8 == k, val, wv)
        sel = tl.where(e == idx, float('-inf'), sel)
    wv = wv / (tl.sum(wv, 0) + 1e-15)
    tl.store(IDS + t * 8 + k8, ids)
    lid = (ids - ls + 256) % 256
    tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
    tl.store(WTS + t * 8 + k8, wv)
SL_TILE_CONFIG = {1: (4, 1, True), 8: (4, 4, True)}
_aly_MOE_TINY2_DEFINES += ('@moe_helper0',)
_aly_MOE_TINY_DEFINES += ('@moe_helper0', '-DOKC_FINPF=1')
_DE_EXT = None
_DE_RUN = _aly_bfp__run_sk2

def _de_source():
  cfg = 'qkv8n_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1
  _, nstage = _aly_bfp__sk2_geom(cfg, 8)
  dispatch = f'launch_sk2<1, 8, 3, 1, 4, 2, {nstage}, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return;'
  source = _aly_bfp_SK2_SRC.replace('@@SK2_DISPATCH@@', dispatch).replace('@@SK2F_DISPATCH@@', '')
  source = source.replace('(NSTAGE >= 4 ? 4 : NSTAGE)', '4').replace('NW + (COMP ? NESC : 0)', 'NW')
  source = source.replace('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', '')
  a = source.index('      int pe = 1;')
  b = source.index('\n    }\n    mbar_arrive(cbar);', a)
  source = source[:a] + r"""
      for(int pe=1+ew;pe<=cnt;pe+=NESC) {
        const int2 e=ptab_s[pe];const int kk=e.x&65535;
        if(lane<M && kk>=gs0*KST && kk<(gs0+nst)*KST)
          cr[lane*CP+(e.x>>16)] += __int_as_float(e.y)*__bfloat162float(x[(size_t)lane*K+kk]);
      }
""" + source[b:]
  shared = _aly_bfp_CUDA_SRC.replace('@@MBAR@@', _aly_bfp_MBAR_HELPERS).replace('@@BODY@@', '')
  return shared + _aly_bfp_MAP_SRC + source

def _de_ext():
  global _DE_EXT
  if _DE_EXT is None:
    import hashlib
    source = _de_source()
    tag = hashlib.md5(source.encode()).hexdigest()[:12]
    source = source.replace('sk2_kernel', 'sk2_kernel_narrow_' + tag).replace('launch_sk2', 'launch_sk2_narrow_' + tag)
    cpp = _aly_bfp_CPP_SRC[_aly_bfp_CPP_SRC.index('void sk2('):_aly_bfp_CPP_SRC.index('void sk2f(')] + 'void sk2_set_pdl(int64_t n);'
    _DE_EXT = load_inline('proj_dl_escape_' + hashlib.md5(source.encode()).hexdigest()[:12], '#include <torch/extension.h>\n' + cpp, cuda_sources=source, functions=['sk2', 'sk2_set_pdl'], no_implicit_headers=True, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'], verbose=False)
  return _DE_EXT

def _aly_bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
  if layer != 'qkv_gate' or not 2 <= m <= 8:
    return _DE_RUN(x, layer, m, n, k, state, dg, dbg)
  name = _aly_bfp__sk2_name(layer, m)
  ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
  out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
  ext = _de_ext()
  ext.sk2_set_pdl(_aly_bfp_SK2_PDL)
  ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _aly_bfp__sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
  return out
# ---- tvm_ffi CUDA-context bind; router input norm; router_fp32 GEMV (one block per expert)
import threading as _GlueContextThreading
_GLUE_CONTEXT_TLS = _GlueContextThreading.local()
_GLUE_CONTEXT_API = None

def _glue_context_api():
  global _GLUE_CONTEXT_API
  if _GLUE_CONTEXT_API is None:
    api = _C.CDLL('libcuda.so.1')
    for name, args in (('cuCtxGetCurrent', [_C.POINTER(_C.c_void_p)]), ('cuCtxGetDevice', [_C.POINTER(_C.c_int)]), ('cuDeviceGet', [_C.POINTER(_C.c_int), _C.c_int]), ('cuDevicePrimaryCtxRetain', [_C.POINTER(_C.c_void_p), _C.c_int]), ('cuCtxSetCurrent', [_C.c_void_p])):
      function = getattr(api, name)
      function.argtypes, function.restype = args, _C.c_int
    _GLUE_CONTEXT_API = api
  return _GLUE_CONTEXT_API

def _glue_context_check(status, operation):
  if status:
    raise RuntimeError(f'{operation} failed with CUDA driver status {status}')

def _glue_bind_context(x):
  index = x.device.index if x.device.index is not None else 0
  if getattr(_GLUE_CONTEXT_TLS, 'device', None) == index:
    return
  api = _glue_context_api()
  context = _C.c_void_p()
  _glue_context_check(api.cuCtxGetCurrent(_C.byref(context)), 'cuCtxGetCurrent')
  current_device = _C.c_int(-1)
  if context.value:
    _glue_context_check(api.cuCtxGetDevice(_C.byref(current_device)), 'cuCtxGetDevice')
  if not context.value or current_device.value != index:
    device, primary = _C.c_int(), _C.c_void_p()
    _glue_context_check(api.cuDeviceGet(_C.byref(device), index), 'cuDeviceGet')
    _glue_context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), 'cuDevicePrimaryCtxRetain')
    _glue_context_check(api.cuCtxSetCurrent(primary), 'cuCtxSetCurrent')
  _GLUE_CONTEXT_TLS.device = index

@triton.jit
def _router_input_norm(S1, G, OUT):
  t = tl.program_id(0)
  offs = tl.arange(0, 8192)
  s1 = tl.load(S1 + t * 8192 + offs)
  gw = 1.0 + tl.load(G + offs).to(tl.float32)
  hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-05) * gw
  tl.store(OUT + t * 8192 + offs, hh)

def _pool_router_split(h, hr, T, state, ppick):
  if T <= 8:
    if state.get('bfp') is not None and ppick in ('bfp', 'bfpf'):
      if ppick == 'bfpf':
        _aly__bfp_pdl(T)
      pooled = _aly__bfp_gemm(state, 'pool', h, T, _aly_D_EXPERT, _aly_HIDDEN)
    else:
      pooled = torch.mm(h, state['pr'][:_aly_D_EXPERT].t(), out_dtype=torch.float32).to(torch.bfloat16)
    logits = _router_fp32_gemv(hr, state)
    return (pooled, logits), -1
  if ppick == 'bfpf' and T <= 32 and state.get('bfp') is not None:
    _aly__bfp_pdl(T)
    return _aly_bfp_fused_pooler_router(h, state['bfp']), -1
  if ppick == 'bfp' and state.get('bfp') is not None:
    pooled = _aly__bfp_gemm(state, 'pool', h, T, _aly_D_EXPERT, _aly_HIDDEN)
    logits = _aly__bfp_gemm(state, 'router', h, T, _aly_N_EXPERTS, _aly_HIDDEN)
    return (pooled, logits), -1
  return _aly_dense(h, state['pr'], T, state, 'pr')

def _aly__tune(st, log=False):
  bias0 = st['bias'].clone()
  try:
    return _set2_tune_unguarded(st, log=log)
  finally:
    st['bias'].copy_(bias0)

# the MoE extension cache of 70 (no state); _aly__moe itself is defined in 90_dispatch.py
_set2_moe_cached = _aly__moe

class _RouterExt:

  def __init__(self, module):
    self._module = module

  def __getattr__(self, name):
    return getattr(self._module, name)

  def __deepcopy__(self, memo):
    return self

def _set2_moe_router(M=None, state=None):
  """set 2 MoE extension per M bucket, wrapped for the FP32 router"""
  if state is None:
    return _set2_moe_cached(M)
  sfx = tuple(state['ma_sfx'])
  if M is not None and _aly_MOE_TINY_DEFINES and M <= _aly_MOE_TINY_MAX_M:
    key, defines = 'tiny', _aly_MOE_TINY_DEFINES
  elif M is not None and _aly_MOE_TINY2_DEFINES and M <= _aly_MOE_TINY2_MAX_M and (sfx or '-DOKC_WGS=1' not in tuple(_aly_MOE_TINY2_DEFINES)):
    key, defines = 'tiny2', _aly_MOE_TINY2_DEFINES
  elif M is not None and _aly_MOE_MID_DEFINES and M <= _aly_MOE_MID_MAX_M:
    key, defines = 'mid', _aly_MOE_MID_DEFINES
  elif M is not None and 16 < M <= 32 and tuple(_aly__main_defines(sfx)) == tuple(_aly_MOE_DEFINES):
    key, defines = 'b4', tuple(_aly_MOE_DEFINES) + ('-DOKC_B4FIN=1',)
  else:
    key, defines = 'main', _aly__main_defines(sfx)
  ext = state['ma_ext'].get(key)
  if ext is None:
    ext = _RouterExt(_aly__ma_ext(tuple(defines) + sfx))
    ext.okc_set_pdl(0)
    state['ma_ext'][key] = ext
  return ext
_ROUTER_FP32_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>
__global__ __launch_bounds__(256) void router_fp32_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m) {
  const int expert = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* row = w + (size_t)expert * 8192;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int k = tid * 4; k < 8192; k += 1024) {
    const float4 b = *(const float4*)(row + k);
#pragma unroll
    for (int t = 0; t < 8; ++t) if (t < m) {
      const float4 a = *(const float4*)(x + (size_t)t * 8192 + k);
      acc[t] = fmaf(a.x, b.x, acc[t]);
      acc[t] = fmaf(a.y, b.y, acc[t]);
      acc[t] = fmaf(a.z, b.z, acc[t]);
      acc[t] = fmaf(a.w, b.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
#pragma unroll
    for (int d = 16; d; d >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], d);
  }
  __shared__ float partial[8][8];
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < 8; ++t) partial[warp][t] = acc[t];
  }
  __syncthreads();
  if (warp < m) {
    float v = lane < 8 ? partial[lane][warp] : 0.f;
#pragma unroll
    for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) out[(size_t)warp * 256 + expert] = v;
  }
}
int router_fp32_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  if (m < 1 || m > 8) return -1;
  router_fp32_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
      (const float*)x, (const float*)w, (float*)out, m);
  return (int)cudaGetLastError();
}
"""
_ROUTER_FP32_EXT = None

def _router_fp32_ext():
  global _ROUTER_FP32_EXT
  if _ROUTER_FP32_EXT is None:
    import hashlib
    digest = hashlib.md5(_ROUTER_FP32_CUDA.encode()).hexdigest()[:12]
    cpp = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);"""
    _ROUTER_FP32_EXT = load_inline(name='router_fp32_' + digest, cpp_sources=cpp, cuda_sources=_ROUTER_FP32_CUDA, functions=['router_fp32_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'])
  return _ROUTER_FP32_EXT

def _router_fp32_prepare(st):
  """warm the set 2 MoE extensions for every T, then build the FP32 router extension"""
  for T in (1, 8, 16, 32, 128, 256):
    _aly__moe(T, st)
  st['router_fp32_ext'] = _RouterExt(_router_fp32_ext())

def _router_fp32_gemv(x, state):
  if state.get('router_fp32_ext') is None:
    state['router_fp32_ext'] = _RouterExt(_router_fp32_ext())
  m = x.shape[0]
  out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  rc = state['router_fp32_ext'].router_fp32_launch(x.data_ptr(), state['router_fp32'].data_ptr(), out.data_ptr(), m, torch.cuda.current_stream().cuda_stream)
  if rc:
    raise RuntimeError(f'FP32 router launch failed: {rc}')
  return out
# ---- GLE (T 1): o projection with the pooler / router epilogue (gle_o / gle_pr), the _gle_route router
GLE_T = {1: True}
GLE_FRT = True
GLE_ILV = 1
GLE_RC = {1: 8}
GLE_ESCOFF = 1
_GLE_EXTS = {}
_ESC_HEAD = r"""      int pe = 1;
      for (int st = 0; st < nstt; ++st) {"""
_ESC_TAIL = r"""    mbar_arrive(cbar);
    __syncwarp();"""
_ESC_NEW = r"""      // ESCOFF: walk the table once in k order; this warp owns the entries of main stages (k / KST - gs0) % NESC == ew
      // (the same entries, in the same order, as the ring loop); x comes from global, not from the stage slot.
      for (int pe = 1; pe <= cnt; ++pe) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (((kk / KST - gs0) % NESC) != ew) continue;
        if (lane < M) {
          const __nv_bfloat16 v = x[(size_t)lane * K + kk];
          cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
        }
      }
    }
"""

def _gle_source():
  cfg = next((c for c in _aly_bfp_SK2_CONFIGS if c[0] == _aly_bfp_SK2_PICK['o', 8]))
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  assert (layer, R, NWR * WSK, CL) == ('o', 32, 4, 1), cfg
  _, nstage = _aly_bfp__sk2_geom(cfg, 8)
  s = _aly_bfp_SK2_SRC
  s = s.replace('#define SK2_DIAG 0', r"""#define SK2_DIAG 0
struct GleEpi { const float *s; const __nv_bfloat16 *a, *b, *a2; const __nv_bfloat16* p; __nv_bfloat16* uv; float* part; float* uvf; const float *x32, *w32; int fpr, ilv, nrt, ert, esp; };
static GleEpi g_gle;
""" + r"""__device__ __forceinline__ float gle_beta(float g) { const float w = g / 0.3f; return 1.f / (1.f + expf(-w)); }
__device__ __forceinline__ float gle_alpha(float g) {
  const float w = g / 0.3f;
  return sqrtf(fmaxf((1.f / (1.f + expf(w))) * (1.f + 1.f / (1.f + expf(-w))), 1e-3f));
}
""", 1)
  s = s.replace('           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {', '           float* __restrict__ part, int* __restrict__ rcnt, int pdl, const GleEpi ep) {', 1)
  pre = r"""  __shared__ __align__(16) float4 gx_s[64];
  __shared__ __align__(16) uint2 gx_p[64], gx_a[64], gx_a2[64];
  if (!FUSE && tid < 8 * M) {
    const size_t col = (size_t)cta * R + (tid & 7) * 4;
    const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(&gx_s[tid]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d0), "l"(ep.s + (size_t)(tid >> 3) * N + col) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a[tid])), "l"(ep.a + col) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a2[tid])), "l"(ep.a2 + col) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_p[tid])), "l"(ep.p + col) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
"""
  anchor = r"""  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");"""
  assert s.count(anchor) == 1
  s = s.replace(anchor, pre + anchor, 1)
  epi = r"""  constexpr int R4 = R / 4;
  if constexpr (!FUSE) {
  static_assert(R4 == 8 && CL == 1 && sizeof(OutT) == 2, "gle epilogue: o8h geometry, BF16 out");

    // D1: one output column per lane. The GEMV/correction geometry is unchanged.
    if (M == 1) {
      float q[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (tid < 32) {
        float v = 0.f;
        if constexpr (COMP) {
#pragma unroll
          for (int c = 0; c < NESC; ++c) v += corr[c * CSZ + lane];
        }
#pragma unroll
        for (int w = 0; w < WSK; ++w) v += red[w * TOKS * RP + lane];
        const size_t col = (size_t)cta * R + lane;
        const __nv_bfloat16 h = __float2bfloat16_rn(v);
        out[col] = h;
        const float pf = __bfloat162float(h);
        // The original 8 lanes issued these copies. Publish their completion to
        // the whole first warp before its other lanes read the shared arrays.
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncwarp();
        const float xs = reinterpret_cast<const float*>(gx_s)[lane];
        const float g1 = __uint_as_float((uint32_t)reinterpret_cast<const unsigned short*>(gx_a)[lane] << 16);
        const float g2 = __uint_as_float((uint32_t)reinterpret_cast<const unsigned short*>(gx_a2)[lane] << 16);
        const float pp = __fadd_rn(1.f, __uint_as_float((uint32_t)reinterpret_cast<const unsigned short*>(gx_p)[lane] << 16));
        const float as = __fmul_rn(gle_alpha(g1), xs);
        const float bp = __fmul_rn(gle_beta(g1), pf);
        const float a2 = gle_alpha(g2);
        const float uu = __fmul_rn(as, pp), vv = __fmul_rn(bp, pp);
        ep.uv[col] = __float2bfloat16_rn(uu);
        ep.uv[N + col] = __float2bfloat16_rn(vv);
        ep.uvf[col] = uu;
        ep.uvf[N + col] = vv;
        q[0] = __fmaf_rn(pf, pf, 0.f);
        q[1] = __fmaf_rn(as, as, 0.f);
        q[2] = __fmaf_rn(as, bp, 0.f);
        q[3] = __fmaf_rn(bp, bp, 0.f);
        if (col >= 1024) {
          const float x = __fmul_rn(a2, as), y = __fmul_rn(a2, bp);
          q[4] = __fmaf_rn(x, x, 0.f);
          q[5] = __fmaf_rn(x, y, 0.f);
          q[6] = __fmaf_rn(y, y, 0.f);
        }
#pragma unroll
        for (int k = 0; k < 7; ++k) {
          q[k] += __shfl_xor_sync(0xffffffffu, q[k], 16);
          q[k] += __shfl_xor_sync(0xffffffffu, q[k], 8);
          q[k] += __shfl_xor_sync(0xffffffffu, q[k], 4);
          q[k] += __shfl_xor_sync(0xffffffffu, q[k], 2);
          q[k] += __shfl_xor_sync(0xffffffffu, q[k], 1);
        }
        if (tid == 0) {
          float4* pq = reinterpret_cast<float4*>(ep.part + (size_t)cta * 8);
          pq[0] = make_float4(q[0], q[1], q[2], q[3]);
          pq[1] = make_float4(q[4], q[5], q[6], 0.f);
        }
      }
    } else {
    const int tt = tid >> 3, row = (tid & 7) * 4;
    const bool on = tid < R4 * M;
    float q[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (on) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if constexpr (COMP) {
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          v.x += corr[c * CSZ + tt * CP + row];
          v.y += corr[c * CSZ + tt * CP + row + 1];
          v.z += corr[c * CSZ + tt * CP + row + 2];
          v.w += corr[c * CSZ + tt * CP + row + 3];
        }
      }
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      const size_t col = (size_t)cta * R + row;
      OutT* o = out + (size_t)tt * N + col;
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
      const float pf[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
      asm volatile("cp.async.wait_all;" ::: "memory");
      const uint2 xp = gx_p[tid];
      const float4 xs = gx_s[tid];
      const uint2 ga = gx_a[tid], ga2 = gx_a2[tid];
      const float g1[4] = {__uint_as_float(ga.x << 16), __uint_as_float(ga.x & 0xffff0000u),
                           __uint_as_float(ga.y << 16), __uint_as_float(ga.y & 0xffff0000u)};
      const float g2[4] = {__uint_as_float(ga2.x << 16), __uint_as_float(ga2.x & 0xffff0000u),
                           __uint_as_float(ga2.y << 16), __uint_as_float(ga2.y & 0xffff0000u)};
      const float4 xa = make_float4(gle_alpha(g1[0]), gle_alpha(g1[1]), gle_alpha(g1[2]), gle_alpha(g1[3]));
      const float4 xb = make_float4(gle_beta(g1[0]), gle_beta(g1[1]), gle_beta(g1[2]), gle_beta(g1[3]));
      const float4 xa2 = make_float4(gle_alpha(g2[0]), gle_alpha(g2[1]), gle_alpha(g2[2]), gle_alpha(g2[3]));
      const float4 xas = make_float4(__fmul_rn(xa.x, xs.x), __fmul_rn(xa.y, xs.y), __fmul_rn(xa.z, xs.z), __fmul_rn(xa.w, xs.w));
      const float pp[4] = {__fadd_rn(1.f, __uint_as_float(xp.x << 16)), __fadd_rn(1.f, __uint_as_float(xp.x & 0xffff0000u)),
                           __fadd_rn(1.f, __uint_as_float(xp.y << 16)), __fadd_rn(1.f, __uint_as_float(xp.y & 0xffff0000u))};
      const float ex_as[4] = {xas.x, xas.y, xas.z, xas.w}, ex_b[4] = {xb.x, xb.y, xb.z, xb.w};
      const float ex_a2[4] = {xa2.x, xa2.y, xa2.z, xa2.w};
      float uu[4], vv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float as = ex_as[j], bp = __fmul_rn(ex_b[j], pf[j]);
        uu[j] = __fmul_rn(as, pp[j]);
        vv[j] = __fmul_rn(bp, pp[j]);
        q[0] = __fmaf_rn(pf[j], pf[j], q[0]);
        q[1] = __fmaf_rn(as, as, q[1]);
        q[2] = __fmaf_rn(as, bp, q[2]);
        q[3] = __fmaf_rn(bp, bp, q[3]);
        if (col >= 1024) {
          const float x = __fmul_rn(ex_a2[j], as), y = __fmul_rn(ex_a2[j], bp);
          q[4] = __fmaf_rn(x, x, q[4]);
          q[5] = __fmaf_rn(x, y, q[5]);
          q[6] = __fmaf_rn(y, y, q[6]);
        }
      }
      auto put = [&](const float* f, size_t r) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(f[0], f[1]), h1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 hk;
        hk.x = *reinterpret_cast<uint32_t*>(&h0); hk.y = *reinterpret_cast<uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ep.uv + r * N + col) = hk;
        *reinterpret_cast<float4*>(ep.uvf + r * N + col) = make_float4(f[0], f[1], f[2], f[3]);
      };
      put(uu, (size_t)tt);
      put(vv, (size_t)(M + tt));
    }
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 4);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 2);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 1);
    }
    if (on && (tid & 7) == 0) {
      float4* pq = reinterpret_cast<float4*>(ep.part + ((size_t)cta * M + tt) * 8);
      pq[0] = make_float4(q[0], q[1], q[2], q[3]);
      pq[1] = make_float4(q[4], q[5], q[6], 0.f);
    }
    }
  }
  else
  for (int idx = tid; idx < R4 * M; idx += NC) {
"""
  anchor = r"""  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {"""
  assert s.count(anchor) == 1
  s = s.replace(anchor, epi, 1)
  fpr_stage = r"""        } else if (ep.fpr) {
          const int kb = rq * 2048 + (st - nst) * 512;
          mbar_expect_tx(full0 + 8 * slot, 8 * 2048 + M * 2048);
          for (int r = 0; r < 8; ++r)
            bulk_g2s(s0 + r * 2048, reinterpret_cast<const uint8_t*>(ep.w32 + (size_t)(rt * 8 + r) * 8192 + kb), 2048, full0 + 8 * slot);
          for (int t = 0; t < M; ++t)
            bulk_g2s(s0 + 16384 + t * 2048, reinterpret_cast<const uint8_t*>(ep.x32 + (size_t)t * 8192 + kb), 2048, full0 + 8 * slot);
        } else {"""
  fpr_cons = r"""  if constexpr (FUSE) {
    if (ep.fpr) {
      static_assert(!FUSE || (NW == 8 && SST >= 32768), "fp32 router stages: 8 consumer warps, 32 KB slots");
      const int cg = tid & 127, th = tid >> 7;
      float af[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) af[i] = 0.f;
      for (int st = nst; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
        const float* ws = reinterpret_cast<const float*>(gbase + slot * SST) + cg * 4;
        const float* xs = reinterpret_cast<const float*>(gbase + slot * SST + 16384) + cg * 4;
        float4 xa[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
          xa[u] = (th * 4 + u < M) ? *reinterpret_cast<const float4*>(xs + (th * 4 + u) * 512) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const float4 bw = *reinterpret_cast<const float4*>(ws + r * 512);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            float v = af[r * 4 + u];
            v = fmaf(xa[u].x, bw.x, v); v = fmaf(xa[u].y, bw.y, v); v = fmaf(xa[u].z, bw.z, v); v = fmaf(xa[u].w, bw.w, v);
            af[r * 4 + u] = v;
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) mbar_wait(cbar, 0);
      named_bar(1, NC);
      float* red32 = reinterpret_cast<float*>(gbase);
#pragma unroll
      for (int i = 0; i < 32; ++i) red32[(th * 128 + cg) * 33 + i] = af[i];
      named_bar(1, NC);
      float* red2 = red32 + 256 * 33;
      {
        const int o = tid & 63, pq = tid >> 6, h = o >> 5, e = o & 31;
        float v = 0.f;
        for (int c = pq * 32; c < pq * 32 + 32; ++c) v += red32[(h * 128 + c) * 33 + e];
        red2[pq * 64 + o] = v;
      }
      named_bar(1, NC);
      if (tid < 64) {
        const int h = tid >> 5, e = tid & 31, r = e >> 2, t = h * 4 + (e & 3);
        const float v = red2[tid] + red2[64 + tid] + red2[128 + tid] + red2[192 + tid];
        if (t < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + t * 8 + r, v);
      }
      named_bar(1, NC);
    } else {"""
  ilv_edits = (r"""  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;
""", r"""  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;
  const bool ilv = FUSE && ep.fpr && ep.ilv && (nstt % 4) == 0 && nstt / 4 > P;
  const int PER = ilv ? nstt / 4 : (1 << 30);
  const int OFF = ilv ? (ep.ilv == 2 ? P : PER - 1) : 0;
"""), (r"""        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
""", r"""        const bool isr = ilv ? (st % PER == OFF) : (FUSE && st >= nst);
        const int ps = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;
        if (!isr) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + ps) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + ps) * UPS);
"""), (r"""          const int kb = rq * 2048 + (st - nst) * 512;
""", r"""          const int kb = rq * 2048 + (ilv ? st / PER : st - nst) * 512;
"""), ('        if (FUSE && st >= nst) {', '        if (ilv ? (st % PER == OFF) : (FUSE && st >= nst)) {'), (r"""        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
""", r"""        const int psq = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;
        const int kbeg = (gs0 + psq) * KST, kend = kbeg + KST;
"""), ('        if ((st % NESC) != ew) {', '        if ((psq % NESC) != ew) {'), (r"""  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
""", r"""  float afi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int st = 0; st < (ilv ? nstt : nst); ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if constexpr (FUSE) if (ilv && st % PER == OFF) {
      const float* ws = reinterpret_cast<const float*>(gbase + slot * SST) + warp * 512;
      const float* xs = reinterpret_cast<const float*>(gbase + slot * SST + 16384);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = lane * 4 + i * 128;
        const float4 bw = *reinterpret_cast<const float4*>(ws + k);
#pragma unroll
        for (int t = 0; t < 8; ++t) if (t < M) {
          const float4 a = *reinterpret_cast<const float4*>(xs + t * 512 + k);
          afi[t] = fmaf(a.x, bw.x, afi[t]); afi[t] = fmaf(a.y, bw.y, afi[t]);
          afi[t] = fmaf(a.z, bw.z, afi[t]); afi[t] = fmaf(a.w, bw.w, afi[t]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      continue;
    }
"""), (r"""  if constexpr (FUSE) {
    if (ep.fpr) {
""", r"""  if constexpr (FUSE) {
    if (ilv) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int d = 16; d; d >>= 1) afi[t] += __shfl_xor_sync(0xffffffffu, afi[t], d);
      float mine = afi[0];
#pragma unroll
      for (int t = 1; t < 8; ++t) mine = lane == t ? afi[t] : mine;
      if (lane < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp, mine);
      if constexpr (COMP) mbar_wait(cbar, 0);
      named_bar(1, NC);
    } else if (ep.fpr) {
""")
  for old, new in ((r"""        } else {
          const int gsr = rq * NSTR + (st - nst);
""", fpr_stage + r"""
          const int gsr = rq * NSTR + (st - nst);
"""), ('  if constexpr (FUSE) {', fpr_cons), (r"""    named_bar(1, NC);
    __shared__ int s_rlast;""", r"""    named_bar(1, NC);
    }
    __shared__ int s_rlast;""")):
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new, 1)
  for old, new in ilv_edits:
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new, 1)
  for old, new in _ERT_CUDA_EDITS:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new, 1)
  for old, new in ((r"""    __shared__ int s_rlast;
    if (tid == 0) {
""", r"""    __shared__ int s_rlast;
    if (!ep.nrt) {
    if (tid == 0) {
"""), (r"""        outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
      }
    }
    named_bar(1, NC);""", r"""        outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
      }
    }
    named_bar(1, NC);
    }""")):
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new, 1)
  s = s.replace('wsr, outr, part, rcnt, pdl));', 'wsr, outr, part, rcnt, pdl, g_gle));', 1)
  s = s.replace('wsr, outr, part, rcnt, 0);', 'wsr, outr, part, rcnt, 0, g_gle);', 1)
  host = f'void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {{'
  assert s.count(host) == 1
  disp = f'if (tokr == 8 && N == 8192 && K == 1024 && M <= 8) {{ launch_sk2<1, 8, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {NACC}, {CL}, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, 0, nullptr); return; }}'
  pcfg = next((c for c in _aly_bfp_SK2_CONFIGS if c[0] == 'pooler'))
  flines = []
  for tokr in (8,):
    _, pns = _aly_bfp__sk2_geom(pcfg, tokr)
    _, _, _, pR, pNT, pNWR, pWSK, pUPW, pNACC, pCL = pcfg
    flines.append(f'if (tokr == {tokr}) {{ launch_sk2<1, {tokr}, {pNT}, {pNWR}, {pWSK}, {pUPW}, {pns}, true, false, {pNACC}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), rcnt.data_ptr<int>()); return; }}')
  s = s.replace('@@SK2_DISPATCH@@', disp).replace('@@SK2F_DISPATCH@@', '\n  '.join(flines))
  s += r"""
void gle_o(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
           at::Tensor s, at::Tensor a, at::Tensor b, at::Tensor a2, at::Tensor p, at::Tensor uv, at::Tensor part, at::Tensor uvf) {
  TORCH_CHECK(M >= 1 && M <= 8 && s.size(0) == M && uv.size(0) == 2 * M && uvf.size(0) == 2 * M && part.numel() >= 256 * M * 8, "gle_o: shapes");
  g_gle = GleEpi{s.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(a2.data_ptr()),
                 reinterpret_cast<const __nv_bfloat16*>(p.data_ptr()), reinterpret_cast<__nv_bfloat16*>(uv.data_ptr()),
                 part.data_ptr<float>(), uvf.data_ptr<float>()};
  sk2(Ws, x, out, ptab, pmax, base4, M, 8192, 1024, 0, 8, 0, ptab);
}
void gle_pr(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
            int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, at::Tensor x32, at::Tensor w32, int64_t wpf) {
  TORCH_CHECK(M >= 1 && M <= 8 && x.size(0) == M && x32.size(0) == M && x32.scalar_type() == at::kFloat &&
              w32.scalar_type() == at::kFloat && w32.size(0) == 256 && w32.size(1) == 8192, "gle_pr: shapes");
  g_gle = GleEpi{};
  g_gle.x32 = x32.data_ptr<float>(); g_gle.w32 = w32.data_ptr<float>(); g_gle.fpr = 1; g_gle.ilv = (int)(wpf & 15); g_gle.nrt = (int)((wpf >> 4) & 1); g_gle.ert = (int)((wpf >> 5) & 1); g_gle.esp = (int)((wpf >> 8) & 15);
  sk2f(Ws, Wsr, x, out, outr, ptab, pmax, base4, part, rcnt, M, 8);
  g_gle = GleEpi{};
}
"""
  shared = _aly_bfp_CUDA_SRC.replace('@@MBAR@@', _aly_bfp_MBAR_HELPERS).replace('@@BODY@@', '')
  return shared + _aly_bfp_MAP_SRC + s

def _gle_escoff(s):
  a, b = s.index(_ESC_HEAD), s.index(_ESC_TAIL)
  assert s.count(_ESC_HEAD) == 1 and s.count(_ESC_TAIL) == 1 and a < b < a + 4000
  s = s[:a] + _ESC_NEW + s[b:]
  assert s.count('NW + (COMP ? NESC : 0)') == 6
  return s.replace('NW + (COMP ? NESC : 0)', 'NW')

def _gle_ext():
  esc = 1 if GLE_ESCOFF else 0
  if esc not in _GLE_EXTS:
    source = _gle_source()
    if esc:
      source = _gle_escoff(source)
    tag = _hashlib.md5(source.encode()).hexdigest()[:12]
    source = source.replace('sk2_kernel', 'sk2_kernel_gle' + tag).replace('launch_sk2', 'launch_sk2_gle' + tag).replace('void sk2(', 'void sk2_gle' + tag + '(').replace('  sk2(Ws,', '  sk2_gle' + tag + '(Ws,').replace('void sk2f(', 'void sk2f_gle' + tag + '(').replace('  sk2f(Ws,', '  sk2f_gle' + tag + '(Ws,')
    cpp = r"""void gle_o(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, torch::Tensor s, torch::Tensor a, torch::Tensor b, torch::Tensor a2, torch::Tensor p, torch::Tensor uv, torch::Tensor part, torch::Tensor uvf);
void gle_pr(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab, int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, torch::Tensor x32, torch::Tensor w32, int64_t wpf);
void sk2_set_pdl(int64_t n);
"""
    _GLE_EXTS[esc] = load_inline('gle_o_' + tag, '#include <torch/extension.h>\n' + cpp, cuda_sources=source, functions=['gle_o', 'gle_pr', 'sk2_set_pdl'], no_implicit_headers=True, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'], verbose=False)
  return _GLE_EXTS[esc]

@triton.jit
def _gle_carry(PO, S, ALPHA, BETA, ALPHA2, t, cols, r1, ROWS1: tl.constexpr):
  p = tl.load(PO + t * 8192 + cols).to(tl.float32)
  s = tl.load(S + t * 8192 + cols)
  gw1 = tl.load(ALPHA + cols).to(tl.float32) / 0.3
  b = tl.sigmoid(gw1)
  a = tl.sqrt(tl.maximum(tl.sigmoid(-gw1) * (1.0 + b), 0.001))
  bn = (p * r1).to(tl.bfloat16).to(tl.float32)
  if ROWS1:
    ns = tl.fma(b, bn, a * s)
  else:
    ns = tl.where(cols < 4096, tl.fma(a, s, b * bn), tl.fma(b, bn, a * s))
  gw2 = tl.load(ALPHA2 + cols).to(tl.float32) / 0.3
  return tl.sqrt(tl.maximum(tl.sigmoid(-gw2) * (1.0 + tl.sigmoid(gw2)), 0.001)) * ns

@triton.jit
def _ert_nap(n):
  return tl.inline_asm_elementwise(r"""{
 .reg .pred p;
 setp.gt.s32 p, $1, 2097152;
 @p trap;
 nanosleep.u32 64;
 add.s32 $0, $1, 1;
}""", '=r,r', [n], dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _gle_route(POOLED, LOGITS, PART, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, RT, PO, S, ALPHA, BETA, ALPHA2, S1, CNT, MODE: tl.constexpr, PARTS: tl.constexpr, NCH: tl.constexpr, TT: tl.constexpr, RTR: tl.constexpr=0, ERT: tl.constexpr=0):
  t = tl.program_id(0)
  kind = tl.program_id(1)
  k8 = tl.arange(0, 8)
  cta = tl.arange(0, 256)
  q = tl.sum(tl.load(PART + (cta[:, None] * T + t) * 8 + k8[None, :]), 0)
  q0 = tl.sum(tl.where(k8 == 0, q, 0.0), 0)
  q1 = tl.sum(tl.where(k8 == 1, q, 0.0), 0)
  q2 = tl.sum(tl.where(k8 == 2, q, 0.0), 0)
  q3 = tl.sum(tl.where(k8 == 3, q, 0.0), 0)
  r1 = tl.rsqrt(q0 / 8192.0 + 1e-08)
  r2 = tl.rsqrt((q1 + 2.0 * r1 * q2 + r1 * r1 * q3) / 8192.0 + 1e-05)
  if kind > PARTS:
    cc = ((kind - PARTS - 1) * TT + t) * (8192 // (NCH * TT)) + tl.arange(0, 8192 // (NCH * TT))
    for tok in tl.static_range(TT):
      r1t = tl.rsqrt(tl.sum(tl.load(PART + (cta * TT + tok) * 8), 0) / 8192.0 + 1e-08)
      tl.store(S1 + tok * 8192 + cc, _gle_carry(PO, S, ALPHA, BETA, ALPHA2, tok, cc, r1t, TT == 1))
  elif kind < PARTS:
    c = tl.arange(0, 4096)
    oc = kind * (4096 // PARTS) + tl.arange(0, 4096 // PARTS)
    gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
    _gdc_wait()
    _gdc_launch()
    pooled = (tl.load(POOLED + t * 4096 + c).to(tl.float32) + tl.load(POOLED + (T + t) * 4096 + c).to(tl.float32) * r1) * r2
    inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05)
    if PARTS == 1:
      vals = pooled
    else:
      vals = (tl.load(POOLED + t * 4096 + oc).to(tl.float32) + tl.load(POOLED + (T + t) * 4096 + oc).to(tl.float32) * r1) * r2
    tl.store(XOUT + t * 4096 + oc, (vals * inv * gpre).to(tl.bfloat16))
  else:
    e = tl.arange(0, 256)
    bias = tl.load(BIAS + e)
    ls = tl.load(LS)
    q4 = tl.sum(tl.where(k8 == 4, q, 0.0), 0)
    q5 = tl.sum(tl.where(k8 == 5, q, 0.0), 0)
    q6 = tl.sum(tl.where(k8 == 6, q, 0.0), 0)
    tail = q4 + 2.0 * r1 * q5 + r1 * r1 * q6
    if ERT:
      pe = e // 8 * 1024 + e % 8
      pu = LOGITS + pe + t * 8
      pv = LOGITS + pe + (T + t) * 8
      u0 = tl.load(pu, volatile=True)
      u1 = tl.load(pu + 256, volatile=True)
      u2 = tl.load(pu + 512, volatile=True)
      u3 = tl.load(pu + 768, volatile=True)
      v0 = tl.load(pv, volatile=True)
      v1 = tl.load(pv + 256, volatile=True)
      v2 = tl.load(pv + 512, volatile=True)
      v3 = tl.load(pv + 768, volatile=True)
      nn = tl.sum(((u0 != u0) | (u1 != u1) | (u2 != u2) | (u3 != u3) | (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3)).to(tl.int32), 0)
      nsp = nn * 0
      while nn > 0:
        nsp = _ert_nap(nsp)
        u0 = tl.load(pu, volatile=True)
        u1 = tl.load(pu + 256, volatile=True)
        u2 = tl.load(pu + 512, volatile=True)
        u3 = tl.load(pu + 768, volatile=True)
        v0 = tl.load(pv, volatile=True)
        v1 = tl.load(pv + 256, volatile=True)
        v2 = tl.load(pv + 512, volatile=True)
        v3 = tl.load(pv + 768, volatile=True)
        nn = tl.sum(((u0 != u0) | (u1 != u1) | (u2 != u2) | (u3 != u3) | (v0 != v0) | (v1 != v1) | (v2 != v2) | (v3 != v3)).to(tl.int32), 0)
      poison = tl.full([256], float('nan'), dtype=tl.float32)
      tl.store(pu, poison)
      tl.store(pu + 256, poison)
      tl.store(pu + 512, poison)
      tl.store(pu + 768, poison)
      tl.store(pv, poison)
      tl.store(pv + 256, poison)
      tl.store(pv + 512, poison)
      tl.store(pv + 768, poison)
    else:
      _gdc_wait()
    _gdc_launch()
    tl.store(RT + t, r1)
    tl.store(RT + T + t, tail)
    if RTR:
      if ERT:
        lu = u0 + u1 + u2 + u3
        lv = v0 + v1 + v2 + v3
      else:
        pe = e // 8 * 1024 + e % 8
        tu = t * 8
        tv = (T + t) * 8
        lu = tl.load(LOGITS + pe + tu) + tl.load(LOGITS + pe + 256 + tu) + tl.load(LOGITS + pe + 512 + tu) + tl.load(LOGITS + pe + 768 + tu)
        lv = tl.load(LOGITS + pe + tv) + tl.load(LOGITS + pe + 256 + tv) + tl.load(LOGITS + pe + 512 + tv) + tl.load(LOGITS + pe + 768 + tv)
      logit = (lu + lv * r1) * r2
    else:
      logit = (tl.load(LOGITS + t * 256 + e) + tl.load(LOGITS + (T + t) * 256 + e) * r1) * r2
    sc = tl.sigmoid(logit * 0.1767766952966369)
    sel = sc + bias
    if MODE != 2:
      bits = sel.to(tl.uint32, bitcast=True)
      ordered = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648).to(tl.uint32)
      packed = ordered.to(tl.uint64) << 32 | (255 - e).to(tl.uint64)
      if MODE == 0:
        picked = tl.topk(packed, 8)
      else:
        sorted_values = tl.sort(packed, descending=True)
        picked = tl.gather(sorted_values, k8, 0)
      ids = (255 - (picked & 255)).to(tl.int32)
      wv = tl.gather(sc, ids, 0)
    else:
      ids = tl.zeros([8], dtype=tl.int32)
      wv = tl.zeros([8], dtype=tl.float32)
      for k in tl.static_range(8):
        idx = tl.argmax(sel, 0)
        val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
        ids = tl.where(k8 == k, idx, ids)
        wv = tl.where(k8 == k, val, wv)
        sel = tl.where(e == idx, float('-inf'), sel)
    wv = wv / (tl.sum(wv, 0) + 1e-15)
    tl.store(IDS + t * 8 + k8, ids)
    lid = (ids - ls + 256) % 256
    tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
    tl.store(WTS + t * 8 + k8, wv)

def _gle_frt(xb, x32, state, nrt=0, ert=0):
  bst = state['bfp']
  m = xb.shape[0]
  dev = xb.device
  if 'fused_part' not in bst:
    bst['fused_part'] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
    bst['fused_cnt'] = torch.zeros(32, dtype=torch.int32, device=dev)
  if ert and 'ert_cnt' not in bst:
    bst['ert_cnt'] = torch.zeros(64, dtype=torch.int32, device=dev)
  if ert and 'ert_part' not in bst:
    bst['ert_part'] = torch.full((32 * 4 * 32 * 8,), float('nan'), dtype=torch.float32, device=dev)
  pci, pstream, ptab_, ppmax, pb4, _ = bst['sk2']['pooler']
  pooled = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
  logits = torch.empty((m, 256), device=dev, dtype=torch.float32)
  _aly__bfp_pdl(m)
  ext = _gle_ext()
  ext.sk2_set_pdl(_aly_bfp_SK2_PDL)
  ext.gle_pr(pstream, bst['sk2']['router'][1], xb, pooled, logits, ptab_, ppmax, pb4, bst['ert_part'] if ert else bst['fused_part'], bst['ert_cnt'] if ert else bst['fused_cnt'], m, x32, state['router_fp32'], int(GLE_ILV) | (16 if nrt else 0) | (32 if ert else 0) | (256 * int(GLE_ESP) if ert else 0))
  return pooled, logits

def _pool_router_fp32(h, hr, T, state, ppick):
  if GLE_FRT and T <= 8 and hr is not None and ppick in ('bfp', 'bfpf') and state.get('bfp') is not None and state.get('router_fp32') is not None and hr.is_contiguous() and h.is_contiguous():
    return _gle_frt(h, hr, state), -1
  return _pool_router_split(h, hr, T, state, ppick)

def _gle_o_choice(state, T):
  bst = state.get('bfp')
  if bst is None or not bst.get('sm90'):
    return False
  ch = bst.get('choice', {}).get(('o', T)) or _aly_bfp__nearby_choice('o', T, bst) or _aly_bfp__static_choice('o', T, bst)
  return ch[0] == 'sk2' and _aly_bfp__sk2_name('o', T) == _aly_bfp_SK2_PICK['o', 8]

def _gle_after_attention(data, state, o_in, gate, T):
  dev = o_in.device
  f32 = dict(device=dev, dtype=torch.float32)
  g = state['graft']
  bst = state['bfp']
  ci, stream, tab, pmax, b4, n_rows = bst['sk2'][_aly_bfp__sk2_name('o', T)]
  P = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  uv = torch.empty((2 * T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  uvf = torch.empty((2 * T, _aly_HIDDEN), **f32)
  part = torch.empty((256 * T * 8,), **f32)
  rt = torch.empty((2, T), **f32)
  nch = GLE_RC.get(T, GLE_RC.get(str(T), 0))
  s1 = torch.empty((T, _aly_HIDDEN), **f32)
  _aly__bfp_pdl(T)
  ext = _gle_ext()
  ext.sk2_set_pdl(_aly_bfp_SK2_PDL)
  ext.gle_o(stream, o_in, P, tab, pmax, b4, T, data['stream'], g['gate1'], g['gate1'], g['gate2'], state['g_preffn'], uv, part, uvf)
  rtr = bool(GLE_RTR and _GLE_RTR_OK and GLE_FRT)
  ert = bool(rtr and GLE_ERT and _GLE_ERT_OK)
  _GLE_ERT_RUNS[0] += int(ert)
  pooled, logits = _gle_frt(uv, uvf, state, rtr, ert)
  ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
  wts = torch.empty((T, 8), **f32)
  xm = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
  _graft_al(pooled, logits, xm, ids, wts, lids, part, rt)
  _gle_route[T, SL_TILE_CONFIG[T][1] + 1 + nch](pooled, (bst['ert_part'] if ert else bst['fused_part']) if rtr else logits, part, T, state['bias'], state['g_preexp'], ids, wts, xm, data['local_start'], lids, rt, P, data['stream'], g['gate1'], g['gate1'], g['gate2'], s1, MODE=SL_ROUTE_CONFIG[T][1], PARTS=SL_TILE_CONFIG[T][1], NCH=nch, TT=T, RTR=int(rtr), ERT=int(ert), CNT=bst['ert_cnt'][32:] if ert else bst['fused_cnt'], num_warps=SL_TILE_CONFIG[T][0], launch_pdl=True)
  m = torch.empty((T, _aly_D_EXPERT), device=dev, dtype=torch.bfloat16)
  mx = _aly__moe(T, state)
  mx.okc_set_pdl(1 if _aly__pdl(T) else 0)
  for m0 in range(0, T, _aly__MA_MMAX):
    m1 = min(T, m0 + _aly__MA_MMAX)
    mx.okc_run(state['ma_w'], state['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state['nsm'])
  U, S = _aly_dense(m, state['unpool_slice'], T, state, 'un')
  if S != 1 or U.dtype != torch.bfloat16:
    raise RuntimeError('gle: BF16 sliced unpooler expected')
  s2 = torch.empty((T, _aly_HIDDEN), **f32)
  out = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
  nw, bc = SL_CLUSTER_CONFIG[T]
  _sl_cluster_finish[T, 8192 // bc](U, T, s1, rt[1], g['gate2'], g['w_post2'], g['w_pre2'], s2, out, BC=bc, num_warps=nw, launch_pdl=True)
  return out, s2, ids

def _gle_serves(state, gate, T):
  """the GLE T 1 path serves this call (its prepare-time state and picks are all in place)"""
  if GLE_T.get(T, GLE_T.get(str(T), False)) and GLE_RC.get(T, 0) > 0 and gate is None and _aly__pdl(T) and 'graft' in state and state.get('compose_graft_enabled', {}).get(T, True) and T in SL_TILE_CONFIG and T in SL_CLUSTER_CONFIG:
    mmp = state.get('mm_pick', {})
    ppick = mmp.get((T, 'pr'), mmp.get((_aly__bucket(T), 'pr'), False))
    opick = mmp.get((T, 'o'), mmp.get((_aly__bucket(T), 'o'), False))
    moe = _pick_expert_backend(state['moe_pick'].get(T, state['moe_pick'].get(_aly__bucket(T), 'agent')), marlin_available=state['bank'] is not None, agent_available=state['ma_ok'])
    gw = state.get('g_preffn')
    if ppick in ('bfp', 'bfpf') and opick == 'bfp' and moe == 'agent' and state.get('bfp') is not None and state.get('router_fp32') is not None and state.get('router_fp32_ext') is not None and gw is not None and gw.dtype == torch.bfloat16 and gw.numel() == _aly_HIDDEN and gw.is_contiguous() and _gle_o_choice(state, T):
      return True
  return False
# ---- RTR / ERT / B1X T 1 variants, V32Q check: each on only after its prepare-time validation
GLE_RTR = 1
_GLE_RTR_OK = False

def _gle_rtr_validate(st):
  global _GLE_RTR_OK
  _GLE_RTR_OK = False
  try:
    bst = st['bfp']
    dev = st['router_fp32'].device
    g = torch.Generator(device=dev).manual_seed(4247)
    xb = (torch.randn((2, _aly_HIDDEN), generator=g, device=dev) * 0.05).to(torch.bfloat16)
    x32 = torch.randn((2, _aly_HIDDEN), generator=g, device=dev) * 0.05
    p0, l0 = _gle_frt(xb, x32, st, 0)
    torch.cuda.synchronize()
    p0, l0 = p0.clone(), l0.clone()
    p1, _ = _gle_frt(xb, x32, st, 1)
    torch.cuda.synchronize()
    q = bst['fused_part'].view(32, 4, 32, 8)
    lp = (q[:, 0] + q[:, 1] + q[:, 2] + q[:, 3])[:, :2].permute(1, 0, 2).reshape(2, 256)
    _GLE_RTR_OK = bool(torch.equal(lp, l0) and torch.equal(p1, p0))
  except Exception as ex:
    print('RTR validate error:', repr(ex)[:200], flush=True)
  print(f'RTR validate: {_GLE_RTR_OK} (GLE_RTR {GLE_RTR})', flush=True)
GLE_ERT = 1
GLE_ESP = 4
_GLE_ERT_OK = False
_GLE_ERT_RUNS = [0]
_ERT_CUDA_EDITS = ('const int OFF = ilv ? (ep.ilv == 2 ? P : PER - 1) : 0;', 'const int OFF = ilv ? (ep.ilv == 2 ? P : PER - 1) : 0; const bool front = ilv && ep.ert; const int EP = (front && ep.esp > 1 && P + 3 * ep.esp < nstt) ? ep.esp : 1;'), ('const bool isr = ilv ? (st % PER == OFF) : (FUSE && st >= nst);', 'const bool isr = front ? (st >= P && (st - P) % EP == 0 && st < P + 4 * EP) : ilv ? (st % PER == OFF) : (FUSE && st >= nst);'), ('const int ps = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;', 'const int ps = front ? (st <= P ? st : st - min(4, (st - P - 1) / EP + 1)) : ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;'), ('(ilv ? st / PER : st - nst) * 512', '(front ? (st - P) / EP : ilv ? st / PER : st - nst) * 512'), ('if (ilv && st % PER == OFF) {', 'if (front ? (st >= P && (st - P) % EP == 0 && st < P + 4 * EP) : (ilv && st % PER == OFF)) {'), ('if (ilv ? (st % PER == OFF) : (FUSE && st >= nst)) {', 'if (front ? (st >= P && (st - P) % EP == 0 && st < P + 4 * EP) : ilv ? (st % PER == OFF) : (FUSE && st >= nst)) {'), ('const int psq = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;', 'const int psq = front ? (st <= P ? st : st - min(4, (st - P - 1) / EP + 1)) : ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;'), (r"""if (lane < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp, mine);
      if constexpr (COMP) mbar_wait(cbar, 0);""", r"""if (!front && lane < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp, mine);
      if constexpr (COMP) mbar_wait(cbar, 0);"""), ('      continue;\n    }\n', r"""      if (front && st == P + 3 * EP) {
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
          for (int d = 16; d; d >>= 1) afi[t] += __shfl_xor_sync(0xffffffffu, afi[t], d);
        float mine = afi[0];
#pragma unroll
        for (int t = 1; t < 8; ++t) mine = lane == t ? afi[t] : mine;
        if (lane < M) asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp), "f"(mine) : "memory");
        if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      continue;
    }
"""), ('    __shared__ int s_rlast;\n', r"""    if (ep.ert && !front && tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(rcnt + 32) : "memory");
    __shared__ int s_rlast;
""")

def _gle_ert_close(a, b, ref):
  if not a.is_floating_point():
    if torch.equal(b, ref):
      return torch.equal(a, ref)
    return torch.equal(a, ref) or torch.equal(a, b)
  a, b, ref = a.float(), b.float(), ref.float()
  if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()) and bool(torch.isfinite(ref).all())):
    return False
  band = 4 * max(float((b - ref).abs().max()), 2.0 ** (-6) * float(ref.abs().max()))
  return float((a - ref).abs().max()) <= band

def _gle_ert_validate(st):
  global _GLE_ERT_OK
  _GLE_ERT_OK = False
  try:
    if not _GLE_RTR_OK:
      raise RuntimeError('RTR not validated')
    dev = st['qkv'].device
    bst = st['bfp']
    g = torch.Generator(device=dev).manual_seed(4251)
    d1 = {'stream': torch.randn(1, _aly_HIDDEN, generator=g, device=dev), 'local_start': torch.zeros(1, dtype=torch.int32, device=dev), 'config': {'q_len': 1}}
    o_in = (torch.randn(1, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    outs, runs = [], []
    for on in (False, False, True, True):
      _GLE_ERT_OK = on
      if 'fused_part' in bst:
        bst['fused_part'].fill_(float('nan'))
      n0 = _GLE_ERT_RUNS[0]
      r = _aly__after_attention(d1, st, o_in, None, 1)
      torch.cuda.synchronize()
      runs.append(_GLE_ERT_RUNS[0] - n0)
      outs.append([x.clone() for x in (r if isinstance(r, (tuple, list)) else (r,)) if torch.is_tensor(x)])
    _GLE_ERT_OK = False
    cnt = int(bst['ert_cnt'][32].item())
    n = len(outs[0])
    ok = n > 0 and all((len(o) == n for o in outs)) and runs == [0, 0, 1, 1] and cnt == 0
    ok = ok and 'ert_part' in bst and bool(torch.isnan(bst['ert_part']).all())
    ok = ok and all((_gle_ert_close(outs[k][i], outs[1][i], outs[0][i]) for k in (2, 3) for i in range(n)))
    print(f'ERT validate: runs {runs} counter {cnt} off/off bit-equal {([bool(torch.equal(a, b)) for a, b in zip(outs[0], outs[1])] if n else [])}', flush=True)
    _GLE_ERT_OK = bool(ok)
  except Exception as ex:
    _GLE_ERT_OK = False
    print('ERT validate error:', repr(ex)[:200], flush=True)
  print(f'ERT validate: {_GLE_ERT_OK} (GLE_ERT {GLE_ERT})', flush=True)
GLE_B1X = True
_GLE_W_CUR = None

def _gle_b1x_source():
  s = _SL_GLUE_CUDA
  for old, new in ((r"""float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N];
  __shared__ float partials[3][NW];""", r"""float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N],nsx[N];
  __shared__ float partials[4][NW];"""), (r"""    if constexpr(POST) glb<V>(a.post+col,post+r*V);
""", r"""    if constexpr(POST || ROUTER) glb<V>(a.post+col,post+r*V);
"""), ('        float bn=gb(gm(b[k],r1));\n', r"""        float bn=gb(gm(b[k],r1));
        if constexpr(ROUTER) {
          float bx=gm(b[k],r1);
          nsx[k]=(SLICED || (PRELOADED_BASE && col<4096)) ? gf(alpha[k],s[k],gm(beta[k],bx)) : gf(beta[k],bx,gm(alpha[k],s[k]));
        }
"""), (r"""  float r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);
""", r"""  float r2, r2x=0.f;
  if constexpr(ROUTER) {
    float zs;
    r2=gr(cluster_squares_triple<NW>(ns,masked,nsx,partials[1],partials[2],partials[3],cluster,rank,tail,zs),1.e-5f);
    r2x=gr(zs,1.e-5f);
  } else {
    r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);
  }
"""), (r"""template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
""", r"""template<int NW,int N>
__device__ __forceinline__ float cluster_squares_triple(const float (&x)[N], const float (&y)[N], const float (&z)[N],
    float* sm, float* smy, float* smz, cg::cluster_group cluster, int rank, float& tail, float& zsum) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sx=butterfly(local_squares(x),16);
  float sy=butterfly(local_squares(y),16);
  float sz=butterfly(local_squares(z),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* px=cluster.map_shared_rank(sm,dst);
      volatile float* py=cluster.map_shared_rank(smy,dst);
      volatile float* pz=cluster.map_shared_rank(smz,dst);
      px[rank*warps_per_cta+warp]=sx;
      py[rank*warps_per_cta+warp]=sy;
      pz[rank*warps_per_cta+warp]=sz;
    }
  }
  cluster.sync();
  tail=butterfly(smy[lane&(NW-1)],NW/2);
  zsum=butterfly(smz[lane&(NW-1)],NW/2);
  return butterfly(sm[lane&(NW-1)],NW/2);
}
template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
"""), (r"""      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);
""", r"""      if constexpr(ROUTER) {
        float hx[V];
        #pragma unroll
        for(int j=0;j<V;j++) hx[j]=gm(gm(nsx[r*V+j],r2x),ga(1.f,post[r*V+j]));
        gsf<V>(a.router+row*8192+col,hx);
      }
"""), (r"""void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),""", r"""void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router,TV w) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)w.data_ptr(),(const BF*)pre.data_ptr(),""")):
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new, 1)
  return s

@_lru_cache(None)
def _gle_b1x_module():
  from tvm_ffi.cpp import load_inline as _tvm_load_inline
  src = _gle_b1x_source()
  return _tvm_load_inline(name='gle_b1x_' + _hashlib.md5(src.encode()).hexdigest()[:12], cuda_sources=src, functions=['b1'], extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'])

class _GleB1x:

  def __init__(self, base):
    self.base = base

  def b1(self, branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, write_router):
    if write_router and GLE_B1X and _GLE_W_CUR is not None:
      return _gle_b1x_module().b1(branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, True, _GLE_W_CUR)
    return self.base.b1(branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, write_router)

def _sl_cluster_module():
  return _GleB1x(_sl_tail_module())

def _gle_w_cur_set(state):
  """B1X: the pre-FFN norm weight the T 1 tail reads (None unless BF16, contiguous, HIDDEN long)"""
  global _GLE_W_CUR
  gw = state.get('g_preffn')
  _GLE_W_CUR = gw if gw is not None and gw.dtype == torch.bfloat16 and gw.numel() == _aly_HIDDEN and gw.is_contiguous() else None

def _pin_graft_t1_t8(st):
  """graft after-attention always on at T 1 and 8"""
  cge = st.setdefault('compose_graft_enabled', {})
  for T in (1, 8):
    cge[T] = True

def _v32q_plan(lt, weight, plans, status):
  try:
    n, k = weight.shape
    layouts = _graft_layouts(lt, 256, n, k, 'tn', 1, True)
    a, h = _GraftAlgo(), _GraftHeur()
    code = lt.lib.cublasLtMatmulAlgoInit(lt.handle, 68, 0, 14, 14, 0, 0, _GRAFT_QKV256['id'], _C.byref(a))
    if not code:
      for name, attr, ctype in _GRAFT_QKV256_ATTRS:
        v = ctype(_GRAFT_QKV256[name])
        lt.call('cublasLtMatmulAlgoConfigSetAttribute', _C.byref(a), attr, _C.byref(v), _C.sizeof(v))
      code = lt.lib.cublasLtMatmulAlgoCheck(lt.handle, lt.desc, *layouts, layouts[2], _C.byref(a), _C.byref(h))
    status['qkv32', 256] = code, h.workspaceSize
    _V32Q_PICK['pin'] = f'code {code} ws {h.workspaceSize}'
    if not code and h.workspaceSize <= lt.workspace.numel():
      plans['qkv32', 256] = _GraftPlan(lt=lt, layouts=layouts, algo=a, weight=weight, n=n, fp32=True)
  except Exception as ex:
    _V32Q_PICK['error'] = repr(ex)[:120]

def _v32q_chk():
  global _V32Q_ATT, V32Q_QR
  dev = torch.device('cuda')
  g = torch.Generator(device=dev).manual_seed(4246)
  one = torch.ones((), dtype=torch.float32, device=dev)
  ok, out, qr = True, [], V32Q_QR
  V32Q_QR = 0
  try:
    B, L = 32, 8
    for ctx, P in ((2500, 1), (300, 1), (2500, 64)):
      cfg = dict(batch=B, q_len=L, tokens=B * L, num_q_heads=16, num_kv_heads=2, head_dim=64, page_size=P, window=2048, rope_theta=500000.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
      per = (ctx + L + P - 1) // P
      pt = torch.randperm(B * per, generator=g, device=dev).to(torch.int32).view(B, per)
      pos = ctx + torch.arange(L, device=dev)
      loc = (pt.long()[:, pos // P] * P + pos % P).reshape(-1)
      kc, vc = (torch.randn((B * per, P, 2, 64), generator=g, device=dev).to(torch.float8_e4m3fn) for _ in range(2))
      y = torch.randn((B * L, 2304), generator=g, device=dev)
      yb = y.to(torch.bfloat16)
      runs = []
      for r, a in enumerate((yb.float(), yb.float(), y)):
        d = {'config': cfg, 'qkv': a.view(torch.bfloat16) if r else yb, 'seq_lens': torch.full((B,), ctx, dtype=torch.int32, device=dev), 'cache_loc': loc, 'k_cache': kc.clone(), 'v_cache': vc.clone(), 'page_table': pt, 'k_scale': one, 'v_scale': one}
        _V32Q_ATT = a
        try:
          o = _aly__launch7(d, pdl=_aly__pdl(B * L)).float()
        finally:
          _V32Q_ATT = None
        torch.cuda.synchronize()
        kv = torch.cat([d[k].view(torch.uint8).reshape(-1, 128)[loc] for k in ('k_cache', 'v_cache')])
        runs.append((o, kv, _V32Q_USED))
      (o0, kv0, u0), (o1, kv1, u1), (o2, kv2, u2) = runs
      s = max(float(o0.abs().mean()), 1e-06)
      d1, d2 = float((o1 - o0).abs().mean()) / s, float((o2 - o0).abs().mean()) / s
      f0, f2 = (k.view(torch.float8_e4m3fn).float() for k in (kv0, kv2))
      far = int(((f2 - f0).abs() > 0.13 * torch.maximum(f2.abs(), f0.abs()) + 2.0 ** (-7)).sum())
      good = not u0 and u1 and u2 and torch.equal(kv0, kv1) and d1 <= 0.1 * d2 and 0 < d2 < 0.02 and far == 0 and bool(torch.isfinite(o2).all())
      ok = ok and good
      out.append(f'ctx{ctx} p{P}: used {u0}/{u1}/{u2} kv eq {torch.equal(kv0, kv1)} d {d1:.1e}/{d2:.1e} far {far} ok {good}')
  finally:
    V32Q_QR = qr
  return ok, '; '.join(out)

def _v32q_validate(st):
  global V32Q
  if not V32Q:
    return
  ok, msg = False, ''
  plans = st.get('graft_lt', {})
  try:
    p32, p16 = plans.get(('qkv32', 256)), plans.get(('qkv', 256))
    msg = f"plans {p32 is not None}/{p16 is not None} att_ok {bool(st.get('att_ok'))}"
    if p32 is not None and p16 is not None and st.get('att_ok'):
      W = p32['weight']
      x = torch.randn((256, W.shape[1]), generator=torch.Generator(device=W.device).manual_seed(4245), device=W.device).to(torch.bfloat16)
      y, yb = _graft_lt_run(x, p32), _graft_lt_run(x, p16).float()
      ref = (x[:32].double() @ W.double().T).float()
      e = float(((y[:32] - ref).abs() - ref.abs() * 0.0001).max())
      fp = float((y != y.to(torch.bfloat16).float()).float().mean())
      good = y.dtype == torch.float32 and bool(torch.isfinite(y).all()) and e <= 0.0002 and fp > 0.9 and bool(((y - yb).abs() <= y.abs() * 2.0 ** (-8) + 0.0001).all())
      msg = f'producer err {e:.1e} fp32 {fp:.3f} ok {good}'
      if good:
        ok, m2 = _v32q_chk()
        msg += '; ' + m2
  except Exception as ex:
    msg += ' error ' + repr(ex)[:160]
    ok = False
  if not ok:
    V32Q = 0
    plans.pop(('qkv32', 256), None)
  print(f'V32Q validate: {ok} {msg} plan {_V32Q_PICK}', flush=True)

def _pin_graft_t128_t256(st):
  """graft after-attention always on at T 128 and 256, whatever the compose timer picked"""
  cge = st.setdefault('compose_graft_enabled', {})
  flips = [T for T in (128, 256) if not cge.get(T, True)]
  for T in (128, 256):
    cge[T] = True
  print(f'[fin2] compose pin T 128/256 (timer had graft off at {flips})', flush=True)
# ---- DFM data-flag MoE build (T 16); MG: prepare of both kernel sets, the set-1 loads (_MG_A)
_DFM_SEG = '__device__ void skinny_ring_ws(const Params& p', '__device__ void ws_helper('
_DFM_HUNKS = [(None, '#define OKC_NOLOAD 0\n', r"""#define OKC_NOLOAD 0
#ifndef OKC_DF
#define OKC_DF 0
#endif
#define INTER_SENT_ROWS 128
"""), (None, 'constexpr int X1P = 512 + 8;', r"""#if OKC_DF
__device__ __forceinline__ uint32_t df_bad(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t b = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) b |= (uint32_t)(((w[i] & 0xFFFFu) == 0xFFFFu) | ((w[i] >> 16) == 0xFFFFu));
  return b;
}
__device__ __forceinline__ void load_x_inter_df(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const bool act = g < cnt;
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(st + (act ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0;; ++spin) {
    uint32_t bad = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = act ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = act ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      bad |= df_bad(x[2 * c]) | df_bad(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, bad != 0)) break;
    if (spin == (1 << 22)) __trap();
    __nanosleep(32);
  }
}
#endif
constexpr int X1P = 512 + 8;"""), (_DFM_SEG, r"""      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);""", r"""#if OKC_DF
      if (PB) {
        load_x_inter_df(p, S, j, lane, warp, x0);
      } else {
        load_x_regs<PB>(p, S, j, lane, warp, x0);
      }
#else
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif"""), (None, 'if (q == nA - 1) {', 'if (!OKC_DF && q == nA - 1) {'), (None, '#if OKC_WGS && OKC_WGSFINSS\n', r"""#if OKC_DF && !OKC_WGS
  {
    const int rows = min(INTER_SENT_ROWS, p.M * 8);
    uint4* ip = reinterpret_cast<uint4*>(p.inter);
    for (int i = blockIdx.x * NT + tid; i < rows * (ID / 8); i += gridDim.x * NT) ip[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
#endif
#if OKC_WGS && OKC_WGSFINSS
"""), (None, r"""  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
""", r"""  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_DF
  p.inter += (size_t)INTER_SENT_ROWS * 4096;
  TORCH_CHECK(p.M <= 16 && scratch[2].numel() >= (size_t)2 * INTER_SENT_ROWS * 4096, "v1d1 df: MID (M <= 16) only");
#endif
""")]

def _dfm_apply(src):
  for seg, old, new in _DFM_HUNKS:
    a, b = 0, len(src)
    if seg is not None:
      if src.count(seg[0]) != 1 or src.count(seg[1]) != 1 or not src.index(seg[0]) < src.index(seg[1]):
        raise ValueError('dfm segment ' + seg[0][:40])
      a, b = src.index(seg[0]), src.index(seg[1])
    if src[a:b].count(old) != 1:
      raise ValueError('dfm anchor ' + old[:60])
    src = src[:a] + src[a:b].replace(old, new) + src[b:]
  return src
try:
  _aly__MA_ALT_SRCS['moe_helper0_df'] = _dfm_apply(_aly__MA_ALT_SRCS['moe_helper0'])
  _DFM_ERR = None
except Exception as _dfm_ex:
  _DFM_ERR = repr(_dfm_ex)[:200]
_MA_DF_M = (16,)
_MA_DF_MODE = 'df'
_DFM_PREBUILD = ('df',)

def _dfm_defines(mode):
  return tuple(('@moe_helper0_df' if d == '@moe_helper0' else d for d in _aly_MOE_MID_DEFINES)) + (('-DOKC_DF=1',) if mode == 'df' else ())
_DFM_BUILD_ERR = {}

def _dfm_prebuild(mode):
  if _DFM_ERR is None and _aly_MOE_MID_DEFINES:
    try:
      _aly__moe_build(_dfm_defines(mode))
    except Exception as ex:
      _DFM_BUILD_ERR[mode] = repr(ex)[:200]

class _DfmExt:

  def __init__(self, module, dev):
    self._module = module
    self.inter = _aly__guarded(torch.full((256 * 4096,), -1, dtype=torch.int16, device=dev).view(torch.bfloat16))

  def __getattr__(self, name):
    return getattr(self._module, name)

  def okc_set_pdl(self, on):
    self._module.okc_set_pdl(on)

  def okc_run(self, w, scratch, *a):
    self._module.okc_run(w, [scratch[0], scratch[1], self.inter], *a)

  def __deepcopy__(self, memo):
    return self

def _dfm_check(st, ext, n=6):
  par = _set2_moe_router(16, st)
  dev = ext.inter.device
  g = torch.Generator(device=dev).manual_seed(1102)
  sent = ext.inter.view(torch.int16)[128 * 4096:]
  worst = 0.0
  for _ in range(n):
    x = torch.randn(16, 4096, generator=g, device=dev).to(torch.bfloat16)
    ids = torch.argsort(torch.rand(16, 64, generator=g, device=dev), dim=1)[:, :8].to(torch.int32)
    ids = torch.where(ids < 32, ids, torch.full_like(ids, -1)).contiguous()
    tw = torch.rand(16, 8, generator=g, device=dev)
    outs = []
    for e in (par, ext):
      o = torch.empty(16, 4096, device=dev, dtype=torch.bfloat16)
      e.okc_set_pdl(0)
      e.okc_run(st['ma_w'], st['ma_scratch'], x, ids, tw, o, 0, 32, st['nsm'])
      outs.append(o.float())
    torch.cuda.synchronize()
    if not bool(torch.isfinite(outs[1]).all()) or not bool((sent == -1).all()):
      return -1.0
    worst = max(worst, float((outs[1] - outs[0]).norm() / outs[0].norm().clamp_min(1e-30)))
  return worst

def _dfm_prepare(st):
  """build each DFM mode and keep it only if its check passes (relL2 <= 0.002); else the MID MoE stays"""
  st['dfm'] = {}
  if _DFM_ERR is not None or not _aly_MOE_MID_DEFINES:
    print('dfm: off, parent MID kept:', _DFM_ERR, flush=True)
    return
  for mode in _DFM_PREBUILD:
    if mode in _DFM_BUILD_ERR:
      print(f'dfm: {mode} build failed, parent MID kept:', _DFM_BUILD_ERR[mode], flush=True)
      continue
    try:
      ext = _DfmExt(_aly__ma_ext(_dfm_defines(mode) + tuple(st['ma_sfx'])), st['ma_scratch'][2].device)
      r = _dfm_check(st, ext)
    except Exception as ex:
      ext, r = None, repr(ex)[:200]
    ok = isinstance(r, float) and 0.0 <= r <= 0.002
    print(f"dfm: {mode} check {('ok' if ok else 'FAILED, parent MID kept')} relL2 {r}", flush=True)
    if ok:
      st['dfm'][mode] = ext
_MG_A = tuple((T, L) for L, tokens in ((1, range(9, 49)), (8, range(8, 33))) for T in tokens)
_MG_A_TOKENS = 8, 16, 32
_MG_A_BMOE = (*range(9, 32), *range(33, 49))

def _mg_b_moe(xm, lids, wts, T, stb):
  m = torch.empty((T, _aly_D_EXPERT), device=xm.device, dtype=torch.bfloat16)
  ext = _aly__moe(T, stb)
  ext.okc_set_pdl(1 if _pdl(T) else 0)
  for m0 in range(0, T, _aly__MA_MMAX):
    m1 = min(T, m0 + _aly__MA_MMAX)
    ext.okc_run(stb['ma_w'], stb['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, stb['nsm'])
  return m
_MG_B_AMOE = 128, 256

class _MgAMoe:

  def __init__(self, ext, w, scratch):
    self.ext, self.w, self.scratch = ext, w, scratch

  def okc_set_pdl(self, on):
    self.ext.okc_set_pdl(on)

  def okc_run(self, _w, _scratch, x, ids, wts, out, lo, nloc, grid):
    self.ext.okc_run(self.w, self.scratch, x, ids, wts, out, lo, nloc, grid)

def _mg_amoe_warm(st):
  g = torch.Generator(device='cuda').manual_seed(1234)
  for T in _MG_B_AMOE:
    xm = (torch.randn((T, _aly_D_EXPERT), generator=g, device='cuda') * 0.5).to(torch.bfloat16)
    top = torch.rand((T, 64), generator=g, device='cuda').topk(8, dim=1).indices.to(torch.int32)
    lids = torch.where(top < 32, top, torch.full_like(top, -1))
    wts = torch.rand((T, 8), generator=g, device='cuda')
    m = torch.empty((T, _aly_D_EXPERT), device='cuda', dtype=torch.bfloat16)
    ext = _MgAMoe(_moe(T), *st['_mg_a_ma'])
    ext.okc_set_pdl(0)
    for m0 in range(0, T, _aly__MA_MMAX):
      m1 = min(T, m0 + _aly__MA_MMAX)
      ext.okc_run(None, None, xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, st['nsm'])
  torch.cuda.synchronize()

def _mg_a_jobs():
  return [_att7, bfp__get_ext, _ml_build, _ag_t32_build] + [lambda t=t: _moe(t) for t in _MG_A_TOKENS]
_MG_B_PREBUILD = '_gle_ext', '_de_ext', '_router_fp32_ext'

def _mg_locked(fn):
  import threading
  lk = threading.Lock()

  def w(*a, **k):
    with lk:
      return fn(*a, **k)
  return w
for _mg_n in _MG_B_PREBUILD:
  globals()[_mg_n] = _mg_locked(globals()[_mg_n])

def _mg_prepare(weights):
  import threading
  import time as _mg_time
  global _MA_SFX
  t0 = _mg_time.time()
  _MA_SFX = _MA_SFX_IF_PRMT + ('-DOKC_W64S=1',) if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'], weights['w2_sf']) else ()
  jobs = _mg_a_jobs() + [globals()[n] for n in _MG_B_PREBUILD]
  jobs = jobs + [_d225b_build_qb, _d225b_build_ol]
  if torch.cuda.get_device_capability() == (9, 0):
    jobs = jobs + [lambda: _att231_build(8)]
  errs = []

  def run(fn):
    try:
      fn()
    except Exception as ex:
      errs.append(ex)
  ths = [threading.Thread(target=run, args=(f,)) for f in jobs]
  for th in ths:
    th.start()
  stb = _aly_prepare(dict(weights))
  t1 = _mg_time.time()
  for th in ths:
    th.join()
  t2 = _mg_time.time()
  st = _set1_prepare(dict(weights))
  st['_aly'] = stb
  try:
    stb['_d225_b'] = _d225b_prepare(weights, stb)
  except Exception as ex:
    stb['_d225_b'] = None
    print(f'D225 B donor failed: {repr(ex)[:300]}', flush=True)
  stb['_mg_a_ma'] = st['ma_w'], st['ma_scratch']
  _mg_amoe_warm(stb)
  print(f'MG prepare B {t1 - t0:.1f} s, A builds +{t2 - t1:.1f} s, A {_mg_time.time() - t2:.1f} s' + (f', A prebuild errors {len(errs)}' if errs else ''), flush=True)
  return st
# ---- DWB: T 128/256 route / boundary kernels, on only after prepare-time validation
DWB = 1
DWB_T = 128, 256
_DWB_OK = [False]

def _dwb_on(T):
  return bool(DWB) and _DWB_OK[0] and T in DWB_T

def _dwb_rows(t, esize):
  """discard.global.L2 drops whole 128-B lines: each row must start on one and fill whole ones."""
  return t.dim() == 2 and t.is_contiguous() and t.element_size() == esize and t.data_ptr() % 128 == 0 and t.shape[1] * esize % 128 == 0

@_glx.jit
def _dwb_discard(P, SEL, DEP):
  _gl.inline_asm_elementwise(r"""{
.reg .pred p;
setp.ne.b32 p, $2, 0;
@p discard.global.L2 [$1], 128;
mov.u32 $0, 0;
}""", '=r,l,r,r', [P, SEL, DEP], dtype=_gl.int32, is_pure=False, pack=1)

@triton.jit
def _dwb_discard_t(P, DEP):
  tl.inline_asm_elementwise(r"""discard.global.L2 [$1], 128;
mov.u32 $0, 0;""", '=r,l,r', [P, DEP], dtype=tl.int32, is_pure=False, pack=1)

@_glx.jit
def _dwb_row_boundary(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream, H: _gl.constexpr, F: _gl.constexpr, POST: _gl.constexpr, V: _gl.constexpr, NW: _gl.constexpr, GATE_IDENT: _gl.constexpr=True):
  _gdc_wait()
  _gdc_launch()
  row = _gl.program_id(0)
  c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
  b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)
  if POST:
    w = (1.0 + _gl.load(PostW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
    b = (b * w).to(_gl.bfloat16).to(_gl.float32)
  r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1e-08)
  b = (b * r).to(_gl.bfloat16).to(_gl.float32)
  gw = _gl.load(Alpha + c).to(_gl.float32) / 0.3
  beta = 1.0 / (1.0 + _gl.exp(-gw))
  if GATE_IDENT:
    a = _gl.sqrt(_gl.maximum(1.0 - beta * beta, 0.001))
  else:
    a = _gl.sqrt(_gl.maximum(1.0 / (1.0 + _gl.exp(gw)) * (1.0 + beta), 0.001))
  s = _gl.load(Stream + row * H + c)
  ns = a * s + beta * b
  _gl.store(NewStream + row * H + c, ns)
  r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1e-05)
  w = (1.0 + _gl.load(PreW + c).to(_gl.float32)).to(_gl.bfloat16).to(_gl.float32)
  h = ns * r * w
  _gl.store(Out + row * H + c, h)
  _gl.barrier()
  dep = (_gl.full_like(h, 0.0) + r).to(_gl.int32, bitcast=True)
  _dwb_discard(Branch + row * F + c, (c % 64 == 0).to(_gl.int32), dep)

# CHOSEN: not read (the near-tie mask it fed is deleted); a pointer argument, kept so the kernel is unchanged
@triton.jit
def _dwb_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, PACKED: tl.constexpr, CHOSEN=None, HB=None):
  t = tl.program_id(0)
  kind = tl.program_id(1)
  if EARLY:
    _gdc_launch()
  _gdc_wait()
  if not EARLY:
    _gdc_launch()
  if kind == 0:
    c = tl.arange(0, 4096)
    if SPLIT:
      pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
    else:
      pooled = tl.load(ALL + t * 4608 + c)
    gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
    rs = tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-05)
    x = pooled * rs * gpre
    tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))
    if not SPLIT:
      tl.debug_barrier()
      l0 = tl.arange(0, 128)
      dep = (tl.zeros([128], tl.float32) + rs).to(tl.int32, bitcast=True)
      _dwb_discard_t(ALL + t * 4608 + l0 * 32, dep)
      _dwb_discard_t(HB + t * 8192 + l0 * 64, dep)
  else:
    e = tl.arange(0, 256)
    if SPLIT:
      logit = tl.load(LOGITS + t * 256 + e)
    else:
      logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
    sc = tl.sigmoid(logit * 0.1767766952966369)
    sel = sc + tl.load(BIAS + e)
    k8 = tl.arange(0, 8)
    if PACKED != 0:
      bits = sel.to(tl.uint32, bitcast=True)
      ordered = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648).to(tl.uint32)
      packed = ordered.to(tl.uint64) << 32 | (255 - e).to(tl.uint64)
      if PACKED == 1:
        picked = tl.topk(packed, 8)
      else:
        sorted_values = tl.sort(packed, descending=True)
        picked = tl.gather(sorted_values, k8, 0)
      ids = (255 - (picked & 255)).to(tl.int32)
      wv = tl.gather(sc, ids, 0)
    else:
      ids = tl.zeros([8], dtype=tl.int32)
      wv = tl.zeros([8], dtype=tl.float32)
      for k in tl.static_range(8):
        idx = tl.argmax(sel, 0)
        val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
        ids = tl.where(k8 == k, idx, ids)
        wv = tl.where(k8 == k, val, wv)
        sel = tl.where(e == idx, float('-inf'), sel)
    ws = tl.sum(wv, 0)
    wv = wv / (ws + 1e-15)
    tl.store(IDS + t * 8 + k8, ids)
    lid = (ids - tl.load(LS) + 256) % 256
    tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
    tl.store(WTS + t * 8 + k8, wv)
    if not SPLIT:
      tl.debug_barrier()
      l1 = tl.arange(0, 16)
      _dwb_discard_t(ALL + t * 4608 + 4096 + l1 * 32, (tl.zeros([16], tl.float32) + ws).to(tl.int32, bitcast=True))

def _dwb_line_changed(x, ref):
  """Share of x's 128-B lines that differ from ref (a discarded dirty line reads back the older HBM bytes)."""
  xb = x.contiguous().reshape(-1).view(torch.uint8).view(-1, 128)
  rb = ref.contiguous().reshape(-1).view(torch.uint8).view(-1, 128)
  return float((xb != rb).any(1).float().mean())

def _dwb_validate(st):
  """DWB's check on this GPU (prepare, synthetic inputs only): per T in DWB_T x 2 seeds, b1 and route
    with the discards against the parent kernels on the same inputs. Every output must be bit-identical (the inputs
    the DWB kernels discard are copies, zero-filled first so a dropped dirty line reads back changed). Prints the
    share of discarded lines that read back changed (the mechanism on this GPU). Sets _DWB_OK[0]."""
  _DWB_OK[0] = False
  try:
    g = st['graft']
    dev = st['bias'].device
    ch = {'a': [], 'h': [], 'allp': []}
    for T in DWB_T:
      nw = 16 if T > 192 else 32
      for seed in (31, 32):
        gen = torch.Generator(device=dev).manual_seed(seed * 1000 + T)
        a = torch.randn((T, _aly_HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        s0 = torch.randn((T, _aly_HIDDEN), generator=gen, device=dev)
        res = []
        for k in (0, 1):
          src = a
          if k:
            src = torch.zeros_like(a)
            src.copy_(a)
          s1 = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.float32)
          h = torch.empty((T, _aly_HIDDEN), device=dev, dtype=torch.bfloat16)
          assert _dwb_rows(src, 2) and _dwb_rows(s1, 4) and _dwb_rows(h, 2)
          kern = _dwb_row_boundary if k else _graft_row_boundary
          kern[T,](src, s0, g['w_post2'], g['w_pre1'], g['gate1'], g['gate1'], h, s1, _aly_HIDDEN, _aly_HIDDEN, False, 4, nw, num_warps=nw, launch_pdl=True)
          torch.cuda.synchronize()
          res.append((s1, h, src))
        if not (torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])):
          raise RuntimeError(f'b1 output differs at T {T} seed {seed}')
        ch['a'].append(_dwb_line_changed(res[1][2], a))
        allp = torch.randn((T, 4608), generator=gen, device=dev)
        hh = torch.randn((T, _aly_HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        ls = torch.zeros(1, dtype=torch.int32, device=dev)
        res = []
        for k in (0, 1):
          ap, hb = allp, hh
          if k:
            ap, hb = torch.zeros_like(allp), torch.zeros_like(hh)
            ap.copy_(allp)
            hb.copy_(hh)
          ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
          lids = torch.empty_like(ids)
          wts = torch.empty((T, 8), dtype=torch.float32, device=dev)
          xm = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
          if k:
            assert _dwb_rows(ap, 4) and _dwb_rows(hb, 2)
            _dwb_route[T, 2](ap, ap, ap, st['bias'], st['g_preexp'], ids, wts, xm, ls, lids, SPLIT=False, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1, CHOSEN=st['bias'], HB=hb, num_warps=4, launch_pdl=True)
          else:
            _graft_route[T, 2](ap, ap, ap, st['bias'], st['g_preexp'], ids, wts, xm, ls, lids, SPLIT=False, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1, CHOSEN=st['bias'], num_warps=4, launch_pdl=True)
          torch.cuda.synchronize()
          res.append((ids, lids, wts, xm, ap, hb))
        for j, nm in enumerate(('ids', 'lids', 'wts', 'xm')):
          if not torch.equal(res[0][j], res[1][j]):
            raise RuntimeError(f'route {nm} differs at T {T} seed {seed}')
        ch['allp'].append(_dwb_line_changed(res[1][4], allp))
        ch['h'].append(_dwb_line_changed(res[1][5], hh))
    _DWB_OK[0] = True
    print('DWB validate: ok (T ' + ' / '.join(map(str, DWB_T)) + ' x 2 seeds: b1, route bit-identical); discarded lines read back changed: ' + ' '.join((f'{k} {100 * sum(v) / max(1, len(v)):.0f}%' for k, v in ch.items())), flush=True)
  except Exception as ex:
    _DWB_OK[0] = False
    print('DWB validate: FAILED, parent kernels kept:', repr(ex)[:300], flush=True)


def _rsd_route(state, tokens):
 parent = _route8_mod(state)
 if parent is not None and tokens in (16, 32):
  return state.get('_rstripe_d_module', parent)
 return parent
def _rsd_replace(src, old, new, count):
    if src.count(old) != count:
        raise ValueError(('stripe anchor', src.count(old), count, old[:70]))
    return src.replace(old, new)

def _rsd_packed_load(pointer, value, stripes, cache):
    words = 8 // stripes
    kind = {1: 'uint32_t', 2: 'uint2', 4: 'uint4'}[words]
    fields = ['packed'] if words == 1 else ['packed.' + c for c in 'xyzw'[:words]]
    load = f'{cache}(reinterpret_cast<const {kind}*>({pointer} + stripe * (KD / {stripes})) + tid)'
    lines = [f'    const {kind} packed = {load};',
             '    const uint32_t words[] = {' + ', '.join(fields) + '};',
             '#pragma unroll', f'    for (int pair = 0; pair < {words}; ++pair) {{',
             f'      const int index = stripe * {16 // stripes} + pair * 2;']
    for offset, expr in [(0, '__uint_as_float(words[pair] << 16)'),
                         (1, '__uint_as_float(words[pair] & 0xFFFF0000u)')]:
        lines.append(f'      {value}[index + {offset}] = ' + ('1.f + ' if value == 'pwv' else '') + expr + ';')
    lines.append('    }')
    return f'#pragma unroll\n  for (int stripe = 0; stripe < {stripes}; ++stripe) {{\n' + '\n'.join(lines) + '\n  }\n'

def _rsd_patch(src, stripes):
    if stripes not in (2, 4, 8):
        raise ValueError(stripes)
    # Limit this mutation to route8; the expert kernels stay exact.
    begin = src.index('template <bool STK>\n__global__ void __launch_bounds__(256)\nroute8_kernel(')
    end = src.index('__global__ void __launch_bounds__(256)\nmoe_route_norm(', begin)
    original = src[begin:end]
    s = original
    gate = '''  {
    const uint4* pwp = reinterpret_cast<const uint4*>(gpre) + tid * 2;
    const uint4 q0 = __ldg(pwp), q1 = __ldg(pwp + 1);
    const uint32_t qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pwv[2 * i] = 1.f + __uint_as_float(qa[i] << 16);
      pwv[2 * i + 1] = 1.f + __uint_as_float(qa[i] & 0xFFFF0000u);
    }
  }
'''
    s = _rsd_replace(s, gate, _rsd_packed_load('gpre', 'pwv', stripes, '__ldg'), 1)
    pooled = '''    const uint4* pp = reinterpret_cast<const uint4*>(pooled + (size_t)tok * KD) + tid * 2;
    const uint4 r0 = __ldcg(pp), r1 = __ldcg(pp + 1);
    const uint32_t ra[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(ra[i] << 16);
      v[2 * i + 1] = __uint_as_float(ra[i] & 0xFFFF0000u);
    }
'''
    s = _rsd_replace(s, pooled, _rsd_packed_load('pooled + (size_t)tok * KD', 'v', stripes, '__ldcg'), 1)
    fused = '''    const float4* pp = reinterpret_cast<const float4*>(row) + tid * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = __ldcg(pp + i);
      v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
'''
    width = 2 if stripes == 8 else 4
    per = 16 // stripes
    kind = f'float{width}'
    lines = [f'    const {kind}* pp = reinterpret_cast<const {kind}*>(row + stripe * (KD / {stripes})) + tid * {per // width};',
             '#pragma unroll', f'    for (int part = 0; part < {per // width}; ++part) {{',
             f'      const {kind} f = __ldcg(pp + part);',
             f'      const int index = stripe * {per} + part * {width};']
    lines += [f'      v[index + {i}] = f.{c};' for i, c in enumerate('xyzw'[:width])]
    lines.append('    }')
    new = f'#pragma unroll\n  for (int stripe = 0; stripe < {stripes}; ++stripe) {{\n' + '\n'.join(lines) + '\n  }\n'
    s = _rsd_replace(s, fused, new, 1)
    store = '''  uint4* dst = reinterpret_cast<uint4*>(xn + (size_t)tok * KD) + tid * 2;
  dst[0] = o[0];
  dst[1] = o[1];
'''
    words = 8 // stripes
    kind = {1: 'uint32_t', 2: 'uint2', 4: 'uint4'}[words]
    new = f'''#pragma unroll
  for (int stripe = 0; stripe < {stripes}; ++stripe) {{
    {kind}* dst = reinterpret_cast<{kind}*>(xn + (size_t)tok * KD + stripe * (KD / {stripes})) + tid;
    *dst = *reinterpret_cast<const {kind}*>((&o[0].x) + stripe * {words});
  }}
'''
    s = _rsd_replace(s, store, new, 1)
    return src[:begin] + s + src[end:]

_RSD_PARENT_NATIVE = 'cf0d447f108f41bfd518296acfbb6f1df1cc19bdb147bf51eeea4f6de87481b1'
_RSD_CHILD_NATIVE = '82724280a256a22e1ce100b5cbd278eb0dc796f43da30c880c4bc298bc12605e'
@_x9_once
def _rsd_build():
 import hashlib
 from torch.utils.cpp_extension import load_inline
 source = _ml_full_src()
 if hashlib.sha256(source.encode()).hexdigest() != _RSD_PARENT_NATIVE:
  raise RuntimeError('stripe-D parent source drift')
 source = _rsd_patch(source, 2)
 if hashlib.sha256(source.encode()).hexdigest() != _RSD_CHILD_NATIVE:
  raise RuntimeError('stripe-D child source drift')
 name = 'moe_large_' + hashlib.sha1((source + _ML_CPP_SRC).encode()).hexdigest()[:10]
 return load_inline(name=name, cpp_sources=_ML_CPP_SRC, cuda_sources=source,
  functions=['setup', 'run', 'run_routed', 'w64_recode', 'route8', 'set_fin'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
def _rsd_setup(module, weights):
 props = torch.cuda.get_device_properties(weights['w13'].device)
 module.setup(int(getattr(props, 'shared_memory_per_block_optin', 0) or 232448))
# ---- dispatch: every entry point defined once; the per-load routing and the prepare steps in the order they run
#
# load (tokens, q_len)          kernel set   path
#   D16 (16, 1), D32 (32, 1)    1            _set1_kernel_fn (50): bfp / ag_t32 projections, att7 A, moe_large / DFM MoE
#   V1  (8, 8)                  1            _set1_kernel_fn (50): b1head (sliding) or att7 A, dl_okc_moe tiny
#   D1  (1, 1)                  2            _aly_kernel_fn -> _set2_kernel_fn_base (72) -> GLE (84) when it serves
#   V16 (128, 8), V32 (256, 8)  2            _aly_kernel_fn -> _graft_kernel_fn (81) -> graft after-attention
# Set 1 loads are _MG_A (86).  Every set 2 path is gated by a prepare-time step below: a failed validation leaves
# the path off, and the call falls through to the next row (GLE -> graft -> set 2 base).


def prepare(weights):
  import threading
  r8e_th = threading.Thread(target=_r8e_build) if R8E_ON else None   # 51: R8E module, built alongside set 1 / 2
  if r8e_th is not None:
    r8e_th.start()
  st = _mg_prepare(weights)          # 86: set 2 prepare (_aly_prepare) in parallel with set 1 builds, then set 1
  _cpfd_armed()                      # 61: CPF-D (SPF) MoE path armed, else SPF_MODE = 0
  module = _rsd_build()              # 87: stripe-D route module (T 16 / 32), on the outer (set 1) state
  _rsd_setup(module, weights)
  st['_rstripe_d_module'] = module
  if r8e_th is not None:
    r8e_th.join()
  _r8e_prepare(weights, st)          # 51: R8E buffers + bit-equality check against the stripe-D route; else off
  return st


def kernel_fn(data, state):
  cfg = data['config']
  if '_aly' not in state or (cfg['tokens'], cfg['q_len']) in _MG_A:
    return _set1_kernel_fn(data, state)
  return _aly_kernel_fn(data, state['_aly'])


def _aly_prepare(weights):
  """set 2 prepare; each step may switch its own path off (validations print their verdict)"""
  _gle_ext()                         # 85: GLE extension build
  _de_ext()                          # 82: proj_dl_escape build
  st = _set2_prepare_base(weights)   # 72: weights, builds, tuner, attention self-test
  _graft_prepare(st, weights)        # 81: graft gates, pinned cuBLASLt plans
  _static_mm_pick(st)                # 81
  _compose_policy(st)                # 81: timed graft on / off per T
  _router_fp32_prepare(st)           # 83: MoE extensions per T, FP32 router extension
  _gle_rtr_validate(st)              # 85: RTR on only if bit-equal
  _gle_ert_validate(st)              # 85: ERT on only if bit-equal
  _pin_graft_t1_t8(st)               # 85
  _v32q_validate(st)                 # 85: V32Q on only if its plan validates
  _pin_graft_t128_t256(st)           # 85
  _dfm_prepare(st)                   # 86: DFM modes kept only if their check passes
  _dwb_validate(st)                  # 87: DWB on only if bit-identical
  return st


def _aly_kernel_fn(data, state):
  global _V32Q_USED
  _V32Q_USED = False                          # per-call flag read back by the V32Q check
  _glue_bind_context(data['attn_input'])      # 83: tvm_ffi glue kernels need the caller's CUDA context
  plan = _graft_qkv_plan(data, state)         # 81: T 128 / 256 with a pinned qkv plan
  if plan is not None:
    return _graft_kernel_fn(data, state, plan)
  return _set2_kernel_fn_base(data, state)


def _aly__after_attention(data, state, o_in, gate, T):
  _gle_w_cur_set(state)                       # 85: B1X tail weight
  if _gle_serves(state, gate, T):             # 84: T 1
    return _gle_after_attention(data, state, o_in, gate, T)
  if _graft_serves(state, T):                 # 81: T 128 / 256 (and 1, 8 when GLE does not serve)
    return _graft_after_attention(data, state, o_in, gate, T)
  return _set2_after_attention_base(data, state, o_in, gate, T)


def _aly__moe(M=None, state=None):
  """set 2 MoE extension for M tokens: set 1's MoE where MG lends it, a validated DFM build, else set 2's own"""
  if state is not None and M in _MG_B_AMOE and '_mg_a_ma' in state:
    return _MgAMoe(_moe(M), *state['_mg_a_ma'])
  if state is not None and M in _MA_DF_M:
    ext = state.get('dfm', {}).get(_MA_DF_MODE)
    if ext is not None:
      return ext
  return _set2_moe_router(M, state)
