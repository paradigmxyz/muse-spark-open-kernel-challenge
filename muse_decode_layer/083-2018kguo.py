# okc: problem=muse_decode_layer
from typing import TypedDict
import math
import types
import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
_os0 = __import__("os")
_os0.environ.setdefault("EWG_PW_MIN_T", _os0.environ.get("DL_EWG_PW_MIN_T", "32"))
_PRS_LO, _PRS_HI = (int(v) for v in (_os0.environ.get("DL_PRS", "0:0") or "0:0").split(":"))
_os0.environ.setdefault("EWG_PL", _os0.environ.get("DL_PL", "0"))
_os0.environ.setdefault("EWG_G", _os0.environ.get("DL_EWG_G", "2"))
_os0.environ.setdefault("EWG_PIPE_W", _os0.environ.get("DL_PWW", "54272"))  # decw7b: T=8 G1 smem
_os0.environ.setdefault("EWG_KP", _os0.environ.get("DL_KP", "1"))
_os0.environ.setdefault("EB1_V5", _os0.environ.get("DL_EB1V5", "0"))
_os0.environ.setdefault("EWG_FU", "1" if _os0.environ.get("SWB_FU") else "0")
_os0.environ.setdefault("EWG_SC6", _os0.environ.get("DL_SC6", "1"))
_os0.environ.setdefault("EWG_MS_S8", _os0.environ.get("DL_MS", "1"))
_os0.environ.setdefault("EWG_RP", _os0.environ.get("DL_RP", "1"))
if _os0.environ.get("DL_WA", "0") == "1":
    pass
if _os0.environ.get("DL_WF", "1") == "1":
    _os0.environ.setdefault("EWG_WF", "1")
_DL_PL = int(_os0.environ.get("DL_PL", "202") or 0)
_DL_PL_MIN = int(_os0.environ.get("DL_PL_MIN", "129"))
_FP_MAX = int(_os0.environ.get("DL_FP", "256") or 0)
if _FP_MAX:
    _os0.environ.setdefault("EWG_FP", "2")
    _os0.environ.setdefault("EWG_POST_LD", "1")
if _os0.environ.get("DL_PBUILD", "1") == "1":
    import concurrent.futures as _pb_cf
    import torch.utils.cpp_extension as _pb_ce
    _PB_POOL = _pb_cf.ThreadPoolExecutor(int(_os0.environ.get("DL_PBUILD_N", str(max(4, (_os0.cpu_count() or 8) - 1)))))
    _pb_load_inline = _pb_ce.load_inline
    class _PBMod:
        __slots__ = ("_pb_f",)
        def __init__(self, f):
            object.__setattr__(self, "_pb_f", f)
        def __getattr__(self, n):
            f = object.__getattribute__(self, "_pb_f")
            if callable(f):
                pass
            return getattr(f.result(), n)
    _PB_LAZY = tuple(x for x in _os0.environ.get("DL_PBLAZY", "=okc_lib_proj_gemv+=okc_lib_proj_sf2+cwrq_").replace("+", ",").split(",") if x)
    def _pb_is_lazy(name):
        return any(name == x[1:] if x[0] == "=" else name.startswith(x) for x in _PB_LAZY)
    _PB_BY_NAME = {}
    _PB_LOCK = __import__("threading").Lock()
    _PB_SFX = _os0.environ.get("DL_BSFX", "")
    _PB_G = globals()
    def _pb_load(*a, **k):
        if _PB_SFX and __import__("sys")._getframe(1).f_globals is _PB_G:
            pass
        name = k.get("name", a[0] if a else None)
        with _PB_LOCK:
            if name not in _PB_BY_NAME:
                if _pb_is_lazy(name):
                    _PB_BY_NAME[name] = _PBMod(lambda: _PB_POOL.submit(_pb_load_inline, *a, **k))
                else:
                    _PB_BY_NAME[name] = _PBMod(_PB_POOL.submit(_pb_load_inline, *a, **k))
            return _PB_BY_NAME[name]
    _pb_ce.load_inline = _pb_load
_PB_EARLY = _os0.environ.get("DL_PBEARLY", "1") == "1"
_PB_ORDER = _os0.environ.get("DL_PBORDER", "1") == "1"
def _prebuild():
    if _os0.environ.get("DL_PBUILD", "1") != "1":
        pass
    g = globals()
    calls = [("_ewg_ext", (1,)), ("_eb1_ext", ()), ("_plt_ext", ()), ("_rd_ext", ()),
             ("_sl_ext", (True,)), ("_fb2_ext", ()), ("_fbb_ext", ()), ("_avf_r16_module", ()),
             ("_slv_ext", (0, 5, 1, 0, 0, 0, 1, 0)), ("_slv_ext", (0, 5, 1, 0, 0, 0, 0, 1)),
             ("_slv_ext", (0, 5, 1, 0, 0, 0, 0, 0, int(_os0.environ.get("DL_OST", "1") != "0"), 1)),
             ("_fe1_ext", ())] + ([("_vja_ext", ())] if g.get("_VJA") else []) + ([("_ewg_ext", (1, _RSN))] if g.get("NORMF_T") else []) + ([("_ewg_bigx", ())] if g.get("_BIGO") else [])
    if _PB_ORDER:
        calls = [c for c in calls if c[0] not in ("_fb2_ext", "_fbb_ext", "_avf_r16_module") and not (c[0] == "_slv_ext" and len(c[1]) > 8)]
        calls.sort(key=lambda c: {"_ewg_ext": 0, "_eb1_ext": 1, "_rd_ext": 2, "_sl_ext": 2, "_vja_ext": 3, "_slv_ext": 4, "_fe1_ext": 5, "_plt_ext": 6}.get(c[0], 3))
    ex = _pb_cf.ThreadPoolExecutor(len(calls))
    def one(fn, args):
        try:
            g[fn](*args)
        except Exception:
            pass
    for fn, args in calls:
        if fn == "_fe1_ext" and not g.get("FE1_T"):
            pass
        if fn in g:
            ex.submit(one, fn, args)
    ex.shutdown(wait=False)
import math
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import torch
_SL_SRC = r"""#define SL_STAMP 0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;
#ifndef SL_HQ
#define SL_HQ 16
#endif
#ifndef SL_HKV
#define SL_HKV 2
#endif
#ifndef SL_QKVW
#define SL_QKVW 2304
#endif
#ifndef SL_ROWB
#define SL_ROWB 144
#endif
#ifndef SL_RSTR
#define SL_RSTR 68
#endif
#ifndef SL_PSTR
#define SL_PSTR 66
#endif
__device__ __forceinline__ float sl_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void sl_mma_e4m3(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sl_mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sl_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sl_fp8x2_h2(uint32_t pair) {
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xFFFFu), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t sl_f4_fp8(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xFFFFu) | (hi << 16);
}
__device__ __forceinline__ void sl_cp16(void* smem, const void* g) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g));
}
#ifndef SL_PDLW
#define SL_PDLW 0
#endif
#ifndef SL_DH16
#define SL_DH16 1
#endif
__device__ float slgm_acc[64 * 1040];
__device__ int slgm_tick[64];
#ifndef SL_MBAR
#define SL_MBAR 1
#endif
__device__ __forceinline__ uint32_t sl_s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t sl_mapa(uint32_t a, int r) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o;
}
__device__ __forceinline__ void sl_st4(uint32_t ra, float4 v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
__device__ __forceinline__ void sl_st1(uint32_t ra, float v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
}
struct SlTile {
  uint32_t qa[4][4];
  float o[16][4];
  float m[2], l[2];
};
template <int L, int C, int KMAX>
__device__ __forceinline__ void sl_init_tile(SlTile& T, const uint8_t* qs, int j, int g, int t4) {
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint8_t* r0 = qs + (j * 16 + g) * SL_ROWB + ks * 32 + t4 * 4;
    const uint8_t* r1 = r0 + 8 * SL_ROWB;
    T.qa[ks][0] = *reinterpret_cast<const uint32_t*>(r0);
    T.qa[ks][1] = *reinterpret_cast<const uint32_t*>(r1);
    T.qa[ks][2] = *reinterpret_cast<const uint32_t*>(r0 + 16);
    T.qa[ks][3] = *reinterpret_cast<const uint32_t*>(r1 + 16);
  }
  #pragma unroll
  for (int nd = 0; nd < 16; ++nd) { T.o[nd][0] = T.o[nd][1] = T.o[nd][2] = T.o[nd][3] = 0.f; }
  T.m[0] = T.m[1] = -INFINITY;
  T.l[0] = T.l[1] = 0.f;
}
template <int L, int KC>
__device__ __forceinline__ void sl_chunk(SlTile& T, const uint8_t* ks_, const uint8_t* vs_, int kb, int j, int nk,
                                         int start, int seq, int window, float qk, int g, int t4) {
  constexpr int NT = KC / 8;
  float s[NT][4];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const uint8_t* kr = ks_ + (kb + nt * 8 + g) * SL_ROWB + t4 * 4;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + ks * 32);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + ks * 32 + 16);
      sl_mma_e4m3(s[nt], T.qa[ks], b0, b1);
    }
  }
  const int p = seq + j;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      int kl = kb + nt * 8 + t4 * 2 + (c & 1);
      int t = start + kl;
      bool ok = kl < nk;
      if (L > 1) ok = ok && t <= p && t > p - window;
      s[nt][c] = ok ? s[nt][c] * qk : -INFINITY;
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  float mn0 = fmaxf(T.m[0], mx0), mn1 = fmaxf(T.m[1], mx1);
  float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
  float a0 = sl_ex2(T.m[0] - mu0), a1 = sl_ex2(T.m[1] - mu1);
  float ls0 = 0.f, ls1 = 0.f;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = sl_ex2(s[nt][0] - mu0); s[nt][1] = sl_ex2(s[nt][1] - mu0);
    s[nt][2] = sl_ex2(s[nt][2] - mu1); s[nt][3] = sl_ex2(s[nt][3] - mu1);
    ls0 += s[nt][0] + s[nt][1];
    ls1 += s[nt][2] + s[nt][3];
  }
  T.l[0] = T.l[0] * a0 + ls0; T.l[1] = T.l[1] * a1 + ls1;
  T.m[0] = mn0; T.m[1] = mn1;
  #pragma unroll
  for (int nd = 0; nd < 16; ++nd) { T.o[nd][0] *= a0; T.o[nd][1] *= a0; T.o[nd][2] *= a1; T.o[nd][3] *= a1; }
  #pragma unroll
  for (int kk = 0; kk < KC / 16; ++kk) {
    uint32_t pa[4] = {sl_h2(s[2 * kk][0], s[2 * kk][1]), sl_h2(s[2 * kk][2], s[2 * kk][3]),
                      sl_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), sl_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
    const int k0 = kb + kk * 16 + t4 * 2;
    uint4 v0 = *reinterpret_cast<const uint4*>(vs_ + k0 * SL_ROWB + g * 16);
    uint4 v1 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 1) * SL_ROWB + g * 16);
    uint4 v8 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 8) * SL_ROWB + g * 16);
    uint4 v9 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 9) * SL_ROWB + g * 16);
    const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t w8[4] = {v8.x, v8.y, v8.z, v8.w}, w9[4] = {v9.x, v9.y, v9.z, v9.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t lo01 = __byte_perm(w0[q], w1[q], 0x5140), hi01 = __byte_perm(w0[q], w1[q], 0x7362);
      uint32_t lo89 = __byte_perm(w8[q], w9[q], 0x5140), hi89 = __byte_perm(w8[q], w9[q], 0x7362);
      uint32_t pb0[4] = {sl_fp8x2_h2(lo01), sl_fp8x2_h2(lo01 >> 16), sl_fp8x2_h2(hi01), sl_fp8x2_h2(hi01 >> 16)};
      uint32_t pb1[4] = {sl_fp8x2_h2(lo89), sl_fp8x2_h2(lo89 >> 16), sl_fp8x2_h2(hi89), sl_fp8x2_h2(hi89 >> 16)};
      #pragma unroll
      for (int e = 0; e < 4; ++e) sl_mma_f16(T.o[q * 4 + e], pa, pb0[e], pb1[e]);
    }
  }
}
struct SlVTile {
  uint32_t qa[2][4];
  float o[8][4];
  float m[2], l[2];
};
__device__ __forceinline__ void sl_vinit(SlVTile& T, const uint8_t* qs, int h, int i, int g, int t4) {
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* r0 = qs + ((2 * i) * 16 + h * 8 + g) * SL_ROWB + h * 64 + ks * 32 + t4 * 4;
    const uint8_t* r1 = qs + ((2 * i + 1) * 16 + h * 8 + g) * SL_ROWB + h * 64 + ks * 32 + t4 * 4;
    T.qa[ks][0] = *reinterpret_cast<const uint32_t*>(r0);
    T.qa[ks][1] = *reinterpret_cast<const uint32_t*>(r1);
    T.qa[ks][2] = *reinterpret_cast<const uint32_t*>(r0 + 16);
    T.qa[ks][3] = *reinterpret_cast<const uint32_t*>(r1 + 16);
  }
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) T.o[nd][0] = T.o[nd][1] = T.o[nd][2] = T.o[nd][3] = 0.f;
  T.m[0] = T.m[1] = -INFINITY;
  T.l[0] = T.l[1] = 0.f;
}
template <int KC>
__device__ __forceinline__ void sl_vchunk(SlVTile& T, const uint8_t* ks_, const uint8_t* vs_, int kb, int h, int i,
                                          int nk, int start, int seq, int window, float qk, int g, int t4) {
  constexpr int NT = KC / 8;
  float s[NT][4];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const uint8_t* kr = ks_ + (kb + nt * 8 + g) * SL_ROWB + h * 64 + t4 * 4;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + ks * 32);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + ks * 32 + 16);
      sl_mma_e4m3(s[nt], T.qa[ks], b0, b1);
    }
  }
  const int p0 = seq + 2 * i, p1 = p0 + 1;
  const int t_lo = start + kb, t_hi = start + kb + KC - 1;
  const bool interior = kb + KC <= nk && t_hi <= p0 && t_lo > p1 - window;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int kl = kb + nt * 8 + t4 * 2 + (c & 1);
      const int t = start + kl;
      const int p = (c < 2) ? p0 : p1;
      const bool ok = interior || (kl < nk && t <= p && t > p - window);
      s[nt][c] = ok ? s[nt][c] * qk : -INFINITY;
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(T.m[0], mx0), mn1 = fmaxf(T.m[1], mx1);
  const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
  const float a0 = sl_ex2(T.m[0] - mu0), a1 = sl_ex2(T.m[1] - mu1);
  float ls0 = 0.f, ls1 = 0.f;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = sl_ex2(s[nt][0] - mu0); s[nt][1] = sl_ex2(s[nt][1] - mu0);
    s[nt][2] = sl_ex2(s[nt][2] - mu1); s[nt][3] = sl_ex2(s[nt][3] - mu1);
    ls0 += s[nt][0] + s[nt][1];
    ls1 += s[nt][2] + s[nt][3];
  }
  T.l[0] = T.l[0] * a0 + ls0; T.l[1] = T.l[1] * a1 + ls1;
  T.m[0] = mn0; T.m[1] = mn1;
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) { T.o[nd][0] *= a0; T.o[nd][1] *= a0; T.o[nd][2] *= a1; T.o[nd][3] *= a1; }
  #pragma unroll
  for (int kk = 0; kk < KC / 16; ++kk) {
    uint32_t pa[4] = {sl_h2(s[2 * kk][0], s[2 * kk][1]), sl_h2(s[2 * kk][2], s[2 * kk][3]),
                      sl_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), sl_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
    const int k0 = kb + kk * 16 + t4 * 2;
    const uint8_t* vb = vs_ + h * 64 + g * 8;
    const uint2 v0 = *reinterpret_cast<const uint2*>(vb + k0 * SL_ROWB);
    const uint2 v1 = *reinterpret_cast<const uint2*>(vb + (k0 + 1) * SL_ROWB);
    const uint2 v8 = *reinterpret_cast<const uint2*>(vb + (k0 + 8) * SL_ROWB);
    const uint2 v9 = *reinterpret_cast<const uint2*>(vb + (k0 + 9) * SL_ROWB);
    const uint32_t w0[2] = {v0.x, v0.y}, w1[2] = {v1.x, v1.y}, w8[2] = {v8.x, v8.y}, w9[2] = {v9.x, v9.y};
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint32_t lo01 = __byte_perm(w0[q], w1[q], 0x5140), hi01 = __byte_perm(w0[q], w1[q], 0x7362);
      uint32_t lo89 = __byte_perm(w8[q], w9[q], 0x5140), hi89 = __byte_perm(w8[q], w9[q], 0x7362);
      uint32_t pb0[4] = {sl_fp8x2_h2(lo01), sl_fp8x2_h2(lo01 >> 16), sl_fp8x2_h2(hi01), sl_fp8x2_h2(hi01 >> 16)};
      uint32_t pb1[4] = {sl_fp8x2_h2(lo89), sl_fp8x2_h2(lo89 >> 16), sl_fp8x2_h2(hi89), sl_fp8x2_h2(hi89 >> 16)};
      #pragma unroll
      for (int e = 0; e < 4; ++e) sl_mma_f16(T.o[q * 4 + e], pa, pb0[e], pb1[e]);
    }
  }
}
__device__ __forceinline__ void sl_vstore(const SlVTile& T, float* pbuf, float* pm, float* pl, int h, int i, int g,
                                          int t4, float vsc, bool compact = false) {
  float l0 = T.l[0], l1 = T.l[1];
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const int r0 = compact ? (2 * i) * 8 + g : (2 * i) * 16 + h * 8 + g;
  const int r1 = compact ? (2 * i + 1) * 8 + g : (2 * i + 1) * 16 + h * 8 + g;
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int d = (t4 * 2 + c) * 8 + nd;
      pbuf[r0 * SL_PSTR + d] = T.o[nd][c] * vsc;
      pbuf[r1 * SL_PSTR + d] = T.o[nd][2 + c] * vsc;
    }
  }
  if (t4 == 0) { pm[r0] = T.m[0]; pl[r0] = l0; pm[r1] = T.m[1]; pl[r1] = l1; }
}
template <int L, int C, int KMAX, int NW, int HS = 1, bool GMT = false>
__global__ void __launch_bounds__(NW * 32, 1)
sl_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
          const int64_t* __restrict__ cache_loc, const int* __restrict__ seq_lens, const int* __restrict__ page_table,
          int pt_stride, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
          const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq,
          __nv_bfloat16* __restrict__ out, int page_size, int window, int rope, float scale_log2,
          long long* __restrict__ dbg) {
  extern __shared__ __align__(128) uint8_t smem[];
  if constexpr (SL_PDLW >= 2 && L > 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#define SL_T(k) do { if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[k] = clock64(); } while (0)
  SL_T(0);
  constexpr int R = 16 * L;
  constexpr int NT_ = NW * 32;
  constexpr int NS = (L == 1) ? NW : 1;
  constexpr int KC = (L == 1) ? KMAX / NW : 32;
  constexpr bool HSP = L > 1 && HS == 2;
  constexpr int KH = (L == 1) ? 1 : (HSP ? NW / 4 : NW / 8);
  constexpr int RR = HSP ? 64 : 16 * L;
  uint8_t* qs = smem;
  uint8_t* ks_ = smem + L * 16 * SL_ROWB + KMAX * 4;
  uint8_t* vs_ = ks_ + KMAX * SL_ROWB;
  constexpr int RPC = (R + C - 1) / C;
  float* rcv_o = reinterpret_cast<float*>(vs_ + KMAX * SL_ROWB);
  float* rcv_m = rcv_o + C * RPC * SL_RSTR;
  float* rcv_l = rcv_m + C * RPC;
  float* pbuf = (L == 1) ? reinterpret_cast<float*>(ks_) : rcv_l + C * RPC;
  float* pm = pbuf + (L == 1 ? NS : KH) * RR * SL_PSTR;
  float* pl = pm + (L == 1 ? NS : KH) * RR;
  float* pcb = (NS == 1) ? pbuf : pl + NS * R;
  float* pcm = (NS == 1) ? pm : pcb + R * SL_PSTR;
  float* pcl = (NS == 1) ? pl : pcm + R;
  constexpr bool GM = GMT && SL_DH16 && L == 1;
  static_assert(!GM || NT_ == R * 16, "GM finalizer: one thread per 4 output dims");
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = GM ? (int)(blockIdx.x % C) : (int)cluster.block_rank();
  __shared__ __align__(8) uint64_t sl_rbar;
  constexpr bool MB = SL_MBAR && (L == 1 || HSP) && !GM;
  if (MB) {
    if (threadIdx.x == 0) {
      const int nown = ((HSP ? 64 : 16 * L) - rank + C - 1) / C;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sl_s32(&sl_rbar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sl_s32(&sl_rbar)), "r"(C * nown * 264) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }
  const int b = blockIdx.x / (C * HS);
  const int hc = HSP ? (blockIdx.x / C) % 2 : 0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int gr = tid >> 3, l8 = tid & 7;
  constexpr int UNITS = SL_HQ + 2 * SL_HKV;
  constexpr int GS = NT_ / 8;
  constexpr int MAXIT = (L * UNITS + GS - 1) / GS;
  uint4 raws[MAXIT];
  float poss[MAXIT];
  __nv_bfloat162 hs_gate = __floats2bfloat162_rn(0.f, 0.f);
  if (HSP) {
    #pragma unroll
    for (int it = 0; it < MAXIT; ++it) {
      const int u = gr + it * GS;
      if (u < L * 10) {
        const int j = u / 10, w0 = u % 10;
        const int w = w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc);
        raws[it] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + j) * SL_QKVW + w * 64 + l8 * 8);
        poss[it] = (float)positions[b * L + j];
      }
    }
    if (warp < 64 / C) {
      const int r = rank + C * warp;
      hs_gate = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)(b * L + r / 8) * SL_QKVW +
                                                        (SL_HQ + 2 * SL_HKV) * 64 + (hc * 8 + r % 8) * 64 + 2 * lane);
    }
  }
  uint4 pre_raw = make_uint4(0, 0, 0, 0);
  float pre_pos = 0.f, pre_inv[4] = {0.f, 0.f, 0.f, 0.f};
  __nv_bfloat162 pre_gate = __floats2bfloat162_rn(0.f, 0.f);
  uint2 gm_g4 = make_uint2(0u, 0u);
  int64_t pre_loc = 0;
  constexpr bool SLPW = SL_PDLW >= 2 ? L == 1 : (SL_PDLW && L == 1 && C == 8 && !GMT);
  auto qkv_loads = [&]() {
    if (gr < UNITS) pre_raw = *reinterpret_cast<const uint4*>(qkv + (int64_t)b * SL_QKVW + gr * 64 + l8 * 8);
    const int r0 = rank + C * warp;
    if (GM)
      gm_g4 = *reinterpret_cast<const uint2*>(qkv + (int64_t)b * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 + tid * 4);
    else if (r0 < 16)
      pre_gate = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)b * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 +
                                                         r0 * 64 + 2 * lane);
  };
  if (L == 1) {
    if (!SLPW) qkv_loads();
    pre_pos = (float)positions[b];
    if (rank == 0) pre_loc = cache_loc[b];
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) pre_inv[i] = inv_freq[l8 * 4 + i];
  float tab_p = 0.f, tab_inv = 0.f;
  if (rope && tid < L * 32) {
    tab_p = (float)positions[b * L + tid / 32];
    tab_inv = inv_freq[tid % 32];
  }
  const float ksc = *k_scale_p, vsc = *v_scale_p;
  const int seq = seq_lens[b];
  const int ntot = seq + L;
  const int lo = max(0, seq - window + 1);
  const int n = ntot - lo;
  const int chunk = (((n + C - 1) / C) + 15) / 16 * 16;
  const int start = lo + rank * chunk;
  const int end = min(start + chunk, ntot);
  const int nk = max(end - start, 0);
  const int ncached = max(min(end, seq) - start, 0);
  if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && nk >= 0) dbg[9] = clock64();
  int* slots = reinterpret_cast<int*>(smem + L * 16 * SL_ROWB);
  const int* ptb = page_table + (int64_t)b * pt_stride;
  if (L == 1 && NT_ >= KMAX) {
    constexpr int KW = KMAX / NW;
    const int kw = warp * KW;
    int my_slot = 0;
    if (lane < KW && kw + lane < ncached) {
      const int t = start + kw + lane;
      my_slot = page_size == 1 ? ptb[t] : ptb[t / page_size] * page_size + t % page_size;
    }
    if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && my_slot >= 0) dbg[10] = clock64();
    const int part = (lane >> 3) & 1, piece = lane & 7;
    #pragma unroll
    for (int it = 0; it < KW / 2; ++it) {
      const int kl = it * 2 + (lane >> 4);
      const int slot = __shfl_sync(0xffffffffu, my_slot, kl);
      const int key = kw + kl;
      if (key < ncached)
        sl_cp16((part ? vs_ : ks_) + key * SL_ROWB + piece * 16,
                (part ? v_cache : k_cache) + (int64_t)slot * 128 + piece * 16);
    }
  } else {
  for (int i = tid; i < ncached; i += NT_) {
    const int t = start + i;
    slots[i] = page_size == 1 ? ptb[t] : ptb[t / page_size] * page_size + t % page_size;
  }
  __syncthreads();
  SL_T(1);
  for (int i = tid; i < ncached * 16; i += NT_) {
    const int key = i >> 4, part = (i >> 3) & 1, piece = i & 7;
    const int64_t row = (int64_t)slots[key] * 128 + piece * 16;
    sl_cp16((part ? vs_ : ks_) + key * SL_ROWB + piece * 16, (part ? v_cache : k_cache) + row);
  }
  }
  asm volatile("cp.async.commit_group;");
  if constexpr (SLPW) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    qkv_loads();
  }
  SL_T(2);
  const int nk_pad = (nk + KC - 1) / KC * KC;
  for (int i = tid; i < (nk_pad - nk) * 8; i += NT_)
    *reinterpret_cast<uint4*>(vs_ + (nk + i / 8) * SL_ROWB + (i % 8) * 16) = make_uint4(0, 0, 0, 0);
  {
    constexpr int KH2 = (L == 1) ? 0 : NW / 8;
    constexpr int RPC2 = (16 * L + C - 1) / C;
    float2* tab = reinterpret_cast<float2*>(smem + L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB +
                                            C * RPC2 * (SL_RSTR + 2) * 4 + KH2 * 16 * L * (SL_PSTR + 2) * 4);
    if (rope && tid < L * 32) {
      float sn, cs;
      sincosf(tab_p * tab_inv, &sn, &cs);
      tab[tid] = make_float2(cs, sn);
    }
  }
  __syncthreads();
  const bool need_kv = rank == 0 || (seq - start < nk && seq + L - 1 - start >= 0);
  const int units = HSP ? 10 : (need_kv ? UNITS : SL_HQ);
  if (L > 1 && !HSP) {
    #pragma unroll
    for (int it = 0; it < MAXIT; ++it) {
      const int u = gr + it * GS;
      if (u < L * units) {
        const int j = u / units, w0 = u % units;
        const int w = HSP ? (w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc)) : w0;
        raws[it] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + j) * SL_QKVW + w * 64 + l8 * 8);
        poss[it] = (float)positions[b * L + j];
      }
    }
  }
  if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[11] = clock64();
  #pragma unroll
  for (int it = 0; it < MAXIT; ++it) {
    const int u = gr + it * GS;
    if (u >= L * units) continue;
    const int j = u / units, w0 = u % units;
    const int w = HSP ? (w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc)) : w0;
    const uint4 raw = (L == 1) ? pre_raw : raws[it];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float x[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (w < SL_HQ + SL_HKV) {
      const float r = rsqrtf(ss / 64.f + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
        constexpr int KH2 = (L == 1) ? 0 : NW / 8;
        constexpr int RPC2 = (16 * L + C - 1) / C;
        const float2* tab = reinterpret_cast<const float2*>(smem + L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB +
                                                            C * RPC2 * (SL_RSTR + 2) * 4 + KH2 * 16 * L * (SL_PSTR + 2) * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cssn = tab[j * 32 + l8 * 4 + i];
          const float cs = cssn.x, sn = cssn.y;
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
    }
    if (w < SL_HQ) {
      uint8_t* row = qs + (j * 16 + w) * SL_ROWB;
      const int on = (w < 8 ? 0 : 64) + l8 * 8, off = (w < 8 ? 64 : 0) + l8 * 8;
      *reinterpret_cast<uint2*>(row + on) = make_uint2(sl_f4_fp8(x[0], x[1], x[2], x[3]), sl_f4_fp8(x[4], x[5], x[6], x[7]));
      *reinterpret_cast<uint2*>(row + off) = make_uint2(0u, 0u);
    } else {
      const bool isk = w < SL_HQ + SL_HKV;
      const int hk = isk ? w - SL_HQ : w - SL_HQ - SL_HKV;
      const float sc = isk ? ksc : vsc;
      #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = x[i] / sc;
      const uint2 val = make_uint2(sl_f4_fp8(x[0], x[1], x[2], x[3]), sl_f4_fp8(x[4], x[5], x[6], x[7]));
      const int ll = seq + j - start;
      if (ll >= 0 && ll < nk) *reinterpret_cast<uint2*>((isk ? ks_ : vs_) + ll * SL_ROWB + hk * 64 + l8 * 8) = val;
      if (rank == 0) {
        const int64_t slot = (L == 1) ? pre_loc : cache_loc[b * L + j];
        *reinterpret_cast<uint2*>((isk ? k_cache : v_cache) + slot * 128 + hk * 64 + l8 * 8) = val;
      }
    }
  }
  SL_T(3);
  asm volatile("cp.async.wait_all;");
  __syncthreads();
  SL_T(4);
  const float qk = scale_log2 * ksc;
  if (L == 1) {
    SlTile T;
    sl_init_tile<L, C, KMAX>(T, qs, 0, g, t4);
    const int kb = warp * KC;
    if (kb < nk) sl_chunk<L, KC>(T, ks_, vs_, kb, 0, nk, start, seq, window, qk, g, t4);
    __syncthreads();
    SL_T(5);
    {
      float l0 = T.l[0], l1 = T.l[1];
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const int rh = t4 < 2 ? 0 : 1;
      const float ll = rh ? l1 : l0, mm = rh ? T.m[1] : T.m[0];
      const float il = ll > 0.f ? vsc / ll : 0.f;
      // [NW][R][36 words]: 64 f16 (o / l x v_scale) + the f32 weight l 2^m at word 32 (fits the K rows exactly)
      uint32_t* hrow = reinterpret_cast<uint32_t*>(pbuf) + (warp * R + g + 8 * rh) * 36;
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t hv[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          const float x0 = rh ? T.o[2 * p][2 + c] : T.o[2 * p][c], x1 = rh ? T.o[2 * p + 1][2 + c] : T.o[2 * p + 1][c];
          hv[p] = sl_h2(x0 * il, x1 * il);
        }
        uint4* d4 = reinterpret_cast<uint4*>(hrow + ((t4 & 1) * 2 + c) * 8);
        d4[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
        d4[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
      }
      if ((t4 & 1) == 0) hrow[32] = __float_as_uint(ll > 0.f ? ll * sl_ex2(mm) : 0.f);
    }
    __syncthreads();
    if (MB) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid < R * 16) {
      const int row = tid / 16, q4 = (tid % 16) * 4;
      const float M = 0.f;
      float den = 0.f, num[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        const uint32_t* hrow = reinterpret_cast<const uint32_t*>(pbuf) + (w * R + row) * 36;
        const float wt = __uint_as_float(hrow[32]);
        const uint2 hv = *reinterpret_cast<const uint2*>(hrow + q4 / 2);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 bb = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        num[0] += wt * a.x; num[1] += wt * a.y; num[2] += wt * bb.x; num[3] += wt * bb.y;
        den += wt;
      }
      const int dst_cta = row % C, idx = row / C;
      if (GM) {
        float* ga = slgm_acc + b * 1040;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ga + row * 64 + q4), "f"(num[0]), "f"(num[1]),
                     "f"(num[2]), "f"(num[3]) : "memory");
        if (q4 == 0) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(ga + 1024 + row), "f"(den) : "memory");
      } else if (MB) {
        const uint32_t rb = sl_mapa(sl_s32(&sl_rbar), dst_cta);
        sl_st4(sl_mapa(sl_s32(rcv_o + (rank * RPC + idx) * SL_RSTR + q4), dst_cta), make_float4(num[0], num[1], num[2], num[3]), rb);
        if (q4 == 0) {
          sl_st1(sl_mapa(sl_s32(rcv_m + rank * RPC + idx), dst_cta), M, rb);
          sl_st1(sl_mapa(sl_s32(rcv_l + rank * RPC + idx), dst_cta), den, rb);
        }
      } else {
      float* ro = cluster.map_shared_rank(rcv_o, dst_cta) + (rank * RPC + idx) * SL_RSTR + q4;
      *reinterpret_cast<float4*>(ro) = make_float4(num[0], num[1], num[2], num[3]);
      if (q4 == 0) {
        cluster.map_shared_rank(rcv_m, dst_cta)[rank * RPC + idx] = M;
        cluster.map_shared_rank(rcv_l, dst_cta)[rank * RPC + idx] = den;
      }
      }
    }
  } else {
    const int tile = HSP ? warp % 4 : warp % 8, half = HSP ? warp / 4 : warp / 8;
    const int h = HSP ? hc : tile / 4, i = tile % 4;
    SlVTile T;
    sl_vinit(T, qs, h, i, g, t4);
    if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[12] = clock64();
    int ci = 0;
    for (int kb = half * KC; kb < nk; kb += KH * KC) {
      sl_vchunk<KC>(T, ks_, vs_, kb, h, i, nk, start, seq, window, qk, g, t4);
      if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && ci < 3) dbg[13 + ci] = clock64();
      ++ci;
    }
    sl_vstore(T, pbuf + (size_t)half * RR * SL_PSTR, pm + half * RR, pl + half * RR, h, i, g, t4, vsc, HSP);
    __syncthreads();
    if (MB) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int it = tid; it < RR * 16; it += NT_) {
      const int row = it / 16, q4 = (it % 16) * 4;
      float M = -INFINITY;
      #pragma unroll
      for (int hh = 0; hh < KH; ++hh) M = fmaxf(M, pm[hh * RR + row]);
      float den = 0.f, num[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int hh = 0; hh < KH; ++hh) {
        const float mw = pm[hh * RR + row];
        const float wt = mw == -INFINITY ? 0.f : sl_ex2(mw - M);
        den += pl[hh * RR + row] * wt;
        const float* src = pbuf + ((size_t)hh * RR + row) * SL_PSTR + q4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) num[e] += src[e] * wt;
      }
      const int dst_cta = row % C, idx = row / C;
      if (MB) {
        const uint32_t rb = sl_mapa(sl_s32(&sl_rbar), dst_cta);
        sl_st4(sl_mapa(sl_s32(rcv_o + (rank * RPC + idx) * SL_RSTR + q4), dst_cta), make_float4(num[0], num[1], num[2], num[3]), rb);
        if (q4 == 0) {
          sl_st1(sl_mapa(sl_s32(rcv_m + rank * RPC + idx), dst_cta), M, rb);
          sl_st1(sl_mapa(sl_s32(rcv_l + rank * RPC + idx), dst_cta), den, rb);
        }
      } else {
      *reinterpret_cast<float4*>(cluster.map_shared_rank(rcv_o, dst_cta) + (rank * RPC + idx) * SL_RSTR + q4) =
          make_float4(num[0], num[1], num[2], num[3]);
      if (q4 == 0) {
        cluster.map_shared_rank(rcv_m, dst_cta)[rank * RPC + idx] = M;
        cluster.map_shared_rank(rcv_l, dst_cta)[rank * RPC + idx] = den;
      }
      }
    }
  }
  if (GM) {
    __shared__ int gm_last;
    __syncthreads();
    if (tid == 0) {
      int old;
      asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(slgm_tick + b) : "memory");
      gm_last = old == C - 1;
    }
    __syncthreads();
    if (!gm_last) return;
    float* ga = slgm_acc + b * 1040;
    const int row = tid >> 4, q4 = (tid & 15) * 4;
    const float4 ov = __ldcg(reinterpret_cast<const float4*>(ga + row * 64 + q4));
    const float den = __ldcg(ga + 1024 + row);
    __syncwarp();
    *reinterpret_cast<float4*>(ga + row * 64 + q4) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q4 == 0) ga[1024 + row] = 0.f;
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gm_g4);
    const float2 ga0 = __bfloat1622float2(g2[0]), ga1 = __bfloat1622float2(g2[1]);
    const float s0 = __frcp_rn(1.f + __expf(-ga0.x)), s1 = __frcp_rn(1.f + __expf(-ga0.y));
    const float s2 = __frcp_rn(1.f + __expf(-ga1.x)), s3 = __frcp_rn(1.f + __expf(-ga1.y));
    const float id = __frcp_rn(den);
    const float n0 = ov.x * id, n1 = ov.y * id, n2 = ov.z * id, n3 = ov.w * id;
    float ss = n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 r2[2] = {__floats2bfloat162_rn(n0 * rn * s0, n1 * rn * s1), __floats2bfloat162_rn(n2 * rn * s2, n3 * rn * s3)};
    *reinterpret_cast<uint2*>(out + (int64_t)b * (SL_HQ * 64) + tid * 4) = *reinterpret_cast<const uint2*>(r2);
    if (tid == 0) slgm_tick[b] = 0;
    return;
  }
  float2 sgv = make_float2(0.f, 0.f);
  if (L == 1 && SL_DH16) {
    const float2 gf = __bfloat1622float2(pre_gate);
    sgv = make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
  }
  if (MB) {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(ok) : "r"(sl_s32(&sl_rbar)) : "memory");
  } else {
    cluster.sync();
  }
  SL_T(6);
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank + C * i;
    if (r >= RR) break;
    const int j = HSP ? r / 8 : r / 16, h = HSP ? hc * 8 + r % 8 : r % 16;
    float den = 0.f, n0 = 0.f, n1 = 0.f;
    if (L == 1 && SL_DH16) {
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        den += rcv_l[c * RPC + i];
        const float2 ov = *reinterpret_cast<const float2*>(rcv_o + (c * RPC + i) * SL_RSTR + 2 * lane);
        n0 += ov.x; n1 += ov.y;
      }
      const float id = __frcp_rn(den);
      n0 *= id; n1 *= id; den = 1.f;
    } else {
    float mvs[C], M = -INFINITY;
    #pragma unroll
    for (int c = 0; c < C; ++c) { mvs[c] = rcv_m[c * RPC + i]; M = fmaxf(M, mvs[c]); }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wc = mvs[c] == -INFINITY ? 0.f : sl_ex2(mvs[c] - M);
      den += rcv_l[c * RPC + i] * wc;
      const float2 ov = *reinterpret_cast<const float2*>(rcv_o + (c * RPC + i) * SL_RSTR + 2 * lane);
      n0 += ov.x * wc;
      n1 += ov.y * wc;
    }
    }
    float ss = n0 * n0 + n1 * n1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = __frcp_rn(den);
    const float a0 = n0 * inv, a1 = n1 * inv;
    const float rn = rsqrtf(ss * inv * inv * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gt = (L == 1) ? pre_gate : HSP ? hs_gate : *reinterpret_cast<const __nv_bfloat162*>(
        qkv + (int64_t)(b * L + j) * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 + h * 64 + 2 * lane);
    const float2 gf = __bfloat1622float2(gt);
    const float2 sg = (L == 1 && SL_DH16) ? sgv : make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
    *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(b * L + j) * (SL_HQ * 64) + h * 64 + 2 * lane) =
        __floats2bfloat162_rn(a0 * rn * sg.x, a1 * rn * sg.y);
  }
  SL_T(7);
  SL_T(8);
}
template <int L, int C, int KMAX, int NW, int HS = 1, bool GMT = false>
static void sl_launch(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
                      torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int page_size, int window,
                      int rope, float scale_log2, long long* dbg) {
  const int rpc = (16 * L + C - 1) / C;
  const int kh = (L == 1) ? 0 : NW / 8;
  const int smem = L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB + C * rpc * (SL_RSTR + 2) * 4 +
                   kh * 16 * L * (SL_PSTR + 2) * 4 + L * 32 * 8;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(sl_kernel<L, C, KMAX, NW, HS, GMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (C > 8) cudaFuncSetAttribute(sl_kernel<L, C, KMAX, NW, HS, GMT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  const int batch = seq_lens.size(0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(batch * C * HS);
  cfg.blockDim = dim3(NW * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (GMT && SL_DH16 && L == 1) ? 1 : C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (SL_PDLW >= 2 || (SL_PDLW && L == 1 && C == 8 && !GMT)) ? 2 : 1;
  cudaLaunchKernelEx(&cfg, sl_kernel<L, C, KMAX, NW, HS, GMT>,
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (const int64_t*)positions.data_ptr<int64_t>(),
      (const int64_t*)cache_loc.data_ptr<int64_t>(), (const int*)seq_lens.data_ptr<int>(),
      (const int*)page_table.data_ptr<int>(), (int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(v_cache.data_ptr()), (const float*)k_scale.data_ptr<float>(),
      (const float*)v_scale.data_ptr<float>(), (const float*)inv_freq.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), page_size, window, rope, scale_log2, dbg);
}
void sliding(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
             torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t q_len, int64_t page_size,
             int64_t window, int64_t rope, double scale_log2, torch::Tensor dbg, int64_t nw, int64_t gm) {
  long long* d = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  if (q_len == 1 && nw == 8 && seq_lens.size(0) <= 4)
    sl_launch<1, 16, 128, 8>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1 && nw == 16)
    sl_launch<1, 8, 256, 16>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1 && gm)
    sl_launch<1, 8, 256, 8, 1, true>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1)
    sl_launch<1, 8, 256, 8>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (nw == 2)
    sl_launch<8, 16, 192, 16, 2>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else
    sl_launch<8, 16, 192, 16>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
}"""
_SL_DECL = ("void sliding(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, "
            "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
            "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t q_len, int64_t page_size, "
            "int64_t window, int64_t rope, double scale_log2, torch::Tensor dbg, int64_t nw, int64_t gm);")
_SL_PDLW = int(__import__("os").environ.get("SL_PDLW", "0"))
_SL_NODBG = {}
_SL_INV = {}
def _sl_ext(dh16=True, st=False):
    pass
def _sl_inv_freq(theta, device):
    key = (theta, str(device))
    if key not in _SL_INV:
        _SL_INV[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _SL_INV[key]
def sliding_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                             sm_scale, dbg=None, nw=8, gm=None):
    if not (window and 0 < window <= 2048 and q_len in (1, 8) and num_q_heads == 16 and num_kv_heads == 2
            and k_cache.dtype == torch.float8_e4m3fn and k_cache.is_contiguous() and v_cache.is_contiguous()
            and qkv.is_contiguous() and qkv.shape[-1] == 2304):
        pass
    batch = seq_lens.shape[0]
    dev = qkv.device
    rope = bool(rope_theta)
    inv = _sl_inv_freq(rope_theta, dev) if rope else _sl_inv_freq(10000.0, dev)
    out = torch.empty((batch, q_len, 1024), dtype=torch.bfloat16, device=dev)
    scale_log2 = sm_scale * qk_scale_factor * 1.4426950408889634
    dh16 = 8.0 * 8.0 * 1.0625 * abs(scale_log2) < 80.0
    if gm is None:
        gm = sl_decode_gm(batch, q_len, dev)
    gm = bool(gm and dh16 and q_len == 1 and nw == 8 and batch <= 64)
    (_sl_ext(dh16, True) if dbg is not None else _sl_ext(dh16)).sliding(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, inv, out,
                      q_len, page_size, window, int(rope), float(scale_log2),
                      dbg if dbg is not None else _sl_nodbg(dev), nw, int(gm))
    return out
def sl_decode_gm(batch, q_len, dev):
    if q_len != 1 or batch < 2:
        return False
def _sl_nodbg(dev):
    if dev not in _SL_NODBG:
        _SL_NODBG[dev] = torch.empty((0,), dtype=torch.int64, device=dev)
    return _SL_NODBG[dev]
import os as _avf_os
import torch
import triton
import triton.language as tl
def _avf_module():
    global _AVF_MOD, _AVF_FAILED
def _avf_r16_module():
    global _AVF_R16_MOD, _AVF_R16_FAILED
def attn_verify_full(qkv, q8, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads, num_kv_heads,
                     page_size, scale_log2):
    pass
import torch
def _slv_wgmma_asm_h(n_out, shape):
    regs = ", ".join(f"%{i}" for i in range(n_out))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(n_out))
    n = n_out
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, %{n}, %{n + 1}, p, 1, 1;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')
def _slv_wgmma_asm_hf(n_out, shape):
    return _slv_wgmma_asm_h(n_out, shape).replace('"+r"(d[', '"+f"(d[')
def _slv_wgmma_asm_rs(n_out, shape):
    regs = ", ".join(f"%{i}" for i in range(n_out))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(n_out))
    n = n_out
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, {{%{n}, %{n + 1}, %{n + 2}, %{n + 3}}}, %{n + 4}, p, 1, 1, 1;\\n}}\\n"'
            f' : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));')
_SLV_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#define DEV __device__ __forceinline__
#ifndef QKVW
#define QKVW 2304
#endif
#define NEG_INF (-__int_as_float(0x7f800000))
#ifndef BK
#define BK 129
#endif
#ifndef TR
#define TR 144
#endif
#ifndef SLV_QA
#define SLV_QA 0
#endif
DEV uint32_t s32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV uint32_t mapa(uint32_t a, int r) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o;
}
DEV void sts128(uint32_t a, uint4 v) { asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }
DEV void sts64(uint32_t a, uint32_t x, uint32_t y) { asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
DEV void stsf(uint32_t a, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(x) : "memory"); }
DEV float ldsf(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v; }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void rf(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
DEV void rf(uint32_t& x) { asm volatile("" : "+r"(x) :: "memory"); }
DEV uint64_t desc128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV uint64_t desc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEV void qk144h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) { QK144H_ASM }
DEV void pv64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { PV_ASM }
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#if SLV_OST || SLV_NOTS
#define TS(k) do { } while (0)
#else
#define TS(k) do { if (dbg && threadIdx.x == 0) dbg[blockIdx.x * 16 + (k)] = gtime(); } while (0)
#endif
DEV float ex2f(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEV float h2max(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return fmaxf(__low2float(h), __high2float(h)); }
DEV float h2sum(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return __low2float(h) + __high2float(h); }
DEV uint32_t hh(float v) { __half2 h = __float2half2_rn(v); return *reinterpret_cast<uint32_t*>(&h); }
#if SLV_ICVT
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  const uint32_t ra = __byte_perm(x, 0, 0x1404), rb = __byte_perm(x, 0, 0x3424);
  a = ((ra >> 1) & 0x3F803F80u) | (ra & 0x80008000u);
  b = ((rb >> 1) & 0x3F803F80u) | (rb & 0x80008000u);
}
#ifndef VCVT_SCALE
#define VCVT_SCALE 256.f
#endif
#else
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  if (SLV_ABL & 2) { a = x; b = x ^ 0x1234u; return; }
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
#ifndef VCVT_SCALE
#define VCVT_SCALE 1.f
#endif
#endif
DEV uint32_t f4_fp8(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xFFFFu) | (hi << 16);
}
template <bool RESC = true>
DEV void softmax_h(uint32_t* s16, float* o, float& m0, float& m1, float& l0, float& l1, float qk_scale, float* alo = nullptr) {
  uint32_t a0 = s16[0], a1 = s16[1];
#pragma unroll
  for (int j = 2; j < 36; j += 2) { a0 = hmax2(a0, s16[j]); a1 = hmax2(a1, s16[j + 1]); }
  float mx0 = h2max(a0), mx1 = h2max(a1);
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m0, __half2float(__float2half_rn(mx0 * qk_scale)));
  const float mn1 = fmaxf(m1, __half2float(__float2half_rn(mx1 * qk_scale)));
  const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
  m0 = mn0; m1 = mn1;
  const uint32_t sc2 = hh(qk_scale), n0 = hh(-ms0), n1 = hh(-ms1);
#pragma unroll
  for (int j = 0; j < 36; j++) s16[j] = (SLV_ABL & 1) ? hfma2(s16[j], sc2, (j & 1) ? n1 : n0) : ex2h2(hfma2(s16[j], sc2, (j & 1) ? n1 : n0));
  uint32_t u0 = s16[0], u1 = s16[1], v0 = s16[2], v1 = s16[3];
#pragma unroll
  for (int j = 4; j < 36; j += 4) { u0 = hadd2(u0, s16[j]); u1 = hadd2(u1, s16[j + 1]); v0 = hadd2(v0, s16[j + 2]); v1 = hadd2(v1, s16[j + 3]); }
  l0 = l0 * al0 + h2sum(u0) + h2sum(v0);
  l1 = l1 * al1 + h2sum(u1) + h2sum(v1);
  if constexpr (RESC) {
#pragma unroll
    for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
  } else { alo[0] = al0; alo[1] = al1; }
}
template <int NB>
struct Smem {
  static constexpr bool IP = NB == 2;           // in place: block b = [K b | V8 b], its VH over both
  static constexpr int KT = TR * 64;
  static constexpr int Q = 0;
  static constexpr int K = 4096;
  static constexpr int KS = IP ? 2 * KT : KT;
  static constexpr int V8 = IP ? K + KT : K + NB * KT;
  static constexpr int VH = IP ? K + KT : ((V8 + NB * KT + 1023) / 1024) * 1024;
  static constexpr int BAR = IP ? K + NB * 2 * KT : VH + TR * 128;
  static constexpr int TOTAL = BAR + 16;
  static constexpr int RS = 36;
  static constexpr int RPC = 64 / (16 / NB);
  static constexpr int PUSH = RPC * RS * 4;
  static constexpr int RCV = K;
  static constexpr int STG = IP ? K + KS : VH;
  static_assert((16 / NB) * PUSH <= 2 * KT, "rcv fits K + V8");
  static_assert((16 / NB) * PUSH <= TR * 128, "stg fits VH");
  static_assert(PUSH % 16 == 0, "bulk copy size");
};
template <int NB>
__global__ void __launch_bounds__(128, SLV_MINB)
slv_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
           const int64_t* __restrict__ cache_loc, const int* __restrict__ seq_lens, const int* __restrict__ page_table,
           int pt_stride, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
           const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq,
           __nv_bfloat16* __restrict__ out, int page_size, int window, int rope, float scale_log2,
           float* __restrict__ acc, unsigned* __restrict__ ctr, int nbh
#if !SLV_OST
           , unsigned long long* __restrict__ dbg, int abl
#endif
           ) {
  constexpr int S = 16 / NB;
  using SM = Smem<NB>;
  extern __shared__ uint8_t raw_smem[];
  uint8_t* sm = raw_smem + ((1024u - (s32(raw_smem) & 1023u)) & 1023u);
  const uint32_t base = s32(sm);
  TS(0);
  const int bh = blockIdx.x / S, b = bh >> 1, h = bh & 1;
  const int seq = seq_lens[b];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int rank = (int)cg::this_cluster().block_rank();
  const uint32_t rbar = base + SM::BAR;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"(SLV_DIRECT ? S * SM::RPC * 260 : S * SM::PUSH) : "memory");
#if SLV_QA
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar + 8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar + 8), "r"(64 * 64 + (rank == S - 1 ? 16 * 64 : 0)) : "memory");
#endif
  }
#if SLV_LQ
#elif SLV_RELAX
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
  const bool last = rank == S - 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = tid >> 3, l8 = tid & 7;
  constexpr int RQ = 64 / S;
  const int qR = rank * RQ + (tid >> 3), qj = qR >> 3, qg = qR & 7;
  const bool qth = !SLV_LQ && tid < 8 * RQ;
#if SLV_LQ
  uint4 qrl[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    qrl[k] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + (warp >> 1) + 2 * k) * QKVW + (h * 8 + (gr & 7)) * 64 + l8 * 8);
#endif
  uint4 qraw = make_uint4(0, 0, 0, 0), kvraw = make_uint4(0, 0, 0, 0);
  if (qth) qraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + qj) * QKVW + (h * 8 + qg) * 64 + l8 * 8);
  int64_t kv_loc = 0;
  // DT (with QA): the 16 new-row units (token, K | V) spread over the cluster, NU per CTA (threads < 8 NU), each
  constexpr int NU = 16 / S;
  const bool dth = SLV_QA ? tid < 8 * NU : last;
  const int du = SLV_QA ? rank * NU + gr : gr;
  if (dth) {
    const int j = du >> 1, isv = du & 1;
    kvraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + j) * QKVW + (16 + 2 * isv + h) * 64 + l8 * 8);
    kv_loc = cache_loc[b * 8 + j];
  }
  __nv_bfloat162 gte[(SM::RPC + 3) / 4];
#pragma unroll
  for (int k = 0; k < (SM::RPC + 3) / 4; ++k) {
    const int i = warp + 4 * k, R = rank * SM::RPC + i, j = R >> 3, g = R & 7;
    gte[k] = i < SM::RPC ? *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)(b * 8 + j) * QKVW + 1280 + (h * 8 + g) * 64 + 2 * lane)
                         : __floats2bfloat162_rn(0.f, 0.f);
  }
#if !SLV_OST && !SLV_NOTS
  if (dbg && tid == 0) { unsigned sid; asm("mov.u32 %0, %smid;" : "=r"(sid)); dbg[blockIdx.x * 16 + 15] = sid + 1; }
#endif
  float qpos = 0.f, kpos = 0.f, ifr[4] = {0.f, 0.f, 0.f, 0.f};
  if (rope) {
    if (qth) qpos = (float)positions[b * 8 + qj];
#if SLV_LQ
    qpos = (float)positions[b * 8 + (warp >> 1) + 2 * (lane >> 3)];
#endif
    if (dth) kpos = (float)positions[b * 8 + (du >> 1)];
#pragma unroll
    for (int i = 0; i < 4; ++i) ifr[i] = inv_freq[l8 * 4 + i];
  }
  const float ksc = *k_scale_p, vsc_in = *v_scale_p;
  const int lo = seq - (window - 1);
  const int s0 = lo + rank * NB * BK;
  auto tailkv = [&]() {
  {
    if (SLV_QA ? warp == 0 : last) {
      const int j = du >> 1, isv = du & 1;
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvraw);
      float y[8], s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); y[2 * i] = f.x; y[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) s2 = fmaf(y[i], y[i], s2);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
      if (!isv) {
        const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] *= r;
        if (rope) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float sn, cs;
            sincosf(kpos * ifr[i], &sn, &cs);
            const float e = y[2 * i], o = y[2 * i + 1];
            y[2 * i] = e * cs - o * sn;
            y[2 * i + 1] = e * sn + o * cs;
          }
        }
      }
      const float inv = 1.f / (isv ? vsc_in : ksc);
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] *= inv;
      const uint2 val = make_uint2(f4_fp8(y[0], y[1], y[2], y[3]), f4_fp8(y[4], y[5], y[6], y[7]));
      if (dth) {
        *reinterpret_cast<uint2*>((isv ? v_cache : k_cache) + kv_loc * 128 + h * 64 + l8 * 8) = val;
        const int kidx = (window - 1 + j) - (S - 1) * NB * BK;
        const int bi = kidx / BK, row = kidx % BK, ci = l8 >> 1;
        const uint32_t ta = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + row * 64 + ((ci ^ ((row >> 1) & 3)) << 4) + (l8 & 1) * 8;
#if SLV_QA
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(ta, S - 1)), "r"(val.x), "r"(val.y), "r"(mapa(rbar + 8, S - 1)) : "memory");
#else
        sts64(ta, val.x, val.y);
#endif
      }
    }
  }
  };
  TS(1);
  // slots: warp w owns tile rows [36 w, 36 w + 36) of every block: lane l looks up row 36 w + l (and 36 w + 32 + l,
  const int* ptb = page_table + (int64_t)b * pt_stride;
  int sl[NB][2];
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int c = 36 * warp + lane + 32 * rr, tt = s0 + bi * BK + c;
      int v = -1;
      if (rr == 1 && lane >= 4) v = -3;
      else if (c < BK && tt >= 0 && tt < seq) v = page_size == 1 ? __ldg(ptb + tt) : __ldg(ptb + tt / page_size) * page_size + tt % page_size;
      else if (c < BK && tt >= seq && tt < seq + 8) v = -2;
      sl[bi][rr] = v;
    }
  }
#if SLV_LF
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    const int isv = (lane >> 2) & 1, ch = lane & 3;
#pragma unroll
    for (int it = 0; it < 9; ++it) {
      const int rl = 4 * it + (lane >> 3);
      const int v0 = __shfl_sync(0xffffffffu, sl[bi][0], rl & 31), v1 = __shfl_sync(0xffffffffu, sl[bi][1], rl & 31);
      const int v = rl < 32 ? v0 : v1;
      if (v == -2) continue;
      const int c = 36 * warp + rl;
      const uint8_t* src = (isv ? v_cache : k_cache) + (v >= 0 ? (int64_t)v * 128 + h * 64 + ch * 16 : 0);
      const uint32_t dst = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + c * 64 + ((ch ^ ((c >> 1) & 3)) << 4);
      cp16(dst, src, v >= 0 ? 16u : 0u);
    }
    cp_commit();
  }
#endif
#if SLV_LQ
  // every CTA builds all 64 q rows itself: no DSMEM exchange and no two cluster barriers on the way to the first QK
  {
    TS(11);
    float cs4[4], sn4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { cs4[i] = 1.f; sn4[i] = 0.f; if (rope) sincosf(qpos * ifr[i], &sn4[i], &cs4[i]); }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qrl[k]);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float cs = __shfl_sync(0xffffffffu, cs4[i], 8 * k + l8), sn = __shfl_sync(0xffffffffu, sn4[i], 8 * k + l8);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int R = gr + 16 * k, ci = l8 >> 1;
      sts64(base + SM::Q + R * 64 + ((ci ^ ((R >> 1) & 3)) << 4) + (l8 & 1) * 8, f4_fp8(x[0], x[1], x[2], x[3]), f4_fp8(x[4], x[5], x[6], x[7]));
    }
    TS(12);
    TS(13);
  }
#else
  // q prologue: this CTA's RQ rows -> E4M3 -> every peer's Q tile (row R = token * 8 + head-in-group)
  {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    TS(11);
    if (qth) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float sn, cs;
          sincosf(qpos * ifr[i], &sn, &cs);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int ci = l8 >> 1;
      const uint32_t qa = base + SM::Q + qR * 64 + ((ci ^ ((qR >> 1) & 3)) << 4) + (l8 & 1) * 8;
      const uint32_t w0 = f4_fp8(x[0], x[1], x[2], x[3]), w1 = f4_fp8(x[4], x[5], x[6], x[7]);
#pragma unroll
      for (int pr = 0; pr < S; ++pr)
#if SLV_QA
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(qa, pr)), "r"(w0), "r"(w1), "r"(mapa(rbar + 8, pr)) : "memory");
#else
        asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(mapa(qa, pr)), "r"(w0), "r"(w1) : "memory");
#endif
    }
    TS(12);
#if SLV_QA
    TS(13);
    tailkv();
#elif SLV_QF
    asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
    TS(13);
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#else
    if (tid < 8 * RQ) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    else asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    TS(13);
#endif
  }
#endif
#if !SLV_LF
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    const int isv = (lane >> 2) & 1, ch = lane & 3;
#pragma unroll
    for (int it = 0; it < 9; ++it) {
      const int rl = 4 * it + (lane >> 3);
      const int v0 = __shfl_sync(0xffffffffu, sl[bi][0], rl & 31), v1 = __shfl_sync(0xffffffffu, sl[bi][1], rl & 31);
      const int v = rl < 32 ? v0 : v1;
      if (v == -2) continue;
      const int c = 36 * warp + rl;
      const uint8_t* src = (isv ? v_cache : k_cache) + (v >= 0 ? (int64_t)v * 128 + h * 64 + ch * 16 : 0);
      const uint32_t dst = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + c * 64 + ((ch ^ ((c >> 1) & 3)) << 4);
      cp16(dst, src, v >= 0 ? 16u : 0u);
    }
    cp_commit();
  }
#endif
  TS(2);
#if !SLV_QA
  tailkv();
#endif
  fence_async();
  TS(3);
  const int w = warp;
  const float qk_scale = scale_log2 * ksc;
  const float vsc = vsc_in * VCVT_SCALE;
  const uint64_t dq0 = desc64(base + SM::Q), dq1 = dq0 + 2;
  const uint64_t dvh = desc128(base + SM::VH);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
  uint32_t s16[36];
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    if (bi + 1 < NB) cp_wait<1>(); else cp_wait<0>();
#if SLV_QA
    if (!SLV_LQ && bi == 0) {
      uint32_t ok = 0;
      while (!ok)
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(ok) : "r"(rbar + 8) : "memory");
    }
#else
    if (!SLV_LQ && bi == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
    fence_async();
    __syncthreads();
    if (bi == 0) TS(4);
    wg_fence();
    const uint64_t dk = desc64(base + SM::K + bi * SM::KS);
    qk144h(s16, dq0, dk, 0);
    qk144h(s16, dq1, dk + 2, 1);
    wg_commit();
    if constexpr (!SM::IP) {
    // V block bi -> f16 (thread t converts tile rows t and, t < 16, 128 + t)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int row = tid + 128 * rr;
      if (rr == 1 && tid >= TR - 128) break;
      const int vs_ = SM::V8 + bi * SM::KS + row * 64, vd_ = SM::VH + row * 128;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const uint4 x = lds128(base + vs_ + ((c ^ ((row >> 1) & 3)) << 4));
        uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
        cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
        sts128(base + vd_ + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
        sts128(base + vd_ + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
      }
    }
    fence_async();
    __syncthreads();   // the whole V conversion is visible to P.V
    }
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < 36; r++) rf(s16[r]);
    if constexpr (SM::IP) {
      const uint32_t blk = base + SM::K + bi * SM::KS;
      uint4 hold[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = 72 + (task >> 2), c = task & 3;
        if (task < 288) hold[k] = lds128(blk + SM::KT + row * 64 + ((c ^ ((row >> 1) & 3)) << 4));
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = task >> 2, c = task & 3;
        if (task < 288) {
          const uint4 x = lds128(blk + SM::KT + row * 64 + ((c ^ ((row >> 1) & 3)) << 4));
          uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
          cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
          sts128(blk + row * 128 + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
          sts128(blk + row * 128 + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = 72 + (task >> 2), c = task & 3;
        if (task < 288) {
          const uint4 x = hold[k];
          uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
          cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
          sts128(blk + row * 128 + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
          sts128(blk + row * 128 + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
        }
      }
      fence_async();
      __syncthreads();
    }
    if (!SM::IP && bi == NB - 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (bi == 0) TS(5);
    const int bl = s0 + bi * BK;
    const bool interior = bl >= 0 && bl >= seq - window + 8 && bl + BK <= seq;
    if (interior) {
#pragma unroll
      for (int jj = 32; jj < 36; jj++) {
        const int col = (jj >> 1) * 8 + (lane & 3) * 2;
        uint32_t keep = 0xFFFFFFFFu;
        if (col >= BK) keep &= 0xFFFF0000u;
        if (col + 1 >= BK) keep &= 0x0000FFFFu;
        s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
      }
    } else {
      int cb[2], lo2[2], hi2[2]; unsigned span[2];
#pragma unroll
      for (int hl = 0; hl < 2; ++hl) {
        const int j = 2 * w + hl;
        int lo_ = max(max(seq + j - window + 1 - bl, -bl), 0), hi_ = min(BK - 1, seq + j - bl);
        if (hi_ < lo_) { lo_ = 1 << 20; hi_ = 1 << 20; }
        cb[hl] = 2 * (lane & 3) - lo_;
        span[hl] = (unsigned)(hi_ - lo_);
        lo2[hl] = lo_; hi2[hl] = hi_;
      }
      const int glo = max(lo2[0], lo2[1]), ghi = min(hi2[0], hi2[1]);
      if (glo <= 8 && ghi >= 111) {
#pragma unroll
        for (int jj = 0; jj < 36; jj++) {
          if (jj >= 2 && jj < 28) continue;
          const int d = cb[jj & 1] + (jj >> 1) * 8;
          const uint32_t keep = ((unsigned)d <= span[jj & 1] ? 0x0000FFFFu : 0u) | ((unsigned)(d + 1) <= span[jj & 1] ? 0xFFFF0000u : 0u);
          s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < 36; jj++) {
          const int d = cb[jj & 1] + (jj >> 1) * 8;
          const uint32_t keep = ((unsigned)d <= span[jj & 1] ? 0x0000FFFFu : 0u) | ((unsigned)(d + 1) <= span[jj & 1] ? 0xFFFF0000u : 0u);
          s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
        }
      }
    }
#if SLV_OST
    if (SM::IP && bi == 1) {
      float al[2];
      softmax_h<false>(s16, o, m0, m1, l0, l1, qk_scale, al);
      const uint32_t ob = base + SM::K;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint4 x = lds128(ob + (q * 128 + tid) * 16);
        o[4 * q] = __uint_as_float(x.x) * al[0]; o[4 * q + 1] = __uint_as_float(x.y) * al[0];
        o[4 * q + 2] = __uint_as_float(x.z) * al[1]; o[4 * q + 3] = __uint_as_float(x.w) * al[1];
      }
    } else
#endif
    softmax_h(s16, o, m0, m1, l0, l1, qk_scale);
#if !SLV_OST
    if (bi == 0) TS(6);
#endif
#pragma unroll
    for (int r = 0; r < 32; r++) rf(o[r]);
    wg_fence();
#pragma unroll
    const uint64_t dvb = SM::IP ? desc128(base + SM::K + bi * SM::KS) : dvh;
#pragma unroll
    for (int kk = 0; kk < ((SLV_ABL & 4) ? 1 : 9); kk++) pv64(o, s16[4 * kk], s16[4 * kk + 1], s16[4 * kk + 2], s16[4 * kk + 3], dvb + kk * 128);
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < 32; r++) rf(o[r]);
    if (SM::IP && bi == 0) {
      __syncthreads();
#if SLV_OST
      const uint32_t ob = base + SM::K;
#pragma unroll
      for (int q = 0; q < 8; ++q)
        sts128(ob + (q * 128 + tid) * 16, make_uint4(__float_as_uint(o[4 * q]), __float_as_uint(o[4 * q + 1]),
                                                     __float_as_uint(o[4 * q + 2]), __float_as_uint(o[4 * q + 3])));
#else
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
    }
    if (bi + 1 < NB) __syncthreads();
  }
#if SLV_OST
  if constexpr (SM::IP) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
  TS(7);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // max-free merge: rows of o * v_scale * 2^m and l * 2^m staged per owner (row R owned by rank R / RPC), pushed
  constexpr int RPC = SM::RPC;
#if SLV_DIRECT
#error "SLV_DIRECT (st.async merge) was killed: +3..29% (lab/prof/slv13_direct.txt); the merge rows are f16 now"
#else
  const uint32_t stg = base + SM::STG;
  __syncthreads();
  {
    const float f0 = ex2f(m0), f1 = ex2f(m1);
    const int g = lane >> 2, q4 = lane & 3;
#pragma unroll
    for (int hl = 0; hl < 2; ++hl) {
      const int R = 16 * w + g + 8 * hl;
      const float f = hl ? f1 : f0;
      const uint32_t row = stg + R * SM::RS * 4;
      const float ll = hl ? l1 : l0, il = ll > 0.f ? __frcp_rn(ll) : 0.f;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const __half2 hv = __floats2half2_rn(o[nb * 4 + 2 * hl] * il, o[nb * 4 + 2 * hl + 1] * il);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(row + (nb * 4 + q4) * 4), "r"(*reinterpret_cast<const uint32_t*>(&hv)) : "memory");
      }
      if (q4 == 0) stsf(row + 32 * 4, ll * f);
    }
  }
  fence_async();
  // is ~45 ns per bulk copy per issuing warp: lab/prof/slv15_count_b.txt). With the f16 rows: paired raw x3 b1 -3.0%,
  __syncwarp();
  float2 sge[(RPC + 3) / 4];
#pragma unroll
  for (int k = 0; k < (RPC + 3) / 4; ++k) {
    const float2 gf = __bfloat1622float2(gte[k]);
    sge[k] = make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  TS(8);
  if (lane < 16 / RPC) {
    const int ow = 16 * w / RPC + lane;
    const uint32_t src = stg + ow * RPC * SM::RS * 4;
    const uint32_t dst = mapa(base + SM::RCV + rank * SM::PUSH, ow);
    const uint32_t rb = mapa(rbar, ow);
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "r"(src), "r"(SM::PUSH), "r"(rb) : "memory");
  }
  {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(ok) : "r"(rbar) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
  TS(9);
  const uint32_t rcv = base + SM::RCV;
#pragma unroll
  for (int k = 0; k < (RPC + 3) / 4; ++k) {
    const int i = w + 4 * k;
    if (i < RPC) {
      const int R = rank * RPC + i, j = R >> 3, g = R & 7;
      const __nv_bfloat162 gt = gte[k];
      float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
      for (int c = 0; c < S; ++c) {
        const uint32_t row = rcv + (c * RPC + i) * SM::RS * 4;
        uint32_t hv; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(hv) : "r"(row + 4 * lane) : "memory");
        const float wc = ldsf(row + 128);
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&hv));
        n0 = fmaf(wc, v2.x, n0);
        n1 = fmaf(wc, v2.y, n1);
        den += wc;
      }
      const float inv = vsc * __frcp_rn(den);
      n0 *= inv; n1 *= inv;
      float ss = n0 * n0 + n1 * n1;
#pragma unroll
      for (int of = 16; of > 0; of >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, of);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      (void)gt;
      *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(b * 8 + j) * 1024 + (h * 8 + g) * 64 + 2 * lane) =
          __floats2bfloat162_rn(n0 * rn * sge[k].x, n1 * rn * sge[k].y);
    }
  }
  TS(10);
#if !SLV_DIRECT
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
void slv(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t page_size, int64_t window,
         int64_t rope, double scale_log2, torch::Tensor acc, torch::Tensor ctr, int64_t nb, torch::Tensor dbg,
         int64_t abl) {
  const int batch = seq_lens.size(0);
  const int nbh = batch * 2;
  auto launch = [&](auto kern, int S, int smem) {
    static bool configured[2] = {false, false};
    const int slot = S == 16 ? 0 : 1;
    if (!configured[slot]) {
      cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      TORCH_CHECK(e1 == cudaSuccess, "slv: smem ", smem, ": ", cudaGetErrorString(e1));
      if (S > 8) {
        cudaError_t e2 = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        TORCH_CHECK(e2 == cudaSuccess, "slv: cluster attr: ", cudaGetErrorString(e2));
      }
      int ncl = 0;
      cudaLaunchConfig_t qc = {};
      qc.gridDim = dim3(nbh * S); qc.blockDim = dim3(128); qc.dynamicSmemBytes = smem;
      cudaLaunchAttribute qa[1];
      qa[0].id = cudaLaunchAttributeClusterDimension;
      qa[0].val.clusterDim.x = S; qa[0].val.clusterDim.y = 1; qa[0].val.clusterDim.z = 1;
      qc.attrs = qa; qc.numAttrs = 1;
      cudaOccupancyMaxActiveClusters(&ncl, kern, &qc);
      cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
      if (getenv("SLV_VERBOSE")) printf("slv: S %d smem %d regs %d max active clusters %d (need %d)\n", S, smem, fa.numRegs, ncl, nbh);
      configured[slot] = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nbh * S);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t el = cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (const int64_t*)positions.data_ptr<int64_t>(),
        (const int64_t*)cache_loc.data_ptr<int64_t>(), (const int*)seq_lens.data_ptr<int>(),
        (const int*)page_table.data_ptr<int>(), (int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(v_cache.data_ptr()), (const float*)k_scale.data_ptr<float>(),
        (const float*)v_scale.data_ptr<float>(), (const float*)inv_freq.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)page_size, (int)window, (int)rope, (float)scale_log2,
        acc.data_ptr<float>(), reinterpret_cast<unsigned*>(ctr.data_ptr<int>()), nbh
#if !SLV_OST
        , dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr, (int)abl
#endif
        );
    TORCH_CHECK(el == cudaSuccess, "slv: launch: ", cudaGetErrorString(el));
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "slv: launch: ", cudaGetErrorString(e));
  };
  if (nb == 1) launch(slv_kernel<1>, 16, Smem<1>::TOTAL + 1024);
  else launch(slv_kernel<2>, 8, Smem<2>::TOTAL + 1024);
}"""
_Q5_COMP = r"""    if (qth) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float sn, cs;
          sincosf(qpos * ifr[i], &sn, &cs);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int ci = l8 >> 1;
      qa_ = base + SM::Q + qR * 64 + ((ci ^ ((qR >> 1) & 3)) << 4) + (l8 & 1) * 8;
      qw0 = f4_fp8(x[0], x[1], x[2], x[3]); qw1 = f4_fp8(x[4], x[5], x[6], x[7]);
    }"""
_Q5_STORE = r"""
    if (qth) {
#pragma unroll
      for (int pr = 0; pr < S; ++pr)
        asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(mapa(qa_, pr)), "r"(qw0), "r"(qw1) : "memory");
    }
"""
def _slv_q5(s):
    cw = '    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n'
    ca = '    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n'
    cr = '    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // our q rows are in every peer\n'
    st = "    __syncthreads();\n"
    reps = [("const bool qth = !SLV_LQ && tid < 8 * RQ;", "const bool qth = !SLV_LQ && (tid >> 5) == 4;"),
            ("const int qR = rank * RQ + (tid >> 3), qj = qR >> 3, qg = qR & 7;",
             "const int qR = rank * RQ + ((tid & 31) >> 3), qj = qR >> 3, qg = qR & 7;"),
            ("  const bool last = rank == S - 1;\n", "  const bool last = rank == S - 1 && threadIdx.x < 128;\n"),
            ("__global__ void __launch_bounds__(128, SLV_MINB)", "__global__ void __launch_bounds__(160, 4)"),
            ("qc.blockDim = dim3(128)", "qc.blockDim = dim3(160)"),
            ("static bool configured[2] = {false, false};", "static bool configured_q5[2] = {false, false};"),
            ("    if (!configured[slot]) {", "    if (!configured_q5[slot]) {"), ("      configured[slot] = true;", "      configured_q5[slot] = true;"), ("cfg.blockDim = dim3(128);", "cfg.blockDim = dim3(160);"),
            ("  TS(1);\n  // slots:", "  TS(1);\n  if (tid >= 128) {   // the q warp (Q5)\n    uint32_t qa_ = 0, qw0 = 0, qw1 = 0;\n" + _Q5_COMP + cw + "    TS(11);\n" + _Q5_STORE + cr + cw + st + st + ca + st
             + cw + ca + cw + "    return;\n  }\n  // slots:")]
    for o, n in reps:
        assert s.count(o) == 1, o
        s = s.replace(o, n)
    a = s.index("  // q prologue: this CTA's RQ rows")
    b = s.index("#if !SLV_LF\n", a)
    return s[:a] + "  {\n" + cw + "    TS(11);\n" + ca + "    TS(12);\n    TS(13);\n  }\n#endif\n" + s[b:]
_S32_FN = r"""DEV void qk144f(float* d, uint64_t da, uint64_t db, int scale_d) { QK144F_ASM }
DEV void qk80f(float* d, uint64_t da, uint64_t db, int scale_d) { QK80F_ASM }
DEV void qk64f(float* d, uint64_t da, uint64_t db, int scale_d) { QK64F_ASM }
DEV uint32_t pk2h(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
template <bool RESC = true, int NE = 72>
DEV void softmax_f(const float* sf, uint32_t* p16, float* o, float& m0, float& m1, float& l0, float& l1, float qk_scale, float* alo = nullptr) {
  float a0 = sf[0], b0 = sf[1], a1 = sf[2], b1 = sf[3];
#pragma unroll
  for (int e = 4; e < NE; e += 4) { a0 = fmaxf(a0, sf[e]); b0 = fmaxf(b0, sf[e + 1]); a1 = fmaxf(a1, sf[e + 2]); b1 = fmaxf(b1, sf[e + 3]); }
  float mx0 = fmaxf(a0, b0), mx1 = fmaxf(a1, b1);
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m0, mx0 * qk_scale), mn1 = fmaxf(m1, mx1 * qk_scale);
  const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
  m0 = mn0; m1 = mn1;
  const float n0 = -ms0, n1 = -ms1;
  float u0 = 0.f, v0 = 0.f, u1 = 0.f, v1 = 0.f;
#pragma unroll
  for (int j = 0; j < NE / 2; j += 2) {
#if SLV_S32 == 2
    const uint32_t x0 = ex2h2(pk2h(fmaf(sf[2 * j], qk_scale, n0), fmaf(sf[2 * j + 1], qk_scale, n0)));
    const uint32_t x1 = ex2h2(pk2h(fmaf(sf[2 * j + 2], qk_scale, n1), fmaf(sf[2 * j + 3], qk_scale, n1)));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&x1));
    u0 += f0.x; v0 += f0.y; u1 += f1.x; v1 += f1.y;
    p16[j] = x0; p16[j + 1] = x1;
#else
    const float p0 = ex2f(fmaf(sf[2 * j], qk_scale, n0)), q0 = ex2f(fmaf(sf[2 * j + 1], qk_scale, n0));
    const float p1 = ex2f(fmaf(sf[2 * j + 2], qk_scale, n1)), q1 = ex2f(fmaf(sf[2 * j + 3], qk_scale, n1));
    u0 += p0; v0 += q0; u1 += p1; v1 += q1;
    p16[j] = pk2h(p0, q0); p16[j + 1] = pk2h(p1, q1);
#endif
  }
  l0 = l0 * al0 + (u0 + v0);
  l1 = l1 * al1 + (u1 + v1);
  if constexpr (RESC) {
#pragma unroll
    for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
  } else { alo[0] = al0; alo[1] = al1; }
}"""
_S32_CHUNK = r"""    if constexpr (NB == 1) {
      const int bl = s0 + bi * BK;
      const bool interior = bl >= 0 && bl >= seq - window + 8 && bl + BK <= seq;
      int cb[2], lo2[2], hi2[2]; unsigned span[2];
#pragma unroll
      for (int hl = 0; hl < 2; ++hl) {
        const int j = 2 * w + hl;
        int lo_ = max(max(seq + j - window + 1 - bl, -bl), 0), hi_ = min(BK - 1, seq + j - bl);
        if (hi_ < lo_) { lo_ = 1 << 20; hi_ = 1 << 20; }
        cb[hl] = 2 * (lane & 3) - lo_;
        span[hl] = (unsigned)(hi_ - lo_);
        lo2[hl] = lo_; hi2[hl] = hi_;
      }
      const bool edge8 = max(lo2[0], lo2[1]) <= 8 && min(hi2[0], hi2[1]) >= 111;
      auto msk = [&](float* x, const int j0, const int j1) {
#pragma unroll
        for (int jj = j0; jj < j1; jj++) {
          const int d = cb[jj & 1] + (jj >> 1) * 8, col = (jj >> 1) * 8 + (lane & 3) * 2;
          bool k0, k1;
          if (interior) { k0 = col < BK; k1 = col + 1 < BK; }
          else if (edge8 && jj >= 2 && jj < 28) { k0 = k1 = true; }
          else { k0 = (unsigned)d <= span[jj & 1]; k1 = (unsigned)(d + 1) <= span[jj & 1]; }
          x[2 * (jj - j0)] = k0 ? x[2 * (jj - j0)] : NEG_INF;
          x[2 * (jj - j0) + 1] = k1 ? x[2 * (jj - j0) + 1] : NEG_INF;
        }
      };
      wg_fence();
      const uint64_t dk = desc64(base + SM::K + bi * SM::KS);
      qk80f(sf, dq0, dk, 0);
      qk80f(sf, dq1, dk + 2, 1);
      wg_commit();
VCONV_NIP
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < 40; r++) rf(sf[r]);
      msk(sf, 0, 20);
      if (bi == 0) { float al_[2]; softmax_f<false, 40>(sf, s16, o, m0, m1, l0, l1, qk_scale, al_); }
      else softmax_f<true, 40>(sf, s16, o, m0, m1, l0, l1, qk_scale);
#pragma unroll
      for (int r = 0; r < 32; r++) rf(o[r]);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 5; kk++) pv64(o, s16[4 * kk], s16[4 * kk + 1], s16[4 * kk + 2], s16[4 * kk + 3], dvh + kk * 128);
      wg_commit();
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < 32; r++) rf(o[r]);
      wg_fence();
      qk64f(sf + 40, dq0, dk + 320, 0);
      qk64f(sf + 40, dq1, dk + 322, 1);
      wg_commit();
      wg_wait<0>();
#pragma unroll
      for (int r = 40; r < 72; r++) rf(sf[r]);
      if (bi == NB - 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      msk(sf + 40, 20, 36);
      softmax_f<true, 32>(sf + 40, s16 + 20, o, m0, m1, l0, l1, qk_scale);
#pragma unroll
      for (int r = 0; r < 32; r++) rf(o[r]);
      wg_fence();
#pragma unroll
      for (int kk = 5; kk < 9; kk++) pv64(o, s16[4 * kk], s16[4 * kk + 1], s16[4 * kk + 2], s16[4 * kk + 3], dvh + kk * 128);
      wg_commit();
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < 32; r++) rf(o[r]);
    } else {"""
def _slv_s32(s, mode=1):
    tag = str(mode)
    mode = int(tag[0])
    assert mode in (1, 2) and set(tag[1:]) <= set("fclmpvk"), tag
    q5 = "__launch_bounds__(128, SLV_MINB)" not in s
    chunk = "f" not in tag and (not q5 or "c" in tag)
    if "m" not in tag:
        if not q5:
            o = "__global__ void __launch_bounds__(128, SLV_MINB)"
            s = s.replace(o, "__global__ void __launch_bounds__(128, NB == 2 ? 4 : SLV_MINB)" if chunk or "k" in tag else
                          "__global__ void __launch_bounds__(128, 4)")
        else:
            import re as _re
            m = _re.search(r"__global__ void __launch_bounds__\(160, (\d+)\)", s)
            s = s.replace(m.group(0), f"__global__ void __launch_bounds__(160, NB == 2 ? 3 : {m.group(1)})" if chunk else
                          "__global__ void __launch_bounds__(160, 3)")
    if chunk and "p" in tag:
        pass
    else:
        chunk_src = _S32_CHUNK
    if chunk:
        a = s.index("    if constexpr (!SM::IP) {\n    // V block bi -> f16")
        e = "    __syncthreads();   // the whole V conversion is visible to P.V\n    }\n"
        v_nip = s[a:s.index(e, a) + len(e)]
        a = s.index("    wg_fence();\n    const uint64_t dk = desc64(base + SM::K + bi * SM::KS);\n")
        e = "    wg_commit();\n    wg_wait<0>();\n#pragma unroll\n    for (int r = 0; r < 32; r++) rf(o[r]);\n"
        b = s.index(e, a) + len(e)
        s = s[:a] + chunk_src.replace("VCONV_NIP\n", v_nip) + s[a:b] + "    }\n" + s[b:]
    fn = (_S32_FN.replace("QK144F_ASM", _slv_wgmma_asm_hf(72, "m64n144k32.f32.e4m3.e4m3"))
          .replace("QK80F_ASM", _slv_wgmma_asm_hf(40, "m64n80k32.f32.e4m3.e4m3"))
          .replace("QK64F_ASM", _slv_wgmma_asm_hf(32, "m64n64k32.f32.e4m3.e4m3")))
    reps = [("template <int NB>\nstruct Smem {", fn + "template <int NB>\nstruct Smem {"),
            ("  uint32_t s16[36];\n", "  uint32_t s16[36];\n  float sf[72];\n"),
            ("    qk144h(s16, dq0, dk, 0);\n    qk144h(s16, dq1, dk + 2, 1);\n", "    qk144f(sf, dq0, dk, 0);\n    qk144f(sf, dq1, dk + 2, 1);\n"),
            ("    for (int r = 0; r < 36; r++) rf(s16[r]);\n", "    for (int r = 0; r < 72; r++) rf(sf[r]);\n"),
            ("      softmax_h<false>(s16, o, m0, m1, l0, l1, qk_scale, al);", "      softmax_f<false>(sf, s16, o, m0, m1, l0, l1, qk_scale, al);"),
            ("    softmax_h(s16, o, m0, m1, l0, l1, qk_scale);",
             "    if (bi == 0) { float al_[2]; softmax_f<false>(sf, s16, o, m0, m1, l0, l1, qk_scale, al_); }   // o = 0: no rescale\n"
             "    else softmax_f(sf, s16, o, m0, m1, l0, l1, qk_scale);")]
    for o, n in reps:
        assert s.count(o) == 1, o
        s = s.replace(o, n)
    mk = "s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);"
    assert s.count(mk) == 3, mk
    s = s.replace(mk, "sf[2 * jj] = (keep & 0xFFFFu) ? sf[2 * jj] : NEG_INF; sf[2 * jj + 1] = (keep >> 16) ? sf[2 * jj + 1] : NEG_INF;")
    assert "qk144h(s16" not in s and "softmax_h(" not in s.split("struct Smem")[1]
    return f"#define SLV_S32 {mode}\n" + s
_SLV_S32 = 0
_C_S16 = {x for x in __import__('os').environ.get('DL_C_S16', '16').split('+') if x}
_SLV_DECL = ("void slv(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, "
         "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
         "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t page_size, int64_t window, "
         "int64_t rope, double scale_log2, torch::Tensor acc, torch::Tensor ctr, int64_t nb, torch::Tensor dbg, "
         "int64_t abl);")
_SLV_EXTS = {}
_SLV_INV = {}
_SLV_WS = {}
_SLV_NODBG = {}
def _slv_ext(icvt=0, minb=5, relax=1, direct=0, qf=0, abl_=0, lf=0, lq=0, ost=0, qa=0, s32=None):
    pass
def _slv_workspace(dev, batch):
    ws = _SLV_WS.get(dev)
    if ws is None or ws[1].numel() < batch * 2:
        ws = (torch.zeros((batch * 2 * 64 * 65,), dtype=torch.float32, device=dev),
              torch.zeros((batch * 2,), dtype=torch.int32, device=dev))
        _SLV_WS[dev] = ws
    return ws
def sliding_verify_slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                       q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale,
                       nb=1, icvt=0, dbg=None, abl=0, minb=5, relax=1, direct=0, qf=0, abl_=0, lf=None, lq=None, ost=None, qa=None, s32=None):
    batch = seq_lens.shape[0]
    if lf is None:
        lf = int(batch < 16)
    if lq is None:
        lq = int(nb == 1 and batch >= 16)
    if ost is None:
        ost = int(nb == 2)
    if qa is None:
        qa = int(nb == 2 and not (lq if lq is not None else 0))
    if not (q_len == 8 and window == 2048 and num_q_heads == 16 and num_kv_heads == 2
            and k_cache.dtype == torch.float8_e4m3fn and k_cache.is_contiguous() and v_cache.is_contiguous()
            and qkv.is_contiguous() and qkv.shape[-1] == 2304 and positions.dtype == torch.int64
            and cache_loc.dtype == torch.int64 and seq_lens.dtype == torch.int32
            and torch.cuda.get_device_capability(qkv.device) == (9, 0)):
        pass
    if s32 is None and str(batch) in _C_S16:
        s32 = 0   # decw7c s16: f16-S slv at this batch
    s32 = _SLV_S32 if s32 is None else s32
    try:
        ext = _slv_ext(icvt, minb, relax, direct, qf, abl_, lf, lq, int(ost and nb == 2), int(qa and not lq), s32)
    except Exception as e:
        print(f"attn_slv: unavailable ({type(e).__name__}: {str(e)[-1500:]}); falling back", flush=True)
        _SLV_EXTS[(icvt, minb, relax, direct, qf, abl_, lf, lq, int(ost and nb == 2), int(qa and not lq)) + ((s32,) if s32 else ())] = None
        return None
    dev = qkv.device
    key = (rope_theta, str(dev))
    if key not in _SLV_INV:
        th = rope_theta if rope_theta else 10000.0
        _SLV_INV[key] = (1.0 / (th ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
    if dev not in _SLV_NODBG:
        _SLV_NODBG[dev] = torch.empty((0,), dtype=torch.int64, device=dev)
    out = torch.empty((batch, 8, 1024), dtype=torch.bfloat16, device=dev)
    acc, ctr = _slv_workspace(dev, batch)
    ext.slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, _SLV_INV[key], out,
            page_size, window, int(bool(rope_theta)), float(sm_scale * qk_scale_factor * 1.4426950408889634),
            acc, ctr, nb, dbg if dbg is not None else _SLV_NODBG[dev], abl)
    return out
import math
import os
import torch
_FB2_STAMP = bool(os.environ.get("FB2_STAMP"))
def _fb2_ext():
    global _FB2_EXT
def full_decode_b1(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads, num_kv_heads,
                   page_size, sm_scale, qk_scale_factor, eps=1e-5, cfg=None):
    pass
import math
import os
import torch
_FBB_STAMP = bool(os.environ.get("FBB_STAMP"))
def _fbb_ext():
    global _FBB_EXT
def full_decode_batched(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads,
                        num_kv_heads, page_size, sm_scale, qk_scale_factor, eps=1e-5, cfg=None):
    pass
if "full_decode_batched" not in globals():
    pass
if "full_decode_b1" not in globals():
    pass
if "sliding_verify_slv" not in globals():
    pass
if "sliding_attention_decode" not in globals():
    pass
if "attn_verify_full" not in globals():
    pass
def _av_module():
    global _AV_MOD, _AV_FAILED
_SL_MAX_BATCH = 24
_SL_VER_MAX_BATCH = 0
_SLV_MAX_BATCH = 32
_SLV_NB2_ABOVE = 16
_ATT_FB2 = not os.environ.get("OKC_AB_NO_FB2")
_ATT_FBB = not os.environ.get("OKC_AB_NO_FBB")
def gated_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                           q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                           sm_scale):
    batch = qkv.shape[0]
    if (_ATT_FB2 and not window and q_len == 1 and batch == 1 and not rope_theta
            and "full_decode_b1" in globals()):
        pass
    if (_ATT_FBB and not window and q_len == 1 and batch >= 2 and not rope_theta
            and "full_decode_batched" in globals()):
        pass
    if window and q_len == 8 and batch <= _SLV_MAX_BATCH and "sliding_verify_slv" in globals():
        out = sliding_verify_slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                                 q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                                 sm_scale, nb=2 if batch > _SLV_NB2_ABOVE else 1)
        if out is not None:
            return out
    if window and q_len == 8 and batch <= _SL_VER_MAX_BATCH and "sliding_attention_decode" in globals():
        pass
    if (window and q_len == 1 and "sliding_attention_decode" in globals()
            and (batch <= _SL_MAX_BATCH or ("sl_decode_gm" in globals() and sl_decode_gm(batch, q_len, qkv.device)))):
        out = sliding_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale,
                                       v_scale, q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta,
                                       qk_scale_factor, sm_scale)
        if out is not None:
            return out
import math
from typing import TypedDict
import torch
class _vja_Config(TypedDict):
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
class _vja_Inputs(TypedDict):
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
    config: _vja_Config
_vja_CUDA_SRC = r"""#include <torch/extension.h>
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
#ifndef OKC_RARE
#define OKC_RARE 1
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
#ifndef OKC_PGL2
#define OKC_PGL2 0
#endif
#ifndef OKC_XP_NOLOAD
#define OKC_XP_NOLOAD 0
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
#ifndef OKC_FINWARM
#define OKC_FINWARM 0
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1
#endif
#ifndef OKC_PVOV
#define OKC_PVOV 0
#endif
#ifndef OKC_UNRC
#define OKC_UNRC 1
#endif
#ifndef OKC_SKEW
#define OKC_SKEW 0
#endif
#ifndef OKC_XP_LDMODE
#define OKC_XP_LDMODE 0
#endif
#ifndef OKC_PFIRST
#define OKC_PFIRST 0
#endif
#ifndef OKC_DYNT
#define OKC_DYNT 0
#endif
#ifndef OKC_TQ
#define OKC_TQ 0
#endif
#ifndef OKC_TQLA
#define OKC_TQLA 1
#endif
#ifndef OKC_TQXP
#define OKC_TQXP 0
#endif
#ifndef OKC_TQMINB
#define OKC_TQMINB 1
#endif
#ifndef OKC_ST8TQ
#define OKC_ST8TQ 8
#endif
#ifndef OKC_XP_SHTAB
#define OKC_XP_SHTAB 0
#endif
#ifndef OKC_XP_LOADONLY
#define OKC_XP_LOADONLY 0
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0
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
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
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
#ifndef OKC_ST1F
#define OKC_ST1F 3
#endif
#ifndef OKC_STN
#define OKC_STN 3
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
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1
#endif
#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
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
#ifndef OKC_FW1
#define OKC_FW1 0
#endif
#ifndef OKC_FWHINT
#define OKC_FWHINT 1000
#endif
#ifndef OKC_PGLA
#define OKC_PGLA 0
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
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
template <int L, bool F>
struct Cfg {
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr bool TQ = (L == 8) && F && OKC_TQ && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR &&
                             !OKC_F2 && OKC_WS && OKC_WS8 && !OKC_DYNT;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2 || TQ) ? 512 : 256);
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = WS ? (F2 ? 1 : (TQ ? OKC_TQMINB : OKC_WSMINB)) : (S2 ? 1 : 2);
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : (TQ ? OKC_ST8TQ : OKC_ST8F))) : (S2 ? 6 : OKC_STN);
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
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int tma;
  int coop;
  int lp;
  int lrb;
  int off32;
  int w0;
  int resident;
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;
  int pdlf;
  CUtensorMap tk, tv;
  CUtensorMap tpt;
};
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
__device__ __forceinline__ void mbar_wait_full_hint(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1, %2;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity), "n"(OKC_FWHINT) : "memory");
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
#else
  red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#ifndef OKC_W0NW
#define OKC_W0NW 0
#endif
#ifndef OKC_DDIV
#define OKC_DDIV 0
#endif
#ifndef OKC_W0TEST
#define OKC_W0TEST 0
#endif
#ifndef OKC_SEGBAL
#define OKC_SEGBAL 0
#endif
#ifndef OKC_FP8
#define OKC_FP8 0
#endif
#ifndef OKC_LDSM2
#define OKC_LDSM2 0
#endif
#ifndef OKC_PPG
#define OKC_PPG 0
#endif
#ifndef OKC_XP_NOPV
#define OKC_XP_NOPV 0
#endif
#ifndef OKC_W0PR
#define OKC_W0PR 0
#endif
#ifndef OKC_SNT
#define OKC_SNT 0
                        // request is finalized by split h % n_splits, which polls the partials (no reds, ticket or fence)
#endif
#ifndef OKC_WSPF
#define OKC_WSPF 0      // (winattn5) per-request kernels: L2 prefetch, in the prologue, of the workspace lines the merge will
                        // judge (and serving) find the workspace cold in L2, so every merge atomic / poll was a DRAM trip
#endif
#ifndef OKC_NEWSPLIT
#define OKC_NEWSPLIT 0
#endif
#ifndef OKC_NKDIRECT
#define OKC_NKDIRECT 0
#endif
#ifndef OKC_NKDBG
#define OKC_NKDBG 0
#endif
#ifndef OKC_LATECW
#define OKC_LATECW 0
#endif
#ifndef OKC_XP_NOCW
#define OKC_XP_NOCW 0
#endif
#ifndef OKC_XP_NONEW
#define OKC_XP_NONEW 0
#endif
#ifndef OKC_XP_NORED
#define OKC_XP_NORED 0
#endif
#ifndef OKC_FPW4
#define OKC_FPW4 0
#endif
#ifndef OKC_GATEPF
#define OKC_GATEPF 0
#endif
#ifndef OKC_PF8
#define OKC_PF8 0
#endif
#ifndef OKC_TLDBG
#define OKC_TLDBG 0
#endif
#define TLX_STAMP(p, w) do { } while (0)
#define TL_STAMP(p, w) do { } while (0)
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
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
__device__ __forceinline__ void wgmma_m64n32k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n32k32_e4m3_rs(float* d, const uint32_t* a, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
#endif
}
__device__ __forceinline__ bool bar_red_or(int id, bool v) {
  uint32_t r;
  asm volatile("{\n.reg .pred pi, po;\nsetp.ne.u32 pi, %1, 0;\nbarrier.cta.red.or.pred po, %2, 128, pi;\nselp.u32 %0, 1, 0, po;\n}\n"
               : "=r"(r) : "r"((uint32_t)v), "r"(id) : "memory");
  return r != 0u;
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
// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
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
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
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
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
#if OKC_SM90
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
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
  float scl[4];             // k_scale, v_scale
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
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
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
// global workspace, where the last cluster to arrive for this slice finalizes.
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
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [RPC*64] | RL [RPC]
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
  if constexpr (L == 1) {
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));   // dry pass: same code, no work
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
  {
  constexpr int CSMAX = 16;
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
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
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
#if OKC_SNT
__device__ __forceinline__ void st_vol_v4(float* a, float x, float y, float z, float w) {
  asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ float4 ld_vol_v4(const float* a) {
  float4 v;
  asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ bool snt_any(const float4 v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
         (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
template <int L, int NT>
__device__ __noinline__ void snt_finish(const Params& p, float* red, const int b, const int pair, const int bp, const float vscale,
                                        const int split) {
  const int tid = threadIdx.x, n = p.n_splits;
  constexpr int KMAX = 8;
  DBG(7);
  for (int h = split; h < 16; h += n) {
    float* base = p.scratch + ((ix_t)(bp * n) * 16 + h) * 68;
    const int gsel = tid & 63;
    const __nv_bfloat16 graw = p.qkv[(ix_t)(b * L) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + h) * 64 + gsel];
    float4 v[KMAX];
#pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      const int e = tid + NT * k;
      if (e < n * 17) v[k] = ld_vol_v4(base + (ix_t)(e / 17) * (16 * 68) + (e % 17) * 4);
    }
    unsigned todo = 0;
#pragma unroll
    for (int k = 0; k < KMAX; ++k)
      if (tid + NT * k < n * 17 && snt_any(v[k])) todo |= 1u << k;
    if (OKC_DBGON && p.dbg && h == split && tid == 0 && todo != 0xFFFFFFFFu) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = gtime();
    SPIN_T0;
    while (todo) {
      SPIN_CHECK;
#pragma unroll
      for (int k = 0; k < KMAX; ++k)
        if ((todo >> k) & 1) v[k] = ld_vol_v4(base + (ix_t)((tid + NT * k) / 17) * (16 * 68) + ((tid + NT * k) % 17) * 4);
#pragma unroll
      for (int k = 0; k < KMAX; ++k)
        if (((todo >> k) & 1) && !snt_any(v[k])) todo &= ~(1u << k);
    }
#pragma unroll
    for (int k = 0; k < KMAX; ++k) {
      const int e = tid + NT * k;
      if (e < n * 17) {
        *reinterpret_cast<float4*>(red + (e / 17) * 68 + (e % 17) * 4) = v[k];
        *reinterpret_cast<uint4*>(base + (ix_t)(e / 17) * (16 * 68) + (e % 17) * 4) =
            make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
      }
    }
    __syncthreads();
    DBG(14);
    float* tot = red + n * 68;
    if (tid < 65) {
      float a = 0.f;
      for (int s = 0; s < n; ++s) a += red[s * 68 + tid];
      tot[tid] = a;
    }
    __syncthreads();
    if (tid < 64) {
      const float l = tot[64];
      const float inv = l > 0.f ? __fdividef(vscale, l) : 0.f;
      const float y = pr8(tot[tid] * inv);
      float ss = y * y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if ((tid & 31) == 0) tot[65 + (tid >> 5)] = ss;
      asm volatile("bar.sync 7, 64;" ::: "memory");
      const float rn = rsqrtf((tot[65] + tot[66]) * (1.f / 64.f) + 1e-5f);
      p.out[(ix_t)(b * L) * (p.Hq * 64) + (16 * pair + h) * 64 + tid] = __float2bfloat16_rn(y * rn * sigm(__bfloat162float(graw)));
    }
    __syncthreads();
  }
  DBG(5);
}
#endif
// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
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
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
        const float2 gt = __bfloat1622float2(g2[e]);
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
template <int L, bool FLAT>
__host__ __device__ constexpr bool dynt_on() {
  return OKC_DYNT && L == 8 && FLAT && Cfg<L, FLAT>::WS && !OKC_PTR && !Cfg<L, FLAT>::F2 && !OKC_CONT && !OKC_PGLA &&
         !(OKC_TMAPG && OKC_TMAPG8) && OKC_PARITY && OKC_SEGBAL && OKC_W0NW == 4 && OKC_DDIV && !OKC_FPW4 && !OKC_XP_SHTAB;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false, const bool dyn_ = false
#if OKC_W0PR
                                        , const int w0old_ = 0, const int w0bit_ = 0
#endif
                                        ) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  constexpr bool DYNT = dynt_on<L, FLAT>();
  constexpr bool DYNTC = DYNT;
  constexpr bool dyn = false;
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
          mbar_init_n(&S.full[st], NP + (DYNT ? 1 : 0));
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? (OKC_XP_ARRALL ? 256 : 8) : (OKC_XP_ARRALL ? NT : NT / 32));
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
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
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
      auto pgl2 = [&](int y) {
        if constexpr (OKC_PGL2 > 0 && !TMAPG_ON) {
          if (q < 3 && y < ntiles) {
            const int e = ((start + y * TILE) >> p.lp) + 32 * q;
            if (e < ((cache_end - 1) >> p.lp) + 1) asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr + e));
          }
        }
      };
      if constexpr (OKC_PGL2 > 1) {
        for (int y = 2; y <= OKC_PGL2; ++y) pgl2(y);
      }
      if constexpr (!TMAPG_ON && !DYNT) load_pages(0, pg);
      if (OKC_FPRO >= 2 && q == 0 && !DYNT) {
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
          if constexpr (OKC_PGL2 > 1) pgl2(x + OKC_PGL2);
          if (OKC_PPG && pfast && start + (x + 2) * TILE <= cache_end) {
            const int* pp = ptr + (start + (x + 1) * TILE + r0);
#pragma unroll
            for (int k = 0; k < PK; ++k) pgn[k] = __ldg(pp + PR * k);
          } else
          load_pages(x + 1, pgn);
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        if (OKC_TLDBG && q == 0) TLX_STAMP(p, 2);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = OKC_XP_LDMODE == 1 ? (((uint32_t)(pg[k] & 2047) << p.lrb) + pcol) : ((uint32_t)pg[k] << p.lrb) + pcol;
            if (OKC_XP_NOLOAD) continue;
            if (OKC_XP_LDMODE == 2) {
              cp_async16_zero(kb + pso + k * (PR * ROWB), p.k_cache);
              cp_async16_zero(vb + pso + k * (PR * ROWB), p.v_cache);
              continue;
            }
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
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
        if constexpr (OKC_PFIRST > 0 && L == 8 && !Cfg<L, FLAT>::F2) {
          if (x == min(ntiles, OKC_PFIRST) - 1) bar_arrive_n(7, NT + NP);
        }
        if (OKC_TLDBG && q == 0) TL_STAMP(p, 1);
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
          if (OKC_TLDBG && q == 0) { asm volatile("" ::"r"(pg[0]), "r"(pg[PK - 1])); TLX_STAMP(p, 3); }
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
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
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
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq && !OKC_XP_NONEW;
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
    if constexpr (!FLAT && (MODE & 8) != 0) {
      if (seq_real_ != seq) { __syncthreads(); return false; }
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
  if constexpr (OKC_PFIRST > 0 && L == 8 && FLAT && WS && !Cfg<L, FLAT>::F2 && !dynt_on<L, FLAT>()) bar_sync_n(7, NT + Cfg<L, FLAT>::NP);
  pdl_wait();
  if (tid == 0) FPRO_STAMP(44);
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
    });
  }
#if OKC_WSPF
  if (!FLAT && !M_CL) {
#if OKC_SNT
    if (L == 1 && p.unev == -3) {
      const float* r0 = p.scratch + (ix_t)(bp * p.n_splits + (int)blockIdx.x) * 16 * 68;
      if (tidL < 34) asm volatile("prefetch.global.L2 [%0];" ::"l"(r0 + tidL * 32));
      for (int h = (int)blockIdx.x; h < 16; h += p.n_splits)
        for (int e = tidL; e < 3 * p.n_splits; e += NT)
          asm volatile("prefetch.global.L2 [%0];" ::"l"(p.scratch + ((ix_t)(bp * p.n_splits + e / 3) * 16 + h) * 68 + (e % 3) * 32));
    } else
#endif
    if ((int)blockIdx.x < p.nc && (OKC_WSPF != 2 || p.nc > 4096)) {
      const float* a0 = p.ws_acc + (ix_t)((bp * p.nc + (int)blockIdx.x) * L) * 16 * 64;
      tfor<L * 32, NT>(tidL, [&](int e) { asm volatile("prefetch.global.L2 [%0];" ::"l"(a0 + e * 32)); });
      if (tidL == 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.ws_l + (bp * p.nc + (int)blockIdx.x) * L * 16));
      if ((int)blockIdx.x == 0 && tidL == 1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.ws_cnt + bp));
      if ((int)blockIdx.x == 0 && tidL == 2 && M_COOP) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.ws_cnt + 8192 + bp));
      if ((int)blockIdx.x == 0 && tidL == 3 && M_COOP) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.ws_cnt + 12288 + bp));
    }
  }
#endif
#if OKC_W0PR
  if (!FLAT && (MODE & 3) == 3 && p.unev == -1 && tid == 0 && (w0old_ & w0bit_)) S.vidx = -2;
#endif
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
#if OKC_W0PR
  if (!FLAT && (MODE & 3) == 3 && p.unev == -1 && S.vidx == -2) {
    cp_wait<0>();
    __syncthreads();
    return false;
  }
#endif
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
    if (!one) {
#pragma unroll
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
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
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
      if (OKC_NKDBG && ps == 0) { if (OKC_DBGON && p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 7] = gtime() + (long long)(ss * 0.f); }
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
        if (OKC_NKDBG && ps == 0) { if (OKC_DBGON && p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = gtime() + (long long)(w0 & 0); }
        const int pos = seq + jj;
        if (pos >= start && pos < end && !OKC_XP_NOCW && !(OKC_LATECW && !FLAT && (MODE & 8) != 0)) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  DBG(11);
  if (!WS && has_new && !OKC_NKDIRECT) {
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
      const bool _acq = ws_acquire(i, (tb + i) % STAGES);
      if (OKC_TLDBG && tid == 0) TL_STAMP(p, 0);
      if (_acq) csync<WS, NT>();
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Cfg<L, FLAT>::TQ) {
  constexpr bool TLA = OKC_TQLA != 0;
  const int wg = warp >> 2, tw = warp & 3;
  const int thk = wg & 1, tqh = wg >> 1;
  const int tb_ = g & 1;
  if (warp < 8) {
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128;
    const uint8_t* q1 = S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kb = 32 * ks + 16 * hf + 4 * tig;
        const int dofs = kb * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
            pack_e4m3x4(lo.x, lo.y);
        *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
            pack_e4m3x4(hi.x, hi.y);
      }
    fence_proxy_async();
  }
  const float ssc = sl2;
  float oT[16], lp[8], cr[8];
#pragma unroll
  for (int e = 0; e < 16; ++e) oT[e] = 0.f;
#pragma unroll
  for (int c = 0; c < 8; ++c) { lp[c] = 0.f; cr[c] = 0.f; }
#pragma unroll
  for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
  bool tfirst = true;
  uint32_t va[8];
  const uint32_t tkl0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + thk * 64) >> 4) | 0x10000u, 0);
  const uint32_t tql0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + thk * 4096 + tqh * 2048) >> 4) | 0x10000u, 0);
  const uint32_t tpl0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.kvq) + wg * 4096) >> 4) | 0x10000u, 0);
  constexpr uint64_t HI128 = (uint64_t)((1024 >> 4) | (1u << 30)) << 32, HI64 = (uint64_t)((512 >> 4) | (2u << 30)) << 32;
  const uint32_t tvs0 = smem_u32(S.v) + (8 * (lane >> 3) + (lane & 7)) * ROWB + ((((4 * thk + tw) ^ (lane & 7))) << 4);
  uint8_t* const tpb = S.kvq + wg * 4096;
  const uint32_t tpst = (2 * tig + tb_) * 64 + ((tw ^ tig) << 4) + 4 * (g >> 1);
  float* const tqs = reinterpret_cast<float*>(S.kvq + 16384) + wg * 128;
  const uint32_t psel0 = tb_ ? 0x1504u : 0x5140u, psel1 = tb_ ? 0x3726u : 0x7362u;
  // common tiles (no mask, no new rows): i in [r_lo, r_lo + r_span]
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  auto qk = [&](float* s, int st) {
    const uint32_t kl = tkl0 + (uint32_t)(st * (STAGE_BYTES >> 4));
    wgmma_fence();
    wgmma_m64n32k32_e4m3_ss(s, HI128 | kl, HI64 | tql0, 0);
    wgmma_m64n32k32_e4m3_ss(s, HI128 | (kl + 2u), HI64 | (tql0 + 2u), 1);
    wgmma_commit();
  };
  auto acquire = [&](int i, int st, uint32_t ph) {
    mbar_wait_full(&S.full[st], ph);
    if ((uint32_t)i - r_lo > r_span && i >= i_new) {
      if (ws_patch(i, st)) csync<WS, NT>();
    }
  };
  auto wg_max = [&](const float* y, float* m) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float v = fmaxf(y[4 * (c >> 1) + (c & 1)], y[4 * (c >> 1) + 2 + (c & 1)]);
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
      m[c] = v;
    }
    if (g == 0) {
#pragma unroll
      for (int c = 0; c < 8; ++c) tqs[(8 * (c >> 1) + 2 * tig + (c & 1)) * 4 + tw] = m[c];
    }
    wgsync(wg);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float4 q4 = *reinterpret_cast<const float4*>(&tqs[(8 * (c >> 1) + 2 * tig + (c & 1)) * 4]);
      m[c] = fmaxf(fmaxf(q4.x, q4.y), fmaxf(q4.z, q4.w));
    }
  };
  auto pk = [&](const float* y, float* ls, int pb) -> uint32_t {
    float pp[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) pp[e] = ex2(y[e] - cr[2 * (e >> 2) + (e & 1)]);
#pragma unroll
    for (int c = 0; c < 8; ++c) ls[c] = pp[4 * (c >> 1) + (c & 1)] + pp[4 * (c >> 1) + 2 + (c & 1)];
    uint16_t pc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c)
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pc[c]) : "f"(pp[4 * (c >> 1) + (c & 1)]), "f"(pp[4 * (c >> 1) + 2 + (c & 1)]));
    const uint32_t X0 = (uint32_t)pc[0] | ((uint32_t)pc[2] << 16), X1 = (uint32_t)pc[4] | ((uint32_t)pc[6] << 16);
    const uint32_t Y0 = (uint32_t)pc[1] | ((uint32_t)pc[3] << 16), Y1 = (uint32_t)pc[5] | ((uint32_t)pc[7] << 16);
    constexpr uint32_t PB = 0x07070707u;
    const uint32_t ov = ((X0 + PB) | (X1 + PB) | (Y0 + PB) | (Y1 + PB)) & 0x80808080u;
    const uint32_t K0 = tb_ ? Y0 : X0, K1 = tb_ ? Y1 : X1, D0 = tb_ ? X0 : Y0, D1 = tb_ ? X1 : Y1;
    const uint32_t R0 = __shfl_xor_sync(0xffffffffu, D0, 4), R1 = __shfl_xor_sync(0xffffffffu, D1, 4);
    uint8_t* pbuf = tpb + pb * 2048 + tpst;
    *reinterpret_cast<uint32_t*>(pbuf) = prmt(K0, R0, psel0);
    *reinterpret_cast<uint32_t*>(pbuf + 512) = prmt(K0, R0, psel1);
    *reinterpret_cast<uint32_t*>(pbuf + 1024) = prmt(K1, R1, psel0);
    *reinterpret_cast<uint32_t*>(pbuf + 1536) = prmt(K1, R1, psel1);
    return ov;
  };
  auto tile = [&](auto more_c, int i, float* cur, float* nxt, int pb) {
    constexpr bool MORE = decltype(more_c)::value;
    const int st_n = (st_c + 1 == STAGES) ? 0 : st_c + 1;
    const uint32_t ph_n = (st_c + 1 == STAGES) ? (ph_c ^ 1u) : ph_c;
    if constexpr (TLA) {
      if constexpr (MORE) {
        acquire(i + 1, st_n, ph_n);
        qk(nxt, st_n);
        wgmma_wait<1>();
      } else {
        wgmma_wait<0>();
      }
    } else {
      if (i > 0) {
        acquire(i, st_c, ph_c);
        qk(cur, st_c);
      }
      wgmma_wait<0>();
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) { if (!(OKC_TQXP & 4)) reg_fence(cur[e]); reg_fence(oT[e]); }
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
    {
      const uint32_t vs = tvs0 + (uint32_t)(st_c * STAGE_BYTES);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vs + kk * 32 * ROWB, r0, r1, r2, r3);
        va[4 * kk + 0] = prmt(r0, r1, 0x6420u);
        va[4 * kk + 1] = prmt(r0, r1, 0x7531u);
        va[4 * kk + 2] = prmt(r2, r3, 0x6420u);
        va[4 * kk + 3] = prmt(r2, r3, 0x7531u);
      }
    }
    if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st_c]);
    float y[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) y[e] = cur[e] * ssc;
    if ((uint32_t)i - r_lo > r_span) {
      const int t0 = start + i * TILE;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int pj = seq + 4 * tqh + nt;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pos = t0 + 16 * tw + g + 8 * h;
          if (pos < vlo || pos > vhi) { y[4 * nt + 2 * h] = -INFINITY; y[4 * nt + 2 * h + 1] = -INFINITY; }
        }
      }
    }
    if (tfirst) {
      float m[8];
      wg_max(y, m);
#pragma unroll
      for (int c = 0; c < 8; ++c) cr[c] = (m[c] == -INFINITY) ? 0.f : m[c];
      tfirst = false;
    }
    float ls[8];
    const uint32_t ov = pk(y, ls, pb);
    fence_proxy_async();
    if (bar_red_or(3 + wg, ov != 0u) && !(OKC_TQXP & 1)) {
      if constexpr ((OKC_TQXP & 2) != 0) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 16; ++e) { reg_fence(oT[e]); reg_fence(nxt[e]); }
      }
      float m[8];
      wg_max(y, m);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float nw = fmaxf(m[c], cr[c]);
        const float al = ex2(cr[c] - nw);
        cr[c] = nw;
        lp[c] *= al;
        oT[4 * (c >> 1) + (c & 1)] *= al;
        oT[4 * (c >> 1) + 2 + (c & 1)] *= al;
      }
      pk(y, ls, pb);
      fence_proxy_async();
      wgsync(wg);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) lp[c] += ls[c];
#pragma unroll
    for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
    wgmma_fence();
    wgmma_m64n32k32_e4m3_rs(oT, va, HI64 | (tpl0 + (uint32_t)(pb * 128)));
    wgmma_m64n32k32_e4m3_rs(oT, va + 4, HI64 | (tpl0 + (uint32_t)(pb * 128) + 2u));
    wgmma_commit();
    if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
  };
  float sA[16], sB[16];
  if constexpr (OKC_XP_LOADONLY) {
#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
      mbar_wait_full(&S.full[st_c], ph_c);
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st_c]);
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
    }
    csync<WS, NT>();
    if (warp < 8) { m_r[0] = m_r[1] = -INFINITY; l_r[0] = l_r[1] = 0.f; }
  } else {
  if (ntiles > 0) acquire(0, st_c, ph_c);
  csync<WS, NT>();
  if (ntiles > 0) qk(sA, st_c);
  if constexpr (OKC_TQLA == 2) {
  auto vload = [&](int st) {
    const uint32_t vs = tvs0 + (uint32_t)(st * STAGE_BYTES);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(vs + kk * 32 * ROWB, r0, r1, r2, r3);
      va[4 * kk + 0] = prmt(r0, r1, 0x6420u);
      va[4 * kk + 1] = prmt(r0, r1, 0x7531u);
      va[4 * kk + 2] = prmt(r2, r3, 0x6420u);
      va[4 * kk + 3] = prmt(r2, r3, 0x7531u);
    }
    if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
  };
  auto soft = [&](auto drain_c, int i, int pb) {
    constexpr bool DRAIN = decltype(drain_c)::value;
    float y[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) y[e] = sA[e] * ssc;
    if ((uint32_t)i - r_lo > r_span) {
      const int t0 = start + i * TILE;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int pj = seq + 4 * tqh + nt;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pos = t0 + 16 * tw + g + 8 * h;
          if (pos < vlo || pos > vhi) { y[4 * nt + 2 * h] = -INFINITY; y[4 * nt + 2 * h + 1] = -INFINITY; }
        }
      }
    }
    if (tfirst) {
      float m[8];
      wg_max(y, m);
#pragma unroll
      for (int c = 0; c < 8; ++c) cr[c] = (m[c] == -INFINITY) ? 0.f : m[c];
      tfirst = false;
    }
    float ls[8];
    const uint32_t ov = pk(y, ls, pb);
    fence_proxy_async();
    if (bar_red_or(3 + wg, ov != 0u) && !(OKC_TQXP & 1)) {
      if constexpr (DRAIN) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
      }
      float m[8];
      wg_max(y, m);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float nw = fmaxf(m[c], cr[c]);
        const float al = ex2(cr[c] - nw);
        cr[c] = nw;
        lp[c] *= al;
        oT[4 * (c >> 1) + (c & 1)] *= al;
        oT[4 * (c >> 1) + 2 + (c & 1)] *= al;
      }
      pk(y, ls, pb);
      fence_proxy_async();
      wgsync(wg);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) lp[c] += ls[c];
  };
  auto pv = [&](int pb) {
#pragma unroll
    for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
    wgmma_fence();
    wgmma_m64n32k32_e4m3_rs(oT, va, HI64 | (tpl0 + (uint32_t)(pb * 128)));
    wgmma_m64n32k32_e4m3_rs(oT, va + 4, HI64 | (tpl0 + (uint32_t)(pb * 128) + 2u));
    wgmma_commit();
  };
  auto adv = [&]() { if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; } };
  if (ntiles > 0) {
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 16; ++e) reg_fence(sA[e]);
    vload(st_c);
    soft(std::false_type{}, 0, 0);
    adv();
#pragma unroll 1
    for (int i = 0; i + 1 < ntiles; ++i) {
      acquire(i + 1, st_c, ph_c);
      qk(sA, st_c);
      pv(i & 1);
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 16; ++e) reg_fence(sA[e]);
      soft(std::true_type{}, i + 1, (i + 1) & 1);
      wgmma_wait<0>();
#pragma unroll
      for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
      vload(st_c);
      adv();
    }
    pv((ntiles - 1) & 1);
  }
  } else {
  using T1 = std::true_type;
  using T0 = std::false_type;
  if constexpr (TLA) {
    int i = 0;
#pragma unroll 1
    for (; i + 2 < ntiles; i += 2) {
      tile(T1{}, i, sA, sB, 0);
      tile(T1{}, i + 1, sB, sA, 1);
    }
    if (i + 1 < ntiles) {
      tile(T1{}, i, sA, sB, 0);
      tile(T0{}, i + 1, sB, sA, 1);
    } else if (i < ntiles) {
      tile(T0{}, i, sA, sB, 0);
    }
  } else {
#pragma unroll 1
    for (int jj = 0; jj < ntiles; jj += 2) {
      tile(T0{}, jj, sA, sA, 0);
      if (jj + 1 < ntiles) tile(T0{}, jj + 1, sA, sA, 1);
    }
  }
  }
  pdl_launch_dependents();
  wgmma_wait<0>();
#pragma unroll
  for (int e = 0; e < 16; ++e) reg_fence(oT[e]);
#pragma unroll
  for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(va[e]));
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    lp[c] += __shfl_xor_sync(0xffffffffu, lp[c], 4);
    lp[c] += __shfl_xor_sync(0xffffffffu, lp[c], 8);
    lp[c] += __shfl_xor_sync(0xffffffffu, lp[c], 16);
  }
  csync<WS, NT>();
  {
    float* XO = reinterpret_cast<float*>(S.k);
    float* XL = XO + 2 * 64 * 64;
    float* XM = XL + 2 * 64 * 4;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int r = 32 * tqh + 8 * (c >> 1) + 2 * tig + (c & 1);
      *reinterpret_cast<float2*>(&XO[(thk * 64 + r) * 64 + 16 * tw + 2 * g]) =
          make_float2(oT[4 * (c >> 1) + (c & 1)], oT[4 * (c >> 1) + 2 + (c & 1)]);
      if (g == 0) {
        XL[(thk * 64 + r) * 4 + tw] = lp[c];
        if (tw == 0) XM[thk * 64 + r] = tfirst ? -INFINITY : cr[c];
      }
    }
    csync<WS, NT>();
    if (warp < 8) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int r = 16 * wsub + 8 * hf + g;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const float2 v2 = *reinterpret_cast<const float2*>(&XO[(hk * 64 + r) * 64 + 8 * t + 2 * tig]);
          o[0][t][2 * hf] = v2.x;
          o[0][t][2 * hf + 1] = v2.y;
        }
        const float4 l4 = *reinterpret_cast<const float4*>(&XL[(hk * 64 + r) * 4]);
        m_r[hf] = XM[hk * 64 + r];
        l_r[hf] = 0.25f * ((l4.x + l4.y) + (l4.z + l4.w));
      }
    }
    csync<WS, NT>();
  }
  }
  } else {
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
  constexpr bool PVOV = OKC_PVOV && !WS && !FLAT && PV8 && !PTR && PVSPLIT && OKC_PVSPLIT == 1 && !S2 && !F2;
  constexpr bool SKEW = OKC_SKEW && !WS && !FLAT && PV8 && !PTR && !S2 && !F2 && !OKC_TMA && !OKC_XNOWAIT;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi_all - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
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
    if (tid < 16) S.stag[tid >> 3][tid & 7] = -1000000;
    csync<WS, NT>();
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : OKC_UNRC);
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
    const bool topsync = !SKEW || hk == 0 || i == 0;
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      if (i >= STAGES) {
        while (*reinterpret_cast<volatile int*>(&S.stag[hk][st0]) < i - STAGES) { }
      }
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
      if ((tid & 127) == 0) *reinterpret_cast<volatile int*>(&S.stag[hk][st0]) = i;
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
        if constexpr (L == 8 && !F2 && (OKC_FW1 == 1 || OKC_FW1 == 3)) {
          if (wsub == 0) {
            if (OKC_FW1 == 1 || (tid & 31) == 0) mbar_wait_full(&S.full[st_c], ph_c);
            if (OKC_FW1 == 3) __syncwarp();
          }
          wgsync(wgi);
        } else if constexpr (L == 8 && !F2 && OKC_FW1 == 2) {
          mbar_wait_full_hint(&S.full[st_c], ph_c);
        } else {
          mbar_wait_full(&S.full[st_c], ph_c);
        }
        if (OKC_TLDBG && tid == 0) TL_STAMP(p, 0);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || (DYNTC ? jj == 0 : i == 0) || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (OKC_XP_LOADONLY && ADDR) {
        if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st_c]);
        if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
        vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
        vdesc_c ^= vdesc_x;
        continue;
      }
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
    } else if (topsync) {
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
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
      if (topsync) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      }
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
      uint32_t lq[2][4];
      constexpr bool LD2 = OKC_LDSM2 && (FLAT || OKC_LDSM2 == 2);
      if constexpr (LD2 && !OKC_XP_NOTR) {
        ldsm_x4_t(vsrc + vld_off0, lq[0][0], lq[0][1], lq[0][2], lq[0][3]);
        ldsm_x4_t(vsrc + (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1), lq[1][0], lq[1][1], lq[1][2], lq[1][3]);
      }
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        if constexpr (LD2) { r0 = lq[u][0]; r1 = lq[u][1]; r2 = lq[u][2]; r3 = lq[u][3]; }
        else ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);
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
    if constexpr (PVOV) {
      float* odv = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(odv[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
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
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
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
    if constexpr (SKEW) {
      if (hk == 1 && i + 1 < ntiles) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (i + STAGES < ntiles) issue_kv(i + STAGES, true);
        issue_idx(i + 2 * STAGES - 1);
        cp_commit();
      }
    }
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
#define EX2P(x) ex2(x)
            pa[kk][0] = e4m3x4f(EX2P(fmaf(sv[0], ssc, -dlo)), EX2P(fmaf(sv[1], ssc, -dlo)), EX2P(fmaf(sv[4], ssc, -dlo)), EX2P(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(EX2P(fmaf(sv[2], ssc, -dhi)), EX2P(fmaf(sv[3], ssc, -dhi)), EX2P(fmaf(sv[6], ssc, -dhi)), EX2P(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(EX2P(fmaf(sv[8], ssc, -dlo)), EX2P(fmaf(sv[9], ssc, -dlo)), EX2P(fmaf(sv[12], ssc, -dlo)), EX2P(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(EX2P(fmaf(sv[10], ssc, -dhi)), EX2P(fmaf(sv[11], ssc, -dhi)), EX2P(fmaf(sv[14], ssc, -dhi)), EX2P(fmaf(sv[15], ssc, -dhi)));
#undef EX2P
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
        if constexpr (OKC_XP_NOPV) {
        } else if constexpr (ADDR) {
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
        if constexpr (OKC_PVSPLIT == 1 && !PVOV) {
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
#endif
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      wgsync(wgi);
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
  if constexpr (Cfg<L, FLAT>::F2 || Cfg<L, FLAT>::TQ) do_red = (warp >> 3) == 0;
  if constexpr (DYNT) { if (dyn && m_r[0] == -INFINITY) do_red = false; }
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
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
#if OKC_SNT
  if (L == 1 && !FLAT && (MODE & 3) == 1 && p.unev == -3) {
    if (do_red) {
      const int hh = hk * 8 + g;
      const float lsum = quad_sum(l_r[0]);
      const float f = (m_r[0] == -INFINITY) ? 0.f : ex2(fminf(m_r[0], 126.f));
      float* row = p.scratch + ((ix_t)(bp * p.n_splits + (int)blockIdx.x) * 16 + hh) * 68;
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          st_vol_v4(row + 16 * tig + 8 * c + t4, o[0][t4][c] * f, o[0][t4 + 1][c] * f, o[0][t4 + 2][c] * f, o[0][t4 + 3][c] * f);
      if (tig == 0) st_vol_v4(row + 64, lsum * f, 0.f, 0.f, 0.f);
    }
    DBG(4);
    if ((int)blockIdx.x < 16) {
      csync<WS, NT>();
      snt_finish<L, NT>(p, reinterpret_cast<float*>(S.k), b, pair, bp, vscale, (int)blockIdx.x);
    }
    return true;
  }
#endif
  if (do_red) {
#define XRED_V4(a, x, y, z, w) red_v4(a, x, y, z, w)
#define XRED_V2(a, x, y) red_v2(a, x, y)
#define XRED_F32(a, x) red_f32(a, x)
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
          XRED_V4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else if constexpr (OKC_RED4) {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        XRED_V4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) XRED_V2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) XRED_F32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
#undef XRED_V4
#undef XRED_V2
#undef XRED_F32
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
    int nact = ((OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits) ||
                (OKC_W0PR && (MODE & 3) == 3 && p.unev == -1 && ((n_keys + 63) >> 6) >= 2 * p.n_splits))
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
#if OKC_W0PR
    if (OKC_W0PR && (MODE & 3) == 3 && p.unev == -1 && tid == 0 && S.vidx >= 0)
      atomicAnd(p.ws_cnt + 31000 + (S.vidx >> 1), ~(1 << (S.vidx & 1)));
#endif
    csync<WS, NT>();
    DBG(4);
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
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
  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  // barrier, so the finalize after it waits only for the workspace reads
  uint4 graw0 = make_uint4(0, 0, 0, 0);
  if constexpr (OKC_GATEPF) {
    const int pairs0 = p.Hkv >> 1;
    const int rows0 = p.B * pairs0 * L * 16;
    const int R0 = fdiv_i(rows0 + G - 1, G);
    const int r0 = c * R0 + (tid >> 3);
    if (r0 < min(rows0, c * R0 + R0)) {
      const int bp0 = r0 / (L * 16), rr0 = r0 % (L * 16);
      const int b0 = (pairs0 == 1) ? bp0 : fdiv_i(bp0, pairs0), pair0 = bp0 - b0 * pairs0;
      graw0 = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b0 * L + (rr0 >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
                                              (16 * pair0 + (rr0 & 15)) * 64 + (tid & 7) * 8);
    }
  }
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
    const uint4 graw = (OKC_GATEPF && rbase == r_lo) ? graw0
                     : act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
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
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
#if OKC_W0PR
    const bool w0pr = (MODE & 3) == 3 && p.unev == -1 && b == 0 && gridDim.y * gridDim.z == 1;
    int w0old = 0, w0bit = 0;
    if (w0pr) {
      if (threadIdx.x == 0) {
        unsigned wid, smid;
        asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid));
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        const int want = wid >= (unsigned)(Cfg<L, FLAT>::NTX / 32) ? 1 : 0;
        int slot = -1;
        if ((int)smid < (int)gridDim.x / 2) {
          w0old = atomicOr(p.ws_cnt + 31000 + smid, 1 << want);
          w0bit = 1 << want;
          slot = 2 * (int)smid + want;
        }
        for (int s2 = 0; slot < 0 && s2 < (int)gridDim.x / 2; ++s2)
          for (int bb = 0; slot < 0 && bb < 2; ++bb)
            if (!((atomicOr(p.ws_cnt + 31000 + s2, 1 << bb) >> bb) & 1)) slot = 2 * s2 + bb;
        S.vidx = slot;
      }
      __syncthreads();
    }
#endif
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & ~15;
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
#if OKC_W0PR
    if (w0pr && ((n_keys + 63) >> 6) >= 2 * (int)gridDim.x && S.vidx >= 0) {
      const long long T = (n_keys + 63) >> 6, den = 1024LL * gridDim.x;
      const long long sp = S.vidx >> 1, rr = S.vidx & 1;
      start = lo + (int)(T * (2048 * sp + rr * p.w0) / den) * 64;
      end = min(seq + L, lo + (int)(T * (2048 * sp + (rr ? 2048 : p.w0)) / den) * 64);
    }
#endif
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
#if OKC_W0PR
      if (w0pr && threadIdx.x == 0 && S.vidx >= 0) atomicAnd(p.ws_cnt + 31000 + (S.vidx >> 1), ~(1 << (S.vidx & 1)));
#endif
#if OKC_SNT
      if (L == 1 && (MODE & 3) == 1 && p.unev == -3) {
        float* rowz = p.scratch + ((ix_t)((b * gridDim.z + pair) * p.n_splits + split) * 16) * 68;
        for (int e = threadIdx.x; e < 16 * 17; e += Cfg<L, FLAT>::NTX) st_vol_v4(rowz + e * 4, 0.f, 0.f, 0.f, 0.f);
        if (split < 16) {
          __syncthreads();
          snt_finish<L, Cfg<L, FLAT>::NTX>(p, reinterpret_cast<float*>(S.k), b, pair, b * gridDim.z + pair, __ldg(p.v_scale), split);
        }
        return;
      }
#endif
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
                                  chunk, 0, SPEC ? seq_ld : seq
#if OKC_W0PR
                                  , false, false, w0old, w0bit
#endif
                                  ))
      return;
#if OKC_W0PR
    if (w0pr && S.vidx == -2) {
      if (threadIdx.x == 0) {
        int slot = -1;
        for (int s2 = 0; slot < 0 && s2 < (int)gridDim.x / 2; ++s2)
          for (int bb = 0; slot < 0 && bb < 2; ++bb)
            if (!((atomicOr(p.ws_cnt + 31000 + s2, 1 << bb) >> bb) & 1)) slot = 2 * s2 + bb;
        S.vidx = slot;
      }
      __syncthreads();
      w0old = 0;
      continue;
    }
#endif
    seq = seq_ld;
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  const bool w0on = OKC_W0ENABLE && !(OKC_W0NW && L == 1) && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && OKC_W0NW != 4 && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    if (OKC_W0NW >= 2) {
      unsigned wid;
      asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid));
      const int want = wid >= (unsigned)(Cfg<L, FLAT>::NTX / 32) ? 1 : 0;
      w0_rank = -1;
      if (OKC_W0NW == 3) w0_rank = 2 * (int)w0_smid + want;
      else if ((int)w0_smid < Gx / 2) {
        int old = atomicOr(p.ws_cnt + 31000 + w0_smid, 1 << want);
        if (!((old >> want) & 1)) w0_rank = 2 * (int)w0_smid + want;
        else {
          old = atomicOr(p.ws_cnt + 31000 + w0_smid, 1 << (want ^ 1));
          if (!((old >> (want ^ 1)) & 1)) w0_rank = 2 * (int)w0_smid + (want ^ 1);
        }
      }
    } else
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (!OKC_W0NW) {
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
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  constexpr bool fpart = OKC_FPART && (L == 1 || (OKC_FP8 & 1)) && (!OKC_W0ENABLE || (OKC_W0NW && L == 1) || (OKC_FPW4 && OKC_W0NW == 4)) && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;
  if constexpr (OKC_EARLYBAR && (L == 1 || (OKC_FP8 & 2)) && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? (OKC_XP_ARRALL ? 256 : 8) : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int w4_old = 0, w4_want = 0;
    unsigned w4_smid = 0;
    if (OKC_W0NW == 4 && w0on && threadIdx.x == 0) {
      unsigned wid;
      asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid));
      asm volatile("mov.u32 %0, %%smid;" : "=r"(w4_smid));
      w4_want = wid >= (unsigned)(Cfg<L, FLAT>::NTX / 32) ? 1 : 0;
      if (OKC_W0TEST == 1) w4_want = 0;
      if (OKC_W0TEST == 2) w4_smid %= (unsigned)max(1, (int)gridDim.x / 8);
      w4_old = (int)w4_smid < (int)gridDim.x / 2 ? atomicOr(p.ws_cnt + 31000 + w4_smid, 1 << w4_want) : 3;
    }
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
    if (OKC_W0NW == 4 && w0on && threadIdx.x == 0) {
      int slot = -1;
      if (!((w4_old >> w4_want) & 1)) slot = 2 * (int)w4_smid + w4_want;
      else if ((int)w4_smid < (int)gridDim.x / 2) {
        const int o2 = atomicOr(p.ws_cnt + 31000 + w4_smid, 1 << (w4_want ^ 1));
        if (!((o2 >> (w4_want ^ 1)) & 1)) slot = 2 * (int)w4_smid + (w4_want ^ 1);
      }
      for (int s2 = 0; slot < 0 && s2 < (int)gridDim.x / 2; ++s2) {
        for (int bb = 0; slot < 0 && bb < 2; ++bb) {
          const int o3 = atomicOr(p.ws_cnt + 31000 + s2, 1 << bb);
          if (!((o3 >> bb) & 1)) slot = 2 * s2 + bb;
        }
      }
      S.vidx = slot;
    }
    if constexpr (OKC_PF8 && OKC_W0NW == 4 && L == 8 && FLAT) {
      if (w0on) {
        __syncwarp();
        if (threadIdx.x == 0 && S.vidx >= 0) {
          constexpr int SEGKP = OKC_SEGK8;
          const int64_t Tp = (int64_t)S.cum[p.B] + (SEGKP > 0 ? (int64_t)(p.B - 1) * SEGKP : 0);
          const int64_t sp = S.vidx >> 1, rr = S.vidx & 1;
          int v = (int)floor((double)Tp * (double)(2048 * sp + rr * p.w0) / (1024.0 * (double)gridDim.x));
          int bq = 0, hq = p.B - 1;
          while (bq < hq) {
            const int mid = (bq + hq + 1) >> 1;
            if (S.cum[mid] + mid * SEGKP <= v) bq = mid; else hq = mid - 1;
          }
          v = min(v - bq * SEGKP, S.cum[bq + 1]);
          while (bq < p.B - 1 && S.cum[bq + 1] <= v) ++bq;
          const int seqq = __ldg(p.seq_lens + bq);
          const int loq = p.window ? max(0, seqq + 1 - p.window) : 0;
          const int s0 = v - S.cum[bq] + loq;
          const int cend = min(seqq, s0 + OKC_PF8 * TILE);
          if (cend > s0) {
            const long long e0 = (long long)bq * p.max_pages + (s0 >> p.lp);
            const long long e1 = (long long)bq * p.max_pages + ((cend - 1) >> p.lp);
            for (long long l = e0 >> 5; l <= (e1 >> 5); ++l) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + (l << 5)));
          }
        }
      }
    }
    if (fpart && p.B > 32) {
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (OKC_FPW4 && OKC_W0NW == 4 && w0on && S.vidx >= 0) {
          const int64_t sp = S.vidx >> 1, rr = S.vidx & 1;
          const double den = 1024.0 * (double)gridDim.x;
          csg = (int)floor((double)Tg * (double)(2048 * sp + rr * p.w0) / den);
          ceg = (int)floor((double)Tg * (double)(2048 * sp + (rr ? 2048 : p.w0)) / den);
        }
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
      if (OKC_FPW4 && OKC_W0NW == 4 && w0on) {
        __syncwarp();
        const int vs = S.vidx;
        if (vs >= 0) {
          const int64_t sp = vs >> 1, rr = vs & 1;
          const double den = 1024.0 * (double)Gf;
          csf = (int)floor((double)Tf * (double)(2048 * sp + rr * p.w0) / den);
          cef = (int)floor((double)Tf * (double)(2048 * sp + (rr ? 2048 : p.w0)) / den);
        }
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
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (OKC_PTPF && (L == 1 || (OKC_FP8 & 4)) && mi != 0u && csf < cef) {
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
    if constexpr (OKC_DDIV && L == 8) {
      cs = (int)floor((double)cpart * (double)T / (double)G);
      ce = (int)floor((double)(cpart + 1) * (double)T / (double)G);
    } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
    }
  }
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (OKC_W0NW == 4 && w0on) {
    vc = S.vidx;
    if constexpr (!fpart) {
    const int64_t sp = vc >> 1, r = vc & 1;
    if constexpr (OKC_DDIV) {
      const double den = 1024.0 * (double)G;
      cs = (int)floor((double)T * (double)(2048 * sp + r * p.w0) / den);
      ce = (int)floor((double)T * (double)(2048 * sp + (r ? 2048 : p.w0)) / den);
    } else {
    cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
    ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
    }
  } else if (w0on) {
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
      if (OKC_W0NW >= 2) {
        int slot = rank;
        for (int s2 = 0; slot < 0 && s2 < G / 2; ++s2) {
          for (int bb = 0; slot < 0 && bb < 2; ++bb) {
            const int old = atomicOr(reg + s2, 1 << bb);
            if (!((old >> bb) & 1)) slot = 2 * s2 + bb;
          }
        }
        S.vidx = slot;
      } else if (OKC_W0NW) {
        int slot = rank < 2 ? (int)(smid * 2 + rank) : -1;
        for (int s2 = 0; slot < 0 && s2 < G / 2; ++s2) {
          const int r2 = atomicAdd(reg + s2, 1);
          if (r2 < 2) slot = 2 * s2 + r2;
        }
        const int ep = *reinterpret_cast<const volatile int*>(p.ws_cnt + 30022);
        const int tag = (int)(((unsigned)ep & 0xFFFFFu) << 12);
        int* rec = p.ws_cnt + 31200;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(rec + slot), "r"(tag | (c + 1)) : "memory");
        int other;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(rec + (slot ^ 1)) : "memory");
          if ((other & ~0xFFF) == tag) break;
          SPIN_CHECK;
        }
        S.vidx = (slot & ~1) | (((other & 0xFFF) - 1 < c) ? 1 : 0);
      } else {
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
      mbar_fence_init();
    }
  }
  if (OKC_SEGBAL && L == 8 && !fpart) {
    if (threadIdx.x < 32) {
      int n = 0;
      for (int b0 = 0; b0 < p.B && n < MAXSEG; b0 += 32) {
        const int b = b0 + (int)threadIdx.x;
        const bool in = b < p.B && S.cum[b + 1] > cs && S.cum[b] < ce;
        const unsigned mi = __ballot_sync(0xffffffffu, in);
        const int rank = n + __popc(mi & ((1u << threadIdx.x) - 1u));
        if (in && rank < MAXSEG) {
          S.seg[rank][0] = b;
          S.seg[rank][1] = max(cs, S.cum[b]) - S.cum[b];
          S.seg[rank][2] = min(ce, S.cum[b + 1]) - S.cum[b];
        }
        n += __popc(mi);
      }
      if (threadIdx.x == 0) S.nseg = min(n, MAXSEG);
    }
  } else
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
                            OKC_EARLYBAR && (L == 1 || (OKC_FP8 & 2)) && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
      run_segments(std::integral_constant<int, 1>());
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
      run_segments(std::integral_constant<int, 2>());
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
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  const bool snt_req = OKC_SNT && p.unev == -3;
  const bool ns_req = OKC_NEWSPLIT && p.unev == -4;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
#if OKC_SNT
  if (snt_req && L == 1 && !p.flat && !cl && !q.coop && p.n_splits <= 60) q.unev = -3;
#endif
#if OKC_W0PR
  if (!p.flat && !cl && q.coop && p.w0 != 1024 && p.w0 >= 512 && p.w0 <= 1536 && p.B == 1 && grid.y * grid.z == 1 &&
      (int)grid.x == 2 * nsm) q.unev = -1;
#endif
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
  p.unev = (OKC_SNT && ((tma >> 17) & 1)) ? -3 : (OKC_NEWSPLIT && ((tma >> 18) & 1)) ? -4 : 0;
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
}"""
_vja_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""
_vja__INV_FREQ = {}
_vja__WS = {}
_vja__NUM_SMS = {}
_vja_LOG2E = 1.4426950408889634
# decw6 (swE e5/e8): launch_dependents right before every vj griddepcontrol.wait (the successor's pre-wait weight
# stream overlaps attention's compute instead of its merge). DL_VJB=0 restores the tile-loop-end trigger only.
_VJB = __import__("os").environ.get("DL_VJB", "1") == "1"
_VJZ = int(__import__("os").environ.get("DL_VJZ", "1"))
_VJZ_HELP = r"""// decw9a vjz: Schraudolph e4m3 exponential after ZhimaoL/sglang b0a2c34 okc_patch (Apache-2.0): code = rn(8 x + 56 - 0.45)
__device__ __forceinline__ uint32_t zs4(float x0, float x1, float x2, float x3, float k, float z) {
  __half2 a = __floats2half2_rn(fmaf(x0, k, z), fmaf(x1, k, z)), b = __floats2half2_rn(fmaf(x2, k, z), fmaf(x3, k, z));
  const __half2 lo = __half2half2(__ushort_as_half(0x6400)), hi = __half2half2(__ushort_as_half(0x647E));
  a = __hmin2(__hmax2(a, lo), hi);
  b = __hmin2(__hmax2(b, lo), hi);
  return prmt(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b), 0x6420);
}
"""
def _vjz(src):
    if not _VJZ:
        return src
    import re
    a = "__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {\n"
    assert src.count(a) == 1, "DL_VJZ: e4m3x4f anchor"
    src = src.replace(a, _VJZ_HELP + a)
    f = r"fmaf\((sv\[\d+\]), ssc, -(d\w+)\)"
    src, n1 = re.subn(r"e4m3x4f\(EX2P\(%s\), EX2P\(%s\), EX2P\(%s\), EX2P\(%s\)\)" % (f, f, f, f),
                      r"zs4(\1, \3, \5, \7, 8.f * ssc, 1079.55f - 8.f * \2)", src)
    src, n2 = re.subn(r"e4m3x4f\(EXQ\(%s, \d\), EXQ\(%s, \d\), EXQ\(%s, \d\), EXQ\(%s, \d\)\)" % (f, f, f, f),
                      r"zs4(\1, \3, \5, \7, 8.f * ssc, 1079.55f - 8.f * \2)", src)
    assert (n1, n2) == (4, 4), (n1, n2)
    return src
def _vja__build(tag="", flags=()):
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_attn_v298{tag}{'B' * _VJB}{'Z' * _VJZ}_{arch}",
        cpp_sources=_vja_CPP_SRC,
        cuda_sources=_vjz(_vja_CUDA_SRC).replace("pdl_wait() {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n", "pdl_wait() {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n") if _VJB else _vjz(_vja_CUDA_SRC),
        functions=["run"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DOKC_SM90={1 if major >= 9 else 0}",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )
def _vja__module():
    global _vja__MOD
def _vja__inv_freq(theta, device):
    key = (float(theta), str(device))
    t = _vja__INV_FREQ.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, device=device)
        _vja__INV_FREQ[key] = t.float().contiguous()
    return t
def _vja__workspace(n_rows, device):
    key = str(device)
    ws = _vja__WS.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _vja__WS[key] = ws
    return ws
def _vja__num_sms(device):
    key = str(device)
    if key not in _vja__NUM_SMS:
        _vja__NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _vja__NUM_SMS[key]
_vja__TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}
_vja_OKC_FLATCOOP = 1
_vja_OKC_PDL = 0
_vja_OKC_PLAIN8 = 1
_vja_OKC_F2 = 0
_vja_OKC_TQ = 0
_vja_OKC_S2 = 0
_vja_OKC_W0_L1 = 1024
_vja_OKC_W0_PR = 1024
_vja_OKC_W0_L8 = 1135
def _vja__plan(B, pairs, L, window, max_pages, P, device):
    sms = _vja__num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        ft = sms if (L == 8 and (_vja_OKC_F2 or _vja_OKC_TQ) and torch.cuda.get_device_capability(device)[0] >= 9) else target
        return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if L == 8 and _vja_OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
        pass
    if not window:
        if L == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs >= 16 and _vja_OKC_PLAIN8:
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
_vja__CL = {}
def _vja__cluster_bufs(n_ctas, L, device):
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = _vja__CL.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
               torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
        _vja__CL[key] = cur
    return cur
def _vja__launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _vja__plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _vja__TUNED.get((B, L, bool(window), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            pass
        elif "n_splits" in override and "nc" not in override:
            pass
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    if flat:
        coop = int(plan.get("coop", int(_vja_OKC_FLATCOOP and L == 8 and
                                        n_splits * pairs <= 2 * _vja__num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _vja__num_sms(device))))
    w0 = int(plan.get("w0", (_vja_OKC_W0_L1 if L == 1 else _vja_OKC_W0_L8) if (flat and (coop or L == 1)) else
                      (_vja_OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
    use_pdl = _vja_OKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
    snt = bool(plan.get("snt", 0)) and L == 1 and not flat and cs <= 1 and not coop and n_splits <= 60
    tma |= int(snt) << 17
    tma |= int(bool(plan.get("ns", 0)) and not flat and cs <= 1 and not coop and n_splits >= 2) << 18
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _vja__workspace(B * pairs * nc * L * 16, device)
    n_ctas = n_splits * (1 if flat else B) * pairs
    scratch, bar = _vja__cluster_bufs(n_ctas if cs > 1 else 1, L, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _vja_LOG2E
    (_mod or _vja__module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _vja__inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, scratch, bar, tma)
    return out
def _vja__supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)
def _vja__fits(data):
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < (1 << 31) and data["page_table"].numel() < (1 << 31) and out_elems < (1 << 31))
import os as _os
import time as _time
import torch
LAB_ENV_NOTES = globals().get("LAB_ENV_NOTES", [])
import os as _os
import time as _time
import torch
import concurrent.futures as _bgb_cf
_BGB_POOL = _bgb_cf.ThreadPoolExecutor(12)
class BgExt:
    def __init__(self, fn):
        self._bgb_f = _BGB_POOL.submit(fn)
    def __getattr__(self, name):
        if name.startswith("_bgb_"):
            pass
        return getattr(self._bgb_f.result(), name)
def bg_build(fn):
    return BgExt(fn)
globals().setdefault("LAB_ENV_NOTES", [])
import torch
GLYD_DEV = r"""template <uint32_t B> __device__ __forceinline__ uint32_t gl_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r;
}
template <uint32_t SEL> __device__ __forceinline__ uint32_t gl_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
}
__device__ __forceinline__ uint32_t gl_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(gl_madlo<15u>(t, x)), "r"(base4));
  return h;
}
__device__ __forceinline__ uint4 glyd_dec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = gl_hi4(x0, base4), h1 = gl_hi4(x1, base4);
  uint4 a;
  a.x = gl_prmt<0x5140>(L0, h0);  // value 0: L0.b0 | h0.b0 << 8, value 1: L0.b1 | h0.b1 << 8
  a.y = gl_prmt<0x7362>(L0, h0);
  a.z = gl_prmt<0x5140>(L1, h1);
  a.w = gl_prmt<0x7362>(L1, h1);
  return a;
}
__device__ __forceinline__ void glyd_patch(uint4* a, const uint32_t* ex, int count, int warp, int lane) {
  for (int i = 0; i < count; ++i) {
    const uint32_t loc = ex[2 * i], xv = ex[2 * i + 1];
    if ((loc >> 9) == (uint32_t)warp && (loc & 31) == (uint32_t)lane) {
      const uint32_t k = (loc >> 5) & 15;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (k == 4 * u + 0) a[u].x ^= xv;
        if (k == 4 * u + 1) a[u].y ^= xv;
        if (k == 4 * u + 2) a[u].z ^= xv;
        if (k == 4 * u + 3) a[u].w ^= xv;
      }
    }
  }
}"""
def _rs_wgmma_rs(n):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %{nacc + 6}, 0;\\nmov.b64 dd, {{%{nacc + 4}, %{nacc + 5}}};\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nacc}, %{nacc + 1}, %{nacc + 2}, %{nacc + 3}}}, dd, p, 1, 1, 0;\\n}}\\n"'
            f' : {outs} : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi), "r"(scale_d));')
def _pg_wgmma_ss(n):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nacc}, %{nacc + 1}, p, 1, 1, 0, 0;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')
_PG_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
namespace pg {
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV uint64_t pol_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEV uint64_t sdesc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV void wgmma16(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA16 }
DEV void wgmma32(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA32 }
DEV void wgmma64(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA64 }
DEV void wgmma128(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA128 }
DEV void wgmma256(float* d, uint64_t da, uint64_t db, int scale_d) { WGMMA256 }
template <int NN> DEV void wgmma(float* d, uint64_t da, uint64_t db, int scale_d) {
  if constexpr (NN == 256) wgmma256(d, da, db, scale_d);
  else if constexpr (NN == 128) wgmma128(d, da, db, scale_d);
  else if constexpr (NN == 64) wgmma64(d, da, db, scale_d);
  else if constexpr (NN == 32) wgmma32(d, da, db, scale_d);
  else wgmma16(d, da, db, scale_d);
}
template <int R> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
template <int BT, int KB, int WST, int XST, int CK, int EP = 0>
constexpr int smem_bytes() {
  constexpr int R0 = (CK - 1) * ((BT + CK - 1) / CK) * 68 * 4, R1 = (CK - 1) * ((BT / 8 + CK - 1) / CK) * 128 * 16;
  return KB * (WST * 64 + XST * BT) * 128 + 16 * (WST + XST) + 32 + ((EP & 1) ? R1 : R0) + 1024;
}
template <int BT, int KB, int WST, int XST, int CK, int EP>
__global__ void __launch_bounds__(256, 1) skc_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap,
                                                     __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BW = 64, NN = BT, LD = BW + 4, TSM = (BT + CK - 1) / CK;
  constexpr int WBYTES = BW * 128 * KB, XBYTES = BT * 128 * KB, RING = WST * WBYTES + XST * XBYTES;
  static_assert(BT * LD * 4 <= RING, "partial tile must fit in the ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t wbase = smem_u32(smem), xbase = wbase + WST * WBYTES, bars = wbase + RING;
  auto wfull = [&](int s) { return bars + 8 * s; };
  auto wempty = [&](int s) { return bars + 8 * (WST + s); };
  auto xfull = [&](int s) { return bars + 8 * (2 * WST + s); };
  auto xempty = [&](int s) { return bars + 8 * (2 * WST + XST + s); };
  const uint32_t rbar = bars + 16 * (WST + XST);
  const uint32_t rbase = (rbar + 8 + 15) & ~15u;
  const int tid = threadIdx.x, wg = tid / 128;
  const int ks = CK > 1 ? (int)cluster_rank() : 0;
  const int w0 = blockIdx.y * BW, t0 = blockIdx.z * BT;
  const int nk = K / (64 * KB), k_lo = ks * nk / CK, k_hi = (ks + 1) * nk / CK;
  const int my_lo = ks * BT / CK, my_rows = (ks + 1) * BT / CK - my_lo;
  if (tid == 0) {
    for (int s = 0; s < WST; ++s) { mbar_init(wfull(s), 1); mbar_init(wempty(s), 1); }
    for (int s = 0; s < XST; ++s) { mbar_init(xfull(s), 1); mbar_init(xempty(s), 1); }
    if (CK > 1) {
      mbar_init(rbar, 1);
      mbar_expect_tx(rbar, (EP & 1) ? (CK - 1) * ((BT / 8 - ks + CK - 1) / CK) * 128 * 16 : (CK - 1) * my_rows * LD * 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CK > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[NN / 2];
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % WST;
        if (i >= WST) mbar_wait(wempty(s), ((i / WST) - 1) & 1);
        mbar_expect_tx(wfull(s), WBYTES);
#pragma unroll
        for (int b = 0; b < KB; ++b) tma2d(wbase + s * WBYTES + b * BW * 128, &wmap, (it * KB + b) * 64, w0, wfull(s), pw);
      }
    } else if (tid == 32) {
      const uint64_t px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % XST;
        if (i >= XST) mbar_wait(xempty(s), ((i / XST) - 1) & 1);
        mbar_expect_tx(xfull(s), XBYTES);
#pragma unroll
        for (int b = 0; b < KB; ++b) tma2d(xbase + s * XBYTES + b * BT * 128, &xmap, (it * KB + b) * 64, t0, xfull(s), px);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < NN / 2; ++i) acc[i] = 0.f;
    int prev = -1;
    for (int it = k_lo; it < k_hi; ++it) {
      const int i = it - k_lo, sw = i % WST, sx = i % XST;
      mbar_wait(wfull(sw), (i / WST) & 1);
      mbar_wait(xfull(sx), (i / XST) & 1);
      const uint32_t wa = wbase + sw * WBYTES, xa = xbase + sx * XBYTES;
      fence_acc<NN / 2>(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4 * KB; ++kk)
        wgmma<NN>(acc, sdesc(wa + (kk / 4) * BW * 128 + (kk % 4) * 32), sdesc(xa + (kk / 4) * BT * 128 + (kk % 4) * 32), 1);
      wg_commit();
      if constexpr ((EP & 2) != 0) {
        wg_wait<2>();
        fence_acc<NN / 2>(acc);
        if (i >= 2 && tid == 128) { mbar_arrive(wempty((i - 2) % WST)); mbar_arrive(xempty((i - 2) % XST)); }
      } else {
        wg_wait<1>();
        fence_acc<NN / 2>(acc);
        if (prev >= 0 && tid == 128) { mbar_arrive(wempty(prev % WST)); mbar_arrive(xempty(prev % XST)); }
      }
      prev = i;
    }
    wg_wait<0>();
    fence_acc<NN / 2>(acc);
  }
  if constexpr ((EP & 1) != 0 && CK > 1) {
    constexpr int NJ = BT / 8, OWNJ = (NJ + CK - 1) / CK, TP = 72;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (wg == 1) {
      const int ct = tid - 128;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int dst = j % CK;
        if (dst == ks) continue;
        const int slot = ks < dst ? ks : ks - 1;
        const uint32_t ra = mapa(rbase + ((slot * OWNJ + j / CK) * 128 + ct) * 16, dst);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(ra), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]),
                        "r"(mapa(rbar, dst)) : "memory");
      }
      asm volatile("{\n.reg .pred P1;\nEPW:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
                   "@!P1 bra EPW;\n}" :: "r"(rbar) : "memory");
      const float4* R = (const float4*)(smem + (rbase - wbase));
      __nv_bfloat16* T = (__nv_bfloat16*)smem;
      const int warp = ct / 32, lane = ct % 32, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CK != ks) continue;
        float4 v = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
#pragma unroll
        for (int sl = 0; sl < CK - 1; ++sl) {
          const float4 u = R[(sl * OWNJ + j / CK) * 128 + ct];
          v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        }
        const int t = 8 * j + 2 * q;
        T[t * TP + g] = __float2bfloat16_rn(v.x);
        T[(t + 1) * TP + g] = __float2bfloat16_rn(v.y);
        T[t * TP + g + 8] = __float2bfloat16_rn(v.z);
        T[(t + 1) * TP + g + 8] = __float2bfloat16_rn(v.w);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      for (int e = ct; e < OWNJ * 64; e += 128) {
        const int jj = e / 64, tk = (e / 8) % 8, c = e % 8, j = jj * CK + ks;
        if (j >= NJ) continue;
        const int t = 8 * j + tk;
        if (t0 + t < M) *(uint4*)(out + (size_t)(t0 + t) * N + w0 + c * 8) = *(const uint4*)(T + t * TP + c * 8);
      }
    }
    return;
  }
  __syncthreads();
  float* P = (float*)smem;
  const float* Rl = (const float*)(smem + (rbase - wbase));
  if (wg == 1) {
    const int warp = (tid & 127) / 32, lane = tid & 31, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
    for (int j = 0; j < NN / 8; ++j) {
      const int t = 8 * j + 2 * q;
      P[t * LD + g] = acc[4 * j];
      P[(t + 1) * LD + g] = acc[4 * j + 1];
      P[t * LD + g + 8] = acc[4 * j + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * j + 3];
    }
  }
  if constexpr (CK > 1) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
      for (int r = 0; r < CK; ++r) {
        if (r == ks) continue;
        const int slot = ks < r ? ks : ks - 1, rlo = r * BT / CK, rows = (r + 1) * BT / CK - rlo;
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(mapa(rbase + slot * TSM * LD * 4, r)), "r"(wbase + rlo * LD * 4), "r"(rows * LD * 4),
                        "r"(mapa(rbar, r)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(rbar, 0);
  } else {
    __syncthreads();
  }
  const int items = my_rows * (BW / 4);
  for (int e = tid; e < items; e += 256) {
    const int tr = e / (BW / 4), t = my_lo + tr, w4 = (e % (BW / 4)) * 4;
    float4 v = *(const float4*)(P + t * LD + w4);
#pragma unroll
    for (int sl = 0; sl < CK - 1; ++sl) {
      const float4 u = *(const float4*)(Rl + (sl * TSM + tr) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    if (t0 + t < M) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)(out + (size_t)(t0 + t) * N + w0 + w4) = make_uint2(*(uint32_t*)&lo, *(uint32_t*)&hi);
    }
  }
  if (CK > 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
// CONC (concurrent-safe, `router_prz(..., concurrent=True)`): no grid barrier, so no co-residency requirement (safe
template <int BT, int S, int G, bool CONC>
__global__ void __launch_bounds__(256, 1) prz_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap,
                                                     float* __restrict__ out, int M, int N, int K,
                                                     unsigned* __restrict__ epoch, float* __restrict__ ws) {
  constexpr int LD = 68, WB = 128 * 128, XB = BT * 128, RING = S * (WB + XB);
  static_assert(BT * LD * 4 <= RING, "partial tile must fit in the ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t wbase = smem_u32(smem), xbase = wbase + S * WB, bars = wbase + RING;
  auto wfull = [&](int s) { return bars + 8 * s; };
  auto wempty = [&](int s) { return bars + 8 * (S + s); };
  auto xfull = [&](int s) { return bars + 8 * (2 * S + s); };
  auto xempty = [&](int s) { return bars + 8 * (3 * S + s); };
  const uint32_t zbar = bars + 32 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int w0 = blockIdx.y * 64, t0 = (blockIdx.z / G) * BT, kg = blockIdx.z % G;
  const int nk = K / 64, k_lo = kg * nk / G, k_hi = (kg + 1) * nk / G;
  const unsigned nct = gridDim.x * gridDim.y * gridDim.z;
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(wfull(s), 1); mbar_init(wempty(s), 1); mbar_init(xfull(s), 1); mbar_init(xempty(s), 1); }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (!CONC) {
    const int tot4 = M * N / 4, per = (tot4 + (int)nct - 1) / (int)nct, hi = min(tot4, (cta + 1) * per);
    for (int i = cta * per + tid; i < hi; i += 256) ((float4*)out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
  }
  __syncthreads();
  float acc[BT / 2];
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(wempty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(wfull(s), WB);
        tma2d(wbase + s * WB, &wmap, 0, (blockIdx.y * nk + it) * 128, wfull(s), pw);
      }
    } else if (tid == 32) {
      const uint64_t px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(xempty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(xfull(s), XB);
        tma2d(xbase + s * XB, &xmap, it * 64, t0, xfull(s), px);
      }
    } else if (!CONC && tid == 64) {
      unsigned* ctr = epoch + nct;
      const unsigned target = (atomicAdd(ctr, 1u) / nct + 1) * nct;
      unsigned cur;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(ctr) : "memory");
        if ((int)(cur - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(zbar);
    }
  } else {
#pragma unroll
    for (int i = 0; i < BT / 2; ++i) acc[i] = 0.f;
    int prev = -1;
    for (int it = k_lo; it < k_hi; ++it) {
      const int i = it - k_lo, s = i % S;
      mbar_wait(wfull(s), (i / S) & 1);
      mbar_wait(xfull(s), (i / S) & 1);
      const uint32_t wa = wbase + s * WB, xa = xbase + s * XB;
      fence_acc<BT / 2>(acc);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wgmma<BT>(acc, sdesc(wa + kk * 32), sdesc(xa + kk * 32), 1);
        wgmma<BT>(acc, sdesc(wa + 64 * 128 + kk * 32), sdesc(xa + kk * 32), 1);
      }
      wg_commit();
      wg_wait<1>();
      fence_acc<BT / 2>(acc);
      if (prev >= 0 && tid == 128) { mbar_arrive(wempty(prev % S)); mbar_arrive(xempty(prev % S)); }
      prev = i;
    }
    wg_wait<0>();
    fence_acc<BT / 2>(acc);
  }
  __syncthreads();
  float* P = (float*)smem;
  if (wg == 1) {
    const int warp = (tid & 127) / 32, lane = tid & 31, g = warp * 16 + lane / 4, q = lane % 4;
#pragma unroll
    for (int j = 0; j < BT / 8; ++j) {
      const int t = 8 * j + 2 * q;
      P[t * LD + g] = acc[4 * j];
      P[(t + 1) * LD + g] = acc[4 * j + 1];
      P[t * LD + g + 8] = acc[4 * j + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * j + 3];
    }
  }
  __syncthreads();
  if constexpr (CONC) {
    for (int e = tid; e < BT * 16; e += 256) {
      const int t = e / 16, w4 = (e % 16) * 4;
      if (t0 + t < M) {
        const float4 v = *(const float4*)(P + t * LD + w4);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(ws + (size_t)(t0 + t) * N + w0 + w4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ unsigned last;
    unsigned* cnt = epoch + 2048 + (blockIdx.z / G) * gridDim.y + blockIdx.y;
    if (tid == 0) last = atomicAdd(cnt, 1u) == G - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = tid; e < BT * 16; e += 256) {
      const int t = e / 16, w4 = (e % 16) * 4;
      if (t0 + t < M) {
        float4* p = (float4*)(ws + (size_t)(t0 + t) * N + w0 + w4);
        const float4 v = __ldcg(p);
        __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
        *(float4*)(out + (size_t)(t0 + t) * N + w0 + w4) = v;
      }
    }
    if (tid == 0) *cnt = 0u;
    return;
  }
  mbar_wait(zbar, 0);
  for (int e = tid; e < BT * 16; e += 256) {
    const int t = e / 16, w4 = (e % 16) * 4;
    if (t0 + t < M) {
      const float4 v = *(const float4*)(P + t * LD + w4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)(t0 + t) * N + w0 + w4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static void make_map(CUtensorMap* m, const void* p, int rows, int cols, int box_rows) {
  uint64_t size[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t stride[1] = {(uint64_t)cols * 2};
  uint32_t box[2] = {64, (uint32_t)box_rows};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "tensor map");
}
template <int BT, int KB, int WST, int XST, int CK, int EP = 0>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(N % 64 == 0 && K % (64 * KB) == 0 && x.is_contiguous() && w.is_contiguous(), "proj_gemm shape");
  CUtensorMap wmap, xmap;
  make_map(&wmap, w.data_ptr(), N, K, 64);
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = skc_kernel<BT, KB, WST, XST, CK, EP>;
  constexpr int smem = smem_bytes<BT, KB, WST, XST, CK, EP>();
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (CK > 1) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(CK, N / 64, (M + BT - 1) / BT);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = CK; attrs[0].val.clusterDim.y = 1; attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wmap, xmap, (__nv_bfloat16*)out.data_ptr(), M, N, K));
}
template <int BT, int S, int G, bool CONC>
void prz_launch(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0 && whl.size(1) == 64 && x.is_contiguous() && epoch.numel() >= 1024,
              "router prz shape");
  TORCH_CHECK(!CONC || (epoch.numel() >= 2048 + (M + BT - 1) / BT * (N / 64) && ws.numel() >= (int64_t)M * N),
              "router prz concurrent state");
  CUtensorMap wmap, xmap;
  make_map(&wmap, whl.data_ptr(), whl.size(0), 64, 128);
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = prz_kernel<BT, S, G, CONC>;
  constexpr int smem = S * (128 * 128 + BT * 128) + 32 * S + 64 + 1024;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  kern<<<dim3(1, N / 64, G * ((M + BT - 1) / BT)), 256, smem, at::cuda::getCurrentCUDAStream()>>>(wmap, xmap, (float*)out.data_ptr(), M, N, K,
                                                                           (unsigned*)epoch.data_ptr(),
                                                                           (float*)ws.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// ---- prs: router at m <= 256 with swapped operands (lane-1026, muse_bf16_proj/lab/prs_dev.py) ----
// H200 paired raw us vs prz (m = 8/16/32): -0.23..-0.49 (prof/trace_prs_*.txt); all data lands at 3.3 us either way.
// prof/trace_prs_m128.txt; m = 256 with 4 WGs loses +0.46). M > BTX: token tiles of BTX along grid z (G x tiles):
// m = 256 as 2 tiles x (32, 8, 8, 128): paired raw -0.22/-0.34/-0.43 vs tiled prz (prof/trace_prs_m256.txt).
template <int R, int G, int S, int BTX, int NC = (BTX + 63) / 64>
__global__ void __launch_bounds__(128 * (NC + 1), 1) prs_kernel(const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap xmap, float* __restrict__ out, int M, int N, int K, unsigned* __restrict__ epoch) {
  constexpr int NB = 2 * R, WB = NB * 128, XB = 64 * 128 * NC, SLOT = WB + XB;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t base = smem_u32(smem), bars = base + S * SLOT;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const uint32_t zbar = bars + 16 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int rt = blockIdx.y, w0 = rt * R, kg = blockIdx.z % G, t0 = (blockIdx.z / G) * BTX;
  const int nk = K / 64, k_lo = kg * nk / G, k_hi = (kg + 1) * nk / G;
  const unsigned nct = gridDim.x * gridDim.y * gridDim.z;
  const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NC); }
    mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  {
    const int tot4 = M * N / 4, per = (tot4 + (int)nct - 1) / (int)nct, hi = min(tot4, (cta + 1) * per);
    for (int i = cta * per + tid; i < hi; i += 128 * (NC + 1)) ((float4*)out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = pol_first(), px = pol_last();
      for (int it = k_lo; it < k_hi; ++it) {
        const int i = it - k_lo, s = i % S;
        if (i >= S) mbar_wait(empty(s), ((i / S) - 1) & 1);
        mbar_expect_tx(full(s), WB + BTX * 128);
        tma2d(base + s * SLOT, &wmap, 0, (rt * nk + it) * NB, full(s), pw);
        tma2d(base + s * SLOT + WB, &xmap, it * 64, t0, full(s), px);
      }
    } else if (tid == 64) {
      unsigned* ctr = epoch + nct;
      const unsigned target = (atomicAdd(ctr, 1u) / nct + 1) * nct;
      unsigned cur;
      while (true) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(ctr) : "memory");
        if ((int)(cur - target) >= 0) break;
        __nanosleep(64);
      }
      mbar_arrive(zbar);
    }
    return;
  }
  float acc[NB / 2];
#pragma unroll
  for (int i = 0; i < NB / 2; ++i) acc[i] = 0.f;
  int prev = -1;
  for (int it = k_lo; it < k_hi; ++it) {
    const int i = it - k_lo, s = i % S;
    mbar_wait(full(s), (i / S) & 1);
    const uint32_t wa = base + s * SLOT, xa = wa + WB + (wg - 1) * 8192;
    fence_acc<NB / 2>(acc);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma<NB>(acc, sdesc(xa + kk * 32), sdesc(wa + kk * 32), 1);
    wg_commit();
    wg_wait<1>();
    fence_acc<NB / 2>(acc);
    if (prev >= 0 && (tid & 127) == 0) mbar_arrive(empty(prev % S));
    prev = i;
  }
  wg_wait<0>();
  fence_acc<NB / 2>(acc);
  mbar_wait(zbar, 0);
  const int warp = (tid & 127) / 32, lane = tid & 31, q = lane % 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = t0 + (wg - 1) * 64 + warp * 16 + lane / 4 + 8 * h;
    if (t < M) {
#pragma unroll
      for (int j = 0; j < R / 8; ++j) {
        const float v0 = acc[4 * j + 2 * h] + acc[4 * (j + R / 8) + 2 * h];
        const float v1 = acc[4 * j + 2 * h + 1] + acc[4 * (j + R / 8) + 2 * h + 1];
        asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                     :: "l"(out + (size_t)t * N + w0 + 8 * j + 2 * q), "f"(v0), "f"(v1) : "memory");
      }
    }
  }
}
template <int R, int G, int S, int BTX>
void prs_launch(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % R == 0 && K % 64 == 0 && x.is_contiguous() && wsw.size(1) == 64 && epoch.numel() >= 1024,
              "router prs shape");
  CUtensorMap wmap, xmap;
  make_map(&wmap, wsw.data_ptr(), wsw.size(0), 64, 2 * R);
  make_map(&xmap, x.data_ptr(), M, K, BTX);
  auto kern = prs_kernel<R, G, S, BTX>;
  constexpr int smem = S * (2 * R * 128 + 64 * 128 * ((BTX + 63) / 64)) + 16 * S + 64 + 1024;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  kern<<<dim3(1, N / R, G * ((M + BTX - 1) / BTX)), 128 * ((BTX + 63) / 64 + 1), smem, at::cuda::getCurrentCUDAStream()>>>(wmap, xmap, (float*)out.data_ptr(), M, N, K,
                                                                           (unsigned*)epoch.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// both 16-bit halves, or 0xFFFF0000 | byte offset of the tile's raw fragment in the slot's escape area (escaped tile).
constexpr int RSW_RECB = 6256;
DEV void rs_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV uint4 rs_lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
template <uint32_t B> DEV uint32_t rs_madlo(uint32_t a, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t B> DEV uint32_t rs_madhi(uint32_t a, uint32_t c) { uint32_t r; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> DEV uint32_t rs_prmt(uint32_t a) { uint32_t r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r; }
DEV uint32_t rs_bsel(uint32_t x, uint32_t e) {  // (x & 0x807F807F) | (e & 0x7F807F80)
  uint32_t r; asm("lop3.b32 %0, %1, 0x807F807F, %2, 0xE2;" : "=r"(r) : "r"(x), "r"(e)); return r;
}
DEV uint4 rs_dec(uint32_t s0, uint32_t s1, uint32_t ex, uint32_t b7, uint32_t neg1) {
  uint32_t t1; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(t1) : "r"(ex));
  uint32_t t2; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(t2) : "r"(t1), "r"(neg1), "r"(ex));
  uint4 a;
  a.x = rs_bsel(rs_prmt<0x1100>(s0), rs_madlo<128u>(t1, b7));
  a.y = rs_bsel(rs_prmt<0x3322>(s0), rs_madlo<8u>(t2, b7));
  a.z = rs_bsel(rs_prmt<0x1100>(s1), rs_madhi<0x80000000u>(t1, b7));
  a.w = rs_bsel(rs_prmt<0x3322>(s1), rs_madhi<0x08000000u>(t2, b7));
  return a;
}
DEV void rs_wgmma16(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS16 }
DEV void rs_wgmma32(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS32 }
DEV void rs_wgmma64(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS64 }
DEV void rs_wgmma128(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) { WGRS128 }
template <int NN> DEV void rs_wgmma(float* d, const uint4& a, uint32_t lo, uint32_t hi, int scale_d) {
  if constexpr (NN == 128) rs_wgmma128(d, a, lo, hi, scale_d);
  else if constexpr (NN == 64) rs_wgmma64(d, a, lo, hi, scale_d);
  else if constexpr (NN == 32) rs_wgmma32(d, a, lo, hi, scale_d); else rs_wgmma16(d, a, lo, hi, scale_d);
}
DEV void rs_fence_a(uint4& a) { asm volatile("" : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w) :: "memory"); }
@@GLYD_DEV@@
template <int BT, int NW, int KS, int S, int CK, int FMT>
__global__ void __launch_bounds__(128 * NW + 32, 1) rsw_kernel(const __grid_constant__ CUtensorMap xmap,
    const uint8_t* __restrict__ rec, const uint2* __restrict__ tab, const uint4* __restrict__ escw,
    __nv_bfloat16* __restrict__ out, int M, int N, int K, int esc_max, uint32_t base4) {
  constexpr int LD = 68, XB = BT * 128, TSM = (BT + CK - 1) / CK;
  constexpr int RB = (FMT & 1) ? 6144 : RSW_RECB, EB = (FMT & 1) ? 8 : 512;
  const int SLOT = KS * XB + ((KS * RB + esc_max * EB + 1023) / 1024) * 1024;
  static_assert(KS % NW == 0, "each WG takes KS/NW stages of every group");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  float* Pw = (float*)(smem + S * SLOT);
  float* Pf = Pw + NW * BT * LD;
  float* Rl = Pf + BT * LD;
  uint2* tabs = (uint2*)(Rl + (CK - 1) * TSM * LD);
  const int nk = K / 64;
  const int ks = CK > 1 ? (int)cluster_rank() : 0;
  const int U = nk / (2 * KS), klo = (ks * U / CK) * 2 * KS, khi = ((ks + 1) * U / CK) * 2 * KS, nst = khi - klo, ng = nst / KS;
  const uint32_t bars = (smem_u32(tabs + nst) + 15) & ~15u;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const uint32_t rbar = bars + 16 * S;
  const int tid = threadIdx.x, wg = tid / 128;
  const int rg = blockIdx.y, w0 = rg * 64;
  const int my_lo = ks * BT / CK, my_rows = (ks + 1) * BT / CK - my_lo;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NW); }
    if (CK > 1) { mbar_init(rbar, 1); mbar_expect_tx(rbar, (CK - 1) * my_rows * LD * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < nst; i += blockDim.x) tabs[i] = tab[(size_t)rg * nk + klo + i];
  __syncthreads();
  if (CK > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (wg == NW) {
    if (tid == 128 * NW) {
      const uint64_t px = pol_last();
      for (int gi = 0; gi < ng; ++gi) {
        const int s = gi % S, it0 = klo + gi * KS;
        if (gi >= S) mbar_wait(empty(s), ((gi / S) - 1) & 1);
        uint32_t cnt = 0;
#pragma unroll
        for (int q = 0; q < KS; ++q) cnt += tabs[gi * KS + q].y;
        const uint32_t sb = smem_u32(smem + s * SLOT);
        mbar_expect_tx(full(s), KS * XB + KS * RB + cnt * EB);
#pragma unroll
        for (int q = 0; q < KS; ++q) tma2d(sb + q * XB, &xmap, (it0 + q) * 64, 0, full(s), px);
        rs_bulk(sb + KS * XB, rec + ((size_t)rg * nk + it0) * RB, KS * RB, full(s));
        if (cnt) rs_bulk(sb + KS * XB + KS * RB, (const uint8_t*)escw + (size_t)tabs[gi * KS].x * EB, cnt * EB, full(s));
      }
    }
  } else {
    const int warp = (tid & 127) / 32, lane = tid & 31;
    float acc[BT / 2];
    uint4 a[2][4];
    uint32_t neg1; asm volatile("mov.u32 %0, 0xFFFFFFFF;" : "=r"(neg1));
    for (int gi0 = 0; gi0 < ng; gi0 += 2)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int gi = gi0 + h, s = gi % S;
      mbar_wait(full(s), (gi / S) & 1);
      const uint32_t slot = smem_u32(smem + s * SLOT);
      const uint32_t escs = slot + KS * XB + KS * RB;
#pragma unroll
      for (int qq = 0; qq < KS / NW; ++qq) {
        const int q = qq * NW + wg, ab = (h * (KS / NW) + qq) & 1;
        const uint32_t r = slot + KS * XB + q * RB;
        if constexpr ((FMT & 2) != 0) {
          if (qq == 0 && gi > 0 && (tid & 127) == 0) mbar_arrive(empty((gi - 1) % S));
          continue;
        }
        const uint4 s0 = rs_lds128(r + (warp * 2 + 0) * 512 + lane * 16);
        const uint4 s1 = rs_lds128(r + (warp * 2 + 1) * 512 + lane * 16);
        const uint4 e4 = rs_lds128(r + 4096 + warp * 512 + lane * 16);
        if constexpr ((FMT & 1) != 0) {
          a[ab][0] = glyd_dec(s0.x, s0.y, e4.x, base4);
          a[ab][1] = glyd_dec(s0.z, s0.w, e4.y, base4);
          a[ab][2] = glyd_dec(s1.x, s1.y, e4.z, base4);
          a[ab][3] = glyd_dec(s1.z, s1.w, e4.w, base4);
          const uint2 te = tabs[gi * KS + q];
          if (te.y) {
            const uint32_t* ex = (const uint32_t*)(smem + s * SLOT + KS * XB + KS * RB) + 2 * (te.x - tabs[gi * KS].x);
            glyd_patch(a[ab], ex, (int)te.y, warp, lane);
          }
        } else {
        const uint4 bb = rs_lds128(r + 6192 + warp * 16);
        a[ab][0] = rs_dec(s0.x, s0.y, e4.x, bb.x, neg1);
        a[ab][1] = rs_dec(s0.z, s0.w, e4.y, bb.y, neg1);
        a[ab][2] = rs_dec(s1.x, s1.y, e4.z, bb.z, neg1);
        a[ab][3] = rs_dec(s1.z, s1.w, e4.w, bb.w, neg1);
        if ((int)(bb.x | bb.y | bb.z | bb.w) < 0) {
          const uint32_t eb = escs + lane * 16;
          if ((int)bb.x < 0) a[ab][0] = rs_lds128(eb + (bb.x & 0xFFFF));
          if ((int)bb.y < 0) a[ab][1] = rs_lds128(eb + (bb.y & 0xFFFF));
          if ((int)bb.z < 0) a[ab][2] = rs_lds128(eb + (bb.z & 0xFFFF));
          if ((int)bb.w < 0) a[ab][3] = rs_lds128(eb + (bb.w & 0xFFFF));
        }
        }
        const uint32_t lo = ((slot + q * XB) >> 4) | 0x10000u, hi = 0x40000040u;
        wg_fence();
#pragma unroll
        for (int u = 0; u < 4; ++u) rs_wgmma<BT>(acc, a[ab][u], lo + 2 * u, hi, gi > 0 || qq > 0 || u > 0);
        wg_commit();
        wg_wait<1>();
#pragma unroll
        for (int u = 0; u < 4; ++u) rs_fence_a(a[ab ^ 1][u]);
        if (qq == 0 && gi > 0 && (tid & 127) == 0) mbar_arrive(empty((gi - 1) % S));
      }
    }
    wg_wait<0>();
    fence_acc<BT / 2>(acc);
    const int g = warp * 16 + lane / 4, q = lane % 4;
    float* P = Pw + wg * BT * LD;
#pragma unroll
    for (int jj = 0; jj < BT / 8; ++jj) {
      const int t = 8 * jj + 2 * q;
      P[t * LD + g] = acc[4 * jj];
      P[(t + 1) * LD + g] = acc[4 * jj + 1];
      P[t * LD + g + 8] = acc[4 * jj + 2];
      P[(t + 1) * LD + g + 8] = acc[4 * jj + 3];
    }
  }
  __syncthreads();
  for (int e = tid; e < BT * 16; e += blockDim.x) {
    const int t = e / 16, w4 = (e % 16) * 4;
    float4 v = *(const float4*)(Pw + t * LD + w4);
#pragma unroll
    for (int c = 1; c < NW; ++c) {
      const float4 u = *(const float4*)(Pw + (c * BT + t) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    *(float4*)(Pf + t * LD + w4) = v;
  }
  if constexpr (CK > 1) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
      for (int r = 0; r < CK; ++r) {
        if (r == ks) continue;
        const int sl = ks < r ? ks : ks - 1, rlo = r * BT / CK, rows = (r + 1) * BT / CK - rlo;
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(mapa(smem_u32(Rl + sl * TSM * LD), r)), "r"(smem_u32(Pf + rlo * LD)), "r"(rows * LD * 4),
                        "r"(mapa(rbar, r)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(rbar, 0);
  } else {
    __syncthreads();
  }
  for (int e = tid; e < my_rows * 16; e += blockDim.x) {
    const int tr = e / 16, t = my_lo + tr, w4 = (e % 16) * 4;
    float4 v = *(const float4*)(Pf + t * LD + w4);
#pragma unroll
    for (int sl = 0; sl < CK - 1; ++sl) {
      const float4 u = *(const float4*)(Rl + (sl * TSM + tr) * LD + w4);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    if (t < M) {
      __nv_bfloat162 l2 = __floats2bfloat162_rn(v.x, v.y), h2 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)(out + (size_t)t * N + w0 + w4) = make_uint2(*(uint32_t*)&l2, *(uint32_t*)&h2);
    }
  }
  if (CK > 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
template <int BT, int NW, int KS, int S, int CK, int FMT>
void rsw_launch(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int esc_max,
                uint32_t base4) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 64 == 0 && M <= BT && (K / 64) % (2 * KS) == 0 && K / 64 / (2 * KS) >= CK &&
              x.is_contiguous(), "rsw shape");
  CUtensorMap xmap;
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = rsw_kernel<BT, NW, KS, S, CK, FMT>;
  constexpr int LD = 68, TSM = (BT + CK - 1) / CK;
  constexpr int RB = (FMT & 1) ? 6144 : RSW_RECB, EB = (FMT & 1) ? 8 : 512;
  const int SLOT = KS * BT * 128 + ((KS * RB + esc_max * EB + 1023) / 1024) * 1024;
  const int smem = S * SLOT + (NW + 1) * BT * LD * 4 + (CK - 1) * TSM * LD * 4 + (K / 64 / CK + 2 * KS) * 8 + 16 * S + 64 + 1024;
  static int attr = 0;
  if (attr < smem) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = smem; }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  cfg.gridDim = dim3(CK, N / 64, 1);
  cfg.blockDim = dim3(128 * NW + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = CK; attrs[0].val.clusterDim.y = 1; attrs[0].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)rec.data_ptr(), (const uint2*)tab.data_ptr(),
                                    (const uint4*)escw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, esc_max, base4));
}
__global__ void __launch_bounds__(256) rnr1_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                                   float* __restrict__ out, int K) {
  const int tid = threadIdx.x, r = blockIdx.x;
  float4 wv[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4* p = (const float4*)(w + (size_t)r * K + 8 * (tid + 256 * j));
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(wv[j][0].x), "=f"(wv[j][0].y), "=f"(wv[j][0].z), "=f"(wv[j][0].w) : "l"(p));
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(wv[j][1].x), "=f"(wv[j][1].y), "=f"(wv[j][1].z), "=f"(wv[j][1].w) : "l"(p + 1));
  }
  float part = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 xv = *(const uint4*)(x + 8 * (tid + 256 * j));
    const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
    const float* wf = (const float*)&wv[j][0];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(xb[e]);
      part = fmaf(f.x, wf[2 * e], part);
      part = fmaf(f.y, wf[2 * e + 1], part);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
  __shared__ float red[8];
  if ((tid & 31) == 0) red[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) v += red[q];
    out[r] = v;
  }
}
}  // namespace pg
void proj_router_rnr1(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == 8192 && w.size(1) == 8192 && x.is_contiguous() && w.is_contiguous(), "rnr1 shape");
  pg::rnr1_kernel<<<w.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(),
      (const float*)w.data_ptr(), (float*)out.data_ptr(), 8192);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void proj_router_prz(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, int64_t cfg) {
@@RCASES@@
  TORCH_CHECK(false, "no prz instantiation");
}
void proj_router_prs(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch, int64_t cfg) {
@@PSCASES@@
  TORCH_CHECK(false, "no prs instantiation");
}
void proj_router_prc(torch::Tensor x, torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws,
                     int64_t cfg) {
@@RCCASES@@
  TORCH_CHECK(false, "no prz instantiation");
}
void proj_rsw(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg,
              int64_t esc_max, int64_t base4) {
@@SCASES@@
  TORCH_CHECK(false, "no rsw instantiation");
}
void proj_gemm_skc(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t cfg) {
@@CASES@@
  TORCH_CHECK(false, "no skc instantiation");
}"""
_PG_CFGS = [(128, 2, 5, 4, 2), (128, 2, 4, 4, 3), (16, 4, 4, 3, 3), (32, 4, 4, 3, 3), (128, 1, 8, 8, 3),
            (128, 1, 8, 8, 3, 1), (128, 2, 4, 4, 3, 1), (128, 2, 5, 4, 2, 1), (128, 1, 8, 8, 3, 3), (128, 1, 8, 8, 3, 2),
            (128, 1, 10, 6, 3, 3)]
_PR_CFGS = [(16, 4, 32), (32, 4, 32), (64, 4, 32), (128, 4, 32), (256, 4, 32), (128, 4, 16)]
_PS_CFGS = [(32, 16, 8, 16), (32, 16, 8, 32), (32, 16, 8, 64), (32, 16, 8, 128), (32, 8, 8, 128)]
_RS_CFGS = [(16, 4, 4, 5, 1, 0), (32, 4, 4, 4, 1, 0), (16, 4, 4, 5, 2, 0), (32, 4, 4, 4, 2, 0)]
_RS_CFGS += [c for c in globals().get("_RS_CFGS_EXTRA", []) if c not in _RS_CFGS]
_RS_PICKS = {(8192, 4096, 16): 0, (8192, 4096, 32): 1, (4096, 8192, 16): 2, (4096, 8192, 32): 3}
_PG_PICKS = {(4096, 8192, 128): 0, (2304, 8192, 128): 5, (2304, 8192, 16): 2, (2304, 8192, 32): 3}
_pg = None
try:
    from torch.utils.cpp_extension import load_inline as _pg_load_inline
    _pg_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _pg_src = (_PG_SRC.replace("WGMMA16", _pg_wgmma_ss(16)).replace("WGMMA32", _pg_wgmma_ss(32))
               .replace("WGMMA64", _pg_wgmma_ss(64)).replace("WGMMA128", _pg_wgmma_ss(128)).replace("WGMMA256", _pg_wgmma_ss(256))
               .replace("@@RCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prz_launch<{a}, {b}, {c}, false>(x, whl, out, epoch, out); return; }}"
                   for i, (a, b, c) in enumerate(_PR_CFGS)))
               .replace("@@RCCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prz_launch<{a}, {b}, {c}, true>(x, whl, out, epoch, ws); return; }}"
                   for i, (a, b, c) in enumerate(_PR_CFGS)))
               .replace("@@PSCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::prs_launch<{a}, {b}, {c}, {d}>(x, wsw, out, epoch); return; }}"
                   for i, (a, b, c, d) in enumerate(_PS_CFGS)))
               .replace("WGRS16", _rs_wgmma_rs(16)).replace("WGRS32", _rs_wgmma_rs(32))
               .replace("WGRS64", _rs_wgmma_rs(64)).replace("WGRS128", _rs_wgmma_rs(128))
               .replace("@@SCASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::rsw_launch<{a}, {b}, {c}, {d}, {e}, {f}>(x, rec, tab, escw, out, esc_max, (uint32_t)base4); return; }}"
                   for i, (a, b, c, d, e, f) in enumerate(_RS_CFGS)))
               .replace("@@GLYD_DEV@@", GLYD_DEV)
               .replace("@@CASES@@", "\n".join(
                   f"  if (cfg == {i}) {{ pg::launch<{', '.join(map(str, c))}>(x, w, out); return; }}"
                   for i, c in enumerate(_PG_CFGS))))
    _pg = bg_build(lambda: _pg_load_inline("okc_lib_proj_gemm13", cpp_sources="void proj_gemm_skc(torch::Tensor x, torch::Tensor w, "
                          "torch::Tensor out, int64_t cfg); void proj_router_prz(torch::Tensor x, torch::Tensor whl, "
                          "torch::Tensor out, torch::Tensor epoch, int64_t cfg); void proj_router_prc(torch::Tensor x, "
                          "torch::Tensor whl, torch::Tensor out, torch::Tensor epoch, torch::Tensor ws, int64_t cfg); "
                          "void proj_rsw(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, "
                          "torch::Tensor out, int64_t cfg, int64_t esc_max, int64_t base4); "
                          "void proj_router_rnr1(torch::Tensor x, torch::Tensor w, torch::Tensor out); "
                          "void proj_router_prs(torch::Tensor x, torch::Tensor wsw, torch::Tensor out, torch::Tensor epoch, "
                          "int64_t cfg);",
                          cuda_sources=_pg_src,
                          functions=["proj_gemm_skc", "proj_router_prz", "proj_router_prc", "proj_rsw", "proj_router_rnr1",
                                     "proj_router_prs"],
                          extra_ldflags=["-lcuda"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                          verbose=False))
    LAB_ENV_NOTES.append("proj_gemm_compile %.0fs" % (_time.time() - _pg_t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_gemm_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))
def proj_gemm_pick(m, n, k):
    bucket = 16 if 2 <= m <= 16 else 32 if 16 < m <= 32 else 128 if 64 < m <= 128 else None
    return _PG_PICKS.get((n, k, bucket))
def proj_gemm(x, w, cfg=None):
    m, k = x.shape
    n = w.shape[0]
    cfg = proj_gemm_pick(m, n, k) if cfg is None else cfg
    if cfg is None:
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _pg.proj_gemm_skc(x.contiguous(), w, out, cfg)
    return out
def _rs_frag(w):
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()
RSW_MAX_ESCAPE = 0.08
def rsw_pack(w, ks=4):
    N, K = w.shape
    frag = _rs_frag(w.contiguous())
    T, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=2)
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None]).any(dim=2) | (emax == 255)
    if esc.float().mean().item() > RSW_MAX_ESCAPE:
        pass
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8).view(T, KT, 32, 8)
    nib = (E - base[:, :, None]).clamp(0, 15).view(T, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    exw = (nib << (4 * (jj // 2) + 16 * (jj % 2))).sum(-1)
    exw = torch.where(exw >= 2 ** 31, exw - 2 ** 32, exw).to(torch.int32)
    G, ST = T // 4, KT // 4
    smr = sm.view(G, 4, ST, 2, 2, 32, 8).permute(0, 2, 1, 3, 5, 4, 6).reshape(G, ST, 4096)
    exr = exw.view(G, 4, ST, 4, 32).permute(0, 2, 1, 4, 3).contiguous().view(torch.uint8).reshape(G, ST, 2048)
    em = esc.view(G, 4, ST, 4).permute(0, 2, 1, 3)
    b = base.view(G, 4, ST, 4).permute(0, 2, 1, 3).to(torch.int64)
    e16 = em.reshape(G, ST // ks, ks * 16).to(torch.int64)
    gidx = (torch.cumsum(e16, -1) - e16).reshape(G, ST, 4, 4)
    b7 = torch.where(em, 0xFFFF0000 | (gidx * 512), (b << 7) | (b << 23))
    b7 = torch.where(b7 >= 2 ** 31, b7 - 2 ** 32, b7).to(torch.int32)
    rec = torch.zeros(G, ST, 6256, dtype=torch.uint8, device=w.device)
    rec[:, :, :4096] = smr
    rec[:, :, 4096:6144] = exr
    rec[:, :, 6192:6256] = b7.reshape(G, ST, 16).view(torch.uint8).reshape(G, ST, 64)
    fr = frag.view(torch.uint8).view(G, 4, ST, 4, 512).permute(0, 2, 1, 3, 4)
    escw = fr[em].contiguous()
    cnt = em.sum(dim=(2, 3)).reshape(-1).to(torch.int64)
    off = torch.cumsum(cnt, 0) - cnt
    tab = torch.stack([off, cnt], 1).to(torch.int32).contiguous()
    if escw.numel() == 0:
        pass
    esc_max = int(cnt.view(G, ST // ks, ks).sum(-1).max())
    return {"rec": rec.contiguous(), "tab": tab, "escw": escw, "esc_max": esc_max, "N": N, "K": K}
def proj_rsw_pick(m, n, k):
    bucket = 16 if 9 <= m <= 16 else 32 if 16 < m <= 32 else None
    return _RS_PICKS.get((n, k, bucket))
def proj_rsw(x, rp, cfg=None):
    m, k = x.shape
    fmt = rp.get("fmt", 0)
    if cfg is None:
        cfg = proj_rsw_pick(m, rp["N"], k)
    bt, nw, ks, st, ck, cf = _RS_CFGS[cfg]
    assert (cf & 1) == fmt, "record format does not match the rsw instantiation"
    rb, eb = (6144, 8) if fmt else (6256, 512)
    slot = ks * bt * 128 + (ks * rb + rp["esc_max"] * eb + 1023) // 1024 * 1024
    tsm = (bt + ck - 1) // ck
    out = torch.empty((m, rp["N"]), dtype=torch.bfloat16, device=x.device)
    _pg.proj_rsw(x.contiguous(), rp["rec"], rp["tab"], rp["escw"], out, cfg, rp["esc_max"], rp.get("base4", 0))
    return out
_PR_SMS = None
def router_hilo(w):
    hi = w.to(torch.bfloat16)
    big = torch.isinf(hi) & torch.isfinite(w)
    if bool(big.any()):
        hi = torch.where(big, torch.full_like(hi, torch.finfo(torch.bfloat16).max).copysign(w.to(torch.bfloat16)), hi)
    lo = (w - hi.float()).to(torch.bfloat16)
    return hi, lo
def router_pack_hl(w):
    n, k = w.shape
    hi, lo = router_hilo(w)
    a = hi.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    b = lo.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    return torch.cat([a, b], 2).contiguous().view(-1, 64)
def router_prz_pick(m, n, k):
    global _PR_SMS
    if _PR_SMS is None:
        _PR_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    for i, (bt, s, g) in enumerate(_PR_CFGS):
        if bt >= m and (n // 64) * g <= _PR_SMS and -(-(k // 64) // g) <= s:
            return i
def router_prz(x, whl, epoch, n, cfg=None, concurrent=False, ws=None):
    m, k = x.shape
    cfg = router_prz_pick(m, n, k) if cfg is None else cfg
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if concurrent:
        _pg.proj_router_prc(x.contiguous(), whl, out, epoch, ws, cfg)
    return out
def router_prs(x, wsw, epoch, n):
    global _PR_SMS
def router_rnr1(x, w):
    out = torch.empty((1, w.shape[0]), dtype=torch.float32, device=x.device)
    _pg.proj_router_rnr1(x.contiguous(), w.contiguous(), out)
    return out
def router_prz_state(n, device):
    return (torch.zeros(4096, dtype=torch.int32, device=device), torch.zeros(256 * n, dtype=torch.float32, device=device))
_cu = None
try:
    from torch.utils.cpp_extension import load_inline as _load_inline
    _t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _cu = True  # okc_lib_proj_gemv: lazy (DL_PBLAZY), never built or read; source dropped
    LAB_ENV_NOTES.append("proj_gemv compile %.0fs" % (_time.time() - _t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_gemv compile error %s" % str(_e)[-400:].replace("\n", " | "))
CZ_MAX_ESCAPE = 0.08
def _repack(w):
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()
def _compress12(frag):
    frag = frag.view(frag.shape[0], frag.shape[1], 32, 8)
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=(2, 3))
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None, None]).any(dim=3).any(dim=2) | (emax == 255)
    meta = torch.where(esc, torch.full_like(base, 255), base).to(torch.uint8)
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8)
    nib = (E - base[:, :, None, None]).clamp(0, 15)
    shifts = (torch.arange(8, device=frag.device) * 4).view(1, 1, 1, 8)
    ex = (nib << shifts).sum(dim=3).to(torch.int64)
    ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32)
    return sm.contiguous(), ex.contiguous(), meta.contiguous(), esc.float().mean().item()
def _pair_layout(sm, ex, meta):
    T, KT = meta.shape
    sm2 = sm.view(T, KT // 2, 2, 32, 8).permute(0, 1, 3, 2, 4).contiguous()
    e64 = ex.to(torch.int64) & 0xFFFFFFFF
    j = torch.arange(8, device=ex.device)
    nib = (e64[..., None] >> (4 * j)) & 0xF
    exc = (nib << (4 * (j // 2) + 16 * (j % 2))).sum(dim=-1)
    exc = torch.where(exc >= 2 ** 31, exc - 2 ** 32, exc).to(torch.int32)
    ex2 = exc.view(T, KT // 2, 2, 32).permute(0, 1, 3, 2).contiguous()
    return sm2, ex2, meta.contiguous()
CZ_MAX_ESCAPE = 0.08
def _state(device):
    return {"cnt": torch.zeros(1 << 12, dtype=torch.int32, device=device),
            "ws": torch.zeros(1, dtype=torch.float32, device=device)}
def pack_bf16(w):
    w = w.contiguous()
    pk = {"w": w, "N": w.shape[0], "K": w.shape[1], **_state(w.device)}
    pk["frag"] = _repack(w)
    sm, ex, meta, esc = _compress12(pk["frag"])
    pk["esc"] = esc
    if esc <= CZ_MAX_ESCAPE:
        pk["cz2"] = (*_pair_layout(sm, ex, meta), pk["frag"])
    if "rsw_pack" in globals() and any(n == w.shape[0] and k == w.shape[1] for n, k, _ in _RS_PICKS):
        pk["rsw"] = rsw_pack(w)
    return pk
def proj_linear(x, pk, n=None):
    M, K = x.shape
    n = n or pk["N"]
    if 9 <= M <= 32 and pk.get("rsw") is not None and n == pk["N"]:
        y = proj_rsw(x, pk["rsw"])
        if y is not None:
            return y
    if M >= 2 and "proj_gemm" in globals() and n == pk["N"]:
        y = proj_gemm(x, pk["w"])
        if y is not None:
            return y
    if M > 8:
        return x @ pk["w"][:n].T
def pack_router(w):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    pr = {"w": w.contiguous(), "hilo_t": torch.cat([hi, lo]).t().contiguous(), "N": w.shape[0], "K": w.shape[1],
          **_state(w.device)}
    if "router_pack_hl" in globals() and globals().get("_pg") is not None and w.shape[0] % 64 == 0 and w.shape[1] % 64 == 0:
        pr["whl"] = router_pack_hl(w.contiguous())
        pr["epoch"] = torch.zeros(1024, dtype=torch.int32, device=w.device)
        pr["conc"] = router_prz_state(w.shape[0], w.device)
    if _cu is not None and w.shape[0] % 16 == 0 and w.shape[1] % 1024 == 0:
        pr["hi"], pr["lo"] = _repack(hi.contiguous()), _repack(lo.contiguous())
    return pr
def router_linear(x, pr, concurrent=False):
    M, K = x.shape
    N = pr["N"]
    if M == 1 and "router_rnr1" in globals():
        y = router_rnr1(x, pr["w"])
        if y is not None:
            return y
    if concurrent and "conc" in pr and M <= 256:
        y = router_prz(x, pr["whl"], pr["conc"][0], N, concurrent=True, ws=pr["conc"][1])
        if y is not None:
            return y
import types
import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
def expert_marlin_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=w13.shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=w13.contiguous(), w2_weight=w2.contiguous(),
        w13_weight_scale=w13_sf.contiguous(), w2_weight_scale=w2_sf.contiguous(),
        w13_weight_scale_2=w13_gs.contiguous(), w2_weight_scale_2=w2_gs.contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "E": w13.shape[0], "I": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(w13.device, max_blocks_per_sm=4),
        "norm_w32": post_norm_w.float() + 1.0,
    }
import os
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
import os
import torch
from torch.utils.cpp_extension import load_inline
import json
import os
import torch
KTRACE_CUDA = r"""#ifdef KTRACE
__device__ __forceinline__ unsigned long long kt_now() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned kt_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ unsigned long long* kt_row(unsigned long long* kt) {
  return kt + 16ull * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)); }
#define KT_T0_ (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
#define KT_BEGIN(kt, tag) do { if ((kt) && KT_T0_) { unsigned long long* _r = kt_row(kt); \
  _r[0] = kt_now(); _r[2] = kt_smid(); _r[3] = (unsigned long long)(tag); } } while (0)
#define KT_MARK_IF(kt, k, cond) do { if ((kt) && (cond)) { kt_row(kt)[4 + (k)] = kt_now(); } } while (0)
#define KT_MARK(kt, k) KT_MARK_IF(kt, k, KT_T0_)
#define KT_END(kt) do { __syncthreads(); if ((kt) && KT_T0_) { kt_row(kt)[1] = kt_now(); } } while (0)
#else
#define KT_BEGIN(kt, tag) do {} while (0)
#define KT_MARK_IF(kt, k, cond) do {} while (0)
#define KT_MARK(kt, k) do {} while (0)
#define KT_END(kt) do {} while (0)
#endif
"""
KTRACE_CUDA_V2 = r"""#ifdef KTRACE
struct kt_ctx { unsigned long long base; unsigned n, cap; };
#ifdef KTRACE_TIMER_NOCLOBBER
__device__ __forceinline__ unsigned long long kt_clk() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
#else
__device__ __forceinline__ unsigned long long kt_clk() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
#endif
__device__ __forceinline__ void kt_st2p(unsigned long long addr, unsigned n, unsigned cap, unsigned long long a,
                                        unsigned long long b) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.lt.u32 p, %1, %2;\n\t@p st.global.v2.u64 [%0], {%3, %4};\n\t}"
               :: "l"(addr), "r"(n), "r"(cap), "l"(a), "l"(b) : "memory");
}
#if defined(KTRACE_GLOBALTIMER) || (!defined(KTRACE_LOOP) && !defined(KTRACE_CLOCK64))
#else
#endif
__device__ __forceinline__ unsigned long long kt2_addr(const kt_ctx& c) { return c.base + 64ull + 16ull * c.n; }
__device__ __forceinline__ void kt2_sum(kt_ctx& c, unsigned id, unsigned long long acc, unsigned long long cnt) {
  kt_st2p(kt2_addr(c), c.n, c.cap, acc, (unsigned long long)(id & 0xFFFu) | (8ull << 12) | ((cnt & 0xFFFFFFFFull) << 32));
  c.n++;
}
// at the end. `unsigned long long w = 0, nw = 0;` ... KT_WAIT_SUM(w, nw, mbar_wait(...)); ... KT_EMIT_SUM(c, id, w, nw);
#define KT_WAIT_SUM(acc, cnt, stmt) do { unsigned long long _kt0 = kt_clk(); stmt; (acc) += kt_clk() - _kt0; (cnt)++; } while (0)
#define KT_EMIT_SUM(c, id, acc, cnt) kt2_sum((c), (id), (acc), (cnt))
#else
struct kt_ctx {};
#define KT_WAIT_SUM(acc, cnt, stmt) do { stmt; } while (0)
#define KT_EMIT_SUM(c, id, acc, cnt) do {} while (0)
#endif
#if defined(KTRACE) && defined(KTRACE_LOOP)
#else
#endif
"""
KTRACE_CUDA_V1 = KTRACE_CUDA
KTRACE_CUDA = KTRACE_CUDA_V1 + KTRACE_CUDA_V2
try:
    import triton
    import triton.language as tl
except Exception:
    pass
class _KTBanks:
    MAX_INSTANCES = 64
class KTrace(_KTBanks):
    def __init__(self, max_blocks=1 << 16, device="cuda"):
        pass
    def view(self, n_blocks, offset=0):
        pass
KT_DEFAULT_GHZ = 1.98
class _KTClock:
    def __init__(self, points, default_ghz=KT_DEFAULT_GHZ, merge=2000):
        pass
    def __call__(self, sm, cyc):
        pass
class KTraceV2(_KTBanks):
    def __init__(self, n_ctas, warps=4, cap=64, device="cuda", name="kernel", ids=None, roles=None):
        pass
    def stats(self, dec=None):
        pass
_EB1_CUDA = r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#ifndef MINB
#define MINB 4
#endif
#ifndef EB1_BAL
#define EB1_BAL 0
#endif
#ifndef EB1_TAILX
#define EB1_TAILX 0
#endif
#ifndef EB1_NORED
#define EB1_NORED 0
#endif
#ifndef EB1_CH
#define EB1_CH 2
#endif
#ifndef EB1_DC
#define EB1_DC 0
#endif
#ifndef EB1_FG
#define EB1_FG 0
#endif
#ifndef EB1_NOCB
#define EB1_NOCB 0
#endif
#ifndef EB1_BS
#define EB1_BS 0
#endif
#define EB1_LDW(p) (*(p))
#define EB1_LDS(p) (*(p))
__device__ __forceinline__ uint32_t eb1_bmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t eb1_scale(uint32_t w, int s) {
  uint32_t p; uint32_t sel = 0x4040u | (uint32_t)s | ((uint32_t)s << 8);
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  return p * 16u + 0x6E006E00u;
}
__device__ __forceinline__ void eb1_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef EB1_UQ
#define EB1_UQ 0
#endif
#ifndef EB1_V3
#define EB1_V3 0
#endif
#ifndef EB1_V5
#define EB1_V5 0
#endif
#ifndef EB1_IMAD
#define EB1_IMAD 0
#endif
__device__ __forceinline__ void eb1_v3(uint32_t q, uint32_t* m) {
  if (EB1_IMAD) {
    const uint32_t r = __funnelshift_l(q, q, 6);
    m[0] = q & 0x81C081C0u; m[1] = (r << 6) & 0x81C081C0u; m[2] = (r ^ (q << 2)) & 0x81C081C0u; m[3] = (r ^ (r << 2)) & 0x81C081C0u;
    return;
  }
  if (EB1_V5) {
    const uint32_t x6 = __funnelshift_l(q, q, 6);
    m[0] = q & 0x81C081C0u; m[1] = (q << 3) & 0x81C081C0u; m[2] = x6 & 0x81C081C0u; m[3] = ((x6 & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
    return;
  }
  const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
  m[0] = q & 0x81C081C0u; m[1] = (t2 & 0x80C080C0u) | (r6 & 0x01000100u); m[2] = t6 & 0x81C081C0u; m[3] = r12 & 0x81C081C0u;
}
__device__ __forceinline__ void eb1_frag2(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
  if (EB1_V3) {
    uint32_t m[4]; eb1_v3(q, m);
    a[0] = eb1_bmul2(m[0], sg); a[1] = eb1_bmul2(m[1], sg8); a[2] = eb1_bmul2(m[2], sg); a[3] = eb1_bmul2(m[3], sg8);
    return;
  }
  a[0] = eb1_bmul2(q & 0x81C081C0u, sg);
  a[1] = eb1_bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = eb1_bmul2(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = eb1_bmul2(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
// same values as eb1_frag2(q, eb1_scale(s0, s), eb1_scale(s8, s)), cheaper: one prmt + one imad build the pair
__device__ __forceinline__ __nv_bfloat162 eb1_u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t eb1_b2u(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ void eb1_frag2s(uint32_t q, uint32_t s0, uint32_t s8, int s, uint32_t* a) {
  uint32_t p; const uint32_t sel = (uint32_t)s | ((8u | s) << 4) | ((uint32_t)(s + 4) << 8) | ((8u | s) << 12);
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(p) : "r"(s0), "r"(s8), "r"(sel));
  const __nv_bfloat162 pp = eb1_u2b(p * 16u + 0x6E006E00u);
  const __nv_bfloat162 lo = __low2bfloat162(pp), hi = __high2bfloat162(pp);
  if (EB1_V3) {
    uint32_t m[4]; eb1_v3(q, m);
    a[0] = eb1_b2u(__hmul2(eb1_u2b(m[0]), lo)); a[1] = eb1_b2u(__hmul2(eb1_u2b(m[1]), hi));
    a[2] = eb1_b2u(__hmul2(eb1_u2b(m[2]), lo)); a[3] = eb1_b2u(__hmul2(eb1_u2b(m[3]), hi));
    return;
  }
  a[0] = eb1_b2u(__hmul2(eb1_u2b(q & 0x81C081C0u), lo));
  a[1] = eb1_b2u(__hmul2(eb1_u2b((q << 3) & 0x81C081C0u), hi));
  a[2] = eb1_b2u(__hmul2(eb1_u2b(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u)), lo));
  a[3] = eb1_b2u(__hmul2(eb1_u2b(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u)), hi));
}
__device__ __forceinline__ float eb1_bf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __noinline__ void eb1_combine(const __nv_bfloat16* out, const float* ss, const float* nw, __nv_bfloat16* fin,
                                         const int* ce, const float* cw, int nexp, int N, float eps, bool st) {
  const int t0 = threadIdx.x, t1 = threadIdx.x + blockDim.x;
  uint4 v0[4], v1[4];
  float sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const uint4* yr = reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N);
    v0[i] = __ldcg(yr + t0); v1[i] = __ldcg(yr + t1); sv[i] = __ldcg(ss + ce[i]);
  }
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  const float4 a0 = nw4[2 * t0], a1 = nw4[2 * t0 + 1], b0 = nw4[2 * t1], b1 = nw4[2 * t1 + 1];
  const float na[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float nb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ob[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const __nv_bfloat16* ya = reinterpret_cast<const __nv_bfloat16*>(&v0[i]);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&v1[i]);
    const float wr = cw[i], rr = rsqrtf(sv[i] / N + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      oa[k] += wr * eb1_bf(__bfloat162float(ya[k]) * na[k]) * rr;
      ob[k] += wr * eb1_bf(__bfloat162float(yb[k]) * nb[k]) * rr;
    }
  }
  uint4 pa, pb;
  __nv_bfloat16* qa = reinterpret_cast<__nv_bfloat16*>(&pa);
  __nv_bfloat16* qb = reinterpret_cast<__nv_bfloat16*>(&pb);
#pragma unroll
  for (int k = 0; k < 8; ++k) { qa[k] = __float2bfloat16(oa[k]); qb[k] = __float2bfloat16(ob[k]); }
  if (st) { reinterpret_cast<uint4*>(fin)[t0] = pa; reinterpret_cast<uint4*>(fin)[t1] = pb; }
}
// one 8-element chunk c of the final row (same math as eb1_combine's per-thread part)
__device__ __forceinline__ void eb1_combine1(const __nv_bfloat16* out, const float* ss, const float* nw, __nv_bfloat16* fin,
                                             const int* ce, const float* cw, int nexp, int N, float eps, int c) {
  uint4 v[4]; float sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    v[i] = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N) + c); sv[i] = __ldcg(ss + ce[i]);
  }
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  const float4 a0 = nw4[2 * c], a1 = nw4[2 * c + 1];
  const float na[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const __nv_bfloat16* ya = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
    const float wr = cw[i], rr = rsqrtf(sv[i] / N + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) oa[k] += wr * eb1_bf(__bfloat162float(ya[k]) * na[k]) * rr;
  }
  uint4 pa; __nv_bfloat16* qa = reinterpret_cast<__nv_bfloat16*>(&pa);
#pragma unroll
  for (int k = 0; k < 8; ++k) qa[k] = __float2bfloat16(oa[k]);
  reinterpret_cast<uint4*>(fin)[c] = pa;
}
template <bool GATED, int KS, int CPW, int D, bool PN>
__global__ void __launch_bounds__(KS * 32, MINB * 8 / KS) eb1_gemm(
    const __nv_bfloat16* __restrict__ B,
    const int* __restrict__ ids, const float* __restrict__ wts,
    const uint4* __restrict__ A, const uint32_t* __restrict__ S, const float* __restrict__ gs,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ nw, float* __restrict__ ss, unsigned* __restrict__ ctr,
    __nv_bfloat16* __restrict__ fin,
    int N, int pdl, float eps, unsigned long long* kt,
    const __nv_bfloat16* __restrict__ pw) {
  constexpr int K = 64 * CPW * KS, chunks = 64 * CPW * KS / 64;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, q4 = lane & 3;
  const int tiles = N / 16;
  const int ROWT = GATED ? 2 * tiles : tiles;
  KT_BEGIN(kt, blockIdx.x);
  int kti = 0;
  if (GATED || !EB1_DC || EB1_NOCB) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int idv = lane < 8 ? ids[lane] : -1;
#if EB1_UQ
  const unsigned act = __reduce_or_sync(0xffffffffu, (idv >= 0 && idv < 32) ? 1u << idv : 0u);
#else
  unsigned act = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int e = __shfl_sync(0xffffffffu, idv, s);
    if (e >= 0 && e < 32) act |= 1u << e;
  }
#endif
  const int nitems = __popc(act) * tiles;
  if (EB1_NOCB && !GATED) {  // decw9d: rank rows >= nexp zeroed, so the unpooler's 8 unconditional row loads all hit L2
    const int nz = (8 - __popc(act)) * (N / 8);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nz; i += gridDim.x * blockDim.x)
      reinterpret_cast<uint4*>(out + (size_t)__popc(act) * N)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __shared__ float red[KS - 1][GATED ? 2 : 1][2][32];
  __shared__ __align__(16) uint32_t xs[K / 2];
  __shared__ int last;
  __shared__ float cw[8], cr[8];
  __shared__ int ce[8];
#if EB1_UQ
  if (!GATED && warp == 0 && lane < 8 && idv >= 0 && idv < 32) {
    const int r = __popc(act & ((1u << idv) - 1u));
    ce[r] = idv; cw[r] = wts[lane];
    if (EB1_NOCB && blockIdx.x == 0) { ss[32 + r] = wts[lane]; if (r == 0) ss[40] = (float)__popc(act); }
  }
  if (false) {
#else
  if (!GATED && warp == 0) {
#endif
    const int nexp = __popc(act);
    int e = 0; float w = 0.f;
    if (lane < nexp) {
      unsigned mm = act; for (int i = 0; i < lane; ++i) mm &= mm - 1;
      e = __ffs(mm) - 1;
    }
    const float wv = lane < 8 ? wts[lane] : 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int es = __shfl_sync(0xffffffffu, idv, s);
      const float ws = __shfl_sync(0xffffffffu, wv, s);
      if (es == e) w += ws;
    }
    if (lane < nexp) { ce[lane] = e; cw[lane] = w; }
  }
#define EB1_WARM() do {} while (0)
  EB1_WARM();
  static_assert(!PN || (GATED && KS == 8), "pre-norm: GEMM1 with 8 warps only");
  constexpr bool pn = PN;
  bool waited = (GATED && !pn) || !pdl;
  __shared__ float pnr[8];
  auto pn_idx = [&](int i) {
    const int w = (i < 4 ? 4 * threadIdx.x : 1024 + 4 * threadIdx.x) + (i & 3);
    const int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
    return ((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3);
  };
  if (pn) {
    const uint4 pwl = reinterpret_cast<const uint4*>(pw)[threadIdx.x], pwh = reinterpret_cast<const uint4*>(pw)[256 + threadIdx.x];
    const uint32_t ww[8] = {pwl.x, pwl.y, pwl.z, pwl.w, pwh.x, pwh.y, pwh.z, pwh.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) xs[pn_idx(i)] = ww[i];
  }
  int xrow = -1;
  constexpr int NB = GATED ? (EB1_BS < CPW ? EB1_BS : CPW) : 0;
  extern __shared__ __align__(128) uint8_t eb1_dyn[];
  __shared__ __align__(8) unsigned long long eb1_mb[KS];
  // per warp: W [NB][32] uint4 | U [NB][32] uint4 | SG [NB][16] u32 | SU [NB][16] u32
#define EB1_WSM (eb1_dyn + (threadIdx.x >> 5) * NB * 1152)
#define EB1_MB ((uint32_t)__cvta_generic_to_shared(&eb1_mb[threadIdx.x >> 5]))
  if (NB && lane == 0) {
    const uint32_t mb = EB1_MB;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (NB) __syncwarp();
  const int rounds = (nitems + gridDim.x - 1) / gridDim.x;
  const int G = EB1_BAL && rounds > 0 ? (nitems + rounds - 1) / rounds : gridDim.x;
  for (int item = blockIdx.x < G ? blockIdx.x : nitems; item < nitems; item += G) {
    int a_idx = item / tiles, j = item % tiles;
    unsigned m = act; for (int i = 0; i < a_idx; ++i) m &= m - 1;
    const int e = __ffs(m) - 1;
    const float scale = gs[e] * 67108864.0f;
    const uint4* Ag = A + (((size_t)e * ROWT + j) * chunks + warp * CPW) * 32 + lane;
    const uint4* Au = A + (((size_t)e * ROWT + j + tiles) * chunks + warp * CPW) * 32 + lane;
    const uint32_t* Sg = S + (((size_t)e * ROWT + j) * chunks + warp * CPW) * 16 + g;
    const uint32_t* Su = S + (((size_t)e * ROWT + j + tiles) * chunks + warp * CPW) * 16 + g;
    if (NB && lane == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(EB1_WSM), mb = EB1_MB;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(NB * 1152) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0), "l"(Ag - lane), "r"(NB * 512), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 512), "l"(Au - lane), "r"(NB * 512), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 1024), "l"(Sg - g), "r"(NB * 64), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 1088), "l"(Su - g), "r"(NB * 64), "r"(mb) : "memory");
    }
    uint4 W[D], U[D];
    uint32_t SG[D][2], SU[D][2];
#pragma unroll
    for (int c = NB; c < NB + D; ++c) if (c < CPW) {
      const int sl = (c - NB) % D;
      W[sl] = EB1_LDW(Ag + c * 32); SG[sl][0] = EB1_LDS(Sg + c * 16); SG[sl][1] = EB1_LDS(Sg + c * 16 + 8);
      if (GATED) { U[sl] = EB1_LDW(Au + c * 32); SU[sl][0] = EB1_LDS(Su + c * 16); SU[sl][1] = EB1_LDS(Su + c * 16 + 8); }
    }
#if EB1_FG
    if (!GATED) {
      if (e != xrow) {
        const unsigned* cp = ctr + 2 + e * 8 + warp;
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cp) : "memory"); } while (v < 32u);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(B + (size_t)e * K);
        for (int w = warp * CPW * 32 + lane; w < (warp + 1) * CPW * 32; w += 32) {
          int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
          xs[((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3)] = __ldcg(src + w);
        }
        __syncwarp();
        xrow = e;
        KT_MARK_IF(kt, 2 + warp, lane == 0);
      }
      waited = true;
    }
#endif
    if (!waited) { asm volatile("griddepcontrol.wait;" ::: "memory"); waited = true; KT_MARK(kt, 0); }
    const int r = GATED ? 0 : e;
    if (pn && r != xrow) {
      __syncthreads();
      const uint4 xl = reinterpret_cast<const uint4*>(B)[threadIdx.x], xh = reinterpret_cast<const uint4*>(B)[256 + threadIdx.x];
      float rr = 1.f;
      if (!(eps < 0.f)) {
        const uint32_t wv[8] = {xl.x, xl.y, xl.z, xl.w, xh.x, xh.y, xh.z, xh.w};
        float pq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j]));
          pq[j] = __fmaf_rn(f.x, f.x, __fmul_rn(f.y, f.y));
        }
        float sq = (__fadd_rn(pq[0], pq[1]) + __fadd_rn(pq[2], pq[3])) + (__fadd_rn(pq[4], pq[5]) + __fadd_rn(pq[6], pq[7]));
#pragma unroll
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) pnr[warp] = sq;
        __syncthreads();
        const float tot = ((pnr[0] + pnr[4]) + (pnr[2] + pnr[6])) + ((pnr[1] + pnr[5]) + (pnr[3] + pnr[7]));
        rr = rsqrtf(tot / 4096.f + eps);
      }
      const uint32_t xw[8] = {xl.x, xl.y, xl.z, xl.w, xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t wwi = xs[pn_idx(i)];
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
        const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wwi));
        const __nv_bfloat162 o = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(f.x, rr), h.x), __fmul_rn(__fmul_rn(f.y, rr), h.y));
        xs[pn_idx(i)] = *reinterpret_cast<const uint32_t*>(&o);
      }
      __syncthreads();
      xrow = r;
    }
    if (r != xrow) {
      __syncthreads();
      const uint32_t* src = reinterpret_cast<const uint32_t*>(B + (size_t)r * K);
      for (int w = threadIdx.x; w < K / 2; w += KS * 32) {
        int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
        xs[((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3)] = src[w];
      }
      __syncthreads();
      xrow = r;
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acu[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acu2[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4* xv = reinterpret_cast<const uint4*>(xs) + (warp * CPW * 4 + q4) * 2;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int sl = c < NB ? 0 : (c - NB) % D;
      uint4 wg, wu;
      uint32_t sg0, sg8, su0, su8;
      if (c < NB) {
        if (c == 0) {
          asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
                       :: "r"(EB1_MB), "r"(kti & 1) : "memory");
        }
        wg = reinterpret_cast<const uint4*>(EB1_WSM)[c * 32 + lane];
        wu = reinterpret_cast<const uint4*>(EB1_WSM + NB * 512)[c * 32 + lane];
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(EB1_WSM + NB * 1024);
        sg0 = ss[c * 16 + g]; sg8 = ss[c * 16 + g + 8]; su0 = ss[NB * 16 + c * 16 + g]; su8 = ss[NB * 16 + c * 16 + g + 8];
      } else {
        wg = W[sl]; wu = U[sl]; sg0 = SG[sl][0]; sg8 = SG[sl][1]; su0 = SU[sl][0]; su8 = SU[sl][1];
      }
      if (c >= NB && c + D < CPW) {
        W[sl] = EB1_LDW(Ag + (c + D) * 32); SG[sl][0] = EB1_LDS(Sg + (c + D) * 16); SG[sl][1] = EB1_LDS(Sg + (c + D) * 16 + 8);
        if (GATED) { U[sl] = EB1_LDW(Au + (c + D) * 32); SU[sl][0] = EB1_LDS(Su + (c + D) * 16); SU[sl][1] = EB1_LDS(Su + (c + D) * 16 + 8); }
      }
      const uint4 x0 = xv[c * 8], x1 = xv[c * 8 + 1];
      const uint32_t bw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      const uint32_t wgs[4] = {wg.x, wg.y, wg.z, wg.w};
      const uint32_t wus[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4];
        eb1_frag2s(wgs[s], sg0, sg8, s, a);
        eb1_mma(EB1_CH == 2 && (s & 1) ? acc2 : acc, a, bw[2 * s], bw[2 * s + 1]);
        if (GATED) {
          eb1_frag2s(wus[s], su0, su8, s, a);
          eb1_mma(EB1_CH == 2 && (s & 1) ? acu2 : acu, a, bw[2 * s], bw[2 * s + 1]);
        }
      }
    }
    if (EB1_CH == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[i] += acc2[i]; acu[i] += acu2[i]; }
    }
    constexpr bool kRed = !(EB1_NORED == 1 || (EB1_NORED == 2 && !GATED));
    if (kRed && warp > 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        red[warp - 1][0][i][lane] = acc[2 * i];
        if (GATED) red[warp - 1][GATED ? 1 : 0][i][lane] = acu[2 * i];
      }
    }
    if (kRed) __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int w = 0; w < (kRed ? KS - 1 : 0); ++w) {
          acc[2 * i] += red[w][0][i][lane];
          if (GATED) acu[2 * i] += red[w][GATED ? 1 : 0][i][lane];
        }
      float s2 = 0.f;
      if (q4 == 0) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          int row = j * 16 + g + (i >> 1) * 8;
          if (GATED) {
            float gv = eb1_bf(acc[i] * scale), uv = eb1_bf(acu[i] * scale);
            out[(size_t)e * N + row] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
          } else {
            __nv_bfloat16 yb = __float2bfloat16(acc[i] * scale);
            out[(size_t)(EB1_NOCB ? __popc(act & ((1u << e) - 1u)) : e) * N + row] = yb;  // NOCB: rows by rank
            float yy = eb1_bf(__bfloat162float(yb) * nw[row]);
            s2 += yy * yy;
          }
        }
      }
      if (!GATED) {
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
        if (lane == 0) atomicAdd(ss + (EB1_NOCB ? __popc(act & ((1u << e) - 1u)) : e), s2);
      }
    }
    if (kRed) __syncthreads();
#if EB1_FG
    if (GATED && threadIdx.x == 0) {
      static_assert(!EB1_FG || EB1_NORED == 0, "EB1_FG needs the reduce barrier");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr + 2 + e * 8 + j / 32) : "memory");
    }
#endif
    ++kti; KT_MARK_IF(kt, kti < 7 ? kti : 7, threadIdx.x == 0);
  }
  if (GATED) { KT_END(kt); return; }
  if (EB1_NOCB) { KT_END(kt); return; }  // decw9d: the unpooler (sfc_k) combines
  if (!waited && !EB1_FG) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) {
#if EB1_TAILX && EB1_DC
    if (__popc(act) <= 4 && N / 8 == 2 * (int)blockDim.x) {
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr) : "memory");
    } else
#endif
    {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr) : "memory");
    last = old == gridDim.x - 1;
    }
  }
  __syncthreads();
#if EB1_DC
  if (__popc(act) <= 4 && N / 8 == 2 * (int)blockDim.x) {
    if (threadIdx.x == 0) {
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); if (v < gridDim.x) __nanosleep(32); } while (v < gridDim.x);
    }
    __syncthreads();
    KT_MARK(kt, 10);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    for (int c = blockIdx.x + threadIdx.x * gridDim.x; c < N / 8; c += gridDim.x * blockDim.x)
      eb1_combine1(out, ss, nw, fin, ce, cw, __popc(act), N, eps, c);
#if !EB1_TAILX
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned old;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr + 1) : "memory");
      if (old == gridDim.x - 1) { for (int i = 0; i < 32; ++i) ss[i] = 0.f; ctr[0] = 0u; ctr[1] = 0u; }
    }
#if EB1_FG
    if (threadIdx.x == 0) for (int i = blockIdx.x; i < 256; i += gridDim.x) ctr[2 + i] = 0u;
#endif
#endif
    KT_END(kt);
    return;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (!last) { KT_END(kt); return; }
  KT_MARK(kt, 8);
  const int nexp = __popc(act);
  if (nexp <= 4 && N / 8 == 2 * (int)blockDim.x) {
    eb1_combine(out, ss, nw, fin, ce, cw, nexp, N, eps, true);
    __syncthreads();
    if (threadIdx.x < 32) ss[threadIdx.x] = 0.f;
    if (EB1_FG) for (int i = threadIdx.x; i < 256; i += blockDim.x) ctr[2 + i] = 0u;
    if (threadIdx.x == 0) *ctr = 0u;
    KT_END(kt);
    return;
  }
  if (warp == 0 && lane < nexp) {
    unsigned mm = act; for (int i = 0; i < lane; ++i) mm &= mm - 1;
    int e = __ffs(mm) - 1;
    float w = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) if (ids[s] == e) w += wts[s];
    ce[lane] = e; cw[lane] = w; cr[lane] = rsqrtf(__ldcg(ss + e) / N + eps);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < N / 8; t += blockDim.x) {
    uint4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < nexp) v[i] = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N) + t);
    const float4 n0 = reinterpret_cast<const float4*>(nw)[2 * t], n1 = reinterpret_cast<const float4*>(nw)[2 * t + 1];
    const float nn[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < nexp) {
      const __nv_bfloat16* yv = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
      const float wr = cw[i], rr = cr[i];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] += wr * eb1_bf(__bfloat162float(yv[k]) * nn[k]) * rr;
    }
    uint4 pk;
    __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(&pk);
#pragma unroll
    for (int k = 0; k < 8; ++k) pb[k] = __float2bfloat16(o[k]);
    reinterpret_cast<uint4*>(fin)[t] = pk;
  }
  __syncthreads();
  if (threadIdx.x < 32) ss[threadIdx.x] = 0.f;
  if (EB1_FG) for (int i = threadIdx.x; i < 256; i += blockDim.x) ctr[2 + i] = 0u;
  if (threadIdx.x == 0) *ctr = 0u;
  KT_END(kt);
}
template <bool GATED, int KS, int D, bool PN>
void eb1_run(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, torch::Tensor S, torch::Tensor gs,
            torch::Tensor out, torch::Tensor nw, torch::Tensor ss, torch::Tensor ctr, torch::Tensor fin,
            int N, int grid, int pdl, float eps, unsigned long long* kt, const __nv_bfloat16* pw) {
  cudaLaunchConfig_t cfg = {};
  const int dyn = GATED ? (EB1_BS < 64 / KS ? EB1_BS : 64 / KS) * 1152 * KS : 0;
  static bool attr_set = false;
  if (dyn && !attr_set) {
    cudaFuncSetAttribute(eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
    cudaFuncSetAttribute(eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_set = true;
  }
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(KS * 32); cfg.dynamicSmemBytes = dyn;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = ((!GATED || pw) && pdl) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, (const __nv_bfloat16*)B.data_ptr(), ids.data_ptr<int>(),
      wts.data_ptr<float>(), (const uint4*)A.data_ptr(), (const uint32_t*)S.data_ptr(), gs.data_ptr<float>(),
      (__nv_bfloat16*)out.data_ptr(), nw.data_ptr<float>(), ss.data_ptr<float>(), (unsigned*)ctr.data_ptr<int>(),
      (__nv_bfloat16*)fin.data_ptr(), N, pdl, eps, kt, pw);
}
void eb1_launch(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, torch::Tensor S, torch::Tensor gs,
               torch::Tensor out, torch::Tensor nw, torch::Tensor ss, torch::Tensor ctr, torch::Tensor fin,
               int64_t N, int64_t K, bool gated, int64_t grid, int64_t ks, int64_t d, int64_t pdl, double eps,
               torch::Tensor kt, int64_t kt_off, torch::Tensor pw) {
  const __nv_bfloat16* pwp = pw.numel() ? (const __nv_bfloat16*)pw.data_ptr() : nullptr;
  unsigned long long* ktp = kt.numel() ? (unsigned long long*)kt.data_ptr<int64_t>() + 16 * kt_off : nullptr;
  TORCH_CHECK(K == 4096 && N % 16 == 0, "t4: K = 4096");
#define R(G, KS, DD) eb1_run<G, KS, DD, false>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp)
#define RD(G, KS) do { if (d == 1) R(G, KS, 1); else if (d == 4) R(G, KS, 4); else if (d == 3 && KS == 8) R(G, 8, 3); else R(G, KS, 2); } while (0)
  if (gated && pwp) { TORCH_CHECK(ks == 8, "pre-norm: ks1 = 8");
    if (d == 1) eb1_run<true, 8, 1, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp);
    else if (d == 4) eb1_run<true, 8, 4, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp);
    else eb1_run<true, 8, 2, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp); }
  else if (gated) { if (ks == 16) RD(true, 16); else if (ks == 4) RD(true, 4); else RD(true, 8); }
  else       { if (ks == 16) RD(false, 16); else if (ks == 4) RD(false, 4); else RD(false, 8); }
#undef RD
#undef R
}"""
_EB1_MOD = None
_EB1_KT = os.environ.get("EB1_KTRACE") == "1"
_EB1_NOKT = None
_EB1_FLAGS = os.environ.get("EB1_FLAGS", "").replace(",", " ").split()
_EB1_D = tuple(int(v) for v in os.environ["EB1_D"].split(",")) if os.environ.get("EB1_D") else None
_EB1_V3 = int(os.environ.get("EB1_V3", "1"))
_V5_POS = [((15, 8, 7, 6), (31, 24, 23, 22)), ((12, 5, 4, 3), (28, 21, 20, 19)), ((9, 2, 1, 0), (25, 18, 17, 16)),
           ((29, 27, 26, 30), (13, 11, 10, 14))]
_V5B_POS = [((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)), ((2, 27, 26, 25), (18, 11, 10, 9)),
            ((3, 1, 0, 4), (19, 17, 16, 20))]
_EB1_IMAD = int(os.environ.get("EB1_IMAD", "0"))
_EB1_V5 = int(os.environ.get("EB1_V5", "0"))
_EB1_MINB = int(os.environ.get("EB1_MINB", "4"))
def _eb1_ext():
    global _EB1_MOD
    if _EB1_MOD is None:
        _EB1_MOD = load_inline(
            "okc_expert_bs1_v4" + ("_v5" if _EB1_V5 else "") + f"_m{_EB1_MINB}" + ("_kt" if _EB1_KT else "") + ("_v3" if _EB1_V3 else "") + ("_gf" if _EB1_IMAD else "") + "".join("_" + f.strip("-D").replace("=", "") for f in _EB1_FLAGS),
            cpp_sources="void eb1_launch(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, "
                        "torch::Tensor S, torch::Tensor gs, torch::Tensor out, torch::Tensor nw, torch::Tensor ss, "
                        "torch::Tensor ctr, torch::Tensor fin, int64_t N, int64_t K, bool gated, int64_t grid, "
                        "int64_t ks, int64_t d, int64_t pdl, double eps, torch::Tensor kt, int64_t kt_off, torch::Tensor pw);",
            cuda_sources=KTRACE_CUDA + _EB1_CUDA, functions=["eb1_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DMINB={_EB1_MINB}", f"-DEB1_V3={_EB1_V3}", f"-DEB1_V5={_EB1_V5}", f"-DEB1_IMAD={_EB1_IMAD}"] + (["-DKTRACE"] if _EB1_KT else []) + _EB1_FLAGS,
            verbose=False)
    return _EB1_MOD
_EB1_NOPW = {}
def _EB1_NOKT_PW(x):
    t = _EB1_NOPW.get(x.device)
    if t is None:
        t = _EB1_NOPW[x.device] = torch.empty(0, dtype=torch.bfloat16, device=x.device)
    return t
def expert_bs1_supported(st):
    return st.get("E") == 32 and st.get("I") == 4096 and st.get("H") == 4096 and (st.get("layout") == 2 or (st.get("layout") == 3 and _EB1_V3 and not _EB1_V5) or (st.get("layout") == 5 and _EB1_V5) or (st.get("layout") == 6 and _EB1_IMAD))
def expert_bs1_prepare(st):
    dev = st["A13"].device
    st["bs1"] = {"ss": torch.zeros(48, dtype=torch.float32, device=dev), "ctr": torch.zeros(2 + 256, dtype=torch.int32, device=dev)}
    assert not _EB1_IMAD or st["layout"] == 6, "EB1_IMAD: v3 / v5 states only"
    _eb1_ext()
def expert_bs1(x, local_ids, weights, st, eps=1e-8, ks1=8, ks2=8, d1=2, d2=2, kt=None, pre_w=None, pre_eps=None, **_unused):
    assert x.shape[0] == 1 and expert_bs1_supported(st)
    I, H = st["I"], st["H"]
    s = st["bs1"]
    ext = _eb1_ext()
    if _EB1_D: d1, d2 = _EB1_D
    assert ks2 == 8 or "-DEB1_FG=1" not in _EB1_FLAGS, "EB1_FG: GEMM2 warps own 512-K slices (ks2 = 8)"
    g1, g2 = 132 * _EB1_MINB * 8 // ks1, 132 * _EB1_MINB * 8 // ks2
    inter = torch.empty((32, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((32, H), dtype=torch.bfloat16, device=x.device)
    out = torch.empty_like(x)
    global _EB1_NOKT
    if kt is None:
        if _EB1_NOKT is None or _EB1_NOKT.device != x.device:
            _EB1_NOKT = torch.empty(0, dtype=torch.int64, device=x.device)
        kt = _EB1_NOKT
    A13, A2 = (st["A13v3"], st["A2v3"]) if (_EB1_V3 and st["layout"] == 2) else (st["A13"], st["A2"])
    pn = pre_w is not None
    assert not pn or (pre_eps is not None and pre_w.dtype == torch.bfloat16 and pre_w.numel() == H and ks1 == 8)
    ext.eb1_launch(x, local_ids, weights, A13, st["S13"], st["gs13"], inter, st["norm_w32"], s["ss"], s["ctr"], out,
                   I, H, True, g1, ks1, d1, 1, pre_eps if pn else eps, kt, 0, pre_w if pn else _EB1_NOKT_PW(x))
    ext.eb1_launch(inter, local_ids, weights, A2, st["S2"], st["gs2"], y, st["norm_w32"], s["ss"], s["ctr"], out,
                   H, I, False, g2, ks2, d2, 1, eps, kt, g1, _EB1_NOKT_PW(x))
    if "-DEB1_NOCB=1" in _EB1_FLAGS:
        s["nocb"] = (y, local_ids, weights, eps, st["norm_w32"])
    return out
if __name__ == "__main__" and __file__.endswith("expert_bs1.py"):
    pass
def _et_ext():
    global _ET_MOD
_ET_V2_POS = [(15, 8, 7, 6), (12, 5, 4, 3), (14, 2, 1, 0), (13, 11, 10, 9)]
_ET_V3 = int(os.environ.get("ET_V3", "1"))
_ET_V3_POS = [(15, 8, 7, 6), (13, 14, 5, 4), (9, 2, 1, 0), (3, 28, 27, 26)]
_ET_EAGER = 1
_ET_POS = _V5_POS if _EB1_V5 else _ET_V3_POS if _ET_V3 else _ET_V2_POS
_ET_LAYOUT = 5 if _EB1_V5 else 3 if _ET_V3 else 2
def _et_lane_index(device):
    ri, ki = [], []
    for l in range(32):
        g, q = l // 4, l % 4
        ri.append([g, g, g + 8, g + 8, g, g, g + 8, g + 8])
        ki.append([2 * q, 2 * q + 1, 2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9, 2 * q + 8, 2 * q + 9])
    return torch.tensor(ri, device=device), torch.tensor(ki, device=device)
def _et_pack_weights(w, pos=None):
    pos = pos or _ET_POS
    E, R, K2 = w.shape
    K = 2 * K2
    ri, ki = _et_lane_index(w.device)
    out = torch.empty((E, R // 16, K // 64, 32, 4), dtype=torch.int32, device=w.device)
    for e in range(E):
        p = w[e]
        codes = torch.stack((p & 15, p >> 4), dim=-1).reshape(R // 16, 16, K // 64, 4, 16).permute(0, 2, 3, 1, 4)
        v = codes[:, :, :, ri, ki].to(torch.int64)
        word = torch.zeros(v.shape[:-1], dtype=torch.int64, device=w.device)
        for el in range(8):
            r, half = el // 2, (el % 2) * 16
            c = v[..., el]
            pr = pos[r][el % 2] if isinstance(pos[r][0], tuple) else tuple((x + half) % 32 for x in pos[r])
            for b, ps in zip((3, 2, 1, 0), pr):
                word |= ((c >> b) & 1) << ps
        word = word - (word >= 2 ** 31).to(torch.int64) * 2 ** 32
        out[e] = word.to(torch.int32).permute(0, 1, 3, 2)
    return out
def _et_pack_scales(sf):
    E, R, KG = sf.shape
    return sf.view(torch.uint8).reshape(E, R // 16, 16, KG // 4, 4).permute(0, 1, 3, 2, 4).contiguous()
def expert_tiny_supported(w13_sf, w2_sf):
    for sf in (w13_sf, w2_sf):
        b = sf.view(torch.uint8)
        if not (bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())):
            pass
    return True
def expert_tiny_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    st = {"E": w13.shape[0], "I": w13.shape[1] // 2, "H": w2.shape[1], "layout": _ET_LAYOUT,
          "A13": _et_pack_weights(w13), "S13": _et_pack_scales(w13_sf), "gs13": w13_gs.float().contiguous(),
          "A2": _et_pack_weights(w2), "S2": _et_pack_scales(w2_sf), "gs2": w2_gs.float().contiguous(),
          "norm_w32": post_norm_w.float() + 1.0}
    if "expert_bs1_prepare" in globals() and expert_bs1_supported(st):
        expert_bs1_prepare(st)
    return st
def expert_tiny(x, local_ids, weights, st, grid=792, tn=None, ks=None, eps=1e-8, **_unused):
    pass
if __name__ == "__main__" and __file__.endswith("expert_tiny.py"):
    pass
import torch
from torch.utils.cpp_extension import load_inline
def _eg_ext():
    global _eg_mod
import torch
from torch.utils.cpp_extension import load_inline
def _ws_ext():
    global _ws_mod
import torch
from torch.utils.cpp_extension import load_inline
def _pg_ext():
    global _pg_mod
def pdl_gemv_pack(w, n_f32=0):
    N, K = w.shape
    assert N % 16 == 0 and K % 128 == 0
    f = w.contiguous().view(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).contiguous()
    return {"w": f.view(-1), "N": N, "K": K, "NB": N - n_f32,
            "ws": torch.empty(4 * 32 * N, dtype=torch.float32, device=w.device),
            "cnt": torch.zeros(N // 16, dtype=torch.int32, device=w.device),
            "ticket": torch.zeros(1, dtype=torch.int32, device=w.device),
            "none": torch.empty(0, dtype=torch.float32, device=w.device)}
import os
import torch
from torch.utils.cpp_extension import load_inline
if "KTRACE_CUDA" not in globals():
    pass
def _ews_wgmma_asm(n, sd=False):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    a = ", ".join(f"%{nacc + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n"'
            f' : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"({"sd" if sd else 1}));')
EWS_MODES = [(1, 1, 1), (4, 4, 2), (4, 4, 2, 1), (4, 4, 2, 2)]
def _ews_modes_src():
    out = []
    for i, md in enumerate(EWS_MODES):
        b32, b64, b128 = md[:3]
        fine = md[3] if len(md) > 3 else 0
        out.append(f"if (mode == {i}) {{ if (gated) go(ewv_gemm<true, 2, {b32}, {b64}, {b128}, {fine}>); "
                   f"else go(ewv_gemm<false, 2, {b32}, {b64}, {b128}, {fine}>); return; }}")
    return "\n  ".join(out) + '\n  TORCH_CHECK(false, "expert_ws: bad mode");'
def _ews_split_arg():
    global _EWS_SMS
def _ews_ext(routes=None):
    global _EWS_MOD, _EWS_MOD_ONE
def _ews_scales(sf):
    E, R, KG = sf.shape
    s = (sf.view(torch.float8_e4m3fn).float() * 2.0 ** 100).to(torch.bfloat16)
    return s.reshape(E, R // 16, 16, KG // 4, 4).permute(0, 1, 3, 2, 4).contiguous()
def expert_ws(x, local_ids, st, top_k=8, align_experts=256, mode=None, trace=None, order=None, pdl=None):
    pass
import os
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
_EWG_CUDA = r"""#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEV void tie(uint32_t* a) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])); }
DEV void keep(const uint32_t* a) { asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])); }
template <int NA> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV void mbar_init(uint32_t bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(n)); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive_if(uint32_t bar, bool c) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
               :: "r"(bar), "r"((uint32_t)c) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEV void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint4 ldg_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEV uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
DEV uint32_t hm(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV void frag(uint32_t q, __nv_bfloat162 sg, __nv_bfloat162 sg8, uint32_t* a, uint32_t kmh = 67108864u) {
  if (EWG_DRY == 3) { a[0] = q; a[1] = q >> 1; a[2] = q >> 2; a[3] = q >> 3; return; }
  if (EWGIMAD) {
    const uint32_t r = __funnelshift_l(q, q, 6);
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm((r << 6) & 0x81C081C0u, sg8);
    a[2] = hm((r ^ (q << 2)) & 0x81C081C0u, sg);
    a[3] = hm((r ^ (r << 2)) & 0x81C081C0u, sg8);
    return;
  }
  if (EWG_V5 == 2) {
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm(__funnelshift_l(q, q, 10) & 0x81C081C0u, sg8);
    a[2] = hm(__funnelshift_l(q, q, 13) & 0x81C081C0u, sg);
    a[3] = hm(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, sg8);
    return;
  }
  if (EWG_V5) {
    const uint32_t x6 = __funnelshift_l(q, q, 6);
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm((q << 3) & 0x81C081C0u, sg8);
    a[2] = hm(x6 & 0x81C081C0u, sg);
    a[3] = hm(((x6 & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, sg8);
    return;
  }
  if (EWG_V3) {
    uint32_t r6;
    if (EWG_V3 >= 2) asm("mul.hi.u32 %0, %1, %2;" : "=r"(r6) : "r"(q), "r"(kmh)); else r6 = q >> 6;
    const uint32_t t2 = q << 2, t6 = q << 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = hm(t6 & 0x81C081C0u, sg);
    a[3] = hm(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = hm(q & 0x81C081C0u, sg);
  a[1] = hm((q << 3) & 0x81C081C0u, sg8);
  a[2] = hm(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = hm(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
DEV void wgmma64(float* d, const uint32_t* a, uint64_t desc) { WGMMA64 }
DEV void wgmma48(float* d, const uint32_t* a, uint64_t desc) { WGMMA48 }
DEV void wgmma32(float* d, const uint32_t* a, uint64_t desc) { WGMMA32 }
DEV void wgmma16(float* d, const uint32_t* a, uint64_t desc) { WGMMA16 }
DEV void wgmma8(float* d, const uint32_t* a, uint64_t desc) { WGMMA8 }
#if EWG_WA
DEV void wgmma56(float* d, const uint32_t* a, uint64_t desc) { WGMMA56 }
DEV void wgmma40(float* d, const uint32_t* a, uint64_t desc) { WGMMA40 }
DEV void wgmma24(float* d, const uint32_t* a, uint64_t desc) { WGMMA24 }
#endif
template <int NN> DEV void wgmma(float* d, const uint32_t* a, uint64_t desc) {
#if EWG_WA
  if (NN == 64) wgmma64(d, a, desc); else if (NN == 56) wgmma56(d, a, desc); else if (NN == 48) wgmma48(d, a, desc);
  else if (NN == 40) wgmma40(d, a, desc); else if (NN == 24) wgmma24(d, a, desc);
#else
  if (NN == 64) wgmma64(d, a, desc); else if (NN == 48) wgmma48(d, a, desc);
#endif
  else if (NN == 32) wgmma32(d, a, desc); else if (NN == 16) wgmma16(d, a, desc); else wgmma8(d, a, desc);
}
DEV uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV uint32_t s8(uint32_t w, uint32_t sel, uint32_t k16 = 16u) {
  uint32_t p;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  if (EWG_V3 >= 3) {
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, 1845521920;" : "=r"(r) : "r"(p), "r"(k16));
    return r;
  }
  return p * 16u + 0x6E006E00u;
}
DEV uint2 s8pair(uint32_t w, uint32_t k16 = 16u) { return make_uint2(s8(w, 0x4140, k16), s8(w, 0x4342, k16)); }
DEV uint2 s8r(uint32_t w, uint32_t m) {  // m = 0x0FF00FF0 in a register (opaque): one LOP3 (w & m) | imm, not two
  // EWG_SC6: m = 0x03F003F0, byte bits 6-7 (01) in the bias
  constexpr uint32_t B = EWG_SC6 ? 0x74007400u : 0x70007000u;
  return make_uint2((w & m) | B, (__funnelshift_r(w, w, 8) & m) | B);
}
// EWG_SC6 (decw5; lead keell0renz/muse-open-kernel-challenge@3435290, Apache-2.0): 6-bit scale fields, stage pairs: odd
DEV uint32_t word(uint4 w, int k) { return k == 0 ? w.x : k == 1 ? w.y : k == 2 ? w.z : w.w; }
DEV __nv_bfloat162 dup(uint2 s, int k) {
  uint32_t x = k < 2 ? s.x : s.y;
  __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&x);
  return (k & 1) ? __high2bfloat162(b) : __low2bfloat162(b);
}
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template <int OFF> DEV void cp16o(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1+%3], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n), "n"(OFF) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
DEV uint64_t evf_pol() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEV void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t hp) {
#if EWG_EVF
  const uint64_t pol = EWG_HP ? hp : evf_pol();
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
DEV uint32_t opaque(uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }
DEV uint32_t opq(uint32_t x) {
  uint32_t ds;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(ds));
  return x + (ds >> 31);
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
#ifdef EWG_TRACE
__device__ unsigned long long ewg_tr[2][8192][14];
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TR(i, v) ewg_tr[a.gated][a.tri][i] = (v)
// [1] producer last-stage issue, [2] consumer first stage ready, [3] consumer end (after the epilogue), [4] cta | j << 16,
__device__ unsigned long long ewg_it[8192][8];
__device__ unsigned long long ewg_st[8192][3][8];
#else
#define TR(i, v)
#endif
#if EWG_RPROBE
__device__ float ewg_rp[1024 * 4096];
#endif
constexpr int BT = 64;
constexpr int GW = 4096;
#if EWG_S8 || EWG_SD
constexpr int GS = 512;
#else
constexpr int GS = 1024;
#endif
constexpr int GSM = EWG_SD ? 0 : GS;
constexpr int GRB = GW + GS - EWG_ORB;
template <int WG> DEV void sc6_odd(uint32_t dst, const uint8_t* w, uint32_t bar, uint64_t hp) {
  mbar_expect(bar, WG * (GW + GS / 2));
  bulk(dst, w, GW + GS / 2, bar, hp);
  if (WG == 2) bulk(dst + GRB, w + GRB, GW + GS / 2, bar, hp);
}
template <int V> struct Cfg {
  static constexpr int PIPE = V == 2 ? EWG_PIPE_W : V ? EWG_PIPE_S : EWG_PIPE;
  static constexpr int CTAS = V == 2 ? EWG_CTAS_W : V ? EWG_CTAS_S : EWG_CTAS;
  static constexpr int PREG = V == 2 ? EWG_PREG_W : V ? EWG_PREG_S : EWG_PREG;
  static constexpr int CREG = V == 2 ? EWG_CREG_W : V ? EWG_CREG_S : EWG_CREG;
  static constexpr int WG = V == 2 ? 1 : 2;
  static constexpr bool WIDE = V != 1;
};
template <int NN, int V> struct Geo {
  static constexpr int PIPE = Cfg<V>::PIPE;
  static constexpr int XH = (NN < 16 ? NN : (NN + 15) / 16 * 16) * 128;
  static constexpr int XS = 2 * XH;
  static constexpr int WG = Cfg<V>::WG;
  static constexpr int STAGE = (XS + WG * GW + WG * GSM + 1023) / 1024 * 1024;
  static constexpr int S0 = PIPE / STAGE;
  static constexpr int S1 = S0 > 12 ? 12 : S0;
  static constexpr int STAGES = ((EWG_SU == 2 && S1 >= 7) || EWG_SC6) && (S1 & 1) ? S1 - 1 : S1;  // EWG_SC6: stage pairs
};
struct Args {
  const __nv_bfloat16* X; const int* tok; const uint8_t* W0; const uint8_t* W1; const uint8_t* S0; const uint8_t* S1;
  int slot0, NK, K, gated;
  int* done;
  int tile, need;
  int tri;
  const uint8_t* wbase; const CUtensorMap* wmap;
  int pdlw;
#if EWG_SSQ
  float* ssq; const float* ssq_nw;
#endif
  int ew;
  int ts_sk, ts_slot;
};
#if EWG_TS
// into ewg_ts_ws[gated][slot]; the last arriver (counter) reads the sum back, zeroes the slot and runs the normal epilogue.
__device__ float ewg_ts_ws[2][EWG_TS_SL][32 * 128];
__device__ int ewg_ts_cnt[2][EWG_TS_SL];
#endif
#if EWG_SSQ
#define SSQ_P , float* __restrict__ ssq, const float* __restrict__ ssq_nw
#define SSQ_A , ssq, ssq_nw
#else
#define SSQ_P
#define SSQ_A
#endif
template <int NN, int V, int PWN = 4, int RN = 0, bool EWB = false>
DEV void producer(const Args& a, uint32_t sbase, uint32_t full0, uint32_t empty0, int p, int nvalid, int gc0 = 0,
                  int* claim = nullptr, int* claim_out = nullptr, unsigned long long* its = nullptr, int prei = 0) {
  using G = Geo<(RN ? RN : NN), V>;
  static_assert(PWN == 4 || NN <= 16, "EWG_PW: N <= 16 tiles only");
  constexpr int RP = NN < 16 ? 1 : (NN + 15) / 16;
  const int ch = p & 7, r0 = p >> 3;
  const __nv_bfloat16* src[RP];
  uint32_t n[RP];
#pragma unroll
  for (int i = 0; i < RP; ++i) {
    const int r = r0 + 16 * i;
    const bool ok = r < nvalid && r < NN;
    const int row = ok ? (a.gated ? a.tok[a.slot0 + r] : a.slot0 + r) : 0;
    src[i] = a.X + (size_t)row * a.K + ch * 8;
    n[i] = ok ? 16 : 0;
  }
  const uint32_t swz = ((ch ^ (r0 & 7)) << 4) + r0 * 128;
  constexpr int VP = 4 / PWN;
  const __nv_bfloat16* vsrc[VP > 1 ? VP : 1];
  uint32_t vn[VP > 1 ? VP : 1], vswz[VP > 1 ? VP : 1];
  if constexpr (VP > 1) {
#pragma unroll
    for (int j = 0; j < VP; ++j) {
      const int q = p + 32 * PWN * j, qch = q & 7, qr = q >> 3;
      const bool ok = qr < nvalid && qr < NN;
      const int row = ok ? (a.gated ? a.tok[a.slot0 + qr] : a.slot0 + qr) : 0;
      vsrc[j] = a.X + (size_t)row * a.K + qch * 8;
      vn[j] = ok ? 16 : 0;
      vswz[j] = ((qch ^ (qr & 7)) << 4) + qr * 128;
    }
  }
  const uint8_t *w0 = a.W0, *w1 = a.W1, *s0 = a.S0, *s1 = a.S1;
  const uint64_t hp = (EWG_HP && EWG_EVF) ? evf_pol() : 0;
  const bool early = (((a.done && EWG_PDLPF) || a.pdlw == 2) && !a.gated) || (EWG_W1R && a.gated && gc0 == 0 && prei == 0)
                     || (EWG_W1R >= 2 && !a.gated && !a.done && gc0 == 0 && prei == 0);
  const int pre = early ? min(EWG_PDLPRE > 0 ? EWG_PDLPRE : G::STAGES, a.NK) : prei;
  for (int c = 0; c < (early ? pre : 0); ++c) {
    if (p == 0 && EWG_SC6 && (c & 1)) {
      sc6_odd<G::WG>(sbase + c * G::STAGE + G::XS, w0, full0 + 8 * c, hp);
    } else if (p == 0 && EWG_PACK) {
      const uint32_t br = full0 + 8 * c, bb = sbase + c * G::STAGE;
      mbar_expect(br, G::WG * GRB);
      bulk(bb + G::XS, w0, G::WG * GRB, br, hp);
    } else if (p == 0) {
      const uint32_t br = full0 + 8 * c, bb = sbase + c * G::STAGE;
      mbar_expect(br, G::WG * (GW + GSM));
      bulk(bb + G::XS, w0, GW, br, hp);
      if (G::WG == 2) bulk(bb + G::XS + GW, w1, GW, br, hp);
      if (!EWG_SD) bulk(bb + G::XS + G::WG * GW, s0, GS, br, hp);
      if (!EWG_SD && G::WG == 2) bulk(bb + G::XS + 2 * GW + GS, s1, GS, br, hp);
    }
    if (EWG_PACK) w0 += 2 * GRB; else { w0 += GW; w1 += GW; s0 += GS; s1 += GS; }
  }
  if (!early && EWG_PACK) w0 += prei * 2 * GRB;
  if (!a.gated && a.pdlw) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (a.done && !a.gated) {
    if (p == 0) {
      while (ld_acquire(a.done + a.tile) < a.need) __nanosleep(64);
      if (atomicAdd(a.done + 65536 + a.tile, 1) == (int)gridDim.x - 1) { a.done[a.tile] = 0; a.done[65536 + a.tile] = 0; }
    }
    asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWN) : "memory");
  }
#ifndef EWG_TRACE
  if constexpr (EWG_PL && EWG_SU && EWG_EVF && (PWN == 1 || EWG_PL >= 2) && EWG_PACK && !EWG_TMA && EWG_DRY == 0 && EWG_PRS_WF != 5) {
    constexpr int U = G::STAGES % 4 == 0 ? 4 : G::STAGES % 2 == 0 ? 2 : 1;
    if ((pre == 0 || (EWB && !early && gc0 == 0 && pre % U == 0 && pre <= G::STAGES)) && (EWG_PL != 3 || !claim)) {
#if EWG_EAW
      if constexpr (EWB) for (int c = 0; c < pre; ++c) {
        const uint32_t bq = sbase + c * G::STAGE, fq = full0 + 8 * c;
        if constexpr (VP > 1) {
#pragma unroll
          for (int j = 0; j < VP; ++j)
            if (32 * PWN * j < 8 * NN) { cp16(bq + vswz[j], vsrc[j], vn[j]); cp16(bq + G::XH + vswz[j], vsrc[j] + 64, vn[j]); vsrc[j] += 128; }
        } else if (NN >= 16 || r0 < NN) {
#pragma unroll
          for (int i = 0; i < RP; ++i) { cp16(bq + swz + i * 16 * 128, src[i], n[i]); cp16(bq + G::XH + swz + i * 16 * 128, src[i] + 64, n[i]); src[i] += 128; }
        }
        cp_arrive(fq);
      }
#endif
      constexpr uint32_t REC = G::WG * GRB, RST = 2 * GRB;
      const uint64_t pol = evf_pol();
      int st0 = (gc0 + pre) % G::STAGES;
      uint32_t ph = ((gc0 + pre) / G::STAGES) & 1, bb = sbase + st0 * G::STAGE, fb = full0 + 8 * st0;
      const uint32_t blast = sbase + (G::STAGES - U) * G::STAGE;
      const int tgt = claim ? (a.NK > EWG_PRS_CL ? a.NK - EWG_PRS_CL : 0) : -1;
      const uint8_t* w = w0;
#pragma unroll 1
      for (int c0 = pre; c0 < a.NK; c0 += U) {
        auto stage = [&](auto uc) {
          constexpr int u = decltype(uc)::value;
          const uint32_t fbu = fb + 8 * u, bu = bb + u * G::STAGE;
          mbar_wait(fbu + 8 * 12, ph ^ 1);
          if (claim && p == 0 && c0 + u == tgt) *claim_out = atomicAdd(claim, 1);
          if (PWN == 1 || p < 32)
          asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n"
                       " @P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %2;\n"
                       " @P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%1], [%3], %2, [%0], %4;\n}\n"
                       :: "r"(fbu), "r"(bu + G::XS), "n"(REC), "l"(w + u * RST), "l"(pol) : "memory");
          if constexpr (VP > 1) {
#pragma unroll
            for (int j = 0; j < VP; ++j)
              if (32 * PWN * j < 8 * NN) {
                cp16o<256 * u>(bu + vswz[j], vsrc[j], vn[j]);
                cp16o<256 * u + 128>(bu + G::XH + vswz[j], vsrc[j], vn[j]);
              }
          } else if (NN >= 16 || r0 < NN) {
#pragma unroll
            for (int i = 0; i < RP; ++i) {
              cp16o<256 * u>(bu + swz + i * 16 * 128, src[i], n[i]);
              cp16o<256 * u + 128>(bu + G::XH + swz + i * 16 * 128, src[i], n[i]);
            }
          }
          cp_arrive(fbu);
        };
        stage(std::integral_constant<int, 0>{});
        if constexpr (U > 1) stage(std::integral_constant<int, 1>{});
        if constexpr (U > 2) { stage(std::integral_constant<int, 2>{}); stage(std::integral_constant<int, 3>{}); }
        w += U * RST;
        auto adv = [](const __nv_bfloat16*& r) {
          uint64_t q = (uint64_t)r;
          asm("add.s64 %0, %0, %1;" : "+l"(q) : "n"(U * 256));
          r = (const __nv_bfloat16*)q;
        };
        if constexpr (VP > 1) {
#pragma unroll
          for (int j = 0; j < VP; ++j) if (32 * PWN * j < 8 * NN) adv(vsrc[j]);
        } else {
#pragma unroll
          for (int i = 0; i < RP; ++i) adv(src[i]);
        }
        const bool wr = bb == blast;
        bb = wr ? sbase : bb + U * G::STAGE; fb = wr ? full0 : fb + 8 * U; ph ^= (uint32_t)wr;
      }
      return;
    }
  }
#endif
  int st = gc0 % G::STAGES;
  uint32_t ph = (gc0 / G::STAGES) & 1, b = sbase + st * G::STAGE, bar = full0 + 8 * st;
  for (int c = 0; c < a.NK; ++c) {
#ifdef EWG_TRACE
    const unsigned long long k_pre = gtime();
    if (gc0 + c >= G::STAGES) { const unsigned long long k0 = clock64(); mbar_wait(empty0 + 8 * st, ph ^ 1); if (p == 0 && !its) TR(9, ewg_tr[a.gated][a.tri][9] + (clock64() - k0)); }
#else
    if (EWG_PE || gc0 + c >= G::STAGES) mbar_wait(empty0 + 8 * st, ph ^ 1);
#endif
#ifdef EWG_TRACE
    if (its && p == 0 && (c == 0 || c == a.NK - 1)) its[c == 0 ? 0 : 1] = gtime();
    if (its && p == 0 && c < 8) { unsigned long long* sts = (unsigned long long*)ewg_st[its - &ewg_it[0][0] >= 0 ? (its - &ewg_it[0][0]) / 8 : 0]; sts[8 + c] = gtime(); sts[c] = k_pre; }
#endif
    if (claim && p == 0 && c == (a.NK > EWG_PRS_CL ? a.NK - EWG_PRS_CL : 0)) *claim_out = atomicAdd(claim, 1);
    if (c >= pre) {
      if (p == 0 && (EWG_DRY == 2 || EWG_DRY == 5)) mbar_expect(bar, 0);
      if (p == 0 && EWG_SC6 && (c & 1)) sc6_odd<G::WG>(b + G::XS, w0, bar, hp);
      else if (p == 0 && EWG_DRY != 2 && EWG_DRY != 5 && EWG_PACK) {  // one bulk copy: [W g0 | S g0 | W g1 | S g1] of this stage
        mbar_expect(bar, G::WG * GRB);
        if (EWG_TMA) tma2(b + G::XS, a.wmap, 0, (int)((w0 - a.wbase) >> 10), bar);
        else bulk(b + G::XS, w0, G::WG * GRB, bar, hp);
      } else
      if (p == 0 && EWG_DRY != 2 && EWG_DRY != 5) {
        mbar_expect(bar, G::WG * (GW + GSM));
        bulk(b + G::XS, w0, GW, bar, hp);
        if (G::WG == 2) bulk(b + G::XS + GW, w1, GW, bar, hp);
        if (!EWG_SD) bulk(b + G::XS + G::WG * GW, s0, GS, bar, hp);
        if (!EWG_SD && G::WG == 2) bulk(b + G::XS + 2 * GW + GS, s1, GS, bar, hp);
      }
      if (EWG_PACK) w0 += 2 * GRB; else { w0 += GW; w1 += GW; s0 += GS; s1 += GS; }
    }
    if constexpr (VP > 1) {
      if (EWG_DRY != 5) {
#pragma unroll
        for (int j = 0; j < VP; ++j) {
          if (32 * PWN * j < 8 * NN) {
            cp16(b + vswz[j], vsrc[j], vn[j]);
            cp16(b + G::XH + vswz[j], vsrc[j] + 64, vn[j]);
            vsrc[j] += 128;
          }
        }
      }
    } else
    if (EWG_DRY != 5 && !(EWG_PRS_WF == 5 && claim) && (NN >= 16 || r0 < NN)) {  // EWG_DRY 5 (lab): no activation copies either (true math-only); EWG_PRS_WF 5: none in the persistent kernel (what-if)
#pragma unroll
    for (int i = 0; i < RP; ++i) {
      cp16(b + swz + i * 16 * 128, src[i], n[i]);
      cp16(b + G::XH + swz + i * 16 * 128, src[i] + 64, n[i]);
      src[i] += 128;
    }
    }
    cp_arrive(bar);
    if (++st == G::STAGES) { st = 0; ph ^= 1; b = sbase; bar = full0; } else { b += G::STAGE; bar += 8; }
  }
}
template <int NN> struct Chains { static constexpr int C = NN == 8 ? EWG_NC16 : NN == 16 ? EWG_NC16 : NN <= 32 ? EWG_NC32 : NN <= 48 ? EWG_NC48 : EWG_NC64; };
template <int NN, bool MS16> struct NCh { static constexpr int C = MS16 ? 2 : Chains<NN>::C; };
template <int NN, int NB, int V, bool MS16 = false, int RN = 0>
DEV void consumer(float* acc, uint32_t sbase, uint32_t full0, uint32_t empty0, int lane, int g, int NK, uint32_t wo,
                  uint32_t so, const uint8_t* sp, unsigned long long* kwo = nullptr, int gc0 = 0, bool rel = false,
                  unsigned long long* cts = nullptr) {
  using G = Geo<(RN ? RN : NN), V>;
  constexpr int NC = NCh<NN, MS16>::C;
  constexpr int NA = NN / 2;
  static_assert(!MS16 || NN == 16, "MS16: N = 16 only");
  uint32_t fa[NB][4];
  uint32_t bx4[4] = {0u, 0u, 0u, 0u};
  uint32_t bx4h[4] = {0u, 0u, 0u, 0u};
  static_assert(!MS16 || (EWG_LX4 && EWG_LB), "MS16 needs EWG_LX4 + EWG_LB");
  uint32_t kmh = 67108864u, k16 = 16u;
  if (EWG_V3 >= 2) {
    uint32_t ds;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(ds));
    kmh += ds >> 31; k16 += ds >> 31;
  }
  int st = gc0 % G::STAGES, pst = 0;
  uint32_t ph = (gc0 / G::STAGES) & 1, bg = sbase + st * G::STAGE;
  constexpr int U = (EWG_SU && EWG_LB && !EWG_PF && !EWG_PAIR && !EWG_SD && EWG_DRY != 1 && EWG_HW == 0)
                        ? (G::STAGES % 4 == 0 ? 4 : G::STAGES % 2 == 0 ? 2 : 1) : 1;
  uint32_t fb = full0 + 8 * st, pfb = fb;
  const uint32_t blast = sbase + (G::STAGES - U) * G::STAGE;
  const int lrw = lane & 7, lc = (lane >> 3) & 3;
  const uint32_t lo0 = opq(lrw * 128 + ((lc ^ lrw) << 4)), lo2 = opq(lrw * 128 + (((lc ^ lrw) ^ 4) << 4));
  const uint32_t srm = EWG_SR ? opq(EWG_SC6 ? 0x03F003F0u : 0x0FF00FF0u) : 0u;
#if EWG_SC6
  static_assert(EWG_KP && U % 2 == 0 && !EWG_TMA && !EWG_PL && !EWG_PRS && !EWG_TS, "EWG_SC6: KP grid builds, stage pairs");
  const uint32_t soh = opq(so - ((so - G::XS - GW) % (GW + GS)) / 2 + (lane >> 1) * 4), shr = opq((lane & 1) * 4);
  uint32_t sc6r = 0;
#endif
#if EWG_SD
  uint4 q0 = ldg_nc(sp), q1 = ldg_nc(sp + (NK > 1 ? GS : 0));
#endif
#if EWG_PF
  mbar_wait(full0, 0);
  uint4 pw0 = lds128(sbase + wo), pw1 = lds128(sbase + wo + 512);
  uint2 pa0 = lds64(so + sbase + g * 8), pa8 = lds64(so + sbase + (g + 8) * 8);
  uint2 pc0 = lds64(so + sbase + 128 + g * 8), pc8 = lds64(so + sbase + 128 + (g + 8) * 8);
  bool pre = true;
#endif
#if !EWG_PF
  uint4 pw0 = make_uint4(0, 0, 0, 0), pw1 = pw0;
  uint2 pa0 = make_uint2(0, 0), pa8 = pa0, pc0 = pa0, pc8 = pa0;
#endif
#pragma unroll (EWG_UNR / U > 0 ? EWG_UNR / U : 1)
  for (int s0 = 0; s0 < NK; s0 += U)
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int s = s0 + u;
    const uint32_t b = bg + u * G::STAGE, fbu = fb + 8 * u;
#if EWG_PF
    const bool wrap = st + 1 == G::STAGES;
    const uint32_t nb_ = wrap ? sbase : b + G::STAGE, nfull = wrap ? full0 : full0 + 8 * (st + 1), nph = wrap ? ph ^ 1 : ph;
#else
#ifdef EWG_TRACE
    const unsigned long long kq0 = clock64();
#endif
    if (!(EWG_DRY == 5 && EWG_HW == 1 && (s & 1)) && !(EWG_PAIR && (s & 1))) mbar_wait(EWG_LB ? fbu : full0 + 8 * st, ph);
#ifdef EWG_TRACE
    if (kwo) *kwo += clock64() - kq0;
    if (cts && s < 8 && lane == 0 && g == 0) cts[s] = gtime();
#endif
#if EWG_PAIR
    if (!(s & 1) && s + 1 < NK) {
      const bool wrap = st + 1 == G::STAGES;
      const uint32_t nb_ = wrap ? sbase : b + G::STAGE;
      mbar_wait(wrap ? full0 : full0 + 8 * (st + 1), wrap ? ph ^ 1 : ph);
      pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
      pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
      pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
    }
#endif
#endif
    if (EWG_DRY == 1) {
      mbar_arrive_if(EWG_LB ? fb + 96 : empty0 + 8 * st, lane == 0);
      if (EWG_LB) { const bool w = bg == blast; bg = w ? sbase : bg + G::STAGE; fb = w ? full0 : fb + 8; ph ^= (uint32_t)w; }
      else if (++st == G::STAGES) { st = 0; ph ^= 1; bg = sbase; } else { bg += G::STAGE; }
      continue;
    }
#if EWG_PF
    if (EWG_PF == 2 && !pre) {
      mbar_wait(full0 + 8 * st, ph);
      pw0 = lds128(b + wo); pw1 = lds128(b + wo + 512);
      pa0 = lds64(so + b + g * 8); pa8 = lds64(so + b + (g + 8) * 8);
      pc0 = lds64(so + b + 128 + g * 8); pc8 = lds64(so + b + 128 + (g + 8) * 8);
    }
    const uint4 w0 = pw0, w1 = pw1;
    const uint2 a0 = pa0, a8 = pa8, c0 = pc0, c8 = pc8;
#else
    const uint4 w0 = (EWG_PAIR && (s & 1)) ? pw0 : (EWG_HW == 2) ? make_uint4(wo, wo * 3, wo * 5, s) : lds128(b + wo);
    const uint4 w1 = (EWG_PAIR && (s & 1)) ? pw1 : (EWG_HW == 2) ? make_uint4(wo * 7, s, wo, wo) : lds128(b + wo + 512);
#endif
#if EWG_PF
#elif EWG_SD
    const uint4 sq = q0;
    q0 = q1;
    q1 = ldg_nc(sp + GS * min(s + 2, NK - 1));
    const uint2 a0 = s8pair(sq.x), a8 = s8pair(sq.y), c0 = s8pair(sq.z), c8 = s8pair(sq.w);
#elif EWG_S8
#if EWG_KP
#if EWG_SC6
    uint2 kq;
    if (u & 1) {
      const uint32_t h = lds32(soh + b), hs = __funnelshift_l(h, h, shr);
      uint32_t f;
      asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(f) : "r"(sc6r), "r"(hs), "n"(0x30303030));
      kq = s8r(f, srm);
    } else {
      const uint32_t w = lds32(so + b + lane * 4);
      sc6r = __funnelshift_l(w, w, 2);
      kq = s8r(w, srm);
    }
#else
    const uint2 kq = s8r(lds32(so + b + lane * 4), srm);
#endif
    const uint2 a0 = kq, a8 = kq, c0 = kq, c8 = kq;
#else
    const uint4 sq = lds128(so + b + g * 16);
    const uint2 a0 = EWG_SR ? s8r(sq.x, srm) : s8pair(sq.x, k16), a8 = EWG_SR ? s8r(sq.y, srm) : s8pair(sq.y, k16);
    const uint2 c0 = EWG_SR ? s8r(sq.z, srm) : s8pair(sq.z, k16), c8 = EWG_SR ? s8r(sq.w, srm) : s8pair(sq.w, k16);
#endif
#elif EWG_SC2
    const uint4 s0 = lds128(so + b + g * 16), s1 = lds128(so + b + 128 + g * 16);
    const uint2 a0 = make_uint2(s0.x, s0.y), a8 = make_uint2(s0.z, s0.w), c0 = make_uint2(s1.x, s1.y), c8 = make_uint2(s1.z, s1.w);
#else
    const bool nl = EWG_HW == 2, od = EWG_PAIR && (s & 1);
    const uint2 a0 = od ? pa0 : nl ? make_uint2(0x3F803F80u, s) : lds64(so + b + g * 8), a8 = od ? pa8 : nl ? make_uint2(s, 0x3F803F80u) : lds64(so + b + (g + 8) * 8);
    const uint2 c0 = od ? pc0 : nl ? make_uint2(0x3F803F81u, s) : lds64(so + b + 128 + g * 8), c8 = od ? pc8 : nl ? make_uint2(s, 0x3F803F82u) : lds64(so + b + 128 + (g + 8) * 8);
#endif
    const uint64_t d0 = bdesc(b);
    // EWG_G wgmmas per commit group (fewer fence / commit / wait instructions), NB / EWG_G groups in flight
    constexpr int GR = NB == 8 ? 4 : EWG_G, NG = NB / GR;
#pragma unroll
    for (int jg = 0; jg < 8 / GR; ++jg) {
#pragma unroll
      for (int u = 0; u < GR; ++u) {
        const int j = jg * GR + u, h = j >> 2, kk = j & 3;
        if (EWG_KP) frag(word(h ? w1 : w0, kk), dup(a0, h), dup(a0, 2 + h), fa[j % NB], kmh);
        else frag(word(h ? w1 : w0, kk), dup(h ? c0 : a0, kk), dup(h ? c8 : a8, kk), fa[j % NB], kmh);
        if (EWG_TIE) tie(fa[j % NB]);
      }
      if constexpr ((EWG_MS && NN == 8) || MS16) {
#pragma unroll
        for (int u = 0; u < GR; ++u) {
          const int j = jg * GR + u, h = j >> 2, kk = j & 3, rw = lane & 7;
          uint32_t b0, b1;
          if (EWG_LX4) {
            if (!(kk & 1)) {
              const int ch = 2 * kk + ((lane >> 3) & 3);
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                           : "=r"(bx4[0]), "=r"(bx4[1]), "=r"(bx4[2]), "=r"(bx4[3])
                           : "r"(EWG_LB ? b + (kk ? lo2 : lo0) + h * G::XH : b + h * G::XH + rw * 128 + ((ch ^ rw) << 4)));
              if constexpr (MS16)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(bx4h[0]), "=r"(bx4h[1]), "=r"(bx4h[2]), "=r"(bx4h[3])
                             : "r"(b + (kk ? lo2 : lo0) + h * G::XH + 1024));
            }
            b0 = bx4[2 * (kk & 1)]; b1 = bx4[2 * (kk & 1) + 1];
          } else {
            const int ch = 2 * kk + ((lane >> 3) & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"(b + h * G::XH + rw * 128 + ((ch ^ rw) << 4)));
          }
          float* d = acc + (j % NC) * NA;
          const uint32_t* q = fa[j % NB];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
          if constexpr (MS16) {
            const uint32_t b2 = bx4h[2 * (kk & 1)], b3 = bx4h[2 * (kk & 1) + 1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b2), "r"(b3));
          }
        }
      } else {
      wg_fence();
      fence_acc<NC * NA>(acc);
#pragma unroll
      for (int u = 0; u < GR; ++u) {
        const int j = jg * GR + u, h = j >> 2, kk = j & 3;
        if (EWG_DRY == 4) { acc[0] += __uint_as_float(fa[j % NB][0] ^ fa[j % NB][1] ^ fa[j % NB][2] ^ fa[j % NB][3]); }
        else wgmma<NN>(acc + (j % NC) * NA, fa[j % NB], d0 + h * (G::XH >> 4) + 2 * kk);
      }
      wg_commit();
      wg_wait<NG - 1>();
      fence_acc<NC * NA>(acc);
      }
#pragma unroll
      for (int u = 0; u < GR; ++u) keep(fa[((jg + 1) * GR + u) % NB]);
      if (jg == NG - 1) mbar_arrive_if(EWG_LB ? pfb + 96 : empty0 + 8 * pst, s > 0 && lane == 0);
#if EWG_PF
      if (EWG_PF == 2 && jg == EWG_PFJ / GR) {
        pre = s + 1 < NK && __all_sync(0xffffffffu, mbar_test(nfull, nph));
        if (pre) {
          pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
          pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
          pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
        }
      }
      if (EWG_PF == 1 && jg == EWG_PFJ / GR && s + 1 < NK) {
        mbar_wait(nfull, nph);
        pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
        pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
        pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
      }
#endif
    }
    pst = st;
    pfb = fbu;
    if (u == U - 1) {
      if (EWG_LB) { const bool w = bg == blast; bg = w ? sbase : bg + U * G::STAGE; fb = w ? full0 : fb + 8 * U; ph ^= (uint32_t)w; }
      else if (++st == G::STAGES) { st = 0; ph ^= 1; bg = sbase; } else { bg += G::STAGE; }
    }
  }
  wg_wait<0>();
  fence_acc<NC * NA>(acc);
#pragma unroll
  for (int i = 0; i < NB; ++i) keep(fa[i]);
  if (rel) mbar_arrive_if(EWG_LB ? pfb + 96 : empty0 + 8 * pst, lane == 0);
#pragma unroll
  for (int c = 1; c < NC; ++c)
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] += acc[c * NA + i];
}
template <int NN, int NB, int V>
DEV void consumer_coop(float* acc, const Args& a, uint32_t sbase, int ct, int lane, int g, int nvalid, uint32_t wo,
                       uint32_t so) {
  using G = Geo<NN, V>;
  static_assert(Cfg<V>::WG == 1, "EWG_COOP: one consumer warpgroup per CTA");
  constexpr int NC = Chains<NN>::C, NA = NN / 2, T = 128;
  constexpr int CW = (GW + GS) / 16, NWC = (CW + T - 1) / T;
  constexpr int CX = NN * 16, NXC = (CX + T - 1) / T;
  constexpr int ST = G::STAGES;
  static_assert(ST >= 2, "EWG_COOP needs >= 2 stages");
  const uint8_t* wsrc[NWC];
  uint32_t wdst[NWC];
#pragma unroll
  for (int i = 0; i < NWC; ++i) {
    const int c = ct + i * T;
    wsrc[i] = c < GW / 16 ? a.W0 + 16 * c : a.S0 + 16 * (c - GW / 16);
    wdst[i] = G::XS + 16 * c;
  }
  const __nv_bfloat16* xsrc[NXC];
  uint32_t xdst[NXC], xn[NXC];
#pragma unroll
  for (int i = 0; i < NXC; ++i) {
    const int x = ct + i * T, r = x >> 4, h = (x >> 3) & 1, ch = x & 7;
    const bool ok = x < CX && r < nvalid;
    const int row = ok ? (a.gated ? a.tok[a.slot0 + r] : a.slot0 + r) : 0;
    xsrc[i] = a.X + (size_t)row * a.K + h * 64 + ch * 8;
    xdst[i] = h * G::XH + (((ch ^ (r & 7)) << 4) + r * 128);
    xn[i] = ok ? 16 : 0;
  }
  auto issue = [&](int f) {
    const uint32_t b = sbase + (f % ST) * G::STAGE;
#pragma unroll
    for (int i = 0; i < NWC; ++i)
      if (CW % T == 0 || ct + i * T < CW) {
        const int c = ct + i * T;
        cp16(b + wdst[i], wsrc[i] + (size_t)f * (c < GW / 16 ? GW : GS), 16);
      }
#pragma unroll
    for (int i = 0; i < NXC; ++i)
      if (CX % T == 0 || ct + i * T < CX) cp16(b + xdst[i], xsrc[i] + (size_t)f * 128, xn[i]);
  };
  auto commit = [] { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
  for (int f = 0; f < ST; ++f) { if (f < a.NK) issue(f); commit(); }
  uint32_t fa[NB][4];
#pragma unroll EWG_UNR
  for (int s = 0; s < a.NK; ++s) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2) : "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    const uint32_t b = sbase + (s % ST) * G::STAGE;
    const uint4 w0 = lds128(b + wo), w1 = lds128(b + wo + 512);
    const uint2 a0 = lds64(so + b + g * 8), a8 = lds64(so + b + (g + 8) * 8);
    const uint2 c0 = lds64(so + b + 128 + g * 8), c8 = lds64(so + b + 128 + (g + 8) * 8);
    const uint64_t d0 = bdesc(b);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int h = j >> 2, kk = j & 3;
      frag(word(h ? w1 : w0, kk), dup(h ? c0 : a0, kk), dup(h ? c8 : a8, kk), fa[j % NB]);
      wg_fence();
      fence_acc<NC * NA>(acc);
      wgmma<NN>(acc + (j % NC) * NA, fa[j % NB], d0 + h * (G::XH >> 4) + 2 * kk);
      wg_commit();
      wg_wait<NB - 1>();
      fence_acc<NC * NA>(acc);
      keep(fa[(j + 1) % NB]);
      if (j == NB - 1) {
        if (s >= 1 && s - 1 + ST < a.NK) issue(s - 1 + ST);
        commit();
      }
    }
  }
  wg_wait<0>();
  fence_acc<NC * NA>(acc);
#pragma unroll
  for (int i = 0; i < NB; ++i) keep(fa[i]);
#pragma unroll
  for (int c = 1; c < NC; ++c)
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] += acc[c * NA + i];
}
template <int NN>
DEV void epi(const float* acc, const Args& a, float gsc, __nv_bfloat16* out, int N, int n0, int nvalid, int wg, int v,
             int g, int q4) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      if (tk < nvalid) {
        const float x0 = acc[4 * jn + u] * gsc, x1 = acc[4 * jn + 2 + u] * gsc;
        if (a.gated) {
          const float hh = x0 * (1.0f / (1.0f + __expf(-x0))) * x1;
          out[(size_t)(a.slot0 + tk) * N + n0 + 32 * wg + 8 * v + g] = __float2bfloat16(hh);
        } else {
          *(__nv_bfloat162*)(out + (size_t)(a.slot0 + tk) * N + n0 + 64 * wg + 16 * v + 2 * g) =
              __floats2bfloat162_rn(x0, x1);
        }
      }
    }
}
#if EWG_SSQ
template <int NN>
DEV void ssq_epi(const float* acc, const Args& a, float gsc, int N, int n0, int nvalid, int wg, int v, int g, int q4,
                 float2 nwp) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      if (!a.gated && a.ssq) {
        const int f = n0 + 64 * wg + 16 * v + 2 * g;
        float q = 0.f;
        if (tk < nvalid) {
          const __nv_bfloat162 yb = __floats2bfloat162_rn(acc[4 * jn + u] * gsc, acc[4 * jn + 2 + u] * gsc);
          const float q0 = __bfloat162float(__float2bfloat16_rn(__low2float(yb) * nwp.x));
          const float q1 = __bfloat162float(__float2bfloat16_rn(__high2float(yb) * nwp.y));
          q = q0 * q0 + q1 * q1;
        }
        q += __shfl_xor_sync(0xffffffffu, q, 4);
        q += __shfl_xor_sync(0xffffffffu, q, 8);
        q += __shfl_xor_sync(0xffffffffu, q, 16);
        if (g == 0 && tk < nvalid) a.ssq[(size_t)(a.slot0 + tk) * (N / 16) + (f >> 4)] = q;
      }
    }
}
#endif
// EWG_FP (moe24): GEMM2 (its own kernel instance, ewg_gemm_fp: GEMM1 and every other instance compile unchanged)
// a per-token counter. The post (ewg_post_fp) is launched as GEMM2's PDL dependent, so its CTAs take SM slots as GEMM2's
struct FoldArgs { float* ssq; const float* nw; const int* pos; const float* wts; __nv_bfloat16* out; float eps; };
__device__ int ewg_fp_cnt[1024];
__device__ int ewg_fp_fin[1024];
template <int NN, int V, int FP>
DEV void fold_epi(const float* acc, const Args& a, float gsc, const __nv_bfloat16* y, int N, int n0, int nvalid, int wg,
                  int v, int g, int q4, float2 nwp, const FoldArgs& f, int ct) {
  constexpr int NT = 128 * Cfg<V>::WG;
  if constexpr (FP == 1)
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      const int ff = n0 + 64 * wg + 16 * v + 2 * g;
      float q = 0.f;
      if (tk < nvalid) {
        const __nv_bfloat162 yb = __floats2bfloat162_rn(acc[4 * jn + u] * gsc, acc[4 * jn + 2 + u] * gsc);
        const float q0 = __bfloat162float(__float2bfloat16_rn(__low2float(yb) * nwp.x));
        const float q1 = __bfloat162float(__float2bfloat16_rn(__high2float(yb) * nwp.y));
        q = q0 * q0 + q1 * q1;
      }
      q += __shfl_xor_sync(0xffffffffu, q, 4);
      q += __shfl_xor_sync(0xffffffffu, q, 8);
      q += __shfl_xor_sync(0xffffffffu, q, 16);
      if (g == 0 && tk < nvalid) f.ssq[(size_t)(a.slot0 + tk) * (N / 16) + (ff >> 4)] = q;
    }
  if (EWG_FP_T == 0) return;
  if (EWG_FP_T == 2) __threadfence();
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");
  if (ct < nvalid) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(ewg_fp_cnt + a.tok[a.slot0 + ct]) : "memory");
}
template <int NN, int NB, int V, int PW = EWG_PW, int FP = 0>
DEV void run(const Args& a, float gsc, uint8_t* smem, uint32_t sbase, uint32_t full0, uint32_t empty0,
             __nv_bfloat16* out, int N, int n0, int nvalid, const FoldArgs* fpa = nullptr) {
  const int t = threadIdx.x;
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
#ifdef EWG_TRACE
    if (t == 0) TR(13, gtime());
#endif
    constexpr int PWN = (PW && NN <= 16) ? PW : 4;
    if (!(EWG_COOP && V == 2) && t < 32 * PWN) producer<NN, V, PWN, 0, (EWG_EAW > 0)>(a, sbase, full0, empty0, t, nvalid, 0, nullptr, nullptr, nullptr, EWG_EAW ? a.ew : 0);
    if (EWG_TRIG && a.gated && t == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
#ifdef EWG_TRACE
  if (t == 128) TR(12, gtime());
#endif
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  float acc[Chains<NN>::C * NN / 2];
#pragma unroll
  for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
  float2 fnw = make_float2(0.f, 0.f);
  if constexpr (FP == 1) fnw = __ldg((const float2*)(fpa->nw + n0 + 64 * wg + 16 * v + 2 * g));
#if EWG_SSQ
  const float2 nwp = (!a.gated && a.ssq) ? __ldg((const float2*)(a.ssq_nw + n0 + 64 * wg + 16 * v + 2 * g)) : make_float2(0.f, 0.f);
#endif
#ifdef EWG_TRACE
  if (ct == 0 && !(EWG_COOP && V == 2)) { mbar_wait(full0, 0); TR(1, gtime()); }
#endif
  if constexpr (EWG_COOP && V == 2)
    consumer_coop<NN, NB, V>(acc, a, opaque(sbase), ct, lane, g, nvalid, Geo<NN, V>::XS + wg * GW + v * 1024 + lane * 16,
                             Geo<NN, V>::XS + Cfg<V>::WG * GW + wg * GS + v * (GS / 4));
  else
  consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, a.NK,
                   EWG_PACK ? Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16 : Geo<NN, V>::XS + wg * GW + v * 1024 + lane * 16,
                   EWG_PACK ? Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4)
                            : Geo<NN, V>::XS + Cfg<V>::WG * GW + wg * GS + v * (GS / 4), (wg ? a.S1 : a.S0) + v * 128 + g * 16
#ifdef EWG_TRACE
                   , ct == 0 ? &ewg_tr[a.gated][a.tri][8] : nullptr
#endif
                   );
#ifdef EWG_TRACE
  if (ct == 0) TR(2, gtime());
#endif
#if EWG_TS
  if (a.ts_sk > 1) {
    __shared__ int ts_last;
    float* ws = ewg_ts_ws[a.gated][a.ts_slot] + ct;
#pragma unroll
    for (int j = 0; j < NN / 2; ++j) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(ws + 128 * j), "f"(acc[j]) : "memory");
    __threadfence();
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) ts_last = atomicAdd(&ewg_ts_cnt[a.gated][a.ts_slot], 1) == a.ts_sk - 1;
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (!ts_last) return;
    __threadfence();
#pragma unroll
    for (int j = 0; j < NN / 2; ++j) { acc[j] = __ldcg(ws + 128 * j); __stcg(ws + 128 * j, 0.f); }
    if (ct == 0) ewg_ts_cnt[a.gated][a.ts_slot] = 0;
  }
#endif
  epi<NN>(acc, a, gsc, out, N, n0, nvalid, wg, v, g, q4);
  if constexpr (FP != 0) fold_epi<NN, V, FP>(acc, a, gsc, out, N, n0, nvalid, wg, v, g, q4, fnw, *fpa, ct);
#if EWG_SSQ
  ssq_epi<NN>(acc, a, gsc, N, n0, nvalid, wg, v, g, q4, nwp);
#endif
#if EWG_RPROBE
  if (a.gated) {
    for (int i = ct; i < nvalid * 1024; i += 128 * Cfg<V>::WG) {
      const int tk = i >> 10, c4 = i & 1023;
      float* d = ewg_rp + ((size_t)((a.slot0 + tk) & 1023) * 4096 + c4 * 4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f) : "memory");
    }
  }
#endif
  if (a.gated && a.done) {
#if EWG_RELF
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(a.done + a.tile) : "memory");
#else
    __threadfence();
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) atomicAdd(a.done + a.tile, 1);
#endif
  }
#ifdef EWG_TRACE
  if (ct == 0) { TR(3, gtime()); TR(7, clock64()); }
#endif
}
template <int NN, int NB, int V, int PW, int CPB>
DEV void run2(const Args& a0, const uint8_t* Wc, int gb, float gsc, uint32_t sbase, uint32_t full0, uint32_t empty0,
              __nv_bfloat16* out, int N, int nb0, int cols, int nvalid) {
  const int t = threadIdx.x;
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
    constexpr int PWN = (PW && NN <= 16) ? PW : 4;
    if (t < 32 * PWN) {
#pragma unroll
      for (int k = 0; k < CPB; ++k) {
        Args a = a0;
        const int g0 = gb + Cfg<V>::WG * (nb0 + k);
        a.W0 = Wc + (((size_t)(g0 >> 1) * a.NK) * 2 + (g0 & 1)) * GRB;
        producer<NN, V, PWN>(a, sbase, full0, empty0, t, nvalid, k * a0.NK);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  const uint32_t wo = Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16, so = Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4);
#pragma unroll
  for (int k = 0; k < CPB; ++k) {
    float acc[Chains<NN>::C * NN / 2];
#pragma unroll
    for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
    consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, a0.NK, wo, so, a0.S0, nullptr, k * a0.NK, k < CPB - 1);
    epi<NN>(acc, a0, gsc, out, N, (nb0 + k) * cols, nvalid, wg, v, g, q4);
  }
}
#if EWG_EAW
template <int NN, int V> DEV int ew_issue(uint32_t sbase, uint32_t full0, const uint8_t* w) {
  using G = Geo<NN, V>;
  constexpr int P = EWG_EAW < G::STAGES ? EWG_EAW : G::STAGES;
  const uint64_t pol = evf_pol();
#pragma unroll
  for (int i = 0; i < P; ++i) {
    if (EWG_SC6 && (i & 1)) { sc6_odd<G::WG>(sbase + i * G::STAGE + G::XS, w + i * 2 * GRB, full0 + 8 * i, pol); continue; }
    mbar_expect(full0 + 8 * i, G::WG * GRB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(sbase + i * G::STAGE + G::XS), "l"(w + i * 2 * GRB), "n"(G::WG * GRB), "r"(full0 + 8 * i), "l"(pol) : "memory");
  }
  return P;
}
template <int NN, int V> constexpr int ew_p() { return EWG_EAW < Geo<NN, V>::STAGES ? EWG_EAW : Geo<NN, V>::STAGES; }
template <int V> DEV int ew_cnt(int nvalid) {
#if EWG_WA
  if constexpr (V == 0) {
    if (nvalid > 56) return ew_p<64, V>(); if (nvalid > 48) return ew_p<56, V>(); if (nvalid > 40) return ew_p<48, V>();
    if (nvalid > 32) return ew_p<40, V>(); if (nvalid > 24) return ew_p<32, V>(); if (nvalid > 16) return ew_p<24, V>();
    if (nvalid > 8) return ew_p<16, V>(); return ew_p<8, V>();
  }
#endif
  if (V == 1 && EWG_S_N8) return ew_p<8, V>();
  if (Cfg<V>::WIDE && nvalid > 48) return ew_p<Cfg<V>::WIDE ? 64 : 32, V>();
  if (Cfg<V>::WIDE && nvalid > 32) return ew_p<Cfg<V>::WIDE ? 48 : 32, V>();
  if (nvalid > 16) return ew_p<32, V>();
  if (!EWG_N8 || nvalid > 8) return ew_p<16, V>();
  return ew_p<8, V>();
}
#endif
template <int NB, int V, int PW = EWG_PW, int FP = 0>
DEV void ewg_body(const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt,
                  const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Sc, const float* __restrict__ gs,
                  __nv_bfloat16* __restrict__ out, int CAP, int N, int R, int K, int NL, int gated, int* done, int need,
                  int pdlw, const int tile_in, const int bx_in, const int tri, const CUtensorMap* wmap SSQ_P,
                  const FoldArgs* fpa = nullptr) {
  int tile = tile_in, bx = bx_in;
#if EWG_TB && !defined(EWG_TRACE) && !EWG_L2N && !EWG_SPIN
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024 - (raw & 1023)) & 1023;
  uint8_t* smem = smem_raw + pad;
  const uint32_t sbase = raw + pad;
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  volatile int* tb = (volatile int*)(smem + Cfg<V>::PIPE + 192);
  const int t = threadIdx.x;
  if (t < 32) {
    const int ln = t;
    const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
    int inc = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (ln >= o) inc += y;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);
    const int e_ = __ffs(hit) - 1;
    const int c0_ = (tile - __shfl_sync(0xffffffffu, inc - nt, e_ & 31)) * BT, n_e = __shfl_sync(0xffffffffu, n, e_ & 31);
    const int nv_ = min(BT, n_e - c0_);
    if (ln == 0) { tb[0] = e_; tb[1] = c0_; tb[2] = nv_; }
    if (hit && ln < 12) {
      const int pwn = (PW && (nv_ <= 16 || (V == 1 && EWG_S_N8))) ? PW : 4;
      mbar_init(full0 + 8 * ln, 32 * pwn + 1); mbar_init(empty0 + 8 * ln, 4 * Cfg<V>::WG);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
  const int e = tb[0], c0 = tb[1], nvalid = tb[2];
  if (e < 0) return;
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG;
  const int n0 = bx * cols, RG = R / 64, NK = K / 128;
#else
  const int ln = threadIdx.x & 31;
#ifdef EWG_TRACE
  const unsigned long long tr_entry = gtime();
#endif
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
#if EWG_TS
  int ts_sk = 0, ts_slot = 0, ts_kp = 0;
  if (V == 2) {
    const int CB = gridDim.x, C = __shfl_sync(0xffffffffu, inc, 31) * CB, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const int rem = C % EWG_TS_SL, full = C - rem;
    int sk = 1;
    while (sk < EWG_TS && rem * sk * 2 <= EWG_TS_SL && full >= EWG_TS_W1 * EWG_TS_SL) sk *= 2;
    if (full + rem * sk > (int)(gridDim.x * gridDim.y)) sk = 1;
    int item = lin;
    if (lin >= full + rem * sk) item = 1 << 30;
    else if (lin >= full) {
      item = full + (lin - full) / sk;
      if (sk > 1) { ts_sk = sk; ts_kp = (lin - full) % sk; ts_slot = item - full; }
    }
    tile = item >= C ? 1 << 30 : item / CB; bx = item % CB;
  }
#endif
#if EWG_WA
  if (gated && done) { const int T_ = __shfl_sync(0xffffffffu, inc, 31); tile -= (int)gridDim.y - T_; if (tile < 0) tile = 1 << 30; }
#endif
  const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);
#ifdef EWG_TRACE
  if (threadIdx.x == 0) {
    uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    ewg_tr[gated][tri][0] = gtime();
    ewg_tr[gated][tri][8] = 0; ewg_tr[gated][tri][9] = 0; ewg_tr[gated][tri][10] = tr_entry;
    ewg_tr[gated][tri][6] = clock64();
    ewg_tr[gated][tri][4] = sm;
    ewg_tr[gated][tri][5] = hit ? 1 : 0;
  }
#endif
#if EWG_L2N
  {
    const int lin = blockIdx.y * gridDim.x + blockIdx.x + Cfg<V>::CTAS * 132, ty = lin / gridDim.x, tx = lin % gridDim.x;
    const unsigned hit2 = __ballot_sync(0xffffffffu, inc > ty);
    if (threadIdx.x == 0 && hit2 && ty < (int)gridDim.y) {
      const int e2 = __ffs(hit2) - 1, g2 = e2 * (R / 64) + Cfg<V>::WG * tx, nk = K / 128;
      const uint8_t* p2 = Wc + (((size_t)(g2 >> 1) * nk) * 2) * GRB;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p2), "r"((uint32_t)(min(EWG_L2N, nk) * 2 * GRB)) : "memory");
    }
  }
#endif
  if (!hit) return;
#if EWG_SPIN
  { unsigned long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < EWG_SPIN); }
#endif
  const int e = __ffs(hit) - 1;
  const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BT, n_e = __shfl_sync(0xffffffffu, n, e);
  const int nvalid = min(BT, n_e - c0);
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024 - (raw & 1023)) & 1023;
  uint8_t* smem = smem_raw + pad;
  const uint32_t sbase = raw + pad;
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  const int t = threadIdx.x, n0 = bx * cols, RG = R / 64, NK = K / 128;
#if EWG_EAW
  const bool ew_on = EWG_PACK && !EWG_TMA && !EWG_TS && EWG_CPB <= 1 && EWG_DRY == 0 && ((EWG_EAG & 1) ? true : !gated)
                     && ((EWG_EAG & 2) ? true : gated) && (gated || (pdlw != 2 && !(done && EWG_PDLPF)));
#endif
  if (t == 0) {
    const int pwn = (PW && (nvalid <= 16 || (V == 1 && EWG_S_N8))) ? PW : 4;
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * pwn + 1); mbar_init(empty0 + 8 * i, 4 * Cfg<V>::WG); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if EWG_EAW
    if (ew_on) {
      const int g0_ = e * (R / 64) + Cfg<V>::WG * bx;
      const uint8_t* w_ = Wc + (((size_t)(g0_ >> 1) * (K / 128)) * 2 + (g0_ & 1)) * GRB;
#if EWG_WA
      if constexpr (V == 0) {
        if (nvalid > 56) (void)ew_issue<64, V>(sbase, full0, w_); else if (nvalid > 48) (void)ew_issue<56, V>(sbase, full0, w_);
        else if (nvalid > 40) (void)ew_issue<48, V>(sbase, full0, w_); else if (nvalid > 32) (void)ew_issue<40, V>(sbase, full0, w_);
        else if (nvalid > 24) (void)ew_issue<32, V>(sbase, full0, w_); else if (nvalid > 16) (void)ew_issue<24, V>(sbase, full0, w_);
        else if (nvalid > 8) (void)ew_issue<16, V>(sbase, full0, w_); else (void)ew_issue<8, V>(sbase, full0, w_);
      } else
#endif
      if (V == 1 && EWG_S_N8) (void)ew_issue<8, V>(sbase, full0, w_);
      else if (Cfg<V>::WIDE && nvalid > 48) (void)ew_issue<Cfg<V>::WIDE ? 64 : 32, V>(sbase, full0, w_);
      else if (Cfg<V>::WIDE && nvalid > 32) (void)ew_issue<Cfg<V>::WIDE ? 48 : 32, V>(sbase, full0, w_);
      else if (nvalid > 16) (void)ew_issue<32, V>(sbase, full0, w_);
      else if (!EWG_N8 || nvalid > 8) (void)ew_issue<16, V>(sbase, full0, w_);
      else (void)ew_issue<8, V>(sbase, full0, w_);
    }
#endif
  }
  __syncthreads();
#ifdef EWG_TRACE
  if (t == 0) ewg_tr[gated][tri][11] = gtime();
#endif
#endif
  const int g0 = e * RG + Cfg<V>::WG * bx, g1 = g0 + 1;
  // EWG_PACK: Wc is [group pair][stage][2 groups][W 4 KB | S 1 KB]; W0 = this CTA's first group's record of stage 0
  const uint8_t* pk = Wc + (((size_t)(g0 >> 1) * NK) * 2 + (g0 & 1)) * GRB;
  Args a{X, tok, EWG_PACK ? pk : Wc + (size_t)g0 * NK * GW, Wc + (size_t)g1 * NK * GW, Sc + (size_t)g0 * NK * GS,
         Sc + (size_t)g1 * NK * GS, e * CAP + c0, NK, K, gated, done, tile, need, tri, Wc, wmap, pdlw};
#if EWG_SSQ
  a.ssq = ssq; a.ssq_nw = ssq_nw;
#endif
#if EWG_TS
  if (ts_sk > 1) {
    const int nk = NK / ts_sk;
    a.NK = nk; a.W0 += (size_t)ts_kp * nk * 2 * GRB; a.X += (size_t)ts_kp * nk * 128; a.ts_sk = ts_sk; a.ts_slot = ts_slot;
  }
#endif
#if EWG_EAW
  a.ew = ew_on ? ew_cnt<V>(nvalid) : 0;
#endif
  const float gsc = gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f);
#if EWG_CPB > 1 && EWG_PACK && !EWG_PDL && !EWG_SSQ && !EWG_COOP && !EWG_RPROBE && !defined(EWG_TRACE)
#define EWG_RUN(NN) run2<NN, NB, V, PW, EWG_CPB>(a, Wc, e * RG, gsc, sbase, full0, empty0, out, N, bx * EWG_CPB, cols, nvalid)
#else
#define EWG_RUN(NN) run<NN, NB, V, PW, FP>(a, gsc, smem, sbase, full0, empty0, out, N, n0, nvalid, fpa)
#endif
#if EWG_WA
  if constexpr (V == 0) {
    if (nvalid > 56) EWG_RUN(64); else if (nvalid > 48) EWG_RUN(56); else if (nvalid > 40) EWG_RUN(48);
    else if (nvalid > 32) EWG_RUN(40); else if (nvalid > 24) EWG_RUN(32); else if (nvalid > 16) EWG_RUN(24);
    else if (nvalid > 8) EWG_RUN(16); else EWG_RUN(8);
  } else
#endif
  if (V == 1 && EWG_S_N8) EWG_RUN(8);
  else if (Cfg<V>::WIDE && nvalid > 48) EWG_RUN(Cfg<V>::WIDE ? 64 : 32);
  else if (Cfg<V>::WIDE && nvalid > 32) EWG_RUN(Cfg<V>::WIDE ? 48 : 32);
  else if (nvalid > 16) EWG_RUN(32);
  else if (!EWG_N8 || nvalid > 8) EWG_RUN(16);
  else EWG_RUN(8);
#undef EWG_RUN
}
template <int NB, int V>
__global__ void __launch_bounds__(128 * (1 + Cfg<V>::WG), Cfg<V>::CTAS) ewg_gemm(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap SSQ_P) {
  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (!(EWG_TRIG && gated)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  ewg_body<NB, V>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw,
                  EWG_REV ? (int)(gridDim.y - 1 - blockIdx.y) : (int)blockIdx.y, blockIdx.x,
                  blockIdx.y * gridDim.x + blockIdx.x, &wmap SSQ_A);
}
#if EWGPWSPLIT
template <int NB, int V>
__global__ void __launch_bounds__(128 * (1 + Cfg<V>::WG), Cfg<V>::CTAS) ewg_gemm_pw0(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap SSQ_P) {
  if (!(EWG_TRIG && gated)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  ewg_body<NB, V, 0>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw,
                     EWG_REV ? (int)(gridDim.y - 1 - blockIdx.y) : (int)blockIdx.y, blockIdx.x,
                     blockIdx.y * gridDim.x + blockIdx.x, &wmap SSQ_A);
}
#endif
constexpr int EWGPD_ROWS = 128;
#if EWG_SKX
constexpr int EWGSK_GMAX = 264;
__device__ float4 ewgsk_ws[EWGSK_GMAX][2][256];
__device__ int ewgsk_cnt[2][4096];
#ifdef EWG_TRACE
// gtime), [6] end, [7] smid, [8] segments, [9] byte j = nk | last-arriver << 7
__device__ unsigned long long ewgsk_tr[2][EWGSK_GMAX][10];
#endif
DEV int ewgsk_q0(int c, int UQ, int G) { return (int)(((long long)UQ * c) / G); }
DEV int ewgsk_cta(int q, int UQ, int G) {
  int c = (int)(((long long)q * G) / UQ);
  while (c + 1 < G && ewgsk_q0(c + 1, UQ, G) <= q) ++c;
  while (c > 0 && ewgsk_q0(c, UQ, G) > q) --c;
  return c;
}
template <int NB>
__global__ void __launch_bounds__(384, 2) ewg_sk(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N, int R, int K, int NL, int gated,
    int pdlw, int fit) {
  constexpr int V = 0, NN = 8, Q = 4;
  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int ln = threadIdx.x & 31;
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
  const int NTL = __shfl_sync(0xffffffffu, inc, 31);
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG, CB = N / cols, NK = K / 128, RG = R / 64, QB = NK / Q;
  const int UQ = NTL * CB * QB, G = gridDim.x, c = blockIdx.x;
  const int nbk = NTL * CB, per = fit ? (nbk + G - 1) / G : 1;
  const bool ob = fit || nbk <= G;
  const int qa = ob ? min(c * per, nbk) * QB : ewgsk_q0(c, UQ, G), qb = ob ? min((c + 1) * per, nbk) * QB : ewgsk_q0(c + 1, UQ, G);
  if (qa >= qb) return;
#ifdef EWG_TRACE
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); ewgsk_tr[gated][c][0] = gtime(); ewgsk_tr[gated][c][7] = sm_; }
#endif
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int sk_last;
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = raw + ((1024 - (raw & 1023)) & 1023);
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  const int t = threadIdx.x;
  if (t == 0) {
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * 4 + 1); mbar_init(empty0 + 8 * i, 4 * Cfg<V>::WG); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int u0 = qa * Q, u1 = qb * Q, BS = CB * NK;
#define EWGSK_SEG                                                                                                  \
    const int tile = u / BS, cb = (u - tile * BS) / NK, k0 = u - tile * BS - cb * NK, nk = min(NK - k0, u1 - u);   \
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);                                                    \
    const int e = __ffs(hit) - 1;                                                                                    \
    const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BT, n_e = __shfl_sync(0xffffffffu, n, e);       \
    const int nvalid = min(BT, n_e - c0);                                                                            \
    const int g0 = e * RG + Cfg<V>::WG * cb;                                                                         \
    const uint8_t* pk = Wc + (((size_t)(g0 >> 1) * NK) * 2 + (g0 & 1) + 2 * k0) * GRB;                              \
    Args a{X + k0 * 128, tok, pk, pk, nullptr, nullptr, e * CAP + c0, nk, K, gated, nullptr, tile, 0, c, Wc, nullptr, pdlw};
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
    int gc = 0;
#pragma unroll 1
    for (int u = u0; u < u1;) {
      EWGSK_SEG
#if EWG_EAW
      a.ew = 0;
#endif
      producer<NN, V, 4>(a, sbase, full0, empty0, t, nvalid, gc);
      gc += nk; u += nk;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  const uint32_t wo = Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16, so = Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4);
  int gc = 0;
  int pu[2] = {-1, -1}, arr[2] = {0, 0};
#pragma unroll 1
  for (int u = u0; u < u1;) {
    EWGSK_SEG
    const float gsc = gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f);
    float acc[Chains<NN>::C * NN / 2];
#pragma unroll
    for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
#ifdef EWG_TRACE
    if (ct == 0 && u == u0) { mbar_wait(full0, 0); ewgsk_tr[gated][c][1] = gtime(); }
#endif
    consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, nk, wo, so, nullptr, nullptr, gc, u + nk < u1);
    if (nk == NK) {
      epi<NN>(acc, a, gsc, out, N, cb * cols, nvalid, wg, v, g, q4);
    } else {
      const int slot = u == u0 ? 0 : 1;
      __stcg(&ewgsk_ws[c][slot][ct], make_float4(acc[0], acc[1], acc[2], acc[3]));
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (ct == 0) { __threadfence(); arr[slot] = atomicAdd(&ewgsk_cnt[gated][tile * CB + cb], 1); }
      pu[slot] = u;
    }
#ifdef EWG_TRACE
    { const int j_ = (u - u0 == 0) ? 0 : (int)ewgsk_tr[gated][c][8];
      if (ct == 0 && j_ < 4) { ewgsk_tr[gated][c][2 + j_] = gtime();
        ewgsk_tr[gated][c][9] = (j_ ? ewgsk_tr[gated][c][9] : 0ull) | ((unsigned long long)nk << (8 * j_)); }
      if (ct == 0) ewgsk_tr[gated][c][8] = j_ + 1; }
#endif
    gc += nk; u += nk;
  }
  if (pu[0] >= 0 || pu[1] >= 0) {
#pragma unroll 1
    for (int sl = 0; sl < 2; ++sl) {
      if (pu[sl] < 0) continue;
      const int u = pu[sl];
      EWGSK_SEG
      const int gcb = tile * CB + cb, ub = gcb * NK;
      const int cf = ewgsk_cta(ub / Q, UQ, G), cl = ewgsk_cta((ub + NK) / Q - 1, UQ, G);
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (ct == 0) sk_last = arr[sl] == cl - cf;
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (sk_last) {
        __threadfence();
        float acc[Chains<NN>::C * NN / 2];
        float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = cf; j <= cl; ++j) {
          const float4 p4 = __ldcg(&ewgsk_ws[j][(j == cf && ewgsk_q0(cf, UQ, G) * Q < ub) ? 1 : 0][ct]);
          s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
        }
        acc[0] = s4.x; acc[1] = s4.y; acc[2] = s4.z; acc[3] = s4.w;
        epi<NN>(acc, a, gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out, N, cb * cols, nvalid, wg, v, g, q4);
        if (ct == 0) ewgsk_cnt[gated][gcb] = 0;
#ifdef EWG_TRACE
        if (ct == 0) ewgsk_tr[gated][c][9] |= 128ull << (8 * (sl == 0 ? 0 : min(3, (int)ewgsk_tr[gated][c][8] - 1)));
#endif
      }
    }
  }
#ifdef EWG_TRACE
  if (ct == 0) ewgsk_tr[gated][c][6] = gtime();
#endif
#undef EWGSK_SEG
}
void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                   torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), E = cnt.size(0);
  TORCH_CHECK(grid <= EWGSK_GMAX && (K / 128) % 4 == 0 && E <= 32, "ewg_launch_sk: grid / K / E out of range");
  const int smem = EWG_PIPE + 1024 + 16 * 12;
  auto kern = ewg_sk<(EWG_WF ? 8 : 4)>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = ((!gated && pdlw) || (gated && EWG_RP)) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                    (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                    (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N,
                                    (int)R, K, E, (int)gated, (int)(pdlw & 0xffff), (int)(pdlw >> 16)));
}
template <int NB, int NN>
__global__ void __launch_bounds__(384, 2) ewg_skd(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N, int R, int K, int NL, int gated,
    int pdlw, int CQ, float* __restrict__ ws, int* ctl) {
  constexpr int V = 0, NA = NN / 2;
  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int ln = threadIdx.x & 31;
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
  const int NTL = __shfl_sync(0xffffffffu, inc, 31);
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG, CB = N / cols, NK = K / 128, RG = R / 64, NPB = NK / CQ;
  const int NCH = NTL * CB * NPB;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int itq[8];
  __shared__ int sk_last;
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = raw + ((1024 - (raw & 1023)) & 1023);
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  const int t = threadIdx.x;
  using G8 = Geo<NN, V>;
  if (t == 0) {
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * 4 + 1); mbar_init(empty0 + 8 * i, 4 * Cfg<V>::WG); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
#define EWGSKD_SEG(k_)                                                                                             \
    const int blk = (k_) / NPB, tile = blk / CB, cb = blk - tile * CB, k0 = ((k_) - blk * NPB) * CQ;                \
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);                                                    \
    const int e = __ffs(hit) - 1;                                                                                    \
    const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BT, n_e = __shfl_sync(0xffffffffu, n, e);       \
    const int nvalid = min(BT, n_e - c0);                                                                            \
    const int g0 = e * RG + Cfg<V>::WG * cb;                                                                         \
    const uint8_t* pk = Wc + (((size_t)(g0 >> 1) * NK) * 2 + (g0 & 1) + 2 * k0) * GRB;                              \
    Args a{X + k0 * 128, tok, pk, pk, nullptr, nullptr, e * CAP + c0, CQ, K, gated, nullptr, tile, 0, 0, Wc, nullptr, pdlw};
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
    if (t == 0) itq[4] = atomicAdd(ctl, 1);
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
    int k = itq[4];
#pragma unroll 1
    for (int gc = 0, j = 0;; gc += CQ, ++j) {
      if (t == 0) itq[j & 3] = k < NCH ? k : -1;
      if (k >= NCH) {
        const int st = gc % G8::STAGES;
        if (gc >= G8::STAGES) mbar_wait(empty0 + 8 * st, ((gc / G8::STAGES) & 1) ^ 1);
        mbar_arrive(full0 + 8 * st);
        if (t == 0) mbar_arrive(full0 + 8 * st);
        break;
      }
      if (t == 0) itq[5] = atomicAdd(ctl, 1);
      {
        EWGSKD_SEG(k)
#if EWG_EAW
        a.ew = 0;
#endif
        producer<NN, V, 4>(a, sbase, full0, empty0, t, nvalid, gc);
      }
      asm volatile("bar.sync 2, 128;\n" ::: "memory");
      k = itq[5];
      asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  const uint32_t wo = G8::XS + wg * (GW + GS) + v * 1024 + lane * 16, so = G8::XS + wg * (GW + GS) + GW + v * (GS / 4);
  int pk_ = -1, pold = 0;
  auto fixup = [&](int kc, int old) {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (ct == 0) sk_last = old == NPB - 1;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (sk_last) {
      EWGSKD_SEG(kc)
      __threadfence();
      float acc[Chains<NN>::C * NN / 2];
#pragma unroll
      for (int i = 0; i < NA; ++i) acc[i] = 0.f;
      for (int jj = 0; jj < NPB; ++jj) {
        const float* src = ws + ((size_t)(blk * NPB + jj) * 256 + ct) * NA;
#pragma unroll
        for (int i = 0; i < NA; i += 4) {
          const float4 p4 = __ldcg((const float4*)(src + i));
          acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
        }
      }
      epi<NN>(acc, a, gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out, N, cb * cols, nvalid, wg, v, g, q4);
      if (ct == 0) ctl[2 + blk] = 0;
    }
  };
#pragma unroll 1
  for (int gc = 0, j = 0;; gc += CQ, ++j) {
    mbar_wait(full0 + 8 * (gc % G8::STAGES), (gc / G8::STAGES) & 1);
    const int k = itq[j & 3];
    if (k < 0) break;
    float acc[Chains<NN>::C * NN / 2];
#pragma unroll
    for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
    consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, CQ, wo, so, nullptr, nullptr, gc, true);
    {
      float* dst = ws + ((size_t)k * 256 + ct) * NA;
#pragma unroll
      for (int i = 0; i < NA; i += 4) __stcg((float4*)(dst + i), make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]));
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    int old = 0;
    if (ct == 0) { __threadfence(); old = atomicAdd(ctl + 2 + k / NPB, 1); }
    if (pk_ >= 0) fixup(pk_, pold);
    pk_ = k; pold = old;
  }
  if (pk_ >= 0) fixup(pk_, pold);
  if (ct == 0 && atomicAdd(ctl + 1, 1) == (int)gridDim.x - 1) { ctl[0] = 0; ctl[1] = 0; }
#undef EWGSKD_SEG
}
void ewg_launch_skd(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                    torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid, int64_t cq,
                    int64_t nn, torch::Tensor ws, torch::Tensor ctl) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), E = cnt.size(0);
  TORCH_CHECK((K / 128) % cq == 0 && cq % 4 == 0 && E <= 32 && (nn == 8 || nn == 16), "ewg_launch_skd: bad cq / E / nn");
  const int smem = EWG_PIPE + 1024 + 16 * 12;
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = ((!gated && pdlw) || (gated && EWG_RP)) ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                      (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                      (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N,
                                      (int)R, K, E, (int)gated, (int)pdlw, (int)cq, ws.data_ptr<float>(), ctl.data_ptr<int>()));
  };
  if (nn == 8) go(ewg_skd<(EWG_WF ? 8 : 4), 8>); else go(ewg_skd<(EWG_WF ? 8 : 4), 16>);
}
torch::Tensor ewg_sk_trace() {
#ifdef EWG_TRACE
  auto t = torch::empty({2, EWGSK_GMAX, 10}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewgsk_tr, sizeof(ewgsk_tr));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
#else
torch::Tensor ewg_sk_trace() { return torch::empty({0}, torch::dtype(torch::kInt64)); }
void ewg_launch_skd(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                    torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid, int64_t cq,
                    int64_t nn, torch::Tensor ws, torch::Tensor ctl) { TORCH_CHECK(false, "ewg_launch_skd needs an EWG_SKX build"); }
void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                   torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid) {
  TORCH_CHECK(false, "ewg_launch_sk needs an EWG_SKX build");
}
#endif
static void ewg_launch_impl(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0, float* ssq, const float* ssq_nw) {
  CUtensorMap map;
  memcpy(&map, wmap.data_ptr(), sizeof(map));
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1);
  const int E = cnt.size(0);
  TORCH_CHECK(!EWG_SU || (K / 128) % 4 == 0, "EWG_SU: K / 128 must be a multiple of 4");
  int smem = (mode == 2 ? EWG_PIPE_W : mode ? EWG_PIPE_S : EWG_PIPE) + 1024 + 16 * 12;
  const int wg = mode == 2 ? 1 : 2;
  const int cbx = N / ((gated ? 32 : 64) * wg) / EWG_CPB;
  dim3 grid(cbx, tiles);
  int* done = ctl.numel() ? ctl.data_ptr<int>() : nullptr;
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = dim3(128 * (1 + wg)); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = ((!gated && (done || pdlw)) || (gated && EWG_RP)) ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                      (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                      (const uint8_t*)Sc.data_ptr(), (const float*)gs.data_ptr<float>(),
                                      (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, K, E, (int)gated, done,
                                      (int)need, (int)pdlw, map SSQ_A));
  };
#if EWGPWSPLIT
  if (pw0) {
    if (mode == 2) { if (nbuf == 4) go(ewg_gemm_pw0<4, 2>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 2>); else go(ewg_gemm_pw0<2, 2>); }
    else if (mode == 1) { if (nbuf == 4) go(ewg_gemm_pw0<4, 1>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 1>); else go(ewg_gemm_pw0<2, 1>); }
    else if (nbuf == 4) go(ewg_gemm_pw0<(EWG_WF ? 8 : 4), 0>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 0>); else go(ewg_gemm_pw0<2, 0>);
    return;
  }
#else
  TORCH_CHECK(!pw0, "expert_wgs: pw0 needs an EWG_PW_MIN_T build");
#endif
  if (mode == 2) { if (nbuf == 4) go(ewg_gemm<4, 2>); else if (nbuf == 3) go(ewg_gemm<3, 2>); else go(ewg_gemm<2, 2>); }
  else if (mode == 1) { if (nbuf == 4) go(ewg_gemm<4, 1>); else if (nbuf == 3) go(ewg_gemm<3, 1>); else go(ewg_gemm<2, 1>); }
  else if (nbuf == 4) go(ewg_gemm<(EWG_WF ? 8 : 4), 0>); else if (nbuf == 3) go(ewg_gemm<3, 0>); else go(ewg_gemm<2, 0>);
}
void ewg_launch_pw(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0) {
  ewg_launch_impl(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, pw0, nullptr, nullptr);
}
// EWG_SSQ (moe18): ewg_launch_pw + the GEMM2 sum-of-squares buffer ssq [rows, N / 16] and the norm weight nw [N] (fp32)
void ewg_launch_ss(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0, torch::Tensor ssq, torch::Tensor nw) {
  TORCH_CHECK(EWG_SSQ, "ewg_launch_ss needs an EWG_SSQ build");
  ewg_launch_impl(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, pw0,
                  ssq.data_ptr<float>(), nw.data_ptr<float>());
}
void ewg_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap) {
  ewg_launch_pw(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, 0);
}
__global__ void __launch_bounds__(1024) ewg_route_k(const int* __restrict__ ids, int* __restrict__ tok, int* __restrict__ cnt,
                                                    int* __restrict__ pos, int M8, int CAP, int NL) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __shared__ int wsum[32];
  const int e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int base = 0;
  for (int i0 = 0; i0 < M8; i0 += blockDim.x) {
    const int i = i0 + threadIdx.x;
    const int id = i < M8 ? ids[i] : -1;
    const bool hit = id == e;
    const unsigned b = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    int off = base, tot = 0;
    for (int w = 0; w < nw; ++w) { const int v = wsum[w]; tot += v; if (w < warp) off += v; }
    if (hit) { const int p = off + __popc(b & ((1u << lane) - 1)); tok[e * CAP + p] = i >> 3; pos[i] = e * CAP + p; }
    if (e == 0 && i < M8 && (id < 0 || id >= NL)) pos[i] = -1;
    base += tot;
    __syncthreads();
  }
  if (threadIdx.x == 0) cnt[e] = base;
}
void ewg_route(torch::Tensor ids, torch::Tensor tok, torch::Tensor cnt, torch::Tensor pos) {
  const int M8 = ids.numel(), E = cnt.size(0), CAP = tok.size(1);
  const int th = M8 >= 1024 ? 1024 : (M8 + 31) / 32 * 32;
  ewg_route_k<<<E, th, 0, c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), tok.data_ptr<int>(), cnt.data_ptr<int>(),
                                                              pos.data_ptr<int>(), M8, CAP, E);
  C10_CUDA_CHECK(cudaGetLastError());
}
#if EWG_FP
#if EWG_FP_TR
__device__ unsigned long long ewg_fp_tr[1024][5];
#define FPTR(i) if (tid == 0) { unsigned long long tt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt)); ewg_fp_tr[t][i] = tt; }
#else
#define FPTR(i)
#endif
template <int CPT, int F32 = 0>
__global__ void __launch_bounds__(4096 / CPT) ewg_post_g(const __grid_constant__ FoldArgs f, const void* __restrict__ yp,
                                                          const int* __restrict__ cntp, int spl, int nl, int cap) {
  // F32 2 (MIX): y bf16, f.ssq = y32; rows >= thr (first row of the first split tile, from cnt as ewg_prs) from y32
  int thr = 0x7fffffff;
#if EWGPDET
  int tbx = 0, tsx = 0;
#endif
  if constexpr (F32 == 2) {
    const int ln = threadIdx.x & 31, n = ln < nl ? cntp[ln] : 0, nt = (n + 7) / 8;
    int inc = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y_ = __shfl_up_sync(0xffffffffu, inc, o); if (ln >= o) inc += y_; }
    const int NTL = __shfl_sync(0xffffffffu, inc, 31), NSP = spl < 0 ? NTL : min(NTL, (spl + 31) / 32), ts = NTL - NSP;
    const unsigned h = __ballot_sync(0xffffffffu, inc > ts);
    if (h) { const int e = __ffs(h) - 1; thr = e * cap + (ts - __shfl_sync(0xffffffffu, inc - nt, e)) * 8; }
#if EWGPDET
    tbx = inc - nt; tsx = ts;
#endif
  }
  const __nv_bfloat16* y = (const __nv_bfloat16*)yp;
  constexpr int N = 4096, NW = N / CPT / 32;
  using V = typename std::conditional<CPT == 4, uint2, uint4>::type;
  constexpr int NV = CPT == 4 ? 1 : CPT / 8;
  __shared__ float red[NW][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * CPT, warp = tid >> 5, lane = tid & 31;
  float nw[CPT];
#pragma unroll
  for (int j = 0; j < CPT; j += 4) { const float4 w4 = __ldg((const float4*)(f.nw + c + j)); nw[j] = w4.x; nw[j + 1] = w4.y; nw[j + 2] = w4.z; nw[j + 3] = w4.w; }
  int ps[8];
  float wt[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; }
  const int tid_ = tid;
  { const int tid = tid_; FPTR(0) }
#if EWGPOSTLD
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  { const int tid = tid_; FPTR(1) }
  V yv[8][NV];
  if constexpr (F32 == 2) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= thr) {
        __nv_bfloat162* yb = (__nv_bfloat162*)&yv[s][0];
#if EWGPDET
        const int e_ = ps[s] / cap, r_ = ps[s] - e_ * cap;
        const int ci = (__shfl_sync(0xffffffffu, tbx, e_) + r_ / 8 - tsx) * 8 + (r_ & 7);
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          float4 v4 = __ldcg((const float4*)((const float*)f.ssq + (size_t)ci * N + c) + k);
#pragma unroll
          for (int ks = 1; ks < EWG_PRS_SK9; ++ks) {
            const float4 w4 = __ldcg((const float4*)((const float*)f.ssq + ((size_t)ks * EWGPD_ROWS + ci) * N + c) + k);
            v4.x += w4.x; v4.y += w4.y; v4.z += w4.z; v4.w += w4.w;
          }
#else
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          const float4 v4 = __ldcg((const float4*)((const float*)f.ssq + (size_t)ps[s] * N + c) + k);
#endif
          yb[2 * k] = __floats2bfloat162_rn(v4.x, v4.y); yb[2 * k + 1] = __floats2bfloat162_rn(v4.z, v4.w);
        }
      } else if (ps[s] >= 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) yv[s][k] = __ldcg((const V*)(y + (size_t)ps[s] * N + c) + k);
      }
  } else if constexpr (F32) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= 0) {
        __nv_bfloat162* yb = (__nv_bfloat162*)&yv[s][0];
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          const float4 v4 = __ldcg((const float4*)((const float*)yp + (size_t)ps[s] * N + c) + k);
          yb[2 * k] = __floats2bfloat162_rn(v4.x, v4.y); yb[2 * k + 1] = __floats2bfloat162_rn(v4.z, v4.w);
        }
      }
  } else {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= 0)
#pragma unroll
        for (int k = 0; k < NV; ++k) yv[s][k] = __ldcg((const V*)(y + (size_t)ps[s] * N + c) + k);
  }
  float z[8][CPT], q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    q[s] = 0.f;
    if (ps[s] >= 0) {
      const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s][0];
#pragma unroll
      for (int j = 0; j < CPT; ++j) {
        z[s][j] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw[j]));
        q[s] += z[s][j] * z[s][j];
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q[s] += __shfl_xor_sync(0xffffffffu, q[s], o);
      if (lane == 0) red[warp][s] = q[s];
    }
  }
  __syncthreads();
  float o[CPT];
#pragma unroll
  for (int j = 0; j < CPT; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
#pragma unroll
      for (int j = 0; j < CPT; ++j) o[j] += z[s][j] * r;
    }
  V ov[NV];
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov[0];
#pragma unroll
  for (int j = 0; j < CPT / 2; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
#pragma unroll
  for (int k = 0; k < NV; ++k) ((V*)(f.out + (size_t)t * N + c))[k] = ov[k];
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  { const int tid = tid_; FPTR(4) }
}
template <int MINB>
__global__ void __launch_bounds__(512, MINB) ewg_post_l3(const __grid_constant__ FoldArgs f, const void* __restrict__ yp) {
  const __nv_bfloat16* y = (const __nv_bfloat16*)yp;
  constexpr int N = 4096, CPT = 8, NW = 16;
  __shared__ float red[NW][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * CPT, warp = tid >> 5, lane = tid & 31;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int ps[8];
  float wt[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; }
  FPTR(0)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  FPTR(1)
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
  const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      __nv_bfloat16* yh = (__nv_bfloat16*)&yv[s];
      float q = 0.f;
#pragma unroll
      for (int j = 0; j < CPT; ++j) {
        const __nv_bfloat16 zb = __float2bfloat16_rn(__bfloat162float(yh[j]) * nw[j]);
        const float z = __bfloat162float(zb);
        q += z * z;
        yh[j] = zb;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
      if (lane == 0) red[warp][s] = q;
    }
  }
  __syncthreads();
  float o[CPT];
#pragma unroll
  for (int j = 0; j < CPT; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
      const __nv_bfloat16* zh = (const __nv_bfloat16*)&yv[s];
#pragma unroll
      for (int j = 0; j < CPT; ++j) o[j] += __bfloat162float(zh[j]) * r;
    }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < CPT / 2; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  FPTR(4)
}
torch::Tensor ewg_fp_trace() {
#if EWG_FP_TR
  auto o = torch::empty({1024, 5}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(o.data_ptr(), ewg_fp_tr, sizeof(ewg_fp_tr));
  return o;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt) {
  const bool f32 = y.scalar_type() == torch::kFloat32;
  TORCH_CHECK(fout.size(1) == 4096 && (!f32 || cpt == 8), "ewg_post_gdc: H 4096; fp32 y with cpt 8");
  FoldArgs fp{nullptr, nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(), (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0)); pc.blockDim = dim3(4096 / cpt); pc.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  pc.attrs = at; pc.numAttrs = 1;
  const void* yp = y.data_ptr();
  if (f32) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8, 1>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 4) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<4>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 16) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<16>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 201) { pc.blockDim = dim3(512); C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_l3<1>, fp, yp)); }
  else if (cpt == 202) { pc.blockDim = dim3(512); C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_l3<2>, fp, yp)); }
  else TORCH_CHECK(false, "ewg_post_gdc: cpt 4, 8 or 16");
}
void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps) {
  FoldArgs fp{y32.data_ptr<float>(), nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(), (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0)); pc.blockDim = dim3(4096 / 8); pc.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  pc.attrs = at; pc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8, 2>, fp, (const void*)y.data_ptr(), (const int*)cnt.data_ptr<int>(), (int)spl, (int)cnt.size(0), (int)fout.size(0)));
}
#else
void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps) { TORCH_CHECK(false, "EWG_FP build"); }
torch::Tensor ewg_fp_trace() { return torch::empty({0}, torch::dtype(torch::kInt64)); }
void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt) {
  TORCH_CHECK(false, "ewg_post_gdc needs an EWG_FP build");
}
#endif
#if EWG_FP == 1
__global__ void __launch_bounds__(256) ewg_post_fp(const __grid_constant__ FoldArgs f, const __nv_bfloat16* __restrict__ y,
                                                   int N, int CB) {
  __shared__ float rs[8];
  __shared__ int ps[8];
  const int t = blockIdx.x, tid = threadIdx.x, c = (blockIdx.y * blockDim.x + tid) * 8;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int p = -1;
  if (tid < 8) { p = f.pos[t * 8 + tid]; ps[tid] = p; }
  const int np = __syncthreads_count(tid < 8 && p >= 0);
  if (EWG_FP_T && tid == 0 && np) {
    const int target = np * CB;
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ewg_fp_cnt + t) : "memory");
      if (v >= target) break;
      __nanosleep(32);
    }
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, G = N / 16;
  for (int s = warp; s < 8; s += blockDim.x >> 5) {
    const int q_p = ps[s];
    float q = 0.f;
    if (q_p >= 0)
      for (int k = lane * 4; k < G; k += 128) {
        const float4 z = __ldcg((const float4*)(f.ssq + (size_t)q_p * G + k));
        q += (z.x + z.y) + (z.z + z.w);
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (lane == 0) rs[s] = q_p >= 0 ? f.wts[t * 8 + s] * rsqrtf(q / N + f.eps) : 0.f;
  }
  __syncthreads();
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
  const float nw8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s];
    const float r = rs[s];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] += __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw8[j])) * r;
  }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < 4; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
  if (EWG_FP_T && np) {
    __syncthreads();
    if (tid == 0 && atomicAdd(ewg_fp_fin + t, 1) == (int)gridDim.y - 1) { ewg_fp_fin[t] = 0; ewg_fp_cnt[t] = 0; }
  }
}
// EWG_FP_C=1: one 512-thread CTA per token (8 features per thread), full rows, so no GEMM2 sums of squares (ewg_gemm_fp<2>
template <int GDC>
__global__ void __launch_bounds__(512) ewg_post_fp1(const __grid_constant__ FoldArgs f, const __nv_bfloat16* __restrict__ y,
                                                    int CB) {
  constexpr int N = 4096;
  __shared__ float red[16][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * 8, warp = tid >> 5, lane = tid & 31;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int ps[8];
  float wt[8];
  int np = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; np += ps[s] >= 0; }
  FPTR(0)
  if (GDC) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  } else {
    if (EWG_FP_T && tid == 0 && np) {
      const int target = np * CB;
      int v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ewg_fp_cnt + t) : "memory");
        if (v >= target) break;
        __nanosleep(32);
      }
    }
    __syncthreads();
  }
  FPTR(1)
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
#if EWG_FP_TR
  if (tid == 0) { unsigned k = yv[0].x ^ yv[7].w; asm volatile("" :: "r"(k)); }
#endif
  FPTR(2)
  const float nw8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float z[8][8], q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    q[s] = 0.f;
    if (ps[s] >= 0) {
      const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        z[s][j] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw8[j]));
        q[s] += z[s][j] * z[s][j];
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q[s] += __shfl_xor_sync(0xffffffffu, q[s], o);
    }
  }
  if (lane < 8) {
    float qq = q[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) if (lane == s) qq = q[s];
    red[warp][lane] = qq;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] += z[s][j] * r;
    }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < 4; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  FPTR(3)
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  FPTR(4)
  if (!GDC && EWG_FP_T && tid == 0 && np) ewg_fp_cnt[t] = 0;
}
template <int FP>
__global__ void __launch_bounds__(128 * (1 + Cfg<2>::WG), Cfg<2>::CTAS) ewg_gemm_fp(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ FoldArgs fp, int M) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  ewg_body<4, 2, EWG_PW, FP>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw, (int)blockIdx.y,
                            blockIdx.x, blockIdx.y * gridDim.x + blockIdx.x, &wmap, &fp);
}
void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                   torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t tiles,
                   int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos,
                   torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl) {
  TORCH_CHECK(nbuf == 4 && !EWG_SSQ && !EWG_TS && EWG_CPB == 1 && fout.size(0) <= 1024 && N == 4096, "ewg_launch_fp: unsupported build");
  CUtensorMap map;
  memcpy(&map, wmap.data_ptr(), sizeof(map));
  FoldArgs fp{ssq.data_ptr<float>(), nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(),
              (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), E = cnt.size(0), smem = EWG_PIPE_W + 1024 + 16 * 12;
  auto kern = pchunks == 1 ? ewg_gemm_fp<2> : ewg_gemm_fp<1>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, tiles); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdlw ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                    (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                    (const uint8_t*)Sc.data_ptr(), (const float*)gs.data_ptr<float>(),
                                    (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, K, E, 0, (int*)nullptr,
                                    0, (int)pdlw, map, fp, (int)fout.size(0)));
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0), pchunks); pc.blockDim = dim3(N / 8 / pchunks); pc.stream = st;
  at[0].val.programmaticStreamSerializationAllowed = ppdl ? 1 : 0;
  pc.attrs = at; pc.numAttrs = 1;
  if (pchunks == 1) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_fp1<0>, fp, (const __nv_bfloat16*)out.data_ptr(), (int)N / 64));
  else C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_fp, fp, (const __nv_bfloat16*)out.data_ptr(), (int)N, (int)(N / 64)));
}
#else
void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                   torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t tiles,
                   int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos,
                   torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl) {
  TORCH_CHECK(false, "ewg_launch_fp needs an EWG_FP build");
}
#endif
#if EWG_PRS
template <int NB, int SKT, int BTW = EWG_PRS_BT>
__global__ void __launch_bounds__(384, EWG_CTAS) ewg_prs(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int* tk, const uint8_t* __restrict__ Wc2, const float* __restrict__ gs2,
    __nv_bfloat16* __restrict__ out2, int N2, int* done, float* __restrict__ y32, int spl, int etk) {
  if (EWG_RP) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int tk0 = 0;
  if (etk && threadIdx.x == 0) tk0 = atomicAdd(tk, 1);
  const int ln = threadIdx.x & 31;
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BTW - 1) / BTW;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
  const int CB = N / 64, RG = R / 64, NK = K / 128;
  const int NTL = __shfl_sync(0xffffffffu, inc, 31), T1 = NTL * CB, CB2 = N2 / 128;
  const int NSP = SKT == 1 || spl < 0 ? NTL : min(NTL, (spl + CB2 - 1) / CB2), NWH = (NTL - NSP) * CB2;
  const int T = EWG_PRS == 3 ? T1 + NWH + NSP * CB2 * SKT : T1;
  if (EWG_PRS == 3 && SKT > 1 && blockIdx.x == 0 && threadIdx.x < 32) {
    const int ts_ = NTL - NSP;
    const unsigned h_ = __ballot_sync(0xffffffffu, inc > ts_);
    int thr_ = 0x7fffffff;
    if (h_) { const int e_ = __ffs(h_) - 1; thr_ = e_ * CAP + (ts_ - __shfl_sync(0xffffffffu, inc - nt, e_)) * BTW; }
    (void)thr_;
  }
  if (!etk && (int)blockIdx.x >= T) {
    if (EWG_PRS >= 2 && threadIdx.x == 0 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) {
      tk[0] = 0; tk[1] = 0;
      if (EWG_PRS == 3) for (int i = 0; i < NTL; ++i) done[i] = 0;
    }
    return;
  }
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = raw + ((1024 - (raw & 1023)) & 1023);
  const uint32_t full0 = sbase + Cfg<0>::PIPE, empty0 = full0 + 8 * 12;
  volatile int* itq = (volatile int*)(smem_raw + (sbase - raw) + Cfg<0>::PIPE + 192);
  const int t = threadIdx.x;
  constexpr int PWP = EWG_PW ? EWG_PW : 4;
  if (t == 0) {
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * PWP + 1); mbar_init(empty0 + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (etk) itq[5] = tk0;
  }
  __syncthreads();
  constexpr int PN = EWG_PRS_N;
  constexpr int RNW = BTW > 8 ? 16 : PN;
  static_assert(BTW <= 8 || (BTW == 16 && PN == 8 && SKT == 1), "EWG_PRS_BT9 16: N = 8 items, no GEMM2 split-K");
  using G8 = Geo<RNW, 0>;
#if EWG_IOR
#define PRS_TC_                                                                                                    \
    const unsigned hio_ = __ballot_sync(0xffffffffu, inc * cbn > ii);                                              \
    const int eio_ = __ffs(hio_) - 1;                                                                              \
    const int ntE_ = __shfl_sync(0xffffffffu, nt, eio_), tbE_ = __shfl_sync(0xffffffffu, inc, eio_) - ntE_;        \
    const int jio_ = ii - tbE_ * cbn;                                                                              \
    const int cb = jio_ / ntE_, tile = tbE_ + (jio_ - cb * ntE_);
#else
#define PRS_TC_ const int tile = ii / cbn, cb = ii - tile * cbn;
#endif
#define PRS_ITEM_                                                                                                  \
    const bool g2 = EWG_PRS == 3 && it >= T1;                                                                      \
    const int r2_ = it - T1, sp = g2 && r2_ >= NWH;                                                                \
    const int cbn = g2 ? CB2 : CB, ii = !g2 ? it : sp ? NWH + (r2_ - NWH) / SKT : r2_;                      \
    const int ks = sp ? (r2_ - NWH) % SKT : 0;                                                              \
    PRS_TC_                                                                                                        \
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);                                                   \
    const int e = __ffs(hit) - 1;                                                                                  \
    const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BTW, n_e = __shfl_sync(0xffffffffu, n, e);      \
    const int nvalid = min(BTW, n_e - c0);                                                                          \
    const int g0 = e * (g2 ? N2 / 64 : RG) + 2 * cb, nk = g2 ? N / 128 / (sp ? SKT : 1) : NK;                            \
    const uint8_t* pk = (g2 ? Wc2 : Wc) + (((size_t)(g0 >> 1) * (g2 ? N / 128 : NK)) * 2 + 2 * ks * nk) * GRB; \
    Args a{g2 ? out + ks * nk * 128 : X, tok, pk, pk, Sc, Sc, e * CAP + c0, nk, g2 ? N : K, g2 ? 0 : 1, nullptr, tile, 0,          \
           (int)blockIdx.x, Wc, nullptr, 0};
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<0>::PREG));
    if (t >= 32 * PWP) return;
#ifdef EWG_TRACE
    if (t == 0) ewg_tr[1][blockIdx.x][9] = 0;
#endif
    int it = blockIdx.x;
    int a_nk = NK, nclaim = 0;
    unsigned long long tdm = 0;
    if (EWG_PRS == 3) {
      if (!etk) {
        if (t == 0) itq[5] = atomicAdd(tk, 1);
        asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
      }
      it = itq[5];
    }
#pragma unroll 1
    for (int gc = 0, j = 0;; gc += a_nk, ++j) {
      if (EWG_PRS >= 2 && t == 0) itq[j & 3] = it < T ? it : -1;
      if (it >= T) {
        if (EWG_PRS >= 2) {
          const int st = gc % G8::STAGES;
          if (gc >= G8::STAGES) mbar_wait(empty0 + 8 * st, ((gc / G8::STAGES) & 1) ^ 1);
          mbar_arrive(full0 + 8 * st);
          if (t == 0) {
            mbar_arrive(full0 + 8 * st);
            if (EWG_PRS == 2 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) { tk[0] = 0; tk[1] = 0; }
          }
        }
        break;
      }
      {
#ifdef EWG_TRACE
        if (t == 0 && it < 8192) ewg_it[it][5] = gtime();
#endif
        PRS_ITEM_
        a_nk = nk;
        int prei = 0;
        if (g2 && (EWG_PRS_WF == 1 || EWG_PRS_WF == 2 || EWG_PRS_WF == 4)) {
          prei = min(nk, G8::STAGES);
          if (t == 0) {
            int st = gc % G8::STAGES;
            uint32_t ph = (gc / G8::STAGES) & 1;
            const uint8_t* w = pk;
            for (int c = 0; c < prei; ++c) {
              if (EWG_PRS_WF == 4 && gc + c >= G8::STAGES && !mbar_test(empty0 + 8 * st, ph ^ 1)) { prei = c; break; }
              if (gc + c >= G8::STAGES) mbar_wait(empty0 + 8 * st, ph ^ 1);
              const uint32_t br = full0 + 8 * st;
              mbar_expect(br, 2 * GRB);
              bulk(sbase + st * G8::STAGE + G8::XS, w, 2 * GRB, br, evf_pol());
              w += 2 * GRB;
              if (++st == G8::STAGES) { st = 0; ph ^= 1; }
            }
            if (EWG_PRS_WF == 4) itq[6] = prei;
          }
        }
        if (g2 && EWG_PRS_WF != 2 && EWG_PRS_WF != 3) {
#ifdef EWG_TRACE
          const unsigned long long w0_ = gtime();
#endif
          if (t == 0 && !(EWG_PRS_DM && tile < 64 && ((tdm >> tile) & 1))) {
            while (ld_acquire(done + tile) < CB) __nanosleep(64);
            if (tile < 64) tdm |= 1ull << tile;
          }
#ifdef EWG_TRACE
          if (t == 0) ewg_tr[1][blockIdx.x][11] += gtime() - w0_;
          if (t == 0 && it < 8192) ewg_it[it][6] = gtime();
#endif
          asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
#ifdef EWG_TRACE
          if (t == 0 && it < 8192) ewg_it[it][7] = gtime();
#endif
        }
        if (g2 && EWG_PRS_WF == 4) prei = itq[6];
#ifdef EWG_TRACE
        unsigned long long* its_ = it < 8192 ? ewg_it[it] : nullptr;
#else
        unsigned long long* its_ = nullptr;
#endif
        if constexpr (BTW > 8) {
          if (nvalid > 8) producer<16, 0, PWP, RNW>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
          else producer<8, 0, PWP, RNW>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
        } else
        producer<PN, 0, PWP>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
      }
      if (EWG_PRS >= 2) {
#ifdef EWG_TRACE
        const unsigned long long c0_ = gtime();
#endif
        if (t == 0) itq[4 + (j & 1)] = (EWG_PRS_CL ? nclaim : atomicAdd(tk, 1)) + (EWG_PRS == 3 ? 0 : (int)gridDim.x);
#ifdef EWG_TRACE
        if (t == 0) { (void)*(volatile int*)&itq[4 + (j & 1)]; ewg_tr[1][blockIdx.x][10] += gtime() - c0_; }
#endif
        asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
        it = itq[4 + (j & 1)];
      } else {
        it += gridDim.x;
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<0>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
#ifdef EWG_TRACE
  if (ct == 0) { ewg_tr[1][blockIdx.x][0] = gtime(); ewg_tr[1][blockIdx.x][11] = 0; ewg_tr[1][blockIdx.x][10] = 0; ewg_tr[1][blockIdx.x][8] = 0; uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); ewg_tr[1][blockIdx.x][12] = sm; }
#endif
  int it = blockIdx.x, a_nk = NK;
#pragma unroll 1
  for (int gc = 0, j = 0;; gc += a_nk, ++j) {
    if (EWG_PRS >= 2) {
#ifdef EWG_TRACE
      const unsigned long long q0_ = gtime();
#endif
      mbar_wait(full0 + 8 * (gc % G8::STAGES), (gc / G8::STAGES) & 1);
#ifdef EWG_TRACE
      if (ct == 0 && j > 0) ewg_tr[1][blockIdx.x][8] += gtime() - q0_;
#endif
      it = itq[j & 3];
      if (it < 0) break;
#ifdef EWG_TRACE
      if (ct == 0 && it < 8192) { ewg_it[it][2] = gtime(); ewg_it[it][4] = blockIdx.x | ((unsigned long long)j << 16); }
#endif
    } else if (it >= T) break;
    PRS_ITEM_
    constexpr int ACN = BTW > 8 ? NCh<16, false>::C * 8 : NCh<PN, PN == 16>::C * PN / 2;
    float acc[ACN];
#pragma unroll
    for (int i = 0; i < ACN; ++i) acc[i] = 0.f;
    a_nk = nk;
#ifdef EWG_TRACE
#define PRS_CTS_ (ct == 0 && it < 8192) ? ewg_st[it][2] : nullptr
#else
#ifndef PRS_CTS_
#define PRS_CTS_ nullptr
#endif
#endif
    if constexpr (BTW > 8) {
      if (nvalid > 8)
        consumer<16, NB, 0, false, RNW>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                                        G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
      else
        consumer<8, NB, 0, false, RNW>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                                       G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
    } else
    consumer<PN, NB, 0, PN == 16>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                       G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
#undef PRS_CTS_
    if (g2 && SKT > 1 && sp) {
      const float gsc2 = gs2[e] * (EWG_SR ? 4194304.0f : 67108864.0f);
#pragma unroll
      for (int u = 0; u < PN / 4; ++u) {
        const int tk = 8 * (u >> 1) + 2 * q4 + (u & 1);
        if (tk < nvalid) {
#if EWGPDET
          float* yp = y32 + ((size_t)ks * EWGPD_ROWS + (tile - (NTL - NSP)) * BTW + tk) * N2 + cb * 128 + 64 * wg + 16 * v + 2 * g;
          const int ia = 4 * (u >> 1) + (u & 1);
          *(float2*)yp = make_float2(acc[ia] * gsc2, acc[ia + 2] * gsc2);
#else
          float* yp = y32 + (size_t)(a.slot0 + tk) * N2 + cb * 128 + 64 * wg + 16 * v + 2 * g;
          const int ia = 4 * (u >> 1) + (u & 1);
          if (sp) { atomicAdd(yp, acc[ia] * gsc2); atomicAdd(yp + 1, acc[ia + 2] * gsc2); }
          else *(float2*)yp = make_float2(acc[ia] * gsc2, acc[ia + 2] * gsc2);
#endif
        }
      }
    } else if constexpr (BTW > 8) {
      const float gsc_ = (g2 ? gs2[e] : gs[e]) * (EWG_SR ? 4194304.0f : 67108864.0f);
      __nv_bfloat16* o_ = g2 ? out2 : out;
      const int n_ = g2 ? N2 : N, c_ = g2 ? cb * 128 : cb * 64;
      if (nvalid > 8) epi<16>(acc, a, gsc_, o_, n_, c_, nvalid, wg, v, g, q4);
      else epi<8>(acc, a, gsc_, o_, n_, c_, nvalid, wg, v, g, q4);
    } else if (g2) epi<PN>(acc, a, gs2[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out2, N2, cb * 128, nvalid, wg, v, g, q4);
    else epi<PN>(acc, a, gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out, N, cb * 64, nvalid, wg, v, g, q4);
    if (EWG_PRS == 3 && !g2) {
      if (!EWGPDET && SKT > 1 && tile >= NTL - NSP && ct < 16 * PN && (ct >> 4) < nvalid)
        *(float4*)(y32 + (size_t)(a.slot0 + (ct >> 4)) * N2 + cb * 64 + (ct & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (!EWG_PRS_F1) __threadfence();
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (ct == 0) { if (EWG_PRS_F1) __threadfence(); atomicAdd(done + tile, 1); }
    }
#ifdef EWG_TRACE
    if (ct == 0 && j < 7) ewg_tr[1][blockIdx.x][1 + j] = gtime() | ((unsigned long long)g2 << 62);
    if (ct == 0 && it < 8192) ewg_it[it][3] = gtime();
    if (ct == 0) ewg_tr[1][blockIdx.x][13] = j + 1;
#endif
    if (EWG_PRS < 2) it += gridDim.x;
  }
  if (EWG_PRS == 3 && ct == 0 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) {
    tk[0] = 0; tk[1] = 0;
    for (int i = 0; i < NTL; ++i) done[i] = 0;
  }
#undef PRS_ITEM_
#undef PRS_TC_
}
void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                    torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid,
                    torch::Tensor tk, torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done,
                    torch::Tensor y32, int64_t spl, int64_t etk) {
  const int sk = CAP <= 8 ? EWG_PRS_SK : EWG_PRS_SK9;
  auto st = c10::cuda::getCurrentCUDAStream();
  const int smem = EWG_PIPE + 1024 + 16 * 12 + 64;
  TORCH_CHECK(!EWG_SU || ((X.size(1) / 128) % 4 == 0 && (out.size(1) / 128 / sk) % 4 == 0),
              "EWG_SU: every item's stage count must be a multiple of 4");
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = EWG_RP ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
        (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(), (const uint8_t*)Sc.data_ptr(),
        (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, (int)X.size(1),
        (int)cnt.size(0), tk.data_ptr<int>(), (const uint8_t*)Wc2.data_ptr(), (const float*)gs2.data_ptr<float>(),
        (__nv_bfloat16*)out2.data_ptr(), (int)out2.size(1), done.data_ptr<int>(), y32.data_ptr<float>(), (int)spl, (int)etk));
  };
  if (CAP > 8 && EWG_PRS_BT9 != EWG_PRS_BT) {
    TORCH_CHECK(nbuf == 4, "EWG_PRS_BT9: nbuf 4 only");
    go(ewg_prs<4, EWG_PRS_SK9, EWG_PRS_BT9>);
  } else
  if (sk == EWG_PRS_SK) { if (nbuf == 4) go(ewg_prs<4, EWG_PRS_SK>); else if (nbuf == 3) go(ewg_prs<3, EWG_PRS_SK>); else go(ewg_prs<2, EWG_PRS_SK>); }
  else { if (nbuf == 4) go(ewg_prs<4, EWG_PRS_SK9>); else if (nbuf == 3) go(ewg_prs<3, EWG_PRS_SK9>); else go(ewg_prs<2, EWG_PRS_SK9>); }
}
#else
void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                    torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid,
                    torch::Tensor tk, torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done,
                    torch::Tensor y32, int64_t spl, int64_t etk) {
  TORCH_CHECK(false, "built without EWG_PRS");
}
#endif
torch::Tensor ewg_make_map(torch::Tensor buf, int64_t box_rows, int64_t promo) {
  auto out = torch::zeros({(int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8));
  CUtensorMap* m = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  const cuuint64_t rows = buf.numel() * buf.element_size() / 1024;
  cuuint64_t gdim[2] = {256, rows}, gstride[1] = {1024};
  cuuint32_t box[2] = {256, (cuuint32_t)box_rows}, es[2] = {1, 1};
  const CUtensorMapL2promotion pr = promo == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                  : promo == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUresult r = cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, buf.data_ptr(), gdim, gstride, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, pr,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "ewg_make_map: cuTensorMapEncodeTiled failed ", (int)r);
  return out;
}
torch::Tensor ewg_trace() {
#ifdef EWG_TRACE
  auto t = torch::empty({2, 8192, 14}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_tr, sizeof(ewg_tr));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
torch::Tensor ewg_items() {
#ifdef EWG_TRACE
  auto t = torch::empty({8192, 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_it, sizeof(ewg_it));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
torch::Tensor ewg_stages() {
#ifdef EWG_TRACE
  auto t = torch::empty({8192, 3, 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_st, sizeof(ewg_st));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
std::vector<int64_t> ewg_attrs() {
  cudaFuncAttributes f, w;
  cudaFuncGetAttributes(&f, ewg_gemm<4, 0>);
  cudaFuncGetAttributes(&w, ewg_gemm<4, 2>);
  return {f.numRegs, (int64_t)f.localSizeBytes, w.numRegs, (int64_t)w.localSizeBytes};
}"""
_EWG_PIPE = int(os.environ.get("EWG_PIPE", str(104 * 1024)))
_EWG_CTAS = int(os.environ.get("EWG_CTAS", "2"))
_EWG_NB = int(os.environ.get("EWG_NB", "4"))
_EWG_PREG = int(os.environ.get("EWG_PREG", "40"))
_EWG_CREG = int(os.environ.get("EWG_CREG", "96"))
_EWG_SMALL = int(os.environ.get("EWG_SMALL", "0"))
_EWG_PIPE_S = int(os.environ.get("EWG_PIPE_S", str(72 * 1024)))
_EWG_CTAS_S = int(os.environ.get("EWG_CTAS_S", "3"))
_EWG_PREG_S = int(os.environ.get("EWG_PREG_S", "24"))
_EWG_CREG_S = int(os.environ.get("EWG_CREG_S", "72"))
_EWG_W1 = int(os.environ.get("EWG_W1", "64"))
_EWG_W1_MIN = int(os.environ.get("EWG_W1_MIN", "9"))
_EWG_W1_2 = int(os.environ.get("EWG_W1_2", "0"))
_EWG_PDL2 = int(os.environ.get("EWG_PDL2", "1"))
_EWG_PIPE_W = int(os.environ.get("EWG_PIPE_W", "54272"))
_EWG_CTAS_W = int(os.environ.get("EWG_CTAS_W", "4"))
_EWG_PREG_W = int(os.environ.get("EWG_PREG_W", "32"))
_EWG_CREG_W = int(os.environ.get("EWG_CREG_W", "96"))
_EWG_S_N8 = int(os.environ.get("EWG_S_N8", "0"))
_EWG_PF = int(os.environ.get("EWG_PF", "0"))
_EWG_PFJ = int(os.environ.get("EWG_PFJ", "5"))
_EWG_SD = int(os.environ.get("EWG_SD", "0"))
_EWG_S8 = int(os.environ.get("EWG_S8", "0"))
_EWG_N8 = int(os.environ.get("EWG_N8", "1"))
_EWG_NC = [int(c) for c in os.environ.get("EWG_NC", "4211")]
_EWG_PDLPF = int(os.environ.get("EWG_PDLPF", "0"))
_EWG_PDL = int(os.environ.get("EWG_PDL", "0"))
_EWG_RELF = int(os.environ.get("EWG_RELF", "0"))
_EWG_NOCTL = torch.empty(0, dtype=torch.int32)
_EWG_G = int(os.environ.get("EWG_G", "1"))
_EWG_UNR = int(os.environ.get("EWG_UNR", "4"))
_EWG_EVF = int(os.environ.get("EWG_EVF", "1"))
_EWG_DRY = int(os.environ.get("EWG_DRY", "0"))
_EWG_PACK = int(os.environ.get("EWG_PACK", "1"))
_EWG_TMA = int(os.environ.get("EWG_TMA", "0"))
_EWG_NOMAP = torch.zeros(128, dtype=torch.uint8)
_EWG_RPROBE = int(os.environ.get("EWG_RPROBE", "0"))
_EWG_COOP = int(os.environ.get("EWG_COOP", "0"))
_EWG_MS = int(os.environ.get("EWG_MS", "0"))
_EWG_MS16 = int(os.environ.get("EWG_MS16", "0"))
_EWG_MS_S8 = int(os.environ.get("EWG_MS_S8", "0"))
_EWG_SC2 = int(os.environ.get("EWG_SC2", "0"))
_EWG_TIE = int(os.environ.get("EWG_TIE", "0"))
_EWG_REV = int(os.environ.get("EWG_REV", "0"))
_EWG_PAIR = int(os.environ.get("EWG_PAIR", "0"))
_EWG_HW = int(os.environ.get("EWG_HW", "0"))
_EWG_L2N = int(os.environ.get("EWG_L2N", "0"))
_EWG_SPIN = int(os.environ.get("EWG_SPIN", "0"))
_EWG_TRIG = int(os.environ.get("EWG_TRIG", "0"))
_EWG_PRS = int(os.environ.get("EWG_PRS", "0"))
_EWG_PRS_CL = int(os.environ.get("EWG_PRS_CL", "0"))
_EWG_PRS_SK = int(os.environ.get("EWG_PRS_SK", "1"))
_EWG_PRS_SKT = int(os.environ.get("EWG_PRS_SKT", "0"))
_PRS_SPL8, _PRS_SPL9, _PRS_ETK = -1, -1, 0
_EWG_PRS_DM = int(os.environ.get("EWG_PRS_DM", "1"))
_EWG_PRS_F1 = int(os.environ.get("EWG_PRS_F1", "1"))
_EWG_PRS_WF = int(os.environ.get("EWG_PRS_WF", "0"))
_EWG_PRS_SK9 = int(os.environ.get("EWG_PRS_SK9", "0")) or _EWG_PRS_SK
_EWG_PRS_N = int(os.environ.get("EWG_PRS_N", "8"))
_EWG_PRS_BT = int(os.environ.get("EWG_PRS_BT", "64"))
_EWG_PRS_BT9 = int(os.environ.get("EWG_PRS_BT9", "0"))
_EWG_V3 = int(os.environ.get("EWG_V3", "1"))
_EWG_V3_POS = [(15, 8, 7, 6), (13, 14, 5, 4), (9, 2, 1, 0), (3, 28, 27, 26)]
_EWG_V5 = int(os.environ.get("EWG_V5", "1"))
_EWG_IMAD = int(os.environ.get("EWG_IMAD", "0"))
assert not _EWG_IMAD or _EWG_V5 == 1, "EWG_IMAD repacks v5 words"
_EWG_V3_BF = int(os.environ.get("EWG_V3_BF", "0"))
_EWG_PW = int(os.environ.get("EWG_PW", "1"))
_EWG_WA = int(os.environ.get("EWG_WA", "0"))
_EWG_PDL_MIN = int(os.environ.get("EWG_PDL_MIN", "65"))
_EWG_PDL_MAX = int(os.environ.get("EWG_PDL_MAX", "128"))
_EWG_PW = 0 if _EWG_PDL and not _EWG_WA else _EWG_PW
_EWG_PW_MIN_T = int(os.environ.get("EWG_PW_MIN_T", "0")) if _EWG_PW else 0
_EWG_LX4 = int(os.environ.get("EWG_LX4", "1"))
_EWG_SSQ = int(os.environ.get("EWG_SSQ", "0"))
_EWG_PDLPRE = int(os.environ.get("EWG_PDLPRE", "0"))
_EWG_HP = int(os.environ.get("EWG_HP", "1"))
_EWG_LB = int(os.environ.get("EWG_LB", "1"))
_EWG_SR = int(os.environ.get("EWG_SR", "1"))
_EWG_KP = int(os.environ.get("EWG_KP", "0"))
_EWG_SC6 = int(os.environ.get("EWG_SC6", "0"))
_EWG_TS = int(os.environ.get("EWG_TS", "0"))
_EWG_TS_SL = int(os.environ.get("EWG_TS_SL", "528"))
_EWG_FP = int(os.environ.get("EWG_FP", "0"))
_EWG_FP_T = int(os.environ.get("EWG_FP_T", "1"))
_EWG_POST_LD = int(os.environ.get("EWG_POST_LD", "0"))
_EWG_FP_TR = int(os.environ.get("EWG_FP_TR", "0"))
_EWG_WF = int(os.environ.get("EWG_WF", "0"))
_EWG_FP_CPT = int(os.environ.get("EWG_FP_CPT", "8"))
_EWG_RP = int(os.environ.get("EWG_RP", "0"))
_EWG_NOROUTE = int(os.environ.get("EWG_NOROUTE", "0"))
_EWG_TS_W1 = int(os.environ.get("EWG_TS_W1", "0"))
_EWG_SU = int(os.environ.get("EWG_SU", "2"))
_EWG_PE = int(os.environ.get("EWG_PE", "1"))
_EWG_EAW = int(os.environ.get("EWG_EAW", "4"))
_EWG_EAG = int(os.environ.get("EWG_EAG", "3"))
_EWG_W1R = int(os.environ.get("EWG_W1R", "0"))
_EWG_PRS_DET = int(os.environ.get("EWG_PRS_DET", "0"))
_EWG_SKX = int(os.environ.get("EWG_SKX", "0"))
_EWG_CPB = int(os.environ.get("EWG_CPB", "1"))
_EWG_TB = int(os.environ.get("EWG_TB", "0"))
_EWG_IOR = int(os.environ.get("EWG_IOR", "0"))
_EWG_ORB = int(os.environ.get("EWG_ORB", "0"))
_EWG_PL = int(os.environ.get("EWG_PL", "0"))
_EWG_TRACE = bool(os.environ.get("EWG_TRACE"))
_EWG_MODS = {}
# decw7b: per-T-class compile overrides (see w7/b/apply.py)
_okv = lambda s: {k: int(v) for k, v in (kv.split("=") for kv in s.replace("+", ",").split(",") if "=" in kv)}
_RSNO = _okv(os.environ.get("DL_RSNO", "EWG_PIPE=97280"))
_RSNG2 = os.environ.get("DL_RSNG2", "0") == "1"
_BIGO = _okv(os.environ.get("DL_BIGO", "0"))
_EWG_S8_MAX = int(os.environ.get("EWG_S8_MAX", "0"))
_EWG_S8_ALL = 1 << 16
_EWG_RSN_ANCHORS = (
    ("struct Args {\n", "__device__ const float* ewg_rsn_ss;\nstruct Args {\n"),
    ("""             int g, int q4) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)""", """             int g, int q4) {
  float rsn[NN / 4];  // every token's scale gathered first: independent loads in flight together, ahead of the stores
#pragma unroll
  for (int i = 0; i < NN / 4; ++i) {
    const int tk = 8 * (i >> 1) + 2 * q4 + (i & 1);
    rsn[i] = 1.f;
    if (a.gated && tk < nvalid) rsn[i] = __ldcg(ewg_rsn_ss + __ldg(a.tok + a.slot0 + tk));
  }
#pragma unroll
  for (int i = 0; i < NN / 4; ++i) rsn[i] = a.gated ? rsqrtf(rsn[i] * EWG_RSN_INVH + EWG_RSN_EPS) : 1.f;
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)"""),
    ("const float x0 = acc[4 * jn + u] * gsc, x1 = acc[4 * jn + 2 + u] * gsc;",
     "const float x0 = acc[4 * jn + u] * gsc * rsn[2 * jn + u], x1 = acc[4 * jn + 2 + u] * gsc * rsn[2 * jn + u];"),
)
_EWG_RSN_TAIL = """
void ewg_set_rsn(int64_t p) {
  const float* q = reinterpret_cast<const float*>(p);
  cudaMemcpyToSymbol(ewg_rsn_ss, &q, sizeof(q));
}
"""
def _ewg_src(s8, rsn=None, over=None, src=None):
    ms = 1 if (_EWG_MS or (s8 and _EWG_MS_S8)) else 0
    v3 = _EWG_V3 if s8 else _EWG_V3_BF
    sr = _EWG_SR if (s8 and not _EWG_S8) else 0
    kp = _EWG_KP if sr else 0
    sc6 = _EWG_SC6 if kp else 0
    src = (_EWG_CUDA if src is None else src).replace("EWG_SC6", str(sc6))
    if (over or {}).get("EWG_DRY") in (6, 7):
        pass
    ms16 = (over or {}).get("EWG_MS16", _EWG_MS16)
    if (over or {}).get("EWG_N16"):
        pass
    if (over or {}).get("EWG_NBQ"):
        pass
    if rsn is not None:
        for a, b in _EWG_RSN_ANCHORS:
            assert src.count(a) == 1, f"expert_wgs EWG_RSN anchor moved: {a[:60]!r}"
            src = src.replace(a, b)
        src = (f"#define EWG_RSN_INVH {float(rsn[0])!r}f\n#define EWG_RSN_EPS {float(rsn[1])!r}f\n" + src
               + _EWG_RSN_TAIL)
    for n in ((64, 56, 48, 40, 32, 24, 16, 8) if _EWG_WA else (64, 48, 32, 16, 8)):
        src = src.replace(f"WGMMA{n}", _ews_wgmma_asm(n))
    for k, v in (("EWG_PIPE_W", _EWG_PIPE_W), ("EWG_CTAS_W", _EWG_CTAS_W), ("EWG_PREG_W", _EWG_PREG_W),
                 ("EWG_CREG_W", _EWG_CREG_W), ("EWG_PIPE_S", _EWG_PIPE_S), ("EWG_CTAS_S", _EWG_CTAS_S), ("EWG_PREG_S", _EWG_PREG_S),
                 ("EWG_CREG_S", _EWG_CREG_S), ("EWG_PIPE", _EWG_PIPE), ("EWG_CTAS", _EWG_CTAS),
                 ("EWG_PREG", _EWG_PREG), ("EWG_CREG", _EWG_CREG), ("EWG_S_N8", _EWG_S_N8), ("EWG_N8", _EWG_N8), ("EWG_S8", s8), ("EWG_SD", _EWG_SD), ("EWG_EVF", _EWG_EVF), ("EWG_PFJ", _EWG_PFJ), ("EWG_PDLPF", _EWG_PDLPF), ("EWG_COOP", _EWG_COOP), ("EWG_PACK", _EWG_PACK), ("EWG_RPROBE", _EWG_RPROBE), ("EWG_TMA", _EWG_TMA),
                 ("EWG_TRIG", _EWG_TRIG), ("EWG_PRS_CL", _EWG_PRS_CL), ("EWG_PRS_SKT", _EWG_PRS_SKT), ("EWG_PRS_BT9", _EWG_PRS_BT9 or _EWG_PRS_BT), ("EWG_PRS_BT", _EWG_PRS_BT), ("EWG_PRS_N", _EWG_PRS_N), ("EWG_PRS_DM", _EWG_PRS_DM), ("EWG_PRS_F1", _EWG_PRS_F1), ("EWG_PRS_SK9", _EWG_PRS_SK9), ("EWG_PRS_SK", _EWG_PRS_SK), ("EWG_PRS_WF", _EWG_PRS_WF), ("EWG_PRS", _EWG_PRS), ("EWG_L2N", _EWG_L2N), ("EWG_SPIN", _EWG_SPIN), ("EWG_HW", _EWG_HW), ("EWG_PAIR", _EWG_PAIR), ("EWG_REV", _EWG_REV), ("EWG_TIE", _EWG_TIE), ("EWG_SC2", _EWG_SC2), ("EWG_MS", ms), ("EWG_PF", _EWG_PF), ("EWG_V3", v3), ("EWG_V5", _EWG_V5 if s8 else 0), ("EWGIMAD", _EWG_IMAD if s8 else 0), ("EWG_PW", _EWG_PW), ("EWG_RELF", _EWG_RELF), ("EWG_WA", _EWG_WA), ("EWG_WF", _EWG_WF), ("EWG_LX4", _EWG_LX4), ("EWG_PDLPRE", _EWG_PDLPRE), ("EWG_SSQ", _EWG_SSQ), ("EWG_HP", _EWG_HP), ("EWG_LB", _EWG_LB), ("EWG_SR", sr), ("EWG_KP", kp), ("EWG_PE", _EWG_PE), ("EWG_PL", _EWG_PL), ("EWG_TB", _EWG_TB), ("EWG_CPB", _EWG_CPB), ("EWG_SKX", _EWG_SKX), ("EWGPDET", _EWG_PRS_DET), ("EWG_W1R", _EWG_W1R), ("EWG_ORB", _EWG_ORB), ("EWG_IOR", _EWG_IOR), ("EWG_SU", _EWG_SU), ("EWG_TS_SL", _EWG_TS_SL), ("EWG_TS_W1", _EWG_TS_W1), ("EWG_TS", _EWG_TS), ("EWG_FP_TR", _EWG_FP_TR), ("EWG_RP", _EWG_RP), ("EWG_FP_T", _EWG_FP_T), ("EWG_FP", _EWG_FP), ("EWG_EAW", _EWG_EAW), ("EWG_EAG", _EWG_EAG), ("EWGPWSPLIT", int(_EWG_PW_MIN_T > 0)), ("EWGPOSTLD", _EWG_POST_LD)):
        src = src.replace(k, str(over.get(k, v) if over else v))
    for n, c in zip((16, 32, 48, 64), _EWG_NC):
        src = src.replace(f"EWG_NC{n}", str(c))
    o = over or {}
    src = (src.replace("EWG_DRY", str(o.get("EWG_DRY", _EWG_DRY))).replace("EWG_G", str(o.get("EWG_G", _EWG_G)))
           .replace("EWG_UNR", str(o.get("EWG_UNR", _EWG_UNR))))
    return src
def _ewg_short(name):
    if len(name) <= 180:
        return name
    import hashlib
    return name[:100] + "_h" + hashlib.sha1(name.encode()).hexdigest()[:16]
def _ewg_ext(s8=None, rsn=None, over=None):
    global _EWG_MOD
    over = _RSNO if over is None and rsn is not None else over
    otag = "".join(f"_{k[4:].lower()}{v}" for k, v in sorted((over or {}).items()))
    s8 = _EWG_S8 if s8 is None else s8
    ms = 1 if (_EWG_MS or (s8 and _EWG_MS_S8)) else 0
    v3 = _EWG_V3 if s8 else _EWG_V3_BF
    sr = _EWG_SR if (s8 and not _EWG_S8) else 0
    kp = _EWG_KP if sr else 0
    sc6 = _EWG_SC6 if kp else 0
    key = (s8 if rsn is None else (s8, "rsn", rsn)) if not sc6 else (s8, "sc6", rsn)
    key = (key, otag) if otag else key
    if key not in _EWG_MODS:
        src = _ewg_src(s8, rsn, over=over or None)
        mod = load_inline(
            _ewg_short(
            ({1: "v5_", 2: "v5b_"}.get(_EWG_V5, "") if s8 else "") + ("gf_" if _EWG_IMAD and s8 else "") + ("ewgw_" if _EWG_WA or _EWG_WF else "okc_expert_wgs_v3_") + f"p{_EWG_PIPE}_c{_EWG_CTAS}_r{_EWG_PREG}_{_EWG_CREG}_s{_EWG_PIPE_S}_{_EWG_CTAS_S}_"
            f"{_EWG_PREG_S}_{_EWG_CREG_S}_n8{_EWG_N8}{_EWG_S_N8}_s8{s8}{_EWG_SD}_ev{_EWG_EVF}_pf{_EWG_PF}{_EWG_PFJ}{_EWG_PDLPF}_co{_EWG_COOP}{_EWG_PACK}{_EWG_RPROBE}{_EWG_TMA}_w{_EWG_PIPE_W}_{_EWG_CTAS_W}_{_EWG_PREG_W}_{_EWG_CREG_W}_nc{''.join(map(str, _EWG_NC))}_g{_EWG_G}u{_EWG_UNR}" + (f"_tg{_EWG_TRIG}" if _EWG_TRIG else "") + (f"_bt{_EWG_PRS_BT}" if _EWG_PRS_BT != 64 else "") + (f"_bt9{_EWG_PRS_BT9}" if _EWG_PRS_BT9 and _EWG_PRS_BT9 != _EWG_PRS_BT else "") + (f"_pn{_EWG_PRS_N}" if _EWG_PRS_N != 8 else "") + (f"_sk9{_EWG_PRS_SK9}" if _EWG_PRS_SK9 != _EWG_PRS_SK else "") + (f"_prs{_EWG_PRS}c{_EWG_PRS_CL}k{_EWG_PRS_SK}t{_EWG_PRS_SKT}d{_EWG_PRS_DM}f{_EWG_PRS_F1}w{_EWG_PRS_WF}" if _EWG_PRS else "") + (f"_l2n{_EWG_L2N}" if _EWG_L2N else "") + (f"_sp{_EWG_SPIN}" if _EWG_SPIN else "") + (f"_hw{_EWG_HW}" if _EWG_HW else "") + (f"_pr{_EWG_PAIR}" if _EWG_PAIR else "") + (f"_rv{_EWG_REV}" if _EWG_REV else "") + (f"_ti{_EWG_TIE}" if _EWG_TIE else "") + (f"_sc{_EWG_SC2}" if _EWG_SC2 else "") + (f"_ms{ms}" if ms else "") + (f"_v3{_EWG_V3}" if v3 else "") + (f"_dry{_EWG_DRY}" if _EWG_DRY else "") + (f"_pw{_EWG_PW}" if _EWG_PW else "") + (f"_pwm{_EWG_PW_MIN_T}" if _EWG_PW_MIN_T else "") + (f"_relf{_EWG_RELF}" if _EWG_RELF else "") + (f"_lx{_EWG_LX4}" if _EWG_LX4 else "") + (f"_pp{_EWG_PDLPRE}" if _EWG_PDLPRE else "") + (f"_ssq{_EWG_SSQ}" if _EWG_SSQ else "") + (f"_ts{_EWG_TS}_{_EWG_TS_SL}_{_EWG_TS_W1}" if _EWG_TS else "") + (f"_fp{_EWG_FP}t{_EWG_FP_T}" if _EWG_FP else "") + ("_pld" if _EWG_POST_LD else "") + ("_fptr" if _EWG_FP_TR else "") + (f"_rp{_EWG_RP}" if _EWG_RP else "")
            + (f"_hp{_EWG_HP}" if _EWG_HP else "") + (f"_lb{_EWG_LB}" if _EWG_LB else "") + (f"_sr{sr}" if sr else "") + (f"_kp{kp}" if kp else "") + ("_sc6" if sc6 else "") + (f"_pe{_EWG_PE}" if _EWG_PE else "") + (f"_su{_EWG_SU}" if _EWG_SU else "") + (f"_pl{_EWG_PL}" if _EWG_PL else "") + (f"_tb{_EWG_TB}" if _EWG_TB else "") + (f"_cpb{_EWG_CPB}" if _EWG_CPB > 1 else "") + (f"_w1r{_EWG_W1R}" if _EWG_W1R else "") + (f"_orb{_EWG_ORB}" if _EWG_ORB else "") + (f"_io{_EWG_IOR}" if _EWG_IOR else "")
            + (f"_eaw{_EWG_EAW}g{_EWG_EAG}b" if _EWG_EAW else "") + ("_tr" if _EWG_TRACE else "") + (f"_ms16{_EWG_MS16}" if _EWG_MS16 else "") + ("_wa1" if _EWG_WA else "") + ("_wf1" if _EWG_WF else "") + ("_skx%d" % _EWG_SKX if _EWG_SKX else "") + ("_pdet" if _EWG_PRS_DET else "") + "_mxprs3" + ("" if rsn is None else f"_rsn{hash(rsn) & 0xffffff:x}") + otag),
            cpp_sources="void ewg_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, "
            "torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap);\nstd::vector<int64_t> ewg_attrs();\n"
            "void ewg_launch_pw(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap, int64_t pw0);\n"
            "void ewg_launch_ss(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap, int64_t pw0, torch::Tensor ssq, torch::Tensor nw);\n"
            "void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, "
            "int64_t nbuf, int64_t tiles, int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl);\n"
            "torch::Tensor ewg_fp_trace();\nvoid ewg_route(torch::Tensor ids, torch::Tensor tok, torch::Tensor cnt, torch::Tensor pos);\n"
            "void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt);\n"
            "void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps);\n"
            "void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, "
            "torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid, torch::Tensor tk, "
            "torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done, torch::Tensor y32, int64_t spl, int64_t etk);\ntorch::Tensor ewg_trace();\ntorch::Tensor ewg_items();\ntorch::Tensor ewg_stages();\n"
            "torch::Tensor ewg_make_map(torch::Tensor buf, int64_t box_rows, int64_t promo);\n"
            "void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid);\ntorch::Tensor ewg_sk_trace();\n"
            "void ewg_launch_skd(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid, int64_t cq, int64_t nn, torch::Tensor ws, torch::Tensor ctl);"
            + ("" if rsn is None else "\nvoid ewg_set_rsn(int64_t p);"),
            cuda_sources=src, functions=["ewg_launch", "ewg_launch_pw", "ewg_launch_ss", "ewg_launch_fp", "ewg_post_gdc", "ewg_post_gdm", "ewg_fp_trace", "ewg_route", "ewg_attrs", "ewg_trace", "ewg_items", "ewg_stages", "ewg_make_map", "ewg_prs_launch", "ewg_launch_sk", "ewg_sk_trace", "ewg_launch_skd"]
            + ([] if rsn is None else ["ewg_set_rsn"]),
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"]
            + (["-DEWG_TRACE"] if _EWG_TRACE else []),
            extra_ldflags=["-lcuda"], verbose=bool(os.environ.get("EWG_VERBOSE")))
        print("expert_wgs regs/local bytes:", mod.ewg_attrs(), flush=True)
        _EWG_MODS[key] = mod
    return _EWG_MODS[key]
def _ewg_group(a, k_chunks_per_row):
    E, RT, KC = a.shape[:3]
    tail = a.shape[3:]
    v = a.view(E, RT // 4, 4, KC // 2, 2, *tail)
    return v.permute(0, 1, 3, 2, 4, *range(5, 5 + len(tail))).contiguous()
def _ewg_perm(R, gated, device):
    P = torch.arange(R, device=device)
    G, v, r = P // 64, (P % 64) // 16, P % 16
    if gated:
        f = 32 * G + 8 * v + r % 8
        return torch.where(r < 8, f, R // 2 + f)
    return 64 * G + 16 * v + 2 * (r % 8) + r // 8
def _ewg_kp_src(device=None):
    p = torch.arange(128, device=device)
    s, c = p >> 4, p & 15
    h, kk, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (2 * t + h) + 4 * kk + i
    assert sorted(k.tolist()) == list(range(128))
    return k
def _ewg_kp_cols(K, device=None):
    P = torch.arange(K, device=device)
    return (P // 128) * 128 + _ewg_kp_src(device)[P % 128]
def _ewg_kp_codes(w):
    E, R, K2 = w.shape
    nib = torch.stack((w & 15, w >> 4), -1).reshape(E, R, 2 * K2)
    nib = nib.index_select(2, _ewg_kp_cols(2 * K2, w.device)).reshape(E, R, K2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def _ewg_kp_scales(sf):
    E, R, KB = sf.shape
    b = sf.view(torch.uint8).reshape(E, R // 64, 4, 2, 8, KB // 8, 4, 2)
    return b.permute(0, 1, 5, 2, 4, 6, 3, 7).contiguous().reshape(E, R // 64, KB // 8, 512)
def _ewg_sc6_records(st):
    global _EWG_SC6
    m = 0xFFFFFFFF
    rotr = lambda x, k: ((x >> k) | (x << (32 - k))) & m
    for n in ("13", "2"):
        r = st["WSg8" + n]
        q = r[..., 4096:].contiguous().view(torch.int32).to(torch.int64) & m
        ok = bool(((q & 0x0C0C0C0C) == 0x04040404).all()) and q.shape[2] % 2 == 0
        d = [torch.unique(rotr(q[i], 4).view(-1, 1) >> torch.tensor([0, 8, 16, 24], device=q.device) & 255).numel() for i in range(q.shape[0])]
        print(f"[sc6] W{n} distinct scale bytes per expert {min(d)}..{max(d)} -> 6-bit {ok}", flush=True)
    for n in ("13", "2"):
        r = st["WSg8" + n]
        q = r[..., 4096:].contiguous().view(torch.int32).to(torch.int64) & m
        e, o = q[:, :, 0::2], q[:, :, 1::2]
        out = torch.zeros_like(q)
        out[:, :, 0::2] = (e & ~0x0C0C0C0C & m) | (rotr(o & 0x30303030, 2) & 0x0C0C0C0C)
        R = 0xC3C3C3C3
        out[:, :, 1::2, :, :64] = (o[..., 0::2] & R) | rotr(o[..., 1::2] & R, 4)
        out = torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).view(torch.uint8)
        r[..., 4096:] = out
    st["ewg_sc6"] = 1
def expert_wgs_prepare(et_state, w13, w13_sf, w2, w2_sf):
    s8_all = bool(_EWG_S8_MAX >= _EWG_S8_ALL and _EWG_PACK and not (_EWG_S8 or _EWG_SD or _EWG_SC2))
    for n, w, sf, gated in (("13", w13, w13_sf, True), ("2", w2, w2_sf, False)):
        perm = _ewg_perm(w.shape[1], gated, w.device)
        E_, RG, NK = w.shape[0], w.shape[1] // 64, w.shape[2] * 2 // 128
        if _EWG_S8 or _EWG_SD:
            pass
        else:
            sg = _ewg_group(_ews_scales(sf[:, perm].contiguous()), None)
        et_state["Sg" + n] = sg
        if _EWG_S8_MAX and _EWG_PACK and not (_EWG_S8 or _EWG_SD or _EWG_SC2):
            wk, pk = w, perm
            if _EWG_KP:
                assert _EWG_SR and s8_all, "EWG_KP: rotated E4M3 records at every token count only"
                wk = _ewg_kp_codes(w)
                if gated:
                    Ih, fc = w.shape[1] // 2, _ewg_kp_cols(w.shape[1] // 2, w.device)
                    pk = torch.where(perm < Ih, fc[perm % Ih], Ih + fc[perm % Ih])
            wv = _et_pack_weights(wk[:, pk].contiguous(), _V5B_POS if _EWG_V5 == 2 else _V5_POS if _EWG_V5 else _EWG_V3_POS if _EWG_V3 else _ET_V2_POS)
            wv = _ewg_group(wv, None).reshape(-1).view(torch.uint8)
            wv = wv.reshape(E_, RG // 2, 2, NK, 4096)
            if _EWG_KP:
                sv = _ewg_kp_scales(sf[:, pk].contiguous()).reshape(E_, RG // 2, 2, NK, 512)
            if _EWG_SR:
                q = sv.reshape(-1, 4)[:, [0, 2, 1, 3]].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                q = ((q << 4) | (q >> 28)) & 0xFFFFFFFF
                sv = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32).view(torch.uint8).reshape(sv.shape)
            et_state["WSg8" + n] = torch.cat((wv, sv), -1).permute(0, 1, 3, 2, 4).contiguous()
    if _EWG_SC6 and _EWG_KP and "WSg813" in et_state:
        _ewg_sc6_records(et_state)
    et_state["ewg_imad"] = _EWG_IMAD if "WSg813" in et_state else 0
    et_state["ewg_v5"] = _EWG_V5 if "WSg813" in et_state else 0
    et_state["ewg_kp"] = _EWG_KP if "WSg813" in et_state else 0
    et_state["ewg_sr"] = _EWG_SR
    assert not (_EWG_SR and (_EWG_S8 or _EWG_SD)), "EWG_SR: WSg8 records only"
    et_state["ewg_ctl"] = torch.zeros(2 * 65536, dtype=torch.int32, device=w13.device)
    et_state["ewg_tk"] = torch.zeros(2, dtype=torch.int32, device=w13.device)
    if _EWG_PRS == 3 and max(_EWG_PRS_SK, _EWG_PRS_SK9) > 1:
        pass
    if "WSg813" in et_state:
        _ewg_ext(1)
    return et_state
def expert_wgs(x, local_ids, weights, st, eps=1e-8, nbuf=None):
    if _EWG_NOROUTE or _EWG_RP:
        pass
_EWG_NOY32 = torch.empty(0, dtype=torch.float32)
import os as _os
import time as _time
import torch
globals().setdefault("LAB_ENV_NOTES", [])
_RB_SRC = r"""#ifndef RB_LAB
#ifndef RB_LAB
#define RB_LAB 0
#endif
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RBD __device__ __forceinline__
namespace rb {
RBD uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RBD void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
RBD void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
RBD void mbar_expect_tx_noarrive(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
RBD void mbar_arrive_relaxed(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
RBD void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
RBD void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nRB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra RB_DONE;\nbra RB_WAIT;\nRB_DONE:\n}" :: "r"(bar), "r"(phase) : "memory");
}
RBD void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
RBD void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
RBD void tma2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
RBD uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
RBD void mbar_arrive_cluster(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar) : "memory");
}
RBD uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
RBD unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
RBD uint4 ldg128(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
RBD uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
template <uint32_t B> RBD uint32_t madlo(uint32_t a, uint32_t c) { uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t B> RBD uint32_t madhi(uint32_t a, uint32_t c) { uint32_t r; asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> RBD uint32_t prmt(uint32_t a) { uint32_t r; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(a), "n"(SEL)); return r; }
RBD uint32_t bsel(uint32_t x, uint32_t e) {  // (x & 0x807F807F) | (e & 0x7F807F80)
  uint32_t r; asm("lop3.b32 %0, %1, 0x807F807F, %2, 0xE2;" : "=r"(r) : "r"(x), "r"(e)); return r;
}
// b7 = (base << 7) | (base << 23). Same arithmetic as proj_gemm's rs_dec (see the comment there).
RBD uint4 dec(uint32_t s0, uint32_t s1, uint32_t ex, uint32_t b7, uint32_t neg1) {
  uint32_t t1; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(t1) : "r"(ex));
  uint32_t t2; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(t2) : "r"(t1), "r"(neg1), "r"(ex));
  uint4 a;
  a.x = bsel(prmt<0x1100>(s0), madlo<128u>(t1, b7));
  a.y = bsel(prmt<0x3322>(s0), madlo<8u>(t2, b7));
  a.z = bsel(prmt<0x1100>(s1), madhi<0x80000000u>(t1, b7));
  a.w = bsel(prmt<0x3322>(s1), madhi<0x08000000u>(t2, b7));
  return a;
}
template <uint32_t B> __device__ __forceinline__ uint32_t rbg_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r;
}
template <uint32_t SEL> __device__ __forceinline__ uint32_t rbg_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
}
__device__ __forceinline__ uint32_t rbg_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(rbg_madlo<15u>(t, x)), "r"(base4));
  return h;
}
__device__ __forceinline__ uint4 rbg_dec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = rbg_hi4(x0, base4), h1 = rbg_hi4(x1, base4);
  uint4 a;
  a.x = rbg_prmt<0x5140>(L0, h0);  // value 0: L0.b0 | h0.b0 << 8, value 1: L0.b1 | h0.b1 << 8
  a.y = rbg_prmt<0x7362>(L0, h0);
  a.z = rbg_prmt<0x5140>(L1, h1);
  a.w = rbg_prmt<0x7362>(L1, h1);
  return a;
}
RBD void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
RBD void ldm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
RBD void ldm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
//   b7 at 6144T: [quad][tile][step 4] x 4 B      (escaped tile: 0xFFFF0000 | byte offset in the stage's escape area)
template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
__global__ void __launch_bounds__(32 * NW + 32, 1) rb_kernel(const __grid_constant__ CUtensorMap xmap,
    const uint8_t* __restrict__ rec, const uint2* __restrict__ tab, const uint4* __restrict__ escw,
    __nv_bfloat16* __restrict__ out, int M, int N, int K, int esc_max, unsigned long long* __restrict__ stamps,
    int flags, uint32_t base4) {
  if (RB_LAB && stamps && threadIdx.x == 0) stamps[blockIdx.x * 4 + 0] = gtime();
  constexpr int NT = BT / 8, XOFF = (FMT ? 6144 : 6208) * T, REC = XOFF + (XR ? 1024 : 0), XB = BT * 128, R = 16 * T + XR,
                RP = 16 * T + (XR ? 16 : 0);
  const int SLOT = ((4 * XB + (LD ? 0 : REC) + esc_max * 512) + 1023) / 1024 * 1024;
  constexpr int EOFF = 4 * XB + (LD ? 0 : REC);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const int nst = K / 256, blk = blockIdx.x;
  float* P = (float*)(smem + S * SLOT);
  uint2* tabs = (uint2*)(P + NW * BT * RP);
  const uint32_t bars = (smem_u32(tabs + nst) + 15) & ~15u;
  auto full = [&](int s) { return bars + 8 * s; };
  auto empty = [&](int s) { return bars + 8 * (S + s); };
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(full(s), 1); mbar_init(empty(s), NW * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if ((FMT || (flags & 2)) && warp == NW) for (int i = lane; i < nst; i += 32) tabs[i] = tab[(size_t)blk * nst + i];
  __syncthreads();
  const uint32_t crank = CL > 1 ? cluster_rank() : 0, peer = crank ^ 1;
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (warp == NW) {
    {
      const uint8_t* rb = rec + (size_t)blk * nst * REC;
      auto weights = [&](int i) {
        const int s = i % S;
        const uint2 te = tabs[i];
        const uint32_t sb = smem_u32(smem + s * SLOT);
        constexpr int EB = FMT ? 8 : 512;
        mbar_expect_tx(full(s), (LD ? 0 : REC) + te.y * EB + ((RB_LAB && (flags & 16)) ? 0 : 4 * XB));
        if (!LD) bulk(sb + 4 * XB, rb + (size_t)i * REC, REC, full(s));
        if (te.y) bulk(sb + EOFF, (const uint8_t*)escw + (size_t)te.x * EB, te.y * EB, full(s));
      };
      auto xboxes = [&](int i) {
        if (RB_LAB && (flags & 16)) return;
        const int s = i % S;
        const uint32_t sb = smem_u32(smem + s * SLOT);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          if constexpr (CL == 1) tma2d(sb + b * XB, &xmap, i * 256 + b * 64, 0, full(s));
          else if ((b & 1) == (int)crank) tma2d_mc(sb + b * XB, &xmap, i * 256 + b * 64, 0, full(s), (uint16_t)3);
        }
      };
      if (flags & 2) {
        if (lane == 0) {
          if (!(flags & 1)) asm volatile("griddepcontrol.wait;" ::: "memory");
          for (int i = 0; i < nst; ++i) {
            if (i >= S) mbar_wait(empty(i % S), ((i / S) - 1) & 1);
            weights(i);
            xboxes(i);
          }
        }
      } else {
      if (lane == 0) {
      const int pre = nst < S ? nst : S;
      if (!LD) for (int i = 0; i < pre; ++i) {
        const uint32_t sb = smem_u32(smem + i * SLOT);
        mbar_expect_tx_noarrive(full(i), REC);
        bulk(sb + 4 * XB, rb + (size_t)i * REC, REC, full(i));
      }
      if (RB_LAB && stamps) stamps[blk * 4 + 1] = gtime();
      if (!(flags & 1)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      for (int i = lane; i < nst; i += 32) tabs[i] = tab[(size_t)blk * nst + i];
      __syncwarp();
      if (lane == 0) {
      const int pre = nst < S ? nst : S;
      for (int i = 0; i < pre; ++i) {
        const uint2 te = tabs[i];
        const uint32_t sb = smem_u32(smem + i * SLOT);
        mbar_expect_tx(full(i), te.y * 512 + 4 * XB);
        if (te.y) bulk(sb + EOFF, escw + (size_t)te.x * 32, te.y * 512, full(i));
      }
      if (!(flags & 1)) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < pre; ++i) xboxes(i);
      for (int i = pre; i < nst; ++i) {
        mbar_wait(empty(i % S), ((i / S) - 1) & 1);
        weights(i);
        xboxes(i);
      }
      }
      }
    }
  } else {
  uint32_t neg1; asm volatile("mov.u32 %0, 0xFFFFFFFF;" : "=r"(neg1));
  constexpr int US = NW == 4 ? 4 : 2;
  const int quad = NW == 4 ? warp : warp >> 1, hh = NW == 4 ? 0 : (warp & 1);
  float acc[T][NT][4];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[t][n][j] = 0.f;
  float accx[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < 4; ++j) accx[n][j] = 0.f;
  const int mi = lane / 8, mr = lane % 8;
  if (RB_LAB && stamps && warp == 0) { mbar_wait(full(0), 0); if (lane == 0) stamps[blk * 4 + 2] = gtime(); }
  if constexpr (LD > 0) {
    static_assert(NW == 4 && CL == 1, "register-load weights: 4 consumer warps, no cluster");
    constexpr int NV = 4 * T + (XR ? 2 : 0);
    const uint8_t* rbase = rec + (size_t)blk * nst * REC;
    auto ldw = [&](int i, uint4 (&w)[NV]) {
      if (i >= nst) return;
      const uint8_t* rb = rbase + (size_t)i * REC;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        w[3 * t + 0] = ldg128(rb + ((quad * T + t) * 2 + 0) * 512 + lane * 16);
        w[3 * t + 1] = ldg128(rb + ((quad * T + t) * 2 + 1) * 512 + lane * 16);
        w[3 * t + 2] = ldg128(rb + 4096 * T + (quad * T + t) * 512 + lane * 16);
        w[3 * T + t] = ldg128(rb + 6144 * T + (quad * T + t) * 16);
      }
      if constexpr (XR > 0) {
        w[4 * T] = ldg128(rb + XOFF + (quad * 8 + (lane & 7)) * 32);
        w[4 * T + 1] = ldg128(rb + XOFF + (quad * 8 + (lane & 7)) * 32 + 16);
      }
    };
    uint4 W[LD][NV];
#pragma unroll
    for (int d = 0; d < LD; ++d) ldw(d, W[d]);
    uint32_t sink = 0;
    for (int i0 = 0; i0 < nst; i0 += LD) {
#pragma unroll
      for (int d = 0; d < LD; ++d) {
        const int i = i0 + d;
        if (i < nst) {
          const int s = i % S;
          mbar_wait(full(s), (i / S) & 1);
          const uint32_t sb = smem_u32(smem + s * SLOT);
          uint4 (&w)[NV] = W[d];
          if (RB_LAB && (flags & 8)) {
#pragma unroll
            for (int v = 0; v < NV; ++v) sink ^= w[v].x ^ w[v].y ^ w[v].z ^ w[v].w;
          } else {
            const uint32_t xb = sb + quad * XB, esc = sb + EOFF;
            uint32_t bx[4][NT][2];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              if constexpr (NT == 1) {
                const int tok = mr, c = 2 * u + (lane / 8) % 2;
                ldm2(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[u][0][0], bx[u][0][1]);
              } else {
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                  const int tok = (2 * np + mi / 2) * 8 + mr, c = 2 * u + (mi & 1);
                  ldm4(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[u][2 * np][0], bx[u][2 * np][1], bx[u][2 * np + 1][0],
                       bx[u][2 * np + 1][1]);
                }
              }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
              const uint4 s0 = w[3 * t], s1 = w[3 * t + 1], e4 = w[3 * t + 2], bb = w[3 * T + t];
              uint4 a[4];
              a[0] = dec(s0.x, s0.y, e4.x, bb.x, neg1);
              a[1] = dec(s0.z, s0.w, e4.y, bb.y, neg1);
              a[2] = dec(s1.x, s1.y, e4.z, bb.z, neg1);
              a[3] = dec(s1.z, s1.w, e4.w, bb.w, neg1);
              if ((int)(bb.x | bb.y | bb.z | bb.w) < 0) {
                const uint32_t eb = esc + lane * 16;
                if ((int)bb.x < 0) a[0] = lds128(eb + (bb.x & 0xFFFF));
                if ((int)bb.y < 0) a[1] = lds128(eb + (bb.y & 0xFFFF));
                if ((int)bb.z < 0) a[2] = lds128(eb + (bb.z & 0xFFFF));
                if ((int)bb.w < 0) a[3] = lds128(eb + (bb.w & 0xFFFF));
              }
#pragma unroll
              for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int n = 0; n < NT; ++n) mma(acc[t][n], a[u], bx[u][n][0], bx[u][n][1]);
            }
            if constexpr (XR > 0) {
              const uint4 w0 = lane < 8 ? w[4 * T] : make_uint4(0, 0, 0, 0), w1 = lane < 8 ? w[4 * T + 1] : make_uint4(0, 0, 0, 0);
              const uint4 ax[4] = {make_uint4(w0.x, 0, w0.y, 0), make_uint4(w0.z, 0, w0.w, 0), make_uint4(w1.x, 0, w1.y, 0),
                                   make_uint4(w1.z, 0, w1.w, 0)};
#pragma unroll
              for (int u = 0; u < 4; ++u)
#pragma unroll
                for (int n = 0; n < NT; ++n) mma(accx[n], ax[u], bx[u][n][0], bx[u][n][1]);
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive_relaxed(empty(s));
          ldw(i + LD, W[d]);
        }
      }
    }
    if (RB_LAB && (flags & 8)) acc[0][0][0] += (float)(sink & 1);
  } else
  if (RB_LAB && (flags & 8)) {
    for (int i = 0; i < nst; ++i) {
      const int s = i % S;
      mbar_wait(full(s), (i / S) & 1);
      __syncwarp();
      if (lane == 0) {
        if constexpr (CL == 1) mbar_arrive(empty(s));
        else { mbar_arrive_cluster(empty(s)); mbar_arrive_cluster(mapa(empty(s), peer)); }
      }
    }
  } else
  for (int i = 0; i < nst; ++i) {
    const int s = i % S;
    mbar_wait(full(s), (i / S) & 1);
    const uint32_t sb = smem_u32(smem + s * SLOT);
    const uint32_t xb = sb + quad * XB, r0 = sb + 4 * XB, esc = r0 + REC;
    uint32_t sw[T][2 * US], exs[T][US], bbs[T][US];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint4 e4 = lds128(r0 + 4096 * T + (quad * T + t) * 512 + lane * 16);
      const uint4 bb = FMT ? make_uint4(0, 0, 0, 0) : lds128(r0 + 6144 * T + (quad * T + t) * 16);
      if constexpr (NW == 4) {
        const uint4 a0 = lds128(r0 + ((quad * T + t) * 2 + 0) * 512 + lane * 16);
        const uint4 a1 = lds128(r0 + ((quad * T + t) * 2 + 1) * 512 + lane * 16);
        sw[t][0] = a0.x; sw[t][1] = a0.y; sw[t][2] = a0.z; sw[t][3] = a0.w;
        sw[t][4] = a1.x; sw[t][5] = a1.y; sw[t][6] = a1.z; sw[t][7] = a1.w;
        exs[t][0] = e4.x; exs[t][1] = e4.y; exs[t][2] = e4.z; exs[t][3] = e4.w;
        bbs[t][0] = bb.x; bbs[t][1] = bb.y; bbs[t][2] = bb.z; bbs[t][3] = bb.w;
      } else {
        const uint4 a0 = lds128(r0 + ((quad * T + t) * 2 + hh) * 512 + lane * 16);
        sw[t][0] = a0.x; sw[t][1] = a0.y; sw[t][2] = a0.z; sw[t][3] = a0.w;
        exs[t][0] = hh ? e4.z : e4.x; exs[t][1] = hh ? e4.w : e4.y;
        bbs[t][0] = hh ? bb.z : bb.x; bbs[t][1] = hh ? bb.w : bb.y;
      }
    }
    uint32_t bx[US][NT][2];
#pragma unroll
    for (int ul = 0; ul < US; ++ul) {
      const int u = hh * 2 + ul;
      if constexpr (NT == 1) {
        const int tok = mr, c = 2 * u + (lane / 8) % 2;
        ldm2(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[ul][0][0], bx[ul][0][1]);
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          const int tok = (2 * np + mi / 2) * 8 + mr, c = 2 * u + (mi & 1);
          ldm4(xb + tok * 128 + ((c ^ (tok & 7)) << 4), bx[ul][2 * np][0], bx[ul][2 * np][1], bx[ul][2 * np + 1][0],
               bx[ul][2 * np + 1][1]);
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int t = 0; t < T; ++t) {
      uint4 a[US];
      uint32_t anyesc = 0;
#pragma unroll
      for (int ul = 0; ul < US; ++ul) {
        if constexpr (FMT) a[ul] = rbg_dec(sw[t][2 * ul], sw[t][2 * ul + 1], exs[t][ul], base4);
        else { a[ul] = dec(sw[t][2 * ul], sw[t][2 * ul + 1], exs[t][ul], bbs[t][ul], neg1); anyesc |= bbs[t][ul]; }
      }
      if constexpr (FMT) {
        const int cnt = (int)tabs[i].y;
        for (int e = 0; e < cnt; ++e) {
          const uint2 pe = *(const uint2*)(smem + s * SLOT + EOFF + 8 * e);
          if ((pe.x & 31) == (uint32_t)lane && (pe.x >> 9) == (uint32_t)(quad * T + t)) {
            const uint32_t k = (pe.x >> 5) & 15;
#pragma unroll
            for (int ul = 0; ul < US; ++ul) {
              if (k == 4 * ul + 0) a[ul].x ^= pe.y;
              if (k == 4 * ul + 1) a[ul].y ^= pe.y;
              if (k == 4 * ul + 2) a[ul].z ^= pe.y;
              if (k == 4 * ul + 3) a[ul].w ^= pe.y;
            }
          }
        }
      }
      if (!FMT && (int)anyesc < 0) {
        const uint32_t eb = esc + lane * 16;
#pragma unroll
        for (int ul = 0; ul < US; ++ul) if ((int)bbs[t][ul] < 0) a[ul] = lds128(eb + (bbs[t][ul] & 0xFFFF));
      }
#pragma unroll
      for (int ul = 0; ul < US; ++ul)
#pragma unroll
        for (int n = 0; n < NT; ++n) mma(acc[t][n], a[ul], bx[ul][n][0], bx[ul][n][1]);
    }
    if constexpr (XR > 0) {
      uint32_t wv[2 * US];
#pragma unroll
      for (int j = 0; j < 2 * US; ++j) wv[j] = 0;
      if (lane < 8) {
        const uint4 w0 = lds128(r0 + XOFF + (quad * 8 + lane) * 32 + hh * 16);
        wv[0] = w0.x; wv[1] = w0.y; wv[2] = w0.z; wv[3] = w0.w;
        if constexpr (US == 4) {
          const uint4 w1 = lds128(r0 + XOFF + (quad * 8 + lane) * 32 + 16);
          wv[4] = w1.x; wv[5] = w1.y; wv[6] = w1.z; wv[7] = w1.w;
        }
      }
#pragma unroll
      for (int ul = 0; ul < US; ++ul) {
        const uint4 ax = make_uint4(wv[2 * ul], 0, wv[2 * ul + 1], 0);
#pragma unroll
        for (int n = 0; n < NT; ++n) mma(accx[n], ax, bx[ul][n][0], bx[ul][n][1]);
      }
    }
    __syncwarp();
    if (lane == 0) {
      if constexpr (CL == 1) mbar_arrive(empty(s));
      else { mbar_arrive_cluster(empty(s)); mbar_arrive_cluster(mapa(empty(s), peer)); }
    }
  }
  const int g = lane / 4, q = lane % 4;
  float* Pw = P + warp * BT * RP;
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int tok = n * 8 + 2 * q, row = t * 16 + g;
      Pw[tok * RP + row] = acc[t][n][0];
      Pw[(tok + 1) * RP + row] = acc[t][n][1];
      Pw[tok * RP + row + 8] = acc[t][n][2];
      Pw[(tok + 1) * RP + row + 8] = acc[t][n][3];
    }
  if constexpr (XR > 0) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int tok = n * 8 + 2 * q, row = 16 * T + g;
      Pw[tok * RP + row] = accx[n][0];
      Pw[(tok + 1) * RP + row] = accx[n][1];
    }
  }
  asm volatile("bar.sync 1, %0;" :: "n"(32 * NW) : "memory");
  const int n0 = blk * R;
  for (int e = tid; e < M * (R / 2); e += 32 * NW) {
    const int tok = e / (R / 2), c = (e % (R / 2)) * 2;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) { v0 += P[(w * BT + tok) * RP + c]; v1 += P[(w * BT + tok) * RP + c + 1]; }
    *(__nv_bfloat162*)(out + (size_t)tok * N + n0 + c) = __floats2bfloat162_rn(v0, v1);
  }
  if (RB_LAB && stamps && tid == 0) stamps[blk * 4 + 3] = gtime();
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}
static void make_map(CUtensorMap* m, const void* p, int rows, int cols, int box_rows) {
  uint64_t size[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t stride[1] = {(uint64_t)cols * 2};
  uint32_t box[2] = {64, (uint32_t)box_rows};
  uint32_t es[2] = {1, 1};
  TORCH_CHECK(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), size, stride, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
              "rowblk tensor map");
}
template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
int smem_need(int K, int esc_max) {
  const int SLOT = ((4 * BT * 128 + (LD ? 0 : (FMT ? 6144 : 6208) * T + (XR ? 1024 : 0)) + esc_max * 512) + 1023) / 1024 * 1024;
  return S * SLOT + NW * BT * (16 * T + (XR ? 16 : 0)) * 4 + (K / 256) * 8 + 16 * S + 64 + 1024;
}
template <int BT, int T, int S, int XR, int NW, int CL, int LD, int FMT>
void launch(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int esc_max,
            int64_t mode, torch::Tensor stamps, int64_t base) {
  const bool pdl = mode & 1;
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M <= BT && K % 256 == 0 && N % (16 * T + XR) == 0 && x.is_contiguous(), "rowblk shape");
  CUtensorMap xmap;
  make_map(&xmap, x.data_ptr(), M, K, BT);
  auto kern = rb_kernel<BT, T, S, XR, NW, CL, LD, FMT>;
  const int smem = smem_need<BT, T, S, XR, NW, CL, LD, FMT>(K, esc_max);
  const int grid = N / (16 * T + XR);
  TORCH_CHECK(grid % CL == 0, "rowblk cluster");
  static int attr = 0;
  if (attr < smem) { C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = smem; }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[2];
  int na = 0;
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(32 * NW + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  if (CL > 1) {
    attrs[na].id = cudaLaunchAttributeClusterDimension;
    attrs[na].val.clusterDim.x = CL; attrs[na].val.clusterDim.y = 1; attrs[na].val.clusterDim.z = 1; ++na;
  }
  if (pdl) { attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; attrs[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  unsigned long long* sp = stamps.numel() ? (unsigned long long*)stamps.data_ptr<int64_t>() : nullptr;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)rec.data_ptr(), (const uint2*)tab.data_ptr(),
                                    (const uint4*)escw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, esc_max, sp,
                                    (pdl ? 0 : 3) | (int)(mode & 0x18), (uint32_t)base * 0x01010101u));
}
}  // namespace rb
int64_t rowblk_smem(int64_t cfg, int64_t K, int64_t esc_max) {
@@SMEM@@
  return -1;
}
void rowblk_run(torch::Tensor x, torch::Tensor rec, torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg,
                int64_t esc_max, int64_t mode, torch::Tensor stamps, int64_t base) {
@@CASES@@
  TORCH_CHECK(false, "no rowblk instantiation");
}"""
def _rb_smem_est(bt, t, st, xr, nw):
    return st * ((4 * bt * 128 + 6208 * t + (1024 if xr else 0) + 8 * 512 + 1023) // 1024 * 1024) + nw * bt * (16 * t + 16 * (xr > 0)) * 4
_RB_CFGS = [(bt, t, st, xr, nw, 1, 0, 0) for (t, xr) in ((1, 0), (1, 2), (2, 0), (4, 0)) for bt in (8, 16, 32)
            for st, nw in ((2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (8, 4), (3, 8), (4, 8), (5, 8))
            if _rb_smem_est(bt, t, st, xr, nw) <= 220 * 1024]
_RB_CFGS += [(bt, t, st, xr, 4, 2, 0, 0) for (t, xr) in ((1, 2), (2, 0), (4, 0)) for bt in (16, 32) for st in (3, 4, 5)
             if _rb_smem_est(bt, t, st, xr, 4) <= 220 * 1024]
_RB_CFGS += [(bt, t, st, xr, 4, 1, ld, 0) for (t, xr) in ((1, 2), (2, 0), (4, 0)) for bt in (8, 16, 32) for st in (6,)
             for ld in (2, 3, 4)]
_RB_CFGS += [(bt, t, st, xr, 4, 1, 0, 1) for (t, xr, st) in ((1, 2, 4), (1, 0, 4), (2, 0, 5), (2, 0, 4), (4, 0, 3), (4, 0, 4)) for bt in (8, 16, 32)]
_RB_DEFAULT_S = {}
_rb = None
try:
    from torch.utils.cpp_extension import load_inline as _rb_load_inline
    _rb_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _rb_src = (_RB_SRC.replace("@@CASES@@", "\n".join(
        f"  if (cfg == {i}) {{ rb::launch<{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}>(x, rec, tab, escw, out, esc_max, mode, stamps, base); return; }}"
        for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS)))
        .replace("@@SMEM@@", "\n".join(f"  if (cfg == {i}) return rb::smem_need<{a}, {b}, {c}, {d}, {e}, {f}, {g}, {h}>(K, esc_max);"
                                       for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS))))
    def _rb_build(lab=False):
        return _rb_load_inline("okc_lib_proj_rowblk19" + ("_lab" if lab else ""), cpp_sources="void rowblk_run(torch::Tensor x, torch::Tensor rec, "
                               "torch::Tensor tab, torch::Tensor escw, torch::Tensor out, int64_t cfg, int64_t esc_max, int64_t mode, torch::Tensor stamps, int64_t base); "
                               "int64_t rowblk_smem(int64_t cfg, int64_t K, int64_t esc_max);",
                               cuda_sources=("#define RB_LAB 1\n" if lab else "") + _rb_src, functions=["rowblk_run", "rowblk_smem"], extra_ldflags=["-lcuda"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"], verbose=False)
    _rb = bg_build(lambda: _rb_build())
    LAB_ENV_NOTES.append("proj_rowblk_compile %.0fs" % (_time.time() - _rb_t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_rowblk_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))
_RB_NOSTAMP = {}
ROWBLK_MAX_ESCAPE = 0.08
def _rb_frag(w):
    N, K = w.shape
    lane = torch.arange(32).view(32, 1)
    j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2)
    c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    t = w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)
    return t[:, :, idx].contiguous()
def rowblk_pack(w, rows):
    N, K = w.shape
    T, XR = (1, 2) if rows == 18 else (rows // 16, 0)
    B, NS = N // rows, K // 256
    wb = w.contiguous().view(B, rows, K)
    frag = _rb_frag(wb[:, :16 * T].reshape(B * 16 * T, K))
    NT16, KT = frag.shape[0], frag.shape[1]
    bits = frag.view(torch.int16).to(torch.int32) & 0xFFFF
    E = (bits >> 7) & 0xFF
    emax = E.amax(dim=2)
    base = (emax - 15).clamp_min(0)
    esc = (E < base[:, :, None]).any(dim=2) | (emax == 255)
    if esc.float().mean().item() > ROWBLK_MAX_ESCAPE:
        pass
    sm = (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8).view(NT16, KT, 32, 8)
    nib = (E - base[:, :, None]).clamp(0, 15).view(NT16, KT, 32, 8).to(torch.int64)
    jj = torch.arange(8, device=w.device)
    exw = (nib << (4 * (jj // 2) + 16 * (jj % 2))).sum(-1)
    exw = torch.where(exw >= 2 ** 31, exw - 2 ** 32, exw).to(torch.int32)
    sm6 = sm.view(B, T, NS, 4, 2, 2, 32, 8)
    smr = sm6.permute(0, 2, 3, 1, 4, 6, 5, 7).reshape(B, NS, 4096 * T)
    ex5 = exw.view(B, T, NS, 4, 4, 32)
    exr = ex5.permute(0, 2, 3, 1, 5, 4).contiguous().view(torch.uint8).reshape(B, NS, 2048 * T)
    em = esc.view(B, T, NS, 4, 4).permute(0, 2, 3, 1, 4)
    bs = base.view(B, T, NS, 4, 4).permute(0, 2, 3, 1, 4).to(torch.int64)
    e_flat = em.reshape(B, NS, 16 * T).to(torch.int64)
    gidx = (torch.cumsum(e_flat, -1) - e_flat).reshape(B, NS, 4, T, 4)
    b7 = torch.where(em, 0xFFFF0000 | (gidx * 512), (bs << 7) | (bs << 23))
    b7 = torch.where(b7 >= 2 ** 31, b7 - 2 ** 32, b7).to(torch.int32)
    REC = 6208 * T + (1024 if XR else 0)
    rec = torch.empty(B, NS, REC, dtype=torch.uint8, device=w.device)
    rec[:, :, :4096 * T] = smr
    rec[:, :, 4096 * T:6144 * T] = exr
    rec[:, :, 6144 * T:6208 * T] = b7.reshape(B, NS, 16 * T).contiguous().view(torch.uint8).reshape(B, NS, 64 * T)
    fr = frag.view(torch.uint8).view(B, T, NS, 4, 4, 512).permute(0, 2, 3, 1, 4, 5)
    escw = fr[em].contiguous()
    cnt = em.sum(dim=(2, 3, 4)).reshape(-1).to(torch.int64)
    off = torch.cumsum(cnt, 0) - cnt
    tab = torch.stack([off, cnt], 1).to(torch.int32).contiguous()
    if escw.numel() == 0:
        pass
    return {"rec": rec.contiguous(), "tab": tab, "escw": escw.view(-1, 512).contiguous(), "esc_max": int(cnt.max()),
            "N": N, "K": K, "T": T, "XR": XR, "esc_frac": float(esc.float().mean())}
def rowblk_cfg(m, T, S=None, XR=0, NW=None, CL=1, LD=0, FMT=0):
    bt = 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None
    if S is None or NW is None:
        dS, dNW = _RB_DEFAULT_S.get((16 * T + XR, bt), (4, 4))
        S = dS if S is None else S
        NW = dNW if NW is None else NW
    for i, (a, b, c, d, e, f, g, h) in enumerate(_RB_CFGS):
        if a == bt and b == T and d == XR and c == S and e == NW and f == CL and g == LD and h == FMT:
            return i
def rowblk_linear(x, rp, cfg=None, S=None, NW=None, CL=1, pdl=False, stamps=None, diag=0, LD=0):
    m, k = x.shape
    fmt = rp.get("FMT", 0)
    cfg = rowblk_cfg(m, rp["T"], S if not LD else (S or 6), rp["XR"], NW, CL, LD, fmt) if cfg is None else cfg
    if cfg is None or _rb.rowblk_smem(cfg, k, rp["esc_max"]) > 227 * 1024:
        pass
    out = torch.empty((m, rp["N"]), dtype=torch.bfloat16, device=x.device)
    rb_mod = _rb
    rb_mod.rowblk_run(x.contiguous(), rp["rec"], rp["tab"], rp["escw"], out, cfg, rp["esc_max"], int(bool(pdl)) | int(diag),
                   stamps if stamps is not None else _RB_NOSTAMP.setdefault(
                       x.device, torch.empty(0, dtype=torch.int64, device=x.device)), int(rp.get("base", 0)))
    return out
import os as _os
import time as _time
import torch
globals().setdefault("LAB_ENV_NOTES", [])
SF_CFGS_BF16 = [(16, 2, 1, 1), (8, 2, 1, 1), (8, 4, 1, 1), (16, 2, 2, 2), (8, 2, 2, 2)]
SF_CAND = [(8, 3, 1, 1), (8, 2, 2, 1), (4, 4, 1, 1), (4, 2, 1, 1)]  # decw10d gp (o K=1024: NU <= 64/W/4+1)
SF_CFGS_BF16 = SF_CFGS_BF16 + SF_CAND
SF_CFGS_G12 = [(16, 2, 1, 1), (8, 2, 1, 1), (8, 4, 1, 1)]
_SF_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace sfp {
__device__ __forceinline__ uint4 sfp_ldw(const uint4* p){uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p)); return r;}
__device__ __forceinline__ void sfp_mma(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1)); }
template<int W,int NU,int R,int NT,bool PDL>
__global__ void __launch_bounds__(W*32) sfp_bf16_k(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int M, int N, int K){
  constexpr int P=4;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, per=KT/W, kt0=warp*per, units=per/P;
  const uint4* wp=w+((size_t)blockIdx.x*R*KT+kt0)*32+lane;
  const uint4* xr[NT]; bool ok[NT];
  #pragma unroll
  for(int n=0;n<NT;n++){ const int tok=g+8*n; ok[n]=tok<M; xr[n]=reinterpret_cast<const uint4*>(x+(size_t)(ok[n]?tok:0)*K+kt0*16+16*t); }
  float acc[R][NT][4];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++){ acc[r][n][0]=acc[r][n][1]=acc[r][n][2]=acc[r][n][3]=0.f; }
  uint4 a[NU][R][P]; uint4 xx[NU][NT][2];
  auto loadw=[&](int slot,int u){
    #pragma unroll
    for(int r=0;r<R;r++)
    #pragma unroll
    for(int j=0;j<P;j++) a[slot][r][j]=sfp_ldw(wp+((size_t)r*KT+u*P+j)*32); };
  auto loadx=[&](int slot,int u){
    #pragma unroll
    for(int n=0;n<NT;n++){ if(ok[n]){ xx[slot][n][0]=__ldg(xr[n]+u*8); xx[slot][n][1]=__ldg(xr[n]+u*8+1);} else { xx[slot][n][0]=make_uint4(0,0,0,0); xx[slot][n][1]=xx[slot][n][0]; } } };
  auto load=[&](int slot,int u){ loadw(slot,u); loadx(slot,u); };
  auto use=[&](int slot){
    #pragma unroll
    for(int n=0;n<NT;n++){ const uint32_t* xv=reinterpret_cast<const uint32_t*>(&xx[slot][n][0]);
      #pragma unroll
      for(int r=0;r<R;r++)
      #pragma unroll
      for(int j=0;j<P;j++) sfp_mma(acc[r][n],a[slot][r][j],xv[2*j],xv[2*j+1]); } };
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) loadw(d,d);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) loadx(d,d);
  } else {
    #pragma unroll
    for(int d=0;d<NU-1;d++) if(d<units) load(d,d);
  }
  for(int u0=0;u0<units;u0+=NU){
    #pragma unroll
    for(int d=0;d<NU;d++){ const int u=u0+d; if(u>=units) break;
      if(u+NU-1<units) load((d+NU-1)%NU,u+NU-1);
      use(d); }
  }
  extern __shared__ float red[];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++)
  #pragma unroll
  for(int q=0;q<4;q++) red[((warp*R+r)*NT*4+n*4+q)*32+lane]=acc[r][n][q];
  __syncthreads();
  for(int i=warp;i<R*NT*4;i+=W){
    float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*R*NT*4+i)*32+lane];
    const int r=i/(NT*4), n=(i/4)%NT, q=i%4;
    const int feat=(blockIdx.x*R+r)*16+g+8*(q>>1), tok=8*n+2*t+(q&1);
    if(tok<M) out[(size_t)tok*N+feat]=__float2bfloat16(s);
  }
}
}  // namespace sfp
using namespace sfp;
template <typename F, typename... A>
static void sfp_pdl_launch(F f, int grid, int threads, int smem, cudaStream_t s, A... args) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = smem; cfg.stream = s;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, f, args...)); }
void sfp_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int W, int NU, int R, int NT, int64_t pdl){
  int M=x.size(0), K=x.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  auto xp=(const __nv_bfloat16*)x.data_ptr(); auto wp=(const uint4*)w.data_ptr(); auto op=(__nv_bfloat16*)out.data_ptr();
  int smem=W*R*NT*4*32*4;
  @@CASES_BF16@@
  TORCH_CHECK(false,"no sfp_bf16 variant");
}
template <uint32_t B> __device__ __forceinline__ uint32_t sfp_madlo(uint32_t a, uint32_t c) {
  uint32_t r; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(B), "r"(c)); return r; }
template <uint32_t SEL> __device__ __forceinline__ uint32_t sfp_prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r; }
__device__ __forceinline__ uint32_t sfp_hi4(uint32_t x, uint32_t base4) {
  uint32_t t; asm("and.b32 %0, %1, 0x08080808;" : "=r"(t) : "r"(x));
  uint32_t h; asm("add.u32 %0, %1, %2;" : "=r"(h) : "r"(sfp_madlo<15u>(t, x)), "r"(base4)); return h; }
__device__ __forceinline__ uint4 sfp_gdec(uint32_t L0, uint32_t L1, uint32_t codes, uint32_t base4) {
  uint32_t x0; asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x0) : "r"(codes));
  uint32_t x1; asm("shr.b32 %0, %1, 4;" : "=r"(x1) : "r"(codes));
  asm("and.b32 %0, %1, 0x0F0F0F0F;" : "=r"(x1) : "r"(x1));
  const uint32_t h0 = sfp_hi4(x0, base4), h1 = sfp_hi4(x1, base4);
  uint4 a; a.x = sfp_prmt<0x5140>(L0, h0); a.y = sfp_prmt<0x7362>(L0, h0); a.z = sfp_prmt<0x5140>(L1, h1); a.w = sfp_prmt<0x7362>(L1, h1);
  return a; }
template<int W,int NU,int R,int NT>
__global__ void __launch_bounds__(W*32) sfp_g12_k(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ w,
    const int4* __restrict__ exc, const int* __restrict__ excn, __nv_bfloat16* __restrict__ out, int M, int N, int K, uint32_t base4){
  constexpr int P=4, EXC=64;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, per=KT/W, kt0=warp*per, units=per/P, G=KT/4;
  const uint4* wp=w+((size_t)blockIdx.x*R*G+kt0/4)*96+lane*2;
  __shared__ float corr[EXC*16]; __shared__ int crow[EXC];
  const int ne=excn[blockIdx.x];
  for(int i=threadIdx.x;i<ne*16;i+=W*32){ const int e=i>>4, tok=i&15; const int4 ex=exc[blockIdx.x*EXC+e];
    if(tok==0) crow[e]=ex.x; corr[i]= tok<M ? __int_as_float(ex.z)*__bfloat162float(x[(size_t)tok*K+ex.y]) : 0.f; }
  const uint4* xr[NT]; bool ok[NT];
  #pragma unroll
  for(int n=0;n<NT;n++){ const int tok=g+8*n; ok[n]=tok<M; xr[n]=reinterpret_cast<const uint4*>(x+(size_t)(ok[n]?tok:0)*K+kt0*16+16*t); }
  float acc[R][NT][4];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++){ acc[r][n][0]=acc[r][n][1]=acc[r][n][2]=acc[r][n][3]=0.f; }
  uint4 a[NU][R][3]; uint4 xx[NU][NT][2];
  auto load=[&](int slot,int u){
    #pragma unroll
    for(int r=0;r<R;r++){ const uint4* q=wp+((size_t)r*G+u)*96;
      a[slot][r][0]=sfp_ldw(q); a[slot][r][1]=sfp_ldw(q+1); a[slot][r][2]=sfp_ldw(q+64-lane*2+lane); }
    #pragma unroll
    for(int n=0;n<NT;n++){ if(ok[n]){ xx[slot][n][0]=__ldg(xr[n]+u*8); xx[slot][n][1]=__ldg(xr[n]+u*8+1);} else { xx[slot][n][0]=make_uint4(0,0,0,0); xx[slot][n][1]=xx[slot][n][0]; } } };
  auto use=[&](int slot){
    #pragma unroll
    for(int r=0;r<R;r++){
      const uint32_t* lo=reinterpret_cast<const uint32_t*>(&a[slot][r][0]); const uint32_t* cd=reinterpret_cast<const uint32_t*>(&a[slot][r][2]);
      #pragma unroll
      for(int j=0;j<P;j++){ const uint4 wa=sfp_gdec(lo[2*j],lo[2*j+1],cd[j],base4);
        #pragma unroll
        for(int n=0;n<NT;n++){ const uint32_t* xv=reinterpret_cast<const uint32_t*>(&xx[slot][n][0]); sfp_mma(acc[r][n],wa,xv[2*j],xv[2*j+1]); } } } };
  #pragma unroll
  for(int d=0;d<NU-1;d++) if(d<units) load(d,d);
  for(int u0=0;u0<units;u0+=NU){
    #pragma unroll
    for(int d=0;d<NU;d++){ const int u=u0+d; if(u>=units) break;
      if(u+NU-1<units) load((d+NU-1)%NU,u+NU-1);
      use(d); }
  }
  extern __shared__ float red[];
  #pragma unroll
  for(int r=0;r<R;r++)
  #pragma unroll
  for(int n=0;n<NT;n++)
  #pragma unroll
  for(int q=0;q<4;q++) red[((warp*R+r)*NT*4+n*4+q)*32+lane]=acc[r][n][q];
  __syncthreads();
  for(int i=warp;i<R*NT*4;i+=W){
    float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*R*NT*4+i)*32+lane];
    const int r=i/(NT*4), n=(i/4)%NT, q=i%4;
    const int rl=r*16+g+8*(q>>1), feat=blockIdx.x*R*16+rl, tok=8*n+2*t+(q&1);
    for(int e=0;e<ne;e++) if(crow[e]==rl && tok<16) s+=corr[e*16+tok];
    if(tok<M) out[(size_t)tok*N+feat]=__float2bfloat16(s);
  }
}
void sfp_g12(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor excn, torch::Tensor out, int W, int NU, int R, int NT, int64_t base4){
  int M=x.size(0), K=x.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  auto xp=(const __nv_bfloat16*)x.data_ptr(); auto wp=(const uint4*)w.data_ptr(); auto op=(__nv_bfloat16*)out.data_ptr();
  auto ep=(const int4*)exc.data_ptr(); auto np=(const int*)excn.data_ptr();
  int smem=W*R*NT*4*32*4;
  @@CASES_G12@@
  TORCH_CHECK(false,"no sfp_g12 variant");
}"""
_SF_SRC = _SF_SRC.replace("@@CASES_BF16@@", "\n".join(
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}&&!pdl){{ auto f=sfp_bf16_k<{a},{b},{c},{d},false>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); f<<<N/(16*{c}),{a}*32,smem,s>>>(xp,wp,op,M,N,K); return; }}\n"
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}&&pdl){{ auto f=sfp_bf16_k<{a},{b},{c},{d},true>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); sfp_pdl_launch(f,N/(16*{c}),{a}*32,smem,s,xp,wp,op,M,N,K); return; }}"
    for a, b, c, d in SF_CFGS_BF16)).replace("@@CASES_G12@@", "\n".join(
    f"  if(W=={a}&&NU=={b}&&R=={c}&&NT=={d}){{ auto f=sfp_g12_k<{a},{b},{c},{d}>; if(smem>48*1024) cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); f<<<N/(16*{c}),{a}*32,smem,s>>>(xp,wp,ep,np,op,M,N,K,(uint32_t)base4); return; }}"
    for a, b, c, d in SF_CFGS_G12))
_sf = None
try:
    from torch.utils.cpp_extension import load_inline as _sf_load_inline
    _sf_t0 = _time.time()
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _sf = bg_build(lambda: _sf_load_inline("okc_lib_proj_sf2", cpp_sources="void sfp_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int W, int NU, int R, int NT, int64_t pdl); "
                          "void sfp_g12(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor excn, torch::Tensor out, int W, int NU, int R, int NT, int64_t base4);",
                          cuda_sources=_SF_SRC, functions=["sfp_bf16", "sfp_g12"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    LAB_ENV_NOTES.append("proj_sf_compile %.0fs" % (_time.time() - _sf_t0))
except Exception as _e:
    LAB_ENV_NOTES.append("proj_sf_compile_error %s: %s" % (type(_e).__name__, str(_e)[-700:].replace("\n", " | ")))
def sf_kperm(K):
    idx = []
    for base in range(0, K, 64):
        for j in range(4):
            for kv in range(16):
                idx.append(base + 16 * ((kv % 8) // 2) + 4 * j + 2 * (kv >= 8) + kv % 2)
    return torch.tensor(idx)
def sf_repack(w):
    N, K = w.shape
    lane = torch.arange(32).view(32, 1); j = torch.arange(8).view(1, 8)
    r = lane // 4 + 8 * ((j // 2) % 2); c = (lane % 4) * 2 + (j % 2) + 8 * (j // 4)
    idx = (r * 16 + c).reshape(-1).to(w.device)
    return w.view(N // 16, 16, K // 16, 16).permute(0, 2, 1, 3).reshape(N // 16, K // 16, 256)[:, :, idx].contiguous()
def sf_pack_g12(w, R, EXC=64):
    N, K = w.shape
    perm = sf_kperm(K).to(w.device)
    wp = w[:, perm].contiguous()
    f = sf_repack(wp).view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = f >> 8, f & 0xFF
    e71 = hi & 127
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    off = e71 - base
    inw = (off >= 0) & (off <= 7)
    code = torch.where(inw, (hi >> 7) * 8 + off, torch.zeros_like(off))
    dec = torch.where(inw, f, (base << 8) | lo)
    T16, KT = f.shape[0], f.shape[1]
    G = KT // 4
    lo8 = lo.to(torch.uint8).view(T16, G, 4, 32, 8).permute(0, 1, 3, 2, 4).reshape(T16, G, 32 * 32)
    c = code.view(T16, G, 4, 32, 8)
    cw = (c[..., 0] | (c[..., 1] << 8) | (c[..., 2] << 16) | (c[..., 3] << 24) | (c[..., 4] << 4) | (c[..., 5] << 12)
          | (c[..., 6] << 20) | (c[..., 7] << 28))
    cw = cw.permute(0, 1, 3, 2).contiguous().to(torch.int64)
    cw = torch.where(cw >= 2 ** 31, cw - 2 ** 32, cw).to(torch.int32).view(torch.uint8).view(T16, G, 512)
    stream = torch.cat([lo8, cw], dim=2).contiguous()
    lane = torch.arange(32).view(32, 1); j = torch.arange(8).view(1, 8)
    rr = (lane // 4 + 8 * ((j // 2) % 2)).reshape(-1).to(w.device); cc = ((lane % 4) * 2 + (j % 2) + 8 * (j // 4)).reshape(-1).to(w.device)
    bad = (dec != f).nonzero()
    ncta = N // (16 * R)
    exc = torch.zeros(ncta, EXC, 4, dtype=torch.int32, device=w.device)
    excn = torch.zeros(ncta, dtype=torch.int32, device=w.device)
    if len(bad):
        tl, kt, pos = bad[:, 0], bad[:, 1], bad[:, 2]
        row = tl * 16 + rr[pos]; kv = kt * 16 + cc[pos]
        kreal = perm[kv]
        tv = f[tl, kt, pos].to(torch.int16).view(torch.bfloat16).float() if False else None
        true = w[row, kreal].float()
        dv = (dec[tl, kt, pos] << 16).view(torch.float32)
        delta = true - dv
        cta = row // (16 * R)
        counts = torch.bincount(cta, minlength=ncta)
        if int(counts.max()) > EXC:
            pass
        order = torch.argsort(cta)
        cta, row, kreal, delta = cta[order], row[order], kreal[order], delta[order]
        start = torch.cumsum(counts, 0) - counts
        slot = torch.arange(len(cta), device=w.device) - start[cta]
        exc[cta, slot, 0] = (row - cta * 16 * R).int()
        exc[cta, slot, 1] = kreal.int()
        exc[cta, slot, 2] = delta.view(torch.int32)
        excn = counts.int()
    return dict(stream=stream, exc=exc, excn=excn, base4=base * 0x01010101, nexc=len(bad))
def sf_pack(w, g12=False, R=1):
    N, K = w.shape
    if g12:
        q = sf_pack_g12(w.contiguous(), R)
        q.update(N=N, K=K, g12=True, R=R)
        return q
    return dict(w=sf_repack(w[:, sf_kperm(K).to(w.device)].contiguous()), N=N, K=K, g12=False)
def sf_linear(x, pk, cfg, pdl=False):
    W, NU, R, NT = cfg
    M, K = x.shape
    N = pk["N"]
    if K != pk["K"] or M > 8 * NT or N % (16 * R) or (K // 16) % (W * 4) or (K // 16) // W // 4 < max(1, NU - 1):
        pass
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    x = x.contiguous()
    if pk["g12"]:
        pass
    else:
        _sf.sfp_bf16(x, pk["w"], out, W, NU, R, NT, int(pdl))
    return out
import torch
from torch.utils.cpp_extension import load_inline
_PLT_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <vector>
#include <set>
#include <array>
#define PLTCK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, #x)
using Cfg = std::array<int64_t, 9>;
static cublasLtHandle_t PH = nullptr;
struct Plt {
  cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c;
  int64_t M, N, K, layout;
  std::vector<cublasLtMatmulAlgo_t> algos; std::vector<size_t> ws; std::set<Cfg> seen;
};
static std::vector<Plt> PL;
static int64_t PLT_WS = 0;
static Cfg cfg_of(const cublasLtMatmulAlgo_t& a) {
  Cfg c{};
  for (int i = 0; i < 9; ++i) {
    size_t wr = 0;
    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 2, &wr); c[i] = v; }
    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 4, &wr); c[i] = v; }
  }
  return c;
}
static bool cfg_set(cublasLtMatmulAlgo_t& a, int i, int64_t val) {
  if (i >= 7) { uint16_t v = val; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 2) == CUBLAS_STATUS_SUCCESS; }
  uint32_t v = val; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, 4) == CUBLAS_STATUS_SUCCESS;
}
static std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t at) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, at, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / 4);
  if (cublasLtMatmulAlgoCapGetAttribute(&a, at, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
  return v;
}
int64_t plt_new(int64_t M, int64_t N, int64_t K, int64_t layout, int64_t ws_bytes) {
  if (!PH) PLTCK(cublasLtCreate(&PH));
  PLT_WS = ws_bytes;
  Plt p; p.M = M; p.N = N; p.K = K; p.layout = layout;
  PLTCK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool row = layout & 1, wt = layout & 2;
  cublasOperation_t ta = (!row && !wt) ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = (row && !wt) ? CUBLAS_OP_T : CUBLAS_OP_N;
  PLTCK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  PLTCK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (row) {
    PLTCK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, M, K, K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, wt ? K : N, wt ? N : K, wt ? N : K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, M, N, N));
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto d : {p.a, p.b, p.c}) PLTCK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
  } else {
    PLTCK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, wt ? N : K, wt ? K : N, wt ? N : K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
    PLTCK(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N));
  }
  PL.push_back(p);
  return PL.size() - 1;
}
static int64_t admit(Plt& p, const cublasLtMatmulAlgo_t& a) {
  Cfg c = cfg_of(a);
  if (p.seen.count(c)) return -1;
  p.seen.insert(c);
  if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  if (c[2] <= 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t fl = 0; size_t wr = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &wr) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) return -1;
  if (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return -1;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(PH, p.op, p.a, p.b, p.c, p.c, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > (size_t)PLT_WS) return -1;
  p.algos.push_back(a); p.ws.push_back(r.workspaceSize);
  return p.algos.size() - 1;
}
int64_t plt_restore(int64_t pid, std::vector<int64_t> v) {
  Plt& p = PL.at(pid);
  cublasLtMatmulAlgo_t a{};
  if (cublasLtMatmulAlgoInit(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)v.at(0), &a) != CUBLAS_STATUS_SUCCESS) return -1;
  for (int i = 1; i < 9; ++i) if (!cfg_set(a, i, v[i]) && v[i] != 0) return -1;
  int64_t idx = admit(p, a);
  if (idx < 0) return -1;
  return cfg_of(p.algos[idx]) == Cfg{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]} ? idx : -1;
}
// Lab search: heuristic list (several workspace caps) + every algo id x tile x stage (x cluster shapes when the
int64_t plt_enumerate(int64_t pid, int64_t exhaustive) {
  Plt& p = PL.at(pid);
  cublasLtMatmulPreference_t pref;
  PLTCK(cublasLtMatmulPreferenceCreate(&pref));
  std::vector<cublasLtMatmulAlgo_t> heur;
  for (uint64_t w : {uint64_t(0), uint64_t(4 << 20), uint64_t(PLT_WS)}) {
    PLTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w)));
    std::vector<cublasLtMatmulHeuristicResult_t> r(128);
    int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(PH, p.op, p.a, p.b, p.c, p.c, pref, 128, r.data(), &got) != CUBLAS_STATUS_SUCCESS) continue;
    for (int i = 0; i < got; ++i) if (r[i].state == CUBLAS_STATUS_SUCCESS) { heur.push_back(r[i].algo); admit(p, r[i].algo); }
  }
  cublasLtMatmulPreferenceDestroy(pref);
  if (!exhaustive) return p.algos.size();
  for (auto a : heur) {
    for (int sk : {2, 3, 4, 6, 8}) { auto b = a; if (cfg_set(b, 2, sk) && cfg_set(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) admit(p, b); }
    for (int sw = 0; sw <= 1; ++sw) for (int cu = 0; cu <= 7; ++cu) for (int cl : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
      auto b = a; if (cfg_set(b, 4, sw) && cfg_set(b, 5, cu) && cfg_set(b, 8, cl)) admit(p, b);
    }
  }
  int ids[256]; int nid = 0;
  PLTCK(cublasLtMatmulAlgoGetIds(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                 256, ids, &nid));
  for (int i = 0; i < nid; ++i) {
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(PH, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                               ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
    auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS), stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
    for (auto t : tiles) for (auto s : stages) {
      auto b = a;
      if (!cfg_set(b, 1, t) || !cfg_set(b, 6, s)) continue;
      admit(p, b);
      if (tiles.size() > 100) for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) { auto c = b; if (cfg_set(c, 8, cl)) admit(p, c); }
    }
  }
  return p.algos.size();
}
std::vector<int64_t> plt_cfg(int64_t pid, int64_t idx) {
  Cfg c = cfg_of(PL.at(pid).algos.at(idx));
  std::vector<int64_t> v(c.begin(), c.end());
  v.push_back(PL[pid].ws[idx]);
  return v;
}
int64_t plt_run(int64_t pid, int64_t idx, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor work) {
  Plt& p = PL.at(pid);
  const float one = 1.f, zero = 0.f;
  const void* A = (p.layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (p.layout & 1) ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(PH, p.op, &one, A, p.a, B, p.b, &zero, out.data_ptr(), p.c, out.data_ptr(), p.c,
                                 &p.algos.at(idx), work.data_ptr(), p.ws.at(idx), at::cuda::getCurrentCUDAStream(x.get_device()));
}
int64_t plt_version() { return (int64_t)cublasLtGetVersion(); }"""
_PLT_MOD = None
def _plt_ext():
    global _PLT_MOD
PLT_WORKSPACE = 32 << 20
PLT_VERSION = 130101
PLT_PINS = {}
def plt_prepare(weights, pins=None):
    pins = PLT_PINS if pins is None else pins
    st = {"plans": {}, "log": []}
    m = _plt_ext()
    dev = next(iter(weights.values())).device
    if torch.cuda.get_device_capability(dev) != (9, 0) or m.plt_version() != PLT_VERSION:
        pass
    st["work"] = torch.empty(PLT_WORKSPACE, dtype=torch.uint8, device=dev)
    wt = {}
    g = torch.Generator(device=dev).manual_seed(7)
    for (M, name), (layout, cfg) in pins.items():
        w = weights[name].contiguous()
        N, K = w.shape
        if layout & 2:
            if name not in wt:
                wt[name] = w.t().contiguous()
            wm = wt[name]
        else:
            wm = w
        pid = m.plt_new(M, N, K, layout, PLT_WORKSPACE)
        idx = m.plt_restore(pid, list(cfg))
        x = torch.randn((M, K), device=dev, generator=g).to(torch.bfloat16)
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        rc = m.plt_run(pid, idx, x, wm, out, st["work"])
        ref = (x.float() @ w.float().T)
        err = ((out.float() - ref).norm() / ref.norm()).item() if rc == 0 else float("inf")
        if rc != 0 or not err < 1e-2 or not torch.isfinite(out).all():
            st["log"].append(f"proj_lt: {name} M={M} pin rc={rc} err={err:.2e} refused")
            continue
        st["plans"][(M, name)] = (pid, idx, wm, N)
    torch.cuda.synchronize(dev)
    return st
def plt_linear(x, name, n, st):
    hit = st["plans"].get((x.shape[0], name)) if st else None
    if hit is None or hit[3] != n or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 256:
        return None
    pid, idx, wm, _ = hit
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = _plt_ext().plt_run(pid, idx, x, wm, out, st["work"])
    return out
import torch
from torch.utils.cpp_extension import load_inline
RD_ESC_CAP = 32
RD_CFGS_HILO = [(1, 1, 8, 1, 16, 1), (2, 1, 8, 1, 16, 1), (4, 1, 8, 1, 16, 1), (1, 1, 4, 2, 16, 1), (2, 1, 4, 2, 16, 1),
                (1, 1, 8, 2, 8, 1), (2, 1, 8, 2, 8, 1), (4, 1, 8, 2, 8, 1), (4, 1, 4, 4, 8, 1),
                (1, 1, 8, 1, 16, 1, 0, 0, 4), (2, 1, 8, 1, 16, 1, 0, 0, 4), (4, 1, 8, 1, 16, 1, 0, 0, 4),
                (1, 1, 8, 1, 16, 1, 0, 0, 2), (2, 1, 8, 1, 16, 1, 0, 0, 8), (4, 1, 4, 4, 8, 1, 0, 0, 4),
                (2, 1, 8, 1, 16, 1, 0, 0, 8, 7), (4, 1, 8, 1, 16, 1, 0, 0, 8, 2),
                (1, 1, 8, 1, 16, 1, 0, 0, 1, 16)]
RD_CFGS_HILO12 = []
_RD_SRC = r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RDD __device__ __forceinline__
RDD int4 rd_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RDD uint4 rd_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RDD void rd_ldx4(uint4& a, uint4& b, uint4& c, uint4& d, const void* pa, const void* pb, const void* pc, const void* pd) {
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%16];\n\tld.global.nc.v4.u32 {%4,%5,%6,%7}, [%17];\n\t"
               "ld.global.nc.v4.u32 {%8,%9,%10,%11}, [%18];\n\tld.global.nc.v4.u32 {%12,%13,%14,%15}, [%19];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w),
                 "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w), "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
               : "l"(pa), "l"(pb), "l"(pc), "l"(pd));
}
RDD uint32_t rd_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
RDD void rd_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// j+4's offset (bits 4-6); value j+4's sign sits at bit 3 of byte j+1 (mod 4), so rotr(C, 4) lines values 4-7 up the same way. High byte = sign | (base + offset); T = base * 0x01010101 (base <= 120: no carry).
RDD void rd_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + T, h1 = (r & 0x87878787u) + T;
  a[0] = rd_prmt(L0, h0, 0x5140u); a[1] = rd_prmt(L0, h0, 0x7362u);
  a[2] = rd_prmt(L1, h1, 0x5140u); a[3] = rd_prmt(L1, h1, 0x7362u);
}
// rd2 lane escape slots: values 0-3 take Ta, values 4-7 take Tb (an escape adds its exponent delta to one byte of T)
RDD void rd_dec2(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Ta, uint32_t Tb, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + Ta, h1 = (r & 0x87878787u) + Tb;
  a[0] = rd_prmt(L0, h0, 0x5140u); a[1] = rd_prmt(L0, h0, 0x7362u);
  a[2] = rd_prmt(L1, h1, 0x5140u); a[3] = rd_prmt(L1, h1, 0x7362u);
}
RDD uint32_t rd_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RDD uint32_t rd_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
RDD uint32_t rd_mapa(uint32_t a, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d;
}
// Escape entry: seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7 (exponent bits 8..14 of that 16-bit half).
// EP 1 (decode lane s8, rd_linear(..., epi=(w, ss)); S 1 only): stores bf16(y_bf16 * w[row]) and red.adds each token's
template <int FMT, int MT, int WR, int WK, int KU, int S, int ST, int CP, int XS, int P, int O, int EP>
__global__ void __launch_bounds__(WR * WK * 32) rd_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
    void* __restrict__ outp, const uint32_t* __restrict__ esc, int m, int N, int K, uint32_t T,
    const __nv_bfloat16* __restrict__ ew, float* __restrict__ ess) {
  if constexpr ((O & 32) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NL = FMT == 1 ? 3 : FMT == 2 ? 8 : FMT == 3 ? 6 : 4, NW = WR * WK;
  constexpr bool HL = FMT == 2 || FMT == 3;
  constexpr int SLOT = WR * MT * 32;
  constexpr int OWN = SLOT / P;
  static_assert(SLOT % P == 0 && P <= S, "rd_gemv: P must divide the CTA slot and not exceed S");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  static_assert(!EP || (S == 1 && !HL && SLOT <= WR * WK * 32), "rd_gemv: EP needs S 1, bf16 output, one emit pass");
  float ew0 = 0.f, ew1 = 0.f;
  if constexpr (EP != 0) {
    if ((int)threadIdx.x < SLOT) {
      const int rA = (O & 2 ? blockIdx.x / S : blockIdx.x) * WR * 16 + ((threadIdx.x >> 5) / MT) * 16 + ((threadIdx.x & 31) >> 2);
      ew0 = __bfloat162float(ew[rA]); ew1 = __bfloat162float(ew[rA + 8]);
    }
  }
  float4* part = reinterpret_cast<float4*>(smem);
  float4* recv = part + NW * MT * 32;
  int4* ring = reinterpret_cast<int4*>(recv + S * SLOT);
  constexpr int XW = WK * KU * 64 + 8;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(ring + CP * NW * NL * 32);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int bx = O & 2 ? (int)blockIdx.x / S : (int)blockIdx.x, by = O & 2 ? (int)blockIdx.x % S : (int)blockIdx.y;
  const int GX = O & 2 ? (int)gridDim.x / S : (int)gridDim.x, G = GX * S * NW;
  const int gw = (by * GX + bx) * NW + warp;
  const int c0 = (by * WK + wk) * KU;
  const uint32_t bar = rd_smem(&s_bar);
  uint32_t rank = 0;
  auto cluster_init = [&]() {
    if constexpr (S > 1) {
      rank = O & 2 ? (uint32_t)by : rd_rank();
      if (rank < P && tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((O & 8 ? S : S - 1) * OWN * 16)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
  };
  if constexpr (!(O & 1)) cluster_init();
  uint32_t my_e = 0xFFFFFFFFu, nxt = 0xFFFFFFFFu;
  int ep = 0;
  if constexpr (FMT == 1 || FMT == 3) {
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(my_e) : "l"(esc + (size_t)gw * 32 + lane));
    nxt = __shfl_sync(0xffffffffu, my_e, 0);
  }
  if constexpr (XS == 1) {
    const int ks = WK * KU * 64;
    for (int v = tid; v < 8 * MT * (ks / 8); v += NW * 32) {
      const int t = v / (ks / 8), c = v % (ks / 8);
      const void* src = x + (size_t)min(t, m - 1) * K + (size_t)by * ks + c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(rd_smem(sx + t * XW + c * 8)), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const size_t sstride = (size_t)G * (NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  auto stage = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = rd_smem(ring + ((slot * NW + warp) * NL + l) * 32 + lane);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(wq + (size_t)si * sstride + l * 32) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage(q, q);
  int4 w[ST][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);
    }
    if constexpr (XS == 0) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = rd_ldx(xp); xv[slot][n][1] = rd_ldx(xp + 8);
      }
    }
  };
  if constexpr ((O & 16) != 0) {
    static_assert(XS == 0, "rd_gemv O&16: x must not be staged before the wait");
    if constexpr (CP == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[s][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
    for (int s = 0; s < ST; ++s)
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
      }
  } else {
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
  }
  if constexpr (XS == 9) {
    static_assert(CP == 0, "rd XS 9: no weight ring");
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K;
      xv[0][n][0] = rd_ldx(xp); xv[0][n][1] = rd_ldx(xp + 8);
    }
  }
  if constexpr (O & 1) {
    __syncthreads();
    cluster_init();
  }
  if constexpr (XS == 1) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
  }
  constexpr bool SPLIT = HL && (O & 4);
  float acc[MT][4], acc2[SPLIT ? MT : 1][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int n = 0; n < (SPLIT ? MT : 1); ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          int4& v = w[s][l];
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                       : "r"(rd_smem(ring + (((si % CP) * NW + warp) * NL + l) * 32 + lane)) : "memory");
        }
        stage(si % CP, si + CP);
      }
      uint32_t A[FMT == 3 ? 32 : 16];
      if constexpr (FMT == 3) {
        const uint32_t Th = (T & 255u) * 0x01010101u, Tl = ((T >> 8) & 255u) * 0x01010101u;
        rd_dec(w[s][0].x, w[s][0].y, w[s][2].x, Th, A + 0);
        rd_dec(w[s][0].z, w[s][0].w, w[s][2].y, Th, A + 4);
        rd_dec(w[s][1].x, w[s][1].y, w[s][2].z, Th, A + 8);
        rd_dec(w[s][1].z, w[s][1].w, w[s][2].w, Th, A + 12);
        rd_dec(w[s][3].x, w[s][3].y, w[s][5].x, Tl, A + 16);
        rd_dec(w[s][3].z, w[s][3].w, w[s][5].y, Tl, A + 20);
        rd_dec(w[s][4].x, w[s][4].y, w[s][5].z, Tl, A + 24);
        rd_dec(w[s][4].z, w[s][4].w, w[s][5].w, Tl, A + 28);
      } else if constexpr (FMT == 1) {
        rd_dec(w[s][0].x, w[s][0].y, w[s][2].x, T, A + 0);
        rd_dec(w[s][0].z, w[s][0].w, w[s][2].y, T, A + 4);
        rd_dec(w[s][1].x, w[s][1].y, w[s][2].z, T, A + 8);
        rd_dec(w[s][1].z, w[s][1].w, w[s][2].w, T, A + 12);
      } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) { A[4*l] = w[s][l].x; A[4*l+1] = w[s][l].y; A[4*l+2] = w[s][l].z; A[4*l+3] = w[s][l].w; }
      }
      uint32_t A2[FMT == 2 ? 16 : 1];
      if constexpr (FMT == 2) {
#pragma unroll
        for (int l = 0; l < 4; ++l) { A2[4*l] = w[s][4+l].x; A2[4*l+1] = w[s][4+l].y; A2[4*l+2] = w[s][4+l].z; A2[4*l+3] = w[s][4+l].w; }
      }
      if constexpr (XS == 9) {
#pragma unroll
        for (int n = 0; n < MT; ++n) { xv[s][n][0] = xv[0][n][0]; xv[s][n][1] = xv[0][n][1]; }
      }
      uint32_t b[MT][8];
      if constexpr (XS == 2) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
        }
      }
      if constexpr (XS == 1) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const uint32_t a0 = rd_smem(sx + (n * 8 + (lane >> 2)) * XW + (wk * KU + si) * 64 + (lane & 3) * 16);
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[s][n][0].x), "=r"(xv[s][n][0].y), "=r"(xv[s][n][0].z), "=r"(xv[s][n][0].w) : "r"(a0));
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[s][n][1].x), "=r"(xv[s][n][1].y), "=r"(xv[s][n][1].z), "=r"(xv[s][n][1].w) : "r"(a0 + 16));
        }
      }
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
      if constexpr (FMT == 1 || FMT == 3) {
        while ((nxt >> 18) == (uint32_t)si) {
          if (lane == (int)((nxt >> 13) & 31u)) {
            const uint32_t reg = (nxt >> 8) & 31u, xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
            for (int r = 0; r < (FMT == 3 ? 32 : 16); ++r) if (reg == (uint32_t)r) A[r] ^= xr;
          }
          ++ep;
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        }
      }
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          rd_mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
          if constexpr (XS == 9) {
            if (q == 3 && si + 1 < KU) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + (si + 1) * 64;
              xv[0][n][0] = rd_ldx(xp); xv[0][n][1] = rd_ldx(xp + 8);
            }
          }
          if constexpr (SPLIT) rd_mma(acc2[n], (FMT == 3 ? A + 16 : A2) + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
          else if constexpr (HL) rd_mma(acc[n], (FMT == 3 ? A + 16 : A2) + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
        }
    }
  }
#pragma unroll
  for (int n = 0; n < MT; ++n) {
    if constexpr (SPLIT) part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0] + acc2[n][0], acc[n][1] + acc2[n][1], acc[n][2] + acc2[n][2], acc[n][3] + acc2[n][3]);
    else part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  }
  __syncthreads();
  const int row0 = bx * WR * 16;
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, n = (idx >> 5) % MT, r = (idx >> 5) / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + r * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) {
        if constexpr (HL) reinterpret_cast<float*>(outp)[(size_t)tok * N + row] = vv[c];
        else if constexpr (EP != 0) {
          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + row] =
              __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(vv[c])) * ((c >> 1) ? ew1 : ew0));
        }
        else reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    }
    if constexpr (EP != 0) {
      float q[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const float a0 = __bfloat162float(__float2bfloat16_rn(vv[u])), a1 = __bfloat162float(__float2bfloat16_rn(vv[2 + u]));
        q[u] = a0 * a0 + a1 * a1;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) q[u] += __shfl_xor_sync(0xffffffffu, q[u], o);
      }
      const int t0 = n * 8 + 2 * (ln & 3);
      if (ln < 4) {
        if (t0 < m) atomicAdd(ess + t0, q[0]);
        if (t0 + 1 < m) atomicAdd(ess + t0 + 1, q[1]);
      }
    }
  };
  if constexpr (S == 1) {
    for (int idx = tid; idx < SLOT; idx += NW * 32) {
      const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
      for (int k = 0; k < WK; ++k) { const float4 p = part[((k * WR + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit(idx, v);
    }
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int idx = tid; idx < SLOT; idx += NW * 32) {
      const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
      for (int k = 0; k < WK; ++k) { const float4 p = part[((k * WR + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      const uint32_t dr = (uint32_t)(idx / OWN);
      float4* dst = recv + (size_t)rank * OWN + (idx % OWN);
      if (!(O & 8) && dr == rank) *dst = v;
      else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                        ::"r"(rd_mapa(rd_smem(dst), dr)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rd_mapa(bar, dr)) : "memory");
    }
    if (rank >= (uint32_t)P) return;
    if constexpr (!(O & 8)) __syncthreads();
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    for (int idx = tid; idx < OWN; idx += NW * 32) {
      float4 v = recv[idx];
#pragma unroll
      for (int q = 1; q < S; ++q) { const float4 p = recv[(size_t)q * OWN + idx]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit((int)rank * OWN + idx, v);
    }
  }
}
template <int FMT, int MT, int WR, int WK, int KU, int S, int ST, int CP, int XS, int P, int O, int EP = 0>
static int rd_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, uint32_t T, int64_t stream,
                       int64_t ew = 0, int64_t ess = 0) {
  auto kern = rd_gemv<FMT, MT, WR, WK, KU, S, ST, CP, XS, P, O, EP>;
  if (N % (16 * WR) || (int64_t)S * WK * KU * 64 != K || KU % ST || m < 1 || m > 8 * MT) return -1;
  const int sm = (WR * WK * MT * 32 + S * WR * MT * 32 / P) * 16 + CP * WR * WK * (FMT == 1 ? 3 : FMT == 2 ? 8 : FMT == 3 ? 6 : 4) * 32 * 16 +
                 (XS == 1 ? 8 * MT * (WK * KU * 64 + 8) * 2 : 0);
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -2;
    if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = O & 2 ? dim3(N / (16 * WR) * S, 1, 1) : dim3(N / (16 * WR), S, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = O & 2 ? S : 1; at[0].val.clusterDim.y = O & 2 ? 1 : S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  if (O & 16) {
    at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at; lc.numAttrs += 1;
  }
  cudaLaunchKernelEx(&lc, kern, (const int4*)wp, (const __nv_bfloat16*)x, (void*)out, (const uint32_t*)esc, m, N, K, T,
                     (const __nv_bfloat16*)ew, (float*)ess);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
// ---- rd2 (lane proj-1027d/e, BEAM N9): RT row tiles per warp (the warp's RT units of one k chunk share each x fragment load), FMT 1 only,
// warp-uniform mask); Stream + slots = rd2_pack(w, cfg). Exact: bitwise equal to rd_gemv's XOR patch (rd_selfcheck).
template <int MT, int RT, int WK, int KU, int S, int ST, int XS, int E, int PT = 0>
__global__ void __launch_bounds__(WK * 32) rd2_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m, int N, int K, uint32_t T) {
  // PT 1 = PDL primary (rd_gemv O & 32): let a PDL-launched consumer start its independent loads at once
  if constexpr (PT != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NL = 3, NW = RT * WK, SLOT = RT * MT * 32;
  static_assert(E > 0, "rd2_gemv: E = 0 would ignore escapes (lab oracle only)");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  float4* part = reinterpret_cast<float4*>(smem);
  float4* recv = part + NW * MT * 32;
  constexpr int XD = XS == 4 ? 2 : XS == 5 ? 3 : 0;
  uint4* xr = reinterpret_cast<uint4*>(recv + S * SLOT);
  const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31;
  const int bx = blockIdx.x, by = blockIdx.y, GX = gridDim.x, G = GX * S * NW;
  const int gw0 = (by * GX + bx) * NW + wk * RT;
  const int c0 = (by * WK + wk) * KU;
  const uint32_t bar = rd_smem(&s_bar);
  uint32_t lev[E ? RT * E : 1];
  if constexpr (E > 0) {
#pragma unroll
    for (int q = 0; q < RT * E; ++q)
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(lev[q]) : "l"(esc + ((size_t)(gw0 + q / E) * E + q % E) * 32 + lane));
  }
  uint32_t rank = 0;
  if constexpr (S > 1) {
    rank = rd_rank();
    if (rank == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((S - 1) * SLOT * 16)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int4* wq = wp + (size_t)gw0 * (NL * 32) + lane;
  const size_t sstride = (size_t)G * (NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  auto cpx = [&](int s) {
    if constexpr (XD > 0) {
      if (s < KU) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          const uint32_t d = rd_smem(xr + (((wk * XD + s % XD) * MT + n) * 2) * 32 + lane);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(d), "l"(xp) : "memory");
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(d + 512), "l"(xp + 8) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < XD - 1; ++q) cpx(q);
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][r][l] = rd_ldw(wq + (size_t)s * sstride + (r * NL + l) * 32);
    if constexpr (XS == 0) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = rd_ldx(xp); xv[slot][n][1] = rd_ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  uint32_t lei[E ? RT * E : 1], lk[E ? RT * E : 1], ldd[E ? RT * E : 1], um[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) um[r] = 0;
  if constexpr (E > 0) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      uint32_t mm = 0;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const uint32_t v = lev[r * E + e];
        lei[r * E + e] = v >> 16; lk[r * E + e] = (v >> 8) & 7u;
        ldd[r * E + e] = (uint32_t)((int32_t)(v << 24) >> 24) << (8 * ((v >> 11) & 3u));
        mm |= (v >> 16) < 32u ? 1u << (v >> 16) : 0u;
      }
      um[r] = __reduce_or_sync(0xffffffffu, mm);
    }
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int n = 0; n < MT; ++n) acc[r][n][0] = acc[r][n][1] = acc[r][n][2] = acc[r][n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t A[RT][16];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (E > 0 && ((um[r] >> si) & 1u)) {
          uint32_t Tk[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            uint32_t t = T;
#pragma unroll
            for (int e = 0; e < E; ++e) t += (lei[r * E + e] == (uint32_t)si && lk[r * E + e] == (uint32_t)k) ? ldd[r * E + e] : 0u;
            Tk[k] = t;
          }
          rd_dec2(w[s][r][0].x, w[s][r][0].y, w[s][r][2].x, Tk[0], Tk[1], A[r] + 0);
          rd_dec2(w[s][r][0].z, w[s][r][0].w, w[s][r][2].y, Tk[2], Tk[3], A[r] + 4);
          rd_dec2(w[s][r][1].x, w[s][r][1].y, w[s][r][2].z, Tk[4], Tk[5], A[r] + 8);
          rd_dec2(w[s][r][1].z, w[s][r][1].w, w[s][r][2].w, Tk[6], Tk[7], A[r] + 12);
        } else {
          rd_dec(w[s][r][0].x, w[s][r][0].y, w[s][r][2].x, T, A[r] + 0);
          rd_dec(w[s][r][0].z, w[s][r][0].w, w[s][r][2].y, T, A[r] + 4);
          rd_dec(w[s][r][1].x, w[s][r][1].y, w[s][r][2].z, T, A[r] + 8);
          rd_dec(w[s][r][1].z, w[s][r][1].w, w[s][r][2].w, T, A[r] + 12);
        }
      }
      if constexpr (XS == 2) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          xv[s][n][0] = rd_ldx(xp); xv[s][n][1] = rd_ldx(xp + 8);
        }
      }
      if constexpr (XD > 0) {
        cpx(si + XD - 1);
        asm volatile("cp.async.wait_group %0;" ::"n"(XD - 1) : "memory");
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint4& v = xv[s][n][h];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(rd_smem(xr + (((wk * XD + si % XD) * MT + n) * 2 + h) * 32 + lane)) : "memory");
          }
      }
      if constexpr (XS == 3) {
#pragma unroll
        for (int n = 0; n < MT; n += 2) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          const __nv_bfloat16* xq = x0 + (size_t)min(n * 8 + 8 + (lane >> 2), m - 1) * K + si * 64;
          rd_ldx4(xv[s][n][0], xv[s][n][1], xv[s][n + 1][0], xv[s][n + 1][1], xp, xp + 8, xq, xq + 8);
        }
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) rd_mma(acc[r][n], A[r] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int n = 0; n < MT; ++n) part[((wk * RT + r) * MT + n) * 32 + lane] = make_float4(acc[r][n][0], acc[r][n][1], acc[r][n][2], acc[r][n][3]);
  __syncthreads();
  const int row0 = bx * RT * 16;
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, n = (idx >> 5) % MT, r = (idx >> 5) / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + r * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  };
  auto csum = [&](int idx) {
    const int r = (idx >> 5) / MT, rest = idx - r * MT * 32;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int k = 0; k < WK; ++k) { const float4 p = part[((k * RT + r) * MT) * 32 + rest]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
    return v;
  };
  if constexpr (S == 1) {
    for (int idx = tid; idx < SLOT; idx += WK * 32) emit(idx, csum(idx));
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int idx = tid; idx < SLOT; idx += WK * 32) {
      const float4 v = csum(idx);
      float4* dst = recv + (size_t)rank * SLOT + idx;
      if (rank == 0) *dst = v;
      else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                        ::"r"(rd_mapa(rd_smem(dst), 0)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rd_mapa(bar, 0)) : "memory");
    }
    if (rank != 0) return;
    __syncthreads();
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    for (int idx = tid; idx < SLOT; idx += WK * 32) {
      float4 v = recv[idx];
#pragma unroll
      for (int q = 1; q < S; ++q) { const float4 p = recv[(size_t)q * SLOT + idx]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      emit(idx, v);
    }
  }
}
template <int MT, int RT, int WK, int KU, int S, int ST, int XS, int E, int PT = 0>
static int rd2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, uint32_t T, int64_t stream) {
  auto kern = rd2_gemv<MT, RT, WK, KU, S, ST, XS, E, PT>;
  if (N % (16 * RT) || (int64_t)S * WK * KU * 64 != K || KU % ST || m < 1 || m > 8 * MT) return -1;
  const int sm = (RT * WK * MT * 32 + S * RT * MT * 32) * 16 + (XS >= 4 ? WK * (XS == 4 ? 2 : 3) * MT * 2 * 32 * 16 : 0);
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) return -2;
    if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (16 * RT), S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, (const int4*)wp, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (const uint32_t*)esc, m, N, K, T);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int rd2_launch(int mt, int rt, int wk, int ku, int s, int st, int xs, int e, int pt, int64_t wp, int64_t x, int64_t out, int64_t esc,
               int m, int N, int K, int64_t T, int64_t stream) {
@@RD2CASES@@
  return -99;
}
int rd_launch(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, int64_t wp, int64_t x, int64_t out,
              int64_t esc, int m, int N, int K, int64_t T, int64_t stream) {
@@CASES@@
  return -99;
}
int rd_launch_ep(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, int64_t wp, int64_t x, int64_t out,
                 int64_t esc, int m, int N, int K, int64_t T, int64_t stream, int64_t ew, int64_t ess) {
@@EPCASES@@
  return -99;
}"""
RD_CFGS = [
    (1, 1, 4, 8, 4, 2), (1, 1, 4, 8, 4, 1), (2, 1, 4, 8, 4, 1), (2, 1, 4, 8, 4, 2), (4, 1, 4, 8, 4, 1),
    (1, 2, 16, 8, 1, 1), (1, 2, 16, 8, 1, 2), (1, 1, 16, 8, 1, 2), (2, 2, 16, 8, 1, 1), (2, 1, 16, 8, 1, 2),
    (1, 1, 8, 8, 2, 2), (2, 1, 8, 8, 2, 1), (2, 1, 8, 4, 4, 1),
    (1, 1, 4, 4, 4, 2), (2, 1, 4, 4, 4, 1), (1, 2, 8, 8, 1, 2), (2, 2, 8, 8, 1, 1), (2, 1, 8, 8, 1, 1),
    (1, 1, 8, 2, 1, 2), (1, 2, 4, 4, 1, 2), (2, 1, 4, 4, 1, 1), (1, 1, 4, 4, 1, 2),
    (2, 1, 8, 16, 1, 2), (2, 2, 4, 16, 1, 2), (2, 1, 8, 16, 1, 1), (2, 2, 4, 16, 1, 1), (2, 2, 8, 8, 1, 2),
    (2, 1, 4, 16, 1, 2), (2, 2, 8, 4, 1, 2),
    (2, 1, 8, 16, 1, 1, 2), (2, 1, 8, 16, 1, 1, 3), (2, 2, 4, 16, 1, 1, 2), (2, 1, 4, 16, 1, 1, 2), (1, 2, 16, 8, 1, 1, 2),
    (1, 1, 4, 8, 4, 1, 2), (2, 1, 4, 8, 4, 1, 2), (1, 1, 8, 2, 1, 1, 2),
    (4, 1, 4, 8, 4, 1, 0, 1), (4, 1, 4, 8, 4, 2, 0, 1), (4, 1, 8, 4, 4, 1, 0, 1), (4, 2, 4, 8, 4, 1, 0, 1), (4, 1, 8, 8, 2, 1, 0, 1),
    (4, 1, 4, 4, 4, 1, 0, 1), (4, 1, 4, 4, 4, 2, 0, 1), (4, 2, 4, 4, 4, 1, 0, 1), (4, 1, 8, 2, 4, 1, 0, 1), (4, 1, 4, 2, 1, 1, 0, 1),
    (4, 2, 4, 2, 1, 1, 0, 1), (4, 1, 8, 2, 1, 1, 0, 1), (2, 1, 4, 8, 4, 1, 0, 1), (2, 1, 4, 4, 4, 1, 0, 1),
    (4, 1, 4, 8, 4, 2, 0, 2), (4, 1, 4, 8, 4, 1, 0, 2), (4, 1, 8, 4, 4, 2, 0, 2), (4, 1, 8, 8, 2, 2, 0, 2), (4, 2, 16, 8, 1, 1, 0, 2),
    (4, 1, 8, 16, 1, 2, 0, 2), (4, 1, 4, 4, 4, 2, 0, 2), (4, 2, 4, 16, 1, 2, 0, 2), (4, 1, 4, 16, 1, 2, 0, 2), (4, 1, 8, 2, 1, 2, 0, 2),
    (4, 1, 4, 4, 1, 2, 0, 2), (2, 1, 4, 8, 4, 2, 0, 2), (2, 1, 8, 16, 1, 2, 0, 2), (2, 2, 4, 16, 1, 2, 0, 2),
    (4, 1, 4, 8, 4, 1, 0, 9), (4, 1, 8, 16, 1, 1, 0, 9), (4, 1, 4, 16, 1, 1, 0, 9),
]
def _cfg7(c):
    c = tuple(c) + (0,) * (8 - len(c))
    c = c if len(c) >= 9 else c + (1,)
    return c if len(c) == 10 else c + (0,)
RD_CFGS_EP = [(2, 1, 8, 16, 1, 2), (4, 1, 8, 16, 1, 2, 0, 2), (4, 1, 8, 16, 1, 1, 0, 9)]
def _rd_ep_cases():
    out = []
    for fmt in (0, 1):
        for c in RD_CFGS_EP:
            mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(c)
            out.append(f"  if (fmt=={fmt}&&mt=={mt}&&wr=={wr}&&wk=={wk}&&ku=={ku}&&s=={s}&&st=={st}&&cp=={cp}&&xs=={xs}&&p=={p}&&o=={o}) return "
                       f"rd_launch_t<{fmt},{mt},{wr},{wk},{ku},{s},{st},{cp},{xs},{p},{o},1>(wp, x, out, esc, m, N, K, (uint32_t)T, stream, ew, ess);")
    return "\n".join(out)
RD2_CFGS = [(1, 1, 4, 8, 4, 2, 0, 2), (2, 1, 4, 8, 4, 2, 4, 2), (2, 1, 4, 4, 1, 1, 0, 2), (2, 1, 4, 8, 4, 2, 4, 2, 1),
            (1, 1, 8, 2, 1, 1, 4, 2)]
# decw10d gp: rd2 neighbour candidates (compiled in every variant, pt 0 and 1; DL_GP picks per site)
RD2_CAND = [(1, 1, 4, 4, 8, 2, 0, 2), (1, 1, 8, 8, 2, 2, 0, 2), (1, 1, 4, 8, 4, 1, 0, 2), (1, 2, 4, 8, 4, 1, 0, 2),
            (1, 1, 4, 16, 2, 2, 0, 2), (1, 1, 2, 8, 8, 2, 0, 2), (1, 1, 8, 4, 4, 2, 0, 2), (1, 1, 4, 8, 4, 4, 0, 2),
            (2, 1, 4, 4, 8, 2, 4, 2), (2, 1, 4, 8, 4, 1, 4, 2), (2, 1, 8, 8, 2, 2, 4, 2), (2, 1, 4, 8, 4, 2, 0, 2),
            (2, 1, 8, 4, 4, 2, 4, 2)]  # every one has S * WK * KU * 64 == K (8192) and KU % ST == 0
RD2_CFGS = RD2_CFGS + [c for c in RD2_CAND] + [c + (1,) for c in RD2_CAND + [(1, 1, 4, 8, 4, 2, 0, 2)]]  # qkv:8 PT keeps its pt-1 twin
_GP = dict(kv.partition("=")[::2] for kv in __import__("os").environ.get("DL_GP", "rb:16=5.4.1.0+sf:o:8=8.2.2.1").split("+") if kv)
def _c9(c):
    return tuple(c) + (0,) * (9 - len(c))
def _rd2_cases():
    return "\n".join(f"  if (mt=={c[0]}&&rt=={c[1]}&&wk=={c[2]}&&ku=={c[3]}&&s=={c[4]}&&st=={c[5]}&&xs=={c[6]}&&e=={c[7]}&&pt=={c[8]}) return "
                     f"rd2_launch_t<{','.join(map(str, c))}>(wp, x, out, esc, m, N, K, (uint32_t)T, stream);" for c in map(_c9, RD2_CFGS))
def _rd_cases():
    out = []
    for fmt in (0, 1, 2, 3):
        for c in (RD_CFGS if fmt < 2 else RD_CFGS_HILO if fmt == 2 else RD_CFGS_HILO12):
            mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(c)
            out.append(f"  if (fmt=={fmt}&&mt=={mt}&&wr=={wr}&&wk=={wk}&&ku=={ku}&&s=={s}&&st=={st}&&cp=={cp}&&xs=={xs}&&p=={p}&&o=={o}) return "
                       f"rd_launch_t<{fmt},{mt},{wr},{wk},{ku},{s},{st},{cp},{xs},{p},{o}>(wp, x, out, esc, m, N, K, (uint32_t)T, stream);")
    return "\n".join(out)
_RD_MOD = None
def _rd_ext():
    global _RD_MOD
def rd_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def rd_encode12(v):
    r, c = v.shape[:2]
    dev = v.device
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    sign = (v >> 15) & 1
    dpos = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    spos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << dpos) + (sign.view(r, c, 32, 4, 8).long() << spos)).sum(-1)
    code = _i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo = (v & 255).to(torch.uint8)
    data = torch.stack([lo[..., :16], lo[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base)
def rd_decode12(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    dpos = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    spos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = ((code[..., None] >> dpos) & 7).reshape(r, c, 32, 32)
    s = ((code[..., None] >> spos) & 1).reshape(r, c, 32, 32)
    val = ((s << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, x7 = esc
    val[er, ec, el, ev] ^= (x7 << 8).to(torch.int32)
    return val
def rd_pack(w, cfg, allow12=True, hilo12=False):
    mt, wr, wk, ku, s, st, cp, xs, p, o = _cfg7(cfg)
    N, K = w.shape
    R, C = N // 16, K // 64
    v = rd_units(w) if w.dtype == torch.bfloat16 else None
    gx, nw = R // wr, wr * wk
    G = gx * s * nw
    dev = w.device
    fmt, base, escl = 0, 0, None
    if w.dtype == torch.float32:
        hi = w.to(torch.bfloat16)
        big = torch.isinf(hi) & torch.isfinite(w)
        hi = torch.where(big, torch.full_like(hi, torch.finfo(torch.bfloat16).max).copysign(w.to(torch.bfloat16)), hi)
        lo = (w - hi.float()).to(torch.bfloat16)
        parts = []
        for h in (hi, lo):
            u = rd_units(h).view(R, C, 32, 4, 8).permute(0, 1, 3, 2, 4)
            parts.append(torch.where(u >= 32768, u - 65536, u).to(torch.int16).contiguous().view(torch.uint8).view(R, C, 2048))
        data, fmt, allow12 = torch.cat(parts, -1).contiguous(), 2, False
        if hilo12 and _cfg7(cfg) in {_cfg7(c) for c in RD_CFGS_HILO12}:
            pass
    if allow12:
        data, base, escl = rd_encode12(v)
        if not torch.equal(rd_decode12(data, base, escl), v):
            pass
        else:
            fmt = 1
    B = data.shape[-1]
    si = torch.arange(ku, device=dev).view(ku, 1)
    gw = torch.arange(G, device=dev).view(1, G)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = bx * wr + wri
    chunk = (by * wk + wki) * ku + si
    wp = data.view(R * C, B)[(tile * C + chunk).reshape(-1)].contiguous().view(-1)
    esc = torch.full((G, RD_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if fmt in (1, 3) and escl[0].numel():
        er, ec, el, ev, x7 = escl
        bx_e, wr_e = er // wr, er % wr
        by_e, rem = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem // ku, rem % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > RD_ESC_CAP:
            pass
        order = torch.argsort(g_e * 4096 + s_e)
        g_s, s_s = g_e[order], s_e[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        half = ev[order] % 2
        entry = (s_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (half.long() << 7) | x7[order].long()
        esc[g_s, rank] = _i32(entry)
    return {"wp": wp, "esc": esc, "T": base if fmt == 3 else base * 0x01010101, "fmt": fmt, "cfg": cfg, "N": N, "K": K}
def rd2_pack(w, c):
    mt, rt, wk, ku, s_, st, xs, E = tuple(c)[:8]
    if E < 1 or _c9(c) not in {_c9(q) for q in RD2_CFGS}:
        pass
    pk = rd_pack(w, (mt, rt, wk, ku, s_, st, 0, xs))
    N, K = w.shape
    dev = w.device
    _, base, escl = rd_encode12(rd_units(w))
    gx, nw = (N // 16) // rt, rt * wk
    G = gx * s_ * nw
    slots = torch.full((G, E, 32), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = escl
    if er.numel():
        by_e, rem = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem // ku, rem % ku
        g_e = (by_e * gx + er // rt) * nw + wk_e * rt + er % rt
        gl = g_e * 32 + el
        o2 = torch.argsort(gl)
        gls = gl[o2]
        rk = torch.arange(len(gls), device=dev) - torch.searchsorted(gls, gls)
        if int(rk.max()) >= E:
            return None
        evo = ev[o2]
        reg, half = evo // 2, evo % 2
        k, j = reg // 2, (reg % 2) * 2 + half
        delta = (x7[o2] ^ base) - base
        word = (s_e[o2].long() << 16) | (j.long() << 11) | (k.long() << 8) | (delta.long() & 0xFF)
        slots[g_e[o2], rk, el[o2]] = _i32(word)
        q = slots.view(-1).long() & 0xFFFFFFFF
        live = q != 0xFFFFFFFF
        gi = torch.arange(G, device=dev).view(G, 1, 1).expand(G, E, 32).reshape(-1)[live]
        li = torch.arange(32, device=dev).view(1, 1, 32).expand(G, E, 32).reshape(-1)[live]
        q = q[live]
        d = ((q & 0xFF) ^ 0x80) - 0x80
        vi = ((q >> 8) & 7) * 4 + ((q >> 11) & 3)
        got = torch.stack([gi, q >> 16, li, vi, (base + d) & 127], 1)
        want = torch.stack([g_e, s_e, el, ev, x7 ^ base], 1).long()
        if got.shape != want.shape or not torch.equal(torch.unique(got, dim=0), torch.unique(want, dim=0)):
            pass
    return dict(pk, esc=slots.view(-1), rd2=_c9(c))
def rd_linear(x, pk, out=None, epi=None):
    if epi is not None and pk is not None and (_cfg7(pk["cfg"]) not in {_cfg7(c) for c in RD_CFGS_EP} or pk["fmt"] in (2, 3)):
        pass
    if pk is None or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[1] != pk["K"] or x.data_ptr() % 16:
        pass
    m = x.shape[0]
    mt = pk["cfg"][0]
    if out is None:
        out = torch.empty((m, pk["N"]), device=x.device, dtype=torch.float32 if pk["fmt"] in (2, 3) else torch.bfloat16)
    if "rd2" in pk:
        rc = _rd_ext().rd2_launch(*pk["rd2"], pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(), m,
                                  pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream)
        return out
    if epi is not None:
        rc = _rd_ext().rd_launch_ep(pk["fmt"], *_cfg7(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                    pk["esc"].data_ptr(), m, pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream,
                                    epi[0].data_ptr(), epi[1].data_ptr())
    else:
        rc = _rd_ext().rd_launch(pk["fmt"], *_cfg7(pk["cfg"]), pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(),
                                m, pk["N"], pk["K"], pk["T"], torch.cuda.current_stream().cuda_stream)
    return out
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
nf_BF16_MAX = 3.3895313892515355e38
nf_OLAYER_CUDA = r"""#include <cuda.h>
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
}"""
nf_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
def nf_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return ol_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for (i, c) in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns))
    return nf_OLAYER_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)
def nf_build_olayer(configs):
    for cfg in configs:
        (bn, bk, st, pipe, pack, hint, *groups) = cfg
        tw = groups[0] if groups else 1
    source = nf_olayer_source(configs)
    name = 'olayer_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, nf_OLAYER_CPP, cuda_sources=source, functions=['ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)
def nf_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
nf_OLAYER_PRIMARY_CONFIGS = [(16, 256, 3, 3, 1, 1), (32, 128, 8, 1, 1, 1), (64, 128, 4, 3, 1, 1), (128, 128, 4, 3, 1, 1), (128, 64, 5, 3, 1, 1, 2)]
nf_OLAYER_NEARBY_CONFIGS = {bn: (bn, 128, 4, 3, 1, 1) if bn <= 128 else (bn, 64, min(8, 227000 // ((64 + bn) * 128 + 16)), 3, 1, 1) for bn in range(72, 249, 8)}
# decw8b DL_OLC: extra T=16/32 ol rings small enough to co-reside with the attention CTAs (always compiled)
nf_OLAYER_CONFIGS = list(dict.fromkeys(nf_OLAYER_PRIMARY_CONFIGS + list(nf_OLAYER_NEARBY_CONFIGS.values()) + [(16, 256, 4, 3, 1, 1)]))
_OLC = {16: 0, 32: 1}
for _kv in [t for t in __import__("os").environ.get("DL_OLC", "16:16.256.4.3").split("+") if t]:
    _k, _v = _kv.split(":")
    _c = tuple(int(t) for t in _v.split(".")) + (1, 1)
    assert _c in nf_OLAYER_CONFIGS and _c[0] == int(_k), ("DL_OLC: not a compiled ol config", _kv)
    _OLC[int(_k)] = nf_OLAYER_CONFIGS.index(_c)
def nf_prepare_olayer_candidates(weights, configs) -> dict:
    weight = weights['o'].contiguous()
    return {'enabled': True, 'ext': nf_build_olayer(configs), 'configs': configs, 'weight': weight, 'packed': nf_pack_olayer(weight) if any((c[4] == 1 for c in configs)) else None, 'tiled32': weight.reshape(256, 32, 16, 64).permute(0, 2, 1, 3).contiguous() if any((c[4] == 2 for c in configs)) else None}
def nf_run_olayer_candidate(x, st, index) -> torch.Tensor:
    pack = st['configs'][index][4]
    weight = st['tiled32'] if pack == 2 else st['packed'] if pack == 1 else st['weight']
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = st['ext'].ol_launch(index, x.data_ptr(), weight.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
    return out
def nf_prepare_olayer(weights) -> dict:
    weight = weights.get('o')
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
        pass
    st = nf_prepare_olayer_candidates(weights, nf_OLAYER_CONFIGS)
    st['token_configs'] = {bn: nf_OLAYER_CONFIGS.index(cfg) for (bn, cfg) in nf_OLAYER_NEARBY_CONFIGS.items()}
    st['token_configs'].update({int(k[3:]): int(v) for k, v in _GP.items() if k.startswith('ol:')})  # decw10d gp: o:128 ol index
    for (index, cfg) in enumerate(nf_OLAYER_CONFIGS):
        m = cfg[0] * (cfg[6] if len(cfg) > 6 else 1)
        nf_run_olayer_candidate(torch.zeros((m, 1024), dtype=torch.bfloat16, device=weight.device), st, index)
    torch.cuda.synchronize(weight.device)
    return st
def nf_run_olayer(x, layer, n, st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'o' or n != 8192:
        pass
    if x.ndim != 2 or x.shape[1] != 1024 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (not x.is_contiguous()):
        pass
    if x.device != st['weight'].device or x.data_ptr() % 16 or (not 1 <= x.shape[0] <= 256):
        pass
    m = x.shape[0]
    if 65 <= m <= 224:
        index = st['token_configs'][(m + 7) // 8 * 8]
        return nf_run_olayer_candidate(x, st, index)
def nf_tt_v14_qkv_qbig_mma(n):
    regs = ','.join((f'%{i}' for i in range(n // 2)))
    outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'
nf_tt_v14_qkv_QKVBIG_CUDA = r"""#include <cuda.h>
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
}"""
def nf_tt_v14_qkv_build_qkv(configs, profile=False):
    ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
    source = nf_tt_v14_qkv_QKVBIG_CUDA.replace('@@MMA@@', '\n'.join((nf_tt_v14_qkv_qbig_mma(n) for n in ns)))
    source = source.replace('@@CALL@@', ' '.join((f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns)))
    source = source.replace('@@SWAP@@', ' '.join((f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns)))
    source = source.replace('@@CASES@@', '\n'.join((f"case {i}: return qb_launch_t<{','.join(map(str, c))},{str(profile).lower()}>(w,x,out,m,stream,query,stats);" for (i, c) in enumerate(configs))))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    namespace = 'qb_' + digest
    begin = source.index('#define QD')
    args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
    source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
    cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
    return load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp, cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])
def nf_tt_v14_qkv_qbig_pack(w, groups, kt=1):
    rows = (2304 + groups - 1) // groups
    if 2304 % groups == 0:
        return w.contiguous()
def nf_tt_v14_qkv_prepare_qbig_candidates(weights, configs, profile=False):
    w = weights['qkv_gate']
    return {'ext': nf_tt_v14_qkv_build_qkv(configs, profile), 'configs': list(configs), 'packed': {(g, kt): nf_tt_v14_qkv_qbig_pack(w, g, kt) for (g, kt) in {(c[1], 2 if c[5] & 32 else 1) for c in configs}}, 'device': w.device}
def nf_tt_v14_qkv_run_qbig_candidate(x, st, index, stats=None, query=0):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    cfg = st['configs'][index]
    rc = st['ext'].qb_launch(index, st['packed'][cfg[1], 2 if cfg[5] & 32 else 1].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query, stats.data_ptr() if stats is not None else 0)
    return out
nf_tt_v14_qkv_EXPERIMENT_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 6683, 5), (64, 36, 256, 3, 4, 219, 5)]
# decw10d gp: qb T=128 split-K cluster sizes on 3-stage rings (2 CTAs/SM: 144 / 216 / 252 CTAs vs the base 108 at 1/SM)
nf_tt_v14_qkv_EXPERIMENT_CONFIGS += [(64, 36, 128, 4, 3, 539, 5), (64, 36, 128, 6, 3, 539, 5), (64, 36, 128, 7, 3, 539, 5)]
nf_tt_v14_qkv_ENABLED_ROUTES = {128: int(_GP.get("qb:128", "0"))}
def nf_tt_v14_qkv_prepare_qkvbig(weights: dict) -> dict:
    w = weights.get('qkv_gate')
    if torch.cuda.get_device_capability(w.device) != (9, 0) or 'H200' not in torch.cuda.get_device_name(w.device):
        pass
    state = nf_tt_v14_qkv_prepare_qbig_candidates(weights, nf_tt_v14_qkv_EXPERIMENT_CONFIGS)
    state['routes'] = dict(nf_tt_v14_qkv_ENABLED_ROUTES)
    for (m, index) in state['routes'].items():
        x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
        nf_tt_v14_qkv_run_qbig_candidate(x, state, index)
    torch.cuda.synchronize(w.device)
    return state
def nf_tt_v14_qkv_run_qkvbig(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    index = st.get('routes', {}).get(x.shape[0])
    if index is None or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        pass
    if x.device != st['device'] or x.data_ptr() % 16:
        pass
    return nf_tt_v14_qkv_run_qbig_candidate(x, st, index)
nf_rw_SOURCES = {128: r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define rwdl_128_RD __device__ __forceinline__
rwdl_128_RD uint32_t rwdl_128_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
rwdl_128_RD void rwdl_128_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_128_RD void rwdl_128_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_128_RD void rwdl_128_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
rwdl_128_RD void rwdl_128_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
rwdl_128_RD uint32_t rwdl_128_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
rwdl_128_RD void rwdl_128_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
rwdl_128_RD float4 rwdl_128_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
rwdl_128_RD void rwdl_128_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
rwdl_128_RD uint64_t rwdl_128_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
rwdl_128_RD void rwdl_128_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
__device__ __forceinline__ void rwdl_128_mma_64(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a),"l"(b)); }
template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rwdl_128_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rwdl_128_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rwdl_128_expect(b,SB);
    rwdl_128_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rwdl_128_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rwdl_128_init(bars+i*8,1); if constexpr(PIPE&2) rwdl_128_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rwdl_128_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_128_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rwdl_128_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_128_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rwdl_128_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rwdl_128_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rwdl_128_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rwdl_128_desc(x+q*32),dh=rwdl_128_desc(w+q*32),dl=rwdl_128_desc(w+WB+q*32);
      if constexpr(SW) { rwdl_128_mma_64(acc,dh,dx);; rwdl_128_mma_64(acc,dl,dx);; }
      else { rwdl_128_mma_64(acc,dx,dh);; rwdl_128_mma_64(acc,dx,dl);; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rwdl_128_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_128_add(sum,rwdl_128_pull(rwdl_128_map(base+v*16,r)));
      emit(v,sum);
    }
    rwdl_128_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rwdl_128_push(rwdl_128_map(addr,dst),val,rwdl_128_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rwdl_128_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_128_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rwdl_128_sync();
  }
}
typedef CUresult (*rwdl_128_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rwdl_128_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box,int promo) {
  static rwdl_128_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,(promo==64?CU_TENSOR_MAP_L2_PROMOTION_L2_64B:promo==128?CU_TENSOR_MAP_L2_PROMOTION_L2_128B:promo==0?CU_TENSOR_MAP_L2_PROMOTION_NONE:CU_TENSOR_MAP_L2_PROMOTION_L2_256B),CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template<int BN,int S,int ST,int SW,int RED,int PIPE,int WP=256,int XP=256>
int rwdl_128_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rwdl_128_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rwdl_128_map_host(&tw,w,64,256*128*2,NR*2,WP);if(e)return e;
  e=rwdl_128_map_host(&tx,x,8192,m,TM,XP);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rwdl_128_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){case 0:return rwdl_128_launch_t<64,8,8,1,2,1,64,64>(w,x,out,m,stream,query); default:return -99;}
}""", 256: r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define rwdl_256_RD __device__ __forceinline__
rwdl_256_RD uint32_t rwdl_256_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
rwdl_256_RD void rwdl_256_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_256_RD void rwdl_256_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
rwdl_256_RD void rwdl_256_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
rwdl_256_RD void rwdl_256_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
rwdl_256_RD uint32_t rwdl_256_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
rwdl_256_RD void rwdl_256_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
rwdl_256_RD float4 rwdl_256_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
rwdl_256_RD void rwdl_256_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
rwdl_256_RD uint64_t rwdl_256_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
rwdl_256_RD void rwdl_256_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
__device__ __forceinline__ void rwdl_256_mma_64(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a),"l"(b)); }
__device__ __forceinline__ void rwdl_256_mma_128(float* d,uint64_t a,uint64_t b) { asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a),"l"(b)); }
template<int BN,int S,int ST,int SW,int RED,int PIPE,int KC,int STACK>
__global__ __launch_bounds__((PIPE&2)?256:128) void rwdl_256_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=(WB*(STACK?1:2)+XB)*KC;
  constexpr int NF=64*BN, NV=NF/4, OWN=(NV+S-1)/S, NK=STACK?256:128;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rwdl_256_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=(NK/KC*rank/S)*KC, IT=(NK%(S*KC)==0)?NK/(S*KC):NK/KC*(rank+1)/S-NK/KC*rank/S;
  const int owned=min(OWN,NV-rank*OWN);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rwdl_256_expect(b,SB);
    rwdl_256_tma(d,&tw,0,((row/NR)*NK+kb+i*KC)*NR*(STACK?1:2),b);
#pragma unroll
    for(int v=0;v<KC;v++) rwdl_256_tma(d+WB*(STACK?1:2)*KC+v*XB,&tx,((kb+i*KC+v)%128)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rwdl_256_init(bars+i*8,1); if constexpr(PIPE&2) rwdl_256_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rwdl_256_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_256_expect(rb,(S-1)*owned*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rwdl_256_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rwdl_256_expect(rb,(S-1)*owned*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<IT;i++) {
          rwdl_256_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rwdl_256_sync();
      return;
    }
  }
  float acc[BN];
#pragma unroll
  for(int j=0;j<BN;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<IT;i++) {
    const int st=i%ST;
    rwdl_256_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+WB*(STACK?1:2)*KC;
#pragma unroll
    for(int j=0;j<BN;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4*KC;q++) {
      const uint64_t dx=rwdl_256_desc(x+(q/4)*XB+(q%4)*32),dh=rwdl_256_desc(w+(q/4)*WB*(STACK?1:2)+(q%4)*32),dl=rwdl_256_desc(w+(q/4)*WB*(STACK?1:2)+WB+(q%4)*32);
      if constexpr(BN==64) rwdl_256_mma_128(acc,dx,dh);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<IT && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<IT && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<IT && tid==0) load(prev+ST);
    } else {
      if(i+ST<IT && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  for(int j=0;j<BN/2;j++) acc[j]+=acc[j+BN/2];
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rwdl_256_sync();
    for(int t=tid;t<owned;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_256_add(sum,rwdl_256_pull(rwdl_256_map(base+v*16,r)));
      emit(v,sum);
    }
    rwdl_256_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rwdl_256_push(rwdl_256_map(addr,dst),val,rwdl_256_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rwdl_256_wait(rb,0);
    for(int t=tid;t<owned;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rwdl_256_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rwdl_256_sync();
  }
}
typedef CUresult (*rwdl_256_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rwdl_256_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box,int promo) {
  static rwdl_256_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,(promo==64?CU_TENSOR_MAP_L2_PROMOTION_L2_64B:promo==128?CU_TENSOR_MAP_L2_PROMOTION_L2_128B:promo==0?CU_TENSOR_MAP_L2_PROMOTION_NONE:CU_TENSOR_MAP_L2_PROMOTION_L2_256B),CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template<int BN,int S,int ST,int SW,int RED,int PIPE,int KC,int STACK,int WP=64,int XP=64>
int rwdl_256_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*((STACK?1:2)*NR+TM)*128*KC+ST*8*((PIPE&2)?2:1)+48+(RED>=1?((64*BN/4+S-1)/S)*S*16:0);
  auto fn=rwdl_256_kernel<BN,S,ST,SW,RED,PIPE,KC,STACK>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rwdl_256_map_host(&tw,w,64,256*128*2,NR*(STACK?1:2)*KC,WP);if(e)return e;
  e=rwdl_256_map_host(&tx,x,8192,m,TM,XP);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rwdl_256_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){case 0:return rwdl_256_launch_t<64,4,8,0,2,3,1,0,64,64>(w,x,out,m,stream,query); default:return -99;}
}"""}
def nf_rw__prepare(weights: dict, arms: tuple) -> dict:
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        pass
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        pass
    hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    packed = torch.stack([p.view(4, 64, 128, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2).contiguous().view(-1, 64)
    state = {'enabled': True, 'weight': w, 'packed': packed, 'arms': {}}
    for arm in arms:
        label = 'rwdl_' + str(arm)
        source = nf_rw_SOURCES[arm]
        cpp = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint ' + label + '_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);'
        ext = load_inline('routerwide_' + hashlib.sha256(source.encode()).hexdigest()[:14], cpp, cuda_sources=source, functions=[label + '_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
        state['arms'][arm] = (ext, getattr(ext, label + '_launch'))
        x = torch.zeros((arm, 8192), device=w.device, dtype=torch.bfloat16)
        nf_rw_run_routerwide_candidate(x, state, arm)
    torch.cuda.synchronize(w.device)
    return state
def nf_rw_prepare_routerwide_candidates(weights: dict) -> dict:
    return nf_rw__prepare(weights, (128, 256))
def nf_rw_run_routerwide_candidate(x: torch.Tensor, state: dict, arm: int) -> torch.Tensor:
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    rc = state['arms'][arm][1](0, state['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream, 0)
    return out
nf_rt__CUDA = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }
  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }
}
template<int MT,int S,int WK>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=routertail_small_kernel<MT,S,WK>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}"""
RPDL = _os.environ.get('DL_RPDL', '1') == '1'  # decw10a rpdl
if RPDL:
    assert nf_rt__CUDA.count('#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));\n') == 1 and nf_rt__CUDA.count('cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;') == 1, 'rpdl anchors'
    nf_rt__CUDA = nf_rt__CUDA.replace('#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));\n', '  }\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8):"memory");\n').replace('cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;', 'cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim={S,1,1};at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=2;').replace('  static bool configured=false;', '  bool configured=false;  // decw10a: GNU_UNIQUE static trap (two rt modules per process)')
nf_rt__CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'
def nf_rt__pack(w, s=16, wk=8):
    import torch
    hi = w.clamp(-nf_BF16_MAX, nf_BF16_MAX).to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()
def nf_rt_prepare_routertail_candidates(weights) -> dict:
    import torch
    from torch.utils.cpp_extension import load_inline
    w = weights.get('router')
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or (not w.is_cuda):
        pass
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        pass
    name = 'routertail_' + hashlib.sha256(nf_rt__CUDA.encode()).hexdigest()[:12]
    ext = load_inline(name, nf_rt__CPP, cuda_sources=nf_rt__CUDA, functions=['routertail_small'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False)
    st = {'enabled': True, 'ext': ext, 'weight': w.contiguous(), 'packed': nf_rt__pack(w)}
    for m in (8, 16, 17):
        x = torch.zeros((m, 8192), device=w.device, dtype=torch.bfloat16)
        nf_rt_run_routertail_candidate(x, st)
    torch.cuda.synchronize(w.device)
    return st
def nf_rt_run_routertail_candidate(x, st):
    import torch
    if not st.get('enabled') or x.ndim != 2 or x.shape[1] != 8192 or (not 2 <= len(x) <= 32):
        pass
    if not x.is_contiguous() or x.data_ptr() % 16:
        pass
    out = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = st['ext'].routertail_small(st['packed'].data_ptr(), x.data_ptr(), out.data_ptr(), len(x), 16, 8, torch.cuda.current_stream().cuda_stream, 0)
    return out
import torch
from torch.utils.cpp_extension import load_inline
_cw__OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_cw__SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))
def _cw__c12(fr, dv=1):
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = ((d << torch.tensor(_cw__OS[dv], device=dev)) | (sg.long() << torch.tensor(_cw__SS[dv], device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
    if not torch.equal(_cw__unc12(data, tab, esc, dv), b):
        pass
    return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc
def _cw__unc12(data, tab, esc, dv):
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_cw__OS[dv], device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_cw__SS[dv], device=dev)) & 1
    tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()
_cw_RQV = [
    ("f12", 128, 8, 1, 5, 0, 0, 0),
    ("f12x", 128, 8, 1, 6, 0, 0, 0),
    ("s0", 128, 8, 1, 1, 0, 0, 0),
    ("s1", 128, 8, 1, 2, 0, 0, 0),
    ("s2", 128, 8, 1, 3, 0, 0, 0),
    ("s3", 128, 8, 1, 4, 0, 0, 0),
    ("s3g2", 128, 8, 2, 4, 0, 0, 0),
    ("s3m1", 128, 8, 1, 4, 1, 0, 0),
    ("s3m2", 128, 8, 1, 4, 2, 0, 0),
    ("s3m2s7", 128, 7, 1, 4, 2, 0, 0),
    ("s3s6", 128, 6, 1, 4, 0, 0, 0),
    ("s3s5", 128, 5, 1, 4, 0, 0, 0),
    ("s3s4", 128, 4, 1, 4, 0, 0, 0),
    ("s3s6h", 128, 6, 1, 4, 0, 0, 1),
    ("s3s5h", 128, 5, 1, 4, 0, 0, 1),
    ("s3s6g2", 128, 6, 2, 4, 0, 0, 0),
    ("s1s6", 128, 6, 1, 2, 0, 0, 0),
    ("s1s5", 128, 5, 1, 2, 0, 0, 0),
    ("s4s6z", 128, 6, 1, 0, 0, 0, 2),
    ("s4s5z", 128, 5, 1, 0, 0, 0, 2),
    ("s4s6hz", 128, 6, 1, 0, 0, 0, 3),
    ("s4s5hz", 128, 5, 1, 0, 0, 0, 3),
    ("s4s5hzi", 128, 5, 1, 0, 0, 1, 3),
    ("s4hz", 128, 8, 1, 0, 0, 0, 3),
    ("n256s5hz", 256, 5, 1, 0, 0, 0, 3),
    ("n256s4hz", 256, 4, 1, 0, 0, 0, 3),
    ("n256s5z", 256, 5, 1, 0, 0, 0, 2),
    ("s3s7", 128, 7, 1, 4, 0, 0, 0),
    ("s3h", 128, 8, 1, 4, 0, 0, 1),
    ("s3m2h", 128, 8, 1, 4, 2, 0, 1),
    ("s4m2z", 128, 8, 1, 0, 2, 0, 3),
    ("r8m2", 128, 8, 1, 8, 2, 0, 0),
    ("s3m2i", 128, 8, 1, 4, 2, 1, 0),
    ("s3g2m1", 128, 8, 2, 4, 1, 0, 0),
    ("s4", 128, 8, 1, 0, 0, 0, 1),
    ("s4m1", 128, 8, 1, 0, 1, 0, 1),
    ("s4z", 128, 8, 1, 0, 0, 0, 3),
    ("s4m1z", 128, 8, 1, 0, 1, 0, 3),
    ("s4g2m1z", 128, 8, 2, 0, 1, 0, 3),
    ("ep", 128, 8, 1, 7, 0, 0, 0),
    ("epst", 128, 8, 1, 7, 0, 0, 4),
    ("ep0", 128, 8, 1, 7, 0, 0, 8),
    ("s4st", 128, 8, 1, 0, 0, 0, 5),
    ("s4zi", 128, 8, 1, 0, 0, 1, 3),
    ("r8", 128, 8, 1, 8, 0, 0, 0),
    ("r8m1", 128, 8, 1, 8, 1, 0, 0),
    ("s3i", 128, 8, 1, 4, 0, 1, 0),
    ("s3m1i", 128, 8, 1, 4, 1, 1, 0),
    ("s4m1zi", 128, 8, 1, 0, 1, 1, 3),
    ("t32s5z", 32, 5, 1, 0, 0, 0, 2),
    ("t32s5hz", 32, 5, 1, 0, 0, 0, 3),
    ("t32s8z", 32, 8, 1, 0, 0, 0, 2),
    ("t32s8hz", 32, 8, 1, 0, 0, 0, 3),
    ("t32s12z", 32, 12, 1, 0, 0, 0, 2),
    ("t32s12hz", 32, 12, 1, 0, 0, 0, 3),
    ("t32g2s8z", 32, 8, 2, 0, 0, 0, 2),
    ("t32m2s8z", 32, 8, 1, 0, 2, 0, 2),
    ("t32s8zi", 32, 8, 1, 0, 0, 1, 2),
    ("h32s8", 32, 8, 1, 0, 0, 0, 20),
    ("h32s8z", 32, 8, 1, 0, 0, 0, 18),
    ("h32s12", 32, 12, 1, 0, 0, 0, 20),
    ("h32s12z", 32, 12, 1, 0, 0, 0, 18),
    ("t16s5z", 16, 5, 1, 0, 0, 0, 2),
    ("t16s5hz", 16, 5, 1, 0, 0, 0, 3),
    ("t16s8z", 16, 8, 1, 0, 0, 0, 2),
    ("t16s8hz", 16, 8, 1, 0, 0, 0, 3),
    ("t16s12z", 16, 12, 1, 0, 0, 0, 2),
    ("t16s12hz", 16, 12, 1, 0, 0, 0, 3),
    ("t16g2s8z", 16, 8, 2, 0, 0, 0, 2),
    ("t16m2s8z", 16, 8, 1, 0, 2, 0, 2),
    ("t16s8zi", 16, 8, 1, 0, 0, 1, 2),
    ("h16s8", 16, 8, 1, 0, 0, 0, 20),
    ("h16s8z", 16, 8, 1, 0, 0, 0, 18),
    ("h16s12", 16, 12, 1, 0, 0, 0, 20),
    ("h16s12z", 16, 12, 1, 0, 0, 0, 18),
    ("t32s3z", 32, 3, 1, 0, 0, 0, 2),
    ("t32s3hz", 32, 3, 1, 0, 0, 0, 3),
    ("t32s4z", 32, 4, 1, 0, 0, 0, 2),
    ("t32s4hz", 32, 4, 1, 0, 0, 0, 3),
    ("t32s5hzi", 32, 5, 1, 0, 0, 1, 3),
    ("t16s3z", 16, 3, 1, 0, 0, 0, 2),
    ("t16s3hz", 16, 3, 1, 0, 0, 0, 3),
    ("t16s4z", 16, 4, 1, 0, 0, 0, 2),
    ("t16s4hz", 16, 4, 1, 0, 0, 0, 3),
    ("t16s5hzi", 16, 5, 1, 0, 0, 1, 3),
    ("t32s5hze", 32, 5, 1, 0, 0, 0, 35),
    ("t32s5ze", 32, 5, 1, 0, 0, 0, 34),
    ("t32s6hze", 32, 6, 1, 0, 0, 0, 35),
    ("t32s6hz", 32, 6, 1, 0, 0, 0, 3),
    ("t32s5hzei", 32, 5, 1, 0, 0, 1, 35),
    ("t16s5hze", 16, 5, 1, 0, 0, 0, 35),
    ("t16s5ze", 16, 5, 1, 0, 0, 0, 34),
    ("t16s6hze", 16, 6, 1, 0, 0, 0, 35),
    ("t16s6hz", 16, 6, 1, 0, 0, 0, 3),
    ("t16s5hzei", 16, 5, 1, 0, 0, 1, 35),
    ("h128s8e", 128, 8, 1, 0, 0, 0, 52),
    ("h32s4e", 32, 4, 1, 0, 0, 0, 52),
    ("h32s5e", 32, 5, 1, 0, 0, 0, 52),
    ("s4s5hze", 128, 5, 1, 0, 0, 0, 35),
    ("h128s5", 128, 5, 1, 0, 0, 0, 20),
    ("h128s5z", 128, 5, 1, 0, 0, 0, 18),
    ("h128s8", 128, 8, 1, 0, 0, 0, 20),
    ("h128s8z", 128, 8, 1, 0, 0, 0, 18),
    ("s4s5zEH", 128, 5, 1, 0, 0, 0, 65538),
    ("s4s5hzEH", 128, 5, 1, 0, 0, 0, 65539),
]
_cw_RQI = {v[0]: i for i, v in enumerate(_cw_RQV)}
_cw_RQCU = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;
  const uint32_t* esc;
  int ecap;
  __nv_bfloat16* out;
  int* cnt;
  unsigned long long* prof;
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;
};
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool RES = PRB == 8 || PRB == 10;
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
  constexpr bool WON = PRB != 7 && !RES;
  constexpr bool SELF = PRB == 5 || PRB == 6;
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && ST == 5 && GS == 1 && PRB == 0 && WM == 0 && INS == 0 && (FL == 65538 || FL == 65539)), "EH backport approved M128/ST5/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;
  if (tid == (EARLY ? 256 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  }
  if (tid == 320 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, WB);
        if (HINT) rq_bulkh(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == 9 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : xempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, XB);
        if (HINT) rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
        else rq_tile(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= 10) {
      const int t = tid - 320, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
  auto ldr = [&](int G) {
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : s % ST;
        if (!RES) rq_wait(full + 8 * slot, (s / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(wempty + 8 * ((GS * G + j) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(xempty + 8 * ((GS * G + j) % ST));
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : s % ST) * XB) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    constexpr bool EH = (FL & 65536) != 0, EP = false;
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3(384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}"""
def _cw__rqwg(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    a = ", ".join("%%%d" % (nd + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
             "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
            % (n, nd, nd + 5, n, d, a, nd + 4, outs))
def _cw__rqss(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
             "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
            % (n, nd, nd + 2, n, d, nd, nd + 1, outs))
def _cw__rqsrc(vs):
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8]))
                      for i, v in enumerate(vs))
    return _cw_RQCU.replace("@@WGMMA@@", _cw__rqwg(16) + _cw__rqwg(32) + _cw__rqwg(128) + _cw__rqwg(256) + _cw__rqss(128) + _cw__rqss(256)).replace("@@CASES@@", cases)
_cw_RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
def _cw__pack_nat(w):
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()
def _cw__rqpack(w):
    N, K = w.shape
    c = _cw__c12(_cw__pack_nat(w), 1)
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return lay, tab, esc
def _cw__rqunpack(lay, tab, esc, N, K):
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _cw__unc12(data, tab, esc, 1)
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)
def _cw__rqesc(esc6, NB, KC, KS, dev):
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = tile // 8, tile % 8
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = gw[o], ent[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)
import threading as _cwr_threading
import binascii as _cwr_crc
CWRQ_PICKS = {"qkv_gate:32": ("t32s5hze", 6), "pooler:32": ("t32s6hze", 4), "unpooler:32": ("t32s6hze", 2),
              "qkv_gate:128": ("s4s5hz", 7), "pooler:128": ("s4s5hz", 4)}
_cwr_mod = [None]
def _cwr_variants(picks):
    return list(dict.fromkeys(nm for nm, _ in picks.values()))
def cwrq_build(picks=None):
    picks = CWRQ_PICKS if picks is None else picks
    vs = [_cw_RQV[_cw_RQI[nm]] for nm in _cwr_variants(picks)]
    src = _cw__rqsrc(vs)
    if _cwr_mod[0] is None:
        _cwr_mod[0] = load_inline("cwrq_%08x" % _cwr_crc.crc32(src.encode()),
                                      cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                      cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=_cw_RQFLAGS)
    return _cwr_mod[0]
def cwrq_start(picks=None):
    t = _cwr_threading.Thread(target=lambda: cwrq_build(picks), daemon=True)
    t.start()
    return t
def cwrq_prepare(weights, picks=None, thread=None):
    picks = CWRQ_PICKS if picks is None else picks
    if thread is not None:
        thread.join()
    try:
        mod = cwrq_build(picks)
    except Exception as e:
        print(f"proj_cw_rq build failed: {type(e).__name__}: {str(e)[-300:]}")
        return None
    names = _cwr_variants(picks)
    st = {"mod": mod, "shapes": {}}
    packs = {}
    for key, (nm, KS) in picks.items():
        layer = key.split(":")[0]
        w = weights[layer].contiguous()
        n, K = w.shape
        if layer not in packs:
            pk = _cw__rqpack(w)
            if pk is not None and not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
                pass
            packs[layer] = pk
        pk = packs[layer]
        lay, tab, esc6 = pk
        esc, _ = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, w.device)
        st["shapes"][key] = {"i": names.index(nm), "lay": lay, "tab": tab, "esc": esc, "KS": KS, "n": n,
                             "m": int(key.split(":")[1]),
                             "cnt": torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=w.device)}
    st["e"] = torch.empty(0, dtype=torch.int64, device=weights["pooler"].device)
    st["sink"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
    torch.cuda.synchronize()
    return st
import threading as _m128_threading
import binascii as _m128_crc
M128_PICKS = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 7),
              "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 2)}
M128_PICKS_E2 = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256 | 16384), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 256), 7),
                 "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 256 | 16384), 2)}
M128_PICKS_W3 = {"pooler:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 4), "qkv_gate:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 7),
                 "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | 262144), 2),
                 "qkv_gate:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 6), "pooler:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 4),
                 "unpooler:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | 262144), 2)}
M128_FIX8 = 1 << 27
M128_K16 = 512
M128_CPW = 2048
M128_CPX = 8192
_m128_mod = [None]
_M128_FIX2 = r"""__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
    const uint32_t xm = (lane == (int)((nx >> 12) & 31)) ? xr : 0u;
    switch ((nx >> 8) & 15) {
      case 0: A[0] ^= xm; break; case 1: A[1] ^= xm; break; case 2: A[2] ^= xm; break; case 3: A[3] ^= xm; break;
      case 4: A[4] ^= xm; break; case 5: A[5] ^= xm; break; case 6: A[6] ^= xm; break; case 7: A[7] ^= xm; break;
      case 8: A[8] ^= xm; break; case 9: A[9] ^= xm; break; case 10: A[10] ^= xm; break; case 11: A[11] ^= xm; break;
      case 12: A[12] ^= xm; break; case 13: A[13] ^= xm; break; case 14: A[14] ^= xm; break; default: A[15] ^= xm; break;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}"""
_M128_FIX7 = r"""__device__ __forceinline__ void rq_f7prep(uint32_t (&P)[8], uint32_t& ps, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int i = 0; i < 8; i++) P[i] = 0u;
  ps = nxs;
  while (nxs == ps && ps != 0x7fffu) {
    const uint32_t r = (nx >> 8) & 15, b = ((r & 1) << 1) | ((nx >> 7) & 1);
    const uint32_t v = (lane == (int)((nx >> 12) & 31)) ? ((nx & 0x7fu) << (8 * b)) : 0u;
#pragma unroll
    for (int i = 0; i < 8; i++) P[i] ^= ((r >> 1) == (uint32_t)i) ? v : 0u;
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
__device__ __forceinline__ void rq_dec_p(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a, uint32_t pl, uint32_t ph) {
  const uint32_t hl = ((C & 0x87878787u) + Tb) ^ pl, hh = ((__funnelshift_r(C, C, 4) & 0x87878787u) + Tb) ^ ph;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit_p(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A, const uint32_t (&P)[8]) {
  rq_dec_p(q0.x, q0.y, q2.x, Tb, A, P[0], P[1]); rq_dec_p(q0.z, q0.w, q2.y, Tb, A + 4, P[2], P[3]);
  rq_dec_p(q1.x, q1.y, q2.z, Tb, A + 8, P[4], P[5]); rq_dec_p(q1.z, q1.w, q2.w, Tb, A + 12, P[6], P[7]);
}"""
_M128_FIX8 = r"""// https://github.com/chenwainuo/okc/blob/3d418e1625f6de2075b5684a27ddbc3d1442422d/muse_bf16_proj/submission.py#L5249-L5340,
__device__ __forceinline__ void rq8_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq8_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A, int seq, uint4& E, uint32_t& hs) {
  uint32_t H[8];
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq8_xor8(H, E.x); E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
  }
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}"""
_M128_REDG = r"""    if constexpr ((FL & 16384) != 0) {  // lib/proj_m128 REDG2: LSU reduce-add of the warpgroup's slab
      if (ZI) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
      }
      const int t_ = tid & 127;
#pragma unroll
      for (int j_ = 0; j_ < NT * 8 / 128; j_++) {
        const int idx = t_ + 128 * j_, tok = idx >> 3, c_ = idx & 7;
        if (tok < p.m) {
          const uint4 v_ = rq_lds(slab + tok * 128 + ((c_ ^ (tok & 7)) << 4));
          __nv_bfloat16* d_ = p.out + (size_t)tok * p.N + cb + 64 * g + c_ * 8;
          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n" :: "l"(d_), "r"(v_.x), "r"(v_.y), "r"(v_.z), "r"(v_.w) : "memory");
        }
      }
    } else
"""
def _m128_src(vs):
    src = _cw_RQCU
    anchor = "__device__ __forceinline__ unsigned long long rq_gt()"
    call = "          rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);"
    if src.count(anchor) != 1 or src.count(call) != 1:
        pass
    src = src.replace(anchor, _M128_FIX2 + anchor).replace(
        call, "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);")
    ep = "    if (w == 0 && lane == 0) {\n      if (ZI) {  // the block's zeroing is complete"
    b1 = 'asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free'
    s1 = "    const uint32_t slab = xring + g * XB;"
    sm = "  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;"
    if src.count(ep) != 1 or src.count(b1) != 2 or src.count(s1) != 2 or src.count(sm) != 1:
        pass
    src = src.replace(ep, _M128_REDG + ep).replace(b1, "if (!(FL & 16384)) " + b1).replace(
        s1, "    const uint32_t slab = (FL & 16384) ? bars + 256 + g * XB : xring + g * XB;").replace(
        sm, "  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16 + ((FL & 16384) ? 256 + 2 * XB : 0);")
    f7 = [("  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n",
           "  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n"
           "  static_assert(!(FL & 262144) || GS == 1, \"FIX7: GS 1\");\n"
           "  uint32_t P7[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}, ps7 = 0x7fffu;\n  bool np7 = false;\n"
           "  if ((FL & 262144) && warp < NW) rq_f7prep(P7, ps7, nx, nxs, ei, ec, el, lane);\n"),
          ("          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n",
           "          if (FL & 262144) {\n"
           "            if (ps7 == (uint32_t)(GS * G + j)) { rq_unit_p(Q[j][0], Q[j][1], Q[j][2], Tb, A[j], P7); np7 = true; }\n"
           "            else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          } else {\n"
           "          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"
           "          if (FL & 256) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane); else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n"
           "          }\n"),
          ("    asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n",
           "    asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n"
           "    if ((FL & 262144) && np7) { np7 = false; rq_f7prep(P7, ps7, nx, nxs, ei, ec, el, lane); }\n")]
    for old_, new_ in f7:
        if src.count(old_) != 1:
            pass
        src = src.replace(old_, new_)
    src = src.replace(anchor, _M128_FIX7 + anchor)
    f8 = [("  unsigned long long* prof;", "  const uint32_t* esc2;              // FIX8 cursors [KS][NB][8][32][4]\n  unsigned long long* prof;"),
          ("    p.sink = (uint32_t*)sink.data_ptr();\n", "    p.sink = (uint32_t*)sink.data_ptr();\n    p.esc2 = (const uint32_t*)prof.data_ptr();\n"),
          ("  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;\n",
           "  uint32_t ec = warp < NW ? __ldg(el + lane) : 0u;\n"
           "  static_assert(!(FL & (1 << 27)) || (GS == 1 && INS == 0 && !(FL & 16)), \"FIX8: GS 1, no INS, no HALF\");\n"
           "  uint4 E8 = make_uint4(~0u, ~0u, ~0u, ~0u);\n"
           "  if ((FL & (1 << 27)) && warp < NW) E8 = __ldg((const uint4*)(p.esc2 + ((size_t)((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4));\n"
           "  uint32_t hs8 = E8.x >> 17;\n"),
          ("          if (FL & 262144) {\n            if (ps7",
           "          if (FL & (1 << 27)) rq8_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j], GS * G + j, E8, hs8);\n"
           "          else if (FL & 262144) {\n            if (ps7")]
    f8.append(("        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(xempty + 8 * ((GS * G + j) % ST));\n",
               "        for (int j = 0; j < GS; j++) if (GS * G + j < KCS) {\n"
               "          if (FL & (1 << 28)) asm volatile(\"mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\\n\" :: \"r\"(xempty + 8 * ((GS * G + j) % ST)) : \"memory\");\n"
               "          else rq_arrive(xempty + 8 * ((GS * G + j) % ST));\n"
               "        }\n"))
    for old_, new_ in f8:
        if src.count(old_) != 1:
            pass
        src = src.replace(old_, new_)
    src = src.replace(anchor, _M128_FIX8 + anchor)
    if any(v[6] & (M128_K16 | M128_CPW | M128_CPX) for v in vs):
        src = _m128_r6(src)
    if any(v[6] & (3 << 29) for v in vs):
        pass
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v))
                      for i, v in enumerate(vs))
    return src.replace("@@WGMMA@@", _cw__rqwg(16) + _cw__rqwg(32) + _cw__rqwg(128) + _cw__rqwg(256) + _cw__rqss(128)
                       + _cw__rqss(256)).replace("@@CASES@@", cases)
def _m128_twin(v):
    """FIX8 variant -> its FIX7 twin (the fallback when some thread carries more than 4 escapes); the round-6 bits
    (K16 needs FIX8's cursor) are dropped with it"""
    return v[:6] + (((v[6] & ~(M128_FIX8 | M128_R6)) | 262144),)
M128_K16R = 1024
M128_K16R1 = 32768
M128_CPW2 = 131072
M128_R6 = M128_K16 | M128_K16R | M128_K16R1 | M128_CPW | M128_CPW2 | M128_CPX
_M128_R6 = r"""
// lib/proj_m128 round 6 (projw3, deep-loop proposals 1 + 2). K16 (FL 512): the stage's H words + FIX8 escapes once, then
// per k16 fragment its 4 PRMTs -> wgmma.fence -> wgmma -> commit (CUTLASS mixed-input mainloop order: the first wgmma
// waits for 1/4 of the PRMTs). Same A bits, same MMA order as rq8_unit + the 4-wgmma group.
__device__ __forceinline__ void rq8_h(const uint4& q2, uint32_t Tb, uint32_t (&H)[8], int seq, uint4& E, uint32_t& hs) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq8_xor8(H, E.x); E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
  }
}
template <int QF> __device__ __forceinline__ void rq8_frag(const uint4& q0, const uint4& q1, const uint32_t (&H)[8], uint32_t* a) {
  const uint4& qa = QF < 2 ? q0 : q1;
  const uint32_t L0 = (QF & 1) ? qa.z : qa.x, L1 = (QF & 1) ? qa.w : qa.y;
  a[0] = rq_prmt(L0, H[2 * QF], 0x5140); a[1] = rq_prmt(L0, H[2 * QF], 0x7362);
  a[2] = rq_prmt(L1, H[2 * QF + 1], 0x5140); a[3] = rq_prmt(L1, H[2 * QF + 1], 0x7362);
}
"""
_M128_K16_ROUND = r"""      if constexpr ((FL & 512) != 0) {  // lib/proj_m128 K16 (round 6): per-fragment decode -> issue -> commit
        static_assert(GS == 1 && WM == 0 && PRB == 0 && (FL & (1 << 27)) && !(FL & (3 << 29)), "K16: GS 1, WM 0, FIX8, no XE");
        uint32_t H[8];
        rq8_h(Q[0][2], Tb, H, G, E8, hs8);
        const uint64_t d = xd0 + (uint64_t)(((G % ST) * XB) >> 4);
        rq_facc<ND>(D);
        auto fq = [&](auto QC) {
          constexpr int q = decltype(QC)::value;
          rq8_frag<q>(Q[0][0], Q[0][1], H, A[0] + 4 * q);
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          rq_wgmma<NT>(D, A[0] + 4 * q, d + 2 * q, (G | q) != 0);
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          if constexpr ((FL & 1024) != 0 && q == ((FL & 32768) ? 1 : 0)) {  // K16R: the previous stage retires under fragment 0 (K16R1: 1)
            if constexpr ((FL & 32768) != 0) asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory");
            else asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fa(Ap);
            if (G > 0) xrel(G - 1);
          }
        };
        fq(std::integral_constant<int, 0>{}); fq(std::integral_constant<int, 1>{});
        fq(std::integral_constant<int, 2>{}); fq(std::integral_constant<int, 3>{});
        rq_facc<ND>(D);
        if (G + 1 < NGT) ldr(G + 1);
        if constexpr ((FL & 131072) != 0) { if (G == 0) { Q[0][0] = QW3; Q[0][1] = QW4; Q[0][2] = QW5; } }  // CPW2
        if constexpr ((FL & 1024) == 0) {
          asm volatile("wgmma.wait_group.sync.aligned 4;\n" ::: "memory");
          fa(Ap);
          if (G > 0) xrel(G - 1);
        }
      } else
"""
def _m128_r6(src):
    """round 6 lab bits K16 / K16R / CPW / CPX (see M128_K16 ..): source edits, inert unless a variant sets the bit"""
    reps = [
        # x pointer for CPX
        ("  const uint32_t* esc2;              // FIX8 cursors [KS][NB][8][32][4]\n",
         "  const uint32_t* esc2;              // FIX8 cursors [KS][NB][8][32][4]\n  const __nv_bfloat16* xg;           // CPX: x [m][K]\n"),
        ("    p.esc2 = (const uint32_t*)prof.data_ptr();\n",
         "    p.esc2 = (const uint32_t*)prof.data_ptr();\n    p.xg = (const __nv_bfloat16*)x.data_ptr();\n"),
        # CPW / CPX issue at entry, before the W lane's barrier init and flood
        ("  uint32_t hs8 = E8.x >> 17;\n",
         "  uint32_t hs8 = E8.x >> 17;\n"
         "  uint4 QW0 = make_uint4(0u, 0u, 0u, 0u), QW1 = QW0, QW2 = QW0, QW3 = QW0, QW4 = QW0, QW5 = QW0;\n"
         "  static_assert(!(FL & 131072) || ((FL & 2048) && (FL & 512)), \"CPW2: CPW + K16\");\n"
         "  static_assert(!(FL & (2048 | 8192)) || (EARLY && GS == 1 && !HALF && PRB == 0 && !(FL & (3 << 29))), \"CPW/CPX: EARLY, GS 1, no XE\");\n"
         "  const bool cpx = (FL & 8192) && p.m == NT;\n"
         "  if ((FL & 2048) && warp < NW && KCS > 0) {\n"
         "    const uint8_t* w0 = p.W + ((size_t)(p.walias ? nb % p.walias : nb) * p.KC + s0) * 12288 + warp * 1536 + lane * 16;\n"
         "    QW0 = __ldg((const uint4*)w0); QW1 = __ldg((const uint4*)(w0 + 512)); QW2 = __ldg((const uint4*)(w0 + 1024));\n"
         "    if ((FL & 131072) && KCS > 1) { QW3 = __ldg((const uint4*)(w0 + 12288)); QW4 = __ldg((const uint4*)(w0 + 12288 + 512)); QW5 = __ldg((const uint4*)(w0 + 12288 + 1024)); }\n"
         "  }\n"
         "  if (cpx && warp < NW && KCS > 0) {\n"
         "    for (int e = tid; e < NT * 8; e += NW * 32) {\n"
         "      const int r = e >> 3, c = e & 7;\n"
         "      const __nv_bfloat16* g_ = p.xg + (size_t)r * p.K + (size_t)s0 * 64 + c * 8;\n"
         "      const uint32_t d_ = xring + r * 128 + ((c ^ (r & 7)) << 4);\n"
         "      asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(d_), \"l\"(g_) : \"memory\");\n"
         "    }\n"
         "    asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n"
         "  }\n"),
        # EARLY stage 0: the W / x side arrives without bytes when the consumers load it themselves
        ("        rq_expect(full + 8 * s, WB);\n"
         "        rq_expect(full + 8 * s, XB);\n"
         "        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);\n"
         "        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);\n"
         "        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);\n"
         "        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);\n",
         "        const bool w_ = !((FL & 2048) && (s == 0 || ((FL & 131072) && s == 1))), x_ = !(cpx && s == 0);\n"
         "        if (w_) rq_expect(full + 8 * s, WB); else rq_arrive(full + 8 * s);  // two arrivals (count 2)\n"
         "        if (x_) rq_expect(full + 8 * s, XB); else rq_arrive(full + 8 * s);\n"
         "        if (w_) { if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);\n"
         "        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s); }\n"
         "        if (x_) { if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);\n"
         "        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s); }\n"),
        # stage 0 consume: registers from the entry LDG; the cp.async x tile made visible to the async proxy (wgmma)
        ("    ldr(0);\n    if (WM != 0) dec(0, GS, A0);\n",
         "    ldr(0);\n"
         "    if (FL & 2048) { Q[0][0] = QW0; Q[0][1] = QW1; Q[0][2] = QW2; }\n"
         "    if (cpx) {\n"
         "      asm volatile(\"cp.async.wait_all;\\n\" ::: \"memory\");\n"
         "      asm volatile(\"fence.proxy.async.shared::cta;\\n\" ::: \"memory\");\n"
         "      asm volatile(\"bar.sync 1, %0;\\n\" :: \"r\"(NW * 32) : \"memory\");\n"
         "    }\n"
         "    if (WM != 0) dec(0, GS, A0);\n"),
        # K16 round
        ("      if (WM == 0) {\n        dec(G, decltype(NSC)::value, A);\n", _M128_K16_ROUND + "      if (WM == 0) {\n        dec(G, decltype(NSC)::value, A);\n"),
    ]
    for old, new in reps:
        if src.count(old) != 1:
            raise RuntimeError("proj_m128: round 6 anchors moved: " + old[:60])
        src = src.replace(old, new)
    a = "__device__ __forceinline__ unsigned long long rq_gt()"
    return src.replace(a, _M128_R6 + a)
def _m128_variants(picks):
    vs = [v for v, _ in picks.values()]
    return list(dict.fromkeys(vs + [_m128_twin(v) for v in vs if v[6] & M128_FIX8]))
def _m128_esc2(esc6, NB, KC, KS, dev, CAPT=4):
    """FIX8 cursors (after chenwainuo's _rqesc2): one fixed slot of CAPT entries per (ks, nb, warp, lane), sorted by
    stage, ~0 padded -> int32 [KS*NB*8*32*CAPT]; None if any slot overflows CAPT"""
    G = KS * NB * 8
    arr = torch.full((G * 32 * CAPT,), -1, dtype=torch.int32, device=dev)
    if not len(esc6):
        return arr
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    if int(rank.max()) + 1 > CAPT:
        return None
    a64 = arr.long()
    a64[slot * CAPT + rank] = ent
    return torch.where(a64 >= 2 ** 31, a64 - 2 ** 32, a64).int().contiguous()
def m128_build(picks=None):
    picks = M128_PICKS if picks is None else picks
    src = _m128_src(_m128_variants(picks))
    if _m128_mod[0] is None:
        _m128_mod[0] = load_inline("m128rq_%08x" % _m128_crc.crc32(src.encode()),
                                   cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
                                   cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=_cw_RQFLAGS)
    return _m128_mod[0]
def m128_start(picks=None):
    t = _m128_threading.Thread(target=lambda: m128_build(picks), daemon=True)
    t.start()
    return t
def m128_prepare(weights, picks=None, thread=None):
    picks = M128_PICKS if picks is None else picks
    if thread is not None:
        thread.join()
    try:
        mod = m128_build(picks)
    except Exception as e:
        print(f"proj_m128 build failed: {type(e).__name__}: {str(e)[-300:]}")
        return None
    vs = _m128_variants(picks)
    st = {"mod": mod, "shapes": {}}
    packs = {}
    for key, (v, KS) in picks.items():
        layer = key.split(":")[0]
        w = weights[layer].contiguous()
        n, K = w.shape
        if layer not in packs:
            pk = _cw__rqpack(w)
            if pk is not None and not torch.equal(_cw__rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
                pass
            packs[layer] = pk
        pk = packs[layer]
        lay, tab, esc6 = pk
        esc, _ = _cw__rqesc(esc6, lay.shape[0], lay.shape[1], KS, w.device)
        esc2 = _m128_esc2(esc6, lay.shape[0], lay.shape[1], KS, w.device) if v[6] & M128_FIX8 else None
        if v[6] & M128_FIX8 and esc2 is None:
            v = _m128_twin(v)
        st["shapes"][key] = {"i": vs.index(v), "lay": lay, "tab": tab, "esc": esc, "KS": KS, "n": n, "esc2": esc2,
                             "cnt": torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=w.device)}
    st["e"] = torch.empty(0, dtype=torch.int64, device=weights["pooler"].device)
    st["sink"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
    torch.cuda.synchronize()
    return st
def m128_linear(x, layer, n, st):
    p = st["shapes"].get(f"{layer}:{x.shape[0]}")
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    e2 = p.get("esc2")
    r = st["mod"].rqrun(p["i"], p["lay"], x, out, p["esc"], p["cnt"], p["KS"], p["tab"], 0, st["e"] if e2 is None else e2, st["sink"], 0)
    return out if r == 0 else None
import torch
from torch.utils.cpp_extension import load_inline
FE1_SRC = r"""#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace fe1 {
#define FED __device__ __forceinline__
constexpr int H = 8192, KO = 1024, NR = 256, NP = 4096, WC = 128, G = 132, SLOTB = 32768, NST = 22, NWARP = 8;
constexpr int STREAM = 196608 + 16 * 24576;
typedef unsigned long long u64;
struct P {
  const unsigned char* wst; const uint32_t* esc; uint32_t T;
  const __nv_bfloat16* oin; const float* s; const float* al; const float* be; const float* prw;
  float post_eps, pre_eps;
  float* ns; __nv_bfloat16* x; __nv_bfloat16* y;
  u64* sll; u64* xll; u64* rll; u64* zll; unsigned* ep;
  const float* bias; const int* start; int* ids; int* lid; float* wts; float mult, reps; int local;
  int m; long long* dbg; int depth, pro;
  const float* al2; float* ns2; float* sz;
};
FED uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FED int soff(int j) { return j < 6 ? j * 32768 : 196608 + (j - 6) * 24576; }
FED int sbytes(int j) { return j < 6 ? 32768 : 24576; }
FED uint4 ldcg4(const void* p) {
  uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
FED uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
FED void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
FED void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T, uint32_t* a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t h0 = (C & 0x87878787u) + T, h1 = (r & 0x87878787u) + T;
  a[0] = prmt(L0, h0, 0x5140u); a[1] = prmt(L0, h0, 0x7362u);
  a[2] = prmt(L1, h1, 0x5140u); a[3] = prmt(L1, h1, 0x7362u);
}
FED float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
FED long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// LL exchange (NCCL LL style, one-way): every 8-byte word = (epoch << 32) | 32 data bits, written with one relaxed 64-bit
FED u64 llw(uint32_t v, uint32_t E) { return ((u64)E << 32) | v; }
FED bool llok(u64 a, uint32_t E) { return (uint32_t)(a >> 32) == E; }
FED void llst(u64* p, u64 a) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(a) : "memory"); }
FED void llst2(u64* p, u64 a, u64 b) { asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(a), "l"(b) : "memory"); }
FED u64 llld(const u64* p) { u64 a; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(a) : "l"(p) : "memory"); return a; }
FED void llld2(const u64* p, u64& a, u64& b) { asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory"); }
FED void xld(u64 (&r)[8], const u64* p) { llld2(p, r[0], r[1]); llld2(p + 2, r[2], r[3]); llld2(p + 4, r[4], r[5]); llld2(p + 6, r[6], r[7]); }
FED bool xok(const u64 (&r)[8], uint32_t E) {
  bool ok = true;
#pragma unroll
  for (int i = 0; i < 8; ++i) ok &= llok(r[i], E);
  return ok;
}
FED void xget(u64 (&r)[8], const u64* p, uint32_t E) { while (!xok(r, E)) xld(r, p); }
template <int NSLOT, int XS>
__global__ void __launch_bounds__(NWARP * 32 + 32, 1) fe1_k(P p) {
  extern __shared__ __align__(128) unsigned char sm[];
  unsigned char* ring = sm;
  float4* red = reinterpret_cast<float4*>(sm + NSLOT * SLOTB);
  float* ob = reinterpret_cast<float*>(red + 16 * 32);
  float* scl = ob + 64 * 8;
  float* pre = scl + 16;
  float* zs = pre + 64 * 12;
  __nv_bfloat16* xr = reinterpret_cast<__nv_bfloat16*>(zs + 8);
  uint32_t* xs = reinterpret_cast<uint32_t*>(xr + 8 * 64);
  __shared__ __align__(8) unsigned long long bars[2 * NSLOT];  // full[NSLOT], empty[NSLOT]
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, m = p.m;
  const bool work = c < WC;
  const bool dbg = p.dbg != nullptr && tid == 0;
  if (dbg) p.dbg[c * 32 + 0] = gtime();
  uint32_t E;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(E) : "l"(p.ep + c) : "memory");
  E += 1;
  const unsigned char* src = p.wst + (size_t)(work ? c : 0) * STREAM;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < NSLOT; ++i) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&bars[i])) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(&bars[NSLOT + i])), "r"(NWARP) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int j) {
    {
      const uint32_t b = sa(&bars[j % NSLOT]), n = (uint32_t)sbytes(j);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(sa(ring + (j % NSLOT) * SLOTB)), "l"(src + soff(j)), "r"(n), "r"(b) : "memory");
    }
  };
  auto mwait = [&](uint32_t b, uint32_t par) {
    uint32_t ok = 0;
    while (!ok) asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
                             : "=r"(ok) : "r"(b), "r"(par) : "memory");
  };
  auto waitst = [&](int j) { mwait(sa(&bars[j % NSLOT]), (uint32_t)((j / NSLOT) & 1)); };
  auto release = [&](int j) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&bars[NSLOT + j % NSLOT])) : "memory");
  };
  auto cbar = [&]() { asm volatile("bar.sync 1, %0;" ::"n"(NWARP * 32) : "memory"); };
  const int P0 = min(max(p.pro, 1), NSLOT), D = min(max(p.depth, 1), NSLOT);
  if (warp == NWARP) {
    if (work && lane == 0) {
      for (int j = 0; j < P0; ++j) issue(j);
      asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
      for (int j = P0; j < NST; ++j) {
        if (j >= NSLOT) mwait(sa(&bars[NSLOT + j % NSLOT]), (uint32_t)((j / NSLOT - 1) & 1));
        if (j >= D) waitst(j - D);
        issue(j);
      }
    }
  } else {
  if (work) {
    for (int i = tid; i < 64 * (4 + m); i += NWARP * 32) {
      const int r = i & 63, q = i >> 6, row = c * 64 + r;
      pre[i] = q == 0 ? p.al[row] : q == 1 ? p.be[row] : q == 2 ? p.prw[row] : q == 3 ? (p.al2 ? p.al2[row] : 0.f)
             : p.s[(size_t)(q - 4) * H + row];
    }
    if (tid < 8) zs[tid] = 0.f;
  }
  uint32_t my_e = 0xFFFFFFFFu;
  if (work) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(my_e) : "l"(p.esc + ((size_t)c * NWARP + warp) * 32 + lane));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (dbg) p.dbg[c * 32 + 1] = gtime();
  const int tok = min(lane >> 2, m - 1);
  if (work) {
    {
      uint32_t b[2][8];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16* xp = p.oin + (size_t)tok * KO + (warp + 8 * h) * 64 + (lane & 3) * 16;
        const uint4 xa = ldcg4(xp), xb = ldcg4(xp + 8);
        b[h][0] = xa.x; b[h][1] = xa.y; b[h][2] = xa.z; b[h][3] = xa.w; b[h][4] = xb.x; b[h][5] = xb.y; b[h][6] = xb.z; b[h][7] = xb.w;
      }
      float acc[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        waitst(j);
        uint32_t A[2][16];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int4* u = reinterpret_cast<const int4*>(ring + (j % NSLOT) * SLOTB + (warp + 8 * h) * 2048);
#pragma unroll
          for (int l = 0; l < 4; ++l) { const int4 v = u[l * 32 + lane]; A[h][4 * l] = v.x; A[h][4 * l + 1] = v.y; A[h][4 * l + 2] = v.z; A[h][4 * l + 3] = v.w; }
        }
        release(j);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int q = 0; q < 4; ++q) mma(acc[j], A[h] + 4 * q, b[h][2 * q], b[h][2 * q + 1]);
      }
      if (dbg) p.dbg[c * 32 + 2] = gtime();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        red[warp * 32 + lane] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        cbar();
        if (tid < 32) {
          float4 v = red[lane];
#pragma unroll
          for (int k = 1; k < NWARP; ++k) { const float4 q = red[k * 32 + lane]; v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w; }
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int cc = 0; cc < 4; ++cc) ob[(j * 16 + (lane >> 2) + 8 * (cc >> 1)) * 8 + 2 * (lane & 3) + (cc & 1)] = bf16r(vv[cc]);
        }
        cbar();
      }
    }
    if (warp < m) {
      const int t = warp;
      float A = 0.f, B = 0.f, C = 0.f, D = 0.f;
#pragma unroll
      for (int r = lane; r < 64; r += 32) {
        const float br = ob[r * 8 + t], as = pre[r] * pre[(4 + t) * 64 + r], bb = pre[64 + r] * br;
        A += br * br; B += as * as; C += as * bb; D += bb * bb;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        A += __shfl_xor_sync(0xffffffffu, A, o); B += __shfl_xor_sync(0xffffffffu, B, o);
        C += __shfl_xor_sync(0xffffffffu, C, o); D += __shfl_xor_sync(0xffffffffu, D, o);
      }
      if (lane == 0) {
        u64* q = p.sll + ((size_t)c * 8 + t) * 4;
        llst2(q, llw(__float_as_uint(A), E), llw(__float_as_uint(B), E));
        llst2(q + 2, llw(__float_as_uint(C), E), llw(__float_as_uint(D), E));
      }
      if (dbg) p.dbg[c * 32 + 3] = gtime();
      u64 r[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { const u64* q = p.sll + ((size_t)(lane + 32 * i) * 8 + t) * 4; llld2(q, r[i][0], r[i][1]); llld2(q + 2, r[i][2], r[i][3]); }
      for (;;) {
        bool ok = true;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int k = 0; k < 4; ++k) ok &= llok(r[i][k], E);
        if (ok) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const u64* q = p.sll + ((size_t)(lane + 32 * i) * 8 + t) * 4; llld2(q, r[i][0], r[i][1]); llld2(q + 2, r[i][2], r[i][3]); }
      }
      A = B = C = D = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        A += __uint_as_float((uint32_t)r[i][0]); B += __uint_as_float((uint32_t)r[i][1]);
        C += __uint_as_float((uint32_t)r[i][2]); D += __uint_as_float((uint32_t)r[i][3]);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        A += __shfl_xor_sync(0xffffffffu, A, o); B += __shfl_xor_sync(0xffffffffu, B, o);
        C += __shfl_xor_sync(0xffffffffu, C, o); D += __shfl_xor_sync(0xffffffffu, D, o);
      }
      const float prstd = rsqrtf(A / H + p.post_eps);
      const float s2 = B + 2.f * prstd * C + prstd * prstd * D;
      if (lane == 0) { scl[2 * t] = prstd; scl[2 * t + 1] = rsqrtf(s2 / H + p.pre_eps); }
    }
    cbar();
    if (dbg) p.dbg[c * 32 + 24] = gtime();
    for (int i = tid; i < m * 64; i += NWARP * 32) {
      const int t = i >> 6, r = i & 63, row = c * 64 + r;
      const float nrm = bf16r(ob[r * 8 + t] * scl[2 * t]);
      const float nsv = pre[r] * pre[(4 + t) * 64 + r] + pre[64 + r] * nrm;
      p.ns[(size_t)t * H + row] = nsv;
      if (p.al2 && row >= 1024) {
        const float z = pre[192 + r] * nsv;
        p.ns2[(size_t)t * H + row] = z;
        float q = z * z;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (lane == 0) atomicAdd(zs + t, q);
      }
      const __nv_bfloat16 xv = __float2bfloat16_rn(nsv * scl[2 * t + 1] * pre[128 + r]);
      p.x[(size_t)t * H + row] = xv;
      xr[t * 64 + r] = xv;
    }
    cbar();
    for (int i = tid; i < m * 16; i += NWARP * 32) {
      const int t = i >> 4, q = i & 15;
      const uint2 d = *reinterpret_cast<const uint2*>(xr + t * 64 + 4 * q);
      llst2(p.xll + (size_t)t * (H / 2) + c * 32 + 2 * q, llw(d.x, E), llw(d.y, E));
    }
    if (p.al2 && tid < m) llst(p.zll + c * 8 + tid, llw(__float_as_uint(zs[tid]), E));
    if (dbg) p.dbg[c * 32 + 25] = gtime();
    if constexpr (XS != 0) {
      static_assert(XS == 1, "XS gather is written for one token");
      u64 g[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) llld2(p.xll + (k * 256 + tid) * 2, g[2 * k], g[2 * k + 1]);
      for (;;) {
        bool ok = true;
#pragma unroll
        for (int k = 0; k < 16; ++k) ok &= llok(g[k], E);
        if (ok) break;
#pragma unroll
        for (int k = 0; k < 8; ++k) if (!llok(g[2 * k], E) || !llok(g[2 * k + 1], E)) llld2(p.xll + (k * 256 + tid) * 2, g[2 * k], g[2 * k + 1]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) *reinterpret_cast<uint2*>(xs + (k * 256 + tid) * 2) = make_uint2((uint32_t)g[2 * k], (uint32_t)g[2 * k + 1]);
      cbar();
      if (dbg) p.dbg[c * 32 + 26] = gtime();
    }
    // (hi 0 | lo 1), kk = 64-column chunk in the stage; warp w: u = w, w + 8. Partials per K range -> LL -> routing CTAs.
    {
      const int tile = c & 15, kr = c >> 4;
      float4 racc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
      for (int s = 0; s < 2; ++s) {
        const int j = 4 + s;
        u64 xw[2][8];
        if (!XS) {
#pragma unroll
          for (int h = 0; h < 2; ++h) xld(xw[h], p.xll + (size_t)tok * (H / 2) + (kr * 16 + s * 8 + ((warp + 8 * h) >> 1)) * 32 + (lane & 3) * 8);
        }
        waitst(j);
        if (dbg) p.dbg[c * 32 + (s ? 7 : 4)] = gtime();
        uint32_t A[2][16];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int4* up = reinterpret_cast<const int4*>(ring + (j % NSLOT) * SLOTB + (warp + 8 * h) * 2048);
#pragma unroll
          for (int l = 0; l < 4; ++l) { const int4 v = up[l * 32 + lane]; A[h][4 * l] = v.x; A[h][4 * l + 1] = v.y; A[h][4 * l + 2] = v.z; A[h][4 * l + 3] = v.w; }
        }
        release(j);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t bx[8];
          if (XS) {
            const uint4* xq = reinterpret_cast<const uint4*>(xs + (kr * 16 + s * 8 + ((warp + 8 * h) >> 1)) * 32 + (lane & 3) * 8);
            const uint4 u0 = xq[0], u1 = xq[1];
            bx[0] = u0.x; bx[1] = u0.y; bx[2] = u0.z; bx[3] = u0.w; bx[4] = u1.x; bx[5] = u1.y; bx[6] = u1.z; bx[7] = u1.w;
          } else {
            xget(xw[h], p.xll + (size_t)tok * (H / 2) + (kr * 16 + s * 8 + ((warp + 8 * h) >> 1)) * 32 + (lane & 3) * 8, E);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; ++i) bx[i] = (uint32_t)xw[h][i];
          }
          float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int q = 0; q < 4; ++q) mma(a, A[h] + 4 * q, bx[2 * q], bx[2 * q + 1]);
          red[(warp + 8 * h) * 32 + lane] = make_float4(a[0], a[1], a[2], a[3]);
        }
        cbar();
        if (warp == 0) {
#pragma unroll
          for (int u = 0; u < 16; ++u) { const float4 v = red[u * 32 + lane]; racc.x += v.x; racc.y += v.y; racc.z += v.z; racc.w += v.w; }
        }
        cbar();
      }
      if (warp == 0) {
        const float vv[4] = {racc.x, racc.y, racc.z, racc.w};
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const int tk = 2 * (lane & 3) + (cc & 1), row = tile * 16 + (lane >> 2) + 8 * (cc >> 1);
          if (tk < m) llst(p.rll + ((size_t)kr * 8 + tk) * NR + row, llw(__float_as_uint(vv[cc]), E));
        }
      }
      if (dbg) p.dbg[c * 32 + 30] = gtime();
    }
    // ---- pooler: stages 6..21; unit u = chunk_in_stage * 2 + tile_bit; warp w: u = w, w + 8 (same tile 2c + (w & 1));
    const int wc = warp >> 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int ep = 0;
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
    const u64* xb = p.xll + (size_t)tok * (H / 2) + wc * 32 + (lane & 3) * 8;
    u64 xw[2][8];
    if (XS) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    else {
#pragma unroll
      for (int h = 0; h < 2; ++h) xld(xw[h], xb + 4 * h * 32);
    }
#pragma unroll 1
    for (int s = 0; s < 16; ++s) {
      uint32_t xv[2][8];
      if (XS) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4* xq = reinterpret_cast<const uint4*>(xs + (s * 8 + wc + 4 * h) * 32 + (lane & 3) * 8);
          const uint4 u0 = xq[0], u1 = xq[1];
          xv[h][0] = u0.x; xv[h][1] = u0.y; xv[h][2] = u0.z; xv[h][3] = u0.w; xv[h][4] = u1.x; xv[h][5] = u1.y; xv[h][6] = u1.z; xv[h][7] = u1.w;
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          xget(xw[h], xb + (s * 8 + 4 * h) * 32, E);
#pragma unroll
          for (int i = 0; i < 8; ++i) xv[h][i] = (uint32_t)xw[h][i];
        }
        __syncwarp();
        if (s + 1 < 16) {
#pragma unroll
          for (int h = 0; h < 2; ++h) xld(xw[h], xb + ((s + 1) * 8 + 4 * h) * 32);
        } else {
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
      }
      if (s == 0 && dbg) p.dbg[c * 32 + 27] = gtime();
      const int j = 6 + s;
      waitst(j);
      if (dbg) p.dbg[c * 32 + 8 + s] = gtime();
      int4 wr[2][3];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int4* up = reinterpret_cast<const int4*>(ring + (j % NSLOT) * SLOTB + (warp + 8 * h) * 1536);
        wr[h][0] = up[lane]; wr[h][1] = up[32 + lane]; wr[h][2] = up[64 + lane];
      }
      release(j);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int4 w0 = wr[h][0], w1 = wr[h][1], w2 = wr[h][2];
        uint32_t A[16];
        dec(w0.x, w0.y, w2.x, p.T, A + 0); dec(w0.z, w0.w, w2.y, p.T, A + 4);
        dec(w1.x, w1.y, w2.z, p.T, A + 8); dec(w1.z, w1.w, w2.w, p.T, A + 12);
        const uint32_t seq = (uint32_t)(2 * s + h);
        while ((nxt >> 18) == seq) {
          if (lane == (int)((nxt >> 13) & 31u)) {
            const uint32_t reg = (nxt >> 8) & 31u, xr_ = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
            for (int r = 0; r < 16; ++r) if (reg == (uint32_t)r) A[r] ^= xr_;
          }
          ++ep;
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        }
        mma(acc, A + 0, xv[h][0], xv[h][1]); mma(acc, A + 4, xv[h][2], xv[h][3]);
        mma(acc, A + 8, xv[h][4], xv[h][5]); mma(acc, A + 12, xv[h][6], xv[h][7]);
      }
    }
    if (dbg) p.dbg[c * 32 + 29] = gtime();
    red[warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    cbar();
    if (tid < 64) {
      const int t2 = tid >> 5, ln = lane;
      float4 v = red[t2 * 32 + ln];
#pragma unroll
      for (int k = 1; k < 4; ++k) { const float4 q = red[(2 * k + t2) * 32 + ln]; v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w; }
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        const int tk = 2 * (ln & 3) + (cc & 1), row = (2 * c + t2) * 16 + (ln >> 2) + 8 * (cc >> 1);
        if (tk < m) p.y[(size_t)tk * NP + row] = __float2bfloat16_rn(vv[cc]);
      }
    }
    if (dbg) p.dbg[c * 32 + 6] = gtime();
  } else {
    const int j0 = c - WC;
    float* fl = reinterpret_cast<float*>(ring);
    float* bsm = fl + 2 * NR;
    bsm[tid] = p.bias[tid];
    const int st0 = *p.start;
    float* scratch = bsm + NR;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      u64 rv[2][8];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int t = j0 + 4 * q;
        if (t < m) {
#pragma unroll
          for (int k = 0; k < 8; ++k) rv[q][k] = llld(p.rll + ((size_t)k * 8 + t) * NR + tid);
        }
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int t = j0 + 4 * q;
        if (t < m) {
          for (;;) {
            bool ok = true;
#pragma unroll
            for (int k = 0; k < 8; ++k) ok &= llok(rv[q][k], E);
            if (ok || pass == 0) break;
#pragma unroll
            for (int k = 0; k < 8; ++k) rv[q][k] = llld(p.rll + ((size_t)k * 8 + t) * NR + tid);
          }
          float a = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) a += __uint_as_float((uint32_t)rv[q][k]);
          fl[q * NR + tid] = a;
        }
      }
      cbar();
      if (dbg && pass) p.dbg[c * 32 + 5] = gtime();
      if (warp < 2 && j0 + 4 * warp < m) {
        const int t = j0 + 4 * warp;
        float sc[8], bi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = lane + 32 * i;
          sc[i] = 1.f / (1.f + __expf(-fl[warp * NR + col] * p.mult));
          bi[i] = sc[i] + bsm[col];
        }
        int idk[8]; float wk[8]; float wsum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          float bv = -INFINITY; int bc = 1 << 30;
#pragma unroll
          for (int i = 0; i < 8; ++i) if (bi[i] > bv) { bv = bi[i]; bc = lane + 32 * i; }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oc = __shfl_xor_sync(0xffffffffu, bc, o);
            if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
          }
          float so = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) if (lane + 32 * i == bc) { so = sc[i]; bi[i] = -INFINITY; }
          const float sv = __shfl_sync(0xffffffffu, so, bc & 31);
          idk[k] = bc; wk[k] = sv; wsum += sv;
        }
        if (lane == 0) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int loc = (idk[k] - st0 + NR) % NR;
            if (pass) {
              p.ids[t * 8 + k] = idk[k];
              p.lid[t * 8 + k] = loc < p.local ? loc : -1;
              p.wts[t * 8 + k] = wk[k] / (wsum + p.reps);
            } else {
              scratch[warp * 8 + k] = (float)(idk[k] + loc) + wk[k] / (wsum + p.reps);
            }
          }
        }
      }
      cbar();
    }
    if (c == G - 1 && p.al2 && warp >= 2 && warp - 2 < m) {
      const int t = warp - 2;
      for (int t2 = t; t2 < m; t2 += 6) {
        u64 z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) z[i] = llld(p.zll + (lane + 32 * i) * 8 + t2);
        for (;;) {
          bool ok = true;
#pragma unroll
          for (int i = 0; i < 4; ++i) ok &= llok(z[i], E);
          if (ok) break;
#pragma unroll
          for (int i = 0; i < 4; ++i) z[i] = llld(p.zll + (lane + 32 * i) * 8 + t2);
        }
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) v += __uint_as_float((uint32_t)z[i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) p.sz[t2] = v;
      }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (dbg) p.dbg[c * 32 + 6] = gtime();
  }
  }
  __syncthreads();
  if (tid == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p.ep + c), "r"(E) : "memory");
}
template <int NSLOT, int XS>
static int launch_t(const P& p, cudaStream_t st, int pdl) {
  const int smem = NSLOT * SLOTB + 16 * 32 * 16 + 64 * 8 * 4 + 64 + 64 * 12 * 4 + 32 + 1024 + XS * H * 2;
  static int ok = 0;
  if (!ok) {
    int dev = 0, nsm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (nsm < G) return -3;
    if (cudaFuncSetAttribute(fe1_k<NSLOT, XS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -2;
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fe1_k<NSLOT, XS>, NWARP * 32 + 32, smem);
    if (nb < 1) return -4;
    ok = 1;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(G); lc.blockDim = dim3(NWARP * 32 + 32); lc.dynamicSmemBytes = smem; lc.stream = st;
  if (pdl) { at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
             lc.attrs = at; lc.numAttrs = 1; }
  cudaLaunchKernelEx(&lc, fe1_k<NSLOT, XS>, p);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
}  // namespace fe1
int fe1_launch(int nslot, int pdl, int64_t stream, int64_t wst, int64_t esc, int64_t T, int64_t oin, int64_t s, int64_t al,
               int64_t be, int64_t prw, double post_eps, double pre_eps, int64_t ns, int64_t x, int64_t y, int64_t sll,
               int64_t xll, int64_t rll, int64_t zll, int64_t ep, int64_t bias, int64_t start, int64_t ids, int64_t lid,
               int64_t wts, double mult, double reps, int64_t local, int64_t m, int64_t dbg, int64_t al2, int64_t ns2, int64_t sz) {
  fe1::P p;
  p.wst = (const unsigned char*)wst; p.esc = (const uint32_t*)esc; p.T = (uint32_t)T;
  p.oin = (const __nv_bfloat16*)oin; p.s = (const float*)s; p.al = (const float*)al; p.be = (const float*)be; p.prw = (const float*)prw;
  p.post_eps = (float)post_eps; p.pre_eps = (float)pre_eps;
  p.ns = (float*)ns; p.x = (__nv_bfloat16*)x; p.y = (__nv_bfloat16*)y;
  p.sll = (fe1::u64*)sll; p.xll = (fe1::u64*)xll; p.rll = (fe1::u64*)rll; p.zll = (fe1::u64*)zll; p.ep = (unsigned*)ep;
  p.bias = (const float*)bias; p.start = (const int*)start; p.ids = (int*)ids; p.lid = (int*)lid;
  p.wts = (float*)wts; p.mult = (float)mult; p.reps = (float)reps; p.local = (int)local; p.m = (int)(m & 255);
  p.depth = (int)((m >> 16) & 15); p.pro = (int)((m >> 20) & 15); p.dbg = (long long*)dbg; m &= 255;
  p.al2 = (const float*)al2; p.ns2 = (float*)ns2; p.sz = (float*)sz;
  if (m < 1 || m > 8) return -1;
  if (nslot == 4) return m == 1 ? fe1::launch_t<4, 1>(p, (cudaStream_t)stream, pdl) : fe1::launch_t<4, 0>(p, (cudaStream_t)stream, pdl);
  if (nslot == 6) return m == 1 ? fe1::launch_t<6, 1>(p, (cudaStream_t)stream, pdl) : fe1::launch_t<6, 0>(p, (cudaStream_t)stream, pdl);
  return -99;
}"""
FE1_STREAM = 196608 + 16 * 24576
def _fe1_ext():
    global _FE1_MOD
def _fe1_units16(w):
    R, C = w.shape[0] // 16, w.shape[1] // 64
    v = rd_units(w).view(R, C, 32, 4, 8).permute(0, 1, 3, 2, 4)
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16).contiguous().view(torch.uint8).view(R, C, 2048)
def fe1_pack(o_w, router, pooler, al, be, prw):
    if tuple(o_w.shape) != (8192, 1024) or tuple(router.shape) != (256, 8192) or tuple(pooler.shape) != (4096, 8192):
        pass
    dev = o_w.device
    do = _fe1_units16(o_w.contiguous())
    hi = router.to(torch.bfloat16)
    big = torch.isinf(hi) & torch.isfinite(router)
    hi = torch.where(big, torch.full_like(hi, torch.finfo(torch.bfloat16).max).copysign(router.to(torch.bfloat16)), hi)
    lo = (router - hi.float()).to(torch.bfloat16)
    hl = torch.stack([_fe1_units16(hi.contiguous()), _fe1_units16(lo.contiguous())])
    v = rd_units(pooler.contiguous())
    data, base, escl = rd_encode12(v)
    if not torch.equal(rd_decode12(data, base, escl), v):
        pass
    st = torch.empty((128, FE1_STREAM), dtype=torch.uint8, device=dev)
    st[:, :131072] = do.reshape(128, 131072)
    st[:, 131072:196608] = hl.view(2, 16, 8, 2, 8, 2048).permute(2, 1, 3, 4, 0, 5).reshape(128, 65536)
    st[:, 196608:] = data.view(128, 2, 16, 8, 1536).permute(0, 2, 3, 1, 4).reshape(128, 16 * 16 * 1536)
    esc = torch.full((128, 8, 32), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = escl
    if er.numel():
        cta, wt, s, cc = er // 2, er % 2, ec // 8, ec % 8
        u = cc * 2 + wt
        warp, seq = u % 8, 2 * s + (u >= 8).long()
        g = cta * 8 + warp
        if int(torch.bincount(g, minlength=1024).max()) > 32:
            pass
        order = torch.argsort(g * 64 + seq)
        g_s, q_s = g[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg, half = ev[order] // 2, ev[order] % 2
        entry = (q_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (half.long() << 7) | x7[order].long()
        esc.view(1024, 32)[g_s, rank] = _i32(entry)
    f32 = lambda t: t.float().contiguous()
    return {"wst": st.view(-1), "esc": esc, "T": base * 0x01010101, "al": f32(al), "be": f32(be), "prw": f32(prw),
            "sll": torch.zeros(128 * 8 * 4, dtype=torch.int64, device=dev),
            "xll": torch.zeros(8 * 4096, dtype=torch.int64, device=dev),
            "rll": torch.zeros(8 * 8 * 256, dtype=torch.int64, device=dev),
            "zll": torch.zeros(128 * 8, dtype=torch.int64, device=dev),
            "ep": torch.zeros(132, dtype=torch.int32, device=dev), "n_esc": int(er.numel())}
def fe1_run(o_in, s, pk, bias, start, post_eps, pre_eps, mult, reps, local, nslot=4, pdl=True, dbg=None, al2=None, depth=0,
            pro=4):
    m = o_in.shape[0]
    if pk is None or m < 1 or m > 8 or not o_in.is_contiguous() or not s.is_contiguous() or s.dtype != torch.float32:
        pass
    dev = o_in.device
    x = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev)
    ns = torch.empty((m, 8192), dtype=torch.float32, device=dev)
    y = torch.empty((m, 4096), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((m, 8), dtype=torch.int32, device=dev)
    lid = torch.empty_like(ids)
    w = torch.empty((m, 8), dtype=torch.float32, device=dev)
    ns2 = torch.empty((m, 8192), dtype=torch.float32, device=dev) if al2 is not None else None
    sz = torch.empty((m,), dtype=torch.float32, device=dev) if al2 is not None else None
    rc = _fe1_ext().fe1_launch(nslot, int(pdl), torch.cuda.current_stream().cuda_stream, pk["wst"].data_ptr(),
                               pk["esc"].data_ptr(), pk["T"], o_in.data_ptr(), s.data_ptr(), pk["al"].data_ptr(),
                               pk["be"].data_ptr(), pk["prw"].data_ptr(), post_eps, pre_eps, ns.data_ptr(), x.data_ptr(),
                               y.data_ptr(), pk["sll"].data_ptr(), pk["xll"].data_ptr(), pk["rll"].data_ptr(),
                               pk["zll"].data_ptr(), pk["ep"].data_ptr(), bias.data_ptr(), start.data_ptr(), ids.data_ptr(),
                               lid.data_ptr(), w.data_ptr(), mult, reps, local,
                               m | ((depth or nslot) << 16) | ((pro or nslot) << 20), 0 if dbg is None else dbg.data_ptr(),
                               0 if al2 is None else al2.data_ptr(), 0 if al2 is None else ns2.data_ptr(),
                               0 if al2 is None else sz.data_ptr())
    return (x, ns, y, ids, lid, w) if al2 is None else (x, ns, y, ids, lid, w, (ns2, sz))
import os as _os
import json as _json
_DL_EB1 = _os.environ.get("DL_EB1", "fg,dc,tailx,uq" + (",nocb" if _os.environ.get("DL_EB1NC", "1") == "1" else "")).replace("+", ",").split(",")
if "_EB1_FLAGS" in globals():
    _EB1_FLAGS = _EB1_FLAGS + [f"-DEB1_{k.upper()}=1" for k in _DL_EB1 if k and f"-DEB1_{k.upper()}=1" not in _EB1_FLAGS]
_S32 = _os.environ.get("DL_S32", "1")
_S32 = int(_S32) if _S32.isdigit() else _S32
if "_SLV_S32" in globals():
    _SLV_S32 = _S32
_SLV_MIN = int(_os.environ.get("DL_SLV_MIN", "1"))
if _SLV_MIN > 1 and "sliding_verify_slv" in globals():
    pass
if _os.environ.get("DL_SLGM", "1") == "0" and "sl_decode_gm" in globals():
    pass
if "_ET_EAGER" in globals():
    _ET_EAGER = 0
if _os.environ.get("DL_OST", "1") == "0" and "sliding_verify_slv" in globals():
    pass
APDL = _os.environ.get("DL_APDL", "1") == "1"
def _src_patch(src, pairs, what):
    for a, b in pairs:
        assert src.count(a) == 1, f"{what}: anchor not unique: {a[:60]!r}"
        src = src.replace(a, b)
    return src
if APDL and "_SL_PDLW" in globals():
    _SL_PDLW = 2
_COH_REPS = [("const int* __restrict__ tok, const int* __restrict__ cnt", "const int* tok, const int* cnt"),
             ("__ldg(a.tok", "__ldcg(a.tok"),
             ("const __nv_bfloat16* __restrict__ B,", "const __nv_bfloat16* B,"),
             ("sl_kernel(const __nv_bfloat16* __restrict__ qkv,", "sl_kernel(const __nv_bfloat16* qkv,"),
             ("__ldg(xr[n]+u*8)", "__ldcg(xr[n]+u*8)"), ("__ldg(xr[n]+u*8+1)", "__ldcg(xr[n]+u*8+1)"),
             ("_k(const __nv_bfloat16* __restrict__ x,", "_k(const __nv_bfloat16* x,")]
import torch.utils.cpp_extension as _coh_ce
if not getattr(_coh_ce.load_inline, "_decw3_coh", False):
    _coh_li0 = _coh_ce.load_inline
    def _coh_load_inline(*a, **k):
        coh = _os.environ.get("DL_COH", "1")
        if coh != "0":
            src = k.get("cuda_sources", a[2] if len(a) > 2 else "")
            joined = src if isinstance(src, str) else "".join(src)
            new = joined
            reps = _COH_REPS[:4] if coh == "nosf" else _COH_REPS[4:] if coh == "sf" else _COH_REPS
            for x_, y_ in reps:
                new = new.replace(x_, y_)
            if new != joined:
                if a:
                    a = (a[0] + "_coh" + ("" if coh == "1" else coh),) + tuple(a[1:])
                else:
                    k["name"] = k["name"] + "_coh" + ("" if coh == "1" else coh)
                if len(a) > 2:
                    pass
                else:
                    k["cuda_sources"] = new
                k["extra_cuda_cflags"] = list(k.get("extra_cuda_cflags") or []) + ["-Xcompiler", "-fno-gnu-unique"]
        return _coh_li0(*a, **k)
    _coh_load_inline._decw3_coh = True
    _coh_ce.load_inline = _coh_load_inline
for _n in ("load_inline", "_sf_load_inline"):
    if _n in globals():
        globals()[_n] = _coh_ce.load_inline
if _os.environ.get("DL_COH", "1") in ("1", "sf") and "_SF_SRC" in globals() and "bg_build" in globals():
    _sf = bg_build(lambda: _coh_ce.load_inline("okc_lib_proj_sf2", cpp_sources="void sfp_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int W, int NU, int R, int NT, int64_t pdl); "
                   "void sfp_g12(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor excn, torch::Tensor out, int W, int NU, int R, int NT, int64_t base4);",
                   cuda_sources=_SF_SRC, functions=["sfp_bf16", "sfp_g12"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
RXP_T = {int(t) for t in _os.environ.get("DL_RXP", "").replace("+", ",").split(",") if t}
if RXP_T and "_RD_SRC" in globals():
    pass
if APDL and "_rd_ext" in globals() and "(O & 32) != 0" in _RD_SRC:
    def _rd_ext():
        global _RD_MOD
        if _RD_MOD is None:
            from torch.utils.cpp_extension import load_inline
            cpp = ("#include <stdint.h>\nint rd_launch(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, "
                   "int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t T, int64_t stream);\n"
                   "int rd_launch_ep(int fmt, int mt, int wr, int wk, int ku, int s, int st, int cp, int xs, int p, int o, "
                   "int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int64_t T, int64_t stream, int64_t ew, int64_t ess);\n"
                   "int rd2_launch(int mt, int rt, int wk, int ku, int s, int st, int xs, int e, int pt, int64_t wp, int64_t x, int64_t out, "
                   "int64_t esc, int m, int N, int K, int64_t T, int64_t stream);"
                   + ("\nint rd_rx_set(int64_t w, int64_t ws, int64_t tk, int64_t lg);" if RXP_T else ""))
            src = _RD_SRC.replace("@@CASES@@", _rd_cases()).replace("@@EPCASES@@", _rd_ep_cases()).replace("@@RD2CASES@@", _rd2_cases())
            _RD_MOD = load_inline("okc_proj_rd_v10pw_" + __import__("hashlib").sha1(src.encode()).hexdigest()[:10], cpp,
                cuda_sources=src, functions=["rd_launch", "rd_launch_ep", "rd2_launch"] + (["rd_rx_set"] if RXP_T else []),
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
        return _RD_MOD
_SLVPDL = _os.environ.get("DL_SLVPDL", "0") == "1"
_PT8 = _os.environ.get("DL_PT8", "1") == "1"
_SLVP_GTE = """#pragma unroll
  for (int k = 0; k < (SM::RPC + 3) / 4; ++k) {
    const int i = warp + 4 * k, R = rank * SM::RPC + i, j = R >> 3, g = R & 7;
    gte[k] = i < SM::RPC ? *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)(b * 8 + j) * QKVW + 1280 + (h * 8 + g) * 64 + 2 * lane)
                         : __floats2bfloat162_rn(0.f, 0.f);
  }
"""
_SLVP_QRAW = "  if (qth) qraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + qj) * QKVW + (h * 8 + qg) * 64 + l8 * 8);\n"
_SLVP_KVRAW = "    kvraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + j) * QKVW + (16 + 2 * isv + h) * 64 + l8 * 8);\n"
_SLVP_WAIT = '  asm volatile("griddepcontrol.wait;" ::: "memory");\n'
_SLVMB = int(_os.environ.get("DL_SLVMB", "4"))
_RD2LB = int(_os.environ.get("DL_RD2LB", "0"))
if _RD2LB and "_RD_SRC" in globals():
    pass
def _slvp_patch(s):
    q5w = "  if (tid >= 128) {   // the q warp (Q5)\n    uint32_t qa_ = 0, qw0 = 0, qw1 = 0;\n"
    lq = "#if SLV_LQ\n  // every CTA builds all 64 q rows itself"
    return _src_patch(s, [
        (_SLVP_QRAW, ""), (_SLVP_KVRAW, ""), (_SLVP_GTE, ""),
        (q5w, q5w + "  " + _SLVP_WAIT + "  " + _SLVP_QRAW),
        (lq, _SLVP_WAIT + "  if (dth) {\n    const int j = du >> 1, isv = du & 1;\n" + _SLVP_KVRAW + "  }\n" + _SLVP_GTE + lq),
        ("    cudaLaunchAttribute attr[1];\n", "    cudaLaunchAttribute attr[2];\n"),
        ("__global__ void __launch_bounds__(160, 4)", f"__global__ void __launch_bounds__(160, {_SLVMB})"),
        ("    cfg.numAttrs = 1;\n", "    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
         "    attr[1].val.programmaticStreamSerializationAllowed = 1;\n    cfg.numAttrs = 2;\n")], "DL_SLVPDL")
if _SLVPDL and "_slv_q5" in globals() and "_slv_ext" in globals():
    pass
_SLX = frozenset(f for f in _os.environ.get("DL_SLX", "pfw+pfv+vpdl").replace(",", "+").split("+") if f)
_SLX_MODS = {}
def _slx_src(src, flags):
    pairs = []
    if "pfw" in flags:
        src += _SLX_PF_SRC
    return _src_patch(src, pairs, "DL_SLX")
_SLX_PF_SRC = r"""__global__ void __launch_bounds__(128, 16) slx_pfw_k(const int* seq_lens, const int* page_table, int pt_stride,
                                                     const uint8_t* k_cache, const uint8_t* v_cache, int page_size, int window) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int b = blockIdx.x, seq = seq_lens[b], lo = max(0, seq - window + 1);
  const int* ptb = page_table + (int64_t)b * pt_stride;
  for (int t0 = lo; t0 < seq; t0 += 128 * 16) {
    int sl[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int t = t0 + i * 128 + (int)threadIdx.x;
      sl[i] = t < seq ? (page_size == 1 ? ptb[t] : ptb[t / page_size] * page_size + t % page_size) : -1;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (sl[i] >= 0) {
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(k_cache + (int64_t)sl[i] * 128));
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(v_cache + (int64_t)sl[i] * 128));
      }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
void slx_pfw(torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, int64_t page_size,
             int64_t window) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(seq_lens.size(0));
  cfg.blockDim = dim3(128);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, slx_pfw_k, (const int*)seq_lens.data_ptr<int>(), (const int*)page_table.data_ptr<int>(),
                     (int)page_table.stride(0), reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
                     reinterpret_cast<const uint8_t*>(v_cache.data_ptr()), (int)page_size, (int)window);
}"""
_PFVB = int(_os.environ.get("DL_PFVB", "4"))
def _slx_pfw(data):
    cfg = data["config"]
    if (cfg["window"] and cfg["batch"] <= (_PFVB if cfg["q_len"] > 1 else 4) and cfg["page_size"] >= 1 and data["seq_lens"].dtype == torch.int32
            and (cfg["q_len"] == 1 or "pfv" in _SLX)):
        _sl_ext(True).slx_pfw(data["seq_lens"], data["page_table"], data["k_cache"], data["v_cache"], cfg["page_size"],
                              cfg["window"])
if _SLX & {"ts", "pfw"} and "_SL_SRC" in globals() and "_sl_ext" in globals():
    _slx_src(_SL_SRC, _SLX)
    _sl_ext_lib = _sl_ext
    def _sl_ext(dh16=True, st=False):
        key = (_SL_PDLW, _SLX & {"ts", "pfw"})
        if key not in _SLX_MODS:
            from torch.utils.cpp_extension import load_inline
            src = (f"#define SL_PDLW {_SL_PDLW}\n" if _SL_PDLW else "") + _slx_src(_SL_SRC, _SLX)
            ts, pf = "ts" in _SLX, "pfw" in _SLX
            _SLX_MODS[key] = load_inline(
                name="okc_attn_sliding_slx_" + __import__("hashlib").sha1(src.encode()).hexdigest()[:10],
                cpp_sources=_SL_DECL + ("\nvoid slx_dump(torch::Tensor out);" if ts else "") + (
                    "\nvoid slx_pfw(torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, "
                    "int64_t page_size, int64_t window);" if pf else ""), cuda_sources=src,
                functions=["sliding"] + (["slx_dump"] if ts else []) + (["slx_pfw"] if pf else []), verbose=False,
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"])
        return _SLX_MODS[key]
if "vpdl" in _SLX and "_slvp_patch" in globals() and "_slv_q5" in globals() and "_SLV_SRC" in globals():
    _slvp_patch(_slv_q5(_SLV_SRC))
    _SLV_NOTS = int(_os.environ.get("DL_SLNT", "1"))
    _SLZ = int(_os.environ.get("DL_SLZ", "1"))
    def _slz(src):
        if not _SLZ:
            return src
        h = [("  const float mn0 = fmaxf(m0, __half2float(__float2half_rn(mx0 * qk_scale)));\n"
              "  const float mn1 = fmaxf(m1, __half2float(__float2half_rn(mx1 * qk_scale)));\n",
              "  const float mn0 = fmaxf(m0, ceilf(mx0 * qk_scale * 8.f) * 0.125f);  // DL_SLZ: max on the 1/8 grid\n"
              "  const float mn1 = fmaxf(m1, ceilf(mx1 * qk_scale * 8.f) * 0.125f);\n"),
             ("  const uint32_t sc2 = hh(qk_scale), n0 = hh(-ms0), n1 = hh(-ms1);\n",
              "  const uint32_t sc2 = hh(8.f * qk_scale), n0 = hh(1144.f - 8.f * ms0), n1 = hh(1144.f - 8.f * ms1);\n"),
             ("ex2h2(hfma2(s16[j], sc2, (j & 1) ? n1 : n0))",
              "((hmax2(hfma2(s16[j], sc2, (j & 1) ? n1 : n0), 0x64006400u) & 0x00FF00FFu) << 7)"),
             ("    const float p0 = ex2f(fmaf(sf[2 * j], qk_scale, n0)), q0 = ex2f(fmaf(sf[2 * j + 1], qk_scale, n0));\n"
              "    const float p1 = ex2f(fmaf(sf[2 * j + 2], qk_scale, n1)), q1 = ex2f(fmaf(sf[2 * j + 3], qk_scale, n1));\n"
              "    u0 += p0; v0 += q0; u1 += p1; v1 += q1;\n"
              "    p16[j] = pk2h(p0, q0); p16[j + 1] = pk2h(p1, q1);\n",
              "    const float zk = 1024.f * qk_scale, z0 = fmaf(1024.f, n0, 12598272.f), z1 = fmaf(1024.f, n1, 12598272.f);  // DL_SLZ\n"
              "    const uint32_t x0 = prmt(__float_as_uint(fmaxf(fmaf(sf[2 * j], zk, z0), 12582912.f)), __float_as_uint(fmaxf(fmaf(sf[2 * j + 1], zk, z0), 12582912.f)), 0x5410);\n"
              "    const uint32_t x1 = prmt(__float_as_uint(fmaxf(fmaf(sf[2 * j + 2], zk, z1), 12582912.f)), __float_as_uint(fmaxf(fmaf(sf[2 * j + 3], zk, z1), 12582912.f)), 0x5410);\n"
              "    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&x1));\n"
              "    u0 += f0.x; v0 += f0.y; u1 += f1.x; v1 += f1.y;\n"
              "    p16[j] = x0; p16[j + 1] = x1;\n")]
        if "DEV uint32_t prmt(" not in src:
            h.append(("DEV uint32_t pk2h(float lo, float hi)", "DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(d) : \"r\"(a), \"r\"(b), \"r\"(s)); return d; }\nDEV uint32_t pk2h(float lo, float hi)"))
        for a, b in h:
            if a in src:
                assert src.count(a) == 1, ("DL_SLZ", a[:50])
                src = src.replace(a, b)
        assert "ex2h2(hfma2(s16[j]" not in src and "ex2f(fmaf(sf[2 * j]" not in src, "DL_SLZ: an exp site is left"
        return src
    def _slv_ext(icvt=0, minb=5, relax=1, direct=0, qf=0, abl_=0, lf=0, lq=0, ost=0, qa=0, s32=None):
        s32 = _SLV_S32 if s32 is None else s32
        key = (icvt, minb, relax, direct, qf, abl_, lf, lq, ost, qa) + ((s32,) if s32 else ())
        if key not in _SLV_EXTS:
            from torch.utils.cpp_extension import load_inline
            q5 = bool(lf and not lq and not ost)
            src = _SLV_SRC
            if q5:
                src = _src_patch(_slvp_patch(_slv_q5(_SLV_SRC)), [("slv_kernel(const __nv_bfloat16* __restrict__ qkv,",
                                                                   "slv_kernel(const __nv_bfloat16* qkv,")], "DL_SLX vpdl")
            src = ((_slv_s32(src, s32) if s32 else src).replace("QK144H_ASM", _slv_wgmma_asm_h(36, "m64n144k32.f16.e4m3.e4m3"))
                   .replace("PV_ASM", _slv_wgmma_asm_rs(32, "m64n64k16.f32.f16.f16")))
            src = _slz(src)
            src = f"#define SLV_NOTS {_SLV_NOTS}\n#define SLV_QA {qa}\n#define SLV_OST {ost}\n#define SLV_LQ {lq}\n#define SLV_LF {lf}\n#define SLV_ICVT {icvt}\n#define SLV_MINB {minb}\n#define SLV_RELAX {relax}\n#define SLV_DIRECT {direct}\n#define SLV_QF {qf}\n#define SLV_ABL {abl_}\n" + src
            _SLV_EXTS[key] = load_inline(name=f"okc_attn_slv_v7o_q{lq}l{lf}_i{icvt}m{minb}r{relax}d{direct}q{qf}a{abl_}" + (f"o{ost}" if ost else "") + (f"qa{qa}" if qa else "") + ("_q5pdlc" if q5 else "") + (f"_s32{s32}" if s32 else "") + ("_nt" if _SLV_NOTS else "") + ("_z" if _SLZ else ""), cpp_sources=_SLV_DECL, cuda_sources=src, functions=["slv"],
                                      verbose=False, extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"])
        return _SLV_EXTS[key]
_SLVLQP = _os.environ.get("DL_SLVLQP", "0") == "1"
if _SLVLQP and "_slv_ext" in globals() and "_SLV_SRC" in globals():
    pass
class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor
class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int
class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
SF_SITES = set(_os.environ.get("DL_SF", "qkv_gate:1,qkv_gate:8,qkv_gate:16,pooler:1,o:1,o:8,o:16,unpooler:1,unpooler:8").split(",")) - {""}
SF_CFG = {"qkv_gate": {1: (16, 2, 1, 1), 8: (16, 2, 1, 1), 16: (16, 2, 2, 2)}, "o": {1: (8, 2, 1, 1), 8: (8, 2, 1, 1), 16: (8, 2, 2, 2)},
          "unpooler": {1: (16, 2, 1, 1), 8: (16, 2, 1, 1)}, "pooler": {1: (16, 2, 1, 1)}}
for _site, _picks in _json.loads(_os.environ.get("DL_SFCFG", "{}")).items():
    pass
for _k, _v in _GP.items():
    if _k.startswith("sf:"):
        _s, _t = _k[3:].rsplit(":", 1)
        SF_CFG[_s][int(_t)] = tuple(int(t) for t in _v.split("."))
        assert SF_CFG[_s][int(_t)] in SF_CFGS_BF16, ("DL_GP: sf pick not compiled", _k, _v)
SF_PDL = _os.environ.get("DL_SFP", "1") == "1"
SF_G12 = set(_os.environ.get("DL_G12", "pooler").split(",")) - {""}
def _sfl(x, state, name, pdl=False):
    T = x.shape[0]
    if f"{name}:{T}" not in SF_SITES or state.get("sf") is None:
        return None
    pk = state["sf"].get(name)
    cfg = SF_CFG.get(name, {}).get(T)
    return sf_linear(x, pk, cfg, pdl=pdl and SF_PDL) if pk is not None and cfg is not None else None
SFS_SITES = set(_os.environ.get("DL_SFS", "unpooler:8").replace("+", ",").split(",")) - {""}
_SFS_MODES = {"smem": 1}
_sfsm = _os.environ.get("DL_SFSM", "smem").replace("+", ",")
SFS_MODE = ({int(k): _SFS_MODES[v] for k, v in (p_.split(":") for p_ in _sfsm.split(",") if p_)} if ":" in _sfsm
            else {1: _SFS_MODES[_sfsm], 8: _SFS_MODES[_sfsm]})
_SFS_KSRC = r"""namespace sfps {
__device__ __forceinline__ void cpa16(const void* s, const void* g){ unsigned sa=(unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory"); }
template<int N> __device__ __forceinline__ void cpa_wait(){ asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds16(const uint4* p){ uint4 r; unsigned a=(unsigned)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "r"(a)); return r; }
template<int W> __device__ __forceinline__ void sfs_reduce(float (&acc)[4], float* red, __nv_bfloat16* out, int M, int N,
    int lane, int warp, int g, int t){
  #pragma unroll
  for(int q=0;q<4;q++) red[(warp*4+q)*32+lane]=acc[q];
  __syncthreads();
  for(int i=warp;i<4;i+=W){ float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*4+i)*32+lane];
    const int feat=blockIdx.x*16+g+8*(i>>1), tok=2*t+(i&1);
    if(tok<M) out[(size_t)tok*N+feat]=__float2bfloat16(s); } }
template<int W,int U>
__global__ void __launch_bounds__(W*32) sfps_smem_k(const __nv_bfloat16* x, const uint4* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int M, int N, int K){
  constexpr int P=4;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, kt0=warp*U*P;
  const uint4* wp=w+((size_t)blockIdx.x*KT+kt0)*32+lane;
  extern __shared__ __align__(16) uint4 sfs_sm[];
  const uint4* ws=sfs_sm+(size_t)warp*U*P*32+lane;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  #pragma unroll
  for(int u=0;u<U;u++){
    #pragma unroll
    for(int j=0;j<P;j++) cpa16(ws+(u*P+j)*32, wp+(u*P+j)*32);
    asm volatile("cp.async.commit_group;" ::: "memory"); }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const bool ok=g<M;
  const uint4* xr=reinterpret_cast<const uint4*>(x+(size_t)(ok?g:0)*K+kt0*16+16*t);
  uint4 xx[U][2];
  #pragma unroll
  for(int u=0;u<U;u++){ if(ok){ xx[u][0]=__ldcg(xr+u*8); xx[u][1]=__ldcg(xr+u*8+1);} else { xx[u][0]=make_uint4(0,0,0,0); xx[u][1]=xx[u][0]; } }
  float acc[4]={0.f,0.f,0.f,0.f};
  #pragma unroll
  for(int u=0;u<U;u++){
    if(U-1-u>=3) cpa_wait<3>(); else if(U-1-u==2) cpa_wait<2>(); else if(U-1-u==1) cpa_wait<1>(); else cpa_wait<0>();
    uint4 a[P];
    #pragma unroll
    for(int j=0;j<P;j++) a[j]=lds16(ws+(u*P+j)*32);
    const uint32_t* xv=reinterpret_cast<const uint32_t*>(&xx[u][0]);
    #pragma unroll
    for(int j=0;j<P;j++) sfp_mma(acc,a[j],xv[2*j],xv[2*j+1]); }
  sfs_reduce<W>(acc, reinterpret_cast<float*>(sfs_sm+(size_t)W*U*P*32), out, M, N, lane, warp, g, t);
}
}  // namespace sfps
void sfps_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t mode){
  int M=x.size(0), K=x.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  auto xp=(const __nv_bfloat16*)x.data_ptr(); auto wp=(const uint4*)w.data_ptr(); auto op=(__nv_bfloat16*)out.data_ptr();
  TORCH_CHECK(K==4096 && M<=8 && N%16==0, "sfps: K 4096, M <= 8");
  if(mode==1){ auto f=sfps::sfps_smem_k<16,4>; const int smem=16*4*4*32*16+16*4*32*4; static bool set=false;
    if(!set){ C10_CUDA_CHECK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)); set=true; }
    sfp_pdl_launch(f,N/16,16*32,smem,s,xp,wp,op,M,N,K); return; }
  TORCH_CHECK(false,"sfps: mode");
}"""
_sfs = None
if SFS_SITES and "_SF_SRC" in globals():
    _sfs_cut = _SF_SRC.index("void sfp_bf16(torch::Tensor x")
    _sfs = bg_build(lambda: _coh_ce.load_inline("okc_lib_proj_sfs", cpp_sources="void sfps_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t mode);",
                    cuda_sources=_SF_SRC[:_sfs_cut] + _SFS_KSRC, functions=["sfps_bf16"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"], verbose=False))
    _sfl_v65 = _sfl
    def _sfl(x, state, name, pdl=False):
        T = x.shape[0]
        if (_sfs is not None and pdl and SF_PDL and f"{name}:{T}" in SFS_SITES and f"{name}:{T}" in SF_SITES
                and state.get("sf") is not None and SF_CFG.get(name, {}).get(T) == (16, 2, 1, 1) and T in SFS_MODE):
            pk = state["sf"].get(name)
            if pk is not None and not pk["g12"] and pk["K"] == 4096 and x.shape[1] == 4096 and T <= 8:
                out = torch.empty((T, pk["N"]), dtype=torch.bfloat16, device=x.device)
                _sfs.sfps_bf16(x.contiguous(), pk["w"], out, SFS_MODE.get(T, 1))
                return out
        return _sfl_v65(x, state, name, pdl)
_SFC_KSRC = "#define SFC_ORC " + _os.environ.get("DL_SFCO", "0") + "\n#define SFC_PRE " + _os.environ.get("DL_SFCP", "1") + "\n" + r"""namespace sfcx {
__device__ __forceinline__ float sfc_bf(float v) { return __bfloat162float(__float2bfloat16(v)); }
// decw9d sfc: the T=1 sliced unpooler (sfp_bf16_k<16,2,1,1,PDL>: registers stream the weights, one unit pre-wait) whose x is the
// eb1 expert combine computed at load: x[k] = bf16(sum_i w_i * bf16(y_i[k] * nw[k]) * rsqrt(ss_i / H + eps)) over the local
// experts in ascending id order (eb1_combine1's math and order). Each warp needs only its own 256-element K slice (8 per lane:
// one L2 round trip). eb1 GEMM2 then ends after its items (EB1_NOCB): no DC spin, no combine pass.
template<int W,int NU>
__global__ void __launch_bounds__(W*32) sfc_k(const __nv_bfloat16* __restrict__ y, const float* __restrict__ ss,
    const float* __restrict__ nw, const int* __restrict__ ids, const float* __restrict__ wts, float eps,
    const uint4* __restrict__ w, __nv_bfloat16* __restrict__ out, int N, int K, unsigned long long* dbg){
#define SFC_T(k) do { if (SFC_ORC == 9 && threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); dbg[blockIdx.x * 8 + (k)] = t_; } } while (0)
  SFC_T(0);
  constexpr int P=4;
  const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
  const int KT=K>>4, per=KT/W, kt0=warp*per, units=per/P;
  const uint4* wp=w+((size_t)blockIdx.x*KT+kt0)*32+lane;
  __shared__ __align__(16) __nv_bfloat16 xsl_all[W * 256];
  __nv_bfloat16* xsl = xsl_all + warp * 256;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 a[NU][P];
  auto loadw=[&](int slot,int u){
    #pragma unroll
    for(int j=0;j<P;j++) a[slot][j]=sfp_ldw(wp+((size_t)u*P+j)*32); };
  auto use=[&](int slot,int u){
    uint4 x0 = make_uint4(0,0,0,0), x1 = x0;
    if (g == 0) { x0 = *reinterpret_cast<const uint4*>(xsl + 16 * t + 64 * u); x1 = *reinterpret_cast<const uint4*>(xsl + 16 * t + 64 * u + 8); }
    const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    #pragma unroll
    for(int j=0;j<P;j++) sfp_mma(acc,a[slot][j],xv[2*j],xv[2*j+1]); };
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int k0 = kt0 * 16 + lane * 8;
  const float4 n0 = __ldg(reinterpret_cast<const float4*>(nw + k0)), n1 = __ldg(reinterpret_cast<const float4*>(nw + k0) + 1);
  #pragma unroll
  for(int d=0;d<SFC_PRE;d++) if(d<units) loadw(d,d);  // CTAs enter ~1 us before G2 completes: 3 of 4 units in flight
  SFC_T(1);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  SFC_T(2);
  // eb1 G2 (EB1_NOCB) wrote its rows, sums of squares and routing weights by expert rank (ascending local id): one round trip
  const float4 tb0 = __ldcg(reinterpret_cast<const float4*>(ss + 32)), tb1 = __ldcg(reinterpret_cast<const float4*>(ss + 36));
  const int nexp = (int)__ldcg(ss + 40);
  const float cwv[8] = {tb0.x, tb0.y, tb0.z, tb0.w, tb1.x, tb1.y, tb1.z, tb1.w};
  {
    const float na[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    float o[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = 0.f;
    // ranks 0-3 in one round trip (batch 1 has <= 3 local experts on most inputs), ranks 4-7 only when present
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h == 1 && nexp <= 4) break;
      uint4 yv[4]; float sv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) { yv[i] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(4 * h + i) * K + k0)); sv[i] = __ldcg(ss + 4 * h + i); }
      #pragma unroll
      for (int i = 0; i < 4; ++i) if (4 * h + i < nexp) {
        const __nv_bfloat16* ya = reinterpret_cast<const __nv_bfloat16*>(&yv[i]);
        const float wr = cwv[4 * h + i], rr = rsqrtf(sv[i] / K + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] += wr * sfc_bf(__bfloat162float(ya[k]) * na[k]) * rr;
      }
    }
    uint4 pk; __nv_bfloat16* q = reinterpret_cast<__nv_bfloat16*>(&pk);
    #pragma unroll
    for (int k = 0; k < 8; ++k) q[k] = __float2bfloat16(o[k]);
    *reinterpret_cast<uint4*>(xsl + lane * 8) = pk;
  }
  __syncwarp();
  #pragma unroll
  for(int d=SFC_PRE;d<NU-1;d++) if(d<units) loadw(d,d);
  SFC_T(3);
  for(int u0=0;u0<units;u0+=NU){
    #pragma unroll
    for(int d=0;d<NU;d++){ const int u=u0+d; if(u>=units) break;
      if(u+NU-1<units) loadw((d+NU-1)%NU,u+NU-1);
      use(d,u); }
  }
  SFC_T(4);
  extern __shared__ float red[];
  #pragma unroll
  for(int q=0;q<4;q++) red[(warp*4+q)*32+lane]=acc[q];
  __syncthreads();
  for(int i=warp;i<4;i+=W){
    float s=0.f;
    for(int ww=0;ww<W;ww++) s+=red[(ww*4+i)*32+lane];
    const int feat=blockIdx.x*16+g+8*(i>>1), tok=2*t+(i&1);
    if(tok<1) out[feat]=__float2bfloat16(s);
  }
  SFC_T(5);
}
}  // namespace sfcx
void sfc_bf16(torch::Tensor y, torch::Tensor ss, torch::Tensor nw, torch::Tensor ids, torch::Tensor wts, double eps,
              torch::Tensor w, torch::Tensor out, torch::Tensor dbg){
  const int K=y.size(1), N=out.size(1); auto s=at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(K==4096 && N%16==0 && ids.numel()==8 && wts.numel()==8 && y.size(0)==32, "sfc: K 4096, 8 routes, 32 experts");
  constexpr int W=16, NU=4;
  auto f=sfcx::sfc_k<W,NU>; const int smem=W*4*32*4;
  sfp_pdl_launch(f,N/16,W*32,smem,s,(const __nv_bfloat16*)y.data_ptr(),(const float*)ss.data_ptr<float>(),(const float*)nw.data_ptr<float>(),
                 (const int*)ids.data_ptr<int>(),(const float*)wts.data_ptr<float>(),(float)eps,(const uint4*)w.data_ptr(),
                 (__nv_bfloat16*)out.data_ptr(),N,K,(unsigned long long*)dbg.data_ptr());
}"""
_sfc = None
if "nocb" in _DL_EB1 and "_SF_SRC" in globals():
    _sfc_cut = _SF_SRC.index("void sfp_bf16(torch::Tensor x")
    _sfc = bg_build(lambda: _coh_ce.load_inline("okc_sfc_" + __import__("hashlib").sha1(_SFC_KSRC.encode()).hexdigest()[:10],
                    cpp_sources="void sfc_bf16(torch::Tensor y, torch::Tensor ss, torch::Tensor nw, torch::Tensor ids, torch::Tensor wts, double eps, torch::Tensor w, torch::Tensor out, torch::Tensor dbg);",
                    cuda_sources=_SF_SRC[:_sfc_cut] + _SFC_KSRC, functions=["sfc_bf16"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"], verbose=False))
def _sfc_unpool(expert_output, state):
    """T=1 with eb1 EB1_NOCB: the unpooler that also does eb1's expert combine; None = the usual _nfl / _sfl path"""
    bs = (state.get("cm") or {}).get("bs1")
    pend = bs.pop("nocb", None) if bs is not None else None
    if pend is None:
        return None
    y, ids, wts, eps, nw = pend
    pk = (state.get("sf") or {}).get("unpooler")
    assert _sfc is not None and pk is not None and not pk["g12"] and pk["K"] == 4096, "DL_EB1 nocb: needs the sfc build + bf16 unpooler slice"
    out = torch.empty((1, pk["N"]), dtype=torch.bfloat16, device=y.device)
    if "sfc_dbg" not in bs:
        bs["sfc_dbg"] = torch.zeros(4096, dtype=torch.int64, device=y.device)
    _sfc.sfc_bf16(y, bs["ss"], nw, ids.reshape(-1).contiguous(), wts.reshape(-1).contiguous(), eps, pk["w"], out, bs["sfc_dbg"])
    return out
PLT_PINS.update({
    (256, "qkv_gate"): (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]),
    (128, "pooler"): (3, [66, 15, 1, 0, 0, 6, 35, 0, 5]),
    (256, "pooler"): (2, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
    (128, "unpooler"): (2, [66, 18, 1, 0, 0, 4, 35, 0, 5]),
    (256, "unpooler"): (3, [66, 20, 1, 0, 1, 4, 35, 0, 2]),
})
PLT_PINS[(256, "o")] = (2, [66, 21, 1, 0, 0, 4, 35, 0, 5])
PLT_SITES = [s for s in _os.environ.get("DL_PLT", "qkv_gate:256,unpooler:128,unpooler:256,pooler:128").replace("+", ",").split(",") if s]
PLX_PINS = {int(t): [int(v) for v in c.split("/")] for t, _, c in (s.partition("=") for s in _os.environ.get("DL_PLX", "256=0/66/183/1/0/0/0/35/0/2").split("+") if s)}
if PLX_PINS and "_PLT_SRC" in globals():
    _PLT_SRC = (_PLT_SRC.replace("static int64_t PLT_WS = 0;", "static int64_t PLT_WS = 0; static cudaDataType_t PCT = CUDA_R_16BF;")
                .replace("CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,", "CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, PCT, PCT,")
                .replace("cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF", "cublasLtMatrixLayoutCreate(&p.c, PCT")
                + "\nint64_t plt_ctype(int64_t f) { PCT = f ? CUDA_R_32F : CUDA_R_16BF; return 0; }\n")
    def _plt_ext():
        global _PLT_MOD
        if _PLT_MOD is None:
            _PLT_MOD = load_inline("okc_proj_lt_plx", cpp_sources=_PLT_SRC, extra_ldflags=["-lcublasLt"], with_cuda=True,
                                   functions=["plt_new", "plt_restore", "plt_enumerate", "plt_cfg", "plt_run", "plt_version", "plt_ctype"])
        return _PLT_MOD
def _plx_prepare(state):
    m, w, out = _plt_ext(), state["pool_router"], {}
    if m.plt_version() != PLT_VERSION or "work" not in state["plt"]:
        pass
    wt = w.t().contiguous() if any(c[0] & 2 for c in PLX_PINS.values()) else None
    g = torch.Generator(device=w.device).manual_seed(7)
    for t, c in PLX_PINS.items():
        m.plt_ctype(1)
        pid = m.plt_new(t, w.shape[0], w.shape[1], c[0], PLT_WORKSPACE)
        idx = m.plt_restore(pid, c[1:10])
        m.plt_ctype(0)
        wm = wt if c[0] & 2 else w
        x = torch.randn((t, w.shape[1]), device=w.device, generator=g).to(torch.bfloat16)
        y, ref = torch.empty((t, w.shape[0]), device=w.device), torch.mm(x, w.t(), out_dtype=torch.float32)
        if idx >= 0 and m.plt_run(pid, idx, x, wm, y, state["plt"]["work"]) == 0 and ((y - ref).norm() / ref.norm()).item() < 1e-5:
            out[t] = (pid, idx, wm)
        else:
            print(f"plx T={t} pin refused", flush=True)
    return out
def _plx_mm(x, state):
    pid, idx, wm = state["plx"][x.shape[0]]
    if not x.is_contiguous() or x.data_ptr() % 256:
        pass
    y = torch.empty((x.shape[0], wm.shape[0] if wm is state["pool_router"] else wm.shape[1]), device=x.device)
    assert _plt_ext().plt_run(pid, idx, x, wm, y, state["plt"]["work"]) == 0
    return y
_RD_PICKS = {"qkv_gate:1": (1, 1, 4, 8, 4, 2), "qkv_gate:8": (1, 1, 4, 8, 4, 2), "qkv_gate:16": (2, 1, 4, 8, 4, 1),
             "pooler:1": (1, 2, 16, 8, 1, 1), "pooler:8": (1, 2, 16, 8, 1, 1), "pooler:16": (2, 1, 8, 16, 1, 2),
             "o:1": (1, 1, 8, 2, 1, 2), "o:8": (1, 1, 8, 2, 1, 2), "o:16": (2, 1, 4, 4, 1, 1),
             "unpooler:16": (2, 2, 4, 16, 1, 2)}
_RD_EXTRA = {"qkv_gate:32": (4, 1, 4, 8, 4, 1, 0, 2), "pooler:32": (4, 1, 8, 16, 1, 2, 0, 2)}
_RD_X9 = {"qkv_gate:32": (4, 1, 4, 8, 4, 1, 0, 9), "pooler:32": (4, 1, 8, 16, 1, 1, 0, 9)}
_RD_EXTRA.update({k: _RD_X9[k] for k in _os.environ.get("DL_RD_X9", "qkv_gate:32+pooler:32").replace("+", ",").split(",") if k in _RD_X9})
RRD_CFG = {1: (1, 1, 8, 1, 16, 1), 8: (1, 1, 8, 1, 16, 1), 16: (2, 1, 8, 1, 16, 1), 32: (4, 1, 8, 1, 16, 1)}
RRD_T = {int(t) for t in _os.environ.get("DL_RRD", "1,8,16,32").split(",") if t and int(t) in RRD_CFG}
RD_SITES = [s for s in _os.environ.get("DL_RD", ",".join(_RD_PICKS)).split(",")
            if s in _RD_PICKS]
_RD_PICKS.update({k: _RD_EXTRA[k] for k in _os.environ.get("DL_RD_X", "qkv_gate:32+pooler:32").replace("+", ",").split(",") if k in _RD_EXTRA})
RD_SITES += [k for k in _RD_EXTRA if k in _RD_PICKS]
_RD2_PICKS = {"qkv_gate:1": (1, 1, 4, 8, 4, 2, 0, 2), "qkv_gate:8": (1, 1, 4, 8, 4, 2, 0, 2), "qkv_gate:16": (2, 1, 4, 8, 4, 2, 4, 2),
              "o:16": (2, 1, 4, 4, 1, 1, 0, 2)}
for _k, _v in _GP.items():
    if _k.startswith("rd2:"):
        _RD2_PICKS[_k[4:]] = tuple(int(t) for t in _v.split("."))
        assert _RD2_PICKS[_k[4:]] in RD2_CAND, ("DL_GP: rd2 pick not compiled", _k, _v)
RD2_SITES = [k for k in _os.environ.get("DL_RD2", "qkv_gate:1,qkv_gate:8,qkv_gate:16,o:16").replace("+", ",").split(",") if k in _RD2_PICKS and k in _RD_PICKS]
if APDL:
    def _apdl_cfg(c):
        c = _cfg7(c)
        return c[:9] + (c[9] | 32,)
    for _k in ("qkv_gate:1", "qkv_gate:16", "qkv_gate:32"):
        if _k in _RD_PICKS:
            _RD_PICKS[_k] = _apdl_cfg(_RD_PICKS[_k])
            RD_CFGS = RD_CFGS + [_RD_PICKS[_k]]
    for _k in ("qkv_gate:1", "qkv_gate:16"):
        if _k in RD2_SITES:
            RD2_CFGS = RD2_CFGS + [_c9(_RD2_PICKS[_k])[:8] + (1,)]
RDPO_SITES = {k for k in _os.environ.get("DL_RDPO", "").replace("+", ",").split(",") if k}
RDPT_SITES = {k for k in _os.environ.get("DL_RDPT", "pooler:8+pooler:16+pooler:32").replace("+", ",").split(",") if k}
def _rdpt_cfg(c):
    c = _cfg7(c)
    return c[:9] + (c[9] | 32,)
def _rdpo_cfg(c):
    c = _cfg7(c)
    return c[:9] + (c[9] | 16,)
for _k in ("pooler:8", "pooler:16"):
    if _k in _RD_PICKS:
        RD_CFGS = RD_CFGS + [_rdpo_cfg(_RD_PICKS[_k])]
        if _k == "pooler:16":
            RD_CFGS_EP = RD_CFGS_EP + [_rdpo_cfg(_RD_PICKS[_k])]
_NF8 = _os.environ.get("DL_NF8", "1") == "1"  # decw9d nf8: the pre-expert norm folded into the T=8 pooler (rd EP) too
for _k in (("pooler:8",) if _NF8 else ()) + ("pooler:16", "pooler:32"):
    if _k in _RD_PICKS:
        RD_CFGS_EP = RD_CFGS_EP + [_rdpt_cfg(_RD_PICKS[_k])]
        RD_CFGS = RD_CFGS + [_rdpt_cfg(_RD_PICKS[_k])]
if "pooler:8" in _RD_PICKS:
    RD_CFGS = RD_CFGS + [_rdpt_cfg(_RD_PICKS["pooler:8"])]
GSPLIT_T = {int(t) for t in _os.environ.get("DL_GSPLIT", "").replace("+", ",").split(",") if t}
_GS_TRIG = 32 if _os.environ.get("DL_GSTRIG", "late") == "entry" else 0
_GS_GATE0 = {1: (1, 1, 4, 8, 4, 2, 0, 0, 1), 8: (1, 1, 4, 8, 4, 2, 0, 0, 1), 16: (2, 1, 4, 8, 4, 1, 0, 0, 1), 32: (4, 1, 4, 8, 4, 1, 0, 9, 1)}
_GS_GATE = {t: c + (_GS_TRIG,) for t, c in _GS_GATE0.items()}
if GSPLIT_T and "rd_gemv" in globals().get("_RD_SRC", "") and "_rd_ext" in globals():
    pass
RRD_P = {int(a): int(b) for a, b in (kv.split(":") for kv in _os.environ.get("DL_RRDP", "").replace("+", ",").split(",") if kv)}
RRD_O = {int(t): (0, 0, int(p_), int(o_)) for t, p_, o_ in (kv.split(":") for kv in _os.environ.get("DL_RRDO", "1:1:272+8:1:272").replace("+", ",").split(",") if kv)}
KP_ON = _os.environ.get("EWG_KP", "0") == "1"
if KP_ON and "rd_gemv" in globals().get("_RD_SRC", "") and "_rd_ext" in globals():
    assert not GSPLIT_T, "DL_KP: the EP epilogue is permuted for the NORMF pooler; DL_GSPLIT's gate also uses EP"
    _RD_SRC = _src_patch(_RD_SRC, [(
        "          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + row] =\n"
        "              __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(vv[c])) * ((c >> 1) ? ew1 : ew0));",
        "          const int kb_ = row & 127, bq_ = kb_ >> 4, iq_ = kb_ & 3;  // DL_KP: EWG_KP record position of column row\n"
        "          reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)tok * N + (row - kb_ + 16 * (4 * (bq_ & 1) + ((kb_ & 15) >> 2))\n"
        "              + 2 * (bq_ >> 1) + (iq_ & 1) + 8 * (iq_ >> 1))] =\n"
        "              __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(vv[c])) * ((c >> 1) ? ew1 : ew0));")], "DL_KP rd EP")
if "rd_gemv" in globals().get("_RD_SRC", "") and "_rd_ext" in globals():
    _RD_SRC = _src_patch(_RD_SRC, [(
        "        for (int l = 0; l < NL; ++l) w[s][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);\n    }\n"
        "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n",
        "        for (int l = 0; l < NL; ++l) w[s][l] = rd_ldw(wq + (size_t)s * sstride + l * 32);\n    }\n"
        "    if constexpr ((O & 256) != 0) {   // decw3: consume the weight loads in a shared store before the wait (pins them)\n"
        "      uint32_t pin_ = 0;\n#pragma unroll\n      for (int s = 0; s < ST; ++s)\n#pragma unroll\n"
        "        for (int l = 0; l < NL; ++l) pin_ ^= (uint32_t)(w[s][l].x ^ w[s][l].y ^ w[s][l].z ^ w[s][l].w);\n"
        "      asm volatile(\"st.volatile.shared.u32 [%0], %1;\" :: \"r\"(rd_smem(part) + 16u * (uint32_t)threadIdx.x), \"r\"(pin_) : \"memory\");\n"
        "    }\n"
        "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n")], "DL_RRDO pin")
    _rdg_a = _RD_SRC.index("__global__ void __launch_bounds__(WR * WK * 32) rd_gemv(")
    _rdg_b = _RD_SRC.index("static int rd_launch_t(", _rdg_a)
    _RD_SRC = (_RD_SRC[:_rdg_a].replace("RDD uint4 rd_ldx(const void* p) {",
               "RDD uint4 rd_ldx_c(const void* p) {\n  uint4 v;\n  asm volatile(\"ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"l\"(p) : \"memory\");\n  return v;\n}\n"
               "RDD uint4 rd_ldx(const void* p) {", 1)
               + _RD_SRC[_rdg_a:_rdg_b].replace("rd_ldx(", "((O & 256) ? rd_ldx_c : rd_ldx)(") + _RD_SRC[_rdg_b:])
    RD_CFGS_HILO = RD_CFGS_HILO + [_cfg7(RRD_CFG[t] + (0, 0, 1, 272)) for t in (1, 8) if t in RRD_CFG]
NF_SITES = set(_os.environ.get("DL_NF", "router:16,router:32,qkv_gate:128,o:128,router:128").replace("+", ",").split(",")) - {""}
NF_SITES |= {"o:" + t for t in _os.environ.get("DL_OLT", "16+32").replace("+", ",").split(",") if t}
_NF_FAMILIES = {
    "rr": lambda w: nf_prepare_candidates(w, nf_ROUTER_CONFIGS),
    "rt": lambda w: nf_rt_prepare_routertail_candidates(w),
    "rw": lambda w: nf_rw_prepare_routerwide_candidates(w),
    "sm": lambda w: nf_tt_v12_smtrace1_prepare_smtrace(w),
    "qb": lambda w: nf_tt_v14_qkv_prepare_qkvbig(w),
    "ol": lambda w: nf_prepare_olayer(w),
    "o32": lambda w: nf_b2o_prepare_olayer_candidates(w, [(32, 128, 8, 1, 1, 1)]),
    "dd": lambda w: nf_dd_prepare_decodediet(w),
    "mw": lambda w: nf_dd_decodediet_tt_mw_prepare_m32w(
        w, configs={(32, "unpooler"): nf_dd_decodediet_tt_mw_CONFIGS[32, "unpooler"]}),
}
_NF_RUN = {
    "router:1": ("rr", lambda x, n, st: nf_run_candidate(x, st, -1) if x.shape[0] == 1 and n == 256 else None),
    "router:8": ("rt", lambda x, n, st: nf_rt_run_routertail_candidate(x, st) if n == 256 else None),
    "router:16": ("rt", lambda x, n, st: nf_rt_run_routertail_candidate(x, st) if n == 256 else None),
    "router:32": ("rt", lambda x, n, st: nf_rt_run_routertail_candidate(x, st) if n == 256 else None),
    "router:128": ("rw", lambda x, n, st: nf_rw_run_routerwide_candidate(x, st, 128) if x.shape[0] == 128 and n == 256 else None),
    "router:256": ("rw", lambda x, n, st: nf_rw_run_routerwide_candidate(x, st, 256) if x.shape[0] == 256 and n == 256 else None),
    "unpooler:1": ("sm", lambda x, n, st: nf_tt_v12_smtrace1_run_smtrace(x, "unpooler", n, st)),
    "unpooler:8": ("sm", lambda x, n, st: nf_tt_v12_smtrace1_run_smtrace(x, "unpooler", n, st)),
    "qkv_gate:128": ("qb", lambda x, n, st: nf_tt_v14_qkv_run_qkvbig(x, "qkv_gate", n, st)),
    "o:128": ("ol", lambda x, n, st: nf_run_olayer(x, "o", n, st)),
    "o:32": ("ol", lambda x, n, st: nf_run_olayer_candidate(x, st, _OLC[32]) if x.shape[0] == 32 and n == 8192 else None),
    "o:16": ("ol", lambda x, n, st: nf_run_olayer_candidate(x, st, _OLC[16]) if x.shape[0] == 16 and n == 8192 else None),
    "o:8": ("ol", lambda x, n, st: nf_run_olayer_candidate(x, st, 0) if x.shape[0] == 8 and n == 8192 else None),
    "pooler:16": ("dd", lambda x, n, st: nf_dd_run_decodediet(x, "pooler", n, st)),
    "unpooler:16": ("dd", lambda x, n, st: nf_dd_run_decodediet(x, "unpooler", n, st)),
    "unpooler:32": ("mw", lambda x, n, st: nf_dd_decodediet_tt_mw_run_m32w(x, "unpooler", n, st)),
}
RWP = int(_os.environ.get("DL_RWP", "2"))
RWPB = RWP and _os.environ.get("DL_RWPB", "0") == "1"
if RWP and "nf_rw_SOURCES" in globals():
    _rws = nf_rw_SOURCES[128]
    _rwp_reps = [
        ("    for(int i=0;i<ST && i<128/S;i++) load(i);",
         "    for(int i=0;i<ST && i<128/S;i++) {  // decw5 RWP: constant weights before the wait\n"
         "      const uint32_t b=bars+i*8, d=base+i*SB;\n"
         "      rwdl_128_expect(b,SB);\n"
         "      rwdl_128_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);\n"
         "    }\n"
         + ("    for(int i=ST;i<128/S;i++) asm volatile(\"cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\" "
            ":: \"l\"(&tw), \"r\"(0), \"r\"(((row/NR)*128+kb+i)*NR*2) : \"memory\");\n" if RWP == 2 else "") +
         "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
         "    for(int i=0;i<ST && i<128/S;i++) rwdl_128_tma(base+i*SB+2*WB,&tx,(kb+i)*64,tok,bars+i*8);"),
        ("cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};\n"
         "  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}",
         "cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};\n"
         "  attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;\n"
         "  if(S>1){cfg.attrs=attr;cfg.numAttrs=2;}else{cfg.attrs=attr+1;cfg.numAttrs=1;}"),
        ("static bool configured=false;", "bool configured=false;"),
    ]
    for _a, _b in _rwp_reps:
        assert _rws.count(_a) == 1, ("DL_RWP anchor", _a[:40])
        _rws = _rws.replace(_a, _b)
    assert "PIPE&2" in _rws
    nf_rw_SOURCES[128] = _rws
def _nfl(x, state, name, n):
    key = f"{name}:{x.shape[0]}"
    if key not in NF_SITES or key not in _NF_RUN or not state.get("nf"):
        return None
    fam, run = _NF_RUN[key]
    st = state["nf"].get(fam)
    y = run(x.contiguous(), n, st) if st is not None else None
    return y
_NF_LOG, _NF_LOG_SEEN = _os.environ.get("DL_NF_LOG", "0") == "1", set()
def _nf_prepare(weights):
    fams = sorted({_NF_RUN[k][0] for k in NF_SITES if k in _NF_RUN})
    if not fams or "nf_rt_run_routertail_candidate" not in globals():
        pass
    import concurrent.futures as _cf
    w = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler")}
    w["router"] = weights["router"].float().contiguous()
    def one(f):
        try:
            return f, _NF_FAMILIES[f](w)
        except Exception as e:
            print(f"proj_nf {f} disabled: {type(e).__name__}: {e}", flush=True)
            return f, None
    with _cf.ThreadPoolExecutor(len(fams)) as ex:
        out = dict(ex.map(one, fams))
    torch.cuda.synchronize()
    return out
RQ_SITES = {k for k in _os.environ.get("DL_RQ", "unpooler:128").replace("+", ",").split(",") if k}
M128_SITES = {k for k in _os.environ.get("DL_M128", "unpooler:128+unpooler:32").replace("+", ",").split(",") if k} if "m128_start" in globals() else set()
_RQ_PICKS = {**(CWRQ_PICKS if "CWRQ_PICKS" in globals() else {}), "unpooler:128": (_os.environ.get("DL_RQU", "s4s5hz"), 2),
             "qkv_gate:256": ("n256s5hz", 7), "unpooler:256": ("n256s5hz", 2)}
_RQ_PICKS = {k: v for k, v in _RQ_PICKS.items() if k in RQ_SITES}
for _k, _ks in (kv.split("=") for kv in _os.environ.get("DL_RQKS", "").split(",") if kv):
    pass
# decw7d DL_M8: proj-board FIX8 (+ round-6 K16R / CPW at 128) picks at the unpooler m128 sites; 0 = base W3 (FIX7)
if _os.environ.get("DL_M8", "1") == "1":
    M128_PICKS_W3 = {**M128_PICKS_W3,
        "unpooler:128": ((128, 5, 1, 0, 0, 0, 35 | 16384 | M128_FIX8 | M128_K16 | M128_K16R | M128_CPW), 2),
        "unpooler:32": ((32, 6, 1, 0, 0, 0, 35 | 16384 | M128_FIX8), 2)}
if "rq:32" in _GP:  # decw10d gp: T=32 unpooler rq stages / split-K
    _st, _ks = (int(t) for t in _GP["rq:32"].split("."))
    M128_PICKS_W3 = {**M128_PICKS_W3, "unpooler:32": ((32, _st) + M128_PICKS_W3["unpooler:32"][0][2:], _ks)}
_M128_PK = {k: v for k, v in {"1": M128_PICKS_E2, "w3": globals().get("M128_PICKS_W3", {})}.get(_os.environ.get("DL_M128E2", "w3"), M128_PICKS).items()
            if k in M128_SITES} if M128_SITES else {}
RQ_TRIG = _os.environ.get("DL_RQT", "1") == "1"
if RQ_TRIG and (RQ_SITES or M128_SITES) and "_cw_RQCU" in globals():
    _RQT_AT = "rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n"
    assert _cw_RQCU.count(_RQT_AT) == 1, "DL_RQT: rq kernel entry not found"
    _cw_RQCU = _cw_RQCU.replace(_RQT_AT, _RQT_AT + '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n')
RQ_PDL = _os.environ.get("DL_RQP", "1") == "1"
if RQ_PDL and (RQ_SITES or M128_SITES) and "_cw_RQCU" in globals():
    _a = "  __syncthreads();\n  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;\n"
    assert _cw_RQCU.count(_a) == 1, "DL_RQP: rq anchor moved"
    _cw_RQCU = _cw_RQCU.replace(_a, _a.replace("  const unsigned", '  if (!EARLY && warp != 8) asm volatile("griddepcontrol.wait;" ::: "memory");\n  const unsigned', 1))
    _a = "  static bool once = false;\n  if (!once) {\n"
    assert _cw_RQCU.count(_a) == 1, "DL_RQP: rq once anchor moved"
    _cw_RQCU = _cw_RQCU.replace(_a, "  bool once = false;\n  if (!once) {\n")
    _a = "  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;\n"
    assert _cw_RQCU.count(_a) == 1, "DL_RQP: rq EARLY anchor moved"
    _cw_RQCU = _cw_RQCU.replace(_a, _a + '  if (EARLY) asm volatile("griddepcontrol.wait;" ::: "memory");\n')
    _a = "  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3(384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);\n"
    assert _cw_RQCU.count(_a) == 1, "DL_RQP: rq launch anchor moved"
    _cw_RQCU = _cw_RQCU.replace(_a, "  { cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(p.NB * ((FL & 16) ? 2 : 1), KS); lc.blockDim = dim3(384);\n"
        "    lc.dynamicSmemBytes = C::SMEM; lc.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute la[1];\n"
        "    la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; la[0].val.programmaticStreamSerializationAllowed = 1;\n"
        "    lc.attrs = la; cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;\n"
        "    cudaStreamIsCapturing(lc.stream, &cs); lc.numAttrs = cs == cudaStreamCaptureStatusActive ? 1 : 0;  // PDL in graphs only\n"
        "    const cudaError_t le = cudaLaunchKernelEx(&lc, k, p, tx, to); if (le != cudaSuccess) return (int)le; }\n")
OL_PDL = _os.environ.get("DL_OLP", "1") == "1"
_OL_LW = (
    "  auto loadw=[&](int i) {\n    int s=i%ST;\n"
    '    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");\n'
    "    if constexpr(PACK==1) {\n      const uint8_t* src=w+((long)nt*IT+i)*AB;\n"
    '      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n'
    "    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);\n"
    "    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);\n  };\n"
    "  auto loadx=[&](int i) { ol_tma(base+(i%ST)*SB+AB,&tx,mt*T,i*(BK/64),full+(i%ST)*8,px); };\n")
if OL_PDL and "nf_OLAYER_CUDA" in globals():
    _a = "  if(tid==((PIPE&2)?CT:0)) {\n    #pragma unroll\n    for(int s=0;s<ST;s++) {"
    assert nf_OLAYER_CUDA.count(_a) == 1, "DL_OLP: ol anchor moved"
    nf_OLAYER_CUDA = nf_OLAYER_CUDA.replace(_a, _OL_LW + _a, 1)
    _a = "    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) load(i);\n  }\n  __syncthreads();\n"
    assert nf_OLAYER_CUDA.count(_a) == 1, "DL_OLP: ol prologue anchor moved"
    nf_OLAYER_CUDA = nf_OLAYER_CUDA.replace(_a, "    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) loadw(i);\n"
        '    asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) loadx(i);\n  }\n  __syncthreads();\n"
        '  asm volatile("griddepcontrol.wait;" ::: "memory");\n')
    _a = "  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;\n"
    assert nf_OLAYER_CUDA.count(_a) == 1, "DL_OLP: ol entry anchor moved"
    nf_OLAYER_CUDA = nf_OLAYER_CUDA.replace(_a, '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n' + _a)
    _a = "  static bool configured=false;\n  if(!configured) {\n    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;\n"
    assert nf_OLAYER_CUDA.count(_a) == 1, "DL_OLP: ol configured anchor moved"
    nf_OLAYER_CUDA = nf_OLAYER_CUDA.replace(_a, "  bool configured=false;\n  if(!configured) {\n    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;\n")
    _a = "  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);\n  return int(cudaGetLastError());\n"
    assert nf_OLAYER_CUDA.count(_a) == 1, "DL_OLP: ol launch anchor moved"
    nf_OLAYER_CUDA = nf_OLAYER_CUDA.replace(_a,
        "  cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;\n"
        "  cudaLaunchAttribute la[1];la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;la[0].val.programmaticStreamSerializationAllowed=1;lc.attrs=la;cudaStreamCaptureStatus cs=cudaStreamCaptureStatusNone;cudaStreamIsCapturing(lc.stream,&cs);lc.numAttrs=cs==cudaStreamCaptureStatusActive?1:0;\n"
        "  {int le=int(cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m));return le?1000+le:0;}\n")
if _os.environ.get("DL_QBT", "1") == "1" and "nf_tt_v14_qkv_QKVBIG_CUDA" in globals():
    _a = "  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;\n"
    assert nf_tt_v14_qkv_QKVBIG_CUDA.count(_a) == 1, "DL_QBT: qb anchor moved"
    nf_tt_v14_qkv_QKVBIG_CUDA = nf_tt_v14_qkv_QKVBIG_CUDA.replace(_a, '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n' + _a)
if _os.environ.get("DL_RQW", "0") == "1" and RQ_SITES and "_cw_RQCU" in globals():
    pass
RQ_DET = _os.environ.get("DL_RQD", "1") == "1" and any(ks > 2 for _, ks in [*_RQ_PICKS.values(), *_M128_PK.values()])
if RQ_DET and "_cw_RQCU" in globals():
    if _M128_PK and "_m128_src" in globals():
        def _m128_src(vs):
            global _cw_RQCU
if int(_os.environ.get("DL_RQSLEEP", "0")) and RQ_SITES and "_cw_RQCU" in globals():
    pass
_CWRQ_T = cwrq_start(_RQ_PICKS) if RQ_SITES and "cwrq_start" in globals() else None
_M128_T = m128_start(_M128_PK) if _M128_PK else None
def _m128_det(st):
    for p in (st or {}).get("shapes", {}).values():
        pass
    return st
def _rql(x, state, name):
    if f"{name}:{x.shape[0]}" in M128_SITES and state.get("m128") is not None:
        st = state["m128"]
        p = st["shapes"].get(f"{name}:{x.shape[0]}")
        y = m128_linear(x, name, state["dense"][name].shape[0], st)
        if y is not None:
            return y
    if f"{name}:{x.shape[0]}" not in RQ_SITES or state.get("cwrq") is None:
        return None
def _proj(x, state, name, n=None):
    if n is None and (y := _rql(x, state, name)) is not None:
        return y
    if (y := _nfl(x, state, name, n if n is not None else state["dense"][name].shape[0])) is not None:
        return y
    if n is None and (pk := state.get("rd", {}).get(f"{name}:{x.shape[0]}")) is not None and \
            (y := rd_linear(x.contiguous(), pk)) is not None:
        return y
    if n is None and (y := _sfl(x, state, name)) is not None:
        pass
    if n is None and f"{name}:{x.shape[0]}" in PLT_SITES and \
            (y := plt_linear(x.contiguous(), name, state["dense"][name].shape[0], state.get("plt"))) is not None:
        return y
    if USE_LIB_PROJ:
        return proj_linear(x.contiguous(), state["pk"][name], n)
def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)
def _norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm
def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate
def _marlin_bank(weights):
    pass
import triton
import triton.language as tl
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    _post_expert_norm_weighted_sum_kernel,
)
@triton.jit
def _rmsnorm_pdl_z_kernel(x_ptr, w_ptr, o_ptr, ss_ptr, ctr_ptr, eps, H: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    w = tl.load(w_ptr + offs).to(tl.float32)
    zo = tl.arange(0, 512)
    tl.store(ctr_ptr + zo, tl.zeros([512], dtype=tl.int32), mask=zo < 258)
    tl.store(ss_ptr + zo, tl.zeros([512], dtype=tl.float32), mask=zo < 32)
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * H + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(o_ptr + row * H + offs, (x * r * w).to(o_ptr.dtype.element_ty))
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
USE_LIB_PROJ = True
USE_LIB_EXPERT = True
USE_CUDA_MOE = True
CM_MAX_T = 1 << 30
@triton.jit
def _pre_moe_cm(x_ptr, w_ptr, o_ptr, eps, T, ids_ptr, tok_ptr, cnt_ptr, pos_ptr, M8, sum_ptr, post_eps, pre_eps,
                H: tl.constexpr, NL: tl.constexpr, BLOCK: tl.constexpr, LIN: tl.constexpr = False, HS: tl.constexpr = 8192,
                XS: tl.constexpr = 0, TRIG: tl.constexpr = False, SLEEP: tl.constexpr = 0, PW: tl.constexpr = 0,
                KP: tl.constexpr = False):
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    if PW == 2:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    if SLEEP > 0:
        for _i in range(4):
            _z = tl.inline_asm_elementwise("nanosleep.u32 $1;\n mov.u32 $0, 0;", "=r,r", [tl.full((1,), SLEEP, tl.int32)],
                                           dtype=tl.int32, is_pure=False, pack=1)
            pid = pid + tl.sum(_z, 0)
    if pid < T:
        hc = tl.arange(0, H)
        if KP:
            kb = hc % 128
            bq, iq = kb // 16, kb % 4
            hd = hc - kb + 16 * (4 * (bq % 2) + (kb % 16) // 4) + 2 * (bq // 2) + (iq % 2) + 8 * (iq // 2)
        else:
            hd = hc
        if LIN:
            ra, r1 = _lin_scalars(sum_ptr, pid, post_eps, pre_eps, HS)
            xu = tl.load(x_ptr + pid * H + hc).to(tl.float32)
            xv = tl.load(x_ptr + (T + pid) * H + hc).to(tl.float32)
            x = (r1 * (xu + ra * xv)).to(tl.bfloat16).to(tl.float32)
        elif XS:
            x = tl.load(x_ptr + pid * XS + hc).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(x_ptr + pid * H + hc).to(tl.float32)
        w = tl.load(w_ptr + hc).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(o_ptr + pid * H + hd, (x * r * w).to(o_ptr.dtype.element_ty))
    else:
        if PW == 1:
            tl.extra.cuda.gdc_wait()
        e = pid - T
        ro = tl.arange(0, BLOCK)
        valid = ro < M8
        ids = tl.load(ids_ptr + ro, mask=valid, other=-1)
        hit = valid & (ids == e)
        p = tl.cumsum(hit.to(tl.int32), 0) - 1
        tl.store(tok_ptr + e * T + p, ro // 8, mask=hit)
        tl.store(pos_ptr + ro, e * T + p, mask=hit)
        if e == 0:
            tl.store(pos_ptr + ro, -1, mask=valid & (ids < 0))
        tl.store(cnt_ptr + e, tl.sum(hit.to(tl.int32), 0))
BZM = _os.environ.get("DL_BZM", "0") == "1"
CM_PICK = [(1, ("t", 792, 8, 1), ("t", 792, 8, 1)), (1 << 30, ("s", 0), ("s", 0))]
import os as _os
import json as _json
_CM_ENV = _json.loads(_os.environ.get("DL_CM", "{}"))
_EXP_MODE = _os.environ.get("DL_EXP", "glue")
EW_CFG = _json.loads(_os.environ.get("DL_EW", "[1048576, 64, 3]"))
def _cm_cfg(T):
    if str(T) in _CM_ENV:
        pass
    return next((c1, c2) for b, c1, c2 in CM_PICK if T <= b)
WXT_T = {int(t) for t in _os.environ.get("DL_WXT", "32").split(",") if t}
WXT_PDL = _os.environ.get("DL_WXTP", "1") == "1"
WXT_PRE = _os.environ.get("DL_WXTPRE", "0") == "1"
@triton.jit
def _wxt_kernel(w_ptr, x_ptr, o_ptr, M, N, K, BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, PDL: tl.constexpr,
                PRE: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    wp = w_ptr + rn[:, None] * K + rk[None, :]
    xp = x_ptr + rm[None, :] * K + rk[:, None]
    k0 = 0
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        if PRE:
            a0 = tl.load(wp)
            a1 = tl.load(wp + BK)
        tl.extra.cuda.gdc_wait()
        if PRE:
            acc = tl.dot(a0, tl.load(xp, mask=rm[None, :] < M, other=0.0), acc)
            acc = tl.dot(a1, tl.load(xp + BK, mask=rm[None, :] < M, other=0.0), acc)
            k0 = 2 * BK
    for k in range(k0, K, BK):
        a = tl.load(wp + k)
        b = tl.load(xp + k, mask=rm[None, :] < M, other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(o_ptr + rm[None, :] * N + rn[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)
def _wxt(x, w):
    M, K = x.shape
    N = w.shape[0]
    o = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _wxt_kernel[(N // 64,)](w, x.contiguous(), o, M, N, K, BN=64, BM=32, BK=128, PDL=WXT_PDL, PRE=WXT_PRE, num_warps=4, num_stages=6,
                            launch_pdl=WXT_PDL)
    return o
_RSN = (1.0 / D_EXPERT, RMS_EPS)
NORMF_T = {int(t) for t in _os.environ.get("DL_NORMF", ("8+" if _NF8 else "") + "16+32").replace("+", ",").split(",") if t}
NFZB = _os.environ.get("DL_NFZB", "1") == "1"
@triton.jit
def _moe_lists(ids_ptr, tok_ptr, cnt_ptr, pos_ptr, M8, T, BLOCK: tl.constexpr, PW: tl.constexpr = False):
    if PW:
        tl.extra.cuda.gdc_wait()
    e = tl.program_id(0)
    ro = tl.arange(0, BLOCK)
    valid = ro < M8
    ids = tl.load(ids_ptr + ro, mask=valid, other=-1)
    hit = valid & (ids == e)
    p = tl.cumsum(hit.to(tl.int32), 0) - 1
    tl.store(tok_ptr + e * T + p, ro // 8, mask=hit)
    tl.store(pos_ptr + ro, e * T + p, mask=hit)
    if e == 0:
        tl.store(pos_ptr + ro, -1, mask=valid & (ids < 0))
    tl.store(cnt_ptr + e, tl.sum(hit.to(tl.int32), 0))
def _moe_lists_launch(local_ids, T):
    dev = local_ids.device
    tok = torch.empty((LOCAL_EXPERTS, T), dtype=torch.int32, device=dev)
    cnt = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    pos = torch.empty((T * TOP_K,), dtype=torch.int32, device=dev)
    _moe_lists[(LOCAL_EXPERTS,)](local_ids, tok, cnt, pos, T * TOP_K, T, BLOCK=triton.next_power_of_2(T * TOP_K), num_warps=4,
                                      PW=RPDL, launch_pdl=RPDL)
    return tok, cnt, pos
PMT = _os.environ.get("DL_PMT", "1") == "1"
RCP = _os.environ.get("DL_RCP", "1") == "1"
PMP_T = {int(t) for t in _os.environ.get("DL_PMP", "8").replace("+", ",").split(",") if t}
PM_SLEEP = int(_os.environ.get("DL_PMSLEEP", "0"))
if _os.environ.get("EWG_RP", "0") == "1" and "_EWG_CUDA" in globals() and _os.environ.get("DL_RPW0", "1") == "1":
    _PW0_AT = r'  if (!(EWG_TRIG && gated)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");' + "\n  ewg_body<NB, V, 0>("
    assert _EWG_CUDA.count(_PW0_AT) == 1, "EWG_RP pw0 wait: anchor moved"
    _EWG_CUDA = _EWG_CUDA.replace(_PW0_AT, r'  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");' + "\n" + _PW0_AT)
G1PW_T = {int(t) for t in _os.environ.get("DL_G1PW", "").replace("+", ",").split(",") if t}
G1PW_FOLD = _os.environ.get("DL_G1PWF", "1") == "1"
G1PW_X = _os.environ.get("DL_G1PWX", "0") == "1"
if G1PW_T and "_EWG_CUDA" in globals() and _os.environ.get("DL_G1PWK", "1") == "1":
    pass
if _os.environ.get("EWG_POST_LD", "0") == "1" and "_EWG_CUDA" in globals():
    _L3_AT = '  FPTR(0)\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n  FPTR(1)\n  uint4 yv[8];'
    assert _EWG_CUDA.count(_L3_AT) == 1, "ewg_post_l3 trigger: anchor moved"
    _EWG_CUDA = _EWG_CUDA.replace(_L3_AT, _L3_AT.replace("  FPTR(0)\n", "  FPTR(0)\n#if EWGPOSTLD\n  asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n#endif\n", 1))
def _pre_moe_launch(x, local_ids, cm, T, lin=None, bz=None, lists=None):
    dev = x.device
    H = D_EXPERT
    if lists is not None:
        pass
    else:
        tok = torch.empty((LOCAL_EXPERTS, T), dtype=torch.int32, device=dev)
        cnt = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
        pos = torch.empty((T * TOP_K,), dtype=torch.int32, device=dev)
    xn = torch.empty((T, x.shape[1]), dtype=torch.bfloat16, device=x.device)
    sums, pe1, pr1 = lin if lin is not None else (cnt, 0.0, 0.0)
    pw = 1 if RCP and lin is None and T >= ROUTER_CAT_T else 0
    if not pw and T in PMP_T and lin is None:
        pw = 2
    _pre_moe_cm[(T + (0 if lists is not None else LOCAL_EXPERTS),)](x, cm["pre_w"], xn, RMS_EPS, T, local_ids, tok, cnt, pos, T * TOP_K, sums, pe1, pr1,
                                      H=H, NL=LOCAL_EXPERTS, BLOCK=triton.next_power_of_2(T * TOP_K), LIN=lin is not None,
                                      XS=x.stride(0) if x.dtype == torch.float32 or x.stride(0) != H else 0, TRIG=PMT,
                                      SLEEP=PM_SLEEP, PW=pw, KP=KP_ON, num_warps=8, launch_pdl=bool(pw))
    return xn, tok, cnt, pos
EWG8 = _os.environ.get("DL_EWG8", "1") == "1"
if EWG8 and "_EWG_S8_ALL" in globals():
    _EWG_S8_MAX = _EWG_S8_ALL
if EWG8 and "_ewg_ext" in globals() and _os.environ.get("DL_EWG0_LAZY", "1") == "1":
    _ewg_ext_lib = _ewg_ext
    class _EwgLazy:
        __slots__ = ("_a", "_m")
        def __init__(self, a):
            pass
        def __getattr__(self, n):
            pass
    def _ewg_ext(s8=None, rsn=None):
        return _EwgLazy((s8, rsn)) if s8 is None and rsn is None else _ewg_ext_lib(s8, rsn)
def _ewg_bigx():
    return _ewg_ext_lib(1, None, _BIGO)
EWG_TCAP_ORACLE = {int(k): int(v) for k, v in (kv.split(":") for kv in _os.environ.get("DL_TCAP", "").replace("+", ",").split(",") if kv)}
_EWS1_LO, _EWS1_HI = (int(v) for v in (_os.environ.get("DL_EWS1", "") or "1:0").split(":"))
assert _EWS1_HI <= 16, "DL_EWS1: mode 1 GEMM1 only up to 16 tokens"
SWB_CFG = {}
for _kv in (_os.environ.get("SWB_CFG", "8:2.4.1/0.4.1.1+16:2.2.1/2.4.1.1+32:0.4.0/2.4.0.1") or "").split("+"):
    if _kv:
        _t, _, _v = _kv.partition(":")
        _a, _, _b = _v.partition("/")
        SWB_CFG[int(_t)] = tuple(int(x) for x in _a.split(".")) + tuple(int(x) for x in _b.split("."))
        assert len(SWB_CFG[int(_t)]) == 7, "SWB_CFG: T:m1.nb1.pw1/m2.nb2.pw2.pd2"
SWB_PDLC = {int(t) for t in (_os.environ.get("SWB_PDLC", "") or "").split("+") if t}
SWB_FU = {int(t) for t in (_os.environ.get("SWB_FU", "") or "").split("+") if t}
def _ewg_tiles(T):
    t = (T * TOP_K + 63) // 64 + LOCAL_EXPERTS
    return min(t, EWG_TCAP_ORACLE[T]) if T in EWG_TCAP_ORACLE else t
def _experts_cm(x, local_ids, local_w, cm, T, raw=False, lin=None, pre=None, rsn=None, bz=None, lists=None):
    dev = x.device
    I, H = cm["I"], x.shape[1]
    xn, tok, cnt, pos = pre if pre is not None else _pre_moe_launch(x, local_ids, cm, T, lin, bz=bz, lists=lists)
    inter = torch.empty((LOCAL_EXPERTS * T, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((LOCAL_EXPERTS * T, H), dtype=torch.bfloat16, device=dev)
    c1, c2 = _cm_cfg(T)
    gemms = ((xn, "A13", "S13", "gs13", inter, I, H, True, c1), (inter, "A2", "S2", "gs2", y, H, I, False, c2))
    prs_split = False
    pdl_c = bool(_EWG_PDL) and (not globals().get("_EWG_WA") or (
        _EWG_PDL_MIN <= T <= _EWG_PDL_MAX and not (_EWG_W1_MIN <= T <= max(_EWG_W1, _EWG_W1_2)) and not T <= _EWG_SMALL))
    if T in SWB_PDLC and _EWG_PDL and globals().get("_EWG_WA"):
        pass
    if T in SWB_FU and gemms and c1[0] == "s" and c2[0] == "s" and rsn is None and "_EWG_WA" in globals() and _EWG_WA:
        pass
    for (xin, A, S, gs, o, N, K, g, c) in gemms:
        if c[0] == "t":
            pass
        elif c[0] == "w":
            pass
        elif c[0] == "s":
            nr = 2 * N if g else N
            mode = 2 if _EWG_W1_MIN <= T <= _EWG_W1 else 1 if T <= _EWG_SMALL else 0
            if not g:
                mode = 2 if _EWG_W1_MIN <= T <= max(_EWG_W1, _EWG_W1_2) else mode
            ctl = (cm["ewg_ctl_pdl"] if globals().get("_EWG_WA") else cm["ewg_ctl"]) if pdl_c else _EWG_NOCTL
            m1 = 2 if _EWG_W1_MIN <= T <= _EWG_W1 else 1 if T <= _EWG_SMALL else 0
            need = I // (32 if m1 == 2 and not (_EWS1_LO <= T <= _EWS1_HI) else 64)
            sw = SWB_CFG.get(T)
            nbo, pwo, pdo = None, None, None
            if sw is not None:
                m1o, nb1, pw1, m2o, nb2, pw2, pd2 = sw
                need = I // (32 if m1o == 2 else 64)
                if g:
                    mode, nbo, pwo = m1o, nb1, pw1
                else:
                    mode, nbo, pwo, pdo = m2o, nb2, pw2, pd2
            s8 = 1 if EWG8 and "WSg813" in cm else None
            wkey = ("WSg8" if s8 else "WSg" if globals().get("_EWG_PACK") else "Wg") + A[1:]
            if globals().get("_EWG_TMA"):
                pass
            else:
                wmap = (_EWG_NOMAP,) if "_EWG_NOMAP" in globals() else ()
            if globals().get("_EWG_PW_MIN_T"):
                (_ewg_ext_lib(s8, None, _BIGO) if _BIGO and T >= 128 else
                 _ewg_ext(s8, rsn=_RSN if rsn is not None and (g or _RSNG2) else None)).ewg_launch_pw(xin, tok, cnt, cm[wkey], cm["Sg" + S[1:]], cm[gs], o, T, N, nr, g,
                                           nbo or c[1] or _EWG_NB, _ewg_tiles(T), ctl, need, mode,
                                           (_EWG_PDL2 if pdo is None else pdo) if not pdl_c else 0, *wmap,
                                           int(T < _EWG_PW_MIN_T) if pwo is None else pwo)
    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    if prs_split:
        pass
    elif GLUE2 and _FP_MAX and T <= _FP_MAX and (rsn is None or NFZB) and H == 4096:
        _ewg_ext(1 if EWG8 and "WSg813" in cm else None).ewg_post_gdc(y, cm["norm_w32"], pos, local_w, out, POST_NORM_EPS,
                                                                      _DL_PL if _DL_PL and T >= _DL_PL_MIN and _EWG_FP_CPT == 8 else _EWG_FP_CPT)
    return out
@triton.jit
def _route_rows(lg_ptr, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, row0, M,
                BM: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr, LOCAL: tl.constexpr, MULT, EPS,
                LD: tl.constexpr = 0):
    rows = row0 + tl.arange(0, BM)
    cols = tl.arange(0, N)
    r_ok = rows < M
    if LD:
        lp = lg_ptr + rows[:, None] * (LD if LD > 0 else -LD) + cols[None, :]
        lg = tl.load(lp, mask=r_ok[:, None], other=0.0).to(tl.float32)
        if LD > 0:
            lg += tl.load(lp + N, mask=r_ok[:, None], other=0.0).to(tl.float32)
    else:
        lg = tl.load(lg_ptr + rows[:, None] * N + cols[None, :], mask=r_ok[:, None], other=0.0, cache_modifier=".cg")
    _route_core(lg, rows, r_ok, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, BM, N, TOPK, LOCAL, MULT, EPS)
@triton.jit
def _route_core(lg, rows, r_ok, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr,
                BM: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr, LOCAL: tl.constexpr, MULT, EPS):
    cols = tl.arange(0, N)
    score = tl.sigmoid(lg * MULT)
    biased = score + tl.load(bias_ptr + cols)[None, :]
    start = tl.load(start_ptr)
    kk = tl.arange(0, TOPK)
    ids = tl.zeros((BM, TOPK), dtype=tl.int32)
    wts = tl.zeros((BM, TOPK), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(biased, axis=1)
        hit = cols[None, :] == idx[:, None]
        sc = tl.sum(tl.where(hit, score, 0.0), axis=1)
        ids = tl.where(kk[None, :] == k, idx[:, None].to(tl.int32), ids)
        wts = tl.where(kk[None, :] == k, sc[:, None], wts)
        biased = tl.where(hit, float("-inf"), biased)
    wts = wts / (tl.sum(wts, axis=1)[:, None] + EPS)
    loc = (ids - start + N) % N
    off = rows[:, None] * TOPK + kk[None, :]
    msk = r_ok[:, None]
    tl.store(ids_ptr + off, ids, mask=msk)
    tl.store(lid_ptr + off, tl.where(loc < LOCAL, loc, -1), mask=msk)
    tl.store(w_ptr + off, wts, mask=msk)
@triton.jit
def _route_kernel(lg_ptr, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, M, MULT, EPS,
                  N: tl.constexpr, BM: tl.constexpr, TOPK: tl.constexpr, LOCAL: tl.constexpr, LD: tl.constexpr = 0,
                  TRIG: tl.constexpr = False, PW: tl.constexpr = False):
    if TRIG or PW:
        tl.extra.cuda.gdc_launch_dependents()
    if PW:
        tl.extra.cuda.gdc_wait()
    _route_rows(lg_ptr, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, tl.program_id(0) * BM, M,
                BM, N, TOPK, LOCAL, MULT, EPS, LD)
RLM = _os.environ.get("DL_RLM", "0") == "1"
RBZ = _os.environ.get("DL_RBZ", "1") == "1"
@triton.jit
def _route_bz_kernel(lg_ptr, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, M, MULT, EPS, s_ptr, a_ptr, ns_ptr, sz_ptr,
                     N: tl.constexpr, BM: tl.constexpr, TOPK: tl.constexpr, LOCAL: tl.constexpr, BW: tl.constexpr,
                     HS: tl.constexpr, PW: tl.constexpr = False):
    if PW:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    nr = (M + BM - 1) // BM
    if pid < nr:
        _route_rows(lg_ptr, bias_ptr, start_ptr, ids_ptr, lid_ptr, w_ptr, pid * BM, M,
                    BM, N, TOPK, LOCAL, MULT, EPS, 0)
    else:
        row = pid - nr
        offs = tl.arange(0, HS)
        m = offs >= BW
        nz = tl.load(a_ptr + offs, mask=m, other=0.0) * tl.load(s_ptr + row * HS + offs, mask=m, other=0.0)
        tl.store(ns_ptr + row * HS + offs, nz, mask=m)
        tl.store(sz_ptr + row, tl.sum(nz * nz, axis=0))
def _router_logits(x, state):
    pass
def _router_pack(router):
    pr = pack_router(router)
    return pr
RCATP = _os.environ.get('DL_RCATP', '1') == '1'  # decw10a rcat: T=256 route as a PDL dependent of the nvjet pooler
def _route_cat(y, M, state, local_start, hi_only=False, mult=None):
    dev = y.device
    ids = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    lid = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    w = torch.empty((M, TOP_K), dtype=torch.float32, device=dev)
    bm = ROUTE_BM_BIG
    _route_kernel[(triton.cdiv(M, bm),)](y[:, D_EXPERT:], state["router_bias"], local_start, ids, lid, w, M,
                                        ROUTER_MULT if mult is None else mult, ROUTE_EPS, N=N_EXPERTS, BM=bm, TOPK=TOP_K,
                                        LOCAL=LOCAL_EXPERTS, LD=-y.stride(0) if hi_only else y.stride(0), TRIG=RCP,
                                        num_warps=4, PW=RCATP, launch_pdl=RCATP)
    return ids, lid, w
def _route(x, state, local_start, lin=None, lists=False, bz=None, lg=None):
    M, K = x.shape
    dev = x.device
    ids = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    lid = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    w = torch.empty((M, TOP_K), dtype=torch.float32, device=dev)
    pr = state["pr"]
    if lg is not None:
        pass
    elif PROBE & 32 and lin is None and "ctk_half" in state and M in CTK_REF:
        pass
    elif lin is None and (lg_nf := _nfl(x, state, "router", N_EXPERTS)) is not None:
        logits = lg_nf
    elif lin is None and M in state.get("rrd", {}):
        logits = rd_linear(x.contiguous(), state["rrd"][M])
    elif USE_LIB_PROJ and PRZ_MODE == "c" and M in PRZ_CFG and "conc" in pr and x.shape[0] == M:
        pass
    else:
        logits = router_linear(x, pr, concurrent=PRZ_MODE == "c") if USE_LIB_PROJ and M < ROUTER_MM_T \
            else _router_logits(x, state)
    bm = ROUTE_BM_BIG if M > 32 else 4
    if bz is not None:
        st_, al_ = bz
        ns_ = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
        sz_ = torch.empty((M,), dtype=torch.float32, device=dev)
        _route_bz_kernel[(triton.cdiv(M, bm) + M,)](logits, state["router_bias"], local_start, ids, lid, w, M,
                                                   ROUTER_MULT, ROUTE_EPS, st_, al_, ns_, sz_, N=N_EXPERTS, BM=bm,
                                                   TOPK=TOP_K, LOCAL=LOCAL_EXPERTS, BW=UNPOOL_SLICE, HS=HIDDEN,
                                                   num_warps=4, PW=RPDL, launch_pdl=RPDL)
        return ids, lid, w, (ns_, sz_)
    _route_kernel[(triton.cdiv(M, bm),)](logits, state["router_bias"], local_start, ids, lid, w, M,
                                        ROUTER_MULT, ROUTE_EPS, N=N_EXPERTS, BM=bm, TOPK=TOP_K,
                                        LOCAL=LOCAL_EXPERTS, num_warps=4, PW=RPDL, launch_pdl=RPDL)
    return ids, lid, w
@triton.jit
def _lin_scalars(sum_ptr, t, post_eps, pre_eps, HS: tl.constexpr):
    s0 = tl.load(sum_ptr + 4 * t)
    s1 = tl.load(sum_ptr + 4 * t + 1)
    s2 = tl.load(sum_ptr + 4 * t + 2)
    s3 = tl.load(sum_ptr + 4 * t + 3)
    ra = tl.rsqrt(s0 / HS + post_eps)
    r1 = tl.rsqrt((s1 + 2.0 * ra * s2 + ra * ra * s3) / HS + pre_eps)
    return ra, r1
PG_MAX_T = int(_os.environ.get("DL_PG", "8"))
PG_O = tuple(_json.loads(_os.environ.get("DL_PGO", "[4, 16, 1]")))
PG_U = tuple(_json.loads(_os.environ.get("DL_PGU", "[1, 8, 4]")))
PG_O_MAX_T = int(_os.environ.get("DL_PGOT", "16"))
PG_O16 = tuple(_json.loads(_os.environ.get("DL_PGO16", "[4, 16, 1]")))
PG_FUSE_T = int(_os.environ.get("DL_PGF", "0"))
PG_FUSE_O_T = int(_os.environ.get("DL_PGFO", str(PG_FUSE_T)))
PG_UF = tuple(_json.loads(_os.environ.get("DL_PGUF", "[1, 8, 4]")))
ROUTER_FIRST = _os.environ.get("DL_RF", "1") == "1"
PRZ_MODE = _os.environ.get("DL_PRZ", "c")
RPX_T = {int(t) for t in _os.environ.get("DL_RPX", "").split(",") if t}
PRZ_CFG = {int(a): int(b) for a, b in (kv.split(":") for kv in _os.environ.get("DL_PRZC", "").split(",") if kv)}
USE_BS1 = _os.environ.get("DL_BS1", "1") == "1"
BS1_NORM = _os.environ.get("DL_BS1N", "0") == "1"
LIN_T = int(_os.environ.get("DL_LIN", "0"))
EL1_MAX_T = int(_os.environ.get("DL_EL1", "0"))
PROBE = int(_os.environ.get("DL_PROBE", "0"))
CTK_REF = {int(k): int(v) for k, v in (kv.split(":") for kv in _os.environ.get("DL_CTKR", "1:16,8:64,16:128,32:128").split(",") if kv)}
ROUTE_BM_BIG = int(_os.environ.get("DL_RBM", "4"))
P64_T = {int(t) for t in _os.environ.get("DL_P64_T", "16+32").replace("+", ",").split(",") if t}
RB_U_MAX = int(_os.environ.get("DL_RBU", "32"))
_GP_RB = {int(k[3:]): dict(zip(("S", "NW", "CL", "LD"), (int(t) for t in v.split(".")))) for k, v in _GP.items() if k.startswith("rb:")}
RB_O_MAX = int(_os.environ.get("DL_RBO", "16"))
ERT_MAX_T = int(_os.environ.get("DL_ERT", "0"))
ERT_EARLY = int(_os.environ.get("DL_ERTE", "1"))
SIDE_PRIO = int(_os.environ.get("DL_SPRIO", "0"))
ROUTER_MM_T = int(_os.environ.get("DL_RMM", str(1 << 30)))
ROUTER_CAT_T = int(_os.environ.get("DL_RCAT", "256"))
GLUE2 = True
GLUE_EARLY = int(_os.environ.get("DL_GE", "1"))
@triton.jit
def _boundary_kernel(br_ptr, s_ptr, out_ptr, ns_ptr, postw_ptr, prew_ptr, a_ptr, b_ptr, post_eps, pre_eps,
                     BW: tl.constexpr, H: tl.constexpr, INSCALE: tl.constexpr, PDL: tl.constexpr, sc_ptr=None,
                     SC: tl.constexpr = False, EARLY: tl.constexpr = 0, TL: tl.constexpr = False):
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    nb = offs < BW
    al = tl.load(a_ptr + offs)
    be = tl.load(b_ptr + offs)
    prw = tl.load(prew_ptr + offs).to(tl.float32)
    if INSCALE:
        pw = tl.load(postw_ptr + offs, mask=nb, other=0.0).to(tl.float32)
    if EARLY:
        st = tl.load(s_ptr + row * H + offs)
    if PDL:
        if not TL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    br = tl.load(br_ptr + row * BW + offs, mask=nb, other=0.0).to(tl.float32)
    if not EARLY:
        st = tl.load(s_ptr + row * H + offs)
    if TL:
        tl.extra.cuda.gdc_launch_dependents()
    if INSCALE:
        pin = (br * pw).to(tl.bfloat16).to(tl.float32)
    else:
        pin = br
    prstd = tl.rsqrt(tl.sum(pin * pin, axis=0) / H + post_eps)
    normed = (pin * prstd).to(tl.bfloat16).to(tl.float32)
    ns = al * st + be * normed
    tl.store(ns_ptr + row * H + offs, ns)
    rr = tl.rsqrt(tl.sum(ns * ns, axis=0) / H + pre_eps)
    tl.store(out_ptr + row * H + offs, (ns * rr * prw).to(tl.bfloat16))
    if SC:
        tl.store(sc_ptr + row * 2, prstd)
        tl.store(sc_ptr + row * 2 + 1, rr)
@triton.jit
def _boundary_zs(br_ptr, s_ptr, out_ptr, ns_ptr, postw_ptr, prew_ptr, a_ptr, b_ptr, post_eps, pre_eps,
                     BW: tl.constexpr, H: tl.constexpr, INSCALE: tl.constexpr, PDL: tl.constexpr, sc_ptr=None,
                     SC: tl.constexpr = False, EARLY: tl.constexpr = 0, zs_ptr=None, ORC: tl.constexpr = 0, NSL: tl.constexpr = 1):
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    nb = offs < BW
    if NSL > 1:
        j = tl.program_id(1)
        sl = (offs >= j * (H // NSL)) & (offs < (j + 1) * (H // NSL))
    else:
        sl = offs >= 0
    al = tl.load(a_ptr + offs)
    be = tl.load(b_ptr + offs)
    prw = tl.load(prew_ptr + offs, mask=sl, other=0.0).to(tl.float32)
    if INSCALE:
        pw = tl.load(postw_ptr + offs, mask=nb, other=0.0).to(tl.float32)
    if EARLY:
        st = tl.load(s_ptr + row * H + offs)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
        if NSL > 1:
            if j == 0:
                tl.store(zs_ptr + row, 0.0)
        else:
            tl.store(zs_ptr + row, 0.0)
    if ORC == 1:
        return
    br = tl.load(br_ptr + row * BW + offs, mask=nb, other=0.0).to(tl.float32)
    if not EARLY:
        st = tl.load(s_ptr + row * H + offs)
    if ORC == 2:
        tl.store(ns_ptr + row * H + offs, al * st + be * br)
        tl.store(out_ptr + row * H + offs, (st * prw).to(tl.bfloat16))
        return
    if INSCALE:
        pin = (br * pw).to(tl.bfloat16).to(tl.float32)
    else:
        pin = br
    prstd = tl.rsqrt(tl.sum(pin * pin, axis=0) / H + post_eps)
    normed = (pin * prstd).to(tl.bfloat16).to(tl.float32)
    ns = al * st + be * normed
    tl.store(ns_ptr + row * H + offs, ns, mask=sl)
    rr = tl.rsqrt(tl.sum(ns * ns, axis=0) / H + pre_eps)
    tl.store(out_ptr + row * H + offs, (ns * rr * prw).to(tl.bfloat16), mask=sl)
    if SC:
        tl.store(sc_ptr + row * 2, prstd)
        tl.store(sc_ptr + row * 2 + 1, rr)
@triton.jit
def _boundary_pf(br_ptr, s_ptr, out_ptr, ns_ptr, postw_ptr, prew_ptr, a_ptr, b_ptr, post_eps, pre_eps, T,
                 BW: tl.constexpr, H: tl.constexpr, INSCALE: tl.constexpr):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    offs = tl.arange(0, H)
    nb = offs < BW
    al = tl.load(a_ptr + offs)
    be = tl.load(b_ptr + offs)
    prw = tl.load(prew_ptr + offs).to(tl.float32)
    if INSCALE:
        pw = tl.load(postw_ptr + offs, mask=nb, other=0.0).to(tl.float32)
    st = tl.load(s_ptr + pid * H + offs, mask=(offs < H) & (pid < T), other=0.0)
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    br = tl.load(br_ptr + pid * BW + offs, mask=nb & (pid < T), other=0.0).to(tl.float32)
    for row in range(pid, T, G):
        nr = row + G
        st_n = tl.load(s_ptr + nr * H + offs, mask=(offs < H) & (nr < T), other=0.0)
        br_n = tl.load(br_ptr + nr * BW + offs, mask=nb & (nr < T), other=0.0).to(tl.float32)
        if INSCALE:
            pin = (br * pw).to(tl.bfloat16).to(tl.float32)
        else:
            pin = br
        prstd = tl.rsqrt(tl.sum(pin * pin, axis=0) / H + post_eps)
        normed = (pin * prstd).to(tl.bfloat16).to(tl.float32)
        ns = al * st + be * normed
        tl.store(ns_ptr + row * H + offs, ns)
        rr = tl.rsqrt(tl.sum(ns * ns, axis=0) / H + pre_eps)
        tl.store(out_ptr + row * H + offs, (ns * rr * prw).to(tl.bfloat16))
        st = st_n
        br = br_n
BPF_T = int(_os.environ.get("DL_BPF", "256"))
BPF_G = int(_os.environ.get("DL_BPFG", "132"))
BPF_W = int(_os.environ.get("DL_BPFW", "16"))
BSPLIT_T = int(_os.environ.get("DL_BSPLIT", "8"))
BSPLIT_W = int(_os.environ.get("DL_BSPW", "8"))
SFT_T = int(_os.environ.get("DL_SFT", "0"))
PGUE_T = int(_os.environ.get("DL_PGUE", "0"))
@triton.jit
def _bnd_tail_kernel(br_ptr, s_ptr, ns_ptr, sz_ptr, out_ptr, postw_ptr, prew_ptr, a_ptr, b_ptr, post_eps, pre_eps,
                     BW: tl.constexpr, H: tl.constexpr, zs_ptr=None, ZS: tl.constexpr = False):
    row = tl.program_id(0)
    ob = tl.arange(0, BW)
    oz = tl.arange(0, H)
    mz = oz >= BW
    al = tl.load(a_ptr + ob)
    be = tl.load(b_ptr + ob)
    pw = tl.load(postw_ptr + ob).to(tl.float32)
    prb = tl.load(prew_ptr + ob).to(tl.float32)
    st = tl.load(s_ptr + row * H + ob)
    prz = tl.load(prew_ptr + oz, mask=mz, other=0.0).to(tl.float32)
    nz = tl.load(ns_ptr + row * H + oz, mask=mz, other=0.0)
    sz = tl.load(sz_ptr + row)
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    br = tl.load(br_ptr + row * BW + ob).to(tl.float32)
    pin = (br * pw).to(tl.bfloat16).to(tl.float32)
    prstd = tl.rsqrt(tl.sum(pin * pin, axis=0) / H + post_eps)
    normed = (pin * prstd).to(tl.bfloat16).to(tl.float32)
    nb = al * st + be * normed
    tl.store(ns_ptr + row * H + ob, nb)
    rr = tl.rsqrt((sz + tl.sum(nb * nb, axis=0)) / H + pre_eps)
    tl.store(out_ptr + row * H + ob, (nb * rr * prb).to(tl.bfloat16))
    tl.store(out_ptr + row * H + oz, (nz * rr * prz).to(tl.bfloat16), mask=mz)
    if ZS:  # nf8: re-zero the pooler EP sums of squares (every reader, eb GEMM1, completed: tail waits on the chain)
        if row == 0:
            zo = tl.arange(0, 64)
            tl.store(zs_ptr + zo, tl.zeros([64], dtype=tl.float32))
def _bnd_tail(branch, stream, params, zero, zs=None):
    pw, prw, al, be, pe, pre = params
    ns, sz = zero
    T = branch.shape[0]
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=branch.device)
    _bnd_tail_kernel[(T,)](branch, stream, ns, sz, out, pw, prw, al, be, pe, pre, BW=UNPOOL_SLICE, H=HIDDEN, zs_ptr=zs, ZS=zs is not None,
                           num_warps=BSPLIT_W, launch_pdl=True)
    return out, ns
BCL = {int(a): int(b) for a, b in (kv.split(":") for kv in _os.environ.get("DL_BCL", "8:16,16:16,32:16").split(",") if kv)}
BCL_FFN = _os.environ.get("DL_BCLF", "0") == "1"
B32O = int(_os.environ.get("DL_B32O", "0"))
B32S = int(_os.environ.get("DL_B32S", "2"))
B32W = int(_os.environ.get("DL_B32W", "8"))
BNDC = {}
for _kv in _os.environ.get("DL_BNDC", "a8c16+a16+a32+f16").replace(",", "+").split("+"):
    if _kv:
        _m = __import__("re").fullmatch(r"([af])(\d+)(?:c(\d+))?(g?)", _kv)
        assert _m, f"DL_BNDC: bad item {_kv!r}"
        assert not (_m.group(4) and _m.group(1) == "f"), "DL_BNDC: g (one-exchange algebra) is post-attention only"
        BNDC[(_m.group(1), int(_m.group(2)))] = (int(_m.group(3) or 8), 2 if _m.group(4) else (1 if _m.group(1) == "f" else 0))
BNDC_SRC = r"""#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace okcbnd4 {
constexpr int H = 8192, PER = 8;
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void ld8f(const float* p, float (&v)[PER]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void cvt8(uint4 u, float (&v)[PER]) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(b[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
__device__ __forceinline__ void push(float* slot, float v, uint64_t* mb, int peer) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa(slot)), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(sa(mb)), "r"(peer));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(ra), "f"(v), "r"(rb) : "memory");
}
__device__ __forceinline__ void push4(float* slot, float4 v, uint64_t* mb, int peer) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa(slot)), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(sa(mb)), "r"(peer));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
__device__ __forceinline__ void mbwait(uint64_t* mb) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.b32 %0, 1, 0, p;\n\t}"
                 : "=r"(ok) : "r"(sa(mb)) : "memory");
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int CL, int MODE>
__global__ void __launch_bounds__(H / (CL * PER)) bnd4_k(const __nv_bfloat16* br, const float* s_in, const float* al_p,
    const float* be_p, const __nv_bfloat16* pw_p, const __nv_bfloat16* prw_p, float* ns_out, __nv_bfloat16* out, float* zs,
    float post_eps, float pre_eps) {
  constexpr int NT = H / (CL * PER), NW = NT / 32, NS = CL * NW, NX = MODE == 2 ? 4 : 1;
  static_assert(NT % 32 == 0, "bnd4: threads");
  __shared__ alignas(16) float slot0[NS * NX];
  __shared__ alignas(16) float slot1[NS];
  __shared__ alignas(8) uint64_t mb[2];
  const int rank = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = (rank * NT + tid) * PER;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&mb[0])) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&mb[1])) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&mb[0])), "r"(NS * NX * 4) : "memory");
    if (MODE != 2) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&mb[1])), "r"(NS * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float al[PER], be[PER], prw[PER], pw[PER], s[PER], b[PER];
  ld8f(al_p + c0, al);
  ld8f(be_p + c0, be);
  cvt8(*reinterpret_cast<const uint4*>(prw_p + c0), prw);
  if (MODE == 1) cvt8(*reinterpret_cast<const uint4*>(pw_p + c0), pw);
  ld8f(s_in + (size_t)row * H + c0, s);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (MODE == 1 && zs != nullptr && rank == 0 && tid == 0) zs[row] = 0.f;
  {
    const uint4 u = __ldcg(reinterpret_cast<const uint4*>(br + (size_t)row * H + c0));
    cvt8(u, b);
  }
  if (MODE == 1) {
#pragma unroll
    for (int i = 0; i < PER; ++i) b[i] = bfr(__fmul_rn(b[i], pw[i]));
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (MODE == 2) {
    float r[PER], m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      r[i] = __fmul_rn(al[i], s[i]);
      const float sb = __fmul_rn(be[i], b[i]);
      m0 = __fmaf_rn(b[i], b[i], m0); m1 = __fmaf_rn(r[i], r[i], m1); m2 = __fmaf_rn(r[i], sb, m2); m3 = __fmaf_rn(sb, sb, m3);
    }
    m0 = wsum(m0); m1 = wsum(m1); m2 = wsum(m2); m3 = wsum(m3);
    if (lane < CL) push4(&slot0[(rank * NW + warp) * 4], make_float4(m0, m1, m2, m3), &mb[0], lane);
    mbwait(&mb[0]);
    float M0 = 0.f, M1 = 0.f, M2 = 0.f, M3 = 0.f;
#pragma unroll
    for (int i = 0; i < NS; ++i) {
      const float4 v = reinterpret_cast<const float4*>(slot0)[i];
      M0 += v.x; M1 += v.y; M2 += v.z; M3 += v.w;
    }
    const float prstd = rsq(M0 * (1.f / H) + post_eps);
    const float pre_sum = __fmaf_rn(prstd, __fmaf_rn(prstd, M3, 2.f * M2), M1);
    const float rr = rsq(fmaxf(pre_sum, 0.f) * (1.f / H) + pre_eps);
    float ns[PER];
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < PER; ++i) ns[i] = __fmaf_rn(be[i], bfr(__fmul_rn(b[i], prstd)), r[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ob[i] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(ns[2 * i], rr), prw[2 * i]), __fmul_rn(__fmul_rn(ns[2 * i + 1], rr), prw[2 * i + 1]));
    float4* np = reinterpret_cast<float4*>(ns_out + (size_t)row * H + c0);
    np[0] = make_float4(ns[0], ns[1], ns[2], ns[3]);
    np[1] = make_float4(ns[4], ns[5], ns[6], ns[7]);
    *reinterpret_cast<uint4*>(out + (size_t)row * H + c0) = o;
    return;
  }
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) q = __fmaf_rn(b[i], b[i], q);
  q = wsum(q);
  if (lane < CL) push(&slot0[rank * NW + warp], q, &mb[0], lane);
  mbwait(&mb[0]);
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < NS / 4; ++i) {
    const float4 v = reinterpret_cast<const float4*>(slot0)[i];
    tot += v.x; tot += v.y; tot += v.z; tot += v.w;
  }
  const float prstd = rsq(tot * (1.f / H) + post_eps);
  float ns[PER];
  q = 0.f;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    ns[i] = __fmaf_rn(al[i], s[i], __fmul_rn(be[i], bfr(__fmul_rn(b[i], prstd))));
    q = __fmaf_rn(ns[i], ns[i], q);
  }
  float4* np = reinterpret_cast<float4*>(ns_out + (size_t)row * H + c0);
  np[0] = make_float4(ns[0], ns[1], ns[2], ns[3]);
  np[1] = make_float4(ns[4], ns[5], ns[6], ns[7]);
  q = wsum(q);
  if (lane < CL) push(&slot1[rank * NW + warp], q, &mb[1], lane);
  mbwait(&mb[1]);
  tot = 0.f;
#pragma unroll
  for (int i = 0; i < NS / 4; ++i) {
    const float4 v = reinterpret_cast<const float4*>(slot1)[i];
    tot += v.x; tot += v.y; tot += v.z; tot += v.w;
  }
  const float rr = rsq(tot * (1.f / H) + pre_eps);
  uint4 o;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ob[i] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(ns[2 * i], rr), prw[2 * i]), __fmul_rn(__fmul_rn(ns[2 * i + 1], rr), prw[2 * i + 1]));
  *reinterpret_cast<uint4*>(out + (size_t)row * H + c0) = o;
}
template <int CL, int MODE>
int launch(int T, cudaStream_t st, const void* br, const void* s, const void* al, const void* be, const void* pw, const void* prw,
           void* ns, void* out, void* zs, float pe, float pre) {
  auto k = bnd4_k<CL, MODE>;
  if (CL > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL, T, 1); cfg.blockDim = dim3(H / (CL * PER), 1, 1); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 2;
  return (int)cudaLaunchKernelEx(&cfg, k, (const __nv_bfloat16*)br, (const float*)s, (const float*)al, (const float*)be,
                                 (const __nv_bfloat16*)pw, (const __nv_bfloat16*)prw, (float*)ns, (__nv_bfloat16*)out, (float*)zs, pe, pre);
}
}  // namespace okcbnd4
int bnd4_launch(int64_t cl, int64_t mode, int64_t T, int64_t br, int64_t s, int64_t al, int64_t be, int64_t pw, int64_t prw,
                int64_t ns, int64_t out, int64_t zs, double pe, double pre, int64_t stream) {
  using namespace okcbnd4;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define BND4_CASE(C, M) if (cl == C && mode == M) return launch<C, M>((int)T, st, (const void*)br, (const void*)s, (const void*)al, \
    (const void*)be, (const void*)pw, (const void*)prw, (void*)ns, (void*)out, (void*)zs, (float)pe, (float)pre);
  @@BND4CASES@@
#undef BND4_CASE
  return -1;
}"""
_BNDC_MOD = None
def _bndc_ext():
    global _BNDC_MOD
    if _BNDC_MOD is None:
        cases = " ".join(f"BND4_CASE({c}, {m})" for c, m in sorted(set(BNDC.values())))
        src = BNDC_SRC.replace("@@BND4CASES@@", cases)
        _BNDC_MOD = _coh_ce.load_inline(
            "okc_bndc4_" + __import__("hashlib").sha1(src.encode()).hexdigest()[:10],
            cpp_sources="#include <stdint.h>\nint bnd4_launch(int64_t cl, int64_t mode, int64_t T, int64_t br, int64_t s, int64_t al, "
                        "int64_t be, int64_t pw, int64_t prw, int64_t ns, int64_t out, int64_t zs, double pe, double pre, int64_t stream);",
            cuda_sources=src, functions=["bnd4_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _BNDC_MOD
if BNDC:
    _bndc_ext()
def _bndc(branch, stream, params, inscale, zs, cl, mode):
    pw, prw, al, be, pe, pre = params
    T = branch.shape[0]
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=branch.device)
    ns = torch.empty((T, HIDDEN), dtype=torch.float32, device=branch.device)
    err = _bndc_ext().bnd4_launch(cl, mode, T, branch.data_ptr(), stream.data_ptr(), al.data_ptr(), be.data_ptr(),
                                  pw.data_ptr() if inscale else 0, prw.data_ptr(), ns.data_ptr(), out.data_ptr(),
                                  zs.data_ptr() if zs is not None else 0, pe, pre, torch.cuda.current_stream().cuda_stream)
    assert err == 0, f"DL_BNDC launch failed: {err}"
    return out, ns
def _boundary(branch, stream, params, inscale, sc=None, zs=None):
    pw, prw, al, be, pe, pre = params
    T, BW = branch.shape
    if (BNDC and BW == HIDDEN and sc is None and GLUE_EARLY and (_bk := BNDC.get(("f" if inscale else "a", T)))
            and branch.is_contiguous() and stream.is_contiguous() and stream.dtype == torch.float32
            and al.dtype == torch.float32 and be.dtype == torch.float32 and prw.dtype == torch.bfloat16
            and (not inscale or pw.dtype == torch.bfloat16)):
        return _bndc(branch, stream, params, inscale, zs, *_bk)
    if zs is not None:
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=branch.device)
        ns = torch.empty((T, HIDDEN), dtype=torch.float32, device=branch.device)
        _boundary_zs[(T, B32S)](branch, stream, out, ns, pw if inscale else prw, prw, al, be, pe, pre,
                           BW=BW, H=HIDDEN, INSCALE=inscale, PDL=True, EARLY=GLUE_EARLY, zs_ptr=zs, num_warps=B32W,
                           launch_pdl=True, ORC=B32O, NSL=B32S)
        return out, ns
    if T in BCL and BW == HIDDEN and sc is None and stream.is_contiguous() and (BCL_FFN or not inscale):
        pass
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=branch.device)
    ns = torch.empty((T, HIDDEN), dtype=torch.float32, device=branch.device)
    if T >= BPF_T and sc is None:
        _boundary_pf[(min(T, BPF_G),)](branch, stream, out, ns, pw if inscale else prw, prw, al, be, pe, pre, T,
                                       BW=BW, H=HIDDEN, INSCALE=inscale, num_warps=BPF_W, launch_pdl=True)
        return out, ns
    _boundary_kernel[(T,)](branch, stream, out, ns, pw if inscale else prw, prw, al, be, pe, pre,
                           BW=BW, H=HIDDEN, INSCALE=inscale, PDL=True, sc_ptr=sc, SC=sc is not None, EARLY=GLUE_EARLY, num_warps=8,
                           launch_pdl=True, **({"TL": True} if RWPB and T == 128 and not inscale else {}))
    return out, ns
def _ew_prepare(weights):
    pass
def _cm_prepare(weights):
    if not expert_tiny_supported(weights["w13_sf"], weights["w2_sf"]):
        pass
    st = expert_tiny_prepare(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"], weights["w2_sf"],
                             weights["w2_gs"], weights["post_expert_norm"])
    st["cuda_ok"] = True
    picks = [c for p in CM_PICK for c in p[1:]] + [c for v in _CM_ENV.values() for c in v]
    if _EXP_MODE == "nvfp4_ws" or any(c[0] == "w" for c in picks):
        pass
    if any(c[0] == "s" for c in picks):
        expert_wgs_prepare(st, weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"])
    if any(c[0] == "g" for c in picks):
        pass
    return st
_VJM = {int(t) for t in _os.environ.get("DL_VJM", "").replace("+", ",").split(",") if t}
if "_vjm_PDL" in globals():
    pass
def _vjm_layer_state(weights):
    pass
def prepare(weights):
    _prebuild() if "_prebuild" in globals() else None
    import concurrent.futures as _cf
    _nf_ex = _cf.ThreadPoolExecutor(1)
    _nf_fut = _nf_ex.submit(_nf_prepare, weights)
    device = weights["qkv_gate"].device
    router = weights["router"]
    if "router_hilo" in globals():
        hi, lo = router_hilo(router)
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "sf": None if _sf is None or not SF_SITES else {
            n: sf_pack(w, g12=n in SF_G12) for n, w in (("qkv_gate", weights["qkv_gate"].contiguous()),
                                                         ("o", weights["o"].contiguous()),
                                                         ("unpooler", weights["unpooler"][:UNPOOL_SLICE].contiguous()),
                                                         ("pooler", weights["pooler"].contiguous()))
            if any(site.startswith(n + ":") for site in SF_SITES)},
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_hi": hi.contiguous(),
        "router_lo": lo.contiguous(),
        "router_hilo_t": torch.cat([hi, lo]).t().contiguous(),
        "router_cnt": torch.zeros(1 << 12, dtype=torch.int32, device=device),
        "router_cnt2": torch.zeros(1 << 8, dtype=torch.int32, device=device),
        "rl_cnt": torch.zeros(1, dtype=torch.int32, device=device),
        "router_bias": weights["router_bias"].float().contiguous(),
        "pk": {name: pack_bf16(weights[name]) for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "pr": _router_pack(router),
        **({"ctk_half": _router_pack(router[:128].contiguous()),
            "ctk_ref": {t: _router_pack(router[:r].contiguous()) for t, r in CTK_REF.items()}} if PROBE & 32 else {}),
        "pre_expert_w": (weights["pre_expert_norm"].float() + 1.0).to(torch.bfloat16).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": None if USE_LIB_EXPERT else _marlin_bank(weights),
        "em": expert_marlin_prepare(weights["w13"], weights["w13_sf"], weights["w13_gs"], weights["w2"],
                                    weights["w2_sf"], weights["w2_gs"], weights["post_expert_norm"])
        if USE_LIB_EXPERT else None,
        "cm": _cm_prepare(weights) if USE_CUDA_MOE else None,
        "vjm": _vjm_layer_state(weights) if _VJM else None,
        "el1": expert_layer1_prepare(weights) if EL1_MAX_T and "expert_layer1_prepare" in globals() else None,
        "ew": _ew_prepare(weights) if EW_CFG[0] < 1 << 20 else None,
        "side_stream": torch.cuda.Stream(device, priority=-SIDE_PRIO),
        "pool_router": torch.cat([weights["pooler"], hi, lo]).contiguous() if ROUTER_CAT_T < 1 << 20 else None,
        "pg": {"o": pdl_gemv_pack(weights["o"]), "unpool": pdl_gemv_pack(weights["unpooler"][:UNPOOL_SLICE])},
        "rb": {"o": rowblk_pack(weights["o"].contiguous(), 32) if RB_O_MAX else None,
               "unpool": rowblk_pack(weights["unpooler"].contiguous(), 64) if RB_U_MAX else None}
        if PG_MAX_T else None,
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
        "cwrq": cwrq_prepare(weights, picks=_RQ_PICKS, thread=_CWRQ_T) if _CWRQ_T is not None else None,
        "m128": _m128_det(m128_prepare(weights, picks=_M128_PK, thread=_M128_T)) if _M128_T is not None else None,
    }
    del freqs
    if state["cm"] is not None:
        state["cm"]["pre_w"] = state["pre_expert_w"]
        state["cm"]["norm_w32"] = state["post_expert_w"].float().contiguous()
    fb = state["ffn_boundary"]
    fb._ensure_cached_weights(torch.bfloat16)
    state["ffn_narrow"] = (fb._cc_post_weight, fb._cc_pre_weight, fb._cc_alpha, fb._cc_beta,
                           float(fb._post_norm.eps), float(fb._pre_norm.eps))
    ab = state["attn_boundary"]
    ab._ensure_cached_weights(torch.bfloat16)
    state["attn_params"] = (ab._cc_pre_weight, ab._cc_pre_weight, ab._cc_alpha, ab._cc_beta,
                            float(ab._post_norm.eps), float(ab._pre_norm.eps))
    f32 = lambda t: t.float().contiguous()
    pw, prw, al, be, pe, pre = state["ffn_narrow"]
    state["pg_epi_ffn"] = (f32(al), f32(be), f32(prw), f32(pw[:UNPOOL_SLICE]), pe, pre)
    _, prw, al, be, pe, pre = state["attn_params"]
    state["pg_epi_attn"] = (f32(al), f32(be), f32(prw), None, pe, pre)
    state["sft_ticket"] = torch.zeros(1, dtype=torch.int32, device=al.device)
    if FE1_T and "fe1_pack" in globals():
        state["fe1"] = fe1_pack(weights["o"].contiguous(), weights["router"].float().contiguous(), weights["pooler"].contiguous(),
                                 *state["pg_epi_attn"][:3])
    state["lin_sums"] = torch.zeros(4 * 8, dtype=torch.float32, device=al.device)
    assert not ab._post_norm.has_weight and not ab._post_norm_is_input_scale and fb._post_norm_is_input_scale
    assert ab._cc_alpha.numel() == HIDDEN and fb._cc_alpha.numel() == HIDDEN
    if RRD_T and "rd_pack" in globals():
        rpk = rd_pack(state["pr"]["w"], RRD_CFG[min(RRD_T)])
        state["rrd"] = {t: dict(rpk, cfg=RRD_CFG[t] + (RRD_O[t] if t in RRD_O else (0, 0, RRD_P[t]) if RRD_P.get(t, 1) > 1 else ())) for t in sorted(RRD_T)}
    state["nf"] = _nf_fut.result()
    _nf_ex.shutdown()
    if NORMF_T and "rd_launch_ep" in _RD_SRC and state["cm"] is not None and state["cm"].get("cuda_ok"):
        state["rsn_ss"] = torch.zeros(64, dtype=torch.float32, device=device)
        s8 = 1 if EWG8 and "WSg813" in state["cm"] else None
        _ewg_ext(s8, rsn=_RSN).ewg_set_rsn(state["rsn_ss"].data_ptr())
    if RD_SITES and "rd_pack" in globals():
        streams, state["rd"] = {}, {}
        for key in RD_SITES:
            name, cfg = key.split(":")[0], _RD_PICKS[key]
            geo = (name,) + cfg[1:5]
            if geo not in streams:
                streams[geo] = rd_pack(state["dense"][name], cfg)
            if streams[geo] is not None:
                state["rd"][key] = dict(streams[geo], cfg=_rdpo_cfg(cfg) if key in RDPO_SITES else _rdpt_cfg(cfg) if key in RDPT_SITES else cfg)
            if key in RD2_SITES and "rd2_pack" in globals():
                p2 = rd2_pack(state["dense"][name], _RD2_PICKS[key])
                print(f"[rd2] {key} {'on' if p2 is not None else 'fallback (list kernel)'}", flush=True)
                if p2 is not None:
                    if APDL and key.startswith("qkv_gate:") and (_PT8 or key != "qkv_gate:8"):
                        p2 = dict(p2, rd2=tuple(p2["rd2"])[:8] + (1,))
                        assert p2["rd2"] in RD2_CFGS, "APDL rd2 instance missing"
                    state["rd"][key] = p2
    if GSPLIT_T and "rd_pack" in globals():
        pass
    if RXP_T and "rd_units" in globals():
        pass
    if PLT_SITES and "plt_prepare" in globals():
        names = {site.split(":")[0] for site in PLT_SITES}
        state["plt"] = plt_prepare({k: state["dense"][k] for k in names},
                                   pins={k: v for k, v in PLT_PINS.items() if f"{k[1]}:{k[0]}" in PLT_SITES})
    if PLX_PINS and state.get("pool_router") is not None and "plt" in state:
        state["plx"] = _plx_prepare(state)
    torch.cuda.synchronize()
    return state
USE_LIB_ATTN = True
_VJA = {x for x in _os.environ.get("DL_VJA", "d1f+d16s+d16f+d32s+d32f+v1f+v16f+v32s+v32f").replace("+", ",").split(",") if x}
_VJA_PDL = _os.environ.get("DL_VJA_PDL", "1") == "1"
_VJA_NOPDL = {x for x in _os.environ.get("DL_VJA_NOPDL", "").replace("+", ",").split(",") if x}
_VJA_FL = _os.environ.get("DL_VJA_FL", "d=kv+v16f=kv+v32f=kv+v=vj" if _os.environ.get("DL_V32KV", "1") == "1" else "d=kv+v16f=kv+v=vj")  # decw9a v32kv
_VJA_FL_BY = ({kv.split("=")[0]: kv.split("=")[1] for kv in _VJA_FL.replace("+", ",").split(",")} if "=" in _VJA_FL
              else {"d": _VJA_FL, "v": _VJA_FL})
_VJA_FLAGS = {"": ("q0", ("-DOKC_QDIRECT=0",)), "kv": ("kvq0", ("-DOKC_QDIRECT=0", "-DOKC_PDLKV=1")),
              "vj": ("vj", ("-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1")),
              "vjkv": ("vjkv", ("-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_PDLKV=1")),
              "vjs": ("vjs", ("-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_PVOV=1", "-DOKC_SKEW=1")),
              "kve": ("kve", ("-DOKC_QDIRECT=0", "-DOKC_PDLKV=1", "-DOKC_PDLEARLY=1")),
              "vje": ("vje", ("-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_PDLEARLY=1")),
              "kvnr": ("kvnr", ("-DOKC_QDIRECT=0", "-DOKC_PDLKV=1", "-DOKC_XP_NORED=1")),
              "kvbr": ("kvbr", ())}
if "_vja_CUDA_SRC" in globals() and _os.environ.get("DL_GSPLIT", ""):
    pass
def _vja_br_build():
    pass
_VJA_MOD = {}
_VJA_OV = {c.split("/")[0]: {k: int(v) for k, v in (f.split("=") for f in c.split("/")[1:])}
           for c in _os.environ.get("DL_VJA_OV", "d32s/n_splits=12/nc=1").split(",") if c}
def _vja_fl(c):
    return _VJA_FL_BY.get(c, _VJA_FL_BY.get(c[:-1], _VJA_FL_BY.get(c[0], "")))
def _vja_ext(c=None):
    if c is None:
        for x in sorted(_VJA):
            _vja_ext(x)
        return None
    fl = _vja_fl(c)
    if fl not in _VJA_MOD:
        _VJA_MOD[fl] = _vja_br_build() if fl == "kvbr" else _vja__build(*_VJA_FLAGS[fl])
    return _VJA_MOD[fl]
def _vja_class(cfg):
    b = cfg["batch"]
    return ("d" if cfg["q_len"] == 1 else "v") + ("1" if b == 1 else "16" if b <= 16 else "32") + ("s" if cfg["window"] else "f")
def _attention(data, qkv, state):
    cfg = data["config"]
    if _VJA and "_vja__launch" in globals() and _vja_class(cfg) in _VJA and _vja__supported(cfg):
        vd = {"config": cfg, "qkv": qkv.view(cfg["batch"], cfg["q_len"], -1), "seq_lens": data["seq_lens"],
              "cache_loc": data["cache_loc"], "k_cache": data["k_cache"], "v_cache": data["v_cache"],
              "page_table": data["page_table"], "k_scale": data["k_scale"], "v_scale": data["v_scale"]}
        if _vja__fits(vd):
            ov = _VJA_OV.get(_vja_class(cfg))
            if ov:
                tuned = _vja__TUNED.get((cfg["batch"], cfg["q_len"], bool(cfg["window"]), cfg["num_kv_heads"] // 2)) or {}
                ov = dict(tuned, **ov)
            return _vja__launch(vd, _mod=_vja_ext(_vja_class(cfg)), pdl=_VJA_PDL and _vja_class(cfg) not in _VJA_NOPDL, **(ov or {})).reshape(cfg["tokens"], -1)
    if USE_LIB_ATTN:
        return gated_attention_decode(
            qkv.view(cfg["batch"], cfg["q_len"], -1), data["positions"], data["cache_loc"], data["seq_lens"],
            data["page_table"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
            cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"],
            cfg["rope_theta"], cfg["qk_scale_factor"], cfg["sm_scale"]).reshape(cfg["tokens"], -1)
PF_POOL_MB = float(_os.environ.get("DL_PFP", "0"))
PF_POOL_MAX_T = int(_os.environ.get("DL_PFP_T", "8"))
def _pool_prefetch(state, x_dev):
    pass
FE1_T = {int(t) for t in _os.environ.get("DL_FE1", "1").replace("+", ",").split(",") if t}
FE1_S = int(_os.environ.get("DL_FE1S", "6"))
FE1_D = int(_os.environ.get("DL_FE1D", "2"))
_FE1H = frozenset(f for f in _os.environ.get("DL_FE1H", "p").replace(",", "+").split("+") if f)
_FE1H_N = max([int(f[1:]) for f in _FE1H if f.startswith("h") and f[1:].isdigit()] or [-1])
if _FE1H and "FE1_SRC" in globals() and "_fe1_ext" in globals():
    _fh = [("  __shared__ __align__(8) unsigned long long bars[2 * NSLOT];  // full[NSLOT], empty[NSLOT]\n",
            "  __shared__ __align__(8) unsigned long long bars[2 * NSLOT];  // full[NSLOT], empty[NSLOT]\n  __shared__ int fe1h_go;\n"),
           ("    asm volatile(\"fence.mbarrier_init.release.cluster;\" ::: \"memory\");\n  }\n  __syncthreads();\n",
            "    fe1h_go = 0;\n    asm volatile(\"fence.mbarrier_init.release.cluster;\" ::: \"memory\");\n  }\n  __syncthreads();\n")]
    if "p" in _FE1H:
        _fh += [("  if (tid == 0) {\n#pragma unroll\n    for (int i = 0; i < NSLOT; ++i) {\n",
                 "  float fe1h_pv[3] = {0.f, 0.f, 0.f};  // DL_FE1H p: constants in flight before the bulk copies\n"
                 "  if (work && warp < NWARP) {\n#pragma unroll\n    for (int k = 0; k < 3; ++k) {\n"
                 "      const int i = tid + k * NWARP * 32;\n      if (i < 64 * (4 + m)) {\n"
                 "        const int r = i & 63, q = i >> 6, row = c * 64 + r;\n"
                 "        fe1h_pv[k] = q == 0 ? p.al[row] : q == 1 ? p.be[row] : q == 2 ? p.prw[row] : q == 3 ? (p.al2 ? p.al2[row] : 0.f)\n"
                 "                   : p.s[(size_t)(q - 4) * H + row];\n      }\n    }\n  }\n"
                 "  if (tid == 0) {\n#pragma unroll\n    for (int i = 0; i < NSLOT; ++i) {\n"),
                ("    for (int i = tid; i < 64 * (4 + m); i += NWARP * 32) {\n"
                 "      const int r = i & 63, q = i >> 6, row = c * 64 + r;\n"
                 "      pre[i] = q == 0 ? p.al[row] : q == 1 ? p.be[row] : q == 2 ? p.prw[row] : q == 3 ? (p.al2 ? p.al2[row] : 0.f)\n"
                 "             : p.s[(size_t)(q - 4) * H + row];\n    }\n",
                 "#pragma unroll\n    for (int k = 0; k < 3; ++k) { const int i = tid + k * NWARP * 32; if (i < 64 * (4 + m)) pre[i] = fe1h_pv[k]; }\n")]
    _FE1H_SRC = _src_patch(FE1_SRC, _fh, "DL_FE1H")
    _FE1H_MOD = None
    def _fe1_ext():
        global _FE1H_MOD
        if _FE1H_MOD is None:
            from torch.utils.cpp_extension import load_inline
            cpp = ("#include <stdint.h>\nint fe1_launch(int nslot, int pdl, int64_t stream, int64_t wst, int64_t esc, int64_t T, "
                   "int64_t oin, int64_t s, int64_t al, int64_t be, int64_t prw, double post_eps, double pre_eps, int64_t ns, "
                   "int64_t x, int64_t y, int64_t sll, int64_t xll, int64_t rll, int64_t zll, int64_t ep, int64_t bias, "
                   "int64_t start, int64_t ids, int64_t lid, int64_t wts, double mult, double reps, int64_t local, int64_t m, "
                   "int64_t dbg, int64_t al2, int64_t ns2, int64_t sz);")
            _FE1H_MOD = load_inline("okc_fe1_h_" + __import__("hashlib").sha1(_FE1H_SRC.encode()).hexdigest()[:10], cpp,
                                    cuda_sources=_FE1H_SRC, functions=["fe1_launch"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"],
                                    verbose=False)
        return _FE1H_MOD
def _fe1_try(o, data, state, tokens):
    if (tokens not in FE1_T or state.get("fe1") is None or PROBE or (ERT_MAX_T and tokens <= ERT_MAX_T)
            or (PF_POOL_MB > 0 and tokens <= PF_POOL_MAX_T)):
        return None
    _, _, _, _, pe, pre = state["attn_params"]
    al2 = state["pg_epi_ffn"][0] if tokens <= min(BSPLIT_T, SLICED_UNPOOL_MAX_TOKENS) and GLUE2 else None
    r = fe1_run(o.contiguous(), data["stream"].contiguous(), state["fe1"], state["router_bias"], data["local_start"], pe, pre,
                ROUTER_MULT, ROUTE_EPS, LOCAL_EXPERTS, nslot=FE1_S, pdl=True, al2=al2, depth=FE1_D)
    return (*r[:6], r[6] if al2 is not None else None)
def kernel_fn(data, state):
    out = _kernel_fn_body(data, state)
    return out
def _kernel_fn_body(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    ert = tokens <= ERT_MAX_T and tokens > PG_FUSE_O_T and not tokens >= ROUTER_CAT_T
    bzm = False
    gs = tokens in state.get("gs", {}) and not ert
    if gs:
        pass
    elif not ert or ERT_EARLY:
        qkv = _proj(data["attn_input"], state, "qkv_gate")
    pf_stream = _pool_prefetch(state, qkv.device) if PF_POOL_MB > 0 and tokens <= PF_POOL_MAX_T else None
    p64 = PROBE & 64 and tokens in P64_T
    if "pfw" in _SLX:
        _slx_pfw(data)
    o = _attention(data, qkv, state)
    fe1r = _fe1_try(o, data, state, tokens)
    if fe1r is not None:
        ffn_input, stream, expert_input, topk_ids, local_ids, local_w, bzero = fe1r
        lin, fused_b1, bsplit = False, False, bzero is not None
        main_stream = torch.cuda.current_stream()
    else:
        fused_b1 = tokens <= PG_FUSE_O_T
        lin = (tokens <= min(LIN_T, PG_MAX_T, CM_MAX_T) and not fused_b1 and tokens > PG_FUSE_T and _EXP_MODE == "glue"
               and state["cm"] is not None and state["cm"]["cuda_ok"])
        if lin:
            pass
        elif (attn_output := _nfl(o, state, "o", HIDDEN)) is not None:
            pass
        elif (attn_output := _sfl(o.contiguous(), state, "o", pdl=True)) is not None:
            pass
        elif fused_b1:
            pass
        elif 2 <= tokens <= RB_O_MAX and state["rb"]["o"] is not None and \
                (attn_output := rowblk_linear(o.contiguous(), state["rb"]["o"], pdl=True)) is not None:
            pass
        elif tokens <= PG_MAX_T:
            pass
        elif tokens <= PG_O_MAX_T:
            pass
        elif tokens in WXT_T and 17 <= tokens <= 32:
            attn_output = _wxt(o, state["dense"]["o"])
        else:
            attn_output = _proj(o, state, "o")
        split_router = tokens > ROUTER_FP32_MAX_TOKENS
        if fused_b1 or lin:
            pass
        elif PROBE & 1:
            pass
        elif GLUE2:
            ffn_input, stream = _boundary(attn_output, data["stream"], state["attn_params"], False, ert_sc if ert else None)
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        bsplit = (tokens <= min(BSPLIT_T, SLICED_UNPOOL_MAX_TOKENS) and GLUE2 and ROUTER_FIRST and not ert and not lin
                  and tokens not in RPX_T and tokens > PG_FUSE_T and not PROBE & 16)
        bzm = (bsplit and BZM and tokens > 1 and tokens < EW_CFG[0] and state["cm"] is not None and state["cm"]["cuda_ok"]
               and _EXP_MODE == "glue" and not EL1_MAX_T and tokens not in _VJM and tokens > PG_FUSE_T and not PROBE
               and tokens not in NORMF_T)
        if tokens >= ROUTER_CAT_T:
            ycat = _plx_mm(ffn_input, state) if tokens in state.get("plx", {}) else \
                torch.mm(ffn_input, state["pool_router"].t(), out_dtype=torch.float32)
            topk_ids, local_ids, local_w = _route_cat(ycat, tokens, state, data["local_start"])
            expert_input = ycat[:, :D_EXPERT]
        elif ert:
            pass
        elif lin:
            pass
        elif tokens in RPX_T and not lin:
            pass
        elif ROUTER_FIRST:
            normf = (tokens in NORMF_T and not PROBE and state.get("rsn_ss") is not None and GLUE2
                     and _cfg7(state.get("rd", {}).get(f"pooler:{tokens}", {}).get("cfg", ())) in {_cfg7(c) for c in RD_CFGS_EP}
                     and state.get("rd", {})[f"pooler:{tokens}"]["fmt"] != 2 and _cm_cfg(tokens)[0][0] == "s")
            rxl = None
            if tokens in state.get("rxp", {}) and not PROBE and not p64:
                pass
            with (torch.cuda.stream(side_stream) if rxl is None else __import__("contextlib").nullcontext()):
                rbz = bsplit and RBZ and (not normf or tokens == 8)  # nf8: route_bz keeps the sliced tail's zero half
                if normf and RLM:
                    pass
                elif rbz and tokens in G1PW_T and G1PW_FOLD and not G1PW_X and rxl is None and not PROBE and not bzm:
                    pass
                elif rbz:
                    topk_ids, local_ids, local_w, bzero = _route(ffn_input, state, data["local_start"],
                                                                 bz=(stream, state["ffn_narrow"][2]), lg=rxl)
                else:
                    topk_ids, local_ids, local_w = _route(ffn_input, state, data["local_start"], lg=rxl)
                if normf and not RLM:
                    nf_lists = _moe_lists_launch(local_ids, tokens)
                if tokens in G1PW_T and not normf and rxl is None and not PROBE and not bzm and "g1_lists" not in locals() and not G1PW_X:
                    pass
                if "g1_lists" in locals() and tokens in PMP_T:
                    pass
            if rxl is not None:
                pass
            elif normf:
                expert_input = rd_linear(ffn_input.contiguous(), state["rd"][f"pooler:{tokens}"],
                                         epi=(state["pre_expert_w"], state["rsn_ss"]))
            elif p64:
                pass
            else:
                expert_input = _proj(ffn_input, state, "pooler")
        main_stream.wait_stream(side_stream)
    normf_on = "nf_lists" in locals()
    g1_l = locals().get("g1_lists")
    assert tokens not in G1PW_T or normf_on or g1_l is not None or G1PW_X, "DL_G1PW: GEMM1 reads cnt before its wait at this T"
    if not torch.cuda.is_current_stream_capturing() and tokens < ROUTER_CAT_T:
        for tensor in (topk_ids, local_ids, local_w, *(bzero if bsplit else ()), *(nf_lists if normf_on else ()), *(g1_l or ())):
            tensor.record_stream(main_stream)
    if tokens >= EW_CFG[0]:
        pass
    elif state["cm"] is not None and state["cm"]["cuda_ok"] and _EXP_MODE != "glue":
        pass
    elif EL1_MAX_T and tokens <= EL1_MAX_T and state.get("el1") is not None and not lin:
        pass
    elif tokens in _VJM and state.get("vjm") is not None and not lin and not normf_on and not PROBE:
        pass
    elif tokens == 1 and USE_BS1 and state["cm"] is not None and "bs1" in state["cm"]:
        assert "tailx" not in _DL_EB1 or not (BS1_NORM and not lin and not PROBE & 8) and not lin and not PROBE & 8, \
            "DL_EB1 tailx: the eb1 state is zeroed only by _rmsnorm_pdl_z_kernel"
        if BS1_NORM and not lin and not PROBE & 8:
            pass
        else:
            xn = torch.empty((1, D_EXPERT), dtype=expert_input.dtype, device=expert_input.device)
        if xn is None:
            pass
        elif lin:
            pass
        else:
            if PROBE & 8:
                pass
            else:
                if "tailx" in _DL_EB1:
                    _rmsnorm_pdl_z_kernel[(1,)](expert_input, state["pre_expert_w"], xn, state["cm"]["bs1"]["ss"],
                                                state["cm"]["bs1"]["ctr"], RMS_EPS, H=D_EXPERT, num_warps=8, launch_pdl=True)
        if xn is not None:
            expert_output = expert_bs1(xn, local_ids, local_w, state["cm"], eps=POST_NORM_EPS)
    elif state["cm"] is not None and state["cm"]["cuda_ok"] and tokens <= PG_FUSE_T:
        pass
    elif state["cm"] is not None and state["cm"]["cuda_ok"] and tokens <= CM_MAX_T:
        if normf_on:
            expert_output = _experts_cm(expert_input, local_ids, local_w, state["cm"], tokens,
                                        pre=(expert_input, *nf_lists), rsn=state["rsn_ss"])
        else:
            expert_output = _experts_cm(expert_input, local_ids, local_w, state["cm"], tokens, lin=lin_s if lin else None,
                                        pre=pre8 if PROBE & 8 and tokens < ROUTER_CAT_T else None,
                                        bz=(stream, state["ffn_narrow"][2], *bzero) if bzm else None, lists=g1_l)
    if tokens <= min(PGUE_T, SLICED_UNPOOL_MAX_TOKENS) and GLUE2 and not lin and not PROBE & 16:
        pass
    if (bsplit and tokens <= SFT_T and GLUE2 and "sf_tail" in globals() and f"unpooler:{tokens}" in SF_SITES and SF_PDL and state.get("sf")
            and state["sf"].get("unpooler") is not None):
        pass
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        if tokens == 1 and (unpooled := _sfc_unpool(expert_output, state)) is not None:
            pass
        elif (unpooled := _nfl(expert_output, state, "unpooler", UNPOOL_SLICE)) is not None:
            pass
        elif (unpooled := _sfl(expert_output.contiguous(), state, "unpooler", pdl=True)) is not None:
            pass
        if GLUE2:
            if bsplit:
                next_attn_input, new_stream = _bnd_tail(unpooled, stream, state["ffn_narrow"], bzero,
                                                        state["rsn_ss"] if normf_on and NFZB else None)
                return next_attn_input, new_stream, topk_ids
    else:
        ffn_output = _rql(expert_output, state, "unpooler")
        if ffn_output is None:
            ffn_output = _nfl(expert_output, state, "unpooler", HIDDEN)
        if ffn_output is None and tokens <= RB_U_MAX and state["rb"]["unpool"] is not None:
            ffn_output = rowblk_linear(expert_output.contiguous(), state["rb"]["unpool"], pdl=True, **_GP_RB.get(tokens, {}))
        if ffn_output is None:
            ffn_output = _proj(expert_output, state, "unpooler")
    if GLUE2:
        next_attn_input, new_stream = _boundary(ffn_output, stream, state["ffn_narrow"], True,
                                                zs=state["rsn_ss"] if normf_on and NFZB else None)
        return next_attn_input, new_stream, topk_ids
if _PB_EARLY and "_prebuild" in globals():
    _prebuild()
# roll 3
